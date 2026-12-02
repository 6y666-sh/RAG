"""상담사용 챗봇 서버 (표준 라이브러리만 사용, 의존성 추가 없음).

- GET  /            -> static/index.html
- GET  /api/meta    -> {"contracts": [...], "model": "..."}
- POST /api/chat    -> text/event-stream. 이벤트: step(단계 진행), result(최종 JSON), error
  본문 {"session_id","message","customer":{"name","contracts":[]}}
- POST /api/reset   -> 세션 대화 초기화
실행: .venv/bin/python -m chatbot.server  -> http://127.0.0.1:8001
"""
from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from chatbot import extras
from chatbot.flow import run_turn
from chatbot.service import build_deps

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT.parent / "data" / "chat_logs"
import os
HOST, PORT = "127.0.0.1", int(os.environ.get("CHATBOT_PORT", "8001"))
STEP_KO = {"02 rewrite": "질문 재작성", "03 classify": "의도 분류", "04 tool_call": "검색 도구 호출 결정",
           "search": "약관 검색", "05-07 answer": "근거 판정·답변 생성"}

SESSIONS: dict[str, dict] = {}
SESS_LOCK = threading.Lock()
DEPS = LLM = None


def session(sid: str) -> dict:
    with SESS_LOCK:
        return SESSIONS.setdefault(sid, {"history": [], "state": {}, "cites": [], "customer": None, "lock": threading.Lock()})


def log_turn(sid: str, rec: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "turns.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"session_id": sid, "ts": time.time(), **rec}, ensure_ascii=False) + "\n")


def process(sid: str, message: str, customer: dict | None, emit) -> dict:
    """한 턴을 처리하고 결과 dict를 돌려준다. emit(event, data)로 진행 상황을 알린다."""
    s = session(sid)
    with s["lock"]:
        def llm(step, system, user, schema):
            t0 = time.perf_counter()
            out = DEPS.llm(step, system, user, schema)
            emit("step", {"step": STEP_KO.get(step, step), "sec": round(time.perf_counter() - t0, 1)})
            return out

        def search(q, k, contract, also=None):
            t0 = time.perf_counter()
            out = DEPS.search(q, k, contract, also)
            emit("step", {"step": STEP_KO["search"], "sec": round(time.perf_counter() - t0, 1),
                          "detail": f"{q} (k={k}, 특약={contract or '전체'})"})
            return out

        n0 = len(LLM.ledger)
        t0 = time.perf_counter()
        res = run_turn(message, s["history"], customer, s["state"], replace(DEPS, llm=llm, search=search))
        res["sec"] = round(time.perf_counter() - t0, 1)
        res["llm_calls"] = LLM.ledger[n0:]
        res["cost"] = round(sum(c["cost"] for c in res["llm_calls"]), 4)
        s["state"] = res.pop("state")
        s["cites"].append(res["citations"])
        s["customer"] = customer
        s["history"] += [{"role": "user", "content": message}, {"role": "assistant", "content": res["answer"]}]
        log_turn(sid, {"question": message, "customer": customer, **res})
        return res


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, (ROOT / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/meta":
            self._json(200, {"contracts": DEPS.contract_names, "model": LLM.model})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._body()
        except ValueError:
            return self._json(400, {"error": "bad json"})
        sid = str(body.get("session_id") or "default")
        if self.path == "/api/reset":
            with SESS_LOCK:
                SESSIONS.pop(sid, None)
            return self._json(200, {"ok": True})
        if self.path == "/api/script":  # 선택 과제: 고객 안내 멘트
            try:
                return self._json(200, {"script": extras.customer_script(str(body.get("answer") or ""), DEPS.llm)})
            except Exception as e:
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})
        if self.path == "/api/summary":  # 선택 과제: 상담 종료 시 이력 요약 저장
            s = session(sid)
            try:
                with s["lock"]:
                    summ = extras.summarize(s["history"], s["customer"], DEPS.llm, s["cites"])
                    extras.save_summary(sid, s["customer"], summ)
                return self._json(200, summ)
            except Exception as e:
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})
        if self.path != "/api/chat":
            return self._json(404, {"error": "not found"})
        message = str(body.get("message") or "").strip()
        if not message:
            return self._json(400, {"error": "message required"})

        q: queue.Queue = queue.Queue()

        def work():
            try:
                q.put(("result", process(sid, message, body.get("customer"), lambda e, d: q.put((e, d)))))
            except Exception as e:  # 오류 내용을 화면에 그대로 보여 준다
                q.put(("error", {"error": f"{type(e).__name__}: {e}"}))
            q.put(None)

        threading.Thread(target=work, daemon=True).start()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while (item := q.get()) is not None:
                ev, data = item
                self.wfile.write(f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, fmt, *args) -> None:
        print(f"{self.address_string()} {fmt % args}")


def main() -> None:
    global DEPS, LLM
    DEPS, LLM, _ = build_deps()
    DEPS.search("보험금 지급", 3, None, [])  # 임베딩·재정렬 모델을 미리 올려 첫 질문의 지연을 없앤다
    print(f"챗봇: http://{HOST}:{PORT}  모델={LLM.model}  (Ctrl+C로 종료)")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
