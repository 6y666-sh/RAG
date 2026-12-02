"""선택 과제: 고객 안내 멘트, 상담 이력 자동 요약. LLM은 flow와 같은 llm(step, system, user, schema) 호출 형태."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable

LLM = Callable[[str, str, str, dict], dict]
SUMMARY_PATH = Path(__file__).resolve().parent.parent / "data" / "chat_logs" / "summaries.jsonl"

SCRIPT_SYSTEM = """당신은 보험 상담사가 고객에게 전화로 말할 문장을 다듬는 도우미입니다. 약관 근거 답변을 고객이 한 번에
이해할 쉬운 존댓말 구어체 3~4문장으로 바꾸세요.
- 금액·기간·횟수·조건·예외는 그대로 정확히 유지하고, 답변에 없는 내용은 절대 추가하지 마세요.
- [번호] 표시, 조항 번호, 마크다운은 말하지 않습니다. 어려운 용어는 쉬운 말로 풀어 쓰세요.
- 확인이 필요한 항목은 마지막에 "~는 확인 후 다시 안내드리겠습니다"처럼 말하세요."""
SCRIPT_SCHEMA = {"type": "object", "properties": {"script": {"type": "string"}}, "required": ["script"]}

SUMMARY_SYSTEM = """당신은 보험 상담 기록 요약기입니다. 상담사와 AI의 대화(약관 질의응답)를 보고 상담 종료 시 남길 요약을
만드세요. 대화에 없는 내용은 쓰지 마세요.
- topics: 다룬 주제 (짧은 구절)
- 대화 속 [번호] 표시는 쓰지 말고, 조항·페이지만 적으세요. 항목은 중복 없이 짧게 쓰세요.
- confirmed: 확인한 내용 (조항·페이지가 있으면 함께, 예: "크라운치료 1개당 가입금액의 1% (제3조, 123쪽)")
- guided: 고객에게 안내해야 할 사항
- open_items: 아직 확인이 필요하거나 답변을 보류한 사항"""
_LIST = {"type": "array", "items": {"type": "string"}}
SUMMARY_SCHEMA = {"type": "object", "properties": {"topics": _LIST, "confirmed": _LIST, "guided": _LIST,
                                                    "open_items": _LIST},
                  "required": ["topics", "confirmed", "guided", "open_items"]}


def customer_script(answer: str, llm: LLM) -> str:
    clean = re.sub(r"\[\d+\]", "", answer)
    return (llm("고객 안내 멘트", SCRIPT_SYSTEM, f"[약관 근거 답변]\n{clean}", SCRIPT_SCHEMA).get("script") or "").strip()


def transcript(history: list[dict], citations_by_turn: list[list[dict]] | None = None) -> str:
    lines, ai_i = [], 0
    for m in history:
        if m["role"] == "user":
            lines.append(f"상담사: {m['content']}")
        else:
            cites = (citations_by_turn or [])[ai_i] if citations_by_turn and ai_i < len(citations_by_turn) else []
            ref = " (근거: " + ", ".join(f"{c.get('clause') or '-'} {c['page']}쪽" for c in cites) + ")" if cites else ""
            lines.append(f"AI: {m['content']}{ref}")
            ai_i += 1
    return "\n".join(lines)


def summarize(history: list[dict], customer: dict | None, llm: LLM,
              citations_by_turn: list[list[dict]] | None = None) -> dict:
    if not history:
        return {"topics": [], "confirmed": [], "guided": [], "open_items": []}
    who = json.dumps(customer or {}, ensure_ascii=False)
    return llm("이력 요약", SUMMARY_SYSTEM, f"[고객]\n{who}\n\n[대화]\n{transcript(history, citations_by_turn)}",
               SUMMARY_SCHEMA)


def save_summary(session_id: str, customer: dict | None, summary: dict, path: Path = SUMMARY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"session_id": session_id, "ts": time.time(), "customer": customer, **summary},
                           ensure_ascii=False) + "\n")
