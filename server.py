"""검색 데모용 로컬 서버.

- GET /                      -> search_demo.html
- GET /api/search?q=&k=      -> vector_search 결과 (JSON)
- GET /api/chunks            -> DB에 저장된 청크 전체 (쪽·조항·본문)
- GET /api/questions         -> test_questions.json

실행: .venv/bin/python server.py  ->  http://127.0.0.1:8000
"""

import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from search import _collection, vector_search

BASE = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8000
MAX_K = 20


def list_chunks() -> list[dict]:
    got = _collection().get(include=["documents", "metadatas"])
    rows = [
        {
            "chunk_id": cid,
            "page": meta["page"],
            "clause": meta["clause"],
            "section": meta["section"],
            "text": doc,
        }
        for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"])
    ]
    return sorted(rows, key=lambda r: r["chunk_id"])


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802 (http.server 규약)
        url = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(url.query)

        try:
            if url.path in ("/", "/search_demo.html"):
                body = (BASE / "search_demo.html").read_bytes()
                self._send(200, body, "text/html; charset=utf-8")
            elif url.path == "/api/search":
                q = qs.get("q", [""])[0]
                try:
                    k = int(qs.get("k", ["5"])[0])
                except ValueError:
                    k = 5
                k = max(1, min(MAX_K, k))
                self._json(200, {"query": q, "k": k, "results": vector_search(q, k)})
            elif url.path == "/api/chunks":
                self._json(200, {"count": len(list_chunks()), "chunks": list_chunks()})
            elif url.path == "/api/questions":
                data = json.loads((BASE / "test_questions.json").read_text(encoding="utf-8"))
                self._json(200, data)
            else:
                self._json(404, {"error": "not found"})
        except Exception as e:  # 데모 서버라서 오류 내용을 그대로 돌려준다
            self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args) -> None:
        print(f"{self.address_string()} {fmt % args}")


def main() -> None:
    server = HTTPServer((HOST, PORT), Handler)
    print(f"검색 데모: http://{HOST}:{PORT}  (Ctrl+C로 종료)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
