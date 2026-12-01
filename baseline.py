"""대회 Baseline 제출 파일 생성.

- 파싱: pymupdf4llm, OCR 끔 (tesseract 미설치 + OCR 옵션 미사용)
- 청킹: RecursiveCharacterTextSplitter 500자 / 겹침 100자 (쪽 단위로 자르고 쪽 번호를 붙임)
- 검색: Chroma(코사인) + multilingual-e5-small, Vector Top-5
- 산출: submission.json (질문 250개, 순위대로 contexts 5개), baseline_retrieval.json (쪽·점수 로그)
- 검사: 형식 검사 후 submit_check.html 저장

실행: .venv/bin/python baseline.py
"""

import html
import json
import sys
from pathlib import Path

import chromadb
import pymupdf
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).resolve().parent
PDF_PATH = BASE / "policy.pdf"
TEMPLATE_PATH = BASE / "submission_template.json"
DB_PATH = BASE / "baseline_chroma"
SUBMISSION_PATH = BASE / "submission.json"
LOG_PATH = BASE / "baseline_retrieval.json"
CHECK_HTML = BASE / "submit_check.html"

COLLECTION = "baseline"
EMBED_MODEL = "intfloat/multilingual-e5-small"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5
DOC_PREFIX = "passage: "
QUERY_PREFIX = "query: "

# 제출 규칙
EXPECTED_IDS = [f"q{i:03d}" for i in range(1, 251)]
MAX_CONTEXTS = 5
MAX_CONTEXT_CHARS = 500
MAX_FILE_BYTES = 3_000_000  # 3MB (10^6 기준으로 보수적으로 잡음)


def parse_pages() -> list[dict]:
    """쪽별 Markdown. OCR은 쓰지 않는다."""
    doc = pymupdf.open(PDF_PATH)
    chunks = pymupdf4llm.to_markdown(doc, page_chunks=True, show_progress=False)
    return [{"page": int(c["metadata"]["page"]), "text": c["text"]} for c in chunks]


def make_chunks(pages: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    out = []
    for p in pages:
        if not p["text"].strip():
            continue
        for piece in splitter.split_text(p["text"]):
            out.append({"chunk_id": f"b{len(out) + 1:05d}", "page": p["page"], "text": piece})
    return out


def build_index(chunks: list[dict], model: SentenceTransformer) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(DB_PATH))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(name=COLLECTION, metadata={"hnsw:space": "cosine"})
    embs = model.encode([DOC_PREFIX + c["text"] for c in chunks], batch_size=32,
                        normalize_embeddings=True, show_progress_bar=False)
    col.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embs.tolist(),
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    return col


def retrieve_top(col, model: SentenceTransformer, question: str) -> list[dict]:
    emb = model.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=[emb], n_results=TOP_K,
                    include=["documents", "metadatas", "distances"])
    rows = []
    for rank, (cid, doc, meta, dist) in enumerate(zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]), 1):
        rows.append({"rank": rank, "chunk_id": cid, "page": meta["page"],
                     "score": round(1.0 - float(dist), 4), "text": doc})
    return rows


# ---------- 형식 검사 ----------

def check_submission(path: Path, template_questions: dict[str, str]) -> list[dict]:
    """제출 형식 규칙을 검사한다. 각 항목은 {name, ok, detail}."""
    checks = []

    size = path.stat().st_size
    checks.append({"name": "파일 크기 3MB 이하", "ok": size <= MAX_FILE_BYTES,
                   "detail": f"{size:,} bytes"})

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        parsed_ok = True
    except Exception as e:  # JSON 파싱 실패
        data, parsed_ok = None, False
        checks.append({"name": "JSON 파싱", "ok": False, "detail": str(e)})
    if parsed_ok:
        checks.append({"name": "JSON 파싱", "ok": True, "detail": "정상"})
        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            checks.append({"name": "results 배열", "ok": False, "detail": "없음"})
        else:
            ids = [r.get("id") for r in results]
            dup = sorted({i for i in ids if ids.count(i) > 1})
            checks.append({"name": "id q001~q250 (누락·순서)", "ok": ids == EXPECTED_IDS,
                           "detail": f"{len(ids)}개" + ("" if ids == EXPECTED_IDS else " — 기대 목록과 다름")})
            checks.append({"name": "id 중복 없음", "ok": not dup,
                           "detail": "중복 없음" if not dup else f"중복: {dup[:5]}"})

            bad_n, bad_len, bad_q = [], [], []
            for r in results:
                ctx = r.get("contexts")
                if not isinstance(ctx, list) or len(ctx) != MAX_CONTEXTS:
                    bad_n.append(r.get("id"))
                    continue
                for c in ctx:
                    if not isinstance(c, str) or len(c) > MAX_CONTEXT_CHARS:
                        bad_len.append(r.get("id"))
                        break
                if template_questions.get(r.get("id")) != r.get("question"):
                    bad_q.append(r.get("id"))
            checks.append({"name": "질문당 contexts 5개", "ok": not bad_n,
                           "detail": "모두 5개" if not bad_n else f"위반 {len(bad_n)}건: {bad_n[:5]}"})
            checks.append({"name": "context 500자 이하", "ok": not bad_len,
                           "detail": "모두 500자 이하" if not bad_len else f"위반 {len(bad_len)}건: {bad_len[:5]}"})
            checks.append({"name": "질문 문구 템플릿과 일치", "ok": not bad_q,
                           "detail": "일치" if not bad_q else f"불일치 {len(bad_q)}건"})
    return checks


def write_check_html(retrieval: list[dict], checks: list[dict]) -> None:
    all_ok = all(c["ok"] for c in checks)
    check_rows = "".join(
        f"<tr><td>{'✅' if c['ok'] else '❌'}</td><td>{html.escape(c['name'])}</td>"
        f"<td>{html.escape(c['detail'])}</td></tr>" for c in checks)

    blocks = []
    for r in retrieval:
        pages = " · ".join(f"{t['page']}쪽" for t in r["top5"])
        rows = "".join(
            f"<tr><td>{t['rank']}</td><td>{t['page']}쪽</td><td>{t['score']:.4f}</td>"
            f"<td class='t'>{html.escape(t['text'])}</td></tr>" for t in r["top5"])
        blocks.append(
            f"<details><summary><b>{html.escape(r['id'])}</b> {html.escape(r['question'])}"
            f" <span class='pages'>[{pages}]</span></summary>"
            f"<table><tr><th>순위</th><th>쪽</th><th>유사도</th><th>본문</th></tr>{rows}</table></details>")

    doc = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>제출 형식 검사 · Baseline</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, "Malgun Gothic", sans-serif; background: #f4f5f7; color: #1f2937; }}
  header {{ background: #1f2937; color: #fff; padding: 12px 18px; }}
  header h1 {{ font-size: 17px; margin: 0 0 4px; }}
  header p {{ margin: 0; font-size: 12.5px; color: #cbd5e1; }}
  main {{ padding: 12px 16px; }}
  .verdict {{ font-size: 15px; font-weight: 700; margin-bottom: 8px; color: {'#065f46' if all_ok else '#b91c1c'}; }}
  table {{ border-collapse: collapse; background: #fff; font-size: 12.5px; width: 100%; margin-bottom: 10px; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 5px 7px; text-align: left; vertical-align: top; }}
  th {{ background: #f3f4f6; }}
  td.t {{ white-space: pre-wrap; line-height: 1.45; }}
  details {{ background: #fff; border: 1px solid #d1d5db; border-radius: 6px; padding: 6px 10px; margin-bottom: 6px; }}
  summary {{ cursor: pointer; font-size: 13.5px; }}
  .pages {{ color: #4f46e5; font-size: 12px; margin-left: 6px; }}
</style></head>
<body>
<header>
  <h1>제출 형식 검사 및 질문별 Top-5 · Baseline</h1>
  <p>검색: pymupdf4llm(OCR 끔) → 500자/100자 → Chroma + multilingual-e5-small → Vector Top-5</p>
</header>
<main>
  <div class="verdict">{'형식 검사 전 항목 통과' if all_ok else '형식 검사 실패 항목 있음'}</div>
  <table><tr><th></th><th>검사</th><th>결과</th></tr>{check_rows}</table>
  <h3>질문별 Top-5 (순위 · 쪽 · 유사도 · 본문)</h3>
  {''.join(blocks)}
</main>
</body></html>
"""
    CHECK_HTML.write_text(doc, encoding="utf-8")


def main() -> None:
    template = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))["results"]
    questions = [(q["id"], q["question"]) for q in template]
    print(f"질문 {len(questions)}개 로드")

    pages = parse_pages()
    print(f"파싱 완료: {len(pages)}쪽")
    chunks = make_chunks(pages)
    print(f"청크 {len(chunks)}개 (500자 / 100자 겹침)")

    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    col = build_index(chunks, model)
    print(f"Chroma 컬렉션 '{COLLECTION}' 저장: {col.count()}개 → {DB_PATH}")

    submission = {"results": []}
    retrieval = []
    for qid, question in questions:
        top = retrieve_top(col, model, question)
        submission["results"].append({
            "id": qid,
            "question": question,
            "contexts": [t["text"] for t in top],
        })
        retrieval.append({"id": qid, "question": question, "top5": top})

    SUBMISSION_PATH.write_text(json.dumps(submission, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG_PATH.write_text(json.dumps(retrieval, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {SUBMISSION_PATH}, {LOG_PATH}")

    checks = check_submission(SUBMISSION_PATH, dict(questions))
    for c in checks:
        print(("[통과] " if c["ok"] else "[실패] ") + f"{c['name']}: {c['detail']}")
    write_check_html(retrieval, checks)
    print(f"저장: {CHECK_HTML}")
    if not all(c["ok"] for c in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
