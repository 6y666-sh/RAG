"""테스트 질문마다 Vector / BM25 / Hybrid Top-5를 3열로 비교해 hybrid_compare.html을 만든다.

- 여러 열(방식)에 함께 나온 청크: 같은 색으로 표시 (청크별 색 고정)
- BM25 열에만 나온 청크: 강조 (Vector·Hybrid Top-5에는 없음)
"""

import html
import json
from pathlib import Path

from search import bm25_search, hybrid_search, vector_search

BASE = Path(__file__).resolve().parent
QUESTIONS = BASE / "test_questions.json"
OUT = BASE / "hybrid_compare.html"
TOP = 5

# 여러 방식에 함께 나온 청크용 색 (청크별로 하나씩 배정)
PALETTE = ["#dbeafe", "#dcfce7", "#fce7f3", "#ffedd5", "#ede9fe", "#ccfbf1", "#fef9c3", "#fee2e2"]
BM25_ONLY = "#fde68a"


def esc(s: str) -> str:
    return html.escape(str(s), quote=False)


def card(rank: int, r: dict, score_label: str, color: str | None, bm25_only: bool) -> str:
    style = []
    if color:
        style.append(f"background:{color}")
    classes = ["card"]
    if bm25_only:
        classes.append("bm25only")
    badge = '<span class="badge">BM25에만</span>' if bm25_only else ""
    text = r["text"]
    preview = text[:90].replace("\n", " ") + ("…" if len(text) > 90 else "")
    return (
        f'<div class="{" ".join(classes)}" style="{";".join(style)}">'
        f'<div class="chead"><b>{rank}위</b> · {score_label} <span class="score">{r["score"]}</span> {badge}</div>'
        f'<div class="cmeta">{esc(r["page"])}쪽 · {esc(r["clause"] or "(조항 없음)")} · {esc(r["chunk_id"])}</div>'
        f'<details><summary>{esc(preview)}</summary><div class="ctext">{esc(text)}</div></details>'
        f"</div>"
    )


def build_question_block(q: dict, color_of: dict[str, str]) -> str:
    vec = vector_search(q["question"], TOP)
    bm = bm25_search(q["question"], TOP)
    hyb = hybrid_search(q["question"], TOP)

    vec_ids = {r["chunk_id"] for r in vec}
    bm_ids = {r["chunk_id"] for r in bm}
    hyb_ids = {r["chunk_id"] for r in hyb}

    # 2개 이상의 열에 나온 청크 -> 같은 색 (이 질문 안에서 색 배정)
    counts: dict[str, int] = {}
    for ids in (vec_ids, bm_ids, hyb_ids):
        for cid in ids:
            counts[cid] = counts.get(cid, 0) + 1
    for cid, n in sorted(counts.items()):
        if n >= 2 and cid not in color_of:
            color_of[cid] = PALETTE[len(color_of) % len(PALETTE)]

    def col_cards(rows, label, own_ids, others):
        cards = []
        for i, r in enumerate(rows, 1):
            cid = r["chunk_id"]
            only_bm = label == "BM25" and cid not in others
            cards.append(card(i, r, label, color_of.get(cid), only_bm))
        return "".join(cards) or '<div class="empty">결과 없음</div>'

    tag = "약관 내" if q["in_policy"] else "약관 외"
    tag_cls = "in" if q["in_policy"] else "out"
    shared = sum(1 for n in counts.values() if n >= 2)
    bm_only = len([cid for cid in bm_ids if cid not in vec_ids and cid not in hyb_ids])

    return (
        f'<section class="q">'
        f'<div class="qhead"><b>{esc(q["id"])}</b> {esc(q["question"])} '
        f'<span class="tag {tag_cls}">{tag}</span>'
        f'<span class="stat">공통 청크 {shared}개 · BM25에만 {bm_only}개</span></div>'
        f'<div class="cols">'
        f'<div class="col"><h3>Vector Top-{TOP}</h3>{col_cards(vec, "Vector", vec_ids, bm_ids | hyb_ids)}</div>'
        f'<div class="col"><h3>BM25 Top-{TOP}</h3>{col_cards(bm, "BM25", bm_ids, vec_ids | hyb_ids)}</div>'
        f'<div class="col"><h3>Hybrid Top-{TOP} (RRF k=60)</h3>{col_cards(hyb, "RRF", hyb_ids, vec_ids | bm_ids)}</div>'
        f"</div></section>"
    )


CSS = """
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, "Malgun Gothic", sans-serif; background: #f4f5f7; color: #1f2937; }
  header { background: #1f2937; color: #fff; padding: 12px 18px; }
  header h1 { font-size: 17px; margin: 0 0 4px; }
  header p { margin: 0; font-size: 12.5px; color: #cbd5e1; }
  .legend { display: flex; gap: 14px; flex-wrap: wrap; padding: 10px 18px; font-size: 13px; background: #fff; border-bottom: 1px solid #d1d5db; }
  .sw { display: inline-block; width: 14px; height: 14px; border-radius: 3px; vertical-align: middle; border: 1px solid #9ca3af; margin-right: 4px; }
  main { padding: 12px; }
  .q { background: #fff; border: 1px solid #d1d5db; border-radius: 8px; margin-bottom: 16px; padding: 10px; }
  .qhead { font-size: 14px; margin-bottom: 8px; }
  .tag { font-size: 11px; padding: 1px 6px; border-radius: 4px; margin-left: 4px; }
  .tag.in { background: #d1fae5; color: #065f46; }
  .tag.out { background: #fee2e2; color: #991b1b; }
  .stat { font-size: 12px; color: #6b7280; margin-left: 10px; }
  .cols { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
  .col { background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 6px; padding: 8px; }
  .col h3 { font-size: 13px; margin: 0 0 8px; color: #374151; }
  .card { border: 1px solid #d1d5db; border-radius: 6px; padding: 6px 8px; margin-bottom: 7px; background: #fff; }
  .card.bm25only { border: 2px solid #d97706; box-shadow: 0 0 0 2px #fde68a inset; }
  .chead { font-size: 12.5px; }
  .score { font-family: "SF Mono", Menlo, monospace; color: #4338ca; }
  .badge { background: #d97706; color: #fff; font-size: 11px; padding: 1px 6px; border-radius: 4px; margin-left: 4px; }
  .cmeta { font-size: 11.5px; color: #4b5563; margin: 3px 0; }
  details summary { font-size: 12.5px; cursor: pointer; color: #111827; }
  .ctext { white-space: pre-wrap; word-break: break-word; font-size: 12.5px; line-height: 1.5; margin-top: 6px; border-top: 1px dashed #d1d5db; padding-top: 6px; }
  .empty { color: #9ca3af; font-size: 13px; padding: 12px; text-align: center; }
  @media (max-width: 900px) { .cols { grid-template-columns: 1fr; } }
"""


def main() -> None:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    color_of: dict[str, str] = {}
    blocks = [build_question_block(q, color_of) for q in questions]

    legend = (
        '<span><span class="sw" style="background:#dbeafe"></span>여러 방식에 함께 나온 청크(같은 색)</span>'
        f'<span><span class="sw" style="background:{BM25_ONLY}"></span>BM25 열에만 나온 청크(테두리 강조)</span>'
        '<span>score: Vector = 코사인 유사도 · BM25 = BM25 점수 · RRF = Σ 1/(60+순위)</span>'
    )
    doc = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>Vector vs BM25 vs Hybrid 비교</title>
<style>{CSS}</style></head>
<body>
<header>
  <h1>Vector vs BM25 vs Hybrid (RRF) — 테스트 질문 {len(questions)}개</h1>
  <p>BM25 토큰: kiwipiepy 내용어(NNG·NNP·VV·VA·XR·SL·SN) · RRF 후보: 각 방식 Top-{20} · 열당 Top-{TOP} 표시</p>
</header>
<div class="legend">{legend}</div>
<main>
{''.join(blocks)}
</main>
</body></html>
"""
    OUT.write_text(doc, encoding="utf-8")
    print(f"저장: {OUT} (질문 {len(questions)}개)")


if __name__ == "__main__":
    main()
