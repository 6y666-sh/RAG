"""세 검색 전략을 비교해 rerank_compare.html을 만든다.

- Vector / Hybrid(RRF) / Hybrid+Rerank(retrieve)
- 질문당 평균 검색 시간 (질문마다 R회 측정 후 평균, 모델 로딩 이후 시간만 측정)
- 질문마다 세 전략 Top-5를 나란히 표시, 순위 변화(바로 앞 열 대비 ↑↓, NEW)
- 리랭커 1위 점수 분포 그래프 (질문별, 약관 내/외 색 구분)
"""

import html
import json
import statistics
import time
from pathlib import Path

from search import hybrid_search, retrieve, vector_search

BASE = Path(__file__).resolve().parent
QUESTIONS = BASE / "test_questions.json"
OUT = BASE / "rerank_compare.html"
TOP = 5
REPEAT = 3  # 질문마다 측정 반복 횟수

STRATEGIES = [
    ("Vector", lambda q: vector_search(q, TOP), "코사인 유사도"),
    ("Hybrid (RRF)", lambda q: hybrid_search(q, TOP), "RRF 점수"),
    ("Hybrid + Rerank", lambda q: retrieve(q, TOP), "리랭커 점수"),
]


def esc(s) -> str:
    return html.escape(str(s), quote=False)


def timed_run(fn, query: str) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    rows = fn(query)
    return rows, time.perf_counter() - t0


def rank_change(cur: list[dict], prev: list[dict] | None) -> dict[str, str]:
    """cur 각 청크의 순위 변화를 prev(바로 앞 전략) 기준으로 계산한다."""
    if prev is None:
        return {}
    prev_rank = {r["chunk_id"]: i for i, r in enumerate(prev, 1)}
    out = {}
    for i, r in enumerate(cur, 1):
        p = prev_rank.get(r["chunk_id"])
        if p is None:
            out[r["chunk_id"]] = ("NEW", "new")
        elif p > i:
            out[r["chunk_id"]] = (f"↑{p - i}", "up")
        elif p < i:
            out[r["chunk_id"]] = (f"↓{i - p}", "down")
        else:
            out[r["chunk_id"]] = ("–", "same")
    return out


def card(rank: int, r: dict, score_label: str, change: tuple[str, str] | None) -> str:
    badge = ""
    if change:
        text, cls = change
        badge = f'<span class="chg {cls}">{esc(text)}</span>'
    preview = r["text"][:80].replace("\n", " ") + ("…" if len(r["text"]) > 80 else "")
    return (
        f'<div class="card"><div class="chead"><b>{rank}위</b> {badge} '
        f'<span class="score">{score_label} {r["score"]}</span></div>'
        f'<div class="cmeta">{esc(r["page"])}쪽 · {esc(r["clause"] or "(조항 없음)")} · {esc(r["chunk_id"])}</div>'
        f'<details><summary>{esc(preview)}</summary><div class="ctext">{esc(r["text"])}</div></details></div>'
    )


def bar_svg(items: list[tuple[str, float, str]], width: int, height: int,
            y_label: str, value_fmt, y_min: float = 0.0, y_max: float | None = None,
            ref_line: float | None = None) -> str:
    """간단한 세로 막대 SVG. items = (라벨, 값, 색)."""
    pad_l, pad_b, pad_t, pad_r = 56, 46, 22, 12
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    vals = [v for _, v, _ in items]
    hi = y_max if y_max is not None else max(vals) * 1.15
    lo = min(y_min, min(vals) * 1.15) if min(vals) < 0 else y_min
    span = (hi - lo) or 1.0

    def y(v: float) -> float:
        return pad_t + plot_h * (1 - (v - lo) / span)

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    parts.append(f'<text x="{pad_l - 8}" y="{pad_t - 6}" font-size="11" text-anchor="end" fill="#374151">{esc(y_label)}</text>')
    for t in range(5):
        v = lo + span * t / 4
        yy = y(v)
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="#6b7280">{v:.2f}</text>')
    if ref_line is not None:
        yy = y(ref_line)
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#dc2626" stroke-dasharray="4 3"/>')
    n = len(items)
    slot = plot_w / max(n, 1)
    bw = slot * 0.62
    zero_y = y(0.0) if lo < 0 < hi else y(lo)
    for i, (label, v, color) in enumerate(items):
        x = pad_l + slot * i + (slot - bw) / 2
        top = min(y(v), zero_y)
        h = abs(zero_y - y(v))
        parts.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{max(h, 1):.1f}" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{x + bw / 2:.1f}" y="{top - 4:.1f}" font-size="10" text-anchor="middle" fill="#111827">{value_fmt(v)}</text>')
        parts.append(f'<text x="{x + bw / 2:.1f}" y="{height - pad_b + 14}" font-size="10" text-anchor="middle" fill="#374151">{esc(label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def main() -> None:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))

    # 모델 로딩 시간이 측정에 섞이지 않도록 한 번씩 미리 호출
    for _, fn, _ in STRATEGIES:
        fn(questions[0]["question"])

    # 질문별 결과와 시간
    per_q = []
    times = {name: [] for name, _, _ in STRATEGIES}
    for q in questions:
        row = {"q": q, "results": {}, "avg_ms": {}}
        for name, fn, _ in STRATEGIES:
            runs, rows = [], None
            for _ in range(REPEAT):
                rows, dt = timed_run(fn, q["question"])
                runs.append(dt)
            avg = statistics.mean(runs)
            row["results"][name] = rows
            row["avg_ms"][name] = avg * 1000
            times[name].append(avg * 1000)
        per_q.append(row)
        print(f"{q['id']} done")

    avg_by_strategy = {name: statistics.mean(v) for name, v in times.items()}
    for name, ms in avg_by_strategy.items():
        print(f"{name}: 질문당 평균 {ms:.1f} ms")

    # 질문 블록
    blocks = []
    top1_points = []
    for row in per_q:
        q = row["q"]
        res = row["results"]
        names = [n for n, _, _ in STRATEGIES]
        cols = []
        prev = None
        for name, _, label in STRATEGIES:
            rows = res[name]
            changes = rank_change(rows, res[names[names.index(name) - 1]] if names.index(name) > 0 else None)
            cards = "".join(card(i, r, label, changes.get(r["chunk_id"])) for i, r in enumerate(rows, 1))
            cols.append(
                f'<div class="col"><h3>{esc(name)} '
                f'<span class="ms">{row["avg_ms"][name]:.1f} ms</span></h3>{cards or "<div class=empty>결과 없음</div>"}</div>'
            )
        top1 = res["Hybrid + Rerank"][0]["score"] if res["Hybrid + Rerank"] else 0.0
        top1_points.append((q["id"], top1, q["in_policy"]))
        tag = "약관 내" if q["in_policy"] else "약관 외"
        tag_cls = "in" if q["in_policy"] else "out"
        blocks.append(
            f'<section class="q"><div class="qhead"><b>{esc(q["id"])}</b> {esc(q["question"])} '
            f'<span class="tag {tag_cls}">{tag}</span></div>'
            f'<div class="cols">{"".join(cols)}</div>'
            f'<div class="legend-mini">순위 변화: 바로 앞 열(Vector→Hybrid→Rerank) 대비 ↑ 상승 · ↓ 하락 · – 유지 · NEW 신규 진입</div></section>'
        )

    # 그래프 1: 평균 검색 시간
    time_items = [(name, avg_by_strategy[name], color) for (name, _, _), color in
                  zip(STRATEGIES, ["#60a5fa", "#34d399", "#f59e0b"])]
    time_svg = bar_svg(time_items, 520, 230, "ms / 질문", lambda v: f"{v:.1f}")

    # 그래프 2: 리랭커 1위 점수 분포 (질문별)
    point_items = [(qid, v, "#4f46e5" if pol else "#dc2626") for qid, v, pol in top1_points]
    scores = [v for _, v, _ in top1_points]
    score_svg = bar_svg(point_items, 760, 260, "리랭커 1위 점수", lambda v: f"{v:.1f}",
                        y_min=min(0.0, min(scores) * 1.2), y_max=max(scores) * 1.2 + 1,
                        ref_line=0.0)
    score_stats = (
        f"평균 {statistics.mean(scores):.2f} · 최소 {min(scores):.2f} · 최대 {max(scores):.2f}  "
        f"(보라 = 약관 내, 빨강 = 약관 외)"
    )

    summary_rows = "".join(
        f"<tr><td>{esc(n)}</td><td>{avg_by_strategy[n]:.1f}</td><td>{REPEAT}</td></tr>"
        for n, _, _ in STRATEGIES
    )

    doc = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>Vector vs Hybrid vs Hybrid+Rerank</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, "Malgun Gothic", sans-serif; background: #f4f5f7; color: #1f2937; }}
  header {{ background: #1f2937; color: #fff; padding: 12px 18px; }}
  header h1 {{ font-size: 17px; margin: 0 0 4px; }}
  header p {{ margin: 0; font-size: 12.5px; color: #cbd5e1; }}
  .top {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 12px; }}
  .panel {{ background: #fff; border: 1px solid #d1d5db; border-radius: 8px; padding: 10px 14px; }}
  .panel h2 {{ font-size: 14px; margin: 0 0 8px; }}
  table {{ border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid #d1d5db; padding: 5px 12px; text-align: center; }}
  th {{ background: #e5e7eb; }}
  .note {{ font-size: 12px; color: #6b7280; margin-top: 6px; }}
  main {{ padding: 0 12px 12px; }}
  .q {{ background: #fff; border: 1px solid #d1d5db; border-radius: 8px; margin-bottom: 14px; padding: 10px; }}
  .qhead {{ font-size: 14px; margin-bottom: 8px; }}
  .tag {{ font-size: 11px; padding: 1px 6px; border-radius: 4px; margin-left: 4px; }}
  .tag.in {{ background: #d1fae5; color: #065f46; }}
  .tag.out {{ background: #fee2e2; color: #991b1b; }}
  .cols {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }}
  .col {{ background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 6px; padding: 8px; }}
  .col h3 {{ font-size: 13px; margin: 0 0 8px; color: #374151; display: flex; justify-content: space-between; }}
  .ms {{ font-weight: 400; color: #6b7280; font-size: 12px; }}
  .card {{ border: 1px solid #d1d5db; border-radius: 6px; padding: 6px 8px; margin-bottom: 7px; background: #fff; }}
  .chead {{ font-size: 12.5px; }}
  .score {{ font-family: "SF Mono", Menlo, monospace; color: #4338ca; float: right; }}
  .chg {{ font-size: 11.5px; padding: 1px 6px; border-radius: 4px; margin-left: 4px; font-weight: 600; }}
  .chg.up {{ background: #dcfce7; color: #166534; }}
  .chg.down {{ background: #fee2e2; color: #991b1b; }}
  .chg.same {{ background: #f3f4f6; color: #6b7280; }}
  .chg.new {{ background: #fef3c7; color: #92400e; }}
  .cmeta {{ font-size: 11.5px; color: #4b5563; margin: 3px 0; }}
  details summary {{ font-size: 12.5px; cursor: pointer; }}
  .ctext {{ white-space: pre-wrap; word-break: break-word; font-size: 12.5px; line-height: 1.5; margin-top: 6px; border-top: 1px dashed #d1d5db; padding-top: 6px; }}
  .empty {{ color: #9ca3af; font-size: 13px; padding: 12px; text-align: center; }}
  .legend-mini {{ font-size: 11.5px; color: #6b7280; margin-top: 6px; }}
  @media (max-width: 900px) {{ .top, .cols {{ grid-template-columns: 1fr; }} }}
</style></head>
<body>
<header>
  <h1>Vector vs Hybrid vs Hybrid+Rerank — 테스트 질문 {len(questions)}개</h1>
  <p>Rerank: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (CPU) · 후보 20개 → Top-{TOP} · 질문당 {REPEAT}회 측정 평균</p>
</header>
<div class="top">
  <div class="panel">
    <h2>질문당 평균 검색 시간</h2>
    {time_svg}
    <table style="margin-top:8px">
      <tr><th>전략</th><th>평균 시간(ms/질문)</th><th>반복</th></tr>
      {summary_rows}
    </table>
    <div class="note">모델 로딩 시간은 제외. 시간은 검색 함수 호출만 측정.</div>
  </div>
  <div class="panel">
    <h2>리랭커 1위 점수 분포 (질문별)</h2>
    {score_svg}
    <div class="note">{esc(score_stats)} · 점선 = 0</div>
  </div>
</div>
<main>
{''.join(blocks)}
</main>
</body></html>
"""
    OUT.write_text(doc, encoding="utf-8")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
