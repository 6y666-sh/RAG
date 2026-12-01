"""v3 러너: selection_v3.json으로 submission_v3.json을 만들고 보고서·검토 페이지·회귀 점검을 쓴다.

- submission.json(v2 리더보드 제출물)은 건드리지 않는다. 출력: submission_v3.json, results/v3_records.json,
  results/v3_report.md, results/v3_review.html.
- 회귀 점검: data/eval_v2.json 문항의 v2/v3 순위(공식 규칙). v3 MRR@5가 1.000 아래면 실패로 표시.
- 재현 점검: v3 기록의 v2 상위 5개 전문이 submission.json의 contexts와 같은지 센다.
- CLI: python -m pipeline.run_v3 [--selection results/selection_v3.json] [--out submission_v3.json]
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path

from pipeline import make_submission, retrieve_v2
from pipeline.retrieve_v3 import REASONS
from pipeline.run_grid import get_chunks
from pipeline.score import evaluate, score_question

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SELECTION = RESULTS / "selection_v3.json"
OUT = ROOT / "submission_v3.json"
V2_SUB = ROOT / "submission.json"
EVAL = ROOT / "data" / "eval_v2.json"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _ranks(items: list[dict], ctx: dict[str, list[str]]) -> dict[str, int]:
    out = {}
    for it in items:
        rr = score_question(it["golds"], ctx.get(it["id"], []))["rr5"]
        out[it["id"]] = round(1 / rr) if rr else 0
    return out


def eval_check(v2_path: Path, v3_path: Path) -> dict:
    items = json.loads(EVAL.read_text(encoding="utf-8"))["items"]
    subs = {}
    for name, p in (("v2", v2_path), ("v3", v3_path)):
        subs[name] = {r["id"]: r["contexts"] for r in json.loads(p.read_text(encoding="utf-8"))["results"]}
    res = {n: evaluate([{"id": i["id"], "golds": i["golds"], "passages": s.get(i["id"], [])} for i in items])
           for n, s in subs.items()}
    r2, r3 = _ranks(items, subs["v2"]), _ranks(items, subs["v3"])
    moved = {q: (r2[q], r3[q]) for q in r2 if r2[q] != r3[q]}
    return {"v2": res["v2"], "v3": res["v3"], "moved": moved, "n": len(items)}


def _short(t: str, n: int = 90) -> str:
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + "…"


def _md_cell(t: str) -> str:
    return t.replace("|", "\\|")


def _vote_str(rec: dict) -> str:
    parts = []
    for v in rec["votes"]:
        m = "opus" if "opus" in v["model"] else "sonnet"
        parts.append(f"{m}/{v['seed']}: {', '.join(v['ids'][:3])}")
    pts = sorted(rec["points"].items(), key=lambda kv: -kv[1])[:3]
    return "; ".join(parts) + " — Borda " + ", ".join(f"{c}={p}" for c, p in pts)


def write_report(recs: list[dict], text: dict[str, str], ev: dict, v2_match: int, cost: float,
                 build_sec: float, path: Path) -> None:
    U = [r for r in recs if r["uncertain"]]
    counts = {k: sum(k in r["reasons"] for r in U) for k in REASONS}
    changed = [r for r in recs if r["rank1_changed"]]
    r25 = [r for r in recs if r["ranks25_changed"]]
    L = ["# v3 report — uncertain re-vote + rank 2–5 diversification", "",
         f"- Questions: {len(recs)}; v2 top-5 reproduced exactly for {v2_match}/{len(recs)} "
         "(compared with submission.json)",
         f"- |U| = {len(U)} (reasons, overlapping: " + ", ".join(f"{k} {v}" for k, v in counts.items()) + ")",
         f"- Rank-1 changes: {len(changed)}" + (f" ({', '.join(r['id'] for r in changed)})" if changed else ""),
         f"- Questions whose ranks 2–5 changed: {len(r25)} (of which rank-1 changed: "
         f"{sum(r['rank1_changed'] for r in r25)})",
         f"- U questions whose Borda winner equals the v2 top-1: {len(U) - len(changed)}",
         f"- LLM cost of this task (new calls): ${cost:.2f}; build time {build_sec:.0f}s", "",
         "## Regression guard (data/eval_v2.json, official rule)", "",
         f"- v2 MRR@5 {ev['v2']['mrr5']:.4f} / Hit@1 {ev['v2']['hit1']:.4f} / Hit@5 {ev['v2']['hit5']:.4f}",
         f"- v3 MRR@5 {ev['v3']['mrr5']:.4f} / Hit@1 {ev['v3']['hit1']:.4f} / Hit@5 {ev['v3']['hit5']:.4f}",
         "- Eval questions whose rank moved: " +
         (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["moved"].items()) if ev["moved"] else "none"), "",
         "## Rank-1 changes", ""]
    if changed:
        L += ["| id | question | reasons | v2 top-1 | v3 top-1 | votes |", "|---|---|---|---|---|---|"]
        for r in changed:
            a, b = r["v2_ids"][0], r["final_ids"][0]
            L.append(f"| {r['id']} | {_md_cell(r['question'])} | {', '.join(r['reasons'])} | "
                     f"`{a}` {_md_cell(_short(text[a]))} | `{b}` {_md_cell(_short(text[b]))} | "
                     f"{_md_cell(_vote_str(r))} |")
    else:
        L.append("none")
    L += ["", "## Uncertain set", "", "| id | reasons | bge rank of v2 top-1 | opus valid ids | v2 top-1 | "
          "sonnet top-1 | Borda top-1 |", "|---|---|---|---|---|---|---|"]
    for r in U:
        L.append(f"| {r['id']} | {', '.join(r['reasons'])} | {r['bge_rank']} | {r['opus_valid']} | "
                 f"`{r['v2_ids'][0]}` | `{r['sonnet_top1']}` | `{r['final_ids'][0]}` |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_review(recs: list[dict], text: dict[str, str], path: Path) -> None:
    changed = [r for r in recs if r["rank1_changed"]]
    e = html.escape
    rows = []
    for r in changed:
        a, b = r["v2_ids"][0], r["final_ids"][0]
        votes = "".join(f"<li>{e(v['model'].replace('claude-', ''))} / {e(str(v['seed']))}: "
                        f"{e(', '.join(v['ids']))}</li>" for v in r["votes"])
        pts = ", ".join(f"{e(c)}={p}" for c, p in sorted(r["points"].items(), key=lambda kv: -kv[1])[:5])
        rows.append(f"""<section class="q"><h2>{e(r['id'])} — {e(r['question'])}</h2>
<p class="meta">reasons: {e(', '.join(r['reasons']))} · contract: {e(str(r['contract']))} · Borda: {pts}</p>
<div class="pair"><div class="col"><h3>v2 top-1 <code>{e(a)}</code></h3><pre>{e(text[a])}</pre></div>
<div class="col"><h3>v3 top-1 <code>{e(b)}</code></h3><pre>{e(text[b])}</pre></div></div>
<details><summary>votes</summary><ul>{votes}</ul></details></section>""")
    body = "\n".join(rows) or "<p>No rank-1 changes.</p>"
    path.write_text(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>v3 rank-1 review</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --card:#f5f5f7; --line:#ddd; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141414; --fg:#eee; --muted:#aaa; --card:#1f1f1f; --line:#333; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
.q {{ border-top:1px solid var(--line); padding:12px 0; }} h2 {{ font-size:17px; margin:0 0 4px; }}
h3 {{ font-size:14px; margin:0 0 6px; }} .meta {{ color:var(--muted); font-size:13px; margin:0 0 8px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }} @media (max-width:700px) {{ .pair {{ grid-template-columns:1fr; }} }}
.col {{ background:var(--card); border-radius:8px; padding:10px; min-width:0; }}
pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font:13px/1.5 ui-monospace, monospace; }}
</style></head><body><h1>v3 rank-1 changes ({len(changed)})</h1>
<p class="meta">Each section: question, the v2 top-1 passage (left) and the v3 Borda top-1 passage (right). Judge which passage directly answers the question.</p>
{body}</body></html>
""", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection", default=str(SELECTION))
    ap.add_argument("--template", default=str(make_submission.TEMPLATE))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.resolve() == V2_SUB.resolve():
        raise SystemExit("refusing to overwrite submission.json")
    sel = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    recs = make_submission.build_submission(args.template, str(out), args.selection)
    build_sec = time.perf_counter() - t0
    make_submission.validate_submission(str(out), args.template)
    cost = retrieve_v2.spent_usd() - float(sel.get("spend_baseline_usd", 0.0))

    text = {c.chunk_id: c.text for c in get_chunks(sel["base"].get("parser", "docling"))}
    v2_ctx = {r["id"]: r["contexts"] for r in json.loads(V2_SUB.read_text(encoding="utf-8"))["results"]}
    v2_match = sum([text[i] for i in r["v2_ids"]] == v2_ctx.get(r["id"]) for r in recs)
    ev = eval_check(V2_SUB, out)

    slim = [{k: v for k, v in r.items() if k != "chunks"} for r in recs]
    (RESULTS / "v3_records.json").write_text(json.dumps(slim, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")
    write_report(recs, text, ev, v2_match, cost, build_sec, RESULTS / "v3_report.md")
    write_review(recs, text, RESULTS / "v3_review.html")
    U = [r for r in recs if r["uncertain"]]
    _log(f"[v3] |U|={len(U)} rank1_changed={sum(r['rank1_changed'] for r in recs)} "
         f"ranks25_changed={sum(r['ranks25_changed'] for r in recs)} v2_reproduced={v2_match}/{len(recs)} "
         f"eval v2={ev['v2']['mrr5']:.4f} v3={ev['v3']['mrr5']:.4f} moved={ev['moved']} "
         f"cost=${cost:.2f} build={build_sec:.0f}s")
    if ev["v3"]["mrr5"] < 1.0:
        _log("[v3] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
