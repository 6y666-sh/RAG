"""v4 러너: selection_v4.json으로 submission_v4.json을 만들고 진단·보고서·검토 페이지·회귀 점검을 쓴다.

- submission.json, submission_v3.json은 건드리지 않는다. 출력: submission_v4.json, results/v4_records.json,
  results/v4_report.md, results/v4_review.html.
- 라벨 없는 진단: coverage(quote, v3 1위 앞 500자) < 0.7 이면서 coverage(quote, 창) >= 0.7 인 문항(잠재 구제).
- 회귀 점검: data/eval_v2.json 문항의 v3/v4 순위(공식 규칙)와 1위 gold 커버리지 하락. v4 MRR@5 < 1.000 이면 실패 표시.
- safe 변형: --selection results/selection_v4_safe.json ({"mode": "safe"}) → submission_v4_safe.json,
  results/v4_safe_*.json/md/html. 구제 문항만 바꾸고 나머지는 v3 contexts 그대로(캐시된 인용만 씀).
  selection의 "tag"(출력 이름), "rescue_rules"([[old_lt, win_ge], ...]), "diff_against"(비교 제출 파일)로
  safe-plus 등 다른 변형을 만든다.
- CLI: python -m pipeline.run_v4 [--selection results/selection_v4.json] [--out submission_v4.json]
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
from collections import Counter
from pathlib import Path

from pipeline import make_submission, retrieve_v2
from pipeline.run_grid import get_chunks
from pipeline.score import PASSAGE_CHARS, coverage, evaluate, score_question

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SELECTION = RESULTS / "selection_v4.json"
OUT = ROOT / "submission_v4.json"
V3_SUB = ROOT / "submission_v3.json"
PROTECTED = (ROOT / "submission.json", V3_SUB)
EVAL = ROOT / "data" / "eval_v2.json"
HIT = 0.7


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _ranks(items: list[dict], ctx: dict[str, list[str]]) -> dict[str, int]:
    out = {}
    for it in items:
        rr = score_question(it["golds"], ctx.get(it["id"], []))["rr5"]
        out[it["id"]] = round(1 / rr) if rr else 0
    return out


def _top1_cov(golds: list[str], ctx: list[str]) -> float:
    return max(coverage(g, ctx[0][:PASSAGE_CHARS]) for g in golds) if ctx else 0.0


def eval_check(v3_path: Path, v4_path: Path) -> dict:
    items = json.loads(EVAL.read_text(encoding="utf-8"))["items"]
    subs = {n: {r["id"]: r["contexts"] for r in json.loads(p.read_text(encoding="utf-8"))["results"]}
            for n, p in (("v3", v3_path), ("v4", v4_path))}
    res = {n: evaluate([{"id": i["id"], "golds": i["golds"], "passages": s.get(i["id"], [])} for i in items])
           for n, s in subs.items()}
    r3, r4 = _ranks(items, subs["v3"]), _ranks(items, subs["v4"])
    moved = {q: (r3[q], r4[q]) for q in r3 if r3[q] != r4[q]}
    drops = {}
    for it in items:
        a = _top1_cov(it["golds"], subs["v3"].get(it["id"], []))
        b = _top1_cov(it["golds"], subs["v4"].get(it["id"], []))
        if b < a - 1e-9:
            drops[it["id"]] = (round(a, 3), round(b, 3))
    return {"v3": res["v3"], "v4": res["v4"], "moved": moved, "drops": drops, "n": len(items)}


def rescues(recs: list[dict]) -> list[dict]:
    return [r for r in recs if r["status"] == "ok" and r["cov_quote_old"] is not None
            and r["cov_quote_old"] < HIT and r["cov_quote_win"] >= HIT]


def _short(t: str, n: int = 90) -> str:
    t = " ".join((t or "").split())
    return t if len(t) <= n else t[:n] + "…"


def _md(t: str) -> str:
    return t.replace("|", "\\|")


def write_report(recs: list[dict], text: dict[str, str], ev: dict, cost: float, build_sec: float,
                 path: Path) -> None:
    st = Counter(r["status"] for r in recs)
    changed = [r for r in recs if r["changed"]]
    lost = [r for r in changed if not r["old_rank1_dup"]]
    resc = rescues(recs)
    not_in_r1 = [r for r in recs if not r["answer_in_rank1"]]
    cross = [r for r in recs if r["status"] == "ok" and r["v3_ids"][0] not in r["source_ids"]]
    win_lt = [r for r in recs if r["status"] == "ok" and r["cov_quote_win"] < HIT]
    L = ["# v4 report — answer-centred rank-1 window", "",
         f"- Questions: {len(recs)}; window status: " + ", ".join(f"{k} {v}" for k, v in st.most_common()),
         f"- Quote-not-found / fallback to v3 rank-1 chunk: {len(recs) - st.get('ok', 0)}"
         + (f" ({', '.join(r['id'] + ':' + r['status'] for r in recs if r['status'] != 'ok')})"
            if st.get("ok", 0) < len(recs) else ""),
         f"- Rank-1 text changed materially (coverage(window, old chunk) < 0.9): {len(changed)}",
         f"  - of which the old rank-1 chunk is not a near-duplicate of the window (old chunk dropped from top-5): "
         f"{len(lost)}" + (f" ({', '.join(r['id'] for r in lost)})" if lost else ""),
         f"- Questions whose ranks 2–5 changed: {sum(r['ranks25_changed'] for r in recs)}",
         f"- LLM says answer not in v3 rank-1 chunk: {len(not_in_r1)}"
         + (f" ({', '.join(r['id'] for r in not_in_r1)})" if not_in_r1 else ""),
         f"- Quote sourced only from neighbour chunks (rank-1 id not in source_ids): {len(cross)}",
         f"- Windows whose quote coverage < 0.7 (should be 0): {len(win_lt)}",
         f"- LLM cost of this task (new calls): ${cost:.2f}; build time {build_sec:.0f}s", "",
         "## Label-free diagnostic: potential rescues", "",
         f"coverage(quote, v3 rank-1 first 500 chars) < 0.7 but coverage(quote, window) >= 0.7: **{len(resc)}**", ""]
    if resc:
        L += ["| id | question | cov old | cov window | quote |", "|---|---|---|---|---|"]
        for r in resc:
            L.append(f"| {r['id']} | {_md(r['question'])} | {r['cov_quote_old']:.2f} | {r['cov_quote_win']:.2f} | "
                     f"{_md(_short(r['quote'], 120))} |")
        L += ["", "Old chunk vs new window for each rescue:", ""]
        for r in resc:
            L += [f"### {r['id']} — {r['question']}", "", f"Quote: {r['quote']}", "",
                  f"Old v3 rank-1 `{r['v3_ids'][0]}`:", "", "```", text[r["v3_ids"][0]], "```", "",
                  "New window:", "", "```", r["window"], "```", ""]
    if any("boundary_candidate" in r for r in recs):
        bc = [r for r in recs if r.get("boundary_candidate")]
        yes = [r for r in bc if r["boundary_verdict"] and r["boundary_verdict"]["needs_outside"]]
        L += ["## Boundary diagnostic (answer unit vs v3 rank-1 chunk)", "",
              f"- Answer units computed: {sum(r.get('answer_unit') is not None for r in recs)}; candidates "
              f"(coverage(unit, old first 500) < threshold): {len(bc)}; LLM needs_outside=yes: {len(yes)}"
              + (f" ({', '.join(r['id'] for r in yes)})" if yes else ""),
              f"- Added to the window set by the boundary rule (not already rescues): "
              f"{', '.join(r['id'] for r in recs if r.get('boundary_add')) or 'none'}", ""]
        if bc:
            L += ["| id | cov(unit, old) | cov(unit, window) | already rescue | LLM | why | answer unit |",
                  "|---|---|---|---|---|---|---|"]
            for r in bc:
                v = r["boundary_verdict"] or {}
                L.append(f"| {r['id']} | {r['cov_unit_old']:.2f} | "
                         f"{'-' if r['cov_unit_win'] is None else format(r['cov_unit_win'], '.2f')} | "
                         f"{not r.get('boundary_add') and r['rescue']} | {'yes' if v.get('needs_outside') else 'no'} | "
                         f"{_md(_short(v.get('why', ''), 160))} | {_md(_short(r['answer_unit'], 160))} |")
            L.append("")
    L += ["## Regression guard (data/eval_v2.json, official rule)", "",
          f"- v3 MRR@5 {ev['v3']['mrr5']:.4f} / Hit@1 {ev['v3']['hit1']:.4f} / Hit@5 {ev['v3']['hit5']:.4f}",
          f"- v4 MRR@5 {ev['v4']['mrr5']:.4f} / Hit@1 {ev['v4']['hit1']:.4f} / Hit@5 {ev['v4']['hit5']:.4f}",
          "- Eval questions whose rank moved: " +
          (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["moved"].items()) if ev["moved"] else "none"),
          "- Eval questions whose rank-1 gold coverage dropped: " +
          (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["drops"].items()) if ev["drops"] else "none"), "",
          "## All materially changed rank-1 passages", ""]
    if changed:
        L += ["| id | status | cov(window, old) | cov quote old→window | old top-1 | window |", "|---|---|---|---|---|---|"]
        for r in changed:
            L.append(f"| {r['id']} | {r['status']} | {r['cov_win_by_old']:.2f} | {r['cov_quote_old']:.2f}→"
                     f"{r['cov_quote_win']:.2f} | `{r['v3_ids'][0]}` {_md(_short(text[r['v3_ids'][0]]))} | "
                     f"{_md(_short(r['window']))} |")
    else:
        L.append("none")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_review(recs: list[dict], text: dict[str, str], path: Path) -> None:
    changed = [r for r in recs if r["changed"]]
    resc = {r["id"] for r in rescues(recs)}
    e = html.escape
    rows = []
    for r in changed:
        a = r["v3_ids"][0]
        tag = ' <span class="tag">potential rescue</span>' if r["id"] in resc else ""
        lost = "" if r["old_rank1_dup"] else ' · <b>old chunk dropped from top-5</b>'
        rows.append(f"""<section class="q"><h2>{e(r['id'])} — {e(r['question'])}{tag}</h2>
<p class="meta">contract: {e(str(r['contract']))} · coverage(window, old) {r['cov_win_by_old']:.2f} ·
quote coverage old {r['cov_quote_old']:.2f} → window {r['cov_quote_win']:.2f} · answer in rank-1: {r['answer_in_rank1']}
· sources: {e(', '.join(r['source_ids']))}{lost}</p>
<p class="quote"><b>Quote:</b> {e(r['quote'])}</p>
<div class="pair"><div class="col"><h3>v3 top-1 <code>{e(a)}</code></h3><pre>{e(text[a])}</pre></div>
<div class="col"><h3>v4 window ({len(r['window'])} chars)</h3><pre>{e(r['window'])}</pre></div></div></section>""")
    body = "\n".join(rows) or "<p>No material rank-1 changes.</p>"
    path.write_text(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>v4 window review</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --card:#f5f5f7; --line:#ddd; --accent:#0a6; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141414; --fg:#eee; --muted:#aaa; --card:#1f1f1f; --line:#333; --accent:#3c9; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
.q {{ border-top:1px solid var(--line); padding:12px 0; }} h2 {{ font-size:17px; margin:0 0 4px; }}
h3 {{ font-size:14px; margin:0 0 6px; }} .meta {{ color:var(--muted); font-size:13px; margin:0 0 8px; }}
.quote {{ font-size:14px; margin:0 0 8px; }} .tag {{ color:var(--accent); font-size:13px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }} @media (max-width:700px) {{ .pair {{ grid-template-columns:1fr; }} }}
.col {{ background:var(--card); border-radius:8px; padding:10px; min-width:0; }}
pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font:13px/1.5 ui-monospace, monospace; }}
</style></head><body><h1>v4 rank-1 window changes ({len(changed)})</h1>
<p class="meta">Each section: question, the LLM quote, the v3 top-1 chunk (left) and the v4 answer-centred window
(right). Shown when coverage(window, old chunk) &lt; 0.9. Judge whether the window holds the full answer.</p>
{body}</body></html>
""", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection", default=str(SELECTION))
    ap.add_argument("--template", default=str(make_submission.TEMPLATE))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    sel = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    safe = sel.get("mode") == "safe"
    tag = sel.get("tag") or ("v4_safe" if safe else "v4")
    out = Path(args.out) if args.out else (ROOT / f"submission_{tag}.json" if safe else OUT)
    # 다른 변형의 제출 파일은 덮어쓰지 않는다(자기 tag 파일만 쓴다).
    protected = PROTECTED + tuple(p for p in ROOT.glob("submission_v4*.json") if p.name != f"submission_{tag}.json")
    if any(out.resolve() == p.resolve() for p in protected):
        raise SystemExit(f"refusing to overwrite {out.name}")
    t0 = time.perf_counter()
    recs = make_submission.build_submission(args.template, str(out), args.selection)
    build_sec = time.perf_counter() - t0
    make_submission.validate_submission(str(out), args.template)
    cost = retrieve_v2.spent_usd() - float(sel.get("spend_baseline_usd", 0.0))

    text = {c.chunk_id: c.text for c in get_chunks(sel.get("parser", "docling"))}
    ev = eval_check(V3_SUB, out)
    (RESULTS / f"{tag}_records.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")
    write_report(recs, text, ev, cost, build_sec, RESULTS / f"{tag}_report.md")
    write_review(recs, text, RESULTS / f"{tag}_review.html")
    if safe:
        ref_path = ROOT / sel.get("diff_against", V3_SUB.name)
        v3 = {r["id"]: r["contexts"] for r in json.loads(ref_path.read_text(encoding="utf-8"))["results"]}
        diff = [r for r in recs if r["contexts"] != v3[r["id"]]]
        _log(f"[{tag}] changed vs {ref_path.name}: {[r['id'] for r in diff]} "
             f"(rescues: {[r['id'] for r in recs if r['rescue']]})")
        for r in diff:
            _log(f"[{tag}] {r['id']} {r['question']}")
            for j, (a, b) in enumerate(zip(v3[r["id"]], r["contexts"]), 1):
                _log(f"  {j} old: {_short(a, 80)}\n    new: {_short(b, 80)}")
    st = Counter(r["status"] for r in recs)
    _log(f"[{tag}] status={dict(st)} changed={sum(r['changed'] for r in recs)} rescues={len(rescues(recs))} "
         f"eval v3={ev['v3']['mrr5']:.4f} v4={ev['v4']['mrr5']:.4f} moved={ev['moved']} drops={ev['drops']} "
         f"cost=${cost:.2f} build={build_sec:.0f}s")
    if ev["v4"]["mrr5"] < 1.0:
        _log("[v4] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
