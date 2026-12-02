"""v7 러너: selection_v7_deliberate.json으로 submission_v7_deliberate.json을 만들고 보고서·검토 페이지를 쓴다.

- 기존 제출 파일은 덮어쓰지 않는다(자기 tag 파일만 쓴다). 출력: submission_<tag>.json, results/<tag>_records.json,
  results/v7_report.md, results/v7_review.html.
- 비교 기준: submission_v4_safe_plus.json. 바뀌지 않은 문항은 contexts가 기준과 같아야 한다(검사함).
- CLI: python -m pipeline.run_v7 [--selection results/selection_v7_deliberate.json] [--out submission_v7_deliberate.json]
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from pathlib import Path

from pipeline import make_submission, retrieve_v2
from pipeline.run_grid import get_chunks
from pipeline.run_v5 import _load_ctx, _md, _short, eval_check

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SELECTION = RESULTS / "selection_v7_deliberate.json"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _checks_line(run: dict, n: int = 3, width: int = 110) -> str:
    return " / ".join(f"{c.get('id')}: {_short(c.get('note', ''), width)}" for c in run["checks"][:n])


def write_report(recs, text, old_name, ev, cost, build_sec, path: Path) -> None:
    n = len(recs)
    agree = [r for r in recs if r["decision"] == "agree"]
    dis = [r for r in recs if r["decision"] not in ("agree",)]
    changed = [r for r in recs if r["changed"]]
    mism = [r["id"] for r in recs if not r.get("cands_match_v3", True)]
    L = ["# v7 report — deliberate re-pick (reason first, change rank 1 only on a 2-of-3 majority)", "",
         f"- Questions: {n}; baseline: {old_name}",
         f"- First-pass agreement (deliberate top-1 == current rank-1 chunk): **{len(agree)}/{n}** "
         f"({len(agree) / n:.1%})",
         f"- Disagreements (re-run with permuted order, seeds 1 and 2): **{len(dis)}**"
         + (f" ({', '.join(r['id'] for r in dis)})" if dis else ""),
         f"- Rank-1 changes (>= 2 of 3 runs on the same new chunk): **{len(changed)}**"
         + (f" ({', '.join(r['id'] for r in changed)})" if changed else ""),
         f"- Changes reverted by the eval guard: "
         + (", ".join(r["id"] for r in recs if r["decision"] == "eval_reverted") or "none"),
         f"- Candidate lists differing from v3_records bge top-20: {', '.join(mism) or 'none'}",
         f"- LLM cost of this task (new calls): ${cost:.2f}; build time {build_sec:.0f}s", "",
         "## Regression guard (data/eval_v2.json, official rule)", "",
         f"- {old_name}: MRR@5 {ev['old']['mrr5']:.4f} / Hit@1 {ev['old']['hit1']:.4f} / Hit@5 {ev['old']['hit5']:.4f}",
         f"- v7: MRR@5 {ev['new']['mrr5']:.4f} / Hit@1 {ev['new']['hit1']:.4f} / Hit@5 {ev['new']['hit5']:.4f}",
         "- Eval questions whose rank moved: " +
         (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["moved"].items()) if ev["moved"] else "none"),
         "- Eval questions among the changes: "
         + (", ".join(f"{r['id']} rr5 {r['eval_rr5'][0]:.2f}->{r['eval_rr5'][1]:.2f}"
                      for r in recs if r.get("eval_rr5")) or "none"), "",
         "## Disagreements", "",
         "| id | window q | current top-1 | run tops (seed 0, 1, 2) | decision |", "|---|---|---|---|---|"]
    for r in dis:
        L.append(f"| {r['id']} | {r.get('window_q')} | `{r['current_top1']}` | "
                 f"{', '.join(f'`{t}`' for t in r['tops'])} | {r['decision']} |")
    L += ["", "## Rank-1 changes", ""]
    if not changed:
        L.append("none")
    for r in changed:
        L += [f"### {r['id']} — {_md(r['question'])}", "",
              f"- contract: {r['contract']}; current `{r['current_top1']}` → new `{r['new_top1']}`; "
              f"window question: {r.get('window_q')}",
              f"- old top-1: {_md(_short(text.get(r['current_top1'], ''), 160))}",
              f"- new top-1: {_md(_short(r['contexts'][0], 160))}"]
        for run in r["runs"]:
            L.append(f"- seed {run['seed']} → `{run['top1']}`; ask: {_md(_short(run['ask'], 160))}; "
                     f"checks: {_md(_checks_line(run))}")
        L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_review(recs, text, old_name, path: Path) -> None:
    e = html.escape
    changed = [r for r in recs if r["changed"]]
    others = [r for r in recs if r["decision"] in ("keep_no_majority", "eval_reverted", "no_ranking")]

    def runs_html(r):
        out = []
        for run in r["runs"]:
            checks = "".join(f"<li><code>{e(str(c.get('id')))}</code> {e(str(c.get('note', '')))}</li>"
                             for c in run["checks"])
            out.append(f"""<div class="run"><p class="meta">seed {run['seed']} → top-1 <code>{e(str(run['top1']))}</code>
· ranking {e(', '.join(run['ranking']))}</p><p><b>target</b> {e(run['target'])}</p><p><b>ask</b> {e(run['ask'])}</p>
<ul>{checks}</ul></div>""")
        return "\n".join(out)

    def section(r, new_label):
        new_text = r["contexts"][0] if r["changed"] else text.get(r["tops"][0] or "", "")
        return f"""<section class="q"><h2>{e(r['id'])} — {e(r['question'])}</h2>
<p class="meta">contract: {e(str(r['contract']))} · current <code>{e(r['current_top1'])}</code> · run tops
{e(', '.join(str(t) for t in r['tops']))} · decision {e(r['decision'])} · window question: {r.get('window_q')}</p>
<div class="pair"><div class="col"><h3>old top-1 ({e(old_name)})</h3><pre>{e(r['old_top1'])}</pre></div>
<div class="col"><h3>{e(new_label)}</h3><pre>{e(new_text)}</pre></div></div>
<details open><summary>model reasoning</summary>{runs_html(r)}</details></section>"""

    body = "\n".join(section(r, "v7 top-1") for r in changed) or "<p>No rank-1 changes.</p>"
    rest = "\n".join(section(r, "first-pass deliberate top-1 (not adopted)") for r in others)
    path.write_text(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>v7 rank-1 review</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --card:#f5f5f7; --line:#ddd; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141414; --fg:#eee; --muted:#aaa; --card:#1f1f1f; --line:#333; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
.q {{ border-top:1px solid var(--line); padding:12px 0; }} h2 {{ font-size:17px; margin:0 0 4px; }}
h3 {{ font-size:14px; margin:0 0 6px; }} .meta {{ color:var(--muted); font-size:13px; margin:0 0 8px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }} @media (max-width:700px) {{ .pair {{ grid-template-columns:1fr; }} }}
.col, .run {{ background:var(--card); border-radius:8px; padding:10px; min-width:0; margin-top:8px; }}
.run p {{ margin:2px 0; }} .run ul {{ margin:4px 0; padding-left:20px; font-size:14px; }}
pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font:13px/1.5 ui-monospace, monospace; }}
</style></head><body><h1>v7 rank-1 changes ({len(changed)})</h1>
<p class="meta">Each section: question, the old top-1 passage from {e(old_name)} (left), the v7 top-1 passage (right)
and the model's reasoning for every run (target, ask, per-candidate checks). Judge which passage directly answers.</p>
{body}
<h1>Disagreements kept ({len(others)})</h1>
<p class="meta">The first deliberate run disagreed but no new chunk reached 2 of 3 runs (or the eval guard reverted it).</p>
{rest}</body></html>
""", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection", default=str(SELECTION))
    ap.add_argument("--template", default=str(make_submission.TEMPLATE))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    sel = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    if sel.get("disable_prompt_caching"):  # claude CLI 1h 캐시 쓰기(2배 단가)를 끈다; 응답 내용은 같다
        os.environ["DISABLE_PROMPT_CACHING"] = "1"
    tag = sel.get("tag", "v7_deliberate")
    out = Path(args.out) if args.out else ROOT / f"submission_{tag}.json"
    protected = [p for p in ROOT.glob("submission*.json") if p.name != f"submission_{tag}.json"]
    if any(out.resolve() == p.resolve() for p in protected):
        raise SystemExit(f"refusing to overwrite {out.name}")
    t0 = time.perf_counter()
    recs = make_submission.build_submission(args.template, str(out), args.selection)
    build_sec = time.perf_counter() - t0
    make_submission.validate_submission(str(out), args.template)
    cost = retrieve_v2.spent_usd() - float(sel.get("spend_baseline_usd", 0.0))

    text = {c.chunk_id: c.text for c in get_chunks(sel.get("parser", "docling"))}
    old_name = sel.get("base_submission", "submission_v4_safe_plus.json")
    old = _load_ctx(ROOT / old_name)
    new = _load_ctx(out)
    bad = [r["id"] for r in recs if not r["changed"] and new[r["id"]] != old[r["id"]]]
    if bad:
        raise SystemExit(f"unchanged questions differ from {old_name}: {bad}")
    for r in recs:
        r["old_top1"] = old[r["id"]][0]
    ev = eval_check(old, new)
    (RESULTS / f"{tag}_records.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")
    write_report(recs, text, old_name, ev, cost, build_sec, RESULTS / "v7_report.md")
    write_review(recs, text, old_name, RESULTS / "v7_review.html")
    agree = sum(r["decision"] == "agree" for r in recs)
    _log(f"[v7] agree={agree}/{len(recs)} disagree={[r['id'] for r in recs if r['decision'] != 'agree']} "
         f"changed={[r['id'] for r in recs if r['changed']]} eval old={ev['old']['mrr5']:.4f} "
         f"v7={ev['new']['mrr5']:.4f} moved={ev['moved']} cost=${cost:.2f} build={build_sec:.0f}s")
    if ev["new"]["mrr5"] < 1.0:
        _log("[v7] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
