"""v5 러너: selection_v5_wide.json으로 submission_v5_wide.json을 만들고 보고서·검토 페이지를 쓴다.

- 기존 제출 파일은 덮어쓰지 않는다(자기 tag 파일만 쓴다). 출력: submission_<tag>.json, results/<v5>_records.json,
  results/v5_report.md, results/v5_review.html.
- recall@20 / recall@40: 로컬 평가 문항 중 gold를 맞히는(공식 규칙 hit) 청크가 bge 후보 목록 상위 20 / 40 안에
  있는 비율. 참고로 v2/v3 후보(hybrid top-30 → bge) 상위 20(= v2 Opus가 본 목록)·30도 같이 쓴다.
- 비교 기준: submission_v4_safe_plus.json (1위 변화, 상위 5에 새로 들어온 문단, 로컬 평가 순위 이동).
- CLI: python -m pipeline.run_v5 [--selection results/selection_v5_wide.json] [--out submission_v5_wide.json]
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
from pipeline.score import evaluate, is_hit, score_question

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SELECTION = RESULTS / "selection_v5_wide.json"
EVAL = ROOT / "data" / "eval_v2.json"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _load_ctx(path: Path) -> dict[str, list[str]]:
    return {r["id"]: r["contexts"] for r in json.loads(path.read_text(encoding="utf-8"))["results"]}


def _ranks(items: list[dict], ctx: dict[str, list[str]]) -> dict[str, int]:
    out = {}
    for it in items:
        rr = score_question(it["golds"], ctx.get(it["id"], []))["rr5"]
        out[it["id"]] = round(1 / rr) if rr else 0
    return out


def recall_at(items: list[dict], lists: dict[str, list[str] | None], text: dict[str, str], n: int) -> tuple[float, list[str]]:
    """(gold-hit 청크가 lists[id][:n] 안에 있는 문항 비율, 없는 문항 id)."""
    miss, m = [], 0
    for it in items:
        ids = (lists.get(it["id"]) or [])[:n]
        if any(is_hit(g, text[c]) for c in ids for g in it["golds"]):
            m += 1
        else:
            miss.append(it["id"])
    return (m / len(items) if items else 0.0), miss


def compare(recs: list[dict], old: dict[str, list[str]], text: dict[str, str]) -> dict:
    r1 = [r for r in recs if r["contexts"][0] != old[r["id"]][0]]
    gained = [r for r in recs if any(c not in old[r["id"]] for c in r["contexts"])]
    outside = [r for r in recs if r["v3_pool_ids"] is not None and r["final_ids"][0] not in r["v3_pool_ids"]]
    gained_outside = [r for r in recs if r["v3_pool_ids"] is not None and
                      any(i not in r["v3_pool_ids"] and text[i] in r["contexts"] for i in r["final_ids"])]
    return {"rank1": r1, "gained": gained, "rank1_outside_v3_pool": outside, "gained_outside": gained_outside}


def eval_check(old: dict[str, list[str]], new: dict[str, list[str]]) -> dict:
    items = json.loads(EVAL.read_text(encoding="utf-8"))["items"]
    res = {n: evaluate([{"id": i["id"], "golds": i["golds"], "passages": s.get(i["id"], [])} for i in items])
           for n, s in (("old", old), ("new", new))}
    a, b = _ranks(items, old), _ranks(items, new)
    return {**res, "moved": {q: (a[q], b[q]) for q in a if a[q] != b[q]}, "n": len(items)}


def _short(t: str, n: int = 90) -> str:
    t = " ".join((t or "").split())
    return t if len(t) <= n else t[:n] + "…"


def _md(t: str) -> str:
    return t.replace("|", "\\|")


def write_report(recs, text, old_name, cmp, ev, rec_info, cost, build_sec, path: Path) -> None:
    win = [r for r in recs if r["window_q"]]
    L = ["# v5 report — wide candidate pool (bge top-40) + Opus re-pick", "",
         f"- Questions: {len(recs)}; baseline for comparisons: {old_name}",
         f"- Rank-1 changes vs baseline: **{len(cmp['rank1'])}**"
         + (f" ({', '.join(r['id'] for r in cmp['rank1'])})" if cmp["rank1"] else ""),
         f"- Questions whose top-5 gained a passage not in the baseline top-5 at all: **{len(cmp['gained'])}**",
         f"- Questions whose final top-5 holds a chunk outside the v3 candidate pool (hybrid top-30): "
         f"{len(cmp['gained_outside'])}; of which rank-1: {len(cmp['rank1_outside_v3_pool'])}"
         + (f" ({', '.join(r['id'] for r in cmp['rank1_outside_v3_pool'])})" if cmp["rank1_outside_v3_pool"] else ""),
         "- Window questions: " + ", ".join(f"{r['id']} {'kept v4' if r['window_kept'] else 'new result'}"
                                           for r in win),
         f"- LLM cost of this task (new calls): ${cost:.2f}; build time {build_sec:.0f}s", "",
         f"## Candidate recall on the local eval ({ev['n']} questions; gold-hit chunk in the list)", "",
         "| candidate list | recall | missing |", "|---|---|---|"]
    for name, (rc, miss) in rec_info.items():
        L.append(f"| {name} | {rc:.4f} | {', '.join(miss) or '-'} |")
    L += ["", "## Regression guard (data/eval_v2.json, official rule)", "",
          f"- {old_name}: MRR@5 {ev['old']['mrr5']:.4f} / Hit@1 {ev['old']['hit1']:.4f} / Hit@5 {ev['old']['hit5']:.4f}",
          f"- v5: MRR@5 {ev['new']['mrr5']:.4f} / Hit@1 {ev['new']['hit1']:.4f} / Hit@5 {ev['new']['hit5']:.4f}",
          "- Eval questions whose rank moved: " +
          (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["moved"].items()) if ev["moved"] else "none"), "",
          "## Rank-1 changes", ""]
    if cmp["rank1"]:
        L += ["| id | question | new top-1 id | bge rank | in v3 pool | old top-1 | new top-1 |",
              "|---|---|---|---|---|---|---|"]
        for r in cmp["rank1"]:
            pool = r["v3_pool_ids"] or []
            L.append(f"| {r['id']} | {_md(r['question'])} | `{r['final_ids'][0]}` | {r['rank1_bge_rank']} | "
                     f"{r['final_ids'][0] in pool} | {_md(_short(r['old_top1']))} | {_md(_short(r['contexts'][0]))} |")
    else:
        L.append("none")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_review(recs, cmp, old_name, path: Path) -> None:
    e = html.escape
    rows = []
    for r in cmp["rank1"]:
        pool = r["v3_pool_ids"] or []
        rows.append(f"""<section class="q"><h2>{e(r['id'])} — {e(r['question'])}</h2>
<p class="meta">contract: {e(str(r['contract']))} · new top-1 <code>{e(r['final_ids'][0])}</code> · bge rank
{r['rank1_bge_rank']} · in v3 pool: {r['final_ids'][0] in pool} · window question: {r['window_q']}</p>
<div class="pair"><div class="col"><h3>old top-1 ({e(old_name)})</h3><pre>{e(r['old_top1'])}</pre></div>
<div class="col"><h3>v5 top-1</h3><pre>{e(r['contexts'][0])}</pre></div></div></section>""")
    body = "\n".join(rows) or "<p>No rank-1 changes.</p>"
    path.write_text(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>v5 rank-1 review</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --card:#f5f5f7; --line:#ddd; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141414; --fg:#eee; --muted:#aaa; --card:#1f1f1f; --line:#333; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
.q {{ border-top:1px solid var(--line); padding:12px 0; }} h2 {{ font-size:17px; margin:0 0 4px; }}
h3 {{ font-size:14px; margin:0 0 6px; }} .meta {{ color:var(--muted); font-size:13px; margin:0 0 8px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }} @media (max-width:700px) {{ .pair {{ grid-template-columns:1fr; }} }}
.col {{ background:var(--card); border-radius:8px; padding:10px; min-width:0; }}
pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font:13px/1.5 ui-monospace, monospace; }}
</style></head><body><h1>v5 rank-1 changes ({len(cmp['rank1'])})</h1>
<p class="meta">Each section: question, the old top-1 passage from {e(old_name)} (left) and the v5 top-1 passage
(right). Judge which passage directly answers the question.</p>
{body}</body></html>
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
    tag = sel.get("tag", "v5_wide")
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
    old_name = sel.get("diff_against", "submission_v4_safe_plus.json")
    old = _load_ctx(ROOT / old_name)
    new = _load_ctx(out)
    for r in recs:
        r["old_top1"] = old[r["id"]][0]
    cmp = compare(recs, old, text)
    ev = eval_check(old, new)
    items = json.loads(EVAL.read_text(encoding="utf-8"))["items"]
    by = {r["id"]: r for r in recs}
    bge = {i: by[i]["bge_ids"] for i in by}
    v3pool = {i: by[i]["v3_pool_ids"] for i in by}
    rec_info = {"v5 bge top-20 (Fusion3+rewrites, pool 40)": recall_at(items, bge, text, 20),
                "v5 bge top-40 (shown to Opus)": recall_at(items, bge, text, 40),
                "v2/v3 bge top-20 (hybrid pool 30; v2 Opus list)": recall_at(items, v3pool, text, 20),
                "v2/v3 bge top-30 (v3 vote list)": recall_at(items, v3pool, text, 30)}
    (RESULTS / f"{tag}_records.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")
    write_report(recs, text, old_name, cmp, ev, rec_info, cost, build_sec, RESULTS / "v5_report.md")
    write_review(recs, cmp, old_name, RESULTS / "v5_review.html")
    _log(f"[v5] rank1_changed={[r['id'] for r in cmp['rank1']]} gained={len(cmp['gained'])} "
         f"rank1_outside_v3_pool={[r['id'] for r in cmp['rank1_outside_v3_pool']]} "
         f"recall={ {k: round(v[0], 4) for k, v in rec_info.items()} } "
         f"eval old={ev['old']['mrr5']:.4f} v5={ev['new']['mrr5']:.4f} moved={ev['moved']} "
         f"cost=${cost:.2f} build={build_sec:.0f}s")
    if ev["new"]["mrr5"] < 1.0:
        _log("[v5] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
