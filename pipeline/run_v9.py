"""v9 러너: docling이 빠뜨린 원문으로 패치 문단을 만들고 submission_v9_patch.json을 쓴다.

기준: submission_v8_unescaped.json. 바뀌지 않는 문항은 기준과 바이트까지 같다(문항 객체를 그대로 쓴다).
출력: submission_v9_patch.json, results/v9_patch_records.json, results/v9_report.md, results/v9_review.html.
CLI: python -m pipeline.run_v9 [--dry]   (--dry: 조각·패치·후보 쌍까지만 계산하고 LLM은 부르지 않는다)
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pipeline import make_submission, patch_v9, retrieve_v2
from pipeline.chunk import Chunk
from pipeline.evalset import question_contract
from pipeline.parse import page_contract_names
from pipeline.retrieve import RERANK_MODEL, HybridRRF, _top
from pipeline.run_grid import PDF, RerankCache, contract_names, get_chunks
from pipeline.run_v5 import _md, _short, eval_check
from pipeline.score import coverage, score_question

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BASE = ROOT / "submission_v8_unescaped.json"
OUT = ROOT / "submission_v9_patch.json"
EVAL = ROOT / "data" / "eval_v2.json"
SPEND_ALLOW = 8.0


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------- 1·2. 조각 · 패치 ----------

def find_segments(chunks: list[Chunk]) -> tuple[list[dict], dict]:
    import pymupdf

    names = page_contract_names(str(PDF))
    cn = {patch_v9.norm(v) for v in names.values()}
    big = "".join(patch_v9.norm(c.text) for c in chunks)
    segs, pages, stats = [], {}, {"missing_lines": 0, "missing_body_lines": 0}
    with pymupdf.open(PDF) as doc:
        for i in range(doc.page_count):
            pages[i + 1] = doc[i].get_text().split("\n")
    for p, lines in pages.items():
        flags = patch_v9.missing_flags(lines, big)
        stats["missing_lines"] += sum(f is True for f in flags)
        stats["missing_body_lines"] += sum(f is True and patch_v9.line_kind(l, cn) is None
                                           for l, f in zip(lines, flags))
        segs += patch_v9.group_segments(p, lines, flags, contract_norms=cn)
    for s in segs:
        s["contract"] = names[s["page"]]
        s["window"] = patch_v9.patch_window(pages[s["page"]], s, pages.get(s["page"] + 1), contract_norms=cn)
        assert patch_v9.norm(s["text"]) in patch_v9.norm(s["window"]) or len(s["window"]) == patch_v9.LIMIT
        s["id"] = f"patch-p{s['page']}-l{s['start']}"
    return segs, stats


def patch_chunks(segs: list[dict]) -> list[Chunk]:
    return [Chunk(s["id"], s["window"], s["page"], s["contract"], "", "") for s in segs]


# ---------- 3. 후보 쌍 ----------

def candidate_pairs(items: list[dict], base: dict[str, list[str]], patches: list[Chunk], names: list[str],
                    log=_log) -> list[dict]:
    rrf = HybridRRF(patches)
    rc = RerankCache(RERANK_MODEL)
    out = []
    for n, it in enumerate(items, 1):
        q, qid = it["question"], it["id"]
        contract = question_contract(q, names)
        allowed = {p.chunk_id for p in patch_v9.filter_by_contract(patches, contract)}
        order = [patches[i] for i in _top(rrf.scores(q), len(patches)) if patches[i].chunk_id in allowed]
        top = order[:patch_v9.PRESELECT]
        cur = Chunk(f"v8top1:{qid}", base[qid][0], 0, None, "", "")
        sc, _ = rc.score(q, [cur] + top)
        cur_bge = float(sc[0])
        cands = [{"patch_id": p.chunk_id, "bge": float(s), "overlap": coverage(q, p.text)}
                 for p, s in zip(top, sc[1:])]
        for c in cands:
            c["keep"] = patch_v9.keep_pair(c["bge"], cur_bge, c["overlap"])
        kept = sorted([c for c in cands if c["keep"]], key=lambda c: -c["bge"])
        out.append({"id": qid, "question": q, "contract": contract, "current_bge": cur_bge, "preselect": cands,
                    "pair": kept[0] if kept else None})
        if n % 50 == 0:
            log(f"[v9] candidates {n}/{len(items)}")
    return out


# ---------- 4·5. 판정 · 결정 ----------

def run_judges(recs: list[dict], ptext: dict[str, str], base: dict[str, list[str]], workers: int = 6, log=_log):
    jobs = [(r, pf) for r in recs if r["pair"] for pf in (True, False)]
    todo = [j for j in jobs if not patch_v9.is_cached(j[0]["question"], ptext[j[0]["pair"]["patch_id"]],
                                                      base[j[0]["id"]][0], j[1])]
    est = patch_v9.EST_JUDGE_USD * len(todo)
    log(f"[v9] judge: {len(jobs)} calls, {len(todo)} uncached, est ${est:.2f}; spent {retrieve_v2.spent_usd():.2f} "
        f"/ cap {retrieve_v2.SPEND_CAP_USD:.2f}")
    if retrieve_v2.spent_usd() + est > retrieve_v2.SPEND_CAP_USD:
        raise retrieve_v2.BudgetExceeded(f"v9 judge would exceed cap (est {est:.2f})")

    def one(job):
        r, pf = job
        return patch_v9.judge(r["question"], ptext[r["pair"]["patch_id"]], base[r["id"]][0], pf)

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, jobs))
    by = {}
    for (r, pf), v in zip(jobs, res):
        by.setdefault(r["id"], {})[pf] = v
    for r in recs:
        if r["pair"]:
            runs = [by[r["id"]][True], by[r["id"]][False]]
            r["runs"] = runs
            r["verdicts"] = [x["verdict"] for x in runs]
            r["action"] = patch_v9.action_for(r["verdicts"])
        else:
            r["runs"], r["verdicts"], r["action"] = [], [], None


def apply(recs, base_data: dict, ptext: dict[str, str], eval_items: list[dict]) -> dict:
    golds = {e["id"]: e["golds"] for e in eval_items}
    out = {"results": []}
    by = {r["id"]: r for r in recs}
    for row in base_data["results"]:
        r = by[row["id"]]
        r["eval_q"] = row["id"] in golds
        if r["action"] is None:
            out["results"].append(row)
            continue
        new = patch_v9.build_contexts(row["contexts"], ptext[r["pair"]["patch_id"]], r["action"])
        if row["id"] in golds:
            a = score_question(golds[row["id"]], row["contexts"])["rr5"]
            b = score_question(golds[row["id"]], new)["rr5"]
            r["eval_rr5"] = (a, b)
            if b < a:
                r["action_reverted"], r["action"] = r["action"], None
                out["results"].append(row)
                continue
        out["results"].append({**row, "contexts": new})
    return out


# ---------- 6. 보고서 ----------

def write_report(stats, segs, recs, ptext, base, ev, cost, path: Path) -> None:
    kept = [r for r in recs if r["pair"]]
    vc: dict[str, int] = {}
    for r in kept:
        k = "/".join(r["verdicts"])
        vc[k] = vc.get(k, 0) + 1
    ch = [r for r in recs if r["action"]]
    L = ["# v9 report — patch passages from text docling dropped", "",
         f"- Baseline: {BASE.name}; output: {OUT.name}",
         f"- Raw PyMuPDF lines (>= {patch_v9.MIN_LINE} normalised chars) missing from docling chunks: "
         f"{stats['missing_lines']} (body lines after footer/TOC/관/article-title filter: {stats['missing_body_lines']})",
         f"- Missing body segments (>= {patch_v9.MIN_SEGMENT} normalised chars): **{len(segs)}**",
         f"- Kept (question, patch) pairs: **{len(kept)}** (logit(bge) >= logit(current rank-1 bge) - {patch_v9.BGE_MARGIN}; "
         "bge-reranker scores are sigmoid probabilities, so the 1.0 margin is applied in logit space; "
         f"or question-bigram overlap >= {patch_v9.OVERLAP_MIN}, among BM25+e5 top-{patch_v9.PRESELECT})",
         "- Judge verdicts (patch-first run / current-first run): "
         + ", ".join(f"{k}: {v}" for k, v in sorted(vc.items(), key=lambda x: -x[1])),
         f"- Rank-1 insertions: **{sum(r['action'] == 'rank1' for r in ch)}**; rank-2 insertions: "
         f"**{sum(r['action'] == 'rank2' for r in ch)}**",
         "- Eval-guard reverts: " + (", ".join(r["id"] for r in recs if r.get("action_reverted")) or "none"),
         f"- LLM cost of this task (new calls): ${cost:.2f}", "",
         "## Regression guard (data/eval_v2.json)", "",
         f"- {BASE.name}: MRR@5 {ev['old']['mrr5']:.4f} / Hit@1 {ev['old']['hit1']:.4f} / Hit@5 {ev['old']['hit5']:.4f}",
         f"- v9: MRR@5 {ev['new']['mrr5']:.4f} / Hit@1 {ev['new']['hit1']:.4f} / Hit@5 {ev['new']['hit5']:.4f}",
         "- Eval questions touched: " + (", ".join(f"{r['id']} rr5 {r['eval_rr5'][0]:.2f}->{r['eval_rr5'][1]:.2f}"
                                                  for r in recs if r.get("eval_rr5")) or "none"),
         "- Eval questions whose rank moved: "
         + (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["moved"].items()) if ev["moved"] else "none"), "",
         "## Changed questions", ""]
    if not ch:
        L.append("none")
    for r in ch:
        L += [f"### {r['id']} ({r['action']}) — {_md(r['question'])}", "",
              f"- patch `{r['pair']['patch_id']}` bge {r['pair']['bge']:.2f} vs current {r['current_bge']:.2f}; "
              f"overlap {r['pair']['overlap']:.2f}",
              f"- patch: {_md(_short(ptext[r['pair']['patch_id']], 220))}",
              f"- old rank-1: {_md(_short(base[r['id']][0], 220))}"]
        for run in r["runs"]:
            L.append(f"- {'patch-first' if run['patch_first'] else 'current-first'}: {run['verdict']} — "
                     f"{_md(_short(run['reason'], 200))}")
        L.append("")
    L += ["## Kept pairs and verdicts", "", "| id | patch | bge patch / current | overlap | verdicts | action |",
          "|---|---|---|---|---|---|"]
    for r in kept:
        L.append(f"| {r['id']} | `{r['pair']['patch_id']}` | {r['pair']['bge']:.2f} / {r['current_bge']:.2f} | "
                 f"{r['pair']['overlap']:.2f} | {'/'.join(r['verdicts'])} | {r['action'] or r.get('action_reverted') or '-'} |")
    L += ["", "## Missing segments", ""]
    for s in segs:
        L += [f"- `{s['id']}` p{s['page']} lines {s['start']}–{s['end']} ({_md(s['contract'])}): "
              f"{_md(_short(s['text'], 200))}"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_review(recs, ptext, base, path: Path) -> None:
    e = html.escape
    ch = [r for r in recs if r["action"]]
    other = [r for r in recs if r["pair"] and not r["action"]]

    def sec(r):
        runs = "".join(f"<li><b>{'patch-first' if x['patch_first'] else 'current-first'}</b> → {e(x['verdict'])}: "
                       f"{e(x['reason'])}</li>" for x in r["runs"])
        return f"""<section class="q"><h2>{e(r['id'])} — {e(r['question'])}</h2>
<p class="meta">action {e(str(r['action'] or r.get('action_reverted') or 'none'))} · patch <code>{e(r['pair']['patch_id'])}</code>
· bge {r['pair']['bge']:.2f} vs current {r['current_bge']:.2f} · overlap {r['pair']['overlap']:.2f}
· contract {e(str(r['contract']))}</p>
<div class="pair"><div class="col"><h3>patch</h3><pre>{e(ptext[r['pair']['patch_id']])}</pre></div>
<div class="col"><h3>old rank-1 ({e(BASE.name)})</h3><pre>{e(base[r['id']][0])}</pre></div></div>
<ul class="runs">{runs}</ul></section>"""

    path.write_text(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>v9 patch review</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --card:#f5f5f7; --line:#ddd; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141414; --fg:#eee; --muted:#aaa; --card:#1f1f1f; --line:#333; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
.q {{ border-top:1px solid var(--line); padding:12px 0; }} h2 {{ font-size:17px; margin:0 0 4px; }}
h3 {{ font-size:14px; margin:0 0 6px; }} .meta {{ color:var(--muted); font-size:13px; margin:0 0 8px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }} @media (max-width:700px) {{ .pair {{ grid-template-columns:1fr; }} }}
.col {{ background:var(--card); border-radius:8px; padding:10px; min-width:0; }} .runs {{ font-size:14px; }}
pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font:13px/1.5 ui-monospace, monospace; }}
</style></head><body><h1>v9 changes ({len(ch)})</h1>
<p class="meta">Patch passage (raw PyMuPDF text docling dropped) vs the old rank-1 passage, with both judge runs.</p>
{''.join(sec(r) for r in ch) or '<p>No changes.</p>'}
<h1>Kept pairs not changed ({len(other)})</h1>
{''.join(sec(r) for r in other)}</body></html>
""", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    os.environ["DISABLE_PROMPT_CACHING"] = "1"
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT.name}")
    baseline = retrieve_v2.spent_usd()
    retrieve_v2.SPEND_CAP_USD = baseline + SPEND_ALLOW
    t0 = time.perf_counter()
    chunks = get_chunks("docling")
    segs, stats = find_segments(chunks)
    _log(f"[v9] missing lines {stats}; segments {len(segs)}")
    patches = patch_chunks(segs)
    ptext = {p.chunk_id: p.text for p in patches}
    base_data = json.loads(BASE.read_text(encoding="utf-8"))
    base = {r["id"]: r["contexts"] for r in base_data["results"]}
    items = [{"id": r["id"], "question": r["question"]} for r in base_data["results"]]
    recs = candidate_pairs(items, base, patches, contract_names(chunks))
    kept = [r for r in recs if r["pair"]]
    _log(f"[v9] kept pairs {len(kept)} ({time.perf_counter() - t0:.0f}s)")
    if args.dry:
        dump = {"stats": stats, "segments": segs, "pairs": [{k: r[k] for k in ("id", "question", "contract",
                                                                              "current_bge", "pair")} for r in kept]}
        (RESULTS / "v9_dry.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
        print("DRY")
        return
    run_judges(recs, ptext, base, workers=args.workers)
    eval_items = json.loads(EVAL.read_text(encoding="utf-8"))["items"]
    new_data = apply(recs, base_data, ptext, eval_items)
    OUT.write_text(json.dumps(new_data, ensure_ascii=False, indent=1), encoding="utf-8")  # 기준 파일처럼 끝 줄바꿈 없음
    make_submission.validate_submission(str(OUT), str(make_submission.TEMPLATE))
    new = {r["id"]: r["contexts"] for r in new_data["results"]}
    bad = [r["id"] for r in recs if not r["action"] and new[r["id"]] != base[r["id"]]]
    if bad:
        raise SystemExit(f"unchanged questions differ: {bad}")
    ev = eval_check(base, new)
    cost = retrieve_v2.spent_usd() - baseline
    (RESULTS / "v9_patch_records.json").write_text(
        json.dumps({"stats": stats, "segments": segs, "records": recs}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    write_report(stats, segs, recs, ptext, base, ev, cost, RESULTS / "v9_report.md")
    write_review(recs, ptext, base, RESULTS / "v9_review.html")
    _log(f"[v9] changed rank1={[r['id'] for r in recs if r['action'] == 'rank1']} "
         f"rank2={[r['id'] for r in recs if r['action'] == 'rank2']} eval {ev['old']['mrr5']:.4f}->"
         f"{ev['new']['mrr5']:.4f} cost ${cost:.2f}")
    if ev["new"]["mrr5"] < 1.0:
        _log("[v9] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
