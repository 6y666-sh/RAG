"""v10 러너: 답 포함 여부 판정 → 플래그 문항만 넓은 재검색 → submission_v10_answerable.json.

기준: submission_v9_patch.json. 바뀌지 않는 문항은 기준과 바이트까지 같다(문항 객체를 그대로 쓴다).
출력: submission_v10_answerable.json, results/v10_answerable_records.json, results/v10_report.md,
      results/v10_review.html.
CLI: python -m pipeline.run_v10 [--stage check|dry|full]
     check: 1단계 판정만(플래그 집계), dry: 넓은 후보까지 만들고 고르기 비용만 추정, full: 전체.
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

from pipeline import answerable_v10 as av, make_submission, patch_v9, retrieve_v2
from pipeline.chunk import Chunk
from pipeline.evalset import question_contract
from pipeline.parse import page_contract_names
from pipeline.retrieve import BM25, _top
from pipeline.retrieve_v2 import positive_ranked, rrf_fuse
from pipeline.run_grid import PDF, _same_contract, contract_names, get_chunks
from pipeline.run_v5 import _md, _short, eval_check
from pipeline.score import score_question

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BASE = ROOT / "submission_v9_patch.json"
OUT = ROOT / "submission_v10_answerable.json"
EVAL = ROOT / "data" / "eval_v2.json"
RECORDS = RESULTS / "v10_answerable_records.json"
SPEND_ALLOW = 15.0
BM25_DEPTH = 200


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _par(fn, jobs, workers):
    with ThreadPoolExecutor(max(1, workers)) as ex:
        return list(ex.map(fn, jobs))


def _guard(est: float, stage: str) -> None:
    sp, cap = retrieve_v2.spent_usd(), retrieve_v2.SPEND_CAP_USD
    _log(f"[v10] {stage}: est ${est:.2f}; spent {sp:.2f} / cap {cap:.2f}")
    if sp + est > cap:
        raise retrieve_v2.BudgetExceeded(f"v10 {stage} would exceed cap: {sp:.2f} + {est:.2f} > {cap:.2f}")


# ---------- 1·2. 판정 · 플래그 ----------

def run_checks(items: list[dict], base: dict[str, list[str]], workers: int) -> dict[str, dict]:
    todo = [it for it in items if not av.check_cached(it["question"], base[it["id"]])]
    _guard(sum(av.check_est_usd(it["question"], base[it["id"]]) for it in todo),
           f"answerability check ({len(items)} calls, {len(todo)} uncached)")
    res = _par(lambda it: av.check(it["question"], base[it["id"]]), items, workers)
    out = {}
    for it, r in zip(items, res):
        r["flags"] = av.flag_categories(r)
        out[it["id"]] = r
    return out


# ---------- 3. 넓은 후보 ----------

class WideSearch:
    def __init__(self):
        import pymupdf

        chunks = get_chunks("docling")
        self.names = contract_names(chunks)
        self.chunks = [Chunk(c.chunk_id, html.unescape(c.text), c.page, c.contract, c.article, c.clause)
                       for c in chunks]
        self.bm25 = BM25(self.chunks)
        self.page_names = page_contract_names(str(PDF))
        cn = {patch_v9.norm(v) for v in self.page_names.values()}
        with pymupdf.open(PDF) as doc:
            raw = {i + 1: doc[i].get_text().split("\n") for i in range(doc.page_count)}
        self.page_text = {p: "\n".join(t for _, t in patch_v9._body(lines, cn)) for p, lines in raw.items()}
        from pipeline.run_v9 import find_segments, patch_chunks
        segs, _ = find_segments(chunks)
        self.patches = patch_chunks(segs)

    def candidates(self, question: str, current: list[str]) -> tuple[list[av.Cand], dict]:
        contract = question_contract(question, self.names)
        queries = [question] + retrieve_v2.rewrite_query(question)
        lists = [positive_ranked(self.bm25.scores(q), BM25_DEPTH) for q in queries]
        fused = rrf_fuse(lists, len(self.chunks))
        order = [self.chunks[i] for i in _top(fused, BM25_DEPTH) if fused[i] > 0]
        if contract is not None:
            order = [c for c in order if _same_contract(c, contract)]
        top = order[:av.BM25_TOP]
        patches = patch_v9.filter_by_contract(self.patches, contract)
        pages: list[int] = []
        for c in top[:av.WINDOW_PAGES_FROM]:
            if c.page not in pages:
                pages.append(c.page)
        raw: list[av.Cand] = [av.Cand("", t, "current", f"ctx{k}", k) for k, t in enumerate(current)]
        raw += [av.Cand("", av.finalize(c.text), "bm25", c.chunk_id) for c in top]
        raw += [av.Cand("", av.finalize(p.text), "patch", p.chunk_id) for p in patches]
        for p in pages:
            if contract is not None and not _same_contract(
                    Chunk("", "", p, self.page_names.get(p), "", ""), contract):
                continue
            for s, w in enumerate(av.page_windows(self.page_text.get(p, ""))):
                raw.append(av.Cand("", av.finalize(w), "window", f"p{p}:w{s}"))
        kept = av.dedupe(raw)
        for i, c in enumerate(kept, 1):
            c.cid = f"c{i:03d}"
        info = {"contract": contract, "rewrites": queries[1:], "n_raw": len(raw), "n_kept": len(kept),
                "pages": pages, "by_source": {s: sum(c.source == s for c in kept)
                                              for s in ("current", "bm25", "patch", "window")}}
        return kept, info


# ---------- 3·4. 고르기 · 결정 ----------

def run_picks(recs: list[dict], workers: int) -> None:
    def est(jobs):
        return sum(av.pick_est_usd(r["question"], r["_cands"]) for r, s in jobs
                   if not av.pick_cached(r["question"], r["_cands"], s))

    jobs0 = [(r, 0) for r in recs]
    _guard(est(jobs0), f"wide pick seed 0 ({len(jobs0)} calls)")
    for r, res in zip(recs, _par(lambda j: av.pick(j[0]["question"], j[0]["_cands"], j[1]), jobs0, workers)):
        r["runs"] = [res]
    need = []
    for r in recs:
        text = {c.cid: c.text for c in r["_cands"]}
        p = r["runs"][0]["pick"]
        if p is not None and not av.is_rank1(text[p], r["old"][0]):
            need.append(r)
    jobs1 = [(r, 1) for r in need]
    _guard(est(jobs1), f"wide pick seed 1 ({len(jobs1)} calls)")
    for r, res in zip(need, _par(lambda j: av.pick(j[0]["question"], j[0]["_cands"], j[1]), jobs1, workers)):
        r["runs"].append(res)


def decide(r: dict) -> None:
    text = {c.cid: c.text for c in r["_cands"]}
    by = {c.cid: c for c in r["_cands"]}
    picks = [x["pick"] for x in r["runs"]]
    r["picks"] = picks
    r["new_text"] = None
    if picks[0] is None:
        r["decision"] = "pick_none"
    elif av.is_rank1(text[picks[0]], r["old"][0]):
        r["decision"] = "pick_is_rank1"
    else:
        a = av.agree(picks[0], picks[1], text)
        if a is None:
            r["decision"] = "runs_disagree"
        else:
            r["decision"] = "accepted"
            r["new_text"] = text[a]
            c = by[a]
            r["pick"] = {"cid": a, "source": c.source, "ref": c.ref, "old_rank": c.rank}


# ---------- 5. 보고서 ----------

def write_report(items, checks, recs, ev, cost, path: Path) -> None:
    cats = {"none": [], "incomplete": [], "below": []}
    for it in items:
        for f in checks[it["id"]]["flags"]:
            cats[f].append(it["id"])
    flagged = [it["id"] for it in items if checks[it["id"]]["flags"]]
    acc = [r for r in recs if r["decision"] == "accepted"]
    dec: dict[str, int] = {}
    for r in recs:
        dec[r["decision"]] = dec.get(r["decision"], 0) + 1
    L = ["# v10 report — answerability check + wide re-search for questions that fail it", "",
         f"- Baseline: {BASE.name}; output: {OUT.name}",
         f"- Step 1: Opus judged all {len(items)} questions (answer_in A–E/none, complete).",
         f"- Flagged (none OR incomplete OR answer below rank 1): **{len(flagged)}**",
         "- Step 3 decisions: " + ", ".join(f"{k}: {v}" for k, v in sorted(dec.items(), key=lambda x: -x[1])),
         f"- Accepted changes: **{len(acc)}** "
         f"(promotions of an existing rank 2–5 passage: {sum(r['pick']['source'] == 'current' for r in acc)})",
         "- Eval-guard reverts: " + (", ".join(r["id"] for r in recs if r["decision"] == "eval_reverted") or "none"),
         f"- LLM cost of this task (new calls): ${cost:.2f}", "",
         "## Step 2 — flag counts", "", "| category | count | ids |", "|---|---|---|"]
    for k, label in (("none", "answer_in = none"), ("incomplete", "complete = false (answer found)"),
                     ("below", "answer only at rank 2–5")):
        L.append(f"| {label} | {len(cats[k])} | {', '.join(cats[k]) or '-'} |")
    L += [f"| any flag | {len(flagged)} | {', '.join(flagged)} |", "",
          "## Regression guard (data/eval_v2.json)", "",
          f"- {BASE.name}: MRR@5 {ev['old']['mrr5']:.4f} / Hit@1 {ev['old']['hit1']:.4f} / Hit@5 {ev['old']['hit5']:.4f}",
          f"- v10: MRR@5 {ev['new']['mrr5']:.4f} / Hit@1 {ev['new']['hit1']:.4f} / Hit@5 {ev['new']['hit5']:.4f}",
          "- Eval questions touched: " + (", ".join(f"{r['id']} rr5 {r['eval_rr5'][0]:.2f}->{r['eval_rr5'][1]:.2f}"
                                                   for r in recs if r.get("eval_rr5")) or "none"),
          "- Eval questions whose rank moved: "
          + (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["moved"].items()) if ev["moved"] else "none"), "",
          "## Accepted changes", ""]
    if not acc:
        L.append("none")
    for r in acc:
        c = checks[r["id"]]
        L += [f"### {r['id']} — {_md(r['question'])}", "",
              f"- step 1: answer_in {c['answer_in']}, complete {c['complete']} — {_md(_short(c['reason'], 300))}",
              f"- new rank-1 ({r['pick']['source']} `{r['pick']['ref']}`"
              + (f", old rank {r['pick']['old_rank'] + 1}" if r['pick']['old_rank'] is not None else "") + "): "
              f"{_md(_short(r['new_text'], 260))}",
              f"- old rank-1: {_md(_short(r['old'][0], 260))}"]
        for x in r["runs"]:
            L.append(f"- Opus seed {x['seed']} pick {x['pick']}: {_md(_short(x['reason'], 300))}")
        L.append("")
    L += ["## All flagged questions", "",
          "| id | flags | answer_in | candidates (current/bm25/patch/window) | picks | decision |",
          "|---|---|---|---|---|---|"]
    for r in recs:
        bs = r["cand_info"]["by_source"]
        L.append(f"| {r['id']} | {'+'.join(checks[r['id']]['flags'])} | {checks[r['id']]['answer_in']} | "
                 f"{r['cand_info']['n_kept']} ({bs['current']}/{bs['bm25']}/{bs['patch']}/{bs['window']}) | "
                 f"{' / '.join(str(p) for p in r['picks'])} | {r['decision']} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_review(checks, recs, path: Path) -> None:
    e = html.escape
    acc = [r for r in recs if r["decision"] == "accepted"]
    other = [r for r in recs if r["decision"] != "accepted"]

    def sec(r):
        c = checks[r["id"]]
        cand = {x.cid: x for x in r["_cands"]}
        runs = "".join(f"<li><b>seed {x['seed']}</b> → {e(str(x['pick']))}"
                       + (f" ({e(cand[x['pick']].source)} {e(cand[x['pick']].ref)})" if x['pick'] else "")
                       + f": {e(x['reason'])}</li>" for x in r["runs"])
        picked = r["new_text"] or (cand[r["picks"][0]].text if r["picks"][0] else "—")
        return f"""<section class="q"><h2>{e(r['id'])} — {e(r['question'])}</h2>
<p class="meta">decision <b>{e(r['decision'])}</b> · flags {e('+'.join(c['flags']))} · answer_in {e(c['answer_in'])}
· complete {c['complete']} · contract {e(str(r['cand_info']['contract']))} · candidates {r['cand_info']['n_kept']}</p>
<p class="reason">step 1: {e(c['reason'])}</p>
<div class="pair"><div class="col"><h3>{'new rank-1' if r['new_text'] else 'seed-0 pick'}</h3><pre>{e(picked)}</pre></div>
<div class="col"><h3>old rank-1 ({e(BASE.name)})</h3><pre>{e(r['old'][0])}</pre></div></div>
<ul class="runs">{runs}</ul></section>"""

    path.write_text(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>v10 answerability review</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --card:#f5f5f7; --line:#ddd; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141414; --fg:#eee; --muted:#aaa; --card:#1f1f1f; --line:#333; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
.q {{ border-top:1px solid var(--line); padding:12px 0; }} h2 {{ font-size:17px; margin:0 0 4px; }}
h3 {{ font-size:14px; margin:0 0 6px; }} .meta, .reason {{ color:var(--muted); font-size:13px; margin:0 0 8px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }} @media (max-width:700px) {{ .pair {{ grid-template-columns:1fr; }} }}
.col {{ background:var(--card); border-radius:8px; padding:10px; min-width:0; }} .runs {{ font-size:14px; }}
pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font:13px/1.5 ui-monospace, monospace; }}
</style></head><body><h1>v10 accepted changes ({len(acc)})</h1>
<p class="meta">Questions flagged by the answerability check, the wide re-search pick vs the old rank-1 passage.</p>
{''.join(sec(r) for r in acc) or '<p>No changes.</p>'}
<h1>Flagged, not changed ({len(other)})</h1>
{''.join(sec(r) for r in other)}</body></html>
""", encoding="utf-8")


# ---------- main ----------

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("check", "dry", "full"), default="full")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    os.environ["DISABLE_PROMPT_CACHING"] = "1"
    if args.stage == "full" and OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT.name}")
    baseline = retrieve_v2.spent_usd()
    retrieve_v2.SPEND_CAP_USD = float(os.environ.get("V10_SPEND_CAP_USD", baseline + SPEND_ALLOW))
    t0 = time.perf_counter()
    base_text = BASE.read_text(encoding="utf-8")
    base_data = json.loads(base_text)
    assert json.dumps(base_data, ensure_ascii=False, indent=1) == base_text, "baseline does not round-trip"
    base = {r["id"]: r["contexts"] for r in base_data["results"]}
    items = [{"id": r["id"], "question": r["question"]} for r in base_data["results"]]

    checks = run_checks(items, base, args.workers)
    flagged = [it for it in items if checks[it["id"]]["flags"]]
    for k in ("none", "incomplete", "below"):
        ids = [it["id"] for it in items if k in checks[it["id"]]["flags"]]
        _log(f"[v10] {k}: {len(ids)} {ids}")
    _log(f"[v10] flagged {len(flagged)}; spent {retrieve_v2.spent_usd() - baseline:.2f} "
         f"({time.perf_counter() - t0:.0f}s)")
    if args.stage == "check":
        print("CHECK")
        return

    ws = WideSearch()
    recs = []
    for it in flagged:
        cands, info = ws.candidates(it["question"], base[it["id"]])
        recs.append({"id": it["id"], "question": it["question"], "old": base[it["id"]], "_cands": cands,
                     "cand_info": info})
    n = [r["cand_info"]["n_kept"] for r in recs]
    est = sum(av.pick_est_usd(r["question"], r["_cands"]) for r in recs)
    _log(f"[v10] candidates: kept {min(n, default=0)}–{max(n, default=0)} (mean {sum(n) / max(1, len(n)):.0f}); "
         f"seed-0 pick est ${est:.2f} ({time.perf_counter() - t0:.0f}s)")
    if args.stage == "dry":
        for r in recs:
            _log(f"  {r['id']} {r['cand_info']['contract']} {r['cand_info']['by_source']} "
                 f"est ${av.pick_est_usd(r['question'], r['_cands']):.3f}")
        print("DRY")
        return

    run_picks(recs, args.workers)
    eval_items = json.loads(EVAL.read_text(encoding="utf-8"))["items"]
    golds = {e["id"]: e["golds"] for e in eval_items}
    new_top = {}
    for r in recs:
        decide(r)
        if r["decision"] != "accepted":
            continue
        if r["id"] in golds:
            a = score_question(golds[r["id"]], r["old"])["rr5"]
            b = score_question(golds[r["id"]], av.build_contexts(r["old"], r["new_text"]))["rr5"]
            r["eval_rr5"] = (a, b)
            if b < a:
                r["decision"] = "eval_reverted"
                continue
        new_top[r["id"]] = r["new_text"]
    new_data = av.apply_decisions(base_data, new_top)
    OUT.write_text(json.dumps(new_data, ensure_ascii=False, indent=1), encoding="utf-8")  # 기준처럼 끝 줄바꿈 없음
    make_submission.validate_submission(str(OUT), str(make_submission.TEMPLATE))
    for row, brow in zip(new_data["results"], base_data["results"]):
        if row["id"] not in new_top and json.dumps(row, ensure_ascii=False, indent=1) != \
                json.dumps(brow, ensure_ascii=False, indent=1):
            raise SystemExit(f"unchanged question differs: {row['id']}")
    new = {r["id"]: r["contexts"] for r in new_data["results"]}
    ev = eval_check(base, new)
    cost = retrieve_v2.spent_usd() - baseline
    for r in recs:
        r["eval_q"] = r["id"] in golds
        r["candidates"] = [{"cid": c.cid, "source": c.source, "ref": c.ref, "rank": c.rank} for c in r["_cands"]]
    dump = {"checks": {it["id"]: {**checks[it["id"]], "question": it["question"]} for it in items},
            "flagged": [r["id"] for r in recs],
            "records": [{k: v for k, v in r.items() if k != "_cands"} for r in recs], "cost_usd": cost}
    RECORDS.write_text(json.dumps(dump, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_report(items, checks, recs, ev, cost, RESULTS / "v10_report.md")
    write_review(checks, recs, RESULTS / "v10_review.html")
    _log(f"[v10] accepted {sorted(new_top)}; eval {ev['old']['mrr5']:.4f}->{ev['new']['mrr5']:.4f}; "
         f"cost ${cost:.2f} ({time.perf_counter() - t0:.0f}s)")
    if ev["new"]["mrr5"] < 1.0:
        _log("[v10] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
