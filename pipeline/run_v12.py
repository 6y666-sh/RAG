"""v12 러너: 동시 출현 창 → 창 vs 현재 1위 두 번 판정 → submission_v12_cooccur.json.

기준: submission_v10_answerable.json. 바뀌지 않는 문항은 기준과 바이트까지 같다(문항 객체를 그대로 쓴다).
대상: v11 대상 문항 전부(v10 플래그였지만 바뀌지 않은 문항, Sonnet만 플래그한 문항, 여러 부분 질문; v11 창 없음 포함).
부분 = v11 인용(results/v11_records.json).
출력: submission_v12_cooccur.json, results/v12_records.json, results/v12_report.md, results/v12_review.html.
CLI: python -m pipeline.run_v12 [--stage dry|full]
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

from pipeline import answerable_v10 as av, cooccur_v12 as co, make_submission, patch_v9, retrieve_v2
from pipeline.chunk import Chunk
from pipeline.evalset import question_contract
from pipeline.parse import page_contract_names, parse_pdf
from pipeline.parser_alt import strip_md
from pipeline.run_grid import PDF, _same_contract, contract_names, get_chunks
from pipeline.run_v5 import _md, _short, eval_check
from pipeline.score import score_question

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BASE = ROOT / "submission_v10_answerable.json"
OUT = ROOT / "submission_v12_cooccur.json"
EVAL = ROOT / "data" / "eval_v2.json"
V11_RECORDS = RESULTS / "v11_records.json"
RECORDS = RESULTS / "v12_records.json"
SPEND_ALLOW = 10.0


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _par(fn, jobs, workers):
    with ThreadPoolExecutor(max(1, workers)) as ex:
        return list(ex.map(fn, jobs))


def _guard(est: float, stage: str) -> None:
    sp, cap = retrieve_v2.spent_usd(), retrieve_v2.SPEND_CAP_USD
    _log(f"[v12] {stage}: est ${est:.2f}; spent {sp:.2f} / cap {cap:.2f}")
    if sp + est > cap:
        raise retrieve_v2.BudgetExceeded(f"v12 {stage} would exceed cap: {sp:.2f} + {est:.2f} > {cap:.2f}")


def build_index(names: dict[int, str]) -> co.DocIndex:
    import pymupdf

    cn = {patch_v9.norm(v) for v in names.values()}
    with pymupdf.open(PDF) as doc:
        raw = [(i + 1, "\n".join(t for _, t in patch_v9._body(doc[i].get_text().split("\n"), cn)))
               for i in range(doc.page_count)]
    dl = [(pt.page, strip_md(html.unescape(pt.text))) for pt in parse_pdf(str(PDF), "docling")]
    return co.DocIndex({"pymupdf": raw, "docling": dl})


def write_report(recs, ev, cost, path: Path) -> None:
    acc = [r for r in recs if r["decision"] == "accepted"]
    has = [r for r in recs if r["best"]]
    types: dict[str, int] = {}
    for r in has:
        types[r["best"]["type"]] = types.get(r["best"]["type"], 0) + 1
    sel_types: dict[str, int] = {}
    for r in recs:
        for w in r["windows"]:
            sel_types[w["type"]] = sel_types.get(w["type"], 0) + 1
    dec: dict[str, int] = {}
    for r in recs:
        dec[r["decision"]] = dec.get(r["decision"], 0) + 1
    L = ["# v12 report — co-occurrence windows for multi-part / unresolved questions", "",
         f"- Baseline: {BASE.name}; output: {OUT.name}",
         f"- Targets: {len(recs)} (v11 targets; parts = v11 Opus quotes)",
         f"- Window search: 500 chars, step {co.STEP} (snapped to line heads), PyMuPDF raw + docling page text; "
         f"score = min part coverage + {co.TIE} x question coverage; named-rider questions restricted to rider pages.",
         f"- Targets with any window min-part coverage >= {co.MIN_COV}: **{len(has)}** / {len(recs)}; best-window page "
         "type: " + (", ".join(f"{k} {v}" for k, v in sorted(types.items())) or "none"),
         f"- Of those, best window already covered by rank 1 (>= 0.9): {sum(r['best']['in_rank1'] for r in has)}",
         f"- Windows judged (top {co.TOP}, not covered by rank 1, distinct): {sum(len(r['windows']) for r in recs)} "
         "by type: " + (", ".join(f"{k} {v}" for k, v in sorted(sel_types.items())) or "none"),
         "- Decisions: " + ", ".join(f"{k}: {v}" for k, v in sorted(dec.items(), key=lambda x: -x[1])),
         f"- Accepted changes: **{len(acc)}**",
         "- Eval-guard reverts: " + (", ".join(r["id"] for r in recs if r["decision"] == "eval_reverted") or "none"),
         f"- LLM cost of this task (all v12 calls, data/cache/llm_v12/): ${cost:.2f}", "",
         "## Regression guard (data/eval_v2.json)", "",
         f"- {BASE.name}: MRR@5 {ev['old']['mrr5']:.4f} / Hit@1 {ev['old']['hit1']:.4f} / Hit@5 {ev['old']['hit5']:.4f}",
         f"- v12: MRR@5 {ev['new']['mrr5']:.4f} / Hit@1 {ev['new']['hit1']:.4f} / Hit@5 {ev['new']['hit5']:.4f}",
         "- Eval questions touched: " + (", ".join(f"{r['id']} rr5 {r['eval_rr5'][0]:.2f}->{r['eval_rr5'][1]:.2f}"
                                                  for r in recs if r.get("eval_rr5")) or "none"),
         "- Eval questions whose rank moved: "
         + (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["moved"].items()) if ev["moved"] else "none"), "",
         "## Accepted changes", ""]
    if not acc:
        L.append("none")
    for r in acc:
        w = r["accepted_window"]
        L += [f"### {r['id']} — {_md(r['question'])}", "",
              f"- new rank-1 ({w['source']} p{w['page']} {w['type']}, min-part coverage {w['min_cov']:.2f}): "
              f"{_md(_short(w['text'], 260))}",
              f"- old rank-1: {_md(_short(r['old'][0], 260))}"]
        for x in w["runs"]:
            L.append(f"- Opus ({'window first' if x['window_first'] else 'rank-1 first'}) → {x['verdict']}: "
                     f"{_md(_short(x['reason'], 300))}")
        L.append("")
    L += ["## Per target", "",
          "| id | v11 group | parts | best window (source p, type) | best min-cov | in rank 1 | judged windows: verdicts | decision |",
          "|---|---|---|---|---|---|---|---|"]
    for r in recs:
        b = r["best"]
        bw = f"{b['source']} p{b['page']} {b['type']}" if b else "-"
        jv = "; ".join(f"p{w['page']} {w['min_cov']:.2f}: {'/'.join(w['verdicts']) or '-'}" for w in r["windows"]) or "-"
        L.append(f"| {r['id']} | {r['group']} | {len(r['parts'])} | {bw} | {b['min_cov']:.2f} | {b['in_rank1']} | {jv} | "
                 f"{r['decision']} |" if b else f"| {r['id']} | {r['group']} | {len(r['parts'])} | - | - | - | - | "
                 f"{r['decision']} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_review(recs, path: Path) -> None:
    e = html.escape

    def sec(r):
        blocks = ""
        for w in r["windows"]:
            runs = "".join(f"<li><b>{'window first' if x['window_first'] else 'rank-1 first'}</b> → {e(x['verdict'])}: "
                           f"{e(x['reason'])}</li>" for x in w["runs"])
            blocks += f"""<div class="pair"><div class="col"><h3>window {e(w['source'])} p{w['page']} ({e(w['type'])},
min-part {w['min_cov']:.2f})</h3><pre>{e(w['text'])}</pre></div>
<div class="col"><h3>old rank-1 ({e(BASE.name)})</h3><pre>{e(r['old'][0])}</pre></div></div><ul class="runs">{runs}</ul>"""
        parts = "".join(f"<li>{e(p)}</li>" for p in r["parts"])
        return f"""<section class="q"><h2>{e(r['id'])} — {e(r['question'])}</h2>
<p class="meta">decision <b>{e(r['decision'])}</b> · group {e(r['group'])} · contract {e(str(r['contract']))}</p>
<ul class="quotes">{parts}</ul>{blocks or '<p class="meta">no window judged</p>'}</section>"""

    acc = [r for r in recs if r["decision"] == "accepted"]
    other = [r for r in recs if r["decision"] != "accepted" and r["windows"]]
    path.write_text(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>v12 co-occurrence review</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --card:#f5f5f7; --line:#ddd; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141414; --fg:#eee; --muted:#aaa; --card:#1f1f1f; --line:#333; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
.q {{ border-top:1px solid var(--line); padding:12px 0; }} h2 {{ font-size:17px; margin:0 0 4px; }}
h3 {{ font-size:14px; margin:0 0 6px; }} .meta {{ color:var(--muted); font-size:13px; margin:0 0 8px; }}
.quotes {{ color:var(--muted); font-size:13px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:8px; }} @media (max-width:700px) {{ .pair {{ grid-template-columns:1fr; }} }}
.col {{ background:var(--card); border-radius:8px; padding:10px; min-width:0; }} .runs {{ font-size:14px; }}
pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font:13px/1.5 ui-monospace, monospace; }}
</style></head><body><h1>v12 accepted changes ({len(acc)})</h1>
{''.join(sec(r) for r in acc) or '<p>No changes.</p>'}
<h1>Judged, not accepted ({len(other)})</h1>
{''.join(sec(r) for r in other)}</body></html>
""", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("dry", "full"), default="full")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    os.environ["DISABLE_PROMPT_CACHING"] = "1"
    if args.stage == "full" and OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT.name}")
    baseline = retrieve_v2.spent_usd()
    retrieve_v2.SPEND_CAP_USD = baseline - retrieve_v2.cached_cost([co.V12_CACHE]) + SPEND_ALLOW
    t0 = time.perf_counter()
    base_text = BASE.read_text(encoding="utf-8")
    base_data = json.loads(base_text)
    assert json.dumps(base_data, ensure_ascii=False, indent=1) == base_text, "baseline does not round-trip"
    base = {r["id"]: r["contexts"] for r in base_data["results"]}
    v11 = json.loads(V11_RECORDS.read_text(encoding="utf-8"))
    names = page_contract_names(str(PDF))
    cnames = contract_names(get_chunks("docling"))
    idx = build_index(names)
    _log(f"[v12] index ready ({time.perf_counter() - t0:.0f}s)")

    recs = []
    for v in v11["records"]:
        q, qid = v["question"], v["id"]
        contract = question_contract(q, cnames)
        allowed = None if contract is None else {
            p for p, n in names.items() if _same_contract(Chunk("", "", p, n, "", ""), contract)}
        parts = [x["quote"] for x in v["quote"]["quotes"]]
        wins = idx.windows(parts, q, allowed)
        rank1 = base[qid][0]
        best = None
        if wins:
            b = wins[0]
            best = {**{k: b[k] for k in ("source", "page", "pages", "min_cov", "score")},
                    "type": co.page_type(b["page"], b["text"]), "in_rank1": av.is_rank1(av.finalize(b["text"]), rank1)}
        sel = []
        for w in co.select([{**w, "text": av.finalize(w["text"])} for w in wins[:400]], rank1):
            sel.append({**{k: w[k] for k in ("source", "page", "pages", "start", "text", "min_cov", "score")},
                        "type": co.page_type(w["page"], w["text"]), "runs": [], "verdicts": []})
        recs.append({"id": qid, "question": q, "group": v["group"], "contract": contract, "parts": parts,
                     "old": base[qid], "n_windows": len(wins), "best": best, "windows": sel})
    _log(f"[v12] windows: targets with >= {co.MIN_COV}: {sum(bool(r['best']) for r in recs)} / {len(recs)}; "
         f"to judge {sum(len(r['windows']) for r in recs)} ({time.perf_counter() - t0:.0f}s)")
    for r in recs:
        b = r["best"]
        _log(f"  {r['id']} {r['group']} n={r['n_windows']} best=" +
             (f"{b['source']} p{b['page']} {b['type']} {b['min_cov']:.2f} in_rank1={b['in_rank1']}" if b else "-")
             + f" judge={[(w['page'], round(w['min_cov'], 2)) for w in r['windows']]}")
    if args.stage == "dry":
        print("DRY")
        return

    jobs0 = [(r, w) for r in recs for w in r["windows"]]
    _guard(sum(co.pair_est_usd(r["question"], w["text"], r["old"][0]) for r, w in jobs0
               if not co.pair_cached(r["question"], w["text"], r["old"][0], False)), f"judge rank-1-first ({len(jobs0)})")
    for (r, w), x in zip(jobs0, _par(lambda j: co.judge_pair(j[0]["question"], j[1]["text"], j[0]["old"][0], False),
                                     jobs0, args.workers)):
        w["runs"].append(x)
    jobs1 = [(r, w) for r, w in jobs0 if w["runs"][0]["verdict"] == "window"]
    _guard(sum(co.pair_est_usd(r["question"], w["text"], r["old"][0]) for r, w in jobs1
               if not co.pair_cached(r["question"], w["text"], r["old"][0], True)), f"judge window-first ({len(jobs1)})")
    for (r, w), x in zip(jobs1, _par(lambda j: co.judge_pair(j[0]["question"], j[1]["text"], j[0]["old"][0], True),
                                     jobs1, args.workers)):
        w["runs"].append(x)

    eval_items = json.loads(EVAL.read_text(encoding="utf-8"))["items"]
    golds = {e["id"]: e["golds"] for e in eval_items}
    new_top = {}
    for r in recs:
        for w in r["windows"]:
            w["verdicts"] = [x["verdict"] for x in w["runs"]]
        ok = [w for w in r["windows"] if co.accepted(w["verdicts"])]
        if not r["windows"]:
            r["decision"] = "no_window" if not r["best"] else "window_in_rank1"
        elif not ok:
            r["decision"] = "rank1_kept"
        else:
            w = max(ok, key=lambda w: w["score"])
            r["decision"], r["accepted_window"] = "accepted", w
            if r["id"] in golds:
                a = score_question(golds[r["id"]], r["old"])["rr5"]
                b = score_question(golds[r["id"]], av.build_contexts(r["old"], w["text"]))["rr5"]
                r["eval_rr5"] = (a, b)
                if b < a:
                    r["decision"] = "eval_reverted"
                    continue
            new_top[r["id"]] = w["text"]
    new_data = av.apply_decisions(base_data, new_top)
    OUT.write_text(json.dumps(new_data, ensure_ascii=False, indent=1), encoding="utf-8")  # 기준처럼 끝 줄바꿈 없음
    make_submission.validate_submission(str(OUT), str(make_submission.TEMPLATE))
    for row, brow in zip(new_data["results"], base_data["results"]):
        if row["id"] not in new_top and json.dumps(row, ensure_ascii=False, indent=1) != \
                json.dumps(brow, ensure_ascii=False, indent=1):
            raise SystemExit(f"unchanged question differs: {row['id']}")
    new = {r["id"]: r["contexts"] for r in new_data["results"]}
    ev = eval_check(base, new)
    cost = retrieve_v2.cached_cost([co.V12_CACHE])
    for r in recs:
        r["eval_q"] = r["id"] in golds
    RECORDS.write_text(json.dumps({"records": recs, "cost_usd": cost}, ensure_ascii=False, indent=1) + "\n",
                       encoding="utf-8")
    write_report(recs, ev, cost, RESULTS / "v12_report.md")
    write_review(recs, RESULTS / "v12_review.html")
    _log(f"[v12] accepted {sorted(new_top)}; eval {ev['old']['mrr5']:.4f}->{ev['new']['mrr5']:.4f}; "
         f"cost ${cost:.2f} ({time.perf_counter() - t0:.0f}s)")
    if ev["new"]["mrr5"] < 1.0:
        _log("[v12] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
