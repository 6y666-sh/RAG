"""v13 러너: submission_v10_answerable.json 위에 v4 전체 창 처리 → submission_v13_window_all.json.

출력: submission_v13_window_all.json, results/v13_records.json, results/v13_report.md, results/v13_build.log(셸).
회귀 점검: data/eval_v2.json에서 v10보다 순위가 나빠진 문항은 v10으로 되돌린다(되돌린 목록 보고).
CLI: python -m pipeline.run_v13 [--out submission_v13_window_all.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipeline import answer_window as aw
from pipeline import make_submission, retrieve_v2
from pipeline import window_all_v13 as w13
from pipeline.run_grid import get_chunks
from pipeline.score import PASSAGE_CHARS, coverage, evaluate, score_question

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BASE = ROOT / "submission_v10_answerable.json"
OUT = ROOT / "submission_v13_window_all.json"
V3_RECORDS = RESULTS / "v3_records.json"
EVAL = ROOT / "data" / "eval_v2.json"
SPEND_ALLOW = 5.0


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _short(t: str, n: int = 90) -> str:
    t = " ".join((t or "").split())
    return t if len(t) <= n else t[:n] + "…"


def _md(t: str) -> str:
    return t.replace("|", "\\|")


def _rank(golds, ctx) -> int:
    rr = score_question(golds, ctx)["rr5"]
    return round(1 / rr) if rr else 0


def _top1(golds, ctx) -> float:
    return max(coverage(g, ctx[0][:PASSAGE_CHARS]) for g in golds)


def eval_guard(recs: list[dict]) -> dict:
    """순위가 나빠진(또는 1위 gold 커버리지가 0.7 아래로 떨어진) eval 문항은 v10으로 되돌린다."""
    items = json.loads(EVAL.read_text(encoding="utf-8"))["items"]
    by = {r["id"]: r for r in recs}
    reverted, drops = {}, {}
    for it in items:
        r = by.get(it["id"])
        if r is None:
            continue
        a, b = _rank(it["golds"], r["old_contexts"]), _rank(it["golds"], r["contexts"])
        ca, cb = _top1(it["golds"], r["old_contexts"]), _top1(it["golds"], r["contexts"])
        if cb < ca - 1e-9:
            drops[it["id"]] = (round(ca, 3), round(cb, 3))
        if (b == 0 and a != 0) or (a and b and b > a):
            reverted[it["id"]] = (a, b)
            w13.revert(r, f"eval rank {a}->{b}")
    old = evaluate([{"id": i["id"], "golds": i["golds"], "passages": by[i["id"]]["old_contexts"]} for i in items])
    new = evaluate([{"id": i["id"], "golds": i["golds"], "passages": by[i["id"]]["contexts"]} for i in items])
    return {"old": old, "new": new, "reverted": reverted, "drops": drops, "n": len(items),
            "in_eval": {i["id"] for i in items}}


def write_report(recs, ev, cost, new_quote_ids, path: Path) -> None:
    st = Counter(r["status"] for r in recs)
    applied = [r for r in recs if r["contexts"] != r["old_contexts"]]
    changed = [r for r in applied if r["changed"]]
    kept = [r for r in applied if r["kept_old_rank1"]]
    fallback = [r for r in recs if r["status"] not in ("ok", "already_window")]
    L = ["# v13 report — full v4 window treatment on top of v10", "",
         f"- Base: submission_v10_answerable.json; questions {len(recs)}; status: "
         + ", ".join(f"{k} {v}" for k, v in st.most_common()),
         f"- Rank 1 already a raw window (kept unchanged): {st.get('already_window', 0)} ("
         + ", ".join(r["id"] for r in recs if r["status"] == "already_window") + ")",
         f"- Rank 1 changed since v3 (new quotes extracted): {len(new_quote_ids)}"
         + (f" ({', '.join(new_quote_ids)})" if new_quote_ids else ""),
         f"- Quote-not-found / no window (kept v10): {len(fallback)}"
         + (f" ({', '.join(r['id'] + ':' + r['status'] for r in fallback)})" if fallback else ""),
         f"- Questions whose contexts changed vs v10: {len(applied)}",
         f"- Rank-1 text changed materially (coverage(window, old rank-1) < 0.9): {len(changed)}",
         f"- Old rank 1 kept at rank 2 (not a near-duplicate of the window): {len(kept)}; "
         f"dropped as near-duplicate: {len(applied) - len(kept)}",
         f"- Eval reverts to v10: " + (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["reverted"].items())
                                       if ev["reverted"] else "none"),
         f"- LLM cost (new calls): ${cost:.2f}", "",
         "## Regression guard (data/eval_v2.json, official rule)", "",
         f"- v10 MRR@5 {ev['old']['mrr5']:.4f} / Hit@1 {ev['old']['hit1']:.4f} / Hit@5 {ev['old']['hit5']:.4f}",
         f"- v13 MRR@5 {ev['new']['mrr5']:.4f} / Hit@1 {ev['new']['hit1']:.4f} / Hit@5 {ev['new']['hit5']:.4f}",
         "- Rank-1 gold coverage drops (before reverts): " +
         (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["drops"].items()) if ev["drops"] else "none"), "",
         "## Changed questions", "",
         "| id | kept old r1 | cov(window, old r1) | quote cov old→win | old rank 1 | window |",
         "|---|---|---|---|---|---|"]
    for r in applied:
        L.append(f"| {r['id']} | {r['kept_old_rank1']} | {r['cov_win_by_old']:.2f} | "
                 f"{r['cov_quote_old']:.2f}→{r['cov_quote_win']:.2f} | {_md(_short(r['old_contexts'][0]))} | "
                 f"{_md(_short(r['window']))} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and out.resolve() != OUT.resolve():
        raise SystemExit(f"refusing to overwrite {out.name}")
    t0 = time.perf_counter()
    baseline = retrieve_v2.spent_usd()
    retrieve_v2.SPEND_CAP_USD = baseline + SPEND_ALLOW
    template = json.loads(make_submission.TEMPLATE.read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8"))["results"]
    v3recs = {r["id"]: r for r in json.loads(V3_RECORDS.read_text(encoding="utf-8"))}
    contract = {q: r.get("contract") for q, r in v3recs.items()}
    v3_r1 = {r["id"]: r["final_ids"][0] for r in json.loads(V3_RECORDS.read_text(encoding="utf-8"))}
    chunks = get_chunks("docling")
    by_id = {c.chunk_id: c for c in chunks}
    lookup = w13.chunk_lookup(chunks)
    doc = aw.load_document("docling")
    _ = doc.nm

    jobs, new_quote_ids = [], []
    for it in base:
        cid = lookup.get(it["contexts"][0])
        if cid is None:
            continue
        if cid != v3_r1[it["id"]]:
            new_quote_ids.append(it["id"])
        prev, nxt = aw.neighbours(chunks, cid)
        jobs.append((it["question"], by_id[cid], prev, nxt))
    todo = [j for j in jobs if not aw.is_quote_cached(*j)]
    est = aw.EST_QUOTE_USD * len(todo)
    _log(f"[v13] quote calls {len(jobs)}, {len(todo)} uncached, est ${est:.2f}; rank-1 changed since v3: "
         f"{new_quote_ids}; spent {baseline:.2f} / cap {retrieve_v2.SPEND_CAP_USD:.2f}")
    if todo and baseline + est > retrieve_v2.SPEND_CAP_USD:
        raise retrieve_v2.BudgetExceeded("v13 quotes would exceed cap")
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(lambda j: aw.extract_quote(*j), todo))

    import html
    recs = [w13.question_record(it, contract.get(it["id"]), lookup, by_id, chunks, doc,
                                extra=[html.unescape(by_id[i].text) for i in aw.refill_order(v3recs[it["id"]])
                                       if i in by_id])
            for it in base]
    ev = eval_guard(recs)
    sub = {"results": [{"id": it["id"], "question": it["question"], "contexts": r["contexts"]}
                       for it, r in zip(base, recs)]}
    make_submission.check_submission(sub, template)
    make_submission._write_atomic(out, sub)
    make_submission.validate_submission(str(out), str(make_submission.TEMPLATE))
    cost = retrieve_v2.spent_usd() - baseline
    (RESULTS / "v13_records.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1) + "\n",
                                              encoding="utf-8")
    write_report(recs, ev, cost, new_quote_ids, RESULTS / "v13_report.md")
    applied = [r for r in recs if r["contexts"] != r["old_contexts"]]
    _log(f"[v13] status={dict(Counter(r['status'] for r in recs))} applied={len(applied)} "
         f"changed={sum(r['changed'] for r in applied)} kept_old_r1={sum(bool(r['kept_old_rank1']) for r in applied)} "
         f"eval v10={ev['old']['mrr5']:.4f} v13={ev['new']['mrr5']:.4f} reverted={ev['reverted']} "
         f"drops={ev['drops']} cost=${cost:.2f} build={time.perf_counter() - t0:.0f}s")
    if ev["new"]["mrr5"] < 1.0:
        _log("[v13] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
