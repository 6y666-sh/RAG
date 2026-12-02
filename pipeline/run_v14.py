"""v14 러너: submission_v10_answerable.json의 모든 passage를 뒤따르는 원문으로 500자까지 채운다(LLM 호출 없음).

출력: submission_v14_fill500.json, results/v14_records.json, results/v14_report.md.
CLI: python -m pipeline.run_v14 [--out submission_v14_fill500.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from pipeline import fill_v14 as fv
from pipeline import make_submission
from pipeline.parse import page_contract_names
from pipeline.run_grid import PDF, get_chunks
from pipeline.score import PASSAGE_CHARS, coverage, evaluate, score_question
from pipeline.window_all_v13 import chunk_lookup

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BASE = ROOT / "submission_v10_answerable.json"
OUT = ROOT / "submission_v14_fill500.json"
V3_RECORDS = RESULTS / "v3_records.json"
EVAL = ROOT / "data" / "eval_v2.json"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _rank(golds, ctx) -> int:
    rr = score_question(golds, ctx)["rr5"]
    return round(1 / rr) if rr else 0


def _top1(golds, ctx) -> float:
    return max(coverage(g, ctx[0][:PASSAGE_CHARS]) for g in golds)


def build(base: list[dict], streams: list[fv.Stream], lookup: dict[str, str], page_of: dict[str, int],
          contract: dict[str, str | None]) -> tuple[list[dict], list[dict]]:
    results, infos = [], []
    for it in base:
        new_ctx = []
        for rank, p in enumerate(it["contexts"], 1):
            cid = lookup.get(p)
            new, info = fv.extend(p, streams, chunk_page=page_of.get(cid), is_chunk=cid is not None,
                                  rider=contract.get(it["id"]))
            assert new[:len(p)] == p and len(new) <= PASSAGE_CHARS
            new_ctx.append(new)
            infos.append({"id": it["id"], "rank": rank, "chunk": cid, "old_len": len(p), **info})
        if len(set(new_ctx)) != len(new_ctx):  # 채운 뒤 같아지면 그 문항은 원래대로
            new_ctx = list(it["contexts"])
            for x in infos[-len(new_ctx):]:
                x.update(status="reverted_duplicate", added=0)
        results.append({"id": it["id"], "question": it["question"], "contexts": new_ctx})
    return results, infos


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and out.resolve() != OUT.resolve():
        raise SystemExit(f"refusing to overwrite {out.name}")
    t0 = time.perf_counter()
    template = json.loads(make_submission.TEMPLATE.read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8"))["results"]
    contract = {r["id"]: r.get("contract") for r in json.loads(V3_RECORDS.read_text(encoding="utf-8"))}
    chunks = get_chunks("docling")
    lookup = chunk_lookup(chunks)
    page_of = {c.chunk_id: c.page for c in chunks}
    pc = page_contract_names(str(PDF))
    streams = [fv.Stream("docling", fv.docling_pages(), pc), fv.Stream("pymupdf", fv.pymupdf_pages(pc), pc)]
    results, infos = build(base, streams, lookup, page_of, contract)
    sub = {"results": results}
    make_submission.check_submission(sub, template)
    make_submission._write_atomic(out, sub)
    make_submission.validate_submission(str(out), str(make_submission.TEMPLATE))

    items = json.loads(EVAL.read_text(encoding="utf-8"))["items"]
    old = {r["id"]: r["contexts"] for r in base}
    new = {r["id"]: r["contexts"] for r in results}
    ev = {n: evaluate([{"id": i["id"], "golds": i["golds"], "passages": s[i["id"]]} for i in items])
          for n, s in (("v10", old), ("v14", new))}
    moved = {i["id"]: (_rank(i["golds"], old[i["id"]]), _rank(i["golds"], new[i["id"]])) for i in items}
    moved = {k: v for k, v in moved.items() if v[0] != v[1]}
    cov = [(i["id"], _top1(i["golds"], old[i["id"]]), _top1(i["golds"], new[i["id"]])) for i in items]
    up = [c for c in cov if c[2] > c[1] + 1e-9]
    down = [c for c in cov if c[2] < c[1] - 1e-9]

    st = Counter(x["status"] for x in infos)
    ext = [x for x in infos if x["status"] == "extended"]
    by_stream = Counter(x["stream"] for x in ext)
    avg = sum(x["added"] for x in ext) / max(1, len(ext))
    notloc = [x for x in infos if x["status"] == "not_located"]
    (RESULTS / "v14_records.json").write_text(json.dumps(infos, ensure_ascii=False, indent=0) + "\n",
                                              encoding="utf-8")
    L = ["# v14 report — fill every passage to 500 chars with the following original text", "",
         f"- Passages: {len(infos)} (250 questions x 5); status: " + ", ".join(f"{k} {v}" for k, v in st.most_common()),
         f"- Extended: {len(ext)} (docling stream {by_stream.get('docling', 0)}, pymupdf stream "
         f"{by_stream.get('pymupdf', 0)}); average chars added per extended passage: {avg:.1f}; "
         f"total added: {sum(x['added'] for x in ext)}",
         f"- Not located (left unchanged): {len(notloc)}"
         + (" (" + ", ".join(f"{x['id']}#{x['rank']}" for x in notloc[:60]) + (" …" if len(notloc) > 60 else "") + ")"
            if notloc else ""),
         "- Invariant asserted for every passage: new[:len(old)] == old and len(new) <= 500.", "",
         "## Local eval (data/eval_v2.json, official rule)", "",
         f"- v10 MRR@5 {ev['v10']['mrr5']:.4f} / Hit@1 {ev['v10']['hit1']:.4f} / Hit@5 {ev['v10']['hit5']:.4f}",
         f"- v14 MRR@5 {ev['v14']['mrr5']:.4f} / Hit@1 {ev['v14']['hit1']:.4f} / Hit@5 {ev['v14']['hit5']:.4f}",
         f"- Rank moves: " + (", ".join(f"{q} {a}->{b}" for q, (a, b) in moved.items()) if moved else "none"),
         f"- Rank-1 gold coverage increased for {len(up)} of {len(items)} eval questions"
         + (" (" + ", ".join(f"{q} {a:.2f}->{b:.2f}" for q, a, b in up) + ")" if up else "")
         + f"; decreased for {len(down)}"]
    (RESULTS / "v14_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    _log(f"[v14] status={dict(st)} streams={dict(by_stream)} avg_added={avg:.1f} not_located={len(notloc)} "
         f"eval v10={ev['v10']['mrr5']:.4f} v14={ev['v14']['mrr5']:.4f} moved={moved} "
         f"top1_cov_up={len(up)} down={len(down)} build={time.perf_counter() - t0:.0f}s")
    if ev["v14"]["mrr5"] < 1.0:
        _log("[v14] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
