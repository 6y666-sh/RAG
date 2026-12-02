"""v6 러너: selection_v6_parser.json으로 submission_v6_parser.json을 만들고 기록·보고서를 쓴다(LLM 없음).

- 기준 제출(submission_v4_safe_plus.json)의 1위는 그대로 두고, 다른 파서 렌더링 창(pipeline.parser_alt)이
  실질적으로 다를 때만 2위에 넣는다. 기존 제출 파일은 덮어쓰지 않는다(자기 tag 파일만 쓴다).
- 출력: submission_<tag>.json, results/v6_records.json, results/v6_report.md.
- CLI: python -m pipeline.run_v6 [--selection results/selection_v6_parser.json] [--out submission_v6_parser.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from pipeline import make_submission
from pipeline.answer_window import load_document
from pipeline.chunk import _is_appendix
from pipeline.chunk import _table_row
from pipeline.parse import page_contract_names, parse_pdf_raw
from pipeline.parser_alt import ALT_PARSERS, allowed_pages, best_alt, insert_alt, locate_page
from pipeline.retrieve_v3 import body
from pipeline.run_grid import PDF, get_chunks
from pipeline.score import _normalize, coverage, evaluate, is_hit, score_question

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SELECTION = RESULTS / "selection_v6_parser.json"
EVAL = ROOT / "data" / "eval_v2.json"
QUOTE_QS = ("q060", "q066", "q123")
TABLE_COV = 0.3
_APPX_HEAD = re.compile(r"부표|별표|별첨")


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _rel(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def _table_text(raw_pages: dict[int, str], pages: list[int]) -> str:
    return "\n".join(_table_row(l) for p in pages for l in raw_pages.get(p, "").splitlines()
                     if l.strip().startswith("|"))


def build(sel: dict, log=_log) -> tuple[dict, list[dict]]:
    base = json.loads(_rel(sel["base_submission"]).read_text(encoding="utf-8"))
    recs_v4 = {r["id"]: r for r in json.loads(_rel(sel["base_records"]).read_text(encoding="utf-8"))}
    chunks = {c.chunk_id: c for c in get_chunks(sel.get("parser", "docling"))}
    doc = load_document(sel.get("parser", "docling"))
    contract = page_contract_names(str(PDF))
    n_pages = max(contract)
    parsers = sel.get("alt_parsers", list(ALT_PARSERS))
    texts = {P: {pt.page: pt.text for pt in parse_pdf_raw(str(PDF), P)} for P in parsers}
    docling_raw = {pt.page: pt.text for pt in parse_pdf_raw(str(PDF), "docling")}
    w = sel.get("window", {})
    out, recs = [], []
    for item in base["results"]:
        qid, ctx = item["id"], item["contexts"]
        r4 = recs_v4[qid]
        rider = r4.get("contract")
        c1 = chunks[r4["v3_ids"][0]]
        if ctx[0] == c1.text:
            kind, target = "chunk", body(ctx[0])
            same = {p: t for p, t in docling_raw.items() if contract.get(p) == contract.get(c1.page)}
            page = locate_page(target, same, c1.page)
            appendix = _is_appendix(c1.contract) or bool(_APPX_HEAD.search(ctx[0].split("\n", 1)[0]))
        elif r4.get("window") and ctx[0] == r4["window"]:
            kind, page, target = "window", doc.page_at(r4["start"]), ctx[0]
            appendix = _is_appendix(contract.get(page)) or _is_appendix(c1.contract) or \
                bool(_APPX_HEAD.search(c1.text.split("\n", 1)[0]))
        else:
            raise RuntimeError(f"{qid}: rank-1 matches neither the v3 chunk nor the v4 window")
        tpages = [p for p in (page, page + 1) if p <= n_pages]
        table = coverage(target, _table_text(docling_raw, tpages)) >= TABLE_COV
        pages = allowed_pages(page, contract, rider, n_pages)
        alt = best_alt(target, {P: [(p, texts[P].get(p, "")) for p in pages] for P in parsers},
                       min_cov=sel.get("min_alt_cov", 0.5), max_chars=w.get("max_chars", 500),
                       step=w.get("step", 20)) if pages else None
        bc = (round(coverage(target, alt["window"]), 4), round(coverage(alt["window"], target), 4)) if alt else None
        new, why = insert_alt(ctx, alt and alt["window"], bc, sel.get("material_threshold", 0.8))
        out.append({**item, "contexts": new})
        recs.append({"id": qid, "question": item["question"], "rider": rider, "rank1_kind": kind, "chunk_page": c1.page, "page": page,
                     "pages_searched": pages, "table": table, "appendix": appendix,
                     "alt_parser": alt and alt["parser"], "alt_page": alt and alt["page"],
                     "alt_cov": alt and alt["cov"], "body_cov": bc, "decision": why,
                     "alt": alt and alt["window"], "rank1": ctx[0], "contexts": new})
    log(f"[v6] {sum(r['decision'] == 'inserted' for r in recs)} alts inserted of {len(recs)}")
    return {"results": out}, recs


def _ctx(sub: dict) -> dict[str, list[str]]:
    return {r["id"]: r["contexts"] for r in sub["results"]}


def eval_check(old: dict, new: dict, recs: list[dict]) -> dict:
    items = json.loads(EVAL.read_text(encoding="utf-8"))["items"]
    res = {n: evaluate([{"id": i["id"], "golds": i["golds"], "passages": s.get(i["id"], [])} for i in items])
           for n, s in (("old", old), ("new", new))}

    def rank(s, it):
        rr = score_question(it["golds"], s.get(it["id"], []))["rr5"]
        return round(1 / rr) if rr else 0
    moved = {it["id"]: (rank(old, it), rank(new, it)) for it in items if rank(old, it) != rank(new, it)}
    by = {r["id"]: r for r in recs}
    with_alt = [it for it in items if by.get(it["id"], {}).get("decision") == "inserted"]
    alt_hits = [it["id"] for it in with_alt if any(is_hit(g, by[it["id"]]["alt"]) for g in it["golds"])]
    # 삽입 여부와 무관하게 alt 후보만 따로 본 hit 수(alt가 진짜 약관 글인지 확인)
    any_alt = [it for it in items if by.get(it["id"], {}).get("alt")]
    any_alt_hits = [it["id"] for it in any_alt if any(is_hit(g, by[it["id"]]["alt"]) for g in it["golds"])]
    return {**res, "moved": moved, "n": len(items), "with_alt": [i["id"] for i in with_alt],
            "alt_hits": alt_hits, "any_alt": len(any_alt), "any_alt_hits": any_alt_hits}


def quote_check(recs: list[dict]) -> list[dict]:
    v4 = {r["id"]: r for r in json.loads((RESULTS / "v4_safe_plus_records.json").read_text(encoding="utf-8"))}
    by = {r["id"]: r for r in recs}
    out = []
    for q in QUOTE_QS:
        r, quote = by[q], v4[q]["quote"]
        alt = r["alt"] or ""
        out.append({"id": q, "status_v4": v4[q]["status"], "decision": r["decision"], "parser": r["alt_parser"],
                    "alt_cov": r["alt_cov"], "body_cov": r["body_cov"],
                    "quote_cov_alt": round(coverage(quote, alt), 4) if alt else None,
                    "quote_cov_rank1": round(coverage(quote, r["rank1"]), 4),
                    "quote_in_alt": bool(alt) and _normalize(quote) in _normalize(alt),
                    "quote": quote})
    return out


def _md(t) -> str:
    return str(t).replace("|", "\\|").replace("\n", " ")


def _short(t: str, n: int = 80) -> str:
    t = " ".join((t or "").split())
    return t if len(t) <= n else t[:n] + "…"


def write_report(recs, ev, qc, base_name, sec, path: Path) -> None:
    ins = [r for r in recs if r["decision"] == "inserted"]
    from collections import Counter
    dec = Counter(r["decision"] for r in recs)
    L = ["# v6 report — parser-diverse rank-2 passage (no LLM)", "",
         f"- Base: {base_name}; questions: {len(recs)}; build time {sec:.0f}s; LLM calls: 0",
         f"- Questions that received an alt at rank 2: **{len(ins)}**"
         + (f" ({', '.join(r['id'] for r in ins)})" if ins else ""),
         f"- Decisions: " + ", ".join(f"{k} {v}" for k, v in sorted(dec.items())),
         f"- Alt parser among inserted: " + ", ".join(f"{k} {v}" for k, v in
                                                     sorted(Counter(r['alt_parser'] for r in ins).items())),
         f"- Inserted alts whose rank-1 is a table / appendix chunk: "
         f"{sum(r['table'] for r in ins)} table, {sum(r['appendix'] for r in ins)} appendix, "
         f"{sum(r['table'] or r['appendix'] for r in ins)} either", "",
         "## Local eval (data/eval_v2.json, official rule)", "",
         f"- {base_name}: MRR@5 {ev['old']['mrr5']:.4f} / Hit@1 {ev['old']['hit1']:.4f} / Hit@5 {ev['old']['hit5']:.4f}",
         f"- v6: MRR@5 {ev['new']['mrr5']:.4f} / Hit@1 {ev['new']['hit1']:.4f} / Hit@5 {ev['new']['hit5']:.4f}",
         "- Eval questions whose rank moved: " +
         (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["moved"].items()) if ev["moved"] else "none"),
         f"- Eval questions with an inserted alt: {len(ev['with_alt'])}; the alt alone hits gold on "
         f"{len(ev['alt_hits'])}" + (f" ({', '.join(ev['alt_hits'])})" if ev["alt_hits"] else ""),
         f"- Sanity over all eval questions with an alt candidate (inserted or not): {ev['any_alt']}; "
         f"the alt alone hits on {len(ev['any_alt_hits'])}", "",
         "## Quote-not-found questions (v4 quote vs alt)", "",
         "| id | v4 status | decision | parser | alt cov of rank-1 | body cov (fwd, rev) | quote cov rank-1 | quote cov alt | quote found in alt |",
         "|---|---|---|---|---|---|---|---|---|"]
    for q in qc:
        L.append(f"| {q['id']} | {q['status_v4']} | {q['decision']} | {q['parser']} | {q['alt_cov']} | "
                 f"{q['body_cov']} | {q['quote_cov_rank1']} | {q['quote_cov_alt']} | {q['quote_in_alt']} |")
    L += ["", "## Inserted alts", "",
          "| id | parser | rank-1 page | alt page | alt cov of rank-1 | body cov (fwd, rev) | table | appendix | rank-1 | alt |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in ins:
        L.append(f"| {r['id']} | {r['alt_parser']} | {r['page']} | {r['alt_page']} | {r['alt_cov']} | "
                 f"{r['body_cov']} | {r['table']} | {r['appendix']} | {_md(_short(r['rank1']))} | "
                 f"{_md(_short(r['alt']))} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection", default=str(SELECTION))
    ap.add_argument("--template", default=str(make_submission.TEMPLATE))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    sel = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    tag = sel.get("tag", "v6_parser")
    out = Path(args.out) if args.out else ROOT / f"submission_{tag}.json"
    protected = [p for p in ROOT.glob("submission*.json") if p.name != f"submission_{tag}.json"]
    if any(out.resolve() == p.resolve() for p in protected):
        raise SystemExit(f"refusing to overwrite {out.name}")
    t0 = time.perf_counter()
    sub, recs = build(sel)
    sec = time.perf_counter() - t0
    out.write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf-8")
    make_submission.validate_submission(str(out), args.template)
    base = json.loads(_rel(sel["base_submission"]).read_text(encoding="utf-8"))
    for a, b in zip(base["results"], sub["results"]):
        assert a["contexts"][0] == b["contexts"][0], f"{a['id']}: rank 1 changed"
    ev = eval_check(_ctx(base), _ctx(sub), recs)
    qc = quote_check(recs)
    (RESULTS / "v6_records.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")
    write_report(recs, ev, qc, Path(sel["base_submission"]).name, sec, RESULTS / "v6_report.md")
    _log(f"[v6] inserted={[r['id'] for r in recs if r['decision'] == 'inserted']} "
         f"eval old={ev['old']['mrr5']:.4f} new={ev['new']['mrr5']:.4f} moved={ev['moved']}")
    if ev["new"]["mrr5"] < 1.0:
        _log("[v6] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
