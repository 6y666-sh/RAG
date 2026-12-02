"""v11 러너: Sonnet 두 번째 답 포함 여부 판정 + 합성 답 창 → submission_v11_deeper.json.

기준: submission_v10_answerable.json. 바뀌지 않는 문항은 기준과 바이트까지 같다(문항 객체를 그대로 쓴다).
대상 문항(우선순위 순; 비용 한도를 넘으면 뒤쪽을 건너뛰고 보고한다):
  1. v10 플래그였지만 바뀌지 않은 문항(합성 창 규칙: 두 번 모두 창을 골라야 함)
  2. Sonnet만 플래그한 문항(넓은 재검색 규칙: 두 번 일치한 1위 아닌 문단, 창 포함)
  3. 여러 부분을 묻는 질문(합성 창 규칙)
출력: submission_v11_deeper.json, results/v11_records.json, results/v11_report.md, results/v11_review.html.
CLI: python -m pipeline.run_v11 [--stage sonnet|dry|full]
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

from pipeline import answerable_v10 as av, composite_v11 as cv, make_submission, patch_v9, retrieve_v2
from pipeline.chunk import Chunk
from pipeline.retrieve_v2 import SONNET
from pipeline.run_grid import _same_contract
from pipeline.run_v5 import _md, _short, eval_check
from pipeline.run_v10 import WideSearch
from pipeline.score import score_question

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BASE = ROOT / "submission_v10_answerable.json"
OUT = ROOT / "submission_v11_deeper.json"
EVAL = ROOT / "data" / "eval_v2.json"
V10_RECORDS = RESULTS / "v10_answerable_records.json"
RECORDS = RESULTS / "v11_records.json"
SPEND_ALLOW = 15.0
SEED1_RESERVE = 2.0
GROUPS = ("v10_leftover", "sonnet_only", "multi_part")


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _par(fn, jobs, workers):
    with ThreadPoolExecutor(max(1, workers)) as ex:
        return list(ex.map(fn, jobs))


def _guard(est: float, stage: str) -> None:
    sp, cap = retrieve_v2.spent_usd(), retrieve_v2.SPEND_CAP_USD
    _log(f"[v11] {stage}: est ${est:.2f}; spent {sp:.2f} / cap {cap:.2f}")
    if sp + est > cap:
        raise retrieve_v2.BudgetExceeded(f"v11 {stage} would exceed cap: {sp:.2f} + {est:.2f} > {cap:.2f}")


def targets(items, opus_flags: dict[str, list[str]], v10_decision: dict[str, str],
            sonnet_flags: dict[str, list[str]]) -> dict[str, str]:
    """id -> 그룹(우선순위가 높은 그룹 하나)."""
    out = {}
    for it in items:
        q = it["id"]
        if opus_flags.get(q) and v10_decision.get(q) != "accepted":
            out[q] = "v10_leftover"
        elif sonnet_flags.get(q) and not opus_flags.get(q):
            out[q] = "sonnet_only"
        elif cv.is_multi_part(it["question"]):
            out[q] = "multi_part"
    return out


class Composer:
    def __init__(self, ws: WideSearch):
        import pymupdf

        self.ws = ws
        with pymupdf.open(av_pdf()) as doc:
            self.pages = {i + 1: doc[i].get_text().split("\n") for i in range(doc.page_count)}
        self.cn = {patch_v9.norm(v) for v in ws.page_names.values()}

    def allowed(self, contract: str | None):
        if contract is None:
            return None
        return {p for p, n in self.ws.page_names.items() if _same_contract(Chunk("", "", p, n, "", ""), contract)}

    def window(self, quotes: list[str], contract: str | None) -> dict | None:
        return cv.composite_window(self.pages, quotes, self.allowed(contract), self.cn)


def av_pdf():
    from pipeline.run_grid import PDF
    return PDF


def decide(r: dict) -> None:
    text = {c.cid: c.text for c in r["_cands"]}
    r["picks"] = [x["pick"] for x in r.get("runs", [])]
    if r["group"] == "sonnet_only":
        if not r["picks"]:
            r["decision"], a = "not_judged", None
        else:
            r["decision"], a = av.decide_picks(r["picks"], text, r["old"][0])
    else:
        if r["window_cid"] is not None and not r["picks"] and not av.is_rank1(text[r["window_cid"]], r["old"][0]):
            r["decision"], a = "not_judged", None
        else:
            r["decision"], a = cv.decide_window(r["picks"], text, r["old"][0], r["window_cid"])
    r["new_text"] = text[a] if a else None
    if a:
        c = next(c for c in r["_cands"] if c.cid == a)
        r["pick"] = {"cid": a, "source": c.source, "ref": c.ref, "old_rank": c.rank}


def write_report(items, opus, sonnet, tg, recs, skipped, ev, cost, path: Path) -> None:
    ids = [it["id"] for it in items]
    both = [q for q in ids if opus[q] and sonnet[q]["flags"]]
    o_only = [q for q in ids if opus[q] and not sonnet[q]["flags"]]
    s_only = [q for q in ids if sonnet[q]["flags"] and not opus[q]]
    acc = [r for r in recs if r["decision"] == "accepted"]
    dec: dict[str, int] = {}
    for r in recs:
        dec[r["decision"]] = dec.get(r["decision"], 0) + 1
    L = ["# v11 report — composite answer windows + Sonnet second answerability pass", "",
         f"- Baseline: {BASE.name}; output: {OUT.name}",
         f"- Sonnet ({SONNET}) judged all {len(ids)} questions on the v10 contexts with the v10 step-1 prompt.",
         f"- Flags: both models {len(both)}, Opus (v10) only {len(o_only)}, **Sonnet only {len(s_only)}**",
         "- Targets: " + ", ".join(f"{g} {sum(v == g for v in tg.values())}" for g in GROUPS)
         + f"; skipped for budget: {', '.join(skipped) or 'none'}",
         f"- Composite windows built: {sum(r['window'] is not None for r in recs)} / {len(recs)} "
         f"(quotes complete: {sum(r['quote']['complete'] for r in recs)})",
         "- Decisions: " + ", ".join(f"{k}: {v}" for k, v in sorted(dec.items(), key=lambda x: -x[1])),
         f"- Accepted changes: **{len(acc)}**",
         "- Eval-guard reverts: " + (", ".join(r["id"] for r in recs if r["decision"] == "eval_reverted") or "none"),
         f"- LLM cost of this task (all v11 calls, data/cache/llm_v11/): ${cost:.2f}", "",
         "## Sonnet vs Opus flags", "", "| id | Opus v10 flags | Sonnet flags | Sonnet answer_in | v11 group |",
         "|---|---|---|---|---|"]
    for q in ids:
        if opus[q] or sonnet[q]["flags"]:
            L.append(f"| {q} | {'+'.join(opus[q]) or '-'} | {'+'.join(sonnet[q]['flags']) or '-'} | "
                     f"{sonnet[q]['answer_in']} | {tg.get(q, '-')} |")
    L += ["", f"Sonnet-only: {', '.join(s_only) or 'none'}", "",
          "## Regression guard (data/eval_v2.json)", "",
          f"- {BASE.name}: MRR@5 {ev['old']['mrr5']:.4f} / Hit@1 {ev['old']['hit1']:.4f} / Hit@5 {ev['old']['hit5']:.4f}",
          f"- v11: MRR@5 {ev['new']['mrr5']:.4f} / Hit@1 {ev['new']['hit1']:.4f} / Hit@5 {ev['new']['hit5']:.4f}",
          "- Eval questions touched: " + (", ".join(f"{r['id']} rr5 {r['eval_rr5'][0]:.2f}->{r['eval_rr5'][1]:.2f}"
                                                   for r in recs if r.get("eval_rr5")) or "none"),
          "- Eval questions whose rank moved: "
          + (", ".join(f"{q} {a}->{b}" for q, (a, b) in ev["moved"].items()) if ev["moved"] else "none"), "",
          "## Accepted changes", ""]
    if not acc:
        L.append("none")
    for r in acc:
        L += [f"### {r['id']} ({r['group']}) — {_md(r['question'])}", "",
              f"- new rank-1 ({r['pick']['source']} `{r['pick']['ref']}`"
              + (f", old rank {r['pick']['old_rank'] + 1}" if r['pick']['old_rank'] is not None else "") + "): "
              f"{_md(_short(r['new_text'], 260))}",
              f"- old rank-1: {_md(_short(r['old'][0], 260))}",
              f"- quotes: " + " / ".join(_md(_short(q['quote'], 80)) for q in r["quote"]["quotes"])]
        for x in r["runs"]:
            L.append(f"- Opus seed {x['seed']} pick {x['pick']}: {_md(_short(x['reason'], 300))}")
        L.append("")
    L += ["## All targets", "", "| id | group | quotes complete | window | candidates | picks | decision |",
          "|---|---|---|---|---|---|---|"]
    for r in recs:
        w = r["window"]
        L.append(f"| {r['id']} | {r['group']} | {r['quote']['complete']} | "
                 f"{('p' + '+'.join(map(str, w['pages'])) + ' ' + str(r['window_cid'])) if w else '-'} | "
                 f"{len(r['_cands'])} | {' / '.join(str(p) for p in r['picks']) or '-'} | {r['decision']} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_review(recs, path: Path) -> None:
    e = html.escape
    acc = [r for r in recs if r["decision"] == "accepted"]
    other = [r for r in recs if r["decision"] != "accepted" and r["window"]]

    def sec(r):
        cand = {x.cid: x for x in r["_cands"]}
        runs = "".join(f"<li><b>seed {x['seed']}</b> → {e(str(x['pick']))}"
                       + (f" ({e(cand[x['pick']].source)} {e(cand[x['pick']].ref)})" if x['pick'] else "")
                       + f": {e(x['reason'])}</li>" for x in r.get("runs", []))
        shown = r["new_text"] or (r["window"]["text"] if r["window"] else "—")
        quotes = "".join(f"<li>{e(q['quote'])}</li>" for q in r["quote"]["quotes"])
        return f"""<section class="q"><h2>{e(r['id'])} — {e(r['question'])}</h2>
<p class="meta">group {e(r['group'])} · decision <b>{e(r['decision'])}</b> · quotes complete {r['quote']['complete']}
· contract {e(str(r['contract']))}</p>
<ul class="quotes">{quotes}</ul>
<div class="pair"><div class="col"><h3>{'new rank-1' if r['new_text'] else 'composite window'}</h3><pre>{e(shown)}</pre></div>
<div class="col"><h3>old rank-1 ({e(BASE.name)})</h3><pre>{e(r['old'][0])}</pre></div></div>
<ul class="runs">{runs}</ul></section>"""

    path.write_text(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>v11 composite review</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --card:#f5f5f7; --line:#ddd; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141414; --fg:#eee; --muted:#aaa; --card:#1f1f1f; --line:#333; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
.q {{ border-top:1px solid var(--line); padding:12px 0; }} h2 {{ font-size:17px; margin:0 0 4px; }}
h3 {{ font-size:14px; margin:0 0 6px; }} .meta {{ color:var(--muted); font-size:13px; margin:0 0 8px; }}
.quotes {{ color:var(--muted); font-size:13px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }} @media (max-width:700px) {{ .pair {{ grid-template-columns:1fr; }} }}
.col {{ background:var(--card); border-radius:8px; padding:10px; min-width:0; }} .runs {{ font-size:14px; }}
pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font:13px/1.5 ui-monospace, monospace; }}
</style></head><body><h1>v11 accepted changes ({len(acc)})</h1>
{''.join(sec(r) for r in acc) or '<p>No changes.</p>'}
<h1>Composite windows not accepted ({len(other)})</h1>
{''.join(sec(r) for r in other)}</body></html>
""", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("sonnet", "dry", "full"), default="full")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    os.environ["DISABLE_PROMPT_CACHING"] = "1"
    if args.stage == "full" and OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT.name}")
    baseline = retrieve_v2.spent_usd()
    v11_before = retrieve_v2.cached_cost([cv.V11_CACHE])
    retrieve_v2.SPEND_CAP_USD = float(os.environ.get("V11_SPEND_CAP_USD", baseline - v11_before + SPEND_ALLOW))
    t0 = time.perf_counter()
    base_text = BASE.read_text(encoding="utf-8")
    base_data = json.loads(base_text)
    assert json.dumps(base_data, ensure_ascii=False, indent=1) == base_text, "baseline does not round-trip"
    base = {r["id"]: r["contexts"] for r in base_data["results"]}
    items = [{"id": r["id"], "question": r["question"]} for r in base_data["results"]]
    v10 = json.loads(V10_RECORDS.read_text(encoding="utf-8"))
    opus = {q: c["flags"] for q, c in v10["checks"].items()}
    v10_dec = {r["id"]: r["decision"] for r in v10["records"]}

    # 2. Sonnet 판정
    todo = [it for it in items if not av.check_cached(it["question"], base[it["id"]], SONNET, cv.V11_CACHE)]
    _guard(sum(av.check_est_usd(it["question"], base[it["id"]]) for it in todo),
           f"sonnet check ({len(items)} calls, {len(todo)} uncached; Opus-priced estimate)")
    res = _par(lambda it: av.check(it["question"], base[it["id"]], SONNET, cache_dir=cv.V11_CACHE), items,
               args.workers)
    sonnet = {}
    for it, r in zip(items, res):
        r["flags"] = av.flag_categories(r)
        sonnet[it["id"]] = r
    s_only = [it["id"] for it in items if sonnet[it["id"]]["flags"] and not opus[it["id"]]]
    _log(f"[v11] sonnet flags {sum(bool(s['flags']) for s in sonnet.values())}; sonnet-only {s_only}; "
         f"v11 cost so far {retrieve_v2.cached_cost([cv.V11_CACHE]):.2f} ({time.perf_counter() - t0:.0f}s)")
    if args.stage == "sonnet":
        print("SONNET")
        return

    # 1. 대상 · 후보 · 인용
    tg = targets(items, opus, v10_dec, {q: s["flags"] for q, s in sonnet.items()})
    order = sorted(tg, key=lambda q: (GROUPS.index(tg[q]), q))
    qtext = {it["id"]: it["question"] for it in items}
    ws = WideSearch()
    comp = Composer(ws)
    recs = []
    for q in order:
        cands, info = ws.candidates(qtext[q], base[q])
        recs.append({"id": q, "question": qtext[q], "group": tg[q], "contract": info["contract"], "old": base[q],
                     "_cands": cands, "cand_info": info})
    # 비용 한도 안에서 우선순위대로 자른다(인용 + seed 0 판정 추정).
    room = retrieve_v2.SPEND_CAP_USD - retrieve_v2.spent_usd() - SEED1_RESERVE
    kept, skipped, acc_est = [], [], 0.0
    for r in recs:
        shown = cv.quote_pool(r["_cands"])
        e = (0 if cv.quote_cached(r["question"], shown) else cv.quote_est_usd(r["question"], shown)) + \
            av.pick_est_usd(r["question"], r["_cands"]) * (1 if r["group"] == "sonnet_only" else 0.6)
        if acc_est + e <= room:
            kept.append(r)
            acc_est += e
        else:
            skipped.append(r["id"])
    recs = kept
    _log(f"[v11] targets {len(order)}: " + ", ".join(f"{g} {sum(v == g for v in tg.values())}" for g in GROUPS)
         + f"; kept {len(recs)}, skipped {skipped}; est ${acc_est:.2f}")
    if args.stage == "dry":
        print("DRY")
        return
    _guard(sum(cv.quote_est_usd(r["question"], cv.quote_pool(r["_cands"])) for r in recs
               if not cv.quote_cached(r["question"], cv.quote_pool(r["_cands"]))), f"quotes ({len(recs)})")
    qres = _par(lambda r: cv.quote(r["question"], cv.quote_pool(r["_cands"])), recs, args.workers)
    for r, qr in zip(recs, qres):
        r["quote"] = qr
        r["window"], r["window_cid"] = None, None
        if qr["complete"]:
            w = comp.window([x["quote"] for x in qr["quotes"]], r["contract"])
            if w is not None:
                w["text"] = av.finalize(w["text"])
                r["window"] = w
                r["_cands"], r["window_cid"] = cv.add_window(r["_cands"], w["text"], f"p{w['page']}:l{w['start']}")
    _log(f"[v11] windows built {sum(r['window'] is not None for r in recs)} / {len(recs)}")

    # 판정: sonnet_only는 언제나, 나머지는 창이 있고 1위에 이미 담겨 있지 않을 때만.
    def needs_judge(r):
        if r["group"] == "sonnet_only":
            return True
        if r["window_cid"] is None:
            return False
        return not av.is_rank1(next(c.text for c in r["_cands"] if c.cid == r["window_cid"]), r["old"][0])

    j0 = [r for r in recs if needs_judge(r)]
    _guard(sum(av.pick_est_usd(r["question"], r["_cands"]) for r in j0
               if not av.pick_cached(r["question"], r["_cands"], 0, cache_dir=cv.V11_CACHE)), f"judge seed 0 ({len(j0)})")
    for r, x in zip(j0, _par(lambda r: av.pick(r["question"], r["_cands"], 0, cache_dir=cv.V11_CACHE), j0,
                             args.workers)):
        r["runs"] = [x]

    def needs_seed1(r):
        text = {c.cid: c.text for c in r["_cands"]}
        p = r["runs"][0]["pick"]
        if p is None or av.is_rank1(text[p], r["old"][0]):
            return False
        return r["group"] == "sonnet_only" or p == r["window_cid"] or av.same_passage(text[p], text[r["window_cid"]])

    j1 = [r for r in j0 if needs_seed1(r)]
    _guard(sum(av.pick_est_usd(r["question"], r["_cands"]) for r in j1
               if not av.pick_cached(r["question"], r["_cands"], 1, cache_dir=cv.V11_CACHE)), f"judge seed 1 ({len(j1)})")
    for r, x in zip(j1, _par(lambda r: av.pick(r["question"], r["_cands"], 1, cache_dir=cv.V11_CACHE), j1,
                             args.workers)):
        r["runs"].append(x)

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
    cost = retrieve_v2.cached_cost([cv.V11_CACHE])
    for r in recs:
        r["eval_q"] = r["id"] in golds
        r.setdefault("runs", [])
        r["candidates"] = [{"cid": c.cid, "source": c.source, "ref": c.ref, "rank": c.rank} for c in r["_cands"]]
    dump = {"sonnet": {q: {**s, "question": qtext[q]} for q, s in sonnet.items()}, "targets": tg,
            "skipped": skipped, "records": [{k: v for k, v in r.items() if k != "_cands"} for r in recs],
            "cost_usd": cost}
    RECORDS.write_text(json.dumps(dump, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_report(items, opus, sonnet, tg, recs, skipped, ev, cost, RESULTS / "v11_report.md")
    write_review(recs, RESULTS / "v11_review.html")
    _log(f"[v11] accepted {sorted(new_top)}; eval {ev['old']['mrr5']:.4f}->{ev['new']['mrr5']:.4f}; "
         f"cost ${cost:.2f} ({time.perf_counter() - t0:.0f}s)")
    if ev["new"]["mrr5"] < 1.0:
        _log("[v11] REGRESSION: local eval MRR@5 < 1.000")
    print("OK")


if __name__ == "__main__":
    main()
