"""정성 평가 실행기: 시나리오를 챗봇 흐름(run_turn)에 그대로 돌려 results/chatbot_eval_<tag>.json 에 저장한다.

실행: CHATBOT_POOL=10 .venv/bin/python -m chatbot.run_eval --tag pool10 [--groups S M N] [--repeat 3] [--workers 1]
시나리오(세션)끼리는 병렬로, 한 세션 안의 턴은 순서대로 돌린다. 턴마다 별도 Llm 인스턴스를 써서 비용·지연을 정확히 센다.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from chatbot import eval_scenarios as sc
from chatbot.flow import run_turn
from chatbot.llm import Llm
from chatbot.service import build_deps
from pipeline.score import is_hit

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"


def s_scenarios() -> list[dict]:
    items = {i["id"]: i for i in json.loads((ROOT / "data" / "eval_v2.json").read_text(encoding="utf-8"))["items"]}
    out = []
    for qid in sc.S_IDS:
        it = items[qid]
        out.append({"id": f"S-{qid}", "name": it["question"][:30], "customer": None, "gold": it["golds"],
                    "turns": [{"q": it["question"], "expect": ["answered"]}]})
    return out


def run_scenario(base, scen: dict) -> list[dict]:
    history, state, rows = [], {}, []
    for ti, turn in enumerate(scen["turns"], 1):
        llm = Llm()
        spent = [0.0]

        def timed_search(*args, _s=base.search, **kwargs):
            t = time.perf_counter()
            try:
                return _s(*args, **kwargs)
            finally:
                spent[0] += time.perf_counter() - t

        t0 = time.perf_counter()
        try:
            r = run_turn(turn["q"], history, scen.get("customer"), state, replace(base, llm=llm.call, search=timed_search))
            err = None
        except Exception as e:  # 한 턴이 실패해도 나머지 평가는 계속
            r, err = {"status": "error", "answer": "", "citations": [], "standalone": "", "intent": "", "grade": None,
                      "searches": [], "state": state}, f"{type(e).__name__}: {e}"
        sec = time.perf_counter() - t0
        state = r.pop("state")
        history += [{"role": "user", "content": turn["q"]}, {"role": "assistant", "content": r["answer"]}]
        cites = r["citations"]
        gold_hit = None
        if scen.get("gold") and ti == len(scen["turns"]):
            gold_hit = any(is_hit(g, c["text"]) for g in scen["gold"] for c in cites) if cites else False
        kw = turn.get("kw")
        rows.append({
            "scenario": scen["id"], "name": scen["name"], "turn": ti, "question": turn["q"],
            "standalone": r["standalone"], "intent": r["intent"], "status": r["status"], "grade": r["grade"],
            "answer": r["answer"], "citations": [{k: c[k] for k in ("number", "page", "contract", "clause", "quote")}
                                                  for c in cites],
            "search_queries": [s["query"] for s in r["searches"]], "n_search": len(r["searches"]),
            "expect": turn["expect"], "status_ok": r["status"] in turn["expect"],
            "kw_ok": (any(k in r["standalone"] for k in kw) if kw else None),
            "gold_hit": gold_hit, "sec": round(sec, 1), "search_sec": round(spent[0], 1), "cost": round(sum(c["cost"] for c in llm.ledger), 4),
            "llm_calls": llm.ledger, "error": err,
        })
        print(f"[{scen['id']} t{ti}] {r['status']} {sec:.0f}s ok={rows[-1]['status_ok']} gold={gold_hit}", file=sys.stderr, flush=True)
    return rows


def _vote(values: list):
    """다수결. 동률이면 False(보수적). 값이 전부 None이면 None."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    t = sum(1 for v in vals if v)
    return t > len(vals) - t


def majority(runs: list[list[dict]]) -> list[dict]:
    """같은 (scenario, turn)의 여러 실행을 하나로 합친다. status_ok·gold_hit는 다수결, status는 최빈값(동률이면 첫 실행)."""
    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        for r in run:
            groups.setdefault((r["scenario"], r["turn"]), []).append(r)
    out = []
    for rs in groups.values():
        statuses = [r["status"] for r in rs]
        top = max(Counter(statuses).values())
        status = next(s for s in statuses if Counter(statuses)[s] == top)
        out.append({**rs[0], "status": status, "statuses": statuses,
                    "status_ok": bool(_vote([r["status_ok"] for r in rs])),
                    "gold_hit": _vote([r["gold_hit"] for r in rs])})
    return out


def _median(xs: list[float]):
    return round(statistics.median(xs), 1) if xs else None


def step_seconds(rows: list[dict]) -> dict[str, float]:
    """LLM 단계명별(llm_calls의 step) 중앙값 + "search" + "turn"."""
    by: dict[str, list[float]] = {}
    for r in rows:
        for c in r.get("llm_calls") or []:
            by.setdefault(c["step"], []).append(c["sec"])
    out = {k: _median(v) for k, v in by.items()}
    out["search"] = _median([r["search_sec"] for r in rows if r.get("search_sec") is not None])
    out["turn"] = _median([r["sec"] for r in rows])
    return out


def summarize(rows_majority: list[dict], all_rows: list[dict]) -> dict:
    grp = lambda r: r["scenario"][0]
    orig = [r for r in rows_majority if grp(r) in "SMN"]
    new = [r for r in rows_majority if grp(r) == "X"]
    pick = lambda ids: [r for r in rows_majority if r["scenario"] in ids]
    n_runs = max(1, len(all_rows) // max(1, len(rows_majority)))
    secs = [r["sec"] for r in all_rows]
    return {
        "status_ok_31": sum(r["status_ok"] for r in orig), "status_ok_31_total": len(orig),
        "status_ok_new": sum(r["status_ok"] for r in new), "status_ok_new_total": len(new),
        "needs_info_ok": sum(r["status_ok"] for r in pick({"N4", "N5"})),
        "scope_ok": sum(r["status_ok"] for r in pick({"N2", "S-q049"})),
        "gold_hit": sum(1 for r in rows_majority if r["gold_hit"] is True),
        "gold_total": sum(1 for r in rows_majority if r["gold_hit"] is not None),
        "turn_median": _median(secs), "turn_max": max(secs) if secs else None,
        "cost": round(sum(r["cost"] for r in all_rows) / n_runs, 4),
        "over_ask": [(r["scenario"], r["turn"]) for r in rows_majority
                     if r["expect"] == ["answered"] and r["status"] == "needs_info"],
        "n_runs": n_runs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--groups", nargs="+", default=["S", "M", "N", "X"])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    scens = []
    if "S" in a.groups:
        scens += s_scenarios()
    for g, lst in (("M", sc.M), ("N", sc.N), ("X", sc.X)):
        if g in a.groups:
            scens += lst
    base, _, pipe = build_deps()
    base.search("보험금 지급", 5, None)  # warm-up: 첫 호출의 모델·인덱스 로딩이 시간 측정에 섞이지 않게
    OUT.mkdir(exist_ok=True)
    runs = []
    for i in range(1, a.repeat + 1):
        with ThreadPoolExecutor(a.workers) as ex:
            rows = [r for part in ex.map(lambda s: run_scenario(base, s), scens) for r in part]
        runs.append(rows)
        path = OUT / f"chatbot_eval_{a.tag}_r{i}.json"
        path.write_text(json.dumps({"tag": a.tag, "run": i, "pool": pipe.cfg.pool, "rows": rows},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"saved {path} ({len(rows)} turns)", file=sys.stderr)
    all_rows = [r for run in runs for r in run]
    summary = {**summarize(majority(runs), all_rows), "step_seconds": step_seconds(all_rows),
               "tag": a.tag, "pool": pipe.cfg.pool, "repeat": a.repeat}
    spath = OUT / f"chatbot_eval_{a.tag}_summary.json"
    spath.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {spath}", file=sys.stderr)


if __name__ == "__main__":
    main()
