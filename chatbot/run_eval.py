"""정성 평가 실행기: 시나리오를 챗봇 흐름(run_turn)에 그대로 돌려 results/chatbot_eval_<tag>.json 에 저장한다.

실행: CHATBOT_POOL=10 .venv/bin/python -m chatbot.run_eval --tag pool10 [--groups S M N] [--workers 3]
시나리오(세션)끼리는 병렬로, 한 세션 안의 턴은 순서대로 돌린다. 턴마다 별도 Llm 인스턴스를 써서 비용·지연을 정확히 센다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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
        t0 = time.perf_counter()
        try:
            r = run_turn(turn["q"], history, scen.get("customer"), state, replace(base, llm=llm.call))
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
            "gold_hit": gold_hit, "sec": round(sec, 1), "cost": round(sum(c["cost"] for c in llm.ledger), 4),
            "llm_calls": llm.ledger, "error": err,
        })
        print(f"[{scen['id']} t{ti}] {r['status']} {sec:.0f}s ok={rows[-1]['status_ok']} gold={gold_hit}", file=sys.stderr, flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--groups", nargs="+", default=["S", "M", "N"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    scens = []
    if "S" in a.groups:
        scens += s_scenarios()
    if "M" in a.groups:
        scens += sc.M
    if "N" in a.groups:
        scens += sc.N
    base, _, pipe = build_deps()
    with ThreadPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(lambda s: run_scenario(base, s), scens) for r in part]
    OUT.mkdir(exist_ok=True)
    path = OUT / f"chatbot_eval_{a.tag}.json"
    path.write_text(json.dumps({"tag": a.tag, "pool": pipe.cfg.pool, "rows": rows}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"saved {path} ({len(rows)} turns)", file=sys.stderr)


if __name__ == "__main__":
    main()
