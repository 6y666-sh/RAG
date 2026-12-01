"""v2 실험 러너: retrieve_v2 파이프라인 변형을 tune/val에서 평가해 results/v2_grid.json 에 쌓는다.

- 변형 이름: <first>_rerank_p<pool>[+qr][+llm-sonnet|+llm-opus]+cf (retrieve_v2.V2Config.name)
- 행: variant, split, mrr5, hit1, hit5, n, sec_per_query, recall_pool(정답 청크가 bge pool에 있는 비율),
  recall_topn(LLM 변형: bge 상위 top_n 안), llm_cost_usd(이 분할에서 쓰인 호출들의 저장 비용 합 = 캐시 없이
  돌렸을 때 비용), llm_calls.
- sec_per_query: 임베딩 캐시 있음 / 재정렬·LLM 캐시 없음 기준. 실측 검색 시간에서 실제 CrossEncoder 계산
  시간을 빼고, 사용한 쌍의 저장된 계산 시간 + 사용한 LLM 호출의 저장된 duration_ms를 더한다.
- 질문별 결과는 results/v2_questions.json[<variant>|<split>].
- CLI: python -m pipeline.run_v2 --variants fusion3_rerank_p30+cf ... --splits tune val [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from pipeline import retrieve_v2
from pipeline.evalset import question_contract
from pipeline.retrieve_v2 import V2Config, V2Pipeline, ledger, make_first_stage
from pipeline.run_grid import contract_names, get_chunks, load_split
from pipeline.score import TOP_K, evaluate, is_hit, score_question

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
GRID = RESULTS / "v2_grid.json"
QUESTIONS = RESULTS / "v2_questions.json"
PARSER = "docling"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parse_variant(name: str) -> V2Config:
    m = re.fullmatch(r"(fusion3|hybrid)_rerank_p(\d+)(\+qr)?(?:\+llm-(sonnet|opus)(?:@n(\d+))?)?(\+cf)?",
                     name.strip())
    if not m:
        raise ValueError(f"bad variant {name!r}")
    llm = f"claude-{m.group(4)}-5-5" if m.group(4) else None
    return V2Config(m.group(1), int(m.group(2)), bool(m.group(3)), llm,
                    int(m.group(5)) if m.group(5) else retrieve_v2.LLM_TOP_N, bool(m.group(6)))


_FIRST: dict[str, object] = {}


def make_pipeline(cfg: V2Config) -> V2Pipeline:
    chunks = get_chunks(PARSER)
    if cfg.first_stage not in _FIRST:
        _FIRST[cfg.first_stage] = make_first_stage(cfg.first_stage, chunks)
    return V2Pipeline(chunks, cfg, first=_FIRST[cfg.first_stage])


def _gold_rank(golds: list[str], chunks) -> int | None:
    for r, c in enumerate(chunks, 1):
        if any(is_hit(g, c.text) for g in golds):
            return r
    return None


def run_variant(cfg: V2Config, questions: list[dict], workers: int = 6) -> dict:
    chunks = get_chunks(PARSER)
    names = contract_names(chunks)
    pipe = make_pipeline(cfg)
    qc = [(q["question"], question_contract(q["question"], names) if cfg.contract_filter else None)
          for q in questions]
    pipe.first.ranked("워밍업", 1)
    retrieve_v2.prefetch_llm(pipe, qc, workers=workers, log=_log)
    items, secs, details, costs, calls = [], [], [], [], 0
    pool_hits, topn_hits = [], []
    for q, (question, contract) in zip(questions, qc):
        ledger().clear()
        t0 = time.perf_counter()
        out = pipe.search(question, TOP_K, contract)
        wall = time.perf_counter() - t0
        L = list(ledger())
        llm_wall_new = sum(e["sec"] for e in L if not e["cached"])
        sec = max(0.0, wall - pipe.last["ce_miss_wall"] - llm_wall_new) + pipe.last["ce_cold_sec"] \
            + sum(e["sec"] for e in L)
        secs.append(sec)
        costs.append(sum(e["cost"] for e in L))
        calls += len(L)
        passages = [c.text for c in out]
        items.append({"id": q["id"], "golds": q["golds"], "passages": passages})
        s = score_question(q["golds"], passages)
        rank = round(1 / s["rr5"]) if s["rr5"] else None
        pool_rank = _gold_rank(q["golds"], pipe.last["pool"])
        bge_rank = _gold_rank(q["golds"], pipe.last["bge"])
        pool_hits.append(pool_rank is not None)
        topn_hits.append(bge_rank is not None and bge_rank <= cfg.top_n)
        details.append({"id": q["id"], "rank": rank, "bge_rank": bge_rank, "pool_rank": pool_rank,
                        "chunk_ids": [c.chunk_id for c in out], "filter_contract": contract,
                        "rewrites": pipe.last.get("rewrites")})
    res = evaluate(items)
    row = {"variant": cfg.name(), "config": cfg.to_dict(), **res,
           "sec_per_query": float(np.mean(secs)) if secs else 0.0,
           "recall_pool": float(np.mean(pool_hits)) if pool_hits else 0.0,
           "llm_cost_usd": float(sum(costs)), "llm_calls": calls, "details": details}
    if cfg.llm:
        row["recall_topn"] = float(np.mean(topn_hits))
    return row


def _read(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_row(split: str, row: dict, stage: str) -> None:
    rows = [r for r in _read(GRID, []) if not (r["variant"] == row["variant"] and r["split"] == split)]
    rows.append({"stage": stage, "split": split, **{k: v for k, v in row.items() if k != "details"}})
    rows.sort(key=lambda r: (r["stage"], r["variant"], r["split"]))
    _write(GRID, rows)
    qd = _read(QUESTIONS, {})
    qd[f"{row['variant']}|{split}"] = row["details"]
    _write(QUESTIONS, qd)


def table(variants: list[str]) -> str:
    rows = {(r["variant"], r["split"]): r for r in _read(GRID, [])}
    L = ["| variant | tune MRR@5 | tune Hit@1 | tune Hit@5 | val MRR@5 | val Hit@1 | val Hit@5 | "
         "recall@pool t/v | sec/q | LLM cost (tune+val, cold) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        t, va = rows.get((v, "tune")), rows.get((v, "val"))
        cells = [f"`{v}`"]
        for r in (t, va):
            cells += [f"{r['mrr5']:.4f}", f"{r['hit1']:.4f}", f"{r['hit5']:.4f}"] if r else ["-"] * 3
        cells.append("/".join(f"{r['recall_pool']:.3f}" if r else "-" for r in (t, va)))
        secs = [r["sec_per_query"] for r in (t, va) if r]
        cells.append(f"{np.mean(secs):.2f}" if secs else "-")
        cells.append(f"${sum(r['llm_cost_usd'] for r in (t, va) if r):.2f}")
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["tune", "val"])
    ap.add_argument("--stage", default="A")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    cfgs = [parse_variant(v) for v in args.variants]
    for cfg in cfgs:
        for split in args.splits:
            qs = load_split(split)
            t0 = time.perf_counter()
            row = run_variant(cfg, qs, workers=args.workers)
            save_row(split, row, args.stage)
            _log(f"[v2] {cfg.name():40s} {split:4s} mrr5={row['mrr5']:.4f} hit1={row['hit1']:.4f} "
                 f"hit5={row['hit5']:.4f} recall_pool={row['recall_pool']:.3f} "
                 f"sec/q={row['sec_per_query']:.2f} llm=${row['llm_cost_usd']:.2f} "
                 f"spent_total=${retrieve_v2.spent_usd():.2f} (run {time.perf_counter() - t0:.0f}s)")
    print(table([c.name() for c in cfgs]))


if __name__ == "__main__":
    main()
