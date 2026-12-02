"""v5 (실험 A): 후보를 넓힌 뒤(bge top-40) Opus가 다시 5개를 고른다.

1. 1단계: Fusion3(BM25 + e5 + bge-m3 RRF)를 원 질문과 캐시된 재작성 2개에 돌려 RRF로 합친다
   (retrieve_v2.V2Pipeline의 rewrite 경로 그대로), 특약 필터는 v2와 같다(깊이 200에서 특약 청크로 pool).
2. bge-reranker-v2-m3로 상위 40개를 원 질문으로 점수 매긴다(RerankCache).
3. claude-opus-5-5가 bge 순서의 40개 중 5개를 고른다(v2와 같은 RERANK_SYSTEM/SCHEMA/프롬프트).
   캐시 키 = ["llm_rerank_wide", "top_n=40", 질문, 후보 id...] — v2 top-20 키와 겹치지 않는다.
   고른 id 뒤에 나머지를 bge 순서로 붙이고 특약 필터를 다시 건다.
4. 2~5위는 v3와 똑같이 다양화(retrieve_v3.diversify).
5. v4 창 문항(selection의 window_ids): 새 1위 청크가 v3 1위 청크와 같으면 v4_safe_plus contexts를
   그대로 쓰고, 다르면 새 결과를 쓰고 기록한다.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable

from pipeline import retrieve_v2
from pipeline.chunk import Chunk
from pipeline.retrieve_v2 import (
    LLM_PICK,
    LLM_RERANK_CACHE,
    OPUS,
    RERANK_SCHEMA,
    RERANK_SYSTEM,
    V2Config,
    V2Pipeline,
    ledger,
    rerank_prompt,
)
from pipeline.retrieve_v3 import contract_order, diversify

ROOT = Path(__file__).resolve().parent.parent
WIDE_TOP_N = 40
WIDE_POOL = 40
# 호출 1회 비용 추정(실행 전 한도 점검용). selection의 est_call_usd가 있으면 그것을 쓴다.
EST_WIDE_USD = 0.18


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def v5_config(sel: dict) -> V2Config:
    return V2Config(first_stage="fusion3", pool=int(sel.get("pool", WIDE_POOL)), rewrite=True, llm=None,
                    top_n=int(sel.get("top_n", WIDE_TOP_N)), contract_filter=bool(sel.get("contract_filter", True)))


# ---------- 후보 ----------

def wide_candidates(pipe: V2Pipeline, question: str, contract: str | None) -> list[Chunk]:
    """bge 점수 순(특약 필터 순서) 후보 전체(pool개). pipe.cfg.llm 은 None 이어야 한다."""
    assert not pipe.cfg.llm
    pipe.search(question, LLM_PICK, contract)
    return list(pipe.last["bge"])


# ---------- Opus 고르기 (캐시) ----------

def pick_cache_key(question: str, cands: list[Chunk], top_n: int = WIDE_TOP_N) -> list[str]:
    shown = cands[:top_n]
    return ["llm_rerank_wide", f"top_n={top_n}", question, *[c.chunk_id for c in shown]]


def _key_path(question: str, cands: list[Chunk], model: str, top_n: int, cache_dir: Path) -> Path:
    user = rerank_prompt(question, list(cands[:top_n]))
    parts = pick_cache_key(question, cands, top_n)
    key = hashlib.sha256("\x00".join([model, *parts, RERANK_SYSTEM, user]).encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{key[:40]}.json"


def is_pick_cached(question: str, cands: list[Chunk], model: str = OPUS, *, top_n: int = WIDE_TOP_N,
                   cache_dir: Path = LLM_RERANK_CACHE) -> bool:
    return _key_path(question, cands, model, top_n, cache_dir).exists()


def pick_wide(question: str, cands: list[Chunk], model: str = OPUS, *, top_n: int = WIDE_TOP_N,
              cache_dir: Path = LLM_RERANK_CACHE) -> list[str]:
    """LLM이 고른 유효 id(보인 후보에 있고 중복 없음, 최대 LLM_PICK개)를 순서대로."""
    shown = list(cands[:top_n])
    if not shown:
        return []
    out, meta = retrieve_v2._cached_call(cache_dir, pick_cache_key(question, cands, top_n), RERANK_SYSTEM,
                                         rerank_prompt(question, shown), model, RERANK_SCHEMA)
    ledger().append({"kind": "llm_rerank_wide", "model": model, **meta})
    valid = {c.chunk_id for c in shown}
    ids: list[str] = []
    for cid in out.get("ids", []):
        cid = cid.strip() if isinstance(cid, str) else cid
        if cid in valid and cid not in ids:
            ids.append(cid)
        if len(ids) >= LLM_PICK:
            break
    return ids


# ---------- 문항 결정 ----------

def final_chunks(ids: list[str], bge: list[Chunk], contract: str | None, k: int = LLM_PICK) -> list[Chunk]:
    by_id = {c.chunk_id: c for c in bge}
    head = [by_id[i] for i in ids if i in by_id]
    order = contract_order(head + [c for c in bge if c not in head], contract)
    return diversify(order, contract, k)


def apply_window_rule(qid: str, new: list[Chunk], v3_top1: str | None, old_contexts: list[str] | None,
                      window_ids: set[str]) -> tuple[list[str], bool | None]:
    """(contexts, kept). kept: 창 문항이 아니면 None, 창 문항이면 v4 contexts를 유지했는지."""
    texts = [c.text for c in new]
    if qid not in window_ids:
        return texts, None
    if new and new[0].chunk_id == v3_top1 and old_contexts:
        return list(old_contexts), True
    return texts, False


# ---------- 전체 실행 ----------

def build_records(items: list[dict], sel: dict, log: Callable[[str], None] | None = _log,
                  workers: int = 6) -> list[dict]:
    """selection_v5_wide.json으로 템플릿 문항마다 v5 기록(contexts 포함)을 만든다."""
    from concurrent.futures import ThreadPoolExecutor

    from pipeline.evalset import question_contract
    from pipeline.run_grid import contract_names, get_chunks

    log = log or (lambda m: None)
    t0 = time.perf_counter()
    cap = float(sel.get("spend_baseline_usd", 0.0)) + float(sel.get("spend_cap_usd", 25.0))
    retrieve_v2.SPEND_CAP_USD = cap
    model = sel.get("model", OPUS)
    top_n = int(sel.get("top_n", WIDE_TOP_N))
    chunks = get_chunks(sel.get("parser", "docling"))
    names = contract_names(chunks)
    cfg = v5_config(sel)
    pipe = V2Pipeline(chunks, cfg)
    qs = [(it["question"], question_contract(it["question"], names) if cfg.contract_filter else None)
          for it in items]

    with ThreadPoolExecutor(workers) as ex:
        rws = list(ex.map(pipe.rewriter, [q for q, _ in qs]))
    log(f"[v5] rewrites ready ({len(rws)}); spent {retrieve_v2.spent_usd():.2f}")

    bges, rewrites = [], []
    for i, (q, contract) in enumerate(qs, 1):
        bges.append(wide_candidates(pipe, q, contract))
        rewrites.append(pipe.last.get("rewrites", []))
        if i % 10 == 0 or i == len(qs):
            log(f"[v5] bge candidates {i}/{len(qs)} ({time.perf_counter() - t0:.0f}s)")
    t_bge = time.perf_counter() - t0

    todo = [(q, b) for (q, _), b in zip(qs, bges) if not is_pick_cached(q, b, model, top_n=top_n)]
    est = float(sel.get("est_call_usd", EST_WIDE_USD)) * len(todo)
    log(f"[v5] opus picks: {len(qs)} calls, {len(todo)} uncached, est ${est:.2f}; "
        f"spent {retrieve_v2.spent_usd():.2f} / cap {cap:.2f}")
    if retrieve_v2.spent_usd() + est > cap:
        raise retrieve_v2.BudgetExceeded(
            f"v5 picks would exceed cap: spent {retrieve_v2.spent_usd():.2f} + est {est:.2f} > {cap:.2f}")
    done = {"n": 0}

    def run(job):
        pick_wide(job[0], job[1], model, top_n=top_n)
        done["n"] += 1
        if done["n"] % 10 == 0 or done["n"] == len(todo):
            log(f"[v5] picks {done['n']}/{len(todo)} ({time.perf_counter() - t0:.0f}s, "
                f"spent {retrieve_v2.spent_usd():.2f})")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, todo))

    base = {r["id"]: r for r in json.loads(_resolve(sel["base_records"]).read_text(encoding="utf-8"))}
    win_sub = {r["id"]: r["contexts"] for r in
               json.loads(_resolve(sel["window_submission"]).read_text(encoding="utf-8"))["results"]}
    window_ids = set(sel.get("window_ids", []))
    recs = []
    for it, (q, contract), b, rw in zip(items, qs, bges, rewrites):
        ids = pick_wide(q, b, model, top_n=top_n)
        new = final_chunks(ids, b, contract)
        v3_top1 = base[it["id"]]["final_ids"][0] if it["id"] in base else None
        ctx, kept = apply_window_rule(it["id"], new, v3_top1, win_sub.get(it["id"]), window_ids)
        bge_ids = [c.chunk_id for c in b]
        r1 = new[0].chunk_id
        recs.append({"id": it["id"], "question": q, "contract": contract, "rewrites": rw, "bge_ids": bge_ids,
                     "pick_ids": ids, "final_ids": [c.chunk_id for c in new], "v3_top1": v3_top1,
                     "v3_pool_ids": base.get(it["id"], {}).get("bge_ids"),
                     "rank1_bge_rank": bge_ids.index(r1) + 1 if r1 in bge_ids else None,
                     "window_q": it["id"] in window_ids, "window_kept": kept, "contexts": ctx})
    log(f"[v5] records ready in {time.perf_counter() - t0:.0f}s (bge stage {t_bge:.0f}s); "
        f"spent {retrieve_v2.spent_usd():.2f}")
    return recs
