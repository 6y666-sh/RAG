"""v3: 불확실 문항만 투표 앙상블로 다시 고르고(Part A), 모든 문항의 2~5위를 다양화한다(Part B).

v2 파이프라인(재작성 + bge top-30 + opus top-20 고르기 + 특약 필터)은 그대로 두고 그 위에 얹는다.

Part A
- 모든 문항에 sonnet listwise 재정렬(v2와 같은 top-20 후보·프롬프트·캐시 키)을 돌린다.
- 불확실 U = (a) opus 1위 != sonnet 1위 (둘 다 특약 필터 뒤 1위) 또는 (b) opus 1위의 bge 순위 > 5
  또는 (c) opus가 유효 id를 5개 미만으로 돌려줌.
- U의 문항: 후보 = bge top-30 전체(특약 필터 순서). opus 투표 3개(후보 순서를 seed 1,2,3 순열로 섞음)
  + sonnet 투표 1개(seed 4) + 기존 v2 opus 고르기 = 5표. 각 표의 상위 5개에 5,4,3,2,1점(Borda).
  동점 → 1위 표가 많은 쪽 → bge 순서. 새 1위 = (특약 필터를 건) Borda 1위.
- 투표 호출 캐시 키 = 모델 + "llm_vote" + seed + 질문 + (순열 순서의) 후보 id + 프롬프트.
  v2와 같은 data/cache/llm_rerank/ 에 두므로 retrieve_v2의 누적 비용·한도 계산에 그대로 들어간다.

Part B
- 최종 순서(U가 아니면 v2 opus 순서 + bge 순서, U면 Borda 순서; 특약 필터 적용)에서 1위는 고정하고,
  2~5위를 차례로 채우되 이미 고른 문단과 본문(머리글 줄 제외) bigram 커버리지가 어느 방향이든
  >= 0.8 이면 건너뛴다. 5개가 안 되면 건너뛴 것을 순서대로 채운다(같은 전문은 다시 넣지 않음).
- 특약 질문은 특약 청크만으로 먼저 채우고, 특약 청크가 모자랄 때만 나머지로 채운다.
"""
from __future__ import annotations

import hashlib
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from pipeline import retrieve_v2
from pipeline.chunk import Chunk
from pipeline.retrieve_v2 import (
    LLM_PICK,
    LLM_RERANK_CACHE,
    LLM_TOP_N,
    OPUS,
    RERANK_SCHEMA,
    RERANK_SYSTEM,
    SONNET,
    ledger,
    rerank_prompt,
)
from pipeline.score import coverage

OPUS_SEEDS = (1, 2, 3)
SONNET_SEED = 4
BGE_TOP1_MAX = 5
DUP_THRESHOLD = 0.8
REASONS = ("disagree", "bge_rank", "short_opus")
# 투표 1회 비용 추정(top-30 프롬프트; v2 top-20 평균의 약 1.5배). 실행 전 한도 점검에만 쓴다.
EST_VOTE_USD = {OPUS: 0.14, SONNET: 0.065}

Pick = Callable[..., list[str]]


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------- 기본 부품 ----------

def permute(items: list, seed: int) -> list:
    """seed로 정해지는 순열(입력은 바꾸지 않음)."""
    out = list(items)
    random.Random(seed).shuffle(out)
    return out


def uncertain_reasons(opus_top1: str, sonnet_top1: str, opus_top1_bge_rank: int | None, n_opus_valid: int,
                      *, bge_max: int = BGE_TOP1_MAX, pick: int = LLM_PICK) -> list[str]:
    reasons = []
    if opus_top1 != sonnet_top1:
        reasons.append("disagree")
    if opus_top1_bge_rank is None or opus_top1_bge_rank > bge_max:
        reasons.append("bge_rank")
    if n_opus_valid < pick:
        reasons.append("short_opus")
    return reasons


def borda(votes: list[list[str]], bge_order: list[str], k: int = LLM_PICK
          ) -> tuple[list[str], dict[str, int], dict[str, int]]:
    """(bge_order 전체의 Borda 순서, 점수, 1위 표 수). 각 표 상위 k개에 k..1점. bge_order에 없는 id는 무시.
    동점 → 1위 표 많은 쪽 → bge 순서."""
    idx = {cid: i for i, cid in enumerate(bge_order)}
    pts: Counter[str] = Counter()
    firsts: Counter[str] = Counter()
    for v in votes:
        seen: list[str] = []
        for cid in v:
            if cid in idx and cid not in seen:
                seen.append(cid)
        for i, cid in enumerate(seen[:k]):
            pts[cid] += k - i
            if i == 0:
                firsts[cid] += 1
    order = sorted(bge_order, key=lambda c: (-pts.get(c, 0), -firsts.get(c, 0), idx[c]))
    return order, dict(pts), dict(firsts)


def body(text: str) -> str:
    """머리글(첫 줄)을 뺀 본문. 줄바꿈이 없으면 전체."""
    parts = text.split("\n", 1)
    return parts[1] if len(parts) == 2 else text


def near_duplicate(a: str, b: str, threshold: float = DUP_THRESHOLD) -> bool:
    ba, bb = body(a), body(b)
    return coverage(ba, bb) >= threshold or coverage(bb, ba) >= threshold


def _same_contract(c: Chunk, contract: str) -> bool:
    from pipeline.run_grid import _same_contract as same
    return same(c, contract)


def contract_order(ranked: list[Chunk], contract: str | None) -> list[Chunk]:
    """특약 필터(run_grid.apply_contract_filter)를 전체 길이로 건 순서: 특약 청크 먼저, 나머지 뒤."""
    from pipeline.run_grid import apply_contract_filter
    return apply_contract_filter(list(ranked), contract, len(ranked))


def diversify(ordering: list[Chunk], contract: str | None, k: int = LLM_PICK,
              threshold: float = DUP_THRESHOLD) -> list[Chunk]:
    """1위 고정, 2~k위는 근접 중복을 건너뛰며 채운다. 특약 질문은 특약 청크 묶음을 먼저 다 쓴다."""
    if contract is None:
        groups = [list(ordering)]
    else:
        groups = [[c for c in ordering if _same_contract(c, contract)],
                  [c for c in ordering if not _same_contract(c, contract)]]
    chosen: list[Chunk] = []
    for grp in groups:
        if len(chosen) >= k:
            break
        skipped: list[Chunk] = []
        for c in grp:
            if len(chosen) >= k:
                break
            if not chosen:
                chosen.append(c)
            elif any(near_duplicate(c.text, x.text, threshold) for x in chosen):
                skipped.append(c)
            else:
                chosen.append(c)
        for c in skipped:
            if len(chosen) >= k:
                break
            if c.text not in {x.text for x in chosen}:
                chosen.append(c)
    return chosen


# ---------- LLM 고르기 (캐시) ----------

def _pick_call(question: str, cands: list[Chunk], seed: int | None, top_n: int
               ) -> tuple[list[Chunk], list[str], str]:
    """(보여 줄 후보, 캐시 키 조각, 프롬프트). seed=None 이면 v2 llm_rerank와 같은 키(bge 상위 top_n)."""
    if seed is None:
        shown = list(cands[:top_n])
        key = ["llm_rerank", question, *[c.chunk_id for c in shown]]
    else:
        shown = permute(cands, seed)
        key = ["llm_vote", f"seed={seed}", question, *[c.chunk_id for c in shown]]
    return shown, key, rerank_prompt(question, shown)


def is_cached(question: str, cands: list[Chunk], model: str, seed: int | None = None, *,
              top_n: int = LLM_TOP_N, cache_dir: Path = LLM_RERANK_CACHE) -> bool:
    _, key_parts, user = _pick_call(question, cands, seed, top_n)
    key = hashlib.sha256("\x00".join([model, *key_parts, RERANK_SYSTEM, user]).encode("utf-8")).hexdigest()
    return (Path(cache_dir) / f"{key[:40]}.json").exists()


def llm_pick(question: str, cands: list[Chunk], model: str, seed: int | None = None, *,
             top_n: int = LLM_TOP_N, cache_dir: Path = LLM_RERANK_CACHE) -> list[str]:
    """LLM이 고른 유효 id(후보에 있고 중복 없는 것, 최대 LLM_PICK개)를 순서대로."""
    shown, key, user = _pick_call(question, cands, seed, top_n)
    if not shown:
        return []
    out, meta = retrieve_v2._cached_call(cache_dir, key, RERANK_SYSTEM, user, model, RERANK_SCHEMA)
    ledger().append({"kind": "llm_vote" if seed is not None else "llm_rerank", "model": model, **meta})
    valid = {c.chunk_id for c in shown}
    ids: list[str] = []
    for cid in out.get("ids", []):
        cid = cid.strip() if isinstance(cid, str) else cid
        if cid in valid and cid not in ids:
            ids.append(cid)
        if len(ids) >= LLM_PICK:
            break
    return ids


def _order_from_ids(ids: list[str], bge: list[Chunk]) -> list[Chunk]:
    by_id = {c.chunk_id: c for c in bge}
    head = [by_id[i] for i in ids if i in by_id]
    return head + [c for c in bge if c not in head]


# ---------- 문항 결정 ----------

def decide_question(question: str, contract: str | None, bge: list[Chunk], pick: Pick = llm_pick,
                    *, k: int = LLM_PICK) -> dict:
    """bge: 특약 필터 순서의 bge top-30. 결과 dict: reasons, uncertain, v2_ids, sonnet_top1, bge_rank,
    votes, borda_ids, points, chunks(최종 k개), rank1_changed, ranks25_changed."""
    bge_ids = [c.chunk_id for c in bge]
    opus_ids = pick(question, bge, OPUS)
    sonnet_ids = pick(question, bge, SONNET)
    v2_order = contract_order(_order_from_ids(opus_ids, bge), contract)
    sonnet_order = contract_order(_order_from_ids(sonnet_ids, bge), contract)
    v2_top1 = v2_order[0].chunk_id
    bge_rank = bge_ids.index(v2_top1) + 1 if v2_top1 in bge_ids else None
    reasons = uncertain_reasons(v2_top1, sonnet_order[0].chunk_id, bge_rank, len(opus_ids))
    rec = {"contract": contract, "reasons": reasons, "uncertain": bool(reasons),
           "v2_ids": [c.chunk_id for c in v2_order[:k]], "sonnet_top1": sonnet_order[0].chunk_id,
           "opus_valid": len(opus_ids), "bge_rank": bge_rank, "votes": None, "borda_ids": None,
           "points": None, "firsts": None}
    if reasons:
        votes = [{"model": OPUS, "seed": s, "ids": pick(question, bge, OPUS, s)} for s in OPUS_SEEDS]
        votes.append({"model": SONNET, "seed": SONNET_SEED, "ids": pick(question, bge, SONNET, SONNET_SEED)})
        votes.append({"model": OPUS, "seed": "v2", "ids": list(opus_ids)})
        order_ids, pts, firsts = borda([v["ids"] for v in votes], bge_ids, k)
        by_id = {c.chunk_id: c for c in bge}
        final_order = contract_order([by_id[i] for i in order_ids], contract)
        rec.update(votes=votes, borda_ids=[c.chunk_id for c in final_order[:10]], points=pts, firsts=firsts)
    else:
        final_order = v2_order
    chunks = diversify(final_order, contract, k)
    rec["chunks"] = chunks
    final_ids = [c.chunk_id for c in chunks]
    rec["final_ids"] = final_ids
    rec["rank1_changed"] = final_ids[0] != rec["v2_ids"][0]
    rec["ranks25_changed"] = final_ids[1:] != rec["v2_ids"][1:]
    return rec


# ---------- 전체 실행 ----------

def _parallel(fn, jobs: list, workers: int) -> None:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: fn(*j), jobs))


def build_records(items: list[dict], sel: dict, log: Callable[[str], None] | None = _log,
                  workers: int = 6) -> list[dict]:
    """selection_v3({"pipeline": "v3", "base": selection_v2 dict, spend_baseline_usd, spend_cap_usd})로
    템플릿 문항마다 decide_question 결과(+ id, question)를 만든다. LLM 호출은 먼저 병렬로 캐시에 채운다."""
    from pipeline.evalset import question_contract
    from pipeline.run_grid import contract_names, get_chunks

    log = log or (lambda m: None)
    base = dict(sel["base"])
    cap = float(sel.get("spend_baseline_usd", 0.0)) + float(sel.get("spend_cap_usd", 25.0))
    retrieve_v2.SPEND_CAP_USD = cap
    chunks = get_chunks(base.get("parser", "docling"))
    names = contract_names(chunks)
    pipe = retrieve_v2.get_pipeline({**base, "llm": None})
    cf = bool(base.get("contract_filter", True))
    t0 = time.perf_counter()

    qs = [(it["question"], question_contract(it["question"], names) if cf else None) for it in items]
    if base.get("rewrite"):
        _parallel(lambda q: pipe.rewriter(q), [(q,) for q, _ in qs], workers)
    bges = []
    for i, (q, contract) in enumerate(qs, 1):
        pipe.search(q, LLM_PICK, contract)
        bges.append(list(pipe.last["bge"]))
        if i % 50 == 0:
            log(f"[v3] bge candidates {i}/{len(qs)} ({time.perf_counter() - t0:.0f}s)")

    jobs = [(q, b, m) for (q, _), b in zip(qs, bges) for m in (OPUS, SONNET)]
    new = sum(not is_cached(q, b, m) for q, b, m in jobs)
    log(f"[v3] rerank picks: {len(jobs)} calls, {new} uncached; spent {retrieve_v2.spent_usd():.2f} / cap {cap:.2f}")
    _parallel(llm_pick, jobs, workers)

    # 불확실 집합(투표 없이 판정) → 투표 비용 점검 → 투표 병렬 채우기
    no_vote = lambda q, b, m, s=None: llm_pick(q, b, m, s) if s is None else []  # noqa: E731
    unc = [(q, b) for (q, c), b in zip(qs, bges) if decide_question(q, c, b, no_vote)["uncertain"]]
    vjobs = [(q, b, OPUS, s) for q, b in unc for s in OPUS_SEEDS] + [(q, b, SONNET, SONNET_SEED) for q, b in unc]
    todo = [j for j in vjobs if not is_cached(*j)]
    est = sum(EST_VOTE_USD[m] for _, _, m, _ in todo)
    log(f"[v3] |U|={len(unc)}; vote calls {len(vjobs)}, {len(todo)} uncached, est ${est:.2f}; "
        f"spent {retrieve_v2.spent_usd():.2f} / cap {cap:.2f}")
    if retrieve_v2.spent_usd() + est > cap:
        raise retrieve_v2.BudgetExceeded(
            f"v3 votes would exceed cap: spent {retrieve_v2.spent_usd():.2f} + est {est:.2f} > {cap:.2f}")
    _parallel(llm_pick, todo, workers)

    recs = []
    for it, (q, contract), b in zip(items, qs, bges):
        rec = decide_question(q, contract, b)
        recs.append({"id": it["id"], "question": q, **rec, "bge_ids": [c.chunk_id for c in b]})
    log(f"[v3] records ready in {time.perf_counter() - t0:.0f}s; spent {retrieve_v2.spent_usd():.2f}")
    return recs
