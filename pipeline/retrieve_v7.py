"""v7: 생각하는 리랭커(deliberate re-pick). 1위는 뚜렷한 다수일 때만 바꾼다.

기준: submission_v4_safe_plus.json. 검색·후보는 바꾸지 않고 1위를 '어떻게 판정하는가'만 바꾼다.

1. 후보: v2가 Opus에 보인 것과 같은 bge top-20 목록(retrieve_v2.V2Pipeline + selection_v2, LLM 끔; 재작성·bge
   점수는 캐시), 특약 필터 순서.
2. 숙고 프롬프트(DELIBERATE_SYSTEM; v2 RERANK_SYSTEM과 다름). JSON 필드 순서 target → ask → checks → ranking
   으로 고르기 전에 이유를 먼저 쓰게 한다. claude-opus-5-5, retrieve_v2._cached_call(CLI_ISOLATION, 누적 비용
   한도), 캐시 data/cache/llm_deliberate/ (retrieve_v2._cache_dirs에 들어가 누적 비용에 잡힌다).
   캐시 키 = ["llm_deliberate", "seed=<s>", 질문, 보인 순서의 후보 id...]; seed 0 = bge 순서, 1·2 = 순열.
3. 문항 결정:
   - 숙고 1위(특약 필터 순서로 본 첫 id) == 현재 1위 청크(v4_safe_plus; 창 문항은 그 밑의 v3 1위 청크)
     → v4_safe_plus contexts 그대로.
   - 아니면 순열 seed 1, 2로 두 번 더 부른다. 세 번 중 2번 이상 같은 새 청크를 1위로 고르면 1위를 바꾼다.
     새 contexts = 그 청크, 옛 1위 문단(근접 중복 >= 0.8이면 뺌), 옛 목록 순서, 중복 없이 정확히 5개
     (모자라면 뺀 옛 1위, 후보 순서로 채움).
   - 그 밖에는 v4_safe_plus 그대로.
4. 로컬 평가 문항이 바뀌어 그 문항의 순위가 떨어지면(평가 MRR@5 1.000이 깨지면) 그 변경은 되돌린다.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from pipeline import retrieve_v2
from pipeline.chunk import Chunk
from pipeline.retrieve_v2 import LLM_PICK, LLM_TOP_N, OPUS, ledger
from pipeline.retrieve_v3 import contract_order, near_duplicate, permute
from pipeline.score import score_question

ROOT = Path(__file__).resolve().parent.parent
DELIBERATE_CACHE = retrieve_v2.DELIBERATE_CACHE
TOP_N = LLM_TOP_N
SEEDS = (1, 2)
NEED = 2
# 호출 1회 비용 추정(실행 전 한도 점검용; selection의 est_call_usd가 있으면 그것을 쓴다).
EST_DELIBERATE_USD = 0.07

DELIBERATE_SYSTEM = """당신은 한국 보험 약관(치아보험 주계약·특약, 별표 등) 검색 결과를 신중하게 판정하는 평가자입니다.
질문과 후보 문단들(id와 전문; 첫 줄은 [특약명] 조항 머리글)을 보고, 고르기 전에 먼저 따져 보세요.
JSON 필드를 다음 순서로 채웁니다.
1. target: 질문이 어느 계약에 관한 것인지 — 질문에 나온 특약명 그대로, 또는 "주계약" / "별첨" / "특정 안 됨".
2. ask: 정확히 무엇을 묻는지(정의, 지급 조건, 면책·감액, 금액·비율, 기간·날짜, 절차, 분류 코드 등)와
   질문에 들어 있는 핵심 조건·숫자.
3. checks: 가장 그럴듯한 후보 3~6개 각각에 대해 한 줄씩 — 그 문단 자체가 묻는 조건에 대한 답을 실제로
   적고 있는지(주제만 같은지), 바로 옆 항·호·표 행 같은 근접 후보와 무엇이 다른지.
4. ranking: 후보 id 5개, 가장 좋은 것부터.
판정 기준:
- 1위 문단은 질문이 묻는 조건에 대한 답(문장 또는 표 행)을 글자 그대로 담고 있어야 합니다.
- 일반 정의·요약·안내 페이지보다, 질문의 숫자·조건과 맞는 바로 그 항·호·표 행을 담은 구체적인 문단을 우선합니다.
- 질문이 특정 특약을 말하면 그 특약의 문단만 고르세요. 특약을 말하지 않으면 같은 조항의 어느 사본이든 괜찮습니다.
- 후보 목록에 있는 id만 중복 없이 쓰고, ranking은 5개를 채우세요."""

DELIBERATE_SCHEMA = {
    "type": "object",
    "properties": {
        "target": {"type": "string"},
        "ask": {"type": "string"},
        "checks": {"type": "array", "minItems": 1, "maxItems": 8,
                   "items": {"type": "object",
                             "properties": {"id": {"type": "string"}, "note": {"type": "string"}},
                             "required": ["id", "note"]}},
        "ranking": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": LLM_PICK},
    },
    "required": ["target", "ask", "checks", "ranking"],
}

Call = Callable[..., dict]


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# ---------- 프롬프트 · 캐시 ----------

def shown_order(cands: list[Chunk], seed: int = 0, top_n: int = TOP_N) -> list[Chunk]:
    """보여 줄 후보: bge 상위 top_n개, seed != 0 이면 그 순열(입력은 바꾸지 않음)."""
    shown = list(cands[:top_n])
    return permute(shown, seed) if seed else shown


def deliberate_key(question: str, shown: list[Chunk], seed: int) -> list[str]:
    return ["llm_deliberate", f"seed={seed}", question, *[c.chunk_id for c in shown]]


def deliberate_prompt(question: str, shown: list[Chunk]) -> str:
    parts = [f"질문: {question}", "", f"후보 문단 {len(shown)}개:"]
    for c in shown:
        parts += ["", f"<passage id=\"{c.chunk_id}\">", c.text, "</passage>"]
    parts += ["", "target, ask, checks를 먼저 쓰고, 질문에 답하는 문단 id 5개를 좋은 순서로 ranking에 쓰세요."]
    return "\n".join(parts)


def _key_path(question: str, shown: list[Chunk], seed: int, model: str, cache_dir: Path) -> Path:
    parts = deliberate_key(question, shown, seed)
    key = hashlib.sha256("\x00".join([model, *parts, DELIBERATE_SYSTEM, deliberate_prompt(question, shown)])
                         .encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{key[:40]}.json"


def is_cached(question: str, cands: list[Chunk], seed: int = 0, model: str = OPUS, *,
              cache_dir: Path = DELIBERATE_CACHE) -> bool:
    return _key_path(question, shown_order(cands, seed), seed, model, cache_dir).exists()


def parse_output(out: dict, valid: set[str]) -> dict:
    """structured_output → {target, ask, checks, ranking(유효·중복 없음·최대 5), raw_ranking}."""
    raw = list(out.get("ranking") or [])
    ranking: list[str] = []
    for cid in raw:
        if not isinstance(cid, str):
            continue
        cid = cid.strip()
        if cid in valid and cid not in ranking:
            ranking.append(cid)
        if len(ranking) >= LLM_PICK:
            break
    checks = [c for c in (out.get("checks") or []) if isinstance(c, dict)]
    return {"target": str(out.get("target") or ""), "ask": str(out.get("ask") or ""), "checks": checks,
            "ranking": ranking, "raw_ranking": raw}


def deliberate(question: str, cands: list[Chunk], seed: int = 0, model: str = OPUS, *,
               cache_dir: Path = DELIBERATE_CACHE) -> dict:
    shown = shown_order(cands, seed)
    if not shown:
        return parse_output({}, set())
    out, meta = retrieve_v2._cached_call(cache_dir, deliberate_key(question, shown, seed), DELIBERATE_SYSTEM,
                                         deliberate_prompt(question, shown), model, DELIBERATE_SCHEMA)
    ledger().append({"kind": "llm_deliberate", "model": model, "seed": seed, **meta})
    return parse_output(out, {c.chunk_id for c in shown})


# ---------- 결정 ----------

def top1(ranking: list[str], cands: list[Chunk], contract: str | None) -> str | None:
    """고른 순서 + 나머지 후보 순서에 특약 필터를 건 첫 id. 고른 것이 없으면 None."""
    if not ranking:
        return None
    by_id = {c.chunk_id: c for c in cands}
    head = [by_id[i] for i in ranking if i in by_id]
    order = contract_order(head + [c for c in cands if c not in head], contract)
    return order[0].chunk_id if order else None


def majority(tops: list[str | None], current: str, need: int = NEED) -> str | None:
    """현재 1위가 아닌 같은 청크를 need번 이상 고른 경우 그 id."""
    cnt = Counter(t for t in tops if t is not None and t != current)
    best = cnt.most_common(1)
    return best[0][0] if best and best[0][1] >= need else None


def new_contexts(new_text: str, old: list[str], fallback: list[str], k: int = LLM_PICK) -> list[str]:
    """새 1위, 옛 1위(근접 중복이면 뺌), 옛 목록 순서; 같은 전문 중복 없이 k개(모자라면 뺀 옛 1위, fallback)."""
    out = [new_text]
    skipped: list[str] = []
    for j, t in enumerate(old):
        if len(out) >= k:
            break
        if t in out:
            continue
        if j == 0 and near_duplicate(new_text, t):
            skipped.append(t)
            continue
        out.append(t)
    for t in skipped + list(fallback):
        if len(out) >= k:
            break
        if t not in out:
            out.append(t)
    return out


def _run_view(seed: int, r: dict, top: str | None) -> dict:
    return {"seed": seed, "target": r["target"], "ask": r["ask"], "checks": r["checks"],
            "ranking": r["ranking"], "top1": top}


def decide_question(question: str, contract: str | None, cands: list[Chunk], current: str,
                    old_contexts: list[str], call: Call = deliberate) -> dict:
    """결과: decision(agree / no_ranking / keep_no_majority / changed), runs, tops, new_top1, changed, contexts."""
    first = call(question, cands, 0)
    t0 = top1(first["ranking"], cands, contract)
    runs = [_run_view(0, first, t0)]
    rec = {"current_top1": current, "runs": runs, "tops": [t0], "new_top1": None, "changed": False,
           "contexts": old_contexts}
    if t0 is None or t0 == current:
        rec["decision"] = "agree" if t0 == current else "no_ranking"
        return rec
    for s in SEEDS:
        r = call(question, cands, s)
        t = top1(r["ranking"], cands, contract)
        runs.append(_run_view(s, r, t))
        rec["tops"].append(t)
    new = majority(rec["tops"], current)
    if new is None:
        rec["decision"] = "keep_no_majority"
        return rec
    by_id = {c.chunk_id: c for c in cands}
    rec.update(decision="changed", changed=True, new_top1=new,
               contexts=new_contexts(by_id[new].text, old_contexts, [c.text for c in cands]))
    return rec


def _parallel(fn, jobs: list, workers: int) -> list:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, workers)) as ex:
        return list(ex.map(lambda j: fn(*j), jobs))


def decide_all(items: list[dict], contracts: dict[str, str | None], cands: dict[str, list[Chunk]],
               current: dict[str, str], old: dict[str, list[str]], eval_items: list[dict],
               call: Call = deliberate, workers: int = 6, log: Callable[[str], None] | None = None) -> list[dict]:
    """모든 문항 결정(1차 병렬 → 불일치 문항 순열 2회 병렬 → 결정) + 평가 문항 회귀 되돌리기."""
    log = log or (lambda m: None)
    qs = [(it["question"], cands[it["id"]]) for it in items]
    _parallel(lambda q, c: call(q, c, 0), qs, workers)
    dis = [(it["question"], cands[it["id"]]) for it in items
           if (lambda t: t is not None and t != current[it["id"]])(
               top1(call(it["question"], cands[it["id"]], 0)["ranking"], cands[it["id"]], contracts[it["id"]]))]
    log(f"[v7] first pass done; disagreements {len(dis)}")
    if dis:
        _parallel(lambda q, c, s: call(q, c, s), [(q, c, s) for q, c in dis for s in SEEDS], workers)
    golds = {e["id"]: e["golds"] for e in eval_items}
    recs = []
    for it in items:
        qid = it["id"]
        rec = decide_question(it["question"], contracts[qid], cands[qid], current[qid], old[qid], call=call)
        rec["eval_q"] = qid in golds
        if rec["changed"] and qid in golds:
            a = score_question(golds[qid], old[qid])["rr5"]
            b = score_question(golds[qid], rec["contexts"])["rr5"]
            rec["eval_rr5"] = (a, b)
            if b < a:
                rec.update(decision="eval_reverted", changed=False, contexts=old[qid])
        recs.append({"id": qid, "question": it["question"], "contract": contracts[qid],
                     "cand_ids": [c.chunk_id for c in cands[qid][:TOP_N]], **rec})
    return recs


# ---------- 전체 실행 ----------

def build_records(items: list[dict], sel: dict, log: Callable[[str], None] | None = _log,
                  workers: int = 6) -> list[dict]:
    """selection_v7_deliberate.json으로 템플릿 문항마다 v7 기록(contexts 포함)을 만든다."""
    from pipeline.evalset import question_contract
    from pipeline.run_grid import contract_names, get_chunks

    log = log or (lambda m: None)
    t0 = time.perf_counter()
    cap = float(sel.get("spend_baseline_usd", 0.0)) + float(sel.get("spend_cap_usd", 30.0))
    retrieve_v2.SPEND_CAP_USD = cap
    model = sel.get("model", OPUS)
    est_call = float(sel.get("est_call_usd", EST_DELIBERATE_USD))
    base_sel = dict(sel["candidates"])
    chunks = get_chunks(base_sel.get("parser", "docling"))
    names = contract_names(chunks)
    pipe = retrieve_v2.get_pipeline({**base_sel, "llm": None})
    cf = bool(base_sel.get("contract_filter", True))
    qs = [(it["question"], question_contract(it["question"], names) if cf else None) for it in items]
    if base_sel.get("rewrite"):
        _parallel(lambda q: pipe.rewriter(q), [(q,) for q, _ in qs], workers)

    v3 = {r["id"]: r for r in json.loads(_resolve(sel["v3_records"]).read_text(encoding="utf-8"))}
    base_recs = {r["id"]: r for r in json.loads(_resolve(sel["base_records"]).read_text(encoding="utf-8"))}
    old = {r["id"]: r["contexts"] for r in
           json.loads(_resolve(sel["base_submission"]).read_text(encoding="utf-8"))["results"]}
    cands, contracts, current, mism = {}, {}, {}, []
    for i, (it, (q, contract)) in enumerate(zip(items, qs), 1):
        pipe.search(q, LLM_PICK, contract)
        cands[it["id"]] = list(pipe.last["bge"])[:TOP_N]
        contracts[it["id"]] = contract
        current[it["id"]] = base_recs[it["id"]]["v3_ids"][0]
        if [c.chunk_id for c in cands[it["id"]]] != v3[it["id"]]["bge_ids"][:TOP_N]:
            mism.append(it["id"])
        if i % 50 == 0:
            log(f"[v7] bge candidates {i}/{len(qs)} ({time.perf_counter() - t0:.0f}s)")
    log(f"[v7] candidates ready; differ from v3_records bge top-{TOP_N}: {mism or 'none'}")
    missing = [q for q in current if current[q] not in {c.chunk_id for c in cands[q]}]
    if missing:
        log(f"[v7] current rank-1 not among the shown candidates: {missing}")

    def guard(jobs, stage):
        todo = [j for j in jobs if not is_cached(*j, model)]
        est = est_call * len(todo)
        log(f"[v7] {stage}: {len(jobs)} calls, {len(todo)} uncached, est ${est:.2f}; "
            f"spent {retrieve_v2.spent_usd():.2f} / cap {cap:.2f}")
        if retrieve_v2.spent_usd() + est > cap:
            raise retrieve_v2.BudgetExceeded(
                f"v7 {stage} would exceed cap: spent {retrieve_v2.spent_usd():.2f} + est {est:.2f} > {cap:.2f}")

    done = {"n": 0}

    def call(question, cs, seed=0):
        cached = is_cached(question, cs, seed, model)
        r = deliberate(question, cs, seed, model)
        if not cached:
            done["n"] += 1
            if done["n"] % 10 == 0:
                log(f"[v7] new calls {done['n']} ({time.perf_counter() - t0:.0f}s, "
                    f"spent {retrieve_v2.spent_usd():.2f})")
        return r

    guard([(it["question"], cands[it["id"]], 0) for it in items], "first pass")
    eval_items = json.loads(_resolve(sel["eval"]).read_text(encoding="utf-8"))["items"] if sel.get("eval") else []

    # 순열 호출 전에 한 번 더 한도 점검
    _parallel(lambda q, c: call(q, c, 0), [(it["question"], cands[it["id"]]) for it in items], workers)
    dis = [it for it in items
           if (lambda t: t is not None and t != current[it["id"]])(
               top1(call(it["question"], cands[it["id"]], 0)["ranking"], cands[it["id"]], contracts[it["id"]]))]
    guard([(it["question"], cands[it["id"]], s) for it in dis for s in SEEDS], "permuted re-runs")
    recs = decide_all(items, contracts, cands, current, old, eval_items, call=call, workers=workers, log=log)
    for r in recs:
        r["window_q"] = bool(base_recs[r["id"]].get("rescue"))
        r["cands_match_v3"] = r["id"] not in mism
    log(f"[v7] records ready in {time.perf_counter() - t0:.0f}s; spent {retrieve_v2.spent_usd():.2f}")
    return recs
