"""v2 검색 파이프라인: 1단계 융합(Stage A) → LLM 질의 재작성(Stage B) → bge 재정렬 → LLM 재정렬(Stage C).

- Fusion3     : BM25 + DenseE5 + DenseBGEM3 의 RRF(k=60, 각 상위 100). BM25 점수 <= 0 인 청크는
                BM25 목록에서 빼고 융합한다(점수 0 청크가 인덱스 순으로 순위를 받던 문제).
- rewrite_query: claude-sonnet-5-5가 질문을 약관 용어로 바꾼 검색 질의 2개(JSON 스키마).
                1단계 후보 = 원 질문과 재작성 질의 각각의 1단계 순위(양수 점수, 상위 100)의 RRF.
                bge 재정렬은 언제나 원 질문으로 점수를 매긴다.
- llm_rerank  : 질문 + bge 순위 상위 N개 후보(id + 헤더 포함 전문)를 LLM에 주고 가장 좋은 5개 id를
                순서대로 받는다. 모르는/중복 id는 버리고, 남는 자리는 bge 순서로 채운다.
- 특약 필터(run_grid.apply_contract_filter)는 run_grid.CachedRerank와 같은 규칙으로 적용한다:
  깊은 순위(200)에서 특약 청크로 pool을 만들고, 재정렬 결과에 다시 필터를 건다.
- LLM 호출은 data/cache/llm_rewrite/, data/cache/llm_rerank/ 에 (모델 + 프롬프트 해시) 키로 캐시하고
  응답 JSON(total_cost_usd, duration_ms 포함)을 그대로 저장한다. 캐시에 없는 호출은 누적 비용이
  SPEND_CAP_USD 이상이면 BudgetExceeded로 막는다.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from pipeline.chunk import Chunk
from pipeline.evalset import call_claude
from pipeline.retrieve import BM25, RERANK_MODEL, RRF_DEPTH, RRF_K, DenseBGEM3, DenseE5, HybridRRF, _top

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
REWRITE_CACHE = CACHE / "llm_rewrite"
LLM_RERANK_CACHE = CACHE / "llm_rerank"
DELIBERATE_CACHE = CACHE / "llm_deliberate"  # v7 숙고 재선택
PATCH_CACHE = CACHE / "llm_patch"  # v9 패치 문단 판정
ANSWERABLE_CACHE = CACHE / "llm_answerable"  # v10 답 포함 여부 판정 · 넓은 재검색 고르기
V11_CACHE = CACHE / "llm_v11"  # v11 Sonnet 판정 · 인용 · 합성 창 판정
V12_CACHE = CACHE / "llm_v12"  # v12 동시 출현 창 판정

SONNET = "claude-sonnet-5-5"
OPUS = "claude-opus-5-5"
REWRITE_MODEL = SONNET
N_REWRITES = 2
LLM_TOP_N = 20
LLM_PICK = 5
SPEND_CAP_USD = float(os.environ.get("V2_SPEND_CAP_USD", "40"))
CF_DEPTH = 200
# 사용자 환경의 MCP 서버·스킬 정의가 프롬프트에 붙으면(약 56k 토큰) 호출당 비용이 20배가 된다.
CLI_ISOLATION = ("--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands")


# ---------- 1단계 융합 ----------

def rrf_fuse(lists: list[list[int]], n_items: int, k: int = RRF_K) -> np.ndarray:
    fused = np.zeros(n_items, dtype=np.float64)
    for lst in lists:
        for rank, i in enumerate(lst, start=1):
            fused[i] += 1.0 / (k + rank)
    return fused


def positive_ranked(scores: np.ndarray, depth: int) -> list[int]:
    """점수 > 0 인 항목만 상위 depth개 (동점은 인덱스 순)."""
    return [i for i in _top(scores, depth) if scores[i] > 0]


class Fusion3:
    def __init__(self, chunks: list[Chunk], rrf_k: int = RRF_K, depth: int = RRF_DEPTH,
                 bm25=None, dense=None):
        self.chunks = list(chunks)
        self.rrf_k, self.depth = rrf_k, depth
        self.bm25 = bm25 if bm25 is not None else BM25(self.chunks)
        self.dense = dense if dense is not None else [DenseE5(self.chunks), DenseBGEM3(self.chunks)]

    def scores(self, query: str) -> np.ndarray:
        lists = [positive_ranked(self.bm25.scores(query), self.depth)]
        lists += [_top(d.scores(query), self.depth) for d in self.dense]
        return rrf_fuse(lists, len(self.chunks), self.rrf_k)

    def ranked(self, query: str, n: int) -> list[int]:
        return _top(self.scores(query), n)

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        return [self.chunks[i] for i in self.ranked(query, k)]


# ---------- LLM 호출 (캐시 + 비용 한도) ----------

class BudgetExceeded(RuntimeError):
    pass


_SPENT = {"usd": 0.0, "init": False}
_LOCK = threading.Lock()


def _cache_dirs() -> list[Path]:
    return [REWRITE_CACHE, LLM_RERANK_CACHE, CACHE / "llm_quote", CACHE / "llm_boundary",  # v4 답 문장·경계 판정
            DELIBERATE_CACHE, PATCH_CACHE, ANSWERABLE_CACHE, V11_CACHE, V12_CACHE]  # v7, v9, v10, v11, v12


def cached_cost(dirs: list[Path] | None = None) -> float:
    """캐시에 저장된 응답들의 total_cost_usd 합(= v2에서 지금까지 쓴 LLM 비용)."""
    total = 0.0
    for d in dirs or _cache_dirs():
        if d.exists():
            for p in d.glob("*.json"):
                try:
                    total += float(json.loads(p.read_text(encoding="utf-8"))["response"].get("total_cost_usd") or 0)
                except (OSError, ValueError, KeyError):
                    pass
    return total


def spent_usd() -> float:
    with _LOCK:
        if not _SPENT["init"]:
            _SPENT["usd"], _SPENT["init"] = cached_cost(), True
        return _SPENT["usd"]


def _cached_call(cache_dir: Path, key_parts: list[str], system: str, user: str, model: str,
                 schema: dict) -> tuple[dict, dict]:
    """(structured_output, meta{cost, sec, cached}). 키 = sha256(model + 키 + 프롬프트)."""
    key = hashlib.sha256("\x00".join([model, *key_parts, system, user]).encode("utf-8")).hexdigest()
    path = Path(cache_dir) / f"{key[:40]}.json"
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            resp = saved["response"]
            if saved.get("key") == key and isinstance(resp.get("structured_output"), dict):
                return resp["structured_output"], _meta(resp, cached=True)
        except (OSError, ValueError, KeyError):
            pass
    if spent_usd() >= SPEND_CAP_USD:
        raise BudgetExceeded(f"v2 LLM spend {spent_usd():.2f} >= cap {SPEND_CAP_USD:.2f} USD")
    t0 = time.perf_counter()
    resp = call_claude(system, user, model=model, schema=schema, extra_args=CLI_ISOLATION)
    resp.setdefault("duration_ms", int((time.perf_counter() - t0) * 1000))
    with _LOCK:
        _SPENT["usd"] += float(resp.get("total_cost_usd") or 0)
    out = resp.get("structured_output")
    if not isinstance(out, dict):
        raise RuntimeError(f"structured_output 없음: {str(resp)[:300]}")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"key": key, "model": model, "key_parts": key_parts, "response": resp},
                  f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return out, _meta(resp, cached=False)


def _meta(resp: dict, cached: bool) -> dict:
    return {"cost": float(resp.get("total_cost_usd") or 0), "sec": float(resp.get("duration_ms") or 0) / 1000,
            "cached": cached}


# 질의별 LLM 사용 기록(러너가 비우고 읽는다). 스레드별로 따로 둔다.
_LEDGER = threading.local()


def ledger() -> list[dict]:
    if not hasattr(_LEDGER, "items"):
        _LEDGER.items = []
    return _LEDGER.items


# ---------- Stage B: 질의 재작성 ----------

REWRITE_SYSTEM = """당신은 한국 보험 약관(치아보험 주계약·특약, 별표, 장해분류표 등) 검색을 돕는 질의 재작성기입니다.
사용자의 질문은 일상어로 쓰여 있을 수 있습니다. 같은 뜻을 약관에서 실제로 쓰는 용어(약관 용어)로 바꾼
검색 질의를 정확히 2개 만드세요.
- 질문의 뜻과 조건(특약명, 금액, 기간, 대상 등)을 바꾸거나 새 조건을 지어내지 마세요.
- 특약명이 있으면 그대로 넣으세요.
- 1번은 질문을 약관 문장처럼 바꾼 것, 2번은 답이 들어 있을 조항 제목·핵심 용어 위주의 짧은 질의로 하세요.
- 각 질의는 한 문장(100자 이내)."""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"rewrites": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3}},
    "required": ["rewrites"],
}


def rewrite_query(question: str, *, model: str = REWRITE_MODEL, cache_dir: Path = REWRITE_CACHE) -> list[str]:
    out, meta = _cached_call(cache_dir, ["rewrite", question], REWRITE_SYSTEM, f"질문: {question}",
                             model, REWRITE_SCHEMA)
    ledger().append({"kind": "rewrite", "model": model, **meta})
    rws = [r.strip() for r in out.get("rewrites", []) if isinstance(r, str) and r.strip()]
    return rws[:N_REWRITES]


# ---------- Stage C: LLM 재정렬 ----------

RERANK_SYSTEM = """당신은 한국 보험 약관 검색 결과를 재정렬하는 평가자입니다. 질문과 후보 문단들(id와 전문, 첫 줄은
[특약명] 조항 머리글)을 보고, 질문에 대한 답을 문단 본문이 직접 담고 있는 문단의 id를 가장 좋은 것부터
최대 5개 순서대로 고르세요.
- 답이 되는 문장·표 행을 직접 포함한 문단을 맨 앞에 두세요. 주제만 비슷하거나 일반적인 이웃 문단보다,
  질문이 묻는 바로 그 항·호·표 행을 담은 구체적인 문단을 우선합니다.
- 질문이 특정 특약(특약명)을 말하면 그 특약의 문단만 고르세요. 특약을 말하지 않으면 주계약 문단을 우선합니다.
- 후보 목록에 있는 id만 쓰세요. 답을 담은 문단이 하나뿐이어도 관련도 순으로 5개를 채우세요."""

RERANK_SCHEMA = {
    "type": "object",
    "properties": {"ids": {"type": "array", "items": {"type": "string"}, "maxItems": LLM_PICK}},
    "required": ["ids"],
}


def rerank_prompt(question: str, cands: list[Chunk]) -> str:
    parts = [f"질문: {question}", "", f"후보 문단 {len(cands)}개:"]
    for c in cands:
        parts += ["", f"<passage id=\"{c.chunk_id}\">", c.text, "</passage>"]
    parts += ["", f"질문에 답하는 문단 id를 좋은 순서로 최대 {LLM_PICK}개 고르세요."]
    return "\n".join(parts)


def llm_rerank(question: str, candidates: list[Chunk], top_n: int = LLM_TOP_N, *, model: str = SONNET,
               cache_dir: Path = LLM_RERANK_CACHE) -> list[Chunk]:
    """candidates(bge 순서) 상위 top_n개를 LLM에 보이고, 고른 id들을 앞에, 나머지는 bge 순서로 붙인다."""
    cands = list(candidates[:top_n])
    if not cands:
        return list(candidates)
    out, meta = _cached_call(cache_dir, ["llm_rerank", question, *[c.chunk_id for c in cands]],
                             RERANK_SYSTEM, rerank_prompt(question, cands), model, RERANK_SCHEMA)
    ledger().append({"kind": "llm_rerank", "model": model, **meta})
    by_id = {c.chunk_id: c for c in cands}
    picked: list[Chunk] = []
    for cid in out.get("ids", []):
        c = by_id.get(cid.strip() if isinstance(cid, str) else cid)
        if c is not None and c not in picked:
            picked.append(c)
        if len(picked) >= LLM_PICK:
            break
    return picked + [c for c in candidates if c not in picked]


# ---------- 파이프라인 ----------

@dataclass
class V2Config:
    first_stage: str = "fusion3"  # "fusion3" | "hybrid"
    pool: int = 30
    rewrite: bool = False
    llm: str | None = None
    top_n: int = LLM_TOP_N
    contract_filter: bool = True

    def name(self) -> str:
        s = f"{self.first_stage}_rerank_p{self.pool}"
        if self.rewrite:
            s += "+qr"
        if self.llm:
            s += "+llm-" + self.llm.replace("claude-", "").split("-")[0]
            if self.top_n != LLM_TOP_N:
                s += f"@n{self.top_n}"
        if self.contract_filter:
            s += "+cf"
        return s

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "V2Config":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def make_first_stage(kind: str, chunks: list[Chunk]):
    if kind == "fusion3":
        return Fusion3(chunks)
    if kind == "hybrid":
        return HybridRRF(chunks)
    raise ValueError(f"unknown first stage {kind!r}")


class V2Pipeline:
    """search(query, k, contract) -> list[Chunk]. self.last 에 직전 질의의 pool·시간·LLM 기록."""

    def __init__(self, chunks: list[Chunk], cfg: V2Config, *, first=None, reranker=None,
                 rewriter: Callable[[str], list[str]] | None = None,
                 llm_reranker: Callable[[str, list[Chunk], int], list[Chunk]] | None = None):
        self.chunks = list(chunks)
        self.cfg = cfg
        self.first = first if first is not None else make_first_stage(cfg.first_stage, self.chunks)
        if reranker is None:
            from pipeline.run_grid import RerankCache
            reranker = RerankCache(RERANK_MODEL)
        self.reranker = reranker
        self.rewriter = rewriter or rewrite_query
        self.llm_reranker = llm_reranker or (
            lambda q, cands, n: llm_rerank(q, cands, n, model=cfg.llm))
        self.last: dict = {}

    def first_stage_ranked(self, query: str, n: int) -> list[int]:
        if not self.cfg.rewrite:
            return self.first.ranked(query, n)
        queries = [query] + list(self.rewriter(query))
        depth = max(RRF_DEPTH, n)
        lists = [positive_ranked(self.first.scores(q), depth) for q in queries]
        self.last["rewrites"] = queries[1:]
        return _top(rrf_fuse(lists, len(self.chunks)), n)

    def candidates(self, query: str, k: int, contract: str | None) -> list[Chunk]:
        from pipeline.run_grid import apply_contract_filter
        n = max(self.cfg.pool, k)
        if contract is None:
            return [self.chunks[i] for i in self.first_stage_ranked(query, n)]
        deep = [self.chunks[i] for i in self.first_stage_ranked(query, max(CF_DEPTH, n))]
        return apply_contract_filter(deep, contract, n)

    def search(self, query: str, k: int = 5, contract: str | None = None) -> list[Chunk]:
        from pipeline.run_grid import apply_contract_filter
        self.last = {}
        k = max(0, min(k, len(self.chunks)))
        if k == 0:
            return []
        cand = self.candidates(query, k, contract)
        self.last["pool"] = cand
        sc, cold = self.reranker.score(query, cand)  # 언제나 원 질문
        self.last["ce_cold_sec"] = cold
        self.last["ce_miss_wall"] = getattr(self.reranker, "last_miss_wall", 0.0)
        reranked = [cand[j] for j in _top(np.asarray(sc), len(cand))]
        reranked = apply_contract_filter(reranked, contract, len(reranked))
        self.last["bge"] = reranked
        if self.cfg.llm:
            reranked = self.llm_reranker(query, reranked, self.cfg.top_n)
        return apply_contract_filter(reranked, contract, k)


def get_pipeline(sel: dict) -> V2Pipeline:
    """selection_v2.json(dict) → 파이프라인 (run_grid.get_chunks(parser) 청크)."""
    from pipeline.run_grid import get_chunks
    return V2Pipeline(get_chunks(sel.get("parser", "docling")), V2Config.from_dict(sel))


def prefetch_llm(pipe: V2Pipeline, queries: list[tuple[str, str | None]], workers: int = 6,
                 log: Callable[[str], None] | None = None) -> None:
    """LLM 호출을 병렬로 미리 채운다(이후 순차 검색은 캐시만 읽는다).
    queries: (질문, 특약 또는 None). 1) 재작성 병렬 2) bge 후보 순차(LLM 끔) 3) LLM 재정렬 병렬."""
    from concurrent.futures import ThreadPoolExecutor

    cfg = pipe.cfg
    if cfg.rewrite:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(pipe.rewriter, [q for q, _ in queries]))
        if log:
            log(f"[prefetch] rewrites ready ({len(queries)})")
    if not cfg.llm:
        return
    saved, pipe.cfg = cfg, V2Config(**{**cfg.to_dict(), "llm": None})
    jobs = []
    try:
        for i, (q, contract) in enumerate(queries, 1):
            pipe.search(q, LLM_PICK, contract)
            jobs.append((q, pipe.last["bge"]))
            if log and i % 25 == 0:
                log(f"[prefetch] bge candidates {i}/{len(queries)}")
    finally:
        pipe.cfg = saved
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: pipe.llm_reranker(j[0], j[1], cfg.top_n), jobs))
    if log:
        log(f"[prefetch] llm rerank ready ({len(jobs)}), v2 spend so far {spent_usd():.2f} USD")
