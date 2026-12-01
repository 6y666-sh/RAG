"""파서 × 검색기 조합 실험(Task 6): tune/val 분할에서 MRR@5로 비교하고 최종 조합을 고른다.

- 기본 그리드: PARSERS(3) × RETRIEVERS(4, retrieve.RETRIEVER_CLASSES 키) = 12개.
- 추가 검색기: hybrid_rerank_p10(bge-reranker pool 10), hybrid_rerank_mini(HybridRRF 상위 30을
  mmarco-mMiniLMv2-L12-H384 CrossEncoder로 재정렬).
- 모든 검색기에 +cf(특약 필터) 변형: 질문에 특약명이 있으면(evalset.question_contract) 깊은
  순위(상위 200)에서 그 특약 청크만 순서대로 남기고, k개보다 적으면 나머지로 채운다.
  재정렬기는 필터를 먼저 적용한 후보 pool을 재정렬한 뒤 결과에 다시 필터를 적용한다.
- CrossEncoder 점수는 data/cache/rerank/<model>/<sha1(query)>.json 에 (청크 id별) 캐시하고,
  계산에 든 쌍당 시간도 함께 저장한다. sec_per_query는 "임베딩 캐시 있음, 재정렬 캐시 없음"
  기준이다: 재정렬 외 검색 시간(실측) + 사용한 쌍들의 저장된 CrossEncoder 계산 시간 합.
- 선택 규칙: select_best 참고.
- CLI: python -m pipeline.run_grid --split tune|val [--configs ...] [--top N]
  → results/grid_{split}.json (+ grid_{split}_questions.json 질문별 순위),
    둘 다 있으면 results/grid_report.md, results/selection.json 도 갱신한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from pipeline.chunk import Chunk, chunk_pages, display_name
from pipeline.evalset import question_contract
from pipeline.parse import page_contract_names, parse_pdf
from pipeline.retrieve import (
    RERANK_MODEL,
    RERANK_POOL,
    DenseBGEM3,
    DenseE5,
    HybridRRF,
    _cross_encoder,
    _top,
)
from pipeline.score import TOP_K, evaluate, score_question

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "policy.pdf"
EVAL_SET = ROOT / "data" / "eval_v2.json"
RESULTS = ROOT / "results"
RERANK_CACHE = ROOT / "data" / "cache" / "rerank"

MINI_RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CF_DEPTH = 200
SELECT_MARGIN = 0.02
NO_CONTRACT = "특약 미지정"

PARSERS = ["pymupdf4llm", "docling", "markitdown"]


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------- CrossEncoder 점수 캐시 ----------

def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


class RerankCache:
    """(model, query, chunk_id) -> (score, 계산 초). 청크 텍스트가 바뀌면 무효."""

    def __init__(self, model: str, root: Path | None = None):
        self.model = model
        self.dir = (root or RERANK_CACHE) / model.replace("/", "__")
        self.last_miss_wall = 0.0  # 직전 score()에서 실제로 계산에 쓴 시간

    def _path(self, query: str) -> Path:
        return self.dir / f"{_sha1(query)}.json"

    def load(self, query: str) -> dict:
        p = self._path(query)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))["scores"]
            except (OSError, ValueError, KeyError):
                pass
        return {}

    def save(self, query: str, scores: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"model": self.model, "query": query, "scores": scores}, f, ensure_ascii=False)
        os.replace(tmp, self._path(query))

    def score(self, query: str, chunks: list[Chunk]) -> tuple[np.ndarray, float]:
        """청크별 점수와, 캐시가 없었을 때 걸렸을(걸린) CrossEncoder 시간 합."""
        stored = self.load(query)
        hashes = [_sha1(c.text)[:16] for c in chunks]
        missing = [
            i for i, (c, h) in enumerate(zip(chunks, hashes))
            if c.chunk_id not in stored or stored[c.chunk_id][0] != h
        ]
        self.last_miss_wall = 0.0
        if missing:
            model = _cross_encoder(self.model)
            t0 = time.perf_counter()
            sc = model.predict([(query, chunks[i].text) for i in missing], batch_size=16)
            self.last_miss_wall = time.perf_counter() - t0
            per_pair = self.last_miss_wall / len(missing)
            for i, s in zip(missing, np.asarray(sc, dtype=np.float64)):
                stored[chunks[i].chunk_id] = [hashes[i], float(s), per_pair]
            self.save(query, stored)
        scores = np.array([stored[c.chunk_id][1] for c in chunks], dtype=np.float64)
        cold_sec = float(sum(stored[c.chunk_id][2] for c in chunks))
        return scores, cold_sec


# ---------- 특약 필터 ----------

def _same_contract(chunk: Chunk, contract: str) -> bool:
    return chunk.contract == contract or display_name(chunk.contract) == contract


def apply_contract_filter(ranked: list[Chunk], contract: str | None, k: int) -> list[Chunk]:
    """contract가 있으면 그 특약 청크만 순서대로, k개 미만이면 나머지로 순서대로 채운다."""
    if contract is None:
        return ranked[:k]
    match = [c for c in ranked if _same_contract(c, contract)]
    if len(match) >= k:
        return match[:k]
    rest = [c for c in ranked if not _same_contract(c, contract)]
    return (match + rest)[:k]


# ---------- 검색기 ----------

class CachedRerank:
    """HybridRRF 상위 pool개를 CrossEncoder로 재정렬(retrieve.HybridRerank와 같은 순서 규칙)
    + 디스크 점수 캐시 + 특약 필터 지원."""

    def __init__(self, chunks: list[Chunk], model: str = RERANK_MODEL, pool: int = RERANK_POOL):
        self.chunks = list(chunks)
        self.pool = pool
        self.cache = RerankCache(model)
        self.rrf = HybridRRF(self.chunks)
        self.last_ce_sec = 0.0

    def search(self, query: str, k: int = 5, contract: str | None = None) -> list[Chunk]:
        self.last_ce_sec = 0.0
        k = max(0, min(k, len(self.chunks)))
        if k == 0:
            return []
        n = max(self.pool, k)
        if contract is None:
            cand = [self.chunks[i] for i in self.rrf.ranked(query, n)]
        else:
            deep = [self.chunks[i] for i in self.rrf.ranked(query, max(CF_DEPTH, n))]
            cand = apply_contract_filter(deep, contract, n)
        sc, self.last_ce_sec = self.cache.score(query, cand)
        reranked = [cand[j] for j in _top(sc, len(cand))]  # 동점이면 후보 순위가 앞선 것 먼저
        return apply_contract_filter(reranked, contract, k)


RETRIEVERS = {
    "dense_e5": DenseE5,
    "hybrid_rrf": HybridRRF,
    "hybrid_rerank": lambda chunks: CachedRerank(chunks, RERANK_MODEL, RERANK_POOL),
    "dense_bgem3": DenseBGEM3,
}
EXTRA_RETRIEVERS = {
    "hybrid_rerank_p10": lambda chunks: CachedRerank(chunks, RERANK_MODEL, 10),
    "hybrid_rerank_mini": lambda chunks: CachedRerank(chunks, MINI_RERANK_MODEL, 30),
}
ALL_RETRIEVERS = {**RETRIEVERS, **EXTRA_RETRIEVERS}


def is_reranker(retriever: str) -> bool:
    return "rerank" in retriever


def config_name(parser: str, retriever: str, contract_filter: bool) -> str:
    return f"{parser}/{retriever}" + ("+cf" if contract_filter else "")


def parse_config(name: str) -> tuple[str, str, bool]:
    m = re.fullmatch(r"([^/]+)/([^/+]+)(\+cf)?", name.strip())
    if not m or m.group(1) not in PARSERS or m.group(2) not in ALL_RETRIEVERS:
        raise ValueError(f"bad config {name!r}; expected <parser>/<retriever>[+cf]")
    return m.group(1), m.group(2), bool(m.group(3))


def all_configs() -> list[str]:
    """비재정렬 검색기를 먼저(빨리 끝나는 것부터) 나열한다."""
    order = sorted(ALL_RETRIEVERS, key=lambda r: (is_reranker(r), list(ALL_RETRIEVERS).index(r)))
    return [config_name(p, r, cf) for r in order for p in PARSERS for cf in (False, True)]


def _row_name(row: dict) -> str:
    return config_name(row["parser"], row["retriever"], bool(row.get("contract_filter")))


# ---------- 실행 ----------

_CHUNKS: dict[str, list[Chunk]] = {}
_RETR: dict[tuple[str, str], object] = {}


def get_chunks(parser: str) -> list[Chunk]:
    if parser not in _CHUNKS:
        pdf = str(PDF)
        _CHUNKS[parser] = chunk_pages(parse_pdf(pdf, parser), contract_by_page=page_contract_names(pdf))
    return _CHUNKS[parser]


def get_retriever(parser: str, retriever: str):
    key = (parser, retriever)
    if key not in _RETR:
        _RETR[key] = ALL_RETRIEVERS[retriever](get_chunks(parser))
    return _RETR[key]


def contract_names(chunks: list[Chunk]) -> list[str]:
    return sorted({display_name(c.contract) for c in chunks})


def _search(r, query: str, k: int, contract: str | None) -> tuple[list[Chunk], float]:
    """(결과, 재정렬 캐시가 비어 있을 때의 질의 시간)."""
    t0 = time.perf_counter()
    if isinstance(r, CachedRerank):
        out = r.search(query, k, contract=contract)
        wall = time.perf_counter() - t0
        # 실제로 계산한 CrossEncoder 시간은 빼고, 사용한 쌍들의 저장된 계산 시간을 더한다
        return out, max(0.0, wall - r.cache.last_miss_wall) + r.last_ce_sec
    deep = r.search(query, CF_DEPTH if contract else k)
    out = apply_contract_filter(deep, contract, k)
    return out, time.perf_counter() - t0


def run_config(
    parser: str,
    retriever_name: str,
    questions: list[dict],
    k: int = TOP_K,
    contract_filter: bool = False,
) -> dict:
    """questions: {"id","question","golds"} → {"parser","retriever","contract_filter","mrr5",
    "hit1","hit5","n","sec_per_query","details"}."""
    chunks = get_chunks(parser)
    names = contract_names(chunks)
    r = get_retriever(parser, retriever_name)
    # 워밍업(모델 로드)은 시간에서 뺀다
    if isinstance(r, CachedRerank):
        _cross_encoder(r.cache.model)
        r.rrf.search("워밍업", 1)
    else:
        r.search("워밍업", 1)
    items, secs, details = [], [], []
    for q in questions:
        contract = question_contract(q["question"], names) if contract_filter else None
        out, sec = _search(r, q["question"], k, contract)
        secs.append(sec)
        passages = [c.text for c in out]
        items.append({"id": q["id"], "golds": q["golds"], "passages": passages})
        s = score_question(q["golds"], passages)
        rank = round(1 / s["rr5"]) if s["rr5"] else None
        details.append({"id": q["id"], "rank": rank, "chunk_ids": [c.chunk_id for c in out],
                        "filter_contract": contract})
    res = evaluate(items)
    return {
        "parser": parser,
        "retriever": retriever_name,
        "contract_filter": contract_filter,
        "reranker": is_reranker(retriever_name),
        **res,
        "sec_per_query": float(np.mean(secs)) if secs else 0.0,
        "details": details,
    }


def run_grid(questions: list[dict], configs: list[str] | None = None) -> list[dict]:
    """configs가 없으면 기본 12개(PARSERS × RETRIEVERS, 필터 없음)."""
    if configs is None:
        configs = [config_name(p, r, False) for r in RETRIEVERS for p in PARSERS]
    rows = []
    for name in configs:
        p, r, cf = parse_config(name)
        t0 = time.perf_counter()
        row = run_config(p, r, questions, contract_filter=cf)
        _log(f"[grid] {name:40s} mrr5={row['mrr5']:.4f} hit1={row['hit1']:.4f} "
             f"hit5={row['hit5']:.4f} n={row['n']} sec/q={row['sec_per_query']:.3f} "
             f"(run {time.perf_counter() - t0:.0f}s)")
        rows.append(row)
    return rows


# ---------- 선택 ----------

def _rank_key(row: dict) -> tuple:
    return (-row["mrr5"], -row["hit5"], -row["hit1"])


def sort_rows(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=_rank_key)  # 안정 정렬: 완전 동점은 입력 순서


def select_best(tune_rows: list[dict], val_rows: list[dict]) -> dict:
    """tune MRR@5 순(동점 → Hit@5 → Hit@1)으로 줄 세운다. 재정렬기를 쓰는 조합은
    tune MRR@5가 최고 비재정렬 조합보다 0.02 이상 높고, val MRR@5도 같은 비재정렬 조합보다
    높을 때만 뽑는다(그런 조합 중 tune 순위가 가장 높은 것). 아니면 최고 비재정렬 조합."""
    ranked = sort_rows(tune_rows)
    non_rr = [r for r in ranked if not is_reranker(r["retriever"])]
    if not non_rr:
        raise ValueError("no non-reranker config in tune rows")
    base = non_rr[0]
    val_by = {_row_name(r): r for r in val_rows}
    base_val = val_by.get(_row_name(base))

    def fmt(r):
        return f"MRR@5 {r['mrr5']:.4f} / Hit@1 {r['hit1']:.4f} / Hit@5 {r['hit5']:.4f}"

    chosen, reason = base, None
    notes = []
    for r in ranked:
        if r is base:
            break
        if not is_reranker(r["retriever"]):
            continue
        gain = r["mrr5"] - base["mrr5"]
        v = val_by.get(_row_name(r))
        if gain < SELECT_MARGIN - 1e-12:
            notes.append(f"{_row_name(r)}: tune gain {gain:+.4f} < {SELECT_MARGIN}")
            continue
        if v is None or base_val is None:
            notes.append(f"{_row_name(r)}: tune gain {gain:+.4f} but no val comparison available")
            continue
        if not v["mrr5"] > base_val["mrr5"]:
            notes.append(f"{_row_name(r)}: tune gain {gain:+.4f} but val MRR@5 {v['mrr5']:.4f} "
                         f"<= {base_val['mrr5']:.4f}")
            continue
        chosen = r
        reason = (f"reranker {_row_name(r)} beats best non-reranker {_row_name(base)} on tune by "
                  f"{gain:+.4f} (>= {SELECT_MARGIN}) and on val ({v['mrr5']:.4f} > "
                  f"{base_val['mrr5']:.4f}). tune: {fmt(r)}")
        break
    if reason is None:
        reason = (f"best non-reranker on tune: {_row_name(base)} ({fmt(base)})"
                  + (f"; val {fmt(base_val)}" if base_val else "")
                  + ("; rerankers rejected: " + "; ".join(notes) if notes else
                     "; no reranker config ranked above it on tune"))
    return {
        "parser": chosen["parser"],
        "retriever": chosen["retriever"],
        "contract_filter": bool(chosen.get("contract_filter")),
        "reason": reason,
    }


# ---------- 파일 입출력 ----------

def load_split(split: str, path: Path = EVAL_SET) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    return [it for it in items if it["split"] == split]


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_rows(split: str, rows: list[dict]) -> None:
    """같은 조합은 새 결과로 교체하며 기존 파일에 병합한다."""
    gpath = RESULTS / f"grid_{split}.json"
    qpath = RESULTS / f"grid_{split}_questions.json"
    old = {_row_name(r): r for r in _read_json(gpath, [])}
    oldq = _read_json(qpath, {})
    for r in rows:
        name = _row_name(r)
        old[name] = {k: v for k, v in r.items() if k != "details"}
        oldq[name] = r["details"]
    merged = sort_rows(list(old.values()))
    _write_json(gpath, merged)
    _write_json(qpath, {k: oldq[k] for k in (_row_name(r) for r in merged) if k in oldq})


def val_configs_from_tune(top: int = 5) -> list[str]:
    tune = sort_rows(_read_json(RESULTS / "grid_tune.json", []))
    if not tune:
        raise SystemExit("results/grid_tune.json missing: run --split tune first")
    names = [_row_name(r) for r in tune[:top]]
    best_nr = next(r for r in tune if not is_reranker(r["retriever"]))
    if _row_name(best_nr) not in names:
        names.append(_row_name(best_nr))
    return names


# ---------- 점검 / 보고서 ----------

FOOTER_CHECKS = {
    "registration_no": re.compile(r"\d{15,}"),
    "SHINHAN LIFE": re.compile(r"SHINHAN LIFE"),
    "ThePride_header_with_pageno": re.compile(r"ThePride신한우리아이치아보험PlusⅢ\(무배당, 갱신형\)[\s|]*\d{1,3}[\s|]*$"),
    "bare_page_number": re.compile(r"^\s*[#*_\-–]*\s*\d{1,3}\s*[*_\-–]*\s*$"),
}


def footer_sanity() -> dict:
    """파서별 정리된 전체 문서와 청크에 남은 머리글·바닥글 흔적 수."""
    out = {}
    for p in PARSERS:
        pages = parse_pdf(str(PDF), p)
        lines = {k: 0 for k in FOOTER_CHECKS}
        examples: dict[str, list] = defaultdict(list)
        for pt in pages:
            for line in pt.text.splitlines():
                for k, rx in FOOTER_CHECKS.items():
                    if rx.search(line):
                        lines[k] += 1
                        if len(examples[k]) < 2:
                            examples[k].append(f"p{pt.page}: {line.strip()[:90]}")
        chunks = get_chunks(p)
        in_chunks = {k: sum(1 for c in chunks if any(rx.search(l) for l in c.text.splitlines()))
                     for k, rx in FOOTER_CHECKS.items()}
        out[p] = {"lines": lines, "chunks_with": in_chunks, "n_chunks": len(chunks),
                  "examples": dict(examples)}
    return out


def _fmt_row(r: dict, i: int | None = None) -> str:
    cells = ([str(i)] if i is not None else []) + [
        f"`{_row_name(r)}`", "yes" if is_reranker(r["retriever"]) else "",
        f"{r['mrr5']:.4f}", f"{r['hit1']:.4f}", f"{r['hit5']:.4f}", f"{r['sec_per_query']:.3f}"]
    return "| " + " | ".join(cells) + " |"


def _stratum_mrr(details: list[dict], items: dict) -> dict[str, tuple[float, int]]:
    acc = defaultdict(list)
    for d in details:
        acc[items[d["id"]].get("contract") or NO_CONTRACT].append(1 / d["rank"] if d["rank"] else 0.0)
    return {k: (sum(v) / len(v), len(v)) for k, v in sorted(acc.items())}


def write_report(sanity: dict | None = None) -> str:
    tune = sort_rows(_read_json(RESULTS / "grid_tune.json", []))
    val = sort_rows(_read_json(RESULTS / "grid_val.json", []))
    tq = _read_json(RESULTS / "grid_tune_questions.json", {})
    vq = _read_json(RESULTS / "grid_val_questions.json", {})
    items = {it["id"]: it for it in json.loads(EVAL_SET.read_text(encoding="utf-8"))["items"]}
    sel = select_best(tune, val)
    L = ["# Task 6: parser × retriever grid", "",
         f"Eval set: `data/eval_v2.json` (tune {sum(1 for i in items.values() if i['split']=='tune')}, "
         f"val {sum(1 for i in items.values() if i['split']=='val')}). Metric: official MRR@5 "
         "(bigram coverage >= 0.7 on the first 500 chars of each passage = full chunk text incl. header).",
         "sec/q = mean seconds per query with warm embeddings and a cold reranker cache "
         "(non-reranker search time measured + stored CrossEncoder compute time of the pairs used).",
         "`+cf` = contract filter (restrict to the rider named in the question; fill if < k).", ""]
    L += ["## Selection", "", f"**Selected: `{config_name(sel['parser'], sel['retriever'], sel['contract_filter'])}`**", "",
          f"Rule: rank by tune MRR@5 (tie → Hit@5 → Hit@1); a reranker config wins only if its tune MRR@5 "
          f"beats the best non-reranker by >= {SELECT_MARGIN} AND it also beats that config on val.", "",
          f"Reason: {sel['reason']}", ""]
    hdr = "| # | config | reranker | MRR@5 | Hit@1 | Hit@5 | sec/q |\n|---|---|---|---|---|---|---|"
    L += ["## Tune: all configs (sorted)", "", hdr] + [_fmt_row(r, i) for i, r in enumerate(tune, 1)] + [""]
    # base vs +cf
    by = {_row_name(r): r for r in tune}
    L += ["## Tune: base vs +cf", "", "| parser/retriever | base MRR@5 | +cf MRR@5 | Δ | base Hit@5 | +cf Hit@5 |",
          "|---|---|---|---|---|---|"]
    for r in ALL_RETRIEVERS:
        for p in PARSERS:
            b, c = by.get(config_name(p, r, False)), by.get(config_name(p, r, True))
            if b and c:
                L.append(f"| `{p}/{r}` | {b['mrr5']:.4f} | {c['mrr5']:.4f} | {c['mrr5']-b['mrr5']:+.4f} "
                         f"| {b['hit5']:.4f} | {c['hit5']:.4f} |")
    L.append("")
    if val:
        tby = {_row_name(r): r for r in tune}
        L += ["## Val: configs run on val", "",
              "Per ruling: top 5 by tune + best non-reranker; any other rows were run for information "
              "(they rank below the selected config on tune, so they cannot change the selection).", "",
              "| # | config | reranker | MRR@5 | Hit@1 | Hit@5 | sec/q | tune MRR@5 |", "|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(val, 1):
            t = tby.get(_row_name(r))
            L.append(_fmt_row(r, i)[:-1] + f"| {t['mrr5']:.4f} |" if t else _fmt_row(r, i))
        L.append("")
        val_names = {_row_name(v) for v in val}
        tune_top = [_row_name(r) for r in tune if _row_name(r) in val_names]
        L += [f"Tune order of these configs: {', '.join(f'`{n}`' for n in tune_top)}; "
              f"val order: {', '.join(f'`{_row_name(r)}`' for r in val)}.", ""]
    L += ["## Per-contract-stratum MRR@5 (top 3 by tune)", ""]
    for r in tune[:3]:
        name = _row_name(r)
        L += [f"### `{name}`", "", "| stratum | tune MRR@5 (n) | val MRR@5 (n) |", "|---|---|---|"]
        ts = _stratum_mrr(tq.get(name, []), items)
        vs = _stratum_mrr(vq.get(name, []), items) if name in vq else {}
        for k in sorted(set(ts) | set(vs)):
            a = f"{ts[k][0]:.3f} ({ts[k][1]})" if k in ts else "-"
            b = f"{vs[k][0]:.3f} ({vs[k][1]})" if k in vs else "-"
            L.append(f"| {k} | {a} | {b} |")
        L.append("")
    for split, qd in (("tune", tq), ("val", vq)):
        if not qd:
            continue
        ids = [d["id"] for d in next(iter(qd.values()))]
        missed = [i for i in ids if all(not any(d["id"] == i and d["rank"] for d in v) for v in qd.values())]
        L += [f"## Questions every {split} config misses ({len(missed)} of {len(ids)}, over {len(qd)} configs)", ""]
        for i in missed:
            it = items[i]
            L.append(f"- **{i}** [{it.get('contract') or NO_CONTRACT}] {it['question']}")
            for g in it["golds"]:
                L.append(f"  - gold (p{','.join(map(str, it.get('pages', [])))}): "
                         + g.replace("\n", " ")[:300])
        L.append("")
    sel_name = config_name(sel["parser"], sel["retriever"], sel["contract_filter"])
    for split, qd in (("tune", tq), ("val", vq)):
        if sel_name not in qd:
            continue
        missed = [d for d in qd[sel_name] if not d["rank"]]
        L += [f"## Questions the selected config misses on {split} ({len(missed)})", ""]
        for d in missed:
            it = items[d["id"]]
            L.append(f"- **{d['id']}** [{it.get('contract') or NO_CONTRACT}] {it['question']}")
            for g in it["golds"]:
                L.append("  - gold: " + g.replace("\n", " ")[:300])
        L.append("")
    if sanity:
        L += ["## Sanity check: header/footer remnants after clean_text", "",
              "| parser | chunks | " + " | ".join(FOOTER_CHECKS) + " |",
              "|---|---|" + "---|" * len(FOOTER_CHECKS)]
        for p, s in sanity.items():
            L.append(f"| {p} | {s['n_chunks']} | " + " | ".join(
                f"{s['lines'][k]} lines / {s['chunks_with'][k]} chunks" for k in FOOTER_CHECKS) + " |")
        L.append("")
        for p, s in sanity.items():
            for k, ex in s["examples"].items():
                L.append(f"- {p} {k}: " + " ; ".join(f"`{e}`" for e in ex))
        L.append("")
    text = "\n".join(L)
    (RESULTS / "grid_report.md").write_text(text, encoding="utf-8")
    _write_json(RESULTS / "selection.json", sel)
    return text


def _print_table(rows: list[dict]) -> None:
    for i, r in enumerate(sort_rows(rows), 1):
        print(f"{i:2d} {_row_name(r):40s} mrr5={r['mrr5']:.4f} hit1={r['hit1']:.4f} "
              f"hit5={r['hit5']:.4f} sec/q={r['sec_per_query']:.3f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["tune", "val"], required=True)
    ap.add_argument("--configs", nargs="*", help="<parser>/<retriever>[+cf] or 'all' "
                    "(default: tune=all, val=top N by tune + best non-reranker)")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args(argv)

    if args.configs and args.configs != ["all"]:
        configs = args.configs
    elif args.split == "tune" or args.configs == ["all"]:
        configs = all_configs()
    else:
        configs = val_configs_from_tune(args.top)
    for c in configs:
        parse_config(c)
    questions = load_split(args.split)
    _log(f"[grid] split={args.split} n={len(questions)} configs={len(configs)}")
    rows = run_grid(questions, configs)
    save_rows(args.split, rows)
    _print_table(_read_json(RESULTS / f"grid_{args.split}.json", []))
    if not args.no_report and (RESULTS / "grid_tune.json").exists():
        write_report(footer_sanity())


if __name__ == "__main__":
    main()
