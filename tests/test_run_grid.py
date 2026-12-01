# tests/test_run_grid.py
from pipeline.run_grid import PARSERS, RETRIEVERS

def test_grid_has_12_combinations():
    assert len(PARSERS) * len(RETRIEVERS) == 12


# ---------- 추가 테스트 ----------

import pytest

from pipeline.chunk import Chunk
from pipeline.retrieve import RETRIEVER_CLASSES
from pipeline.run_grid import (
    ALL_RETRIEVERS,
    apply_contract_filter,
    config_name,
    is_reranker,
    parse_config,
    select_best,
)


def test_retrievers_use_retriever_class_keys():
    assert set(RETRIEVERS) == set(RETRIEVER_CLASSES)
    assert {"hybrid_rerank_p10", "hybrid_rerank_mini"} <= set(ALL_RETRIEVERS)
    assert PARSERS == ["pymupdf4llm", "docling", "markitdown"]


def test_config_name_roundtrip():
    assert config_name("docling", "hybrid_rrf", True) == "docling/hybrid_rrf+cf"
    assert parse_config("docling/hybrid_rrf+cf") == ("docling", "hybrid_rrf", True)
    assert parse_config("markitdown/dense_e5") == ("markitdown", "dense_e5", False)
    with pytest.raises(ValueError):
        parse_config("nope/dense_e5")


def test_is_reranker():
    assert is_reranker("hybrid_rerank") and is_reranker("hybrid_rerank_p10") and is_reranker("hybrid_rerank_mini")
    assert not is_reranker("hybrid_rrf") and not is_reranker("dense_bgem3")


# ---------- 특약 필터 ----------

def _c(cid, contract):
    return Chunk(cid, f"[{contract}] 본문 {cid}", 1, contract, "", "")


RIDER = "표준하체인수특약"
OTHER = "장애인전용보험전환특약"


def test_contract_filter_unnamed_question_unchanged():
    ranked = [_c("a", OTHER), _c("b", RIDER), _c("c", None), _c("d", RIDER)]
    out = apply_contract_filter(ranked, None, k=3)
    assert [c.chunk_id for c in out] == ["a", "b", "c"]


def test_contract_filter_named_rider_restricts_results_in_order():
    ranked = [_c("a", OTHER), _c("b", RIDER), _c("c", None), _c("d", RIDER), _c("e", RIDER)]
    out = apply_contract_filter(ranked, RIDER, k=2)
    assert [c.chunk_id for c in out] == ["b", "d"]


def test_contract_filter_fills_with_rest_when_fewer_than_k_match():
    ranked = [_c("a", OTHER), _c("b", RIDER), _c("c", None), _c("d", RIDER)]
    out = apply_contract_filter(ranked, RIDER, k=4)
    assert [c.chunk_id for c in out] == ["b", "d", "a", "c"]


def test_contract_filter_matches_display_name_of_raw_contract():
    # Chunk.contract는 원 이름(끝 괄호 포함), question_contract는 display_name을 돌려준다
    raw = "표준하체인수특약(무배당)"
    ranked = [_c("a", OTHER), _c("b", raw)]
    assert [c.chunk_id for c in apply_contract_filter(ranked, RIDER, k=1)] == ["b"]


# ---------- 선택 규칙 ----------

def _row(parser, retriever, mrr5, hit1=0.5, hit5=0.8, cf=False):
    return {"parser": parser, "retriever": retriever, "contract_filter": cf,
            "mrr5": mrr5, "hit1": hit1, "hit5": hit5, "n": 10, "sec_per_query": 0.1}


def test_select_best_rejects_reranker_when_tune_gain_below_002():
    tune = [_row("pymupdf4llm", "hybrid_rerank", 0.615), _row("pymupdf4llm", "hybrid_rrf", 0.60)]
    val = [_row("pymupdf4llm", "hybrid_rerank", 0.70), _row("pymupdf4llm", "hybrid_rrf", 0.50)]
    sel = select_best(tune, val)
    assert (sel["parser"], sel["retriever"], sel["contract_filter"]) == ("pymupdf4llm", "hybrid_rrf", False)
    assert "reason" in sel and sel["reason"]


def test_select_best_accepts_reranker_with_tune_gain_and_better_val():
    tune = [_row("docling", "hybrid_rerank_mini", 0.62), _row("pymupdf4llm", "hybrid_rrf", 0.60)]
    val = [_row("docling", "hybrid_rerank_mini", 0.56), _row("pymupdf4llm", "hybrid_rrf", 0.55)]
    sel = select_best(tune, val)
    assert (sel["parser"], sel["retriever"]) == ("docling", "hybrid_rerank_mini")


def test_select_best_rejects_reranker_not_better_on_val():
    tune = [_row("docling", "hybrid_rerank", 0.70), _row("pymupdf4llm", "hybrid_rrf", 0.60)]
    val = [_row("docling", "hybrid_rerank", 0.55), _row("pymupdf4llm", "hybrid_rrf", 0.55)]
    sel = select_best(tune, val)
    assert sel["retriever"] == "hybrid_rrf"


def test_select_best_rejects_reranker_without_val_row():
    tune = [_row("docling", "hybrid_rerank", 0.70), _row("pymupdf4llm", "hybrid_rrf", 0.60)]
    val = [_row("pymupdf4llm", "hybrid_rrf", 0.55)]
    assert select_best(tune, val)["retriever"] == "hybrid_rrf"


def test_select_best_second_reranker_can_qualify_when_first_fails_val():
    tune = [_row("docling", "hybrid_rerank", 0.70), _row("docling", "hybrid_rerank_mini", 0.65),
            _row("pymupdf4llm", "hybrid_rrf", 0.60)]
    val = [_row("docling", "hybrid_rerank", 0.50), _row("docling", "hybrid_rerank_mini", 0.58),
           _row("pymupdf4llm", "hybrid_rrf", 0.55)]
    assert select_best(tune, val)["retriever"] == "hybrid_rerank_mini"


def test_select_best_tie_breaks_on_hit5_then_hit1():
    tune = [_row("docling", "dense_e5", 0.60, hit1=0.5, hit5=0.7),
            _row("markitdown", "dense_e5", 0.60, hit1=0.4, hit5=0.9),
            _row("pymupdf4llm", "dense_e5", 0.60, hit1=0.6, hit5=0.9)]
    sel = select_best(tune, [])
    assert sel["parser"] == "pymupdf4llm"
    tune2 = tune[:2]
    assert select_best(tune2, [])["parser"] == "markitdown"


def test_select_best_keeps_contract_filter_flag():
    tune = [_row("docling", "hybrid_rrf", 0.70, cf=True), _row("docling", "hybrid_rrf", 0.60)]
    sel = select_best(tune, [])
    assert sel["contract_filter"] is True and sel["retriever"] == "hybrid_rrf"


# ---------- 재정렬 캐시 ----------

class _FakeCE:
    def __init__(self):
        self.calls = 0

    def predict(self, pairs, batch_size=16):
        self.calls += len(pairs)
        # "임플란트"가 많이 들어 있을수록 높은 점수
        return [float(p[1].count("임플란트")) for p in pairs]


def test_cached_rerank_uses_disk_cache_and_contract_filter(tmp_path, monkeypatch):
    import pipeline.run_grid as rg

    fake = _FakeCE()
    monkeypatch.setattr(rg, "_cross_encoder", lambda name: fake)
    monkeypatch.setattr(rg, "RERANK_CACHE", tmp_path)
    chunks = [
        Chunk("x1", "[장애인전용보험전환특약] 임플란트 임플란트 임플란트 보험금", 1, OTHER, "", ""),
        Chunk("x2", "[표준하체인수특약] 임플란트 보험금", 2, RIDER, "", ""),
        Chunk("x3", "[표준하체인수특약] 보험금 지급", 3, RIDER, "", ""),
        Chunk("x4", "[주계약] 임플란트 임플란트 보험금", 4, None, "", ""),
    ]
    r = rg.CachedRerank(chunks, "fake/model", pool=4)
    out = r.search("임플란트 보험금", k=2)
    assert [c.chunk_id for c in out] == ["x1", "x4"]
    assert fake.calls == 4
    out = r.search("임플란트 보험금", k=3, contract=RIDER)
    assert [c.chunk_id for c in out] == ["x2", "x3", "x1"]
    assert fake.calls == 4  # 모두 캐시에서
    assert r.last_ce_sec >= 0.0
    assert len(list(tmp_path.rglob("*.json"))) == 1
