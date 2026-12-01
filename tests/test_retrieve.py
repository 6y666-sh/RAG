# tests/test_retrieve.py
from pipeline.chunk import Chunk
from pipeline.retrieve import DenseE5, HybridRRF

def _chunks():
    return [
        Chunk("c1", "[특정임플란트치조골이식술치료보장특약A10] 제3조(보험금) 감액 지급", 10, "특정임플란트치조골이식술치료보장특약A10", "제3조", ""),
        Chunk("c2", "[장애인전용보험전환특약] 제3조(보험금) 감액 지급", 20, "장애인전용보험전환특약", "제3조", ""),
    ]

def test_hybrid_returns_k_results_with_contract_name_match_first():
    r = HybridRRF(_chunks()).search("임플란트 보험금 감액", k=2)
    assert len(r) == 2 and r[0].chunk_id == "c1"

def test_dense_returns_k_results():
    assert len(DenseE5(_chunks()).search("임플란트", k=2)) == 2


# ---------- 추가 테스트 ----------

import json
from pathlib import Path

import pytest

from pipeline.retrieve import (
    BM25,
    RETRIEVER_CLASSES,
    DenseBGEM3,
    HybridRerank,
    tokenize,
)

ROOT = Path(__file__).resolve().parent.parent


def _more_chunks():
    texts = [
        "[주계약] 제1조(목적) 이 계약은 피보험자의 질병 또는 상해를 보장한다",
        "[주계약] 제2조(용어의 정의) 이 계약에서 사용하는 용어의 뜻은 다음과 같다",
        "[주계약] 제5조(보험금 지급사유) 회사는 피보험자가 입원한 경우 입원급여금을 지급한다",
        "[주계약] 제9조(계약 전 알릴 의무) 계약자는 청약할 때 사실대로 알려야 한다",
        "[골절진단특약] 제3조(보험금) 치아파절을 제외한 골절로 진단확정된 경우 지급한다",
        "[주계약] 제20조(해지환급금) 계약이 해지된 경우 해지환급금을 지급한다",
    ]
    return [Chunk(f"m{i}", t, i + 1, None, "", "") for i, t in enumerate(texts)]


def test_tokenize_whitespace_and_bigrams():
    toks = tokenize("보험금, 지급!")
    assert "보험금" in toks and "지급" in toks
    assert "보험" in toks and "험금" in toks
    assert "," not in "".join(toks) and "!" not in "".join(toks)


def test_bm25_ranks_exact_term_match_first():
    chunks = _more_chunks()
    r = BM25(chunks).search("치아파절", k=3)
    assert r[0].chunk_id == "m4"


def test_hybrid_rrf_is_deterministic():
    chunks = _more_chunks()
    a = [c.chunk_id for c in HybridRRF(chunks).search("해지환급금 지급", k=5)]
    b = [c.chunk_id for c in HybridRRF(chunks).search("해지환급금 지급", k=5)]
    assert a == b


@pytest.mark.parametrize("cls", [BM25, DenseE5, HybridRRF])
def test_fast_retrievers_return_exactly_k_and_never_more_than_n(cls):
    chunks = _more_chunks()
    r = cls(chunks)
    assert len(r.search("보험금 지급", k=3)) == 3
    assert len(r.search("보험금 지급", k=50)) == len(chunks)
    out = r.search("보험금 지급", k=len(chunks))
    assert len({c.chunk_id for c in out}) == len(chunks)


def test_retriever_classes_keys():
    assert set(RETRIEVER_CLASSES) == {"dense_e5", "hybrid_rrf", "hybrid_rerank", "dense_bgem3"}


@pytest.mark.slow
@pytest.mark.parametrize("cls", [HybridRerank, DenseBGEM3])
def test_big_model_retrievers_return_exactly_k_and_never_more_than_n(cls):
    chunks = _more_chunks()
    r = cls(chunks)
    assert len(r.search("보험금 지급", k=3)) == 3
    assert len(r.search("보험금 지급", k=50)) == len(chunks)


@pytest.fixture(scope="module")
def real_chunks():
    from pipeline.chunk import chunk_pages
    from pipeline.parse import page_contract_names, parse_pdf

    pdf = str(ROOT / "policy.pdf")
    return chunk_pages(parse_pdf(pdf, "pymupdf4llm"), contract_by_page=page_contract_names(pdf))


@pytest.mark.slow
@pytest.mark.parametrize("cls", [HybridRerank, DenseBGEM3])
def test_big_model_retrievers_on_real_chunks(cls, real_chunks):
    q = json.loads((ROOT / "submission_template.json").read_text())["results"][0]["question"]
    r = cls(real_chunks).search(q, k=5)
    assert len(r) == 5
    assert all(isinstance(c, Chunk) for c in r)
