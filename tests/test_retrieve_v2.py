# tests/test_retrieve_v2.py — v2: Fusion3, 질의 재작성 융합, LLM 재정렬, selection_v2 제출 경로
import json

import numpy as np
import pytest

from pipeline import make_submission, retrieve_v2, run_grid
from pipeline.chunk import Chunk
from pipeline.retrieve import BM25
from pipeline.retrieve_v2 import (
    Fusion3,
    V2Config,
    V2Pipeline,
    llm_rerank,
    rewrite_query,
    rrf_fuse,
)


@pytest.fixture(autouse=True)
def _isolated_spend(monkeypatch):
    """실제 캐시의 누적 비용(v3 이후 기본 한도 초과)이 테스트의 가짜 호출을 막지 않게 한다."""
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})


def _chunks(n=6):
    texts = [
        "[주계약] 제1조(목적) 이 계약은 피보험자의 질병 또는 상해를 보장한다",
        "[주계약] 제2조(용어의 정의) 이 계약에서 사용하는 용어의 뜻은 다음과 같다",
        "[주계약] 제5조(보험금 지급사유) 회사는 피보험자가 입원한 경우 입원급여금을 지급한다",
        "[주계약] 제9조(계약 전 알릴 의무) 계약자는 청약할 때 사실대로 알려야 한다",
        "[골절진단특약] 제3조(보험금) 치아파절을 제외한 골절로 진단확정된 경우 지급한다",
        "[주계약] 제20조(해지환급금) 계약이 해지된 경우 해지환급금을 지급한다",
    ]
    contracts = [None, None, None, None, "골절진단특약", None]
    return [Chunk(f"m{i}", texts[i], i + 1, contracts[i], "", "") for i in range(n)]


class _FakeDense:
    """질의와 무관하게 고정 점수(모델 로드 없이)."""

    def __init__(self, scores):
        self._s = np.asarray(scores, dtype=np.float64)

    def scores(self, query):
        return self._s.copy()


# ---------- Fusion3 ----------

def test_rrf_fuse_sums_reciprocal_ranks():
    fused = rrf_fuse([[2, 0], [0]], n_items=3, k=60)
    assert fused[0] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 61)
    assert fused[1] == 0.0


def test_fusion3_excludes_zero_score_bm25_entries():
    chunks = _chunks()
    flat = [0.0] * len(chunks)  # dense: 모두 동점 → 인덱스 순
    f = Fusion3(chunks, dense=[_FakeDense(flat), _FakeDense(flat)])
    q = "해지환급금"
    bm = BM25(chunks).scores(q)
    assert bm[5] > 0 and (bm[:5] <= 0).all()
    s = f.scores(q)
    # BM25 점수 0인 청크는 BM25 몫(1/(60+rank))을 받지 않는다: dense 두 개 몫만
    for i in range(5):
        assert s[i] == pytest.approx(2 / (60 + i + 1))
    assert s[5] == pytest.approx(2 / (60 + 6) + 1 / 61)


def test_fusion3_is_deterministic_and_returns_k():
    chunks = _chunks()
    dense = [_FakeDense([0.1, 0.5, 0.3, 0.5, 0.2, 0.0]), _FakeDense([0.4, 0.4, 0.1, 0.0, 0.9, 0.3])]
    f = Fusion3(chunks, dense=dense)
    a = [c.chunk_id for c in f.search("보험금 지급", k=4)]
    b = [c.chunk_id for c in Fusion3(chunks, dense=dense).search("보험금 지급", k=4)]
    assert a == b and len(a) == 4
    assert f.ranked("보험금 지급", 6) == f.ranked("보험금 지급", 6)
    assert sorted(f.ranked("보험금 지급", 6)) == list(range(6))


# ---------- 파이프라인: 재작성 융합 + bge 재정렬 ----------

class _StubReranker:
    """RerankCache 인터페이스: score(query, chunks) -> (scores, cold_sec). 질의를 기록."""

    def __init__(self, prefer=None):
        self.queries = []
        self.last_miss_wall = 0.0
        self.prefer = prefer or {}

    def score(self, query, chunks):
        self.queries.append(query)
        return np.array([self.prefer.get(c.chunk_id, 0.0) for c in chunks]), 0.1 * len(chunks)


class _StubFirst:
    """질의별로 정해 둔 순위를 돌려주는 1단계 검색기."""

    def __init__(self, n, by_query):
        self.n, self.by_query = n, by_query

    def scores(self, query):
        s = np.zeros(self.n)
        for r, i in enumerate(self.by_query.get(query, [])):
            s[i] = 1.0 / (r + 1)
        return s

    def ranked(self, query, n):
        from pipeline.retrieve import _top
        return _top(self.scores(query), n)


def test_rewrite_fusion_reranks_with_original_question():
    chunks = _chunks()
    first = _StubFirst(len(chunks), {"원래 질문": [0, 1], "약관 용어 A": [4, 2], "약관 용어 B": [4, 3]})
    rr = _StubReranker()
    cfg = V2Config(first_stage="fusion3", pool=3, rewrite=True, llm=None, contract_filter=False)
    p = V2Pipeline(chunks, cfg, first=first, reranker=rr,
                   rewriter=lambda q: ["약관 용어 A", "약관 용어 B"])
    out = p.search("원래 질문", k=3)
    assert rr.queries == ["원래 질문"]  # bge는 항상 원래 질문으로
    # 후보 pool = 세 순위의 RRF 상위 3: 4(두 번 1위), 0, 그다음 1/2 중 RRF 동점 → 인덱스 작은 1
    assert [c.chunk_id for c in p.last["pool"]] == ["m4", "m0", "m1"]
    assert len(out) == 3


def test_without_rewrite_pool_is_first_stage_order():
    chunks = _chunks()
    first = _StubFirst(len(chunks), {"q": [3, 1, 5]})
    rr = _StubReranker(prefer={"m5": 2.0, "m1": 1.0})
    p = V2Pipeline(chunks, V2Config(pool=3, contract_filter=False), first=first, reranker=rr)
    out = p.search("q", k=3)
    assert [c.chunk_id for c in p.last["pool"]] == ["m3", "m1", "m5"]
    assert [c.chunk_id for c in out] == ["m5", "m1", "m3"]


def test_contract_filter_keeps_only_named_rider_when_enough():
    chunks = _chunks()
    first = _StubFirst(len(chunks), {"q": [0, 4, 1]})
    p = V2Pipeline(chunks, V2Config(pool=3, contract_filter=True), first=first, reranker=_StubReranker())
    out = p.search("q", k=1, contract="골절진단특약")
    assert [c.chunk_id for c in out] == ["m4"]


# ---------- LLM 재정렬 (CLI 스텁) ----------

def _resp(ids, cost=0.01):
    return {"structured_output": {"ids": ids}, "total_cost_usd": cost, "duration_ms": 1234}


def test_llm_rerank_drops_unknown_ids_and_fills_from_bge_order(tmp_path, monkeypatch):
    chunks = _chunks()
    calls = []

    def fake(system, user, *, model, schema, **kw):
        calls.append((system, user, model))
        return _resp(["m3", "nope", "m3", "m1"])

    monkeypatch.setattr(retrieve_v2, "call_claude", fake)
    bge_order = [chunks[i] for i in (2, 0, 1, 3, 5, 4)]
    out = llm_rerank("질문", bge_order, top_n=4, model="claude-sonnet-5-5", cache_dir=tmp_path)
    assert [c.chunk_id for c in out] == ["m3", "m1", "m2", "m0", "m5", "m4"]
    assert len(calls) == 1 and calls[0][2] == "claude-sonnet-5-5"
    # top_n 밖 후보(m5, m4)는 프롬프트에 없다; 전체 텍스트(헤더 포함)는 있다
    assert "m5" not in calls[0][1] and chunks[3].text in calls[0][1]
    # 캐시: 두 번째 호출은 CLI를 부르지 않는다
    out2 = llm_rerank("질문", bge_order, top_n=4, model="claude-sonnet-5-5", cache_dir=tmp_path)
    assert [c.chunk_id for c in out2] == [c.chunk_id for c in out] and len(calls) == 1


def test_llm_rerank_cache_key_depends_on_model_and_candidates(tmp_path, monkeypatch):
    chunks = _chunks()
    n = {"calls": 0}

    def fake(system, user, *, model, schema, **kw):
        n["calls"] += 1
        return _resp([])

    monkeypatch.setattr(retrieve_v2, "call_claude", fake)
    out = llm_rerank("질문", chunks, top_n=3, model="a", cache_dir=tmp_path)
    assert [c.chunk_id for c in out] == [c.chunk_id for c in chunks]  # 빈 응답 → bge 순서 그대로
    llm_rerank("질문", chunks, top_n=3, model="b", cache_dir=tmp_path)
    llm_rerank("질문", chunks[1:], top_n=3, model="a", cache_dir=tmp_path)
    llm_rerank("질문", chunks, top_n=3, model="a", cache_dir=tmp_path)
    assert n["calls"] == 3


def test_rewrite_query_returns_two_cached_strings(tmp_path, monkeypatch):
    n = {"calls": 0}

    def fake(system, user, *, model, schema, **kw):
        n["calls"] += 1
        return {"structured_output": {"rewrites": [" 해지환급금 지급 ", "계약 해지 시 환급금", "셋째"]},
                "total_cost_usd": 0.002, "duration_ms": 500}

    monkeypatch.setattr(retrieve_v2, "call_claude", fake)
    out = rewrite_query("보험 깨면 돈 돌려받나요?", cache_dir=tmp_path)
    assert out == ["해지환급금 지급", "계약 해지 시 환급금"]
    assert rewrite_query("보험 깨면 돈 돌려받나요?", cache_dir=tmp_path) == out and n["calls"] == 1


def test_spend_cap_blocks_uncached_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieve_v2, "call_claude", lambda *a, **k: _resp(["m0"]))
    monkeypatch.setattr(retrieve_v2, "SPEND_CAP_USD", 0.0)
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})
    with pytest.raises(retrieve_v2.BudgetExceeded):
        llm_rerank("질문", _chunks(), top_n=3, model="a", cache_dir=tmp_path)


def test_pipeline_llm_stage_uses_top_n_of_bge_order():
    chunks = _chunks()
    first = _StubFirst(len(chunks), {"q": [0, 1, 2, 3, 4, 5]})
    rr = _StubReranker(prefer={"m5": 5, "m4": 4, "m3": 3, "m2": 2, "m1": 1})
    seen = {}

    def fake_llm(question, cands, top_n):
        seen["cands"] = [c.chunk_id for c in cands]
        seen["top_n"] = top_n
        return [cands[2]] + [c for c in cands if c is not cands[2]]

    cfg = V2Config(pool=6, llm="claude-sonnet-5-5", top_n=4, contract_filter=False)
    p = V2Pipeline(chunks, cfg, first=first, reranker=rr, llm_reranker=fake_llm)
    out = p.search("q", k=5)
    assert seen["cands"] == ["m5", "m4", "m3", "m2", "m1", "m0"] and seen["top_n"] == 4
    assert [c.chunk_id for c in out] == ["m3", "m5", "m4", "m2", "m1"]


def test_v2config_name():
    assert V2Config("fusion3", 50).name() == "fusion3_rerank_p50+cf"
    assert V2Config("hybrid", 30, rewrite=True, llm="claude-opus-5-5").name() == \
        "hybrid_rerank_p30+qr+llm-opus+cf"
    cfg = V2Config.from_dict(V2Config("fusion3", 50, True, "claude-sonnet-5-5", 20).to_dict())
    assert cfg.name() == "fusion3_rerank_p50+qr+llm-sonnet+cf"


# ---------- selection_v2 제출 경로 ----------

class _StubPipe:
    def __init__(self, chunks):
        self.chunks = chunks
        self.queries = []

    def search(self, query, k=5, contract=None):
        self.queries.append((query, contract))
        off = sum(map(ord, query)) % len(self.chunks)
        rot = self.chunks[off:] + self.chunks[:off]
        return rot[:k]


def _w(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_build_submission_from_selection_v2(tmp_path, monkeypatch):
    chunks = [Chunk(f"s-{i}", f"[주계약] 제{i}조 본문 {i}", i, "주계약", "", "") for i in range(8)]
    made = {}

    def fake_get_pipeline(sel):
        made["sel"] = sel
        made["p"] = _StubPipe(chunks)
        return made["p"]

    monkeypatch.setattr(run_grid, "get_chunks", lambda parser: chunks)
    monkeypatch.setattr(retrieve_v2, "get_pipeline", fake_get_pipeline)
    monkeypatch.setattr(make_submission, "_prefetch_llm", lambda *a, **k: None)
    tpl = _w(tmp_path / "t.json", {"results": [{"id": i, "question": f"질문 {i}", "contexts": []}
                                               for i in ("q001", "q002")]})
    sel = _w(tmp_path / "selection_v2.json", {"pipeline": "v2", "parser": "docling",
             **V2Config("fusion3", 50, False, None, 20).to_dict(), "reason": "x"})
    out = tmp_path / "submission.json"
    make_submission.build_submission(tpl, str(out), selection_path=sel)
    assert made["sel"]["first_stage"] == "fusion3" and made["sel"]["pool"] == 50
    assert [q for q, _ in made["p"].queries] == ["질문 q001", "질문 q002"]
    make_submission.validate_submission(str(out), tpl)


def test_parse_variant_roundtrip():
    from pipeline.run_v2 import parse_variant
    for name in ["fusion3_rerank_p30+cf", "hybrid_rerank_p50+cf", "fusion3_rerank_p50+qr+cf",
                 "fusion3_rerank_p50+qr+llm-sonnet+cf", "fusion3_rerank_p30+llm-opus@n10+cf"]:
        assert parse_variant(name).name() == name
    with pytest.raises(ValueError):
        parse_variant("bm25+cf")


def test_llm_calls_use_cli_isolation_flags(tmp_path, monkeypatch):
    seen = {}

    def fake(system, user, *, model, schema, extra_args=()):
        seen["extra"] = extra_args
        return _resp(["m0"])

    monkeypatch.setattr(retrieve_v2, "call_claude", fake)
    llm_rerank("질문", _chunks(), top_n=3, model="a", cache_dir=tmp_path)
    assert "--strict-mcp-config" in seen["extra"] and "--disable-slash-commands" in seen["extra"]
