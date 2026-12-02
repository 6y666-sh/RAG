# tests/test_retrieve_v5.py — v5: 넓은 후보(top-40) + Opus 재선택, 캐시 키, 재작성 융합 결정성, 창 문항 보존, 제출 경로
import json

import numpy as np
import pytest

from pipeline import make_submission, retrieve_v2, retrieve_v5
from pipeline.chunk import Chunk
from pipeline.retrieve_v2 import Fusion3, V2Config, V2Pipeline
from pipeline.retrieve_v5 import (
    WIDE_TOP_N,
    apply_window_rule,
    pick_cache_key,
    pick_wide,
    v5_config,
    wide_candidates,
)

OPUS = retrieve_v2.OPUS


@pytest.fixture(autouse=True)
def _isolated_spend(monkeypatch):
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})


def _c(cid, body, contract=None):
    return Chunk(cid, f"[{contract or '주계약'}] 제1조(목적)\n{body}", 1, contract, "", "")


_WORDS = ["치아", "보험금", "임플란트", "해지", "환급금", "청약", "고지", "보철", "충전", "틀니",
          "브릿지", "영구치", "연체", "납입", "면책", "청구", "서류", "진단", "골절", "수술"]


def _pool(n=45):
    return [_c(f"c{i}", f"{_WORDS[i % 20]} {_WORDS[(i * 7) % 20]} 조항 번호 {i} 내용 {i * 13}") for i in range(n)]


def _fake_call(calls, ids):
    def fake(system, user, *, model, schema, **kw):
        calls.append((model, user))
        return {"structured_output": {"ids": ids}, "total_cost_usd": 0.01, "duration_ms": 10}
    return fake


# ---------- 캐시 키 ----------

def test_cache_key_top_n_40_differs_from_top_n_20():
    cands = _pool(15)  # 후보가 20개 미만이면 보이는 후보는 같아도 키는 달라야 한다
    k20 = pick_cache_key("질문", cands, 20)
    k40 = pick_cache_key("질문", cands, 40)
    assert k20 != k40 and any("top_n=40" in p for p in k40)
    assert pick_cache_key("질문", cands, 40) == k40


def test_pick_wide_shows_40_and_does_not_reuse_v2_cache(tmp_path, monkeypatch):
    pool = _pool(45)
    calls = []
    monkeypatch.setattr(retrieve_v2, "call_claude", _fake_call(calls, ["c39", "zz", "c39", "c2"]))
    retrieve_v2.llm_rerank("질문", pool, 20, model=OPUS, cache_dir=tmp_path)  # v2 키(top-20)
    ids = pick_wide("질문", pool, top_n=WIDE_TOP_N, cache_dir=tmp_path)
    assert len(calls) == 2  # v2 캐시를 쓰지 않는다
    assert ids == ["c39", "c2"]  # 모르는/중복 id 제거
    user = calls[1][1]
    assert 'id="c39"' in user and 'id="c40"' not in user and "후보 문단 40개" in user
    assert pick_wide("질문", pool, top_n=WIDE_TOP_N, cache_dir=tmp_path) == ids and len(calls) == 2
    assert retrieve_v5.is_pick_cached("질문", pool, top_n=WIDE_TOP_N, cache_dir=tmp_path)


# ---------- 1단계: Fusion3 + 재작성 융합 ----------

class _FakeDense:
    def __init__(self, scores):
        self._s = np.asarray(scores, dtype=np.float64)

    def scores(self, query):
        return self._s.copy() + 0.001 * len(query)


class _StubReranker:
    def __init__(self):
        self.queries = []
        self.last_miss_wall = 0.0

    def score(self, query, chunks):
        self.queries.append(query)
        return np.array([float(int(c.chunk_id[1:]) % 7) for c in chunks]), 0.0


def _pipe(chunks):
    rng = np.random.default_rng(0)
    dense = [_FakeDense(rng.random(len(chunks))), _FakeDense(rng.random(len(chunks)))]
    first = Fusion3(chunks, dense=dense)
    rr = _StubReranker()
    rw = {"원래 질문 보험금": ["임플란트 보험금 지급", "보철 치료 정의"]}
    return V2Pipeline(chunks, v5_config({}), first=first, reranker=rr, rewriter=lambda q: rw[q]), rr


def test_v5_config_is_fusion3_rewrite_pool40_no_llm():
    cfg = v5_config({"contract_filter": True})
    assert (cfg.first_stage, cfg.pool, cfg.rewrite, cfg.llm, cfg.contract_filter) == ("fusion3", 40, True, None, True)


def test_rewrite_fusion_is_deterministic_and_bge_uses_original_question():
    chunks = _pool(60)
    p1, rr1 = _pipe(chunks)
    p2, _ = _pipe(chunks)
    a = [c.chunk_id for c in wide_candidates(p1, "원래 질문 보험금", None)]
    b = [c.chunk_id for c in wide_candidates(p2, "원래 질문 보험금", None)]
    assert a == b and len(a) == WIDE_TOP_N
    assert rr1.queries == ["원래 질문 보험금"]
    assert p1.last["rewrites"] == ["임플란트 보험금 지급", "보철 치료 정의"]
    # pool(재정렬 전) = 세 질의 1단계 순위의 RRF 상위 40
    from pipeline.retrieve import _top
    from pipeline.retrieve_v2 import positive_ranked, rrf_fuse
    qs = ["원래 질문 보험금", "임플란트 보험금 지급", "보철 치료 정의"]
    lists = [positive_ranked(p2.first.scores(q), 100) for q in qs]
    want = [chunks[i].chunk_id for i in _top(rrf_fuse(lists, len(chunks)), 40)]
    assert [c.chunk_id for c in p1.last["pool"]] == want


# ---------- 창 문항 보존 규칙 ----------

def test_window_rule_keeps_v4_contexts_when_rank1_unchanged():
    new = [_c(f"n{i}", f"본문 {i}") for i in range(5)]
    old = ["창 문단", "옛 1위", "a", "b", "c"]
    ctx, kept = apply_window_rule("q102", new, "n0", old, {"q102"})
    assert kept is True and ctx == old


def test_window_rule_uses_new_result_when_rank1_changed():
    new = [_c(f"n{i}", f"본문 {i}") for i in range(5)]
    old = ["창 문단", "옛 1위", "a", "b", "c"]
    ctx, kept = apply_window_rule("q102", new, "other", old, {"q102"})
    assert kept is False and ctx == [c.text for c in new]


def test_window_rule_ignores_non_window_questions():
    new = [_c(f"n{i}", f"본문 {i}") for i in range(5)]
    ctx, kept = apply_window_rule("q001", new, "n0", ["x"] * 5, {"q102"})
    assert kept is None and ctx == [c.text for c in new]


# ---------- selection_v5 제출 경로 ----------

def _w(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_build_submission_from_selection_v5(tmp_path, monkeypatch):
    seen = {}

    def fake_build(items, sel, log=None):
        seen["sel"], seen["q"] = sel, [it["question"] for it in items]
        return [{"id": it["id"], "question": it["question"], "contexts": [f"{it['id']} 문단 {j}" for j in range(5)]}
                for it in items]

    monkeypatch.setattr(retrieve_v5, "build_records", fake_build)
    tpl = _w(tmp_path / "t.json", {"results": [{"id": i, "question": f"질문 {i}", "contexts": []}
                                               for i in ("q001", "q002")]})
    sel = _w(tmp_path / "selection_v5.json", {"pipeline": "v5", "tag": "v5_wide"})
    out = tmp_path / "submission_v5_wide.json"
    recs = make_submission.build_submission(tpl, str(out), selection_path=sel)
    assert seen["sel"]["pipeline"] == "v5" and seen["q"] == ["질문 q001", "질문 q002"] and len(recs) == 2
    make_submission.validate_submission(str(out), tpl)
    got = json.loads(out.read_text(encoding="utf-8"))["results"]
    assert got[1]["contexts"][0] == "q002 문단 0"
