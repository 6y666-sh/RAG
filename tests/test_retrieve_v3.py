# tests/test_retrieve_v3.py — v3: 불확실 문항 판정, 순열, Borda 투표, 2~5위 다양화, selection_v3 제출 경로
import json

import pytest

from pipeline import make_submission, retrieve_v2, retrieve_v3
from pipeline.chunk import Chunk
from pipeline.retrieve_v3 import (
    borda,
    decide_question,
    diversify,
    llm_pick,
    near_duplicate,
    permute,
    uncertain_reasons,
)

OPUS, SONNET = retrieve_v2.OPUS, retrieve_v2.SONNET


def _c(cid, body, contract=None, header=None):
    head = header or f"[{contract or '주계약'}] 제1조(목적)"
    return Chunk(cid, f"{head}\n{body}", 1, contract, "", "")


_BODIES = [
    "회사는 피보험자가 치아우식증으로 충전치료를 받은 경우 보험금을 지급합니다",
    "계약자는 청약할 때 회사가 서면으로 질문한 사항에 대하여 사실대로 알려야 합니다",
    "보험료 납입이 연체되는 경우 회사는 납입최고 기간을 정하여 알려드립니다",
    "계약이 해지된 경우 회사는 해지환급금을 계약자에게 지급합니다",
    "피보험자가 고의로 자신을 해친 경우에는 보험금을 지급하지 않습니다",
    "보험금 청구서류를 접수한 날부터 3영업일 이내에 보험금을 지급합니다",
    "임플란트 치료를 받은 경우 영구치 1개당 보험금을 지급합니다",
    "보철치료는 브릿지 틀니 임플란트를 말하며 각각의 정의는 별표와 같습니다",
]


def _pool(n=8):
    return [_c(f"c{i}", _BODIES[i]) for i in range(n)]


# ---------- 불확실 판정 ----------

def test_uncertain_reasons_each_rule():
    assert uncertain_reasons("a", "a", 1, 5) == []
    assert uncertain_reasons("a", "b", 1, 5) == ["disagree"]
    assert uncertain_reasons("a", "a", 6, 5) == ["bge_rank"]
    assert uncertain_reasons("a", "a", 5, 5) == []  # bge 5위는 불확실 아님
    assert uncertain_reasons("a", "a", 1, 4) == ["short_opus"]
    assert uncertain_reasons("a", "b", 9, 0) == ["disagree", "bge_rank", "short_opus"]


# ---------- 순열 ----------

def test_permutation_is_deterministic_and_seed_dependent():
    items = list(range(30))
    p1, p1b, p2 = permute(items, 1), permute(items, 1), permute(items, 2)
    assert p1 == p1b and sorted(p1) == items and p1 != items and p1 != p2
    assert items == list(range(30))  # 입력은 바꾸지 않는다
    assert permute([], 3) == []


def test_llm_pick_vote_cache_key_includes_seed_and_model(tmp_path, monkeypatch):
    pool = _pool()
    prompts = []

    def fake(system, user, *, model, schema, **kw):
        prompts.append((model, user))
        return {"structured_output": {"ids": ["c3", "zz", "c3", "c1"]}, "total_cost_usd": 0.01,
                "duration_ms": 10}

    monkeypatch.setattr(retrieve_v2, "call_claude", fake)
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})
    ids = llm_pick("질문", pool, OPUS, seed=1, cache_dir=tmp_path)
    assert ids == ["c3", "c1"]  # 모르는/중복 id 제거
    assert llm_pick("질문", pool, OPUS, seed=1, cache_dir=tmp_path) == ids and len(prompts) == 1
    llm_pick("질문", pool, OPUS, seed=2, cache_dir=tmp_path)
    llm_pick("질문", pool, SONNET, seed=1, cache_dir=tmp_path)
    assert len(prompts) == 3
    # 순열 순서대로 후보가 프롬프트에 들어간다
    order = [c.chunk_id for c in permute(pool, 1)]
    pos = [prompts[0][1].index(f'id="{cid}"') for cid in order]
    assert pos == sorted(pos)


def test_llm_pick_without_seed_reuses_v2_rerank_cache(tmp_path, monkeypatch):
    pool = _pool()
    n = {"calls": 0}

    def fake(system, user, *, model, schema, **kw):
        n["calls"] += 1
        return {"structured_output": {"ids": ["c2", "c0"]}, "total_cost_usd": 0.01, "duration_ms": 10}

    monkeypatch.setattr(retrieve_v2, "call_claude", fake)
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})
    out = retrieve_v2.llm_rerank("질문", pool, 4, model=OPUS, cache_dir=tmp_path)
    assert llm_pick("질문", pool, OPUS, top_n=4, cache_dir=tmp_path) == ["c2", "c0"]
    assert n["calls"] == 1 and [c.chunk_id for c in out][:2] == ["c2", "c0"]


# ---------- Borda ----------

def test_borda_points_over_top5():
    order, pts, firsts = borda([["a", "b", "c", "d", "e", "f"], ["b", "a"]], ["f", "e", "d", "c", "b", "a"])
    assert pts == {"a": 9, "b": 9, "c": 3, "d": 2, "e": 1}  # f는 6위라 0점
    assert firsts == {"a": 1, "b": 1}
    # a, b 동점·1위 표 동점 → bge 순서(b가 앞)
    assert order == ["b", "a", "c", "d", "e", "f"]


def test_borda_tie_broken_by_first_place_votes():
    # x: 5+1 = 6, y: 4+2 = 6, 1위 표는 x가 1개, y는 0개 → x 먼저 (bge 순서는 y가 앞)
    order, pts, _ = borda([["x", "y"], ["q", "w", "e", "y", "x"]], ["y", "x", "q", "w", "e"])
    assert pts["x"] == pts["y"] == 6
    assert order[:2] == ["x", "y"]


def test_borda_unvoted_follow_bge_order_and_unknown_ignored():
    order, pts, _ = borda([["c", "zz"]], ["a", "b", "c", "d"])
    assert order == ["c", "a", "b", "d"] and "zz" not in pts


# ---------- 2~5위 다양화 ----------

def test_near_duplicate_ignores_header_and_uses_threshold():
    a = _c("a", _BODIES[0], header="[주계약] 제3조(보험금의 지급사유)")
    b = _c("b", _BODIES[0] + " 다만 유치는 제외합니다", header="[다른특약] 제9조(다른 제목)")
    assert near_duplicate(a.text, b.text)
    # 같은 머리글(같은 조의 이웃 항)이라도 본문이 다르면 중복 아님
    c = _c("c", _BODIES[1], header="[주계약] 제3조(보험금의 지급사유)")
    assert not near_duplicate(a.text, c.text)


def test_diversify_skips_near_duplicate_and_keeps_rank1():
    pool = _pool()
    dup = _c("d0", _BODIES[0] + " 다만", header="[주계약] 제7조(다른 조)")
    ordering = [pool[0], dup, pool[1], pool[2], pool[3], pool[4]]
    out = diversify(ordering, None)
    assert [c.chunk_id for c in out] == ["c0", "c1", "c2", "c3", "c4"]
    # 1위 자리에 중복이 와도 1위는 그대로
    out = diversify([dup, pool[0], pool[1], pool[2], pool[3], pool[4]], None)
    assert out[0].chunk_id == "d0" and "c0" not in [c.chunk_id for c in out]


def test_diversify_fills_from_skipped_in_order():
    pool = _pool()
    d1 = _c("d1", _BODIES[0] + " 하나", header="[주계약] 제7조")
    d2 = _c("d2", _BODIES[0] + " 둘", header="[주계약] 제8조")
    out = diversify([pool[0], d1, pool[1], d2, pool[2]], None)
    assert [c.chunk_id for c in out] == ["c0", "c1", "c2", "d1", "d2"]


def test_diversify_never_adds_identical_text():
    pool = _pool()
    twin = Chunk("t0", pool[0].text, 2, None, "", "")
    out = diversify([pool[0], twin, pool[1], pool[2], pool[3], pool[4]], None)
    assert "t0" not in [c.chunk_id for c in out] and len({c.text for c in out}) == 5


def test_diversify_respects_contract_filter():
    R = "골절진단특약"
    riders = [_c(f"r{i}", _BODIES[i], contract=R) for i in range(6)]
    rider_dup = _c("rd", _BODIES[0] + " 추가", contract=R, header=f"[{R}] 제5조")
    main = [_c(f"m{i}", _BODIES[i + 2]) for i in range(3)]
    ordering = [main[0], riders[0], rider_dup, main[1], riders[1], riders[2], riders[3], riders[4], riders[5]]
    out = diversify(ordering, R)
    assert [c.chunk_id for c in out] == ["r0", "r1", "r2", "r3", "r4"]
    # 특약 청크가 5개보다 적으면 특약 먼저(중복 포함), 그다음 나머지
    out = diversify([main[0], riders[0], rider_dup, main[1], riders[1]], R)
    assert [c.chunk_id for c in out] == ["r0", "r1", "rd", "m0", "m1"]


# ---------- 문항 결정 ----------

def _fake_pick(table):
    calls = []

    def pick(question, cands, model, seed=None):
        calls.append((model, seed))
        return list(table[(model, seed)])

    return pick, calls


def test_decide_certain_question_keeps_v2_rank1_and_makes_no_votes():
    pool = _pool()
    pick, calls = _fake_pick({(OPUS, None): ["c2", "c0", "c1", "c3", "c4"],
                              (SONNET, None): ["c2", "c1"]})
    rec = decide_question("질문", None, pool, pick)
    assert rec["reasons"] == [] and not rec["uncertain"]
    assert rec["v2_ids"] == ["c2", "c0", "c1", "c3", "c4"]
    assert [c.chunk_id for c in rec["chunks"]][0] == "c2"
    assert len(calls) == 2 and rec["votes"] is None


def test_decide_uncertain_question_uses_borda_winner():
    pool = _pool()
    pick, calls = _fake_pick({
        (OPUS, None): ["c2", "c0", "c1", "c3", "c4"],
        (SONNET, None): ["c0", "c2"],
        (OPUS, 1): ["c0", "c2"], (OPUS, 2): ["c0", "c1"], (OPUS, 3): ["c2", "c0"],
        (SONNET, 4): ["c0"],
    })
    rec = decide_question("질문", None, pool, pick)
    assert rec["reasons"] == ["disagree"] and rec["uncertain"]
    assert sorted(s for m, s in calls if s is not None) == [1, 2, 3, 4]
    assert len(rec["votes"]) == 5 and rec["votes"][-1]["ids"] == ["c2", "c0", "c1", "c3", "c4"]
    assert rec["borda_ids"][0] == "c0" and rec["chunks"][0].chunk_id == "c0"
    assert rec["rank1_changed"]


def test_decide_rider_question_rank1_is_rider_chunk():
    R = "골절진단특약"
    riders = [_c(f"r{i}", _BODIES[i], contract=R) for i in range(5)]
    pool = [_c("m0", _BODIES[7])] + riders
    pick, _ = _fake_pick({
        (OPUS, None): ["m0", "r1", "r0", "r2", "r3"], (SONNET, None): ["m0"],
        (OPUS, 1): ["m0", "r2"], (OPUS, 2): ["m0", "r2"], (OPUS, 3): ["m0"], (SONNET, 4): ["m0"],
    })
    rec = decide_question("질문", R, pool, pick)
    assert rec["v2_ids"][0] == "r1"  # v2도 특약 필터 뒤 1위
    assert all(c.contract == R for c in rec["chunks"])
    assert rec["chunks"][0].chunk_id == "r2"


# ---------- selection_v3 제출 경로 ----------

def _w(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_build_submission_from_selection_v3(tmp_path, monkeypatch):
    pool = _pool()
    seen = {}

    def fake_build(items, sel, log=None):
        seen["sel"], seen["q"] = sel, [it["question"] for it in items]
        return [{"id": it["id"], "question": it["question"], "chunks": pool[i:i + 5]}
                for i, it in enumerate(items)]

    monkeypatch.setattr(retrieve_v3, "build_records", fake_build)
    tpl = _w(tmp_path / "t.json", {"results": [{"id": i, "question": f"질문 {i}", "contexts": []}
                                               for i in ("q001", "q002")]})
    sel = _w(tmp_path / "selection_v3.json", {"pipeline": "v3", "base": {"pipeline": "v2"}})
    out = tmp_path / "submission_v3.json"
    recs = make_submission.build_submission(tpl, str(out), selection_path=sel)
    assert seen["sel"]["pipeline"] == "v3" and seen["q"] == ["질문 q001", "질문 q002"]
    make_submission.validate_submission(str(out), tpl)
    got = json.loads(out.read_text(encoding="utf-8"))["results"]
    assert got[1]["contexts"] == [c.text for c in pool[1:6]] and len(recs) == 2
