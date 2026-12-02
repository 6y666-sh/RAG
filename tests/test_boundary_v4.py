# tests/test_boundary_v4.py — v4 경계 진단: 답 단위 넓히기, 판정 캐시, 구제 집합에 더하기
from pipeline import answer_window as aw
from pipeline import boundary_v4, retrieve_v2
from pipeline.answer_window import locate_quote
from pipeline.boundary_v4 import answer_unit, judge


def test_answer_unit_expands_to_enclosing_clause_line():
    raw = "제3조(지급)\n- ② 회사는 다음의 경우 보험금을 드립니다. 다만 재해는 50%를 지급합니다.\n- ③ 다음 항입니다."
    s, e = locate_quote(raw, "재해는 50%를 지급합니다")
    assert answer_unit(raw, s, e) == "② 회사는 다음의 경우 보험금을 드립니다. 다만 재해는 50%를 지급합니다."


def test_answer_unit_stops_at_inline_ho_marker_and_respects_cap():
    raw = "\n1. 첫째 호 내용입니다. 2. 둘째 호에 정답이 있습니다. 3. 셋째 호입니다."
    s, e = locate_quote(raw, "정답이 있습니다")
    assert answer_unit(raw, s, e) == "2. 둘째 호에 정답이 있습니다."
    long = "\n② " + "앞 문장입니다. " * 60 + "정답 문장입니다. " + "뒤 문장입니다. " * 60
    s, e = locate_quote(long, "정답 문장입니다")
    u = answer_unit(long, s, e, cap=100)
    assert len(u) <= 100 and "정답 문장입니다" in u


def test_judge_is_cached_and_isolated(tmp_path, monkeypatch):
    calls = []

    def fake(system, user, *, model, schema, **kw):
        calls.append(kw)
        return {"structured_output": {"needs_outside": True, "why": "빠짐"}, "total_cost_usd": 0.01,
                "duration_ms": 1}

    monkeypatch.setattr(retrieve_v2, "call_claude", fake)
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})
    a = judge("질문", "단위", "옛", cache_dir=tmp_path)
    assert a == {"needs_outside": True, "why": "빠짐"} and judge("질문", "단위", "옛", cache_dir=tmp_path) == a
    assert len(calls) == 1 and calls[0]["extra_args"] == retrieve_v2.CLI_ISOLATION


def test_apply_boundary_adds_llm_yes_candidates_in_safe_mode(monkeypatch):
    from tests.test_answer_window import _safe_fixture
    doc, chunks, by_id, base = _safe_fixture()
    q = {"quote": "회사는 피보험자가 충전치료를 받은 경우 보험금을 지급합니다", "source_ids": ["k0"],
         "answer_in_rank1": True}
    rec = aw.question_record({"id": "q1", "question": "질문"}, base, chunks, by_id, doc, q, mode="safe")
    assert not rec["rescue"]
    by_id["k0"] = aw.Chunk("k0", "[주계약] 제1조(목적)\n회사는", 1, None, "", "")  # 옛 청크가 단위를 덮지 못함
    monkeypatch.setattr(boundary_v4, "judge", lambda *a, **k: {"needs_outside": True, "why": "x"})
    monkeypatch.setattr(boundary_v4, "is_judge_cached", lambda *a, **k: True)
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})
    aw.apply_boundary([rec], {"threshold": 0.85}, {"q1": base}, by_id, doc, lambda m: None)
    assert rec["boundary_candidate"] and rec["boundary_add"] and rec["rescue"]
    assert rec["contexts"][0] == rec["window"] and len(set(rec["contexts"])) == 5
