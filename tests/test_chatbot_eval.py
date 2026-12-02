from chatbot.diagnose_search import gold_in
from pipeline.chunk import Chunk

GOLD = "회사는 동의철회 청구를 받은 날부터 1개월 이내에 처리를 완료하고 결과를 고객에게 알려야 한다."


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, text=text, page=1, contract=None, article="", clause="")


def test_gold_in_uses_official_hit_rule():
    wrong = _chunk("c1", "치아 보철 치료는 연간 한도 안에서 보험금을 지급하며 갱신계약에는 별도 기준이 적용된다.")
    right = _chunk("c2", GOLD)
    assert gold_in([wrong], [GOLD]) is False
    assert gold_in([wrong, right], [GOLD]) is True


def test_classify_missed_separates_unsearched_baseline():
    from chatbot.diagnose_search import classify_missed, was_searched
    assert was_searched("answered", ["질의"]) is True
    assert was_searched("out_of_scope", []) is False
    assert was_searched("answered", []) is False
    cases = [
        {"id": "q1", "searched": True, "baseline_hit": True},
        {"id": "q2", "searched": True, "baseline_hit": False},   # 후보 있음, 인용 실패
        {"id": "q3", "searched": False, "baseline_hit": False},  # 검색 안 함
        {"id": "q4", "searched": True, "baseline_hit": False},   # 후보에도 없음
    ]
    assert classify_missed(cases, [True, True, True, False]) == (["q2"], ["q3"])


# ---------- Task 2: 반복 평가 집계 ----------

def _row(sc, turn, status="answered", ok=True, gold=None, expect=("answered",), sec=10.0, cost=0.1, **kw):
    return {"scenario": sc, "turn": turn, "status": status, "status_ok": ok, "gold_hit": gold,
            "expect": list(expect), "sec": sec, "cost": cost, **kw}


def test_majority_picks_two_of_three():
    from chatbot.run_eval import majority
    runs = [[_row("M1", 1, ok=True, gold=None)], [_row("M1", 1, status="needs_info", ok=False)],
            [_row("M1", 1, ok=True)]]
    out = majority(runs)
    assert len(out) == 1 and out[0]["status_ok"] is True and out[0]["gold_hit"] is None
    assert out[0]["statuses"] == ["answered", "needs_info", "answered"] and out[0]["status"] == "answered"
    mixed = majority([[_row("S-q1", 1, gold=True)], [_row("S-q1", 1, gold=False)], [_row("S-q1", 1, gold=None)]])
    assert mixed[0]["gold_hit"] is False  # 비-None 값 True/False 동률 -> False


def test_summarize_counts_targets():
    from chatbot.run_eval import summarize
    rows = [
        _row("N4", 1, status="needs_info", ok=True, expect=["needs_info"]),
        _row("N5", 1, status="answered", ok=False, expect=["needs_info"]),
        _row("N2", 1, status="out_of_scope", ok=True, expect=["out_of_scope"]),
        _row("S-q049", 1, status="answered", ok=True, gold=True),
        _row("M1", 1, status="needs_info", ok=False),
        _row("X1", 1, status="answered", ok=True),
    ]
    s = summarize(rows, rows)
    assert s["needs_info_ok"] == 1 and s["scope_ok"] == 2
    assert s["over_ask"] == [("M1", 1)]
    assert s["status_ok_31"] == 3 and s["status_ok_new"] == 1
    assert s["gold_hit"] == 1 and s["turn_max"] == 10.0 and s["turn_median"] == 10.0


def test_step_seconds_from_ledger():
    from chatbot.run_eval import step_seconds
    rows = [{"llm_calls": [{"step": "03-04 route", "sec": 5.0}, {"step": "05-07 answer", "sec": 9.0}],
             "search_sec": 4.0, "sec": 18.0}]
    assert step_seconds(rows) == {"03-04 route": 5.0, "05-07 answer": 9.0, "search": 4.0, "turn": 18.0}


def test_compare_marks_targets():
    from chatbot.compare_eval import compare
    base = {"status_ok_31": 26, "status_ok_31_total": 31, "turn_median": 30.0}
    new = {"status_ok_31": 30, "status_ok_31_total": 31, "turn_median": 22.0}
    rows = {ln.split("|")[1].strip(): ln for ln in compare(base, new).splitlines()}
    ok = next(v for k, v in rows.items() if "상태" in k and "31" in k)
    assert "26" in ok and "30" in ok and "✓" in ok
    tm = next(v for k, v in rows.items() if "시간" in k and "중앙" in k)
    assert "✗" in tm
