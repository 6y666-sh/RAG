# tests/test_cooccur_v12.py — v12: 동시 출현 창 점수·선택, 특약 쪽 제한, 판정 규칙, 쪽 종류
import pytest

from pipeline import retrieve_v2
from pipeline.cooccur_v12 import (
    DocIndex,
    accepted,
    cov_c,
    page_type,
    pair_key,
    pair_shown,
    select,
    verdict,
)
from pipeline.score import coverage, to_bigrams


@pytest.fixture(autouse=True)
def _isolated_spend(monkeypatch):
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})


P1 = "치석제거 보험금은 가입금액의 10%를 지급합니다."
P2 = "치석제거는 연간 1회를 한도로 보장합니다."
FILL = "\n".join(f"{i}. 관계없는 해지환급금 조항 내용입니다 번호 {i}" for i in range(60))


def _doc():
    pages = [(5, FILL[:900] + "\n" + P1), (6, FILL[:900]), (7, FILL[:900] + "\n" + P2), (8, FILL[:900]),
             (20, "요약서\n" + P1 + "\n" + P2 + "\n" + FILL[:300])]
    return DocIndex({"raw": pages})


def test_cov_c_matches_score_coverage():
    assert cov_c(to_bigrams(P1), to_bigrams(P1 + P2)) == pytest.approx(coverage(P1, P1 + P2))


def test_windows_find_cooccurrence_page_only():
    wins = _doc().windows([P1, P2], "치석제거 몇 %이고 연간 몇 회인가요?")
    assert wins and P1 in wins[0]["text"] and P2 in wins[0]["text"] and 20 in wins[0]["pages"]
    assert wins[0]["min_cov"] == pytest.approx(1.0)
    assert all(w["min_cov"] >= 0.6 for w in wins) and all(len(w["text"]) <= 500 for w in wins)
    assert all(20 in w["pages"] for w in wins)  # 5쪽과 7쪽은 한 창에 함께 들어가지 않는다


def test_windows_respect_allowed_pages_and_threshold():
    d = _doc()
    assert d.windows([P1, P2], "q", allowed_pages={5, 6, 7, 8}) == []
    assert d.windows([P1, "전혀 없는 문장 가나다라마바사"], "q") == []
    assert d.windows([], "q") == []


def test_windows_start_at_line_heads():
    for w in _doc().windows([P1, P2], "q"):
        assert w["text"].split("\n")[0] in {"요약서", P1, P2} or w["text"][0].isdigit()


def test_select_skips_rank1_covered_and_overlapping():
    wins = [{"text": P1 + " " + P2, "score": 1.0}, {"text": P1 + " " + P2 + " 추가", "score": 0.99},
            {"text": "다른 곳 " + P2 + " 그리고 " + P1 + " 요약표 상품 안내 가입 조건 정리", "score": 0.9},
            {"text": "세 번째 " + "가나다라마바사아자차카타파하" * 3, "score": 0.8}]
    out = select(wins, rank1="관계없는 1위 문단")
    assert out[0] is wins[0] and wins[1] not in out
    out = select(wins, rank1=P1 + " " + P2)
    assert wins[0] not in out
    assert len(select(wins * 5, rank1="x", top=3)) <= 3


def test_pair_order_and_verdict():
    a = pair_shown("창", "일위", True)
    b = pair_shown("창", "일위", False)
    assert [c.text for c in a] == ["창", "일위"] and [c.text for c in b] == ["일위", "창"]
    assert [c.cid for c in a] == ["A", "B"]
    assert pair_key("q", a) != pair_key("q", b)
    assert verdict("A", True) == "window" and verdict("B", False) == "window"
    assert verdict("B", True) == "rank1" and verdict(None, True) == "none"


def test_accepted_needs_both_window():
    assert accepted(["window", "window"])
    assert not accepted(["window", "rank1"])
    assert not accepted(["window"])
    assert not accepted(["none", "window"])


def test_page_type():
    assert page_type(10, "아무 내용") == "guide/summary"
    assert page_type(120, "<부표1> 보험금 지급기준표") == "table"
    assert page_type(120, "제3조 보험금의 지급사유") == "clause"
