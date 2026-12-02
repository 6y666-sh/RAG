# tests/test_composite_v11.py — v11: 여러 부분 질문, 인용 파싱, 원문 위치 찾기·합성 창, 창 판정 규칙, 창 후보 추가
import pytest

from pipeline import retrieve_v2
from pipeline.answerable_v10 import Cand
from pipeline.composite_v11 import (
    add_window,
    composite_window,
    decide_window,
    is_multi_part,
    locate,
    norm_map,
    parse_quotes,
    quote_key,
    quote_pool,
)


@pytest.fixture(autouse=True)
def _isolated_spend(monkeypatch):
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})


def test_is_multi_part():
    assert is_multi_part("치석 제거 치료는 가입금액 대비 몇 %가 지급되고 한 해에 몇 번까지 인정되나요?")
    assert is_multi_part("보험금 청구서류표에서 사망으로 청구할 때 필요한 서류는 무엇이고 공통 항목은 무엇인가요?")
    assert not is_multi_part("미납으로 해지된 특약을 다시 살리려면 해지된 날로부터 몇 년 안에 신청해야 하나요?")
    assert not is_multi_part("이 보험은 갱신형인가요?")


def test_parse_quotes_drops_short_and_bad_items():
    r = parse_quotes({"reason": "r", "parts": ["a", "b"], "complete": True,
                      "quotes": [{"id": "c1", "quote": " 90일이 지난 날의 다음날로 합니다 "}, {"id": "c2", "quote": "예"},
                                 "bad", {"id": "c3"}]})
    assert r["quotes"] == [{"id": "c1", "quote": "90일이 지난 날의 다음날로 합니다"}]
    assert r["complete"] is True and r["parts"] == ["a", "b"]
    assert parse_quotes({"complete": True, "quotes": []})["complete"] is False


def test_quote_pool_and_key():
    cs = [Cand(f"c{i}", f"t{i}", "current" if i < 5 else ("window" if i % 2 else "bm25"), str(i)) for i in range(40)]
    pool = quote_pool(cs, 10)
    assert [c.source for c in pool[:5]] == ["current"] * 5 and all(c.source != "window" for c in pool)
    assert len(pool) == 10
    assert quote_key("q", pool)[0] == "llm_v11_quote"


def test_norm_map_positions():
    n, idx = norm_map("가 나,\n다")
    assert n == "가나다" and idx == [0, 2, 5]


LINES = ["제3조 보험금의 지급사유", "① 회사는 다음과 같이 지급합니다.", "1. 치석제거는 가입금액의 10%를",
         "지급합니다.", "2. 연간 1회를 한도로 합니다.", "② 다른 내용입니다.", "221215220000000278", "SHINHAN LIFE"]


def test_locate_finds_shortest_span_across_line_breaks():
    assert locate(LINES, ["가입금액의 10%를 지급합니다", "연간 1회를 한도로"]) == (2, 4)
    assert locate(LINES, ["없는 문장입니다 정말로"]) is None


def test_composite_window_contains_all_quotes_and_fits():
    pages = {7: LINES, 8: ["③ 다음 쪽의 내용으로 보험금을 감액합니다."]}
    w = composite_window(pages, ["가입금액의 10%를 지급합니다", "연간 1회를 한도로"])
    assert w["page"] == 7 and w["pages"] == [7]
    assert "10%" in w["text"] and "연간 1회" in w["text"] and len(w["text"]) <= 500
    assert "SHINHAN" not in w["text"]
    # 두 쪽에 걸친 인용
    w2 = composite_window(pages, ["연간 1회를 한도로", "다음 쪽의 내용으로 보험금을 감액"])
    assert w2["pages"] == [7, 8]
    # 허용 쪽 밖이면 없음
    assert composite_window(pages, ["가입금액의 10%를 지급합니다"], allowed_pages={8}) is None


def test_composite_window_none_when_core_too_long():
    long = ["가" * 300, "중간 " + "나" * 300, "끝 문장입니다 다라마"]
    assert composite_window({1: long}, ["가" * 20, "끝 문장입니다 다라마"]) is None


def test_decide_window():
    rank1 = "제3조 1. 치석제거는 가입금액의 10%를 지급합니다."
    text = {"c1": rank1, "c2": "다른 조항 해지환급금", "w": rank1 + " 2. 연간 1회를 한도로 합니다 3. 파노라마",
            "w2": rank1 + " 2. 연간 1회를 한도로 합니다 3. 파노라마."}
    assert decide_window(["w", "w"], text, rank1, None) == ("no_window", None)
    assert decide_window(["w", "w"], text, rank1, "c1") == ("window_in_rank1", None)
    assert decide_window(["w", "w"], text, rank1, "w") == ("accepted", "w")
    assert decide_window(["w2", "w"], text, rank1, "w") == ("accepted", "w2")
    assert decide_window(["c2", "c2"], text, rank1, "w") == ("picked_other", None)
    assert decide_window(["w", "c1"], text, rank1, "w")[1] is None
    assert decide_window(["c1"], text, rank1, "w") == ("pick_is_rank1", None)


def test_add_window_new_or_existing():
    cs = [Cand("c001", "보험금 지급 사유 충전치료 크라운치료 임플란트", "current", "ctx0", 0)]
    out, cid = add_window(cs, "보험금 지급 사유 충전치료", "p1")
    assert cid == "c001" and out is cs
    out, cid = add_window(cs, "전혀 다른 해지환급금 조항", "p1")
    assert cid == "c002" and out[-1].source == "composite" and len(out) == 2 and len(cs) == 1
