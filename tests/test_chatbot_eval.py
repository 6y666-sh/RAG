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
