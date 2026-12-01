# tests/test_score.py
from pipeline.score import coverage, is_hit, score_question

def test_normalization_ignores_space_and_punct():
    assert coverage("제 2 조, 보험금", "제2조 보험금을 지급한다") == 1.0

def test_coverage_is_partial():
    gold = "가나다라마바사아"          # bigram 7개
    passage = "가나다라"                 # 앞 3개 bigram 포함
    assert 0.3 < coverage(gold, passage) < 0.5

def test_hit_threshold_is_0_7():
    gold = "가나다라마바사아"
    assert is_hit(gold, "가나다라마바사")          # 6/7 ≈ 0.857
    assert not is_hit(gold, "가나다라")            # 3/7 ≈ 0.43

def test_passage_beyond_500_chars_is_ignored():
    gold = "가나다라마바사아자차카타파하"
    passage = "x" * 500 + gold
    assert not is_hit(gold, passage)

def test_mrr5_uses_first_hit_rank():
    gold = ["가나다라마바사아"]
    passages = ["무관한 내용", "관련없음 텍스트", "가나다라마바사아 본문", "x", "y"]
    out = score_question(gold, passages)
    assert out["rr5"] == 1 / 3 and out["hit5"] and not out["hit1"]
