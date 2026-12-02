# tests/test_fill_v14.py — v14: passage를 그대로 두고 뒤따르는 원문으로 500자까지 채우기(단조)
from pipeline import fill_v14 as fv
from pipeline.score import coverage

PAGES = [(1, "제1조(목적)\n① 회사는 보험금을 지급합니다.\n② 다만, 고의인 경우에는 지급하지 않습니다.\n③ 회사는 서류를 받은 날부터 3영업일 이내에 지급합니다."),
         (2, "④ 지급이 늦어지면 이자를 더해 드립니다.\n" + "기타 조항입니다. " * 10),
         (3, "다른 특약 제1조(목적)\n이 특약은 별개입니다.")]
PC = {1: "치아특약(무배당)", 2: "치아특약(무배당)", 3: "다른특약(무배당)"}


def _st():
    return fv.Stream("docling", PAGES, PC)


def test_extend_appends_following_text_without_duplicating_punctuation():
    old = "[치아특약] 제1조(목적)\n① 회사는 보험금을 지급합니다.\n② 다만, 고의인 경우에는 지급하지 않습니다."
    new, info = fv.extend(old, [_st()], chunk_page=1, is_chunk=True)
    assert info["status"] == "extended" and new.startswith(old)
    assert new[len(old):].startswith("\n③ 회사는 서류를")
    assert "\n④ 지급이 늦어지면" in new  # 쪽 경계를 넘어 이어짐
    assert len(new) <= 500


def test_invariant_and_coverage_monotone_on_examples():
    st = _st()
    golds = ["③ 회사는 서류를 받은 날부터 3영업일 이내에 지급합니다.", "② 다만, 고의인 경우에는 지급하지 않습니다.",
             "④ 지급이 늦어지면 이자를 더해 드립니다.", "전혀 다른 문장"]
    for old in ["[치아특약] 제1조(목적)\n① 회사는 보험금을 지급합니다.",
                "② 다만, 고의인 경우에는 지급",  # 창(머리글 없음)이 단어 중간에서 끝남
                "기타 조항입니다. 기타 조항입니다."]:
        new, _ = fv.extend(old, [st], chunk_page=1, is_chunk=old.startswith("["))
        assert new[:len(old)] == old and len(new) <= 500
        for g in golds:
            assert coverage(g, new) >= coverage(g, old)
    old = "[치아특약] 제1조(목적)\n① 회사는 보험금을 지급합니다."
    new, _ = fv.extend(old, [st], chunk_page=1, is_chunk=True)
    assert coverage(golds[0], new) > coverage(golds[0], old)


def test_rider_question_does_not_cross_into_another_contract():
    old = "④ 지급이 늦어지면 이자를 더해 드립니다."
    new, _ = fv.extend(old, [_st()], rider="치아특약")
    assert "다른 특약" not in new and "별개" not in new
    new2, _ = fv.extend(old, [_st()], rider=None)
    assert "다른 특약" in new2  # 특약 미지정이면 넘어가도 됨


def test_not_located_and_full_passages_unchanged():
    new, info = fv.extend("어디에도 없는 문장입니다", [_st()])
    assert new == "어디에도 없는 문장입니다" and info["status"] == "not_located"
    full = "가" * 500
    assert fv.extend(full, [_st()])[0] == full


def test_cut_prefers_line_or_sentence_end_in_last_30_chars():
    follow = "가" * 80 + ".\n" + "나" * 100
    assert fv.cut(follow, 100) == "가" * 80 + "."
    assert fv.cut("가" * 200, 100) == "가" * 100  # 경계 없으면 정확히 100
    assert fv.cut("가" * 50 + ". " + "나" * 100, 70) == "가" * 50 + "."


def test_fallback_to_second_stream():
    other = fv.Stream("pymupdf", [(1, "패치 문단 첫 줄\n패치 다음 줄입니다.")], {1: "주계약"})
    new, info = fv.extend("패치 문단 첫 줄", [_st(), other])
    assert info["stream"] == "pymupdf" and new == "패치 문단 첫 줄\n패치 다음 줄입니다."


def test_cut_never_returns_empty_when_room_and_text_exist():
    assert fv.cut("\n" + "가" * 100, 20) == "\n" + "가" * 19
    assert fv.cut("\n다음 줄", 20) == "\n다음 줄"
