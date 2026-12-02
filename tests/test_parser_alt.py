# tests/test_parser_alt.py — v6: 다른 파서 렌더링 창 찾기, 마크다운 걷기, 2위 삽입 규칙, 특약 쪽 규칙
from pipeline.parser_alt import (
    allowed_pages,
    locate_page,
    best_alt,
    best_window,
    insert_alt,
    page_runs,
    strip_md,
    window_starts,
)
from pipeline.score import coverage

FILLER = "가나다라마바사아자차카타파하" * 3


# ---------- 마크다운 걷기 ----------

def test_strip_md_removes_heading_table_bold_and_rules():
    raw = "## 제3조(보험금의 지급사유)\n| 구분 | **지급금액** |\n|---|---|\n| 크라운치료 | 10만원 |\n---\n본문<br>이어짐"
    out = strip_md(raw)
    assert "#" not in out and "|" not in out and "**" not in out and "---" not in out and "<br>" not in out
    assert "제3조(보험금의 지급사유)" in out
    assert "구분 지급금액" in out
    assert "크라운치료 10만원" in out
    assert "본문 이어짐" in out


def test_strip_md_replaces_extraction_junk_with_space():
    out = strip_md("이\x00특약은\ufffd주된\x01보험계약")
    assert out == "이 특약은 주된 보험계약"
    assert coverage("이 특약은 주된 보험계약", out) == 1.0


def test_strip_md_drops_col_placeholders():
    assert strip_md("| 해약환급금 | 공제금액 | Col3 | Col4 | 실수령액 |") == "해약환급금 공제금액 실수령액"


def test_strip_md_keeps_plain_text():
    assert strip_md("회사는 보험금을 지급합니다.") == "회사는 보험금을 지급합니다."


# ---------- 창 찾기 ----------

def test_window_starts_include_line_starts_and_steps():
    text = "abc\ndefgh\n" + "x" * 50
    starts = window_starts(text, step=20)
    assert 0 in starts and 4 in starts and 10 in starts
    assert 20 in starts and 40 in starts
    assert starts == sorted(set(starts))


def test_best_window_finds_exact_substring_region():
    target = "피보험자가 보장개시일 이후에 크라운치료를 받은 경우 치아 1개당 크라운치료보험금을 지급합니다."
    text = (FILLER + "\n") * 20 + "② " + target + "\n" + (FILLER + "\n") * 20
    w, cov, start = best_window(text, target, max_chars=500, step=20)
    assert cov == 1.0
    assert target in w
    assert len(w) <= 500
    assert coverage(target, w) == 1.0


def test_best_window_prefers_line_start():
    target = "보험금 지급사유가 발생한 날부터 3년간 청구하지 않으면 소멸시효가 완성됩니다."
    text = (FILLER + "\n") * 5 + target + "\n" + (FILLER + "\n") * 5
    w, cov, start = best_window(text, target, step=20)
    assert cov == 1.0
    assert start == text.index(target)


def test_best_window_strips_markdown_in_window():
    target = "구분 치아치료 보장개시일 크라운치료 90일이 지난 날의 다음날"
    text = "| 구분 | 치아치료 보장개시일 |\n|---|---|\n| 크라운치료 | 90일이 지난 날의 다음날 |\n"
    w, cov, _ = best_window(text, target)
    assert "|" not in w and "---" not in w
    assert cov == 1.0


def test_best_window_empty_text():
    assert best_window("", "아무 글") == ("", 0.0, 0)


# ---------- 다른 파서 후보 고르기 ----------

def test_best_alt_picks_highest_coverage_parser_and_respects_min_cov():
    target = "피보험자가 보장개시일 이후에 크라운치료를 받은 경우 치아 1개당 크라운치료보험금을 지급합니다."
    good = {"markitdown": [(5, FILLER + target + FILLER)], "pymupdf4llm": [(5, FILLER * 4)]}
    alt = best_alt(target, good)
    assert alt["parser"] == "markitdown" and alt["page"] == 5 and alt["cov"] == 1.0
    assert best_alt(target, {"markitdown": [(5, FILLER * 4)]}, min_cov=0.5) is None


def test_page_runs_joins_consecutive_pages_only():
    runs = page_runs([(3, "a"), (4, "b"), (6, "c")])
    assert [r[0] for r in runs] == [[3, 4], [6]]
    assert runs[0][1] == "a\nb"


def test_locate_page_finds_page_holding_the_text():
    target = "탈장 음낭수종 포함 K42 배꼽탈장"
    pages = {10: "병명 분류코드 심장질환 I00", 11: "당뇨병 E10", 12: "탈장 (음낭수종 포함) K42 배꼽탈장", 13: ""}
    assert locate_page(target, pages, 10) == 12
    assert locate_page(target, {10: "탈장 K42 배꼽탈장 음낭수종 포함", 11: "탈장 K42 배꼽탈장 음낭수종 포함"}, 10) == 10
    assert locate_page(target, {}, 7) == 7


# ---------- 특약 쪽 규칙 ----------

def test_allowed_pages_neighbours_and_rider():
    contract = {9: "A특약", 10: "A특약", 11: "B특약"}
    assert allowed_pages(10, contract, None, n_pages=20) == [9, 10, 11]
    assert allowed_pages(10, contract, "A특약", n_pages=20) == [9, 10]
    assert allowed_pages(1, {1: "주계약", 2: "주계약"}, None, n_pages=2) == [1, 2]
    assert allowed_pages(10, contract, "C특약", n_pages=20) == []


# ---------- 2위 삽입 규칙 ----------

def _ctx():
    return ["[A] 제1조\n" + "가" * 10 + "첫째 문단 본문입니다", "둘째 문단", "셋째 문단", "넷째 문단", "다섯째 문단"]


def test_insert_alt_inserts_at_rank2_and_drops_old_rank5():
    ctx = _ctx()
    alt = "전혀 다른 렌더링의 글입니다"
    new, why = insert_alt(ctx, alt, body_cov=(0.6, 0.5))
    assert why == "inserted"
    assert new == [ctx[0], alt, ctx[1], ctx[2], ctx[3]]
    assert len(new) == 5 and new[0] == ctx[0]


def test_insert_alt_skips_when_not_material():
    ctx = _ctx()
    new, why = insert_alt(ctx, "다른 글", body_cov=(0.85, 0.3))
    assert new == ctx and why == "near_duplicate"
    new, why = insert_alt(ctx, "다른 글", body_cov=(0.3, 0.8))
    assert new == ctx and why == "near_duplicate"


def test_insert_alt_skips_exact_duplicate_and_empty():
    ctx = _ctx()
    new, why = insert_alt(ctx, ctx[2], body_cov=(0.5, 0.5))
    assert new == ctx and why == "duplicate"
    new, why = insert_alt(ctx, None, body_cov=None)
    assert new == ctx and why == "no_alt"
    new, why = insert_alt(ctx, "x" * 501, body_cov=(0.5, 0.5))
    assert new == ctx and why == "too_long"
