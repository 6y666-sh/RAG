# tests/test_chunk.py
from pipeline.parse import PageText
from pipeline.chunk import chunk_pages

def test_every_chunk_within_500_chars_including_header():
    pages = [PageText(page=1, text="제1조(목적) " + "가" * 1200, parser="t")]
    chunks = chunk_pages(pages)
    assert chunks and all(len(c.text) <= 500 for c in chunks)

def test_short_clauses_merged_within_same_article():
    text = "제2조(정의) 가. 짧음\n나. 짧음\n다. 짧음"
    chunks = chunk_pages([PageText(page=1, text=text, parser="t")])
    assert all(len(c.text) >= 150 or c.article == "제2조" for c in chunks)

def test_header_has_contract_and_article():
    text = "[특정임플란트치조골이식술치료보장특약A10]\n제3조(보험금의 지급사유) 본문입니다."
    c = chunk_pages([PageText(page=10, text=text, parser="t")])[0]
    assert c.contract.startswith("특정임플란트")
    assert c.text.startswith("[특정임플란트치조골이식술치료보장특약A10] 제3조")

def test_unknown_contract_is_marked_not_inherited():
    pages = [
        PageText(page=5, text="[특약A]\n제1조(목적) 내용", parser="t"),
        PageText(page=6, text="제1조(목적) 다른 내용", parser="t"),
    ]
    chunks = chunk_pages(pages)
    assert chunks[1].contract is None and "[특약 미확인]" in chunks[1].text


# ---------- 추가 테스트 (rulings 1-6) ----------

import re

import pytest

from pipeline.chunk import Chunk


def _para(marker: str, n: int, ch: str) -> str:
    return f"{marker} " + ch * n


def test_contract_inherited_across_pages_until_restart():
    # ruling 2: 특약 제목은 한 번만 나오고 여러 쪽에 걸친다 -> 다음 쪽도 같은 특약
    pages = [
        PageText(page=1, text="[보철치료보장특약A10(무배당, 갱신형)]\n제1조(목적) " + "가" * 200, parser="t"),
        PageText(page=2, text="제2조(용어의 정의) " + "나" * 200, parser="t"),
        PageText(page=3, text="제3조(보험금의 지급사유) " + "다" * 200, parser="t"),
    ]
    chunks = chunk_pages(pages)
    assert [c.article for c in chunks] == ["제1조", "제2조", "제3조"]
    assert all(c.contract == "보철치료보장특약A10(무배당, 갱신형)" for c in chunks)
    assert [c.page for c in chunks] == [1, 2, 3]


def test_restart_at_article_one_without_signal_gives_none_until_new_signal():
    pages = [
        PageText(page=1, text="[특약A]\n제1조(목적) 내용\n제2조(정의) 내용", parser="t"),
        PageText(page=2, text="제1조(목적) 재시작\n제2조(정의) 이어짐", parser="t"),
        PageText(page=3, text="[특약B]\n제1조(목적) 새 특약", parser="t"),
    ]
    chunks = chunk_pages(pages)
    got = [(c.page, c.article, c.contract) for c in chunks]
    assert got == [
        (1, "제1조", "특약A"), (1, "제2조", "특약A"),
        (2, "제1조", None), (2, "제2조", None),
        (3, "제1조", "특약B"),
    ]
    assert all(c.text.startswith("[특약 미확인] ") for c in chunks if c.contract is None)


def test_contract_by_page_footer_names_override_inheritance():
    # ruling 1(b): 쪽별 바닥글 특약명이 상속·재시작 규칙보다 우선
    pages = [
        PageText(page=10, text="제1조(목적) 주계약 내용", parser="t"),
        PageText(page=11, text="제1조(목적) 크라운 특약 내용", parser="t"),
        PageText(page=12, text="제2조(정의) 크라운 특약 정의", parser="t"),
    ]
    names = {10: "주계약", 11: "크라운치료보장특약A10(무배당, 갱신형)", 12: "크라운치료보장특약A10(무배당, 갱신형)"}
    chunks = chunk_pages(pages, contract_by_page=names)
    assert [c.contract for c in chunks] == ["주계약", names[11], names[11]]
    assert chunks[1].text.startswith("[크라운치료보장특약A10] 제1조(목적)\n")


def test_bracket_title_beats_footer_name():
    pages = [PageText(page=3, text="[특약X]\n제1조(목적) 내용", parser="t")]
    chunks = chunk_pages(pages, contract_by_page={3: "다른특약"})
    assert chunks[0].contract == "특약X"


def test_header_drops_trailing_parenthetical():
    text = "[특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형)]\n제3조(보험금의 지급사유) 본문입니다."
    c = chunk_pages([PageText(page=1, text=text, parser="t")])[0]
    assert c.contract == "특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형)"
    assert c.text == "[특정임플란트치조골이식술치료보장특약A10] 제3조(보험금의 지급사유)\n본문입니다."


def test_article_spanning_pages_is_one_chunk_with_start_page():
    pages = [
        PageText(page=7, text="[특약A]\n제5조(보험금 등의 청구) 첫 쪽 본문", parser="t"),
        PageText(page=8, text="둘째 쪽에 이어지는 본문", parser="t"),
    ]
    chunks = chunk_pages(pages)
    assert len(chunks) == 1
    assert chunks[0].page == 7
    assert "첫 쪽 본문" in chunks[0].text and "둘째 쪽에 이어지는 본문" in chunks[0].text


def test_long_article_split_at_hang_markers_and_header_repeated():
    body = "\n".join(_para(m, 180, ch) for m, ch in zip("①②③④", "가나다라"))
    text = "[특약A]\n제4조(보험금 지급에 관한 세부규정)\n" + body
    chunks = chunk_pages([PageText(page=1, text=text, parser="t")])
    assert len(chunks) >= 2
    header = "[특약A] 제4조(보험금 지급에 관한 세부규정)\n"
    assert all(c.text.startswith(header) and len(c.text) <= 500 for c in chunks)
    # 항은 쪼개지지 않는다
    for m, ch in zip("①②③④", "가나다라"):
        holders = [c for c in chunks if f"{m} " in c.text]
        assert len(holders) == 1 and ch * 180 in holders[0].text


def test_single_long_hang_uses_sliding_window_with_overlap():
    letters = "".join(chr(0xAC00 + i * 7) for i in range(1500))  # 서로 다른 글자
    text = "[특약A]\n제6조(긴 조항)\n① " + letters
    chunks = chunk_pages([PageText(page=1, text=text, parser="t")])
    assert len(chunks) >= 3
    assert all(len(c.text) <= 500 for c in chunks)
    bodies = [c.text.split("\n", 1)[1] for c in chunks]
    joined = "".join(bodies)
    assert all(ch in joined for ch in letters)  # 빠지는 글자 없음
    for a, b in zip(bodies, bodies[1:]):
        overlap = a[-100:]
        assert overlap in b  # 인접 창이 약 1/3 겹친다


def test_hang_longer_than_budget_split_at_ho_markers():
    items = "\n".join(f"{i}. " + "호" * 150 for i in range(1, 6))
    text = "[특약A]\n제3조(보험금의 지급사유)\n① 다음과 같습니다.\n" + items
    chunks = chunk_pages([PageText(page=1, text=text, parser="t")])
    assert len(chunks) >= 2 and all(len(c.text) <= 500 for c in chunks)
    for i in range(1, 6):
        assert sum(f"{i}. " + "호" * 150 in c.text for c in chunks) == 1


def test_short_pieces_never_merge_across_articles_or_contracts():
    pages = [
        PageText(page=1, text="[특약A]\n제1조(목적) 짧다\n제2조(정의) 짧다", parser="t"),
        PageText(page=2, text="[특약B]\n제1조(목적) 짧다", parser="t"),
    ]
    chunks = chunk_pages(pages)
    assert [(c.contract, c.article) for c in chunks] == [
        ("특약A", "제1조"), ("특약A", "제2조"), ("특약B", "제1조"),
    ]


def test_small_tail_piece_merged_into_same_article():
    body = "① " + "가" * 300 + "\n② " + "나" * 250 + "\n③ 끝"
    text = "[특약A]\n제7조(세부)\n" + body
    chunks = chunk_pages([PageText(page=1, text=text, parser="t")])
    assert all(len(c.text) <= 500 for c in chunks)
    assert all(len(c.text) >= 150 for c in chunks)


def test_chunk_ids_and_markdown_stripping():
    text = (
        "[특약A]\n"
        "###### 제1관 목적 및 용어의 정의\n\n"
        "## 제1조 목적\n\n"
        "이 **특약은** 체결됩니다.\n\n"
        "제2조 용어의 정의\n\n"
        "|구분|내용|\n|---|---|\n|가|나<br>다|"
    )
    chunks = chunk_pages([PageText(page=1, text=text, parser="pymupdf4llm")])
    assert [c.chunk_id for c in chunks] == ["pymupdf4llm-00000", "pymupdf4llm-00001"]
    assert chunks[0].text == "[특약A] 제1조(목적)\n이 특약은 체결됩니다."
    assert "#" not in chunks[0].text and "*" not in chunks[0].text
    assert "구분" in chunks[1].text and "나 다" in chunks[1].text
    assert "---" not in chunks[1].text


def test_chunk_id_uses_run_parser_not_fallback_parser():
    pages = [
        PageText(page=1, text="[특약A]", parser="docling"),  # 짧은 쪽 fallback
        PageText(page=2, text="제1조(목적) 내용", parser="pymupdf4llm"),
        PageText(page=3, text="제2조(정의) 내용", parser="pymupdf4llm"),
    ]
    assert [c.chunk_id for c in chunk_pages(pages)] == ["pymupdf4llm-00000", "pymupdf4llm-00001"]


def test_toc_lines_are_not_articles():
    text = (
        "[특약A]\n#### 약 관 목 차\n\n제1관 목적\n\n제1조 목적\n\n제2조 용어의 정의\n\n"
        "제3조 보험금의 지급사유\n\n"
    )
    pages = [
        PageText(page=1, text=text, parser="t"),
        PageText(page=2, text="제1조 목적\n\n이 특약은 체결됩니다.\n\n제2조 용어의 정의\n\n정의 본문입니다.", parser="t"),
    ]
    chunks = chunk_pages(pages)
    assert [(c.page, c.article, c.contract) for c in chunks] == [(2, "제1조", "특약A"), (2, "제2조", "특약A")]


def test_reference_lines_are_not_article_headers():
    text = (
        "[특약A]\n제5조(보험금 등의 청구) 다음 서류를 냅니다.\n"
        "제3조(보험금의 지급사유)에서 정한 서류\n"
        "제24조(제1회 보험료 및 회사의 보장개시) 제1항에 따른 서류"
    )
    chunks = chunk_pages([PageText(page=1, text=text, parser="t")])
    assert len(chunks) == 1 and chunks[0].article == "제5조"


def test_non_article_text_uses_contract_and_heading():
    pages = [PageText(page=231, text="## 재해분류표\n\n|구분|코드|\n|---|---|\n|감염병|U00|", parser="t")]
    chunks = chunk_pages(pages, contract_by_page={231: "[별첨2] 표 1. 재해분류표"})
    assert chunks[0].contract == "[별첨2] 표 1. 재해분류표"
    assert chunks[0].text.startswith("[별첨2 표 1. 재해분류표] 재해분류표\n")
    assert "감염병 U00" in chunks[0].text


def test_chunk_is_dataclass_with_fields():
    c = chunk_pages([PageText(page=1, text="제1조(목적) 내용", parser="t")])[0]
    assert isinstance(c, Chunk)
    assert c.contract == "주계약" and c.article == "제1조"
    assert c.text.startswith("[주계약] 제1조(목적)\n")


@pytest.mark.slow
def test_page_contract_names_from_footer():
    from pipeline.parse import page_contract_names

    names = page_contract_names("policy.pdf")
    assert names[50] == "주계약"
    assert names[153] == "특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형)"
    assert names[154] == names[153]  # 짝수 쪽은 앞 쪽 이름을 이어받는다
    assert names[83].startswith("보철치료보장특약A10")
    assert names[221] == "표준하체인수특약"
    assert names[232].startswith("[별첨1]")
    assert len(names) == 294


# ---------- Fix round 1: 비조 본문은 논리 단위로 묶고 겹친다 ----------

def _wrapped_guide_page(n: int = 12) -> PageText:
    # 각 문장이 인쇄 줄바꿈으로 두 줄에 걸친다(첫 줄은 문장 끝이 아님).
    lines = ["## 총칙"]
    for i in range(n):
        lines.append(f"{i}) 문장{i}의 앞부분은 " + "가" * 40 + " 그리고 이어서")
        lines.append(f"문장{i}의 뒷부분 " + "나" * 20 + " 끝납니다.")
    return PageText(page=265, text="\n\n".join(lines), parser="t")


def test_text_pieces_never_end_on_wrapped_mid_sentence_line():
    chunks = chunk_pages([_wrapped_guide_page()], contract_by_page={265: "[별첨2] 표 3. 장해분류표"})
    assert len(chunks) >= 3 and all(len(c.text) <= 500 for c in chunks)
    for c in chunks:
        assert c.text.startswith("[별첨2 표 3. 장해분류표] 총칙\n")
        assert c.text.rstrip().endswith("끝납니다."), c.text[-40:]
        body_first = c.text.split("\n")[1]
        assert re.match(r"^\d+\) 문장", body_first), body_first  # 문장 중간에서 시작하지 않는다


def test_text_continuation_pieces_overlap_by_one_unit():
    chunks = chunk_pages([_wrapped_guide_page()], contract_by_page={265: "[별첨2] 표 3. 장해분류표"})
    for a, b in zip(chunks, chunks[1:]):
        a_body = a.text.split("\n", 1)[1].split("\n")
        last_unit = "\n".join(a_body[-2:])  # 마지막 논리 단위 = 문장 하나(두 줄)
        assert b.text.split("\n", 1)[1].startswith(last_unit)


def test_table_header_row_repeated_in_continuation_pieces():
    rows = "\n".join(f"|항목{i}|" + "지급사유 설명 " * 6 + f"|가입금액의 {i}%|" for i in range(20))
    text = "## 보험금 지급기준표\n\n|구분|지급사유|지급금액|\n|---|---|---|\n" + rows
    chunks = chunk_pages([PageText(page=78, text=text, parser="t")])
    assert len(chunks) >= 3 and all(len(c.text) <= 500 for c in chunks)
    for c in chunks:
        assert c.text.split("\n")[1] == "구분 지급사유 지급금액"
    for i in range(20):
        assert any(f"항목{i} " in c.text for c in chunks)
