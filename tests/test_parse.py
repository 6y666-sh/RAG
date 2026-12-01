# tests/test_parse.py
import pytest
from pipeline.parse import clean_text, parse_pdf, parse_pdf_raw

PDF = "policy.pdf"

def test_clean_removes_footer_with_registration_number():
    raw = "본문\n\n221215220000000278 특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형) 153\n"
    assert "221215220000000278" not in clean_text(raw)
    assert "본문" in clean_text(raw)

@pytest.mark.slow
def test_all_294_pages_present():
    pages = parse_pdf(PDF, "pymupdf4llm")
    assert len(pages) == 294
    assert [p.page for p in pages] == list(range(1, 295))

@pytest.mark.slow
def test_no_page_is_suspiciously_short_after_fallback():
    # 짧은 페이지는 어떤 파서도 더 많은 텍스트를 내지 못할 때만 허용한다(controller ruling).
    pages = parse_pdf(PDF, "pymupdf4llm")
    short = [p.page for p in pages if len(p.text) < 50]
    for other in ("docling", "markitdown"):
        for pt in parse_pdf_raw(PDF, other, short):
            assert len(pt.text) < 50, (other, pt.page, pt.text)
