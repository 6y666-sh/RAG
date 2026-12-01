"""policy.pdf를 페이지 단위 텍스트(PageText)로 바꾸는 파서 어댑터.

- 파서: pymupdf4llm, docling(CPU, OCR 없음), markitdown(1쪽짜리 PDF 단위)
- 페이지 번호는 1부터. 모든 페이지를 순서대로 반환한다(추출 실패 페이지는 빈 text).
- clean_text로 머리글·바닥글(등록번호+특약명+쪽수, 쪽수만 있는 줄 등)을 제거한다.
- 선택 파서의 정리된 텍스트가 50자 미만인 페이지는 나머지 두 파서 중 가장 긴 텍스트로
  대체하고(stderr에 기록), 그래도 PageText.parser에는 실제로 쓰인 파서 이름을 남긴다.
- 파서별 원본(정리 전) 페이지 텍스트는 data/cache/에 캐시한다.
  캐시 키: 파서 이름 + PDF 파일 크기 + mtime.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PARSERS = ("pymupdf4llm", "docling", "markitdown")
MIN_CHARS = 50
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"


@dataclass
class PageText:
    page: int
    text: str
    parser: str


# ---------- 머리글·바닥글 정리 ----------

_FOOTER_PATTERNS = [
    # 등록번호(15자리 이상 숫자열) 단독 또는 + 특약명/SHINHAN LIFE + 쪽수
    re.compile(r"^\d{15,}(\s+.*)?$"),
    # 회사명 바닥글: "SHINHAN LIFE 216"
    re.compile(r"^SHINHAN LIFE(\s+\d{1,3})?$"),
    # 상품명 머리글: "ThePride신한우리아이치아보험PlusⅢ(무배당, 갱신형) 6"
    re.compile(r"^ThePride신한우리아이치아보험PlusⅢ\(무배당, 갱신형\)(\s*\d{1,3})?$"),
    # 쪽수만 있는 줄: "153", "- 27", "- 27 -"
    re.compile(r"^[-–]?\s*\d{1,3}\s*[-–]?$"),
]


_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)


def _strip_md(line: str) -> str:
    """마크다운 강조·제목 기호를 걷어낸 비교용 문자열."""
    s = line.strip()
    s = re.sub(r"^#+\s*", "", s)
    s = s.replace("**", "").replace("__", "")
    s = s.strip("*_ ").strip()
    return s


def _is_footer(line: str) -> bool:
    s = _strip_md(line)
    if not s:
        return False
    return any(p.match(s) for p in _FOOTER_PATTERNS)


def clean_text(text: str) -> str:
    """머리글·바닥글 줄과 HTML 주석(<!-- image --> 등)을 지우고 연속 빈 줄을 하나로 줄인다.
    본문 줄은 건드리지 않는다."""
    text = _HTML_COMMENT.sub("", text)
    kept = [line.rstrip() for line in text.splitlines() if not _is_footer(line)]
    out = "\n".join(kept)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


# ---------- 캐시 ----------

def _cache_path(pdf_path: Path, parser: str) -> Path:
    st = pdf_path.stat()
    return CACHE_DIR / f"{parser}_{st.st_size}_{st.st_mtime_ns}.json"


def _load_cache(pdf_path: Path, parser: str) -> dict[int, str]:
    path = _cache_path(pdf_path, parser)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {int(k): v for k, v in data.items()}
    except (OSError, ValueError):
        return {}


def _save_cache(pdf_path: Path, parser: str, pages: dict[int, str]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(pdf_path, parser)
    fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in sorted(pages.items())}, f, ensure_ascii=False)
    os.replace(tmp, path)


# ---------- 파서 어댑터 (원본 텍스트, 1-based 페이지 -> str) ----------

def _log(msg: str) -> None:
    print(f"[parse] {msg}", file=sys.stderr)


def _page_count(pdf_path: Path) -> int:
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        return doc.page_count


def _run_pymupdf4llm(pdf_path: Path, pages: list[int]) -> dict[int, str]:
    import pymupdf
    import pymupdf4llm

    out: dict[int, str] = {}
    with pymupdf.open(pdf_path) as doc:
        chunks = pymupdf4llm.to_markdown(
            doc, pages=[p - 1 for p in pages], page_chunks=True, show_progress=False
        )
    for p, ch in zip(pages, chunks):
        meta_page = ch.get("metadata", {}).get("page")
        out[meta_page if isinstance(meta_page, int) else p] = ch.get("text") or ""
    return out


def _make_docling_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.accelerator_options = AcceleratorOptions(device="cpu")
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def _run_docling(pdf_path: Path, pages: list[int]) -> dict[int, str]:
    conv = _make_docling_converter()
    out: dict[int, str] = {}
    if len(pages) == _page_count(pdf_path):
        # 전체 변환 후 페이지별로 내보낸다.
        doc = conv.convert(str(pdf_path)).document
        for p in pages:
            out[p] = doc.export_to_markdown(page_no=p)
        return out
    for p in pages:
        try:
            res = conv.convert(str(pdf_path), page_range=(p, p))
            out[p] = res.document.export_to_markdown()
        except Exception as e:  # 페이지 단위 실패는 빈 텍스트로 남긴다
            _log(f"docling failed on page {p}: {type(e).__name__}: {e}")
            out[p] = ""
    return out


def _run_markitdown(pdf_path: Path, pages: list[int]) -> dict[int, str]:
    import pymupdf
    from markitdown import MarkItDown

    md = MarkItDown()
    out: dict[int, str] = {}
    with pymupdf.open(pdf_path) as doc:
        for p in pages:
            single = pymupdf.open()
            single.insert_pdf(doc, from_page=p - 1, to_page=p - 1)
            fd, tmp = tempfile.mkstemp(suffix=".pdf")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(single.tobytes())
                out[p] = md.convert(tmp).text_content or ""
            except Exception as e:
                _log(f"markitdown failed on page {p}: {type(e).__name__}: {e}")
                out[p] = ""
            finally:
                single.close()
                os.unlink(tmp)
    return out


_RUNNERS = {
    "pymupdf4llm": _run_pymupdf4llm,
    "docling": _run_docling,
    "markitdown": _run_markitdown,
}


def _raw_pages(pdf_path: Path, parser: str, pages: list[int]) -> dict[int, str]:
    """요청 페이지의 원본 텍스트를 캐시 우선으로 돌려준다(없는 페이지만 파싱)."""
    cache = _load_cache(pdf_path, parser)
    missing = [p for p in pages if p not in cache]
    if missing:
        _log(f"{parser}: parsing {len(missing)} page(s)")
        got = _RUNNERS[parser](pdf_path, missing)
        for p in missing:
            if p not in got:
                _log(f"{parser}: page {p} missing from output, using empty text")
            cache[p] = got.get(p, "")
        _save_cache(pdf_path, parser, cache)
    return {p: cache[p] for p in pages}


# ---------- 공개 API ----------

def parse_pdf_raw(
    pdf_path: str, parser: str, pages: list[int] | None = None
) -> list[PageText]:
    """한 파서의 페이지 텍스트(clean_text 적용, fallback 없음, 캐시 사용).

    pages를 주면 그 페이지(1-based)만, 없으면 전 페이지를 순서대로 돌려준다.
    """
    if parser not in PARSERS:
        raise ValueError(f"unknown parser {parser!r}; expected one of {PARSERS}")
    path = Path(pdf_path).resolve()
    wanted = pages if pages is not None else list(range(1, _page_count(path) + 1))
    raw = _raw_pages(path, parser, wanted)
    return [PageText(page=p, text=clean_text(raw[p]), parser=parser) for p in wanted]


# 원본 PDF 바닥글: "221215220000000278\n특정임플란트...특약A10(무배당, 갱신형)\n153"
# (한 줄로 붙어 나오는 경우도 허용). 주계약 쪽의 바닥글은 "SHINHAN LIFE"다.
_FOOTER_NAME = re.compile(
    r"^[ \t]*\d{15,}[ \t]*(?:\n[ \t]*|[ \t]+)(?P<name>[^\n]*?\S)[ \t]*(?:\n[ \t]*|[ \t]+)\d{1,3}[ \t]*$",
    re.M,
)
MAIN_CONTRACT = "주계약"


def _footer_name(page_text: str) -> str | None:
    found = None
    for m in _FOOTER_NAME.finditer(page_text):
        name = m.group("name").strip()
        if name.startswith("SHINHAN LIFE") or re.fullmatch(r"[\d\s]+", name):
            continue
        found = name  # 바닥글은 쪽 맨 아래에 있으므로 마지막 일치를 쓴다
    return found


def page_contract_names(pdf_path: str) -> dict[int, str]:
    """쪽 번호(1-based) -> 그 쪽이 속한 계약 이름.

    원본 PDF 바닥글(등록번호 + 특약명 + 쪽수)에서 특약명을 읽는다. 바닥글에 특약명이
    없는 쪽(짝수 쪽, 빈 쪽)은 앞 쪽 이름을 이어받고, 첫 특약명 이전 쪽은 "주계약"이다.
    결과는 data/cache/에 캐시한다(키: PDF 크기 + mtime).
    """
    import pymupdf

    path = Path(pdf_path).resolve()
    cache = _cache_path(path, "contract_names")
    if cache.exists():
        try:
            return {int(k): v for k, v in json.loads(cache.read_text(encoding="utf-8")).items()}
        except (OSError, ValueError):
            pass
    out: dict[int, str] = {}
    current = MAIN_CONTRACT
    with pymupdf.open(path) as doc:
        for i in range(doc.page_count):
            name = _footer_name(doc[i].get_text())
            if name:
                current = name
            out[i + 1] = current
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in out.items()}, f, ensure_ascii=False)
    os.replace(tmp, cache)
    return out


def parse_pdf(pdf_path: str, parser: str) -> list[PageText]:
    if parser not in PARSERS:
        raise ValueError(f"unknown parser {parser!r}; expected one of {PARSERS}")
    path = Path(pdf_path).resolve()
    all_pages = list(range(1, _page_count(path) + 1))

    primary = {pt.page: pt.text for pt in parse_pdf_raw(str(path), parser)}
    short = [p for p in all_pages if len(primary[p]) < MIN_CHARS]

    others = [o for o in PARSERS if o != parser]
    alt: dict[str, dict[int, str]] = {}
    if short:
        for o in others:
            alt[o] = {pt.page: pt.text for pt in parse_pdf_raw(str(path), o, short)}

    result: list[PageText] = []
    for p in all_pages:
        text, used = primary[p], parser
        if p in alt.get(others[0], {}):
            best = max(others, key=lambda o: len(alt[o][p]))
            best_text = alt[best][p]
            if len(best_text) > len(text):
                text, used = best_text, best
            _log(
                f"page {p}: {parser} gave {len(primary[p])} chars < {MIN_CHARS}; "
                f"fallback {best} ({len(best_text)} chars)"
                + ("" if used == best else ", kept original (not longer)")
            )
        if not text:
            _log(f"page {p}: empty text from all parsers")
        result.append(PageText(page=p, text=text, parser=used))
    return result
