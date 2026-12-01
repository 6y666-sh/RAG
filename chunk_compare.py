"""policy.pdf 36~45쪽 청킹 비교.

1. p038.md를 3가지 방식으로 청킹 (고정 200자/40자 겹침, RecursiveCharacterTextSplitter 200/40, 줄 맨 앞 '제n조' 분할)
2. LLM 없이 규칙으로 메타데이터 부여 (page, section=PDF 목차의 관, clause=정규식으로 찾은 조항, 글자 수)
3. chunk_compare.html 저장 (원문 페이지 + 방식별 3열, 요약표)
4. 36~45쪽을 조 단위로 자른 뒤 조 안에서 고정 길이 분할 -> chunks.jsonl
"""

import base64
import bisect
import html
import json
import re
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE = Path(__file__).resolve().parent
PDF_PATH = BASE / "policy.pdf"
MD_DIR = BASE / "md"
HTML_OUT = BASE / "chunk_compare.html"
JSONL_OUT = BASE / "chunks.jsonl"

SAMPLE_PAGE = 38
PAGES = list(range(36, 46))
CHUNK_SIZE = 200
OVERLAP = 40

# 줄 맨 앞의 '제n조' (마크다운 제목 기호 허용). 뒤에 숫자·한글이 바로 붙으면 본문 참조로 보고 제외.
CLAUSE_RE = re.compile(r"^(?:#+\s*)?(제\d+조(?:의\d+)?)(?![\d가-힣])(.*)$", re.M)


# ---------- 공통 유틸 ----------

def load_pages() -> dict[int, str]:
    return {p: (MD_DIR / f"p{p:03d}.md").read_text(encoding="utf-8").strip() for p in PAGES}


def load_sections() -> list[tuple[int, str]]:
    """PDF 목차(outline)에서 '제n관' 항목만 (시작 쪽, 제목) 리스트로 반환."""
    doc = pymupdf.open(PDF_PATH)
    return [(p, t.strip()) for _, t, p in doc.get_toc() if re.match(r"^제\d+관", t)]


def section_of(page: int, sections: list[tuple[int, str]]) -> str:
    name = ""
    for start, title in sections:
        if start <= page:
            name = title
    return name


def find_clauses(text: str) -> list[tuple[int, str]]:
    """(위치, '제n조 제목') 리스트. 위치는 text 기준 줄 시작 오프셋."""
    out = []
    for m in CLAUSE_RE.finditer(text):
        no, rest = m.group(1), m.group(2).strip()
        out.append((m.start(), f"{no} {rest}".strip()))
    return out


def clause_at(clauses: list[tuple[int, str]], pos: int) -> str:
    name = ""
    for off, label in clauses:
        if off <= pos:
            name = label
        else:
            break
    return name


def fixed_split(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[tuple[int, str]]:
    """고정 길이 분할. 마지막 조각이 직전 청크의 겹침 구간 안에만 있으면 버린다."""
    step = size - overlap
    out = []
    for start in range(0, len(text), step):
        if start > 0 and len(text) - start <= overlap:
            break
        out.append((start, text[start:start + size]))
    return out


def recursive_split(text: str) -> list[tuple[int, str]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=OVERLAP, add_start_index=True
    )
    return [(d.metadata["start_index"], d.page_content) for d in splitter.create_documents([text])]


def structure_split(text: str, clauses: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """줄 맨 앞 '제n조'에서 자른다. 첫 조 앞 텍스트가 있으면 별도 청크로 둔다."""
    starts = [off for off, _ in clauses]
    if not starts or starts[0] > 0:
        starts.insert(0, 0)
    out = []
    for i, b in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(text)
        chunk = text[b:e].strip()
        if chunk:
            out.append((b, chunk))
    return out


# ---------- 1~3: p038 비교 ----------

def build_sample_chunks(pages: dict[int, str], sections) -> dict[str, list[dict]]:
    text = pages[SAMPLE_PAGE]
    clauses = find_clauses(text)
    methods = {
        "고정 길이 200/40": fixed_split(text),
        "재귀 분할 200/40": recursive_split(text),
        "문서 구조(제n조)": structure_split(text, clauses),
    }
    result = {}
    for name, items in methods.items():
        chunks = []
        for start, chunk in items:
            chunks.append({
                "text": chunk,
                "page": SAMPLE_PAGE,
                "section": section_of(SAMPLE_PAGE, sections),
                "clause": clause_at(clauses, start),
                "chars": len(chunk),
            })
        result[name] = chunks
    return result


def summarize(chunks: list[dict]) -> dict:
    lengths = [c["chars"] for c in chunks]
    return {
        "count": len(chunks),
        "avg": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "min": min(lengths) if lengths else 0,
        "max": max(lengths) if lengths else 0,
        "with_clause": sum(1 for c in chunks if c["clause"]),
    }


def render_page_png(page_no: int) -> str:
    doc = pymupdf.open(PDF_PATH)
    pix = doc[page_no - 1].get_pixmap(dpi=110)
    return base64.b64encode(pix.tobytes("png")).decode("ascii")


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def write_compare_html(sample: dict[str, list[dict]], png_b64: str) -> None:
    summary_rows = []
    for name, chunks in sample.items():
        s = summarize(chunks)
        summary_rows.append(
            f"<tr><td>{esc(name)}</td><td>{s['count']}</td><td>{s['avg']}</td>"
            f"<td>{s['min']}</td><td>{s['max']}</td><td>{s['with_clause']}/{s['count']}</td></tr>"
        )

    def card(i: int, c: dict) -> str:
        clause = c["clause"] or "(조항 없음)"
        part = f' · {esc(c["part"])}' if c.get("part") else ""
        return (
            f'<div class="card"><div class="meta">#{i}{part} · {c["page"]}쪽 · {esc(c["section"])}<br>'
            f'조항: {esc(clause)} · {c["chars"]}자</div>'
            f'<pre>{esc(c["text"])}</pre></div>'
        )

    columns_html = []
    for name, chunks in sample.items():
        # group 키가 있는 청크는 같은 그룹끼리 한 박스로 묶는다
        groups: list[tuple[str, list[tuple[int, dict]]]] = []
        for i, c in enumerate(chunks, 1):
            key = c.get("group") or f"_solo{i}"
            if groups and groups[-1][0] == key:
                groups[-1][1].append((i, c))
            else:
                groups.append((key, [(i, c)]))
        cards = []
        for key, items in groups:
            body = "".join(card(i, c) for i, c in items)
            if key.startswith("_solo"):
                cards.append(body)
            else:
                first = items[0][1]
                cards.append(
                    f'<div class="group"><div class="ghead">{esc(key)} · {esc(first["clause"] or "(조항 없음)")}'
                    f' · {esc(first["section"])} · {len(items)}청크</div>{body}</div>'
                )
        columns_html.append(
            f'<section class="col"><h2>{esc(name)} ({len(chunks)}개)</h2>{"".join(cards)}</section>'
        )

    page_html = (
        f'<section class="col"><h2>원문 {SAMPLE_PAGE}쪽</h2>'
        f'<img src="data:image/png;base64,{png_b64}" alt="{SAMPLE_PAGE}쪽"></section>'
    )

    doc = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>청킹 방식 비교 - policy.pdf {SAMPLE_PAGE}쪽</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, "Malgun Gothic", sans-serif; background: #f4f5f7; color: #222; }}
  header {{ background: #1f2937; color: #fff; padding: 12px 16px; }}
  header h1 {{ font-size: 16px; margin: 0 0 4px; }}
  header p {{ margin: 0; font-size: 12px; color: #d1d5db; }}
  .summary {{ margin: 12px; background: #fff; border: 1px solid #d1d5db; border-radius: 6px; padding: 10px 14px; }}
  .summary h2 {{ font-size: 14px; margin: 0 0 8px; }}
  table {{ border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid #d1d5db; padding: 5px 12px; text-align: center; }}
  th {{ background: #e5e7eb; }}
  main {{ display: grid; grid-template-columns: repeat({len(sample) + 1}, minmax(0, 1fr)); gap: 10px; padding: 0 12px 12px; }}
  .group {{ border: 2px solid #6366f1; border-radius: 6px; padding: 4px; margin-bottom: 10px; }}
  .ghead {{ font-size: 11.5px; font-weight: 600; color: #3730a3; padding: 2px 4px 4px; }}
  .col {{ background: #fff; border: 1px solid #d1d5db; border-radius: 6px; padding: 8px; height: calc(100vh - 230px); overflow-y: auto; min-width: 0; }}
  .col h2 {{ font-size: 13px; margin: 0 0 8px; position: sticky; top: -8px; background: #fff; padding: 4px 0; border-bottom: 1px solid #e5e7eb; }}
  .col img {{ width: 100%; display: block; }}
  .card {{ border: 1px solid #e5e7eb; border-radius: 4px; margin-bottom: 8px; }}
  .meta {{ font-size: 11.5px; color: #4b5563; background: #f9fafb; padding: 5px 8px; border-bottom: 1px solid #e5e7eb; }}
  pre {{ margin: 0; padding: 8px; white-space: pre-wrap; word-break: break-word; font-size: 12.5px; line-height: 1.5;
         font-family: "Malgun Gothic", "SF Mono", Menlo, monospace; }}
</style></head>
<body>
<header>
  <h1>청킹 방식 비교 — policy.pdf {SAMPLE_PAGE}쪽 (p038.md)</h1>
  <p>메타데이터: page(쪽), section(PDF 목차의 관), clause(정규식 '제n조' 줄 시작), 글자 수. LLM 미사용.</p>
</header>
<div class="summary">
  <h2>방식별 요약</h2>
  <table>
    <tr><th>방식</th><th>청크 수</th><th>평균 길이(자)</th><th>최소</th><th>최대</th><th>조항 매핑</th></tr>
    {"".join(summary_rows)}
  </table>
</div>
<main>
  {page_html}
  {"".join(columns_html)}
</main>
</body></html>
"""
    HTML_OUT.write_text(doc, encoding="utf-8")


# ---------- 4: 36~45쪽 조 단위 + 고정 길이 -> chunks.jsonl ----------

def build_jsonl(pages: dict[int, str], sections) -> list[dict]:
    # 페이지를 이어 붙이고, 각 페이지 시작 오프셋을 기록 (청크가 속한 쪽 계산용)
    parts, page_starts, pos = [], [], 0
    for p in PAGES:
        page_starts.append((pos, p))
        parts.append(pages[p])
        pos += len(pages[p]) + 2  # "\n\n" 구분자
    full = "\n\n".join(parts)
    starts = [s for s, _ in page_starts]

    def page_of(abs_pos: int) -> int:
        return page_starts[bisect.bisect_right(starts, abs_pos) - 1][1]

    clauses = find_clauses(full)
    boundaries = [off for off, _ in clauses]
    if not boundaries or boundaries[0] > 0:
        boundaries.insert(0, 0)
    records = []
    for i, b in enumerate(boundaries):
        e = boundaries[i + 1] if i + 1 < len(boundaries) else len(full)
        block = full[b:e]
        if not block.strip():
            continue
        clause = clause_at(clauses, b)  # 첫 조 앞 텍스트는 ""
        for rel, chunk in fixed_split(block):
            abs_start = b + rel
            page = page_of(abs_start)
            records.append({
                "chunk_id": f"c{len(records) + 1:04d}",
                "text": chunk,
                "page": page,
                "section": section_of(page, sections),
                "clause": clause,
            })
    with JSONL_OUT.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return records


def main() -> None:
    pages = load_pages()
    sections = load_sections()

    sample = build_sample_chunks(pages, sections)
    for name, chunks in sample.items():
        s = summarize(chunks)
        print(f"[{name}] 청크 {s['count']}개, 평균 {s['avg']}자, 최소 {s['min']}, 최대 {s['max']}, 조항 매핑 {s['with_clause']}/{s['count']}")

    write_compare_html(sample, render_page_png(SAMPLE_PAGE))
    print(f"저장: {HTML_OUT}")

    records = build_jsonl(pages, sections)
    print(f"저장: {JSONL_OUT} ({len(records)}줄)")


if __name__ == "__main__":
    main()
