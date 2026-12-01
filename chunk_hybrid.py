"""하이브리드 청킹: 줄 맨 앞 '제n조'로 자르고, 200자를 넘는 조만 재귀 분할한다.

- 같은 조에서 나온 청크는 group_id(예: g003)로 묶는다. page·section·clause는 조 단위 값을 그대로 물려받는다.
  (조가 두 쪽에 걸치면 청크별 page는 실제 시작 쪽으로 기록된다.)
- 출력: chunk_compare.html의 네 번째 열(그룹 박스), chunks_hybrid.jsonl, 터미널의 print_grouped().
"""

import json
from pathlib import Path

from chunk_compare import (
    BASE,
    CHUNK_SIZE,
    PAGES,
    SAMPLE_PAGE,
    find_clauses,
    clause_at,
    load_pages,
    load_sections,
    recursive_split,
    render_page_png,
    section_of,
    summarize,
    write_compare_html,
)
import bisect

HYBRID_JSONL = BASE / "chunks_hybrid.jsonl"
HYBRID_NAME = "구조+재귀 하이브리드"


def build_blocks(full: str, clauses: list[tuple[int, str]]):
    """(시작, 끝, 조항) 블록. 첫 조 앞 텍스트는 조항이 ''인 블록이 된다."""
    boundaries = [off for off, _ in clauses]
    if not boundaries or boundaries[0] > 0:
        boundaries.insert(0, 0)
    for i, b in enumerate(boundaries):
        e = boundaries[i + 1] if i + 1 < len(boundaries) else len(full)
        if full[b:e].strip():
            yield b, e, clause_at(clauses, b)


def hybrid_split(full: str, clauses, page_of, sections) -> list[dict]:
    records: list[dict] = []
    for g, (b, e, clause) in enumerate(build_blocks(full, clauses), 1):
        block = full[b:e]
        lead = len(block) - len(block.lstrip())
        body = block.strip()
        if len(body) <= CHUNK_SIZE:
            parts = [(0, body)]  # 짧은 조는 그대로 한 청크
        else:
            parts = recursive_split(body)  # 긴 조만 재귀 분할
        for k, (rel, txt) in enumerate(parts, 1):
            page = page_of(b + lead + rel)
            records.append({
                "chunk_id": f"c{len(records) + 1:04d}",
                "group_id": f"g{g:03d}",
                "part": f"{k}/{len(parts)}",
                "text": txt,
                "page": page,
                "section": section_of(page, sections),
                "clause": clause,
                "chars": len(txt),
            })
    return records


def sample_records(pages: dict[int, str], sections) -> list[dict]:
    """p038 한 쪽만 대상으로 하는 하이브리드 청킹 (페이지 함수는 상수)."""
    full = pages[SAMPLE_PAGE]
    return hybrid_split(full, find_clauses(full), lambda _pos: SAMPLE_PAGE, sections)


def full_text(pages: dict[int, str]):
    """36~45쪽을 이어 붙이고 쪽 시작 오프셋을 만든다 (chunk_compare.build_jsonl과 같은 방식)."""
    parts, page_starts, pos = [], [], 0
    for p in PAGES:
        page_starts.append((pos, p))
        parts.append(pages[p])
        pos += len(pages[p]) + 2
    starts = [s for s, _ in page_starts]

    def page_of(abs_pos: int) -> int:
        return page_starts[bisect.bisect_right(starts, abs_pos) - 1][1]

    return "\n\n".join(parts), page_of


def print_grouped(records: list[dict]) -> None:
    """group_id별로 묶어서 한 조가 한 번에 보이도록 출력."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r["group_id"], []).append(r)
    for gid, rs in groups.items():
        head = rs[0]
        pages = sorted({r["page"] for r in rs})
        page_label = f"{pages[0]}쪽" if len(pages) == 1 else f"{pages[0]}~{pages[-1]}쪽"
        print(f"\n[{gid}] {head['clause'] or '(조항 없음)'} | {head['section']} | {page_label} | {len(rs)}청크")
        for r in rs:
            print(f"  ({r['part']}) {r['text']}")


def main() -> None:
    pages = load_pages()
    sections = load_sections()

    # 1) p038 비교 열 (HTML)
    sample = sample_records(pages, sections)
    s = summarize(sample)
    print(f"[{HYBRID_NAME}] p038: 청크 {s['count']}개, 평균 {s['avg']}자, "
          f"최소 {s['min']}, 최대 {s['max']}, 조항 매핑 {s['with_clause']}/{s['count']}")

    # 기존 HTML 생성 로직을 재사용하되 네 번째 방식으로 추가
    from chunk_compare import build_sample_chunks  # 기존 3방식
    compare = build_sample_chunks(pages, sections)
    compare[HYBRID_NAME] = sample
    write_compare_html(compare, render_page_png(SAMPLE_PAGE))
    print(f"저장: {BASE / 'chunk_compare.html'} (방식 4개)")

    # 2) 36~45쪽 전체 jsonl (그룹 포함)
    full, page_of = full_text(pages)
    records = hybrid_split(full, find_clauses(full), page_of, sections)
    with HYBRID_JSONL.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    groups = len({r["group_id"] for r in records})
    print(f"저장: {HYBRID_JSONL} ({len(records)}청크, {groups}개 조 그룹)")

    # 3) 그룹 출력 예시: p038 (분할된 조가 한 번에 나옴)
    print("\n--- p038 그룹 출력 예시 ---")
    print_grouped(sample)


if __name__ == "__main__":
    main()
