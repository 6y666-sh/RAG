"""v14: 모든 passage를 그대로 둔 채, 원문에서 바로 뒤따르는 글로 500자까지 채운다(단조: 지우거나 바꾸지 않음).

- 원문 흐름(stream) 두 개:
  docling: parse_pdf("docling") 쪽마다 chunk._normalize_page 줄(청크 본문과 같은 정리: 마크다운·표 기호 제거,
           공백 정리) + html.unescape, 쪽 순서로 "\n"으로 잇는다.
  pymupdf: 쪽마다 page.get_text() 줄을 patch_v9._body(글리프 정리, 바닥글·쪽 번호 제거) + html.unescape.
- passage 끝 찾기: passage(청크면 머리글 줄을 뺀 본문)의 정규화(patch_v9.norm: NFKC, 공백·문장부호·기호·제어
  문자 제거) 끝 TAIL자를 흐름에서 찾는다. 여럿이면 청크 쪽에 가장 가까운 것(청크가 아니면 더 긴 꼬리로 다시,
  그래도 여럿이면 첫 번째). 청크 전문이면 docling 흐름, 아니면 docling → pymupdf 순서로 찾는다. 못 찾으면 그대로.
  passage 끝의 정규화에서 빠지는 글자(마침표·괄호 등)는 흐름에서 같은 글자를 건너뛰어 중복을 막는다.
- 채우기: new = old + 흐름[end:] 를 500자로. 500에서 잘라야 하면 마지막 30자 안의 줄 끝·문장 끝에서 자르고,
  없으면 500에서 자른다. 특약을 말하는 질문은 passage 끝 쪽과 같은 계약의 연속 쪽 밖으로 나가지 않는다.
- 불변식: new[:len(old)] == old, len(new) <= 500 → 모든 gold에 대해 coverage(gold, new) >= coverage(gold, old).
"""
from __future__ import annotations

import html
import unicodedata
from bisect import bisect_right

from pipeline.chunk import display_name
from pipeline.retrieve_v3 import body

LIMIT = 500
TAIL = 60
LONG_TAIL = 400
CUT_WINDOW = 30
_SENT_END = ".?!。"


def _keep(ch: str) -> bool:
    return not ch.isspace() and unicodedata.category(ch)[0] not in "PSZC"


def norm_map(text: str) -> tuple[str, list[int]]:
    out, idx = [], []
    for i, ch in enumerate(text):
        for o in unicodedata.normalize("NFKC", ch):
            if _keep(o):
                out.append(o)
                idx.append(i)
    return "".join(out), idx


class Stream:
    def __init__(self, name: str, pages: list[tuple[int, str]], page_contract: dict[int, str] | None = None):
        self.name = name
        parts, starts, pos = [], [], 0
        for p, t in pages:
            starts.append(pos)
            parts.append(t)
            pos += len(t) + 1
        self.text = "\n".join(parts)
        self.pages = [p for p, _ in pages]
        self.starts = starts
        self.page_contract = page_contract or {}
        self.norm, self.idx = norm_map(self.text)

    def page_at(self, off: int) -> int:
        return self.pages[max(0, bisect_right(self.starts, off) - 1)]

    def page_start(self, page: int) -> int | None:
        return self.starts[self.pages.index(page)] if page in self.pages else None

    def run_end(self, page: int) -> int:
        """page와 같은 계약 이름인 연속 쪽들의 끝 offset."""
        name = self.page_contract.get(page)
        i = self.pages.index(page)
        while i + 1 < len(self.pages) and self.page_contract.get(self.pages[i + 1]) == name:
            i += 1
        return self.starts[i + 1] - 1 if i + 1 < len(self.pages) else len(self.text)


def _occurrences(hay: str, needle: str) -> list[int]:
    out, k = [], hay.find(needle)
    while k >= 0:
        out.append(k)
        k = hay.find(needle, k + 1)
    return out


def locate_end(stream: Stream, passage_core: str, anchor_page: int | None = None) -> int | None:
    """passage_core(머리글 없는 본문)의 끝에 해당하는 흐름 offset(그 뒤가 이어 붙일 글). 못 찾으면 None."""
    pn, pidx = norm_map(passage_core)
    if not pn:
        return None
    needle = pn[-TAIL:]
    hits = _occurrences(stream.norm, needle)
    if len(hits) > 1:
        longer = _occurrences(stream.norm, pn[-LONG_TAIL:])
        if longer:
            hits, needle = longer, pn[-LONG_TAIL:]
    if not hits:
        return None
    if len(hits) > 1 and anchor_page is not None and stream.page_start(anchor_page) is not None:
        a = stream.page_start(anchor_page)
        hits.sort(key=lambda k: abs(stream.idx[k] - a))
    k = hits[0]
    end = stream.idx[k + len(needle) - 1] + 1
    # passage 끝의 정규화에서 빠진 글자(마침표·괄호 등)를 흐름에서도 건너뛴다
    trail = passage_core[pidx[-1] + 1:]
    for ch in trail:
        if ch.isspace():
            continue
        j = end
        while j < len(stream.text) and stream.text[j] in " \t":
            j += 1
        if j < len(stream.text) and stream.text[j] == ch:
            end = j + 1
        else:
            break
    return end


def cut(follow: str, room: int, window: int = CUT_WINDOW) -> str:
    """follow를 room자 이하로. 넘치면 마지막 window자 안의 줄 끝·문장 끝에서, 없으면 room에서 자른다."""
    if room <= 0:
        return ""
    if len(follow) <= room:
        return follow.rstrip()
    best = None
    for i in range(room, max(0, room - window) - 1, -1):
        if not follow[:i].strip():
            break  # 경계에서 자르면 아무것도 안 붙는 경우는 쓰지 않는다
        if i < len(follow) and follow[i] == "\n":
            best = i
            break
        if i > 0 and follow[i - 1] in _SENT_END and (i >= len(follow) or follow[i].isspace()):
            best = i
            break
    return follow[:best if best is not None else room].rstrip()


def fill(passage: str, follow: str, limit: int = LIMIT) -> str:
    add = cut(follow, limit - len(passage))
    if not add.strip():
        return passage
    out = passage + add
    assert out[:len(passage)] == passage and len(out) <= limit
    return out


def extend(passage: str, streams: list[Stream], *, chunk_page: int | None = None, is_chunk: bool = False,
           rider: str | None = None, limit: int = LIMIT) -> tuple[str, dict]:
    """(새 passage, 정보{status, stream, added})."""
    if len(passage) >= limit:
        return passage, {"status": "full", "stream": None, "added": 0}
    core = body(passage) if is_chunk else passage
    for st in streams:
        end = locate_end(st, core, chunk_page)
        if end is None:
            continue
        hi = len(st.text)
        if rider is not None:
            pg = st.page_at(max(0, end - 1))
            name = st.page_contract.get(pg)
            if name is not None:
                hi = st.run_end(pg)
        follow = st.text[end:hi]
        new = fill(passage, follow, limit)
        return new, {"status": "extended" if new != passage else "no_following", "stream": st.name,
                     "added": len(new) - len(passage)}
    return passage, {"status": "not_located", "stream": None, "added": 0}


def docling_pages(page_contract: dict[int, str] | None = None) -> list[tuple[int, str]]:
    from pipeline.chunk import _normalize_page
    from pipeline.parse import parse_pdf
    from pipeline.run_grid import PDF
    out = []
    for pt in parse_pdf(str(PDF), "docling"):
        out.append((pt.page, "\n".join(html.unescape(ln.text) for ln in _normalize_page(pt))))
    return out


def pymupdf_pages(page_contract: dict[int, str]) -> list[tuple[int, str]]:
    import pymupdf

    from pipeline import patch_v9
    from pipeline.run_grid import PDF
    cn = {patch_v9.norm(v) for v in page_contract.values()}
    with pymupdf.open(PDF) as doc:
        return [(i + 1, html.unescape("\n".join(t for _, t in patch_v9._body(doc[i].get_text().split("\n"), cn))))
                for i in range(doc.page_count)]

