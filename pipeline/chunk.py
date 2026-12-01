"""약관 페이지 텍스트를 조(條)·항(項) 단위 청크로 나눈다.

한 청크 = 한 계약(주계약/특약/별첨)의 한 조(또는 그 일부). 청크 맨 앞에
"[계약명] 제N조(제목)\n" 헤더를 붙인다(헤더 포함 max_len 이하).

계약 판별 우선순위
  (a) 한 줄 전체가 "[...]"인 제목 줄
  (b) contract_by_page (원본 PDF 바닥글의 쪽별 특약명, parse.page_contract_names)
  (c) 특약 제목 줄/제목 쪽 (contract_by_page가 그 쪽을 덮지 않을 때만)
첫 신호 전은 "주계약". 계약명은 다음 쪽으로 이어지되, 새 신호 없이 조 번호가
제1조로 다시 시작하면 계약을 모르는 것으로 보고 None("[특약 미확인]")을 쓴다.
contract_by_page가 있는 쪽은 그 이름이 상속·재시작 규칙보다 우선한다.

분할
  조 헤더+본문 <= max_len 이면 한 청크. 길면 항(①②…) 단위, 그래도 길면 호(1. 2. …)
  단위로 통째로 채워 넣고, 한 덩어리가 예산보다 길면 약 1/3 겹치는 창으로 자른다.
  min_len 미만 조각은 같은 조의 이웃 조각과 합친다(합쳐도 max_len 이하일 때).
  조·계약을 넘어 합치지 않는다.
조가 아닌 본문(가이드북, 부표, 별첨 표)은 "[계약명] <가장 가까운 소제목>" 헤더로 줄 단위로 채운다.
목차(약관 목차, 본문 없는 조 제목 나열)는 청크로 만들지 않는다.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from pipeline.parse import PageText

MAIN_CONTRACT = "주계약"
UNKNOWN_LABEL = "특약 미확인"


@dataclass
class Chunk:
    chunk_id: str
    text: str
    page: int
    contract: str | None
    article: str
    clause: str


# ---------- 줄 정규화 ----------

_MD_HEADING = re.compile(r"^\s*#{1,6}\s+")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_COL_PLACEHOLDER = re.compile(r"^Col\d+$")
_SPACES = re.compile(r"[ \t 　]+")


def _table_row(line: str) -> str:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    out: list[str] = []
    for c in cells:
        c = c.replace("<br>", " ").strip()
        if not c or _COL_PLACEHOLDER.match(c):
            continue
        if out and out[-1] == c:  # 병합 셀이 중복 출력된 경우
            continue
        out.append(c)
    return " ".join(out)


@dataclass
class _Line:
    page: int
    text: str
    md_heading: bool = False
    table: bool = False


def _normalize_page(pt: PageText) -> list[_Line]:
    text = pt.text.replace("\x01", " ").replace("�", " ")
    out: list[_Line] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("```"):
            continue
        if _TABLE_SEP.match(s):
            continue
        heading = bool(_MD_HEADING.match(s))
        s = _MD_HEADING.sub("", s)
        table = s.startswith("|")
        if table:
            s = _table_row(s)
        s = s.replace("<br>", " ").replace("**", "").replace("__", "").replace("`", "")
        s = _SPACES.sub(" ", s).strip()
        if s[:2] in ("- ", "* ") and _HANG.match(s[2:]):
            s = s[2:]  # docling 목록 기호 "- ①"
        if s:
            out.append(_Line(pt.page, s, heading, table))
    return out


# ---------- 줄 분류 ----------

_ART_PAREN = re.compile(
    r"^제\s*(\d+)\s*조(?:\s*의\s*(\d+))?\s*\(((?:[^()]|\([^()]*\))+)\)\s*(.*)$"
)
_ART_PLAIN = re.compile(r"^제\s*(\d+)\s*조(?:\s*의\s*(\d+))?\s+(\S.*)$")
# 본문 속 인용("제3조(…)에서 정한", "제24조(…) 제1항에")을 조 제목으로 오인하지 않게 한다.
_REF_AFTER = re.compile(
    r"^(제\s*\d+\s*[항호조목관]|에|의|을|를|은|는|과|와|및|또는|부터|까지|로|으로|"
    r"[,.·\]\)」』>~]|참조|각\s*호|내지|P\s*\d+)"
)
_PLAIN_TITLE_BAD_END = re.compile(r"(다|다\.|[.,:;]|[은는을를에며])$")
_KWAN = re.compile(r"^제\s*\d+\s*관(\s|$)")
_BUPYO = re.compile(r"^[<\[]?\s*(부표|별표)\s*\d+")
# 제목이 빠진 부표의 첫 줄: "(제8조 제2항 및 제22조 제2항 관련)" (적립이율 계산표)
_BUPYO_RATE = re.compile(r"^\(제\s*\d+\s*조.*관련\)$")
_BRACKET_TITLE = re.compile(r"^\[([^\[\]]{2,80})\]$")
_CONTRACT_WORD = re.compile(r"특약|주계약|별첨")  # "[감액]" 같은 본문 소제목은 제외
_RIDER_TITLE = re.compile(r"^[^\s|].{0,60}?특약[A-Za-z0-9ⅠⅡⅢⅣⅤ]*(\s*\([^()]*\))?$")
_APPENDIX_TITLE = re.compile(r"^[<\[]\s*(별첨\s*\d+)\s*[>\]]\s*(\S.{1,50})$")
_PAREN_ONLY = re.compile(r"^\([^()]*\)$")
_HANG = re.compile(r"^[①-⑳㉑-㉟㊱-㊿]")
_HO = re.compile(r"^\d{1,2}\.\s")
_MOK = re.compile(r"^[가-하]\.\s")
_NUM_HEADING = re.compile(r"^(\d+(?:-\d+)?\.)\s*(\S.*)$")
_NUM_HEADING_BAD_END = re.compile(r"(다|다\.|것|[.,:;])$")


@dataclass
class _Art:
    num: int
    sub: int
    title: str
    rest: str

    @property
    def label(self) -> str:
        return f"제{self.num}조" + (f"의{self.sub}" if self.sub else "")


def _match_article(text: str) -> _Art | None:
    s = re.sub(r"^[-*•]\s+", "", text)  # docling 목록 기호
    m = _ART_PAREN.match(s)
    if m:
        title, rest = m.group(3).strip(), m.group(4).strip()
        if title and len(title) <= 50 and not _REF_AFTER.match(rest):
            return _Art(int(m.group(1)), int(m.group(2) or 0), title, rest)
        return None
    m = _ART_PLAIN.match(s)
    if m:
        title = m.group(3).strip()
        if (
            len(title) <= 45
            and not _REF_AFTER.match(title)
            and not _PLAIN_TITLE_BAD_END.search(title)
        ):
            return _Art(int(m.group(1)), int(m.group(2) or 0), title, "")
    return None


def _is_num_heading(lines: list[_Line], idx: int) -> bool:
    """비조 본문의 번호 소제목: "2. 귀의 장해"(짧고 문장이 아님) 또는
    다음 줄에 제목이 그대로 반복되는 "1. 의료법 제3조(의료기관)"."""
    m = _NUM_HEADING.match(lines[idx].text)
    if not m:
        return False
    title = m.group(2).strip()
    if idx + 1 < len(lines) and lines[idx + 1].text == title:
        return True
    # 번호 목록의 한 항목("1. 일요일" 다음 "2. 국경일 …")은 소제목이 아니다
    for k in (idx - 1, idx + 1):
        if 0 <= k < len(lines) and _NUM_HEADING.match(lines[k].text):
            return False
    return len(title) <= 28 and ":" not in title and not _NUM_HEADING_BAD_END.search(title)


def _is_appendix(contract: str | None) -> bool:
    return bool(contract) and contract.lstrip("[<").startswith("별첨")


def _is_toc_marker(text: str) -> bool:
    return re.sub(r"\s", "", text) in ("약관목차", "목차")


def _is_bupyo(text: str) -> bool:
    return bool(_BUPYO.match(text)) and "참조" not in text and len(text) <= 40


def _title_name(text: str) -> str | None:
    """특약/별첨 제목 줄이면 계약명을 돌려준다."""
    if "다." in text or ":" in text:
        return None
    if _match_article(text) or _KWAN.match(text):
        return None
    m = _APPENDIX_TITLE.match(text)
    if m:
        tag = re.sub(r"\s", "", m.group(1))
        return f"[{tag}] {m.group(2).strip()}"
    if _RIDER_TITLE.match(text):
        return text
    return None


def _title_page_name(lines: list[_Line]) -> str | None:
    """특약 제목만 있는 쪽(제목 줄 반복, 괄호 줄로 줄바꿈 가능)이면 그 제목."""
    if not lines or sum(len(l.text) for l in lines) > 160:
        return None
    names: list[str] = []
    for l in lines:
        text = re.sub(r"\s+\d{1,3}$", "", l.text)  # 남은 바닥글 쪽수("…특약Ⅱ 185")
        if _PAREN_ONLY.match(text) and names:
            if not names[-1].endswith(")"):
                names[-1] += text
            continue
        name = _title_name(text)
        if name is None:
            return None
        names.append(name)
    return names[0] if names else None


def display_name(contract: str | None) -> str:
    """헤더에 쓰는 계약명: 끝 괄호(무배당, 갱신형 등) 제거, 대괄호 제거."""
    if contract is None:
        return UNKNOWN_LABEL
    s = re.sub(r"\s*\([^()]*\)\s*$", "", contract.strip())
    s = s.replace("[", "").replace("]", "").strip()
    return s or contract


# ---------- 세그먼트(조 또는 비조 본문) 구성 ----------

@dataclass
class _Seg:
    contract: str | None
    article: _Art | None = None
    heading: str = ""
    lines: list[_Line] = field(default_factory=list)


def _mark_toc(lines: list[_Line]) -> set[int]:
    """목차 줄의 인덱스. (1) "약관 목차" 이후 조 제목·관 제목 나열 구간,
    (2) 본문 없이 다른 제목 줄로 바로 이어지는 조 제목 줄."""
    toc: set[int] = set()
    i, n = 0, len(lines)
    while i < n:
        if _is_toc_marker(lines[i].text):
            toc.add(i)
            j = i + 1
            prev_key = (0, 0)
            while j < n:
                t = lines[j].text
                art = _match_article(t)
                if art is not None:
                    key = (art.num, art.sub)
                    if key <= prev_key:  # 번호가 다시 시작 -> 목차 끝, 본문 시작
                        break
                    prev_key = key
                    toc.add(j)
                elif _KWAN.match(t) or _is_bupyo(t):
                    toc.add(j)
                elif len(t) <= 30 and not _PLAIN_TITLE_BAD_END.search(t) and j + 1 < n and (
                    _match_article(lines[j + 1].text) or _KWAN.match(lines[j + 1].text)
                ):
                    toc.add(j)  # 줄바꿈된 목차 항목
                else:
                    break
                j += 1
            i = j
            continue
        i += 1

    def headingish(k: int) -> bool:
        t = lines[k].text
        return bool(
            k in toc or _match_article(t) or _KWAN.match(t) or _is_bupyo(t) or _is_toc_marker(t)
        )

    for k in range(n):
        if k in toc:
            continue
        art = _match_article(lines[k].text)
        if art is None or art.rest:
            continue
        nxt = k + 1
        # 본문 없이 다른 제목이 바로 오거나, 쪽 안내("P46")가 뒤따르면 색인 줄이다
        if nxt >= n or headingish(nxt) or re.match(r"^P\s*\d+\b", lines[nxt].text):
            toc.add(k)
    return toc


def _build_segments(
    pages: list[PageText], contract_by_page: dict[int, str] | None
) -> list[_Seg]:
    by_page = contract_by_page or {}
    lines: list[_Line] = []
    page_lines: dict[int, list[_Line]] = {}
    for pt in pages:
        pl = _normalize_page(pt)
        page_lines[pt.page] = pl
        lines.extend(pl)
    toc = _mark_toc(lines)

    segs: list[_Seg] = []
    contract: str | None = MAIN_CONTRACT
    signal = True  # 마지막 조 이후 새 계약 신호가 있었는가
    last = (0, 0)  # 현재 계약 구간에서 마지막으로 받아들인 조 번호
    cur: _Seg | None = None
    cur_page: int | None = None
    footer_locked = False
    bracket_page: int | None = None

    last_seen: dict[str | None, tuple[int, int]] = {}  # 계약별 마지막 조 번호

    def set_contract(name: str | None, resume: bool = False) -> None:
        """새 계약 신호. resume=True(바닥글)이면 같은 계약으로 돌아올 때 조 번호를 이어간다."""
        nonlocal contract, signal, last, cur
        contract, signal, cur = name, True, None
        last = last_seen.get(name, (0, 0)) if resume else (0, 0)

    title_pages = {p: _title_page_name(pl) for p, pl in page_lines.items()}

    for idx, ln in enumerate(lines):
        t = ln.text
        if ln.page != cur_page:  # 쪽이 바뀜
            cur_page = ln.page
            bracket_page = None
            footer_locked = ln.page in by_page
            if footer_locked and by_page[ln.page] != contract:
                set_contract(by_page[ln.page], resume=True)  # (b) 바닥글 특약명
            tp = title_pages.get(ln.page)
            if tp and not footer_locked:
                set_contract(tp)  # (c) 특약 제목 쪽
        if title_pages.get(ln.page):
            continue  # 제목 쪽은 본문이 없다

        # (a) [..] 제목 줄
        m = _BRACKET_TITLE.match(t)
        if m and not _BUPYO.match(t) and _CONTRACT_WORD.search(m.group(1)):
            set_contract(m.group(1).strip())
            bracket_page = ln.page
            continue
        if idx in toc:
            continue
        if _KWAN.match(t) or _is_toc_marker(t):
            continue
        # (c) 특약 제목 줄 (마크다운 제목일 때만; 바닥글 이름이 없는 쪽)
        if ln.md_heading and not footer_locked and bracket_page != ln.page:
            name = _title_name(t)
            if name:
                set_contract(name)
                continue

        # 별첨(법령 인용 조문, 분류표)의 "제N조(…)"는 약관 조가 아니라 인용 법령의 조다
        art = None if _is_appendix(contract) else _match_article(t)
        if art is not None:
            key = (art.num, art.sub)
            restart = key == (1, 0)
            if restart or (key > last and art.num <= last[0] + 10):
                if restart and last != (0, 0) and not signal:
                    if not (footer_locked or bracket_page == ln.page):
                        contract = None
                    last = (0, 0)
                last = key
                last_seen[contract] = key
                signal = False
                cur = _Seg(contract, art)
                segs.append(cur)
                if art.rest:
                    cur.lines.append(_Line(ln.page, art.rest))
                continue

        if contract and t.startswith(contract) and t[len(contract):].strip(" 0123456789") == "":
            continue  # 남은 바닥글("특약명 115")이나 반복된 제목 줄

        # 부표 표: 조 본문 중 새 쪽이 표로 시작하면(앞 쪽은 표로 끝나지 않음) 부표로 본다.
        # pymupdf4llm은 부표 제목을 자주 놓친다.
        new_page_table = (
            ln.table and idx > 0 and lines[idx - 1].page != ln.page and not lines[idx - 1].table
        )
        if new_page_table:
            prev = lines[idx - 1].text
            # 앞 줄이 목록 소제목("가. 계단식 보험금감액법")이나 ":"로 끝나면 조 본문의 표다
            if prev.endswith(":") or (re.match(r"^([가-힣]|\d+)[.)]\s", prev) and len(prev) <= 30):
                new_page_table = False
        bupyo_heading = None
        in_article = cur is not None and cur.article is not None and bool(cur.lines)
        in_bupyo = cur is not None and cur.article is None and cur.heading.startswith("부표")
        if in_article or in_bupyo:
            # 제목이 빠진 부표의 시작(부표에서 다음 부표로 넘어갈 때도 소제목을 바꾼다)
            if ln.table and t.startswith("구분") and "지급사유" in t and "지급금액" in t:
                bupyo_heading = "부표 보험금 지급기준표"
            elif _BUPYO_RATE.match(t):
                bupyo_heading = "부표 보험금 등을 지급할 때의 적립이율 계산"
            elif new_page_table and in_article:
                bupyo_heading = "부표"
        if bupyo_heading == (cur.heading if cur is not None else None):
            bupyo_heading = None  # 같은 부표가 이어지는 쪽
        if bupyo_heading:
            cur = _Seg(contract, None, heading=bupyo_heading)
            segs.append(cur)

        if _is_bupyo(t) or (
            (cur is None or cur.article is None) and (ln.md_heading or _is_num_heading(lines, idx))
        ):
            heading = t.replace("｜", " ").strip()
            if cur is not None and cur.article is None and sum(len(x.text) for x in cur.lines) < 30:
                # 본문 없는 앞 소제목("- 총칙")은 새 소제목에 붙인다
                prefix = " ".join([cur.heading] + [x.text for x in cur.lines]).strip()
                if prefix and cur.contract == contract:
                    segs.pop()
                    heading = f"{prefix} {heading}"
            heading = _SPACES.sub(" ", heading)
            cur = _Seg(contract, None, heading=heading)
            segs.append(cur)
            continue

        if cur is None or cur.contract != contract:
            cur = _Seg(contract, None)
            segs.append(cur)
        cur.lines.append(ln)
    return segs


# ---------- 조각 나누기 ----------

@dataclass
class _Unit:
    text: str
    marks: list[tuple[int, int]]  # (문자 위치, 쪽)
    clause: str = ""
    table_header: "_Unit | None" = None  # 표 행이면 그 표의 머리 행(머리 행 자신은 자기 자신)

    def page_at(self, pos: int) -> int:
        page = self.marks[0][1]
        for off, p in self.marks:
            if off <= pos:
                page = p
            else:
                break
        return page


def _make_unit(lines: list[_Line], clause: str = "") -> _Unit:
    marks, parts, off = [], [], 0
    for ln in lines:
        marks.append((off, ln.page))
        parts.append(ln.text)
        off += len(ln.text) + 1
    return _Unit("\n".join(parts), marks, clause)


def _group(lines: list[_Line], starts) -> list[list[_Line]]:
    groups: list[list[_Line]] = []
    for ln in lines:
        if not groups or starts(ln.text):
            groups.append([])
        groups[-1].append(ln)
    return groups


def _window(unit: _Unit, budget: int) -> list[tuple[str, int, str]]:
    text = unit.text
    if len(text) <= budget:
        return [(text, unit.page_at(0), unit.clause)]
    step = max(1, budget - budget // 3)
    starts = list(range(0, len(text) - budget, step)) + [len(text) - budget]
    return [(text[s : s + budget], unit.page_at(s), unit.clause) for s in starts]


def _join_units(units: list[_Unit]) -> _Unit:
    marks, off = [], 0
    for u in units:
        marks.extend((off + o, pg) for o, pg in u.marks)
        off += len(u.text) + 1
    clause = "".join(dict.fromkeys(u.clause for u in units if u.clause))
    return _Unit("\n".join(u.text for u in units), marks, clause)


def _pack(units: list[_Unit], budget: int, min_body: int) -> list[tuple[str, int, str]]:
    """단위를 통째로 budget까지 채운다. (본문, 시작 쪽, 항 표기)

    - 예산보다 긴 단위는 창으로 자른다. 바로 앞에 쌓인 짧은 단위(min_body 미만)는
      그 창에 함께 넣어 외톨이 조각을 만들지 않는다.
    - 마지막 조각이 짧으면 앞 조각의 끝 단위를 넘겨받아 균형을 맞춘다.
    """
    groups: list[list[_Unit] | _Unit] = []  # list = 통째 단위 묶음, _Unit = 창으로 자른 단위
    buf: list[_Unit] = []

    def size(us: list[_Unit]) -> int:
        return sum(len(x.text) for x in us) + max(0, len(us) - 1)

    for u in units:
        if len(u.text) > budget:
            if buf and size(buf) < min_body:
                u = _join_units(buf + [u])
            elif buf:
                groups.append(buf)
            buf = []
            groups.append(u)
            continue
        if buf and size(buf) + 1 + len(u.text) > budget:
            groups.append(buf)
            buf = []
        buf.append(u)
    if buf:
        groups.append(buf)

    # 짧은 묶음은 바로 앞 묶음의 끝 단위를 넘겨받는다
    for i in range(1, len(groups)):
        cur, prev = groups[i], groups[i - 1]
        if not isinstance(cur, list) or not isinstance(prev, list):
            continue
        while (
            size(cur) < min_body
            and len(prev) > 1
            and size([prev[-1]] + cur) <= budget
            and size(prev[:-1]) >= min_body
        ):
            cur.insert(0, prev.pop())

    pieces: list[tuple[str, int, str]] = []
    for g in groups:
        if isinstance(g, list):
            j = _join_units(g)
            pieces.append((j.text, j.page_at(0), j.clause))
        else:
            pieces.extend(_window(g, budget))
    return pieces


def _split_lines_for_budget(lines: list[_Line], budget: int, clause: str) -> list[_Unit]:
    """예산을 넘는 항은 호(1. 2.) 단위로, 그래도 넘는 호는 목(가. 나.) 단위로 나눈다.
    더 나눌 수 없는 덩어리는 _pack에서 창으로 자른다."""
    unit = _make_unit(lines, clause)
    if len(unit.text) <= budget:
        return [unit]
    for marker in (_HO, _MOK):
        groups = _group(lines, lambda t: bool(marker.match(t)))
        if len(groups) > 1:
            out: list[_Unit] = []
            for g in groups:
                out.extend(_split_lines_for_budget(g, budget, clause))
            return out
    return [unit]


# 비조 본문의 논리 단위: 인쇄 줄바꿈을 이어 붙여 문장·항목 단위로 만든다.
_SENT_END = re.compile(r"[.?!]\s*[)>\]」』”’]*$")
_UNIT_MARK = re.compile(
    r"^(\d+(?:-\d+)?[.)]|\(\d+\)|[가-하][.)]|[-•※*➡⇒▶■□○●◆◇·]|주\)|<|\[|STEP\s)"
)


def _text_units(lines: list[_Line]) -> list[_Unit]:
    """문장 끝("…다." 등)에서 끊고, 번호·항·목·기호 줄이나 표 행은 새 단위로 시작한다.
    표 행은 한 행이 한 단위이고, 표의 첫 행을 머리 행으로 기억한다."""
    units: list[_Unit] = []
    buf: list[_Line] = []
    header: _Unit | None = None

    def flush() -> None:
        if buf:
            units.append(_make_unit(buf))
            buf.clear()

    prev: _Line | None = None
    for ln in lines:
        if ln.table:
            flush()
            u = _make_unit([ln])
            if prev is None or not prev.table:
                header = u
            u.table_header = header
            units.append(u)
        else:
            if buf and (_HANG.match(ln.text) or _UNIT_MARK.match(ln.text)):
                flush()
            buf.append(ln)
            if _SENT_END.search(ln.text):
                flush()
        prev = ln
    flush()
    return units


def _pack_text(units: list[_Unit], budget: int, min_body: int) -> list[tuple[str, int, str]]:
    """비조 본문 묶기: 논리 단위를 통째로 채우고, 이어지는 조각은 앞 조각의 마지막 단위를
    다시 실어(겹침) 시작한다. 표가 이어지면 머리 행을 맨 위에 반복한다."""

    def size(us: list[_Unit]) -> int:
        return sum(len(x.text) for x in us) + max(0, len(us) - 1)

    pieces: list[tuple[str, int, str]] = []
    groups: list[tuple[list[_Unit], int]] = []  # (단위들, 새 단위가 시작하는 위치)
    buf: list[_Unit] = []
    fresh_from = 0

    def close() -> None:
        nonlocal buf, fresh_from
        if buf:
            groups.append((buf, fresh_from))
        buf, fresh_from = [], 0

    def opening(prev: list[_Unit], u: _Unit) -> list[_Unit]:
        hdr = u.table_header if u.table_header is not None and u.table_header is not u else None
        carry = prev[-1] if prev and prev[-1] is not u else None
        if carry is hdr:
            carry = None
        for cand in ([hdr, carry], [hdr], [carry], []):
            lead = [x for x in cand if x is not None]
            if size(lead + [u]) <= budget:
                return lead
        return []

    for u in units:
        if len(u.text) > budget:  # 더 쪼갤 수 없는 긴 단위: 1/3 겹치는 창
            fresh = buf[fresh_from:]
            if fresh and size(fresh) < min_body:  # 짧은 앞 단위는 창에 함께 넣는다
                u = _join_units(fresh + [u])
                buf = []
            close()
            groups.append(([u], -1))
            continue
        if buf and size(buf + [u]) > budget:
            prev = buf
            close()
            buf = opening(prev, u)
            fresh_from = len(buf)
        buf.append(u)
    close()

    # 짧은 마지막 묶음은 새 단위만 앞 묶음에 붙인다(겹친 단위 중복 방지)
    if len(groups) > 1:
        last, start = groups[-1]
        prev, pstart = groups[-2]
        if start >= 0 and pstart >= 0 and size(last) < min_body:
            extra = last[start:]
            if extra and size(prev + extra) <= budget:
                groups[-2] = (prev + extra, pstart)
                groups.pop()

    for g, start in groups:
        if start < 0:
            pieces.extend(_window(g[0], budget))
        else:
            j = _join_units(g)
            pieces.append((j.text, j.page_at(0), j.clause))
    return pieces


def _merge_small(pieces: list[tuple[str, int, str]], header_len: int, max_len: int, min_len: int):
    out = list(pieces)
    i = 0
    while i < len(out):
        text, page, clause = out[i]
        if header_len + len(text) >= min_len or len(out) == 1:
            i += 1
            continue
        prev_ok = i > 0 and header_len + len(out[i - 1][0]) + 1 + len(text) <= max_len
        next_ok = i + 1 < len(out) and header_len + len(text) + 1 + len(out[i + 1][0]) <= max_len
        if prev_ok:
            p = out[i - 1]
            out[i - 1] = (p[0] + "\n" + text, p[1], "".join(dict.fromkeys(p[2] + clause)))
            del out[i]
        elif next_ok:
            nx = out[i + 1]
            out[i + 1] = (text + "\n" + nx[0], page, "".join(dict.fromkeys(clause + nx[2])))
            del out[i]
        else:
            i += 1
    return out


def _seg_pieces(seg: _Seg, header: str, max_len: int, min_len: int):
    budget = max_len - len(header)
    if seg.article is not None:
        if not seg.lines:
            return []
        whole = _make_unit(seg.lines)
        if len(whole.text) <= budget:
            return [(whole.text, whole.page_at(0), "")]
        units: list[_Unit] = []
        for g in _group(seg.lines, lambda t: bool(_HANG.match(t))):
            clause = g[0].text[0] if _HANG.match(g[0].text) else ""
            units.extend(_split_lines_for_budget(g, budget, clause))
    else:
        return _pack_text(_text_units(seg.lines), budget, min_len - len(header))
    pieces = _pack(units, budget, min_len - len(header))
    return _merge_small(pieces, len(header), max_len, min_len)


def chunk_pages(
    pages: list[PageText],
    max_len: int = 500,
    min_len: int = 150,
    contract_by_page: dict[int, str] | None = None,
) -> list[Chunk]:
    segs = _build_segments(pages, contract_by_page)
    # 짧은 쪽은 다른 파서 텍스트로 대체될 수 있으므로(parse_pdf fallback) 가장 많이 쓰인 파서 이름을 쓴다
    parser = Counter(p.parser for p in pages).most_common(1)[0][0] if pages else ""
    chunks: list[Chunk] = []
    for seg in segs:
        name = display_name(seg.contract)
        if seg.article is not None:
            head = f"[{name}] {seg.article.label}({seg.article.title})"
        else:
            if not seg.lines:
                continue
            head = f"[{name}] {seg.heading}".rstrip()
        header = head[: max_len // 3] + "\n"  # 비정상적으로 긴 헤더 방지
        for text, page, clause in _seg_pieces(seg, header, max_len, min_len):
            chunks.append(
                Chunk(
                    chunk_id=f"{parser}-{len(chunks):05d}",
                    text=header + text,
                    page=page,
                    contract=seg.contract,
                    article=seg.article.label if seg.article else "",
                    clause=clause,
                )
            )
    return chunks
