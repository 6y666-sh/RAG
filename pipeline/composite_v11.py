"""v11: 합성 답 창(composite answer window) + Sonnet 두 번째 답 포함 여부 판정.

기준: submission_v10_answerable.json (v10에서 "1위 문단이 답을 다 담지 못한다/잘렸다"가 실제 오류원이었다).

1. 합성 창: Opus에 질문 + 현재 5개 문단 + 넓은 후보(v10 WideSearch의 BM25·패치 상위)를 보이고, 완전한 답에 필요한
   문장을 글자 그대로 인용하게 한다(JSON {reason, parts, quotes[{id, quote}], complete}). 인용을 PyMuPDF 원문
   (쪽 하나 또는 이어지는 두 쪽)에서 찾아(NFKC 정규화·공백·문장부호 무시), 모든 인용이 <= 500자 한 창에 들어가면
   patch_v9.patch_window 규칙(줄·항·호·표 행 머리에서 시작, 머리글 줄, 뒤 줄 채움)으로 창을 만든다.
2. 판정: v10 두 번 판정(answerable_v10.pick, seed 0 = 후보 순서, seed 1 = 순열)에 창을 후보로 더한다.
   합성 대상 문항은 두 번 모두 창(또는 근접 중복 >= 0.9)을 고르고 그 창이 현재 1위에 이미 담겨 있지 않을 때만 받아들인다.
3. Sonnet 판정: v10 1단계와 같은 프롬프트를 claude-sonnet-5-5로 v10 contexts 250문항에 돌린다. Sonnet만 플래그한
   문항은 넓은 재검색 + 합성 창 + 두 번 Opus 판정을 거치고, 두 번 일치한 1위 아닌 문단(창 포함)을 받아들인다.
캐시: data/cache/llm_v11/ (retrieve_v2._cache_dirs에 들어가 누적 비용에 잡힌다).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from itertools import product
from pathlib import Path

from pipeline import answerable_v10 as av, patch_v9, retrieve_v2
from pipeline.retrieve_v2 import OPUS, ledger

V11_CACHE = retrieve_v2.V11_CACHE
LIMIT = 500
QUOTE_POOL = 25  # 인용 호출에 보이는 문단 수(현재 5개 + 넓은 후보 앞쪽)
MAX_OCC = 8
MIN_QUOTE = 6

# ---------- 여러 부분을 묻는 질문 ----------

_WH = r"무엇|어떻게|몇|언제|어디|얼마|어떤|누구|무슨|어느"


def is_multi_part(question: str) -> bool:
    """의문사가 둘 이상이거나, 의문사 뒤에 '…고,' / '…며' 연결로 다음 물음이 이어지는 질문."""
    wh = len(re.findall(_WH, question))
    if wh >= 2:
        return True
    return wh >= 1 and bool(re.search(rf"({_WH}).*(고|며)[, ]", question)) and \
        bool(re.search(rf"(고|며|이고),? .*({_WH})", question))


# ---------- 1. 인용 ----------

QUOTE_SYSTEM = """당신은 한국 보험 약관(치아보험 주계약·특약, 별표, 장해분류표 등)에서 질문의 답이 되는 문장을 찾아 그대로 옮기는 평가자입니다.
질문과 문단들(id와 전문)을 보고, 질문에 대한 완전한 답(질문이 묻는 모든 부분, 그 숫자·기간·비율·조건)에 필요한 문장만
글자 그대로 인용하세요.
- parts: 질문이 묻는 부분들을 짧게 나눠 쓰세요(한 부분만 물으면 하나).
- quotes: 각 부분의 답이 되는 문장·표 행을 문단에서 그대로 복사합니다(고쳐 쓰거나 줄이거나 합치지 마세요). 문장이
  길면 답이 되는 구절을 포함하는 연속된 일부만 옮겨도 됩니다. 꼭 필요한 것만, 보통 1~4개.
- 질문이 특정 특약을 말하면 그 특약의 문단에서만 인용하세요.
- complete: 인용들을 합치면 질문 전체에 답이 되면 true, 어느 문단에도 없는 부분이 있으면 false.
- 먼저 reason을 짧게 쓰세요."""

QUOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "parts": {"type": "array", "items": {"type": "string"}},
        "quotes": {"type": "array", "items": {"type": "object",
                                              "properties": {"id": {"type": "string"}, "quote": {"type": "string"}},
                                              "required": ["id", "quote"]}},
        "complete": {"type": "boolean"},
    },
    "required": ["reason", "parts", "quotes", "complete"],
}


def quote_pool(cands: list[av.Cand], n: int = QUOTE_POOL) -> list[av.Cand]:
    """현재 5개 + 넓은 후보(창 제외) 앞쪽."""
    cur = [c for c in cands if c.source == "current"]
    rest = [c for c in cands if c.source in ("bm25", "patch")]
    return (cur + rest)[:n]


def quote_key(question: str, shown: list[av.Cand]) -> list[str]:
    return ["llm_v11_quote", question, *[av._sha(c.text) for c in shown]]


def quote_prompt(question: str, shown: list[av.Cand]) -> str:
    parts = [f"질문: {question}", "", f"문단 {len(shown)}개:"]
    for c in shown:
        parts += ["", f"<passage id=\"{c.cid}\">\n{c.text}\n</passage>"]
    parts += ["", "reason, parts를 쓰고, 완전한 답에 필요한 문장을 quotes에 글자 그대로 옮긴 뒤 complete를 고르세요."]
    return "\n".join(parts)


def parse_quotes(out: dict) -> dict:
    qs = []
    for q in out.get("quotes") or []:
        if isinstance(q, dict) and isinstance(q.get("quote"), str) and len(patch_v9.norm(q["quote"])) >= MIN_QUOTE:
            qs.append({"id": str(q.get("id") or ""), "quote": q["quote"].strip()})
    return {"reason": str(out.get("reason") or ""), "parts": [str(p) for p in out.get("parts") or []],
            "quotes": qs, "complete": bool(out.get("complete")) and bool(qs)}


def quote_cached(question: str, shown: list[av.Cand], model: str = OPUS, cache_dir: Path = V11_CACHE) -> bool:
    return av._path(quote_key(question, shown), QUOTE_SYSTEM, quote_prompt(question, shown), model, cache_dir).exists()


def quote(question: str, shown: list[av.Cand], model: str = OPUS, *, cache_dir: Path = V11_CACHE) -> dict:
    out, meta = retrieve_v2._cached_call(cache_dir, quote_key(question, shown), QUOTE_SYSTEM,
                                         quote_prompt(question, shown), model, QUOTE_SCHEMA)
    ledger().append({"kind": "llm_v11_quote", "model": model, **meta})
    return {**parse_quotes(out), **meta}


def quote_est_usd(question: str, shown: list[av.Cand]) -> float:
    return len(QUOTE_SYSTEM + quote_prompt(question, shown)) * av.USD_IN_PER_CHAR + 900 * 20e-6


# ---------- 2. 원문에서 찾기 · 창 ----------

def norm_map(text: str) -> tuple[str, list[int]]:
    """(정규화 문자열, 정규화 글자마다 원문 위치). 정규화 = patch_v9.norm(글자 단위)."""
    out, idx = [], []
    for i, ch in enumerate(text):
        for n in patch_v9.norm(ch):
            out.append(n)
            idx.append(i)
    return "".join(out), idx


def _occurrences(hay: str, needle: str, limit: int = MAX_OCC) -> list[tuple[int, int]]:
    """정규화 문자열에서 needle 위치들 (시작, 끝). 통째로 없으면 앞 20자·뒤 20자로 찾는다."""
    occ, i = [], hay.find(needle)
    while i >= 0 and len(occ) < limit:
        occ.append((i, i + len(needle)))
        i = hay.find(needle, i + 1)
    if occ or len(needle) < 40:
        return occ
    head, tail = needle[:20], needle[-20:]
    i = hay.find(head)
    while i >= 0 and len(occ) < limit:
        j = hay.find(tail, i + 20)
        if j >= 0 and j + 20 - i <= len(needle) + 60:
            occ.append((i, j + 20))
        i = hay.find(head, i + 1)
    return occ


def locate(lines: list[str], quotes: list[str]) -> tuple[int, int] | None:
    """모든 인용을 담는 가장 짧은 (첫 줄, 끝 줄) 번호. 하나라도 못 찾으면 None."""
    text = "\n".join(patch_v9.clean_glyphs(ln) for ln in lines)
    line_of = []
    for i, ln in enumerate(text.split("\n")):
        line_of += [i] * (len(ln) + 1)
    n, idx = norm_map(text)
    occs = []
    for q in quotes:
        o = _occurrences(n, patch_v9.norm(patch_v9.clean_glyphs(q)))
        if not o:
            return None
        occs.append(o)
    best = None
    for combo in product(*occs):
        s, e = min(a for a, _ in combo), max(b for _, b in combo)
        if best is None or e - s < best[1] - best[0]:
            best = (s, e)
    s, e = best
    return line_of[idx[s]], line_of[idx[e - 1]]


def build_window(lines: list[str], start: int, end: int, next_lines: list[str] | None,
                 contract_norms=frozenset(), limit: int = LIMIT) -> str | None:
    """patch_v9.patch_window 규칙으로 [start, end] 줄을 담는 <= limit자 창. 핵심 줄만으로 넘치면 None."""
    body = patch_v9._body(lines, contract_norms)
    core = [t for i, t in body if start <= i <= end]
    if not core or len("\n".join(core)) > limit:
        return None
    return patch_v9.patch_window(lines, {"start": start, "end": end}, next_lines, limit=limit,
                                 contract_norms=contract_norms)


def composite_window(pages: dict[int, list[str]], quotes: list[str], allowed_pages=None,
                     contract_norms=frozenset(), limit: int = LIMIT) -> dict | None:
    """모든 인용이 들어가는 가장 짧은 창 {page, pages, start, end, text}. 쪽 하나, 안 되면 이어지는 두 쪽."""
    heads = [patch_v9.norm(patch_v9.clean_glyphs(q)) for q in quotes]
    best = None
    for span in (1, 2):
        for p in sorted(pages):
            ps = [p + j for j in range(span)]
            if any(x not in pages for x in ps) or (allowed_pages is not None and not set(ps) <= allowed_pages):
                continue
            lines = [ln for x in ps for ln in pages[x]]
            quick = patch_v9.norm(patch_v9.clean_glyphs("\n".join(lines)))
            if not all(h[:12] in quick for h in heads):
                continue
            loc = locate(lines, quotes)
            if loc is None:
                continue
            win = build_window(lines, loc[0], loc[1], pages.get(ps[-1] + 1), contract_norms, limit)
            if win is None:
                continue
            nw = patch_v9.norm(win)
            if not all(patch_v9.norm(patch_v9.clean_glyphs(q)) in nw for q in quotes):
                continue
            size = len("\n".join(patch_v9.clean_glyphs(x) for x in lines[loc[0]:loc[1] + 1]))
            if best is None or size < best["core"]:
                best = {"page": p, "pages": ps, "start": loc[0], "end": loc[1], "text": win, "core": size}
        if best:
            return best
    return None


# ---------- 3. 결정 ----------

def decide_window(picks: list[str | None], text: dict[str, str], rank1: str, window_cid: str | None
                  ) -> tuple[str, str | None]:
    """합성 대상 문항: 두 번 모두 1위 아닌 같은 문단을 골랐고 그것이 창(또는 근접 중복)이어야 accepted."""
    if window_cid is None:
        return "no_window", None
    if av.is_rank1(text[window_cid], rank1):
        return "window_in_rank1", None
    def is_win(p):
        return p == window_cid or av.same_passage(text[p], text[window_cid])

    p0 = picks[0] if picks else None
    if p0 is not None and not av.is_rank1(text[p0], rank1) and not is_win(p0):
        return "picked_other", None
    dec, a = av.decide_picks(picks, text, rank1)
    if a is None:
        return dec, None
    return ("accepted", a) if is_win(a) else ("picked_other", None)


def add_window(cands: list[av.Cand], window: str, ref: str) -> tuple[list[av.Cand], str]:
    """창을 후보 끝에 더한다(이미 같은 내용의 후보가 있으면 그 후보 id). (후보, 창 id)."""
    for c in cands:
        if c.text == window or av.coverage(window, c.text) >= av.DUP:
            return cands, c.cid
    cid = f"c{len(cands) + 1:03d}"
    while any(c.cid == cid for c in cands):
        cid = "w" + cid
    return cands + [av.Cand(cid, window, "composite", ref)], cid
