"""v6: 1위 passage와 같은 자리를 다른 파서(pymupdf4llm, markitdown)가 렌더링한 창을 2위에 넣는다(LLM 없음).

가설: 남은 오답은 검색 실패가 아니라 docling의 렌더링(주로 표)이 공식 gold 문장과 달라 bigram 커버리지가
0.7을 못 넘는 경우다. 같은 자리를 다른 파서로 읽은 글을 2위에 두면 그런 문항을 건질 수 있다.

1. 1위 passage의 쪽(docling 청크 쪽, v4 창은 창 시작 쪽)과 그 앞·뒤 쪽(특약을 말하는 질문은 그 특약 쪽만)을
   파서 P의 정리된 쪽 텍스트로 읽는다(연속 쪽은 이어 붙임).
2. 줄 머리와 step(20자) 간격 위치에서 시작하는 창(마크다운 #, |, **, --- 등을 걷어낸 뒤 500자)을 만들고
   coverage(1위 본문, 창)이 가장 큰 창을 고른다(같으면 창 쪽 정밀도 coverage(창, 1위 본문)이 큰 것; 최고점에서
   0.01 안이면 줄 머리에서 시작하는 창을 우선).
3. 파서 중 커버리지가 가장 큰 창이 alt(0.5 미만이면 alt 없음).
4. max(coverage(1위 본문, alt), coverage(alt, 1위 본문)) < 0.8일 때만 2위에 넣고 옛 2~4위가 뒤따른다
   (옛 5위는 빠짐, 같은 글은 넣지 않음, 정확히 5개, 1위는 그대로).
"""
from __future__ import annotations

import re
from collections import Counter

from pipeline.chunk import display_name
from pipeline.score import PASSAGE_CHARS, to_bigrams

STEP = 20
RAW_SPAN = 1600  # 마크업을 걷어낸 뒤에도 500자가 남도록 넉넉히 자른 원문 길이
LINE_TOL = 0.01
MIN_ALT_COV = 0.5
MATERIAL = 0.8
ALT_PARSERS = ("pymupdf4llm", "markitdown")

_SPACES = re.compile(r"[ \t\u00a0\u3000]+")
_JUNK = re.compile("[\x00\x01\ufffd]")  # 추출 잔재(markitdown NUL, pymupdf4llm U+FFFD): 실제로는 띄어쓰기 자리
_COL = re.compile(r"(?<!\S)Col\d+(?!\S)")  # pymupdf4llm 표의 빈 머리 칸 자리표시
_RULE = re.compile(r"^[\s:\-–—=_*|]+$")


def strip_md(text: str) -> str:
    """추출 잔재 문자(NUL, \\x01, U+FFFD)를 공백으로 바꾸고, 마크다운 기호(제목 #, 표의 |, **, __, <br>, 구분 줄 ---, 빈 표 칸 ColN, 줄 머리 목록 기호)를 걷고 연속 공백을 줄인다."""
    text = _JUNK.sub(" ", text)
    lines = []
    for line in text.split("\n"):
        s = re.sub(r"^\s*#{1,6}\s*", "", line)
        s = s.replace("<br>", " ").replace("**", "").replace("__", "").replace("`", "").replace("|", " ")
        s = re.sub(r"^\s*[-*+•]\s+", "", s)
        s = _COL.sub(" ", s)
        s = _SPACES.sub(" ", s).strip()
        if not s or _RULE.match(s):
            continue
        lines.append(s)
    return "\n".join(lines)


def window_starts(text: str, step: int = STEP) -> list[int]:
    """창 시작 후보: 줄 머리(빈 줄 제외) + step 간격 위치."""
    starts = set(range(0, len(text), step))
    starts.add(0)
    for m in re.finditer(r"\n", text):
        if m.end() < len(text):
            starts.add(m.end())
    return sorted(starts)


def _line_start(text: str, p: int) -> bool:
    return p == 0 or text[p - 1] == "\n"


def _scores(gold: Counter, gold_total: int, win: str) -> tuple[float, float]:
    """(coverage(gold, win), coverage(win, gold)) — gold bigram은 미리 계산."""
    w = to_bigrams(win)
    wt = sum(w.values())
    inter = sum(min(c, w[b]) for b, c in gold.items())
    return (inter / gold_total if gold_total else 0.0), (inter / wt if wt else 0.0)


def best_window(text: str, target: str, max_chars: int = PASSAGE_CHARS, step: int = STEP) -> tuple[str, float, int]:
    """text 안에서 coverage(target, 창)이 가장 큰 ≤max_chars 창. (창, 커버리지, 원문 시작 위치)."""
    gold = to_bigrams(target)
    total = sum(gold.values())
    if not text.strip() or not total:
        return "", 0.0, 0
    cands = []
    seen = set()
    for s in window_starts(text, step):
        if text[s].isspace() and not _line_start(text, s):
            continue
        w = strip_md(text[s:s + RAW_SPAN])[:max_chars].strip()
        if not w or w in seen:
            continue
        seen.add(w)
        cov, prec = _scores(gold, total, w)
        cands.append((cov, prec, s, w))
    if not cands:
        return "", 0.0, 0
    best = max(cands, key=lambda c: (c[0], c[1], -c[2]))
    lines = [c for c in cands if _line_start(text, c[2]) and c[0] >= best[0] - LINE_TOL]
    if lines:
        best = max(lines, key=lambda c: (c[0], c[1], -c[2]))
    return best[3], best[0], best[2]


def page_runs(pages: list[tuple[int, str]]) -> list[tuple[list[int], str, list[int]]]:
    """연속 쪽끼리 "\n"로 이어 붙인다. [(쪽 목록, 이은 글, 쪽별 시작 위치)]."""
    runs: list[tuple[list[int], list[str]]] = []
    for p, t in sorted(pages):
        if runs and runs[-1][0][-1] == p - 1:
            runs[-1][0].append(p)
            runs[-1][1].append(t)
        else:
            runs.append(([p], [t]))
    out = []
    for ps, ts in runs:
        starts, pos = [], 0
        for t in ts:
            starts.append(pos)
            pos += len(t) + 1
        out.append((ps, "\n".join(ts), starts))
    return out


def best_alt(target: str, page_texts: dict[str, list[tuple[int, str]]], min_cov: float = MIN_ALT_COV,
             max_chars: int = PASSAGE_CHARS, step: int = STEP) -> dict | None:
    """파서별 쪽 글에서 target을 가장 많이 덮는 창. {"parser","page","window","cov","prec"} 또는 None."""
    best = None
    gold = to_bigrams(target)
    total = sum(gold.values())
    for parser, pages in page_texts.items():
        for ps, text, starts in page_runs(pages):
            w, cov, s = best_window(text, target, max_chars, step)
            if not w:
                continue
            page = ps[max(i for i, st in enumerate(starts) if st <= s)]
            prec = _scores(gold, total, w)[1]
            cand = {"parser": parser, "page": page, "window": w, "cov": round(cov, 4), "prec": round(prec, 4)}
            if best is None or (cand["cov"], cand["prec"]) > (best["cov"], best["prec"]):
                best = cand
    if best is None or best["cov"] < min_cov:
        return None
    return best


def locate_page(target: str, page_text: dict[int, str], start: int, span: int = 8) -> int:
    """docling 청크의 page는 청크(긴 표를 나눈 조각 포함)가 시작한 쪽이라 실제 글이 몇 쪽 뒤에 있을 수 있다.
    start..start+span 쪽 중 coverage(target, 쪽 글)이 가장 큰 쪽(같으면 앞 쪽)."""
    best, best_cov = start, -1.0
    gold = to_bigrams(target)
    total = sum(gold.values())
    for p in range(start, start + span + 1):
        if p not in page_text:
            continue
        cov = _scores(gold, total, page_text[p])[0]
        if cov > best_cov + 1e-9:
            best, best_cov = p, cov
    return best


def allowed_pages(page: int, contract_by_page: dict[int, str], rider: str | None, n_pages: int) -> list[int]:
    """page와 앞·뒤 쪽(1..n_pages). rider가 있으면 쪽 계약명이 rider인 쪽만."""
    out = []
    for p in (page - 1, page, page + 1):
        if not 1 <= p <= n_pages:
            continue
        if rider:
            name = contract_by_page.get(p)
            if name is None or (name != rider and display_name(name) != rider):
                continue
        out.append(p)
    return out


def insert_alt(contexts: list[str], alt: str | None, body_cov: tuple[float, float] | None,
               threshold: float = MATERIAL, k: int = 5) -> tuple[list[str], str]:
    """alt를 2위에 넣은 새 contexts와 사유(inserted | no_alt | too_long | duplicate | near_duplicate).
    body_cov = (coverage(1위 본문, alt), coverage(alt, 1위 본문))."""
    if not alt or not alt.strip() or body_cov is None:
        return list(contexts), "no_alt"
    if len(alt) > PASSAGE_CHARS:
        return list(contexts), "too_long"
    if alt in contexts:
        return list(contexts), "duplicate"
    if max(body_cov) >= threshold:
        return list(contexts), "near_duplicate"
    return [contexts[0], alt, *contexts[1:k - 1]], "inserted"
