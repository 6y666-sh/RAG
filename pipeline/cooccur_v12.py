"""v12: 답의 모든 부분이 한 곳에 함께 나오는 창(co-occurrence window)을 문서 전체에서 찾는다.

가설: 공식 질문은 정답 문단 하나(<= 500자)에서 만들어졌다. 그러니 부분들이 약관 조항에서는 서로 다른 쪽에 있는
여러 부분 질문의 정답은, 부분들이 함께 나오는 다른 곳(약관 요약서·안내 쪽, 요약표, 부표, 내용을 다시 적은 뒤쪽 특약)일 것이다.

1. 부분 = v11에서 Opus가 뽑은 인용(results/v11_records.json, 캐시).
2. 문서 전체 텍스트(PyMuPDF 원문(글리프 정리·바닥글 제거)과 docling 쪽 텍스트(html.unescape·마크다운 제거) 각각)에
   500자 창을 50자 간격(앞 50자 안의 줄 머리로 당김)으로 밀며, 점수 = min(부분별 coverage(인용, 창))
   + 0.05 × coverage(질문, 창). 특약 질문은 걸친 쪽이 모두 그 특약 쪽인 창만. 빠르게 하려고 쪽(+다음 쪽) 묶음에서 모든
   부분 coverage >= 하한인 곳에서만 창을 민다(창 coverage <= 그 묶음 coverage 이므로 빠뜨리는 창이 없다).
3. 고르기: min-part coverage >= 0.6, 현재 1위가 이미 담고 있지 않음(coverage(창, 1위) < 0.9), 서로 다른 곳
   (앞서 고른 창과 coverage 0.5 미만) 상위 3개.
4. 판정: 창 vs 현재 1위를 v10 고르기 프롬프트로 두 번(순서 바꿈) Opus에 묻고, 두 번 모두 창을 고를 때만 받아들인다.
   캐시 data/cache/llm_v12/.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from pipeline import answerable_v10 as av, retrieve_v2
from pipeline.retrieve_v2 import OPUS, ledger
from pipeline.score import coverage, to_bigrams

V12_CACHE = retrieve_v2.V12_CACHE
SIZE = 500
STEP = 50
MIN_COV = 0.6
TOP = 3
DISTINCT = 0.5
TIE = 0.05
GUIDE_PAGES = range(3, 32)
_TABLE = re.compile(r"부표|별표|별첨|분류표|지급기준표|지급률|청구서류")


def cov_c(g: Counter, p: Counter) -> float:
    total = sum(g.values())
    return sum(min(c, p[b]) for b, c in g.items()) / total if total else 0.0


def page_type(page: int, text: str) -> str:
    if page in GUIDE_PAGES:
        return "guide/summary"
    return "table" if _TABLE.search(text) else "clause"


class DocIndex:
    """sources: 이름 -> [(쪽, 텍스트)] (쪽 순서). 소스마다 쪽들을 줄바꿈으로 이어 붙인 문자열 하나."""

    def __init__(self, sources: dict[str, list[tuple[int, str]]]):
        self.src = {}
        for name, pages in sources.items():
            text, starts, nums = "", [], []
            for p, t in pages:
                starts.append(len(text))
                nums.append(p)
                text += t.strip() + "\n"
            heads = [0] + [m.end() for m in re.finditer(r"\n", text)]
            self.src[name] = {"text": text, "starts": starts, "pages": nums, "heads": heads,
                              "counters": [to_bigrams(t) for _, t in pages]}

    def page_at(self, name: str, pos: int) -> int:
        s = self.src[name]
        i = max(0, bisect_right(s["starts"], pos) - 1)
        return s["pages"][i]

    def pages_in(self, name: str, a: int, b: int) -> dict[int, int]:
        """[a, b) 구간이 걸친 쪽 -> 그 쪽 글자 수."""
        s = self.src[name]
        out: dict[int, int] = {}
        i = max(0, bisect_right(s["starts"], a) - 1)
        while i < len(s["starts"]) and s["starts"][i] < b:
            end = s["starts"][i + 1] if i + 1 < len(s["starts"]) else len(s["text"])
            n = min(b, end) - max(a, s["starts"][i])
            if n > 0:
                out[s["pages"][i]] = n
            i += 1
        return out

    def _regions(self, name: str, parts: list[Counter], min_cov: float) -> list[tuple[int, int]]:
        s = self.src[name]
        n = len(s["pages"])
        out = []
        for i in range(n):
            c = s["counters"][i] + (s["counters"][i + 1] if i + 1 < n else Counter())
            if all(cov_c(g, c) >= min_cov for g in parts):
                end = s["starts"][i + 2] if i + 2 < n else len(s["text"])
                out.append((s["starts"][i], end))
        return out

    def windows(self, parts: list[str], question: str, allowed_pages: set[int] | None = None,
                size: int = SIZE, step: int = STEP, min_cov: float = MIN_COV) -> list[dict]:
        """min-part coverage >= min_cov 인 창들(점수 내림차순) {source, page(가장 많이 걸친 쪽), pages, start, text, min_cov, score}."""
        pc = [to_bigrams(p) for p in parts if to_bigrams(p)]
        if not pc:
            return []
        qc = to_bigrams(question)
        out, seen = [], set()
        for name, s in self.src.items():
            text, heads = s["text"], s["heads"]
            for a, b in self._regions(name, pc, min_cov):
                for pos in range(a, max(a + 1, b - size // 2), step):
                    h = heads[bisect_right(heads, pos) - 1]
                    st = h if pos - step <= h else pos
                    if (name, st) in seen:
                        continue
                    seen.add((name, st))
                    w = text[st:st + size].strip()
                    if not w:
                        continue
                    span = self.pages_in(name, st, st + len(w))
                    if allowed_pages is not None and not set(span) <= allowed_pages:
                        continue
                    page = max(span, key=span.get)
                    wc = to_bigrams(w)
                    m = min(cov_c(g, wc) for g in pc)
                    if m < min_cov:
                        continue
                    out.append({"source": name, "page": page, "pages": sorted(span), "start": st, "text": w, "min_cov": m,
                                "score": m + TIE * cov_c(qc, wc)})
        out.sort(key=lambda x: (-x["score"], x["source"], x["start"]))
        return out


def select(wins: list[dict], rank1: str, top: int = TOP) -> list[dict]:
    """1위가 이미 담은 창은 빼고(coverage(창, 1위) >= 0.9), 서로 다른 곳에서 top개."""
    chosen: list[dict] = []
    for w in wins:
        if len(chosen) >= top:
            break
        if av.is_rank1(w["text"], rank1):
            continue
        if any(coverage(w["text"], c["text"]) >= DISTINCT or coverage(c["text"], w["text"]) >= DISTINCT
               for c in chosen):
            continue
        chosen.append(w)
    return chosen


# ---------- 판정: 창 vs 현재 1위, 순서 바꿔 두 번 ----------

def pair_shown(window: str, rank1: str, window_first: bool) -> list[av.Cand]:
    a, b = (window, rank1) if window_first else (rank1, window)
    return [av.Cand("A", a, "x", "A"), av.Cand("B", b, "x", "B")]


def pair_key(question: str, shown: list[av.Cand]) -> list[str]:
    return ["llm_v12_pair", question, *[av._sha(c.text) for c in shown]]


def pair_cached(question: str, window: str, rank1: str, window_first: bool, model: str = OPUS,
                cache_dir: Path = V12_CACHE) -> bool:
    shown = pair_shown(window, rank1, window_first)
    return av._path(pair_key(question, shown), av.PICK_SYSTEM, av.pick_prompt(question, shown), model,
                    cache_dir).exists()


def verdict(pick_id: str | None, window_first: bool) -> str:
    if pick_id not in ("A", "B"):
        return "none"
    return "window" if (pick_id == "A") == window_first else "rank1"


def judge_pair(question: str, window: str, rank1: str, window_first: bool, model: str = OPUS, *,
               cache_dir: Path = V12_CACHE) -> dict:
    shown = pair_shown(window, rank1, window_first)
    out, meta = retrieve_v2._cached_call(cache_dir, pair_key(question, shown), av.PICK_SYSTEM,
                                         av.pick_prompt(question, shown), model, av.PICK_SCHEMA)
    ledger().append({"kind": "llm_v12_pair", "model": model, **meta})
    p = av.parse_pick(out, {"A", "B"})
    return {"window_first": window_first, "pick": p, "verdict": verdict(p, window_first),
            "reason": str(out.get("reason") or ""), **meta}


def pair_est_usd(question: str, window: str, rank1: str) -> float:
    return len(av.PICK_SYSTEM + av.pick_prompt(question, pair_shown(window, rank1, True))) * av.USD_IN_PER_CHAR \
        + 500 * 20e-6


def accepted(verdicts: list[str]) -> bool:
    """두 번(순서 바꿈) 모두 창."""
    return len(verdicts) == 2 and all(v == "window" for v in verdicts)
