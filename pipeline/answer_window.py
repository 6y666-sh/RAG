"""v4: 1위 passage를 고정 청크 대신 '답 문장 중심의 원문 창(≤500자)'으로 바꾼다.

v3 순서(results/v3_records.json의 final_ids)가 어떤 문단이 1위인지 정한다. v4는 1위의 '글자 창'만 바꾸고
2~5위는 v3 2~5위에서 새 1위와 근접 중복인 것을 빼고 v3 후보 순서로 채운다. 검색·순위 변경은 없다.

1. 답 문장 추출(LLM, 캐시): 질문 + v3 1위 청크와 같은 계약의 앞·뒤 이웃 청크(id 포함)를 claude-opus-5-5에
   주고, 질문에 직접 답하는 가장 짧은 원문 그대로의 구간(≤400자, 이웃으로 이어져도 됨)을 받는다.
   retrieve_v2._cached_call(CLI_ISOLATION, 누적 비용 한도)을 쓰고 캐시는 data/cache/llm_quote/.
2. 위치 찾기: docling 페이지(parse_pdf, 정리됨)를 쪽 순서로 이은 문서에서, 점수 정규화(NFKC, 공백·문장부호
   제거) 형태로 찾고 원문 offset으로 되돌린다. 찾는 범위는 이웃 청크가 걸친 쪽(앞 청크 쪽 ~ 뒤 청크 쪽+1),
   여러 번 나오면 1위 청크 본문 위치에 가장 가까운 것. 못 찾으면 v3 1위 청크를 그대로 쓴다.
3. 창: 인용 시작 앞 150자 안에서 가장 가까운 구조 경계(줄 머리, 항 ①…, 호 "1.")에서 시작하고, 없으면
   인용을 담은 항·표 행의 머리(인용이 500자 안에 들어가는 거리까지의 가장 가까운 구조 경계; 계획에서 넓힘 —
   긴 항의 끝부분만 인용되면 150자 제한이 항 머리를 잘라 gold 커버리지가 떨어졌다), 그다음 가장 가까운
   문장 끝, 그것도 없으면 80자 앞(단어 중간이면 다음 단어 머리)에서 시작한다. 마크다운 기호
   (#, |, **, 목록 기호, 표 구분 줄)를 걷어내고 500자로 자른다. 인용 전체가 500자 안에 들지 않으면 인용에
   더 가까운 경계로 옮긴다. 특약을 말하는 질문은 1위 쪽이 속한 그 특약의 연속 쪽 범위 밖으로 나가지 않는다.
4. 2~5위: v3 2~5위 순서, 창과 bigram 커버리지가 어느 방향이든 >= 0.8인 것은 빼고 v3 후보 순서
   (Borda 상위 10 → v2 상위 5 → bge 상위 30, 특약 필터 순서)로 채운다.
"""
from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from bisect import bisect_right
from pathlib import Path
from typing import Callable

from pipeline import retrieve_v2
from pipeline.chunk import Chunk, display_name
from pipeline.retrieve_v2 import OPUS, ledger
from pipeline.retrieve_v3 import DUP_THRESHOLD, body, near_duplicate
from pipeline.score import PASSAGE_CHARS, _normalize, coverage

ROOT = Path(__file__).resolve().parent.parent
QUOTE_CACHE = retrieve_v2.CACHE / "llm_quote"
QUOTE_MODEL = OPUS
QUOTE_MAX = 400
BACK_MAX = 150
BACK_FALLBACK = 80
UNIT_MARGIN = 20  # 먼 구조 경계를 찾을 때 남겨 둘 여유(원문 마크업이 걷히며 줄어드는 몫과 별개)
MATERIAL_CHANGE = 0.9
# 호출 1회 비용 추정(청크 3개 프롬프트). 실행 전 한도 점검에만 쓴다.
EST_QUOTE_USD = 0.06


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------- 정규화 매핑 · 위치 찾기 ----------

# 위치 찾기에서만 더 버리는 글자: 표 칸 구분(|, 범주 Sm이라 채점 정규화에는 남음)과 청크 만들 때 공백으로
# 바꾼 깨진 글자. 청크(표 행을 공백으로 이음)에서 복사한 인용이 docling 원문 표와 맞도록 한다.
_LOOSE_DROP = frozenset("|\x01\ufffd")


def _keep(ch: str) -> bool:
    return not ch.isspace() and not unicodedata.category(ch).startswith("P")


def loose_normalize(text: str) -> str:
    return "".join(ch for ch in _normalize(text) if ch not in _LOOSE_DROP)


def norm_map(raw: str, loose: bool = False) -> tuple[str, list[int]]:
    """(정규화 문자열, 각 정규화 문자의 원문 offset). 정규화는 score._normalize와 같은 규칙(글자 단위 NFKC).
    loose면 _LOOSE_DROP 글자도 버린다(위치 찾기용)."""
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(raw):
        for o in unicodedata.normalize("NFKC", ch):
            if _keep(o) and not (loose and o in _LOOSE_DROP):
                out.append(o)
                idx.append(i)
    return "".join(out), idx


def locate_quote(raw: str, quote: str, *, region: tuple[int, int] | None = None, anchor: int | None = None,
                 nm: tuple[str, list[int]] | None = None) -> tuple[int, int] | None:
    """quote의 정규화 형태가 raw에 나오는 원문 구간 [start, end). region 안(원문 offset)의 일치만,
    여럿이면 anchor에 가장 가까운 것(없으면 첫 번째). 없으면 None."""
    nq, _ = norm_map(quote, loose=True)
    if not nq:
        return None
    norm, idx = nm or norm_map(raw, loose=True)
    lo, hi = region or (0, len(raw))
    hits = []
    k = norm.find(nq)
    while k >= 0:
        s, e = idx[k], idx[k + len(nq) - 1] + 1
        if s >= lo and e <= hi:
            hits.append((s, e))
        k = norm.find(nq, k + 1)
    if not hits:
        return None
    if anchor is None:
        return hits[0]
    return min(hits, key=lambda se: (abs(se[0] - anchor), se[0]))


# ---------- 창 ----------

_HANG = re.compile(r"[①-⑳㉑-㉟㊱-㊿]")
_HO = re.compile(r"\d{1,2}\.\s")
_SENT_END = re.compile(r"[.?!][)\]」』”’]*\s+$")
_SPACES = re.compile(r"[ \t\u00a0\u3000]+")


def strip_markup(text: str) -> str:
    """마크다운 기호(#, **, 표의 |, 줄 머리 목록 기호, 표 구분 줄)를 걷어내고 연속 공백을 하나로 줄인다."""
    lines = []
    for line in text.split("\n"):
        s = re.sub(r"^\s*#{1,6}\s*", "", line)
        s = s.replace("**", "").replace("|", " ")
        s = re.sub(r"^\s*[-*+•]\s+", "", s)
        s = _SPACES.sub(" ", s).strip()
        if not s or re.fullmatch(r"[\s:\-–—]+", s):
            continue
        lines.append(s)
    return "\n".join(lines)


def _is_struct(raw: str, p: int, lo: int) -> bool:
    """줄 머리, 항 표시(①…), 호 표시("1. ")."""
    if p >= len(raw) or raw[p].isspace():
        return False
    if p == lo or raw[p - 1] == "\n":
        return True
    if not raw[p - 1].isspace():
        return False
    if _HANG.match(raw, p):
        return True
    return bool(_HO.match(raw, p)) and not (p >= 2 and raw[p - 2].isdigit())


def _is_sent_start(raw: str, p: int, lo: int) -> bool:
    if p >= len(raw) or p <= lo or raw[p].isspace() or not raw[p - 1].isspace():
        return False
    return bool(_SENT_END.search(raw[max(lo, p - 12):p]))


def _word_start(raw: str, p: int, lo: int, limit: int) -> int:
    while lo < p < limit and not raw[p - 1].isspace():
        p += 1
    return p


def start_candidates(raw: str, qs: int, lo: int = 0, back: int = BACK_MAX,
                     fallback_back: int = BACK_FALLBACK, unit_back: int = 0) -> list[int]:
    """창 시작 후보(선호 순). 첫 번째: back(150)자 안의 가장 가까운 구조 경계 → (없으면) unit_back자 안의
    가장 가까운 구조 경계(인용을 담은 항·호·표 행의 머리; 인용이 창에 들어갈 거리까지만) → 150자 안의
    가장 가까운 문장 끝 → 80자 앞 단어 머리. 뒤따르는 것들: 인용에 더 가까운 경계들, 마지막은 인용 시작."""
    rng = range(max(lo, qs - back), qs + 1)
    struct = [p for p in rng if _is_struct(raw, p, lo)]
    sent = [p for p in rng if _is_sent_start(raw, p, lo)]
    far = []
    if not struct and unit_back > back:
        far = [p for p in range(max(lo, qs - unit_back), max(lo, qs - back)) if _is_struct(raw, p, lo)]
    if struct:
        first = struct[-1]
    elif far:
        first = far[-1]
    elif sent:
        first = sent[-1]
    else:
        first = _word_start(raw, max(lo, qs - fallback_back), lo, qs)
    later = sorted({p for p in struct + sent if p > first})
    out = [first, *later]
    if out[-1] != qs:
        out.append(qs)
    return out


def window_span(raw: str, qs: int, qe: int, lo: int = 0, hi: int | None = None,
                max_chars: int = PASSAGE_CHARS) -> tuple[str, int, int] | None:
    """(창 텍스트, 원문 시작, 원문 끝) 또는 인용이 들어갈 수 없으면 None."""
    hi = len(raw) if hi is None else hi
    target = loose_normalize(raw[qs:qe])
    unit_back = max_chars - len(strip_markup(raw[qs:qe])) - UNIT_MARGIN
    for b in start_candidates(raw, qs, lo, unit_back=unit_back):
        e = min(hi, b + 4 * max_chars)
        w = strip_markup(raw[b:e])[:max_chars].rstrip()
        if target and target in loose_normalize(w):
            return w, b, e
    return None


def make_window(raw: str, qs: int, qe: int, lo: int = 0, hi: int | None = None,
                max_chars: int = PASSAGE_CHARS) -> str | None:
    got = window_span(raw, qs, qe, lo, hi, max_chars)
    return got[0] if got else None


# ---------- 문서 ----------

class Document:
    """쪽 순서로 이은 원문 + 쪽 범위 + 쪽별 계약명."""

    SEP = "\n\n"

    def __init__(self, pages: list[tuple[int, str]], page_contract: dict[int, str] | None = None):
        parts, self.spans, pos = [], {}, 0
        for p, t in pages:
            self.spans[p] = (pos, pos + len(t))
            parts.append(t)
            pos += len(t) + len(self.SEP)
        self.text = self.SEP.join(parts)
        self.pages = [p for p, _ in pages]
        self._starts = [self.spans[p][0] for p in self.pages]
        self.page_contract = page_contract or {}
        self._nm: tuple[str, list[int]] | None = None

    @property
    def nm(self) -> tuple[str, list[int]]:
        if self._nm is None:
            self._nm = norm_map(self.text, loose=True)
        return self._nm

    def page_range(self, pages) -> tuple[int, int]:
        ps = [p for p in pages if p in self.spans]
        return self.spans[min(ps)][0], self.spans[max(ps)][1]

    def page_at(self, offset: int) -> int:
        return self.pages[max(0, bisect_right(self._starts, offset) - 1)]

    def contract_run(self, page: int, contract: str) -> list[int] | None:
        """page를 포함하고 계약명이 contract인 연속 쪽들. page가 그 계약이 아니면 None."""
        def ok(p):
            name = self.page_contract.get(p)
            return name is not None and (name == contract or display_name(name) == contract)
        if not ok(page):
            return None
        i = self.pages.index(page)
        a = b = i
        while a > 0 and ok(self.pages[a - 1]):
            a -= 1
        while b + 1 < len(self.pages) and ok(self.pages[b + 1]):
            b += 1
        return self.pages[a:b + 1]

    def anchor(self, chunk: Chunk, region: tuple[int, int]) -> int:
        """region 안에서 청크 본문 첫머리(정규화 40자)의 원문 위치. 못 찾으면 청크 쪽의 시작."""
        head = loose_normalize(body(chunk.text))[:40]
        if head:
            got = locate_quote(self.text, head, region=region,
                               anchor=self.spans.get(chunk.page, region)[0], nm=self.nm)
            if got:
                return got[0]
        return self.spans.get(chunk.page, region)[0]


def window_for_question(doc: Document, quote: str, rank1: Chunk, *, prev: Chunk | None, nxt: Chunk | None,
                        rider: str | None, max_chars: int = PASSAGE_CHARS) -> dict:
    """status: ok | empty_quote | rider_mismatch | not_found | no_fit. ok면 window/start/end/quote_start/end."""
    out = {"status": "", "window": None, "start": None, "end": None, "quote_start": None, "quote_end": None}
    if not (quote or "").strip() or not loose_normalize(quote):
        return {**out, "status": "empty_quote"}
    first = min(c.page for c in (prev, rank1) if c is not None)
    last = max(c.page for c in (nxt, rank1) if c is not None) + 1
    pages = [p for p in doc.pages if first <= p <= last]
    lo, hi = 0, len(doc.text)
    if rider is not None:
        run = doc.contract_run(rank1.page, rider)
        if run is None:
            return {**out, "status": "rider_mismatch"}
        lo, hi = doc.page_range(run)
        pages = [p for p in pages if p in run]
    rlo, rhi = doc.page_range(pages)
    region = (max(rlo, lo), min(rhi, hi))
    span = locate_quote(doc.text, quote, region=region, anchor=doc.anchor(rank1, region), nm=doc.nm)
    if span is None:
        return {**out, "status": "not_found"}
    qs, qe = span
    got = window_span(doc.text, qs, qe, lo, hi, max_chars)
    if got is None:
        return {**out, "status": "no_fit", "quote_start": qs, "quote_end": qe}
    w, b, e = got
    return {"status": "ok", "window": w, "start": b, "end": e, "quote_start": qs, "quote_end": qe}


# ---------- 2~5위 ----------

def dup_of_window(window: str, chunk: Chunk, threshold: float = DUP_THRESHOLD) -> bool:
    b = body(chunk.text)
    return coverage(b, window) >= threshold or coverage(window, b) >= threshold


def dedup_ranks(window: str, v3: list[Chunk], extra: list[Chunk], k: int = 5,
                threshold: float = DUP_THRESHOLD) -> list[Chunk]:
    """v3[1:] 다음 extra 순서로 k-1개. 창의 근접 중복(어느 방향이든 >= threshold)과 이미 고른 것의 근접
    중복은 건너뛰고, 모자라면 건너뛴 것을 순서대로 채운다(같은 전문·창과 같은 글은 넣지 않음)."""
    seen = {v3[0].chunk_id} if v3 else set()
    cands = []
    for c in [*v3[1:], *extra]:
        if c.chunk_id not in seen:
            seen.add(c.chunk_id)
            cands.append(c)
    chosen: list[Chunk] = []
    skipped: list[Chunk] = []
    for c in cands:
        if len(chosen) >= k - 1:
            break
        if dup_of_window(window, c, threshold) or any(near_duplicate(c.text, x.text, threshold) for x in chosen):
            skipped.append(c)
        else:
            chosen.append(c)
    for c in skipped:
        if len(chosen) >= k - 1:
            break
        if c.text != window and c.text not in {x.text for x in chosen}:
            chosen.append(c)
    return chosen


def contexts_for(out: dict, v3: list[Chunk], extra: list[Chunk], k: int = 5) -> list[str]:
    if not out.get("window"):
        return [c.text for c in v3[:k]]
    return [out["window"], *[c.text for c in dedup_ranks(out["window"], v3, extra, k)]]


# ---------- 답 문장 추출(LLM) ----------

QUOTE_SYSTEM = f"""당신은 한국 보험 약관에서 질문의 답이 적힌 문장을 그대로 옮겨 적는 추출기입니다.
질문과 약관 문단 몇 개(id와 전문, 첫 줄은 [특약명] 조항 머리글)를 받습니다. role="rank1"인 문단이 검색 1위
문단이고, 나머지는 문서 순서상 그 바로 앞·뒤 문단입니다.
- 질문에 직접 답하는 가장 짧은 구간을 원문 그대로(글자·숫자·띄어쓰기를 바꾸지 말고) 복사해 quote에 넣으세요.
  {QUOTE_MAX}자를 넘기지 마세요. 요약·의역·생략 부호(…) 금지. 첫 줄 머리글([특약명] 제N조(제목))은 넣지 마세요.
- 1위 문단에 답이 있으면 1위 문단에서 고르세요. 답 문장이 1위 문단의 앞·뒤 문단으로 이어지면 이어서 복사해도
  됩니다(문단 경계를 넘을 때는 그 사이 글을 빠뜨리지 마세요).
- source_ids: quote를 가져온 문단 id들(문서 순서). answer_in_rank1: 답이 1위 문단 안에 있으면 true.
- 어느 문단에도 답이 없으면 1위 문단에서 질문과 가장 관련 있는 문장을 복사하고 answer_in_rank1=false."""

QUOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "quote": {"type": "string"},
        "source_ids": {"type": "array", "items": {"type": "string"}},
        "answer_in_rank1": {"type": "boolean"},
    },
    "required": ["quote", "source_ids", "answer_in_rank1"],
}


def quote_prompt(question: str, rank1: Chunk, prev: Chunk | None, nxt: Chunk | None) -> str:
    parts = [f"질문: {question}", "", "문단(문서 순서):"]
    for c, role in ((prev, "previous"), (rank1, "rank1"), (nxt, "next")):
        if c is not None:
            parts += ["", f'<passage id="{c.chunk_id}" role="{role}">', c.text, "</passage>"]
    parts += ["", "질문에 직접 답하는 가장 짧은 원문 구간을 그대로 복사하세요."]
    return "\n".join(parts)


def _quote_key(question: str, rank1: Chunk, prev: Chunk | None, nxt: Chunk | None) -> list[str]:
    return ["llm_quote", question, *[c.chunk_id if c else "-" for c in (prev, rank1, nxt)]]


def is_quote_cached(question, rank1, prev, nxt, *, model: str = QUOTE_MODEL, cache_dir: Path = QUOTE_CACHE) -> bool:
    import hashlib
    key = hashlib.sha256("\x00".join([model, *_quote_key(question, rank1, prev, nxt), QUOTE_SYSTEM,
                                      quote_prompt(question, rank1, prev, nxt)]).encode("utf-8")).hexdigest()
    return (Path(cache_dir) / f"{key[:40]}.json").exists()


def extract_quote(question: str, rank1: Chunk, prev: Chunk | None, nxt: Chunk | None, *,
                  model: str = QUOTE_MODEL, cache_dir: Path = QUOTE_CACHE) -> dict:
    out, meta = retrieve_v2._cached_call(cache_dir, _quote_key(question, rank1, prev, nxt), QUOTE_SYSTEM,
                                         quote_prompt(question, rank1, prev, nxt), model, QUOTE_SCHEMA)
    ledger().append({"kind": "llm_quote", "model": model, **meta})
    ids = out.get("source_ids") or []
    return {"quote": str(out.get("quote") or ""),
            "source_ids": [str(i) for i in ids if isinstance(i, (str, int))],
            "answer_in_rank1": bool(out.get("answer_in_rank1"))}


def neighbours(chunks: list[Chunk], cid: str) -> tuple[Chunk | None, Chunk | None]:
    """문서 순서(청크 목록 순서)의 바로 앞·뒤 청크. 계약이 다르면 None."""
    i = next(i for i, c in enumerate(chunks) if c.chunk_id == cid)
    c = chunks[i]
    prev = chunks[i - 1] if i > 0 and chunks[i - 1].contract == c.contract else None
    nxt = chunks[i + 1] if i + 1 < len(chunks) and chunks[i + 1].contract == c.contract else None
    return prev, nxt


# ---------- 전체 실행 ----------

def refill_order(rec: dict) -> list[str]:
    """v3 후보 순서(5위 뒤 보충용): Borda 상위 10 → v2 상위 5 → bge 상위 30(특약 필터 순서)."""
    out: list[str] = []
    for ids in (rec.get("final_ids") or [], rec.get("borda_ids") or [], rec.get("v2_ids") or [],
                rec.get("bge_ids") or []):
        for i in ids:
            if i not in out:
                out.append(i)
    return out


def load_document(parser: str = "docling") -> Document:
    from pipeline.parse import page_contract_names, parse_pdf
    from pipeline.run_grid import PDF
    pages = parse_pdf(str(PDF), parser)
    return Document([(p.page, p.text) for p in pages], page_contract_names(str(PDF)))


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


DEFAULT_RESCUE_RULES = ((0.7, 0.7),)


def is_rescue(cov_quote_old: float | None, cov_quote_win: float | None, threshold: float = 0.7,
              rules: tuple | list | None = None) -> bool:
    """창으로 바꿀 문항. rules = [(old_lt, win_ge), ...] 중 하나라도 coverage(quote, v3 1위 앞 500자) < old_lt
    이고 coverage(quote, 창) >= win_ge 이면 참. 기본은 (threshold, threshold) 하나(v3 1위가 인용을 덮지 못하는데
    창은 덮는 문항). safe-plus는 (1.0, 0.95)를 더한다."""
    if cov_quote_old is None or cov_quote_win is None:
        return False
    rules = rules if rules is not None else ((threshold, threshold),)
    return any(cov_quote_old < float(o) and cov_quote_win >= float(w) for o, w in rules)


def safe_contexts(window: str, v3: list[Chunk], extra: list[Chunk], k: int = 5,
                  threshold: float = DUP_THRESHOLD) -> list[str]:
    """safe 변형의 구제 문항: 1위 창, 2위 옛 v3 1위(창의 근접 중복이면 뺌), 이어서 v3 나머지와 보충 후보 순서로
    같은 전문 없이 k개."""
    out = [window]
    if not dup_of_window(window, v3[0], threshold):
        out.append(v3[0].text)
    for c in [*v3[1:], *extra]:
        if len(out) >= k:
            break
        if c.text not in out:
            out.append(c.text)
    return out


def question_record(it: dict, base: dict, chunks: list[Chunk], by_id: dict[str, Chunk], doc: Document,
                    q: dict, mode: str = "full", rescue_rules=None) -> dict:
    """mode="full": 모든 문항 1위를 창으로(v4). mode="safe": 구제 문항(is_rescue)만 safe_contexts, 나머지는
    v3 contexts 그대로."""
    ids = base["final_ids"]
    v3 = [by_id[i] for i in ids]
    r1 = v3[0]
    prev, nxt = neighbours(chunks, r1.chunk_id)
    out = window_for_question(doc, q["quote"], r1, prev=prev, nxt=nxt, rider=base.get("contract"))
    extra = [by_id[i] for i in refill_order(base)[len(ids):] if i in by_id]
    ctx = contexts_for(out, v3, extra)
    old500 = r1.text[:PASSAGE_CHARS]
    rec = {"id": it["id"], "question": it["question"], "contract": base.get("contract"),
           "v3_ids": ids, "quote": q["quote"], "source_ids": q["source_ids"],
           "answer_in_rank1": q["answer_in_rank1"], "neighbours": [prev and prev.chunk_id, nxt and nxt.chunk_id],
           **{k: out[k] for k in ("status", "start", "end", "quote_start", "quote_end")},
           "window": out["window"], "contexts": ctx,
           "cov_quote_old": round(coverage(q["quote"], old500), 4) if q["quote"].strip() else None,
           "cov_quote_win": round(coverage(q["quote"], ctx[0][:PASSAGE_CHARS]), 4) if q["quote"].strip() else None}
    if out["window"]:
        rec["cov_win_by_old"] = round(coverage(out["window"], r1.text), 4)
        rec["changed"] = rec["cov_win_by_old"] < MATERIAL_CHANGE
        rec["old_rank1_dup"] = dup_of_window(out["window"], r1)
        rec["rank25_ids"] = [c.chunk_id for c in dedup_ranks(out["window"], v3, extra)]
    else:
        rec.update(cov_win_by_old=1.0, changed=False, old_rank1_dup=True, rank25_ids=ids[1:])
    rec["ranks25_changed"] = rec["rank25_ids"] != ids[1:]
    rec["rescue"] = out["status"] == "ok" and is_rescue(rec["cov_quote_old"], rec["cov_quote_win"],
                                                                rules=rescue_rules)
    rec["mode"] = mode
    if mode == "safe":
        rec["contexts"] = safe_contexts(out["window"], v3, extra) if rec["rescue"] else [c.text for c in v3]
    return rec


def apply_boundary(recs: list[dict], cfg: dict, base: dict, by_id: dict[str, Chunk], doc: Document,
                   log: Callable[[str], None]) -> None:
    """경계 진단(boundary_v4.annotate) 뒤, 창이 있고 LLM이 needs_outside=true라 한 후보를 구제 집합에 더한다
    (safe 모드: safe_contexts로 바꿈)."""
    from pipeline import boundary_v4
    boundary_v4.annotate(recs, doc, {k: c.text for k, c in by_id.items()},
                         {k: c.page for k, c in by_id.items()}, cfg, log)
    for r in recs:
        v = r.get("boundary_verdict")
        r["boundary_add"] = bool(v and v["needs_outside"] and r.get("window") and not r["rescue"])
        if r["boundary_add"]:
            r["rescue"] = True
            if r["mode"] == "safe":
                b = base[r["id"]]
                v3 = [by_id[i] for i in r["v3_ids"]]
                extra = [by_id[i] for i in refill_order(b)[len(v3):] if i in by_id]
                r["contexts"] = safe_contexts(r["window"], v3, extra)


def build_records(items: list[dict], sel: dict, log: Callable[[str], None] | None = _log,
                  workers: int = 6) -> list[dict]:
    """selection_v4({"pipeline": "v4", base_records, parser, model, spend_baseline_usd, spend_cap_usd})로
    템플릿 문항마다 v4 기록(contexts 포함)을 만든다. LLM 호출은 먼저 병렬로 캐시에 채운다."""
    from concurrent.futures import ThreadPoolExecutor

    from pipeline.run_grid import get_chunks

    log = log or (lambda m: None)
    t0 = time.perf_counter()
    cap = float(sel.get("spend_baseline_usd", 0.0)) + float(sel.get("spend_cap_usd", 40.0))
    retrieve_v2.SPEND_CAP_USD = cap
    model = sel.get("model", QUOTE_MODEL)
    base = {r["id"]: r for r in json.loads(_resolve(sel["base_records"]).read_text(encoding="utf-8"))}
    chunks = get_chunks(sel.get("parser", "docling"))
    by_id = {c.chunk_id: c for c in chunks}
    doc = load_document(sel.get("parser", "docling"))
    _ = doc.nm

    jobs = []
    for it in items:
        r1 = by_id[base[it["id"]]["final_ids"][0]]
        prev, nxt = neighbours(chunks, r1.chunk_id)
        jobs.append((it["question"], r1, prev, nxt))
    todo = [j for j in jobs if not is_quote_cached(*j, model=model)]
    est = EST_QUOTE_USD * len(todo)
    log(f"[v4] quote calls {len(jobs)}, {len(todo)} uncached, est ${est:.2f}; "
        f"spent {retrieve_v2.spent_usd():.2f} / cap {cap:.2f}")
    mode = sel.get("mode", "full")
    if mode == "safe" and todo:
        raise RuntimeError(f"safe mode uses cached quotes only; {len(todo)} quotes are not cached")
    if retrieve_v2.spent_usd() + est > cap:
        raise retrieve_v2.BudgetExceeded(
            f"v4 quotes would exceed cap: spent {retrieve_v2.spent_usd():.2f} + est {est:.2f} > {cap:.2f}")
    done = {"n": 0}

    def run(job):
        extract_quote(*job, model=model)
        done["n"] += 1
        if done["n"] % 25 == 0:
            log(f"[v4] quotes {done['n']}/{len(todo)} ({time.perf_counter() - t0:.0f}s, "
                f"spent {retrieve_v2.spent_usd():.2f})")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, todo))

    recs = []
    for it, job in zip(items, jobs):
        q = extract_quote(*job, model=model)
        recs.append(question_record(it, base[it["id"]], chunks, by_id, doc, q, mode,
                                    sel.get("rescue_rules", DEFAULT_RESCUE_RULES)))
    if sel.get("boundary"):
        apply_boundary(recs, sel["boundary"], base, by_id, doc, log)
    log(f"[v4] records ready in {time.perf_counter() - t0:.0f}s; spent {retrieve_v2.spent_usd():.2f}")
    return recs
