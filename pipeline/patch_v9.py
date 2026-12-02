"""v9: docling이 빠뜨린 약관 원문(표 행·표 각주 등)으로 '패치 문단'을 만들어, LLM이 두 번 모두 더 직접적인
답이라고 판정한 문항에만 1위(또는 2위)로 넣는다.

1. 빠진 줄: 쪽마다 PyMuPDF `page.get_text()` 줄(글리프 정리 후)을 NFKC 정규화(공백·문장부호·기호·제어문자
   제거)하고, 정규화 길이 >= 12인 줄이 docling 청크 전문(html.unescape)을 이어 붙여 정규화한 문자열에 없으면
   '빠짐'. 짧은 줄은 판단하지 않고(None) 빠진 줄 사이에 끼면 흡수한다. 바닥글·목차·관·조 제목만 있는 줄은
   빠진 줄로 치지 않는다. 연속된 빠진 줄을 한 조각(segment)으로 묶고, 정규화 20자 미만 조각은 버린다.
2. 패치 창: 조각 전체를 담는 <= 500자 원문 창. 조각 첫 줄이 항·호·표 행 표지로 시작하지 않으면 그 표지가
   있는 줄까지 거슬러 올라가고, 머리글 줄(최대 4줄·120자)을 더한 뒤, 뒤 줄로 채우고, 남으면 앞 줄을 더 붙인다.
   조각이 쪽 끝에 있으면 다음 쪽 줄을 잇는다. 바닥글(등록번호·특약명·SHINHAN LIFE·쪽 번호)은 뺀다.
3. 판정: claude-opus-5-5, 질문 + 현재 1위 문단 + 패치(이름 A/B, 순서를 바꿔 두 번), 이유 먼저.
   캐시 data/cache/llm_patch/ (retrieve_v2._cache_dirs에 들어가 누적 비용에 잡힌다).
4. 결정: 두 번 모두 "patch" → 1위, 두 번 모두 "both" → 2위, 그 밖은 기존 contexts 그대로(같은 객체).
"""
from __future__ import annotations

import hashlib
import html
import math
import re
import unicodedata
from pathlib import Path

from pipeline import retrieve_v2
from pipeline.chunk import Chunk
from pipeline.retrieve_v2 import OPUS, ledger

ROOT = Path(__file__).resolve().parent.parent
PATCH_CACHE = retrieve_v2.PATCH_CACHE
MIN_LINE = 12
MIN_SEGMENT = 20
LIMIT = 500
BGE_MARGIN = 1.0
OVERLAP_MIN = 0.25
PRESELECT = 3
EST_JUDGE_USD = 0.05

# PyMuPDF가 이상한 글자로 내놓는 기호들: 「」는 되살리고, 로마 숫자 머리표·제어문자는 지운다.
GLYPHS = {"뺵": "「", "뺶": "」", "숔": "", "숕": "", "\x01": " "}
_GLYPH_RE = re.compile("|".join(map(re.escape, GLYPHS)))
_SPACES = re.compile(r"[ \t 　]+")


def clean_glyphs(text: str) -> str:
    text = _GLYPH_RE.sub(lambda m: GLYPHS[m.group(0)], text)
    text = "".join(" " if unicodedata.category(ch) == "Cc" and ch != "\n" else ch for ch in text)
    return "\n".join(_SPACES.sub(" ", ln).strip() for ln in text.split("\n"))


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text))
    return "".join(ch for ch in text if not ch.isspace() and unicodedata.category(ch)[0] not in "PSZC")


# ---------- 줄 종류 · 빠진 줄 ----------

_FOOTER = [re.compile(r"^\d{15,}$"), re.compile(r"^SHINHAN LIFE$", re.I), re.compile(r"^-\s*\d+\s*-$"),
           re.compile(r"^[^\s()]{4,}\(무배당[^()]*\)$")]  # 바닥글 상품·특약명
_GWAN = re.compile(r"^제\s*\d+\s*관(\s|$)")
_TOC = [re.compile(r"[·.…‥ㆍ]{3,}\s*\d+\s*$"), re.compile(r"^제\s*\d+\s*(조|관).*\s\d{1,3}$")]
_ARTICLE = re.compile(r"^제\s*\d+\s*조(의\s*\d+)?[\s(（]")
_SENT_END = re.compile(r"(다|요|함|음)\s*[.)]?\s*$")
_MARKER = re.compile(r"^(\d+\)|\d+\.\s|[가-하]\)|[가-하]\.|[①-⑳]|제\s*\d+\s*조|\(주\)|※|◦|•|▪|-\s|\(\d+\))")


def line_kind(line: str, contract_norms: set[str] | frozenset = frozenset()) -> str | None:
    """'footer' / 'toc' / 'gwan' / 'article_title' 또는 본문(None)."""
    s = clean_glyphs(line).strip()
    if any(p.match(s) for p in _FOOTER) or (contract_norms and norm(s) in contract_norms):
        return "footer"
    if any(p.search(s) for p in _TOC):
        return "toc"
    if _GWAN.match(s):
        return "gwan"
    if _ARTICLE.match(s) and len(s) <= 45 and not _SENT_END.search(s):
        return "article_title"
    return None


def missing_flags(lines: list[str], big_norm: str, min_len: int = MIN_LINE) -> list[bool | None]:
    """줄마다 True(빠짐) / False(있음) / None(정규화 길이 < min_len, 판단 안 함)."""
    out: list[bool | None] = []
    for ln in lines:
        n = norm(clean_glyphs(ln))
        out.append(None if len(n) < min_len else n not in big_norm)
    return out


def group_segments(page: int, lines: list[str], flags: list[bool | None], min_chars: int = MIN_SEGMENT,
                   contract_norms: set[str] | frozenset = frozenset()) -> list[dict]:
    """연속된 빠진 줄 묶음(사이의 짧은 줄은 흡수, 잡음 줄은 끊음). {page, start, end, text}."""
    eff = [False if (f and line_kind(ln, contract_norms)) else f for ln, f in zip(lines, flags)]
    segs, i, n = [], 0, len(lines)
    while i < n:
        if eff[i] is not True:
            i += 1
            continue
        start = end = i
        j = i + 1
        while j < n and eff[j] is not False:
            if eff[j] is True:
                end = j
            j += 1
        text = clean_glyphs("\n".join(lines[start:end + 1]))
        if len(norm(text)) >= min_chars:
            segs.append({"page": page, "start": start, "end": end, "text": text})
        i = end + 1
    return segs


# ---------- 패치 창 ----------

def _body(lines: list[str], contract_norms) -> list[tuple[int, str]]:
    """(원래 줄 번호, 정리된 줄): 빈 줄·바닥글 줄을 빼고, 쪽 끝의 쪽 번호(숫자만 1~3자리)도 뺀다."""
    out = [(i, clean_glyphs(ln)) for i, ln in enumerate(lines)]
    out = [(i, t) for i, t in out if t and line_kind(t, contract_norms) != "footer"]
    while out and re.fullmatch(r"\d{1,3}", out[-1][1]):
        out.pop()
    return out


def patch_window(lines: list[str], seg: dict, next_lines: list[str] | None = None, limit: int = LIMIT,
                 contract_norms: set[str] | frozenset = frozenset(), header_lines: int = 4,
                 header_chars: int = 120, bottom_slack: int = 2) -> str:
    s, e = seg["start"], seg["end"]
    body = _body(lines, contract_norms)
    core = [t for i, t in body if s <= i <= e]
    before = [t for i, t in body if i < s]
    after = [t for i, t in body if i > e]
    if next_lines is not None and len(after) <= bottom_slack:
        after += [t for _, t in _body(next_lines, contract_norms)]

    def size(xs):
        return len("\n".join(xs))

    if size(core) >= limit:
        return "\n".join(core)[:limit]
    win = list(core)
    k = len(before)
    # 1) 조각 첫 줄에 표지가 없으면 표지 줄까지 거슬러 오른다(최대 6줄).
    if not _MARKER.match(core[0]):
        for back in range(1, min(6, len(before)) + 1):
            cand = before[len(before) - back:] + win[len(win) - len(core):]
            if size(cand) > limit:
                break
            if _MARKER.match(before[len(before) - back]):
                win, k = cand, len(before) - back
                break
    # 2) 머리글 줄(짧은 줄 최대 header_lines줄·header_chars자)
    added = 0
    for _ in range(header_lines):
        if k == 0:
            break
        ln = before[k - 1]
        if added + len(ln) > header_chars or size([ln] + win) > limit:
            break
        win, k, added = [ln] + win, k - 1, added + len(ln) + 1
    # 3) 뒤 줄로 채운다(마지막 줄은 40자 이상 남을 때 잘라 넣는다).
    for ln in after:
        room = limit - size(win) - 1
        if len(ln) <= room:
            win.append(ln)
            continue
        if room >= 40:
            win.append(ln[:room])
        break
    # 4) 남으면 앞 줄을 더 붙이되, 창이 항·호 표지 줄(문장 시작)에서 시작하도록 가장 멀리 맞는 표지 줄까지만.
    best = None
    for j in range(k - 1, -1, -1):
        if size(before[j:k] + win) > limit:
            break
        if _MARKER.match(before[j]):
            best = j
    if best is not None:
        win = before[best:k] + win
    return "\n".join(win)


# ---------- 후보 쌍 기준 ----------

def logit(p: float) -> float:
    """bge-reranker(CrossEncoder)는 시그모이드 확률(0~1)을 낸다. 1.0 여유는 로짓 공간에서 잰다."""
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def keep_pair(bge: float, current_bge: float, overlap: float, margin: float = BGE_MARGIN,
              overlap_min: float = OVERLAP_MIN) -> bool:
    return logit(bge) >= logit(current_bge) - margin or overlap >= overlap_min


# ---------- 특약 필터 ----------

def filter_by_contract(patches: list[Chunk], contract: str | None) -> list[Chunk]:
    if contract is None:
        return list(patches)
    from pipeline.run_grid import _same_contract
    return [p for p in patches if _same_contract(p, contract)]


# ---------- LLM 판정 ----------

JUDGE_SYSTEM = """당신은 한국 보험 약관(치아보험 주계약·특약, 별표, 장해분류표 등) 검색 결과를 판정하는 평가자입니다.
질문과 문단 두 개(A, B)를 보고, 어느 문단이 질문에 대한 답(문장 또는 표 행)을 글자 그대로 직접 담고 있는지
판단하세요.
- 주제만 비슷하거나 일반적인 안내에 그치는 문단은 답을 담은 것이 아닙니다. 질문의 조건·숫자에 맞는 바로 그
  항·호·표 행·각주가 있어야 합니다.
- 질문이 특정 특약을 말하면 그 특약의 내용인지도 따지세요.
- A만 직접 답하면 "A", B만 직접 답하면 "B", 둘 다 직접 답하면 "both", 둘 다 아니면 "neither".
- 먼저 reason에 근거를 짧게 쓰고 choice를 고르세요."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "choice": {"type": "string", "enum": ["A", "B", "both", "neither"]},
    },
    "required": ["reason", "choice"],
}


def _sha(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]


def judge_key(question: str, patch: str, current: str, patch_first: bool) -> list[str]:
    return ["llm_patch", "order=" + ("patch,current" if patch_first else "current,patch"), question,
            _sha(patch), _sha(current)]


def judge_prompt(question: str, patch: str, current: str, patch_first: bool) -> str:
    a, b = (patch, current) if patch_first else (current, patch)
    return "\n".join([f"질문: {question}", "", "<passage id=\"A\">", a, "</passage>", "",
                      "<passage id=\"B\">", b, "</passage>", "",
                      "어느 문단이 질문의 답을 직접 담고 있는지 reason을 먼저 쓰고 choice(A / B / both / neither)를 고르세요."])


def parse_verdict(out: dict, patch_first: bool) -> str:
    c = str(out.get("choice") or "").strip()
    if c in ("both", "neither"):
        return c
    if c in ("A", "B"):
        return "patch" if (c == "A") == patch_first else "current"
    return "neither"


def _key_path(question, patch, current, patch_first, model, cache_dir) -> Path:
    key = hashlib.sha256("\x00".join([model, *judge_key(question, patch, current, patch_first), JUDGE_SYSTEM,
                                      judge_prompt(question, patch, current, patch_first)]).encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{key[:40]}.json"


def is_cached(question, patch, current, patch_first, model=OPUS, cache_dir: Path = PATCH_CACHE) -> bool:
    return _key_path(question, patch, current, patch_first, model, cache_dir).exists()


def judge(question: str, patch: str, current: str, patch_first: bool, model: str = OPUS, *,
          cache_dir: Path = PATCH_CACHE) -> dict:
    """{verdict: patch/current/both/neither, choice, reason, patch_first, cost, cached}."""
    out, meta = retrieve_v2._cached_call(cache_dir, judge_key(question, patch, current, patch_first), JUDGE_SYSTEM,
                                         judge_prompt(question, patch, current, patch_first), model, JUDGE_SCHEMA)
    ledger().append({"kind": "llm_patch", "model": model, **meta})
    return {"verdict": parse_verdict(out, patch_first), "choice": out.get("choice"), "reason": str(out.get("reason") or ""),
            "patch_first": patch_first, **meta}


# ---------- 결정 ----------

def action_for(verdicts: list[str]) -> str | None:
    """두 번 모두 patch → 'rank1', 두 번 모두 both → 'rank2', 그 밖은 None."""
    if len(verdicts) == 2 and verdicts[0] == verdicts[1]:
        return {"patch": "rank1", "both": "rank2"}.get(verdicts[0])
    return None


def build_contexts(old: list[str], patch: str, action: str | None, k: int = 5) -> list[str]:
    """rank1: [patch, 옛 1~4위], rank2: [옛 1위, patch, 옛 2~4위] (중복 없이 k개). None이면 old 그대로(같은 객체)."""
    if action is None:
        return old
    rest = [t for t in old if t != patch]
    out = [patch] + rest if action == "rank1" else rest[:1] + [patch] + rest[1:]
    return out[:k]
