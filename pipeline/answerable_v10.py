"""v10: 답이 실제로 들어 있는가(answerability)를 묻고, 통과하지 못한 문항만 넓게 다시 찾는다.

지금까지의 LLM 단계는 모두 "어느 후보가 가장 좋은가"만 물었다. v10은 "후보 중 하나라도 답을 글자 그대로
다 담고 있는가"를 묻는다.

1. 판정: claude-opus-5-5에 질문 + 현재 5개 문단(A–E; submission_v9_patch.json)을 보이고
   JSON {reason, answer_in: "A".."E"|"none", complete} 을 받는다(이유 먼저). complete = 고른 문단 하나만으로
   질문이 묻는 것 전부(모든 부분, 그 숫자·조건)의 답이 적혀 있음. 캐시 data/cache/llm_answerable/
   (retrieve_v2._cache_dirs에 들어가 누적 비용에 잡힌다), 키 ["llm_answerable", 질문, 문단 해시...].
2. 플래그: answer_in == "none" 또는 complete == false 또는 answer_in != "A".
3. 넓은 재검색(플래그 문항만): 후보 = 현재 5개 + docling 청크 전체(html.unescape) BM25 상위 40개(원 질문과
   캐시된 재작성 질의 각각의 양수 점수 순위를 RRF로 합침) + v9 패치 문단 전부 + BM25 상위 10개 청크가 있는
   쪽들의 PyMuPDF 원문 창(<= 500자, 250자 간격). 특약 질문은 그 특약의 청크·패치·쪽만. 문단 내용이 이미
   앞선 후보에 담겨 있으면(coverage >= 0.9) 뺀다. 후보 문서는 제출할 모양(finalize)으로 보인다.
   같은 캐시 규칙으로 Opus에 {reason, pick_id | "none"}를 받는다. 키 ["llm_answer_pick", "seed=<s>", 질문,
   보인 순서의 문단 해시...]. seed 0 = 후보 순서, seed 1 = 순열. 두 번 모두 같은 문단(또는 근접 중복 >= 0.9)을
   고르고, 그것이 이미 1위가 아니면 받아들인다.
4. 받아들인 문항: [고른 문단, 옛 1위, 옛 2~4위](고른 것이 옛 2~5위면 그 자리를 빼고 당김). 나머지 문항은 기준
   파일의 문항 객체 그대로(바이트 동일).
"""
from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from pathlib import Path

from pipeline import retrieve_v2
from pipeline.parser_alt import strip_md
from pipeline.retrieve_v2 import OPUS, ledger
from pipeline.retrieve_v3 import permute
from pipeline.score import coverage

ANSWERABLE_CACHE = retrieve_v2.ANSWERABLE_CACHE
LABELS = "ABCDE"
DUP = 0.9
LIMIT = 500
BM25_TOP = 40
WINDOW_PAGES_FROM = 10
WIN_SIZE = 500
WIN_STEP = 250
SEEDS = (0, 1)
# 비용 추정(실행 전 한도 점검용): Opus 5.5 입력 $4/M, 출력 $20/M; 한국어 약 1.45 토큰/글자.
USD_IN_PER_CHAR = 1.45 * 4e-6
USD_OUT = 700 * 20e-6


# ---------- 1. 답 포함 여부 판정 ----------

CHECK_SYSTEM = """당신은 한국 보험 약관(치아보험 주계약·특약, 별표, 장해분류표 등) 검색 결과를 엄격하게 검사하는 평가자입니다.
질문과 검색된 문단 5개(A–E)를 보고, 질문에 대한 답이 어느 문단에 실제로 적혀 있는지 판단하세요.
- 글자 그대로(literal) 판단합니다. 질문과 주제가 같아도 질문이 묻는 숫자·기간·비율·금액·조건·분류가 그 문단에
  적혀 있지 않으면 답을 담은 것이 아닙니다. 추론하거나 다른 문단과 합쳐서 답이 되는 것은 인정하지 않습니다.
- 질문이 특정 특약을 말하면 그 특약의 문단이어야 합니다.
- answer_in: 답을 담은 문단 중 가장 완전한 것의 이름(A–E). 어느 문단에도 답이 없으면 "none".
- complete: answer_in 문단 하나만으로 질문이 묻는 모든 것(여러 부분이면 모든 부분, 그 숫자·조건)의 답이
  적혀 있으면 true, 일부만 있거나 잘려 있으면 false. answer_in이 "none"이면 false.
- 먼저 reason에 근거(질문이 묻는 것, 각 문단에 그것이 적혀 있는지)를 짧게 쓰고 answer_in, complete를 채우세요."""

CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "answer_in": {"type": "string", "enum": [*LABELS, "none"]},
        "complete": {"type": "boolean"},
    },
    "required": ["reason", "answer_in", "complete"],
}


def _sha(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]


def check_key(question: str, contexts: list[str]) -> list[str]:
    return ["llm_answerable", question, *[_sha(c) for c in contexts]]


def check_prompt(question: str, contexts: list[str]) -> str:
    parts = [f"질문: {question}", "", f"검색된 문단 {len(contexts)}개:"]
    for lab, t in zip(LABELS, contexts):
        parts += ["", f"<passage id=\"{lab}\">\n{t}\n</passage>"]
    parts += ["", "reason을 먼저 쓰고, 답을 글자 그대로 담은 문단(answer_in: A–E 또는 none)과 그 문단 하나로 "
                  "질문 전체에 답이 되는지(complete)를 고르세요."]
    return "\n".join(parts)


def _as_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() == "true"
    return bool(v)


def parse_check(out: dict) -> dict:
    a = str(out.get("answer_in") or "").strip()
    a = a.upper() if a.upper() in LABELS and len(a) == 1 else "none"
    return {"reason": str(out.get("reason") or ""), "answer_in": a,
            "complete": a != "none" and _as_bool(out.get("complete"))}


def flag_categories(chk: dict) -> list[str]:
    """[] = 통과. "none"(답 없음) / "incomplete"(답이 일부만) / "below"(답이 2~5위에만)."""
    if chk["answer_in"] == "none":
        return ["none"]
    cats = [] if chk["complete"] else ["incomplete"]
    if chk["answer_in"] != "A":
        cats.append("below")
    return cats


def _path(key_parts: list[str], system: str, user: str, model: str, cache_dir: Path) -> Path:
    key = hashlib.sha256("\x00".join([model, *key_parts, system, user]).encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{key[:40]}.json"


def check_cached(question: str, contexts: list[str], model: str = OPUS, cache_dir: Path = ANSWERABLE_CACHE) -> bool:
    return _path(check_key(question, contexts), CHECK_SYSTEM, check_prompt(question, contexts), model,
                 cache_dir).exists()


def check(question: str, contexts: list[str], model: str = OPUS, *, cache_dir: Path = ANSWERABLE_CACHE) -> dict:
    out, meta = retrieve_v2._cached_call(cache_dir, check_key(question, contexts), CHECK_SYSTEM,
                                         check_prompt(question, contexts), model, CHECK_SCHEMA)
    ledger().append({"kind": "llm_answerable", "model": model, **meta})
    return {**parse_check(out), **meta}


def check_est_usd(question: str, contexts: list[str]) -> float:
    return len(CHECK_SYSTEM + check_prompt(question, contexts)) * USD_IN_PER_CHAR + USD_OUT * 0.6


# ---------- 3. 넓은 후보 ----------

@dataclass
class Cand:
    cid: str
    text: str
    source: str  # current / bm25 / patch / window
    ref: str  # ctx<k> / 청크 id / 패치 id / p<쪽>:<시작>
    rank: int | None = None  # current: 옛 순위(0-based)


def finalize(text: str) -> str:
    """제출할 모양: html.unescape → 마크다운 걷기 → 앞뒤 공백 정리 → 500자."""
    return strip_md(html.unescape(text)).strip()[:LIMIT]


def page_windows(text: str, size: int = WIN_SIZE, step: int = WIN_STEP, snap: int = 100) -> list[str]:
    """step 간격 시작점(앞 snap자 안에 줄 머리가 있으면 그 줄 머리로 당김)에서 size자 창."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    heads = [0] + [m.end() for m in re.finditer(r"\n", text)]
    out: list[str] = []
    seen: set[int] = set()
    pos = 0
    while True:
        s = max((h for h in heads if pos - snap <= h <= pos), default=pos)
        if s not in seen:
            seen.add(s)
            w = text[s:s + size].strip()
            if w:
                out.append(w)
        if s + size >= len(text):
            break
        pos += step
    return out


def dedupe(cands: list[Cand], threshold: float = DUP) -> list[Cand]:
    """앞선 후보가 이미 내용을 담고 있으면(coverage(x, 앞선 것) >= threshold) 뺀다. 순서 유지."""
    kept: list[Cand] = []
    for c in cands:
        if not c.text.strip():
            continue
        if any(c.text == k.text or coverage(c.text, k.text) >= threshold for k in kept):
            continue
        kept.append(c)
    return kept


def shown_order(cands: list[Cand], seed: int) -> list[Cand]:
    return permute(cands, seed) if seed else list(cands)


# ---------- 3. 넓은 재검색 고르기 ----------

PICK_SYSTEM = """당신은 한국 보험 약관(치아보험 주계약·특약, 별표, 장해분류표 등) 검색 결과에서 답이 적힌 문단을 찾는 평가자입니다.
질문과 후보 문단들(id와 전문)을 보고, 질문에 대한 완전한 답을 글자 그대로 담고 있는 문단 하나를 고르세요.
- 글자 그대로 판단합니다. 주제만 같고 질문이 묻는 숫자·기간·비율·금액·조건·분류가 적혀 있지 않은 문단은 답이 아닙니다.
- 질문이 여러 부분을 물으면 그 모두가 한 문단에 적혀 있는 것을 고르세요. 그런 문단이 없으면 가장 많이 담은
  문단을 고르되, 핵심 숫자·조건이 빠져 있다면 "none"을 고르세요.
- 질문이 특정 특약을 말하면 그 특약의 문단만 고르세요.
- 같은 내용의 문단이 여러 개면 답 문장이 잘리지 않고 온전히 들어 있는 것을 고르세요.
- 먼저 reason에 근거를 짧게 쓰고, pick_id에 후보 id 하나(또는 "none")를 쓰세요."""

PICK_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "pick_id": {"type": "string"}},
    "required": ["reason", "pick_id"],
}


def pick_key(question: str, shown: list[Cand], seed: int) -> list[str]:
    return ["llm_answer_pick", f"seed={seed}", question, *[_sha(c.text) for c in shown]]


def pick_prompt(question: str, shown: list[Cand]) -> str:
    parts = [f"질문: {question}", "", f"후보 문단 {len(shown)}개:"]
    for c in shown:
        parts += ["", f"<passage id=\"{c.cid}\">\n{c.text}\n</passage>"]
    parts += ["", "reason을 먼저 쓰고, 질문의 완전한 답을 글자 그대로 담은 문단 id 하나(없으면 \"none\")를 pick_id에 쓰세요."]
    return "\n".join(parts)


def parse_pick(out: dict, valid: set[str]) -> str | None:
    p = out.get("pick_id")
    p = p.strip() if isinstance(p, str) else ""
    return p if p in valid else None


def pick_cached(question: str, cands: list[Cand], seed: int, model: str = OPUS,
                cache_dir: Path = ANSWERABLE_CACHE) -> bool:
    shown = shown_order(cands, seed)
    return _path(pick_key(question, shown, seed), PICK_SYSTEM, pick_prompt(question, shown), model, cache_dir).exists()


def pick(question: str, cands: list[Cand], seed: int, model: str = OPUS, *,
         cache_dir: Path = ANSWERABLE_CACHE) -> dict:
    shown = shown_order(cands, seed)
    out, meta = retrieve_v2._cached_call(cache_dir, pick_key(question, shown, seed), PICK_SYSTEM,
                                         pick_prompt(question, shown), model, PICK_SCHEMA)
    ledger().append({"kind": "llm_answer_pick", "model": model, "seed": seed, **meta})
    return {"seed": seed, "pick": parse_pick(out, {c.cid for c in cands}), "raw_pick": out.get("pick_id"),
            "reason": str(out.get("reason") or ""), **meta}


def pick_est_usd(question: str, cands: list[Cand]) -> float:
    return len(PICK_SYSTEM + pick_prompt(question, cands)) * USD_IN_PER_CHAR + USD_OUT


# ---------- 결정 ----------

def same_passage(a: str, b: str, threshold: float = DUP) -> bool:
    return a == b or coverage(a, b) >= threshold or coverage(b, a) >= threshold


def agree(p1: str | None, p2: str | None, text: dict[str, str]) -> str | None:
    """두 번 모두 같은 문단(또는 근접 중복)을 골랐으면 첫 번째 것, 아니면 None."""
    if p1 is None or p2 is None:
        return None
    return p1 if p1 == p2 or same_passage(text[p1], text[p2]) else None


def is_rank1(pick_text: str, rank1: str, threshold: float = DUP) -> bool:
    """고른 문단이 옛 1위와 같거나 그 내용이 옛 1위에 이미 담겨 있으면 True."""
    return pick_text == rank1 or coverage(pick_text, rank1) >= threshold


def decide_picks(picks: list[str | None], text: dict[str, str], rank1: str) -> tuple[str, str | None]:
    """(결정, 받아들인 id). 두 번 모두 1위가 아닌 같은 문단(또는 근접 중복)을 골라야 accepted.
    어느 한 번이라도 아무것도 못 골랐거나 옛 1위(또는 그 내용)를 골랐으면 바꾸지 않는다."""
    p0 = picks[0] if picks else None
    if p0 is None:
        return "pick_none", None
    if is_rank1(text[p0], rank1):
        return "pick_is_rank1", None
    p1 = picks[1] if len(picks) > 1 else None
    if p1 is None or is_rank1(text[p1], rank1):
        return "runs_disagree", None
    a = agree(p0, p1, text)
    return ("accepted", a) if a is not None else ("runs_disagree", None)


def build_contexts(old: list[str], new: str, k: int = 5) -> list[str]:
    """[new, 옛 1위, 옛 2~위 순서] (같은 전문 중복 없이 k개)."""
    out = [new]
    for t in old:
        if len(out) >= k:
            break
        if t not in out:
            out.append(t)
    return out


def apply_decisions(base: dict, new_top: dict[str, str]) -> dict:
    """new_top: id -> 새 1위 전문. 다른 문항은 기준 문항 객체 그대로."""
    out = {"results": []}
    for row in base["results"]:
        if row["id"] in new_top:
            out["results"].append({**row, "contexts": build_contexts(row["contexts"], new_top[row["id"]])})
        else:
            out["results"].append(row)
    return out
