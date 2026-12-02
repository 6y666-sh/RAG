"""v4 경계 진단: 답 단위(인용을 담은 항·호·문장·표 행)가 v3 1위 청크 밖으로 나가는 문항을 찾는다.

- 답 단위: docling 문서에서 인용 구간을 감싸는 구조 단위로 넓힌다. 시작 = 인용 앞 가장 가까운 구조 경계(줄 머리,
  항 ①…, 호 "1."), 끝 = 인용 뒤 첫 줄 끝 또는 다음 구조 경계. 마크다운을 걷어낸 뒤 450자를 넘으면 인용을 담은
  문장들(문장 끝 "다." 등)로 줄이고, 그래도 넘으면 인용을 가운데 두고 450자로 자른다. 특약을 말하는 질문은
  그 특약 쪽 범위 안에서만 넓힌다.
- 후보: coverage(답 단위, v3 1위 청크 앞 500자) < 0.85.
- 후보만 claude-opus-5-5에 묻는다(캐시 data/cache/llm_boundary/, retrieve_v2._cached_call, CLI_ISOLATION):
  질문에 답하려면 옛 청크 밖의 글이 필요한가? needs_outside + why.
- 적용: needs_outside=true 이고 창이 있는 후보를 safe 변형의 구제 집합에 더한다.
"""
from __future__ import annotations

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from pipeline import retrieve_v2
from pipeline.answer_window import Document, _is_sent_start, _is_struct, strip_markup
from pipeline.retrieve_v2 import OPUS, ledger
from pipeline.score import PASSAGE_CHARS, coverage

BOUNDARY_CACHE = retrieve_v2.CACHE / "llm_boundary"
UNIT_CAP = 450
UNIT_THRESHOLD = 0.85
SCAN = 3000
EST_JUDGE_USD = 0.05
_SENT_END_AT = re.compile(r"[.?!][)\]」』”’]*(?=\s|$)")


def answer_unit(text: str, qs: int, qe: int, lo: int = 0, hi: int | None = None, cap: int = UNIT_CAP) -> str:
    """인용 [qs, qe)를 감싸는 구조 단위(마크다운 제거, cap자 이하)."""
    hi = len(text) if hi is None else hi
    s = qs
    while s > max(lo, qs - SCAN) and not _is_struct(text, s, lo):
        s -= 1
    e = qe
    while e < min(hi, qe + SCAN) and text[e] != "\n" and not (e > qe and _is_struct(text, e, lo)):
        e += 1
    unit = strip_markup(text[s:e])
    if len(unit) <= cap:
        return unit
    # 인용을 담은 문장들로 줄이기
    s2 = max([p for p in range(s, qs + 1) if _is_sent_start(text, p, lo)], default=s)
    m = _SENT_END_AT.search(text, qe - 1 if qe > 0 else 0, e)
    e2 = m.end() if m else e
    unit = strip_markup(text[s2:e2])
    if len(unit) <= cap:
        return unit
    q = strip_markup(text[qs:qe])
    if len(q) >= cap:
        return q[:cap]
    room = cap - len(q)
    before = strip_markup(text[s2:qs])
    after = strip_markup(text[qe:e2])
    b = before[-(room // 2):] if room // 2 else ""
    a = after[:room - len(b)]
    return (b + q + a)[:cap]


JUDGE_SYSTEM = """당신은 한국 보험 약관 검색 결과를 점검하는 평가자입니다. 질문, 질문에 답하는 약관 원문 단위(답 단위),
그리고 검색 1위 문단(옛 청크)을 받습니다. 질문에 온전히 답하려면 옛 청크에 없는 글(옛 청크 경계 밖의 문장·항·표 행
일부)이 꼭 필요한지 판단하세요.
- needs_outside=true: 답의 핵심 내용(조건, 숫자, 기간, 정의, 나열 항목 등)의 일부가 옛 청크에 없고 답 단위에만 있음.
- needs_outside=false: 옛 청크만으로도 질문에 온전히 답할 수 있음(답 단위의 나머지는 부수적이거나 옛 청크에 이미 있음).
- why: 한두 문장으로 근거(옛 청크에 빠진 내용이 무엇인지)."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"needs_outside": {"type": "boolean"}, "why": {"type": "string"}},
    "required": ["needs_outside", "why"],
}


def judge_prompt(question: str, unit: str, old: str) -> str:
    return "\n".join([f"질문: {question}", "", "<answer_unit>", unit, "</answer_unit>", "",
                      "<old_chunk>", old, "</old_chunk>", "",
                      "질문에 답하려면 옛 청크 밖의 글이 필요합니까?"])


def _key(question: str, unit: str, old: str) -> list[str]:
    return ["llm_boundary", question, hashlib.sha256((unit + "\x00" + old).encode("utf-8")).hexdigest()[:16]]


def is_judge_cached(question: str, unit: str, old: str, *, model: str = OPUS,
                    cache_dir: Path = BOUNDARY_CACHE) -> bool:
    key = hashlib.sha256("\x00".join([model, *_key(question, unit, old), JUDGE_SYSTEM,
                                      judge_prompt(question, unit, old)]).encode("utf-8")).hexdigest()
    return (Path(cache_dir) / f"{key[:40]}.json").exists()


def judge(question: str, unit: str, old: str, *, model: str = OPUS, cache_dir: Path = BOUNDARY_CACHE) -> dict:
    out, meta = retrieve_v2._cached_call(cache_dir, _key(question, unit, old), JUDGE_SYSTEM,
                                         judge_prompt(question, unit, old), model, JUDGE_SCHEMA)
    ledger().append({"kind": "llm_boundary", "model": model, **meta})
    return {"needs_outside": bool(out.get("needs_outside")), "why": str(out.get("why") or "")}


def unit_bounds(doc: Document, rec: dict, page: int) -> tuple[int, int]:
    if rec.get("contract"):
        run = doc.contract_run(page, rec["contract"])
        if run:
            return doc.page_range(run)
    return 0, len(doc.text)


def annotate(recs: list[dict], doc: Document, text_of: dict[str, str], page_of: dict[str, int], cfg: dict,
             log: Callable[[str], None], workers: int = 6) -> list[dict]:
    """각 기록에 answer_unit, cov_unit_old, cov_unit_win, boundary_candidate, boundary_verdict를 단다."""
    thr = float(cfg.get("threshold", UNIT_THRESHOLD))
    model = cfg.get("model", OPUS)
    cap = int(cfg.get("cap", UNIT_CAP))
    for r in recs:
        r.update(answer_unit=None, cov_unit_old=None, cov_unit_win=None, boundary_candidate=False,
                 boundary_verdict=None)
        if r["status"] != "ok" and r.get("quote_start") is None:
            continue
        old = text_of[r["v3_ids"][0]]
        lo, hi = unit_bounds(doc, r, page_of[r["v3_ids"][0]])
        unit = answer_unit(doc.text, r["quote_start"], r["quote_end"], lo, hi, cap)
        r["answer_unit"] = unit
        r["cov_unit_old"] = round(coverage(unit, old[:PASSAGE_CHARS]), 4)
        if r.get("window"):
            r["cov_unit_win"] = round(coverage(unit, r["window"][:PASSAGE_CHARS]), 4)
        r["boundary_candidate"] = r["cov_unit_old"] < thr
    cands = [r for r in recs if r["boundary_candidate"]]
    jobs = [(r["question"], r["answer_unit"], text_of[r["v3_ids"][0]]) for r in cands]
    todo = [j for j in jobs if not is_judge_cached(*j, model=model)]
    est = EST_JUDGE_USD * len(todo)
    log(f"[boundary] candidates {len(cands)} (cov(unit, old) < {thr}); judge calls {len(todo)} uncached, "
        f"est ${est:.2f}; spent {retrieve_v2.spent_usd():.2f} / cap {retrieve_v2.SPEND_CAP_USD:.2f}")
    if todo and retrieve_v2.spent_usd() + est > retrieve_v2.SPEND_CAP_USD:
        raise retrieve_v2.BudgetExceeded(f"boundary judge would exceed cap {retrieve_v2.SPEND_CAP_USD:.2f}")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: judge(*j, model=model), todo))
    for r, j in zip(cands, jobs):
        r["boundary_verdict"] = judge(*j, model=model)
    return recs
