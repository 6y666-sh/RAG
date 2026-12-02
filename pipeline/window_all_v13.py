"""v13: v4 전체 처리(1위 = 답 문장 중심 원문 창)를 submission_v10_answerable.json 위에 얹는다.

- 기준: submission_v10_answerable.json. 문항마다 현재 1위 passage를 docling 청크로 되짚는다(청크 전문 또는
  html.unescape한 전문과 같으면 그 청크). 되짚을 수 없으면(이미 원문 창: v4/v9/v11 창) 그 문항은 그대로 둔다.
- 답 문장: answer_window.extract_quote(같은 Opus 호출·캐시). 1위가 v3와 같은 청크면 캐시를 그대로 쓰고, 바뀐
  문항만 새로 부른다. 위치를 못 찾거나 창을 못 만들면 그 문항은 v10 그대로.
- 창: answer_window.window_for_question(줄·항·호 경계, 항·표 행 머리까지 되짚기, 마크다운 제거, 특약 범위 안)
  뒤 html.unescape(500자 이하 유지).
- contexts: [창] + (옛 1위가 창의 근접 중복(어느 방향이든 >= 0.8)이 아니면 옛 1위) + 옛 2~5위 순서,
  같은 전문 없이 정확히 5개.
- 회귀 점검(러너): data/eval_v2.json 문항 중 순위가 나빠진 문항은 v10으로 되돌린다.
"""
from __future__ import annotations

import html
from pathlib import Path

from pipeline import answer_window as aw
from pipeline.chunk import Chunk
from pipeline.retrieve_v3 import DUP_THRESHOLD, body
from pipeline.score import PASSAGE_CHARS, coverage

MATERIAL_CHANGE = 0.9


def chunk_lookup(chunks: list[Chunk]) -> dict[str, str]:
    """전문(그대로 또는 html.unescape) -> chunk_id."""
    out: dict[str, str] = {}
    for c in chunks:
        out.setdefault(c.text, c.chunk_id)
        out.setdefault(html.unescape(c.text), c.chunk_id)
    return out


def text_dup(window: str, old: str, threshold: float = DUP_THRESHOLD) -> bool:
    b = body(old)
    return coverage(b, window) >= threshold or coverage(window, b) >= threshold


def window_contexts(window: str, old: list[str], k: int = 5, threshold: float = DUP_THRESHOLD,
                    extra: list[str] | None = None) -> tuple[list[str], bool]:
    """([창, (옛 1위), 옛 2~5위 …] 중 같은 전문 없이 k개, 옛 1위를 2위로 남겼는지). 창이 옛 문맥과 같아 k개가
    안 되면 extra(v3 후보 순서의 청크 전문) 순서로 채운다."""
    out = [window]
    kept = not text_dup(window, old[0], threshold)
    for i, t in enumerate(old):
        if len(out) >= k:
            break
        if i == 0 and not kept:
            continue
        if t not in out:
            out.append(t)
    for t in extra or []:
        if len(out) >= k:
            break
        if t not in out and not (t == old[0] and not kept):
            out.append(t)
    return out, kept


def finalize_window(w: str, max_chars: int = PASSAGE_CHARS) -> str:
    return html.unescape(w)[:max_chars].rstrip()


def question_record(item: dict, contract: str | None, lookup: dict[str, str], by_id: dict[str, Chunk],
                    chunks: list[Chunk], doc: aw.Document, quote_fn=aw.extract_quote,
                    extra: list[str] | None = None) -> dict:
    """item: v10 결과 {"id", "question", "contexts"}. 결과 기록(contexts 포함, 바뀌지 않으면 v10 그대로)."""
    old = list(item["contexts"])
    rec = {"id": item["id"], "question": item["question"], "contract": contract, "old_contexts": old,
           "contexts": old, "status": "", "rank1_id": None, "quote": None, "window": None,
           "kept_old_rank1": None, "cov_win_by_old": None, "changed": False}
    cid = lookup.get(old[0])
    if cid is None:
        rec["status"] = "already_window"
        return rec
    r1 = by_id[cid]
    rec["rank1_id"] = cid
    prev, nxt = aw.neighbours(chunks, cid)
    q = quote_fn(item["question"], r1, prev, nxt)
    rec["quote"] = q["quote"]
    out = aw.window_for_question(doc, q["quote"], r1, prev=prev, nxt=nxt, rider=contract)
    rec["status"] = out["status"]
    if out["status"] != "ok":
        return rec
    w = finalize_window(out["window"])
    if not w or not aw.loose_normalize(q["quote"]) or \
            aw.loose_normalize(html.unescape(doc.text[out["quote_start"]:out["quote_end"]])) not in aw.loose_normalize(w):
        rec["status"] = "unescape_fit"
        return rec
    ctx, kept = window_contexts(w, old, extra=extra)
    rec.update(window=w, contexts=ctx, kept_old_rank1=kept,
               cov_win_by_old=round(coverage(w, old[0]), 4),
               cov_quote_old=round(coverage(q["quote"], old[0][:PASSAGE_CHARS]), 4),
               cov_quote_win=round(coverage(q["quote"], w), 4))
    rec["changed"] = rec["cov_win_by_old"] < MATERIAL_CHANGE
    return rec


def revert(rec: dict, reason: str) -> None:
    rec["contexts"] = rec["old_contexts"]
    rec["reverted"] = reason
