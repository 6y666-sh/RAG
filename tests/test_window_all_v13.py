# tests/test_window_all_v13.py — v13: v10 위 전체 창 처리(창 1위, 옛 1위 2위, 그대로 두는 경우)
from pipeline import window_all_v13 as w13
from pipeline.answer_window import Document
from pipeline.chunk import Chunk


def _c(cid, body, page=1, contract=None):
    return Chunk(cid, f"[{contract or '주계약'}] 제1조(목적)\n{body}", page, contract, "", "")


P1 = ("① 회사는 피보험자가 충전치료를 받은 경우 보험금을 지급합니다.\n"
      "② 면책기간은 &lt;부표1&gt;에 따라 보험금을 지급하지 않는 기간을 말합니다.")


def _setup():
    doc = Document([(1, P1), (2, "다음 쪽 본문입니다. " * 20)], {1: "주계약", 2: "주계약"})
    chunks = [_c("k0", "① 회사는 피보험자가 충전치료를 받은 경우"), _c("k1", "다른 조항 본문", page=2)]
    by_id = {c.chunk_id: c for c in chunks}
    return doc, chunks, by_id, w13.chunk_lookup(chunks)


def _item(ctx0):
    return {"id": "q1", "question": "질문", "contexts": [ctx0, "둘째 문단", "셋째 문단", "넷째 문단", "다섯째 문단"]}


def _quote(text):
    return lambda *a, **k: {"quote": text, "source_ids": [], "answer_in_rank1": True}


def test_window_rank1_old_rank1_kept_at_rank2_and_unescaped():
    doc, chunks, by_id, lookup = _setup()
    it = _item(chunks[0].text)
    rec = w13.question_record(it, None, lookup, by_id, chunks, doc,
                              quote_fn=_quote("면책기간은 &lt;부표1&gt;에 따라 보험금을 지급하지 않는 기간을 말합니다"))
    assert rec["status"] == "ok" and rec["kept_old_rank1"]
    ctx = rec["contexts"]
    assert ctx[0] == rec["window"] and "<부표1>" in ctx[0] and "&lt;" not in ctx[0] and len(ctx[0]) <= 500
    assert ctx[1:] == it["contexts"][:4] and len(set(ctx)) == 5


def test_old_rank1_dropped_when_near_duplicate():
    ctx, kept = w13.window_contexts("회사는 피보험자가 충전치료를 받은 경우 보험금을 지급합니다",
                                    ["[주계약] 제1조(목적)\n회사는 피보험자가 충전치료를 받은 경우 보험금을 지급합니다",
                                     "b", "c", "d", "e"])
    assert not kept and ctx[1:] == ["b", "c", "d", "e"]


def test_raw_window_rank1_and_not_found_keep_v10_unchanged():
    doc, chunks, by_id, lookup = _setup()
    it = _item("이미 원문 창인 passage")
    rec = w13.question_record(it, None, lookup, by_id, chunks, doc, quote_fn=_quote("x"))
    assert rec["status"] == "already_window" and rec["contexts"] == it["contexts"]
    it2 = _item(chunks[0].text)
    rec2 = w13.question_record(it2, None, lookup, by_id, chunks, doc, quote_fn=_quote("약관에 없는 의역"))
    assert rec2["status"] == "not_found" and rec2["contexts"] == it2["contexts"]


def test_rider_window_stays_inside_rider_pages():
    doc = Document([(1, "주계약 본문입니다. " * 30), (2, "① 특약 정답 문장입니다.\n" + "특약 계속. " * 10),
                    (3, "다른특약 본문입니다. " * 30)], {1: "주계약", 2: "치아특약(무배당)", 3: "다른특약(무배당)"})
    chunks = [_c("k0", "① 특약 정답 문장입니다.", page=2, contract="치아특약(무배당)")]
    by_id = {"k0": chunks[0]}
    rec = w13.question_record(_item(chunks[0].text), "치아특약", w13.chunk_lookup(chunks), by_id, chunks, doc,
                              quote_fn=_quote("특약 정답 문장입니다"))
    assert rec["status"] == "ok" and "주계약" not in rec["window"] and "다른특약" not in rec["window"]


def test_revert_restores_v10():
    rec = {"contexts": ["a"], "old_contexts": ["b"]}
    w13.revert(rec, "x")
    assert rec["contexts"] == ["b"] and rec["reverted"] == "x"


def test_refill_when_window_equals_an_old_context():
    old = ["옛 1위 문단 내용입니다", "b 내용", "c 내용", "d 내용", "창 그대로의 문단입니다"]
    ctx, kept = w13.window_contexts("창 그대로의 문단입니다", old, extra=["옛 1위 문단 내용입니다", "b 내용", "f 내용"])
    assert kept and ctx == ["창 그대로의 문단입니다", "옛 1위 문단 내용입니다", "b 내용", "c 내용", "d 내용"]
    ctx2, _ = w13.window_contexts("창", ["[x] y\n창", "창"], extra=["e1", "e2", "e3", "e4"])
    assert len(ctx2) == 5 and len(set(ctx2)) == 5 and ctx2[0] == "창"
