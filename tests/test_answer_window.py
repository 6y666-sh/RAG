# tests/test_answer_window.py — v4: 답 문장 위치 찾기, 답 중심 창, 2~5위 중복 제거, selection_v4 제출 경로
import json

import pytest

from pipeline import answer_window as aw
from pipeline import make_submission, retrieve_v2
from pipeline.answer_window import (
    Document,
    dedup_ranks,
    extract_quote,
    locate_quote,
    make_window,
    norm_map,
    strip_markup,
    window_for_question,
)
from pipeline.chunk import Chunk
from pipeline.score import _normalize, coverage


def _c(cid, body, page=1, contract=None, header=None):
    head = header or f"[{contract or '주계약'}] 제1조(목적)"
    return Chunk(cid, f"{head}\n{body}", page, contract, "", "")


# ---------- 정규화 매핑 · 위치 찾기 ----------

def test_norm_map_matches_score_normalization_and_maps_back():
    raw = "- ① 회사는  “보험금”을\n지급합니다."
    norm, idx = norm_map(raw)
    assert norm == _normalize(raw)
    assert len(idx) == len(norm)
    for k, i in enumerate(idx):
        assert norm[k] in _normalize(raw[i])
    assert idx == sorted(idx)


def test_locate_quote_maps_normalized_match_to_raw_offsets_despite_spacing_and_punct():
    raw = "제3조(보험금의 지급사유)\n- ⑰ 최초계약의 계약일부터 2년 미만에 지급사유가 발생하였을 때에는\n해당 보험금의 50%를 지급합니다. 다만, 재해는 제외합니다."
    quote = "2년미만에 지급사유가 발생하였을 때에는 해당 보험금의 50% 를 지급합니다"
    span = locate_quote(raw, quote)
    assert span is not None
    s, e = span
    assert raw[s:e].startswith("2년 미만")
    assert raw[s:e].endswith("지급합니다")
    assert _normalize(raw[s:e]) == _normalize(quote)


def test_locate_quote_picks_occurrence_nearest_anchor_within_region():
    para = "보험금의 50%를 지급합니다."
    raw = f"A계약 {para}\n" + "가" * 300 + f"\nB계약 {para}\n" + "나" * 300 + f"\nC계약 {para}"
    b = raw.index("B계약")
    c = raw.index("C계약")
    s, _ = locate_quote(raw, para, anchor=b)
    assert s == b + len("B계약 ")
    s2, _ = locate_quote(raw, para, region=(c, len(raw)))
    assert s2 == c + len("C계약 ")
    assert locate_quote(raw, "없는 문장입니다") is None


# ---------- 창 ----------

LONG_BEFORE = "가나다라마바사아자차카타파하 " * 20  # 300자, 문장 끝 없음


def test_window_contains_quote_is_short_and_starts_at_line_boundary():
    raw = (LONG_BEFORE + "\n- ② 회사는 다음 중 어느 하나에 해당하는 경우 보험금을 지급하지 않습니다. "
           "피보험자가 고의로 자신을 해친 경우에는 지급하지 않습니다.\n" + "기타 문장입니다. " * 80)
    quote = "피보험자가 고의로 자신을 해친 경우에는 지급하지 않습니다"
    s, e = locate_quote(raw, quote)
    w = make_window(raw, s, e)
    assert w is not None and len(w) <= 500
    assert _normalize(quote) in _normalize(w)
    assert w.startswith("② 회사는")  # 줄 머리(항 표시)에서 시작, 목록 기호 제거


def test_window_starts_at_sentence_end_when_no_line_boundary():
    raw = (LONG_BEFORE * 2 + "앞 문장은 여기서 끝납니다. 회사는 보험료를 돌려드립니다. 계약자가 청약을 철회한 경우 "
           "회사는 보험료를 3일 이내에 돌려드립니다." + " 뒤 문장입니다." * 80)
    quote = "계약자가 청약을 철회한 경우 회사는 보험료를 3일 이내에 돌려드립니다"
    s, e = locate_quote(raw, quote)
    w = make_window(raw, s, e)
    assert w.startswith("계약자가 청약을") or w.startswith("회사는 보험료를 돌려드립니다")
    assert _normalize(quote) in _normalize(w) and len(w) <= 500


def test_window_never_starts_inside_a_word_without_boundary():
    words = " ".join(f"단어{i:03d}" for i in range(120))  # 문장 끝·줄 머리 없음
    raw = words + " 정답이 되는 핵심 문장 바로 여기 있음 " + words
    s, e = locate_quote(raw, "정답이 되는 핵심 문장 바로 여기 있음")
    w = make_window(raw, s, e)
    assert w.split()[0].startswith("단어")  # 단어 중간이 아니라 단어 머리
    assert len(w.split()[0]) == len("단어000")
    assert _normalize("정답이 되는 핵심 문장") in _normalize(w)
    start = raw.index(w.split()[0] + " " + w.split()[1])
    assert 0 < s - start <= 150


def test_locate_quote_ignores_table_pipes_from_chunk_rows():
    raw = "| 구분 | 보장한도 |\n|---|---|\n| 임플란트 | 연간 3개 |"
    s, e = locate_quote(raw, "임플란트 연간 3개")
    assert raw[s:e] == "임플란트 | 연간 3개"


def test_window_reaches_back_to_start_of_long_clause_when_quote_fits():
    clause = "③ " + "회사가 약관을 전달하지 않은 때 " * 14 + "계약자는 3개월 이내에 계약을 취소할 수 있습니다."
    raw = "앞 줄입니다.\n" + clause + "\n④ 다음 항입니다. " + "뒤 본문 " * 80
    quote = "계약자는 3개월 이내에 계약을 취소할 수 있습니다"
    s, e = locate_quote(raw, quote)
    assert s - raw.index("③") > 150
    w = make_window(raw, s, e)
    assert w.startswith("③ 회사가") and _normalize(quote) in _normalize(w) and len(w) <= 500


def test_window_far_boundary_not_used_when_quote_would_not_fit():
    raw = "\n" + "가나다라 " * 60 + "정답문장 " * 70  # 줄 머리가 300자 앞, 인용 약 350자
    quote = ("정답문장 " * 70).strip()
    s, e = locate_quote(raw, quote)
    w = make_window(raw, s, e)
    assert aw.window_span(raw, s, e)[1] > 1  # 줄 머리(1)까지 가면 인용이 500자를 넘으므로 쓰지 않음
    assert _normalize(quote) in _normalize(w) and len(w) <= 500


def test_window_strips_markdown_and_trims_to_500():
    raw = "## 제목\n| 구분 | **보장한도** |\n|---|---|\n| 임플란트 | 연간 3개 |\n" + "본문 문장입니다. " * 100
    s, e = locate_quote(raw, "임플란트 연간 3개")
    w = make_window(raw, s, e)
    assert "#" not in w and "|" not in w and "**" not in w and "---" not in w
    assert len(w) <= 500 and _normalize("임플란트연간3개") in _normalize(w)
    assert strip_markup("- ① **가**  |  나 |") == "① 가 나"


def test_window_fits_quote_even_if_boundary_far_back():
    raw = "\n" + "가나다 " * 37 + "끝. " + "정답문장 " * 78  # 정답이 약 390자
    quote = ("정답문장 " * 78).strip()
    s, e = locate_quote(raw, quote)
    w = make_window(raw, s, e)
    assert w is not None and len(w) <= 500 and _normalize(quote) in _normalize(w)


def test_window_respects_bounds():
    raw = "다른 특약 본문입니다.\n" * 20 + "<<B>>\n① 이 특약의 정답 문장입니다.\n" + "이 특약 뒤 본문입니다. " * 40
    lo = raw.index("<<B>>") + len("<<B>>\n")
    s, e = locate_quote(raw, "이 특약의 정답 문장입니다")
    w = make_window(raw, s, e, lo=lo, hi=lo + 120)
    assert "다른 특약" not in w
    assert len(w) <= 120 and w.startswith("① 이 특약")


# ---------- 문서 · 특약 경계 ----------

def _doc():
    pages = [(1, "주계약 본문입니다.\n① 보험금의 50%를 지급합니다."),
             (2, "주계약 둘째 쪽입니다. " * 30),
             (3, "치아특약 본문입니다.\n① 보험금의 50%를 지급합니다.\n" + "치아특약 계속입니다. " * 30),
             (4, "치아특약 둘째 쪽입니다. " * 30),
             (5, "임플란트특약 본문입니다. " * 30 + "\n① 보험금의 50%를 지급합니다.")]
    pc = {1: "주계약", 2: "주계약", 3: "치아특약(무배당)", 4: "치아특약(무배당)", 5: "임플란트특약(무배당)"}
    return Document(pages, pc)


def test_rider_window_never_crosses_into_another_contract():
    doc = _doc()
    r1 = _c("d-3", "① 보험금의 50%를 지급합니다.", page=3, contract="치아특약(무배당)")
    out = window_for_question(doc, "보험금의 50%를 지급합니다", r1, prev=None, nxt=None, rider="치아특약")
    assert out["status"] == "ok"
    w = out["window"]
    assert "주계약" not in w and "임플란트특약" not in w
    lo, hi = doc.page_range([3, 4])
    assert lo <= out["start"] and out["end"] <= hi
    # 같은 문장이 다른 계약에도 있지만 rank-1 쪽(3쪽)의 것을 쓴다
    assert doc.page_at(out["quote_start"]) == 3


def test_rider_window_not_found_inside_rider_falls_back():
    doc = _doc()
    r1 = _c("d-5", "임플란트특약 본문입니다.", page=5, contract="임플란트특약(무배당)")
    out = window_for_question(doc, "주계약 본문입니다", r1, prev=None, nxt=None, rider="임플란트특약")
    assert out["status"] == "not_found" and out["window"] is None


def test_quote_not_found_falls_back_to_v3_chunk():
    doc = _doc()
    r1 = _c("d-1", "주계약 본문입니다.", page=1)
    out = window_for_question(doc, "약관에 없는 의역 문장", r1, prev=None, nxt=None, rider=None)
    assert out["status"] == "not_found" and out["window"] is None
    ctx = aw.contexts_for(out, [r1, _c("x2", "둘"), _c("x3", "셋"), _c("x4", "넷"), _c("x5", "다섯")], [])
    assert ctx == [r1.text, *[f"[주계약] 제1조(목적)\n{b}" for b in ("둘", "셋", "넷", "다섯")]]


def test_empty_quote_falls_back():
    doc = _doc()
    r1 = _c("d-1", "주계약 본문입니다.", page=1)
    assert window_for_question(doc, "  ", r1, prev=None, nxt=None, rider=None)["status"] == "empty_quote"


# ---------- 2~5위 ----------

def test_dedup_ranks_keeps_order_and_drops_near_duplicates_of_window():
    window = "회사는 피보험자가 치아우식증으로 충전치료를 받은 경우 보험금을 지급합니다"
    v3 = [_c("r1", "옛 1위"),
          _c("r2", "계약자는 청약할 때 사실대로 알려야 합니다"),
          _c("r3", window),  # 창의 근접 중복 → 제외
          _c("r4", "보험료 납입이 연체되는 경우 납입최고 기간을 정합니다"),
          _c("r5", "계약이 해지된 경우 해지환급금을 지급합니다")]
    extra = [_c("r6", "고의로 자신을 해친 경우에는 지급하지 않습니다"), _c("r7", "청구서류 접수 후 3영업일")]
    out = dedup_ranks(window, v3, extra)
    assert [c.chunk_id for c in out] == ["r2", "r4", "r5", "r6"]


def test_dedup_ranks_window_inside_chunk_counts_as_duplicate():
    window = "충전치료를 받은 경우 보험금을 지급합니다"
    v3 = [_c("r1", "옛 1위"), _c("r2", "회사는 피보험자가 치아우식증으로 " + window + " 다만 예외가 있습니다"),
          _c("r3", "계약자는 청약할 때 사실대로 알려야 합니다"), _c("r4", "보험료 납입이 연체되면 최고합니다"),
          _c("r5", "계약이 해지되면 해지환급금을 드립니다")]
    out = dedup_ranks(window, v3, [_c("r6", "고의로 자신을 해친 경우는 제외합니다")])
    assert [c.chunk_id for c in out] == ["r3", "r4", "r5", "r6"]


def test_dedup_ranks_refills_with_skipped_when_short():
    window = "같은 문장입니다 반복"
    v3 = [_c("r1", "옛"), _c("r2", window), _c("r3", window + " 끝"), _c("r4", "다른 내용 하나"),
          _c("r5", "다른 내용 둘")]
    out = dedup_ranks(window, v3, [])
    assert [c.chunk_id for c in out] == ["r4", "r5", "r2", "r3"]


def test_contexts_for_window_are_distinct_and_valid():
    window = "새 창 본문입니다"
    v3 = [_c(f"r{i}", f"문단 {i} 내용") for i in range(1, 6)]
    out = {"status": "ok", "window": window}
    ctx = aw.contexts_for(out, v3, [])
    assert ctx[0] == window and ctx[1:] == [c.text for c in v3[1:]] and len(set(ctx)) == 5


# ---------- 답 문장 추출(LLM, 캐시) ----------

def test_extract_quote_prompt_has_neighbours_and_is_cached(tmp_path, monkeypatch):
    calls = []

    def fake(system, user, *, model, schema, **kw):
        calls.append((model, user, kw))
        return {"structured_output": {"quote": "정답", "source_ids": ["b"], "answer_in_rank1": True},
                "total_cost_usd": 0.02, "duration_ms": 5}

    monkeypatch.setattr(retrieve_v2, "call_claude", fake)
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})
    prev, r1, nxt = _c("a", "앞 문단"), _c("b", "정답 문단"), _c("c", "뒤 문단")
    out = extract_quote("질문?", r1, prev, nxt, cache_dir=tmp_path)
    assert out["quote"] == "정답" and out["answer_in_rank1"] is True
    assert extract_quote("질문?", r1, prev, nxt, cache_dir=tmp_path) == out and len(calls) == 1
    model, user, kw = calls[0]
    assert model == retrieve_v2.OPUS and kw.get("extra_args") == retrieve_v2.CLI_ISOLATION
    assert user.index('id="a"') < user.index('id="b"') < user.index('id="c"')
    assert "rank1" in user or "1위" in user
    extract_quote("질문?", r1, None, None, cache_dir=tmp_path)
    assert len(calls) == 2 and 'id="a"' not in calls[1][1]


def test_extract_quote_respects_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieve_v2, "call_claude", lambda *a, **k: pytest.fail("should not call"))
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 10.0, "init": True})
    monkeypatch.setattr(retrieve_v2, "SPEND_CAP_USD", 5.0)
    with pytest.raises(retrieve_v2.BudgetExceeded):
        extract_quote("질문?", _c("b", "x"), None, None, cache_dir=tmp_path)


def test_neighbours_same_contract_only():
    chunks = [_c("k0", "가", contract="A"), _c("k1", "나", contract="A"), _c("k2", "다", contract="B")]
    assert [x and x.chunk_id for x in aw.neighbours(chunks, "k1")] == ["k0", None]
    assert [x and x.chunk_id for x in aw.neighbours(chunks, "k0")] == [None, "k1"]


# ---------- selection_v4 제출 경로 ----------

def _w(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_build_submission_from_selection_v4(tmp_path, monkeypatch):
    seen = {}

    def fake_build(items, sel, log=None):
        seen["sel"], seen["q"] = sel, [it["question"] for it in items]
        return [{"id": it["id"], "question": it["question"],
                 "contexts": [f"{it['id']} 창", *[f"{it['id']} 문단 {j}" for j in range(4)]]} for it in items]

    monkeypatch.setattr(aw, "build_records", fake_build)
    tpl = _w(tmp_path / "t.json", {"results": [{"id": i, "question": f"질문 {i}", "contexts": []}
                                               for i in ("q001", "q002")]})
    sel = _w(tmp_path / "selection_v4.json", {"pipeline": "v4", "base_records": "results/v3_records.json"})
    out = tmp_path / "submission_v4.json"
    recs = make_submission.build_submission(tpl, str(out), selection_path=sel)
    assert seen["sel"]["pipeline"] == "v4" and seen["q"] == ["질문 q001", "질문 q002"]
    make_submission.validate_submission(str(out), tpl)
    got = json.loads(out.read_text(encoding="utf-8"))["results"]
    assert got[1]["contexts"][0] == "q002 창" and len(recs) == 2


# ---------- safe 변형 ----------

def _safe_fixture():
    p1 = ("① 회사는 피보험자가 충전치료를 받은 경우 보험금을 지급합니다.\n"
          "② 면책기간은 이 특약에 따라 보험금을 지급하지 않는 기간을 말합니다.")
    p2 = ("③ 특정신체부위는 회사가 지정한 부위를 말합니다.\n④ 특정질병은 회사가 지정한 질병을 말합니다.\n"
          + "기타 조항입니다. " * 30)
    doc = Document([(1, p1), (2, p2)], {1: "주계약", 2: "주계약"})
    chunks = [_c("k0", p1, page=1), _c("k1", p2[:60], page=2),
              _c("k2", "계약자는 청약할 때 사실대로 알려야 합니다", page=2),
              _c("k3", "보험료 납입이 연체되면 납입최고를 합니다", page=2),
              _c("k4", "계약이 해지되면 해지환급금을 드립니다", page=2),
              _c("k5", "고의로 자신을 해친 경우는 제외합니다", page=2)]
    by_id = {c.chunk_id: c for c in chunks}
    base = {"final_ids": ["k0", "k2", "k3", "k4", "k5"], "contract": None, "bge_ids": ["k1"]}
    return doc, chunks, by_id, base


def test_safe_mode_non_rescue_contexts_are_byte_identical_to_v3():
    doc, chunks, by_id, base = _safe_fixture()
    q = {"quote": "회사는 피보험자가 충전치료를 받은 경우 보험금을 지급합니다", "source_ids": ["k0"],
         "answer_in_rank1": True}
    it = {"id": "q1", "question": "질문"}
    full = aw.question_record(it, base, chunks, by_id, doc, q)
    safe = aw.question_record(it, base, chunks, by_id, doc, q, mode="safe")
    assert not safe["rescue"] and full["contexts"][0] != by_id["k0"].text  # full 모드는 창으로 바꿈
    assert safe["contexts"] == [by_id[i].text for i in base["final_ids"]]


def test_safe_mode_rescue_puts_window_then_old_rank1_then_v3():
    doc, chunks, by_id, base = _safe_fixture()
    q = {"quote": "면책기간은 이 특약에 따라 보험금을 지급하지 않는 기간을 말합니다. ③ 특정신체부위는 회사가 지정한 "
                  "부위를 말합니다. ④ 특정질병은 회사가 지정한 질병을 말합니다.",
         "source_ids": ["k0", "k1"], "answer_in_rank1": True}
    by_id["k0"] = chunks[0] = _c("k0", "① 회사는 피보험자가 충전치료를 받은 경우 보험금을 지급합니다.\n② 면책기간은",
                                 page=1)
    rec = aw.question_record({"id": "q1", "question": "질문"}, base, chunks, by_id, doc, q, mode="safe")
    assert rec["rescue"]
    ctx = rec["contexts"]
    assert ctx[0] == rec["window"] and ctx[1] == by_id["k0"].text
    assert ctx[2:] == [by_id[i].text for i in ("k2", "k3", "k4")] and len(set(ctx)) == 5


def test_rescue_rules_threshold_parameter():
    assert aw.is_rescue(0.5, 0.8) and not aw.is_rescue(0.9, 1.0)
    plus = [(0.7, 0.7), (1.0, 0.95)]
    assert aw.is_rescue(0.9, 0.96, rules=plus) and not aw.is_rescue(0.9, 0.94, rules=plus)
    assert not aw.is_rescue(1.0, 1.0, rules=plus) and aw.is_rescue(0.5, 0.75, rules=plus)
    doc, chunks, by_id, base = _safe_fixture()
    q = {"quote": "회사는 피보험자가 충전치료를 받은 경우 보험금을 지급합니다", "source_ids": ["k0"],
         "answer_in_rank1": True}
    rec = aw.question_record({"id": "q1", "question": "질문"}, base, chunks, by_id, doc, q, mode="safe",
                             rescue_rules=[(1.01, 0.95)])
    assert rec["rescue"] and rec["contexts"][0] == rec["window"]
