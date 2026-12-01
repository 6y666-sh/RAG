# tests/test_evalset.py
from pipeline.evalset import sample_questions, split_tune_val

def _qs(n):
    return [{"id": f"q{i:03d}", "question": "q", "contract": f"특약{i%5}"} for i in range(n)]

def test_sample_size_and_determinism():
    a = sample_questions(_qs(250), n=80, seed=0)
    b = sample_questions(_qs(250), n=80, seed=0)
    assert len(a) == 80 and [x["id"] for x in a] == [x["id"] for x in b]

def test_split_covers_all_contracts_on_both_sides():
    items = [{"id": f"q{i}", "contract": f"특약{i%5}"} for i in range(80)]
    s = split_tune_val(items)
    assert {x["contract"] for x in s["tune"]} == {x["contract"] for x in s["val"]}
    assert len(s["tune"]) + len(s["val"]) == 80


# ---------- 추가 테스트: question_contract, 층화 최소 2개, 원문 검증 ----------

from pipeline.chunk import Chunk
from pipeline.evalset import draft_gold, question_contract

NAMES = ["주계약", "표준하체인수특약", "특정신체부위·질병보장제한부 인수특약",
         "보철치료보장특약A10", "보험금 대리청구 지정서비스특약Ⅱ", "대리청구 지정서비스특약Ⅱ"]


def test_question_contract_named_rider():
    q = "특정신체부위·질병보장제한부 인수특약에서 면책기간은 얼마인가요?"
    assert question_contract(q, NAMES) == "특정신체부위·질병보장제한부 인수특약"
    # 질문 쪽 띄어쓰기가 달라도 공백을 지우고 비교한다
    q2 = "보험금대리청구 지정서비스 특약Ⅱ에서 대리인은 누구인가요?"
    assert question_contract(q2, NAMES) == "보험금 대리청구 지정서비스특약Ⅱ"


def test_question_contract_no_rider():
    assert question_contract("보험료를 연체하면 어떻게 되나요?", NAMES) is None
    assert question_contract("주계약의 보장 내용은?", NAMES) is None  # 주계약은 특약이 아니다
    assert question_contract("이 특약은 다 들어야 하나요?", NAMES) is None


def test_question_contract_longest_match_wins():
    q = "보험금 대리청구 지정서비스특약Ⅱ에서 지정 예시는?"
    # "대리청구 지정서비스특약Ⅱ"도 포함되지만 더 긴 이름이 이긴다
    assert question_contract(q, NAMES) == "보험금 대리청구 지정서비스특약Ⅱ"


def test_question_contract_version_suffix_optional():
    # 질문이 "A10" 같은 판 표기를 생략해도 그 특약으로 본다
    assert question_contract("보철치료보장특약의 연간 한도는?", NAMES) == "보철치료보장특약A10"


def test_sample_min_two_per_stratum():
    qs = [{"id": f"a{i}", "contract": None} for i in range(240)]
    qs += [{"id": f"b{i}", "contract": "R1"} for i in range(9)]
    qs += [{"id": "c0", "contract": "R2"}]
    s = sample_questions(qs, n=40, seed=0)
    from collections import Counter
    c = Counter(x["contract"] for x in s)
    assert len(s) == 40 and c["R1"] >= 2 and c["R2"] == 1


DOC = ("제1조(목적) 이 특약은 보험계약자가 보험료를 납입하지 못할 경우 회사가 정한 방법으로 "
       "계약을 유지하는 것을 목적으로 합니다. 회사는 납입최고 기간 동안 보장합니다.")


def _chunk():
    return Chunk(chunk_id="c-00001", text="[주계약] 제1조(목적)\n" + DOC[9:], page=7,
                 contract="주계약", article="제1조", clause="")


def test_draft_gold_drops_paraphrase_and_flags():
    verbatim = "이 특약은 보험계약자가 보험료를 납입하지 못할 경우 회사가 정한 방법으로 계약을 유지하는 것을 목적으로 합니다."
    fake = lambda system, user: {"golds": [
        {"chunk_id": "c-00001", "text": verbatim, "confidence": 0.9},
        {"chunk_id": "c-00001", "text": "보험료를 못 내도 회사가 계약을 계속 유지해 줍니다.", "confidence": 0.5},
    ]}
    q = {"id": "q001", "question": "이 계약의 목적은?", "contract": None}
    item = draft_gold(q, [_chunk()], call_llm=fake, doc_text=DOC)
    assert item["golds"] == [verbatim]
    assert item["pages"] == [7]
    assert item["status"] == "draft"
    assert "not_verbatim" in item["flags"]
    assert item["contract"] is None


def test_draft_gold_no_valid_gold_and_too_long():
    q = {"id": "q002", "question": "?", "contract": None}
    none = draft_gold(q, [_chunk()], call_llm=lambda s, u: {"golds": [
        {"chunk_id": "c-00001", "text": "전혀 없는 문장입니다", "confidence": 0.2}]}, doc_text=DOC)
    assert none["golds"] == [] and {"not_verbatim", "no_gold"} <= set(none["flags"])
    long_doc = "가나다라마바사" * 80
    ch = Chunk("c-1", "[주계약] 제2조(x)\n" + long_doc, 3, "주계약", "제2조", "")
    long_item = draft_gold(q, [ch], call_llm=lambda s, u: {"golds": [
        {"chunk_id": "c-1", "text": long_doc[:450], "confidence": 0.8}]}, doc_text=long_doc)
    assert long_item["golds"] == [long_doc[:450]] and "too_long" in long_item["flags"]


# ---------- Task 4b: 규칙 + LLM 2차 검증 + 그룹 분할 ----------

import json as _json

from pipeline import evalset as _ev
from pipeline.evalset import apply_rules, decide, group_split, verify_item

G1 = "이 특약은 보험계약자가 보험료를 납입하지 못할 경우 회사가 정한 방법으로 계약을 유지하는 것을 목적으로 합니다."
G2 = "회사는 납입최고 기간 동안 보장합니다."


def _item(golds, confs, **kw):
    it = {"id": "q900", "question": "목적은?", "contract": None, "golds": list(golds),
          "pages": [7] * len(golds), "confidence": list(confs),
          "chunk_ids": ["c-00001"] * len(golds), "flags": [], "status": "draft"}
    it.update(kw)
    return it


def test_rules_drop_low_confidence_secondary_gold():
    kept, dropped = apply_rules([_item([G1, G2], [0.9, 0.5])], doc_text=DOC)
    assert dropped == []
    assert kept[0]["golds"] == [G1]
    assert kept[0]["confidence"] == [0.9] and kept[0]["pages"] == [7]
    assert kept[0]["rule_log"]


def test_rules_drop_item_without_gold():
    kept, dropped = apply_rules([_item(["전혀 없는 문장입니다 정말로"], [0.9])], doc_text=DOC)
    assert kept == []
    assert dropped[0]["id"] == "q900" and dropped[0]["golds"] == []
    assert dropped[0]["rule_log"]


def _verdict(verdicts, coherent=None, sufficient=False):
    return {"golds": [{"index": i, "verdict": v, "reason": "r"} for i, v in enumerate(verdicts)],
            "item_sufficient": sufficient,
            "coherent": coherent if coherent is not None else [True] * len(verdicts)}


def test_decide_keeps_only_full_golds():
    out = decide(_item([G1, G2], [0.9, 0.8]), _verdict(["full", "partial"]))
    assert out["golds"] == [G1] and out["confidence"] == [0.9]
    assert out["status"] == "auto_verified" and out["verify"]["golds"][0]["verdict"] == "full"


def test_decide_drops_incoherent_gold():
    assert decide(_item([G1], [0.9]), _verdict(["full"], coherent=[False], sufficient=True)) is None


def test_decide_keeps_partials_when_sufficient():
    out = decide(_item([G1, G2], [0.9, 0.8]), _verdict(["partial", "partial"], sufficient=True))
    assert out["golds"] == [G1, G2] and out["status"] == "auto_verified"
    assert decide(_item([G1, G2], [0.9, 0.8]), _verdict(["partial", "partial"])) is None


def test_group_split_never_splits_a_group():
    body_a = "갑을병정무기경신임계 " * 10
    texts = [f"제{i}조 서로 다른 내용 {chr(0xAC00 + i * 37)}{chr(0xAC00 + i * 53)}{chr(0xAC00 + i * 71)} " * 6
             for i in range(1, 9)]
    chunks = [Chunk("pymupdf4llm-00000", "[주계약] 제0조(x)\n" + body_a, 1, "주계약", "제0조", "")]
    chunks += [Chunk(f"pymupdf4llm-{i:05d}", f"[주계약] 제{i}조(x)\n" + t, i, "주계약", f"제{i}조", "")
               for i, t in enumerate(texts, start=1)]
    shared = [
        {"id": "s1", "contract": None, "golds": [body_a[:40]]},
        {"id": "s2", "contract": None, "golds": [body_a[20:70]]},
    ]
    others = [{"id": f"o{i}", "contract": None, "golds": [t[:60]]} for i, t in enumerate(texts, start=1)]
    for seed in range(5):
        s = group_split(shared + others, chunks, seed=seed)
        side = {x["id"]: k for k, xs in s.items() for x in xs}
        assert side["s1"] == side["s2"]
        assert len(side) == 10
        assert abs(len(s["tune"]) - len(s["val"])) <= 2


def test_verify_item_uses_sonnet_with_stubbed_subprocess(monkeypatch, tmp_path):
    seen = {}
    verdict = _verdict(["full"], sufficient=True)

    class P:
        returncode = 0
        stdout = _json.dumps({"structured_output": verdict, "total_cost_usd": 0.01})
        stderr = ""

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return P()

    monkeypatch.setattr(_ev.subprocess, "run", fake_run)
    out = verify_item(_item([G1], [0.9]), "<gold index=\"0\">...</gold>", cache_dir=tmp_path)
    assert out == verdict
    assert seen["cmd"][seen["cmd"].index("--model") + 1] == "claude-sonnet-5-5"
    assert (tmp_path / "q900.json").exists()
    # 두 번째 호출은 캐시에서 읽는다
    monkeypatch.setattr(_ev.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert verify_item(_item([G1], [0.9]), "<gold index=\"0\">...</gold>", cache_dir=tmp_path) == verdict
