# tests/test_retrieve_v7.py — v7: 생각하는 리랭커(스키마 파싱, 2/3 다수결, 미변경 문항 보존, 순열 결정성, 제출 경로)
import json
from pathlib import Path

import pytest

from pipeline import make_submission, retrieve_v2, retrieve_v7
from pipeline.chunk import Chunk
from pipeline.retrieve_v7 import (
    DELIBERATE_CACHE,
    DELIBERATE_SCHEMA,
    TOP_N,
    decide_question,
    deliberate,
    deliberate_key,
    majority,
    new_contexts,
    parse_output,
    shown_order,
    top1,
)

ROOT = Path(__file__).resolve().parent.parent
OPUS = retrieve_v2.OPUS


@pytest.fixture(autouse=True)
def _isolated_spend(monkeypatch):
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})


_WORDS = ["치아", "보험금", "임플란트", "해지", "환급금", "청약", "고지", "보철", "충전", "틀니",
          "브릿지", "영구치", "연체", "납입", "면책", "청구", "서류", "진단", "골절", "수술"]


def _c(cid, body, contract=None):
    return Chunk(cid, f"[{contract or '주계약'}] 제1조(목적)\n{body}", 1, contract, "", "")


def _pool(n=25, contract=None):
    return [_c(f"c{i}", f"{_WORDS[i % 20]} {_WORDS[(i * 7) % 20]} 조항 번호 {i} 내용 {i * 13} 끝{i}", contract)
            for i in range(n)]


def _out(ranking, ask="지급 조건"):
    return {"target": "주계약", "ask": ask, "checks": [{"id": r, "note": "답 있음"} for r in ranking[:3]],
            "ranking": ranking}


# ---------- 스키마 · 파싱 ----------

def test_schema_field_order_reasoning_before_ranking():
    assert list(DELIBERATE_SCHEMA["properties"]) == ["target", "ask", "checks", "ranking"]
    assert set(DELIBERATE_SCHEMA["required"]) == {"target", "ask", "checks", "ranking"}


def test_parse_output_drops_unknown_and_duplicate_ids_and_caps_at_5():
    valid = {f"c{i}" for i in range(10)}
    out = parse_output({"target": "주계약", "ask": "x", "checks": [{"id": "c1", "note": "n"}],
                        "ranking": [" c3 ", "zz", "c3", "c1", 7, "c2", "c4", "c5", "c6"]}, valid)
    assert out["ranking"] == ["c3", "c1", "c2", "c4", "c5"]
    assert out["raw_ranking"][:2] == [" c3 ", "zz"]
    assert out["target"] == "주계약" and out["ask"] == "x" and out["checks"] == [{"id": "c1", "note": "n"}]


def test_parse_output_tolerates_missing_fields():
    out = parse_output({"ranking": ["c1"]}, {"c1"})
    assert out == {"target": "", "ask": "", "checks": [], "ranking": ["c1"], "raw_ranking": ["c1"]}


# ---------- 순열 결정성 · 캐시 키 ----------

def test_permutation_determinism_and_seed_keys():
    cands = _pool(25)
    base = shown_order(cands, 0)
    assert [c.chunk_id for c in base] == [f"c{i}" for i in range(TOP_N)]
    s1a, s1b, s2 = shown_order(cands, 1), shown_order(cands, 1), shown_order(cands, 2)
    assert [c.chunk_id for c in s1a] == [c.chunk_id for c in s1b]
    assert [c.chunk_id for c in s1a] != [c.chunk_id for c in s2] != [c.chunk_id for c in base]
    assert {c.chunk_id for c in s1a} == {c.chunk_id for c in base} == {c.chunk_id for c in s2}
    assert [c.chunk_id for c in cands] == [f"c{i}" for i in range(25)]  # 입력 불변
    k0, k1 = deliberate_key("질문", base, 0), deliberate_key("질문", s1a, 1)
    assert k0[0] == "llm_deliberate" and "seed=0" in k0 and "seed=1" in k1 and k0 != k1


def test_deliberate_calls_cache_and_parses(tmp_path, monkeypatch):
    calls = []

    def fake(system, user, *, model, schema, **kw):
        calls.append((model, user, schema))
        return {"structured_output": _out(["c5", "nope", "c5", "c2"]), "total_cost_usd": 0.01, "duration_ms": 5}

    monkeypatch.setattr(retrieve_v2, "call_claude", fake)
    cands = _pool(25)
    r = deliberate("질문", cands, 1, cache_dir=tmp_path)
    assert r["ranking"] == ["c5", "c2"] and len(calls) == 1
    assert calls[0][0] == OPUS and calls[0][2] is DELIBERATE_SCHEMA
    user = calls[0][1]
    assert "후보 문단 20개" in user and 'id="c19"' in user and 'id="c20"' not in user
    assert user.index(f'id="{shown_order(cands, 1)[0].chunk_id}"') < user.index(f'id="{shown_order(cands, 1)[1].chunk_id}"')
    assert deliberate("질문", cands, 1, cache_dir=tmp_path) == r and len(calls) == 1
    assert retrieve_v7.is_cached("질문", cands, 1, cache_dir=tmp_path)
    assert not retrieve_v7.is_cached("질문", cands, 2, cache_dir=tmp_path)


def test_deliberate_cache_counts_toward_spend():
    assert DELIBERATE_CACHE in retrieve_v2._cache_dirs()
    assert DELIBERATE_CACHE.name == "llm_deliberate"


# ---------- 1위 · 다수결 ----------

def test_top1_respects_contract_order():
    rider = "특약A"
    cands = [_c("m0", "주계약 문단")] + _pool(5, rider)
    assert top1(["m0", "c3"], cands, rider) == "c3"
    assert top1(["m0", "c3"], cands, None) == "m0"
    assert top1([], cands, None) is None


def test_majority_two_of_three():
    assert majority(["n1", "n1", "cur"], "cur") == "n1"
    assert majority(["n1", "cur", "n1"], "cur") == "n1"
    assert majority(["n1", "n2", "cur"], "cur") is None
    assert majority(["n1", "n2", "n3"], "cur") is None
    assert majority(["n1", "cur", "cur"], "cur") is None
    assert majority(["n1", None, None], "cur") is None


# ---------- 새 contexts ----------

def test_new_contexts_puts_new_chunk_then_old_rank1_then_old_list():
    old = ["옛1 임플란트 보험금 지급", "옛2 해지 환급금", "옛3 청약 철회", "옛4 고지 의무", "옛5 연체 납입"]
    ctx = new_contexts("새 보철 치료 정의 문단", old, [])
    assert ctx == ["새 보철 치료 정의 문단", *old[:4]]


def test_new_contexts_skips_near_duplicate_old_rank1_and_dedups():
    old = ["[주계약] 제1조\n임플란트 보험금 지급 조건은 다음과 같습니다 영구치 발거",
           "옛2 해지 환급금", "새 문단 보철", "옛4 고지 의무", "옛5 연체 납입"]
    new = "[주계약] 제1조(목적)\n임플란트 보험금 지급 조건은 다음과 같습니다 영구치 발거"
    ctx = new_contexts(new, old, ["후보 a", "후보 b"])
    assert ctx[0] == new and old[0] not in ctx
    assert ctx == [new, "옛2 해지 환급금", "새 문단 보철", "옛4 고지 의무", "옛5 연체 납입"]
    ctx2 = new_contexts("새 문단 보철", ["새 문단 보철 ", "a", "b", "새 문단 보철", "c"], ["d", "e"])
    assert len(ctx2) == 5 and len(set(ctx2)) == 5 and ctx2[0] == "새 문단 보철"


def test_new_contexts_refills_when_short():
    new = "[주계약] 제1조\n임플란트 보험금 지급 조건은 다음과 같습니다 영구치 발거"
    old = ["[주계약] 제1조(목적)\n임플란트 보험금 지급 조건은 다음과 같습니다 영구치 발거", "x", new, "y", "z"]
    ctx = new_contexts(new, old, ["후보 a", "후보 b"])
    assert ctx[0] == new and len(ctx) == 5 and len(set(ctx)) == 5


# ---------- 문항 결정 ----------

def _caller(rankings):
    """seed → ranking 고정 응답."""
    seen = []

    def call(question, cands, seed=0, **kw):
        seen.append(seed)
        return parse_output(_out(rankings[seed]), {c.chunk_id for c in cands[:TOP_N]})
    return call, seen


def test_decide_agreement_keeps_old_contexts_without_extra_calls():
    cands = _pool(25)
    old = ["창 문단", "b", "c", "d", "e"]
    call, seen = _caller({0: ["c0", "c1"]})
    rec = decide_question("질문", None, cands, "c0", old, call=call)
    assert seen == [0] and rec["decision"] == "agree" and rec["contexts"] is old and not rec["changed"]


def test_decide_disagreement_without_majority_keeps_old():
    cands = _pool(25)
    old = [c.text for c in cands[:5]]
    call, seen = _caller({0: ["c3"], 1: ["c0"], 2: ["c4"]})
    rec = decide_question("질문", None, cands, "c0", old, call=call)
    assert seen == [0, 1, 2] and rec["decision"] == "keep_no_majority" and rec["contexts"] is old
    assert rec["tops"] == ["c3", "c0", "c4"] and len(rec["runs"]) == 3


def test_decide_majority_changes_rank1():
    cands = _pool(25)
    old = [c.text for c in cands[:5]]
    call, _ = _caller({0: ["c7", "c0"], 1: ["c0"], 2: ["c7"]})
    rec = decide_question("질문", None, cands, "c0", old, call=call)
    assert rec["decision"] == "changed" and rec["changed"] and rec["new_top1"] == "c7"
    assert rec["contexts"][0] == cands[7].text and rec["contexts"][1] == old[0] and len(rec["contexts"]) == 5


# ---------- 전체 기록(가짜 LLM): 미변경 문항은 v4_safe_plus 그대로 ----------

def _w(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_decide_all_unchanged_byte_identical_and_eval_guard(tmp_path):
    cands = {q: _pool(25) for q in ("q1", "q2", "q3")}
    base_sub = {"q1": [c.text for c in cands["q1"][:5]], "q2": ["창 " + cands["q2"][0].text] +
                [c.text for c in cands["q2"][1:5]], "q3": [c.text for c in cands["q3"][:5]]}
    current = {"q1": "c0", "q2": "c0", "q3": "c0"}
    rk = {"q1": {0: ["c0"]}, "q2": {0: ["c9"], 1: ["c9"], 2: ["c0"]}, "q3": {0: ["c8"], 1: ["c8"], 2: ["c8"]}}

    def call(question, cs, seed=0, **kw):
        return parse_output(_out(rk[question][seed]), {c.chunk_id for c in cs[:TOP_N]})

    items = [{"id": q, "question": q} for q in ("q1", "q2", "q3")]
    gold_q3 = cands["q3"][0].text.split("\n", 1)[1]
    eval_items = [{"id": "q3", "golds": [gold_q3]}]
    recs = retrieve_v7.decide_all(items, {q: None for q in cands}, cands, current, base_sub, eval_items,
                                  call=call, workers=2)
    by = {r["id"]: r for r in recs}
    assert by["q1"]["contexts"] == base_sub["q1"] and by["q1"]["decision"] == "agree"
    assert by["q2"]["decision"] == "changed" and by["q2"]["contexts"][0] == cands["q2"][9].text
    assert by["q2"]["contexts"][1] == base_sub["q2"][0]
    # q3: 다수결로 바뀌지만 평가 문항의 gold가 1위에서 밀리므로 되돌린다
    assert by["q3"]["decision"] == "eval_reverted" and by["q3"]["contexts"] == base_sub["q3"]
    assert json.dumps(by["q1"]["contexts"], ensure_ascii=False) == json.dumps(base_sub["q1"], ensure_ascii=False)


# ---------- selection_v7 제출 경로 ----------

def test_selection_file_exists_and_names_pipeline():
    sel = json.loads((ROOT / "results" / "selection_v7_deliberate.json").read_text(encoding="utf-8"))
    assert sel["pipeline"] == "v7_deliberate" and sel["tag"] == "v7_deliberate"
    assert sel["base_submission"] == "submission_v4_safe_plus.json"
    assert sel["model"] == OPUS and sel["top_n"] == TOP_N and sel["disable_prompt_caching"] is True
    assert float(sel["spend_cap_usd"]) <= 30.0


def test_build_submission_from_selection_v7(tmp_path, monkeypatch):
    seen = {}

    def fake_build(items, sel, log=None):
        seen["sel"] = sel
        return [{"id": it["id"], "question": it["question"], "contexts": [f"{it['id']} 문단 {j}" for j in range(5)]}
                for it in items]

    monkeypatch.setattr(retrieve_v7, "build_records", fake_build)
    tpl = _w(tmp_path / "t.json", {"results": [{"id": i, "question": f"질문 {i}", "contexts": []}
                                               for i in ("q001", "q002")]})
    sel = _w(tmp_path / "selection_v7.json", {"pipeline": "v7_deliberate", "tag": "v7_deliberate"})
    out = tmp_path / "submission_v7_deliberate.json"
    recs = make_submission.build_submission(tpl, str(out), selection_path=sel)
    assert seen["sel"]["pipeline"] == "v7_deliberate" and len(recs) == 2
    make_submission.validate_submission(str(out), tpl)
    assert json.loads(out.read_text(encoding="utf-8"))["results"][0]["contexts"][0] == "q001 문단 0"
