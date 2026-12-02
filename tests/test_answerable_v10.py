# tests/test_answerable_v10.py — v10: 답 포함 여부 판정 파싱·플래그 규칙, 후보 중복 제거, 2회 일치 규칙,
# 바뀌지 않는 문항 바이트 동일, 출력 모양
import json

import pytest

from pipeline import retrieve_v2
from pipeline.answerable_v10 import (
    Cand,
    agree,
    apply_decisions,
    build_contexts,
    check_key,
    check_prompt,
    decide_picks,
    dedupe,
    finalize,
    flag_categories,
    is_rank1,
    page_windows,
    parse_check,
    parse_pick,
    pick_key,
    shown_order,
)


@pytest.fixture(autouse=True)
def _isolated_spend(monkeypatch):
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})


# ---------- 1. 판정 파싱 · 플래그 ----------

def test_parse_check_valid():
    r = parse_check({"reason": "B에 30% 감액이 있다", "answer_in": "B", "complete": True})
    assert r == {"reason": "B에 30% 감액이 있다", "answer_in": "B", "complete": True}


def test_parse_check_invalid_label_becomes_none_and_incomplete():
    r = parse_check({"reason": "x", "answer_in": "F", "complete": True})
    assert r["answer_in"] == "none" and r["complete"] is False
    r = parse_check({"answer_in": " a ", "complete": "true"})
    assert r["answer_in"] == "A" and r["complete"] is True and r["reason"] == ""
    assert parse_check({})["answer_in"] == "none"
    assert parse_check({"answer_in": "none", "complete": True})["complete"] is False
    assert parse_check({"answer_in": "A", "complete": "false"})["complete"] is False


def test_flag_categories():
    assert flag_categories({"answer_in": "A", "complete": True}) == []
    assert flag_categories({"answer_in": "none", "complete": False}) == ["none"]
    assert flag_categories({"answer_in": "A", "complete": False}) == ["incomplete"]
    assert flag_categories({"answer_in": "C", "complete": True}) == ["below"]
    assert flag_categories({"answer_in": "D", "complete": False}) == ["incomplete", "below"]


def test_check_prompt_labels_and_key_depend_on_contexts():
    ctx = ["가 문단", "나 문단", "다 문단", "라 문단", "마 문단"]
    p = check_prompt("질문?", ctx)
    for lab, t in zip("ABCDE", ctx):
        assert f'<passage id="{lab}">\n{t}\n</passage>' in p
    assert check_key("질문?", ctx) != check_key("질문?", ctx[::-1])
    assert check_key("질문?", ctx)[0] == "llm_answerable"


# ---------- 후보 ----------

def test_finalize_unescapes_strips_md_and_truncates():
    t = finalize("## 제목\n| &lt;부표1&gt; | **값** |\n" + "가" * 600)
    assert t.startswith("제목\n<부표1> 값")
    assert "|" not in t and "**" not in t and len(t) == 500


def test_page_windows_step_and_size():
    text = "\n".join(f"{i:03d} " + "가" * 45 for i in range(30))  # 30줄 x 50자
    ws = page_windows(text, size=500, step=250)
    assert all(len(w) <= 500 for w in ws)
    assert ws[0].startswith("000")
    assert text.rstrip().endswith(ws[-1].rstrip()[-40:])
    assert all(w.split("\n")[0][:3].isdigit() for w in ws)  # 줄 머리에서 시작
    assert len(ws) >= len(text) // 250 - 1
    assert page_windows("", 500, 250) == []
    assert page_windows("짧은 쪽", 500, 250) == ["짧은 쪽"]


def test_dedupe_drops_contained_keeps_supersets_and_order():
    a = Cand("c1", "보험금 지급 사유는 다음과 같습니다 충전치료 크라운치료", "current", "ctx0", 0)
    b = Cand("c2", "보험금 지급 사유는 다음과 같습니다 충전치료", "bm25", "d1")  # a에 담김 -> 버림
    c = Cand("c3", "보험금 지급 사유는 다음과 같습니다 충전치료 크라운치료 임플란트치료 브릿지치료", "window", "p1:0")
    d = Cand("c4", "전혀 다른 해지환급금 조항 내용입니다", "bm25", "d2")
    out = dedupe([a, b, c, d])
    assert [x.cid for x in out] == ["c1", "c3", "c4"]


def test_shown_order_permutes_but_seed0_identity():
    cs = [Cand(f"c{i}", f"문단{i}", "bm25", str(i)) for i in range(10)]
    assert shown_order(cs, 0) == cs
    p = shown_order(cs, 1)
    assert sorted(x.cid for x in p) == sorted(x.cid for x in cs) and p != cs
    assert pick_key("q", cs, 0) != pick_key("q", p, 1)


def test_parse_pick():
    assert parse_pick({"reason": "r", "pick_id": "c3"}, {"c1", "c3"}) == "c3"
    assert parse_pick({"pick_id": " c3 "}, {"c3"}) == "c3"
    assert parse_pick({"pick_id": "none"}, {"c3"}) is None
    assert parse_pick({"pick_id": "c9"}, {"c3"}) is None
    assert parse_pick({}, {"c3"}) is None


# ---------- 2회 일치 ----------

def test_agree_same_id_near_duplicate_or_disagree():
    text = {"c1": "보험금 지급 사유 충전치료 크라운치료 임플란트",
            "c2": "보험금 지급 사유 충전치료 크라운치료 임플란트.",
            "c3": "해지환급금 계산 방법은 다음과 같습니다"}
    assert agree("c1", "c1", text) == "c1"
    assert agree("c1", "c2", text) == "c1"
    assert agree("c1", "c3", text) is None
    assert agree(None, "c1", text) is None
    assert agree(None, None, text) is None


def test_is_rank1():
    r1 = "보험금 지급 사유 충전치료 크라운치료"
    assert is_rank1(r1, r1)
    assert is_rank1("보험금 지급 사유 충전치료", r1)  # 1위에 담긴 내용
    assert not is_rank1(r1 + " 임플란트치료 브릿지치료 틀니치료", r1)  # 1위보다 더 담음
    assert not is_rank1("해지환급금", r1)


# ---------- 결과 만들기 ----------

def test_build_contexts_new_passage_and_promotion():
    old = ["o1", "o2", "o3", "o4", "o5"]
    assert build_contexts(old, "new") == ["new", "o1", "o2", "o3", "o4"]
    assert build_contexts(old, "o3") == ["o3", "o1", "o2", "o4", "o5"]
    assert build_contexts(old, "o5") == ["o5", "o1", "o2", "o3", "o4"]
    assert len(build_contexts(old, "o1")) == 5


def test_apply_decisions_unchanged_rows_byte_identical_and_shape():
    base = {"results": [
        {"id": "q001", "question": "가?", "contexts": ["a1", "a2", "a3", "a4", "a5"]},
        {"id": "q002", "question": "나?", "contexts": ["b1", "b2", "b3", "b4", "b5"]},
    ]}
    new = apply_decisions(base, {"q002": "새 문단"})
    assert new["results"][0] is base["results"][0]
    assert json.dumps(new["results"][0], ensure_ascii=False, indent=1) == \
        json.dumps(base["results"][0], ensure_ascii=False, indent=1)
    r = new["results"][1]
    assert list(r) == ["id", "question", "contexts"]
    assert r["contexts"] == ["새 문단", "b1", "b2", "b3", "b4"]
    assert base["results"][1]["contexts"] == ["b1", "b2", "b3", "b4", "b5"]


def test_decide_picks_requires_two_non_rank1_agreeing_runs():
    rank1 = "보험금 청구서류 사망 사망진단서 공통 청구서 신분증"
    text = {"c1": rank1,
            "c2": "보험금 지급 절차 안내 " + rank1,  # 1위를 담은 더 큰 문단(1위 아님)
            "c3": "해지환급금 계산 방법은 다음과 같습니다",
            "c4": "해지환급금 계산 방법은 다음과 같습니다."}
    assert decide_picks([None], text, rank1) == ("pick_none", None)
    assert decide_picks(["c1"], text, rank1) == ("pick_is_rank1", None)
    assert decide_picks(["c2", "c1"], text, rank1) == ("runs_disagree", None)  # 두 번째가 1위
    assert decide_picks(["c3", None], text, rank1) == ("runs_disagree", None)
    assert decide_picks(["c3", "c2"], text, rank1) == ("runs_disagree", None)
    assert decide_picks(["c3", "c4"], text, rank1) == ("accepted", "c3")
    assert decide_picks(["c2", "c2"], text, rank1) == ("accepted", "c2")
