import json

from chatbot import extras


def test_script_strips_citation_markers_before_llm():
    seen = {}

    def llm(step, system, user, schema):
        seen["user"] = user
        return {"script": " 안녕하세요. "}
    assert extras.customer_script("**결론**: 20만원 [1][2]", llm) == "안녕하세요."
    assert "[1]" not in seen["user"] and "20만원" in seen["user"]


def test_summarize_includes_citations_and_skips_empty():
    seen = {}

    def llm(step, system, user, schema):
        seen["user"] = user
        return {"topics": ["크라운"], "confirmed": [], "guided": [], "open_items": []}
    hist = [{"role": "user", "content": "크라운 보험금?"}, {"role": "assistant", "content": "1%입니다"}]
    cites = [[{"clause": "제3조", "page": 123}]]
    out = extras.summarize(hist, {"name": "홍길동"}, llm, cites)
    assert out["topics"] == ["크라운"] and "제3조 123쪽" in seen["user"] and "홍길동" in seen["user"]
    assert extras.summarize([], None, llm)["confirmed"] == []


def test_save_summary_appends_jsonl(tmp_path):
    p = tmp_path / "s.jsonl"
    extras.save_summary("s1", {"name": "a"}, {"topics": ["x"]}, p)
    extras.save_summary("s2", None, {"topics": []}, p)
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    assert [r["session_id"] for r in rows] == ["s1", "s2"] and rows[0]["topics"] == ["x"]


def test_cache_report_hit_ratio():
    from chatbot import cache_report as cr
    calls = [{"step": "a", "sec": 4, "cost": 0.002, "input_tokens": 2, "cache_read": 0, "cache_create": 998,
              "output_tokens": 100},
             {"step": "a", "sec": 3, "cost": 0.001, "input_tokens": 2, "cache_read": 800, "cache_create": 198,
              "output_tokens": 100}]
    assert abs(cr._hit(calls[1:]) - 0.8) < 1e-9
    out = cr.report(calls)
    assert "| a | 2 |" in out and "40.0%" in out


def test_llm_sets_thinking_env_only_for_answer(monkeypatch):
    from chatbot import llm as llm_mod
    seen = []

    def fake(system, user, model, schema, extra_args, env):
        seen.append(env)
        return {"structured_output": {}, "usage": {}}

    monkeypatch.setattr(llm_mod, "_run_claude", fake)
    monkeypatch.delenv("MAX_THINKING_TOKENS", raising=False)
    l = llm_mod.Llm(answer_thinking=0)
    l.call("05-07 answer", "s", "u", {})
    l.call("03-04 route", "s", "u", {})
    assert seen[0]["MAX_THINKING_TOKENS"] == "0"
    assert seen[1] is None or "MAX_THINKING_TOKENS" not in seen[1]


def test_llm_retries_once_on_runtime_error(monkeypatch):
    import pytest
    from chatbot import llm as llm_mod
    n = {"c": 0}

    def flaky(system, user, model, schema, extra_args, env):
        n["c"] += 1
        if n["c"] == 1:
            raise RuntimeError("boom")
        return {"structured_output": {"a": 1}, "usage": {}}

    monkeypatch.setattr(llm_mod, "_run_claude", flaky)
    ticks = iter([0.0, 7.0, 0.0, 1.0, 2.0])
    monkeypatch.setattr(llm_mod.time, "perf_counter", lambda: next(ticks))
    l = llm_mod.Llm()
    assert l.call("03-04 route", "s", "u", {}) == {"a": 1} and n["c"] == 2 and len(l.ledger) == 1
    assert l.ledger[0]["sec"] == 7.0  # 두 시도 전체 시간

    n["c"] = 0

    def bad(*a, **k):
        n["c"] += 1
        raise RuntimeError("boom")

    monkeypatch.setattr(llm_mod, "_run_claude", bad)
    with pytest.raises(RuntimeError):
        llm_mod.Llm().call("x", "s", "u", {})
    assert n["c"] == 2


def test_llm_retries_once_on_timeout(monkeypatch):
    import subprocess
    from chatbot import llm as llm_mod
    n = {"c": 0}

    def fake(system, user, model, schema, extra_args, env):
        n["c"] += 1
        if n["c"] == 1:
            raise subprocess.TimeoutExpired("claude", 1)
        return {"structured_output": {"a": 1}, "usage": {}}

    monkeypatch.setattr(llm_mod, "_run_claude", fake)
    assert llm_mod.Llm().call("x", "s", "u", {}) == {"a": 1} and n["c"] == 2


def test_llm_retries_once_when_structured_output_missing(monkeypatch):
    from chatbot import llm as llm_mod
    resps = [{"result": "x"}, {"structured_output": {"a": 2}, "usage": {}}]
    calls = []

    def fake(*a, **k):
        calls.append(1)
        return resps[len(calls) - 1]

    monkeypatch.setattr(llm_mod, "_run_claude", fake)
    assert llm_mod.Llm().call("s", "s", "u", {}) == {"a": 2} and len(calls) == 2


def test_answer_thinking_default_zero_and_env_override(monkeypatch):
    from chatbot import llm as llm_mod
    monkeypatch.delenv("CHATBOT_ANSWER_THINKING", raising=False)
    assert llm_mod.Llm().answer_thinking == 0
    monkeypatch.setenv("CHATBOT_ANSWER_THINKING", "2000")
    assert llm_mod.Llm().answer_thinking == 2000
    assert llm_mod.Llm(answer_thinking=5).answer_thinking == 5
