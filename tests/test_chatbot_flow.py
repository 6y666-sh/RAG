from pipeline.chunk import Chunk
from chatbot import flow
from chatbot.flow import Deps, run_turn, verify_citations

C1 = Chunk("c1", "[치아보철치료보장특약] 제3조 보험금 지급\n- ① 크라운치료를 받은 경우 1치아당 20만원을 지급합니다.", 120, "치아보철치료보장특약", "제3조", "")
C2 = Chunk("c2", "제5조 보상하지 않는 사항\n- 고의로 입은 손해는 보상하지 않습니다.", 130, "치아보철치료보장특약", "제5조", "")
NAMES = ["치아보철치료보장특약"]


class FakeLlm:
    def __init__(self, answers):
        self.calls, self.answers = [], list(answers)

    def __call__(self, step, system, user, schema):
        self.calls.append((step, user))
        if step == "02 rewrite":
            return {"standalone": "치아보철치료보장특약에서 크라운치료 보험금은 얼마인가요?"}
        if step == "03 classify":
            return {"intent": "payment_condition"}
        if step == "04 tool_call":
            return {"tool": "search_policy", "arguments": {"query": "크라운치료 보험금", "k": 99, "contract": "없는특약"}}
        return self.answers.pop(0)


def deps(llm, found):
    calls = []

    def search(q, k, contract, also=None):
        calls.append((q, k, contract))
        return found.pop(0) if found else []
    d = Deps(llm=llm, search=search, contract_names=NAMES,
             detect_contract=lambda q: NAMES[0] if "치아보철" in q else None)
    d.calls = calls
    return d


GOOD = {"reasoning": "r", "grade": 2, "answer": "**결론**: 20만원 [1]", "retry_query": "", "follow_up": "",
        "citations": [{"number": 1, "quote": "크라운치료를 받은 경우 1치아당 20만원을 지급합니다."}]}


def test_answered_with_verified_citation_and_state():
    d = deps(FakeLlm([GOOD]), [[C1]])
    r = run_turn("그럼 크라운은?", [{"role": "user", "content": "보철특약 알려줘"}, {"role": "assistant", "content": "네"}],
                 None, {}, d)
    assert r["status"] == "answered" and r["citations"][0]["page"] == 120
    assert r["state"]["contract"] == NAMES[0]
    # 잘못된 특약명은 버리고 질문에서 감지한 특약으로 대체, k는 8로 제한
    assert d.calls[0] == ("크라운치료 보험금", 8, NAMES[0])


def test_first_turn_skips_rewrite_call():
    llm = FakeLlm([GOOD])
    run_turn("크라운 보험금?", [], None, {}, deps(llm, [[C1]]))
    assert sorted(c[0] for c in llm.calls) == ["03 classify", "04 tool_call", "05-07 answer"]


def test_out_of_scope_skips_search():
    llm = FakeLlm([])
    llm.__class__.__call__  # noqa
    orig = llm.__call__

    def call(step, *a):
        return {"intent": "out_of_scope"} if step == "03 classify" else orig(step, *a)
    d = deps(call, [])
    r = run_turn("점심 뭐 먹지", [], None, {}, d)
    assert r["status"] == "out_of_scope" and d.calls == []


def test_grade0_retries_once_then_asks_for_info():
    zero = {"reasoning": "r", "grade": 0, "answer": "", "citations": [], "retry_query": "다른 질의", "follow_up": ""}
    ask = {"reasoning": "r", "grade": 0, "answer": "", "citations": [], "retry_query": "다시", "follow_up": "어떤 특약인가요?"}
    d = deps(FakeLlm([zero, ask]), [[C1], [C2]])
    r = run_turn("보험금은?", [], None, {}, d)
    assert len(d.calls) == 2 and d.calls[1][0] == "다른 질의"
    assert r["status"] == "needs_info" and r["answer"] == "어떤 특약인가요?"


def test_no_search_result_returns_default_message():
    r = run_turn("보험금은?", [], None, {}, deps(FakeLlm([]), []))
    assert r["status"] == "needs_info" and r["answer"] == flow.NO_EVIDENCE_MSG


def test_unverifiable_quote_downgrades_to_needs_info():
    bad = {**GOOD, "citations": [{"number": 1, "quote": "약관에 없는 문장입니다"}]}
    r = run_turn("크라운?", [], None, {}, deps(FakeLlm([bad]), [[C1]]))
    assert r["status"] == "needs_info" and r["citations"] == []


def test_verify_citations_filters_bad_number_and_dedups():
    cites = [{"number": 9, "quote": "x"}, {"number": 2, "quote": "고의로 입은 손해는 보상하지 않습니다."},
             {"number": 2, "quote": "고의로 입은  손해는 보상하지 않습니다."}]
    out = verify_citations(cites, [C1, C2])
    assert len(out) == 1 and out[0]["chunk_id"] == "c2"


def test_unverified_markers_removed_from_answer():
    ans = {**GOOD, "answer": "**결론**: 20만원 [1] 그리고 [2]"}
    r = run_turn("크라운?", [], None, {}, deps(FakeLlm([ans]), [[C1]]))
    assert "[1]" in r["answer"] and "[2]" not in r["answer"]


def test_overview_intent_returns_outline_without_search_or_answer_call():
    llm = FakeLlm([])
    orig = llm.__call__

    def call(step, *a):
        return {"intent": "overview"} if step == "03 classify" else orig(step, *a)
    d = deps(call, [])
    d.overview = lambda: "약관 구성 안내"
    r = run_turn("전체약관에 대해 설명해줘", [], None, {}, d)
    assert r["status"] == "overview" and r["answer"] == "약관 구성 안내" and d.calls == []
    assert all(c[0] != "05-07 answer" for c in llm.calls)
