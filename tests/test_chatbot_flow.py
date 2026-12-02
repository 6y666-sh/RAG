from pipeline.chunk import Chunk
from chatbot import flow
from chatbot.flow import Deps, run_turn, verify_citations
from chatbot.service import build_scope

C1 = Chunk("c1", "[치아보철치료보장특약] 제3조 보험금 지급\n- ① 크라운치료를 받은 경우 1치아당 20만원을 지급합니다.", 120, "치아보철치료보장특약", "제3조", "")
C2 = Chunk("c2", "제5조 보상하지 않는 사항\n- 고의로 입은 손해는 보상하지 않습니다.", 130, "치아보철치료보장특약", "제5조", "")
NAMES = ["치아보철치료보장특약"]


ROUTE = {"intent": "payment_condition", "missing": "none", "follow_up": "",
         "tool": {"tool": "search_policy", "arguments": {"query": "크라운치료 보험금", "k": 99, "contract": "없는특약"}}}


class FakeLlm:
    def __init__(self, answers, route=None):
        self.calls, self.answers = [], list(answers)
        self.route = ROUTE if route is None else route

    def __call__(self, step, system, user, schema):
        self.calls.append((step, user))
        if step == "02 rewrite":
            return {"standalone": "치아보철치료보장특약에서 크라운치료 보험금은 얼마인가요?"}
        if step == "03-04 route":
            return self.route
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


def test_first_turn_calls():
    llm = FakeLlm([GOOD])
    run_turn("크라운 보험금?", [], None, {}, deps(llm, [[C1]]))
    assert sorted(c[0] for c in llm.calls) == ["03-04 route", "05-07 answer"]


def test_out_of_scope_skips_search():
    llm = FakeLlm([], route={**ROUTE, "intent": "out_of_scope"})
    d = deps(llm, [])
    r = run_turn("점심 뭐 먹지", [], None, {}, d)
    assert r["status"] == "out_of_scope" and d.calls == []


ASK = {**ROUTE, "missing": "contract", "follow_up": "어느 특약인가요?"}


def test_missing_contract_asks_without_search():
    llm = FakeLlm([], route=ASK)
    d = deps(llm, [[C1]])
    r = run_turn("보험금은?", [], None, {}, d)
    assert r["status"] == "needs_info" and r["answer"] == "어느 특약인가요?" and r["missing"] == "contract"
    assert d.calls == [] and all(c[0] != "05-07 answer" for c in llm.calls)
    assert r["state"] == {}


def test_missing_contract_ignored_when_single_customer_contract():
    d = deps(FakeLlm([GOOD], route=ASK), [[C1]])
    r = run_turn("보험금은?", [], {"name": "a", "contracts": [NAMES[0]]}, {}, d)
    assert r["status"] == "answered" and len(d.calls) == 1 and r["missing"] == "none"
    d = deps(FakeLlm([GOOD], route=ASK), [[C1]])
    r = run_turn("보험금은?", [], None, {"contract": NAMES[0]}, d)
    assert r["status"] == "answered" and len(d.calls) == 1 and r["missing"] == "none"


def test_missing_contract_ignored_when_route_args_have_contract():
    route = {**ASK, "tool": {"tool": "search_policy", "arguments": {"query": "보험금", "k": 5, "contract": NAMES[0]}}}
    d = deps(FakeLlm([GOOD], route=route), [[C1]])
    r = run_turn("보험금은?", [], None, {}, d)
    assert r["status"] == "answered" and r["missing"] == "none" and d.calls == [("보험금", 5, NAMES[0])]


def test_missing_contract_kept_when_customer_has_several_contracts():
    d = deps(FakeLlm([], route=ASK), [[C1]])
    r = run_turn("보험금은?", [], {"name": "a", "contracts": [NAMES[0], "다른특약"]}, {}, d)
    assert r["status"] == "needs_info" and d.calls == []


def test_missing_without_follow_up_uses_default():
    d = deps(FakeLlm([], route={**ROUTE, "missing": "referent", "follow_up": ""}), [[C1]])
    r = run_turn("그 특약 해지하면요?", [], None, {}, d)
    assert r["status"] == "needs_info" and r["answer"] == flow.FOLLOW_UP_DEFAULT and d.calls == []
    d = deps(FakeLlm([], route={**ROUTE, "missing": "referent", "follow_up": " "}), [[C1]])
    r = run_turn("그 특약 해지하면요?", [], None, {"contract": NAMES[0]}, d)
    assert r["status"] == "needs_info" and r["state"] == {"contract": NAMES[0]} and d.calls == []


def test_invalid_route_output_falls_back():
    llm = FakeLlm([GOOD], route={"intent": "???", "missing": "x"})
    d = deps(llm, [[C1]])
    r = run_turn("치아보철 크라운 보험금?", [], None, {}, d)
    assert r["intent"] == "coverage" and r["missing"] == "none" and r["status"] == "answered"
    assert d.calls[0] == ("치아보철 크라운 보험금?", 5, NAMES[0])


def test_route_tool_args_tolerate_bad_types():
    llm = FakeLlm([GOOD], route={**ROUTE, "tool": {"arguments": {"query": "  ", "k": "abc", "contract": None}}})
    d = deps(llm, [[C1]])
    run_turn("크라운 보험금?", [], None, {}, d)
    assert d.calls[0] == ("크라운 보험금?", 5, None)


def test_out_of_scope_beats_missing():
    d = deps(FakeLlm([], route={**ROUTE, "intent": "out_of_scope", "missing": "contract"}), [])
    r = run_turn("실손보험 청구는?", [], None, {}, d)
    assert r["status"] == "out_of_scope" and d.calls == []


def test_build_scope_lists_sections():
    names = ["주계약", "크라운치료보장특약A10", "별첨1 약관 내용 중 법 관련 인용 조문"]
    chunks = [Chunk(f"x{i}", "t", 1, n, "", "") for i, n in enumerate(names)]
    out = build_scope(chunks)
    assert all(n in out for n in names) and "특약 1개" in out and "별첨 1개" in out
    assert len(out.splitlines()) == 3


def test_route_prompt_contains_scope():
    llm = FakeLlm([GOOD])
    d = deps(llm, [[C1]])
    d.scope = "SCOPE-TEXT"
    run_turn("크라운 보험금?", [], None, {}, d)
    assert "SCOPE-TEXT" in next(u for s, u in llm.calls if s == "03-04 route")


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
    llm = FakeLlm([], route={**ROUTE, "intent": "overview", "missing": "contract"})
    d = deps(llm, [])
    d.overview = lambda: "약관 구성 안내"
    r = run_turn("전체약관에 대해 설명해줘", [], None, {}, d)
    assert r["status"] == "overview" and r["answer"] == "약관 구성 안내" and d.calls == []
    assert all(c[0] != "05-07 answer" for c in llm.calls)


def test_answer_system_has_contract_rubric():
    s = flow.ANSWER_SYSTEM
    assert "특약마다" in s and "grade 0" in s and "120자" in s
    rule = next(l for l in s.splitlines() if "특약마다" in l and "grade 0" in l)
    assert "금액·횟수·한도·지급률을 묻고" in rule


def test_route_prompt_contract_only_for_payment_condition():
    s = flow.ROUTE_SYSTEM
    assert "payment_condition" in s[s.index("- contract:"):s.index("- referent:")]
    assert "별첨1" in s


def test_missing_contract_coerced_for_non_payment_intent():
    d = deps(FakeLlm([GOOD], route={**ASK, "intent": "coverage"}), [[C1]])
    r = run_turn("임플란트 전에 받은 검사도 보장되나요?", [], None, {}, d)
    assert r["status"] == "answered" and r["missing"] == "none" and len(d.calls) == 1


def test_missing_contract_kept_for_payment_condition():
    d = deps(FakeLlm([], route={**ASK, "intent": "payment_condition"}), [[C1]])
    r = run_turn("보험금은?", [], None, {}, d)
    assert r["status"] == "needs_info" and r["missing"] == "contract" and d.calls == []


def test_build_scope_lists_annex1_titles():
    a = "별첨1 약관 내용 중 법 관련 인용 조문"
    notice = "<향후 관련법령이 개정된 경우 개정된 내용을 적용합니다.>"
    chunks = [
        Chunk("a4", "[%s]\n9. 「호스피스·완화의료 및 임종과정에 있는 환자의 연명의료 결정에 관한 법률」 「연명의료중단등결정 및 그 이행」\n"
                    "10. 보험업법 제108조(특별계정의 설정·운용)" % a, 4, a, "", ""),
        Chunk("a1", "[%s]\n1. 의료법 제3조(의료기관)\n2. 의료법 제3조의3(종합병원)" % a, 1, a, "", ""),
        Chunk("a2", "[%s] %s 3. 의료법 제3조의4(상급종합병원 지정) 의료법 제3조의4(상급종합병원 지정)\n① 본문" % (a, notice), 2, a, "", ""),
        Chunk("a3", "[%s] %s 3. 의료법 제3조의4(상급종합병원 지정) 의료법 제3조의4(상급종합병원 지정)\n② 본문" % (a, notice), 3, a, "", ""),
        Chunk("m", "1. 보험기간", 5, "주계약", "", ""),
    ]
    line = next(l for l in build_scope(chunks).splitlines() if l.startswith("별첨1 수록 법령: "))
    assert line.count("3. 의료법 제3조의4(상급종합병원 지정)") == 1 and "향후" not in line and "<" not in line
    assert line.index("1. 의료법 제3조(의료기관)") < line.index("2. ") < line.index("3. ") < line.index("9. ") < line.index("10. 보험업법")
    assert "연명의료" in line and "보험기간" not in line


def test_build_scope_lists_main_articles():
    chunks = [
        Chunk("m1", "제44조(예금보험기금) 내용 제32조(회사의 파산선고와 해지) 내용", 1, "주계약", "", ""),
        Chunk("m2", "제32조(회사의 파산선고와 해지) 다시", 2, "주계약", "", ""),
        Chunk("r", "제3조(특약 전용 조항)", 3, "크라운특약", "", ""),
    ]
    line = next(l for l in build_scope(chunks).splitlines() if l.startswith("주계약 조항: "))
    assert line == "주계약 조항: 제32조(회사의 파산선고와 해지); 제44조(예금보험기금)"


def test_route_prompt_unsure_means_search():
    s = flow.ROUTE_SYSTEM
    assert "확신이 없으면 out_of_scope가 아니라 검색" in s and "분명히 무관" in s
