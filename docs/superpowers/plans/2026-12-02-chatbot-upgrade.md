# 상담사용 챗봇 고도화 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 기존 `chatbot/`의 약점 네 가지를 측정 → 진단 → 표적 개선 순서로 고친다. 네 가지는 되묻기 실패, 범위 오판정, 근거 적중, 느린 응답이다.

**Architecture:**
- 03 분류와 04 도구 호출을 LLM 호출 한 번인 "03-04 route" 단계로 합친다. 이 단계가 빠진 정보(missing)와 되물을 질문(follow_up)도 함께 낸다. 정보가 빠졌으면 검색하지 않고 바로 되묻는다.
- 라우팅 프롬프트에는 청크에서 코드로 만든 약관 구성 목록과 범위 규칙을 넣는다.
- 05-07 답변 단계는 채점 기준을 강화하고 출력을 줄인다.
- 평가 도구는 한 번에 하나씩, 리랭커를 미리 불러 둔 상태에서 3회 반복 실행해 전후를 비교한다.

**Tech Stack:** Python 3 (.venv), `claude -p` 헤드리스 CLI (Haiku `claude-haiku-5-5`), `pipeline/retrieve_v2.V2Pipeline`, pytest

**Spec:** `docs/superpowers/specs/2026-12-02-chatbot-upgrade-design.md` (6.7절 측정 규칙 포함)

## Global Constraints

- `pipeline/` 아래 대회 코드는 수정하지 않는다. 다른 세션이 쓰고 있다.
- few-shot 예시와 새 시나리오에는 평가 시나리오(S-q021, q044, q049, q067, q072, q087, q174, q004, q020, q030, M1~M5, N1~N6) 질문이나 그 변형을 쓰지 않는다.
- `verify_citations`의 검증 규칙(번호 범위, quote가 청크 본문에 그대로 있음)은 약하게 만들지 않는다.
- 모델은 `claude-haiku-5-5`를 유지한다. effort 기본값은 `low`다.
- 시간 측정은 `--workers 1`, 리랭커 warm 상태에서 한다. 기준선도 같은 조건으로 다시 잰다.
- 판정은 3회 실행의 턴별 다수결로 하고, 시간은 전체 턴의 중앙값으로 한다. status_ok 목표 30/31은 기존 31턴 기준이고, 새 시나리오 2턴은 따로 보고한다.
- 목표: status_ok 30/31 이상, N4·N5 되묻기 2/2, N2·S-q049 범위 2/2, 근거 적중 7/10 이상, 턴 시간 중앙값 15~20초.
- 테스트 실행: `.venv/bin/python -m pytest -q tests/test_chatbot_flow.py tests/test_chatbot_extras.py tests/test_chatbot_eval.py`

## Review Focus

1. 라우팅이 `missing=contract`라고 했는데 고객 가입 특약이 하나뿐이거나 대화 상태에 특약이 확정돼 있는 경우 → 되묻지 말고 검색해 답해야 한다. 코드 가드로 막는다(Task 3 테스트).
2. `missing`이 none이 아닌데 `follow_up`이 비어 있는 경우 → 기본 되묻기 문구(`FOLLOW_UP_DEFAULT`)를 낸다. 빈 답변을 내면 안 된다(Task 3).
3. 라우팅 출력이 깨진 경우(missing이 enum 밖, arguments 누락) → missing은 none으로, 검색 인자는 기존처럼 독립 질문과 k=5로 대체해 계속 진행한다(Task 3).
4. `intent=out_of_scope`와 `missing≠none`이 함께 온 경우 → 약관 외 안내가 우선한다(Task 3).
5. 되묻기 턴 다음에 상담사가 특약명을 알려 주는 경우 → 되묻기 턴은 상태의 `contract`를 바꾸지 않는다. 다음 턴은 history로 재작성돼 정상 답변된다(Task 3).

---

### Task 1: 검색 진단 (pool 10 vs 20)

**Files:**
- Create: `chatbot/diagnose_search.py`
- Test: `tests/test_chatbot_eval.py`

**Interfaces:**
- Consumes: `chatbot.service.build_deps()`의 파이프라인. `V2Config.pool`은 `CHATBOT_POOL` 환경변수로 정한다.
- Produces: `gold_in(found: list, golds: list[str]) -> bool`, `results/chatbot_search_diag.md`

- [ ] **Step 1: Write the failing test** `test_gold_in_uses_official_hit_rule`
  - `Chunk` 두 개를 만든다. 하나는 gold 문장을 그대로 담고, 다른 하나는 무관한 내용이다.
  - `gold_in([무관], [gold]) is False`
  - `gold_in([무관, 정답], [gold]) is True`
- [ ] **Step 2: Run** `.venv/bin/python -m pytest -q tests/test_chatbot_eval.py` → FAIL (모듈 없음)
- [ ] **Step 3: Implement** `chatbot/diagnose_search.py`
  - `gold_in`은 `pipeline.score.is_hit`를 쓴다.
  - `main()`의 동작:
    1. S 묶음 10문항마다 `results/chatbot_eval_pool10.json`의 `search_queries[0]`과 원래 질문을 가져온다. 이것으로 pool 10과 20 각각에서 `search(query, k=8, contract=detect, also=[question])`을 실행한다.
    2. 리랭커 warm-up 1회 뒤, 각 검색의 시간을 잰다.
    3. 문항별로 기록한다: 정답 청크가 검색 결과에 있는지(pool 10/20), 기준선에서 인용한 청크에 정답이 있었는지(`gold_hit`), 검색 시간.
    4. 결과를 표로 `results/chatbot_search_diag.md`에 쓴다. 마지막 줄에 6.4절 규칙에 따른 판정을 적는다: "pool 20 채택 후보" 또는 "pool 10 유지", 그리고 "후보에는 있으나 인용 실패" 문항 목록.
  - pool을 바꿀 때는 `build_deps()`를 pool마다 새로 부른다. 환경변수를 바꾼 뒤 부른다.
- [ ] **Step 4: Run** 테스트 PASS. 그다음 `.venv/bin/python -m chatbot.diagnose_search`를 백그라운드로 실행한다. 보고서가 생기고 10행인지 확인한다.
- [ ] **Step 5: Commit** `feat(chatbot): search diagnosis pool10 vs pool20` (diagnose_search.py, 테스트, 보고서)

### Task 2: 평가 도구 (반복·단계별 시간·시나리오 수정) + 기준선 재측정

**Files:**
- Modify: `chatbot/run_eval.py`, `chatbot/eval_scenarios.py`
- Test: `tests/test_chatbot_eval.py`

**Interfaces:**
- Produces:
  - `majority(runs: list[list[dict]]) -> list[dict]`: 턴 키 `(scenario, turn)`별로 `status_ok`와 `gold_hit`의 다수결, `statuses` 목록(3개)을 담는다.
  - `step_seconds(rows: list[dict]) -> dict[str, float]`: LLM 단계명별 중앙값, `"search"`, `"turn"`
  - `summarize(rows_majority, all_rows) -> dict`: 키는 `status_ok_31`, `status_ok_new`, `needs_info_ok`(N4·N5), `scope_ok`(N2·S-q049), `gold_hit`, `turn_median`, `turn_max`, `cost`, `over_ask`
    - `over_ask`: 기대값이 `["answered"]`뿐인데 다수결 status가 needs_info인 턴 목록

- [ ] **Step 1: Write the failing tests**
  - `test_majority_picks_two_of_three`: 같은 턴의 status_ok가 [True, False, True]면 True다. gold_hit가 [None, None, None]이면 None이다.
  - `test_summarize_counts_targets`: 가짜 행으로 계산한다. N4 needs_info, N5 answered, N2 out_of_scope, S-q049 answered이면 `needs_info_ok == 1`, `scope_ok == 2`다. 기대값 `["answered"]`인 M1 t1이 needs_info면 `over_ask == [("M1", 1)]`이다.
  - `test_step_seconds_from_ledger`: 행 하나에 `llm_calls`(03-04 route 5.0, 05-07 answer 9.0)와 `search_sec` 4.0, `sec` 18.0이 있으면 각 중앙값이 그대로 나온다.
- [ ] **Step 2: Run** → FAIL
- [ ] **Step 3: Implement**
  - `run_eval.py`:
    - `--repeat` 기본 3, `--workers` 기본 1
    - 시작 시 `pipe.search("보험금 지급", 5, None)` 한 번으로 warm-up
    - 행마다 `search_sec`를 기록한다. `base.search`를 감싸서 잰다.
    - 결과는 실행마다 `results/chatbot_eval_<tag>_r<i>.json`으로 저장하고, `summarize` 결과를 `results/chatbot_eval_<tag>_summary.json`에 저장한다.
    - `majority`, `step_seconds`, `summarize`를 이 파일에 둔다.
  - `eval_scenarios.py`:
    - N6 `expect`를 `["answered"]`로 바꾼다.
    - 새 묶음 `X`를 추가한다. 평가 31턴과 겹치지 않는 질문이고, 둘 다 기대값은 `["answered"]`다.
      - X1: 고객 정보 없음, 주계약으로 답이 되는 질문. 예: "보험료를 못 내면 계약이 언제 효력을 잃나요?"
      - X2: 고객 가입 특약이 `[CROWN]` 하나, 특약명 없이 금액을 묻는 질문. 예: "치료 하나당 얼마 나와요?"
    - `--groups` 기본값에 `X`를 넣는다. 요약에서는 `status_ok_new`로 따로 센다.
- [ ] **Step 4: Run** 테스트 PASS
- [ ] **Step 5: 기준선 측정.** 현재 흐름 코드는 그대로 두고 실행한다.
  - 명령: `CHATBOT_POOL=10 .venv/bin/python -m chatbot.run_eval --tag base --repeat 3` (백그라운드, 약 30~40분)
  - 확인: `results/chatbot_eval_base_summary.json`이 생기고 `turn_median`이 기록돼 있다.
- [ ] **Step 6: Commit** `feat(chatbot): repeatable eval with step timings; re-measured baseline`

### Task 3: 약관 구성 목록 + 03-04 라우팅 단계

**Files:**
- Modify: `chatbot/flow.py` (CLASSIFY_*·TOOL_*·step_classify·step_tool_call 교체, run_turn), `chatbot/service.py`, `chatbot/server.py` (STEP_KO), `tests/test_chatbot_flow.py`

**Interfaces:**
- Consumes: 없음
- Produces:
  - `service.build_scope(chunks: list) -> str`: 청크 `contract` 값으로 만든다. "주계약 / 특약 N개 / 별첨 M개"를 섹션별 한 줄씩 담은 목록이다. 이름은 `run_grid.contract_names` 순서를 따른다.
  - `Deps.scope: str = ""` (새 필드)
  - `flow.MISSING = ["none", "contract", "referent"]`
  - `flow.FOLLOW_UP_DEFAULT = "답변하려면 정보가 더 필요합니다. 어느 특약(또는 어떤 치료·상황)에 대한 질문인지 알려 주세요."`
  - `flow.step_route(standalone: str, ctx: str, customer: dict | None, state: dict, deps: Deps) -> dict`
    - 반환 키: `intent`(INTENTS 중 하나), `missing`(MISSING 중 하나), `follow_up`(str), `args`(`{"query","k","contract"}`, 기존 `step_tool_call`과 같은 검증)
  - LLM step 이름: `"03-04 route"`. `ROUTE_SYSTEM`과 `ROUTE_SCHEMA`를 둔다. 스키마는 `intent`, `missing`, `follow_up`, `tool`(기존 TOOL_SCHEMA 형태)이고 모두 required다.

- [ ] **Step 1: Write the failing tests** (`tests/test_chatbot_flow.py`)
  - FakeLlm의 `"03 classify"`·`"04 tool_call"` 분기를 `"03-04 route"` 하나로 바꾼다. 기본값은 `{"intent":"payment_condition","missing":"none","follow_up":"","tool":{...기존 arguments...}}`이다.
  - `test_first_turn_calls`: 첫 턴의 호출 단계가 정렬했을 때 `["03-04 route", "05-07 answer"]`
  - `test_missing_contract_asks_without_search`: route가 `missing="contract", follow_up="어느 특약인가요?"` → `status == "needs_info"`, `answer == "어느 특약인가요?"`, `d.calls == []`, answer 단계 호출 없음, `r["state"] == {}`
  - `test_missing_contract_ignored_when_single_customer_contract`: 고객 contracts가 `NAMES[0]` 하나면 같은 route 출력이어도 검색하고 `status == "answered"`. 상태에 contract가 있을 때도 같다.
  - `test_missing_without_follow_up_uses_default`: `missing="referent", follow_up=""` → `answer == flow.FOLLOW_UP_DEFAULT`
  - `test_invalid_route_output_falls_back`: route가 `{"intent":"???","missing":"x"}`(tool 없음) → intent `"coverage"`, missing none, 검색 인자 `(standalone, 5, detect)`로 진행
  - `test_out_of_scope_beats_missing`: `intent="out_of_scope", missing="contract"` → `status == "out_of_scope"`
  - 기존 `test_out_of_scope_skips_search`, `test_overview_*`, `test_answered_*`(k 8 제한, 잘못된 특약명 대체)를 route 단계로 옮겨 유지한다.
  - `test_build_scope_lists_sections`: contract가 "주계약", "크라운치료보장특약A10", "별첨1 약관 내용 중 법 관련 인용 조문"인 Chunk 세 개 → 결과 문자열에 세 이름이 모두 있고, "특약 1개", "별첨 1개"가 들어 있다.
  - `test_route_prompt_contains_scope`: `Deps.scope="SCOPE-TEXT"`일 때 route 호출의 user 문자열에 "SCOPE-TEXT"가 들어 있다.
- [ ] **Step 2: Run** → FAIL
- [ ] **Step 3: Implement**
  - `ROUTE_SYSTEM` 내용:
    - 기존 분류 정의(7개 의도)
    - 범위 규칙: "아래 약관 구성 목록에 있는 주제(법 인용 조문·분류표 포함)는 약관 안. 다른 보험 상품(자동차·실손·생명·타사)은 out_of_scope"
    - missing 기준(스펙 6.2의 보수적 기준 그대로)
    - search_policy 도구 설명(기존 TOOL_SYSTEM)
    - few-shot 6~8개. 평가 질문과 겹치지 않아야 한다. 예: "실손보험 청구는 어떻게 해요?" → out_of_scope, "장해분류표에서 손가락 장해는?" → definition/payment_condition, "그 특약 해지하면요?"(대화 없음) → missing referent
  - `run_turn`:
    1. rewrite
    2. `step_route`
    3. `out_of_scope` → `overview` → 그다음 missing 분기 순서로 처리한다.
    4. missing 분기는 `ThreadPoolExecutor`를 쓰지 않는다. 결과 dict에 `missing` 키를 추가한다.
  - 코드 가드: missing이 `contract`이고, 고객 contracts가 정확히 1개이거나 `state.get("contract")`가 있으면 none으로 바꾼다.
  - `service.build_deps`가 `scope=build_scope(chunks)`를 넘긴다.
  - `server.STEP_KO`: `"03 classify"`와 `"04 tool_call"`을 지우고 `"03-04 route": "의도 분류·검색 결정"`을 추가한다.
- [ ] **Step 4: Run** 전체 테스트 PASS
- [ ] **Step 5: Commit** `feat(chatbot): merged 03-04 route step with missing-info check and policy scope list`

### Task 4: 05-07 답변 단계 채점 기준·출력 축소 + 단계별 추론 설정

**Files:**
- Modify: `chatbot/flow.py` (ANSWER_SYSTEM), `chatbot/llm.py`
- Test: `tests/test_chatbot_flow.py`, `tests/test_chatbot_extras.py`

**Interfaces:**
- Produces: `Llm(model=None, answer_thinking: int | None = None)`
  - `answer_thinking`의 기본값은 `CHATBOT_ANSWER_THINKING` 환경변수다. 없으면 None(기존 동작).
  - `Llm.call`은 step이 `"05-07 answer"`이고 `answer_thinking`이 None이 아니면, 자식 프로세스 환경에 `MAX_THINKING_TOKENS=str(answer_thinking)`를 넣는다.
  - 이를 위해 `chatbot/llm.py`에 `_run_claude(system, user, model, schema, extra_args, env) -> dict`를 둔다. `pipeline.evalset.call_claude`와 같은 명령을 만들고 `subprocess.run(..., env=env)`로 실행한다. `pipeline/`은 고치지 않는다.

- [ ] **Step 1: Write the failing tests**
  - `test_answer_system_has_contract_rubric` (flow): `ANSWER_SYSTEM`에 "특약마다" 문구와 grade 0 규칙이 있고, reasoning 제한 "120자"가 들어 있다.
  - `test_llm_sets_thinking_env_only_for_answer` (extras): `monkeypatch`로 `chatbot.llm._run_claude`를 가짜로 바꾸고, 받은 env를 기록한다. `Llm(answer_thinking=0)`으로 `"05-07 answer"`를 호출하면 env의 `MAX_THINKING_TOKENS == "0"`이다. `"03-04 route"`를 호출하면 그 키가 없다. 가짜는 `{"structured_output": {}, "usage": {}}`를 돌려준다.
- [ ] **Step 2: Run** → FAIL
- [ ] **Step 3: Implement**
  - ANSWER_SYSTEM 3번 규칙에 추가할 문장: "질문이 특약을 정하지 않았고 <context>에서 특약마다 금액·횟수·조건이 다르면 grade 0, follow_up에 어느 특약인지 묻는다."
  - 2번 규칙은 "reasoning은 2문장, 120자 이내"로 바꾼다.
  - `llm.py`는 위 Interfaces대로 구현한다. ledger 기록 방식은 그대로 둔다.
- [ ] **Step 4: Run** 전체 테스트 PASS
- [ ] **Step 5: Commit** `feat(chatbot): stricter grade-0 rubric, shorter reasoning, per-step thinking setting`

### Task 5: 개선판 측정, pool·추론 설정 결정, 보고서

**Files:**
- Create: `chatbot/compare_eval.py`, `results/chatbot_upgrade_report.md`
- Test: `tests/test_chatbot_eval.py`

**Interfaces:**
- Consumes:
  - Task 2의 `summarize` 결과 파일 `results/chatbot_eval_<tag>_summary.json`
  - Task 1의 `results/chatbot_search_diag.md` 판정
- Produces: `compare(base: dict, new: dict) -> str`. 두 요약을 받아 항목·기준선·개선판·목표 4열의 Markdown 표를 만든다. 목표 달성 여부를 ✓/✗로 표시한다.

- [ ] **Step 1: Write the failing test** `test_compare_marks_targets`: base `status_ok_31=26`, new `status_ok_31=30` → 해당 행에 "26", "30", "✓"가 들어 있다. new `turn_median=22.0` → 시간 행에 "✗"가 들어 있다.
- [ ] **Step 2: Run** → FAIL
- [ ] **Step 3: Implement** `compare_eval.py`
  - 목표값은 Global Constraints의 값을 그대로 쓴다.
  - `main(base_tag, new_tag)`가 표를 출력한다.
- [ ] **Step 4: 개선판 측정** (모두 백그라운드)
  - `CHATBOT_POOL=10 .venv/bin/python -m chatbot.run_eval --tag up10 --repeat 3`
  - Task 1 판정이 "pool 20 채택 후보"면 `CHATBOT_POOL=20 … --tag up20 --repeat 3`도 실행한다.
  - 답변 단계 출력 토큰 중앙값이 기준선의 절반보다 많으면 `CHATBOT_ANSWER_THINKING=0 … --tag up10t0 --repeat 3`을 실행한다.
  - 채택 규칙(스펙 6.4·6.7): pool 20과 thinking 0은 status_ok와 gold_hit가 나빠지지 않고 `turn_median`이 20초 이하일 때만 채택한다. 채택한 설정을 `service.py` 기본값과 `llm.py` 기본값에 반영한다.
- [ ] **Step 5: 보고서 작성** `results/chatbot_upgrade_report.md`
  - `compare` 표
  - 단계별 시간 표
  - Task 1 진단 요약
  - 과잉 되묻기 목록(`over_ask`)과 needs_info를 허용한 턴의 변화
  - few-shot 교체 사실
  - 채택하거나 버린 설정과 그 이유
- [ ] **Step 6: Run** 전체 테스트 PASS
- [ ] **Step 7: Commit** `feat(chatbot): upgrade report and adopted settings`
