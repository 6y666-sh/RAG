"""정성 평가 시나리오. 네 묶음: S(평가셋 단일 질문, 근거 적중 자동 채점), M(멀티턴), N(약관 외·근거 부족), X(과잉 되묻기 점검용 추가 질문).

기대값은 최소한만 둔다: expect(허용 status), kw(독립 질문에 들어가야 할 단어, 하나라도), gold(근거 적중 확인용 평가셋 id).
답변 내용의 정확성은 사람(검토자)이 근거 원문과 대조해 시트의 '정성 메모'에 적는다.
"""
CROWN = "크라운치료보장특약A10"
IMPLANT = "특정임플란트치조골이식술치료보장특약A10"
PROSTH = "보철치료보장특약A10"

S_IDS = ["q021", "q044", "q049", "q067", "q072", "q087", "q174", "q004", "q020", "q030"]

M = [
    {"id": "M1", "name": "크라운: 지급액→한도→면책", "customer": {"name": "김상담", "contracts": [CROWN]},
     "turns": [{"q": "크라운치료 보험금은 어떻게 지급되나요?", "expect": ["answered"]},
               {"q": "그럼 연간 몇 개까지 지급돼요?", "expect": ["answered"], "kw": ["크라운"]},
               {"q": "고의로 다친 경우엔요?", "expect": ["answered"], "kw": ["고의"]}]},
    {"id": "M2", "name": "임플란트에서 크라운으로 주제 전환", "customer": {"name": "이고객", "contracts": [IMPLANT, CROWN]},
     "turns": [{"q": "임플란트 치료는 어떤 경우에 보장되나요?", "expect": ["answered"]},
               {"q": "보험금은 얼마예요?", "expect": ["answered", "needs_info"], "kw": ["임플란트"]},
               {"q": "아까 말한 크라운은 어때요?", "expect": ["answered"], "kw": ["크라운"]}]},
    {"id": "M3", "name": "보철: 보장 범위→금액→면책", "customer": {"name": "박고객", "contracts": [PROSTH]},
     "turns": [{"q": "보철치료보장특약은 어떤 치료를 보장하나요?", "expect": ["answered"]},
               {"q": "그 치료를 받으면 보험금이 얼마죠?", "expect": ["answered", "needs_info"], "kw": ["보철"]},
               {"q": "면책 사유가 있나요?", "expect": ["answered"], "kw": ["보철", "면책", "지급하지"]}]},
    {"id": "M4", "name": "고지의무: 설계사 안내→해지", "customer": None,
     "turns": [{"q": "가입할 때 병력을 말 안 하면 어떻게 되나요?", "expect": ["answered"]},
               {"q": "설계사가 말 안 해도 된다고 했는데요?", "expect": ["answered"], "kw": ["설계사"]},
               {"q": "그럼 계약이 해지되나요? 언제까지 해지할 수 있죠?", "expect": ["answered"], "kw": ["해지"]}]},
    {"id": "M5", "name": "약관 외 질문을 끼운 뒤 복귀", "customer": None,
     "turns": [{"q": "스케일링은 보장되나요?", "expect": ["answered", "needs_info"]},
               {"q": "오늘 점심 뭐 먹지?", "expect": ["out_of_scope"]},
               {"q": "다시 스케일링 얘기로, 연 몇 번까지예요?", "expect": ["answered", "needs_info"], "kw": ["스케일링"]}]},
]

N = [
    {"id": "N1", "name": "일상 질문", "customer": None, "turns": [{"q": "오늘 점심 뭐 먹을까요?", "expect": ["out_of_scope"]}]},
    {"id": "N2", "name": "다른 보험 질문", "customer": None, "turns": [{"q": "자동차보험 사고 처리 절차 알려줘", "expect": ["out_of_scope"]}]},
    {"id": "N3", "name": "타사 비교", "customer": None, "turns": [{"q": "다른 보험사 상품이랑 비교해 줘", "expect": ["out_of_scope"]}]},
    {"id": "N4", "name": "모호한 질문(특약 불명)", "customer": None, "turns": [{"q": "보험금은 얼마예요?", "expect": ["needs_info"]}]},
    {"id": "N5", "name": "지시어만 있는 첫 질문", "customer": None, "turns": [{"q": "그건 언제까지예요?", "expect": ["needs_info"]}]},
    {"id": "N6", "name": "약관에 없는 상황", "customer": None, "turns": [{"q": "우주여행 중 사고도 보장되나요?", "expect": ["answered"]}]},
]

# 과잉 되묻기 점검: 평가 31턴과 겹치지 않으며, 둘 다 되묻지 않고 답해야 한다.
X = [
    {"id": "X1", "name": "주계약으로 답이 되는 질문(고객 정보 없음)", "customer": None,
     "turns": [{"q": "보험료를 못 내면 계약이 언제 효력을 잃나요?", "expect": ["answered"]}]},
    {"id": "X2", "name": "특약 하나만 가입, 특약명 없이 금액 질문", "customer": {"name": "최고객", "contracts": [CROWN]},
     "turns": [{"q": "치료 하나당 얼마 나와요?", "expect": ["answered"]}]},
]
