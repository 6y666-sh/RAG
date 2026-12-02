# v5 report — wide candidate pool (bge top-40) + Opus re-pick

- Questions: 250; baseline for comparisons: submission_v4_safe_plus.json
- Rank-1 changes vs baseline: **2** (q164, q188)
- Questions whose top-5 gained a passage not in the baseline top-5 at all: **127**
- Questions whose final top-5 holds a chunk outside the v3 candidate pool (hybrid top-30): 60; of which rank-1: 0
- Window questions: q102 kept v4, q107 kept v4, q117 kept v4, q162 kept v4, q172 kept v4, q217 kept v4
- LLM cost of this task (new calls): $21.18; build time 365s

## Candidate recall on the local eval (74 questions; gold-hit chunk in the list)

| candidate list | recall | missing |
|---|---|---|
| v5 bge top-20 (Fusion3+rewrites, pool 40) | 1.0000 | - |
| v5 bge top-40 (shown to Opus) | 1.0000 | - |
| v2/v3 bge top-20 (hybrid pool 30; v2 Opus list) | 1.0000 | - |
| v2/v3 bge top-30 (v3 vote list) | 1.0000 | - |

## Regression guard (data/eval_v2.json, official rule)

- submission_v4_safe_plus.json: MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- v5: MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- Eval questions whose rank moved: none

## Rank-1 changes

| id | question | new top-1 id | bge rank | in v3 pool | old top-1 | new top-1 |
|---|---|---|---|---|---|---|
| q164 | 발작이 한 달에 5번 이상 심하게 오는 경우가 반년 넘게 이어지면 어느 정도의 뇌전증 장해로 분류되나요? | `docling-00759` | 1 | True | [별첨2 표 3. 장해분류표] 4) 뇌전증 - 라) "뚜렷한 뇌전증 발작"이라 함은 월 5회 이상의 중증발작 또는 월 10회 이상의 경증발작이 연 6개월 이상의 … | [별첨2 표 3. 장해분류표] 4) 뇌전증 - 가) "뇌전증"이라 함은 돌발적 뇌파이상을 나타내는 뇌질환으로 발작(경련, 의식장해 등)을 반복 하는 것을 말한다.… |
| q188 | 특약은 다 들어야 하는 건가요, 아니면 골라서 들어도 되나요? 안 든 특약 보장도 받을 수 있어요? | `docling-00250` | 1 | True | [주계약] 5. 약관을 쉽게 이용 할 수 있는 꿀팁 아래 7가지 꿀팁을 활용하시면 약관을 보다 쉽고 편리하게 이용할 수 있습니다. 1 '약관 요약서'에서 계약 일… | [보철치료보장특약A10] 제13조(특약의 성립) ① 이 특약은 주계약을 체결할 때 계약자의 청약과 회사의 승낙으로 주계 약에 부가하여 이루어집니다. ② 회사는 피… |
