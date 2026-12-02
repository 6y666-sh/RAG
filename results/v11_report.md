# v11 report — composite answer windows + Sonnet second answerability pass

- Baseline: submission_v10_answerable.json; output: submission_v11_deeper.json
- Sonnet (claude-sonnet-5-5) judged all 250 questions on the v10 contexts with the v10 step-1 prompt.
- Flags: both models 7, Opus (v10) only 9, **Sonnet only 4**
- Targets: v10_leftover 11, sonnet_only 4, multi_part 21; skipped for budget: none
- Composite windows built: 24 / 36 (quotes complete: 36)
- Decisions: pick_is_rank1: 21, no_window: 10, window_in_rank1: 2, picked_other: 1, runs_disagree: 1, accepted: 1
- Accepted changes: **1**
- Eval-guard reverts: none
- LLM cost of this task (all v11 calls, data/cache/llm_v11/): $8.92

## Sonnet vs Opus flags

| id | Opus v10 flags | Sonnet flags | Sonnet answer_in | v11 group |
|---|---|---|---|---|
| q001 | - | below | B | sonnet_only |
| q020 | below | - | A | v10_leftover |
| q034 | - | below | B | sonnet_only |
| q037 | incomplete | incomplete | A | - |
| q056 | below | - | A | v10_leftover |
| q060 | below | - | A | - |
| q087 | below | - | A | v10_leftover |
| q097 | below | - | A | v10_leftover |
| q107 | below | below | E | v10_leftover |
| q108 | below | - | A | v10_leftover |
| q123 | incomplete | - | A | multi_part |
| q138 | below | - | A | - |
| q153 | - | below | B | sonnet_only |
| q209 | incomplete | incomplete | A | v10_leftover |
| q216 | below | below | B | v10_leftover |
| q218 | - | below | B | sonnet_only |
| q222 | below | below | B | - |
| q224 | incomplete | incomplete | A | v10_leftover |
| q231 | below | - | A | v10_leftover |
| q236 | incomplete | incomplete | A | v10_leftover |

Sonnet-only: q001, q034, q153, q218

## Regression guard (data/eval_v2.json)

- submission_v10_answerable.json: MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- v11: MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- Eval questions touched: none
- Eval questions whose rank moved: none

## Accepted changes

### q034 (sonnet_only) — 어깨뼈나 골반뼈에 뚜렷한 기형이 남은 경우와 쇄골·흉골·갈비뼈에 기형이 남은 경우의 지급률은 각각 얼마인가요?

- new rank-1 (current `ctx1`, old rank 2): 14) ‘추간판탈출증으로 인한 약간의 신경 장해’란 추간판탈출증이 확인되고 신경생리검사에서 명확 한 신경근병증의 소견이 지속되는 경우 방사통 추간판탈출증, 척추종양, 척추감염 등 척추신경에 생긴 병변으로 인해 대퇴부나 허리에서 허벅다리 뒤쪽 한가운데까지 좌골 신경의 영역을 따라 퍼지는 통증 7. 체간골의 장해 가. 장해의 분류 장해의 분류 지급률 1) 어깨뼈(견갑골)나 골반뼈(장골, 제2천추 이하의 천골, 미골, 좌골 포함)에 뚜렷 한 기형을 남긴 때 2) 빗장…
- old rank-1: [별첨2 표 3. 장해분류표] 7. 체간골의 장해 가. 장해의 분류 장해의 분류 지급률 1) 어깨뼈(견갑골)나 골반뼈(장골, 제2천추 이하의 천골, 미골, 좌골 포함)에 한 기형을 남긴 때 남긴 때 뚜렷 15 2) 빗장뼈(쇄골), 가슴뼈(흉골), 갈비뼈(늑골)에 뚜렷한 기형을 10
- quotes: 1) 어깨뼈(견갑골)나 골반뼈(장골, 제2천추 이하의 천골, 미골, 좌골 포함)에 한 기형을 남긴 때 남긴 때 뚜렷 15 / 2) 빗장뼈(쇄골), 가슴뼈(흉골), 갈비뼈(늑골)에 뚜렷한 기형을 10
- Opus seed 0 pick c002: 이 질문은 두 지급률을 묻고, c002의 '7. 체간골의 장해' 분류표에 둘 다 그대로 적혀 있습니다. 어깨뼈(견갑골)나 골반뼈에 뚜렷한 기형을 남긴 때는 15이고, 빗장뼈(쇄골)·가슴뼈(흉골)·갈비뼈(늑골)에 뚜렷한 기형을 남긴 때는 10입니다. 같은 표가 c001과 c048에도 있지만, c001은 항목 문장의 글자 순서가 뒤섞이고 일부가 빠져 있습니다. c048은 같은 표를 담고 있으나 뒤쪽 판정기준 문장이 중간에 잘려 있습니다. 그래서 표와 그 뒤 문장까지 온전한 c002를 골랐습니다.
- Opus seed 1 pick c002: c002에는 체간골 장해의 분류가 온전하게 적혀 있습니다. 어깨뼈나 골반뼈에 뚜렷한 기형을 남긴 때는 15%, 빗장뼈(쇄골)·가슴뼈(흉골)·갈비뼈(늑골)에 뚜렷한 기형을 남긴 때는 10%입니다. c048에도 같은 내용이 온전히 들어 있습니다. c001은 문장 순서가 뒤섞여 있어 고르지 않았습니다.

## All targets

| id | group | quotes complete | window | candidates | picks | decision |
|---|---|---|---|---|---|---|
| q020 | v10_leftover | True | p59 c041 | 64 | c001 | pick_is_rank1 |
| q056 | v10_leftover | True | - | 69 | - | no_window |
| q087 | v10_leftover | True | - | 54 | - | no_window |
| q097 | v10_leftover | True | p59 c041 | 63 | c001 | pick_is_rank1 |
| q107 | v10_leftover | True | p207 c052 | 52 | c047 | picked_other |
| q108 | v10_leftover | True | - | 58 | - | no_window |
| q209 | v10_leftover | True | p53 c035 | 42 | c001 | pick_is_rank1 |
| q216 | v10_leftover | True | - | 60 | - | no_window |
| q224 | v10_leftover | True | - | 72 | - | no_window |
| q231 | v10_leftover | True | p71 c001 | 65 | - | window_in_rank1 |
| q236 | v10_leftover | True | - | 51 | - | no_window |
| q001 | sonnet_only | True | - | 64 | c002 / c001 | runs_disagree |
| q034 | sonnet_only | True | - | 75 | c002 / c002 | accepted |
| q153 | sonnet_only | True | p91 c034 | 61 | c001 | pick_is_rank1 |
| q218 | sonnet_only | True | p261 c047 | 62 | c001 | pick_is_rank1 |
| q006 | multi_part | True | p156 c064 | 64 | c001 | pick_is_rank1 |
| q032 | multi_part | True | p17 c055 | 70 | c001 | pick_is_rank1 |
| q042 | multi_part | True | p45 c060 | 60 | c001 | pick_is_rank1 |
| q061 | multi_part | True | p225 c034 | 34 | c001 | pick_is_rank1 |
| q068 | multi_part | True | p209 c043 | 52 | c001 | pick_is_rank1 |
| q077 | multi_part | True | p93 c060 | 60 | c001 | pick_is_rank1 |
| q123 | multi_part | True | p123 c001 | 59 | - | window_in_rank1 |
| q128 | multi_part | True | p278 c051 | 70 | c001 | pick_is_rank1 |
| q132 | multi_part | True | p195 c011 | 11 | c001 | pick_is_rank1 |
| q133 | multi_part | True | p63+64 c053 | 53 | c001 | pick_is_rank1 |
| q135 | multi_part | True | p40 c070 | 70 | c001 | pick_is_rank1 |
| q147 | multi_part | True | - | 75 | - | no_window |
| q177 | multi_part | True | - | 69 | - | no_window |
| q180 | multi_part | True | p188 c019 | 26 | c001 | pick_is_rank1 |
| q184 | multi_part | True | - | 50 | - | no_window |
| q187 | multi_part | True | p246 c044 | 76 | c001 | pick_is_rank1 |
| q192 | multi_part | True | p207 c048 | 50 | c001 | pick_is_rank1 |
| q217 | multi_part | True | - | 52 | - | no_window |
| q221 | multi_part | True | p190 c018 | 26 | c001 | pick_is_rank1 |
| q228 | multi_part | True | p188 c023 | 26 | c001 | pick_is_rank1 |
| q233 | multi_part | True | p79 c045 | 70 | c001 | pick_is_rank1 |
