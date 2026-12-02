# v12 report — co-occurrence windows for multi-part / unresolved questions

- Baseline: submission_v10_answerable.json; output: submission_v12_cooccur.json
- Targets: 36 (v11 targets; parts = v11 Opus quotes)
- Window search: 500 chars, step 50 (snapped to line heads), PyMuPDF raw + docling page text; score = min part coverage + 0.05 x question coverage; named-rider questions restricted to rider pages.
- Targets with any window min-part coverage >= 0.6: **31** / 36; best-window page type: clause 17, guide/summary 3, table 11
- Of those, best window already covered by rank 1 (>= 0.9): 1
- Windows judged (top 3, not covered by rank 1, distinct): 67 by type: clause 36, guide/summary 7, table 24
- Decisions: rank1_kept: 27, no_window: 5, accepted: 4
- Accepted changes: **4**
- Eval-guard reverts: none
- LLM cost of this task (all v12 calls, data/cache/llm_v12/): $1.84

## Regression guard (data/eval_v2.json)

- submission_v10_answerable.json: MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- v12: MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- Eval questions touched: none
- Eval questions whose rank moved: none

## Accepted changes

### q107 — 특정신체부위·질병보장제한부 인수특약에서 면책기간, 특정신체부위, 특정질병은 각각 무슨 뜻인가요?

- new rank-1 (docling p207 table, min-part coverage 1.00): 2. 피보험자 : 보험사고의 대상이 되는 사람을 말하며, 이 특약의 피보험자는 "해당계약"의 피보험자로 합니다. 다만, 해당계약의 피보험자가 2인 이상 인 경우 아래와 같습니다. 2인(3인, 多인) 보장보험에서의 피보험자 이 특약을 2인(3인, 多인) 보장보험에 부가할 경우 이 특약의 피보험자는 보 험금의 지급사유 발생 대상이 되는 피보험자 중 건강상태가 회사가 정한 기 준에 적합하지 않은 피보험자로 합니다. 3. 면책기간 : 이 특약에 따라 특정신체부위 또는 …
- old rank-1: [특정신체부위·질병보장제한부 인수특약] 제2조(용어의 정의) 4. 특정신체부위 : <부표1> "특정신체부위분류표" 중에서 회사가 지정한 부 위를 말합니다. 5. 특정질병 : <부표2> "특정질병분류표" 중에서 회사가 지정한 질병을 말합 니다. 6. 재해 : <부표3> 재해분류표에서 정한 재해를 말합니다. 7. 유사계약 : 보험업법 제97조(보험계약의 체결 또는 모집에 관한 금지행위) 제1항 제5호 및 동법 시행령 제43조의2(보험계약의 체결 또는 모집에 관 한 …
- Opus (rank-1 first) → window: 질문은 면책기간, 특정신체부위, 특정질병 세 용어의 정의를 묻습니다. B에는 3호(면책기간: 특정신체부위 또는 특정질병에 대한 보험금을 지급하지 않는 기간), 4호(특정신체부위: <부표1> 특정신체부위분류표 중 회사가 지정한 부위), 5호(특정질병: <부표2> 특정질병분류표 중 회사가 지정한 질병)가 모두 적혀 있습니다. 또한 '특정신체부위·질병보장제한부 인수특약'이라는 특약 이름도 문단 안에 있습니다. A에는 4호와 5호만 있고 면책기간 정의가 없습니다.
- Opus (window first) → window: A에는 세 가지 정의가 모두 그대로 적혀 있습니다. 면책기간은 '이 특약에 따라 특정신체부위 또는 특정질병에 대한 보험금을 지급하지 않는 기간', 특정신체부위는 '<부표1> 특정신체부위분류표 중 회사가 지정한 부위', 특정질병은 '<부표2> 특정질병분류표 중 회사가 지정한 질병'입니다. B는 같은 특약의 제2조이지만 3호 면책기간 정의가 빠져 있어 답이 완전하지 않습니다.

### q209 — 가입 때 건강 서류를 보고 보험사가 승낙했는데 그 서류에 적힌 병으로 사고가 났다면 계약을 해지하거나 보장을 줄일 수 있나요?

- new rank-1 (docling p53 clause, min-part coverage 1.00): 알린 경우에는 회사가 별도로 정하는 방법에 따라 계약을 해지하거나 보장을 제한할 수 있습니다. 그러나 다음 중 한 가지에 해당되는 때에는 계약 을 해지하거나 보장을 제한할 수 없습니다. 1. 회사가 최초계약 체결 당시에 그 사실을 알았거나 과실로 인하여 알 지 못하였을 때 2. 회사가 그 사실을 안 날부터 1개월 이상 지났거나 또는 보장개시일 부터 보험금 지급사유가 발생하지 않고 2년(진단계약의 경우 질병에 대하여는 1년)이 지났을 때 3. 최초계약 체결일부터 …
- old rank-1: [주계약] 제14조(계약 전 알릴 의무 위반의 효과) 4. 회사가 이 계약을 청약할 때 피보험자의 건강상태를 판단할 수 있는 기초자료(건강진단서 사본 등)에 따라 승낙한 경우에 건강진단서 사 본 등에 명기되어 있는 사항으로 보험금 지급사유가 발생하였을 때 (계약자 또는 피보험자가 회사에 제출한 기초자료의 내용 중 중요사 항을 고의로 사실과 다르게 작성한 때에는 계약을 해지하거나 보장 을 제한할 수 있습니다) 5. 보험설계사 등이 계약자 또는 피보험자에게 고지할 …
- Opus (rank-1 first) → window: B는 "다음 중 한 가지에 해당되는 때에는 계약을 해지하거나 보장을 제한할 수 없습니다"라는 앞 문장과 4호(건강진단서 사본 등 기초자료로 승낙했고 그 서류에 적힌 사항으로 지급사유가 생긴 경우)를 함께 담고 있습니다. 고의로 사실과 다르게 적은 경우의 예외도 들어 있어 질문의 답이 온전합니다. A는 4호만 있고 '해지·제한할 수 없다'는 결론 문장이 없습니다.
- Opus (window first) → window: 질문은 가입 때 낸 건강 서류(건강진단서 사본 등)를 보고 보험사가 승낙했고, 그 서류에 적힌 병으로 사고가 났을 때 계약을 해지하거나 보장을 줄일 수 있는지 묻습니다. 답은 제14조 4호에 있습니다. 이 경우에는 해지하거나 보장을 제한할 수 없고, 다만 제출한 서류의 중요한 내용을 일부러 사실과 다르게 적었다면 해지하거나 제한할 수 있습니다. A는 "다음 중 한 가지에 해당되는 때에는 계약을 해지하거나 보장을 제한할 수 없습니다"라는 앞 문장과 4호를 함께 담고 있어 답이 완전합니다. B에도 4호는 있지만 이 앞 문장이 빠져 있어…

### q224 — 병원에서 본 치료를 위해 임시방편으로 먼저 해 둔 처치도 치료비 명목의 보험금 대상이 되나요?

- new rank-1 (docling p43 table, min-part coverage 1.00): 의료법 제3조(의료기관)에 규정(<별첨1> 참조)한 종합 병원 소속 전문의 중에서 정하며, 보험금 지급사유 판정에 드는 의료비 용은 회사가 전액 부담합니다. ⑫ 계약자와 회사가 보험료 납입면제사유에 대해 합의하지 못할 때는 계약 자와 회사가 함께 제3자를 정하고 그 제3자의 의견에 따를 수 있습니 다. 제3자는 의료법 제3조(의료기관)에 규정(<별첨1> 참조)한 종합병원 소속 전문의 중에서 정하며, 보험료 납입면제 사유 판정에 드는 의료비 용은 회사가 전액 부담…
- old rank-1: [주계약] 제4조(보험금 지급에 관한 세부규정) 1. 「치아치료보장개시일 전에 치아관련 질병이 진단확정된 치아」에 대 하여 해당 치아치료를 받거나 발치한 경우 2. 치석제거(스케일링)치료보장개시일 전에 치석제거(스케일링)치료를 진단확정 받은 경우 3. 파노라마촬영보장개시일 전에 파노라마 촬영을 진단확정 받은 경우 4. 다른 치아치료를 위하여 임시 치아치료를 한 경우
- Opus (rank-1 first) → window: 답은 '지급하지 않는다'입니다. B에는 "⑬ 제3조(보험금의 지급사유)의 경우 다음 각 호에 해당하는 때에는 해당 치료보험금을 지급하지 않습니다"라는 문장과 4호 "다른 치아치료를 위하여 임시 치아치료를 한"이 함께 적혀 있습니다. 4호 끝의 '경우'만 잘렸고 답의 핵심은 온전합니다. A에는 4호가 끝까지 적혀 있지만 '보험금을 지급하지 않는다'는 문장이 없어서 지급 여부를 판단할 수 없습니다. 따라서 B를 고릅니다.
- Opus (window first) → window: A에는 ⑬항의 "다음 각 호에 해당하는 때에는 해당 치료보험금을 지급하지 않습니다"와 4호 "다른 치아치료를 위하여 임시 치아치료를 한"이 함께 있어 임시 처치는 보험금 대상이 아니라는 답을 담고 있음(끝의 '경우'만 잘림). B는 4호 문장은 온전하지만 이 항목들이 지급하지 않는 사유라는 머리 문장이 없어, 대상이 되는지 여부에 대한 답이 없음.

### q231 — 금융회사가 법을 어기고 계약을 맺었을 때 소비자가 해지를 요구하면, 회사는 며칠 안에 받아들일지 답해야 하나요?

- new rank-1 (docling p247 clause, min-part coverage 0.82): ① 금융소비자는 금융상품판매업자등이 제17조제3항, 제18조제2항, 제19조제1항ㆍ제 3항, 제20조제1항 또는 제21조를 위반하여 대통령령으로 정하는 금융상품에 관한 계약을 체결한 경우 5년 이내의 대통령령으로 정하는 기간 내에 서면등으로 해당 계약의 해지를 요구할 수 있다. 이 경우 금융상품판매업자등은 해지를 요구받은 날 부터 10일 이내에 금융소비자에게 수락여부를 통지하여야 하며, 거절할 때에는 거 절사유를 함께 통지하여야 한다. ② 금융소비자는 금융상품판…
- old rank-1: [주계약] 제30조의2(위법계약의 해지) ① 계약자는 금융소비자 보호에 관한 법률 제47조(<별첨1> 참조) 및 관련 규정이 정하는 바에 따라 계약체결에 대한 회사의 법위반사항이 있는 경우 계약체결일부터 5년 이내의 범위에서 계약자가 위반사항을 안 날 부터 1년 이내에 계약해지요구서에 증빙서류를 첨부하여 위법계약의 해지를 요구할 수 있습니다. ② 회사는 해지요구를 받은 날부터 10일 이내에 수락여부를 계약자에 통 지하여야 하며, 거절할 때에는 거절 사유를 함께 …
- Opus (rank-1 first) → window: 두 문단 모두 해지 요구를 받은 날부터 10일 이내에 수락 여부를 알려야 한다고 적혀 있어 답이 됩니다. 질문은 '금융회사가 법을 어기고 계약을 맺었을 때 소비자가 해지를 요구하는' 경우를 묻고 있습니다. 이 표현은 금융소비자보호법 제47조 원문인 B의 '금융소비자', '금융상품판매업자등이 … 위반하여 … 계약을 체결한 경우'와 더 잘 맞습니다. A는 '계약자'와 '회사'라는 약관 용어를 씁니다. B에는 '해지를 요구받은 날부터 10일 이내에 금융소비자에게 수락여부를 통지하여야 하며'라는 답 문장이 잘리지 않고 들어 있습니다.
- Opus (window first) → window: A와 B 모두 해지를 요구받은 날부터 10일 이내에 수락 여부를 알려야 한다고 적혀 있습니다. 질문은 '금융회사', '소비자'라고 묻는데, 이 표현은 A(금융소비자보호법 제47조 원문)의 '금융상품판매업자등', '금융소비자'와 맞습니다. 또 A에는 법 위반 조항, 해지 요구 기간(5년 이내), 10일 이내 통지까지 한 문단에 온전히 들어 있습니다. B는 약관 조항이라 '회사', '계약자'로 적혀 있습니다.

## Per target

| id | v11 group | parts | best window (source p, type) | best min-cov | in rank 1 | judged windows: verdicts | decision |
|---|---|---|---|---|---|---|---|
| q020 | v10_leftover | 1 | docling p59 table | 1.00 | False | p59 1.00: rank1; p59 0.71: rank1 | rank1_kept |
| q056 | v10_leftover | 3 | - | - | - | - | no_window |
| q087 | v10_leftover | 3 | - | - | - | - | no_window |
| q097 | v10_leftover | 1 | docling p59 table | 1.00 | False | p59 1.00: rank1; p59 0.71: rank1 | rank1_kept |
| q107 | v10_leftover | 3 | docling p207 table | 1.00 | False | p207 1.00: window/window | accepted |
| q108 | v10_leftover | 3 | docling p26 guide/summary | 1.00 | False | p26 1.00: rank1; p26 1.00: rank1 | rank1_kept |
| q209 | v10_leftover | 2 | docling p53 clause | 1.00 | False | p53 1.00: window/window; p132 0.64: rank1 | accepted |
| q216 | v10_leftover | 2 | docling p49 clause | 0.66 | False | p49 0.66: rank1; p49 0.62: rank1 | rank1_kept |
| q224 | v10_leftover | 2 | docling p43 table | 1.00 | False | p43 1.00: window/window; p43 1.00: window/window; p125 0.85: rank1 | accepted |
| q231 | v10_leftover | 1 | docling p71 table | 1.00 | True | p71 1.00: rank1; p247 0.82: window/window; p72 0.71: rank1 | accepted |
| q236 | v10_leftover | 3 | - | - | - | - | no_window |
| q001 | sonnet_only | 3 | pymupdf p179 clause | 0.69 | False | p179 0.69: rank1; p160 0.61: rank1 | rank1_kept |
| q034 | sonnet_only | 2 | docling p277 table | 1.00 | False | p277 1.00: rank1; p276 1.00: rank1 | rank1_kept |
| q153 | sonnet_only | 2 | docling p91 table | 1.00 | False | p91 1.00: rank1; p41 0.79: rank1; p94 0.67: rank1 | rank1_kept |
| q218 | sonnet_only | 1 | docling p261 clause | 1.00 | False | p261 1.00: rank1; p261 1.00: rank1 | rank1_kept |
| q006 | multi_part | 2 | docling p156 clause | 1.00 | False | p156 1.00: rank1 | rank1_kept |
| q032 | multi_part | 1 | docling p17 guide/summary | 1.00 | False | p17 1.00: rank1; p41 0.81: rank1; p17 0.74: rank1 | rank1_kept |
| q042 | multi_part | 2 | docling p45 clause | 1.00 | False | p45 1.00: rank1; p160 0.70: rank1 | rank1_kept |
| q061 | multi_part | 3 | docling p225 clause | 1.00 | False | p225 1.00: rank1; p225 1.00: rank1 | rank1_kept |
| q068 | multi_part | 1 | pymupdf p209 clause | 1.00 | False | p209 1.00: rank1; p211 0.62: rank1; p208 0.61: rank1 | rank1_kept |
| q077 | multi_part | 2 | docling p93 clause | 1.00 | False | p93 1.00: rank1; p94 0.75: rank1 | rank1_kept |
| q123 | multi_part | 2 | docling p123 table | 1.00 | False | p123 1.00: rank1 | rank1_kept |
| q128 | multi_part | 2 | docling p278 clause | 1.00 | False | p278 1.00: rank1; p278 0.81: rank1 | rank1_kept |
| q132 | multi_part | 1 | docling p195 clause | 1.00 | False | p195 1.00: rank1; p195 1.00: rank1 | rank1_kept |
| q133 | multi_part | 2 | docling p63 clause | 1.00 | False | p63 1.00: rank1; p64 0.74: rank1; p104 0.74: rank1 | rank1_kept |
| q135 | multi_part | 1 | docling p40 table | 1.00 | False | p40 1.00: rank1; p40 1.00: rank1; p16 0.99: rank1 | rank1_kept |
| q147 | multi_part | 2 | docling p79 clause | 0.85 | False | p79 0.85: rank1; p41 0.85: rank1 | rank1_kept |
| q177 | multi_part | 2 | docling p270 table | 1.00 | False | p270 1.00: rank1; p270 0.69: rank1; p279 0.67: rank1 | rank1_kept |
| q180 | multi_part | 1 | docling p187 clause | 1.00 | False | p187 1.00: rank1; p188 1.00: rank1 | rank1_kept |
| q184 | multi_part | 3 | - | - | - | - | no_window |
| q187 | multi_part | 1 | docling p245 clause | 1.00 | False | p245 1.00: rank1; p246 1.00: rank1 | rank1_kept |
| q192 | multi_part | 1 | docling p206 table | 1.00 | False | p206 1.00: rank1; p207 0.94: rank1 | rank1_kept |
| q217 | multi_part | 3 | - | - | - | - | no_window |
| q221 | multi_part | 2 | docling p190 clause | 1.00 | False | p190 1.00: rank1; p190 0.70: rank1 | rank1_kept |
| q228 | multi_part | 2 | docling p188 clause | 1.00 | False | p188 1.00: rank1 | rank1_kept |
| q233 | multi_part | 1 | pymupdf p17 guide/summary | 1.00 | False | p17 1.00: rank1; p17 0.90: rank1; p41 0.85: rank1 | rank1_kept |
