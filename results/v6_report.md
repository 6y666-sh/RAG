# v6 report — parser-diverse rank-2 passage (no LLM)

- Base: submission_v4_safe_plus.json; questions: 250; build time 36s; LLM calls: 0
- Questions that received an alt at rank 2: **1** (q043)
- Decisions: inserted 1, near_duplicate 249
- Alt parser among inserted: pymupdf4llm 1
- Inserted alts whose rank-1 is a table / appendix chunk: 1 table, 0 appendix, 1 either

## Local eval (data/eval_v2.json, official rule)

- submission_v4_safe_plus.json: MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- v6: MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- Eval questions whose rank moved: none
- Eval questions with an inserted alt: 0; the alt alone hits gold on 0
- Sanity over all eval questions with an alt candidate (inserted or not): 74; the alt alone hits on 74

## Quote-not-found questions (v4 quote vs alt)

| id | v4 status | decision | parser | alt cov of rank-1 | body cov (fwd, rev) | quote cov rank-1 | quote cov alt | quote found in alt |
|---|---|---|---|---|---|---|---|---|
| q060 | not_found | near_duplicate | markitdown | 1.0 | (1.0, 0.9412) | 1.0 | 1.0 | True |
| q066 | not_found | near_duplicate | pymupdf4llm | 0.9605 | (0.9605, 0.8852) | 1.0 | 1.0 | True |
| q123 | not_found | near_duplicate | markitdown | 1.0 | (1.0, 0.5602) | 0.6842 | 0.8026 | False |

## Inserted alts

| id | parser | rank-1 page | alt page | alt cov of rank-1 | body cov (fwd, rev) | table | appendix | rank-1 | alt |
|---|---|---|---|---|---|---|---|---|---|
| q043 | pymupdf4llm | 25 | 25 | 0.5949 | (0.5949, 0.1339) | True | False | [주계약] &lt; 예시 &gt; 환급금 내역서 - 해약환급금 환급금 내역서 - 공제금액 - 원금 환급금 내역서 - 공제금액 - 이자 환급금 내… | 보험계약자는 보험계약의 해약환급금 범위 내에서 보험계약대출을 받을 수 있습니다. < 예시 > 환급금 내역서 해약환급금 공제금액 실수령액 해약환급… |
