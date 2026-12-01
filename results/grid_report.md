# Task 6: parser × retriever grid

Eval set: `data/eval_v2.json` (tune 36, val 38). Metric: official MRR@5 (bigram coverage >= 0.7 on the first 500 chars of each passage = full chunk text incl. header).
sec/q = mean seconds per query with warm embeddings and a cold reranker cache (non-reranker search time measured + stored CrossEncoder compute time of the pairs used).
`+cf` = contract filter (restrict to the rider named in the question; fill if < k).

## Selection

**Selected: `docling/hybrid_rerank`**

Rule: rank by tune MRR@5 (tie → Hit@5 → Hit@1); a reranker config wins only if its tune MRR@5 beats the best non-reranker by >= 0.02 AND it also beats that config on val.

Reason: reranker docling/hybrid_rerank beats best non-reranker docling/dense_bgem3 on tune by +0.0880 (>= 0.02) and on val (0.9000 > 0.7346). tune: MRR@5 0.9037 / Hit@1 0.8333 / Hit@5 1.0000

## Tune: all configs (sorted)

| # | config | reranker | MRR@5 | Hit@1 | Hit@5 | sec/q |
|---|---|---|---|---|---|---|
| 1 | `docling/hybrid_rerank` | yes | 0.9037 | 0.8333 | 1.0000 | 21.679 |
| 2 | `docling/hybrid_rerank+cf` | yes | 0.9037 | 0.8333 | 1.0000 | 21.666 |
| 3 | `docling/hybrid_rerank_p10` | yes | 0.9014 | 0.8333 | 1.0000 | 7.242 |
| 4 | `docling/hybrid_rerank_p10+cf` | yes | 0.9014 | 0.8333 | 1.0000 | 7.241 |
| 5 | `pymupdf4llm/hybrid_rerank` | yes | 0.8806 | 0.8333 | 0.9444 | 20.753 |
| 6 | `pymupdf4llm/hybrid_rerank+cf` | yes | 0.8806 | 0.8333 | 0.9444 | 20.773 |
| 7 | `markitdown/hybrid_rerank_p10+cf` | yes | 0.8704 | 0.8056 | 0.9722 | 7.806 |
| 8 | `pymupdf4llm/hybrid_rerank_p10` | yes | 0.8667 | 0.8333 | 0.9167 | 6.933 |
| 9 | `pymupdf4llm/hybrid_rerank_p10+cf` | yes | 0.8667 | 0.8333 | 0.9167 | 6.934 |
| 10 | `markitdown/hybrid_rerank` | yes | 0.8657 | 0.8056 | 0.9722 | 23.379 |
| 11 | `markitdown/hybrid_rerank+cf` | yes | 0.8657 | 0.8056 | 0.9722 | 23.347 |
| 12 | `markitdown/hybrid_rerank_p10` | yes | 0.8634 | 0.8056 | 0.9444 | 7.806 |
| 13 | `docling/hybrid_rerank_mini` | yes | 0.8426 | 0.7778 | 0.9444 | 2.796 |
| 14 | `docling/hybrid_rerank_mini+cf` | yes | 0.8426 | 0.7778 | 0.9444 | 2.800 |
| 15 | `docling/dense_bgem3` |  | 0.8157 | 0.6944 | 0.9722 | 0.129 |
| 16 | `docling/dense_bgem3+cf` |  | 0.8157 | 0.6944 | 0.9722 | 0.128 |
| 17 | `docling/hybrid_rrf` |  | 0.8005 | 0.7222 | 0.9444 | 0.018 |
| 18 | `docling/hybrid_rrf+cf` |  | 0.8005 | 0.7222 | 0.9444 | 0.018 |
| 19 | `pymupdf4llm/hybrid_rerank_mini` | yes | 0.7940 | 0.7222 | 0.8889 | 2.872 |
| 20 | `pymupdf4llm/hybrid_rerank_mini+cf` | yes | 0.7940 | 0.7222 | 0.8889 | 2.865 |
| 21 | `pymupdf4llm/dense_bgem3` |  | 0.7824 | 0.7222 | 0.8889 | 0.124 |
| 22 | `pymupdf4llm/dense_bgem3+cf` |  | 0.7824 | 0.7222 | 0.8889 | 0.126 |
| 23 | `markitdown/hybrid_rerank_mini+cf` | yes | 0.7755 | 0.6944 | 0.9167 | 2.979 |
| 24 | `pymupdf4llm/hybrid_rrf` |  | 0.7750 | 0.6944 | 0.9167 | 0.018 |
| 25 | `pymupdf4llm/hybrid_rrf+cf` |  | 0.7750 | 0.6944 | 0.9167 | 0.017 |
| 26 | `markitdown/hybrid_rerank_mini` | yes | 0.7741 | 0.6944 | 0.9167 | 2.973 |
| 27 | `markitdown/hybrid_rrf` |  | 0.7685 | 0.6944 | 0.8889 | 0.019 |
| 28 | `markitdown/hybrid_rrf+cf` |  | 0.7685 | 0.6944 | 0.8889 | 0.017 |
| 29 | `markitdown/dense_bgem3` |  | 0.7162 | 0.6389 | 0.8889 | 0.135 |
| 30 | `markitdown/dense_bgem3+cf` |  | 0.7162 | 0.6389 | 0.8889 | 0.136 |
| 31 | `pymupdf4llm/dense_e5` |  | 0.7102 | 0.6111 | 0.8889 | 0.016 |
| 32 | `pymupdf4llm/dense_e5+cf` |  | 0.7102 | 0.6111 | 0.8889 | 0.016 |
| 33 | `docling/dense_e5` |  | 0.6468 | 0.5000 | 0.8889 | 0.015 |
| 34 | `docling/dense_e5+cf` |  | 0.6468 | 0.5000 | 0.8889 | 0.015 |
| 35 | `markitdown/dense_e5` |  | 0.6097 | 0.4722 | 0.8333 | 0.017 |
| 36 | `markitdown/dense_e5+cf` |  | 0.6097 | 0.4722 | 0.8333 | 0.016 |

## Tune: base vs +cf

| parser/retriever | base MRR@5 | +cf MRR@5 | Δ | base Hit@5 | +cf Hit@5 |
|---|---|---|---|---|---|
| `pymupdf4llm/dense_e5` | 0.7102 | 0.7102 | +0.0000 | 0.8889 | 0.8889 |
| `docling/dense_e5` | 0.6468 | 0.6468 | +0.0000 | 0.8889 | 0.8889 |
| `markitdown/dense_e5` | 0.6097 | 0.6097 | +0.0000 | 0.8333 | 0.8333 |
| `pymupdf4llm/hybrid_rrf` | 0.7750 | 0.7750 | +0.0000 | 0.9167 | 0.9167 |
| `docling/hybrid_rrf` | 0.8005 | 0.8005 | +0.0000 | 0.9444 | 0.9444 |
| `markitdown/hybrid_rrf` | 0.7685 | 0.7685 | +0.0000 | 0.8889 | 0.8889 |
| `pymupdf4llm/hybrid_rerank` | 0.8806 | 0.8806 | +0.0000 | 0.9444 | 0.9444 |
| `docling/hybrid_rerank` | 0.9037 | 0.9037 | +0.0000 | 1.0000 | 1.0000 |
| `markitdown/hybrid_rerank` | 0.8657 | 0.8657 | +0.0000 | 0.9722 | 0.9722 |
| `pymupdf4llm/dense_bgem3` | 0.7824 | 0.7824 | +0.0000 | 0.8889 | 0.8889 |
| `docling/dense_bgem3` | 0.8157 | 0.8157 | +0.0000 | 0.9722 | 0.9722 |
| `markitdown/dense_bgem3` | 0.7162 | 0.7162 | +0.0000 | 0.8889 | 0.8889 |
| `pymupdf4llm/hybrid_rerank_p10` | 0.8667 | 0.8667 | +0.0000 | 0.9167 | 0.9167 |
| `docling/hybrid_rerank_p10` | 0.9014 | 0.9014 | +0.0000 | 1.0000 | 1.0000 |
| `markitdown/hybrid_rerank_p10` | 0.8634 | 0.8704 | +0.0069 | 0.9444 | 0.9722 |
| `pymupdf4llm/hybrid_rerank_mini` | 0.7940 | 0.7940 | +0.0000 | 0.8889 | 0.8889 |
| `docling/hybrid_rerank_mini` | 0.8426 | 0.8426 | +0.0000 | 0.9444 | 0.9444 |
| `markitdown/hybrid_rerank_mini` | 0.7741 | 0.7755 | +0.0014 | 0.9167 | 0.9167 |

## Val: configs run on val

Per ruling: top 5 by tune + best non-reranker; any other rows were run for information (they rank below the selected config on tune, so they cannot change the selection).

| # | config | reranker | MRR@5 | Hit@1 | Hit@5 | sec/q | tune MRR@5 |
|---|---|---|---|---|---|---|---|
| 1 | `docling/hybrid_rerank` | yes | 0.9000 | 0.8684 | 0.9474 | 20.232 | 0.9037 |
| 2 | `docling/hybrid_rerank+cf` | yes | 0.9000 | 0.8684 | 0.9474 | 20.258 | 0.9037 |
| 3 | `docling/hybrid_rerank_mini` | yes | 0.8298 | 0.7632 | 0.9211 | 3.548 | 0.8426 |
| 4 | `pymupdf4llm/hybrid_rerank` | yes | 0.8202 | 0.7632 | 0.8947 | 25.613 | 0.8806 |
| 5 | `docling/hybrid_rerank_p10` | yes | 0.7816 | 0.7632 | 0.8158 | 6.760 | 0.9014 |
| 6 | `docling/hybrid_rerank_p10+cf` | yes | 0.7816 | 0.7632 | 0.8158 | 6.760 | 0.9014 |
| 7 | `docling/dense_bgem3` |  | 0.7346 | 0.6316 | 0.8684 | 0.252 | 0.8157 |
| 8 | `docling/hybrid_rrf` |  | 0.6237 | 0.5000 | 0.7895 | 0.017 | 0.8005 |

Tune order of these configs: `docling/hybrid_rerank`, `docling/hybrid_rerank+cf`, `docling/hybrid_rerank_p10`, `docling/hybrid_rerank_p10+cf`, `pymupdf4llm/hybrid_rerank`, `docling/hybrid_rerank_mini`, `docling/dense_bgem3`, `docling/hybrid_rrf`; val order: `docling/hybrid_rerank`, `docling/hybrid_rerank+cf`, `docling/hybrid_rerank_mini`, `pymupdf4llm/hybrid_rerank`, `docling/hybrid_rerank_p10`, `docling/hybrid_rerank_p10+cf`, `docling/dense_bgem3`, `docling/hybrid_rrf`.

## Per-contract-stratum MRR@5 (top 3 by tune)

### `docling/hybrid_rerank`

| stratum | tune MRR@5 (n) | val MRR@5 (n) |
|---|---|---|
| 보철치료보장특약A10 | 1.000 (1) | 1.000 (1) |
| 보험금 대리청구 지정서비스특약Ⅱ | 1.000 (1) | 1.000 (1) |
| 신한단체취급보험료할인특약Ⅱ | 1.000 (1) | 1.000 (1) |
| 장애인전용보험전환특약 | 1.000 (1) | 1.000 (1) |
| 특약 미지정 | 0.880 (29) | 0.882 (28) |
| 특정신체부위·질병보장제한부 인수특약 | 1.000 (2) | 0.833 (3) |
| 특정임플란트치조골이식술치료보장특약A10 | - | 1.000 (2) |
| 표준하체인수특약 | 1.000 (1) | 1.000 (1) |

### `docling/hybrid_rerank+cf`

| stratum | tune MRR@5 (n) | val MRR@5 (n) |
|---|---|---|
| 보철치료보장특약A10 | 1.000 (1) | 1.000 (1) |
| 보험금 대리청구 지정서비스특약Ⅱ | 1.000 (1) | 1.000 (1) |
| 신한단체취급보험료할인특약Ⅱ | 1.000 (1) | 1.000 (1) |
| 장애인전용보험전환특약 | 1.000 (1) | 1.000 (1) |
| 특약 미지정 | 0.880 (29) | 0.882 (28) |
| 특정신체부위·질병보장제한부 인수특약 | 1.000 (2) | 0.833 (3) |
| 특정임플란트치조골이식술치료보장특약A10 | - | 1.000 (2) |
| 표준하체인수특약 | 1.000 (1) | 1.000 (1) |

### `docling/hybrid_rerank_p10`

| stratum | tune MRR@5 (n) | val MRR@5 (n) |
|---|---|---|
| 보철치료보장특약A10 | 1.000 (1) | 1.000 (1) |
| 보험금 대리청구 지정서비스특약Ⅱ | 1.000 (1) | 1.000 (1) |
| 신한단체취급보험료할인특약Ⅱ | 1.000 (1) | 1.000 (1) |
| 장애인전용보험전환특약 | 1.000 (1) | 1.000 (1) |
| 특약 미지정 | 0.878 (29) | 0.721 (28) |
| 특정신체부위·질병보장제한부 인수특약 | 1.000 (2) | 0.833 (3) |
| 특정임플란트치조골이식술치료보장특약A10 | - | 1.000 (2) |
| 표준하체인수특약 | 1.000 (1) | 1.000 (1) |

## Questions every tune config misses (0 of 36, over 36 configs)


## Questions every val config misses (0 of 38, over 8 configs)


## Questions the selected config misses on tune (0)


## Questions the selected config misses on val (2)

- **q067** [특약 미지정] 건강검진 없이 가입하는 방식에서 실제로 검진을 안 받은 채 사고가 났으면 보장이 안 되나요? 사고 종류에 따라 다른가요?
  - gold: 3. 진단계약에서 보험금 지급사유가 발생할 때까지 진단을 받지 않은 경우. 다만, 진단계약에서 진단을 받지 않은 경우라도 재해로 보험금 지급사유가 발생하는 경우에는 보장을 해드립니다.
- **q087** [특약 미지정] 보험회사가 망해버리면 제 돈은 어떻게 되나요?
  - gold: 회사가 파산 등으로 인하여 보험금 등을 지급하지 못할 경우에는 예금보험 공사가 예금자보호법에서 정하는 바에 따라 그 지급을 보장합니다.

## Sanity check: header/footer remnants after clean_text

| parser | chunks | registration_no | SHINHAN LIFE | ThePride_header_with_pageno | bare_page_number |
|---|---|---|---|---|---|
| pymupdf4llm | 683 | 0 lines / 0 chunks | 0 lines / 0 chunks | 0 lines / 0 chunks | 0 lines / 0 chunks |
| docling | 768 | 0 lines / 0 chunks | 0 lines / 0 chunks | 0 lines / 0 chunks | 0 lines / 0 chunks |
| markitdown | 706 | 19 lines / 19 chunks | 63 lines / 65 chunks | 13 lines / 13 chunks | 0 lines / 0 chunks |

- markitdown registration_no: `p13: | 221215220000000208 |     |     |     |     | SHINHAN LIFE |` ; `p17: | 221215220000000210 |     |     |     |     | SHINHAN LIFE |`
- markitdown SHINHAN LIFE: `p13: | 221215220000000208 |     |     |     |     | SHINHAN LIFE |` ; `p17: | 221215220000000210 |     |     |     |     | SHINHAN LIFE |`
- markitdown ThePride_header_with_pageno: `p16: |     |     |     | ThePride신한우리아이치아보험PlusⅢ(무배당, 갱신형) |     |     |     | 16  |` ; `p22: |     |     |     |     |     |     | ThePride신한우리아이치아보험PlusⅢ(무배당, 갱신형) |     |     |     `
