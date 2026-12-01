# v3 report — uncertain re-vote + rank 2–5 diversification

- Questions: 250; v2 top-5 reproduced exactly for 250/250 (compared with submission.json)
- |U| = 25 (reasons, overlapping: disagree 21, bge_rank 8, short_opus 0)
- Rank-1 changes: 1 (q239)
- Questions whose ranks 2–5 changed: 88 (of which rank-1 changed: 1)
- U questions whose Borda winner equals the v2 top-1: 24
- LLM cost of this task (new calls): $19.14; build time 239s

## Regression guard (data/eval_v2.json, official rule)

- v2 MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- v3 MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- Eval questions whose rank moved: none

## Rank-1 changes

| id | question | reasons | v2 top-1 | v3 top-1 | votes |
|---|---|---|---|---|---|
| q239 | 의대·치대 졸업을 앞둔 예정자가 면허를 따는 데 문제없으려면 졸업 시기와 학위 취득이 어떻게 되어야 하나요? | disagree | `docling-00554` [별첨1 약관 내용 중 법 관련 인용 조문] &lt;향후 관련법령이 개정된 경우 개정된 내용을 적용합니다.&gt; 4. 의료법 제5조(의사 ․ 치과의사 및 한의사… | `docling-00555` [별첨1 약관 내용 중 법 관련 인용 조문] &lt;향후 관련법령이 개정된 경우 개정된 내용을 적용합니다.&gt; 4. 의료법 제5조(의사 ․ 치과의사 및 한의사… | opus/1: docling-00555, docling-00554, docling-00553; opus/2: docling-00555, docling-00554, docling-00553; opus/3: docling-00555, docling-00554, docling-00553; sonnet/4: docling-00555, docling-00554, docling-00553; opus/v2: docling-00554, docling-00555, docling-00553 — Borda docling-00555=24, docling-00554=21, docling-00553=15 |

## Uncertain set

| id | reasons | bge rank of v2 top-1 | opus valid ids | v2 top-1 | sonnet top-1 | Borda top-1 |
|---|---|---|---|---|---|---|
| q026 | bge_rank | 7 | 5 | `docling-00534` | `docling-00534` | `docling-00534` |
| q032 | disagree | 2 | 5 | `docling-00197` | `docling-00031` | `docling-00197` |
| q037 | disagree | 2 | 5 | `docling-00245` | `docling-00125` | `docling-00245` |
| q060 | bge_rank | 13 | 5 | `docling-00076` | `docling-00076` | `docling-00076` |
| q069 | disagree | 2 | 5 | `docling-00196` | `docling-00030` | `docling-00196` |
| q072 | bge_rank | 10 | 5 | `docling-00101` | `docling-00101` | `docling-00101` |
| q077 | disagree | 2 | 5 | `docling-00231` | `docling-00232` | `docling-00231` |
| q103 | disagree, bge_rank | 6 | 5 | `docling-00134` | `docling-00499` | `docling-00134` |
| q110 | bge_rank | 10 | 5 | `docling-00195` | `docling-00195` | `docling-00195` |
| q132 | disagree | 2 | 5 | `docling-00466` | `docling-00467` | `docling-00466` |
| q135 | disagree | 5 | 5 | `docling-00092` | `docling-00300` | `docling-00092` |
| q153 | disagree | 1 | 5 | `docling-00224` | `docling-00095` | `docling-00224` |
| q157 | disagree | 2 | 5 | `docling-00192` | `docling-00026` | `docling-00192` |
| q162 | disagree | 3 | 5 | `docling-00164` | `docling-00165` | `docling-00164` |
| q164 | disagree | 2 | 5 | `docling-00760` | `docling-00749` | `docling-00760` |
| q167 | disagree | 2 | 5 | `docling-00528` | `docling-00526` | `docling-00528` |
| q174 | disagree, bge_rank | 8 | 5 | `docling-00126` | `docling-00125` | `docling-00126` |
| q215 | disagree | 2 | 5 | `docling-00467` | `docling-00468` | `docling-00467` |
| q216 | disagree | 1 | 5 | `docling-00115` | `docling-00114` | `docling-00115` |
| q218 | disagree | 2 | 5 | `docling-00643` | `docling-00644` | `docling-00643` |
| q222 | disagree | 3 | 5 | `docling-00272` | `docling-00168` | `docling-00272` |
| q232 | disagree, bge_rank | 10 | 5 | `docling-00102` | `docling-00220` | `docling-00102` |
| q239 | disagree | 1 | 5 | `docling-00554` | `docling-00555` | `docling-00555` |
| q242 | disagree | 5 | 5 | `docling-00092` | `docling-00104` | `docling-00092` |
| q243 | disagree, bge_rank | 13 | 5 | `docling-00464` | `docling-00509` | `docling-00464` |
