# v14 report — fill every passage to 500 chars with the following original text

- Passages: 1250 (250 questions x 5); status: extended 1190, full 44, no_following 16
- Extended: 1190 (docling stream 1181, pymupdf stream 9); average chars added per extended passage: 119.3; total added: 141989
- Not located (left unchanged): 0
- Invariant asserted for every passage: new[:len(old)] == old and len(new) <= 500.

## Local eval (data/eval_v2.json, official rule)

- v10 MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- v14 MRR@5 1.0000 / Hit@1 1.0000 / Hit@5 1.0000
- Rank moves: none
- Rank-1 gold coverage increased for 1 of 74 eval questions (q111 0.94->0.96); decreased for 0
