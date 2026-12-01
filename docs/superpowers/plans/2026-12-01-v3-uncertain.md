# v3 계획: 불확실 문항만 앙상블로 다시 고르기 + 2~5위 다양화

**Baseline:** v2 submission (submission.json at 9d96ecb) scored MRR@5 0.9767 / Hit@1 0.964 / Hit@5 0.992 officially (1st). Remaining headroom ≈ 0.023: about 9 questions not at rank 1 and about 2 with no hit in the top 5. The local eval (data/eval_v2.json) is saturated at 1.000 and biased toward claude-opus-5-5, so it cannot measure gains; it is only a regression guard.

**User decision:** 방안 4 + 방안 2 — change as few questions as possible: (A) detect uncertain questions without labels and re-decide only those with a vote ensemble; (B) diversify ranks 2–5 everywhere without touching rank 1.

**Fixed:** v2 pipeline in pipeline/retrieve_v2.py (rewrite + bge top-30 + opus top-20 pick + contract filter), docling chunks, caches under data/cache/. Never change rank 1 of a question that is not in the uncertain set.

## Part A — uncertain set + ensemble
1. Sonnet listwise rerank (`llm_rerank(..., model=SONNET)`, same top_n=20 candidates and prompt as v2) for all 250 questions (74 are already cached).
2. Uncertain set U = questions where (a) opus top-1 != sonnet top-1, or (b) opus top-1 had bge rank > 5 among the candidates, or (c) opus returned fewer than 5 valid ids. Report |U| and the reason counts.
3. For q in U: candidate list = bge top-30 (full pool, contract-filtered). Collect 5 listwise votes: opus on 3 different deterministic permutations of the candidate order (seeds 1, 2, 3; the v2 call is not reused because its list was top-20 in bge order) + sonnet on 1 permutation (seed 4) + the existing v2 opus pick. Aggregate by Borda count over each vote's top-5 (5,4,3,2,1 points); ties → more first-place votes → bge order. Cache every call (key includes model, permutation seed and candidate ids).
4. New rank-1 for q in U = Borda winner. Record for each q in U: v2 top-1, Borda top-1, vote table.

## Part B — rank 2–5 diversification (all 250 questions, rank 1 fixed)
- Order the remaining candidates by the question's final ordering (v2 opus order then bge order; for U the Borda order). Fill ranks 2–5 greedily, skipping a candidate whose body (header line removed) is a near-duplicate of an already-chosen passage: bigram coverage (pipeline.score.coverage) of either body by the other >= 0.8. Adjacent 항 of the same article are NOT near-duplicates unless they pass that threshold. Contract filter still applies (named rider → rider chunks only). If fewer than 5 survive, fill from the skipped ones in order.

## Outputs and checks
- `results/v3_report.md`: |U| and reasons, per-question table for every question whose rank-1 changed (question, v2 top-1 text, v3 top-1 text, votes), counts of questions whose ranks 2–5 changed, LLM cost.
- `results/v3_review.html`: side-by-side for each rank-1 change (question; v2 top-1 full text; v3 top-1 full text) for human/AI judging.
- Regression guard: local eval MRR@5 must stay 1.000; list any eval question whose rank changes.
- Build `submission_v3.json` (do NOT overwrite submission.json); validate with validate_submission.
- `results/selection_v3.json` + make_submission support for it.
- Tests first: uncertainty rule; permutation determinism; Borda aggregation and tie-breaks; near-duplicate skipping keeps rank 1 and never violates the contract filter; selection_v3 build path.
- LLM spending cap for this task: $25.
