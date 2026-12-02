# v7 계획: 생각하는 리랭커 (deliberate re-pick, 불일치 시에만 투표)

**Baseline:** submission_v4_safe_plus.json (official 0.9813 / 0.972 / 0.992; leader 0.9851). Boundary, wider pool and parser variants are exhausted. The remaining ~7 rank-1 errors are most likely cases where Opus confidently picked a different clause than the official gold. v7 changes HOW rank 1 is judged, and changes rank 1 only on a clear majority.

## Method
1. Candidates: the same bge top-20 list v2 showed Opus (retrieve_v2 V2Pipeline with the v2 selection; cached), contract-filtered.
2. Deliberate prompt (new system prompt, not the v2 RERANK_SYSTEM and not the evalset drafting prompt). JSON schema with fields in this order so the model reasons before choosing:
   - `target`: which contract the question is about (named rider, or 주계약 / 별첨 / unspecified),
   - `ask`: what exactly is asked (definition, payment condition, exclusion, amount/rate, period/date, procedure, classification code, …) and the key conditions/numbers in the question,
   - `checks`: for the 3–6 most plausible candidates, one line each on whether that passage itself states the answer (not just the topic), noting near-miss neighbours (adjacent 항/호/row),
   - `ranking`: 5 candidate ids, best first.
   Instructions: the passage must literally contain the answer for the asked conditions; prefer the specific 항/호/table row that matches the question's numbers/conditions over general definitions or summary/guide pages; for a named rider only that rider; if unnamed, any copy of the clause is acceptable.
   Model claude-opus-5-5 via the cached headless call with CLI_ISOLATION and DISABLE_PROMPT_CACHING; new cache dir data/cache/llm_deliberate/ (count toward spend). Spend cap +$30.
3. Decision per question:
   - If the deliberate top-1 chunk == the current rank-1 chunk (v4_safe_plus; for window questions compare the underlying v3 rank-1 chunk) → keep the v4_safe_plus contexts unchanged.
   - Else run 2 more deliberate calls with the candidate order permuted (seeds 1, 2). Change rank 1 only if at least 2 of the 3 deliberate runs choose the same new chunk. New contexts: that chunk, then the old rank-1 passage (unless near-duplicate ≥ 0.8), then the old list in order, deduplicated, exactly 5.
   - Otherwise keep v4_safe_plus.
4. Outputs: submission_v7_deliberate.json (never overwrite existing submission files), validate; results/v7_report.md with: first-pass agreement rate, the disagreement list, the final changed ids with each run's `ask`/`checks` excerpt, local eval MRR@5 (must stay 1.000 — if an eval question would change, report it and keep the change only if the eval stays 1.000), cost; results/v7_review.html side-by-side for each change (question, old rank-1 text, new rank-1 text, the model's reasoning).
5. Tests first: schema parsing incl. unknown/duplicate ids; majority rule (2 of 3); unchanged questions byte-identical to v4_safe_plus; permutation determinism; build path via results/selection_v7_deliberate.json.
