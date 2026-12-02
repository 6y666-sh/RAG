# v6 계획: 파서 다양화 (rank 2에 다른 파서 렌더링 추가)

**Baseline:** submission_v4_safe_plus.json (official 0.9813 / 0.972 / 0.992). v5 (40 candidates, ranks 2–5 changed on 130 questions) changed nothing officially, so the remaining misses are probably not retrieval misses. Hypothesis: for some questions the right location is retrieved but docling's rendering of that text (mostly tables) differs from the official gold's text, so bigram coverage stays < 0.7. Evidence: q060's answer quote appears verbatim in markitdown text but not in docling's; q066's is the reverse.

## Method (no LLM, $0)
1. For each of the 250 questions take the rank-1 passage of submission_v4_safe_plus.json and its page (from the docling chunk, or for v4 windows from results/v4_safe_plus records).
2. For parser P in [pymupdf4llm, markitdown] (pipeline.parse.parse_pdf_raw, cleaned text, same page ±1), find the ≤500-char window of P's text that maximises coverage(rank-1 body, window) (slide over the page text with step ~20 chars; windows start at line starts where possible). Strip markdown markup (#, |, **, ---) from the window.
3. alt = the P-window with the highest coverage of the rank-1 body, provided that coverage ≥ 0.5 (same region) — otherwise no alt.
4. Insert alt at rank 2 only when it is a materially different rendering: max(coverage(rank1 body, alt), coverage(alt, rank1 body)) < 0.8. Otherwise skip. Then the old ranks 2–4 follow (old rank 5 drops); never insert an exact duplicate; keep exactly 5.
5. Named-rider questions: alt must come from a page whose page_contract_names equals the rider (else skip).

## Outputs and checks
- submission_v6_parser.json (never overwrite existing submission files); validate_submission.
- results/v6_report.md: number of questions that received an alt (list ids, parser used, coverage numbers, and whether the rank-1 chunk is a table/appendix chunk), local eval MRR@5 (must stay 1.000), and for the 3 quote-not-found questions (q060, q066, q123) whether an alt was added and whether the v4 quote is found in the alt.
- Also report: how many eval questions would hit with the alt alone (sanity that alts are real policy text).
- Tests first: window search finds an exact substring region; markdown stripping; insertion rule (threshold, no duplicates, exactly 5, rank 1 untouched); rider rule.
