# v4 계획: 답 문장 중심 passage (answer-centered window)

**Baseline:** submission_v3.json — official MRR@5 0.9773 / Hit@1 0.964 / Hit@5 0.992 (now 2nd; leader 0.9841 / 0.976 / 0.996). Gap ≈ 3 more questions at rank 1.

**Key idea:** contexts are free text (≤500 chars of policy text, scored only by gold-bigram coverage ≥ 0.7). Our rank-1 passage is a fixed chunk. When the answer sentence sits near a chunk boundary or spans two chunks/항, the right chunk can still miss the 0.7 coverage. Instead of a fixed chunk, make rank 1 a 500-char window of the original document text centred on the answer sentence that the LLM identifies. Ranks 2–5 keep the v3 chunks (minus near-duplicates of the new rank 1).

**Fixed:** v3 ordering (submission_v3.json / pipeline/retrieve_v3.py) decides WHICH passage is rank 1; v4 only changes the TEXT window of rank 1 (and dedups 2–5). No retrieval or ranking change.

## Steps
1. **Answer quote extraction (LLM, cached):** for each of 250 questions, give claude-opus-5-5 the question and the v3 rank-1 chunk plus its immediate neighbour chunks in document order (previous and next chunk of the same contract), each with id. Ask for the shortest verbatim span (≤ 400 chars, copied exactly, may run across the given neighbours) that directly answers the question, from the rank-1 chunk if it contains the answer. JSON schema {quote: str, source_ids: [str], answer_in_rank1: bool}. Reuse retrieve_v2 `_cached_call`, CLI_ISOLATION flags and spend tracking; new cache dir data/cache/llm_quote/. Spend cap for this task: $40.
2. **Locate the quote** in the document text: docling pages (parse_pdf(..., "docling"), cleaned) joined in page order; match on the normalized form (pipeline.score normalization: NFKC, whitespace and punctuation removed) and map back to raw character offsets. If not found (paraphrase), fall back to the v3 rank-1 chunk unchanged and record it.
3. **Window:** raw text window of ≤ 500 chars that contains the whole quote; start at the nearest boundary (line start, 항 marker ①…, 호 "1." or sentence end) at most 150 chars before the quote start, else 80 chars before; never start inside a word. Strip markdown markup (#, |, **) from the window text after cutting, then trim to 500. Do not cross into a different contract's pages when the question names a rider (use page_contract_names).
4. **Ranks 2–5:** v3 ranks 2–5 in order, dropping any whose body has bigram coverage ≥ 0.8 by the window (or vice versa); refill from v3 ranks beyond 5 if needed (use cached v3 candidate order; fall back to the v3 list).
5. **Label-free diagnostic (key for deciding to submit):** count questions where coverage(quote, v3 rank-1 first 500 chars) < 0.7 but coverage(quote, window) ≥ 0.7 — these are the potential rescues. List them with question, quote, old chunk text, new window.
6. **Regression guard:** local eval (data/eval_v2.json) MRR@5 must stay 1.000 with v4 contexts; list any eval question whose coverage dropped.
7. Build submission_v4.json (do not overwrite submission.json or submission_v3.json), validate_submission passes, results/v4_report.md + results/v4_review.html (side-by-side for every question whose rank-1 text changed materially, i.e. coverage(window, old chunk) < 0.9).

## Tests (first)
Quote locator maps normalized matches back to correct raw offsets (incl. spaces/punctuation differences); window always contains the full quote, is ≤ 500 chars, starts at a boundary when one exists; rider-named windows never cross into another contract; fallback when quote not found; rank 2–5 dedup keeps order; build path for selection_v4.
