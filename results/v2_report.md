# v2 accuracy upgrade: wider first stage + LLM reranker

Plan: `docs/superpowers/plans/2026-12-01-rerank-v2.md`. Eval set `data/eval_v2.json` (tune 36 / val 38),
docling chunks, contract filter on (`+cf`) in every variant. Code: `pipeline/retrieve_v2.py` (Fusion3,
rewrite_query, llm_rerank, V2Pipeline), `pipeline/run_v2.py` (runner → `results/v2_grid.json`,
per-question ranks in `results/v2_questions.json`).

**Keep rule (per stage):** tune MRR@5 must improve by >= 0.01 over the best pipeline so far and val MRR@5
must not drop.

Column notes:
- `recall@pool` = share of questions whose gold-hitting chunk is inside the bge rerank pool (tune / val).
- `sec/q` = mean seconds per query with warm embeddings but **cold rerank and LLM caches**: measured
  first-stage time + stored bge-reranker compute time of the pairs used (~0.7 s/pair on this CPU) + stored
  LLM `duration_ms` of the calls used. Mean of tune and val.
- `LLM cost` = sum of the stored `total_cost_usd` of the LLM calls the variant uses on tune+val (what a
  run with empty caches costs). Actual spend is reported separately at the end.

Bias caveat (not fixed): eval golds were drafted by claude-opus-5-5 and verified by claude-sonnet-5-5, the
same model families used as the Stage B/C LLMs, which may favour them.

## Stage A: first-stage fusion and pool size (no LLM)

`fusion3` = RRF(k=60, top-100 each) over BM25 (entries with score <= 0 excluded), DenseE5, DenseBGEM3.
`hybrid` = v1 2-way RRF (BM25 + E5). All reranked by cached bge-reranker-v2-m3.

| variant | tune MRR@5 | tune Hit@1 | tune Hit@5 | val MRR@5 | val Hit@1 | val Hit@5 | recall@pool t/v | sec/q | LLM cost |
|---|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank_p30+cf` (v1 baseline, reproduced) | 0.9037 | 0.8333 | 1.0000 | 0.9000 | 0.8684 | 0.9474 | 1.000/0.947 | 20.95 | $0 |
| `fusion3_rerank_p30+cf` | 0.8981 | 0.8333 | 0.9722 | 0.9395 | 0.8947 | 1.0000 | 0.972/1.000 | 21.12 | $0 |
| `fusion3_rerank_p50+cf` | 0.9014 | 0.8333 | 1.0000 | 0.9395 | 0.8947 | 1.0000 | 1.000/1.000 | 38.77 | $0 |
| `hybrid_rerank_p50+cf` | 0.9037 | 0.8333 | 1.0000 | 0.9000 | 0.8684 | 0.9474 | 1.000/0.947 | 34.98 | $0 |

Per-question changes vs baseline:
- fusion3 brings both lay-language val misses into the pool and they rerank well: **q067** miss → rank 2
  (pool rank 30 of 30), **q087** miss → rank 1 (pool rank 29). Both enter only at the very bottom of a
  30-pool.
- fusion3_p30 loses tune **q195** (rank 5 → out of pool); with pool 50 it is back but **q072** drops 3 → 4.
- hybrid_p50 is identical to hybrid_p30 on every question (the extra 20 candidates never outrank the top-30).

**Decision: DROP Stage A.** Best tune gain is fusion3_p50 at −0.0023 (fusion3_p30 −0.0056; hybrid_p50
0.0000), all below the +0.01 threshold, even though fusion3 gains +0.0395 on val. Best pipeline so far
stays `hybrid_rerank_p30+cf`.

## Stage B: LLM query rewrite (`+qr`)

`rewrite_query`: claude-sonnet-5-5 returns 2 rewrites in policy terminology (JSON schema, cached under
`data/cache/llm_rewrite/`). First-stage candidates = RRF over the first-stage lists (positive scores, top
100) of the original question and both rewrites; bge always scores pairs with the ORIGINAL question.
Built on the best pipeline so far (`hybrid_rerank_p30+cf`); `fusion3_rerank_p30+qr+cf` run for information.

| variant | tune MRR@5 | tune Hit@1 | tune Hit@5 | val MRR@5 | val Hit@1 | val Hit@5 | recall@pool t/v | sec/q | LLM cost |
|---|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank_p30+cf` (best so far) | 0.9037 | 0.8333 | 1.0000 | 0.9000 | 0.8684 | 0.9474 | 1.000/0.947 | 20.95 | $0 |
| `hybrid_rerank_p30+qr+cf` | 0.9167 | 0.8333 | 1.0000 | 0.9395 | 0.8947 | 1.0000 | 1.000/1.000 | 23.88 | $0.86* |
| `fusion3_rerank_p30+qr+cf` (info) | 0.9167 | 0.8333 | 1.0000 | 0.9395 | 0.8947 | 1.0000 | 1.000/1.000 | 24.64 | $0.86* |

\* includes one $0.23 call made before the CLI isolation flags were added (the `claude -p` subprocess was
loading ~56k tokens of the user's MCP/skill definitions); with `CLI_ISOLATION` a rewrite costs ~$0.009, so
the 74 rewrites would cost ~$0.65 cold.

Per-question changes vs `hybrid_rerank_p30+cf`: tune **q072** 3 → 2, **q195** 5 → 2; val **q067** miss →
2 (pool rank 12), **q087** miss → 1 (pool rank 16). No question got worse.

**Decision: KEEP Stage B** (`hybrid_rerank_p30+qr+cf`): tune +0.0130 (>= 0.01), val +0.0395. fusion3+qr gives
identical metrics, so the simpler 2-way first stage stays. Best pipeline so far:
`hybrid_rerank_p30+qr+cf`.

## Stage C: LLM reranker (`+llm-sonnet` / `+llm-opus`)

`llm_rerank`: the LLM sees the question and the top-20 bge-ordered candidates of `hybrid_rerank_p30+qr+cf`
(chunk id + full chunk text incl. header) and returns up to 5 ids in order (JSON schema). Unknown /
duplicate ids are dropped and the rest is filled from the bge order; the contract filter is re-applied.
Cached under `data/cache/llm_rerank/` keyed by model + question + candidate ids (+ prompt). The prompt was
written once from the plan's instruction and not tuned on the eval set.

| variant | tune MRR@5 | tune Hit@1 | tune Hit@5 | val MRR@5 | val Hit@1 | val Hit@5 | recall@pool t/v | sec/q | LLM cost (tune+val, cold) |
|---|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank_p30+qr+cf` (best so far) | 0.9167 | 0.8333 | 1.0000 | 0.9395 | 0.8947 | 1.0000 | 1.000/1.000 | 23.88 | $0.86 |
| `hybrid_rerank_p30+qr+llm-sonnet+cf` | **1.0000** | 1.0000 | 1.0000 | 0.9868 | 0.9737 | 1.0000 | 1.000/1.000 | 25.27 | $4.08 |
| `hybrid_rerank_p30+qr+llm-opus+cf` | **1.0000** | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 1.0000 | 1.000/1.000 | 27.53 | $7.56 |

recall@top-20 (gold inside what the LLM sees) = 1.000 on both splits. LLM-rerank cost alone (excluding
rewrites): sonnet ~$0.044 / question, opus ~$0.091 / question. The LLM adds ~1.4 s (sonnet) / ~3.6 s (opus)
per query on top of the ~24 s of cold bge reranking.

Per-question (vs Stage B): sonnet moves tune q049, q072, q090, q147, q181, q195 and val q021, q044, q067
from rank 2 to rank 1, and val **q174** 5 → 2; nothing gets worse. Opus does the same and also puts q174
at rank 1 (bge rank 5).

**Decision: KEEP Stage C with claude-opus-5-5.** Both models clear the rule (tune +0.0833 >= 0.01; val
+0.0473 sonnet / +0.0605 opus). They tie on tune (both 1.0, the ceiling), so the tie is broken on val, where
opus is ahead by one question (q174: rank 1 vs 2). Opus costs ~2x sonnet per question; the full 250-question
build fits the $40 cap. Caveat: a one-question val difference is within noise, and with tune at 1.0 the eval
set can no longer separate the models; the eval golds were drafted by opus (bias caveat above).

## Final selection and submission

**Selected: `hybrid_rerank_p30+qr+llm-opus+cf`** (`results/selection_v2.json`): docling chunks → v1 2-way
hybrid first stage (BM25 + E5 RRF) over the original question and 2 sonnet rewrites (RRF) → contract
filter → bge-reranker-v2-m3 on the top-30 with the original question → claude-opus-5-5 picks the best 5 of
the bge top-20 → contract filter.

| pipeline | tune MRR@5 / Hit@1 / Hit@5 | val MRR@5 / Hit@1 / Hit@5 |
|---|---|---|
| v1 `docling/hybrid_rerank+cf` | 0.9037 / 0.8333 / 1.0000 | 0.9000 / 0.8684 / 0.9474 |
| v2 `hybrid_rerank_p30+qr+llm-opus+cf` | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 |

The 11 questions that were not rank 1 in v1 (q021 q044 q049 q067 q072 q087 q090 q147 q174 q181 q195) are
all rank 1 now.

Build: `python -m pipeline.make_submission --selection results/selection_v2.json` (v1 selection files still
take the old path). The v1 leaderboard file was kept as `submission_v1_leaderboard.json`. The build fills the
LLM caches in parallel first (rewrites, then bge candidates sequentially, then opus reranks with 6 workers),
then searches the 250 questions in order from cache. Wall time **1332 s (~22 min)** with empty caches for
the 176 non-eval questions (dominated by bge-reranker pairs on CPU); a rebuild from cache takes seconds.
Log: `results/submission_v2_build.log`.

Checks:
- `validate_submission`: OK (250 ids in template order, 5 contexts each, <= 500 chars, no duplicates).
- Consistency: for all 74 eval questions the submission contexts equal the chunk texts of the
  `hybrid_rerank_p30+qr+llm-opus+cf` experiment rows (0 mismatches); scoring the submission on the eval
  set gives MRR@5 1.0000 (tune 1.0000, val 1.0000).
- Named-rider questions: 55 of 250; 0 have a non-rider chunk in the top-5.
- Opus returned 5 valid, distinct candidate ids in all 250 calls (no bge fill needed).
- vs v1: 245 of 250 questions changed their context list; 83 changed their top-1 context.
- Full test suite: 119 passed.

## LLM spend

Sum of `total_cost_usd` over every v2 call (all cached under `data/cache/llm_rewrite/` and
`data/cache/llm_rerank/`): **$29.31**, plus one uncached ~$0.01 probe of the CLI flags → **~$29.32** of
the $40 cap.

| item | calls | cost |
|---|---|---|
| sonnet rewrites, 250 questions + 1 probe (incl. the $0.23 probe made before CLI isolation) | 251 | $3.10 |
| sonnet rerank, eval (74) + 1 probe on pre-Stage-B candidates | 75 | $3.27 |
| opus rerank, eval (74) | 74 | $6.70 |
| opus rerank, remaining 176 submission questions | 176 | $16.24 |

Running the selected pipeline with empty caches costs about $0.10 per question (rewrite ~$0.01 + opus
rerank ~$0.09) and ~27.5 s per question on this CPU (mostly bge-reranker).

## Concerns

- The eval set is saturated: tune and val are both 1.0, so it can no longer rank further changes, and the
  sonnet-vs-opus choice rests on one val question (q174). The leaderboard will be the real test.
- Bias: eval golds were drafted by claude-opus-5-5 and verified by claude-sonnet-5-5 — the same models now
  in the pipeline. Some of the gain may be agreement with the gold author rather than retrieval quality.
- The submission now depends on LLM output. It is deterministic only through the disk cache; deleting
  `data/cache/llm_*` and rebuilding may give slightly different picks (and costs ~$25).
- Stage A (fusion3) was dropped by the rule though it gained +0.04 on val; with Stage B on, fusion3 gives
  identical results, so nothing is lost.
- `pipeline/evalset.call_claude` gained an optional `extra_args`; v2 calls pass MCP/skill isolation flags
  (`CLI_ISOLATION`) because the user's environment otherwise adds ~56k input tokens per call (~20x cost).
