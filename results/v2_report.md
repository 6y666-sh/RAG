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
