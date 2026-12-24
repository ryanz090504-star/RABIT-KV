# Final LC against BF16 KV: prefill perplexity (December 2026)

This run measured prompt perplexity with the final LC configuration and with a BF16 KV cache, for both models, at
17,408 and 32,608 tokens. Both arms of a model used the same weights, the same prompt token IDs, the same chunking and the
same scored positions. The figures are descriptive: no margin was set and no equivalence was tested.

All four model-and-length cells are complete (88 of 88 windows valid in each of the four legs).

## How it was run

- **Hardware and engine.** One H100 80GB HBM3, one instance, the four legs in sequence. vLLM 0.10.0 with the RABIT files of
  the FUV manifest (`served-tree-sha256.json`, f28d85e7).
- **Engine settings.** Taken from `benchmarks/public/lc_measure.py` at commit `c9b6260`: eager execution, block size 32,
  a 16,384-token chunked-prefill budget, no prefix caching, `max_model_len` 32,768. Added for scoring: `max_num_seqs=1` and
  `logprobs_mode=raw_logprobs`.
- **Arms.**

  | Model | LC arm | BF16 arm |
  |---|---|---|
  | Qwen2.5-7B-Instruct | `lc-no-t1` (recommended Qwen LC) | `bf16` |
  | Llama-3.1-8B-Instruct | `lc` (T1 on) | `bf16` |

  LC: KV dtype `rabit_kv2`, padding fix, BF16 key minima, BP2 bf16x3 `64,32,8,3`, D1 / D2 / M1, and T1 for Llama.
  BF16: KV dtype `bfloat16`, no RABIT switch. T1, D1 and D2 are decode paths; prompt scoring runs no decode step.
- **Recorded configuration.** For every leg the engine configuration was read back from the running engine, and for LC the
  switches were read from the engine process: padding fix, K-min, D1, D2 and M1 on; T1 off (Qwen) or on (Llama); BP2
  `batched_v2`, bf16x3, `{BLOCK_M 64, BLOCK_N 32, num_warps 8, num_stages 3}`. In both LC legs every window's second chunk went
  through the batched prefill path in every layer (2,464 = 88 × 28 layer calls for Qwen, 2,816 = 88 × 32 for Llama). The BF16
  legs had no RABIT variable in their environment. See `summary.json`, `legs`.
- **Data.** WikiText-2 train, the 88 formal windows per model of the bf16x3 against IEEE study: 36 windows of 32,608
  tokens and 52 of 17,408, article-aligned and disjoint. The token IDs of each window are pinned by `ids_sha256`.
- **Scoring.** One request per window: temperature 0, one output token, `prompt_logprobs=1`. Position *p* is the NLL of
  prompt token *p* given tokens 0 … *p*−1.

## Scored positions

The first chunk is prompt tokens 0 … 16,383. The second chunk starts at token 16,384, so the first position it predicts is
16,385. The last prompt token predicts no scored position.

| Window | All positions | Chunk 1 | Chunk 2 | Second-chunk prompt tokens |
|---|---|---|---|---:|
| 32,608 tokens | 1 … 32,607 (32,607) | 1 … 16,384 (16,384) | 16,385 … 32,607 (**16,223**) | 16,224 |
| 17,408 tokens | 1 … 17,407 (17,407) | 1 … 16,384 (16,384) | 16,385 … 17,407 (**1,023**) | 1,024 |

## Results

Relative difference = PPL(LC) / PPL(BF16) − 1. Interval: 95 % paired percentile bootstrap over windows (20,000 resamples,
seed 20261224). The paired *t* interval is in `summary.json`.

| Model | Window (n) | Positions | PPL LC | PPL BF16 | Relative difference | 95 % CI | Windows LC higher |
|---|---|---|---:|---:|---:|---|---:|
| Qwen | 32,608 (36) | all | 6.458 | 6.391 | **+1.05 %** | +0.92 to +1.22 | 36 |
| | | chunk 1 | 6.596 | 6.596 | −0.00 % | −0.01 to +0.00 | 17 |
| | | chunk 2 | 6.322 | 6.191 | **+2.12 %** | +1.86 to +2.48 | 36 |
| Qwen | 17,408 (52) | all | 6.528 | 6.521 | **+0.10 %** | +0.07 to +0.13 | 47 |
| | | chunk 1 | 6.516 | 6.516 | −0.00 % | −0.01 to +0.01 | 23 |
| | | chunk 2 | 6.714 | 6.603 | **+1.69 %** | +1.28 to +2.21 | 49 |
| Llama | 32,608 (36) | all | 6.790 | 6.713 | **+1.15 %** | +1.05 to +1.28 | 36 |
| | | chunk 1 | 6.676 | 6.676 | +0.01 % | −0.00 to +0.01 | 24 |
| | | chunk 2 | 6.908 | 6.752 | **+2.31 %** | +2.12 to +2.58 | 36 |
| Llama | 17,408 (52) | all | 6.419 | 6.411 | **+0.12 %** | +0.10 to +0.14 | 52 |
| | | chunk 1 | 6.426 | 6.425 | +0.00 % | −0.00 to +0.01 | 28 |
| | | chunk 2 | 6.312 | 6.190 | **+1.98 %** | +1.68 to +2.30 | 51 |

**Reading.**
- Chunk 1 is within ±0.01 % of BF16 in all four cells.
- The difference is on chunk 2, whose attention reads the packed cache: +1.7 % to +2.3 %.
- The all-position figure follows the share of chunk-2 positions: 16,223 of 32,607 at 32,608 tokens, 1,023 of 17,407 at
  17,408 tokens. The small all-position figure at 17,408 tokens reflects that share, not a smaller per-position effect.

**What this does not show.** Equivalence to BF16 (no margin was set), downstream quality, perplexity on other data,
contexts above 32,608 tokens, concurrent requests, or quality of generated tokens.

## Related figures

- **Earlier Qwen configuration, side by side (not a reproduction).** Padding fix + K-min + batched prefill with the IEEE
  dot, 128 different train-split windows of 17,408 tokens, second-chunk perplexity: +1.98 % (90 % CI +1.72 to +2.25). The
  dot product, windows and interval level differ from the Qwen 17,408 chunk-2 figure above (+1.69 %, 95 % CI +1.28 to +2.21).
- **Consistency with the bf16x3 against IEEE study.** That study saved the log-probs of the chunk-2 positions. On those
  positions the LC log-probs of this run were bitwise equal to the study's bf16x3 run for 88 of 88 windows per model. This
  covers only the chunk-2 positions.

## Files

| File | Content |
|---|---|
| `summary.json` | Settings, recorded configuration per leg, scored positions, and every figure (bootstrap and *t* intervals) |
| `windows.json` | Per window: token-ID hash, mean NLL of each arm for all / chunk-1 / chunk-2 positions, and the chunk-2 consistency flag |
| `recompute.py` | Recomputes every figure in `summary.json` from `windows.json` (standard library only) |
| `MANIFEST.sha256` | SHA-256 of the files above, as stored in Git |

```
python results/experiments/lc_bf16_ppl_2026_12/recompute.py
```

Pod logs and per-token log-probs are kept locally and are not published.
