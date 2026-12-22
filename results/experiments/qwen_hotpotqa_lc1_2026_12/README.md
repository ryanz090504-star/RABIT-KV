# Qwen HotpotQA re-test: recommended Qwen LC vs BF16 KV (December 2026)

This is a downstream-quality test of the v0.2.0-rc.1 long-context configuration ("LC") on Qwen2.5-7B-Instruct. It
re-tests the **same 100 HotpotQA questions** as the earlier HO1 holdout. **No new held-out questions were added.**

## Result

The LC arm is the recommended Qwen configuration: padding fix, BF16 key minima, batched prefill BP2 with the bf16x3 dot
(`64,32,8,3`), and D1 / D2 / M1, with **T1 off**. It was compared with BF16 KV on the official LongBench F1:

| Comparison | Items | LC | BF16 | LC − BF16 (95% CI) | LC better / tied / worse | Verdict, −3 F1 margin |
|---|---:|---:|---:|---|---|---|
| **Primary:** all items | 100 | 46.65 | 46.36 | **+0.29 [−2.45, +3.39]** | 13 / 74 / 13 | **meets the margin** |
| **Secondary:** two-chunk items | 39 | 49.96 | 48.20 | **+1.76 [−4.96, +9.52]** | 8 / 25 / 6 | **inconclusive** |
| Single-chunk items (descriptive) | 61 | 44.54 | 45.18 | −0.64 [−1.88, +0.39] | 5 / 49 / 7 | — |

How to read these results:
- **Primary.** The pre-specified −3 F1 non-inferiority margin is met: the lower confidence bound (−2.45) is above −3. This
  rules out a loss larger than 3 F1 points on these 100 questions. It does **not** show that LC and BF16 are equivalent,
  or that LC is better.
- **Secondary.** On the 39 two-chunk items the interval contains −3, so a loss larger than the margin is not excluded.
  The result is not determined.
- **Scope.** The questions are HO1's. Every number is a re-test on one fixed set of 100 questions, not a new held-out result.

## Validity, truncation and path evidence

**Validity.** All 100 items were valid in both arms. An item was valid only when all of these held:
- the engine echoed the pinned prompt token IDs;
- the prefill ran in the expected chunks (16,384 tokens, then the rest);
- for LC two-chunk items, BP2 wrote exactly 28 active per-layer records with the released settings and the expected
  later-chunk length;
- no other item wrote a BP2 record;
- no T1 decode counter appeared.

**Truncation.** An answer counts as truncated when it stopped at the 32-token output limit (finish reason `length`).
Truncated answers stay in the analysis and are scored as returned.

| Arm | All | Single-chunk | Two-chunk |
|---|---:|---:|---:|
| LC | 20/100 | 13/61 | 7/39 |
| BF16 | 25/100 | 15/61 | 10/39 |

**BP2.** The run recorded a BP2 hit for all 39 two-chunk LC items. None of the 61 single-chunk items has a later chunk.

**Where the path evidence comes from.**
- The chunk sizes come from a runtime hook on the vLLM scheduler. It wraps the scheduling call without changing any engine
  file.
- The BP2 and decode-path evidence comes from the engine's own statistics files.
- Both were checked on the GPU at run time and condensed into the labels in `tables/lc1-per-item.csv`: validity class,
  prefill chunks and BP2.
- The raw hook and statistics files are not published, so the GPU path cannot be verified independently from this folder.

**BF16 reproducibility.** The BF16 arm's generated tokens equal HO1's BF16 outputs on all 100 items.

## Relation to HO1

HO1 compared a different RABIT configuration with BF16 on the same questions: the padding fix alone, on the original
per-query prefill path. Its result was −3.79 F1 [−7.80, −0.24], inconclusive. It stays as recorded, in
[prefill_and_holdout_2026_12](../prefill_and_holdout_2026_12/).

LC differs from that configuration in several ways at once: BF16 key minima, BP2 with bf16x3, D1 / D2 / M1, and the
released engine tree. No arm with BP2 turned off was run. The change from HO1 is therefore **not attributed to BP2**, or to
any single component.

## Setup

**Engine and model**
- Engine: repository commit `cf6b762`. The 12 served engine files equal the
  [FUV manifest](../fuv_2026_12/served-tree-sha256.json).
- Model: Qwen/Qwen2.5-7B-Instruct, revision `16c174980d8a1492910551634b4969e69cdc2444`.
- Hardware: one H100 80GB HBM3. Both arms ran in the same instance, one after the other (LC first), each in a fresh engine
  process.

**Inputs.** HO1's 100 LongBench hotpotqa rows with HO1's prompt token IDs, byte-identical (`prompt_ids_sha256` per item).
61 items fit in one 16,384-token prefill chunk; 39 need two.

**Engine and request settings (as HO1):**
- block size 32, max_model_len 32,768;
- chunked prefill with max_num_batched_tokens 16,384, no prefix caching;
- gpu_memory_utilization 0.82, eager execution, Triton attention backend, seed 0;
- one request at a time, greedy decoding, at most 32 new tokens.

**Scoring.** Official LongBench F1 (`benchmarks/experiments/canonical_longctx_tasks.py`, LF SHA-256 `b7664357…`), the maximum
over each item's references. The legacy F1 and exact match are in the frozen analysis, as secondary descriptions.

**Analysis.** The rules were fixed before the run. They reuse HO1's bootstrap method and −3 F1 margin.
HO1 reported the split descriptively; LC1 pre-specified the two-chunk subset as a secondary analysis.
- Paired percentile bootstrap: 20,000 resamples of the item pairs, `random.Random(20261130)`, bounds at 0-based sorted
  indices 500 and 19,499 (HO1's method).
- Margin −3 F1, applied separately to the primary and the secondary comparison.
- Items failing a validity check would have been reported separately and never scored. No item failed.

**Not run (this study only):**
- an arm with BP2 off;
- new held-out questions;
- longer outputs.

**Not part of this study:**
- **FUV itself measured no downstream quality.** Its scope is unchanged.
- **The public `benchmarks/public/lc_measure.py` script was not used** to produce these results. This run is not a GPU
  validation of that script.

## Files

| Path | What it is |
|---|---|
| `tables/lc1-per-item.csv` | One row per item and arm, 200 rows. Fields: row, ID, stratum, prompt token count and ID hash, validity class, prefill chunks, BP2 evidence, generated token count, finish reason, truncation flag, generated text, references, and the three scores |
| `frozen/lc1-analysis.json` | The analysis output as produced at run time (LF line endings) |
| `scripts/recompute.py` | Re-scores every answer from its generated text with the repository scorer. It then recounts the recorded validity labels, truncation flags and recorded BP2 hits, and recomputes the means, bootstrap intervals and verdicts from the public table. Everything is compared with `frozen/` (64 checks; exit status 0 = all pass). It cannot verify the GPU path independently of the unpublished raw logs |
| `provenance.json` | Run date, status, wall time and cost bound, engine and manifest hashes, model, input and scorer pins |
| `MANIFEST.sha256` | SHA-256 of every file in this folder (LF bytes) |

```
cd results/experiments/qwen_hotpotqa_lc1_2026_12
python scripts/recompute.py --out recomputed.json
```

Not published:
- Pod logs and archives;
- raw scheduler, BP2 and decode-counter files;
- spend records;
- account and deployment details;
- the run kit.
