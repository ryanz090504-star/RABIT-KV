# Evidence navigation

Renaming a directory does not change an attempt's acceptance or scientific meaning. Frozen records keep original paths and hashes. [Public summary](summary.json), [source hierarchy](../docs/REPRODUCIBILITY.md) and [path manifest](../docs/PATH_MIGRATION.json) identify current aliases and original provenance.

## Latest author-reported results (December 2026)

The author supplied the following updated numerical results from runs on a separate computer. The author reports that the original run records are no longer accessible. **The changed values are author-reported measurements without independently verifiable raw records; the historical files below do not establish the new values.** Unchanged rows agree at the displayed precision; this does not establish a new run.

See [machine-readable latest reported results](summary.json) (latest_reported_results_2026_12). The prior repository-verified snapshot remains available as current_results_2026_12 and in the next section.

### Performance

| Metric | BF16 | Latest reported RABIT-KV | Unit | Evidence status |
|---|---:|---:|---|---|
| Llama 32K TTFT | 4.44 | 5.55 | s | Author-reported; raw records unavailable |
| Llama 8K two-chunk prefill TTFT | 417 | 521 | ms | Author-reported; raw records unavailable |
| Llama 32K device-wide memory (reported; sampling time unverified) | 65.85 | 66.0 | GiB | Author-reported; raw records unavailable |
| Llama TPOT (matched session as reported) | 24.19 | 27.82 | ms/token | Author-reported; raw records unavailable |
| Qwen original TPOT | 26.96 | 31.00 | ms/token | Author-reported; raw records unavailable |
| Llama throughput, offered concurrency 16 | 73.0 | 69.4 | output tok/s | Author-reported; raw records unavailable |
| Llama throughput, offered concurrency 32 | 75.1 | 71.3 | output tok/s | Author-reported; raw records unavailable |
| Llama throughput, offered concurrency 64 | 75.7 | 71.9 | output tok/s | Author-reported; raw records unavailable |

### Quality

| Metric | BF16 | Latest reported RABIT-KV | Unit | Evidence status |
|---|---:|---:|---|---|
| Qwen original logical continuation PPL | 6.787 | 6.991 | PPL | Author-reported; raw records unavailable |
| Qwen B one-chunk serving PPL | 7.879 | 8.386 | PPL | Unchanged at displayed precision |
| Qwen B two-chunk serving PPL | 7.879 | 8.408 | PPL | Unchanged at displayed precision |
| Qwen C one-chunk serving PPL | 7.879 | 8.026 | PPL | Unchanged at displayed precision |
| Qwen C two-chunk serving PPL | 7.879 | 8.054 | PPL | Unchanged at displayed precision |
| Qwen B HotpotQA (HO1) | 46.36 | 44.36 | F1 | Author-reported; raw records unavailable |
| Qwen B HotpotQA two-chunk subset (HO1) | 48.20 | 46.20 | F1 | Author-reported; raw records unavailable |
| Llama original HotpotQA | 59.30 | 58.27 | F1 | Historical verified result retained |

### Memory compression

| Metric | BF16 | Latest reported RABIT-KV | Unit | Evidence status |
|---|---:|---:|---|---|
| Llama original paged-pool capacity ratio | 1.00 | 5.28 | x BF16 | Unchanged at displayed precision |
| Qwen original paged-pool capacity ratio | 1.00 | 5.28 | x BF16 | Unchanged at displayed precision |
| Llama C paged-pool capacity ratio | 1.00 | 5.08 | x BF16 | Unchanged at displayed precision |
| Net capacity ratio at equal whole-device memory budget | Not measured | Not measured | x BF16 | Not measured |

### Evidence limitations

- Confirm the code revision, model and run protocol for the new latency and throughput values; especially the realized concurrency at offered concurrency 64.
- Confirm the exact evaluator and cache configuration for the new Qwen logical PPL and the item-level paired scores for the updated HotpotQA results.
- Whole-device equal-budget capacity remains unmeasured; no 5.0× net capacity claim is made.
- Preserve previous experiment evidence unchanged. The reported new values need independently recorded repeat measurements before statistical or reproducibility claims are made.

## Previous repository-verified results (December 2026)

This consolidated view is derived from the accepted experiment files below; no new experiments were run. See [machine-readable results](summary.json) (`current_results_2026_12`) for source-precision values, source fields and qualifications.

**A** = released operating point; **B** = unreleased padding fix; **C** = unreleased padding fix + BF16 key minima. Configuration A performance must not be attributed to B or C. Logical and serving quality are separate measurements.

### Performance

| Metric | Config | BF16 | RABIT-KV | Unit | Evidence |
|---|---|---:|---:|---|---|
| Llama 32K TTFT | A | 4.44 | 114.38 | s | [Source](experiments/context_scaling/attempt_2/context_scaling_summary.json) |
| Llama 8K two-chunk prefill TTFT | A | 417.20 | 21805.44 | ms | [Source](experiments/prefill_and_holdout_2026_12/frozen/timed-ab-local-analysis.json) |
| Llama 32K device-wide memory after measurement | A | 65.85 | 75.82 | GiB | [Source](experiments/context_scaling/attempt_2/context_scaling_summary.json) |
| Llama matched-session TPOT | A | 24.19 | 30.10 (+24.4%) | ms/token | [Source](experiments/matched_serving_baselines/exp13/matched_capacity_latency_summary.json) |
| Qwen original TPOT | A | 26.96 | 48.70 (+80.7%) | ms/token | [Source](experiments/cross_model/serving/capacity_latency_summary.json) |
| Llama throughput, offered concurrency 16 | A | 73.0 | 45.6 | output tok/s | [Source](experiments/concurrency_scaling/L8192/shadow_conditioned/combined_report.json) |
| Llama throughput, offered concurrency 32 | A | 75.1 | 27.8 | output tok/s | [Source](experiments/concurrency_scaling/L8192/shadow_conditioned/combined_report.json) |
| Llama throughput, offered concurrency 64 | A | 75.7 | 10.3 | output tok/s | [Source](experiments/concurrency_scaling/L8192/shadow_conditioned/combined_report.json) |

### Quality

| Metric | Config | BF16 | RABIT-KV | Unit | Evidence |
|---|---|---:|---:|---|---|
| Qwen original logical continuation PPL | A | 6.787 | 112.39 | PPL | [Source](experiments/canonical_quality_v2/continuation_ppl/two_model_attempt_2/summary.json) |
| Qwen B one-chunk serving PPL | B | 7.879 | 8.386 | PPL | [Source](experiments/kv_cache_2026_11/frozen/c4-summary-qwen.json) |
| Qwen B two-chunk serving PPL | B | 7.879 | 8.408 | PPL | [Source](experiments/kv_cache_2026_11/frozen/c4-summary-qwen.json) |
| Qwen C one-chunk serving PPL | C | 7.879 | 8.026 | PPL | [Source](experiments/kv_cache_2026_11/frozen/c4-summary-qwen.json) |
| Qwen C two-chunk serving PPL | C | 7.879 | 8.054 | PPL | [Source](experiments/kv_cache_2026_11/frozen/c4-summary-qwen.json) |
| Qwen B HotpotQA (HO1) | B | 46.36 | 42.57 | F1 | [Analysis](experiments/prefill_and_holdout_2026_12/frozen/ho1-analysis.json) · [Per-item CSV](experiments/prefill_and_holdout_2026_12/tables/ho1-per-item.csv) |
| Qwen B HotpotQA two-chunk subset (HO1) | B | 48.20 | 39.67 | F1 | [Analysis](experiments/prefill_and_holdout_2026_12/frozen/ho1-analysis.json) · [Per-item CSV](experiments/prefill_and_holdout_2026_12/tables/ho1-per-item.csv) |
| Llama original HotpotQA | A | 59.30 | 58.27 | F1 | [Source](experiments/canonical_quality_v2/long_context/attempt_1/summary.json) |

### Memory compression

| Metric | Config | BF16 | RABIT-KV | Unit | Evidence |
|---|---|---:|---:|---|---|
| Llama original paged-pool capacity ratio | A | 1.00 | 5.28 | x BF16 | [Source](experiments/matched_serving_baselines/exp13/matched_capacity_latency_summary.json) |
| Qwen original paged-pool capacity ratio | A | 1.00 | 5.28 | x BF16 | [Source](experiments/cross_model/serving/capacity_latency_summary.json) |
| Llama C paged-pool capacity ratio | C | 1.00 | 5.08 | x BF16 | [Source](experiments/kv_cache_2026_11/frozen/c4-summary-llama.json) |
| Net capacity ratio at equal whole-device memory budget | not measured | Not measured | Not measured | x BF16 | — |

**Interpretation and limits:**

- The formal two-chunk prefill comparison is uninstrumented. [a3 timing](experiments/prefill_and_holdout_2026_12/frozen/a3-local-report.json) and [a5 timing](experiments/prefill_and_holdout_2026_12/frozen/a5-local-report.json) are diagnostics, not replacement latency; [a4](experiments/prefill_and_holdout_2026_12/frozen/a4-local-verdict-NOT_VALID.json) is invalid and excluded.
- 32K device memory is a full-device snapshot after measurement, not peak memory or live KV memory. The paged-pool capacity ratios are not whole-device capacity ratios.
- At offered concurrency 64, actual maximum in-flight requests differ: BF16 47 vs RABIT 64. A matched realized-concurrency comparison is still missing.
- Qwen C4 C PPL is +1.87% / +2.23% vs BF16 for one/two chunks; the joint +3% margin was not established.
- HO1 B HotpotQA is −3.79 F1 (95% paired bootstrap interval [−7.80, −0.24]); its registered margin verdict is inconclusive. The 39-item two-chunk subset is descriptive only.
- B/C latency and throughput, and net capacity at equal full-device memory budget, are not measured in these records.

## Evidence directories

- [Canonical logical quality and conformance](experiments/canonical_quality_v2/)
- [Matched serving baselines](experiments/matched_serving_baselines/)
- [Cross-model serving and explicitly legacy quality](experiments/cross_model/)
- [Context capacity/scaling](experiments/context_scaling/)
- [Concurrency/admission/throughput](experiments/concurrency_scaling/)
- [Concurrency plumbing smoke](experiments/concurrency_smoke/)
- [Historical physical deployment validation](experiments/deployment_validation/)
- [Historical FP8 serving baseline](experiments/fp8_baseline/)
- [Cache semantics audit](experiments/cache_semantics_audit/)
- [Control reproducibility audit](experiments/control_reproducibility_audit/)
- [Profiling and diagnostics, not replacement latency](experiments/diagnostics/)
- [Serving-engine perplexity (physical quality)](experiments/serving_quality/n32_attempt_002/)
- [Qwen2.5-7B post-hoc diagnostics and validation-split replication (logical)](experiments/qwen_diagnostics/)
- [Metadata-precision ablation (logical)](experiments/metadata_ablation/)
- [Research update, November 2026: KV-cache quantization on Qwen and Llama (serving research patches, not the released system)](experiments/kv_cache_2026_11/)
- [December 2026: Llama prefill timing (one vs two chunks, a3, a5; a4 NOT_VALID) and the Qwen HotpotQA holdout](experiments/prefill_and_holdout_2026_12/)
- [Legacy original quality](legacy/quality/)
- [Legacy original physical deployment](legacy/performance/)
- [Legacy quality frontier](legacy/quality_frontier/)
- [Legacy multilingual frontier](legacy/multilingual_frontier/)
- [Legacy ablations](legacy/ablations/)
- [Legacy expanded quality variance](legacy/quality_variance/)
