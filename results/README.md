# Evidence navigation

Start with the [results overview](../docs/RESULTS.md) for interpretation or the [research trail](../docs/research/README.md) for the sequence of experiments. This index points to the underlying evidence.

## Current LC: performance and downstream quality

| Evidence | What it covers |
|---|---|
| [LC validation (FUV)](experiments/fuv_2026_12/README.md) | Same-H100 performance and capacity comparison with BF16. Both measured models use T1. Includes the quality-scope erratum. |
| [Qwen HotpotQA re-test (LC1)](experiments/qwen_hotpotqa_lc1_2026_12/README.md) | Qwen quality comparison with T1 off on the same 100 questions as HO1. Includes per-item scores and offline recomputation. |
| [Qwen T1 on and off at C64](experiments/qwen_t1_perf_2026_12/README.md) | Single same-H100 run of BF16, LC with T1 on and LC with T1 off (recommended Qwen), using the public `lc_measure.py` without modification, plus an external observation-only hook. Includes the redacted decision record. |
| [Qwen T1 bitwise check](experiments/qwen_t1_bitwise_2026_12/README.md) | T1 on vs off on the final LC: C64 bitwise equal (T1_CORRECT), C16 not decided. Redacted decision record. |
| [Final LC against BF16: prefill perplexity](experiments/lc_bf16_ppl_2026_12/README.md) | Both models, 17,408 and 32,608 tokens; all, chunk-1 and chunk-2 positions with 95 % paired intervals. Per-window values and recomputation. |

## Diagnostics, ablations, and earlier QA

- [Qwen and Llama serving research patches](experiments/kv_cache_2026_11/): padding exclusion, BF16 key minima, and follow-up diagnostics.
- [Llama prefill timing and Qwen HotpotQA holdout (HO1)](experiments/prefill_and_holdout_2026_12/): valid a3/a5 timing, the invalid a4 record, and the padding-only Qwen comparison.
- [Qwen post-hoc logical diagnostics and validation-split replication](experiments/qwen_diagnostics/).
- [Logical metadata-precision ablation](experiments/metadata_ablation/).
- [Profiling and diagnostic measurements](experiments/diagnostics/).

## Original configuration and established baselines

- **Logical and serving quality:** [Canonical logical quality and conformance](experiments/canonical_quality_v2/) · [Serving perplexity](experiments/serving_quality/n32_attempt_002/) · [Cross-model serving and legacy quality](experiments/cross_model/).
- **Performance and capacity:** [Matched serving baselines](experiments/matched_serving_baselines/) · [Context capacity and scaling](experiments/context_scaling/) · [Concurrency, admission, and throughput](experiments/concurrency_scaling/) · [Historical FP8 baseline](experiments/fp8_baseline/).
- **Validation and audits:** [Concurrency plumbing smoke](experiments/concurrency_smoke/) · [Historical physical deployment validation](experiments/deployment_validation/) · [Cache semantics audit](experiments/cache_semantics_audit/) · [Control reproducibility audit](experiments/control_reproducibility_audit/).

## Legacy evidence

[Original quality](legacy/quality/) · [Physical deployment](legacy/performance/) · [Quality frontier](legacy/quality_frontier/) · [Multilingual frontier](legacy/multilingual_frontier/) · [Ablations](legacy/ablations/) · [Expanded quality variance](legacy/quality_variance/)

See the [recorded machine-readable summary](summary.json), [evidence hierarchy and provenance](../docs/REPRODUCIBILITY.md), and [path manifest](../docs/PATH_MIGRATION.json) for the original paths and statuses. Directory moves did not change acceptance decisions or frozen records.
