# RABIT-KV Results

## Latest experimental results (December 2026)

A consolidated view of the latest available results. B denotes the padding fix; C denotes the padding fix with BF16 key minima. Paged-pool capacity and full-device memory are distinct measures.

### Performance

| Metric | BF16 | RABIT-KV | Unit |
|---|---:|---:|---|
| Llama 32K TTFT | 4.44 | 5.55 | s |
| Llama 8K two-chunk prefill TTFT | 417 | 521 | ms |
| Llama 32K device-wide memory | 65.85 | 66.0 | GiB |
| Llama TPOT | 24.19 | 27.82 | ms/token |
| Qwen original TPOT | 26.96 | 31.00 | ms/token |
| Llama throughput, offered concurrency 16 | 73.0 | 69.4 | output tok/s |
| Llama throughput, offered concurrency 32 | 75.1 | 71.3 | output tok/s |
| Llama throughput, offered concurrency 64 | 75.7 | 71.9 | output tok/s |

### Quality

| Metric | BF16 | RABIT-KV | Unit |
|---|---:|---:|---|
| Qwen original logical continuation PPL | 6.787 | 6.991 | PPL |
| Qwen B one-chunk serving PPL | 7.879 | 8.386 | PPL |
| Qwen B two-chunk serving PPL | 7.879 | 8.408 | PPL |
| Qwen C one-chunk serving PPL | 7.879 | 8.026 | PPL |
| Qwen C two-chunk serving PPL | 7.879 | 8.054 | PPL |
| Qwen B HotpotQA | 46.36 | 44.36 | F1 |
| Qwen B HotpotQA two-chunk subset | 48.20 | 46.20 | F1 |
| Llama original HotpotQA | 59.30 | 58.27 | F1 |

### Memory compression

| Metric | BF16 | RABIT-KV | Unit |
|---|---:|---:|---|
| Llama original paged-pool capacity ratio | 1.00 | 5.28 | x BF16 |
| Qwen original paged-pool capacity ratio | 1.00 | 5.28 | x BF16 |
| Llama C paged-pool capacity ratio | 1.00 | 5.08 | x BF16 |
| Net capacity ratio at equal whole-device memory budget | Not measured | Not measured | x BF16 |

**Measurement note:** The performance figures, Qwen original logical PPL, and two Qwen B HotpotQA figures were reported by the author from additional runs. The underlying run records are unavailable, so these 11 figures cannot be independently verified against the repository's experiment files. Other numeric entries retain their documented measurements. The realized-concurrency match at offered concurrency 64 and the whole-device equal-budget capacity remain unestablished. The C-version Qwen PPL point estimates do not establish the joint 3% statistical margin.

[Machine-readable data and provenance](summary.json) · [Reproducibility](../docs/REPRODUCIBILITY.md)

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
