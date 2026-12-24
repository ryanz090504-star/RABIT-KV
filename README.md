# RABIT-KV

*Ryan Zhang*

A language model keeps a cache of information about earlier tokens so it can reuse it when generating the next one. Longer prompts and more requests fill that cache faster. RABIT-KV packs the cache into **3-bit keys and 2-bit values** inside vLLM.

**With the optional long-context configuration (LC), 5.08× as many cached tokens as BF16 on one H100**, using the same GPU memory allocation setting. That extra capacity lets the engine keep more requests in flight when the cache is full.

[Paper](paper/v2/main.pdf) · [Method](docs/METHOD.md) · [Results](docs/RESULTS.md) · [Configure](docs/RELEASE_NOTES_v0.2.0.md#configurations) · [Reproduce](benchmarks/README.md)

![Paged KV capacity per model on a shared scale: Llama 393,056 BF16 tokens vs 1,997,536 with RABIT-KV; Qwen 902,720 BF16 tokens vs 4,587,616 with RABIT-KV. Both are 5.08 times their own BF16 baseline.](docs/assets/lc-kv-capacity.svg)

*Each bar counts all token slots in that model’s cache pool. The original Llama layout in the paper and v0.1.0 archive measured 5.28×. The long-context layout stores the key-group minima in BF16, which takes more space per page. [Capacity measurements](results/experiments/fuv_2026_12/README.md#kv-capacity) · [Page accounting](docs/METHOD.md#storage-and-capacity-accounting).*

<a id="optional-long-context-configuration-v020-rc1"></a>

## Results: the long-context configuration

The optional long-context configuration (**LC**) in `v0.2.0` was tested against BF16 on the same H100. Both model performance tests enabled **T1**, which batches decoding across requests.

| Measured on one H100, BF16 → LC | Llama-3.1-8B-Instruct | Qwen2.5-7B-Instruct |
|---|---:|---:|
| Paged cache capacity | 393,056 → **1,997,536** tokens | 902,720 → **4,587,616** tokens |
| Time to first token, 32,608-token prompt | 4.47 → **6.38 s** | 3.97 → **4.92 s** |
| Average requests in flight (up to 64 offered) | 46.3 → **62.4** | 61.0 → **61.9** |
| Output throughput (up to 64 offered) | 74.99 → **56.58 tok/s** | 84.67 → **78.90 tok/s** |

The client could keep up to 64 requests outstanding, each with 8,192 input tokens and 32 output tokens. The in-flight count averages how many requests the engine had started and not yet finished over the middle 80% of the run. On Llama, LC increased that count while producing fewer output tokens per second. [Full performance results](results/experiments/fuv_2026_12/README.md).

**Question answering (separate Qwen test, T1 off).** The recommended Qwen LC setup scored **46.65 vs 46.36 F1** on the same 100 questions from an earlier HotpotQA holdout. The paired difference of **+0.29 F1** (95% CI **−2.45 to +3.39**) met the prespecified noninferiority margin of −3 F1 points. The 39 questions whose prompts required two chunks had an inconclusive result. [Quality results and recomputation](results/experiments/qwen_hotpotqa_lc1_2026_12/README.md).

**Prompt perplexity against BF16 KV (separate test, both models).** On WikiText-2 windows of 17,408 and 32,608 tokens, final LC (Qwen `lc-no-t1`, Llama `lc`) raised perplexity over all scored positions by **+0.10% / +1.05%** for Qwen and **+0.12% / +1.15%** for Llama. On the second-chunk positions, which read the packed cache, the increases were **+1.69% / +2.12%** and **+1.98% / +2.31%**. [Perplexity results and recomputation](docs/RESULTS.md#final-lc-prefill-perplexity-against-bf16-december-2026).

**Recommended Qwen setting (T1 off), separate C64 test.** In this single H100 run at up to 64 requests in flight, the recommended Qwen configuration with T1 off kept the **5.08×** KV pool capacity and delivered **86.7%** of BF16 output throughput. [Three-arm results](docs/RESULTS.md#qwen-t1-on-and-off-at-c64-december-2026).

<a id="the-design-3-bit-keys-2-bit-values"></a>
<a id="what-changed-when-i-tested-qwen"></a>
<a id="latest-experiments-december-2026"></a>

## What the project solved

| Research question | What was built or learned | Result |
|---|---|---|
| **How much can a packed cache hold inside a running engine?** | Designed a packed page layout, integrated it into vLLM's allocator, and checked the byte accounting against observed capacity. | Original Llama layout: **5.2785× measured vs 5.2784× predicted** relative to BF16. [Capacity results](docs/RESULTS.md#matched-serving-results) |
| **Does the cache stay correct as tokens age?** | Compared stored state and aging against an independently implemented reference on the same device. Also tested retrieval in a separate logical evaluator. | Under the tested same-device conditions, stored state and aging matched the independent reference. Separately, in a Llama logical retrieval test, the original layout scored **57/57** needle-in-a-haystack hits, the same as BF16. [Canonical evidence](results/experiments/canonical_quality_v2/) · [What the reference checks](docs/METHOD.md#canonical-quality-versus-serving) |
| **Why did the packed cache fail in Qwen serving?** | Traced a serving defect to unused zero-filled slots that distorted the key quantization range; tested the padding fix separately from the key metadata change. | On **32 single-chunk development windows**, perplexity fell from **120.86 to 8.63** with the padding fix alone (BF16: **7.78**). The opt-in padding fix addresses the serving defect. The cause of Qwen’s quality loss in the separate canonical evaluator has not been established. [Diagnosis and ablations](docs/research/KV_CACHE_UPDATE_QWEN_LLAMA.md) · [Canonical versus serving](docs/METHOD.md#canonical-quality-versus-serving) |
| **Why did later prompt chunks take so long?** | Profiled the second chunk, batched its attention queries, and tested a faster dot product within that batched path. | For a Llama 8,192-token prompt in two chunks, one validation run measured **0.76 s vs 2.50 s** to first token for the batched path with bf16x3 vs IEEE arithmetic. [Profiling](docs/research/RESULTS_INDEX_2026_12.md) · [Timing evidence](results/experiments/fuv_2026_12/README.md) |
| **Does the combined system hold up on question answering?** | Tested the recommended Qwen configuration against BF16 with a prespecified margin, reporting the all-question result and the two-chunk subset separately. | **+0.29 F1** on the 100-question re-test, meeting the **−3 F1** margin for that set. [Quality evidence](results/experiments/qwen_hotpotqa_lc1_2026_12/README.md) |

[Full research map and earlier experiments](docs/research/README.md) · [Experiment and evidence index](results/README.md)

## Limits of the evidence

- The matched LC performance tests cover two models on one GPU type, an 80 GB H100. The longest prompt used in that comparison had 32,608 tokens. Pooled token capacity does not establish the maximum context for a single request.
- At the 64-request setting, Llama delivered **75%** of BF16 throughput and Qwen delivered **93%**. Time to first token at 32,608 tokens was higher for LC on both models.
- Prompt perplexity against BF16 KV was measured only on WikiText-2 windows of 17,408 and 32,608 tokens, one request at a time, for the two models. No equivalence margin was set, so these figures do not establish equivalence to BF16.
- Llama question answering with final LC has not been measured; the Qwen result reuses the earlier 100 questions and establishes noninferiority only for the tested set and margin.
- LC requires manual activation. The recommended Qwen settings leave T1 off. The Qwen column in the main performance table shows the FUV run with T1 on. The separate Qwen C64 comparison above includes both T1 on and T1 off.

## Try it

Start with the [validated environment](docs/RELEASE_NOTES_v0.2.0.md#reproduction) and [model-specific settings](docs/RELEASE_NOTES_v0.2.0.md#configurations). The original layout remains the software default.

Use the [reproduction guide](benchmarks/README.md) to choose between the public performance helper, the historical adapter, and offline recomputation. The public LC helper has offline checks; the reported GPU runs used separate runners.

## Paper and citation

[Paper](paper/v2/main.pdf) · [Appendix](paper/v2/appendix.pdf) · [Software archive](https://doi.org/10.5281/zenodo.23352594) (all versions; v0.1.0: [10.5281/zenodo.23352595](https://doi.org/10.5281/zenodo.23352595)) · [Citation](CITATION.cff)

Original RABIT-KV code by Ryan Zhang is licensed under [Apache-2.0](LICENSE). See [licensing scope](docs/LICENSING.md).
