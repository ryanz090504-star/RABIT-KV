# RABIT-KV

*Ryan Zhang*

[Paper](paper/v2/main.pdf) · [Software DOI](https://doi.org/10.5281/zenodo.23352595) · [Code: rabit_kv2.py](vllm-kvquant/vllm/v1/attention/ops/rabit_kv2.py) · [Method and cache lifecycle](docs/METHOD.md) · [Latest research report](docs/research/KV_CACHE_UPDATE_QWEN_LLAMA.md)

**On Llama-3.1-8B-Instruct, RABIT-KV held 5.28× as many cached tokens as BF16 in the same paged-cache budget.** In the primary serving quality test, perplexity rose by 1.42% with one-chunk prefill and 1.96% with two-chunk prefill.

A language model keeps keys and values for earlier tokens so it can attend to them when predicting the next one. I built RABIT-KV to answer a practical question: **how much context can a serving engine keep in the same memory, and what does it give up to do so?**

## The design: 3-bit keys, 2-bit values

RABIT-KV packs keys into 3 bits and values into 2 bits, groups keys in blocks of 32 tokens, and keeps the newest four tokens in BF16. I measured the token slots the running engine allocated on one H100, including the metadata stored in each cache page. The capacity figures describe that paged pool; per-sequence state outside it is counted separately in the [capacity breakdown](docs/RESULTS.md#capacity-accounting).

| What I measured on Llama | What I found |
|---|---|
| Cache capacity | 2,074,592 token slots versus 393,024 for BF16: **5.2785×** measured against **5.2784×** predicted from the page layout. That is **5.28× BF16**, **2.64× native FP8**, and **1.72× the tested TurboQuant K3/V4 configuration**. |
| Prediction quality | In the primary WikiText-2 serving test, perplexity rose by **+1.42%** with one-chunk prefill and **+1.96%** with two-chunk prefill. |
| Retrieval and question answering | In a separate evaluation, RABIT-KV and BF16 both scored **57/57** on needle-in-a-haystack and **100%** on 200 passage-retrieval examples. On HotpotQA, RABIT-KV scored **58.27 F1** against **59.30** for BF16 (100 examples). |
| Latency | In the matched single-request benchmark, time to first token rose from **59.99 to 144.65 ms** (2.41×); time per output token rose from **24.19 to 30.10 ms** (+24.4%). |
| Concurrency | With 8,192-token prompts, RABIT-KV sustained **64 concurrent requests**, while BF16 reached at most **47** in flight at once. RABIT-KV's throughput was still lower at every tested concurrency level. |

## What changed when I tested Qwen?

On Qwen2.5-7B, the same design produced a perplexity of 120.86 against 7.78 for BF16 in the serving engine. Lower is better. I traced most of the gap to an unfinished group: zeros in unused slots were affecting the range assigned to real keys.

Two evaluations need to be kept apart here:
- **Serving engine: cause located.** The padding problem was found in the serving kernel and fixed behind an opt-in switch (table below).
- **Canonical (logical) evaluator: cause not established.** Qwen's canonical loss (+1555.9% perplexity at the default operating point) has no established cause. Post-hoc diagnostics there show that excluding the padding removes most of the loss. Those diagnostics were run after the failure was known, and their replication was on another split, not a held-out confirmation. They do not explain the remaining gap, or why Qwen is affected and Llama is not. See [method](docs/METHOD.md#canonical-quality-versus-serving).

| Qwen serving configuration · one-chunk prefill, same 32 development windows used for debugging | Perplexity ↓ |
|---|---:|
| BF16 reference | 7.78 |
| Original RABIT-KV | 120.86 |
| Calculate the unfinished group’s range from real tokens only | 8.63 |
| Also store the key minima in BF16, keeping the keys at 3 bits | 7.88 |

On **32 fresh Qwen windows**, storing minima in BF16 lowered perplexity by **4.28% with one chunk** and **4.20% with two chunks**, relative to the padding fix alone. The test did not establish that both Qwen settings were within 3% of BF16. On Llama, the two-chunk test could not rule out a perplexity increase above 0.5%, so the overall confirmation did not pass.

To see where the change mattered, I replayed attention on fixed BF16 inputs across all 28 Qwen layers. Storing key minima in BF16 reduced attention-score error by about 65% in the first layer and 75% in the last. Across windows, the average error reduction showed no clear association with the gain in prediction quality.

That leaves a concrete design choice. Excluding unused slots fixes how a group’s range is calculated. Spending extra bits on its minimum helped Qwen, but on Llama it reduced capacity from **5.28× to 5.08× BF16** without a demonstrated quality benefit. The default engine keeps the original configuration. Both changes are available only as part of the opt-in [long-context configuration](#optional-long-context-configuration-v020-rc1) below.

## Optional long-context configuration (v0.2.0-rc.1)

Release candidate **v0.2.0-rc.1** (the final release is planned as v0.2.0) adds an **opt-in** long-context configuration
("LC") to the engine, enabled by environment switches. **Default configuration** below means the engine with every LC switch
unset: the October operating point K3/V2/G32/R4/META8g64 with its original paths. The figures in the sections above this
one are for the default configuration unless a row says otherwise. Without the switches, the original compute path and the default page layout stay in use; the new version still
allocates one small extra BF16 scratch buffer in the decode workspace (2 KiB for Llama, 1 KiB for Qwen). LC combines:
- the padding fix and BF16 key minima;
- batched prefill of later chunks;
- decode optimisations.

**Configurations:**
- **Llama:** LC including T1 (all decode requests of a step batched together). This is the measured configuration.
- **Qwen, as measured:** LC including T1.
- **Qwen, recommended for everyday use:** LC **without T1**. T1's numerics on a GPU were checked only on Llama. The Qwen
  configuration without T1 was **not** measured in this validation, and the Qwen figures below do not apply to it.

One final validation on an H100 measured LC against BF16 KV in the same instance:

| Measured configuration | Llama (LC with T1) | Qwen (LC with T1) |
|---|---:|---:|
| KV pool tokens vs BF16 | **5.08×** | **5.08×** |
| Requests in flight at C64, 8,192-token prompts (BF16 → LC) | 46 → 62 | 61 → 62 |
| Throughput vs BF16 at C16 / C32 / C64 | 0.84 / 0.79 / 0.75 | 1.02 / 0.97 / 0.93 |
| TTFT (not prefill alone), single 32,608-token prompt (LC) | 6.4 s | 4.9 s |
| TTFT / TPOT vs BF16 at 32,608 tokens | 1.43× / 1.43× | 1.24× / 1.39× |

**What these figures mean:**
- **Capacity.** 5.08× counts tokens in the paged KV pool. It is not a reduction in whole-GPU memory.
- **Speed.** LC is for capacity and long prompts. It is slower than BF16 for Llama and close to BF16 for Qwen.
- **The 32K TTFT is not a speed-up factor.** The October default configuration measured a median TTFT of **114.38 s**
  for a 32,736-token Llama prompt with 32 output tokens ([context scaling](docs/RESULTS.md#scaling-and-limitations)). LC
  measured **6.38 s** for a 32,608-token Llama prompt with 128 output tokens, in a different session.
  - The two runs differ in prompt length, output length, engine version and session.
  - The default configuration was not re-measured in this validation.
  - So no ratio between 114.38 s and 6.38 s is claimed.

**Perplexity against BF16 KV, only where it was measured** (prompt perplexity, WikiText-2):
- **Qwen, padding fix + K-min + batched prefill with the IEEE dot:** **+1.98 %** (90 % CI +1.72 % to +2.25 %).
  - Data: 128 train-split windows of 17,408 tokens, two-chunk prefill, second-chunk perplexity.
  - This is an earlier configuration with the IEEE dot, **not** the final LC. Final LC uses the bf16x3 dot, and its
    perplexity has not been measured against BF16.
- **Padding fix + K-min on the original per-request prefill path** (no batched prefill), one-chunk / two-chunk:
  - Qwen +1.87 % / +2.23 %;
  - Llama +1.79 % / +1.97 %.
  - Data: 32 validation-split windows of 1,152 tokens.
- **Not measured against BF16:**
  - LC itself, i.e. the bf16x3 dot;
  - Llama at 17,408 or 32,608 tokens.
- **bf16x3 against the IEEE dot.** This was compared only between those two. The prefill perplexity is equivalent within
  ±0.2 % for both models at 17,408 and 32,608 tokens.

**Downstream quality (Qwen, one re-test).** On the same 100 HotpotQA questions as the December holdout (no new questions),
the recommended Qwen LC (T1 off) scored **46.65 vs 46.36** official F1 against BF16. The paired difference was **+0.29**
(95% CI −2.45 to +3.39), which meets the pre-specified −3 F1 non-inferiority margin. This is not a demonstration of
equivalence or of an improvement. On the 39 two-chunk questions, the result is not determined (+1.76, CI −4.96 to +9.52).
[Results](results/experiments/qwen_hotpotqa_lc1_2026_12/README.md)

**Not established:** downstream quality beyond that re-test (other tasks, other models, new questions), and T1 numerics on
GPU for Qwen. FUV itself measured no downstream quality.

[Validation results and scope](results/experiments/fuv_2026_12/README.md) · [Release notes, switches, reproduction and measurement script](docs/RELEASE_NOTES_v0.2.0-rc.1.md)

## Latest experiments (December 2026)

- **Llama prefill:** on one 8,192-token prompt, splitting prefill into two chunks added about **21.5 s** to time to first token with RABIT-KV and almost nothing with BF16.
- **Where that time goes:** nearly all of it is spent in the second chunk. In instrumented runs, four cache-update and tail-attention code ranges took **93.9%** of the second chunk's host time window.
- **Qwen held-out questions:** on 100 HotpotQA questions not used during development, the padding-fix patch scored **3.79 F1 points** below BF16 (95% interval −7.80 to −0.24). Against the pre-registered 3-point margin, the result is inconclusive.
- **Qwen LC re-test on the same questions:** the recommended Qwen LC scored +0.29 F1 against BF16 (95% CI −2.45 to +3.39), meeting the 3-point margin. The difference from the padding-fix result is not attributed to any single component. [Details](results/experiments/qwen_hotpotqa_lc1_2026_12/README.md)

One timing attempt (a4) was not valid. It is recorded but not used. [Results index with configurations, data and recomputation](docs/research/RESULTS_INDEX_2026_12.md)

[Full results and limitations](docs/RESULTS.md) · [November research report](docs/research/KV_CACHE_UPDATE_QWEN_LLAMA.md) · [Tables and statistical reproduction](results/experiments/kv_cache_2026_11/) · [Supplement](paper/v2/appendix.pdf)

Original RABIT-KV code by Ryan Zhang is licensed under [Apache-2.0](LICENSE). See [licensing scope](docs/LICENSING.md) and [citation metadata](CITATION.cff).
