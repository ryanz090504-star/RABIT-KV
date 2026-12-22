# December 2026: final validation of the optional long-context configuration (FUV)

This is a single validation run on one NVIDIA H100 80GB HBM3 (driver 595.112.07; torch 2.11.0+cu130, Triton 3.6.0) on
2026-12-21. It measured the optional long-context configuration ("LC") and the BF16 KV cache in the same instance.

The registered analysis decision is **COMPLETE**:
* the served code equals the frozen tree;
* 8/8 quality anchors reproduced bitwise;
* 12/12 throughput points valid;
* 18/18 single-request cells decidable;
* every timing used is free of JIT compilation.

LC is **opt-in**. Without its environment switches, the engine keeps the original RABIT-KV compute path and the default
page layout. The new version still allocates one small BF16 scratch buffer in the decode workspace (2 KiB for Llama,
1 KiB for Qwen).

## What LC is

* **KV cache.** `kv_cache_dtype="rabit_kv2"`, the released K3/V2/G32/R4 layout, with two changes:
  * the range of an unfinished key group is taken from real tokens only (padding fix);
  * the key-group minima are stored in BF16 (K-min).
* **Prefill.** Later prefill chunks use the batched prefill path BP2 (`batched_v2`), with the `bf16x3` dot at block
  configuration `64,32,8,3`.
* **Decode.** The D1, D2 and M1 decode/memory optimisations, plus T1, which batches all decode requests of a step.
  * In FUV, T1 was on for both models. **Every Qwen LC figure on this page is for LC with T1.**
  * The configuration recommended for Qwen in everyday use is LC **without** T1, because T1 has no GPU numerical check on
    Qwen. That configuration was not measured in FUV.

| Switch | LC value |
|---|---|
| `VLLM_RABIT2_EXCLUDE_OPEN_K_PADDING` | `1` |
| `VLLM_RABIT2_KMIN_BF16` | `1` |
| `VLLM_RABIT2_PREFILL_IMPL` | `batched_v2` |
| `VLLM_RABIT2_BP2_DOT` | `bf16x3` |
| `VLLM_RABIT2_BP2_CFG` | `64,32,8,3` |
| `VLLM_RABIT2_DECODE_D1` / `_D2` / `VLLM_RABIT2_PREFILL_M1` | `1` / `1` / `1` |
| `VLLM_RABIT2_DECODE_T1` | `1` in FUV for both models (recommended off for Qwen; not measured off) |

**Engine settings** (both arms):
* dtype bfloat16, block size 32, max_model_len 32,768;
* max_num_batched_tokens 16,384 (chunked prefill), prefix caching off;
* gpu_memory_utilization 0.82;
* eager mode, with no CUDA graphs and no compilation; Triton attention backend;
* max_num_seqs = C.

**Models:**
* Qwen/Qwen2.5-7B-Instruct, revision `16c174980d8a1492910551634b4969e69cdc2444`.
* Llama-3.1-8B-Instruct, recorded as `LLM-Research/Meta-Llama-3.1-8B-Instruct`, revision
  `359efdbb8af05b788a4ad4185215c6b8caa9052c`.

The 12 served source files are listed with their hashes in [served-tree-sha256.json](served-tree-sha256.json).

## KV capacity

Both arms use the same engine setting, `gpu_memory_utilization` = 0.82; the KV pool is what that budget leaves.

| Model | BF16 pool tokens | LC pool tokens | Ratio |
|---|---:|---:|---:|
| Llama | 393,056 | 1,997,536 | **5.08×** |
| Qwen | 902,720 | 4,587,616 | **5.08×** |

**5.08× is the token capacity of the paged KV pool,** not a reduction in whole-GPU memory.
* Both arms pre-allocate under the same `gpu_memory_utilization` setting (0.82).
* **NVML peak**, throughput points and single requests together: **66.14–67.76 GiB** (throughput 66.14–67.46 GiB, single
  requests 66.16–67.76 GiB). LC is **0.05–1.60 GiB** above its paired BF16 run (same model and concurrency, or same
  model and prompt length).
* **Torch peak:** 64.8–65.0 GiB at the 12 throughput points. Single requests, listed separately: 63.7–65.0 GiB.
* Card memory after requests stays at the pre-allocated level in both arms.
* Memory data: [throughput.csv](throughput.csv) and [single_request.csv](single_request.csv); GiB = 1024³ bytes,
  recomputed from their MiB columns.

## Throughput (Qwen LC measured with T1; Exp6 workload: 8,192-token prompts, 32 output tokens; 128 measured requests at C16 / C32, 256 at C64)

| Model | C | BF16 tok/s | LC tok/s | LC / BF16 | TTFT med BF16 / LC (s) | TPOT med BF16 / LC (ms) | Requests in flight BF16 / LC |
|---|---:|---:|---:|---:|---|---|---|
| Llama | 16 | 71.81 | 60.31 | 0.84 | 28.4 / 33.2 | 169 / 218 | 16 / 16 |
| Llama | 32 | 74.18 | 58.90 | 0.79 | 27.4 / 32.5 | 376 / 485 | 30.8 / 31.4 |
| Llama | 64 | 74.99 | 56.58 | 0.75 | 54.8 / 67.5 | 577 / 1,077 | **46.3** / 62.4 |
| Qwen | 16 | 80.43 | 82.22 | 1.02 | 25.3 / 24.7 | 150 / 155 | 16 / 16 |
| Qwen | 32 | 83.01 | 80.79 | 0.97 | 24.5 / 24.3 | 335 / 349 | 30.8 / 31.1 |
| Qwen | 64 | 84.67 | 78.90 | 0.93 | 48.3 / 50.4 | 715 / 769 | 61.0 / 61.9 |

**How to read the table:**
* **Llama.** LC is slower than BF16 at every concurrency tested.
* **Qwen.** LC is close to BF16: 0.93–1.02.
* **Requests in flight** is the time-weighted mean over the middle 80 % of each run. BF16 Llama at nominal C64 holds only
  about 46 requests, because its pool fits about 47 prompts of this length.
* **Run conditions.** No point had preemptions. The engine CPU clock was 2,100 MHz at every point. One run per point.
* **JIT.** The Qwen C64 LC point compiled kernels during its first measured pass (32 new Triton files). Its reading comes
  from the registered repeat pass, which compiled nothing.

Data: [throughput.csv](throughput.csv).

## Single requests (Qwen LC measured with T1; 128 output tokens; median of 3 timed requests after a warm-up, all JIT-free)

| Model | Prompt tokens | TTFT ms BF16 / LC | TPOT ms BF16 / LC | CPU MHz BF16 / LC |
|---|---:|---|---|---|
| Llama | 8,192 | 417 / 332 | 21.2 / 29.7 | 2,100 / 2,100 |
| Llama | 17,408 | 1,446 / 1,053 | 21.6 / 29.5 | 2,100 / 2,100 |
| Llama | 32,608 | 4,469 / 6,379 | 21.6 / 30.8 | 2,100 / 2,100 |
| Qwen | 32,608 | 3,967 / 4,916 | 19.3 / 26.9 | 2,100 / 2,100 |

**Qwen at 8,192 and 17,408 tokens is not compared here.** The LC requests ran at a CPU clock of 4,000 MHz and the BF16
requests at 2,100 MHz, and Qwen's decode time depends on the host clock. Those cells are in
[single_request.csv](single_request.csv) only, as raw readings.

**Long-prompt latency** (same instance and clock): at 32,608 tokens, LC has a higher TTFT than BF16 (Llama 1.43×, Qwen
1.24×) and a higher TPOT (Llama 1.43×, Qwen 1.39×). TTFT is time to first token, not pure prefill time.

## Earlier test conditions, re-measured (LC, quality-instrumented engine)

| Condition | This run | Earlier validation |
|---|---|---|
| Qwen, 32,608-token prompt (two-chunk) TTFT | 4.97 s | 4.92 s |
| Qwen, 17,408-token prompt TTFT | 0.88 s | 0.84 s |
| Llama, 32,608-token prompt TTFT | 6.43 s | 6.37 s |
| Llama, 17,408-token prompt TTFT | 1.05 s | 1.01 s |
| Llama, 8,192-token prompt, two 4,096-token chunks, TTFT bf16x3 / IEEE | 0.76 / 2.50 s | 0.69 / 2.44 s |

The Llama 8K TPOT was about 29 ms in this run, against about 15.4 ms earlier. These legs record no CPU clock. The likely
cause is the lower host clock of this instance, but that is not measured.

## Quality: what is and is not established

**Established:**
1. **bf16x3 against the IEEE dot in BP2** (prefill perplexity, two-chunk). Equivalent within **±0.2 %** (90 % CI, two
   one-sided tests) for Llama and Qwen at 17,408 and 32,608 tokens. All four CIs lie inside [−0.11 %, +0.09 %].
2. **BP2 (IEEE) against the original per-request prefill path.** Equivalent within ±0.2 % for Qwen at 17,408 tokens.
3. **Decode optimisations.** Bitwise identical to the base decode path on the H100:
   * D1 / D2 / M1 for Qwen (IEEE dot, 17,408 and 32,608 tokens);
   * T1 for Llama (IEEE dot, a 16-request workload).
4. **This run.** The 8 Stage B anchor log-prob sets were reproduced **bitwise** (2 models × 17,408 / 32,608 × IEEE /
   bf16x3). This is a reproduction check of code and environment, not a new equivalence test.

**Not established (no equivalence is claimed):**
* **Equivalence to BF16 KV.** Prompt perplexity against BF16 was measured only in these settings (WikiText-2):

  | Configuration | Model | Data | vs BF16 |
  |---|---|---|---|
  | Padding fix + K-min + BP2, IEEE dot | Qwen | 128 train-split windows of 17,408 tokens, two-chunk, second-chunk perplexity | +1.98 % (90 % CI +1.72 to +2.25) |
  | Padding fix + K-min, original per-request prefill | Qwen | 32 validation-split windows of 1,152 tokens, one- / two-chunk | +1.87 % / +2.23 % |
  | Padding fix + K-min, original per-request prefill | Llama | the same design | +1.79 % / +1.97 % |

  Not measured against BF16: LC with the bf16x3 dot, Llama with BP2, and Llama at 17,408 or 32,608 tokens.
* **K-min on Llama.** It brings no measurable benefit, and an increase above 0.5 % in two-chunk perplexity was not excluded
  (+0.40 %, upper bound +0.86 %).
* **BP2 against the original path for Llama.**
* **T1 numerics on GPU for Qwen** (checked only in a CPU interpreter).
* **Generated-text or downstream-task quality** under LC.
* **Batch-dependent prefill split points** under concurrent load.
* **Other settings:** context above 32,608 tokens; other models or GPUs; CUDA graphs, torch.compile, multi-GPU.

All throughput and single-request numbers here are performance readings (synthetic token-ID prompts, greedy decoding,
fixed output length).

## Files

* **[fuv-check.json](fuv-check.json).** The registered analysis output, verbatim.
  * Its `scope` text contains three errors, corrected in [ERRATUM.md](ERRATUM.md):
    * the margin is ±0.2 %, not ±0.5 %;
    * the +1.98 % against BF16 is not an equivalence;
    * D1 / D2 / M1 were checked on Qwen and T1 on Llama.
  * The decision and every number are unaffected.
* **[throughput.csv](throughput.csv)** and **[single_request.csv](single_request.csv).** Generated from `fuv-check.json`.
* **[served-tree-sha256.json](served-tree-sha256.json).** The 12 served files and their LF-normalised SHA-256 hashes.
