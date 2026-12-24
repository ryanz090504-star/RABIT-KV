# RABIT-KV v0.2.0: optional long-context configuration

**Status: v0.2.0 release.**
* The engine code is that of release candidate v0.2.0-rc.1, unchanged. This version adds the evidence collected after
  the candidate: the Qwen T1 bitwise check, the Qwen C64 run with T1 on and off, and the final LC against BF16 prompt
  perplexity. The candidate's notes are kept as [RELEASE_NOTES_v0.2.0-rc.1.md](RELEASE_NOTES_v0.2.0-rc.1.md).
* This document does not change the [v0.1.0 release record](RELEASE_DRAFT.md).

## Summary

v0.2.0 adds an **opt-in** long-context configuration ("LC") to the RABIT-KV engine in `vllm-kvquant/`.
* Without the switches, the original compute path and the default page layout are kept. Not every runtime detail is
  identical: the decode-tail workspace now also allocates one BF16 scratch buffer of num_kv_heads × head_size elements
  (2 KiB for Llama, 1 KiB for Qwen; one per device, stream and head shape).
* Every new path is off unless its environment switch is set.
* Evidence: one final validation on one H100, the [FUV results](../results/experiments/fuv_2026_12/README.md).

**What LC is for: more KV-cache capacity and practical long prompts.**
* The paged KV pool holds **5.08× as many tokens as BF16** for both models. This counts pool tokens; it is not a reduction
  in whole-GPU memory.
* With 8,192-token prompts at C64, LC keeps about 62 Llama requests in flight. BF16 is limited to about 46 by its pool.
* A single 32,608-token prompt has a time to first token (TTFT) of 6.4 s (Llama) and 4.9 s (Qwen, measured with T1).
  TTFT is not pure prefill time: it also includes scheduling and the first output token.

**What LC is not: a general speed-up over BF16, or equivalent to BF16 in quality.** See the measured comparisons below.

## Configurations

| Name | KV cache | Switches | Status |
|---|---|---|---|
| **Llama LC** | `rabit_kv2` | LC base + `VLLM_RABIT2_DECODE_T1=1` | Measured in FUV. T1 has a GPU bitwise check on Llama |
| **Qwen LC as measured** | `rabit_kv2` | LC base + `VLLM_RABIT2_DECODE_T1=1` | Measured in FUV. FUV's Qwen LC performance figures use T1 on. |
| **Qwen LC recommended** | `rabit_kv2` | LC base only (**T1 off**) | Recommended for everyday use. T1 on Qwen has passed a GPU bitwise check against T1 off in the final LC C64 case; the C16 case was not decided ([results](../results/experiments/qwen_t1_bitwise_2026_12/README.md)). **Not measured in FUV.** Its decode path is the one with a GPU bitwise check on Qwen (D1 / D2 / M1, IEEE prefill dot) |
| BF16 comparison | `bfloat16` | none (every `VLLM_RABIT2_*` unset) | Measured in FUV |

**LC base switches:**

| Switch | Value |
|---|---|
| `VLLM_RABIT2_EXCLUDE_OPEN_K_PADDING` | `1` |
| `VLLM_RABIT2_KMIN_BF16` | `1` |
| `VLLM_RABIT2_PREFILL_IMPL` | `batched_v2` |
| `VLLM_RABIT2_BP2_DOT` | `bf16x3` |
| `VLLM_RABIT2_BP2_CFG` | `64,32,8,3` |
| `VLLM_RABIT2_DECODE_D1`, `VLLM_RABIT2_DECODE_D2`, `VLLM_RABIT2_PREFILL_M1` | `1` each |

## Code changes (all opt-in)

The 12 engine files equal, byte for byte after LF normalisation, the tree served in FUV
([hashes](../results/experiments/fuv_2026_12/served-tree-sha256.json)). The base is the engine tree already on main (equal
to commit `9d4e3be`).

| File | Change | Switch |
|---|---|---|
| `vllm/v1/attention/ops/rabit_kv2.py` | Range of an unfinished key group from real tokens only | `VLLM_RABIT2_EXCLUDE_OPEN_K_PADDING=1` |
| `vllm/v1/kv_cache_interface.py`, `ops/kvquant_k3.py` | Key-group minima stored as BF16 (page 24,832 → 25,792 bytes at 32 tokens × 8 KV heads × 128; capacity −3.72 %) | `VLLM_RABIT2_KMIN_BF16=1` |
| `ops/rabit_kv2_batched_prefill.py`, `ops/rabit_kv2_batched_prefill_bp2.py` (new) | Batched prefill of later chunks | `VLLM_RABIT2_PREFILL_IMPL=batched_v2`, `VLLM_RABIT2_BP2_DOT`, `VLLM_RABIT2_BP2_CFG` |
| `ops/rabit_kv2_decode_opt.py` (new) | D1 shared closed-page decode, D2 fast append for any KV-head count, M1 prefill state compaction | `VLLM_RABIT2_DECODE_D1`, `_D2`, `VLLM_RABIT2_PREFILL_M1` |
| `ops/rabit_kv2_t1.py` (new) | T1: all decode requests of a step in one set of launches per layer | `VLLM_RABIT2_DECODE_T1=1` |
| `backends/triton_attn.py` | Dispatch hooks for the above; the reference path stays the default | — |
| `ops/rabit_kv2_stage3c_tile32.py`, `ops/rabit_kv2_stage3c_shared_decode.py` | Explicit error if the K-min layout meets these older opt-in paths | — |

## Reproduction

**Environment:**
* This repository's `vllm-kvquant` (custom vLLM `0.10.0+kvquant`);
* Python 3.11, PyTorch 2.11.0+cu130, Triton 3.6.0;
* one H100 80GB HBM3.

Install the engine as for the matched serving results ([reproducibility](REPRODUCIBILITY.md#recorded-environment-and-matched-controls)).

**Models:**
* Qwen/Qwen2.5-7B-Instruct, revision `16c174980d8a1492910551634b4969e69cdc2444`.
* Llama-3.1-8B-Instruct, revision `359efdbb8af05b788a4ad4185215c6b8caa9052c`. FUV recorded it under the mirror id
  `LLM-Research/Meta-Llama-3.1-8B-Instruct`.

**1. Check the engine files** (offline, from the repository root):

```bash
python - <<'EOF'
import hashlib, json, pathlib
m = json.load(open('results/experiments/fuv_2026_12/served-tree-sha256.json'))['served_sha256_lf']
bad = [p for p, h in m.items()
       if hashlib.sha256(pathlib.Path('vllm-kvquant', p).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != h]
print('engine files match the validated tree' if not bad else bad)
EOF
```

**2. Set the switches.** Set them in the shell before Python starts. The modules read them at import, in every engine
process.

```bash
# LC base (all LC configurations)
export VLLM_RABIT2_EXCLUDE_OPEN_K_PADDING=1 VLLM_RABIT2_KMIN_BF16=1 \
       VLLM_RABIT2_PREFILL_IMPL=batched_v2 VLLM_RABIT2_BP2_DOT=bf16x3 VLLM_RABIT2_BP2_CFG=64,32,8,3 \
       VLLM_RABIT2_DECODE_D1=1 VLLM_RABIT2_DECODE_D2=1 VLLM_RABIT2_PREFILL_M1=1
# Llama LC, and Qwen LC as measured in FUV:
export VLLM_RABIT2_DECODE_T1=1
# Qwen LC recommended: do NOT set VLLM_RABIT2_DECODE_T1 (unset it if it is set)

# BF16 comparison arm: no RABIT switch at all
#   for v in $(env | grep -o '^VLLM_RABIT2_[A-Z0-9_]*'); do unset "$v"; done
```

**3. Start the engine with the FUV engine settings.**

```python
from vllm import LLM, SamplingParams
llm = LLM(model=MODEL, tokenizer=MODEL, kv_cache_dtype="rabit_kv2",   # BF16 arm: "bfloat16"
          dtype="bfloat16", block_size=32, max_model_len=32768, max_num_batched_tokens=16384,
          enable_chunked_prefill=True, enable_prefix_caching=False, gpu_memory_utilization=0.82,
          max_num_seqs=C, enforce_eager=True, attention_config={"backend": "TRITON_ATTN"},
          compilation_config={"mode": 0, "cudagraph_mode": "NONE"}, seed=0, trust_remote_code=True,
          max_logprobs=20, disable_log_stats=False)
```

These settings were checked against the FUV records:

| Setting | FUV record | Role |
|---|---|---|
| `max_logprobs=20` | set in both arms | An engine limit. The performance requests asked for no log-probs; kept for identity |
| `disable_log_stats=False` | set in both arms (vLLM's `LLM` default is `True`) | **Required for the measurements.** Per-request TTFT / TPOT come from the engine statistics; FUV failed closed without them |
| `VLLM_ALLOW_INSECURE_SERIALIZATION=1` | set in both arms | Measurement only: let FUV read the torch peak memory through an engine RPC. Not needed to run LC; the measurement script below does not set it |
| `VLLM_RABIT2_BP_STATS_FILE`, `VLLM_RABIT2_DECODE_OPT_STATS_FILE` | set in the LC arm only | Measurement only: path-proof logs (one line per batched-prefill call; decode counters at counts 1, 2, 4, …). The measurement script sets them for LC arms, as FUV did |
| `TRITON_CACHE_DIR` | one cache per (model, arm), shared by its three points | Measurement only (JIT accounting) |
| BF16 arm switches | every `VLLM_RABIT2_*` unset; the worker asserted all RABIT flags off | The same in the script, which refuses to start if any is set |

### Minimal measurement script

[`benchmarks/public/lc_measure.py`](../benchmarks/public/lc_measure.py) repeats one FUV point on a local GPU:
* shadow, warm-up and measured passes;
* a second measured pass if the first compiled kernels;
* single requests at C64.

**What it uses:**
* the published Exp6 prompt generator, with its file hash and every prompt-set hash checked against the FUV pins;
* the engine settings above;
* the CPU-clock and NVML samplers.

It prints a plan unless `--execute` is given. It refuses an output directory that exists or lies inside the repository.
With `--execute` it first checks the 12 engine files of the vllm package it would load against
`served-tree-sha256.json` and stops on any mismatch. The check covers only those 12 files.

**What counts as a reading:**
* A measured pass needs all N requests back, with prompts equal to the inputs (duplicates counted) and 32 tokens each.
  A single request needs exactly one output with 128 tokens. Otherwise the diagnostics are kept and no reading is given.
* Path evidence is read separately for each phase, so the pass that is read never uses lines from warm-up, another pass
  or the single requests. For single requests it is taken after every request, and a cell is judged only on the requests
  its TTFT / TPOT medians use. A BP2 fallback or wrong BP2 setting gives no reading.
* The T1 switch and T1 evidence are reported separately. The decode counters are logged only at counts 1, 2, 4, 8, …, so
  a phase without a T1 line is "unverified", not "T1 did not run". A reading counts as matching the FUV threshold only if
  its own phase holds every piece of evidence FUV required; otherwise it is labelled unverified.
* NVML memory is read only from the GPU the engine is confirmed to run on (its processes on an NVML device, a GPU UUID,
  or a single-GPU machine). A numeric CUDA index on a multi-GPU machine is not mapped to NVML, even with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Otherwise the memory fields are null with the reason.

```bash
python -B benchmarks/public/lc_measure.py --model /models/qwen2.5-7b-instruct --arm lc --concurrency 64 --output-dir /abs/new/dir
#   --arm bf16 | lc | lc-no-t1   (lc-no-t1 = Qwen LC recommended; not measured in FUV)
#   add --execute to run
python -B benchmarks/public/test_lc_measure.py   # offline tests, no GPU and no vLLM needed
```

**What the script is not:**
* It is not the registered FUV harness. That harness, its cloud launcher and the raw per-request logs are not published.
* It reproduces the FUV performance measurement procedure only. Memory comes from NVML alone; it does not read the torch
  peak memory.
* `lc-no-t1` is a separate configuration. FUV did not measure it, and no FUV Qwen number applies to its readings.
* Its tests are offline checks. Earlier review rounds had 29 checks (Windows 29 pass; Linux 28 pass, 1 skipped) and then
  50 (Windows 50; Linux 49 pass, 1 skipped). The file now holds 56: all 56 pass on Windows; on Linux 55 pass and 1 is
  skipped because the image already has vLLM installed. The public script has not yet been run on a GPU.
* Its readings are new, unreviewed reproductions. They do not update any published record.

The full rules for this route are in [benchmarks/README.md](../benchmarks/README.md#lc-reproduction-v020).

## Release configuration against the validated configuration

| Item | FUV | v0.2.0 | Same? |
|---|---|---|---|
| Engine source (12 files) | `served-tree-sha256.json` | identical hashes | yes (step 1) |
| Rest of the engine tree | `9d4e3be` base | main's `vllm-kvquant` = `9d4e3be` | yes |
| Llama switches | LC + T1 | LC + T1 | yes |
| Qwen switches, as measured | LC + T1 | documented as "Qwen LC as measured" | yes |
| Qwen switches, recommended | — | LC without T1 | **not measured in FUV** |
| Engine settings | as step 3 | as step 3 | yes |
| Measurement-only variables | see table above | not part of LC; the script sets the path-proof files only | the torch-peak RPC switch is not reproduced |
| Defaults with no switch | not measured in FUV | original compute path and default page layout; one extra small BF16 scratch buffer in the decode workspace | by code review, an offline layout and import check, and earlier off-path bitwise checks |

## Quality scope

**Perplexity against BF16 KV, only where it was measured** (prompt perplexity, WikiText-2):

| Configuration | Model | Data | Result vs BF16 |
|---|---|---|---|
| Final LC (Qwen `lc-no-t1`, Llama `lc`) | Qwen | 52 × 17,408 and 36 × 32,608 train-split windows; all / chunk-2 positions | +0.10 % / +1.05 % (all); +1.69 % / +2.12 % (chunk 2); 95 % paired CI, no margin ([results](../results/experiments/lc_bf16_ppl_2026_12/README.md)) |
| Final LC | Llama | the same windows design, Llama's own windows | +0.12 % / +1.15 % (all); +1.98 % / +2.31 % (chunk 2) |
| Padding fix + K-min + batched prefill, IEEE dot | Qwen | 128 train-split windows of 17,408 tokens, two-chunk, second-chunk perplexity | +1.98 % (90 % CI +1.72 to +2.25) |
| Padding fix + K-min, original per-request prefill | Qwen | 32 validation-split windows of 1,152 tokens, one- / two-chunk | +1.87 % / +2.23 % |
| Padding fix + K-min, original per-request prefill | Llama | the same design, Llama's own windows | +1.79 % / +1.97 % |

**Not measured against BF16:** Llama with batched prefill and the IEEE dot; contexts above 32,608 tokens; other data.
The candidate's notes record that the final LC had not been measured against BF16 at the time of the candidate.

**Equivalence results (each against its own baseline, not against BF16):**
1. **bf16x3 against the IEEE dot.** Prefill perplexity equivalent within **±0.2 %** (90 % CI, two one-sided tests) for both
   models at 17,408 and 32,608 tokens, two-chunk.
2. **Batched prefill (IEEE) against the original per-request prefill.** Equivalent within ±0.2 % for Qwen at 17,408 tokens.

**Bitwise checks on the H100:**
* D1 / D2 / M1 against the base decode path for Qwen (IEEE prefill dot; 17,408 and 32,608 tokens);
* T1 against the per-request path for Llama (IEEE prefill dot; a 16-request workload);
* T1 against T1 off for Qwen on the final LC (BP2 bf16x3), C64 case: 16 of 16 same-schedule pairs equal, up to 61 rows
  decoded through T1 in one step. The C16 case was not decided. This check ran in December 2026, after the release candidate
  ([results](../results/experiments/qwen_t1_bitwise_2026_12/README.md));
* FUV reproduced the 8 anchor log-prob sets of result 1 bitwise. This is a reproduction check.

**Not established:**
* K-min on Llama: no benefit was shown, and a two-chunk increase above 0.5 % was not excluded (+0.40 %, upper bound
  +0.86 %);
* T1 numerics on GPU for Qwen outside the final LC C64 case (the C16 case was not decided);
* generated-text or downstream-task quality in FUV. A separate Qwen HotpotQA re-test of the recommended LC (T1 off) on the
  same 100 questions as HO1 met a −3 F1 non-inferiority margin (+0.29 F1, 95% CI −2.45 to +3.39). On the 39 two-chunk
  questions the result was not determined (+1.76, 95% CI −4.96 to +9.52). It is not an equivalence result and not a new
  held-out result, and it did not use `lc_measure.py`
  ([results](../results/experiments/qwen_hotpotqa_lc1_2026_12/README.md));
* batch-dependent prefill split points under concurrent load;
* context above 32,608 tokens;
* other models, GPUs, CUDA graphs / torch.compile, multi-GPU.

**Erratum.** The scope text inside the FUV analysis output wrongly stated a ±0.5 % margin, called the +1.98 % "equivalent",
and swapped the models of the decode checks. See [ERRATUM.md](../results/experiments/fuv_2026_12/ERRATUM.md). The decision
and every measurement are unaffected.

## Known limitations

* **One run** per throughput point, on one GPU type, in eager mode.
* **Host clock.** The host ran mostly at 2.1 GHz, and decode time depends on the host clock.
* **Qwen single requests at 8,192 / 17,408 tokens** are not compared: the two arms ran at different CPU clocks.
* **Qwen LC recommended** (T1 off) has no FUV performance figures. A separate C64 run measured 86.7 % of BF16 output
  throughput ([results](../results/experiments/qwen_t1_perf_2026_12/README.md)).
* **Llama K-min** costs 3.72 % of capacity relative to the padding fix alone, without a demonstrated quality benefit on
  Llama.
