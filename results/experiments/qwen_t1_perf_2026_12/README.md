# Qwen C64 performance with T1 on and off (December 2026)

This run measured the throughput and latency of Qwen2.5-7B-Instruct at 64 concurrent requests in three arms: BF16 KV, LC
with T1 on, and LC with T1 off. LC with T1 off is the recommended Qwen configuration. This is a separate run from the
[LC validation (FUV)](../fuv_2026_12/README.md); FUV's records and numbers are unchanged.

## How it was run

- **Hardware:** one H100 80GB HBM3. All three arms ran on the same GPU in one instance; the GPU UUID was the same before
  and after every arm.
- **Order and repetition:** each arm ran **once**, in the fixed order **B → T → N**, each in a fresh process.
- **Script:** the public [`benchmarks/public/lc_measure.py`](../../../benchmarks/public/lc_measure.py) at commit `c9b6260`,
  run with `--concurrency 64`. **The script itself was not modified.** The run added an external, observation-only
  `sitecustomize` hook on the Python path (see [path evidence](#validity-rules-and-path-evidence)). The hook recorded the engine's
  effective configuration and decode counters; it changed neither the script nor any engine file. Its workload is fixed by the pinned `exp6_workload.py`: 256 requests with
  8,192 prompt tokens and 32 output tokens each, up to 64 in flight.
- **Engine:** vLLM 0.10.0 with the RABIT files of the FUV manifest (`served-tree-sha256.json`, f28d85e7). Engine settings:
  eager execution, block size 32, 16,384-token chunked-prefill budget, `gpu_memory_utilization` 0.82, no prefix caching.

| Arm | `--arm` | KV cache | Switches |
|---|---|---|---|
| B | `bf16` | BF16 | none |
| T | `lc` | RABIT LC | padding fix, BF16 key minima, BP2 bf16x3 `64,32,8,3`, D1 / D2 / M1, **T1 on** |
| N | `lc-no-t1` | RABIT LC | the same, **T1 off** (recommended Qwen configuration) |

## C64 results

All three arms are **valid with verified path evidence**. Each arm's reading comes from its first measured pass with no
new kernel compilation (pass M in all three).

| Arm | Output tok/s | Requests/s | Median TTFT | Median TPOT | Requests in flight, middle 80% | KV pool tokens | NVML peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| B: BF16 | 84.56 | 2.64 | 48.43 s | 716.7 ms | 61.0 | 902,720 | 67,746 MiB |
| T: LC, T1 on | 85.30 | 2.67 | 45.46 s | 717.1 ms | 62.0 | 4,587,616 | 68,424 MiB |
| N: LC, T1 off | 73.29 | 2.29 | 51.05 s | 807.8 ms | 62.3 | 4,587,616 | 67,840 MiB |

| Comparison | Output tok/s ratio | TTFT ratio | TPOT ratio |
|---|---:|---:|---:|
| T / B | 1.009 | 0.939 | 1.001 |
| N / B | 0.867 | 1.054 | 1.127 |
| T / N (T1 on vs off) | 1.164 | 0.890 | 0.888 |

- **Capacity:** both LC arms allocated 4,587,616 KV pool tokens against 902,720 for BF16, **5.08×**, at the same
  `gpu_memory_utilization`. This counts paged-pool tokens, not whole-GPU memory.
- **These are descriptive differences.** Each arm ran once in a fixed order, so the run gives no interval and does not
  separate the arms from run-to-run or order effects.
- **Comparability.** A pair was compared only when both arms had verified path evidence, the GPU UUID was the same, and
  the engine-process CPU clock differed by at most 5% (max/min ≤ 1.05). All three pairs met these conditions: the
  clock was 4,000 MHz in every arm.

## Single requests: raw readings only

The script also timed single requests at 8,192, 17,408 and 32,608 prompt tokens, with 1 warm-up and 3 timed repetitions.
The table gives the median of the 3 timed repetitions. **No performance conclusion is drawn from these readings.** In the
LC arms, the decode statistics log a counter line only at counts 1, 2, 4, 8, and so on. Some timed repetitions therefore
have no M1 or T1 line. Those cells are marked unverified, and no pair of cells was compared.

| Arm | Prompt tokens | Median TTFT | Median TPOT | Path evidence |
|---|---:|---:|---:|---|
| B | 8,192 | 375 ms | 10.5 ms | verified |
| B | 17,408 | 1,299 ms | 10.5 ms | verified |
| B | 32,608 | 3,959 ms | 10.5 ms | verified |
| T | 8,192 | 253 ms | 14.5 ms | unverified (M1, T1 lines missing in some repetitions) |
| T | 17,408 | 838 ms | 14.8 ms | unverified (M1, T1 lines missing in some repetitions) |
| T | 32,608 | 4,880 ms | 19.3 ms | unverified (M1, T1 lines missing in some repetitions) |
| N | 8,192 | 258 ms | 16.6 ms | unverified (M1 line missing) |
| N | 17,408 | 844 ms | 16.5 ms | unverified (M1 line missing) |
| N | 32,608 | 4,888 ms | 18.3 ms | unverified (M1 line missing) |

## Validity rules and path evidence

The rules were fixed before the run and applied offline to the verified result archive.

**Validity of a C64 arm:**
- The arm ran to completion.
- The engine files matched the FUV manifest.
- The script's plan matched the arm.
- The engine process's effective configuration matched the arm.
- The script reported a valid reading.

**Path evidence:**
- **Same pass only.** Path evidence had to come from the measured pass itself, not from warm-up or another pass: BP2,
  M1, T1 for the T arm, and the CPU clock.
- **Effective configuration.** An observation-only `sitecustomize` hook recorded the switch values each engine module
  resolved and the engine's own configuration. It changed no engine file.
- **Second source for M1 and T1.** The hook also read the engine's exact decode counters once at the start of each
  measurement phase. It added nothing to the per-token path. The counter difference over the measured pass can confirm
  M1 and T1 when the sampled counter lines are absent. In this run the sampled lines in pass M already did so.

**T1 off in the N arm** was required, not assumed:
- The effective configuration showed T1 off.
- The decode statistics file existed and was readable.
- It held positive M1 evidence.
- No `t1_*` counter appeared anywhere in the run: in the statistics file, in any phase, or in any counter reading.
- A missing log would have made the arm invalid.

**Not published.** The raw archive, hook records and statistics files are not published, so the path evidence cannot be
re-derived from this folder.

## Relation to FUV

FUV measured Qwen at C64 with T1 on and reported LC / BF16 output throughput of 0.93. In this run, the T1-on arm
measured 1.009. The runs differ in instance and in engine-process CPU clock (2,100 MHz in FUV, 4,000 MHz here). This run
does not explain the difference, and neither result replaces the other. FUV did not measure T1 off.

## Files

- [`c64.csv`](c64.csv): the C64 reading of each arm.
- [`single_request_raw.csv`](single_request_raw.csv): single-request medians with their verdicts and unverified evidence.
- [`t1pc-decision-redacted.json`](t1pc-decision-redacted.json): the redacted decision record. It contains per-arm
  verdicts, path evidence, effective configuration and cross-arm decisions. Process IDs, paths, environment values,
  hardware and instance identifiers are removed.
- [`MANIFEST.sha256`](MANIFEST.sha256): SHA-256 of the files above.
