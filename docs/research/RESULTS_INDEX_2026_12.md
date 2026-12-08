# Results index, December 2026: Llama prefill timing and a Qwen holdout

This index lists four experiments run in December 2026. It also records one more run that was **not valid**. For every
claim it gives three things:

- the configuration that was run;
- the files the numbers come from;
- how to recompute them.

The evidence is in [`results/experiments/prefill_and_holdout_2026_12/`](../../results/experiments/prefill_and_holdout_2026_12/).
Every number below is reproduced from the published tables by one script:

```
cd results/experiments/prefill_and_holdout_2026_12
python scripts/recompute.py --out recomputed.json
```

The script uses only the Python standard library. It runs 95 checks against the analysis outputs frozen at run time, and
its exit status is 0 only if all of them pass.

| # | Experiment | Model | Status | Run (RunPod Pod) | Cost bound |
|---|---|---|---|---|---|
| 1 | Formal prefill A/B: one chunk vs two chunks | Llama-3.1-8B | **valid**, complete | `u7q6x12x4gzry3`, 2026-12-07 | $1.44 |
| 2 | a3: low-overhead timing of the two-chunk RABIT-KV cell | Llama-3.1-8B | **valid** | `m5eguqva0ytb5k`, 2026-12-07 | $0.92 |
| — | a4: G2 timing, first attempt | Llama-3.1-8B | **NOT_VALID**, not used | `ycemhi5ipzg5jx`, 2026-12-07 | $1.57 |
| 3 | a5: G2 timing, ABBA order | Llama-3.1-8B | **valid**, complete | `pfvej4t1q5ecf1`, 2026-12-07 | $1.32 |
| 4 | Qwen HotpotQA holdout (HO1): padding fix vs BF16 | Qwen2.5-7B | **complete**; registered margin verdict **inconclusive** | `zvjghrthf9aydd`, 2026-12-03 | $1.60 |

"Cost bound" is the upper bound on GPU spend from each run's ledger: wall time × $4.39/h.

**Common setup.** Each run used one NVIDIA H100 80GB HBM3, on demand on RunPod. All runs used the same serving image,
pinned by digest (`3aa9a973…`).
- The Llama runs (1–3 and a4) used the vLLM tree shipped in that image, which is this repository's tree at commit 9d4e3be.
  All 325 source files were hash-checked in the Pod before any timing.
- HO1 ran the C4 research tree, which includes the unreleased padding-fix patch (Section 4).

The engine ran with eager execution, 32-token blocks, prefix caching off and one request at a time. Each run checked its environment in the Pod and again locally. The local re-check decides validity, and it agreed
with the Pod in every run listed.

**Not published.** Pod archives, logs, spend ledgers and run kits are not published. Their SHA-256 values are in
`provenance.json`, so the statistics can be re-derived here but the GPU runs cannot be repeated from this repository alone.

---

## 1. Formal prefill A/B (Llama-3.1-8B): the two-chunk RABIT-KV prompt is about 21.5 s slower

**Claim.** Splitting the same 8,192-token prompt into two prefill chunks barely changes time to first token (TTFT) with a
BF16 cache. With RABIT-KV it adds about 21.5 s.

| Cell | KV cache | Batch-token budget | Prompt chunks | TTFT (ms) | TPOT (ms) |
|---|---|---|---|---:|---:|
| A | BF16 | 8,192 | 1 | 419.26 | 15.43 |
| B | BF16 | 4,096 | 2 | 417.20 | 17.04 |
| C | RABIT-KV | 8,192 | 1 | 314.48 | 21.77 |
| D | RABIT-KV | 4,096 | 2 | 21,805.44 | 21.13 |

- **Two chunks with BF16** (B − A): −2.06 ms TTFT.
- **Two chunks with RABIT-KV** (D − C): **+21,490.96 ms**.
- **Interaction** (D − C) − (B − A): **+21,493.01 ms**. Taking one leg per cell in each of the 16 possible ways gives an
  interaction between 21,105 and 21,881 ms.

**Configuration.**
- Model: Llama-3.1-8B-Instruct, snapshot `359efdbb…`.
- Prompt: one synthetic 8,192-token prompt (token hash `dd6ce033…`); 32 greedy output tokens with `ignore_eos`.
- Engine: `max_num_seqs` 1, chunked prefill on. RABIT-KV runs the released operating point with `shared_decode` and query
  block 32.
- Legs, in mirrored order: A1 D2 B3 C4 C5 B6 D7 A8. Each leg is a fresh engine process with 5 warm-up requests and 10
  measured requests.
- Leg value = median of the 10 measured requests. Cell value = mean of the cell's two leg values.
- No profiler and no timing hook ran in these processes.
- A JIT-cache snapshot taken at the end of warm-up and at the end of measurement had to be unchanged.

**Data.**
- `tables/timed-ab-samples.csv`: every request, including the warm-ups.
- `frozen/timed-ab-local-analysis.json`: the registered analysis.
- `frozen/timed-ab-local-verdict.json`: the validity checks.

**Recompute.** Checks `timed.*`.

**Scope.**
- These are descriptive medians: one request at a time, one synthetic prompt.
- The plan defined no significance test and no threshold.
- TTFT is measured end to end; it is not a kernel timer.
- TPOT is a secondary measure.

## 2. a3: in the two-chunk cell, the second chunk takes nearly all of TTFT

**Claim.** In cell D (RABIT-KV, two chunks), the second prefill chunk takes 21.24 s (host time) of a 21.41 s TTFT. The two
CUDA-event stream spans of the chunks together cover 99.86 % of TTFT. This is a share of TTFT, not of GPU busy time. The
instrumented process's median TTFT was 43 ms (+0.2 %) higher than the uninstrumented control's. The two processes ran in a
fixed order (control, then instrumented), so the difference cannot be attributed to the hook alone.

| Median of 10 measured requests | ms |
|---|---:|
| TTFT, uninstrumented control process | 21,369.55 |
| TTFT, instrumented process | 21,412.60 (+43.05 vs control; ratio 1.002) |
| Chunk 1: host time / CUDA-event span | 142.30 / 144.64 |
| Chunk 2: host time / CUDA-event span | 21,238.77 / 21,238.69 |
| (Chunk 1 + chunk 2 CUDA-event stream spans) / TTFT of the instrumented process | 0.9986 (99.86 %) |

**Configuration.**
- Cell D of experiment 1: RABIT-KV, budget 4,096, same prompt, model and image.
- One control process without a hook, then one instrumented process, always in this order; each ran 1 warm-up and 10
  measured requests.
- Host time is measured with `perf_counter` around each chunk step (`Worker.execute_model`).
- The CUDA-event span is taken between two events on the main stream, read later without a synchronization.
- The process that executed the chunks wrote its own environment record, confirming that no profiler was active in that
  process.

**Data.**
- `tables/a3-requests.csv`
- `frozen/a3-local-report.json`
- `frozen/a3-local-verdict.json`

**Recompute.** Checks `a3.*`.

**Scope.**
- The stream span includes time the stream was idle while the host was launching work. It is not GPU busy time, and the
  99.86 % is not a GPU utilization figure.
- The equality of host time and span fits a host-bound second chunk but does not prove it.
- The +43 ms is a difference between two medians: instrumented minus control. It combines any hook overhead with
  process-to-process and order effects. With one process of each kind in a fixed order, these cannot be separated.

## a4: NOT_VALID, recorded only

- **What failed:** the first G2 attempt is **not valid**. Its control leg DCTLA hit its 450 s timeout after 8 of 10
  measured requests, and legs DG2B and DCTLB did not run for lack of time. The failed checks are `DCTLA:no_timed_jit`,
  `DCTLA:outputs`, `DCTLA:process`, `DCTLA:requests`, `DG2B:not_run` and `DCTLB:not_run`.
- **`no_timed_jit`:** this failure reflects missing evidence, not a detected compilation. The end-of-measurement snapshot
  was never taken, because the worker was killed before measurement ended.
- **Why time ran out:** the Pod reported RUNNING after 2 s, but the in-Pod runner started 404 s after the create request.
  The time limit is counted from the create request, so that left 1,246 s of the planned 1,650 s.
- **How it is used here:** a4 is **not used as a control and not used for any number in this index**. Only its verdict
  is published: `frozen/a4-local-verdict-NOT_VALID.json`, checks `a4.*`. a5 repeats the design with a time plan sized
  from these measurements.

## 3. a5: G2 ranges account for 93.9 % of the second chunk's host time window

**Claim.** In each instrumented leg of cell D, the four G2 code ranges take 93.9 % (median per request) of the second
chunk's host time window. The denominator is the host time around the second chunk step (`Worker.execute_model`) in the
same instrumented process. The ranges are:

- the per-token cache update;
- the chunk write;
- tail attention;
- tail preparation.

Tail preparation alone is about half. In the two run orders, the instrumented leg's median TTFT was 477 ms and 762 ms
higher than the control leg's.

| Median of 10 measured requests (ms) | DG2A (control first) | DG2B (G2 first) |
|---|---:|---:|
| Second-chunk host time window (denominator) | 16,914.46 | 16,947.97 |
| **G2 total, each nested range counted once** (share of the window) | **15,876.20 (0.939)** | **15,911.26 (0.939)** |
| Tail preparation (`tail_prep`) | 8,165.75 | 8,235.07 |
| Tail attention (`emit_tail` without `tail_prep`) | 3,995.78 | 4,010.47 |
| Chunk write (`Rabit2CausalChunkPlan.__init__`) | 2,896.29 | 2,845.02 |
| Per-token cache update (`apply_step`) | 816.94 | 810.79 |
| Naive inclusive sum (would count `tail_prep` twice) | 24,041.95 | 24,146.33 |

| TTFT by order (median, ms) | Control leg | Instrumented leg | Instrumented − control |
|---|---:|---:|---:|
| Control first (DCTLA, DG2A) | 16,592.88 | 17,069.58 | +476.70 |
| G2 first (DG2B, DCTLB) | 16,341.69 | 17,103.61 | +761.93 |
| Mean of both orders | | | **+619.31** |

**Configuration.**
- Cell D as in experiment 2, run as four processes in the order DCTLA, DG2A, DG2B, DCTLB. Each ran 1 warm-up and 10
  measured requests.
- The control legs ran with no hook.
- The G2 legs time six functions with `perf_counter` on the host. Timing covers the second chunk only and uses no GPU
  synchronization. A frame stack attributes each nested call's time once.
- For every request, the per-range times must add up to the time of the outermost calls, exactly as the checks require.
- The in-Pod runner first checked that the whole ABBA plan and the result transfer fit its time limit: 2,626 s available,
  2,130 s required. It used 971 s.

**Data.**
- `tables/a5-g2-requests.csv`: G2 per request.
- `tables/a5-ttft-requests.csv`: TTFT per request, exported from the report's `ttft_requests`.
- `frozen/a5-local-report.json`
- `frozen/a5-local-verdict.json`

**Recompute.** Checks `a5.*`.

**Scope.**
- Host time only: GPU work counts only where the host waited for it inside a range.
- The TTFT differences by order are differences between medians of separate processes. They include the wrappers'
  estimated cost and any process-to-process variation. Their mean over the two orders (+619 ms, as in the frozen report)
  balances the run order but is still not a measured hook overhead.
- The estimated wrapper cost is 207 ms (DG2A) and 405 ms (DG2B) per request. It is included in the G2 numbers and is
  part of the TTFT difference.
- Absolute TTFT differs between Pods: cell D was about 21.4–21.8 s in experiments 1 and 2 and about 16.3–17.1 s here.
  Compare times only within one run.

## 4. Qwen HotpotQA holdout (HO1): the padding fix vs BF16 on 100 new questions

**Claim.** On 100 HotpotQA questions not used before, configuration B scored −3.79 F1 points against BF16, with a 95 %
interval of [−7.80, −0.24]. Configuration B is the research patch that computes the range of the unfinished key group from
real tokens only. Because the interval spans −3.0, the registered non-inferiority verdict against the −3.0-point margin is
**inconclusive**.

| Official F1 (primary) | B: padding fix | BF16 | B − BF16 [95 % paired bootstrap] | Improved / tied / worse |
|---|---:|---:|---|---|
| All 100 items | 42.57 | 46.36 | **−3.79 [−7.80, −0.24]** | 14 / 69 / 17 |

**Secondary measures** (no margin applies):
- legacy F1: −3.92 [−8.06, −0.26];
- exact match: −4.00 [−8.00, −1.00].

**Descriptive breakdown** (official F1, not a replacement for the primary comparison):
- 61 items that fit in one prefill chunk: −0.77;
- 39 two-chunk items: −8.53.

**Configuration.**
- Model: Qwen2.5-7B-Instruct, `16c17498…`.
- Arm B: `VLLM_RABIT2_EXCLUDE_OPEN_K_PADDING=1`, the research serving patch "B" of the
  [November report](KV_CACHE_UPDATE_QWEN_LLAMA.md). It is not the released configuration and not in this repository.
- Arm BF16: the BF16 KV cache. Both arms used the same token IDs, checked three times per item.
- Engine: chunked prefill with a 16,384-token budget, greedy decoding, at most 32 new tokens.
- Items: 100 from LongBench HotpotQA (`test`, revision `92b6c5fb…`), chosen by a fixed hash rule from rows not used
  earlier, after a duplicate audit. 61 fit in one chunk and 39 need two; lengths are 12,010–17,396 tokens.
- Scoring: LongBench `qa_f1_score`.
- Statistics: 20,000 paired bootstrap resamples with seed 20261130.
- The −3.0-point margin was registered on 2026-12-03, before launch. All 200 item-arm pairs were valid.

**Data.**
- `tables/ho1-per-item.csv`: per item and arm, the answer text, references and scores.
- `frozen/ho1-analysis.json`

**Recompute.** Checks `ho1.*`; the bootstrap interval is reproduced exactly.

**Scope.**
- One model, one task, 100 questions; descriptive, not confirmatory.
- The interval lies below zero, but the registered question was the −3.0 margin, and that verdict is inconclusive.
- The two-chunk gap is a post-hoc observation within the strata, not a tested result.
