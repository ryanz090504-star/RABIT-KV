# Qwen T1 bitwise check on the final LC (December 2026)

This run compared Qwen2.5-7B-Instruct decode with T1 on and T1 off, on the final LC configuration. Both arms used the
same settings except for T1. The result:

- **C64: `T1_CORRECT`.** At 64 concurrent requests, T1 on and T1 off were bitwise equal.
- **C16: `NOT_DECIDABLE`.** The case with 8 requests per call, with max_num_seqs=16, did not reach a decision under the rules registered before the run (see
  [C16](#c16-not_decidable)).

The recommended Qwen configuration (LC, T1 off) is unchanged. So are all throughput and latency results, including
[FUV](../fuv_2026_12/README.md) and [Qwen C64 performance with T1 on and off](../qwen_t1_perf_2026_12/README.md). This run
measured no performance.

## How it was run

- **Hardware and engine.** One H100 80GB HBM3, in one instance. vLLM 0.10.0 with the RABIT files of the FUV manifest
  (`served-tree-sha256.json`, f28d85e7).
- **Engine settings.** Taken from `benchmarks/public/lc_measure.py` at commit `c9b6260`: eager execution, block size 32,
  a 16,384-token chunked-prefill budget, no prefix caching.
- **Arms.**
  - **OF:** the `lc-no-t1` switches. These are the padding fix, BF16 key minima, BP2 bf16x3 `64,32,8,3`, and D1 / D2 / M1.
  - **T1:** the same switches plus `VLLM_RABIT2_DECODE_T1=1`, as in `lc`. No other setting differed.
- **Prompts and generation.** The prompts are the first 8 (C16) or the first 64 (C64) prompts of the pinned Exp6 measured
  set. Each prompt is 8,192 tokens. Each request generated 32 tokens greedily, with top-20 logprobs.
- **Calls.** All prompts of one call were submitted at once.

| Leg | Arm | `max_num_seqs` | Requests per call | Calls |
|---|---|---:|---:|---:|
| VO16 | OF | 16 | 8 | 3 |
| VT16 | T1 | 16 | 8 | 3 |
| CO64 | OF | 64 | 64 | 4 |
| CT64 | T1 | 64 | 64 | 4 |

Each leg ran in its own engine process. All four legs completed, and none timed out.

## What was compared

For a pair of calls, **equal** means every one of the following matched bitwise:

- **Output tokens.** The 32 output token IDs of every request.
- **Logprobs.** At each of the 32 positions, the top-20 logprobs: token IDs, float bit patterns and ranks.
- **Logical KV state.** For every request and each of the 28 layers, after the append that brings the request to 8,193,
  8,196, 8,208 and 8,223 total tokens:
  - a SHA-256 of the sequence state;
  - one SHA-256 over all closed pages.

Full logits were not available, and neither was a page-by-page comparison: one hash covers all closed pages.

**Same-schedule rule.** Two calls were compared only if they had the same schedule. The schedule signature has three
parts:

- the request groups by scheduled time;
- the request groups by first-token time;
- the sequence of BP2 calls.

An earlier Llama check showed why this rule is needed. Calls on different schedules already differ in prefill logprobs,
before any decode step.

**Path evidence for each call.** The engine's exact decode counters were read before and after each call.

- **OF calls.**
  - D1 and D2 counted 28 × n × 31 decode rows.
  - No T1 counter changed.
- **T1 calls.**
  - The D1 and D2 counters did not change.
  - T1 recorded its plan size (rows decoded in that step) in memory once per engine step.
  - The number of plan steps matched the T1 counter.
  - The rows summed to n × 31.
- **Both arms.**
  - The effective configuration matched the arm.
  - Every BP2 record of the call showed `batched_v2` / `bf16x3` / `64,32,8,3` with the padding fix and K-min.

**Coverage rule for C64.** The T1 call of a deciding pair had to decode at least 48 rows through T1 in a single engine
step. The number of requests in flight did not count. Offline tests covered three counterexamples:

- 48 requests in flight, but no step with 48 decode rows;
- 47 rows at most in any step;
- a call that reached 48 rows but whose schedule matched no OF call.

Each was judged insufficient coverage.

## Which calls count

The decision rules were registered in the checker before the run. They count **every call, including call 0**, in the
comparison. Call 0 had no warm-up role in the registered rules.

An earlier draft of the plan proposed treating call 0 of each leg only as a scheduling warm-up. That exclusion was not
kept in the frozen rules, and the formal result follows the frozen rules.

For transparency, the C64 result without call 0 is also given, as a descriptive figure only:

| C64 | Formal (all calls) | Descriptive (call 0 excluded) |
|---|---:|---:|
| OF × T1 pairs, same schedule and equal | 16 / 16 (4 × 4) | 9 / 9 (3 × 3) |
| OF–OF pairs, same schedule and equal | 6 / 6 | 3 / 3 |
| T1–T1 pairs, same schedule and equal | 6 / 6 | 3 / 3 |
| Verdict | `T1_CORRECT` | `T1_CORRECT` |

C16 is `NOT_DECIDABLE` either way, because VT16 calls 1 and 2 are also invalid.

## C64: `T1_CORRECT`

- **Pairs.** We compared 4 OF calls × 4 T1 calls, giving **16 pairs**.
  - All 16 pairs had the same schedule and were deciding.
  - All 16 were bitwise equal in tokens, logprobs and every digest.
- **Controls.**
  - The OF calls were equal to each other: 6/6 pairs comparable and equal.
  - So were the T1 calls: 6/6.
- **Coverage.** The figures were the same for each of the 4 T1 calls:

| Measure | Value |
|---|---:|
| Most rows decoded through T1 in one engine step | **61** |
| Steps with ≥ 48 rows | 15 |
| T1 plan steps | 63 |
| Rows through T1 (= 64 × 31) | 1,984 |
| D1 / D2 decode-row counters | 0 |
| Requests in flight at most (descriptive only) | 64 |

- **Divergence.** None was observed.
- **Checkpoints.** The four digest positions are state checkpoints.
  - At 8,196, every record of every C64 call had more closed pages than at 8,193. That position is therefore labelled
    "flush observed".
  - 8,193, 8,208 and 8,223 are plain state checkpoints.

## C16: `NOT_DECIDABLE`

**Registered verdict.** Both C16 legs were invalid under one registered path rule: a call must have exactly n × 31 = 248
decode rows.

- **Calls that broke the rule.** These calls had 249 rows:
  - all three VT16 calls (T1 rows);
  - VO16 call 0 (the D1 / D2 counters showed 6,972 = 249 × 28).
- **Calls that followed it.** VO16 calls 1 and 2 had 248 rows and were valid.
- **Effect.** With no valid T1 call, no OF–T1 pair could be compared. The verdict stays `NOT_DECIDABLE`, and C16 was not
  rerun.

**Post-hoc analysis (descriptive; it does not change the verdict).**

- **Extra row.** The extra row is a **1-token prefill tail**, inferred from the schedule and the T1 plan sizes:
  1. In VO16 call 0 and in all VT16 calls, request 0 was scheduled alone, one step before the others.
  2. In the next step, its decode row used one token of the 16,384-token budget. Requests 1 and 2 then took 8,192 and
     8,191 tokens.
  3. Request 2 was left with a single prompt token. That last prefill chunk is a one-token row with context, and the
     decode path handles it as a decode row.
  4. OF and T1 both counted it. The registered rule had not allowed for this row.
- **Other schedule.** VO16 calls 1 and 2 scheduled requests 0 and 1 together, and had no such tail.
- **Same-schedule comparison.** Signatures were computed for every call, ignoring call validity, and compared with the
  registered comparison code.
  - VO16 call 0 has the same schedule as each of the three VT16 calls, and is **bitwise equal** to each of them: tokens,
    logprobs and digests.
  - The VT16 calls are equal to each other, and VO16 calls 1 and 2 are equal to each other.
  - Pairs on different schedules first differ at request 2, output step 0, in the logprobs, which is a prefill position.
- **Reading.** No difference between T1 and the T1-off path was seen at C16. That includes the step in which T1 decoded
  the 1-token prefill tail. This is not a registered pass.

## Limits

- **One run** on one GPU type, in eager mode.
- **Workload.** One fixed prompt set: 8,192-token prompts and 32 greedy output tokens.
- **Comparison depth.** The comparison covers tokens, top-20 logprobs and state and closed-page digests at four positions.
  It does not cover full logits or a page-by-page comparison.
- **Scope.** Other concurrencies, context lengths, sampling settings, models and GPUs were not checked. Neither was C16
  under its registered rules.

## Files

- [`qt1-decision-redacted.json`](qt1-decision-redacted.json): the redacted decision record. It contains:
  - for each call: validity, counter differences, the T1 plan-size histogram, coverage and checkpoint labels;
  - every pair comparison with its first divergence;
  - the case verdicts;
  - a separate `c16_posthoc` section.

  Process IDs, timestamps, paths and instance identifiers are removed, and schedule signatures are given as SHA-256.
- [`MANIFEST.sha256`](MANIFEST.sha256): SHA-256 of the files above.

**Not published.** The raw archive, the engine logs and the digest files are not published. The decision cannot be
re-derived from this folder.
