# Scientific source navigation

## Choose a reproduction route

| Goal | Starting point |
|---|---|
| Plan or reproduce an earlier registered experiment | [Public adapter](public/reproduce.py) and [pinned-source instructions](../docs/REPRODUCIBILITY.md#runnable-public-reproduction). |
| Measure one performance point using the optional LC configuration | [LC performance helper](#lc-reproduction-v020). |
| Recalculate the Qwen HotpotQA LC1 scores from published per-item data | [LC1 offline recomputation](../results/experiments/qwen_hotpotqa_lc1_2026_12/README.md#files). No GPU required. |

## Frozen scientific sources

Frozen worker/protocol files retain their bytes and original path assumptions. The [reproduction guide](../docs/REPRODUCIBILITY.md) describes prerequisites and external offline fixtures. For earlier GPU experiments, use the public adapter with a separate pinned source checkout.

- [Canonical logical evaluator](experiments/canonical_rabit_quality.py)
- [Canonical PPL runner](experiments/run_canonical_ppl.py)
- [Canonical long-context runner](experiments/run_canonical_longctx.py)
- [Matched serving runner](experiments/run_experiment13_external_baseline.py)
- [Legacy quality workers](legacy/quality/)
- [Legacy performance workers](legacy/performance/)
- [Complete old/current path manifest](../docs/PATH_MIGRATION.json)

<a id="lc-reproduction-v020-rc1"></a>

## LC reproduction (v0.2.0)

This route applies only to the optional long-context configuration (LC) of v0.2.0. The public adapter, its source pin
(preserved commit `45fd03d8`) and the frozen files are unchanged and remain the only route for every earlier result. The
pinned commit does not contain the LC code, so LC has its own script: [`lc_measure.py`](public/lc_measure.py).

- **What it reproduces:** the FUV performance measurement procedure for one point (one model, one arm, one concurrency):
  shadow, warm-up and measured passes, a second measured pass if the first compiled kernels, and single requests at C64.
  It uses the FUV prompts, engine settings and switches ([release notes](../docs/RELEASE_NOTES_v0.2.0.md#reproduction)).
- **Frozen file:** it reuses [`exp6_workload.py`](experiments/exp6_workload.py) read-only, and only after its file hash and every
  prompt-set hash match the FUV pins. It launches no frozen worker and changes no frozen file.
- **Engine check:** with `--execute`, before it creates anything or imports vLLM, it hashes the 12 engine files of the
  vllm package that the interpreter would load and requires them to match the published FUV manifest
  ([`served-tree-sha256.json`](../results/experiments/fuv_2026_12/served-tree-sha256.json); the script pins the manifest's own hash). After the import,
  the loaded package must be the one that was checked. Any mismatch stops the run. The check covers only the 12 files
  listed in the FUV manifest; it does not hash the rest of the vllm package or its dependencies.
- **What counts as a reading:** a measured pass needs all N requests back, with prompts equal to the inputs (duplicates
  counted) and 32 tokens each; a single request needs exactly one output with 128 tokens. Otherwise the diagnostics are
  kept and no reading is given.
- **Path evidence, per phase:** the BP2 and decode stats lines are split at every phase boundary, so the pass that is read
  never uses lines from warm-up, another pass or the single requests. For single requests the evidence is taken after
  every request, and a cell is judged only on the requests its TTFT / TPOT medians use (timed, complete, JIT-free). BP2
  follows the FUV rule (every line active;
  batched_v2, bf16x3, 64,32,8,3, pad + K-min). No line is a normal non-trigger where a later prefill chunk is not certain;
  a fallback or a wrong setting gives no reading. The T1 switch and T1 evidence are reported separately: decode counters
  are logged only at counts 1, 2, 4, 8, …, so a phase without a T1 line is unverified, not proof that T1 did not run. A
  reading matches the FUV threshold only if its own phase holds every piece of evidence FUV required; otherwise it is
  labelled unverified.
- **Memory:** NVML `memory.used` only, read from the GPU the engine is confirmed to run on: its processes seen on an NVML
  device, a GPU UUID in `CUDA_VISIBLE_DEVICES`, or a machine with exactly one GPU. On a multi-GPU machine a numeric CUDA
  index is never mapped to an NVML index, even with `CUDA_DEVICE_ORDER=PCI_BUS_ID`, because the two enumerations can
  differ. Otherwise the memory fields are null with the reason; physical GPU 0 is never assumed. FUV's torch peak-memory
  reading is not reproduced.
- **Arms:** `bf16`, `lc` (LC with T1, the configuration FUV measured for both models) and `lc-no-t1`. `lc-no-t1` is a
  separate configuration, recommended for Qwen, that FUV did not measure: no FUV Qwen number may be cited for it.
  The Qwen FUV numbers apply only to the configuration with T1 on.
- **Quality:** the script measures no quality. Stage B's ±0.2 % compares only the bf16x3 dot against the IEEE dot
  (prefill perplexity).
- **Validation status:** [`test_lc_measure.py`](public/test_lc_measure.py) holds offline checks, run without a GPU and with a
  stand-in for vLLM. Earlier review rounds had 29 (Windows 29 pass; Linux 28 pass, 1 skipped) and then 50 (Windows 50;
  Linux 49 pass, 1 skipped). The file now holds 56: on Windows all 56 pass; on Linux 55 pass and 1 is skipped, because
  the image already has vLLM installed (the skipped check covers `--execute` without vLLM). The public script itself has
  not yet been run on a GPU. Its readings are new, unreviewed
  reproductions and update no published record.
- **Guards:** without `--execute` it prints the plan and does nothing else. It refuses a preset `VLLM_RABIT2_*` switch and
  an output directory that is relative, already exists or lies inside the repository. It performs no Git operation.
