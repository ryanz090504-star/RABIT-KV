# Evidence: Llama prefill timing and the Qwen HotpotQA holdout (December 2026)

This folder holds the evidence for the [December 2026 results index](../../../docs/research/RESULTS_INDEX_2026_12.md).

| Study | Run | Status |
|---|---|---|
| `timed-ab`: formal prefill A/B, cells A–D (Llama-3.1-8B) | `u7q6x12x4gzry3` | valid |
| `a3`: low-overhead timing of cell D | `m5eguqva0ytb5k` | valid |
| `a4`: G2 timing, first attempt | `ycemhi5ipzg5jx` | **NOT_VALID**: only the verdict is published, and no number is used |
| `a5`: G2 timing, ABBA order | `pfvej4t1q5ecf1` | valid |
| `ho1`: Qwen2.5-7B HotpotQA holdout, padding fix (B) vs BF16 | `zvjghrthf9aydd` | complete; margin verdict inconclusive |

## Contents

| Path | What it is |
|---|---|
| `tables/timed-ab-samples.csv` | Every request of the eight A/B legs: warm-ups and measured, with TTFT, TPOT, wall time and prompt and output token hashes |
| `tables/a3-requests.csv` | a3: per request, TTFT of the control and the instrumented process, and per-chunk host time and CUDA-event span |
| `tables/a5-g2-requests.csv` | a5: per request of the two G2 legs, the G2 ranges (exclusive), the naive inclusive sum, the second-chunk window and the wrapper estimate |
| `tables/a5-ttft-requests.csv` | a5: TTFT of every request of all four legs (`worker_index` 0 = warm-up). Exported unchanged from `ttft_requests` in `frozen/a5-local-report.json` |
| `tables/ho1-per-item.csv` | HO1: per item and arm, the validity class, token counts, finish reason, answer text, references and the three scores |
| `frozen/` | The analysis outputs and local verdicts as produced at run time, byte for byte except line endings. All files in `frozen/` and `tables/` are published with LF line endings: files that were written with CRLF on Windows were converted, and nothing else was changed. The SHA-256 of each file as produced is in `provenance.json` (`published_files_source`), as is the SHA-256 of each original run archive (`runs.*.archive`) |
| `scripts/recompute.py` | Recomputes every number of the index from `tables/` and compares it with `frozen/` (95 checks; exit status 0 = all pass). Standard library only |
| `provenance.json` | Per run: Pod ID, job, SHA-256 of the transferred result archive, SHA-256 of the run bundle, and the final spend-ledger entry (wall time, cost bound). Also the SHA-256 of every published file as produced |
| `MANIFEST.sha256` | SHA-256 of every file in this folder, over the repository's LF bytes. A Windows checkout with `core.autocrlf` shows CRLF and different hashes |

## Reproduce

```
cd results/experiments/prefill_and_holdout_2026_12
python scripts/recompute.py --out recomputed.json
```

## Not included

The following are not published:
- the Pod archives and logs, leg logs and engine events;
- spend ledgers and launch state;
- the run kits;
- the padding-fix serving patch used by HO1.

`provenance.json` records their digests. The statistics can be re-derived here, but the GPU runs cannot be repeated from this
repository alone.
