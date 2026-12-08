"""Recompute the headline numbers of docs/research/RESULTS_INDEX_2026_12.md from the published tables and compare them with
the analysis outputs frozen at run time (../frozen/). Standard library only; no GPU, no model, no network.

  timed A/B   tables/timed-ab-samples.csv   -> frozen/timed-ab-local-analysis.json   (leg medians, cell values, deltas)
  a3          tables/a3-requests.csv        -> frozen/a3-local-report.json           (control vs timed TTFT, chunk times)
  a5          tables/a5-ttft-requests.csv   -> frozen/a5-local-report.json           (TTFT by order)
              tables/a5-g2-requests.csv     -> frozen/a5-local-report.json           (G2 medians per G2 leg)
  Qwen HO1    tables/ho1-per-item.csv       -> frozen/ho1-analysis.json              (means, paired bootstrap, margin verdict)
  a4          frozen/a4-local-verdict-NOT_VALID.json: only its verdict is checked (NOT_VALID); no number is recomputed from it.

Usage:  python scripts/recompute.py [--out recomputed.json]     exit status 0 iff every check passes."""
import csv, json, math, random, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
FZ, TB = HERE / 'frozen', HERE / 'tables'
OUT = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else None
checks = []


def load(name):
    return json.loads((FZ / name).read_text(encoding='utf-8'))


def rows(name):
    with (TB / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def check(label, got, want, tol=1e-9):
    """tol is absolute; frozen values rounded to k decimals are compared with tol = 0.5 * 10**-k (+ float slack)."""
    if isinstance(want, (str, bool)) or want is None:
        ok = got == want
    elif isinstance(want, list):
        ok = len(got) == len(want) and all(abs(a - b) <= tol for a, b in zip(got, want))
    else:
        ok = got is not None and abs(got - want) <= tol
    checks.append({'check': label, 'ok': ok, **({} if ok else {'got': got, 'want': want})})


R3, R4 = 0.5e-3 + 1e-9, 0.5e-4 + 1e-9

# ---------------------------------------------------------------- formal timed A/B (u7q6x12x4gzry3)
ta = load('timed-ab-local-analysis.json')
S = [r for r in rows('timed-ab-samples.csv') if r['phase'] == 'measured']
for metric, col in (('ttft_ms', 'ttft_ms'), ('tpot_ms', 'tpot_ms')):
    legs = {}
    for r in S:
        legs.setdefault(r['leg'], []).append(float(r[col]))
    lm = {k: statistics.median(v) for k, v in legs.items()}
    check('timed.%s.samples_per_leg' % metric, sorted({len(v) for v in legs.values()}), [10])
    for k, v in lm.items():
        check('timed.%s.leg_median.%s' % (metric, k), v, ta['metrics'][metric]['leg_medians'][k])
    cell = {c: statistics.median([v for k, v in lm.items() if k[0] == c]) for c in 'ABCD'}
    for c in 'ABCD':
        check('timed.%s.cell.%s' % (metric, c), cell[c], ta['metrics'][metric]['cells'][c])
    dB, dR = cell['B'] - cell['A'], cell['D'] - cell['C']
    check('timed.%s.delta_bf16_B_minus_A' % metric, dB, ta['metrics'][metric]['delta_bf16_B_minus_A'])
    check('timed.%s.delta_rabit_D_minus_C' % metric, dR, ta['metrics'][metric]['delta_rabit_D_minus_C'])
    check('timed.%s.interaction' % metric, dR - dB, ta['metrics'][metric]['interaction_delta_rabit_minus_delta_bf16'])
check('timed.run_valid', ta['run_valid'], True)
check('timed.verdict', load('timed-ab-local-verdict.json')['overall'], 'valid')

# ---------------------------------------------------------------- a3 low-overhead timing (m5eguqva0ytb5k)
r3 = load('a3-local-report.json')['summary_measured_reps']
A = [r for r in rows('a3-requests.csv') if r['phase'] == 'measured']
med = lambda k: statistics.median(float(r[k]) for r in A)
check('a3.measured_requests', len(A), 10)
check('a3.median_ttft_ms_control', med('ttft_ms_control'), r3['median_ttft_ms_control'])
check('a3.median_ttft_ms_timed', med('ttft_ms_timed'), r3['median_ttft_ms_timed'])
check('a3.ttft_delta_ms', med('ttft_ms_timed') - med('ttft_ms_control'), r3['ttft_delta_ms'], R3)
check('a3.ttft_ratio', med('ttft_ms_timed') / med('ttft_ms_control'), r3['ttft_ratio'], 0.5e-5 + 1e-9)
for k in ('chunk1_host_ms', 'chunk1_stream_span_ms', 'chunk2_host_ms', 'chunk2_stream_span_ms'):
    check('a3.median_' + k, med(k), r3['median_' + k], R4)
share = statistics.median((float(r['chunk1_stream_span_ms']) + float(r['chunk2_stream_span_ms'])) / float(r['ttft_ms_timed']) for r in A)
check('a3.chunk_spans_share_of_ttft', share, r3['median_chunk1_plus_chunk2_stream_span_share_of_timed_ttft'], R4)
check('a3.verdict', load('a3-local-verdict.json')['overall'], 'valid')

# ---------------------------------------------------------------- a4: NOT_VALID, kept as a record only
v4 = load('a4-local-verdict-NOT_VALID.json')
check('a4.verdict_not_valid', v4['overall'], 'not_valid')
check('a4.failed', ','.join(v4['verdict']['failed']),
      'DCTLA:no_timed_jit,DCTLA:outputs,DCTLA:process,DCTLA:requests,DCTLB:not_run,DG2B:not_run')

# ---------------------------------------------------------------- a5 G2 timing, ABBA (pfvej4t1q5ecf1)
r5 = load('a5-local-report.json')
check('a5.verdict', load('a5-local-verdict.json')['overall'], 'valid')
T5 = rows('a5-ttft-requests.csv')
ttft = {}
for r in T5:
    if int(r['worker_index']) >= 1:                       # worker_index 0 = the warm-up request; 1..10 = measured reps 0..9
        ttft.setdefault(r['leg'], []).append(float(r['ttft_ms']))
check('a5.measured_per_leg', sorted({len(v) for v in ttft.values()}), [10])
deltas = []
for order, x in r5['by_order'].items():
    c, g = statistics.median(ttft[x['control_leg']]), statistics.median(ttft[x['g2_leg']])
    check('a5.%s.median_ttft_ms_control' % order, c, x['median_ttft_ms_control'], R3)
    check('a5.%s.median_ttft_ms_g2' % order, g, x['median_ttft_ms_g2'], R3)
    check('a5.%s.ttft_delta_ms' % order, g - c, x['ttft_delta_ms'], R3 * 2)
    deltas.append(g - c)
check('a5.ttft_delta_ms_mean_of_orders', sum(deltas) / len(deltas), r5['ttft_delta_ms_mean_of_orders'], R3 * 2)
G = [r for r in rows('a5-g2-requests.csv') if r['phase'] == 'measured']
for leg, m in r5['g2_legs_measured_medians'].items():
    L = [r for r in G if r['leg'] == leg]
    check('a5.%s.measured_requests' % leg, len(L), 10)
    for k in ('g2_ms', 'tail_prep_ms', 'tail_attention_ms', 'cache_update_chunk_write_ms', 'cache_update_per_token_ms', 'chunk2_window_ms',
              'g2_naive_inclusive_sum_ms'):
        check('a5.%s.%s' % (leg, k), statistics.median(float(r[k]) for r in L), m[k], R3)
    check('a5.%s.g2_share_of_window' % leg, statistics.median(float(r['g2_share_of_window']) for r in L), m['g2_share_of_window'], R4)
    check('a5.%s.no_double_count' % leg, all(abs(float(r['g2_naive_inclusive_sum_ms']) - float(r['g2_ms']) - float(r['g2_nested_counted_once_ms'])) <= 2e-3
                                              for r in L), True)

# ---------------------------------------------------------------- Qwen HotpotQA holdout HO1 (zvjghrthf9aydd)
ho = load('ho1-analysis.json')
P = rows('ho1-per-item.csv')
by = {(r['arm'], int(r['row'])): r for r in P}
ids = sorted({k[1] for k in by})
check('ho1.items', len(ids), 100)
check('ho1.all_valid', all(by[(a, i)]['class'] == 'valid' for a in ('pad', 'bf16') for i in ids), True)
MET = ('f1_official', 'f1_legacy', 'em')
cols = [[float(by[('pad', i)][m]) - float(by[('bf16', i)][m]) for i in ids] for m in MET]
RS, SEED = 20000, 20261130                                # registered in the frozen analysis script (score_holdout.py)
rng = random.Random(SEED); means = [[] for _ in cols]
n = len(ids)
for _ in range(RS):
    idx = [rng.randrange(n) for _ in range(n)]
    for m, c in enumerate(cols):
        means[m].append(sum(c[i] for i in idx) / n)
cmp_ = ho['comparisons']['B_minus_BF16']
for m, name in enumerate(MET):
    fz = cmp_['metrics'][name]
    check('ho1.%s.mean_pad' % name, sum(float(by[('pad', i)][name]) for i in ids) / n, fz['mean_x'], R4)
    check('ho1.%s.mean_bf16' % name, sum(float(by[('bf16', i)][name]) for i in ids) / n, fz['mean_y'], R4)
    check('ho1.%s.mean_diff_pp' % name, sum(cols[m]) / n, fz['mean_diff_pp'], R4)
    ms = sorted(means[m])
    check('ho1.%s.ci95_paired_bootstrap' % name, [ms[int(0.025 * RS)], ms[math.ceil(0.975 * RS) - 1]], fz['ci95_paired_bootstrap'], R4)
    check('ho1.%s.improved_tied_worse' % name, [sum(d > 0 for d in cols[m]), sum(d == 0 for d in cols[m]), sum(d < 0 for d in cols[m])],
          [fz['improved'], fz['tied'], fz['worse']], 0)
lo, hi = sorted(means[0])[int(0.025 * RS)], sorted(means[0])[math.ceil(0.975 * RS) - 1]
margin = ho['margin_pp']
verdict = 'meets_margin' if lo > -margin else ('below_margin' if hi < -margin else 'inconclusive')
check('ho1.margin_pp', margin, 3.0)
check('ho1.margin_verdict', verdict, cmp_['margin_verdict'])

ok = all(c['ok'] for c in checks)
res = {'checks': len(checks), 'failed': [c for c in checks if not c['ok']], 'all_pass': ok}
if OUT:
    OUT.write_text(json.dumps({**res, 'detail': checks}, indent=1) + '\n', encoding='utf-8')
print(json.dumps({'checks': res['checks'], 'failed': len(res['failed']), 'all_pass': ok}))
for c in res['failed']:
    print('FAIL', json.dumps(c))
sys.exit(0 if ok else 1)
