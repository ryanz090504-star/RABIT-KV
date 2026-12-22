"""Recompute the QSP-HQA-LC1 results from tables/lc1-per-item.csv and compare them with frozen/lc1-analysis.json.
Standard library plus the repository's own scorer benchmarks/experiments/canonical_longctx_tasks.py (LF SHA-256 pinned).
1. Scores: every row's f1_official / f1_legacy / em is re-scored from its generated text and references (max over references,
   x 100) and must equal the stored value exactly.
2. Validity, strata (61 / 39), truncation (finish 'length' at 32 tokens) and BP2 hits, per arm.
3. Comparisons LC - BF16 on all 100 items (primary), the 39 two-chunk items (secondary) and the 61 single-chunk items:
   means, mean paired difference, 95 % paired percentile bootstrap (R = 20,000 resamples of the pairs,
   random.Random(20261130), one index draw per resample shared by the three metrics, sorted means at 0-based indices 500 and
   19,499), counts better / tied / worse, and the margin verdict (-3 F1 points: lower bound strictly > -3 -> meets_margin;
   upper bound < -3 -> below_margin; otherwise inconclusive).
Exit status 0 = every check passes.  usage: python scripts/recompute.py [--out recomputed.json]"""
import csv, hashlib, importlib.util, json, math, random, sys
from pathlib import Path

H = Path(__file__).resolve().parents[1]
REPO = H.parents[2]
SCORER = REPO / 'benchmarks/experiments/canonical_longctx_tasks.py'
SCORER_SHA256_LF = 'b7664357eeb1a9b73161df4c89902deb807cc371f949904650dc975978115bfd'
R, SEED, MARGIN = 20000, 20261130, 3.0
METRICS = ('f1_official', 'f1_legacy', 'em')
checks, fails = [], []


def check(label, got, want, tol=0.0):
    ok = (abs(got - want) <= tol) if isinstance(want, float) and isinstance(got, (int, float)) else got == want
    if isinstance(want, list) and want and isinstance(want[0], float):
        ok = len(got) == len(want) and all(abs(g - w) <= tol for g, w in zip(got, want))
    checks.append({'check': label, 'got': got, 'want': want, 'pass': ok})
    if not ok:
        fails.append(label)


assert hashlib.sha256(SCORER.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == SCORER_SHA256_LF, 'scorer differs from its pin'
spec = importlib.util.spec_from_file_location('canonical_longctx_tasks', SCORER); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
fz = json.loads((H / 'frozen/lc1-analysis.json').read_text(encoding='utf-8'))
rows = list(csv.DictReader((H / 'tables/lc1-per-item.csv').open(encoding='utf-8', newline='')))
by = {(r['arm'], r['id']): r for r in rows}
ids = [r['id'] for r in rows if r['arm'] == 'LC']
check('items', [len(ids), len([r for r in rows if r['arm'] == 'BF'])], [100, 100])
rescored = 0
for r in rows:
    pred, refs = r['text'] or '', json.loads(r['references'])
    s = {'f1_official': 100 * max(S.qa_f1_score_official(pred, a) for a in refs), 'f1_legacy': 100 * max(S.qa_f1_score_legacy(pred, a) for a in refs),
         'em': 100 * max(float(S.normalize_answer_official(pred) == S.normalize_answer_official(a)) for a in refs)}
    rescored += all(s[m] == float(r[m]) for m in METRICS)
check('scores_rescored_equal', rescored, 200)
for arm in ('LC', 'BF'):
    A = [by[(arm, i)] for i in ids]
    check('%s.valid' % arm, sum(r['class'] == 'valid' for r in A), fz['classes'][arm].get('valid'))
    for name, sel in (('all', lambda r: True), ('single', lambda r: r['stratum'] == 'single'), ('two_chunk', lambda r: r['stratum'] == 'two_chunk')):
        B = [r for r in A if sel(r)]
        t = sum(r['truncated'] == 'True' for r in B)
        check('%s.truncated.%s' % (arm, name), [len(B), t], [fz['truncation'][arm][name]['returned'], fz['truncation'][arm][name]['truncated']])
    check('%s.chunks' % arm, all(int(r['prefill_chunks']) == (2 if r['stratum'] == 'two_chunk' else 1) for r in A), True)
check('strata', [sum(by[('LC', i)]['stratum'] == 'single' for i in ids), sum(by[('LC', i)]['stratum'] == 'two_chunk' for i in ids)], [61, 39])
check('LC.bp2_hits_two_chunk', sum(by[('LC', i)]['bp2'] == 'hit_28_lines' for i in ids if by[('LC', i)]['stratum'] == 'two_chunk'), fz['lc_bp2_hits_two_chunk'])


def boot(cols):
    n = len(cols[0]); rng = random.Random(SEED); means = [[] for _ in cols]
    for _ in range(R):
        idx = [rng.randrange(n) for _ in range(n)]
        for m, c in enumerate(cols):
            means[m].append(sum(c[i] for i in idx) / n)
    out = []
    for ms in means:
        ms.sort(); out.append([round(ms[int(0.025 * R)], 4), round(ms[math.ceil(0.975 * R) - 1], 4)])
    return out


for name, sel in (('LC_minus_BF_all100', lambda i: True), ('LC_minus_BF_two_chunk39', lambda i: by[('LC', i)]['stratum'] == 'two_chunk'),
                  ('LC_minus_BF_single61', lambda i: by[('LC', i)]['stratum'] == 'single')):
    P = [i for i in ids if sel(i)]
    f = next(c for c in fz['comparisons'] if c['name'] == name)
    check(name + '.n_pairs', len(P), f['n_pairs'])
    cols = [[float(by[('LC', i)][m]) - float(by[('BF', i)][m]) for i in P] for m in METRICS]
    cis = boot(cols)
    for m, col, ci in zip(METRICS, cols, cis):
        g = f['metrics'][m]
        check('%s.%s.mean_lc' % (name, m), round(sum(float(by[('LC', i)][m]) for i in P) / len(P), 4), g['mean_a'])
        check('%s.%s.mean_bf16' % (name, m), round(sum(float(by[('BF', i)][m]) for i in P) / len(P), 4), g['mean_b'])
        check('%s.%s.diff' % (name, m), round(sum(col) / len(col), 4), g['diff'])
        check('%s.%s.ci95' % (name, m), ci, g['ci95'])
        check('%s.%s.better_tied_worse' % (name, m), [sum(x > 0 for x in col), sum(x == 0 for x in col), sum(x < 0 for x in col)], [g['improved'], g['tied'], g['worse']])
    if 'verdict' in f:
        lo, hi = cis[0]
        check(name + '.verdict', 'meets_margin' if lo > -MARGIN else ('below_margin' if hi < -MARGIN else 'inconclusive'), f['verdict'])
res = {'checks': len(checks), 'failed': fails, 'pass': not fails, 'detail': checks}
if '--out' in sys.argv:
    Path(sys.argv[sys.argv.index('--out') + 1]).write_text(json.dumps(res, indent=1))
print('%d checks, %d failed' % (len(checks), len(fails)), 'PASS' if not fails else 'FAIL', fails[:5])
sys.exit(0 if not fails else 1)
