"""Recompute the LC vs BF16 prefill perplexity figures from per-window mean NLLs (standard library only).
Usage: python recompute.py [folder]  (default: this file's folder). Reads windows.json, recomputes every cell and position
range, and compares with summary.json (exact for means and PPL; bootstrap reproduced with the same seed and order).
Exit 0 when everything matches."""
import json, math, random, statistics, sys
from pathlib import Path

B_BOOT, SEED = 20000, 20261224
T975 = {35: 2.0301, 51: 2.0076}


def pct(d):
    return 100.0 * (math.exp(d) - 1.0)


def boot_ci(d, b=B_BOOT, seed=SEED):
    rnd, n = random.Random(seed), len(d)
    st = []
    for _ in range(b):
        s = c = 0.0
        for _ in range(n):
            s += d[rnd.randrange(n)]; c += 1
        st.append(pct(s / c))
    st.sort()
    return [st[int(0.025 * b)], st[int(0.975 * b) - 1]]


def figures(x, y):
    n = len(x)
    d = [a - b for a, b in zip(x, y)]
    mx, my, D = math.fsum(x) / n, math.fsum(y) / n, math.fsum(d) / n
    sd = statistics.stdev(d)
    half = T975[n - 1] * sd / math.sqrt(n)
    return {'windows': n, 'ppl_lc': math.exp(mx), 'ppl_bf16': math.exp(my), 'rel_diff_pct': pct(D), 'ci95_bootstrap_pct': boot_ci(d),
            'ci95_t_pct': [pct(D - half), pct(D + half)], 'windows_lc_higher': sum(v > 0 for v in d)}


def main():
    h = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    w = json.loads((h / 'windows.json').read_text(encoding='utf-8'))
    s = json.loads((h / 'summary.json').read_text(encoding='utf-8'))
    bad = 0
    for name, cell in s['cells'].items():
        rows = [r for r in w['windows'] if r['model'] == cell['model'] and r['length'] == cell['length']]
        assert len(rows) == cell['windows']
        for pos in ('all', 'chunk1', 'chunk2'):
            got = figures([r['lc_mean_nll'][pos] for r in rows], [r['bf16_mean_nll'][pos] for r in rows])
            want = cell['positions'][pos]['figures']
            same = all(got[k] == want[k] for k in got)
            bad += not same
            print('%-12s %-6s %s rel %+.3f %% CI [%+.3f, %+.3f]' % (name, pos, 'ok ' if same else 'DIFF', got['rel_diff_pct'], *got['ci95_bootstrap_pct']))
    print('all match' if not bad else '%d mismatches' % bad)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
