"""Offline tests for lc_measure.py (no GPU, no vLLM: a fake engine is injected as the `vllm` module).

Checks: the Exp6 and single-request prompt sets equal the FUV pins; plan mode runs nothing; refusals (switch already set,
existing / relative / in-repo output directory); the arms' switches and engine settings equal the FUV records; the M2 rule
(JIT in M -> M2 measured and used; JIT in both -> no reading); the single-request phase only at C64 with 3 timed requests;
in-flight arithmetic; per-phase path evidence (BP2 rule, power-of-two decode counters, no borrowing between phases);
request integrity (count, prompt multiset, tokens); NVML device resolution; the engine check against the FUV manifest (pinned manifest hash,
this repository's tree matches, a changed / missing file or a tampered manifest stops the run, --execute without an
installed matching vllm creates nothing, the loaded package must be the checked one). Run: python -B benchmarks/public/test_lc_measure.py
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lc_measure as M  # noqa: E402
ENGINE_TREE = M.REPO / 'vllm-kvquant'

FAILS = []


def check(name, cond):
    print(('ok   ' if cond else 'FAIL ') + name)
    if not cond:
        FAILS.append(name)


def fake_vllm(jit_passes, drop_in=None, swap_prompt_in=None, short_in=None, single_extra=False, paths_in=None, bp_in=None,
              bp_kind='ok', force_t1=False, single_jit_rep=None, single_double=False):
    """A stand-in for vllm.LLM. Nothing is written at construction. During each generate() call (= one phase: S, W, M, M2,
    then single requests R<L>#<rep>) it writes, like the engine: one BP2 line per later prefill chunk (2 per multi-prompt phase,
    1 per single request above 16,384 tokens) and decode counters (t1_layer +10 / m1_bulk +2 per prompt) logged only when
    a count reaches a power of two. Phase knobs: paths_in / bp_in restrict where lines are written; drop_in drops one output;
    swap_prompt_in returns one duplicate prompt instead of another; short_in returns one output with 31 tokens; single_extra
    returns two outputs for a single request; bp_kind 'fallback' / 'mismatch'; force_t1 writes t1_* lines with T1 off. A
    Triton-cache file appears on the first `jit_passes` measured passes, and on single-request rep `single_jit_rep` of every
    length. single_double: a single request doubles the decode counters (so each one crosses a power of two and logs).
    Phase names in paths_in / bp_in match exactly or by their part before '#'."""
    mod = types.ModuleType('vllm')
    state = {'calls': 0, 'measured': 0, 'counts': {}, 'phases': [], 'single_rep': {}}
    inset = lambda ph, S: S is None or ph in S or ph.split('#')[0] in S

    class SP:
        def __init__(self, temperature, max_tokens, ignore_eos):
            assert temperature == 0.0 and ignore_eos is True
            self.max_tokens = max_tokens

    def count(key, n):
        path = os.environ.get('VLLM_RABIT2_DECODE_OPT_STATS_FILE')
        for _ in range(n):
            c = state['counts'][key] = state['counts'].get(key, 0) + 1
            if path and c & (c - 1) == 0:
                with open(path, 'a') as f:
                    f.write(json.dumps({'key': key, 'count': c}) + '\n')

    class LLM:
        def __init__(self, **kw):
            state['kwargs'] = kw
            state['env'] = {k: v for k, v in os.environ.items() if k.startswith('VLLM_RABIT2_')}
            cc = types.SimpleNamespace(num_gpu_blocks=1000, block_size=32)
            self.llm_engine = types.SimpleNamespace(vllm_config=types.SimpleNamespace(cache_config=cc))

        def generate(self, prompts, sp, use_tqdm=False):
            state['calls'] += 1
            c = state['calls']
            if len(prompts) == 1:
                L = len(prompts[0]['prompt_token_ids'])
                k = state['single_rep'][L] = state['single_rep'].get(L, -1) + 1
                ph = 'R%d#%d' % (L, k)
                if single_jit_rep == k:
                    d = Path(os.environ['TRITON_CACHE_DIR']); d.mkdir(parents=True, exist_ok=True)
                    (d / ('s%d-%d.bin' % (L, k))).write_text('x')
            else:
                ph = {1: 'S', 2: 'W'}.get(c) or ('M' if state['measured'] == 0 else 'M2')
                if ph in ('M', 'M2'):
                    state['measured'] += 1
                    if state['measured'] <= jit_passes:
                        d = Path(os.environ['TRITON_CACHE_DIR']); d.mkdir(parents=True, exist_ok=True)
                        (d / ('k%d.bin' % state['measured'])).write_text('x')
            state['phases'].append(ph)
            bp_file = os.environ.get('VLLM_RABIT2_BP_STATS_FILE')
            write = inset(ph, paths_in)
            if bp_file and write and inset(ph, bp_in):
                n_bp = 2 if len(prompts) > 1 else (1 if len(prompts[0]['prompt_token_ids']) > 16384 else 0)
                for _ in range(n_bp):
                    r = dict(M.BP_WANT, active=True, n=1024)
                    if bp_kind == 'fallback':
                        r = {'impl': 'batched_v2', 'dot': 'bf16x3', 'active': False, 'reason': 'out_layout'}
                    elif bp_kind == 'mismatch':
                        r['cfg_override'] = '32,32,8,3'
                    with open(bp_file, 'a') as f:
                        f.write(json.dumps(r) + '\n')
            if bp_file and write:
                one = len(prompts) == 1 and single_double
                if os.environ.get('VLLM_RABIT2_DECODE_T1') == '1' or force_t1:
                    count('t1_layer', max(state['counts'].get('t1_layer', 0), 1) if one else 10 * len(prompts))
                count('m1_bulk', max(state['counts'].get('m1_bulk', 0), 1) if one else 2 * len(prompts))
            outs = []
            for i, p in enumerate(prompts):
                n_tok = sp.max_tokens - 1 if (short_in == ph and i == 0) else sp.max_tokens
                ids = prompts[1]['prompt_token_ids'] if (swap_prompt_in == ph and i == 0) else p['prompt_token_ids']
                m = types.SimpleNamespace(first_token_latency=0.5, scheduled_ts=10.0 + i * 0.01, first_token_ts=10.5 + i * 0.01,
                                          last_token_ts=10.5 + i * 0.01 + 0.02 * (sp.max_tokens - 1), num_generation_tokens=n_tok)
                outs.append(types.SimpleNamespace(metrics=m, outputs=[types.SimpleNamespace(token_ids=[1] * n_tok)], prompt_token_ids=ids))
            if drop_in == ph:
                outs = outs[:-1]
            if single_extra and len(prompts) == 1:
                outs = outs + outs
            return outs
    mod.LLM, mod.SamplingParams = LLM, SP
    mod.__file__ = str(ENGINE_TREE / 'vllm' / '__init__.py')
    return mod, state


class FakeNVML:
    """pynvml stand-in: `count` devices, compute processes per index, memory.used per index (MiB)."""

    def __init__(self, count=1, procs=None, used=None):
        self.count, self.procs, self.used = count, procs or {}, used or {}

    def nvmlInit(self):
        pass

    def nvmlDeviceGetCount(self):
        return self.count

    def nvmlDeviceGetHandleByIndex(self, i):
        assert 0 <= i < self.count
        return ('idx', i)

    def nvmlDeviceGetHandleByUUID(self, u):
        return ('uuid', u)

    def nvmlDeviceGetComputeRunningProcesses(self, h):
        return [types.SimpleNamespace(pid=p) for p in self.procs.get(h[1], [])]

    def nvmlDeviceGetMemoryInfo(self, h):
        return types.SimpleNamespace(used=self.used.get(h[1], 1000) * 1024 * 1024)


def run_execute(arm, c, jit_passes, nvml=None, cvd=None, order=None, **knobs):
    mod, state = fake_vllm(jit_passes, **knobs)
    sys.modules['vllm'] = mod
    sys.modules['pynvml'] = nvml or FakeNVML(count=1)
    out = Path(tempfile.mkdtemp()) / 'run'
    out.mkdir()
    saved = dict(os.environ)
    os.environ.pop('CUDA_VISIBLE_DEVICES', None); os.environ.pop('CUDA_DEVICE_ORDER', None)
    if cvd is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = cvd
    if order is not None:
        os.environ['CUDA_DEVICE_ORDER'] = order
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            M.execute(types.SimpleNamespace(model='/m', arm=arm, concurrency=c, output_dir=str(out), execute=True), out,
                      {'root': str(ENGINE_TREE.resolve()), 'match': True})
    finally:
        os.environ.clear(); os.environ.update(saved)
        sys.modules.pop('pynvml', None)
    return json.loads((out / 'result.json').read_text()), state


sets, single = M.load_workload()
check('workload pins equal FUV (measured / shadow / warm-up, 256 / 256 / 2 prompts of 8,192)',
      [len(sets[k]) for k in ('measured', 'shadow', 'warmup')] == [256, 256, 2] and all(len(p) == 8192 for v in sets.values() for p in v))
check('single-request pins equal FUV (3 lengths x 4 prompts)', {L: len(v) for L, v in single.items()} == {8192: 4, 17408: 4, 32608: 4})

fuv_engine = dict(dtype='bfloat16', block_size=32, max_model_len=32768, max_num_batched_tokens=16384, enable_prefix_caching=False,
                  enable_chunked_prefill=True, gpu_memory_utilization=0.82, enforce_eager=True, trust_remote_code=True, seed=0,
                  disable_log_stats=False, attention_config={'backend': 'TRITON_ATTN'}, compilation_config={'mode': 0, 'cudagraph_mode': 'NONE'},
                  max_logprobs=20)
check('engine settings equal the FUV record (incl. max_logprobs 20, disable_log_stats False)', M.ENGINE == fuv_engine)
fuv_lc = {'VLLM_RABIT2_EXCLUDE_OPEN_K_PADDING': '1', 'VLLM_RABIT2_KMIN_BF16': '1', 'VLLM_RABIT2_PREFILL_IMPL': 'batched_v2',
          'VLLM_RABIT2_BP2_DOT': 'bf16x3', 'VLLM_RABIT2_BP2_CFG': '64,32,8,3', 'VLLM_RABIT2_DECODE_D1': '1', 'VLLM_RABIT2_DECODE_D2': '1',
          'VLLM_RABIT2_PREFILL_M1': '1', 'VLLM_RABIT2_DECODE_T1': '1'}
check('arm lc = FUV LC switches; bf16 = none; lc-no-t1 = LC minus T1',
      M.ARMS['lc'] == ('rabit_kv2', fuv_lc) and M.ARMS['bf16'] == ('bfloat16', {})
      and M.ARMS['lc-no-t1'] == ('rabit_kv2', {k: v for k, v in fuv_lc.items() if k != 'VLLM_RABIT2_DECODE_T1'}))

script = str(HERE / 'lc_measure.py')
tmp = Path(tempfile.mkdtemp())
base = [sys.executable, '-B', script, '--model', '/m', '--arm', 'lc', '--concurrency', '64']
env0 = {k: v for k, v in os.environ.items() if not k.startswith('VLLM_RABIT2_')}
p = subprocess.run(base + ['--output-dir', str(tmp / 'new')], capture_output=True, text=True, env=env0)
check('plan mode prints the plan and creates nothing', p.returncode == 0 and json.loads(p.stdout)['execute'] is False and not (tmp / 'new').exists())
p = subprocess.run(base + ['--output-dir', str(tmp / 'new')], capture_output=True, text=True, env=dict(env0, VLLM_RABIT2_DECODE_T1='1'))
check('refuses a pre-set VLLM_RABIT2_* switch', p.returncode != 0 and 'unset' in p.stderr)
for bad in (str(tmp), 'relative/dir', str(M.REPO / 'out-x')):
    p = subprocess.run(base + ['--output-dir', bad], capture_output=True, text=True, env=env0)
    check('refuses output dir %s' % bad, p.returncode != 0 and 'output-dir' in p.stderr)

r, st = run_execute('lc', 64, 0)
check('lc C64: engine kwargs = FUV + kv rabit_kv2 + max_num_seqs 64', st['kwargs'] == dict(fuv_engine, model='/m', tokenizer='/m', kv_cache_dtype='rabit_kv2', max_num_seqs=64))
check('lc C64: switches at engine start = LC + two path-proof files', {k: v for k, v in st['env'].items() if 'STATS_FILE' not in k} == fuv_lc
      and {'VLLM_RABIT2_BP_STATS_FILE', 'VLLM_RABIT2_DECODE_OPT_STATS_FILE'} <= set(st['env']))
check('lc C64: one JIT-free pass M used; N 256; 32 tokens', [x['pass'] for x in r['passes']] == ['M'] and r['reading']['pass'] == 'M'
      and r['reading']['integrity']['returned'] == 256 and abs(r['reading']['output_tok_per_s'] / r['reading']['req_per_s'] - 32) < 1e-9)
check('lc C64: single phase 3 lengths, 3 timed JIT-free each, TPOT 20 ms', set(r['single']) == {'8192', '17408', '32608'}
      and all(v['timed_valid_jit_free'] == 3 for v in r['single'].values()))
check('lc C64: single TPOT = 20 ms, TTFT = 500 ms', all(abs(v['tpot_ms'] - 20) < 1e-6 and abs(v['ttft_ms'] - 500) < 1e-6 for v in r['single'].values()))
pm = r['passes'][0]['paths']
check('lc: path evidence read per phase (M: BP2 ok 2 lines, M1 and T1 observed; fuv_equivalent)',
      pm['bp2']['status'] == 'ok' and pm['bp2']['lines'] == 2 and pm['m1']['evidence'] == 'observed' and pm['t1']['evidence'] == 'observed'
      and pm['t1']['switch'] == 'on' and r['reading']['fuv_equivalent'] is True)
check('kv pool tokens = blocks x 32', r['kv_pool_tokens'] == 32000)
check('engine writes nothing at construction (engine_start phase empty)', r['phases']['engine_start']['bp2']['lines'] == 0
      and r['phases']['engine_start']['decode_counts_logged'] == {})
s8, s17 = r['single']['8192'], r['single']['17408']
check('single 8,192: no BP2 line = normal non-trigger; 17,408: BP2 required and ok', s8['reps'][1]['paths']['bp2']['status'] == 'not_triggered'
      and all(s17['reps'][k]['paths']['bp2']['status'] == 'ok' and s17['reps'][k]['paths']['bp2']['required'] is True for k in (1, 2, 3)))
check('single: T1 counter not crossing a power of two -> T1 unverified (not "not run"), reading kept, not fuv_equivalent',
      s17['reps'][1]['paths']['t1']['evidence'] == 'unverified' and s17['reading_valid'] and s17['fuv_equivalent'] is False
      and 'rep1:t1_not_observed' in s17['paths']['unverified'] and 't1_not_observed' in s17['not_equivalent_reason'])
check('single: evidence taken after every generate() (warm-up and each timed rep apart)',
      all('R17408_rep%d' % k in r['phases'] for k in range(4)) and s17['paths']['used_reps'] == [1, 2, 3])
check('NVML: one GPU, engine device confirmed -> NVML peak read', r['nvml_device']['confirmed'] and r['reading']['nvml_peak_mib'] == 1000)

r, st = run_execute('lc', 64, 1, bp_in={'S', 'M', 'R17408', 'R32608'})
m1, m2 = r['passes']
check('JIT in M -> M2 measured and used', [x['pass'] for x in r['passes']] == ['M', 'M2'] and m1['jit_new_files'] == 1 and r['reading']['pass'] == 'M2')
check('regression: M has evidence, chosen M2 has none -> M2 unverified, M evidence not borrowed',
      m1['paths']['t1']['evidence'] == 'observed' and m1['paths']['bp2']['status'] == 'ok'
      and m2['paths']['t1']['evidence'] == 'unverified' and m2['paths']['bp2']['status'] == 'missing'
      and r['reading']['fuv_equivalent'] is False and 'bp2_line_missing' in r['reading']['not_equivalent_reason'])
r, st = run_execute('lc', 32, 2)
check('JIT in M and M2 -> no reading; C32 has no single phase; N 128', r['reading'] is None and r['single'] == {} and st['measured'] == 2
      and 'JIT' in r['reading_status'])
r, st = run_execute('bf16', 16, 0)
check('bf16: kv bfloat16, no RABIT switch, no path evidence', st['kwargs']['kv_cache_dtype'] == 'bfloat16' and st['env'] == {}
      and r['passes'][0]['paths']['applicable'] is False and r['reading']['fuv_equivalent'] is True)
r, st = run_execute('lc-no-t1', 16, 0)
check('lc-no-t1: LC without T1; T1 switch off, no t1 line; never fuv_equivalent', 'VLLM_RABIT2_DECODE_T1' not in st['env']
      and st['env'].get('VLLM_RABIT2_DECODE_D2') == '1' and r['reading']['paths']['t1'] == {'switch': 'off', 'evidence': 'none_expected', 't1_keys_logged': []}
      and r['reading']['reading_valid'] and r['reading']['fuv_equivalent'] is False and 'not measured in FUV' in r['reading']['not_equivalent_reason'])
r, st = run_execute('lc', 16, 0)
check('lc C16: no BP2 line in M would be a normal non-trigger (not required at C16/C32)', r['reading']['paths']['bp2']['required'] is False)

r, st = run_execute('lc', 16, 0, drop_in='M')
check('regression: 128 requests, 127 returned -> no reading, diagnostics kept', r['reading'] is None
      and r['passes'][0]['integrity']['returned'] == 127 and r['passes'][0]['integrity']['expected'] == 128
      and r['passes'][0]['integrity']['missing_prompts'] == 1 and 'req_per_s' not in r['passes'][0] and 'not valid' in r['reading_status'])
r, st = run_execute('lc', 16, 0, swap_prompt_in='M')
check('prompt multiset mismatch (one duplicate instead of another, count unchanged) -> no reading', r['reading'] is None
      and r['passes'][0]['integrity']['returned'] == 128 and r['passes'][0]['integrity']['prompt_multiset_match'] is False)
r, st = run_execute('lc', 16, 0, short_in='M')
check('one output with 31 of 32 tokens -> no reading', r['reading'] is None and r['passes'][0]['integrity']['bad_outputs'] == 1)
r, st = run_execute('lc', 64, 0, single_extra=True)
check('single request returning two outputs -> no single reading', all(v['reading_valid'] is False and v['ttft_ms'] is None
                                                                      and v['reps'][1]['integrity']['returned'] == 2 for v in r['single'].values()))
r, st = run_execute('lc', 64, 0, paths_in={'W'})
pm = r['passes'][0]['paths']
check('regression: path lines only in warm-up -> M has no evidence of its own (BP2 missing, M1/T1 unverified), not fuv_equivalent',
      r['phases']['W']['t1']['evidence'] == 'observed' and pm['bp2']['lines'] == 0 and pm['bp2']['status'] == 'missing'
      and pm['t1']['evidence'] == 'unverified' and pm['m1']['evidence'] == 'unverified' and r['reading']['fuv_equivalent'] is False)
r, st = run_execute('lc', 64, 0, bp_kind='fallback')
check('BP2 fallback line -> unexpected fallback, no reading', r['reading'] is None and r['passes'][0]['paths']['bp2']['status'] == 'fallback'
      and r['passes'][0]['paths']['bp2']['fallback_reasons'] == ['out_layout'])
r, st = run_execute('lc', 64, 0, bp_kind='mismatch')
check('BP2 line with another cfg -> mismatch, no reading', r['reading'] is None and r['passes'][0]['paths']['bp2']['mismatched_fields'] == ['cfg_override'])
r, st = run_execute('lc-no-t1', 16, 0, force_t1=True)
check('lc-no-t1 with a t1 line -> unexpected, no reading', r['reading'] is None and r['passes'][0]['paths']['t1']['evidence'] == 'unexpected')

only = {'S', 'W', 'M', 'R8192#1', 'R17408#1', 'R32608#1'}
r, st = run_execute('lc', 64, 0, single_jit_rep=1, single_double=True, paths_in=only)
ok_cells = []
for L, v in r['single'].items():
    j, a2, a3 = v['reps'][1], v['reps'][2], v['reps'][3]
    ok_cells.append(j['jit_new_files'] == 1 and j['paths']['t1']['evidence'] == 'observed' and j['paths']['m1']['evidence'] == 'observed'
                    and (j['paths']['bp2']['status'] == 'ok' if L != '8192' else True)
                    and a2['jit_new_files'] == 0 and a3['jit_new_files'] == 0 and v['paths']['used_reps'] == [2, 3]
                    and a2['paths']['t1']['evidence'] == 'unverified' and a3['paths']['m1']['evidence'] == 'unverified'
                    and v['reading_valid'] and abs(v['ttft_ms'] - 500) < 1e-6 and abs(v['tpot_ms'] - 20) < 1e-6
                    and v['fuv_equivalent'] is False and 'rep1' not in (v['not_equivalent_reason'] or ''))
check('regression: only the excluded JIT rep has BP2/T1/M1 evidence, the 2 JIT-free reps none -> times kept, fuv_equivalent false',
      len(ok_cells) == 3 and all(ok_cells))
check('regression: missing BP2 lines of the used reps are named (17,408: rep2, rep3)',
      {'rep2:bp2_line_missing', 'rep3:bp2_line_missing'} <= set(r['single']['17408']['paths']['unverified']))
r, st = run_execute('lc', 64, 0, single_double=True)
check('single: every used rep has its own BP2/T1/M1 evidence -> fuv_equivalent true', all(v['fuv_equivalent'] is True for v in r['single'].values()))

r, st = run_execute('lc', 64, 0, nvml=FakeNVML(count=2))
check('regression: NVML device not confirmed (2 GPUs, CUDA_VISIBLE_DEVICES unset, no engine process seen) -> memory null with reason',
      r['nvml_device']['confirmed'] is False and r['reading']['nvml_peak_mib'] is None and r['reading']['card_after_mib'] is None
      and 'unset with 2 GPUs' in r['reading']['nvml_note'] and r['single']['8192']['nvml_peak_mib'] is None
      and r['reading']['req_per_s'] is not None)
h, d = M.resolve_nvml_device(FakeNVML(count=2, procs={1: [4242]}), pids={4242}, env={})
check('NVML: engine process found on device 1 -> device 1 (not 0)', h == ('idx', 1) and d['method'] == 'engine process on device')
h, d = M.resolve_nvml_device(FakeNVML(count=2), pids=set(), env={'CUDA_VISIBLE_DEVICES': 'GPU-1234'})
check('NVML: CUDA_VISIBLE_DEVICES UUID -> that device', h == ('uuid', 'GPU-1234') and d['confirmed'])
h, d = M.resolve_nvml_device(FakeNVML(count=2), pids=set(), env={'CUDA_VISIBLE_DEVICES': '1'})
check('NVML: CUDA index on 2 GPUs -> not confirmed', h is None and 'not mapped' in d['reason'])
# CUDA and NVML enumerate in opposite order here: CUDA 0 is NVML 1. The engine's process is not visible to NVML.
h, d = M.resolve_nvml_device(FakeNVML(count=2), pids=set(), env={'CUDA_VISIBLE_DEVICES': '0', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'})
check('regression: CUDA/NVML order reversed, CUDA_VISIBLE_DEVICES=0 + PCI_BUS_ID on 2 GPUs -> not mapped to NVML 0, null',
      h is None and d['confirmed'] is False and 'not mapped' in d['reason'])
r, st = run_execute('lc', 64, 0, nvml=FakeNVML(count=2, used={0: 5000, 1: 1000}), cvd='0', order='PCI_BUS_ID')
check('regression (run): reversed order -> memory fields null with reason, timing kept', r['reading']['nvml_peak_mib'] is None
      and r['reading']['card_after_mib'] is None and 'not mapped' in r['reading']['nvml_note'] and r['single']['8192']['nvml_peak_mib'] is None
      and r['reading']['req_per_s'] is not None)
h, d = M.resolve_nvml_device(FakeNVML(count=1), pids=set(), env={'CUDA_VISIBLE_DEVICES': '0'})
check('NVML: one GPU and CUDA_VISIBLE_DEVICES=0 -> that GPU', h == ('idx', 0) and d['method'] == 'only one GPU')
h, d = M.resolve_nvml_device(FakeNVML(count=2, procs={1: [77]}), pids={77}, env={'CUDA_VISIBLE_DEVICES': '0', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'})
check('NVML: reversed order but engine process seen on NVML 1 -> NVML 1', h == ('idx', 1) and d['method'] == 'engine process on device')
h, d = M.resolve_nvml_device(FakeNVML(count=2, procs={0: [1], 1: [2]}), pids={1, 2}, env={})
check('NVML: engine processes on two devices -> not confirmed', h is None and 'devices' in d['reason'])


def refuses(fn):
    try:
        fn()
    except SystemExit as e:
        return str(e)
    return None


man = M.load_manifest()
check('manifest hash pinned; 12 files', len(man) == 12)
ev = M.verify_engine(ENGINE_TREE.resolve())
check("engine check: this repository's vllm-kvquant tree matches the FUV manifest", ev['match'] and ev['files'] == man)
cp = Path(tempfile.mkdtemp()) / 'tree'
for rel in man:
    (cp / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ENGINE_TREE / rel, cp / rel)
crlf = cp / 'vllm/v1/attention/ops/rabit_kv2_t1.py'
crlf.write_bytes(crlf.read_bytes().replace(b'\n', b'\r\n'))
check('engine check: CRLF checkout still matches (LF-normalised)', M.verify_engine(cp)['match'])
f = cp / 'vllm/v1/attention/ops/rabit_kv2.py'; f.write_bytes(f.read_bytes() + b'\n# edit\n')
msg = refuses(lambda: M.verify_engine(cp))
check('engine check: a changed file stops the run', msg is not None and 'rabit_kv2.py: hash differs' in msg)
(cp / 'vllm/v1/attention/ops/rabit_kv2_decode_opt.py').unlink()
msg = refuses(lambda: M.verify_engine(cp))
check('engine check: a missing file stops the run', msg is not None and 'rabit_kv2_decode_opt.py: missing' in msg)
saved_pin = M.MANIFEST_SHA256
M.MANIFEST_SHA256 = '0' * 64
check('engine check: a manifest that differs from the pin stops the run', 'pinned manifest' in (refuses(M.load_manifest) or ''))
M.MANIFEST_SHA256 = saved_pin
sys.modules['vllm'] = types.SimpleNamespace(__file__=str(cp / 'vllm' / '__init__.py'))
check('engine check: loaded vllm from another directory stops the run', 'was checked' in (refuses(lambda: M.check_loaded(ENGINE_TREE.resolve())) or ''))
del sys.modules['vllm']
if M.importlib.util.find_spec('vllm') is None:
    p = subprocess.run(base + ['--output-dir', str(tmp / 'new2'), '--execute'], capture_output=True, text=True, env=env0)
    check('--execute without vllm installed: refused, nothing created', p.returncode != 0 and 'not installed' in p.stderr
          and not (tmp / 'new2').exists())

fl = M.in_flight([{'scheduled_ts': 0, 'last_token_ts': 10}, {'scheduled_ts': 0, 'last_token_ts': 10}, {'scheduled_ts': 5, 'last_token_ts': 10}])
check('in-flight arithmetic (2 for 10 s + 1 for 5 s = mean 2.5, max 3)', abs(fl['mean'] - 2.5) < 1e-9 and fl['max'] == 3)

print('PASS' if not FAILS else 'FAIL %s' % FAILS)
sys.exit(1 if FAILS else 0)
