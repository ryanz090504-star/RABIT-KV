"""Minimal measurement script for the optional long-context configuration (LC) of v0.2.0-rc.1.

This script repeats the performance measurement procedure of the December 2026 final validation (FUV) for one point on one
local GPU. It is a reproduction helper, not the registered FUV harness; its readings are reproduced and unreviewed, and they
update no published record. It has not yet been run on a GPU.

Default: print the plan (JSON) and exit. Nothing is imported from vLLM and nothing runs on the GPU. --execute runs it.

Arms (the switches are set here, before vLLM is imported, and the caller's environment must not set any VLLM_RABIT2_*):
  bf16       kv_cache_dtype=bfloat16, no RABIT switch                      (FUV BF16 arm)
  lc         kv_cache_dtype=rabit_kv2, LC switches including T1            (FUV LC arm, both models)
  lc-no-t1   the same without VLLM_RABIT2_DECODE_T1                        (separate configuration, recommended for Qwen;
                                                                            not measured in FUV, no FUV number applies)

Point (one fresh engine, max_num_seqs = C; the FUV phase order):
  S   N shadow prompts (unmeasured; same shape and N as M)       N = 128 at C16 / C32, 256 at C64
  W   2 warm-up prompts (unmeasured)
  M   the first N pinned Exp6 measured prompts: 8,192 prompt + 32 output tokens, greedy, ignore_eos
  M2  M again, only if M added files to the Triton cache (JIT); the first JIT-free pass is the one read
  R   (C64 only) single requests at 8,192 / 17,408 / 32,608 tokens: 1 warm-up + 3 timed, 128 output tokens each; the path
      evidence of every request is taken right after its generate() returns, and a cell's fuv_equivalent looks only at the
      requests its TTFT / TPOT medians use (timed, complete, JIT-free)

Engine settings = the FUV records: dtype bfloat16, block_size 32, max_model_len 32768, max_num_batched_tokens 16384,
chunked prefill on, prefix caching off, gpu_memory_utilization 0.82, eager (no CUDA graphs, no compilation), TRITON_ATTN,
seed 0, max_logprobs 20, disable_log_stats False (required: per-request metrics come from the engine statistics).

Request integrity (as the FUV point rule): a measured pass must return exactly N outputs whose prompts equal the input
prompts as a multiset (duplicates counted), each with exactly 32 generated tokens and complete engine metrics. A single
request must return exactly one output for its prompt with 128 tokens. Anything else is recorded as a diagnostic and gives
no reading.

Path evidence (LC arms; FUV's stats files VLLM_RABIT2_BP_STATS_FILE / VLLM_RABIT2_DECODE_OPT_STATS_FILE, read per phase by
byte offset, so a pass never uses lines written in another phase):
  BP2  one line per non-initial prefill chunk. FUV rule: every line active, impl batched_v2, dot bf16x3, cfg_override
       64,32,8,3, variant pad + K-min. An inactive line is a fallback and a wrong field a mismatch (both: no reading). No
       line is a normal non-trigger where a non-initial chunk is not certain (C16 / C32 passes, the 8,192-token single
       request); where FUV required a line (C64 passes) or a later chunk is certain (17,408 / 32,608 single requests) a
       missing line leaves the phase unverified.
  decode  M1 (key m1_bulk) and T1 (key t1_layer, FUV's T1 key) counters are written only when a count reaches 1, 2, 4, 8,
       ... . A line inside the phase proves the path ran in it; no line proves nothing, so the phase is unverified, never
       "did not run". With T1 switched off, any t1_* line is unexpected (no reading).
  A reading is "fuv_equivalent" only if the phase itself holds all evidence FUV required (BP2 line where required, m1_bulk,
  and t1_layer for the lc arm). Otherwise it is reported as unverified, not as a reproduction at the FUV threshold.
  lc-no-t1 is never fuv_equivalent: FUV did not measure it.

Memory: NVML memory.used only, on the GPU the engine runs on. The device is taken from the engine's own processes listed on
an NVML device, else from a GPU UUID in CUDA_VISIBLE_DEVICES, else from a machine with exactly one GPU. A numeric CUDA index
on a multi-GPU machine is never mapped to an NVML index (the two enumerations can differ, even with
CUDA_DEVICE_ORDER=PCI_BUS_ID). If none of these confirms the device, the memory fields are null with the reason; physical
GPU 0 is never assumed.
Not reproduced from FUV: the torch peak-memory reading (FUV read it through an engine RPC that needed
VLLM_ALLOW_INSECURE_SERIALIZATION=1; this script does not enable that switch).

Engine check (--execute only, before anything is created or vLLM is imported): the 12 engine files of the vllm package
that this interpreter would import are hashed (LF-normalised SHA-256) and must equal the published FUV manifest
results/experiments/fuv_2026_12/served-tree-sha256.json, whose own hash is pinned below. Only these 12 files are checked.
After the import, the loaded vllm package must come from the directory that was checked. Any mismatch stops the run.

Usage (from the repository root, with this repository's vllm-kvquant installed):
  python -B benchmarks/public/lc_measure.py --model /path/to/model --arm lc --concurrency 64 --output-dir /abs/new/dir
  ... add --execute to run. The output directory must not exist and must be outside the repository.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKLOAD_FILE = REPO / 'benchmarks' / 'experiments' / 'exp6_workload.py'
WORKLOAD_SHA256 = '72cefe788d82b68a36b9cea90ec1e66f10f521e5ccd761260fbb9c16d49cfa19'
PINS = {'measured': 'e0738fb8369bcc61e26284d69032cabb9e954873aa36068e89e4377c273ff160',
        'shadow': '55320dc0d259afa0a233e0c426d07b4f0c14673f769f2a046664b6aba0233925',
        'warmup': 'cb8ca58437e43473293009c1c0cdb049f1a8e18f486fbb4b48234388035c2bfb'}
SINGLE_TAG, SINGLE_REPS, SINGLE_OUTPUT = 'fuv-single', 3, 128
SINGLE_PINS = {8192: '90e46dfa3ae628d457f2c410b40b22623ed8aa5442e60ceb3a73b7be1911f47a',
               17408: '1582f007a603a9b682475bb0c6613ceb483c8ea2297ba73a1d142fa4786019c0',
               32608: 'a3209042dee672b5932ea483bb05bfd8520b608f169225b6222acaffe8a090f7'}
PROMPT_TOKENS, OUTPUT_TOKENS = 8192, 32
ENGINE = dict(dtype='bfloat16', block_size=32, max_model_len=32768, max_num_batched_tokens=16384, enable_chunked_prefill=True,
              enable_prefix_caching=False, gpu_memory_utilization=0.82, enforce_eager=True, attention_config={'backend': 'TRITON_ATTN'},
              compilation_config={'mode': 0, 'cudagraph_mode': 'NONE'}, seed=0, max_logprobs=20, disable_log_stats=False,
              trust_remote_code=True)
LC_ENV = {'VLLM_RABIT2_EXCLUDE_OPEN_K_PADDING': '1', 'VLLM_RABIT2_KMIN_BF16': '1', 'VLLM_RABIT2_PREFILL_IMPL': 'batched_v2',
          'VLLM_RABIT2_BP2_DOT': 'bf16x3', 'VLLM_RABIT2_BP2_CFG': '64,32,8,3', 'VLLM_RABIT2_DECODE_D1': '1',
          'VLLM_RABIT2_DECODE_D2': '1', 'VLLM_RABIT2_PREFILL_M1': '1'}
ARMS = {'bf16': ('bfloat16', {}), 'lc': ('rabit_kv2', dict(LC_ENV, VLLM_RABIT2_DECODE_T1='1')), 'lc-no-t1': ('rabit_kv2', dict(LC_ENV))}
CPU_SAMPLE_S, NVML_INTERVAL_S = 0.25, 0.010
MANIFEST_FILE = REPO / 'results' / 'experiments' / 'fuv_2026_12' / 'served-tree-sha256.json'
MANIFEST_SHA256 = 'f28d85e7ab60c80e3e1b940d7deead97571b889c560621b52fdebeedc0562cda'   # LF-normalised bytes


def load_workload():
    """Exp6 prompt sets from the published generator, checked against the FUV pins (file hash and every set hash)."""
    raw = WORKLOAD_FILE.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != WORKLOAD_SHA256:
        raise SystemExit('exp6_workload.py differs from the pinned file')
    spec = importlib.util.spec_from_file_location('exp6_workload', WORKLOAD_FILE)
    wl = importlib.util.module_from_spec(spec); spec.loader.exec_module(wl)
    sets = {'measured': wl.measured_prompts(PROMPT_TOKENS), 'shadow': wl.shadow_conditioning_prompts(PROMPT_TOKENS),
            'warmup': wl.warmup_prompts(PROMPT_TOKENS)}
    for k, v in sets.items():
        if wl.set_digest(v)['ordered_set_sha256'] != PINS[k]:
            raise SystemExit('%s prompts differ from the FUV pin' % k)
    single = {L: [wl._prompt(SINGLE_TAG, L, i) for i in range(1 + SINGLE_REPS)] for L in SINGLE_PINS}
    for L, ps in single.items():
        if wl.set_digest(ps)['ordered_set_sha256'] != SINGLE_PINS[L]:
            raise SystemExit('single-request prompts (%d) differ from the FUV pin' % L)
    return sets, single


def _sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def load_manifest():
    """The published FUV served-tree manifest (paths relative to the directory that contains the vllm package)."""
    if _sha_lf(MANIFEST_FILE) != MANIFEST_SHA256:
        raise SystemExit('served-tree-sha256.json differs from the pinned manifest')
    files = json.loads(MANIFEST_FILE.read_text(encoding='utf-8'))['served_sha256_lf']
    if len(files) != 12:
        raise SystemExit('manifest does not list 12 engine files')
    return files


def engine_root():
    """Directory containing the vllm package this interpreter would import (found without importing it)."""
    spec = importlib.util.find_spec('vllm')
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit('vllm is not installed for this interpreter')
    locs = list(spec.submodule_search_locations)
    if len(locs) != 1:
        raise SystemExit('vllm resolves to %d locations; expected one' % len(locs))
    return Path(locs[0]).resolve().parent


def verify_engine(root):
    """Every manifest file under root must exist and match; returns the checked hashes. Fails closed."""
    want = load_manifest()
    got, bad = {}, []
    for rel, h in sorted(want.items()):
        f = root / rel
        got[rel] = _sha_lf(f) if f.is_file() else None
        if got[rel] != h:
            bad.append('%s: %s' % (rel, 'missing' if got[rel] is None else 'hash differs'))
    if bad:
        raise SystemExit('engine files under %s do not match the FUV manifest:\n  %s' % (root, '\n  '.join(bad)))
    return {'root': str(root), 'manifest_sha256': MANIFEST_SHA256, 'files': got, 'match': True}


def check_loaded(root):
    """After the import: the loaded vllm package must be the one whose files were checked."""
    loaded = Path(sys.modules['vllm'].__file__).resolve().parent.parent
    if loaded != root:
        raise SystemExit('loaded vllm comes from %s, but %s was checked' % (loaded, root))


def plan(a):
    n = 256 if a.concurrency == 64 else 128
    kv, env = ARMS[a.arm]
    phases = ['S', 'W', 'M', 'M2 (only if M compiled)'] + (['R'] if a.concurrency == 64 else [])
    return {'model': a.model, 'arm': a.arm, 'kv_cache_dtype': kv, 'switches': env, 'concurrency': a.concurrency, 'n': n,
            'phases': phases, 'engine': dict(ENGINE, max_num_seqs=a.concurrency), 'output_dir': a.output_dir,
            'measured_in_fuv': not (a.arm == 'lc-no-t1'), 'execute': bool(a.execute),
            'engine_check': 'FUV manifest, before the run' if a.execute else 'not run in plan mode'}


BP_WANT = {'impl': 'batched_v2', 'dot': 'bf16x3', 'cfg_override': '64,32,8,3',
           'variant': {'exclude_open_k_padding': True, 'k_min_bf16': True}}
M1_KEY, T1_KEY = 'm1_bulk', 't1_layer'          # FUV's decode path-proof keys (t1_core.opt_paths_ok)
SINGLE_BP_REQUIRED = {8192: False, 17408: True, 32608: True}     # a later prefill chunk is certain above 16,384 tokens


# ---------------------------------------------------------------- NVML device
def _descendants(root_pid):
    """PIDs of all processes below root_pid (Linux /proc; empty elsewhere)."""
    kids = collections.defaultdict(list)
    try:
        for p in Path('/proc').iterdir():
            if p.name.isdigit():
                try:
                    kids[int((p / 'stat').read_text().rsplit(')', 1)[1].split()[1])].append(int(p.name))
                except Exception:
                    pass
    except Exception:
        return set()
    out, todo = set(), [root_pid]
    while todo:
        for c in kids.get(todo.pop(), []):
            if c not in out:
                out.add(c); todo.append(c)
    return out


def resolve_nvml_device(nv=None, pids=None, env=None):
    """(handle or None, info). Confirms the engine's GPU or returns None with the reason; never assumes physical GPU 0."""
    env = os.environ if env is None else env
    try:
        if nv is None:
            import pynvml as nv
        nv.nvmlInit()
        count = nv.nvmlDeviceGetCount()
    except Exception as e:
        return None, {'confirmed': False, 'reason': 'NVML unavailable: %s' % type(e).__name__}
    pids = _descendants(os.getpid()) if pids is None else set(pids)
    hits = []
    for i in range(count):
        try:
            h = nv.nvmlDeviceGetHandleByIndex(i)
            if pids & {p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h)}:
                hits.append((i, h))
        except Exception:
            pass
    if len(hits) == 1:
        return hits[0][1], {'confirmed': True, 'method': 'engine process on device', 'nvml_index': hits[0][0]}
    if len(hits) > 1:
        return None, {'confirmed': False, 'reason': 'engine processes on %d devices' % len(hits)}
    cvd = env.get('CUDA_VISIBLE_DEVICES')
    first = cvd.split(',')[0].strip() if cvd else ''
    try:
        if cvd is None and count == 1:
            return nv.nvmlDeviceGetHandleByIndex(0), {'confirmed': True, 'method': 'only one GPU', 'nvml_index': 0}
        if first.startswith('GPU-'):
            return nv.nvmlDeviceGetHandleByUUID(first), {'confirmed': True, 'method': 'CUDA_VISIBLE_DEVICES UUID', 'uuid': first}
        if count == 1 and first == '0':
            return nv.nvmlDeviceGetHandleByIndex(0), {'confirmed': True, 'method': 'only one GPU', 'nvml_index': 0}
    except Exception as e:
        return None, {'confirmed': False, 'reason': 'NVML lookup failed: %s' % type(e).__name__}
    why = ('MIG device' if first.startswith('MIG-') else
           'CUDA_VISIBLE_DEVICES unset with %d GPUs' % count if cvd is None else
           'CUDA index %r on %d GPUs is not mapped to an NVML index (CUDA and NVML enumeration can differ)' % (first, count)
           if first.isdigit() else
           'CUDA_VISIBLE_DEVICES=%r not resolvable' % cvd)
    return None, {'confirmed': False, 'reason': why + '; engine process not visible to NVML'}


class Sampler:
    """CPU 'cpu MHz' (median over CPUs, and of the CPU the busiest engine child last ran on) and NVML memory.used peak of
    the confirmed engine GPU (null with the reason when the device is not confirmed)."""

    def __init__(self, nv=None, handle=None, why=None):
        self.cpu, self.nv_peak, self.nv, self.h = [], None, nv, handle
        self.nv_err = why if handle is None else None

    def __enter__(self):
        self.stop = threading.Event()
        self.threads = [threading.Thread(target=self._cpu, daemon=True)]
        if self.h is not None:
            self.threads.append(threading.Thread(target=self._nvml, daemon=True))
        for t in self.threads:
            t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        for t in self.threads:
            t.join(5)
        return False

    def _cpu(self):
        me = os.getpid()
        while not self.stop.is_set():
            try:
                mhz, cur = {}, None
                for ln in Path('/proc/cpuinfo').read_text().splitlines():
                    if ln.startswith('processor'):
                        cur = int(ln.split(':')[1])
                    elif ln.startswith('cpu MHz') and cur is not None:
                        mhz[cur] = float(ln.split(':')[1])
                kids = []
                for p in Path('/proc').iterdir():
                    if p.name.isdigit():
                        try:
                            f = (p / 'stat').read_text().rsplit(')', 1)[1].split()
                            if int(f[1]) == me:
                                kids.append((int(f[11]) + int(f[12]), mhz.get(int(f[36]))))
                        except Exception:
                            pass
                busiest = max(kids)[1] if kids else None
                self.cpu.append({'all': statistics.median(mhz.values()) if mhz else None, 'engine_child': busiest})
            except Exception:
                pass
            self.stop.wait(CPU_SAMPLE_S)

    def _nvml(self):
        try:
            while not self.stop.is_set():
                used = self.nv.nvmlDeviceGetMemoryInfo(self.h).used // (1024 * 1024)
                self.nv_peak = used if self.nv_peak is None else max(self.nv_peak, used)
                self.stop.wait(NVML_INTERVAL_S)
        except Exception as e:
            self.nv_peak, self.nv_err = None, 'NVML read failed: %s' % type(e).__name__

    def result(self):
        med = lambda k: statistics.median([r[k] for r in self.cpu if r.get(k)]) if any(r.get(k) for r in self.cpu) else None
        return {'cpu_mhz_all_median': med('all'), 'cpu_mhz_engine_child_median': med('engine_child'), 'nvml_peak_mib': self.nv_peak,
                'nvml_note': self.nv_err}


def card_used_mib(nv, handle):
    try:
        return None if handle is None else nv.nvmlDeviceGetMemoryInfo(handle).used // (1024 * 1024)
    except Exception:
        return None


def jit_files():
    d = os.environ.get('TRITON_CACHE_DIR')
    return sum(len(fs) for _, _, fs in os.walk(d)) if d and os.path.isdir(d) else 0


# ---------------------------------------------------------------- request integrity
def metrics(o, n_out):
    """(row, None) from the engine's per-request statistics, or (None, problem). Fails closed like the FUV worker."""
    m = getattr(o, 'metrics', None)
    outs = getattr(o, 'outputs', None) or []
    if not outs or len(outs[0].token_ids) != n_out:
        return None, 'output has %s tokens, expected %d' % (len(outs[0].token_ids) if outs else 'no', n_out)
    if m is None or not getattr(m, 'first_token_latency', 0) > 0 or not 0 < m.first_token_ts < m.last_token_ts:
        return None, 'request metrics missing or incomplete (is disable_log_stats False?)'
    if m.num_generation_tokens != n_out:
        return None, 'engine counted %s generated tokens, expected %d' % (m.num_generation_tokens, n_out)
    return {'ttft_ms': m.first_token_latency * 1000.0, 'tpot_ms': (m.last_token_ts - m.first_token_ts) / (n_out - 1) * 1000.0,
            'scheduled_ts': m.scheduled_ts, 'last_token_ts': m.last_token_ts}, None


def check_outputs(prompts, outs, n_out):
    """Integrity of one generate() call: count, prompt multiset (duplicates counted), tokens and metrics of every output."""
    want = collections.Counter(tuple(p) for p in prompts)
    got = collections.Counter(tuple(getattr(o, 'prompt_token_ids', None) or ()) for o in outs)
    rows, problems = [], []
    for o in outs:
        r, why = metrics(o, n_out)
        rows.append(r)
        if why:
            problems.append(why)
    diag = {'expected': len(prompts), 'returned': len(outs), 'prompt_multiset_match': want == got,
            'missing_prompts': sum((want - got).values()), 'unexpected_prompts': sum((got - want).values()),
            'bad_outputs': len(problems), 'problems': sorted(set(problems))[:5]}
    diag['ok'] = len(outs) == len(prompts) and want == got and not problems
    return diag, (rows if diag['ok'] else None)


def in_flight(rows):
    """Time-weighted mean of requests in [scheduled_ts, last_token_ts) over the whole span and its middle 80 %, and the max."""
    iv = [(r['scheduled_ts'], r['last_token_ts']) for r in rows]
    t0, t1 = min(a for a, _ in iv), max(b for _, b in iv)
    ev = sorted([(a, 1) for a, _ in iv] + [(b, -1) for _, b in iv])

    def mean_over(lo, hi):
        cur, last, area, mx = 0, lo, 0.0, 0
        for t, d in ev:
            tt = min(max(t, lo), hi); area += cur * (tt - last); last = tt; cur += d
            if lo <= t <= hi:
                mx = max(mx, cur)
        area += cur * (hi - last) if hi > last else 0
        return (area / (hi - lo) if hi > lo else None), mx
    mean, mx = mean_over(t0, t1)
    mid, _ = mean_over(t0 + 0.1 * (t1 - t0), t1 - 0.1 * (t1 - t0))
    return {'mean': mean, 'mean_middle_80pct': mid, 'max': mx}


# ---------------------------------------------------------------- path evidence per phase
class StatsTail:
    """New JSON lines of an append-only stats file since the previous take() (byte offset), so each phase gets its own."""

    def __init__(self, path):
        self.path, self.off = Path(path), 0

    def take(self):
        if not self.path.exists():
            return []
        with open(self.path, 'rb') as f:
            f.seek(self.off); data = f.read()
        end = data.rfind(b'\n') + 1           # only complete lines
        self.off += end
        return [json.loads(x) for x in data[:end].decode().splitlines() if x.strip()]


def phase_paths(arm, bp_recs, opt_recs, bp_required):
    """Evidence of one phase from its own lines only. Returns a dict with 'failure' (no reading) and 'unverified' lists."""
    if ARMS[arm][0] != 'rabit_kv2':
        return {'applicable': False, 'failure': [], 'unverified': []}
    t1_on = ARMS[arm][1].get('VLLM_RABIT2_DECODE_T1') == '1'
    fallback = [r for r in bp_recs if r.get('active') is not True]
    mism = sorted({k for r in bp_recs if r.get('active') is True for k, v in BP_WANT.items() if r.get(k) != v})
    if fallback:
        bp_status = 'fallback'
    elif mism:
        bp_status = 'mismatch'
    elif bp_recs:
        bp_status = 'ok'
    else:
        bp_status = 'missing' if bp_required else 'not_triggered'
    keys = collections.defaultdict(list)
    for r in opt_recs:
        keys[str(r.get('key'))].append(r.get('count'))
    t1_lines = sorted(k for k in keys if k.startswith('t1_'))
    if t1_on:
        t1_ev = 'observed' if T1_KEY in keys else 'unverified'
    else:
        t1_ev = 'unexpected' if t1_lines else 'none_expected'
    m1_ev = 'observed' if M1_KEY in keys else 'unverified'
    failure = (['bp2_fallback'] if bp_status == 'fallback' else []) + (['bp2_mismatch'] if bp_status == 'mismatch' else []) \
        + (['t1_line_with_t1_off'] if t1_ev == 'unexpected' else [])
    unverified = (['bp2_line_missing'] if bp_status == 'missing' else []) + (['m1_not_observed'] if m1_ev == 'unverified' else []) \
        + (['t1_not_observed'] if t1_ev == 'unverified' else [])
    return {'applicable': True,
            'bp2': {'status': bp_status, 'required': bp_required, 'lines': len(bp_recs), 'active': len(bp_recs) - len(fallback),
                    'fallback_reasons': sorted({str(r.get('reason')) for r in fallback}), 'mismatched_fields': mism},
            'm1': {'switch': 'on', 'evidence': m1_ev},
            't1': {'switch': 'on' if t1_on else 'off', 'evidence': t1_ev, 't1_keys_logged': t1_lines},
            'decode_counts_logged': {k: v for k, v in sorted(keys.items())},
            'note': 'decode counters log only at counts 1, 2, 4, 8, ...; no line in a phase does not mean the path did not run',
            'failure': failure, 'unverified': unverified}


def classify(arm, integrity_ok, jit_free, paths):
    """reading_valid: integrity, JIT-free, no path failure. fuv_equivalent: also every FUV-required evidence in this phase."""
    valid = integrity_ok and jit_free and not paths['failure']
    if arm == 'lc-no-t1':
        eq, why = False, 'separate configuration, not measured in FUV'
    elif not valid:
        eq, why = False, 'no valid reading'
    elif paths['unverified']:
        eq, why = False, 'unverified: ' + ', '.join(paths['unverified'])
    else:
        eq, why = True, None
    return {'reading_valid': valid, 'fuv_equivalent': eq, 'not_equivalent_reason': why}


def execute(a, out, engine):
    kv, env = ARMS[a.arm]
    os.environ.update(env)
    tails = None
    if kv == 'rabit_kv2':
        os.environ['VLLM_RABIT2_BP_STATS_FILE'] = str(out / 'bp-stats.jsonl')
        os.environ['VLLM_RABIT2_DECODE_OPT_STATS_FILE'] = str(out / 'opt-stats.jsonl')
        tails = (StatsTail(out / 'bp-stats.jsonl'), StatsTail(out / 'opt-stats.jsonl'))
    os.environ.setdefault('TRITON_CACHE_DIR', str(out / 'triton-cache'))
    sets, single = load_workload()
    from vllm import LLM, SamplingParams   # after the switches: the modules read them at import
    check_loaded(Path(engine['root']))
    n = 256 if a.concurrency == 64 else 128
    llm = LLM(model=a.model, tokenizer=a.model, kv_cache_dtype=kv, max_num_seqs=a.concurrency, **ENGINE)
    cache = llm.llm_engine.vllm_config.cache_config
    try:
        import pynvml as nv
    except Exception:
        nv = None
    handle, dev = resolve_nvml_device(nv) if nv is not None else (None, {'confirmed': False, 'reason': 'pynvml not installed'})
    res = {'plan': plan(a), 'engine_check': engine, 'nvml_device': dev, 'kv_pool_tokens': cache.num_gpu_blocks * cache.block_size,
           'phases': {}, 'passes': [], 'single': {}}

    def take(name, bp_required):
        """Lines written since the previous phase boundary belong to this phase only."""
        bp, op = (tails[0].take(), tails[1].take()) if tails else ([], [])
        p = phase_paths(a.arm, bp, op, bp_required)
        res['phases'][name] = p
        return p

    def gen(prompts, n_out=OUTPUT_TOKENS):
        return llm.generate([{'prompt_token_ids': p} for p in prompts], SamplingParams(temperature=0.0, max_tokens=n_out, ignore_eos=True),
                            use_tqdm=False)

    take('engine_start', False)
    gen(sets['shadow'][:n]); take('S', False)
    gen(sets['warmup']); take('W', False)
    for rep in (0, 1):
        name = 'M' if rep == 0 else 'M2'
        prompts = sets['measured'][:n]
        j0 = jit_files()
        with Sampler(nv, handle, dev.get('reason')) as s:
            t0 = time.perf_counter(); outs = gen(prompts); wall = time.perf_counter() - t0
        paths = take(name, a.concurrency == 64)
        integ, rows = check_outputs(prompts, outs, OUTPUT_TOKENS)
        jit = jit_files() - j0
        cls = classify(a.arm, integ['ok'], jit == 0, paths)
        rec = {'pass': name, 'jit_new_files': jit, 'integrity': integ, 'paths': paths, **cls, 'wall_s': wall,
               'card_after_mib': card_used_mib(nv, handle), **s.result()}
        if cls['reading_valid']:
            rec.update(req_per_s=n / wall, output_tok_per_s=n * OUTPUT_TOKENS / wall,
                       ttft_median_s=statistics.median(r['ttft_ms'] for r in rows) / 1000,
                       tpot_median_ms=statistics.median(r['tpot_ms'] for r in rows), in_flight=in_flight(rows))
        res['passes'].append(rec)
        if jit == 0:
            break
    used = next((p for p in res['passes'] if p['jit_new_files'] == 0), None)   # FUV: the first JIT-free pass is the one read
    res['reading'] = used if used is not None and used['reading_valid'] else None
    res['reading_status'] = ('JIT in both passes (no timing reading)' if used is None else
                             'valid' if used['reading_valid'] else 'pass %s not valid (diagnostics kept)' % used['pass'])
    if a.concurrency == 64:
        for L, ps in single.items():
            reps = []
            for k, p in enumerate(ps):
                j0 = jit_files()
                with Sampler(nv, handle, dev.get('reason')) as s:
                    t0 = time.perf_counter(); outs = gen([p], SINGLE_OUTPUT); wall = time.perf_counter() - t0
                paths = take('R%d_rep%d' % (L, k), SINGLE_BP_REQUIRED[L])   # this request's own evidence
                integ, rows = check_outputs([p], outs, SINGLE_OUTPUT)
                reps.append({'k': k, 'integrity': integ, 'jit_new_files': jit_files() - j0, 'wall_s': wall, 'paths': paths,
                             **(rows[0] if rows else {}), **s.result()})
            used = [r for r in reps[1:] if r['integrity']['ok'] and r['jit_new_files'] == 0]   # the reps in the medians
            agg = {'used_reps': [r['k'] for r in used],
                   'failure': sorted({'rep%d:%s' % (r['k'], f) for r in used for f in r['paths']['failure']}),
                   'unverified': sorted({'rep%d:%s' % (r['k'], u) for r in used for u in r['paths']['unverified']})}
            cls = classify(a.arm, len(used) >= 2, True, agg)
            nvp = [r['nvml_peak_mib'] for r in used if r.get('nvml_peak_mib') is not None]
            res['single'][L] = {'timed_valid_jit_free': len(used), 'reps': reps, 'paths': agg, **cls,
                                'ttft_ms': statistics.median(r['ttft_ms'] for r in used) if cls['reading_valid'] else None,
                                'tpot_ms': statistics.median(r['tpot_ms'] for r in used) if cls['reading_valid'] else None,
                                'nvml_peak_mib': max(nvp) if nvp else None, 'card_after_mib': card_used_mib(nv, handle)}
    (out / 'result.json').write_text(json.dumps(res, indent=1, default=str))
    brief = {'reading_status': res['reading_status'], 'nvml_device': dev, 'kv_pool_tokens': res['kv_pool_tokens'],
             'passes': [{k: p.get(k) for k in ('pass', 'jit_new_files', 'reading_valid', 'fuv_equivalent', 'not_equivalent_reason',
                                               'req_per_s', 'output_tok_per_s', 'ttft_median_s', 'tpot_median_ms', 'nvml_peak_mib')}
                        for p in res['passes']],
             'single': {L: {k: v.get(k) for k in ('reading_valid', 'fuv_equivalent', 'not_equivalent_reason', 'ttft_ms', 'tpot_ms')}
                        for L, v in res['single'].items()}}
    print(json.dumps(brief, indent=1, default=str))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', required=True, help='local model directory (pinned revision; see the release notes)')
    ap.add_argument('--arm', required=True, choices=sorted(ARMS))
    ap.add_argument('--concurrency', required=True, type=int, choices=(16, 32, 64))
    ap.add_argument('--output-dir', required=True, help='absolute path of a NEW directory outside the repository')
    ap.add_argument('--execute', action='store_true', help='run on the GPU (default: print the plan only)')
    a = ap.parse_args()
    out = Path(a.output_dir)
    pre = sorted(k for k in os.environ if k.startswith('VLLM_RABIT2_'))
    if pre:
        raise SystemExit('unset these first (the script sets the switches itself): %s' % pre)
    if not out.is_absolute() or out.exists() or REPO in out.resolve().parents:
        raise SystemExit('--output-dir must be an absolute, absent path outside the repository')
    load_workload()
    engine = verify_engine(engine_root()) if a.execute else None   # before the output directory or vLLM import
    print(json.dumps(plan(a), indent=1))
    if a.execute:
        out.mkdir(parents=True)
        execute(a, out, engine)


if __name__ == '__main__':
    main()
