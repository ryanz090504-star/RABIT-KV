"""RABIT-KV2 non-initial chunked prefill: opt-in ``batched_v2`` candidate (BP2, BP2-PAD revision).

BP2-PAD (2026-12-14): the QSP-R01 C-tree variants no longer fall back.
  ``VLLM_RABIT2_EXCLUDE_OPEN_K_PADDING=1`` (open-page K statistics over the real rows only) and the K-min BF16 page
  layout (``VLLM_RABIT2_KMIN_BF16=1``) are read exactly where the reference path reads them
  (``rabit_kv2._EXCLUDE_OPEN_K_PADDING``, ``runtime.layout.k_min_bf16``) and passed to two kernels generated from
  BP1's (``_rabit2_bp2_dequant_pages_kernel``, ``_rabit2_bp2_tail_merge_kernel``; see bp2-pad/tools/make_bp2_pad.py).
  With both switches off BP2 launches BP1's original kernels, i.e. the code of the BP2 version used in BP2-GA / BP2-Q /
  DIAG-D1. The path-accounting line carries ``variant`` = the two switches.

BP2 keeps BP1's (``rabit_kv2_batched_prefill``, unchanged) structure and exact
representation: Stage4D2 page write, one closed-page decode into a scratch
buffer, one block-causal closed-region attention, BP1's exact per-query tail +
merge kernel, final ``apply_step``. It replaces only the closed-region attention:

* BP1 launches one program per (64 queries, query head). Each program re-reads
  K/V of its KV head (7x redundant for Qwen GQA 7) and the FP32 FMA dot product
  compiled for sm_90 to 32 registers + 6,048 B stack per thread (3,149 spill
  stores / 5,032 spill loads per inner tile in SASS, no tensor-core use).
* BP2 packs the GQA query heads of one KV head into the M dimension (rows =
  query-major x head), so each K/V tile is read once per KV head, and uses a
  launch configuration that compiles without spills.

Dot precision (``VLLM_RABIT2_BP2_DOT``):
  ``ieee`` (default)  FP32 FMA, BLOCK_N 32: per-row arithmetic identical to BP1.
  ``tf32x3``          3xTF32 tensor-core emulation of FP32 products. CHANGES numerics.
  ``bf16``            K/V history and P rounded to BF16, BF16 tensor cores, FP32
                      accumulation. CHANGES numerics (closed K/V no longer FP32).
  ``bf16x3``          BP2-TC: 3xBF16 tensor-core emulation of FP32 products (FP32 operands). CHANGES numerics.
  ``bf16x6``          BP2-TC: 6xBF16 tensor-core emulation of FP32 products (FP32 operands). CHANGES numerics.
Every mode other than ``ieee`` is a separate numerical candidate: it needs its
own numerical and quality validation before any use.

Selection: ``VLLM_RABIT2_PREFILL_IMPL`` = ``reference`` (default) |
``batched_v1`` (BP1) | ``batched_v2`` (BP2). Unset = reference, unchanged.

Accounting: ``VLLM_RABIT2_BP_STATS_FILE`` as BP1 (one JSON line per call, with
``impl`` and ``dot``). Profiling: ``VLLM_RABIT2_BP_PROFILE=1`` adds CUDA-event
stage times (ms) to that line and synchronizes once per call; profiling runs
only, never in formal latency measurements.
"""

from __future__ import annotations

import os

import torch

import vllm.v1.attention.ops.rabit_kv2 as _r
import vllm.v1.attention.ops.rabit_kv2_batched_prefill as _bp1
from vllm.triton_utils import tl, triton

_rabit2_u8pair_to_bf16_f32 = _r._rabit2_u8pair_to_bf16_f32           # BP2-PAD: helpers of the generated kernels
_rabit2_round_even_nonneg = _r._rabit2_stage4d3_4_round_even_nonneg

PREFILL_IMPL_ENV = _bp1.PREFILL_IMPL_ENV
PREFILL_IMPLS_V2 = ("reference", "batched_v1", "batched_v2")
DOT_ENV = "VLLM_RABIT2_BP2_DOT"
DOTS = ("ieee", "tf32x3", "bf16", "bf16x3", "bf16x6")
PROFILE_ENV = "VLLM_RABIT2_BP_PROFILE"
CFG_ENV = "VLLM_RABIT2_BP2_CFG"   # profiling only: "BLOCK_M,BLOCK_N,num_warps,num_stages" overrides CLOSED_CFG[dot]

# Closed-attention launch configuration per dot mode: BLOCK_M rows (query x head),
# BLOCK_N keys, warps, pipeline stages. Chosen by analysis/compile_stats.py
# (sm_90, no stack / spills); see BP2-PLAN.md.
CLOSED_CFG = {
    # ieee keeps BP1's BLOCK_N=32 key tile (same online-softmax schedule per row); 64 B stack.
    "ieee": dict(BLOCK_M=32, BLOCK_N=32, num_warps=8, num_stages=1),
    # tf32x3 / bf16 use Hopper wgmma; shared memory 128 KiB / 48 KiB (< 227 KiB per CTA).
    "tf32x3": dict(BLOCK_M=64, BLOCK_N=32, num_warps=8, num_stages=2),
    "bf16": dict(BLOCK_M=64, BLOCK_N=64, num_warps=8, num_stages=2),
    # BP2-TC r1: FP32 operand tiles as tf32x3 (start value; C5 tunes on the GPU).
    "bf16x3": dict(BLOCK_M=64, BLOCK_N=32, num_warps=8, num_stages=2),
    "bf16x6": dict(BLOCK_M=64, BLOCK_N=32, num_warps=8, num_stages=2),
}


def rabit2_prefill_impl_v2() -> str:
    """``reference`` | ``batched_v1`` | ``batched_v2`` (same env and rules as BP1's selector)."""
    raw = os.environ.get(PREFILL_IMPL_ENV, "reference").strip().lower()
    impl = raw or "reference"
    if impl not in PREFILL_IMPLS_V2:
        raise ValueError(f"{PREFILL_IMPL_ENV}={impl!r} is not one of {PREFILL_IMPLS_V2}")
    stage3c = os.environ.get("VLLM_RABIT2_STAGE3C_IMPL", "").strip().lower()
    if impl != "reference" and stage3c not in ("", "reference"):
        raise ValueError(
            f"{PREFILL_IMPL_ENV}={impl!r} cannot be combined with "
            f"VLLM_RABIT2_STAGE3C_IMPL={stage3c!r}"
        )
    return impl


def rabit2_bp2_closed_cfg(dot: str) -> dict:
    """CLOSED_CFG[dot], or the CFG_ENV override (profiling runs only; recorded in the stats line)."""
    raw = os.environ.get(CFG_ENV, "").strip()
    if not raw:
        return dict(CLOSED_CFG[dot])
    bm, bn, w, st = (int(x) for x in raw.split(","))
    for x in (bm, bn):
        if x < 16 or x & (x - 1):
            raise ValueError(f"{CFG_ENV}={raw!r}: BLOCK_M/BLOCK_N must be powers of two >= 16")
    return dict(BLOCK_M=bm, BLOCK_N=bn, num_warps=w, num_stages=st)


def rabit2_bp2_dot() -> str:
    raw = os.environ.get(DOT_ENV, "ieee").strip().lower() or "ieee"
    if raw not in DOTS:
        raise ValueError(f"{DOT_ENV}={raw!r} is not one of {DOTS}")
    return raw


@triton.jit
def _rabit2_bp2_closed_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    m_out_ptr,
    l_out_ptr,
    acc_out_ptr,
    n_q,
    init_closed,
    init_open,
    init_recent,
    softmax_scale,
    RESIDUAL: tl.constexpr,
    PAGE: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DOT: tl.constexpr,
):
    """One program per (BLOCK_M // GQA queries x all GQA heads, KV head)."""
    pid_m = tl.program_id(0)
    kvh = tl.program_id(1)
    GQA: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    QPB: tl.constexpr = BLOCK_M // GQA

    r = tl.arange(0, BLOCK_M)
    rows = pid_m * QPB + r // GQA                 # chunk query index
    qh = kvh * GQA + r % GQA                      # query head
    rmask = (r < QPB * GQA) & (rows < n_q)
    d = tl.arange(0, HEAD_SIZE)

    # Visible closed tokens per query = reference closed_pages after apply_step (as BP1).
    aged = tl.maximum(init_recent + rows + 1 - RESIDUAL, 0)
    limit = (init_closed + (init_open + aged) // PAGE) * PAGE
    limit = tl.where(rmask, limit, 0)
    max_limit = tl.max(limit, axis=0)

    seg = rows * NUM_Q_HEADS + qh
    q = tl.load(q_ptr + seg[:, None] * HEAD_SIZE + d[None, :], mask=rmask[:, None], other=0.0)
    if DOT == "bf16":
        q = q.to(tl.bfloat16)
    else:
        q = q.to(tl.float32)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_SIZE), dtype=tl.float32)

    for start in range(0, max_limit, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        cmask = cols < max_limit
        kv_off = (cols[:, None] * NUM_KV_HEADS + kvh) * HEAD_SIZE + d[None, :]
        k = tl.load(k_ptr + kv_off, mask=cmask[:, None], other=0.0)
        v = tl.load(v_ptr + kv_off, mask=cmask[:, None], other=0.0)

        if DOT == "bf16":
            s = tl.dot(q, tl.trans(k)) * softmax_scale
        else:
            s = tl.dot(q, tl.trans(k), input_precision=DOT) * softmax_scale
        visible = cols[None, :] < limit[:, None]
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_ref)
        p = tl.where(visible, tl.exp(s - m_ref[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if DOT == "bf16":
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        else:
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision=DOT)
        m_i = m_new

    tl.store(m_out_ptr + seg, m_i, mask=rmask)
    tl.store(l_out_ptr + seg, l_i, mask=rmask)
    tl.store(acc_out_ptr + seg[:, None] * HEAD_SIZE + d[None, :], acc, mask=rmask[:, None])


class _Prof:
    """CUDA-event stage timer; inert unless PROFILE_ENV=1 and the tensors are on CUDA."""

    def __init__(self, device):
        self.on = os.environ.get(PROFILE_ENV) == "1" and getattr(device, "type", "") == "cuda"
        self.marks = []
        if self.on:
            self.mark("start")

    def mark(self, name):
        if self.on:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.marks.append((name, e))

    def result(self):
        if not self.on:
            return None
        torch.cuda.synchronize()
        out = {}
        for (_, a), (name, b) in zip(self.marks, self.marks[1:]):
            out[name] = round(a.elapsed_time(b), 4)
        out["total"] = round(self.marks[0][1].elapsed_time(self.marks[-1][1]), 4)
        return out


@triton.jit
def _rabit2_bp2_dequant_pages_kernel(
    cache_ptr,
    block_table_ptr,
    k_out_ptr,
    v_out_ptr,
    PAGE_BYTES: tl.constexpr,
    K_PAYLOAD_OFFSET: tl.constexpr,
    V_PAYLOAD_OFFSET: tl.constexpr,
    K_MIN_OFFSET: tl.constexpr,
    K_SCALE_OFFSET: tl.constexpr,
    V_MIN_OFFSET: tl.constexpr,
    V_SCALE_OFFSET: tl.constexpr,
    K_PRIMARY_COUNT: tl.constexpr,
    K_META_GROUPS: tl.constexpr,
    V_PRIMARY_COUNT: tl.constexpr,
    V_META_GROUPS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    K_PACKED_DIM: tl.constexpr,
    V_PACKED_DIM: tl.constexpr,
    V_GROUPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    K_MIN_BF16: tl.constexpr,
):
    logical_page = tl.program_id(0)
    kvh = tl.program_id(1)
    physical_page = tl.load(block_table_ptr + logical_page).to(tl.int64)
    page = cache_ptr + physical_page * PAGE_BYTES

    t = tl.arange(0, 32)
    d = tl.arange(0, BLOCK_D)
    dmask = d < HEAD_SIZE

    # --- BEGIN VERBATIM _rabit2_closed_page_partial_kernel DECODE ---
    k_bit = d * 3
    k_byte = k_bit // 8
    k_shift = k_bit % 8
    k_row = (t[:, None] * NUM_KV_HEADS + kvh) * K_PACKED_DIM
    k_lo = tl.load(
        page + K_PAYLOAD_OFFSET + k_row + k_byte[None, :],
        mask=dmask[None, :], other=0,
    ).to(tl.int32)
    k_hi = tl.load(
        page + K_PAYLOAD_OFFSET + k_row + k_byte[None, :] + 1,
        mask=dmask[None, :] & ((k_byte[None, :] + 1) < K_PACKED_DIM), other=0,
    ).to(tl.int32)
    k_code = ((k_lo | (k_hi << 8)) >> k_shift[None, :]) & 7

    k_idx = kvh * HEAD_SIZE + d
    k_mg = k_idx // 64

    if K_MIN_BF16:
        # BP2-PAD: QSP-R01 C2 layout, one little-endian BF16 minimum per (kv_head, channel)
        # (= the reference _rabit2_closed_page_partial_kernel K_MIN_BF16 branch).
        k_min = _rabit2_u8pair_to_bf16_f32(page, K_MIN_OFFSET + k_idx * 2, dmask)
    else:
        kmin_code = tl.load(page + K_MIN_OFFSET + k_idx, mask=dmask, other=0).to(tl.float32)
        kmin_secmin_off = K_MIN_OFFSET + K_PRIMARY_COUNT + k_mg * 2
        kmin_secscale_off = K_MIN_OFFSET + K_PRIMARY_COUNT + K_META_GROUPS * 2 + k_mg * 2
        kmin_secmin = _rabit2_u8pair_to_bf16_f32(page, kmin_secmin_off, dmask)
        kmin_secscale = _rabit2_u8pair_to_bf16_f32(page, kmin_secscale_off, dmask)
        k_min = kmin_code * kmin_secscale + kmin_secmin

    kscale_code = tl.load(page + K_SCALE_OFFSET + k_idx, mask=dmask, other=0).to(tl.float32)
    kscale_secmin_off = K_SCALE_OFFSET + K_PRIMARY_COUNT + k_mg * 2
    kscale_secscale_off = K_SCALE_OFFSET + K_PRIMARY_COUNT + K_META_GROUPS * 2 + k_mg * 2
    kscale_secmin = _rabit2_u8pair_to_bf16_f32(page, kscale_secmin_off, dmask)
    kscale_secscale = _rabit2_u8pair_to_bf16_f32(page, kscale_secscale_off, dmask)
    k_scale = kscale_code * kscale_secscale + kscale_secmin

    kval = k_code.to(tl.float32) * k_scale[None, :] + k_min[None, :]

    v_byte = d // 4
    v_shift = (d % 4) * 2
    v_row = (t[:, None] * NUM_KV_HEADS + kvh) * V_PACKED_DIM
    vb = tl.load(
        page + V_PAYLOAD_OFFSET + v_row + v_byte[None, :],
        mask=dmask[None, :], other=0,
    ).to(tl.int32)
    v_code = (vb >> v_shift[None, :]) & 3
    vg = d // 32
    v_idx = (t[:, None] * NUM_KV_HEADS + kvh) * V_GROUPS + vg[None, :]
    v_mg = v_idx // 64

    vmin_code = tl.load(page + V_MIN_OFFSET + v_idx, mask=dmask[None, :], other=0).to(tl.float32)
    vmin_secmin_off = V_MIN_OFFSET + V_PRIMARY_COUNT + v_mg * 2
    vmin_secscale_off = V_MIN_OFFSET + V_PRIMARY_COUNT + V_META_GROUPS * 2 + v_mg * 2
    vmin_secmin = _rabit2_u8pair_to_bf16_f32(page, vmin_secmin_off, dmask[None, :])
    vmin_secscale = _rabit2_u8pair_to_bf16_f32(page, vmin_secscale_off, dmask[None, :])
    v_min = vmin_code * vmin_secscale + vmin_secmin

    vscale_code = tl.load(page + V_SCALE_OFFSET + v_idx, mask=dmask[None, :], other=0).to(tl.float32)
    vscale_secmin_off = V_SCALE_OFFSET + V_PRIMARY_COUNT + v_mg * 2
    vscale_secscale_off = V_SCALE_OFFSET + V_PRIMARY_COUNT + V_META_GROUPS * 2 + v_mg * 2
    vscale_secmin = _rabit2_u8pair_to_bf16_f32(page, vscale_secmin_off, dmask[None, :])
    vscale_secscale = _rabit2_u8pair_to_bf16_f32(page, vscale_secscale_off, dmask[None, :])
    v_scale = vscale_code * vscale_secscale + vscale_secmin
    vval = v_code.to(tl.float32) * v_scale + v_min
    # --- END VERBATIM DECODE ---

    out = ((logical_page * 32 + t[:, None]) * NUM_KV_HEADS + kvh) * HEAD_SIZE + d[None, :]
    tl.store(k_out_ptr + out, kval, mask=dmask[None, :])
    tl.store(v_out_ptr + out, vval, mask=dmask[None, :])


@triton.jit
def _rabit2_bp2_tail_merge_kernel(
    q_ptr,
    all_k_ptr,
    all_vp_ptr,
    all_vmn_ptr,
    all_vsc_ptr,
    recent_k_ptr,
    recent_v_ptr,
    closed_m_ptr,
    closed_l_ptr,
    closed_acc_ptr,
    out_ptr,
    tail_m_ptr,
    tail_l_ptr,
    tail_acc_ptr,
    init_open,
    init_recent,
    softmax_scale,
    RESIDUAL: tl.constexpr,
    PAGE: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    K_META_PER_HEAD: tl.constexpr,
    V_PACKED_DIM: tl.constexpr,
    V_GROUPS: tl.constexpr,
    V_META_GROUPS_MAX: tl.constexpr,
    STORE_TAIL: tl.constexpr,
    EXCLUDE_PADDING: tl.constexpr,
    KMIN_EXACT: tl.constexpr,
):
    i = tl.program_id(0)
    kvh = tl.program_id(1)
    GQA: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS

    # Exact reference sidecar state after apply_step(i) (plan coordinates).
    aged = tl.maximum(init_recent + i + 1 - RESIDUAL, 0)
    open_total = init_open + aged
    open_start = (open_total // PAGE) * PAGE
    open_len = open_total - open_start
    recent_start = aged
    recent_len = init_recent + i + 1 - aged

    t = tl.arange(0, 64)
    d = tl.arange(0, HEAD_SIZE)
    open_mask = t < open_len
    ridx = t - open_len
    recent_mask = (t >= open_len) & (ridx < recent_len)
    valid = open_mask | recent_mask

    # Open K3 statistics: _rabit2_stage4d3_4_k_stats_codes_kernel semantics
    # (32 rows, rows past open_len read as zero = the original zero padding).
    t32 = tl.arange(0, 32)
    xk32 = tl.load(
        all_k_ptr + ((open_start + t32[:, None]) * NUM_KV_HEADS + kvh) * HEAD_SIZE + d[None, :],
        mask=(t32 < open_len)[:, None],
        other=0.0,
    ).to(tl.float32)
    if EXCLUDE_PADDING:
        # BP2-PAD: VLLM_RABIT2_EXCLUDE_OPEN_K_PADDING=1 -> rows past open_len = the last real key
        # (= _rabit2_stage4d3_4_k_stats_codes_kernel EXCLUDE_PADDING). open_len == 0 uses the recent-only
        # path below; the load is masked then (no out-of-range row).
        last = tl.load(
            all_k_ptr + ((open_start + tl.maximum(open_len - 1, 0)) * NUM_KV_HEADS + kvh) * HEAD_SIZE + d,
            mask=(d < HEAD_SIZE) & (open_len > 0),
            other=0.0,
        ).to(tl.float32)
        xk32 = tl.where((t32 < open_len)[:, None], xk32, last[None, :])
    k_qmin = tl.min(xk32, axis=0)
    k_qmax = tl.max(xk32, axis=0)
    k_step = (k_qmax - k_qmin) / 7.0
    k_step = tl.where(tl.abs(k_step) < 1.0e-8, 1.0, k_step)

    xk = tl.load(
        all_k_ptr + ((open_start + t[:, None]) * NUM_KV_HEADS + kvh) * HEAD_SIZE + d[None, :],
        mask=open_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    kcode = tl.div_rn(xk - k_qmin[None, :], k_step[None, :])
    kcode = _rabit2_round_even_nonneg(kcode)
    kcode = tl.maximum(0.0, tl.minimum(7.0, kcode)).to(tl.uint8).to(tl.float32)

    # META8g64 of the open K min / step (_rabit2_stage4d3_4_meta64_kernel);
    # 64-value groups lie inside one head because HEAD_SIZE % 64 == 0.
    if KMIN_EXACT:
        # BP2-PAD: QSP-R01 C2 -> the open-group minima kept as BF16 (fast_prep copies the FP32 minima to BF16;
        # the Stage4B1 tail kernel's KMIN_EXACT branch reads them back).
        kmin = k_qmin.to(tl.bfloat16).to(tl.float32)
    else:
        kmin2 = tl.reshape(k_qmin, (K_META_PER_HEAD, 64))
        kmm_lo = tl.min(kmin2, axis=1)
        kmm_hi = tl.max(kmin2, axis=1)
        kmm_scale = (kmm_hi - kmm_lo) / 255.0
        kmm_scale = tl.where(tl.abs(kmm_scale) < 1.0e-12, 1.0, kmm_scale)
        kmin_c = _rabit2_round_even_nonneg(tl.div_rn(kmin2 - kmm_lo[:, None], kmm_scale[:, None]))
        kmin_c = tl.maximum(0.0, tl.minimum(255.0, kmin_c)).to(tl.uint8).to(tl.float32)
        kmin_secmin = kmm_lo.to(tl.bfloat16).to(tl.float32)
        kmin_secscale = kmm_scale.to(tl.bfloat16).to(tl.float32)
        kmin = tl.reshape(kmin_c * kmin_secscale[:, None] + kmin_secmin[:, None], (HEAD_SIZE,))

    ksc2 = tl.reshape(k_step, (K_META_PER_HEAD, 64))
    ksm_lo = tl.min(ksc2, axis=1)
    ksm_hi = tl.max(ksc2, axis=1)
    ksm_scale = (ksm_hi - ksm_lo) / 255.0
    ksm_scale = tl.where(tl.abs(ksm_scale) < 1.0e-12, 1.0, ksm_scale)
    kscale_c = _rabit2_round_even_nonneg(tl.div_rn(ksc2 - ksm_lo[:, None], ksm_scale[:, None]))
    kscale_c = tl.maximum(0.0, tl.minimum(255.0, kscale_c)).to(tl.uint8).to(tl.float32)
    kscale_secmin = ksm_lo.to(tl.bfloat16).to(tl.float32)
    kscale_secscale = ksm_scale.to(tl.bfloat16).to(tl.float32)
    kscale = tl.reshape(kscale_c * kscale_secscale[:, None] + kscale_secmin[:, None], (HEAD_SIZE,))

    kopen = (kcode * kscale[None, :] + kmin[None, :]).to(tl.bfloat16).to(tl.float32)

    # META8g64 of the open V min / scale arrays [open_len, heads, V_GROUPS]:
    # flat groups of 64, last group padded by repeating the last value.
    n_values = open_len * NUM_KV_HEADS * V_GROUPS
    flat_base = open_start * NUM_KV_HEADS * V_GROUPS
    gi = tl.arange(0, V_META_GROUPS_MAX)
    j = tl.arange(0, 64)
    gidx = gi[:, None] * 64 + j[None, :]
    gvalid = (gi[:, None] * 64 < n_values) & (n_values > 0)
    gsafe = tl.maximum(tl.minimum(gidx, n_values - 1), 0)
    vmn_tab = tl.load(all_vmn_ptr + flat_base + gsafe, mask=gvalid, other=0.0)
    vsc_tab = tl.load(all_vsc_ptr + flat_base + gsafe, mask=gvalid, other=0.0)
    vmn_lo = tl.min(vmn_tab, axis=1)
    vmn_hi = tl.max(vmn_tab, axis=1)
    vmn_scale = (vmn_hi - vmn_lo) / 255.0
    vmn_scale = tl.where(tl.abs(vmn_scale) < 1.0e-12, 1.0, vmn_scale)
    vsc_lo = tl.min(vsc_tab, axis=1)
    vsc_hi = tl.max(vsc_tab, axis=1)
    vsc_scale = (vsc_hi - vsc_lo) / 255.0
    vsc_scale = tl.where(tl.abs(vsc_scale) < 1.0e-12, 1.0, vsc_scale)

    g = tl.arange(0, V_GROUPS)
    vidx = (t[:, None] * NUM_KV_HEADS + kvh) * V_GROUPS + g[None, :]  # [64, G]
    vmg = vidx // 64
    tg_mask = open_mask[:, None]
    sel = vmg[:, :, None] == gi[None, None, :]  # [64, G, NG]
    ninf = float("-inf")
    s_mn_lo = tl.max(tl.where(sel, vmn_lo[None, None, :], ninf), axis=2)
    s_mn_sc = tl.max(tl.where(sel, vmn_scale[None, None, :], ninf), axis=2)
    s_sc_lo = tl.max(tl.where(sel, vsc_lo[None, None, :], ninf), axis=2)
    s_sc_sc = tl.max(tl.where(sel, vsc_scale[None, None, :], ninf), axis=2)

    x_mn = tl.load(all_vmn_ptr + flat_base + vidx, mask=tg_mask, other=0.0)
    x_sc = tl.load(all_vsc_ptr + flat_base + vidx, mask=tg_mask, other=0.0)
    s_mn_lo = tl.where(tg_mask, s_mn_lo, 0.0)
    s_mn_sc = tl.where(tg_mask, s_mn_sc, 1.0)
    s_sc_lo = tl.where(tg_mask, s_sc_lo, 0.0)
    s_sc_sc = tl.where(tg_mask, s_sc_sc, 1.0)
    vmin_c = _rabit2_round_even_nonneg(tl.div_rn(x_mn - s_mn_lo, s_mn_sc))
    vmin_c = tl.maximum(0.0, tl.minimum(255.0, vmin_c)).to(tl.uint8).to(tl.float32)
    vscale_c = _rabit2_round_even_nonneg(tl.div_rn(x_sc - s_sc_lo, s_sc_sc))
    vscale_c = tl.maximum(0.0, tl.minimum(255.0, vscale_c)).to(tl.uint8).to(tl.float32)
    vmin_tg = vmin_c * s_mn_sc.to(tl.bfloat16).to(tl.float32) + s_mn_lo.to(tl.bfloat16).to(tl.float32)
    vscale_tg = vscale_c * s_sc_sc.to(tl.bfloat16).to(tl.float32) + s_sc_lo.to(tl.bfloat16).to(tl.float32)

    # Open V2 payload, expanded per channel via [64, G, 32] -> [64, HEAD_SIZE].
    jj = tl.arange(0, 32)
    dd = g[None, :, None] * 32 + jj[None, None, :]  # [1, G, 32]
    vb = tl.load(
        all_vp_ptr + ((open_start + t[:, None, None]) * NUM_KV_HEADS + kvh) * V_PACKED_DIM + dd // 4,
        mask=open_mask[:, None, None],
        other=0,
    ).to(tl.int32)
    vcode = ((vb >> ((dd % 4) * 2)) & 3).to(tl.float32)
    vopen3 = (vcode * vscale_tg[:, :, None] + vmin_tg[:, :, None]).to(tl.bfloat16).to(tl.float32)
    vopen = tl.reshape(vopen3, (64, HEAD_SIZE))

    rbase = ((recent_start + ridx[:, None]) * NUM_KV_HEADS + kvh) * HEAD_SIZE + d[None, :]
    rk = tl.load(recent_k_ptr + rbase, mask=recent_mask[:, None], other=0.0).to(tl.float32)
    rv = tl.load(recent_v_ptr + rbase, mask=recent_mask[:, None], other=0.0).to(tl.float32)

    kval = tl.where(open_mask[:, None], kopen, rk)
    vval = tl.where(open_mask[:, None], vopen, rv)

    # Without open tokens the reference runs _rabit2_tail_partial_kernel with
    # BLOCK_T=4 over the recent tokens; mirror that shape for that case.
    t4 = tl.arange(0, 4)
    t4mask = t4 < recent_len
    r4base = ((recent_start + t4[:, None]) * NUM_KV_HEADS + kvh) * HEAD_SIZE + d[None, :]
    rk4 = tl.load(recent_k_ptr + r4base, mask=t4mask[:, None], other=0.0).to(tl.float32)
    rv4 = tl.load(recent_v_ptr + r4base, mask=t4mask[:, None], other=0.0).to(tl.float32)
    recent_only = open_len == 0

    for r in tl.static_range(GQA):
        qh = kvh * GQA + r
        q = tl.load(q_ptr + (i * NUM_Q_HEADS + qh) * HEAD_SIZE + d).to(tl.float32)
        scores = tl.sum(kval * q[None, :], axis=1) * softmax_scale
        scores = tl.where(valid, scores, float("-inf"))
        m = tl.max(scores, axis=0)
        p = tl.where(valid, tl.exp(scores - m), 0.0)
        l = tl.sum(p, axis=0)
        acc = tl.sum(p[:, None] * vval, axis=0)

        scores4 = tl.sum(rk4 * q[None, :], axis=1) * softmax_scale
        scores4 = tl.where(t4mask, scores4, float("-inf"))
        m4 = tl.max(scores4, axis=0)
        p4 = tl.where(t4mask, tl.exp(scores4 - m4), 0.0)
        l4 = tl.sum(p4, axis=0)
        acc4 = tl.sum(p4[:, None] * rv4, axis=0)
        m = tl.where(recent_only, m4, m)
        l = tl.where(recent_only, l4, l)
        acc = tl.where(recent_only, acc4, acc)

        seg = i * NUM_Q_HEADS + qh
        if STORE_TAIL:
            tl.store(tail_m_ptr + seg, m)
            tl.store(tail_l_ptr + seg, l)
            tl.store(tail_acc_ptr + seg * HEAD_SIZE + d, acc)

        # Two-segment version of _rabit2_reduce_partials_kernel.
        cm = tl.load(closed_m_ptr + seg)
        cl = tl.load(closed_l_ptr + seg)
        cacc = tl.load(closed_acc_ptr + seg * HEAD_SIZE + d)
        gm = tl.maximum(cm, m)
        wc = tl.exp(cm - gm)
        wt = tl.exp(m - gm)
        denom = wc * cl + wt * l
        out = (cacc * wc + acc * wt) / denom
        tl.store(out_ptr + seg * HEAD_SIZE + d, out)


def rabit2_bp2_variant(runtime) -> dict:
    """BP2-PAD: the C-tree switches, read where the reference path reads them (absent in trees without them -> off)."""
    return dict(exclude_open_k_padding=bool(getattr(_r, "_EXCLUDE_OPEN_K_PADDING", False)),
                k_min_bf16=bool(getattr(getattr(runtime, "layout", None), "k_min_bf16", False)))


def _bp2_unsupported_reason(runtime, q_seq, k_seq, out_rows) -> str | None:
    """BP1's rules (_rabit2_batched_prefill._unsupported_reason) without its two variant rules, which BP2-PAD implements.
    tests (bp2-pad/tests) check that it equals BP1's function on every non-variant case."""
    n, q_heads, d = (int(x) for x in q_seq.shape)
    kv_heads = int(runtime.num_kv_heads)
    if n <= 1:
        return "q_len<=1"
    if not (q_seq.is_cuda and k_seq.is_cuda):
        return "not_cuda"
    if q_seq.dtype != torch.bfloat16 or out_rows.dtype != torch.bfloat16:
        return "dtype"
    if int(runtime.block_size) != 32 or int(_r.RABIT2_GROUP_SIZE) != 32:
        return "block_size"
    if int(_r.RABIT2_METADATA_GROUP_SIZE) != 64:
        return "meta_group"
    if int(runtime.residual_tokens) != 4:
        return "residual"
    if d != int(runtime.head_size_k) or d != int(runtime.head_size_v):
        return "head_size"
    if d not in (64, 128, 256):
        return "head_size_pow2_mult64"
    if q_heads % kv_heads:
        return "gqa"
    if not out_rows.is_contiguous():
        return "out_layout"
    return None


def rabit2_batched_prefill_v2_forward(
    runtime: "_r.Rabit2SingleSequenceRuntime",
    q_seq: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    out_rows: torch.Tensor,
    softmax_scale: float | None,
    *,
    debug: dict | None = None,
    dot: str | None = None,
    closed_kernel: str = "bp2",
) -> bool:
    """Process one non-initial chunk with ``batched_v2``.

    Returns False without touching any state when unsupported (BP1's rules); the
    caller then runs the reference path. ``closed_kernel="bp1"`` (profiling and
    tests only) runs BP1's closed-attention kernel inside the same forward.
    """
    reason = _bp2_unsupported_reason(runtime, q_seq, k_seq, out_rows)
    dot = dot or rabit2_bp2_dot()
    variant = rabit2_bp2_variant(runtime)
    if reason is not None:
        _bp1._log_once("bp2-fallback:" + reason, "RABIT2_BATCHED_PREFILL_V2_FALLBACK reason=%s", reason)
        _bp1._record(impl="batched_v2", dot=dot, active=False, reason=reason, n=int(q_seq.shape[0]), variant=variant)
        return False
    if closed_kernel not in ("bp2", "bp1") or (closed_kernel == "bp1" and dot != "ieee"):
        raise ValueError(f"closed_kernel={closed_kernel!r} with dot={dot!r} is not supported")

    n, q_heads, d = (int(x) for x in q_seq.shape)
    kv_heads = int(runtime.num_kv_heads)
    if softmax_scale is None:
        softmax_scale = d ** -0.5
    softmax_scale = float(softmax_scale)
    device = q_seq.device
    residual = int(runtime.residual_tokens)
    page = int(runtime.block_size)
    layout = runtime.layout
    prof = _Prof(device)

    # 1. Plan arrays + Stage4D2 write of every future closed page (as BP1).
    plan = object.__new__(_r.Rabit2CausalChunkPlan)
    _r._rabit2_stage4d2_chunkplan_init(plan, runtime, k_seq, v_seq, kv_cache, block_table_row)
    c0, o0, r0 = plan.init_closed, plan.init_open_len, plan.init_recent_len
    final_closed = _bp1.rabit2_bp_visible_closed_pages(c0, o0, r0, residual, n - 1)
    prof.mark("plan_write")

    # 2. Decode every visible closed page once (BP1 kernel, FP32 values); BF16 copy for dot=bf16.
    hist = final_closed * page
    k_hist = torch.empty((max(hist, 1), kv_heads, d), dtype=torch.float32, device=device)
    v_hist = torch.empty_like(k_hist)
    k_primary = layout.num_kv_heads * layout.head_size_k
    v_groups = layout.head_size_v // _r.RABIT2_GROUP_SIZE
    v_primary = layout.block_size * layout.num_kv_heads * v_groups
    dequant = _bp1._rabit2_bp_dequant_pages_kernel                # BP2-PAD: BP1's kernel unless K-min BF16
    dq_extra = {}
    if variant["k_min_bf16"]:
        dequant, dq_extra = _rabit2_bp2_dequant_pages_kernel, dict(K_MIN_BF16=True)
    if final_closed:
        dequant[(final_closed, kv_heads)](
            kv_cache,
            block_table_row,
            k_hist,
            v_hist,
            PAGE_BYTES=layout.page_bytes,
            K_PAYLOAD_OFFSET=layout.k_payload_offset,
            V_PAYLOAD_OFFSET=layout.v_payload_offset,
            K_MIN_OFFSET=layout.k_min_offset,
            K_SCALE_OFFSET=layout.k_scale_offset,
            V_MIN_OFFSET=layout.v_min_offset,
            V_SCALE_OFFSET=layout.v_scale_offset,
            K_PRIMARY_COUNT=k_primary,
            K_META_GROUPS=k_primary // _r.RABIT2_METADATA_GROUP_SIZE,
            V_PRIMARY_COUNT=v_primary,
            V_META_GROUPS=v_primary // _r.RABIT2_METADATA_GROUP_SIZE,
            NUM_KV_HEADS=kv_heads,
            HEAD_SIZE=d,
            K_PACKED_DIM=_r.rabit2_packed_dim(d, 3),
            V_PACKED_DIM=_r.rabit2_packed_dim(layout.head_size_v, 2),
            V_GROUPS=v_groups,
            BLOCK_D=triton.next_power_of_2(d),
            num_warps=4,
            **dq_extra,
        )
    if dot == "bf16":
        k_att, v_att = k_hist.to(torch.bfloat16), v_hist.to(torch.bfloat16)
    else:
        k_att, v_att = k_hist, v_hist
    prof.mark("dequant")

    # 3. Closed-region attention.
    q = q_seq.contiguous()
    closed_m = torch.empty((n, q_heads), dtype=torch.float32, device=device)
    closed_l = torch.empty_like(closed_m)
    closed_acc = torch.empty((n, q_heads, d), dtype=torch.float32, device=device)
    if closed_kernel == "bp1":
        _bp1._rabit2_bp_closed_attention_kernel[(triton.cdiv(n, _bp1.CLOSED_BLOCK_M), q_heads)](
            q, k_att, v_att, closed_m, closed_l, closed_acc, n, c0, o0, r0, softmax_scale,
            RESIDUAL=residual, PAGE=page, NUM_Q_HEADS=q_heads, NUM_KV_HEADS=kv_heads, HEAD_SIZE=d,
            BLOCK_M=_bp1.CLOSED_BLOCK_M, BLOCK_N=_bp1.CLOSED_BLOCK_N, num_warps=4,
        )
    else:
        cfg = rabit2_bp2_closed_cfg(dot)
        gqa = q_heads // kv_heads
        if cfg["BLOCK_M"] < gqa:
            raise ValueError("BP2 closed attention needs BLOCK_M >= GQA group size")
        qpb = cfg["BLOCK_M"] // gqa
        _rabit2_bp2_closed_attention_kernel[(triton.cdiv(n, qpb), kv_heads)](
            q, k_att, v_att, closed_m, closed_l, closed_acc, n, c0, o0, r0, softmax_scale,
            RESIDUAL=residual, PAGE=page, NUM_Q_HEADS=q_heads, NUM_KV_HEADS=kv_heads, HEAD_SIZE=d,
            BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], DOT=dot,
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
        )
    prof.mark("closed_attention")
    del k_att, v_att

    # 4. Exact per-query tail + merge (BP1 kernel; BP2-PAD's generated copy when a variant is on).
    def _nonempty(x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.numel() == 0:
            return torch.zeros((1, *x.shape[1:]), dtype=x.dtype, device=device)
        return x

    all_k = _nonempty(plan.all_k)
    all_vp = _nonempty(plan.all_vp)
    all_vmn = _nonempty(plan.all_vmn)
    all_vsc = _nonempty(plan.all_vsc)
    store_tail = debug is not None
    if store_tail:
        tail_m = torch.empty_like(closed_m)
        tail_l = torch.empty_like(closed_m)
        tail_acc = torch.empty_like(closed_acc)
    else:
        tail_m = tail_l = closed_m
        tail_acc = closed_acc
    v_meta_groups_max = triton.next_power_of_2(
        triton.cdiv(page * kv_heads * v_groups, _r.RABIT2_METADATA_GROUP_SIZE)
    )
    tail = _bp1._rabit2_bp_tail_merge_kernel                      # BP2-PAD: BP1's kernel unless a variant is on
    tail_extra = {}
    if variant["exclude_open_k_padding"] or variant["k_min_bf16"]:
        tail = _rabit2_bp2_tail_merge_kernel
        tail_extra = dict(EXCLUDE_PADDING=variant["exclude_open_k_padding"], KMIN_EXACT=variant["k_min_bf16"])
    tail[(n, kv_heads)](
        q, all_k, all_vp, all_vmn, all_vsc, plan.combined_recent_k, plan.combined_recent_v,
        closed_m, closed_l, closed_acc, out_rows, tail_m, tail_l, tail_acc, o0, r0, softmax_scale,
        RESIDUAL=residual, PAGE=page, NUM_Q_HEADS=q_heads, NUM_KV_HEADS=kv_heads, HEAD_SIZE=d,
        K_META_PER_HEAD=d // 64, V_PACKED_DIM=_r.rabit2_packed_dim(layout.head_size_v, 2),
        V_GROUPS=v_groups, V_META_GROUPS_MAX=v_meta_groups_max, STORE_TAIL=store_tail, num_warps=4,
        **tail_extra,
    )
    prof.mark("tail_merge")

    # 5. Final sidecar state = the reference state after the last token.
    plan._last_step = n - 2
    plan.apply_step(n - 1)
    if int(runtime.closed_pages) != final_closed:
        raise RuntimeError("RABIT-2 batched_v2 closed-page schedule diverged")
    prof.mark("apply_step")

    if debug is not None:
        debug.update(
            variant=variant,
            init=(c0, o0, r0), final_closed=final_closed, k_hist=k_hist[:hist], v_hist=v_hist[:hist],
            closed_m=closed_m, closed_l=closed_l, closed_acc=closed_acc,
            tail_m=tail_m, tail_l=tail_l, tail_acc=tail_acc,
        )
    vtag = "pad%d-kmin%d" % (variant["exclude_open_k_padding"], variant["k_min_bf16"])
    _bp1._log_once("bp2-active:" + dot + ":" + vtag, "RABIT2_BATCHED_PREFILL_ACTIVE impl=batched_v2 dot=%s variant=%s", dot, vtag)
    rec = dict(impl="batched_v2", dot=dot, active=True, n=n, q_heads=q_heads, kv_heads=kv_heads, head_size=d,
               init=[c0, o0, r0], final_closed=final_closed, variant=variant)
    stages = prof.result()
    if stages is not None:
        rec.update(closed_kernel=closed_kernel, stage_ms=stages)
    if os.environ.get(CFG_ENV):
        rec.update(cfg_override=os.environ[CFG_ENV])
    if debug is not None and stages is not None:
        debug["stage_ms"] = stages
    _bp1._record(**rec)
    return True


def compile_stat_jobs(geometries=(("qwen", 28, 4), ("llama", 32, 8))):
    """(label, kernel, arg types, constexprs, num_warps, num_stages) for analysis/compile_stats.py (BP2-TC: both served
    geometries, label bp2.closed_attention.<dot>.<geometry>)."""
    t = dict(q_ptr='*bf16', k_ptr='*fp32', v_ptr='*fp32', m_out_ptr='*fp32', l_out_ptr='*fp32', acc_out_ptr='*fp32',
             n_q='i32', init_closed='i32', init_open='i32', init_recent='i32', softmax_scale='fp32')
    jobs = []
    for geo, qh, kvh in geometries:
        for dot, cfg in CLOSED_CFG.items():
            tt = dict(t)
            if dot == "bf16":
                tt.update(k_ptr='*bf16', v_ptr='*bf16')
            c = dict(RESIDUAL=4, PAGE=32, NUM_Q_HEADS=qh, NUM_KV_HEADS=kvh, HEAD_SIZE=128,
                     BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], DOT=dot)
            jobs.append(("bp2.closed_attention." + dot + "." + geo, _rabit2_bp2_closed_attention_kernel, tt, c,
                         cfg["num_warps"], cfg["num_stages"]))
    return jobs
