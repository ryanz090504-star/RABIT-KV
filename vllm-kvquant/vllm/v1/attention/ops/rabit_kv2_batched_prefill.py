"""RABIT-KV2 non-initial chunked prefill: opt-in ``batched_v1`` candidate (BP1).

The reference path (``TritonAttentionImpl._forward_rabit_kv2``) evaluates a
non-initial prefill chunk token by token. For every chunk query it calls
``Rabit2CausalChunkPlan.apply_step`` and the full single-query decode
attention, which re-decodes every visible closed page. That is
O(queries x closed pages) page decodes and O(queries) kernel launches per
layer.

``batched_v1`` processes the whole chunk per layer in four steps:

1. Cache write. The chunk's future closed pages are written once with the
   production vectorized writer (Stage4D2, already used for initial prefill),
   into the same scheduler-owned blocks the reference chunk plan uses.
2. History decode. Every closed page visible to the last chunk query is
   decoded ONCE into an FP32 [tokens, kv_heads, head_dim] scratch buffer,
   using the reference closed-page decode expressions verbatim.
3. Closed-region attention. One block-causal FP32 attention launch: query i
   attends to closed tokens [0, 32 * C(i)), where C(i) is exactly the
   reference's visible closed-page count after ``apply_step(i)``. Dots use
   ``input_precision="ieee"`` (FP32 FMA), so K/V/Q are not rounded.
4. Tail and merge. One launch, one program per (query, kv head). It rebuilds
   that query's exact open-page state (open K3 statistics with the original
   zero padding, META8g64 metadata of the open K min/scale and of the open V
   min/scale, BF16 rounding of the open values) and the exact BF16 recent
   tokens, then merges its partial with the closed-region partial.

Representation and visibility are identical to the reference for every
query: the same closed-page values, the same per-query open-page values and
the same recent tokens. What changes is FP32 accumulation order (online
softmax across pages instead of per-page partials plus a reduce). Outputs are
therefore NOT bitwise equal to the reference; this is a new candidate that
must be validated for quality before use. Persistent state is unchanged:
closed page bytes and the final sidecar state equal the reference's.

Selection: ``VLLM_RABIT2_PREFILL_IMPL`` = ``reference`` (default) |
``batched_v1``. Unset means the reference path, unchanged.

Path accounting (measurement runs only): when ``VLLM_RABIT2_BP_STATS_FILE``
names a file, every call of ``rabit2_batched_prefill_forward`` appends one
JSON line (wall time, pid, chunk length, heads, initial state, ``active`` or
the fallback reason). No device synchronisation; unset = nothing is written.
"""

from __future__ import annotations

import json
import os
import time

import torch

import vllm.v1.attention.ops.rabit_kv2 as _r
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

PREFILL_IMPL_ENV = "VLLM_RABIT2_PREFILL_IMPL"
PREFILL_IMPLS = ("reference", "batched_v1")
CLOSED_BLOCK_M = 64
CLOSED_BLOCK_N = 32

_rabit2_u8pair_to_bf16_f32 = _r._rabit2_u8pair_to_bf16_f32
_rabit2_round_even_nonneg = _r._rabit2_stage4d3_4_round_even_nonneg
_LOGGED: set[str] = set()


def rabit2_prefill_impl() -> str:
    """Selected non-initial prefill implementation; ``reference`` unless set."""
    raw = os.environ.get(PREFILL_IMPL_ENV, "reference").strip().lower()
    impl = raw or "reference"
    if impl not in PREFILL_IMPLS:
        raise ValueError(f"{PREFILL_IMPL_ENV}={impl!r} is not one of {PREFILL_IMPLS}")
    stage3c = os.environ.get("VLLM_RABIT2_STAGE3C_IMPL", "").strip().lower()
    if impl != "reference" and stage3c not in ("", "reference"):
        raise ValueError(
            f"{PREFILL_IMPL_ENV}={impl!r} cannot be combined with "
            f"VLLM_RABIT2_STAGE3C_IMPL={stage3c!r}"
        )
    return impl


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


STATS_FILE_ENV = "VLLM_RABIT2_BP_STATS_FILE"


def _record(**rec) -> None:
    """One JSON line per call when STATS_FILE_ENV is set (path accounting)."""
    path = os.environ.get(STATS_FILE_ENV)
    if not path:
        return
    rec.update(t=time.time(), pid=os.getpid())
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(rec, sort_keys=True) + "\n").encode())
    finally:
        os.close(fd)


def rabit2_bp_visible_closed_pages(
    init_closed: int, init_open: int, init_recent: int, residual: int, i: int
) -> int:
    """Closed pages visible to chunk query ``i`` (= reference after apply_step(i))."""
    aged = max(0, init_recent + i + 1 - residual)
    return init_closed + (init_open + aged) // _r.RABIT2_GROUP_SIZE


@triton.jit
def _rabit2_bp_dequant_pages_kernel(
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
def _rabit2_bp_closed_attention_kernel(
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
):
    pid_m = tl.program_id(0)
    qh = tl.program_id(1)
    kvh = qh // (NUM_Q_HEADS // NUM_KV_HEADS)

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < n_q
    d = tl.arange(0, HEAD_SIZE)

    # Visible closed tokens per query = reference closed_pages after apply_step.
    aged = tl.maximum(init_recent + rows + 1 - RESIDUAL, 0)
    limit = (init_closed + (init_open + aged) // PAGE) * PAGE
    limit = tl.where(rmask, limit, 0)
    max_limit = tl.max(limit, axis=0)

    q = tl.load(
        q_ptr + (rows[:, None] * NUM_Q_HEADS + qh) * HEAD_SIZE + d[None, :],
        mask=rmask[:, None],
        other=0.0,
    ).to(tl.float32)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_SIZE), dtype=tl.float32)

    for start in range(0, max_limit, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        cmask = cols < max_limit
        kv_off = (cols[:, None] * NUM_KV_HEADS + kvh) * HEAD_SIZE + d[None, :]
        k = tl.load(k_ptr + kv_off, mask=cmask[:, None], other=0.0)
        v = tl.load(v_ptr + kv_off, mask=cmask[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k), input_precision="ieee") * softmax_scale
        visible = cols[None, :] < limit[:, None]
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_ref)
        p = tl.where(visible, tl.exp(s - m_ref[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        m_i = m_new

    seg = rows * NUM_Q_HEADS + qh
    tl.store(m_out_ptr + seg, m_i, mask=rmask)
    tl.store(l_out_ptr + seg, l_i, mask=rmask)
    tl.store(acc_out_ptr + seg[:, None] * HEAD_SIZE + d[None, :], acc, mask=rmask[:, None])


@triton.jit
def _rabit2_bp_tail_merge_kernel(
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


def _unsupported_reason(runtime, q_seq, k_seq, out_rows) -> str | None:
    n, q_heads, d = (int(x) for x in q_seq.shape)
    kv_heads = int(runtime.num_kv_heads)
    if n <= 1:
        return "q_len<=1"
    # BP1 implements the original RABIT-KV (9d4e3be) open-K zero padding and
    # META8 K minima only; the QSP-R01 C-tree variants are not covered.
    for env in ("VLLM_RABIT2_EXCLUDE_OPEN_K_PADDING", "VLLM_RABIT2_KMIN_BF16"):
        if os.environ.get(env, "0") not in ("", "0"):
            return "variant:" + env
    if getattr(getattr(runtime, "layout", None), "k_min_bf16", False):
        return "variant:k_min_bf16"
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


def rabit2_batched_prefill_forward(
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
) -> bool:
    """Process one non-initial chunk with ``batched_v1``.

    Returns False without touching any state when unsupported; the caller then
    runs the reference path. ``debug`` (tests only) receives intermediates.
    """
    reason = _unsupported_reason(runtime, q_seq, k_seq, out_rows)
    if reason is not None:
        _log_once("fallback:" + reason, "RABIT2_BATCHED_PREFILL_FALLBACK reason=%s", reason)
        _record(active=False, reason=reason, n=int(q_seq.shape[0]))
        return False

    n, q_heads, d = (int(x) for x in q_seq.shape)
    kv_heads = int(runtime.num_kv_heads)
    if softmax_scale is None:
        softmax_scale = d ** -0.5
    softmax_scale = float(softmax_scale)
    device = q_seq.device
    residual = int(runtime.residual_tokens)
    page = int(runtime.block_size)
    layout = runtime.layout

    # 1. Plan arrays + vectorized write of every future closed page (the
    #    reference constructor's fields; only the page writer differs).
    plan = object.__new__(_r.Rabit2CausalChunkPlan)
    _r._rabit2_stage4d2_chunkplan_init(
        plan, runtime, k_seq, v_seq, kv_cache, block_table_row
    )
    c0, o0, r0 = plan.init_closed, plan.init_open_len, plan.init_recent_len
    final_closed = rabit2_bp_visible_closed_pages(c0, o0, r0, residual, n - 1)

    # 2. Decode every closed page visible to the last query, once.
    hist = final_closed * page
    k_hist = torch.empty((max(hist, 1), kv_heads, d), dtype=torch.float32, device=device)
    v_hist = torch.empty_like(k_hist)
    k_primary = layout.num_kv_heads * layout.head_size_k
    v_groups = layout.head_size_v // _r.RABIT2_GROUP_SIZE
    v_primary = layout.block_size * layout.num_kv_heads * v_groups
    if final_closed:
        _rabit2_bp_dequant_pages_kernel[(final_closed, kv_heads)](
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
        )

    # 3. Block-causal closed-region attention for all chunk queries.
    q = q_seq.contiguous()
    closed_m = torch.empty((n, q_heads), dtype=torch.float32, device=device)
    closed_l = torch.empty_like(closed_m)
    closed_acc = torch.empty((n, q_heads, d), dtype=torch.float32, device=device)
    _rabit2_bp_closed_attention_kernel[(triton.cdiv(n, CLOSED_BLOCK_M), q_heads)](
        q,
        k_hist,
        v_hist,
        closed_m,
        closed_l,
        closed_acc,
        n,
        c0,
        o0,
        r0,
        softmax_scale,
        RESIDUAL=residual,
        PAGE=page,
        NUM_Q_HEADS=q_heads,
        NUM_KV_HEADS=kv_heads,
        HEAD_SIZE=d,
        BLOCK_M=CLOSED_BLOCK_M,
        BLOCK_N=CLOSED_BLOCK_N,
        num_warps=4,
    )

    # 4. Per-query exact tail + merge, written straight into the output rows.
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
    _rabit2_bp_tail_merge_kernel[(n, kv_heads)](
        q,
        all_k,
        all_vp,
        all_vmn,
        all_vsc,
        plan.combined_recent_k,
        plan.combined_recent_v,
        closed_m,
        closed_l,
        closed_acc,
        out_rows,
        tail_m,
        tail_l,
        tail_acc,
        o0,
        r0,
        softmax_scale,
        RESIDUAL=residual,
        PAGE=page,
        NUM_Q_HEADS=q_heads,
        NUM_KV_HEADS=kv_heads,
        HEAD_SIZE=d,
        K_META_PER_HEAD=d // 64,
        V_PACKED_DIM=_r.rabit2_packed_dim(layout.head_size_v, 2),
        V_GROUPS=v_groups,
        V_META_GROUPS_MAX=v_meta_groups_max,
        STORE_TAIL=store_tail,
        num_warps=4,
    )

    # 5. Final sidecar state = the reference state after the last token.
    plan._last_step = n - 2
    plan.apply_step(n - 1)
    if int(runtime.closed_pages) != final_closed:
        raise RuntimeError("RABIT-2 batched_v1 closed-page schedule diverged")

    if debug is not None:
        debug.update(
            init=(c0, o0, r0),
            final_closed=final_closed,
            k_hist=k_hist[:hist],
            v_hist=v_hist[:hist],
            closed_m=closed_m,
            closed_l=closed_l,
            closed_acc=closed_acc,
            tail_m=tail_m,
            tail_l=tail_l,
            tail_acc=tail_acc,
        )
    _log_once("active", "RABIT2_BATCHED_PREFILL_ACTIVE impl=batched_v1")
    _record(active=True, n=n, q_heads=q_heads, kv_heads=kv_heads, head_size=d,
            init=[c0, o0, r0], final_closed=final_closed)
    return True
