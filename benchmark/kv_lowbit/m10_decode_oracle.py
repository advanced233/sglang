"""M10 pre-check: how much INT4 decode time is per-element dequantization.

Times copies of the INT4 decode Stage 1 kernel that differ only in how K and V
reach the Tensor Cores, on m3_kernel_diag's shape (6 x 16k context, 32 / 8
heads, head_dim 128; CUDA graph replay, cold L2 via do_bench's buffer flush):

  base       the production Stage 1 body: magic-number nibble unpack to fp16,
             fp16 split dots (must match decode_attention_fwd_int4 bit for bit)
  k_i8       Q quantized to int8 per (request, head) in the prologue, K nibbles
             unpacked to int8 with integer PTX, QK^T on int8 Tensor Cores
             (the proposed method; numerically valid)
  k_i8_cast  k_i8 with Triton shift/mask instead of PTX for the unpack
  k_i8_raw   packed K bytes fed to the int8 dot without unpacking: a lower
             bound on time for any K-side scheme (numerically meaningless)
  v_i8       P quantized to int8, V nibbles unpacked to int8, PV on int8
             Tensor Cores (SageAttention-style P quantization; approximate)
  kv_i8      k_i8 + v_i8
  kv_i8_raw  both sides raw: the dequantization-free floor

Stage 2 (split merge + fused inverse RHT) is the production kernel throughout.

Subcommands:
  run     bench every variant x tile, profile --ncu-variants, write summary.md
  bench   bench only (in-process)
  launch  run one variant once between cudaProfilerStart/Stop, for ncu
  report  rebuild summary.md from --out

Example:
  python benchmark/kv_lowbit/m10_decode_oracle.py run --out "$OUT/oracle"
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_kernel_diag as m3d  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from sglang.kernels.ops.attention.decode_attention_int4 import (  # noqa: E402
    _unpack_hi_u4_to_f16,
    _unpack_lo_u4_to_f16,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# (K mode, V mode) per variant; see the module docstring.
VARIANTS = {
    "base": ("fp16", "fp16"),
    "k_i8": ("i8", "fp16"),
    "k_i8_cast": ("i8_cast", "fp16"),
    "k_i8_raw": ("i8_raw", "fp16"),
    "v_i8": ("fp16", "i8"),
    "kv_i8": ("i8", "i8"),
    "kv_i8_raw": ("i8_raw", "i8_raw"),
}
# (BLOCK_N, num_stages); 256x2 is the production default for head_dim 128.
DEFAULT_TILE = (256, 2)
TILES = ((256, 2), (128, 2), (128, 3))
STAGE1_KERNEL = "_oracle_stage1_int4"


# ----------------------------------------------------------------------------
# Kernel (a trimmed copy of decode_attention_int4._fwd_grouped_kernel_stage1_int4
# for the fused-RHT, CUDA, no-logit-cap path)
# ----------------------------------------------------------------------------


@triton.jit
def _unpack_lo_u4_to_i8(packed, MODE: tl.constexpr):
    if MODE == "i8_cast":
        return (packed & 0xF).to(tl.int8)
    else:
        return tl.inline_asm_elementwise(
            asm="and.b32 $0, $1, 0x0f0f0f0f;",
            constraints="=r,r",
            args=[packed],
            dtype=tl.int8,
            is_pure=True,
            pack=4,
        )


@triton.jit
def _unpack_hi_u4_to_i8(packed, MODE: tl.constexpr):
    if MODE == "i8_cast":
        return ((packed >> 4) & 0xF).to(tl.int8)
    else:
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 t;
            shr.u32 t, $1, 4;
            and.b32 $0, t, 0x0f0f0f0f;
            }
            """,
            constraints="=r,r",
            args=[packed],
            dtype=tl.int8,
            is_pure=True,
            pack=4,
        )


@triton.jit
def _round_to_i8(x):
    return tl.where(x >= 0, tl.floor(x + 0.5), tl.ceil(x - 0.5)).to(tl.int8)


@triton.jit
def _oracle_stage1_int4(
    Q,
    K_Buffer,
    V_Buffer,
    K_Scale,
    V_Scale,
    M_Even_K,
    M_Odd_K,
    sm_scale_rot,
    kv_indptr,
    kv_indices,
    Att_Out,
    Att_Lse,
    num_kv_splits,
    stride_qbs: tl.int64,
    stride_qh: tl.int64,
    stride_buf_kbs: tl.int64,
    stride_buf_kh: tl.int64,
    stride_buf_vbs: tl.int64,
    stride_buf_vh: tl.int64,
    stride_ks_bs: tl.int64,
    stride_vs_bs: tl.int64,
    stride_mid_ob: tl.int64,
    stride_mid_oh: tl.int64,
    stride_mid_os: tl.int64,
    stride_lse_b: tl.int64,
    stride_lse_h: tl.int64,
    kv_group_num: tl.constexpr,
    q_head_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_PACKED_DK: tl.constexpr,
    BLOCK_PACKED_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    PACKED_LK: tl.constexpr,
    PACKED_LV: tl.constexpr,
    INV_SQRT_RHT_K: tl.constexpr,
    CONVERT: tl.constexpr,
    K_MODE: tl.constexpr,
    V_MODE: tl.constexpr,
):
    cur_batch = tl.program_id(0).to(tl.int64)
    cur_head_id = tl.program_id(1)
    split_kv_id = tl.program_id(2)
    cur_kv_head = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    if BLOCK_H < kv_group_num:
        VALID_BLOCK_H: tl.constexpr = BLOCK_H
    else:
        VALID_BLOCK_H: tl.constexpr = kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < (cur_head_id + 1) * VALID_BLOCK_H
    mask_h = mask_h & (cur_head < q_head_num)

    offs_pk = tl.arange(0, BLOCK_PACKED_DK)
    offs_pv = tl.arange(0, BLOCK_PACKED_DV)
    mask_pk = offs_pk < PACKED_LK
    mask_pv = offs_pv < PACKED_LV

    kv_start = tl.load(kv_indptr + cur_batch)
    seq_len = tl.load(kv_indptr + cur_batch + 1) - kv_start
    kv_splits = tl.load(num_kv_splits + cur_batch)
    kv_len_per_split = tl.cdiv(tl.cdiv(seq_len, kv_splits), MIN_BLOCK_KV) * MIN_BLOCK_KV
    split_start = kv_len_per_split * split_kv_id
    split_end = tl.minimum(split_start + kv_len_per_split, seq_len)

    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_even = tl.zeros([BLOCK_H, BLOCK_PACKED_DV], dtype=tl.float32)
    acc_odd = tl.zeros([BLOCK_H, BLOCK_PACKED_DV], dtype=tl.float32)

    if split_end > split_start:
        q_base = Q + cur_batch * stride_qbs + cur_head[:, None] * stride_qh
        offs_d = tl.arange(0, BLOCK_DMODEL)
        q_raw = tl.load(q_base + offs_d[None, :], mask=mask_h[:, None], other=0.0)
        m_even = tl.load(
            M_Even_K + offs_d[:, None] * BLOCK_PACKED_DK + offs_pk[None, :]
        )
        q_even = (tl.dot(q_raw, m_even, out_dtype=tl.float32) * INV_SQRT_RHT_K).to(
            tl.float16
        )
        m_odd = tl.load(M_Odd_K + offs_d[:, None] * BLOCK_PACKED_DK + offs_pk[None, :])
        q_odd = (tl.dot(q_raw, m_odd, out_dtype=tl.float32) * INV_SQRT_RHT_K).to(
            tl.float16
        )

        if K_MODE == "fp16":
            q_sum = tl.sum(q_even.to(tl.float32), axis=1) + tl.sum(
                q_odd.to(tl.float32), axis=1
            )
        else:
            # One symmetric int8 scale per (request, head) row of rotated Q.
            qe = q_even.to(tl.float32)
            qo = q_odd.to(tl.float32)
            q_amax = tl.maximum(tl.max(tl.abs(qe), axis=1), tl.max(tl.abs(qo), axis=1))
            q_qscale = tl.maximum(q_amax, 1e-30) / 127.0
            q_even_i8 = _round_to_i8(qe / q_qscale[:, None])
            q_odd_i8 = _round_to_i8(qo / q_qscale[:, None])
            # Zero-point term from the int8 operands so it cancels exactly.
            q_sum = tl.sum(q_even_i8.to(tl.float32), axis=1) + tl.sum(
                q_odd_i8.to(tl.float32), axis=1
            )

        base_k = cur_kv_head * stride_buf_kh + offs_pk[None, :]
        base_v = cur_kv_head * stride_buf_vh + offs_pv[None, :]

        for start_n in tl.range(split_start, split_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < split_end
            kv_loc = tl.load(kv_indices + kv_start + offs_n, mask=mask_n, other=0).to(
                tl.int64
            )

            k_packed = tl.load(
                K_Buffer + kv_loc[:, None] * stride_buf_kbs + base_k,
                mask=mask_n[:, None] & mask_pk[None, :],
                other=0,
            )
            ks_raw = tl.load(
                K_Scale + kv_loc * stride_ks_bs + cur_kv_head,
                mask=mask_n,
                other=0.0,
            )
            ks_bits = ks_raw.to(tl.int32, bitcast=True)
            k_zp = (ks_bits & 0xF).to(tl.float32)
            k_scale = (ks_bits & -16).to(tl.float32, bitcast=True)

            if K_MODE == "fp16":
                qk = tl.dot(q_even, tl.trans(_unpack_lo_u4_to_f16(k_packed, CONVERT)))
                qk = tl.dot(
                    q_odd,
                    tl.trans(_unpack_hi_u4_to_f16(k_packed, CONVERT)),
                    acc=qk,
                )
                qk = (qk - q_sum[:, None] * k_zp[None, :]) * (k_scale * sm_scale_rot)[
                    None, :
                ]
            else:
                if K_MODE == "i8_raw":
                    qk_i = tl.dot(
                        q_even_i8, tl.trans(k_packed.to(tl.int8, bitcast=True))
                    )
                else:
                    qk_i = tl.dot(
                        q_even_i8, tl.trans(_unpack_lo_u4_to_i8(k_packed, K_MODE))
                    )
                    qk_i = tl.dot(
                        q_odd_i8,
                        tl.trans(_unpack_hi_u4_to_i8(k_packed, K_MODE)),
                        acc=qk_i,
                    )
                qk = (qk_i.to(tl.float32) - q_sum[:, None] * k_zp[None, :]) * (
                    q_qscale[:, None] * (k_scale * sm_scale_rot)[None, :]
                )
            qk = tl.where(mask_h[:, None] & mask_n[None, :], qk, float("-inf"))

            v_packed = tl.load(
                V_Buffer + kv_loc[:, None] * stride_buf_vbs + base_v,
                mask=mask_n[:, None] & mask_pv[None, :],
                other=0,
            )
            vs_raw = tl.load(
                V_Scale + kv_loc * stride_vs_bs + cur_kv_head,
                mask=mask_n,
                other=0.0,
            )
            vs_bits = vs_raw.to(tl.int32, bitcast=True)
            v_zp = (vs_bits & 0xF).to(tl.float32)
            v_scale = (vs_bits & -16).to(tl.float32, bitcast=True)

            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            v_scale_max = tl.maximum(tl.max(v_scale, 0), 1e-30)

            if V_MODE == "fp16":
                p_v = (p * (v_scale / v_scale_max)[None, :]).to(tl.float16)
                pv_zp_sum = tl.sum(p_v.to(tl.float32) * v_zp[None, :], axis=1)
                acc_even = (
                    acc_even * re_scale[:, None]
                    + (
                        tl.dot(p_v, _unpack_lo_u4_to_f16(v_packed, CONVERT))
                        - pv_zp_sum[:, None]
                    )
                    * v_scale_max
                )
                acc_odd = (
                    acc_odd * re_scale[:, None]
                    + (
                        tl.dot(p_v, _unpack_hi_u4_to_f16(v_packed, CONVERT))
                        - pv_zp_sum[:, None]
                    )
                    * v_scale_max
                )
            else:
                # P * v_scale / v_scale_max lies in [0, 1]; 127 levels per tile.
                p_i8 = _round_to_i8(p * (v_scale * (127.0 / v_scale_max))[None, :])
                pv_zp_sum = tl.sum(p_i8.to(tl.float32) * v_zp[None, :], axis=1)
                if V_MODE == "i8_raw":
                    pv_lo = tl.dot(p_i8, v_packed.to(tl.int8, bitcast=True))
                    pv_hi = pv_lo
                else:
                    pv_lo = tl.dot(p_i8, _unpack_lo_u4_to_i8(v_packed, V_MODE))
                    pv_hi = tl.dot(p_i8, _unpack_hi_u4_to_i8(v_packed, V_MODE))
                v_deq = v_scale_max / 127.0
                acc_even = (
                    acc_even * re_scale[:, None]
                    + (pv_lo.to(tl.float32) - pv_zp_sum[:, None]) * v_deq
                )
                acc_odd = (
                    acc_odd * re_scale[:, None]
                    + (pv_hi.to(tl.float32) - pv_zp_sum[:, None]) * v_deq
                )

            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max

        o_even = acc_even / e_sum[:, None]
        o_odd = acc_odd / e_sum[:, None]
        out_base = (
            cur_batch * stride_mid_ob
            + cur_head[:, None] * stride_mid_oh
            + split_kv_id * stride_mid_os
        )
        tl.store(
            Att_Out + out_base + offs_pv[None, :],
            o_even,
            mask=mask_h[:, None] & mask_pv[None, :],
        )
        tl.store(
            Att_Out + out_base + PACKED_LV + offs_pv[None, :],
            o_odd,
            mask=mask_h[:, None] & mask_pv[None, :],
        )
        offs_lse = cur_batch * stride_lse_b + cur_head * stride_lse_h + split_kv_id
        tl.store(Att_Lse + offs_lse, e_max + tl.log(e_sum), mask=mask_h)


def oracle_decode_int4(
    *,
    q,
    k_buffer,
    v_buffer,
    k_scale_buffer,
    v_scale_buffer,
    o,
    kv_indptr,
    kv_indices,
    attn_logits,
    attn_lse,
    num_kv_splits,
    max_kv_splits,
    sm_scale,
    k_mode,
    v_mode,
    block_n,
    num_stages,
    num_warps=4,
):
    """Same launch as decode_attention_fwd_int4's fused-RHT path, oracle Stage 1."""
    from sglang.kernels.ops.attention.decode_attention import (
        _GROUPED_BLOCK_H,
        _MIN_BLOCK_KV,
        _grouped_head_tiles,
    )
    from sglang.kernels.ops.attention.decode_attention_int4 import (
        _STAGE2_BLOCK_H,
        _fwd_kernel_stage2_int4_rht,
    )
    from sglang.kernels.ops.kvcache.int4_per_token_head import (
        can_fuse_rht,
        get_rht_split_matrices,
        rht_block_size,
    )

    batch, head_num, lk = q.shape
    packed_lk, packed_lv = k_buffer.shape[-1], v_buffer.shape[-1]
    lv = 2 * packed_lv
    assert lk == 2 * packed_lk and can_fuse_rht(lk) and can_fuse_rht(lv)
    assert q.dtype in (torch.float16, torch.bfloat16)
    kv_group_num = head_num // k_buffer.shape[1]
    inv_sqrt_rht_k = 1.0 / math.sqrt(rht_block_size(lk))
    m_even_k, m_odd_k = get_rht_split_matrices(lk, q.dtype, q.device)

    grid = (batch, _grouped_head_tiles(head_num, kv_group_num), max_kv_splits)
    _oracle_stage1_int4[grid](
        q,
        k_buffer,
        v_buffer,
        k_scale_buffer,
        v_scale_buffer,
        m_even_k,
        m_odd_k,
        sm_scale * inv_sqrt_rht_k,
        kv_indptr,
        kv_indices,
        attn_logits,
        attn_lse,
        num_kv_splits,
        q.stride(0),
        q.stride(1),
        k_buffer.stride(0),
        k_buffer.stride(1),
        v_buffer.stride(0),
        v_buffer.stride(1),
        k_scale_buffer.stride(0),
        v_scale_buffer.stride(0),
        attn_logits.stride(0),
        attn_logits.stride(1),
        attn_logits.stride(2),
        attn_lse.stride(0),
        attn_lse.stride(1),
        kv_group_num=kv_group_num,
        q_head_num=head_num,
        BLOCK_DMODEL=triton.next_power_of_2(lk),
        BLOCK_PACKED_DK=max(16, triton.next_power_of_2(packed_lk)),
        BLOCK_PACKED_DV=max(16, triton.next_power_of_2(packed_lv)),
        BLOCK_N=block_n,
        BLOCK_H=_GROUPED_BLOCK_H,
        MIN_BLOCK_KV=_MIN_BLOCK_KV,
        PACKED_LK=packed_lk,
        PACKED_LV=packed_lv,
        INV_SQRT_RHT_K=inv_sqrt_rht_k,
        CONVERT="magic",
        K_MODE=k_mode,
        V_MODE=v_mode,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    m_even_v, m_odd_v = get_rht_split_matrices(lv, torch.float16, o.device)
    _fwd_kernel_stage2_int4_rht[(batch, triton.cdiv(head_num, _STAGE2_BLOCK_H))](
        attn_logits,
        attn_lse,
        o,
        m_even_v,
        m_odd_v,
        kv_indptr,
        num_kv_splits,
        None,
        attn_logits.stride(0),
        attn_logits.stride(1),
        attn_logits.stride(2),
        attn_lse.stride(0),
        attn_lse.stride(1),
        o.stride(0),
        o.stride(1),
        q_head_num=head_num,
        MAX_KV_SPLITS=max_kv_splits,
        MIN_BLOCK_KV=_MIN_BLOCK_KV,
        BLOCK_H=_STAGE2_BLOCK_H,
        BLOCK_DV=lv,
        PACKED_LV=packed_lv,
        INV_RHT_NORM_V=1.0 / lv,
        HAS_SINK=False,
        num_warps=4,
        num_stages=1,
    )


# ----------------------------------------------------------------------------
# Bench
# ----------------------------------------------------------------------------


def _shape(args):
    return m3d.Shape(
        batch=args.batch,
        seq_len=args.seq_len,
        num_q_heads=args.num_q_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
    )


def _int4_kv_bytes(shape):
    return 2 * (shape.head_dim // 2 + 4) * shape.num_kv_heads * shape.num_tokens


def _build_pool(*, shape, k, v):
    from sglang.kernels.ops.kvcache.int4_per_token_head import (
        store_int4_per_token_head_kv,
    )

    slots, heads, dev = shape.num_tokens + 1, shape.num_kv_heads, k.device
    pool = {
        "k_buffer": torch.zeros(
            slots, heads, shape.head_dim // 2, dtype=torch.uint8, device=dev
        ),
        "v_buffer": torch.zeros(
            slots, heads, shape.head_dim // 2, dtype=torch.uint8, device=dev
        ),
        "k_scale_buffer": torch.zeros(slots, heads, dtype=torch.float32, device=dev),
        "v_scale_buffer": torch.zeros(slots, heads, dtype=torch.float32, device=dev),
    }
    meta = m3d._sglang_decode_metadata(
        shape=shape, max_kv_splits=m3d.SGLANG_MAX_KV_SPLITS, device=dev
    )
    store_int4_per_token_head_kv(
        k=k,
        v=v,
        loc=meta["kv_indices"],
        k_cache=pool["k_buffer"],
        v_cache=pool["v_buffer"],
        k_scale=pool["k_scale_buffer"],
        v_scale=pool["v_scale_buffer"],
    )
    return pool, meta


def _make_op(*, variant, tile, shape, q, pool, meta, out):
    from sglang.kernels.ops.attention.decode_attention_int4 import (
        decode_attention_fwd_int4,
    )

    sm_scale = shape.head_dim**-0.5
    if variant == "production":

        def op():
            decode_attention_fwd_int4(q=q, o=out, sm_scale=sm_scale, **pool, **meta)

        return op
    k_mode, v_mode = VARIANTS[variant]
    block_n, num_stages = tile

    def op():
        oracle_decode_int4(
            q=q,
            o=out,
            sm_scale=sm_scale,
            k_mode=k_mode,
            v_mode=v_mode,
            block_n=block_n,
            num_stages=num_stages,
            **pool,
            **meta,
        )

    return op


def _bench_row(*, variant, tile, shape, q, pool, meta, ref, prod_out):
    row = {
        "variant": variant,
        "k_mode": VARIANTS.get(variant, ("-", "-"))[0],
        "v_mode": VARIANTS.get(variant, ("-", "-"))[1],
        "block_n": tile[0],
        "num_stages": tile[1],
        "kv_bytes": _int4_kv_bytes(shape),
    }
    try:
        out = torch.empty_like(q)
        op = _make_op(
            variant=variant, tile=tile, shape=shape, q=q, pool=pool, meta=meta, out=out
        )
        op()
        torch.cuda.synchronize()
        row.update(m3d._accuracy(out=out, ref=ref))
        if prod_out is not None:
            row["max_abs_diff_vs_production"] = (
                (out.float() - prod_out.float()).abs().max().item()
            )
        graph = m3d._capture(op)
        row["t_start"] = time.time()
        row.update(m3d._time_graph(graph))
        row["t_end"] = time.time()
        row["status"] = "ok"
    except Exception as e:  # one failing variant must not stop the others
        traceback.print_exc()
        row.update(status="failed", error=f"{type(e).__name__}: {e}"[:800])
    return row, (out if row.get("status") == "ok" else None)


def _env_info():
    commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "sglang_commit": commit,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def bench(args):
    args.out.mkdir(parents=True, exist_ok=True)
    env = _env_info()
    if args.expect_gpu not in env["device"]:
        raise SystemExit(f"device is {env['device']!r}, expected {args.expect_gpu!r}")
    (args.out / "env.json").write_text(json.dumps(env, indent=1))
    shape = _shape(args)
    q, k, v = m3d.make_inputs(shape)
    ref = m3d.reference_attention(q=q, k=k, v=v, shape=shape)
    pool, meta = _build_pool(shape=shape, k=k, v=v)
    del k, v
    torch.cuda.empty_cache()

    variants = [x for x in args.variants.split(",") if x]
    tiles = [_parse_tile(t) for t in args.tiles.split(",") if t]
    jobs = [("production", DEFAULT_TILE)]
    jobs += [(name, tile) for name in variants for tile in tiles]
    prod_out = None
    path = args.out / "bench.jsonl"
    path.unlink(missing_ok=True)
    for variant, tile in jobs:
        row, out = _bench_row(
            variant=variant,
            tile=tile,
            shape=shape,
            q=q,
            pool=pool,
            meta=meta,
            ref=ref,
            prod_out=prod_out,
        )
        if variant == "production":
            prod_out = out
        torch.cuda.synchronize()
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def launch(args):
    shape = _shape(args)
    q, k, v = m3d.make_inputs(shape)
    pool, meta = _build_pool(shape=shape, k=k, v=v)
    out = torch.empty_like(q)
    op = _make_op(
        variant=args.variant,
        tile=_parse_tile(args.tile),
        shape=shape,
        q=q,
        pool=pool,
        meta=meta,
        out=out,
    )
    op()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    op()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def _parse_tile(text):
    n, s = text.lower().split("x")
    return int(n), int(s)


def _shape_flags(args):
    flags = {
        "--batch": args.batch,
        "--seq-len": args.seq_len,
        "--num-q-heads": args.num_q_heads,
        "--num-kv-heads": args.num_kv_heads,
        "--head-dim": args.head_dim,
    }
    return [x for flag, value in flags.items() for x in (flag, str(value))]


def profile(args, *, variant):
    """ncu --set full (clocks locked to base, as in m3_kernel_diag) on one call."""
    ncu_dir = args.out / "ncu"
    ncu_dir.mkdir(parents=True, exist_ok=True)
    report = ncu_dir / f"{variant}.ncu-rep"
    tile = f"{DEFAULT_TILE[0]}x{DEFAULT_TILE[1]}"
    cmd = [
        args.ncu,
        "--profile-from-start",
        "off",
        "--set",
        "full",
        "-f",
        "-o",
        str(report.with_suffix("")),
        sys.executable,
        __file__,
        "launch",
        "--variant",
        variant,
        "--tile",
        tile,
        *_shape_flags(args),
    ]
    with open(ncu_dir / f"{variant}.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=log, timeout=1800).returncode
    if rc != 0 or not report.exists():
        print(f"ncu {variant}: exit code {rc}, see ncu/{variant}.log", flush=True)
        return
    units = ["--csv", "--print-units", "base"]
    m3d._ncu_export(
        ncu=args.ncu,
        report=report,
        extra=["--page", "details", *units],
        path=ncu_dir / f"{variant}_details.csv",
    )
    m3d._ncu_export(
        ncu=args.ncu,
        report=report,
        extra=["--page", "raw", *units],
        path=ncu_dir / f"{variant}_raw.csv",
    )
    stage1 = STAGE1_KERNEL if variant != "production" else "_fwd_grouped_kernel_stage1"
    m3d._ncu_export(
        ncu=args.ncu,
        report=report,
        extra=[
            "--page",
            "source",
            "--csv",
            "--print-source",
            "sass",
            "--kernel-name",
            f"regex:{stage1}",
        ],
        path=ncu_dir / f"{variant}_sass.csv",
    )
    # The .ncu-rep is large and not pushed; the CSV exports carry the tables.


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        __file__,
        "bench",
        "--out",
        str(args.out),
        "--variants",
        args.variants,
        "--tiles",
        args.tiles,
        "--expect-gpu",
        args.expect_gpu,
        *_shape_flags(args),
    ]
    with open(args.out / "bench.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=log).returncode
    if rc != 0:
        print(f"bench: exit code {rc}, see bench.log", flush=True)
    for variant in [x for x in args.ncu_variants.split(",") if x]:
        profile(args, variant=variant)
    write_report(args.out)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------


def _rows(out):
    path = out / "bench.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _fmt(x, spec):
    if x is None:
        return "-"
    return spec.format(x) if isinstance(x, (int, float)) else str(x)


def _gbps(row):
    t = row.get("time_us_median")
    return row["kv_bytes"] / (t * 1e-6) / 1e9 if t else None


def write_report(out, peak_gbps=m3d.DEFAULT_PEAK_GBPS):
    rows = _rows(out)
    ok = [r for r in rows if r.get("status") == "ok"]
    base_default = next(
        (
            r
            for r in ok
            if r["variant"] == "base"
            and (r["block_n"], r["num_stages"]) == DEFAULT_TILE
        ),
        None,
    )
    t_base = base_default["time_us_median"] if base_default else None
    env = {}
    if (out / "env.json").exists():
        env = json.loads((out / "env.json").read_text())
    lines = [
        "# M10 pre-check: INT4 decode dequantization oracle",
        "",
        f"- GPU {env.get('device', '?')}; torch {env.get('torch', '?')}, "
        f"triton {env.get('triton', '?')}; SGLang `{str(env.get('sglang_commit', '?'))[:12]}`",
        "- Shape: m3_kernel_diag default (6 seqs x 16384 tokens, 32/8 heads, head_dim 128), "
        "8 KV splits; CUDA graph replay, cold L2 (do_bench flush).",
        "- `production` calls decode_attention_fwd_int4; `base` is the trimmed copy and "
        "must show max |diff| = 0 against it.",
        "- `*_raw` variants are numerically meaningless time floors.",
        "",
        "## All runs",
        "",
        "| variant | K | V | tile | us (median) | GB/s | % of peak | vs base@256x2 "
        "| cos vs fp32 | rel err | max abs diff vs production | status |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        t = r.get("time_us_median")
        gbps = _gbps(r)
        lines.append(
            f"| {r['variant']} | {r['k_mode']} | {r['v_mode']} "
            f"| {r['block_n']}x{r['num_stages']} | {_fmt(t, '{:.1f}')} "
            f"| {_fmt(gbps, '{:.0f}')} "
            f"| {_fmt(gbps and 100 * gbps / peak_gbps, '{:.0f}%')} "
            f"| {_fmt(t and t_base and t_base / t, '{:.2f}x')} "
            f"| {_fmt(r.get('cos'), '{:.6f}')} | {_fmt(r.get('rel_err'), '{:.5f}')} "
            f"| {_fmt(r.get('max_abs_diff_vs_production'), '{:.3g}')} "
            f"| {r.get('status')}{': ' + r['error'][:120] if r.get('error') else ''} |"
        )

    best = {}
    for r in ok:
        if (
            r["variant"] not in best
            or r["time_us_median"] < best[r["variant"]]["time_us_median"]
        ):
            best[r["variant"]] = r
    lines += [
        "",
        "## Best tile per variant",
        "",
        "| variant | tile | us | vs base (best tile) |",
        "|---|---|---:|---:|",
    ]
    t_best_base = best["base"]["time_us_median"] if "base" in best else None
    for name, r in best.items():
        t = r["time_us_median"]
        lines.append(
            f"| {name} | {r['block_n']}x{r['num_stages']} | {t:.1f} "
            f"| {_fmt(t_best_base and t_best_base / t, '{:.2f}x')} |"
        )

    if t_best_base:

        def saved(name):
            if name not in best:
                return "-"
            return f"{100 * (1 - best[name]['time_us_median'] / t_best_base):.0f}%"

        lines += [
            "",
            "## Headroom (best tiles, share of base time removed)",
            "",
            f"- K side, proposed method (`k_i8`): {saved('k_i8')}; "
            f"PTX-free unpack (`k_i8_cast`): {saved('k_i8_cast')}",
            f"- K side, floor (`k_i8_raw`): {saved('k_i8_raw')}",
            f"- V side (`v_i8`): {saved('v_i8')}; both (`kv_i8`): {saved('kv_i8')}",
            f"- All dequantization removed (`kv_i8_raw`): {saved('kv_i8_raw')}",
        ]

    ncu_lines = _ncu_lines(out)
    if ncu_lines:
        lines += [
            "",
            "## Nsight Compute (one call, --set full, clocks locked to base)",
            "",
            *ncu_lines,
        ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _ncu_lines(out):
    ncu_dir = out / "ncu"
    if not ncu_dir.exists():
        return []
    kernel_lines = [
        "| variant | kernel | us | DRAM % | SM % | occupancy % | regs "
        "| top stalls (cycles per issue) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    mix_lines = [
        "",
        "| variant | Stage 1 warp instructions | top opcodes (share of executed) |",
        "|---|---:|---|",
    ]
    names = sorted(
        p.name.removesuffix("_details.csv") for p in ncu_dir.glob("*_details.csv")
    )
    for name in names:
        details = m3d._ncu_details(ncu_dir / f"{name}_details.csv")
        raw = m3d._ncu_raw(ncu_dir / f"{name}_raw.csv")
        for kid, k in details.items():
            x = raw.get(kid, {})
            stalls = ", ".join(f"{s} {v:.1f}" for s, v in x.get("stalls", {}).items())
            kernel_lines.append(
                f"| {name} | {k['name']} | {_fmt(k.get('duration'), '{:.1f}')} "
                f"| {_fmt(k.get('dram_pct'), '{:.0f}')} | {_fmt(k.get('sm_pct'), '{:.0f}')} "
                f"| {_fmt(k.get('occupancy_pct'), '{:.0f}')} | {_fmt(k.get('regs'), '{:.0f}')} "
                f"| {stalls} |"
            )
        mix = m3d._sass_mix(ncu_dir / f"{name}_sass.csv")
        if mix:
            total = sum(mix.values())
            top = sorted(mix.items(), key=lambda kv: -kv[1])[:12]
            mix_lines.append(
                f"| {name} | {total:,.0f} "
                f"| {', '.join(f'{op} {100 * n / total:.0f}%' for op, n in top)} |"
            )
    return kernel_lines + (mix_lines if len(mix_lines) > 3 else [])


def _parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=["run", "bench", "launch", "report"])
    p.add_argument("--out", type=Path)
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--tiles", default=",".join(f"{n}x{s}" for n, s in TILES))
    p.add_argument("--ncu-variants", default="production,base,k_i8,kv_i8_raw")
    p.add_argument("--ncu", default="ncu")
    p.add_argument("--variant", help="launch only")
    p.add_argument("--tile", default=f"{DEFAULT_TILE[0]}x{DEFAULT_TILE[1]}")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--seq-len", type=int, default=16384)
    p.add_argument("--num-q-heads", type=int, default=32)
    p.add_argument("--num-kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--expect-gpu", default="A100-PCIE-40GB")
    return p.parse_args()


def main():
    args = _parse_args()
    if args.command == "launch":
        launch(args)
        return
    if args.out is None:
        raise SystemExit("--out is required")
    if args.command == "report":
        write_report(args.out)
    else:
        {"run": run, "bench": bench}[args.command](args)


if __name__ == "__main__":
    main()
