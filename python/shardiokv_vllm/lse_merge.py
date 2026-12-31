"""Exact 2-way and 3-way online-softmax log-sum-exp (LSE) attention merge (Triton + PyTorch).

Combines partial attention outputs `(O_i, LSE_i)` computed over disjoint KV zones
(e.g. `[sink | cold_retrieved | recent]` in `shardiokv run --sparse`, or `[cached_history |
active_chunk]` in `SHARDIO_TURBOQUANT` chunked prefill) with zero tensor concatenation
(`torch.cat`) and exact FP32 numerical stability, including `-inf` empty-zone guards.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _merge_lse_2way_kernel(
        o1_ptr,
        lse1_ptr,
        o2_ptr,
        lse2_ptr,
        out_ptr,
        out_lse_ptr,
        n_rows: tl.constexpr,
        d_dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
        WRITE_LSE: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < d_dim

        l1 = tl.load(lse1_ptr + row).to(tl.float32)
        l2 = tl.load(lse2_ptr + row).to(tl.float32)

        o1 = tl.load(o1_ptr + row * d_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        o2 = tl.load(o2_ptr + row * d_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        # Handle empty zones (-inf LSE) cleanly without NaN from (-inf) - (-inf).
        l_max = tl.maximum(l1, l2)
        both_empty = l_max == float("-inf")
        safe_max = tl.where(both_empty, 0.0, l_max)

        e1 = tl.where(l1 == float("-inf"), 0.0, tl.exp(l1 - safe_max))
        e2 = tl.where(l2 == float("-inf"), 0.0, tl.exp(l2 - safe_max))
        denom = e1 + e2
        inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        w1 = e1 * inv_denom
        w2 = e2 * inv_denom

        merged = w1 * o1 + w2 * o2
        tl.store(out_ptr + row * d_dim + offs_d, merged, mask=mask_d)

        if WRITE_LSE:
            l_tot = tl.where(both_empty, float("-inf"), safe_max + tl.log(tl.maximum(denom, 1e-38)))
            tl.store(out_lse_ptr + row, l_tot)

    @triton.jit
    def _merge_lse_3way_kernel(
        o1_ptr,
        lse1_ptr,
        o2_ptr,
        lse2_ptr,
        o3_ptr,
        lse3_ptr,
        out_ptr,
        out_lse_ptr,
        d_dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
        WRITE_LSE: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < d_dim

        l1 = tl.load(lse1_ptr + row).to(tl.float32)
        l2 = tl.load(lse2_ptr + row).to(tl.float32)
        l3 = tl.load(lse3_ptr + row).to(tl.float32)

        o1 = tl.load(o1_ptr + row * d_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        o2 = tl.load(o2_ptr + row * d_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        o3 = tl.load(o3_ptr + row * d_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        l_max = tl.maximum(tl.maximum(l1, l2), l3)
        all_empty = l_max == float("-inf")
        safe_max = tl.where(all_empty, 0.0, l_max)

        e1 = tl.where(l1 == float("-inf"), 0.0, tl.exp(l1 - safe_max))
        e2 = tl.where(l2 == float("-inf"), 0.0, tl.exp(l2 - safe_max))
        e3 = tl.where(l3 == float("-inf"), 0.0, tl.exp(l3 - safe_max))
        denom = e1 + e2 + e3
        inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)

        merged = (e1 * o1 + e2 * o2 + e3 * o3) * inv_denom
        tl.store(out_ptr + row * d_dim + offs_d, merged, mask=mask_d)

        if WRITE_LSE:
            l_tot = tl.where(all_empty, float("-inf"), safe_max + tl.log(tl.maximum(denom, 1e-38)))
            tl.store(out_lse_ptr + row, l_tot)

    @triton.jit
    def _sparse_batched_3zone_decode_kernel(
        q_ptr,             # [B, H_q, D] bf16/fp16
        out_ptr,           # [B, H_q, D] bf16/fp16
        sink_k_ptrs,       # [B] int64 data_ptr of [1, H_kv, S_sink, D]
        sink_v_ptrs,       # [B] int64
        sink_lens_ptr,     # [B] int32
        sink_h_strides,    # [B] int64 (element stride between KV heads)
        cold_k_ptrs,       # [B] int64 data_ptr of [1, H_kv, S_cold, D]
        cold_v_ptrs,       # [B] int64
        cold_lens_ptr,     # [B] int32
        cold_h_strides,    # [B] int64
        rec_k_ptrs,        # [B] int64 data_ptr of [1, H_kv, S_rec, D]
        rec_v_ptrs,        # [B] int64
        rec_lens_ptr,      # [B] int32
        rec_h_strides,     # [B] int64
        stride_qb,
        stride_qh,
        stride_ob,
        stride_oh,
        scale,
        NUM_KV_HEADS: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        Q_TILE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Single-launch pointer-table batched 3-zone `[sink | cold | recent]` GQA decode kernel.

        Processes all `B` concurrent sparse decode requests across `[sink, cold, recent]` in ONE
        Triton launch per layer with zero tensor concatenation, zero padding copies, and
        `GQA_GROUP`x KV-head sharing on TensorCores.
        """
        pid = tl.program_id(0)
        b_idx = pid // NUM_KV_HEADS
        hkv_idx = pid % NUM_KV_HEADS
        hq_base = hkv_idx * GQA_GROUP

        offs_q = tl.arange(0, Q_TILE)
        mask_q = offs_q < GQA_GROUP
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n = tl.arange(0, BLOCK_N)

        q_mat = tl.load(
            q_ptr + b_idx * stride_qb + (hq_base + offs_q[:, None]) * stride_qh + offs_d[None, :],
            mask=mask_q[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        acc_o = tl.zeros([Q_TILE, HEAD_DIM], dtype=tl.float32)
        m_i = tl.full([Q_TILE], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([Q_TILE], dtype=tl.float32)

        # Zone 0: sink
        z0_len = tl.load(sink_lens_ptr + b_idx)
        if z0_len > 0:
            z0_hs = tl.load(sink_h_strides + b_idx)
            z0_k = tl.load(sink_k_ptrs + b_idx).to(tl.pointer_type(tl.bfloat16)) + hkv_idx * z0_hs
            z0_v = tl.load(sink_v_ptrs + b_idx).to(tl.pointer_type(tl.bfloat16)) + hkv_idx * z0_hs
            for pos0 in range(0, z0_len, BLOCK_N):
                mask_n = (pos0 + offs_n) < z0_len
                k_tile = tl.load(
                    z0_k + (pos0 + offs_n[:, None]) * HEAD_DIM + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                v_tile = tl.load(
                    z0_v + (pos0 + offs_n[:, None]) * HEAD_DIM + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                scores = tl.dot(q_mat, tl.trans(k_tile), out_dtype=tl.float32) * scale
                scores = tl.where(mask_n[None, :], scores, float("-inf"))
                tile_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, tile_max)
                safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - safe_m))
                p = tl.where(mask_n[None, :], tl.exp(scores - safe_m[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
                m_i = m_new

        # Zone 1: retrieved cold blocks
        z1_len = tl.load(cold_lens_ptr + b_idx)
        if z1_len > 0:
            z1_hs = tl.load(cold_h_strides + b_idx)
            z1_k = tl.load(cold_k_ptrs + b_idx).to(tl.pointer_type(tl.bfloat16)) + hkv_idx * z1_hs
            z1_v = tl.load(cold_v_ptrs + b_idx).to(tl.pointer_type(tl.bfloat16)) + hkv_idx * z1_hs
            for pos0 in range(0, z1_len, BLOCK_N):
                mask_n = (pos0 + offs_n) < z1_len
                k_tile = tl.load(
                    z1_k + (pos0 + offs_n[:, None]) * HEAD_DIM + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                v_tile = tl.load(
                    z1_v + (pos0 + offs_n[:, None]) * HEAD_DIM + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                scores = tl.dot(q_mat, tl.trans(k_tile), out_dtype=tl.float32) * scale
                scores = tl.where(mask_n[None, :], scores, float("-inf"))
                tile_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, tile_max)
                safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - safe_m))
                p = tl.where(mask_n[None, :], tl.exp(scores - safe_m[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
                m_i = m_new

        # Zone 2: recent sliding window
        z2_len = tl.load(rec_lens_ptr + b_idx)
        if z2_len > 0:
            z2_hs = tl.load(rec_h_strides + b_idx)
            z2_k = tl.load(rec_k_ptrs + b_idx).to(tl.pointer_type(tl.bfloat16)) + hkv_idx * z2_hs
            z2_v = tl.load(rec_v_ptrs + b_idx).to(tl.pointer_type(tl.bfloat16)) + hkv_idx * z2_hs
            for pos0 in range(0, z2_len, BLOCK_N):
                mask_n = (pos0 + offs_n) < z2_len
                k_tile = tl.load(
                    z2_k + (pos0 + offs_n[:, None]) * HEAD_DIM + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                v_tile = tl.load(
                    z2_v + (pos0 + offs_n[:, None]) * HEAD_DIM + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                scores = tl.dot(q_mat, tl.trans(k_tile), out_dtype=tl.float32) * scale
                scores = tl.where(mask_n[None, :], scores, float("-inf"))
                tile_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, tile_max)
                safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - safe_m))
                p = tl.where(mask_n[None, :], tl.exp(scores - safe_m[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
                m_i = m_new

        has_tok = l_i > 0.0
        safe_l = tl.where(has_tok, l_i, 1.0)
        res = tl.where(has_tok[:, None], acc_o / safe_l[:, None], 0.0)
        tl.store(
            out_ptr + b_idx * stride_ob + (hq_base + offs_q[:, None]) * stride_oh + offs_d[None, :],
            res,
            mask=mask_q[:, None],
        )


def merge_lse_2way(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
    *,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Exact online-softmax merge of two disjoint attention zones.

    Args:
        o1, o2: `[..., D]` attention outputs (any leading batch/head/seq shape matching `lse`).
        lse1, lse2: `[...]` FP32 natural-log sum-exp (`-inf` denotes an empty zone).
    """
    orig_shape = o1.shape
    d_dim = int(orig_shape[-1])
    n_rows = int(o1.numel() // d_dim)
    if out is None:
        out_buf = torch.empty_like(o1)
    else:
        out_buf = out

    if (
        _HAS_TRITON
        and o1.is_cuda
        and o1.is_contiguous()
        and o2.is_contiguous()
        and out_buf.is_contiguous()
    ):
        l1 = lse1.contiguous().view(-1)
        l2 = lse2.contiguous().view(-1)
        out_lse = torch.empty((n_rows,), dtype=torch.float32, device=o1.device) if return_lse else l1
        block_d = triton.next_power_of_2(d_dim)
        _merge_lse_2way_kernel[(n_rows,)](
            o1.view(n_rows, d_dim),
            l1,
            o2.view(n_rows, d_dim),
            l2,
            out_buf.view(n_rows, d_dim),
            out_lse,
            n_rows=n_rows,
            d_dim=d_dim,
            BLOCK_D=block_d,
            WRITE_LSE=return_lse,
        )
        if return_lse:
            return out_buf, out_lse.view(lse1.shape)
        return out_buf

    # Pure PyTorch FP32 fallback (CPU or non-contiguous tensors)
    l1_f = lse1.to(torch.float32)
    l2_f = lse2.to(torch.float32)
    l_max = torch.maximum(l1_f, l2_f)
    both_empty = torch.isneginf(l_max)
    safe_max = torch.where(both_empty, torch.zeros_like(l_max), l_max)
    e1 = torch.where(torch.isneginf(l1_f), torch.zeros_like(l1_f), torch.exp(l1_f - safe_max))
    e2 = torch.where(torch.isneginf(l2_f), torch.zeros_like(l2_f), torch.exp(l2_f - safe_max))
    denom = e1 + e2
    inv_d = torch.where(denom > 0.0, 1.0 / denom, torch.zeros_like(denom))
    merged = (e1 * inv_d).unsqueeze(-1) * o1.to(torch.float32) + (e2 * inv_d).unsqueeze(-1) * o2.to(
        torch.float32
    )
    out_buf.copy_(merged.to(o1.dtype))
    if return_lse:
        l_tot = torch.where(
            both_empty,
            torch.full_like(safe_max, float("-inf")),
            safe_max + torch.log(denom.clamp_min(1e-38)),
        )
        return out_buf, l_tot
    return out_buf


def merge_lse_3way(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
    o3: torch.Tensor,
    lse3: torch.Tensor,
    *,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Exact online-softmax merge of three disjoint attention zones (`[sink, cold, recent]`)."""
    orig_shape = o1.shape
    d_dim = int(orig_shape[-1])
    n_rows = int(o1.numel() // d_dim)
    out_buf = torch.empty_like(o1) if out is None else out

    if (
        _HAS_TRITON
        and o1.is_cuda
        and o1.is_contiguous()
        and o2.is_contiguous()
        and o3.is_contiguous()
        and out_buf.is_contiguous()
    ):
        l1 = lse1.contiguous().view(-1)
        l2 = lse2.contiguous().view(-1)
        l3 = lse3.contiguous().view(-1)
        out_lse = torch.empty((n_rows,), dtype=torch.float32, device=o1.device) if return_lse else l1
        block_d = triton.next_power_of_2(d_dim)
        _merge_lse_3way_kernel[(n_rows,)](
            o1.view(n_rows, d_dim),
            l1,
            o2.view(n_rows, d_dim),
            l2,
            o3.view(n_rows, d_dim),
            l3,
            out_buf.view(n_rows, d_dim),
            out_lse,
            d_dim=d_dim,
            BLOCK_D=block_d,
            WRITE_LSE=return_lse,
        )
        if return_lse:
            return out_buf, out_lse.view(lse1.shape)
        return out_buf

    l1_f = lse1.to(torch.float32)
    l2_f = lse2.to(torch.float32)
    l3_f = lse3.to(torch.float32)
    l_max = torch.maximum(torch.maximum(l1_f, l2_f), l3_f)
    all_empty = torch.isneginf(l_max)
    safe_max = torch.where(all_empty, torch.zeros_like(l_max), l_max)
    e1 = torch.where(torch.isneginf(l1_f), torch.zeros_like(l1_f), torch.exp(l1_f - safe_max))
    e2 = torch.where(torch.isneginf(l2_f), torch.zeros_like(l2_f), torch.exp(l2_f - safe_max))
    e3 = torch.where(torch.isneginf(l3_f), torch.zeros_like(l3_f), torch.exp(l3_f - safe_max))
    denom = e1 + e2 + e3
    inv_d = torch.where(denom > 0.0, 1.0 / denom, torch.zeros_like(denom))
    merged = (
        (e1 * inv_d).unsqueeze(-1) * o1.to(torch.float32)
        + (e2 * inv_d).unsqueeze(-1) * o2.to(torch.float32)
        + (e3 * inv_d).unsqueeze(-1) * o3.to(torch.float32)
    )
    out_buf.copy_(merged.to(o1.dtype))
    if return_lse:
        l_tot = torch.where(
            all_empty,
            torch.full_like(safe_max, float("-inf")),
            safe_max + torch.log(denom.clamp_min(1e-38)),
        )
        return out_buf, l_tot
    return out_buf


def sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    is_causal: bool = False,
    sliding_window: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact SDPA output `[B, H_q, Q, D]` and natural-log LSE `[B, H_q, Q]` for a single zone.

    Uses bounded `(Q_TILE=256, K_TILE=512)` online-softmax tiling for large sequences so peak
    temporary memory stays O(1) instead of quadratic `O(Q * S_k)`.
    """
    b, h_q, q_len, d = q.shape
    h_kv = k.shape[1]
    s_k = k.shape[2]
    sw = int(sliding_window) if (sliding_window is not None and sliding_window > 0) else 0
    if h_q != h_kv:
        n_rep = h_q // h_kv
        k = k[:, :, None, :, :].expand(b, h_kv, n_rep, s_k, d).reshape(b, h_q, s_k, d)
        v = v[:, :, None, :, :].expand(b, h_kv, n_rep, s_k, d).reshape(b, h_q, s_k, d)

    q_tile = 256
    k_tile = 512
    if q_len * s_k <= q_tile * k_tile:
        scores = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-1, -2)) * float(scale)
        if is_causal and (q_len > 1 or sw > 0):
            qi = torch.arange(q_len, device=q.device)[:, None] + (s_k - q_len)
            ki = torch.arange(s_k, device=q.device)[None, :]
            mask = ki > qi
            if sw > 0:
                mask = mask | (ki <= qi - sw)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)  # [B, H_q, Q] float32
        empty_rows = torch.isneginf(lse)
        safe_lse = torch.where(empty_rows, torch.zeros_like(lse), lse)
        probs = torch.where(
            empty_rows.unsqueeze(-1),
            torch.zeros_like(scores),
            torch.exp(scores - safe_lse.unsqueeze(-1)),
        )
        out = torch.matmul(probs, v.to(torch.float32)).to(q.dtype)
        return out, lse

    # Memory-bounded tiled online softmax: peak scores/probs temp <= [B, H_q, 256, 512] fp32.
    out = torch.empty((b, h_q, q_len, d), dtype=q.dtype, device=q.device)
    lse_out = torch.full((b, h_q, q_len), float("-inf"), dtype=torch.float32, device=q.device)
    q_shift = s_k - q_len
    for q_start in range(0, q_len, q_tile):
        q_end = min(q_len, q_start + q_tile)
        q_blk = q[:, :, q_start:q_end, :].to(torch.float32)
        m_i = torch.full((b, h_q, q_end - q_start), float("-inf"), dtype=torch.float32, device=q.device)
        l_i = torch.zeros((b, h_q, q_end - q_start), dtype=torch.float32, device=q.device)
        acc_o = torch.zeros((b, h_q, q_end - q_start, d), dtype=torch.float32, device=q.device)

        k_lo = max(0, q_start + q_shift - sw + 1) if (is_causal and sw > 0) else 0
        k_hi = min(s_k, q_end + q_shift) if is_causal else s_k
        for k_start in range(k_lo, k_hi, k_tile):
            k_end = min(k_hi, k_start + k_tile)
            k_blk = k[:, :, k_start:k_end, :].to(torch.float32)
            v_blk = v[:, :, k_start:k_end, :].to(torch.float32)
            scores = torch.matmul(q_blk, k_blk.transpose(-1, -2)) * float(scale)
            if is_causal:
                qi = torch.arange(q_start, q_end, device=q.device)[:, None] + q_shift
                ki = torch.arange(k_start, k_end, device=q.device)[None, :]
                mask = ki > qi
                if sw > 0:
                    mask = mask | (ki <= qi - sw)
                scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            tile_m = scores.amax(dim=-1)
            m_new = torch.maximum(m_i, tile_m)
            both_empty = torch.isneginf(m_new)
            safe_m = torch.where(both_empty, torch.zeros_like(m_new), m_new)
            alpha = torch.where(torch.isneginf(m_i), torch.zeros_like(m_i), torch.exp(m_i - safe_m))
            p = torch.where(
                torch.isneginf(scores),
                torch.zeros_like(scores),
                torch.exp(scores - safe_m.unsqueeze(-1)),
            )
            l_i = l_i * alpha + p.sum(dim=-1)
            acc_o = acc_o * alpha.unsqueeze(-1) + torch.matmul(p, v_blk)
            m_i = m_new

        has_tok = l_i > 0.0
        safe_l = torch.where(has_tok, l_i, torch.ones_like(l_i))
        out[:, :, q_start:q_end, :] = torch.where(
            has_tok.unsqueeze(-1), acc_o / safe_l.unsqueeze(-1), torch.zeros_like(acc_o)
        ).to(q.dtype)
        lse_out[:, :, q_start:q_end] = torch.where(
            has_tok, m_i + torch.log(safe_l), torch.full_like(m_i, float("-inf"))
        )

    return out, lse_out


def triton_sparse_batched_decode(
    query: torch.Tensor,  # [B, H_q, D] bfloat16 on CUDA
    zones_per_req: list[
        tuple[
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
        ]
    ],
    *,
    num_kv_heads: int,
    scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-launch batched 3-zone `[sink | cold | recent]` GPU decode over `B` concurrent requests.

    Each element of `zones_per_req` is `(sink_k, sink_v, cold_k, cold_v, rec_k, rec_v)` where
    non-None tensors have shape `[1, H_kv, S_zone, D]` (and contiguous last two dims `[S, D]`).
    """
    if query.ndim != 3:
        raise ValueError(f"query must be 3D [B, H_q, D], got {tuple(query.shape)}")
    b, h_q, d = query.shape
    h_kv = int(num_kv_heads)
    if h_kv <= 0 or h_q <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"num_heads ({h_q}) must be divisible by num_kv_heads ({h_kv})")
    if len(zones_per_req) != b:
        raise ValueError(
            f"zones_per_req length ({len(zones_per_req)}) != query batch size ({b})"
        )
    if out is None:
        out_buf = torch.empty_like(query)
    else:
        if out.shape != query.shape or out.dtype != query.dtype or out.device != query.device:
            raise ValueError(
                f"out buffer ({tuple(out.shape)}, {out.dtype}, {out.device}) must match "
                f"query ({tuple(query.shape)}, {query.dtype}, {query.device})"
            )
        out_buf = out
    if b == 0:
        return out_buf
    dev = query.device

    # Validate structural invariants of every zone across the batch and check Triton fast-path eligibility.
    can_triton = bool(
        _HAS_TRITON and query.is_cuda and query.dtype == torch.bfloat16 and d >= 16 and (d & (d - 1)) == 0
    )
    sk_p, sv_p, s_l, s_hs = [], [], [], []
    ck_p, cv_p, c_l, c_hs = [], [], [], []
    rk_p, rv_p, r_l, r_hs = [], [], [], []
    live_zone_tensors: list[torch.Tensor] = []

    def _validate_zone(
        zk: Optional[torch.Tensor],
        zv: Optional[torch.Tensor],
        p_k: list[int],
        p_v: list[int],
        lens: list[int],
        h_strides: list[int],
        label: str,
    ) -> None:
        nonlocal can_triton
        if (zk is None) != (zv is None):
            raise ValueError(f"{label} K/V tensors must both be None or both be provided")
        if zk is None or zv is None:
            p_k.append(0)
            p_v.append(0)
            lens.append(0)
            h_strides.append(0)
            return
        if zk.ndim != 4 or zv.ndim != 4 or zk.shape != zv.shape:
            raise ValueError(
                f"{label} K/V must be matching 4D tensors [1, H_kv, S, D], got {tuple(zk.shape)} vs {tuple(zv.shape)}"
            )
        if zk.shape[0] != 1 or zk.shape[1] != h_kv or zk.shape[3] != d:
            raise ValueError(
                f"{label} shape {tuple(zk.shape)} incompatible with (1, {h_kv}, S, {d})"
            )
        if zk.device != dev or zv.device != dev:
            raise ValueError(
                f"{label} device ({zk.device}, {zv.device}) != query device ({dev})"
            )
        zlen = int(zk.shape[2])
        if zlen == 0:
            p_k.append(0)
            p_v.append(0)
            lens.append(0)
            h_strides.append(0)
            return
        if (
            zk.dtype != torch.bfloat16
            or zv.dtype != torch.bfloat16
            or zk.stride(3) != 1
            or zv.stride(3) != 1
            or zk.stride(2) != d
            or zv.stride(2) != d
            or zk.stride(1) != zv.stride(1)
        ):
            can_triton = False
        p_k.append(int(zk.data_ptr()))
        p_v.append(int(zv.data_ptr()))
        lens.append(zlen)
        h_strides.append(int(zk.stride(1)))
        live_zone_tensors.append(zk)
        live_zone_tensors.append(zv)

    for bi, (sk, sv, ck, cv, rk, rv) in enumerate(zones_per_req):
        _validate_zone(sk, sv, sk_p, sv_p, s_l, s_hs, f"req[{bi}].sink")
        _validate_zone(ck, cv, ck_p, cv_p, c_l, c_hs, f"req[{bi}].cold")
        _validate_zone(rk, rv, rk_p, rv_p, r_l, r_hs, f"req[{bi}].recent")

    if can_triton:
        # Preserve zone tensor lifetimes across any non-default CUDA streams while raw pointers execute.
        cur_stream = torch.cuda.current_stream(dev)
        for t in live_zone_tensors:
            t.record_stream(cur_stream)
        # Pack pointer/stride/len metadata in 2 compact H2D copies instead of 12.
        i64_meta = torch.tensor(
            [sk_p, sv_p, s_hs, ck_p, cv_p, c_hs, rk_p, rv_p, r_hs],
            dtype=torch.int64,
            device=dev,
        )
        i32_lens = torch.tensor([s_l, c_l, r_l], dtype=torch.int32, device=dev)
        q_c = query.contiguous()
        need_out_copy = not out_buf.is_contiguous()
        kernel_out = torch.empty((b, h_q, d), dtype=out_buf.dtype, device=dev) if need_out_copy else out_buf
        gqa = h_q // h_kv
        q_tile = max(16, triton.next_power_of_2(gqa))
        _sparse_batched_3zone_decode_kernel[(b * h_kv,)](
            q_c,
            kernel_out,
            i64_meta[0],
            i64_meta[1],
            i32_lens[0],
            i64_meta[2],
            i64_meta[3],
            i64_meta[4],
            i32_lens[1],
            i64_meta[5],
            i64_meta[6],
            i64_meta[7],
            i32_lens[2],
            i64_meta[8],
            q_c.stride(0),
            q_c.stride(1),
            kernel_out.stride(0),
            kernel_out.stride(1),
            float(scale),
            NUM_KV_HEADS=h_kv,
            GQA_GROUP=gqa,
            Q_TILE=q_tile,
            BLOCK_N=16,
            HEAD_DIM=d,
        )
        if need_out_copy:
            out_buf.copy_(kernel_out)
        return out_buf

    # Fallback: per-request exact multi-zone LSE merge
    for bi, (sk, sv, ck, cv, rk, rv) in enumerate(zones_per_req):
        q_bi = query[bi : bi + 1].transpose(0, 1).unsqueeze(0)  # [1, H_q, 1, D]
        zs = []
        if sk is not None and sv is not None and sk.shape[2] > 0:
            zs.append((sk, sv))
        if ck is not None and cv is not None and ck.shape[2] > 0:
            zs.append((ck, cv))
        if rk is not None and rv is not None and rk.shape[2] > 0:
            zs.append((rk, rv))
        if len(zs) == 0:
            out_buf[bi].zero_()
        elif len(zs) == 1:
            o1, _ = sdpa_with_lse(q_bi, zs[0][0], zs[0][1], scale=scale, is_causal=False)
            out_buf[bi].copy_(o1[0, :, 0, :])
        elif len(zs) == 2:
            o1, l1 = sdpa_with_lse(q_bi, zs[0][0], zs[0][1], scale=scale, is_causal=False)
            o2, l2 = sdpa_with_lse(q_bi, zs[1][0], zs[1][1], scale=scale, is_causal=False)
            out_buf[bi].copy_(merge_lse_2way(o1, l1, o2, l2)[0, :, 0, :])
        elif len(zs) == 3:
            o1, l1 = sdpa_with_lse(q_bi, zs[0][0], zs[0][1], scale=scale, is_causal=False)
            o2, l2 = sdpa_with_lse(q_bi, zs[1][0], zs[1][1], scale=scale, is_causal=False)
            o3, l3 = sdpa_with_lse(q_bi, zs[2][0], zs[2][1], scale=scale, is_causal=False)
            out_buf[bi].copy_(merge_lse_3way(o1, l1, o2, l2, o3, l3)[0, :, 0, :])
    return out_buf
