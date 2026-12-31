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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact SDPA output `[B, H_q, Q, D]` and natural-log LSE `[B, H_q, Q]` for a single zone.

    Avoids materializing `[sink | cold | recent]` concatenations during sparse decode (`Q=1`)
    and small-chunk attention.
    """
    b, h_q, q_len, d = q.shape
    h_kv = k.shape[1]
    if h_q != h_kv:
        n_rep = h_q // h_kv
        k = k[:, :, None, :, :].expand(b, h_kv, n_rep, k.shape[2], d).reshape(b, h_q, k.shape[2], d)
        v = v[:, :, None, :, :].expand(b, h_kv, n_rep, v.shape[2], d).reshape(b, h_q, v.shape[2], d)

    scores = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-1, -2)) * float(scale)
    if is_causal and q_len > 1:
        s_k = k.shape[2]
        mask = torch.triu(
            torch.ones((q_len, s_k), dtype=torch.bool, device=q.device),
            diagonal=s_k - q_len + 1,
        )
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # [B, H_q, Q] float32
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, v.to(torch.float32)).to(q.dtype)
    return out, lse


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
    b, h_q, d = query.shape
    out_buf = torch.empty_like(query) if out is None else out
    if b == 0:
        return out_buf
    dev = query.device

    if _HAS_TRITON and query.is_cuda and query.dtype == torch.bfloat16 and (d & (d - 1)) == 0:
        sk_p, sv_p, s_l, s_hs = [], [], [], []
        ck_p, cv_p, c_l, c_hs = [], [], [], []
        rk_p, rv_p, r_l, r_hs = [], [], [], []
        for sk, sv, ck, cv, rk, rv in zones_per_req:
            if sk is not None and sv is not None and sk.shape[2] > 0:
                sk_p.append(int(sk.data_ptr()))
                sv_p.append(int(sv.data_ptr()))
                s_l.append(int(sk.shape[2]))
                s_hs.append(int(sk.stride(1)))
            else:
                sk_p.append(0)
                sv_p.append(0)
                s_l.append(0)
                s_hs.append(0)
            if ck is not None and cv is not None and ck.shape[2] > 0:
                ck_p.append(int(ck.data_ptr()))
                cv_p.append(int(cv.data_ptr()))
                c_l.append(int(ck.shape[2]))
                c_hs.append(int(ck.stride(1)))
            else:
                ck_p.append(0)
                cv_p.append(0)
                c_l.append(0)
                c_hs.append(0)
            if rk is not None and rv is not None and rk.shape[2] > 0:
                rk_p.append(int(rk.data_ptr()))
                rv_p.append(int(rv.data_ptr()))
                r_l.append(int(rk.shape[2]))
                r_hs.append(int(rk.stride(1)))
            else:
                rk_p.append(0)
                rv_p.append(0)
                r_l.append(0)
                r_hs.append(0)

        # Pack pointer/stride/len metadata in 2 compact H2D copies instead of 12.
        i64_meta = torch.tensor(
            [sk_p, sv_p, s_hs, ck_p, cv_p, c_hs, rk_p, rv_p, r_hs],
            dtype=torch.int64,
            device=dev,
        )
        i32_lens = torch.tensor([s_l, c_l, r_l], dtype=torch.int32, device=dev)
        q_c = query.contiguous()
        gqa = h_q // int(num_kv_heads)
        q_tile = max(16, triton.next_power_of_2(gqa))
        _sparse_batched_3zone_decode_kernel[(b * int(num_kv_heads),)](
            q_c,
            out_buf,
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
            out_buf.stride(0),
            out_buf.stride(1),
            float(scale),
            NUM_KV_HEADS=int(num_kv_heads),
            GQA_GROUP=gqa,
            Q_TILE=q_tile,
            BLOCK_N=16,
            HEAD_DIM=d,
        )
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
        if len(zs) == 1:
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
