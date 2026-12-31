"""Inline In-HBM TurboQuant (`turboquant35` 3.37x / `turboquant25` 5.82x) Triton Paged Kernels.

Mathematical & systems properties exploited for high-throughput, CUDA-Graph-safe decode:
  1. Orthogonal 2-pass randomized Walsh-Hadamard rotation `R = H * diag(s2) * H * diag(s1)`
     (`R^T R = I`) maps arbitrary QK-Norm / outlier Keys and Values into isotropic coordinates.
  2. Stateless, immutable per-token quantization (`K6+V3` for `turboquant35`, `K3+V2` for
     `turboquant25`) preserves high recall on QK-Norm / outlier early layers with zero runtime
     centering state — guaranteeing bit-identical outputs across interleaved requests, restarts,
     and cross-worker `ShardioKVConnector` prefix restoration.
  3. Fused single-launch Triton store kernel (`_tq_quantize_store_kernel`): computes scales,
     quantizes, bit-packs, and scatters directly into vLLM's uint8 paged KV pool with zero CPU
     syncs (CUDA-Graph safe).
  4. Block-tiled (`BLOCK_N=16`), GQA-head-shared Split-K Triton paged decode kernel
     (`_tq_paged_decode_splitk_kernel`): grid `(B * H_kv, NUM_SPLITS)` reads and unpacks each
     KV block ONCE across all `GQA_GROUP` query heads using BF16 TensorCore `tl.dot` with FP32
     post-scaling and FP32 accumulation, plus one inverse rotation matmul `O = O_rot @ R`.

Per-(token, kv_head) packed byte layout inside vLLM's `[num_blocks, block_size, H_kv, slot_bytes]`
uint8 KV cache (4-byte FP32-scale aligned for all power-of-2 head_dim D >= 32, 8-byte aligned
for D >= 64):
  - `turboquant35` (`K6+V3`, D=128 -> 152 B vs 512 B BF16 = 3.37x; D=256 -> 296 B = 3.46x):
      [0 .. D/2)                 : K 6-bit low nibbles (2 elems/byte)
      [D/2 .. 3*D/4)             : K 6-bit high 2-bit crumbs (4 elems/byte; signed -31..+31 -> 0..62)
      [3*D/4 .. 3*D/4 + 4)       : K FP32 scale (`max(|k_rot|) / 31.0`)
      [3*D/4 + 4 .. 9*D/8 + 4)   : V 3-bit Lloyd-Max packed (8 elems -> 3 bytes, 3*D/8 bytes)
      [9*D/8 + 4 .. 9*D/8 + 8)   : V FP32 scale (`rms(v_rot)`)
  - `turboquant25` (`K3+V2`, D=128 -> 88 B vs 512 B BF16 = 5.82x; D=256 -> 168 B = 6.10x):
      [0 .. 3*D/8)               : K 3-bit Lloyd-Max packed (8 elems -> 3 bytes)
      [3*D/8 .. 3*D/8 + 4)       : K FP32 scale (`rms(k_rot)`)
      [3*D/8 + 4 .. 5*D/8 + 4)   : V 2-bit Lloyd-Max packed (4 elems/byte)
      [5*D/8 + 4 .. 5*D/8 + 8)   : V FP32 scale (`rms(v_rot)`)
"""

from __future__ import annotations

import functools
import math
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


VALID_INLINE_TQ_MODES = ("turboquant35", "turboquant25")

# Optimal N(0, 1) Lloyd-Max centroids & thresholds (matching crates/shardiokv-daemon/src/kvtc.rs & codecs.rs).
LLOYD_MAX_4B = (
    -2.732593,
    -2.0690198,
    -1.6180491,
    -1.2561573,
    -0.9423439,
    -0.6567581,
    -0.3880492,
    -0.12839784,
    0.12839784,
    0.3880492,
    0.6567581,
    0.9423439,
    1.2561573,
    1.6180491,
    2.0690198,
    2.732593,
)
LLOYD_THRESH_4B = tuple(
    0.5 * (LLOYD_MAX_4B[i] + LLOYD_MAX_4B[i + 1]) for i in range(len(LLOYD_MAX_4B) - 1)
)

LLOYD_MAX_3B = (
    -2.1519456,
    -1.3439093,
    -0.7560052,
    -0.2450942,
    0.2450942,
    0.7560052,
    1.3439093,
    2.1519456,
)
LLOYD_THRESH_3B = (
    -1.7479274,
    -1.0499573,
    -0.5005497,
    0.0,
    0.5005497,
    1.0499573,
    1.7479274,
)

LLOYD_MAX_2B = (
    -1.5104176,
    -0.45278004,
    0.45278004,
    1.5104176,
)
LLOYD_THRESH_2B = (
    -0.9815988,
    0.0,
    0.9815988,
)


def normalize_tq_mode(mode: str) -> str:
    m = str(mode or "").strip().lower()
    if m in ("tq35", "3.5", "35", "turboquant35", "turboquant_35"):
        return "turboquant35"
    if m in ("tq25", "2.5", "25", "turboquant25", "turboquant_25"):
        return "turboquant25"
    raise ValueError(
        f"Unsupported inline TurboQuant mode {mode!r}; expected one of {VALID_INLINE_TQ_MODES}"
    )


def tq_slot_bytes(head_dim: int, mode: str) -> int:
    """Exact packed byte size per `(token, kv_head)` slot (FP32-scale aligned for D >= 32)."""
    d = int(head_dim)
    if d < 32 or (d & (d - 1)) != 0:
        raise ValueError(f"TurboQuant head_dim must be a power of 2 >= 32, got {d}")
    m = normalize_tq_mode(mode)
    if m == "turboquant35":
        return (9 * d) // 8 + 8
    return (5 * d) // 8 + 8


def _validate_tq_kv_cache(
    kv_cache: torch.Tensor,
    head_dim: int,
    num_kv_heads: int,
    mode: str,
    *,
    require_block_mult16: bool = False,
) -> int:
    """Validate paged TurboQuant KV cache dtype, alignment, head count, block size, and slot width."""
    expected_slot_b = tq_slot_bytes(head_dim, mode)
    if kv_cache.ndim != 4:
        raise ValueError(
            f"TurboQuant kv_cache must be 4D [num_blocks, block_size, H_kv, slot_bytes], got {tuple(kv_cache.shape)}"
        )
    if kv_cache.dtype != torch.uint8:
        raise ValueError(f"TurboQuant kv_cache must be uint8, got {kv_cache.dtype}")
    if kv_cache.shape[2] != num_kv_heads:
        raise ValueError(
            f"TurboQuant kv_cache num_kv_heads {kv_cache.shape[2]} != expected {num_kv_heads}"
        )
    if kv_cache.shape[3] != expected_slot_b:
        raise ValueError(
            f"TurboQuant kv_cache slot_bytes {kv_cache.shape[3]} != expected {expected_slot_b} for mode={mode}, head_dim={head_dim}"
        )
    if kv_cache.stride(3) != 1:
        raise ValueError(
            f"TurboQuant kv_cache last dimension must be contiguous (stride 1), got stride {kv_cache.stride(3)}"
        )
    block_size = int(kv_cache.shape[1])
    if block_size <= 0 or (require_block_mult16 and (block_size % 16) != 0):
        raise ValueError(
            f"TurboQuant paged decode requires block_size to be a positive multiple of 16, got {block_size}"
        )
    return expected_slot_b


def tq_compression_ratio(head_dim: int, mode: str) -> float:
    """Compression ratio relative to BF16 KV (`4 * head_dim` bytes per token per KV head)."""
    return (4.0 * float(head_dim)) / float(tq_slot_bytes(head_dim, mode))


def _rademacher_signs(dim: int, seed: int) -> list[float]:
    """Deterministic LCG Rademacher +-1 signs matching `crates/shardiokv-daemon/src/codecs.rs`."""
    s = seed & ((1 << 64) - 1)
    out = []
    for _ in range(dim):
        s = (s * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        out.append(1.0 if (s >> 63) == 0 else -1.0)
    return out


def _hadamard_matrix(dim: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(dim))


@functools.lru_cache(maxsize=32)
def _cached_rotations(
    head_dim: int, device_str: str, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(R_t, R)` cached on target device (`R @ R.T == I`, `x @ R_t == R x`)."""
    dev = torch.device(device_str)
    h = _hadamard_matrix(head_dim)
    s1 = torch.tensor(_rademacher_signs(head_dim, 0x51A0_0001), dtype=torch.float32)
    s2 = torch.tensor(_rademacher_signs(head_dim, 0x51A0_0002), dtype=torch.float32)
    r_mat = (h * s2.unsqueeze(0)) @ (h * s1.unsqueeze(0))
    r_t = r_mat.t().contiguous().to(device=dev, dtype=dtype)
    r_inv = r_mat.contiguous().to(device=dev, dtype=dtype)
    return r_t, r_inv


@functools.lru_cache(maxsize=16)
def _cached_centroids(
    device_str: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = torch.device(device_str)
    c4 = torch.tensor(LLOYD_MAX_4B, dtype=torch.float32, device=dev)
    t4 = torch.tensor(LLOYD_THRESH_4B, dtype=torch.float32, device=dev)
    c3 = torch.tensor(LLOYD_MAX_3B, dtype=torch.float32, device=dev)
    t3 = torch.tensor(LLOYD_THRESH_3B, dtype=torch.float32, device=dev)
    c2 = torch.tensor(LLOYD_MAX_2B, dtype=torch.float32, device=dev)
    t2 = torch.tensor(LLOYD_THRESH_2B, dtype=torch.float32, device=dev)
    return c4, t4, c3, t3, c2, t2


def _pack_3bit_u8(idx_u8: torch.Tensor) -> torch.Tensor:
    """Pack `[N, H, D]` 3-bit indices (0..7) into `[N, H, 3*D/8]` uint8."""
    n, h, d = idx_u8.shape
    g = idx_u8.view(n, h, d // 8, 8).to(torch.int32)
    acc = (
        g[..., 0]
        | (g[..., 1] << 3)
        | (g[..., 2] << 6)
        | (g[..., 3] << 9)
        | (g[..., 4] << 12)
        | (g[..., 5] << 15)
        | (g[..., 6] << 18)
        | (g[..., 7] << 21)
    )
    b0 = (acc & 0xFF).to(torch.uint8)
    b1 = ((acc >> 8) & 0xFF).to(torch.uint8)
    b2 = ((acc >> 16) & 0xFF).to(torch.uint8)
    return torch.stack([b0, b1, b2], dim=-1).reshape(n, h, (3 * d) // 8)


def _quantize_pack_torch(
    k_rot: torch.Tensor,  # [N, H_kv, D] float32
    v_rot: torch.Tensor,  # [N, H_kv, D] float32
    mode: str,
) -> torch.Tensor:
    """Vectorized PyTorch quantize + bitpack returning `[N, H_kv, slot_bytes]` uint8."""
    n, h_kv, d = k_rot.shape
    dev = k_rot.device
    _c4, t4, _c3, t3, _c2, t2 = _cached_centroids(str(dev))
    inv_sqrt_d = 1.0 / math.sqrt(float(d))

    k_scale = (torch.linalg.vector_norm(k_rot, dim=-1) * inv_sqrt_d).clamp_min(1e-6).contiguous()
    v_scale = (torch.linalg.vector_norm(v_rot, dim=-1) * inv_sqrt_d).clamp_min(1e-6).contiguous()
    k_normed = k_rot / k_scale.unsqueeze(-1)
    v_normed = v_rot / v_scale.unsqueeze(-1)

    slot_b = tq_slot_bytes(d, mode)
    packed = torch.empty((n, h_kv, slot_b), dtype=torch.uint8, device=dev)

    if mode == "turboquant35":
        # K: 6-bit symmetric uniform absmax quantization (-31..+31 -> 0..62), split into
        # low nibbles [0..D/2) + high 2-bit crumbs [D/2..3*D/4) + FP32 scale.
        k_scale = (k_rot.abs().amax(dim=-1) / 31.0).clamp_min(1e-6).contiguous()
        k_q = torch.floor(k_rot / k_scale.unsqueeze(-1) + 0.5).clamp(-31.0, 31.0).to(torch.int32)
        k_idx = (k_q + 31).to(torch.uint8)
        half_d = d // 2
        q_d = d // 4
        lo4 = k_idx & 0x0F
        packed[..., :half_d] = lo4[..., 0::2] | (lo4[..., 1::2] << 4)
        hi2 = ((k_idx >> 4) & 0x03).view(n, h_kv, q_d, 4)
        packed[..., half_d : half_d + q_d] = (
            hi2[..., 0] | (hi2[..., 1] << 2) | (hi2[..., 2] << 4) | (hi2[..., 3] << 6)
        )
        k_sc_off = half_d + q_d
        packed[..., k_sc_off : k_sc_off + 4] = k_scale.view(torch.uint8).view(n, h_kv, 4)

        v_idx = torch.bucketize(v_normed, t3).to(torch.uint8)
        v_off = k_sc_off + 4
        v_len = (3 * d) // 8
        packed[..., v_off : v_off + v_len] = _pack_3bit_u8(v_idx)
        packed[..., v_off + v_len : v_off + v_len + 4] = v_scale.view(torch.uint8).view(n, h_kv, 4)
    else:
        k_idx = torch.bucketize(k_normed, t3).to(torch.uint8)
        k_len = (3 * d) // 8
        packed[..., :k_len] = _pack_3bit_u8(k_idx)
        packed[..., k_len : k_len + 4] = k_scale.view(torch.uint8).view(n, h_kv, 4)

        v_idx = torch.bucketize(v_normed, t2).to(torch.uint8)
        v_g = v_idx.view(n, h_kv, d // 4, 4)
        v_bytes = v_g[..., 0] | (v_g[..., 1] << 2) | (v_g[..., 2] << 4) | (v_g[..., 3] << 6)
        v_off = k_len + 4
        q_d = d // 4
        packed[..., v_off : v_off + q_d] = v_bytes
        packed[..., v_off + q_d : v_off + q_d + 4] = v_scale.view(torch.uint8).view(n, h_kv, 4)

    return packed


if _HAS_TRITON:

    @triton.jit
    def _quant_4b(x):
        # Symmetric 4-bit N(0, 1) Lloyd-Max quantizer (exact thresholds matching LLOYD_THRESH_4B).
        ax = tl.abs(x)
        mag = (
            (ax >= 0.25822352).to(tl.int32)
            + (ax >= 0.52240365).to(tl.int32)
            + (ax >= 0.79955100).to(tl.int32)
            + (ax >= 1.09925060).to(tl.int32)
            + (ax >= 1.43710320).to(tl.int32)
            + (ax >= 1.84353445).to(tl.int32)
            + (ax >= 2.40080640).to(tl.int32)
        )
        return tl.where(x >= 0.0, 8 + mag, 7 - mag)

    @triton.jit
    def _quant_3b(x):
        ax = tl.abs(x)
        mag = (
            (ax >= 0.5005497).to(tl.int32)
            + (ax >= 1.0499573).to(tl.int32)
            + (ax >= 1.7479274).to(tl.int32)
        )
        return tl.where(x >= 0.0, 4 + mag, 3 - mag)

    @triton.jit
    def _quant_2b(x):
        ax = tl.abs(x)
        mag = (ax >= 0.9815988).to(tl.int32)
        return tl.where(x >= 0.0, 2 + mag, 1 - mag)

    @triton.jit
    def _tq_quantize_store_kernel(
        k_rot_ptr,        # [N, H_kv, D] fp32 or bf16
        v_rot_ptr,        # [N, H_kv, D] fp32 or bf16
        k_mean_ptr,       # [H_kv, D] fp32 (only read when HAS_MEAN=True)
        kv_cache_ptr,     # [num_blocks, block_size, H_kv, slot_bytes] uint8
        slot_map_ptr,     # [N] int64/int32 (-1 = padded/skip)
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_km_h,
        stride_kv_blk,
        stride_kv_pos,
        stride_kv_h,
        NUM_KV_HEADS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        IS_TQ35: tl.constexpr,
        HAS_MEAN: tl.constexpr,
    ):
        """Fused single-launch scale + quantize + bitpack + scatter into paged uint8 KV cache."""
        pid = tl.program_id(0)
        tok_idx = pid // NUM_KV_HEADS
        hkv_idx = pid % NUM_KV_HEADS

        slot = tl.load(slot_map_ptr + tok_idx).to(tl.int64)
        if slot < 0:
            return

        offs_d = tl.arange(0, HEAD_DIM)
        k_vec = tl.load(k_rot_ptr + tok_idx * stride_kn + hkv_idx * stride_kh + offs_d).to(tl.float32)
        if HAS_MEAN:
            km = tl.load(k_mean_ptr + hkv_idx * stride_km_h + offs_d).to(tl.float32)
            k_vec = k_vec - km
        v_vec = tl.load(v_rot_ptr + tok_idx * stride_vn + hkv_idx * stride_vh + offs_d).to(tl.float32)

        inv_d = 1.0 / HEAD_DIM
        k_scale = tl.maximum(tl.sqrt(tl.sum(k_vec * k_vec, axis=0) * inv_d), 1e-6)
        v_scale = tl.maximum(tl.sqrt(tl.sum(v_vec * v_vec, axis=0) * inv_d), 1e-6)
        k_norm = k_vec / k_scale
        v_norm = v_vec / v_scale

        phys_blk = slot // BLOCK_SIZE
        pos_in_blk = slot % BLOCK_SIZE
        base_ptr = (
            kv_cache_ptr
            + phys_blk * stride_kv_blk
            + pos_in_blk * stride_kv_pos
            + hkv_idx * stride_kv_h
        )

        if IS_TQ35:
            # K: 6-bit symmetric uniform absmax (-31..+31 -> 0..62)
            #    low nibbles [0..D/2) + high 2-bit crumbs [D/2..3*D/4) + FP32 scale
            k_scale = tl.maximum(tl.max(tl.abs(k_vec), axis=0) / 31.0, 1e-6)
            k_q = tl.minimum(tl.maximum(tl.floor(k_vec / k_scale + 0.5), -31.0), 31.0)
            k_idx = (k_q + 31.0).to(tl.int32)

            k_lo4 = k_idx & 0x0F
            k_lo, k_hi = tl.split(tl.reshape(k_lo4, [HEAD_DIM // 2, 2]))
            k_bytes = (k_lo | (k_hi << 4)).to(tl.uint8)
            tl.store(base_ptr + tl.arange(0, HEAD_DIM // 2), k_bytes)

            k_hi2 = (k_idx >> 4) & 0x03
            h_even, h_odd = tl.split(tl.reshape(k_hi2, [HEAD_DIM // 4, 2, 2]))
            h0, h2 = tl.split(h_even)
            h1, h3 = tl.split(h_odd)
            k_hi_bytes = (h0 | (h1 << 2) | (h2 << 4) | (h3 << 6)).to(tl.uint8)
            k_hi_off = HEAD_DIM // 2
            tl.store(base_ptr + k_hi_off + tl.arange(0, HEAD_DIM // 4), k_hi_bytes)

            k_sc_off = (3 * HEAD_DIM) // 4
            tl.store((base_ptr + k_sc_off).to(tl.pointer_type(tl.float32)), k_scale)

            # V: 3-bit (8 elems -> 3 bytes); tl.split splits the LAST axis (bit0 -> bit1 -> bit2).
            v_idx = _quant_3b(v_norm)
            v_even, v_odd = tl.split(tl.reshape(v_idx, [HEAD_DIM // 8, 2, 2, 2]))
            v04, v26 = tl.split(v_even)
            v15, v37 = tl.split(v_odd)
            e0, e4 = tl.split(v04)
            e2, e6 = tl.split(v26)
            e1, e5 = tl.split(v15)
            e3, e7 = tl.split(v37)
            acc24 = (
                e0
                | (e1 << 3)
                | (e2 << 6)
                | (e3 << 9)
                | (e4 << 12)
                | (e5 << 15)
                | (e6 << 18)
                | (e7 << 21)
            )
            v_off = k_sc_off + 4
            g_offs = tl.arange(0, HEAD_DIM // 8) * 3
            tl.store(base_ptr + v_off + g_offs, (acc24 & 0xFF).to(tl.uint8))
            tl.store(base_ptr + v_off + g_offs + 1, ((acc24 >> 8) & 0xFF).to(tl.uint8))
            tl.store(base_ptr + v_off + g_offs + 2, ((acc24 >> 16) & 0xFF).to(tl.uint8))
            v_sc_off = v_off + (3 * HEAD_DIM) // 8
            tl.store((base_ptr + v_sc_off).to(tl.pointer_type(tl.float32)), v_scale)
        else:
            # K: 3-bit (8 elems -> 3 bytes); tl.split splits the LAST axis (bit0 -> bit1 -> bit2).
            k_idx = _quant_3b(k_norm)
            k_even, k_odd = tl.split(tl.reshape(k_idx, [HEAD_DIM // 8, 2, 2, 2]))
            k04, k26 = tl.split(k_even)
            k15, k37 = tl.split(k_odd)
            e0, e4 = tl.split(k04)
            e2, e6 = tl.split(k26)
            e1, e5 = tl.split(k15)
            e3, e7 = tl.split(k37)
            acc24 = (
                e0
                | (e1 << 3)
                | (e2 << 6)
                | (e3 << 9)
                | (e4 << 12)
                | (e5 << 15)
                | (e6 << 18)
                | (e7 << 21)
            )
            g_offs = tl.arange(0, HEAD_DIM // 8) * 3
            tl.store(base_ptr + g_offs, (acc24 & 0xFF).to(tl.uint8))
            tl.store(base_ptr + g_offs + 1, ((acc24 >> 8) & 0xFF).to(tl.uint8))
            tl.store(base_ptr + g_offs + 2, ((acc24 >> 16) & 0xFF).to(tl.uint8))
            k_sc_off = (3 * HEAD_DIM) // 8
            tl.store((base_ptr + k_sc_off).to(tl.pointer_type(tl.float32)), k_scale)

            # V: 2-bit (4 elems/byte); tl.split splits the LAST axis (bit0 -> bit1).
            v_idx = _quant_2b(v_norm)
            v_even, v_odd = tl.split(tl.reshape(v_idx, [HEAD_DIM // 4, 2, 2]))
            v0, v2 = tl.split(v_even)
            v1, v3 = tl.split(v_odd)
            v_bytes = (v0 | (v1 << 2) | (v2 << 4) | (v3 << 6)).to(tl.uint8)
            v_off = k_sc_off + 4
            tl.store(base_ptr + v_off + tl.arange(0, HEAD_DIM // 4), v_bytes)
            v_sc_off = v_off + (HEAD_DIM // 4)
            tl.store((base_ptr + v_sc_off).to(tl.pointer_type(tl.float32)), v_scale)

    @triton.jit
    def _lut_4b(idx):
        is_pos = idx >= 8
        mag = tl.where(is_pos, idx - 8, 7 - idx)
        v = tl.where(mag == 0, 0.12839784, 0.0)
        v = tl.where(mag == 1, 0.3880492, v)
        v = tl.where(mag == 2, 0.6567581, v)
        v = tl.where(mag == 3, 0.9423439, v)
        v = tl.where(mag == 4, 1.2561573, v)
        v = tl.where(mag == 5, 1.6180491, v)
        v = tl.where(mag == 6, 2.0690198, v)
        v = tl.where(mag == 7, 2.732593, v)
        return tl.where(is_pos, v, -v)

    @triton.jit
    def _lut_3b(idx):
        is_pos = idx >= 4
        mag = tl.where(is_pos, idx - 4, 3 - idx)
        v = tl.where(mag == 0, 0.2450942, 0.0)
        v = tl.where(mag == 1, 0.7560052, v)
        v = tl.where(mag == 2, 1.3439093, v)
        v = tl.where(mag == 3, 2.1519456, v)
        return tl.where(is_pos, v, -v)

    @triton.jit
    def _lut_2b(idx):
        is_pos = idx >= 2
        mag = tl.where(is_pos, idx - 2, 1 - idx)
        v = tl.where(mag == 0, 0.45278004, 1.5104176)
        return tl.where(is_pos, v, -v)

    @triton.jit
    def _tq_paged_decode_splitk_kernel(
        q_rot_ptr,        # [B, H_q, D] bf16
        kv_cache_ptr,     # [num_blocks, block_size, H_kv, slot_bytes] uint8
        block_table_ptr,  # [B, max_blocks] int32
        seq_lens_ptr,     # [B] int32
        mid_o_ptr,        # [B, H_q, NUM_SPLITS, D] fp32
        mid_lse_ptr,      # [B, H_q, NUM_SPLITS] fp32
        stride_qb,
        stride_qh,
        stride_kv_blk,
        stride_kv_pos,
        stride_kv_h,
        stride_bt_b,
        stride_mo_b,
        stride_mo_h,
        stride_mo_s,
        stride_ml_b,
        stride_ml_h,
        scale,
        sliding_window,
        NUM_KV_HEADS: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        Q_TILE: tl.constexpr,     # >= 16 for BF16 TensorCore tl.dot
        BLOCK_N: tl.constexpr,    # 16 tokens per tile (divides BLOCK_SIZE -> 1 block_table load/tile!)
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        IS_TQ35: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        """Block-tiled (BLOCK_N=16) GQA-shared Split-K Triton paged decode in rotated TQ space."""
        pid_bhkv = tl.program_id(0)
        split_id = tl.program_id(1)

        b_idx = pid_bhkv // NUM_KV_HEADS
        hkv_idx = pid_bhkv % NUM_KV_HEADS
        hq_base = hkv_idx * GQA_GROUP

        seq_len = tl.load(seq_lens_ptr + b_idx)
        win_start = tl.where(sliding_window > 0, tl.maximum(0, seq_len - sliding_window), 0)

        win_tile = win_start // BLOCK_N
        total_tiles = tl.cdiv(seq_len, BLOCK_N)
        eff_tiles = tl.maximum(0, total_tiles - win_tile)
        tiles_per_split = tl.cdiv(eff_tiles, NUM_SPLITS)
        t_start = win_tile + split_id * tiles_per_split
        t_end = tl.minimum(total_tiles, t_start + tiles_per_split)

        offs_q = tl.arange(0, Q_TILE)
        mask_q = offs_q < GQA_GROUP
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n = tl.arange(0, BLOCK_N)

        # Load ALL GQA query heads for this KV head ONCE into registers: [Q_TILE, HEAD_DIM] bf16
        q_mat = tl.load(
            q_rot_ptr
            + b_idx * stride_qb
            + (hq_base + offs_q[:, None]) * stride_qh
            + offs_d[None, :],
            mask=mask_q[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        acc_o = tl.zeros([Q_TILE, HEAD_DIM], dtype=tl.float32)
        m_i = tl.full([Q_TILE], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([Q_TILE], dtype=tl.float32)

        # Precompute bit/byte index mappings once per CTA.
        if IS_TQ35:
            k_byte_off = offs_d >> 1
            k_nib_shift = (offs_d & 1) * 4
            k_hi_byte_off = (HEAD_DIM // 2) + (offs_d >> 2)
            k_hi_shift = (offs_d & 3) * 2
            k_sc_off = (3 * HEAD_DIM) // 4
            v_off = k_sc_off + 4
            v_grp = offs_d >> 3
            v_lane = offs_d & 7
            v_b0_off = v_off + v_grp * 3
            v_sc_off = v_off + (3 * HEAD_DIM) // 8
        else:
            k_grp = offs_d >> 3
            k_lane = offs_d & 7
            k_b0_off = k_grp * 3
            k_sc_off = (3 * HEAD_DIM) // 8
            v_off = k_sc_off + 4
            v_byte_off = v_off + (offs_d >> 2)
            v_bit_shift = (offs_d & 3) * 2
            v_sc_off = v_off + (HEAD_DIM // 4)

        for tile_idx in range(t_start, t_end):
            pos0 = tile_idx * BLOCK_N
            tok_pos = pos0 + offs_n
            mask_n = (tok_pos >= win_start) & (tok_pos < seq_len)

            # BLOCK_SIZE is always a multiple of BLOCK_N=16 -> all 16 tokens share ONE phys_blk!
            log_blk = pos0 // BLOCK_SIZE
            blk_off0 = pos0 % BLOCK_SIZE
            phys_blk = tl.load(block_table_ptr + b_idx * stride_bt_b + log_blk).to(tl.int64)
            row_base = (
                kv_cache_ptr
                + phys_blk * stride_kv_blk
                + (blk_off0 + offs_n) * stride_kv_pos
                + hkv_idx * stride_kv_h
            )

            k_scale = tl.load(
                (row_base + k_sc_off).to(tl.pointer_type(tl.float32)), mask=mask_n, other=0.0
            )
            v_scale = tl.load(
                (row_base + v_sc_off).to(tl.pointer_type(tl.float32)), mask=mask_n, other=0.0
            )

            if IS_TQ35:
                kb_lo = tl.load(
                    row_base[:, None] + k_byte_off[None, :], mask=mask_n[:, None], other=0
                ).to(tl.int32)
                kb_hi = tl.load(
                    row_base[:, None] + k_hi_byte_off[None, :], mask=mask_n[:, None], other=0
                ).to(tl.int32)
                k_idx = ((kb_lo >> k_nib_shift[None, :]) & 0x0F) | (
                    ((kb_hi >> k_hi_shift[None, :]) & 0x03) << 4
                )
                # Integers -31..+31 are bit-exact in bfloat16 (no LUT needed).
                k_unit = (k_idx.to(tl.float32) - 31.0).to(tl.bfloat16)

                vb0 = tl.load(
                    row_base[:, None] + v_b0_off[None, :], mask=mask_n[:, None], other=0
                ).to(tl.int32)
                vb1 = tl.load(
                    row_base[:, None] + v_b0_off[None, :] + 1, mask=mask_n[:, None], other=0
                ).to(tl.int32)
                vb2 = tl.load(
                    row_base[:, None] + v_b0_off[None, :] + 2, mask=mask_n[:, None], other=0
                ).to(tl.int32)
                v_acc24 = vb0 | (vb1 << 8) | (vb2 << 16)
                v_idx = (v_acc24 >> (v_lane[None, :] * 3)) & 0x07
                v_unit = _lut_3b(v_idx).to(tl.bfloat16)
            else:
                kb0 = tl.load(
                    row_base[:, None] + k_b0_off[None, :], mask=mask_n[:, None], other=0
                ).to(tl.int32)
                kb1 = tl.load(
                    row_base[:, None] + k_b0_off[None, :] + 1, mask=mask_n[:, None], other=0
                ).to(tl.int32)
                kb2 = tl.load(
                    row_base[:, None] + k_b0_off[None, :] + 2, mask=mask_n[:, None], other=0
                ).to(tl.int32)
                k_acc24 = kb0 | (kb1 << 8) | (kb2 << 16)
                k_idx = (k_acc24 >> (k_lane[None, :] * 3)) & 0x07
                k_unit = _lut_3b(k_idx).to(tl.bfloat16)

                vb = tl.load(
                    row_base[:, None] + v_byte_off[None, :], mask=mask_n[:, None], other=0
                ).to(tl.int32)
                v_idx = (vb >> v_bit_shift[None, :]) & 0x03
                v_unit = _lut_2b(v_idx).to(tl.bfloat16)

            # TensorCore BF16 GEMM: [Q_TILE, HEAD_DIM] @ [HEAD_DIM, BLOCK_N] -> [Q_TILE, BLOCK_N] fp32
            scores = tl.dot(q_mat, tl.trans(k_unit), out_dtype=tl.float32) * (k_scale[None, :] * scale)
            scores = tl.where(mask_n[None, :], scores, float("-inf"))

            tile_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            safe_m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - safe_m_new))
            p = tl.where(mask_n[None, :], tl.exp(scores - safe_m_new[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_v = (p * v_scale[None, :]).to(tl.bfloat16)
            acc_o = acc_o * alpha[:, None] + tl.dot(p_v, v_unit, out_dtype=tl.float32)
            m_i = m_new

        has_tokens = l_i > 0.0
        safe_l = tl.where(has_tokens, l_i, 1.0)
        out_o = tl.where(has_tokens[:, None], acc_o / safe_l[:, None], 0.0)
        out_lse = tl.where(has_tokens, m_i + tl.log(safe_l), float("-inf"))

        tl.store(
            mid_o_ptr
            + b_idx * stride_mo_b
            + (hq_base + offs_q[:, None]) * stride_mo_h
            + split_id * stride_mo_s
            + offs_d[None, :],
            out_o,
            mask=mask_q[:, None],
        )
        tl.store(
            mid_lse_ptr
            + b_idx * stride_ml_b
            + (hq_base + offs_q) * stride_ml_h
            + split_id,
            out_lse,
            mask=mask_q,
        )

    @triton.jit
    def _tq_reduce_splits_kernel(
        mid_o_ptr,    # [B, H_q, NUM_SPLITS, D] fp32
        mid_lse_ptr,  # [B, H_q, NUM_SPLITS] fp32
        out_ptr,      # [B, H_q, D] fp32
        stride_mo_b,
        stride_mo_h,
        stride_mo_s,
        stride_ml_b,
        stride_ml_h,
        stride_ob,
        stride_oh,
        NUM_Q_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        b_idx = pid_bh // NUM_Q_HEADS
        hq_idx = pid_bh % NUM_Q_HEADS
        offs_d = tl.arange(0, HEAD_DIM)

        m_max = float("-inf")
        for s in range(NUM_SPLITS):
            l_s = tl.load(mid_lse_ptr + b_idx * stride_ml_b + hq_idx * stride_ml_h + s)
            m_max = tl.maximum(m_max, l_s)

        all_empty = m_max == float("-inf")
        safe_max = tl.where(all_empty, 0.0, m_max)

        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
        denom = 0.0
        for s in range(NUM_SPLITS):
            l_s = tl.load(mid_lse_ptr + b_idx * stride_ml_b + hq_idx * stride_ml_h + s)
            w_s = tl.where(l_s == float("-inf"), 0.0, tl.exp(l_s - safe_max))
            o_s = tl.load(
                mid_o_ptr + b_idx * stride_mo_b + hq_idx * stride_mo_h + s * stride_mo_s + offs_d
            )
            acc += w_s * o_s
            denom += w_s

        inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        tl.store(out_ptr + b_idx * stride_ob + hq_idx * stride_oh + offs_d, acc * inv_d)


def tq_quantize_and_store_paged(
    key: torch.Tensor,          # [N, H_kv, D] BF16/FP16
    value: torch.Tensor,        # [N, H_kv, D] BF16/FP16
    kv_cache: torch.Tensor,     # [num_blocks, block_size, H_kv, slot_bytes] uint8
    slot_mapping: torch.Tensor, # [N] int64/int32 (-1 = padded/skip)
    mode: str = "turboquant35",
    k_mean_rot: Optional[torch.Tensor] = None,  # Optional immutable [1, H_kv, D] fp32 key mean
) -> None:
    """Rotate, TurboQuant-pack, and scatter `(key, value)` directly into vLLM's paged uint8 KV cache."""
    m = normalize_tq_mode(mode)
    if key.ndim != 3:
        raise ValueError(f"TurboQuant key must be 3D [N, H_kv, D], got {tuple(key.shape)}")
    n, h_kv, d = key.shape
    if value.shape != key.shape:
        raise ValueError(f"TurboQuant key shape {tuple(key.shape)} != value shape {tuple(value.shape)}")
    if value.device != key.device or kv_cache.device != key.device:
        raise ValueError(
            f"TurboQuant tensors must share device: key={key.device}, value={value.device}, kv_cache={kv_cache.device}"
        )
    if slot_mapping.ndim != 1 or slot_mapping.shape[0] != n:
        raise ValueError(
            f"TurboQuant slot_mapping must be 1D of length {n}, got {tuple(slot_mapping.shape)}"
        )
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"TurboQuant slot_mapping must be int32 or int64, got {slot_mapping.dtype}")
    if slot_mapping.device != key.device:
        raise ValueError(
            f"TurboQuant slot_mapping device ({slot_mapping.device}) != key device ({key.device})"
        )
    _validate_tq_kv_cache(kv_cache, d, h_kv, m, require_block_mult16=False)
    if n == 0:
        return
    r_t, _r_inv = _cached_rotations(d, str(key.device), key.dtype)
    k_rot = torch.matmul(key, r_t)
    v_rot = torch.matmul(value, r_t)

    if _HAS_TRITON and key.is_cuda:
        k_rot_c = k_rot.contiguous()
        v_rot_c = v_rot.contiguous()
        slot_map_c = slot_mapping.contiguous()
        has_mean = k_mean_rot is not None
        km_2d = k_mean_rot[0].contiguous() if has_mean else k_rot_c[0]
        block_size = kv_cache.shape[1]
        _tq_quantize_store_kernel[(n * h_kv,)](
            k_rot_c,
            v_rot_c,
            km_2d,
            kv_cache,
            slot_map_c,
            k_rot_c.stride(0),
            k_rot_c.stride(1),
            v_rot_c.stride(0),
            v_rot_c.stride(1),
            km_2d.stride(0),
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
            NUM_KV_HEADS=h_kv,
            BLOCK_SIZE=block_size,
            HEAD_DIM=d,
            IS_TQ35=(m == "turboquant35"),
            HAS_MEAN=has_mean,
        )
        return

    k_rot_f = k_rot.to(torch.float32)
    if k_mean_rot is not None:
        k_rot_f = k_rot_f - k_mean_rot
    v_rot_f = v_rot.to(torch.float32)
    packed = _quantize_pack_torch(k_rot_f, v_rot_f, m)

    block_size = kv_cache.shape[1]
    slots = slot_mapping.to(torch.long)
    valid = slots >= 0
    if not bool(valid.all()):
        slots = slots[valid]
        packed = packed[valid]
    if slots.numel() > 0:
        blk_idx = slots // block_size
        pos_idx = slots % block_size
        kv_cache[blk_idx, pos_idx] = packed


def tq_dequantize_slots_rotated(
    packed: torch.Tensor,  # [..., slot_bytes] uint8
    head_dim: int,
    mode: str = "turboquant35",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack `[..., slot_bytes]` into rotated `(k_hat, v_hat)` FP32."""
    m = normalize_tq_mode(mode)
    d = int(head_dim)
    expected_slot_b = tq_slot_bytes(d, m)
    if packed.dtype != torch.uint8:
        raise ValueError(f"TurboQuant packed slots must be uint8, got {packed.dtype}")
    if packed.shape[-1] != expected_slot_b:
        raise ValueError(
            f"TurboQuant packed width {packed.shape[-1]} != expected {expected_slot_b} for mode={m}, head_dim={d}"
        )
    lead_shape = packed.shape[:-1]
    dev = packed.device
    c4, _t4, c3, _t3, c2, _t2 = _cached_centroids(str(dev))

    if m == "turboquant35":
        half_d = d // 2
        q_d = d // 4
        k_lo_bytes = packed[..., :half_d]
        lo_nib = k_lo_bytes & 0x0F
        hi_nib = (k_lo_bytes >> 4) & 0x0F
        k_lo4 = torch.stack([lo_nib, hi_nib], dim=-1).reshape(*lead_shape, d).to(torch.int32)
        k_hi_bytes = packed[..., half_d : half_d + q_d]
        k_hi2 = (
            torch.stack([(k_hi_bytes >> (2 * j)) & 0x03 for j in range(4)], dim=-1)
            .reshape(*lead_shape, d)
            .to(torch.int32)
        )
        k_q = ((k_lo4 | (k_hi2 << 4)) - 31).to(torch.float32)
        k_sc_off = half_d + q_d
        k_scale = packed[..., k_sc_off : k_sc_off + 4].contiguous().view(torch.float32)
        k_hat = k_q * k_scale

        v_off = k_sc_off + 4
        v_len = (3 * d) // 8
        v_b = packed[..., v_off : v_off + v_len].reshape(*lead_shape, d // 8, 3).to(torch.int32)
        acc = v_b[..., 0] | (v_b[..., 1] << 8) | (v_b[..., 2] << 16)
        v_idx = torch.stack([(acc >> (3 * j)) & 0x07 for j in range(8)], dim=-1).reshape(*lead_shape, d).long()
        v_scale = packed[..., v_off + v_len : v_off + v_len + 4].contiguous().view(torch.float32)
        v_hat = c3[v_idx] * v_scale
    else:
        k_len = (3 * d) // 8
        k_b = packed[..., :k_len].reshape(*lead_shape, d // 8, 3).to(torch.int32)
        k_acc = k_b[..., 0] | (k_b[..., 1] << 8) | (k_b[..., 2] << 16)
        k_idx = torch.stack([(k_acc >> (3 * j)) & 0x07 for j in range(8)], dim=-1).reshape(*lead_shape, d).long()
        k_scale = packed[..., k_len : k_len + 4].contiguous().view(torch.float32)
        k_hat = c3[k_idx] * k_scale

        v_off = k_len + 4
        q_d = d // 4
        v_b = packed[..., v_off : v_off + q_d]
        v_idx = torch.stack([(v_b >> (2 * j)) & 0x03 for j in range(4)], dim=-1).reshape(*lead_shape, d).long()
        v_scale = packed[..., v_off + q_d : v_off + q_d + 4].contiguous().view(torch.float32)
        v_hat = c2[v_idx] * v_scale

    return k_hat, v_hat


def _select_num_splits(batch_size: int, max_seq_len: int) -> int:
    if max_seq_len <= 128 or batch_size >= 64:
        return 1
    if max_seq_len <= 512:
        return 4 if batch_size <= 8 else 2
    if max_seq_len <= 4096:
        return 8 if batch_size <= 16 else 4
    return 16 if batch_size <= 16 else 8


def tq_paged_decode_attention(
    query: torch.Tensor,         # [B, H_q, D] BF16/FP16
    kv_cache: torch.Tensor,      # [num_blocks, block_size, H_kv, slot_bytes] uint8
    block_tables: torch.Tensor,  # [B, max_blocks] int32
    seq_lens: torch.Tensor,      # [B] int32
    scale: float,
    mode: str = "turboquant35",
    sliding_window: Optional[int] = None,
    num_splits: Optional[int] = None,
    max_seq_len_hint: Optional[int] = None,
) -> torch.Tensor:
    """Block-tiled GQA-shared Split-K Paged Decode Attention directly over TurboQuant HBM KV."""
    m = normalize_tq_mode(mode)
    b, h_q, d = query.shape
    _num_blocks, block_size, h_kv, _slot_b = kv_cache.shape
    if h_kv <= 0 or h_q <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"TurboQuant decode requires num_heads ({h_q}) divisible by num_kv_heads ({h_kv})")
    _validate_tq_kv_cache(
        kv_cache, d, h_kv, m, require_block_mult16=bool(_HAS_TRITON and query.is_cuda)
    )
    if b == 0:
        return torch.empty_like(query)

    r_t, r_inv = _cached_rotations(d, str(query.device), query.dtype)
    q_rot = torch.matmul(query, r_t)  # [B, H_q, D]
    sw = int(sliding_window) if (sliding_window is not None and sliding_window > 0) else 0

    if _HAS_TRITON and query.is_cuda:
        q_rot_bf16 = q_rot.to(torch.bfloat16).contiguous()
        if num_splits is None:
            if max_seq_len_hint is not None:
                ns = _select_num_splits(b, int(max_seq_len_hint))
            elif torch.cuda.is_current_stream_capturing():
                # Avoid host sync during CUDA Graph capture; pick fixed split count.
                ns = 8 if b <= 16 else 4
            else:
                ns = _select_num_splits(b, int(seq_lens.max().item()))
        else:
            ns = max(1, int(num_splits))

        gqa = h_q // h_kv
        q_tile = max(16, triton.next_power_of_2(gqa))
        mid_o = torch.empty((b, h_q, ns, d), dtype=torch.float32, device=query.device)
        mid_lse = torch.empty((b, h_q, ns), dtype=torch.float32, device=query.device)
        bt_i32 = block_tables if block_tables.dtype == torch.int32 and block_tables.is_contiguous() else block_tables.to(torch.int32).contiguous()
        sl_i32 = seq_lens if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous() else seq_lens.to(torch.int32).contiguous()

        _tq_paged_decode_splitk_kernel[(b * h_kv, ns)](
            q_rot_bf16,
            kv_cache,
            bt_i32,
            sl_i32,
            mid_o,
            mid_lse,
            q_rot_bf16.stride(0),
            q_rot_bf16.stride(1),
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
            bt_i32.stride(0),
            mid_o.stride(0),
            mid_o.stride(1),
            mid_o.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            float(scale),
            sw,
            NUM_KV_HEADS=h_kv,
            GQA_GROUP=gqa,
            Q_TILE=q_tile,
            BLOCK_N=16,
            BLOCK_SIZE=block_size,
            HEAD_DIM=d,
            IS_TQ35=(m == "turboquant35"),
            NUM_SPLITS=ns,
        )
        if ns == 1:
            o_rot = mid_o[:, :, 0, :]
        else:
            o_rot = torch.empty((b, h_q, d), dtype=torch.float32, device=query.device)
            _tq_reduce_splits_kernel[(b * h_q,)](
                mid_o,
                mid_lse,
                o_rot,
                mid_o.stride(0),
                mid_o.stride(1),
                mid_o.stride(2),
                mid_lse.stride(0),
                mid_lse.stride(1),
                o_rot.stride(0),
                o_rot.stride(1),
                NUM_Q_HEADS=h_q,
                HEAD_DIM=d,
                NUM_SPLITS=ns,
            )
        return torch.matmul(o_rot.to(query.dtype), r_inv)

    # Pure PyTorch reference fallback
    q_rot_f = q_rot.to(torch.float32)
    gqa = h_q // h_kv
    out_rot = torch.zeros((b, h_q, d), dtype=torch.float32, device=query.device)
    bt_cpu = block_tables.detach().cpu().tolist()
    sl_cpu = seq_lens.detach().cpu().tolist()
    for bi in range(b):
        slen = int(sl_cpu[bi])
        w_start = max(0, slen - sw) if sw > 0 else 0
        if slen <= w_start:
            continue
        num_blks = (slen + block_size - 1) // block_size
        blk_ids = torch.tensor(bt_cpu[bi][:num_blks], dtype=torch.long, device=query.device)
        packed_seq = kv_cache[blk_ids].reshape(-1, h_kv, kv_cache.shape[-1])[w_start:slen]
        k_hat, v_hat = tq_dequantize_slots_rotated(packed_seq, d, m)
        k_h = k_hat.permute(1, 0, 2).repeat_interleave(gqa, dim=0)
        v_h = v_hat.permute(1, 0, 2).repeat_interleave(gqa, dim=0)

        qr = q_rot_f[bi].unsqueeze(1)  # [H_q, 1, D]
        logits = torch.bmm(qr, k_h.transpose(1, 2)).squeeze(1) * float(scale)
        probs = torch.softmax(logits, dim=-1).unsqueeze(1)
        out_rot[bi] = torch.bmm(probs, v_h).squeeze(1)

    return torch.matmul(out_rot.to(query.dtype), r_inv)


def tq_paged_prefill_with_history(
    query: torch.Tensor,            # [Q, H_q, D] BF16/FP16
    key_cur: torch.Tensor,          # [Q, H_kv, D] BF16/FP16
    value_cur: torch.Tensor,        # [Q, H_kv, D] BF16/FP16
    kv_cache: torch.Tensor,         # [num_blocks, block_size, H_kv, slot_bytes] uint8
    block_table_row: torch.Tensor,  # [max_blocks] int32
    seq_len: int,
    scale: float,
    mode: str = "turboquant35",
    sliding_window: Optional[int] = None,
    k_mean_rot: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Chunked prefill over `[TurboQuant cached history | uncompressed active chunk]`."""
    from .lse_merge import merge_lse_2way, sdpa_with_lse

    q_len, h_q, d = query.shape
    past_len = max(0, int(seq_len) - q_len)
    sw = int(sliding_window) if (sliding_window is not None and sliding_window > 0) else 0

    q_bh = query.transpose(0, 1).unsqueeze(0)
    k_bh = key_cur.transpose(0, 1).unsqueeze(0)
    v_bh = value_cur.transpose(0, 1).unsqueeze(0)

    if past_len == 0:
        n_rep = h_q // key_cur.shape[1]
        k_exp = k_bh.repeat_interleave(n_rep, dim=1)
        v_exp = v_bh.repeat_interleave(n_rep, dim=1)
        if sw > 0 and q_len > sw:
            qi = torch.arange(q_len, device=query.device)[:, None]
            ki = torch.arange(q_len, device=query.device)[None, :]
            mask = (ki <= qi) & (ki > qi - sw)
            out = torch.nn.functional.scaled_dot_product_attention(
                q_bh, k_exp, v_exp, attn_mask=mask.unsqueeze(0).unsqueeze(0), scale=scale
            )
        else:
            out = torch.nn.functional.scaled_dot_product_attention(
                q_bh, k_exp, v_exp, is_causal=(q_len > 1), scale=scale
            )
        return out[0].transpose(0, 1).contiguous()

    m = normalize_tq_mode(mode)
    _num_blocks, block_size, h_kv, slot_b = kv_cache.shape
    if h_kv <= 0 or h_q <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"TurboQuant prefill requires num_heads ({h_q}) divisible by num_kv_heads ({h_kv})")
    _validate_tq_kv_cache(kv_cache, d, h_kv, m, require_block_mult16=False)
    gqa = h_q // h_kv
    r_t, r_inv = _cached_rotations(d, str(query.device), query.dtype)

    out_cur, lse_cur = sdpa_with_lse(
        q_bh,
        k_bh,
        v_bh,
        scale=scale,
        is_causal=True,
        sliding_window=(sw if sw > 0 else None),
    )

    win_start = max(0, past_len - sw + 1) if sw > 0 else 0
    if past_len <= win_start:
        return out_cur[0].transpose(0, 1).contiguous()

    q_rot = torch.matmul(query, r_t).to(torch.float32).transpose(0, 1).contiguous()  # [H_q, Q, D]

    # Tile across BOTH history tokens and active query tokens so peak temporary logits/probs
    # memory remains bounded O(1) even on large chunked prefills (e.g. Q=2048+).
    tile_tokens = max(block_size, (512 // block_size) * block_size)
    q_tile = 256
    hist_o_rot = torch.zeros((h_q, q_len, d), dtype=torch.float32, device=query.device)
    hist_lse = torch.full((h_q, q_len), float("-inf"), dtype=torch.float32, device=query.device)

    for t_start in range(win_start, past_len, tile_tokens):
        t_end = min(past_len, t_start + tile_tokens)
        blk_s = t_start // block_size
        blk_e = (t_end + block_size - 1) // block_size
        blk_ids = block_table_row[blk_s:blk_e].to(torch.long)
        packed_tile = kv_cache[blk_ids].reshape(-1, h_kv, slot_b)
        off0 = t_start - blk_s * block_size
        packed_tile = packed_tile[off0 : off0 + (t_end - t_start)]

        k_hat, v_hat = tq_dequantize_slots_rotated(packed_tile, d, m)
        k_h = k_hat.permute(1, 0, 2).repeat_interleave(gqa, dim=0)
        v_h = v_hat.permute(1, 0, 2).repeat_interleave(gqa, dim=0)
        k_ht = k_h.transpose(1, 2)
        ki = torch.arange(t_start, t_end, device=query.device)[None, :] if sw > 0 else None

        for q_start in range(0, q_len, q_tile):
            q_end = min(q_len, q_start + q_tile)
            if sw > 0 and (past_len + q_start) - sw >= (t_end - 1):
                # All remaining queries in [q_start, q_len) are past the sliding window for this tile.
                break
            logits = torch.bmm(q_rot[:, q_start:q_end, :], k_ht) * float(scale)
            if sw > 0 and ki is not None:
                qi = (past_len + torch.arange(q_start, q_end, device=query.device))[:, None]
                logits = logits.masked_fill((ki <= qi - sw).unsqueeze(0), float("-inf"))

            tile_lse = torch.logsumexp(logits, dim=-1)
            tile_empty = torch.isneginf(tile_lse)
            safe_lse = torch.where(tile_empty, torch.zeros_like(tile_lse), tile_lse)
            probs = torch.where(
                tile_empty.unsqueeze(-1),
                torch.zeros_like(logits),
                torch.exp(logits - safe_lse.unsqueeze(-1)),
            )
            tile_o = torch.bmm(probs, v_h)

            merged_o, merged_lse = merge_lse_2way(
                hist_o_rot[:, q_start:q_end, :].contiguous(),
                hist_lse[:, q_start:q_end].contiguous(),
                tile_o,
                tile_lse,
                return_lse=True,
            )
            hist_o_rot[:, q_start:q_end, :] = merged_o
            hist_lse[:, q_start:q_end] = merged_lse

    if k_mean_rot is not None:
        km_exp = k_mean_rot[0].repeat_interleave(gqa, dim=0)
        mean_bias = (q_rot * km_exp.unsqueeze(1)).sum(dim=-1) * float(scale)
        hist_lse = torch.where(torch.isneginf(hist_lse), hist_lse, hist_lse + mean_bias)

    out_hist = torch.matmul(hist_o_rot.to(query.dtype), r_inv).unsqueeze(0)
    merged = merge_lse_2way(out_hist, hist_lse.unsqueeze(0), out_cur, lse_cur)
    return merged[0].transpose(0, 1).contiguous()
