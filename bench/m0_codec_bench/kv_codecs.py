"""Milestone 0 KV-cache codecs: BF16, FP8, KIVI-INT4, TurboQuant (FWHT+Lloyd-Max+QJL), and KVTC (PCA+DP+DEFLATE).

All codecs accept and return standard `[n_layers, 2, n_kv_heads, seq_len, head_dim]` BF16 CUDA tensors
so decompressed caches can be injected directly back into a live Hugging Face Transformer for
end-to-end perplexity and multi-needle recall evaluation.
"""

from __future__ import annotations

import math
import time
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Exact Lloyd-Max scalar quantization centroids & distortion for N(0, 1)
# (Max 1960 / Lloyd 1982 optimal quantizers for unit Gaussian)
# ---------------------------------------------------------------------------
LLOYD_MAX_CENTROIDS: Dict[int, List[float]] = {
    1: [-0.79788456, 0.79788456],
    2: [-1.51041761, -0.45278004, 0.45278004, 1.51041761],
    3: [
        -2.15194567,
        -1.34390927,
        -0.75600525,
        -0.24509416,
        0.24509416,
        0.75600525,
        1.34390927,
        2.15194567,
    ],
    4: [
        -2.73259292,
        -2.06901980,
        -1.61804917,
        -1.25615730,
        -0.94234389,
        -0.65675809,
        -0.38804921,
        -0.12839784,
        0.12839784,
        0.38804921,
        0.65675809,
        0.94234389,
        1.25615730,
        1.61804917,
        2.06901980,
        2.73259292,
    ],
}

# Normalized MSE distortion E[(X - Q(X))^2] for X ~ N(0, 1) at b bits
GAUSSIAN_MSE_DISTORTION: Dict[int, float] = {
    0: 1.0,
    1: 0.36338,
    2: 0.11748,
    3: 0.03454,
    4: 0.009497,
    6: 0.00067,
    8: 0.000043,
}


def _centroids_and_thresholds(bits: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if bits in LLOYD_MAX_CENTROIDS:
        c = torch.tensor(LLOYD_MAX_CENTROIDS[bits], dtype=torch.float32, device=device)
    else:
        # Uniform clipped quantizer for 6/8 bits over [-3.5, 3.5]
        levels = 1 << bits
        c = torch.linspace(-3.5, 3.5, levels, dtype=torch.float32, device=device)
    thresholds = 0.5 * (c[:-1] + c[1:])
    return c, thresholds


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform (orthogonal, O(d log d), power-of-2 last dim)
# ---------------------------------------------------------------------------
def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized orthonormal Fast Walsh-Hadamard Transform along the last dimension."""
    d = x.shape[-1]
    assert (d & (d - 1)) == 0 and d > 0, f"FWHT requires power-of-2 dim, got {d}"
    orig_shape = x.shape
    h = x.reshape(-1, d)
    step = 1
    while step < d:
        h = h.view(-1, d // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2)
        step *= 2
    return h.reshape(orig_shape) * (1.0 / math.sqrt(d))


def random_signs(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    s = torch.randint(0, 2, (dim,), generator=g, dtype=torch.int8)
    return (s.to(torch.float32) * 2.0 - 1.0).to(device)


# ---------------------------------------------------------------------------
# RoPE unapply / apply helpers (matches HuggingFace rotate_half convention)
# ---------------------------------------------------------------------------
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to k: [..., seq_len, head_dim] using cos, sin: [seq_len, head_dim]."""
    return (k * cos) + (_rotate_half(k) * sin)


def unapply_rope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact inverse of apply_rope (rotation by -theta)."""
    return (k * cos) - (_rotate_half(k) * sin)


# ---------------------------------------------------------------------------
# Bit-packing helpers (exact byte accounting)
# ---------------------------------------------------------------------------
def pack_indices_bytes(indices_u8: np.ndarray, bits: int) -> bytes:
    """Pack integer indices in [0, 2^bits - 1] tightly to exact bit-packed bytes."""
    flat = indices_u8.reshape(-1).astype(np.uint8, copy=False)
    n = flat.size
    if bits == 0 or n == 0:
        return b""
    if bits == 8:
        return flat.tobytes()
    if bits == 4:
        if n % 2:
            flat = np.pad(flat, (0, 1))
        packed = (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)
        return packed.tobytes()
    if bits == 2:
        rem = (-n) % 4
        if rem:
            flat = np.pad(flat, (0, rem))
        packed = (
            (flat[0::4] & 0x03)
            | ((flat[1::4] & 0x03) << 2)
            | ((flat[2::4] & 0x03) << 4)
            | ((flat[3::4] & 0x03) << 6)
        )
        return packed.tobytes()
    if bits == 1:
        return np.packbits(flat & 1).tobytes()
    # General bitwidth (3, 6, etc.) via numpy unpackbits -> packbits
    bit_planes = [(flat >> b) & 1 for b in range(bits)]
    stacked = np.stack(bit_planes, axis=-1).reshape(-1)
    return np.packbits(stacked).tobytes()


# ---------------------------------------------------------------------------
# Codec result container
# ---------------------------------------------------------------------------
@dataclass
class CodecRunStats:
    name: str
    raw_bytes: int
    packed_bytes: int
    deflate_bytes: int
    gpu_encode_ms: float
    gpu_decode_ms: float
    cpu_entropy_encode_ms: float = 0.0
    cpu_entropy_decode_ms: float = 0.0
    calib_artifact_bytes: int = 0
    notes: Dict[str, float] = field(default_factory=dict)

    @property
    def packed_ratio(self) -> float:
        return self.raw_bytes / max(self.packed_bytes, 1)

    @property
    def deflate_ratio(self) -> float:
        return self.raw_bytes / max(self.deflate_bytes, 1)

    @property
    def gpu_encode_gbps(self) -> float:
        return (self.raw_bytes / 1e9) / max(self.gpu_encode_ms / 1e3, 1e-9)

    @property
    def gpu_decode_gbps(self) -> float:
        return (self.raw_bytes / 1e9) / max(self.gpu_decode_ms / 1e3, 1e-9)


def _sync_cuda_ms(fn) -> Tuple[object, float]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        torch.cuda.synchronize()
        return out, float(start.elapsed_time(end))
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000.0


def _split_protected(
    kv: torch.Tensor, sink_tokens: int, tail_tokens: int
) -> Tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor], int]:
    """Split [L, 2, H, T, D] into (sink, middle, tail, protected_bytes)."""
    seq_len = kv.shape[3]
    if sink_tokens + tail_tokens >= seq_len:
        return kv, kv[:, :, :, 0:0, :], None, kv.numel() * kv.element_size()
    sink = kv[:, :, :, :sink_tokens, :] if sink_tokens > 0 else None
    tail = kv[:, :, :, seq_len - tail_tokens :, :] if tail_tokens > 0 else None
    mid = kv[:, :, :, sink_tokens : seq_len - tail_tokens, :]
    prot_bytes = 0
    if sink is not None:
        prot_bytes += sink.numel() * sink.element_size()
    if tail is not None:
        prot_bytes += tail.numel() * tail.element_size()
    return sink, mid, tail, prot_bytes


def _stitch_protected(
    sink: Optional[torch.Tensor], mid: torch.Tensor, tail: Optional[torch.Tensor]
) -> torch.Tensor:
    parts = [p for p in (sink, mid, tail) if p is not None and p.shape[3] > 0]
    return torch.cat(parts, dim=3)


# ---------------------------------------------------------------------------
# 1. BF16 Baseline
# ---------------------------------------------------------------------------
class Bf16BaselineCodec:
    name = "bf16_baseline"

    def roundtrip(self, kv: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, CodecRunStats]:
        raw = kv.numel() * kv.element_size()
        return kv.clone(), CodecRunStats(
            name=self.name,
            raw_bytes=raw,
            packed_bytes=raw,
            deflate_bytes=raw,
            gpu_encode_ms=0.0,
            gpu_decode_ms=0.0,
        )


# ---------------------------------------------------------------------------
# 2. FP8 E4M3 Codec
# ---------------------------------------------------------------------------
class Fp8E4m3Codec:
    name = "fp8_e4m3"

    def roundtrip(self, kv: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, CodecRunStats]:
        raw = kv.numel() * kv.element_size()

        def enc():
            # Per-(layer, kv, head, token) absmax scale into FP8 E4M3 range [-448, 448]
            amax = kv.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            scale = (amax / 448.0).to(torch.float16)
            q = (kv.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return q, scale

        def dec(payload):
            q, scale = payload
            return (q.float() * scale.float()).to(kv.dtype)

        # Warmup once
        _ = dec(enc())
        payload, enc_ms = _sync_cuda_ms(enc)
        recon, dec_ms = _sync_cuda_ms(lambda: dec(payload))
        q, scale = payload
        packed = q.numel() * 1 + scale.numel() * 2
        return recon, CodecRunStats(
            name=self.name,
            raw_bytes=raw,
            packed_bytes=packed,
            deflate_bytes=packed,
            gpu_encode_ms=enc_ms,
            gpu_decode_ms=dec_ms,
        )


# ---------------------------------------------------------------------------
# 3. KIVI-style Group-wise INT4 Codec (per-channel K, per-token V)
# ---------------------------------------------------------------------------
class Int4KiviCodec:
    def __init__(self, group_size: int = 64, sink_tokens: int = 4, tail_tokens: int = 128):
        self.group_size = group_size
        self.sink_tokens = sink_tokens
        self.tail_tokens = tail_tokens
        self.name = f"int4_kivi_g{group_size}"

    def roundtrip(self, kv: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, CodecRunStats]:
        raw = kv.numel() * kv.element_size()
        sink, mid, tail, prot_bytes = _split_protected(kv, self.sink_tokens, self.tail_tokens)
        if mid.shape[3] == 0:
            return kv.clone(), CodecRunStats(self.name, raw, raw, raw, 0.0, 0.0)

        gs = self.group_size

        def _q_asym(x: torch.Tensor, dim: int):
            mn = x.amin(dim=dim, keepdim=True)
            mx = x.amax(dim=dim, keepdim=True)
            scale = ((mx - mn) / 15.0).clamp(min=1e-7).to(torch.float16)
            zp = mn.to(torch.float16)
            q = ((x - zp.float()) / scale.float()).round().clamp(0, 15).to(torch.uint8)
            return q, scale, zp

        def enc():
            k = mid[:, 0].float()  # [L, H, T, D]
            v = mid[:, 1].float()
            L, H, T, D = k.shape
            pad = (-T) % gs
            if pad:
                k_pad = torch.nn.functional.pad(k, (0, 0, 0, pad))
            else:
                k_pad = k
            # Per-channel K along token groups of size gs
            k_grp = k_pad.view(L, H, -1, gs, D)
            kq, ks, kz = _q_asym(k_grp, dim=3)
            # Per-token V along head_dim groups of size gs
            v_grp = v.view(L, H, T, D // gs, gs)
            vq, vs, vz = _q_asym(v_grp, dim=-1)
            return (kq, ks, kz, vq, vs, vz, T, D)

        def dec(p):
            kq, ks, kz, vq, vs, vz, T, D = p
            k_rec = (kq.float() * ks.float() + kz.float()).reshape(kq.shape[0], kq.shape[1], -1, D)[
                :, :, :T, :
            ]
            v_rec = (vq.float() * vs.float() + vz.float()).reshape(vq.shape[0], vq.shape[1], T, D)
            return torch.stack((k_rec, v_rec), dim=1).to(kv.dtype)

        _ = dec(enc())
        p, enc_ms = _sync_cuda_ms(enc)
        mid_rec, dec_ms = _sync_cuda_ms(lambda: dec(p))
        kq, ks, kz, vq, vs, vz, _, _ = p
        # Exact packed byte count: 4 bits/elem + fp16 scale + fp16 zp + protected window
        packed = (
            (kq.numel() + 1) // 2
            + (vq.numel() + 1) // 2
            + (ks.numel() + kz.numel() + vs.numel() + vz.numel()) * 2
            + prot_bytes
        )
        recon = _stitch_protected(sink, mid_rec, tail)
        return recon, CodecRunStats(
            name=self.name,
            raw_bytes=raw,
            packed_bytes=packed,
            deflate_bytes=packed,
            gpu_encode_ms=enc_ms,
            gpu_decode_ms=dec_ms,
        )


# ---------------------------------------------------------------------------
# 4. TurboQuant Codec (Haar Orthogonal Rotation + Per-Chunk Centering + Lloyd-Max + optional QJL)
#    Reference: Google Research ICLR 2026 (arXiv:2504.19874)
# ---------------------------------------------------------------------------
def haar_orthogonal(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic Haar-random orthogonal matrix Q in R^{dim x dim}."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn((dim, dim), generator=g, dtype=torch.float32))
    # Fix QR sign ambiguity for true Haar distribution
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    return (q * d).contiguous().to(device)


class TurboQuantCodec:
    """Data-oblivious online vector quantization via chunk-centered Haar rotation + Lloyd-Max + optional QJL."""

    def __init__(
        self,
        bits_k: int = 3,
        bits_v: int = 3,
        qjl_on_k: bool = False,
        chunk_tokens: int = 256,
        sink_tokens: int = 4,
        tail_tokens: int = 128,
        measure_deflate: bool = True,
        seed: int = 42,
    ):
        self.bits_k = bits_k
        self.bits_v = bits_v
        self.qjl_on_k = qjl_on_k
        self.chunk_tokens = chunk_tokens
        self.sink_tokens = sink_tokens
        self.tail_tokens = tail_tokens
        self.measure_deflate = measure_deflate
        self.seed = seed
        avg_bits = 0.5 * ((bits_k + (1 if qjl_on_k else 0)) + bits_v)
        suffix = "_qjl" if qjl_on_k else ""
        self.name = f"turboquant_{avg_bits:.1f}b{suffix}"

    def roundtrip(self, kv: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, CodecRunStats]:
        raw = kv.numel() * kv.element_size()
        sink, mid, tail, prot_bytes = _split_protected(kv, self.sink_tokens, self.tail_tokens)
        if mid.shape[3] == 0:
            return kv.clone(), CodecRunStats(self.name, raw, raw, raw, 0.0, 0.0)

        device = kv.device
        L, _, H, T_mid, D = mid.shape
        sqrt_d = math.sqrt(D)
        q_k = haar_orthogonal(D, self.seed, device).half()
        q_v = haar_orthogonal(D, self.seed + 1, device).half()
        q_qjl = haar_orthogonal(D, self.seed + 2, device).half()
        ck, tk = _centroids_and_thresholds(self.bits_k, device)
        cv, tv = _centroids_and_thresholds(self.bits_v, device)
        n_chunks = max(1, (T_mid + self.chunk_tokens - 1) // self.chunk_tokens)

        def enc():
            k = mid[:, 0].float()
            v = mid[:, 1].float()

            # Per-head mean centering removes channel DC bias (critical for QK-Norm / Llama / Qwen3 Keys)
            k_mean = k.mean(dim=2, keepdim=True).to(torch.float16)
            v_mean = v.mean(dim=2, keepdim=True).to(torch.float16)
            kc = k - k_mean.float()
            vc = v - v_mean.float()

            k_norm = torch.linalg.vector_norm(kc, dim=-1, keepdim=True).clamp(min=1e-7).to(torch.float16)
            v_norm = torch.linalg.vector_norm(vc, dim=-1, keepdim=True).clamp(min=1e-7).to(torch.float16)

            # Single FP16 Tensor Core GEMM for Haar orthogonal rotation -> N(0, 1) coordinates
            k_rot = ((kc / k_norm.float()).half() @ q_k).float() * sqrt_d
            v_rot = ((vc / v_norm.float()).half() @ q_v).float() * sqrt_d

            k_idx = torch.bucketize(k_rot, tk).to(torch.uint8)
            v_idx = torch.bucketize(v_rot, tv).to(torch.uint8)

            qjl_bits = None
            qjl_norm = None
            if self.qjl_on_k:
                k_hat_rot = ck[k_idx.long()] / sqrt_d
                residual = (k_rot / sqrt_d) - k_hat_rot
                qjl_norm = torch.linalg.vector_norm(residual, dim=-1, keepdim=True).to(torch.float16)
                proj = (residual.half() @ q_qjl).float()
                qjl_bits = (proj >= 0).to(torch.uint8)

            return (k_idx, k_norm, k_mean, v_idx, v_norm, v_mean, qjl_bits, qjl_norm)

        def dec(p):
            k_idx, k_norm, k_mean, v_idx, v_norm, v_mean, qjl_bits, qjl_norm = p
            k_rot_rec = ck[k_idx.long()] / sqrt_d
            if self.qjl_on_k and qjl_bits is not None and qjl_norm is not None:
                signs = (qjl_bits.half() * 2.0 - 1.0)
                qjl_corr = (signs @ q_qjl.T).float() * (math.sqrt(math.pi / 2.0) / sqrt_d) * qjl_norm.float()
                k_rot_rec = k_rot_rec + qjl_corr
            k_rec = (k_rot_rec.half() @ q_k.T).float() * k_norm.float() + k_mean.float()
            v_rec = ((cv[v_idx.long()] / sqrt_d).half() @ q_v.T).float() * v_norm.float() + v_mean.float()
            return torch.stack((k_rec, v_rec), dim=1).to(kv.dtype)

        _ = dec(enc())
        p, enc_ms = _sync_cuda_ms(enc)
        mid_rec, dec_ms = _sync_cuda_ms(lambda: dec(p))
        k_idx, k_norm, k_mean, v_idx, v_norm, v_mean, qjl_bits, qjl_norm = p

        # Exact packed bytes (indices + FP16 vector norms + per-chunk FP16 means + QJL + protected window)
        k_bits_bytes = (k_idx.numel() * self.bits_k + 7) // 8
        v_bits_bytes = (v_idx.numel() * self.bits_v + 7) // 8
        qjl_bytes = 0
        if self.qjl_on_k and qjl_bits is not None and qjl_norm is not None:
            qjl_bytes = (qjl_bits.numel() + 7) // 8 + qjl_norm.numel() * 2
        # Account for storing per-chunk mean vectors realistically (one mean vector per chunk_tokens)
        mean_meta_bytes = (k_mean.numel() + v_mean.numel()) * 2 * n_chunks
        norm_meta_bytes = (k_norm.numel() + v_norm.numel()) * 2
        meta_bytes = norm_meta_bytes + mean_meta_bytes
        packed_bytes = k_bits_bytes + v_bits_bytes + qjl_bytes + meta_bytes + prot_bytes

        # Optional DEFLATE entropy coding on the bit-packed stream
        deflate_bytes = packed_bytes
        ent_enc_ms = 0.0
        ent_dec_ms = 0.0
        if self.measure_deflate:
            raw_stream = pack_indices_bytes(k_idx.cpu().numpy(), self.bits_k) + pack_indices_bytes(
                v_idx.cpu().numpy(), self.bits_v
            )
            if self.qjl_on_k and qjl_bits is not None:
                raw_stream += pack_indices_bytes(qjl_bits.cpu().numpy(), 1)
            t0 = time.perf_counter()
            comp = zlib.compress(raw_stream, level=1)
            ent_enc_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            _ = zlib.decompress(comp)
            ent_dec_ms = (time.perf_counter() - t1) * 1000.0
            deflate_bytes = len(comp) + meta_bytes + (qjl_norm.numel() * 2 if qjl_norm is not None else 0) + prot_bytes

        recon = _stitch_protected(sink, mid_rec, tail)
        return recon, CodecRunStats(
            name=self.name,
            raw_bytes=raw,
            packed_bytes=packed_bytes,
            deflate_bytes=deflate_bytes,
            gpu_encode_ms=enc_ms,
            gpu_decode_ms=dec_ms,
            cpu_entropy_encode_ms=ent_enc_ms,
            cpu_entropy_decode_ms=ent_dec_ms,
        )


# ---------------------------------------------------------------------------
# 5. KVTC Codec (arXiv:2511.01815: un-RoPE + per-layer PCA + DP bit allocation + DEFLATE)
# ---------------------------------------------------------------------------
def allocate_bits_dp(
    eigenvalues: np.ndarray,
    target_avg_bits: float,
    allowed_bits: Tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8),
) -> np.ndarray:
    """Rate-distortion optimal bit allocation across PCA components via max-heap marginal gain."""
    import heapq

    D = len(eigenvalues)
    total_budget = int(round(target_avg_bits * D))
    if total_budget <= 0:
        return np.zeros(D, dtype=np.int32)

    bits = np.zeros(D, dtype=np.int32)
    next_map = {allowed_bits[i]: allowed_bits[i + 1] for i in range(len(allowed_bits) - 1)}

    # Max-heap of (-gain_per_bit, j, cur_b, next_b)
    heap: List[Tuple[float, int, int, int]] = []
    first_nb = next_map[0]
    for j in range(D):
        ev = float(eigenvalues[j])
        gain = ev * (GAUSSIAN_MSE_DISTORTION[0] - GAUSSIAN_MSE_DISTORTION[first_nb]) / first_nb
        if gain > 0.0:
            heapq.heappush(heap, (-gain, j, 0, first_nb))

    spent = 0
    while heap and spent < total_budget:
        neg_gain, j, cur_b, nb = heapq.heappop(heap)
        if bits[j] != cur_b:
            continue
        cost = nb - cur_b
        if spent + cost > total_budget:
            continue
        spent += cost
        bits[j] = nb
        if nb in next_map:
            nnb = next_map[nb]
            ev = float(eigenvalues[j])
            new_gain = ev * (GAUSSIAN_MSE_DISTORTION[nb] - GAUSSIAN_MSE_DISTORTION[nnb]) / (nnb - nb)
            if new_gain > 0.0:
                heapq.heappush(heap, (-new_gain, j, nb, nnb))

    return bits


@dataclass
class LayerPcaCalib:
    mean: torch.Tensor        # [D_cat] fp32
    basis: torch.Tensor       # [D_cat, R] fp32 (only kept components with bits > 0)
    stds: torch.Tensor        # [R] fp32
    bit_alloc: np.ndarray     # [R] int32 (bits per kept component)
    full_dim: int


class KvtcPerLayerCodec:
    """KV Cache Transform Coding (arXiv:2511.01815) with per-layer PCA, DP bit allocation, and DEFLATE."""

    def __init__(
        self,
        target_ratio: float = 16.0,
        sink_tokens: int = 4,
        tail_tokens: int = 128,
        use_unrope: bool = True,
    ):
        self.target_ratio = target_ratio
        self.sink_tokens = sink_tokens
        self.tail_tokens = tail_tokens
        self.use_unrope = use_unrope
        # Target average bits per scalar before entropy coding (entropy coding adds ~1.15-1.35x)
        self.target_avg_bits = 16.0 / target_ratio
        self.name = f"kvtc_{int(target_ratio)}x"
        self.calib_k: List[LayerPcaCalib] = []
        self.calib_v: List[LayerPcaCalib] = []
        self.calib_artifact_bytes: int = 0

    def calibrate(
        self,
        calib_kv: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> float:
        """One-time per-layer PCA calibration on a held-out KV tensor [L, 2, H, T, D]."""
        t0 = time.perf_counter()
        device = calib_kv.device
        L, _, H, T, D = calib_kv.shape
        D_cat = H * D
        self.calib_k.clear()
        self.calib_v.clear()
        artifact_bytes = 0

        for layer in range(L):
            for is_v, store in ((0, self.calib_k), (1, self.calib_v)):
                x = calib_kv[layer, is_v].float()  # [H, T, D]
                if is_v == 0 and self.use_unrope and cos is not None and sin is not None:
                    x = unapply_rope(x, cos, sin)
                # [T, H*D]
                mat = x.permute(1, 0, 2).reshape(T, D_cat)
                mean = mat.mean(dim=0)
                centered = mat - mean
                cov = (centered.T @ centered) / max(T - 1, 1)
                # Symmetric eigendecomposition on GPU
                eigvals, eigvecs = torch.linalg.eigh(cov)
                # Sort descending
                idx = torch.argsort(eigvals, descending=True)
                eigvals = eigvals[idx].clamp(min=1e-12)
                eigvecs = eigvecs[:, idx]

                bits_full = allocate_bits_dp(eigvals.cpu().numpy(), self.target_avg_bits)
                kept = bits_full > 0
                r = int(kept.sum())
                if r == 0:
                    # Fallback: keep top-1 component at 2 bits
                    kept[0] = True
                    bits_full[0] = 2
                    r = 1
                basis = eigvecs[:, :r].contiguous().to(device)
                stds = torch.sqrt(eigvals[:r]).contiguous().to(device)
                bit_alloc = bits_full[:r].astype(np.int32)
                store.append(LayerPcaCalib(mean=mean, basis=basis, stds=stds, bit_alloc=bit_alloc, full_dim=D_cat))
                # Artifact stored in fp16 on disk: mean + basis + stds + bit_alloc
                artifact_bytes += (D_cat + D_cat * r + r) * 2 + r

        self.calib_artifact_bytes = artifact_bytes
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def roundtrip(
        self,
        kv: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, CodecRunStats]:
        assert self.calib_k and self.calib_v, "Must call calibrate() before roundtrip()"
        raw = kv.numel() * kv.element_size()
        sink, mid, tail, prot_bytes = _split_protected(kv, self.sink_tokens, self.tail_tokens)
        if mid.shape[3] == 0:
            return kv.clone(), CodecRunStats(self.name, raw, raw, raw, 0.0, 0.0, calib_artifact_bytes=self.calib_artifact_bytes)

        L, _, H, T_mid, D = mid.shape
        D_cat = H * D
        device = kv.device
        cos_mid = cos[self.sink_tokens : self.sink_tokens + T_mid] if cos is not None else None
        sin_mid = sin[self.sink_tokens : self.sink_tokens + T_mid] if sin is not None else None

        # Pre-cache centroids/thresholds for all active bitwidths
        lut = {b: _centroids_and_thresholds(b, device) for b in (1, 2, 3, 4, 6, 8)}

        # Group PC indices per bitwidth per layer for vectorized GPU quant/dequant
        layer_groups: List[List[Dict[int, torch.Tensor]]] = []
        for layer in range(L):
            pair_g = []
            for calib in (self.calib_k[layer], self.calib_v[layer]):
                groups: Dict[int, torch.Tensor] = {}
                for b in (1, 2, 3, 4, 6, 8):
                    cols = np.where(calib.bit_alloc == b)[0]
                    if cols.size > 0:
                        groups[b] = torch.tensor(cols, dtype=torch.long, device=device)
                pair_g.append(groups)
            layer_groups.append(pair_g)

        def enc():
            encoded_layers = []
            for layer in range(L):
                pair_enc = []
                for is_v, calib in ((0, self.calib_k[layer]), (1, self.calib_v[layer])):
                    x = mid[layer, is_v].float()
                    if is_v == 0 and self.use_unrope and cos_mid is not None and sin_mid is not None:
                        x = unapply_rope(x, cos_mid, sin_mid)
                    mat = x.permute(1, 0, 2).reshape(T_mid, D_cat)
                    # PCA projection (FP16 Tensor Core GEMM)
                    proj = ((mat - calib.mean).half() @ calib.basis.half()).float() / calib.stds
                    q_by_b: Dict[int, torch.Tensor] = {}
                    for b, cols in layer_groups[layer][is_v].items():
                        _, thresh = lut[b]
                        q_by_b[b] = torch.bucketize(proj[:, cols], thresh).to(torch.uint8)
                    pair_enc.append(q_by_b)
                encoded_layers.append(pair_enc)
            return encoded_layers

        def dec(encoded_layers):
            out = torch.empty_like(mid)
            for layer in range(L):
                for is_v, calib in ((0, self.calib_k[layer]), (1, self.calib_v[layer])):
                    q_by_b = encoded_layers[layer][is_v]
                    r = calib.basis.shape[1]
                    proj_rec = torch.empty((T_mid, r), dtype=torch.float32, device=device)
                    for b, q in q_by_b.items():
                        cent, _ = lut[b]
                        cols = layer_groups[layer][is_v][b]
                        proj_rec[:, cols] = cent[q.long()]
                    proj_rec = proj_rec * calib.stds
                    mat_rec = (proj_rec.half() @ calib.basis.half().T).float() + calib.mean
                    x_rec = mat_rec.reshape(T_mid, H, D).permute(1, 0, 2)
                    if is_v == 0 and self.use_unrope and cos_mid is not None and sin_mid is not None:
                        x_rec = apply_rope(x_rec, cos_mid, sin_mid)
                    out[layer, is_v] = x_rec.to(kv.dtype)
            return out

        _ = dec(enc())
        enc_payload, enc_ms = _sync_cuda_ms(enc)
        mid_rec, dec_ms = _sync_cuda_ms(lambda: dec(enc_payload))

        # Pack bitstreams and measure real DEFLATE entropy coding (mirrors nvCOMP DEFLATE at rest)
        packed_stream_parts: List[bytes] = []
        packed_bits_bytes = 0
        for layer in range(L):
            for is_v in (0, 1):
                for b, q in enc_payload[layer][is_v].items():
                    arr = q.cpu().numpy()
                    packed_bits_bytes += (arr.size * b + 7) // 8
                    packed_stream_parts.append(pack_indices_bytes(arr, b))
        raw_bitstream = b"".join(packed_stream_parts)

        t0 = time.perf_counter()
        comp = zlib.compress(raw_bitstream, level=1)
        ent_enc_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        _ = zlib.decompress(comp)
        ent_dec_ms = (time.perf_counter() - t1) * 1000.0

        packed_total = packed_bits_bytes + prot_bytes
        deflate_total = len(comp) + prot_bytes
        recon = _stitch_protected(sink, mid_rec, tail)

        return recon, CodecRunStats(
            name=self.name,
            raw_bytes=raw,
            packed_bytes=packed_total,
            deflate_bytes=deflate_total,
            gpu_encode_ms=enc_ms,
            gpu_decode_ms=dec_ms,
            cpu_entropy_encode_ms=ent_enc_ms,
            cpu_entropy_decode_ms=ent_dec_ms,
            calib_artifact_bytes=self.calib_artifact_bytes,
        )
