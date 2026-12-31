#!/usr/bin/env python3
"""shardiokv-calibrate: One-time per-model KVTC PCA calibration tool.

Self-contained wheel entrypoint (no repository-relative imports). Captures a short
disjoint calibration corpus through a Hugging Face Transformer, un-RoPEs Keys,
computes exact per-layer PCA + greedy rate-distortion bit allocation, and writes a compact `.skvcalib`
binary file consumed directly by the zero-Python Rust
`shardiokv-daemon --codec kvtc --kvtc-calib <file>`.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import random
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

GAUSSIAN_MSE_DISTORTION = {
    0: 1.0,
    1: 0.36338,
    2: 0.11748,
    3: 0.03454,
    4: 0.009497,
    6: 0.00067,
    8: 0.000043,
}

CALIB_PARAGRAPHS = [
    (
        "In distributed storage engines, write-ahead logs ensure crash consistency by appending "
        "serialized mutations sequentially before updating B-tree index pages in place. Checkpoints "
        "bound recovery latency by flushing dirty buffers and advancing the durable log sequence number."
    ),
    (
        "def merge_sorted_runs(runs: list[list[int]]) -> list[int]:\n"
        "    import heapq\n"
        "    heap = [(r[0], i, 0) for i, r in enumerate(runs) if r]\n"
        "    heapq.heapify(heap)\n"
        "    out = []\n"
        "    while heap:\n"
        "        val, ri, idx = heapq.heappop(heap)\n"
        "        out.append(val)\n"
        "        if idx + 1 < len(runs[ri]):\n"
        "            heapq.heappush(heap, (runs[ri][idx + 1], ri, idx + 1))\n"
        "    return out\n"
    ),
    (
        "Thermodynamic heat exchangers transfer thermal energy between two fluid streams separated "
        "by a conductive wall. Counter-flow configurations maximize the log-mean temperature difference "
        "compared to parallel-flow geometries under identical inlet conditions and mass flow rates."
    ),
    (
        "Modern GPU memory hierarchies balance high-bandwidth HBM capacity against host LPDDR5X or "
        "PCIe Gen5 interconnects. Overlapping asynchronous DMA transfers with matrix-multiply kernels "
        "via CUDA streams hides transfer latency whenever arithmetic intensity exceeds the ridge point."
    ),
    (
        "Historical maritime navigation relied on celestial altitudes measured with a sextant alongside "
        "marine chronometers calibrated to Greenwich Mean Time. Small clock drifts translated directly "
        "into longitudinal position errors across transoceanic voyages."
    ),
    (
        "struct RingBuffer<T, const N: usize> {\n"
        "    buf: [Option<T>; N],\n"
        "    head: usize,\n"
        "    tail: usize,\n"
        "}\n"
        "impl<T, const N: usize> RingBuffer<T, N> {\n"
        "    fn len(&self) -> usize { self.tail.wrapping_sub(self.head) }\n"
        "}\n"
    ),
]


def _rotate_half(x: Any) -> Any:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(k: Any, cos: Any, sin: Any) -> Any:
    return (k * cos) + (_rotate_half(k) * sin)


def unapply_rope(k: Any, cos: Any, sin: Any) -> Any:
    return (k * cos) - (_rotate_half(k) * sin)


def allocate_bits_dp(
    eigenvalues: Any,
    target_avg_bits: float,
    allowed_bits: Tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8),
    min_active_indices: Optional[List[int]] = None,
) -> Any:
    """Greedy marginal-gain rate-distortion bit allocation across PCA components.

    Uses a max-heap over `(distortion_drop / bit_cost)` upgrades (a fast heuristic rather than
    exact knapsack dynamic programming; keeps the `allocate_bits_dp` symbol for compatibility).
    When `min_active_indices` is provided (e.g., component 0 of every layer in a cross-layer
    group), reserves the minimum non-zero bit width at each required index BEFORE running the
    greedy marginal-gain loop so every layer has at least one active component without ever
    exceeding `total_budget`.
    """
    import numpy as np

    d = len(eigenvalues)
    total_budget = int(round(target_avg_bits * d))
    bits = np.zeros(d, dtype=np.int32)
    next_map = {allowed_bits[i]: allowed_bits[i + 1] for i in range(len(allowed_bits) - 1)}
    first_nb = next_map[0]
    spent = 0

    reserved = set()
    if min_active_indices:
        for idx in min_active_indices:
            if 0 <= idx < d and idx not in reserved:
                reserved.add(idx)
        if total_budget < len(reserved) * first_nb:
            raise ValueError(
                f"bit budget {total_budget} too small to reserve {first_nb}b for {len(reserved)} layers"
            )
        for idx in reserved:
            bits[idx] = first_nb
            spent += first_nb

    if total_budget <= 0:
        return bits

    heap: List[Tuple[float, int, int, int]] = []
    for j in range(d):
        cur_b = int(bits[j])
        if cur_b not in next_map:
            continue
        nb = next_map[cur_b]
        ev = float(eigenvalues[j])
        gain = ev * (GAUSSIAN_MSE_DISTORTION[cur_b] - GAUSSIAN_MSE_DISTORTION[nb]) / (nb - cur_b)
        if gain > 0.0:
            heapq.heappush(heap, (-gain, j, cur_b, nb))

    while heap and spent < total_budget:
        _, j, cur_b, nb = heapq.heappop(heap)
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
    mean: Any
    basis: Any
    stds: Any
    bit_alloc: Any
    full_dim: int


class KvtcPerLayerCalibrator:
    """Per-layer or cross-layer grouped PCA + greedy rate-distortion bit allocator for `shardiokv-daemon --codec kvtc`.

    - `group_size == 1`: independent per-layer PCA + per-layer greedy marginal-gain bit allocation (`.skvcalib` v1).
    - `group_size > 1, shared_basis=False`: per-layer PCA with **joint cross-layer greedy marginal-gain bit allocation**
      across each group of `group_size` adjacent layers (`.skvcalib` v1, reallocating bits from
      low-variance redundant layers to high-variance anchor layers).
    - `group_size > 1, shared_basis=True`: shared pooled PCA basis per group of `group_size` layers
      with per-layer means/stds and joint greedy marginal-gain bit allocation (`.skvcalib` v2, ~`group_size`x smaller
      calibration artifact).
    """

    def __init__(
        self,
        target_ratio: float = 16.0,
        use_unrope: bool = True,
        group_size: int = 1,
        shared_basis: bool = False,
    ):
        g_sz = int(group_size)
        if g_sz < 1 or g_sz > 255:
            raise ValueError(f"group_size must be in 1..=255, got {group_size}")
        if shared_basis and g_sz < 2:
            raise ValueError("--shared-basis requires --group-size >= 2")
        self.target_ratio = float(target_ratio)
        if not (self.target_ratio > 0.0):
            raise ValueError(f"target_ratio must be > 0, got {target_ratio}")
        self.use_unrope = bool(use_unrope)
        self.group_size = g_sz
        self.shared_basis = bool(shared_basis)
        self.target_avg_bits = 16.0 / self.target_ratio
        self.calib_k: List[LayerPcaCalib] = []
        self.calib_v: List[LayerPcaCalib] = []
        self.group_bases_k: List[Any] = []
        self.group_bases_v: List[Any] = []

    def calibrate(
        self,
        calib_kv: Any,
        cos: Optional[Any] = None,
        sin: Optional[Any] = None,
    ) -> float:
        import numpy as np
        import torch

        t0 = time.perf_counter()
        device = calib_kv.device
        n_layers, _, n_kv_heads, seq_len, head_dim = calib_kv.shape
        d_cat = n_kv_heads * head_dim
        self.calib_k.clear()
        self.calib_v.clear()
        self.group_bases_k.clear()
        self.group_bases_v.clear()

        g_sz = self.group_size
        for g_start in range(0, n_layers, g_sz):
            g_end = min(n_layers, g_start + g_sz)
            g_len = g_end - g_start
            for is_v, store, g_bases in (
                (0, self.calib_k, self.group_bases_k),
                (1, self.calib_v, self.group_bases_v),
            ):
                mats = []
                means = []
                for layer in range(g_start, g_end):
                    x = calib_kv[layer, is_v].float()
                    if is_v == 0 and self.use_unrope and cos is not None and sin is not None:
                        x = unapply_rope(x, cos, sin)
                    mat = x.permute(1, 0, 2).reshape(seq_len, d_cat)
                    mean = mat.mean(dim=0)
                    mats.append(mat - mean)
                    means.append(mean)

                if self.shared_basis:
                    # Pooled covariance across all layers in the group (including final singleton
                    # groups when `n_layers % group_size == 1`) -> one shared orthonormal basis.
                    cov_sum = torch.zeros((d_cat, d_cat), dtype=torch.float32, device=device)
                    for centered in mats:
                        cov_sum += (centered.T @ centered) / max(seq_len - 1, 1)
                    cov_pool = cov_sum / float(g_len)
                    eigvals_g, eigvecs_g = torch.linalg.eigh(cov_pool)
                    order = torch.argsort(eigvals_g, descending=True)
                    eigvecs_g = eigvecs_g[:, order]

                    # Per-layer variances along the shared basis directions, then joint cross-layer greedy allocation.
                    layer_vars = []
                    for centered in mats:
                        proj = centered @ eigvecs_g
                        lv = (proj * proj).mean(dim=0).clamp(min=1e-12)
                        layer_vars.append(lv)
                    stacked_vars = torch.cat(layer_vars, dim=0).cpu().numpy()
                    # Reserve 1 bit on each layer's highest-variance component before joint greedy allocation
                    # so every layer has >= 1 active component without exceeding the group budget.
                    min_idxs = [
                        i * d_cat + int(torch.argmax(layer_vars[i]).item()) for i in range(g_len)
                    ]
                    bits_joint = allocate_bits_dp(
                        stacked_vars, self.target_avg_bits, min_active_indices=min_idxs
                    )
                    layer_bits = [bits_joint[i * d_cat : (i + 1) * d_cat] for i in range(g_len)]

                    # Find max active component index across the group for compact shared basis.
                    max_r = 1
                    for lb in layer_bits:
                        nz = np.nonzero(lb > 0)[0]
                        if len(nz) > 0:
                            max_r = max(max_r, int(nz[-1]) + 1)
                    shared_basis_t = eigvecs_g[:, :max_r].contiguous().to(device)
                    g_bases.append(shared_basis_t)

                    for i in range(g_len):
                        lb = layer_bits[i][:max_r].copy()
                        stds_l = torch.sqrt(layer_vars[i][:max_r]).contiguous().to(device)
                        store.append(
                            LayerPcaCalib(
                                mean=means[i],
                                basis=shared_basis_t,
                                stds=stds_l,
                                bit_alloc=lb.astype(np.int32),
                                full_dim=d_cat,
                            )
                        )
                elif g_len > 1:
                    # Per-layer PCA bases with JOINT cross-layer greedy bit allocation across the group!
                    per_eigs = []
                    per_vecs = []
                    for centered in mats:
                        cov = (centered.T @ centered) / max(seq_len - 1, 1)
                        ev, evec = torch.linalg.eigh(cov)
                        order = torch.argsort(ev, descending=True)
                        per_eigs.append(ev[order].clamp(min=1e-12))
                        per_vecs.append(evec[:, order])
                    stacked_ev = torch.cat(per_eigs, dim=0).cpu().numpy()
                    min_idxs = [i * d_cat for i in range(g_len)]
                    bits_joint = allocate_bits_dp(
                        stacked_ev, self.target_avg_bits, min_active_indices=min_idxs
                    )
                    for i in range(g_len):
                        bits_full = bits_joint[i * d_cat : (i + 1) * d_cat].copy()
                        kept = bits_full > 0
                        r = int(kept.sum())
                        basis = per_vecs[i][:, :r].contiguous().to(device)
                        stds = torch.sqrt(per_eigs[i][:r]).contiguous().to(device)
                        store.append(
                            LayerPcaCalib(
                                mean=means[i],
                                basis=basis,
                                stds=stds,
                                bit_alloc=bits_full[:r].astype(np.int32),
                                full_dim=d_cat,
                            )
                        )
                else:
                    centered = mats[0]
                    cov = (centered.T @ centered) / max(seq_len - 1, 1)
                    eigvals, eigvecs = torch.linalg.eigh(cov)
                    idx = torch.argsort(eigvals, descending=True)
                    eigvals = eigvals[idx].clamp(min=1e-12)
                    eigvecs = eigvecs[:, idx]

                    bits_full = allocate_bits_dp(
                        eigvals.cpu().numpy(), self.target_avg_bits, min_active_indices=[0]
                    )
                    kept = bits_full > 0
                    r = int(kept.sum())
                    basis = eigvecs[:, :r].contiguous().to(device)
                    stds = torch.sqrt(eigvals[:r]).contiguous().to(device)
                    bit_alloc = bits_full[:r].astype(np.int32)
                    store.append(
                        LayerPcaCalib(
                            mean=means[0],
                            basis=basis,
                            stds=stds,
                            bit_alloc=bit_alloc,
                            full_dim=d_cat,
                        )
                    )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0


def build_token_stream(tokenizer: Any, paragraphs: List[str], target_tokens: int, seed: int) -> Any:
    import torch

    rng = random.Random(seed)
    chunks: List[str] = []
    idx = 0
    while True:
        p = paragraphs[idx % len(paragraphs)]
        tag = f"\n[Section {idx + 1} | Batch {rng.randint(100, 999)}]\n"
        chunks.append(tag + p)
        idx += 1
        if idx % 8 == 0:
            ids = tokenizer.encode("".join(chunks), add_special_tokens=False)
            if len(ids) >= target_tokens:
                return torch.tensor(ids[:target_tokens], dtype=torch.long)


def extract_kv_tensor(past_key_values: Any) -> Any:
    import torch

    layers = []
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            layers.append(torch.stack((layer.keys[0], layer.values[0]), dim=0))
    elif hasattr(past_key_values, "key_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            layers.append(torch.stack((k[0], v[0]), dim=0))
    else:
        for k, v in past_key_values:
            layers.append(torch.stack((k[0], v[0]), dim=0))
    return torch.stack(layers, dim=0)


def get_rope_cos_sin(model: Any, seq_len: int, device: Any) -> Tuple[Optional[Any], Optional[Any]]:
    import torch

    inner = getattr(model, "model", model)
    rotary = getattr(inner, "rotary_emb", None)
    if rotary is None:
        return None, None
    pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    head_dim = getattr(
        model.config,
        "head_dim",
        model.config.hidden_size // model.config.num_attention_heads,
    )
    dummy = torch.zeros((1, seq_len, head_dim), device=device, dtype=torch.float32)
    try:
        cos, sin = rotary(dummy, pos)
        cos = cos[0].float()
        sin = sin[0].float()
        if cos.shape == (seq_len, head_dim):
            return cos, sin
    except Exception:
        pass
    return None, None


def write_skvcalib(
    out_path: Path,
    codec: KvtcPerLayerCalibrator,
    *,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    rope_theta: float,
    use_unrope: bool,
    target_ratio: float,
) -> bytes:
    """Serialize calibrated PCA matrices into `.skvcalib` v1 (per-layer) or v2 (grouped shared-basis) format."""
    import numpy as np
    import torch

    raw_group_size = int(getattr(codec, "group_size", 1))
    if raw_group_size < 1 or raw_group_size > 255:
        raise ValueError(f"group_size must be in 1..=255, got {raw_group_size}")
    use_v2 = bool(getattr(codec, "shared_basis", False))
    if use_v2 and raw_group_size < 2:
        raise ValueError("shared_basis (.skvcalib v2) requires group_size >= 2")
    version = 2 if use_v2 else 1
    group_size = raw_group_size if use_v2 else 0

    buf = bytearray()
    buf.extend(b"SKVC")
    buf.extend(
        struct.pack(
            "<IHHHBBdf",
            version,
            n_layers,
            n_kv_heads,
            head_dim,
            1 if use_unrope else 0,
            group_size,
            float(rope_theta),
            float(target_ratio),
        )
    )
    if not use_v2:
        for layer in range(n_layers):
            for calib in (codec.calib_k[layer], codec.calib_v[layer]):
                rank = int(calib.basis.shape[1])
                buf.extend(struct.pack("<H", rank))
                buf.extend(calib.mean.detach().cpu().to(torch.float32).numpy().tobytes())
                buf.extend(calib.stds.detach().cpu().to(torch.float32).numpy().tobytes())
                buf.extend(calib.bit_alloc.astype(np.uint8).tobytes())
                basis_bf16 = calib.basis.detach().cpu().to(torch.bfloat16).contiguous()
                buf.extend(basis_bf16.view(torch.uint16).numpy().tobytes())
    else:
        g_idx = 0
        for g_start in range(0, n_layers, group_size):
            g_end = min(n_layers, g_start + group_size)
            for is_v, g_bases, calibs in (
                (0, codec.group_bases_k, codec.calib_k),
                (1, codec.group_bases_v, codec.calib_v),
            ):
                _ = is_v
                basis_t = g_bases[g_idx]
                rank = int(basis_t.shape[1])
                buf.extend(struct.pack("<H", rank))
                basis_bf16 = basis_t.detach().cpu().to(torch.bfloat16).contiguous()
                buf.extend(basis_bf16.view(torch.uint16).numpy().tobytes())
                for layer in range(g_start, g_end):
                    calib = calibs[layer]
                    buf.extend(calib.mean.detach().cpu().to(torch.float32).numpy().tobytes())
                    buf.extend(calib.stds.detach().cpu().to(torch.float32).numpy().tobytes())
                    buf.extend(calib.bit_alloc.astype(np.uint8).tobytes())
            g_idx += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(buf)
    out_path.write_bytes(raw)
    return raw


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate .skvcalib KVTC calibration file for shardiokv-daemon"
    )
    parser.add_argument("--model", type=str, required=True, help="HF model ID or local path")
    parser.add_argument("--out", type=str, required=True, help="Output .skvcalib path")
    parser.add_argument(
        "--target-ratio",
        type=float,
        default=16.0,
        help="Target KVTC compression ratio (default 16)",
    )
    parser.add_argument(
        "--calib-tokens",
        type=int,
        default=4096,
        help="Calibration token count (default 4096)",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=1,
        help="Adjacent layers grouped for joint cross-layer greedy rate-distortion bit allocation (default 1 = independent)",
    )
    parser.add_argument(
        "--shared-basis",
        action="store_true",
        help="Share one pooled PCA basis per layer group (writes compact .skvcalib v2; requires --group-size > 1)",
    )
    args = parser.parse_args(argv)
    if args.group_size < 1 or args.group_size > 255:
        parser.error(f"--group-size must be in 1..=255, got {args.group_size}")
    if args.shared_basis and args.group_size < 2:
        parser.error("--shared-basis requires --group-size >= 2")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        .to(device)
        .eval()
    )

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    rope_theta = float(
        getattr(cfg, "rope_theta", None)
        or (getattr(cfg, "rope_parameters", {}) or {}).get("rope_theta", 1_000_000.0)
    )

    print(
        f"[calibrate] {args.model}: {n_layers}L x {n_kv_heads} KVH x {head_dim}d | "
        f"rope_theta={rope_theta:g} | target={args.target_ratio}x"
    )
    calib_ids = build_token_stream(tokenizer, CALIB_PARAGRAPHS, args.calib_tokens, seed=7)
    with torch.no_grad():
        out = model(input_ids=calib_ids.unsqueeze(0).to(device), use_cache=True)
    calib_kv = extract_kv_tensor(out.past_key_values)
    del out

    cos, sin = get_rope_cos_sin(model, calib_kv.shape[3], device)
    rope_ok = False
    if cos is not None and sin is not None:
        k0 = calib_kv[0, 0].float()
        err = (apply_rope(unapply_rope(k0, cos, sin), cos, sin) - k0).abs().max().item()
        rope_ok = err < 1e-3

    kvtc = KvtcPerLayerCalibrator(
        target_ratio=args.target_ratio,
        use_unrope=rope_ok,
        group_size=args.group_size,
        shared_basis=args.shared_basis,
    )
    cal_ms = kvtc.calibrate(calib_kv, cos=cos if rope_ok else None, sin=sin if rope_ok else None)

    out_path = Path(args.out)
    raw = write_skvcalib(
        out_path,
        kvtc,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rope_theta=rope_theta,
        use_unrope=rope_ok,
        target_ratio=args.target_ratio,
    )
    sha = hashlib.sha256(raw).hexdigest()
    print(
        f"[calibrate] Done in {time.perf_counter() - t0:.1f}s (PCA {cal_ms:.0f}ms) | "
        f"wrote {out_path} ({len(raw) / (1024**2):.2f} MiB, sha256={sha[:16]}...)"
    )


if __name__ == "__main__":
    main()
