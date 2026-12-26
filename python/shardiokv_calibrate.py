#!/usr/bin/env python3
"""shardiokv-calibrate: One-time per-model KVTC PCA calibration tool.

Captures a short disjoint calibration corpus through a Hugging Face Transformer,
un-RoPEs Keys, computes exact per-layer PCA + DP bit allocation, and writes a
compact `.skvcalib` binary file consumed directly by the zero-Python Rust
`shardiokv-daemon --codec kvtc --kvtc-calib <file>`.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "bench" / "m0_codec_bench"))

from kv_codecs import KvtcPerLayerCodec, apply_rope, unapply_rope
from run_bench import CALIB_PARAGRAPHS, build_token_stream, extract_kv_tensor, get_rope_cos_sin


def write_skvcalib(
    out_path: Path,
    codec: KvtcPerLayerCodec,
    *,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    rope_theta: float,
    use_unrope: bool,
    target_ratio: float,
) -> bytes:
    """Serialize calibrated per-layer PCA matrices into `.skvcalib` v1 binary format."""
    buf = bytearray()
    buf.extend(b"SKVC")
    buf.extend(
        struct.pack(
            "<IHHHBBdf",
            1,  # version
            n_layers,
            n_kv_heads,
            head_dim,
            1 if use_unrope else 0,
            0,  # pad
            float(rope_theta),
            float(target_ratio),
        )
    )
    for layer in range(n_layers):
        for calib in (codec.calib_k[layer], codec.calib_v[layer]):
            rank = int(calib.basis.shape[1])
            buf.extend(struct.pack("<H", rank))
            buf.extend(calib.mean.detach().cpu().to(torch.float32).numpy().tobytes())
            buf.extend(calib.stds.detach().cpu().to(torch.float32).numpy().tobytes())
            buf.extend(calib.bit_alloc.astype(np.uint8).tobytes())
            # Store basis [D_cat, rank] as BF16 u16 little-endian for compact disk footprint
            basis_bf16 = calib.basis.detach().cpu().to(torch.bfloat16).contiguous()
            buf.extend(basis_bf16.view(torch.uint16).numpy().tobytes())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(buf)
    out_path.write_bytes(raw)
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate .skvcalib KVTC calibration file for shardiokv-daemon")
    parser.add_argument("--model", type=str, required=True, help="HF model ID or local path")
    parser.add_argument("--out", type=str, required=True, help="Output .skvcalib path")
    parser.add_argument("--target-ratio", type=float, default=16.0, help="Target KVTC compression ratio (default 16)")
    parser.add_argument("--calib-tokens", type=int, default=4096, help="Calibration token count (default 4096)")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    rope_theta = float(getattr(cfg, "rope_theta", None) or (getattr(cfg, "rope_parameters", {}) or {}).get("rope_theta", 1_000_000.0))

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

    kvtc = KvtcPerLayerCodec(target_ratio=args.target_ratio, use_unrope=rope_ok)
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
