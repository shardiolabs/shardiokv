#!/usr/bin/env python3
"""Milestone 0 Offline KV-Cache Codec Benchmark for Shardio KV.

Captures real KV caches from a live Hugging Face Transformer on GPU, runs each codec
(BF16, FP8, KIVI-INT4, TurboQuant 3.5b/2.5b, KVTC 10x/16x/20x), injects the decompressed
KV cache back into the live model, and measures:
  1. True compressed size & ratio (including metadata and sink/tail protection windows)
  2. Real GPU encode / decode latency and throughput (GB/s)
  3. Real end-to-end continuation perplexity (PPL) delta
  4. Real multi-needle exact recall (NIAH) across the full context depth
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from kv_codecs import (
    Bf16BaselineCodec,
    CodecRunStats,
    Fp8E4m3Codec,
    Int4KiviCodec,
    KvtcPerLayerCodec,
    TurboQuantCodec,
    apply_rope,
    unapply_rope,
)


# ---------------------------------------------------------------------------
# Diverse calibration & evaluation text builders (disjoint vocab/topics)
# ---------------------------------------------------------------------------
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

EVAL_PROSE_PARAGRAPHS = [
    (
        "Field report 19-B: Atmospheric acoustic tomography across alpine valleys reveals nocturnal "
        "temperature inversions that refract low-frequency pressure waves back toward valley floors. "
        "Sensor arrays placed at 400-meter elevation intervals recorded phase velocity shifts of 4.2 m/s "
        "between midnight and dawn during clear winter anticyclones."
    ),
    (
        "Compiler optimization notes: Loop-invariant code motion hoists pure scalar expressions out of "
        "innermost blocks when dominance and alias analyses prove side-effect freedom. Register pressure "
        "heuristics limit aggressive hoisting to avoid spilling live induction variables to the stack."
    ),
    (
        "Botanical monograph excerpt: Alpine cushion plants minimize convective heat loss by forming "
        "hemispherical canopies close to dark granite substrates. Their taproots penetrate frost-shattered "
        "scree up to two meters deep to access meltwater channels throughout late summer droughts."
    ),
    (
        "Network telemetry summary: Congestion control algorithms that infer queueing delay from round-trip "
        "time gradients maintain lower tail latency than loss-based variants on shallow-buffered switches, "
        "particularly under bursty RPC fan-in patterns typical of microservice storage layers."
    ),
    (
        "Architectural acoustics case study: Diffusive timber slats spaced using quadratic-residue sequences "
        "scatter mid-frequency reflections uniformly across concert halls without absorbing excessive energy, "
        "preserving reverberation clarity for string ensembles and solo vocalists alike."
    ),
    (
        "Metallurgical inspection log: Precipitation-hardened nickel superalloys maintain creep resistance "
        "above 900 Celsius due to coherent gamma-prime precipitates impeding dislocation climb along slip planes. "
        "Directional solidification aligns grain boundaries parallel to the primary centrifugal stress axis."
    ),
]


def build_token_stream(tokenizer, paragraphs: List[str], target_tokens: int, seed: int) -> torch.Tensor:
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


def build_niah_prompt(
    tokenizer,
    target_tokens: int,
    num_needles: int = 12,
    seed: int = 1337,
) -> Tuple[torch.Tensor, List[Tuple[str, str, float]]]:
    """Create a long distractor prompt with `num_needles` unique code-value facts scattered across depth."""
    rng = random.Random(seed)
    needles: List[Tuple[str, str, float]] = []
    for i in range(num_needles):
        code = f"VAULT-{chr(65 + (i % 26))}{rng.randint(100, 999)}"
        val = str(rng.randint(100000, 999999))
        depth = (i + 0.5) / num_needles  # ~4% to ~96% depth
        needles.append((code, val, depth))

    header = (
        "You are reading an archival log containing background notes and vault passcodes.\n"
        "Memorize every vault passcode carefully.\n\n"
    )
    # Generate enough distractor paragraphs to reach target_tokens
    distractors = []
    for k in range(600):
        base = EVAL_PROSE_PARAGRAPHS[k % len(EVAL_PROSE_PARAGRAPHS)]
        distractors.append(f"[Entry {k + 1:04d}] {base}\n")

    # Estimate tokens per distractor
    sample_len = len(tokenizer.encode("".join(distractors[:20]), add_special_tokens=False)) / 20.0
    n_needed = max(int((target_tokens - 160) / max(sample_len, 1.0)), num_needles + 4)
    chosen = distractors[:n_needed]

    # Insert needles at evenly spaced depths (avoiding first 4 sink tokens and last 128 tail tokens)
    for code, val, depth in reversed(needles):
        pos = max(2, min(len(chosen) - 4, int(depth * len(chosen))))
        chosen.insert(pos, f"\n[RECORD] The secret passcode for {code} is {val}.\n")

    full_text = header + "".join(chosen) + "\nEnd of archival log.\n"
    ids = tokenizer.encode(full_text, add_special_tokens=True)
    return torch.tensor(ids, dtype=torch.long), needles


# ---------------------------------------------------------------------------
# Hugging Face DynamicCache <-> stacked tensor [L, 2, H, T, D] helpers
# ---------------------------------------------------------------------------
def extract_kv_tensor(past_key_values) -> torch.Tensor:
    """Convert HF DynamicCache (transformers 4.x / 5.x) to [L, 2, H, T, D] tensor (batch=1)."""
    layers = []
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            k = layer.keys[0]    # [H, T, D]
            v = layer.values[0]  # [H, T, D]
            layers.append(torch.stack((k, v), dim=0))
    elif hasattr(past_key_values, "key_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            layers.append(torch.stack((k[0], v[0]), dim=0))
    else:
        for k, v in past_key_values:
            layers.append(torch.stack((k[0], v[0]), dim=0))
    return torch.stack(layers, dim=0)


def inject_kv_tensor(template_cache, kv_tensor: torch.Tensor):
    """Clone template DynamicCache and overwrite K/V with kv_tensor [L, 2, H, T, D]."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    L = kv_tensor.shape[0]
    for layer in range(L):
        k = kv_tensor[layer, 0].unsqueeze(0).contiguous()
        v = kv_tensor[layer, 1].unsqueeze(0).contiguous()
        cache.update(k, v, layer)
    return cache


def get_rope_cos_sin(model, seq_len: int, device: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract exact RoPE (cos, sin) of shape [seq_len, head_dim] from HF model."""
    inner = getattr(model, "model", model)
    rotary = getattr(inner, "rotary_emb", None)
    if rotary is None:
        return None, None
    pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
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


# ---------------------------------------------------------------------------
# End-to-end Perplexity & Multi-Needle Recall evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_continuation_ppl(
    model,
    prefix_kv: torch.Tensor,
    cont_ids: torch.Tensor,
    prefix_len: int,
) -> float:
    """Measure exact perplexity on `cont_ids` given decompressed `prefix_kv`."""
    device = next(model.parameters()).device
    cache = inject_kv_tensor(None, prefix_kv)
    input_ids = cont_ids.unsqueeze(0).to(device)  # [1, C]
    pos = torch.arange(prefix_len, prefix_len + input_ids.shape[1], device=device).unsqueeze(0)
    out = model(input_ids=input_ids, past_key_values=cache, position_ids=pos, use_cache=True)
    logits = out.logits[0, :-1, :].float()
    targets = input_ids[0, 1:]
    loss = F.cross_entropy(logits, targets)
    return float(torch.exp(loss).item())


@torch.no_grad()
def eval_multi_needle_recall(
    model,
    tokenizer,
    prefix_kv: torch.Tensor,
    prefix_len: int,
    needles: List[Tuple[str, str, float]],
) -> Tuple[int, int]:
    """Query the live model using `prefix_kv` for each embedded needle and count exact matches."""
    device = next(model.parameters()).device
    hits = 0
    for code, val, _depth in needles:
        q_text = f"\nQuestion: What is the exact 6-digit secret passcode for {code}?\nAnswer: The secret passcode for {code} is "
        q_ids = tokenizer.encode(q_text, add_special_tokens=False)
        q_tensor = torch.tensor([q_ids], dtype=torch.long, device=device)

        # Fresh copy of decompressed prefix cache per independent query
        cache = inject_kv_tensor(None, prefix_kv)
        pos = torch.arange(prefix_len, prefix_len + len(q_ids), device=device).unsqueeze(0)
        out = model(input_ids=q_tensor, past_key_values=cache, position_ids=pos, use_cache=True)
        cache = out.past_key_values

        # Greedy decode 10 tokens
        next_tok = out.logits[0, -1].argmax(dim=-1, keepdim=True).unsqueeze(0)
        gen_ids = [int(next_tok.item())]
        cur_pos = prefix_len + len(q_ids)
        for _ in range(9):
            step_pos = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
            out = model(input_ids=next_tok, past_key_values=cache, position_ids=step_pos, use_cache=True)
            cache = out.past_key_values
            next_tok = out.logits[0, -1].argmax(dim=-1, keepdim=True).unsqueeze(0)
            gen_ids.append(int(next_tok.item()))
            cur_pos += 1
        answer = tokenizer.decode(gen_ids, skip_special_tokens=True)
        if val in answer:
            hits += 1
    return hits, len(needles)


def tensor_error_metrics(ref: torch.Tensor, rec: torch.Tensor) -> Tuple[float, float]:
    """Layer-by-layer cosine similarity and relative L2 error to avoid multi-GiB FP32 spikes."""
    cos_sum = 0.0
    cos_count = 0
    diff_sq = 0.0
    ref_sq = 0.0
    for layer in range(ref.shape[0]):
        rf = ref[layer].float()
        cf = rec[layer].float()
        cs = F.cosine_similarity(rf.reshape(-1, rf.shape[-1]), cf.reshape(-1, cf.shape[-1]), dim=-1)
        cos_sum += float(cs.sum().item())
        cos_count += cs.numel()
        diff_sq += float(((rf - cf) ** 2).sum().item())
        ref_sq += float((rf ** 2).sum().item())
    return cos_sum / max(cos_count, 1), math.sqrt(diff_sq / max(ref_sq, 1e-12))


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Shardio KV Milestone 0 Offline Codec Benchmark")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B", help="HF model ID or local path")
    parser.add_argument("--calib-tokens", type=int, default=4096, help="Calibration token count for KVTC PCA")
    parser.add_argument("--ppl-prefix-tokens", type=int, default=4096, help="Prefix length for PPL eval")
    parser.add_argument("--ppl-cont-tokens", type=int, default=512, help="Continuation tokens scored for PPL")
    parser.add_argument("--niah-tokens", type=int, default=4096, help="Target length for multi-needle recall")
    parser.add_argument("--num-needles", type=int, default=12, help="Number of random needles for NIAH")
    parser.add_argument("--sink-tokens", type=int, default=4, help="Protected sink tokens")
    parser.add_argument("--tail-tokens", type=int, default=128, help="Protected recent tail tokens")
    parser.add_argument("--out-json", type=str, default="", help="Optional path to write JSON report")
    parser.add_argument("--out-md", type=str, default="", help="Optional path to write Markdown report")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[m0] Device: {gpu_name} | Model: {args.model}")

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    print(f"[m0] Loaded model in {time.perf_counter() - t_load:.1f}s")

    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    bytes_per_tok = n_layers * 2 * n_kv_heads * head_dim * 2
    print(
        f"[m0] Geometry: {n_layers}L x {n_kv_heads} KVH x {head_dim}d | "
        f"{bytes_per_tok / 1024:.1f} KiB/tok BF16 ({bytes_per_tok * 131072 / (1024**3):.2f} GiB @ 128K)"
    )

    # 1. Capture calibration KV cache (disjoint corpus)
    print(f"[m0] Capturing calibration KV ({args.calib_tokens} tokens)...")
    calib_ids = build_token_stream(tokenizer, CALIB_PARAGRAPHS, args.calib_tokens, seed=7)
    with torch.no_grad():
        out_cal = model(input_ids=calib_ids.unsqueeze(0).to(device), use_cache=True)
    calib_kv = extract_kv_tensor(out_cal.past_key_values)
    del out_cal
    cos_cal, sin_cal = get_rope_cos_sin(model, calib_kv.shape[3], device)
    rope_ok = False
    if cos_cal is not None and sin_cal is not None:
        k0 = calib_kv[0, 0].float()
        err = (apply_rope(unapply_rope(k0, cos_cal, sin_cal), cos_cal, sin_cal) - k0).abs().max().item()
        rope_ok = err < 1e-3
        print(f"[m0] RoPE invertibility check: max_err={err:.2e} (use_unrope={rope_ok})")

    # 2. Capture PPL prefix KV cache + continuation tokens
    print(f"[m0] Capturing PPL eval KV ({args.ppl_prefix_tokens} prefix + {args.ppl_cont_tokens} cont)...")
    ppl_stream = build_token_stream(
        tokenizer, EVAL_PROSE_PARAGRAPHS, args.ppl_prefix_tokens + args.ppl_cont_tokens, seed=99
    )
    ppl_prefix_ids = ppl_stream[: args.ppl_prefix_tokens]
    ppl_cont_ids = ppl_stream[args.ppl_prefix_tokens :]
    with torch.no_grad():
        out_ppl = model(input_ids=ppl_prefix_ids.unsqueeze(0).to(device), use_cache=True)
    ppl_kv_cpu = extract_kv_tensor(out_ppl.past_key_values).cpu()
    del out_ppl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cos_ppl, sin_ppl = get_rope_cos_sin(model, ppl_kv_cpu.shape[3], device)

    # 3. Capture Multi-Needle Recall (NIAH) KV cache
    print(f"[m0] Capturing NIAH KV (~{args.niah_tokens} tokens, {args.num_needles} needles)...")
    niah_ids, needles = build_niah_prompt(tokenizer, args.niah_tokens, args.num_needles, seed=1337)
    niah_len = int(niah_ids.shape[0])
    with torch.no_grad():
        out_niah = model(input_ids=niah_ids.unsqueeze(0).to(device), use_cache=True)
    niah_kv_cpu = extract_kv_tensor(out_niah.past_key_values).cpu()
    del out_niah
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cos_niah, sin_niah = get_rope_cos_sin(model, niah_len, device)
    print(f"[m0] NIAH actual prompt length: {niah_len} tokens")

    # 4. Instantiate codecs & calibrate KVTC variants
    codecs = [
        Bf16BaselineCodec(),
        Fp8E4m3Codec(),
        Int4KiviCodec(group_size=64, sink_tokens=args.sink_tokens, tail_tokens=args.tail_tokens),
        TurboQuantCodec(bits_k=3, bits_v=3, qjl_on_k=False, sink_tokens=args.sink_tokens, tail_tokens=args.tail_tokens),
        TurboQuantCodec(bits_k=3, bits_v=3, qjl_on_k=True, sink_tokens=args.sink_tokens, tail_tokens=args.tail_tokens),
        TurboQuantCodec(bits_k=2, bits_v=2, qjl_on_k=False, sink_tokens=args.sink_tokens, tail_tokens=args.tail_tokens),
        KvtcPerLayerCodec(target_ratio=10.0, sink_tokens=args.sink_tokens, tail_tokens=args.tail_tokens, use_unrope=rope_ok),
        KvtcPerLayerCodec(target_ratio=16.0, sink_tokens=args.sink_tokens, tail_tokens=args.tail_tokens, use_unrope=rope_ok),
        KvtcPerLayerCodec(target_ratio=20.0, sink_tokens=args.sink_tokens, tail_tokens=args.tail_tokens, use_unrope=rope_ok),
    ]

    calib_times: Dict[str, float] = {}
    for c in codecs:
        if isinstance(c, KvtcPerLayerCodec):
            ms = c.calibrate(calib_kv, cos=cos_cal if rope_ok else None, sin=sin_cal if rope_ok else None)
            calib_times[c.name] = ms
            print(f"[m0] Calibrated {c.name}: {ms:.0f} ms, artifact={c.calib_artifact_bytes / (1024**2):.2f} MiB")

    # Free calibration KV before running evals
    del calib_kv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Evaluate every codec end-to-end
    results: List[Dict[str, Any]] = []
    bf16_ppl: Optional[float] = None

    for c in codecs:
        print(f"[m0] Evaluating {c.name}...")
        ppl_kv = ppl_kv_cpu.to(device)
        ppl_rec, ppl_stats = c.roundtrip(ppl_kv, cos=cos_ppl if rope_ok else None, sin=sin_ppl if rope_ok else None)
        cos_sim, rel_l2 = tensor_error_metrics(ppl_kv, ppl_rec)
        del ppl_kv
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ppl = eval_continuation_ppl(model, ppl_rec, ppl_cont_ids, args.ppl_prefix_tokens)
        if bf16_ppl is None:
            bf16_ppl = ppl
        del ppl_rec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        niah_kv = niah_kv_cpu.to(device)
        niah_rec, niah_stats = c.roundtrip(niah_kv, cos=cos_niah if rope_ok else None, sin=sin_niah if rope_ok else None)
        del niah_kv
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hits, total = eval_multi_needle_recall(model, tokenizer, niah_rec, niah_len, needles)
        del niah_rec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        row = {
            "codec": c.name,
            "raw_mib": round(ppl_stats.raw_bytes / (1024**2), 2),
            "packed_ratio": round(ppl_stats.packed_ratio, 2),
            "deflate_ratio": round(ppl_stats.deflate_ratio, 2),
            "gpu_encode_ms": round(ppl_stats.gpu_encode_ms, 2),
            "gpu_decode_ms": round(ppl_stats.gpu_decode_ms, 2),
            "gpu_encode_gbps": round(ppl_stats.gpu_encode_gbps, 2),
            "gpu_decode_gbps": round(ppl_stats.gpu_decode_gbps, 2),
            "cpu_deflate_enc_ms": round(ppl_stats.cpu_entropy_encode_ms, 2),
            "cpu_deflate_dec_ms": round(ppl_stats.cpu_entropy_decode_ms, 2),
            "calib_mib": round(ppl_stats.calib_artifact_bytes / (1024**2), 2),
            "calib_ms": round(calib_times.get(c.name, 0.0), 1),
            "kv_cosine_sim": round(cos_sim, 5),
            "kv_rel_l2": round(rel_l2, 4),
            "ppl": round(ppl, 4),
            "ppl_delta": round(ppl - bf16_ppl, 4),
            "niah_hits": hits,
            "niah_total": total,
            "niah_pct": round(100.0 * hits / max(total, 1), 1),
        }
        results.append(row)
        print(
            f"     ratio={row['packed_ratio']}x (deflate {row['deflate_ratio']}x) | "
            f"enc={row['gpu_encode_ms']}ms ({row['gpu_encode_gbps']} GB/s) | "
            f"dec={row['gpu_decode_ms']}ms ({row['gpu_decode_gbps']} GB/s) | "
            f"PPL={row['ppl']} (d={row['ppl_delta']:+.4f}) | NIAH={hits}/{total}"
        )

    # 6. Emit Markdown table + JSON
    report = {
        "meta": {
            "gpu": gpu_name,
            "torch": torch.__version__,
            "model": args.model,
            "n_layers": n_layers,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "bytes_per_token_bf16": bytes_per_tok,
            "calib_tokens": args.calib_tokens,
            "ppl_prefix_tokens": args.ppl_prefix_tokens,
            "ppl_cont_tokens": args.ppl_cont_tokens,
            "niah_tokens": niah_len,
            "num_needles": args.num_needles,
            "sink_tokens": args.sink_tokens,
            "tail_tokens": args.tail_tokens,
            "use_unrope": rope_ok,
        },
        "results": results,
    }

    md_lines = [
        f"# Shardio KV — Milestone 0 Live Codec Benchmark",
        "",
        f"- **GPU:** `{gpu_name}` (`torch {torch.__version__}`)",
        f"- **Model:** `{args.model}` ({n_layers}L × {n_kv_heads} KVH × {head_dim}d = {bytes_per_tok / 1024:.1f} KiB/tok BF16)",
        f"- **Eval setup:** {args.ppl_prefix_tokens}-tok prefix + {args.ppl_cont_tokens}-tok PPL continuation; "
        f"{niah_len}-tok multi-needle recall ({args.num_needles} random 6-digit vault codes); "
        f"protection window = first {args.sink_tokens} sinks + last {args.tail_tokens} tail tokens; "
        f"KVTC calibration = {args.calib_tokens} disjoint tokens (`un-RoPE={rope_ok}`).",
        "",
        "| Codec | Packed Ratio | +DEFLATE Ratio | GPU Enc (ms / GB/s) | GPU Dec (ms / GB/s) | KV Cos Sim | PPL (Delta) | Multi-Needle Recall | Calib Artifact |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        enc_cell = "—" if r["gpu_encode_ms"] == 0 else f"{r['gpu_encode_ms']:.1f} ms ({r['gpu_encode_gbps']:.1f})"
        dec_cell = "—" if r["gpu_decode_ms"] == 0 else f"{r['gpu_decode_ms']:.1f} ms ({r['gpu_decode_gbps']:.1f})"
        md_lines.append(
            f"| `{r['codec']}` | {r['packed_ratio']:.2f}× | {r['deflate_ratio']:.2f}× | "
            f"{enc_cell} | {dec_cell} | "
            f"{r['kv_cosine_sim']:.5f} | {r['ppl']:.4f} ({r['ppl_delta']:+.4f}) | "
            f"**{r['niah_hits']}/{r['niah_total']}** ({r['niah_pct']:.0f}%) | "
            f"{r['calib_mib']:.1f} MiB |"
        )
    md_lines.append("")
    md_lines.append(
        "> Note: Ratios include all metadata, scales/norms, and the uncompressed sink+tail protection window "
        f"({args.sink_tokens + args.tail_tokens}/{args.ppl_prefix_tokens} tokens = "
        f"{100.0 * (args.sink_tokens + args.tail_tokens) / args.ppl_prefix_tokens:.1f}% of a {args.ppl_prefix_tokens}-tok sequence; "
        "at 128K tokens the protection window shrinks to 0.1% and effective ratios approach asymptotic codec limits)."
    )
    md_text = "\n".join(md_lines) + "\n"
    print("\n" + md_text)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md_text)


if __name__ == "__main__":
    main()
