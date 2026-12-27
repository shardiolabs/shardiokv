#!/usr/bin/env python3
"""Live GPU Phase 2 Constant-VRAM Sparse Offload Benchmark & Receipt Generator.

Runs a real frozen HuggingFace causal LM (default: `Qwen/Qwen3-0.6B`) on GPU comparing:
  1. Stock Full-KV (`DynamicCache`) at 32K native context.
  2. Shardio KV Phase 2 (`ShardioSparseCache` + `shardiokv-daemon` 2-level `Super-Box` +
     outward-rounded `DC-Box` + `0600` NVMe L2 `POSIX_FADV_DONTNEED` + staggered double-buffered
     async NVMe prefetch) at 32K, 64K, and 128K contexts.

Outputs reproducible JSON receipts verified by `benchmarks/verify_receipts.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from shardiokv_vllm.hisparse_adapter import ShardioSparseOffloadClient
from shardiokv_vllm.sparse_cache import ShardioSparseCache, use_shardiokv_sparse_cache


def _find_skv_bin() -> Path:
    for cand in (
        REPO_ROOT / "target" / "release" / "shardiokv",
        REPO_ROOT / "target-ci" / "release" / "shardiokv",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("Build shardiokv release binary first (`cargo build --release --bin shardiokv`)")


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _start_daemon(
    skv_bin: Path,
    run_dir: Path,
    l2_dir: Path,
    *,
    codec: str,
    l1_mib: int,
    head_dim: int,
    n_kv_heads: int,
    slot_bytes: int,
) -> Tuple[subprocess.Popen, Path, Path, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)
    l2_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(l2_dir, 0o700)
    sock = run_dir / "s.sock"
    tok_file = run_dir / "launch.token"
    tok = secrets.token_hex(32)
    tok_file.write_text(tok + "\n", encoding="utf-8")
    os.chmod(tok_file, 0o600)
    proc = subprocess.Popen(
        [
            str(skv_bin),
            "serve",
            "--socket",
            str(sock),
            "--token-file",
            str(tok_file),
            "--l1-mib",
            str(l1_mib),
            "--l2-dir",
            str(l2_dir),
            "--codec",
            codec,
            "--head-dim",
            str(head_dim),
            "--n-kv-heads",
            str(n_kv_heads),
            "--slot-bytes",
            str(slot_bytes),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 15.0
    while not sock.exists():
        if proc.poll() is not None:
            raise RuntimeError(f"shardiokv serve exited early: {proc.stderr.read()}")
        if time.monotonic() > deadline:
            raise TimeoutError("shardiokv socket timeout")
        time.sleep(0.05)
    return proc, sock, tok_file, tok


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _build_needle_document(
    tokenizer: Any,
    target_tokens: int,
    facts: List[Tuple[float, str, str]],
) -> torch.Tensor:
    """Builds a deterministic `target_tokens`-long document with planted facts at exact depth fractions."""
    header = (
        "<|im_start|>system\n"
        "You are a precise archival retrieval assistant. Answer questions using ONLY facts "
        "explicitly written in the archival log. If a requested record is not in the log, "
        "reply strictly with NOT PRESENT.\n<|im_end|>\n"
        "<|im_start|>user\nArchival Operations Log:\n"
    )
    filler_unit = (
        "Log segment: routine telemetry nominal across storage racks, thermal sensors stable, "
        "network queues balanced, checksums verified without anomaly, background scrub idle.\n"
    )
    header_ids = tokenizer.encode(header, add_special_tokens=False)
    filler_ids = tokenizer.encode(filler_unit, add_special_tokens=False)

    # Plant each fact at its target fraction of `target_tokens`.
    sorted_facts = sorted(facts, key=lambda x: x[0])
    tokens: List[int] = list(header_ids)
    for frac, label, value in sorted_facts:
        goal = max(len(tokens) + 32, int(target_tokens * frac))
        while len(tokens) < goal:
            tokens.extend(filler_ids)
        fact_text = f"\n[ARCHIVAL RECORD {label}]: The verified code for {label} is {value}.\n"
        tokens.extend(tokenizer.encode(fact_text, add_special_tokens=False))

    while len(tokens) < target_tokens:
        tokens.extend(filler_ids)
    tokens = tokens[:target_tokens]
    return torch.tensor([tokens], dtype=torch.long)


@torch.no_grad()
def _greedy_generate(
    model: Any,
    tokenizer: Any,
    *,
    prompt_ids: torch.Tensor,
    cache: Any,
    max_new_tokens: int,
    chunk_size: int = 2048,
    prefill_only_question: bool = False,
) -> Tuple[str, List[float], float]:
    device = next(model.parameters()).device
    t_pf0 = time.perf_counter()
    total = int(prompt_ids.shape[1])
    logits = None
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunk = prompt_ids[:, start:end].to(device)
        out = model(input_ids=chunk, cache=cache, use_cache=True)
        logits = out.logits[:, -1, :]
        if isinstance(cache, ShardioSparseCache) and not prefill_only_question:
            cache.flush_excess_to_cold()
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pf0

    assert logits is not None
    next_tok = torch.argmax(logits, dim=-1, keepdim=True)
    gen_ids: List[int] = [int(next_tok.item())]
    step_ms: List[float] = []
    eos = tokenizer.eos_token_id

    for _ in range(max_new_tokens - 1):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        out = model(input_ids=next_tok, cache=cache, use_cache=True)
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - ts) * 1000.0)
        tid = int(next_tok.item())
        gen_ids.append(tid)
        if eos is not None and tid == eos and len(gen_ids) >= 8:
            break

    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), step_ms, prefill_s


def _ask_followup(
    model: Any,
    tokenizer: Any,
    cache: Any,
    question: str,
    max_new_tokens: int = 36,
) -> Tuple[str, List[float]]:
    q_text = f"\nQuestion: {question} /no_think\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    q_ids = torch.tensor([tokenizer.encode(q_text, add_special_tokens=False)], dtype=torch.long)
    text, ms, _ = _greedy_generate(
        model,
        tokenizer,
        prompt_ids=q_ids,
        cache=cache,
        max_new_tokens=max_new_tokens,
        chunk_size=512,
        prefill_only_question=True,
    )
    return text, ms


def _run_stock_32k(
    model: Any,
    tokenizer: Any,
    doc_ids: torch.Tensor,
    facts: List[Tuple[float, str, str]],
    decode_tokens: int,
) -> Dict[str, Any]:
    from transformers.cache_utils import DynamicCache

    print("\n=== [Stock Full-KV] 32K native context on GPU ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cache = DynamicCache()
    device = next(model.parameters()).device
    t0 = time.perf_counter()
    for start in range(0, int(doc_ids.shape[1]), 2048):
        end = min(start + 2048, int(doc_ids.shape[1]))
        with torch.no_grad():
            model(input_ids=doc_ids[:, start:end].to(device), cache=cache, use_cache=True)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0

    # Compute exact GPU KV bytes in DynamicCache
    kv_bytes = 0
    if hasattr(cache, "layers"):
        for lyr in cache.layers:
            for attr in ("keys", "values"):
                t = getattr(lyr, attr, None)
                if t is not None:
                    kv_bytes += t.numel() * t.element_size()
    elif hasattr(cache, "key_cache"):
        for k, v in zip(cache.key_cache, cache.value_cache):
            kv_bytes += k.numel() * k.element_size() + v.numel() * v.element_size()

    def _crop_to(target_len: int) -> None:
        cur = cache.get_seq_length()
        if cur > target_len:
            cache.crop(-(cur - target_len))

    # Probe each needle (cropping back to base_len after each query)
    base_len = int(doc_ids.shape[1])
    needle_hits = 0
    needle_details = []
    for _, label, code in facts:
        ans, _ = _ask_followup(model, tokenizer, cache, f"What is the verified code for {label}? Reply with the code only.")
        ok = code in ans
        needle_hits += int(ok)
        needle_details.append({"label": label, "expected": code, "ok": ok, "answer": ans[:80]})
        _crop_to(base_len)

    # Multi-hop (Fact 0 + Fact -1)
    f0, f_last = facts[0], facts[-1]
    mh_ans, _ = _ask_followup(
        model,
        tokenizer,
        cache,
        f"List BOTH the verified code for {f0[1]} and the verified code for {f_last[1]}. Reply with both codes only.",
        max_new_tokens=64,
    )
    mh_ok = (f0[2] in mh_ans) and (f_last[2] in mh_ans)
    _crop_to(base_len)

    # Absent-fact guard
    abs_ans, _ = _ask_followup(
        model,
        tokenizer,
        cache,
        "What is the verified code for VAULT-OMEGA-999? If it is not in the log, reply NOT PRESENT.",
    )
    abs_ok = "NOT PRESENT" in abs_ans.upper() or "NOT " in abs_ans.upper()
    _crop_to(base_len)

    # Sustained decode benchmark
    q_bench = "\nWrite a detailed 150-word operational summary of the archival telemetry log. /no_think\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    q_ids = torch.tensor([tokenizer.encode(q_bench, add_special_tokens=False)], dtype=torch.long)
    _, step_ms, _ = _greedy_generate(
        model, tokenizer, prompt_ids=q_ids, cache=cache, max_new_tokens=decode_tokens, chunk_size=512
    )
    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    kv_mib = kv_bytes / (1024 * 1024)
    tok_s = 1000.0 / (sum(step_ms) / max(1, len(step_ms)))

    print(
        f"  Stock 32K: gpu_kv={kv_mib:.1f} MiB peak_gpu={peak_mib:.1f} MiB | "
        f"needles={needle_hits}/{len(facts)} multihop={mh_ok} absent={abs_ok} | "
        f"decode={tok_s:.1f} tok/s p50={_percentile(step_ms, 50):.2f}ms p99={_percentile(step_ms, 99):.2f}ms",
        flush=True,
    )
    del cache
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "context_tokens": base_len,
        "gpu_kv_mib": round(kv_mib, 2),
        "peak_gpu_mib": round(peak_mib, 2),
        "prefill_s": round(prefill_s, 2),
        "prefill_tok_s": round(base_len / max(prefill_s, 1e-6), 1),
        "needle_hits": needle_hits,
        "needle_total": len(facts),
        "needles": needle_details,
        "multihop_ok": mh_ok,
        "multihop_answer": mh_ans[:100],
        "absent_fact_ok": abs_ok,
        "absent_fact_answer": abs_ans[:80],
        "decode_tokens": len(step_ms),
        "decode_tok_s": round(tok_s, 2),
        "decode_p50_ms": round(_percentile(step_ms, 50), 2),
        "decode_p99_ms": round(_percentile(step_ms, 99), 2),
    }


def _run_shardiokv_sparse(
    model: Any,
    tokenizer: Any,
    skv_bin: Path,
    *,
    context_tokens: int,
    codec: str,
    wire_codec: str,
    facts: List[Tuple[float, str, str]],
    decode_tokens: int,
    run_accuracy: bool,
    stagger_async_prefetch: bool,
    refresh_interval: int = 16,
) -> Dict[str, Any]:
    mode_tag = "async-stagger" if stagger_async_prefetch else "sync-refresh"
    print(
        f"\n=== [Shardio KV Phase 2 | {context_tokens} tok | {wire_codec} | {mode_tag}] ===",
        flush=True,
    )
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    block_size = 16
    slot_bytes = 2 * n_kv_heads * block_size * head_dim * 2

    tmp = Path(tempfile.mkdtemp(prefix="skv_p2_"))
    run_dir = tmp / "run"
    l2_dir = tmp / "nvme_l2"
    proc, sock, _, tok = _start_daemon(
        skv_bin,
        run_dir,
        l2_dir,
        codec=codec,
        l1_mib=1024,  # Cold KV payloads spill straight to 0600 NVMe; L1 holds compact DC-Box metadata only
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        slot_bytes=slot_bytes,
    )
    sparse = None
    try:
        sparse = ShardioSparseOffloadClient(
            socket_path=sock,
            launch_token_hex=tok,
            model_id="Qwen3-0.6B-Phase2",
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            tokens_per_block=block_size,
            max_staging_blocks=64,
            preferred_codec=wire_codec,
        )
        doc_ids = _build_needle_document(tokenizer, context_tokens, facts)
        cache = ShardioSparseCache(
            sparse,
            session_id=f"p2-{context_tokens}-{mode_tag}",
            num_hidden_layers=n_layers,
            sink_tokens=64,
            recent_window=512,
            block_size=block_size,
            top_ub=24,
            top_mid=12,
            expand_lo=-8,
            expand_hi=24,
            max_cold_blocks=48,
            refresh_interval=refresh_interval,
            stagger_async_prefetch=stagger_async_prefetch,
            cache_salt=b"tenant-phase2",
        )

        device = next(model.parameters()).device
        with use_shardiokv_sparse_cache(model, cache):
            t0 = time.perf_counter()
            for start in range(0, int(doc_ids.shape[1]), 2048):
                end = min(start + 2048, int(doc_ids.shape[1]))
                with torch.no_grad():
                    model(input_ids=doc_ids[:, start:end].to(device), cache=cache, use_cache=True)
                cache.flush_excess_to_cold()
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0

            # Measure accuracy on clean snapshots of the recent window so each question starts identically
            needle_hits = 0
            needle_details = []
            mh_ok = None
            mh_ans = ""
            abs_ok = None
            abs_ans = ""
            if run_accuracy:
                # Snapshot the small O(1) recent buffers (512 tok/layer = ~56 MiB) before each question
                snap = {
                    i: (
                        lb.recent_k.clone() if lb.recent_k is not None else None,
                        lb.recent_v.clone() if lb.recent_v is not None else None,
                        lb.total_tokens,
                        lb.evicted_tokens,
                    )
                    for i, lb in cache._layers.items()
                }

                def restore_snap() -> None:
                    cache.clear_pending_prefetches()
                    cache._decode_step = 0
                    for i, (rk, rv, tt, et) in snap.items():
                        lb = cache._layers[i]
                        lb.recent_k = rk.clone() if rk is not None else None
                        lb.recent_v = rv.clone() if rv is not None else None
                        lb.cold_k = None
                        lb.cold_v = None
                        lb.total_tokens = tt
                        lb.evicted_tokens = et

                for _, label, code in facts:
                    ans, _ = _ask_followup(
                        model,
                        tokenizer,
                        cache,
                        f"What is the verified code for {label}? Reply with the code only.",
                    )
                    ok = code in ans
                    needle_hits += int(ok)
                    needle_details.append({"label": label, "expected": code, "ok": ok, "answer": ans[:80]})
                    restore_snap()

                f0, f_last = facts[0], facts[-1]
                mh_ans, _ = _ask_followup(
                    model,
                    tokenizer,
                    cache,
                    f"List BOTH the verified code for {f0[1]} and the verified code for {f_last[1]}. Reply with both codes only.",
                    max_new_tokens=64,
                )
                mh_ok = (f0[2] in mh_ans) and (f_last[2] in mh_ans)
                restore_snap()

                abs_ans, _ = _ask_followup(
                    model,
                    tokenizer,
                    cache,
                    "What is the verified code for VAULT-OMEGA-999? If it is not in the log, reply NOT PRESENT.",
                )
                abs_ok = "NOT PRESENT" in abs_ans.upper() or "NOT " in abs_ans.upper()
                restore_snap()
                del snap
                torch.cuda.empty_cache()

            # Sustained live-refresh decode benchmark
            q_bench = "\nWrite a detailed 150-word operational summary of the archival telemetry log. /no_think\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            q_ids = torch.tensor([tokenizer.encode(q_bench, add_special_tokens=False)], dtype=torch.long)
            _, step_ms, _ = _greedy_generate(
                model,
                tokenizer,
                prompt_ids=q_ids,
                cache=cache,
                max_new_tokens=decode_tokens,
                chunk_size=512,
                prefill_only_question=True,
            )

        active_kv_mib = cache.active_gpu_kv_bytes() / (1024 * 1024)
        peak_gpu_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
        nvme_mib = _dir_bytes(l2_dir) / (1024 * 1024)
        raw_mib = cache.total_offloaded_raw_bytes / (1024 * 1024)
        comp_mib = cache.total_offloaded_comp_bytes / (1024 * 1024)
        comp_ratio = cache.total_offloaded_raw_bytes / max(1, cache.total_offloaded_comp_bytes)
        avg_prune = (100.0 * statistics.mean(cache.prune_ratios)) if cache.prune_ratios else 0.0
        tok_s = 1000.0 / (sum(step_ms) / max(1, len(step_ms)))
        full_kv_theoretical_mib = (context_tokens * n_layers * 2 * n_kv_heads * head_dim * 2) / (1024 * 1024)
        vram_reduction_x = full_kv_theoretical_mib / max(active_kv_mib, 1e-6)

        print(
            f"  Shardio Phase 2 ({context_tokens} tok, {mode_tag}): "
            f"active_gpu_kv={active_kv_mib:.1f} MiB ({vram_reduction_x:.1f}x vs {full_kv_theoretical_mib:.0f} MiB full-KV) | "
            f"peak_gpu={peak_gpu_mib:.1f} MiB | nvme={nvme_mib:.1f} MiB ({comp_ratio:.2f}x) | "
            f"prune={avg_prune:.2f}% | decode={tok_s:.1f} tok/s p50={_percentile(step_ms, 50):.2f}ms p99={_percentile(step_ms, 99):.2f}ms",
            flush=True,
        )
        if run_accuracy:
            print(
                f"    Accuracy: needles={needle_hits}/{len(facts)} multihop={mh_ok} absent={abs_ok}",
                flush=True,
            )

        return {
            "context_tokens": context_tokens,
            "codec": wire_codec,
            "mode": mode_tag,
            "refresh_interval": refresh_interval,
            "active_gpu_kv_mib": round(active_kv_mib, 2),
            "theoretical_full_kv_mib": round(full_kv_theoretical_mib, 2),
            "gpu_kv_reduction_x": round(vram_reduction_x, 2),
            "peak_gpu_mib": round(peak_gpu_mib, 2),
            "offloaded_raw_mib": round(raw_mib, 2),
            "offloaded_comp_mib": round(comp_mib, 2),
            "nvme_disk_mib": round(nvme_mib, 2),
            "cold_compression_x": round(comp_ratio, 2),
            "avg_dcbox_prune_pct": round(avg_prune, 2),
            "prefill_s": round(prefill_s, 2),
            "prefill_tok_s": round(context_tokens / max(prefill_s, 1e-6), 1),
            "decode_tokens": len(step_ms),
            "decode_tok_s": round(tok_s, 2),
            "decode_p50_ms": round(_percentile(step_ms, 50), 2),
            "decode_p99_ms": round(_percentile(step_ms, 99), 2),
            "async_prefetches": cache.total_async_prefetches,
            "sync_queries": cache.total_queries,
            "accuracy": (
                {
                    "needle_hits": needle_hits,
                    "needle_total": len(facts),
                    "needles": needle_details,
                    "multihop_ok": mh_ok,
                    "multihop_answer": mh_ans[:100],
                    "absent_fact_ok": abs_ok,
                    "absent_fact_answer": abs_ans[:80],
                }
                if run_accuracy
                else None
            ),
        }
    finally:
        if sparse is not None:
            sparse.close()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        shutil.rmtree(tmp, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / ".cache/keystone-skv-models/Qwen3-0.6B"))
    ap.add_argument("--codec", default="fp8", choices=["fp8", "turboquant35", "turboquant25"])
    ap.add_argument("--decode-tokens", type=int, default=96)
    ap.add_argument("--out", default=str(REPO_ROOT / "benchmarks/receipts/phase2_live_receipt.json"))
    args = ap.parse_args()

    wire_map = {"fp8": "Fp8E4m3", "turboquant35": "TurboQuant35", "turboquant25": "TurboQuant25"}
    wire_codec = wire_map[args.codec]
    skv_bin = _find_skv_bin()

    print(f"Loading frozen model {args.model} on {torch.cuda.get_device_name(0)}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16
    ).to("cuda:0")
    model.eval()

    facts = [
        (0.15, "SECTOR-ALPHA", "SHARDIO-A4821"),
        (0.40, "SECTOR-BRAVO", "SHARDIO-B7394"),
        (0.65, "SECTOR-CHARLIE", "SHARDIO-C2950"),
        (0.88, "SECTOR-DELTA", "SHARDIO-D8613"),
    ]

    # 1. Stock 32K baseline
    doc_32k = _build_needle_document(tokenizer, 32768, facts)
    stock_32k = _run_stock_32k(model, tokenizer, doc_32k, facts, args.decode_tokens)

    # 2. Shardio KV Phase 2 at 32K (sync vs staggered double-buffered async prefetch!)
    p2_32k_sync = _run_shardiokv_sparse(
        model, tokenizer, skv_bin,
        context_tokens=32768, codec=args.codec, wire_codec=wire_codec,
        facts=facts, decode_tokens=args.decode_tokens,
        run_accuracy=False, stagger_async_prefetch=False, refresh_interval=32,
    )
    p2_32k_async = _run_shardiokv_sparse(
        model, tokenizer, skv_bin,
        context_tokens=32768, codec=args.codec, wire_codec=wire_codec,
        facts=facts, decode_tokens=args.decode_tokens,
        run_accuracy=True, stagger_async_prefetch=True, refresh_interval=32,
    )

    # 3. 64K & 128K constant-VRAM scaling proof (128K Full-KV = 14.33 GiB > usable 16 GiB card!)
    p2_64k_async = _run_shardiokv_sparse(
        model, tokenizer, skv_bin,
        context_tokens=65536, codec=args.codec, wire_codec=wire_codec,
        facts=facts, decode_tokens=args.decode_tokens,
        run_accuracy=False, stagger_async_prefetch=True, refresh_interval=32,
    )
    p2_128k_async = _run_shardiokv_sparse(
        model, tokenizer, skv_bin,
        context_tokens=131072, codec=args.codec, wire_codec=wire_codec,
        facts=facts, decode_tokens=args.decode_tokens,
        run_accuracy=False, stagger_async_prefetch=True, refresh_interval=32,
    )

    receipt = {
        "schema": "shardiokv.phase2.receipt.v1",
        "gpu": torch.cuda.get_device_name(0),
        "model": Path(args.model).name,
        "codec": wire_codec,
        "stock_32k": stock_32k,
        "phase2_32k_sync": p2_32k_sync,
        "phase2_32k_async": p2_32k_async,
        "phase2_64k_async": p2_64k_async,
        "phase2_128k_async": p2_128k_async,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved receipt to {out_path}", flush=True)


if __name__ == "__main__":
    main()
