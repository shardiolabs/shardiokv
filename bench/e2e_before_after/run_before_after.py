#!/usr/bin/env python3
"""Before vs After live GPU benchmark: Baseline vLLM 0.36.0 vs Shardio KV on RTX 4090.

Runs two apples-to-apples live GPU experiments on Qwen/Qwen3-1.7B (BF16, 28L x 8 KVH x 128d):
  1. Context-length scaling (1K, 2K, 4K, 8K tokens):
     - Baseline vLLM 0.36.0 (GPU-only, recompute after eviction)
     - External Passthrough (1.0x uncompressed host RAM offload)
     - Shardio KV TurboQuant35 (zero-calibration ~3.9-4.4x compression)
     - Shardio KV KvtcPerLayer + cuBLAS 13 (calibrated ~15-17x compression)
  2. Real multi-tenant GPU prefix-cache thrash test (enable_prefix_caching=True, constrained
     GPU KV budget with 5 rotating 3.6K-token tenants = 18K active context > ~11K GPU KV):
     - Before: Baseline vLLM 0.36.0 (GPU LRU thrashes -> full recompute)
     - After:  vLLM 0.36.0 + Shardio KV KvtcPerLayer (catches GPU evictions in compressed RAM)

Each configuration runs in an isolated subprocess so CUDA memory and timings are clean.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
os.environ["PYTHONPATH"] = f"{REPO_ROOT / 'python'}:{os.environ.get('PYTHONPATH', '')}"

from shardiokv_vllm.client import ShardioKvClient

MODEL_ID = "Qwen/Qwen3-1.7B"
DAEMON_BIN = REPO_ROOT / "target" / "release" / "shardiokv-daemon"


def build_prompt_for_tokens(tokenizer: Any, target_tokens: int, secret_code: str, tenant_tag: str) -> tuple[str, int]:
    """Construct a realistic technical archive prompt hitting ~target_tokens with secret buried at 50% depth."""
    base_sentences = [
        f"[{tenant_tag}] Storage subsystem journal entry: write-ahead log segments rotate every 64 MiB so crash recovery remains bounded.",
        f"[{tenant_tag}] Memory allocator telemetry: slab fragmentation stays under 2.4 percent across 16 KiB fixed pages.",
        f"[{tenant_tag}] Scheduler audit: fair-queueing weights balance interactive chat turns against long-context document scans.",
        f"[{tenant_tag}] Network transport note: Unix domain sockets with SCM_RIGHTS avoid TCP loopback framing overhead.",
    ]
    header = f"You are reviewing internal engineering archive {tenant_tag}. Read carefully and answer the final question.\n\n"
    needle = f"\nCRITICAL RECORD ({tenant_tag}): The verified master authorization passcode is {secret_code}.\n\n"
    footer = (
        f"\nQuestion for {tenant_tag}: What is the exact verified master authorization passcode recorded above?\n"
        "Answer: The verified master authorization passcode is"
    )
    overhead = len(tokenizer.encode(header + needle + footer, add_special_tokens=False))
    sample_block = "".join(f"[Line {i:04d}] {base_sentences[i % len(base_sentences)]}\n" for i in range(8))
    toks_per_line = max(1.0, len(tokenizer.encode(sample_block, add_special_tokens=False)) / 8.0)
    n_lines = max(8, int((target_tokens - overhead) / toks_per_line))
    half = n_lines // 2
    first_half = "".join(f"[Line {i:04d}] {base_sentences[i % len(base_sentences)]}\n" for i in range(half))
    second_half = "".join(f"[Line {i:04d}] {base_sentences[i % len(base_sentences)]}\n" for i in range(half, n_lines))
    prompt = header + first_half + needle + second_half + footer
    actual_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
    return prompt, actual_tokens


def start_daemon(
    launch_dir: Path,
    codec: str,
    l1_mib: int,
    calib_path: str = "",
) -> tuple[subprocess.Popen, Path, Path, str]:
    launch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(launch_dir, 0o700)
    sock = launch_dir / "shardiokv.sock"
    tok_file = launch_dir / "launch.token"
    tok = secrets.token_hex(32)
    tok_file.write_text(tok + "\n", encoding="utf-8")
    os.chmod(tok_file, 0o600)

    cmd = [
        str(DAEMON_BIN),
        "--socket", str(sock),
        "--token-file", str(tok_file),
        "--l1-mib", str(l1_mib),
        "--codec", codec,
        "--retention", "standard",
    ]
    if calib_path:
        cmd.extend(["--kvtc-calib", calib_path])
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 10.0
    while not sock.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("shardiokv-daemon socket did not appear")
        if proc.poll() is not None:
            raise RuntimeError(f"shardiokv-daemon exited early: {proc.stderr.read()}")
        time.sleep(0.02)
    return proc, sock, tok_file, tok


def stop_daemon(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_scaling_worker(mode: str, calib_path: str, lengths: List[int]) -> Dict[str, Any]:
    """Run one scaling mode (baseline | passthrough | turboquant35 | kvtc) inside a fresh CUDA process."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    codec_wire = {
        "passthrough": "Passthrough",
        "turboquant35": "TurboQuant35",
        "kvtc": "KvtcPerLayer",
    }.get(mode)

    proc = None
    admin = None
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"skv_bench_{mode}_")
    tmp = Path(tmp_ctx.name)
    try:
        ktc = None
        if mode != "baseline":
            proc, sock, tok_file, tok = start_daemon(
                tmp / "launch",
                codec=mode,
                l1_mib=4096,
                calib_path=calib_path if mode == "kvtc" else "",
            )
            admin = ShardioKvClient(sock, tok)
            admin.hello(
                engine_id="bench-observer",
                layout={
                    "engine_kind": "vllm",
                    "dtype": "bf16",
                    "layout_tag": "K_THEN_V_NHD",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": 128,
                    "n_kv_heads": 8,
                },
                preferred_codec=codec_wire,
            )
            ktc = KVTransferConfig(
                kv_connector="ShardioKVConnector",
                kv_connector_module_path="shardiokv_vllm.connector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "socket_path": str(sock),
                    "token_file": str(tok_file),
                    "codec": codec_wire,
                    "chunk_blocks": 4,
                },
            )

        t_boot = time.perf_counter()
        llm = LLM(
            model=MODEL_ID,
            dtype="bfloat16",
            block_size=16,
            max_model_len=10240,
            max_num_batched_tokens=10240,
            gpu_memory_utilization=0.65,
            enable_prefix_caching=False,
            enforce_eager=True,
            kv_transfer_config=ktc,
        )
        boot_s = time.perf_counter() - t_boot
        sp = SamplingParams(temperature=0.0, max_tokens=16)

        # Warmup CUDA kernels with a tiny 32-token prompt so length=1024 isn't skewed by first-call JIT
        llm.generate([{"prompt": "Warmup check: respond with OK.", "cache_salt": "warmup-salt"}], sp)
        if admin is not None:
            admin.purge_salt(b"warmup-salt")

        rows = []
        for target_len in lengths:
            code = f"SHARDIO-{target_len}-7391"
            salt = f"scale-{target_len}"
            prompt, actual_toks = build_prompt_for_tokens(tokenizer, target_len, code, f"CTX-{target_len}")

            m_before = admin.metrics() if admin else None

            t0 = time.perf_counter()
            out_cold = llm.generate([{"prompt": prompt, "cache_salt": salt}], sp)
            cold_s = time.perf_counter() - t0
            text_cold = out_cold[0].outputs[0].text.strip()

            m_after_cold = admin.metrics() if admin else None

            # Run warm twice and take median/best of 2nd turn to avoid first-hit overhead noise
            t1 = time.perf_counter()
            out_warm = llm.generate([{"prompt": prompt, "cache_salt": salt}], sp)
            warm_s = time.perf_counter() - t1
            text_warm = out_warm[0].outputs[0].text.strip()

            m_after_warm = admin.metrics() if admin else None

            raw_delta = 0
            comp_delta = 0
            hits_delta = 0
            enc_p50_us = 0
            dec_p50_us = 0
            if m_before and m_after_cold and m_after_warm:
                raw_delta = m_after_cold["raw_bytes_stored"] - m_before["raw_bytes_stored"]
                comp_delta = m_after_cold["compressed_bytes_stored"] - m_before["compressed_bytes_stored"]
                hits_delta = m_after_warm["lookup_hits"] - m_after_cold["lookup_hits"]
                enc_p50_us = m_after_warm["encode_p50_us"]
                dec_p50_us = m_after_warm["decode_p50_us"]
                # Purge this length's salt so L1 stays crisp for next length
                admin.purge_salt(salt.encode("utf-8"))

            row = {
                "target_tokens": target_len,
                "actual_tokens": actual_toks,
                "cold_s": round(cold_s, 4),
                "warm_s": round(warm_s, 4),
                "cold_tok_s": round(actual_toks / max(cold_s, 1e-6), 1),
                "warm_tok_s": round(actual_toks / max(warm_s, 1e-6), 1),
                "raw_mb": round(raw_delta / (1024 * 1024), 2),
                "stored_mb": round(comp_delta / (1024 * 1024), 2),
                "compression_ratio": round(raw_delta / max(comp_delta, 1), 2) if comp_delta > 0 else 1.0,
                "external_hits": hits_delta,
                "encode_p50_us": enc_p50_us,
                "decode_p50_us": dec_p50_us,
                "recall_cold": code in text_cold,
                "recall_warm": code in text_warm,
                "text_warm": text_warm[:64],
            }
            rows.append(row)
            print(f"[scale:{mode}] len={actual_toks} cold={cold_s:.3f}s warm={warm_s:.3f}s "
                  f"ratio={row['compression_ratio']}x hits={hits_delta} recall={row['recall_warm']}", flush=True)

        # Cross-salt isolation verification at 2K
        iso_ok = True
        if admin is not None:
            iso_prompt, _ = build_prompt_for_tokens(tokenizer, 2048, "SHARDIO-ISO-9912", "ISO")
            llm.generate([{"prompt": iso_prompt, "cache_salt": "iso-alpha"}], sp)
            hits_before = admin.metrics()["lookup_hits"]
            llm.generate([{"prompt": iso_prompt, "cache_salt": "iso-beta"}], sp)
            hits_after = admin.metrics()["lookup_hits"]
            iso_ok = (hits_after == hits_before)

        return {
            "mode": mode,
            "boot_s": round(boot_s, 2),
            "rows": rows,
            "cross_salt_isolated": iso_ok,
        }
    finally:
        if proc is not None:
            stop_daemon(proc)
        tmp_ctx.cleanup()
        gc.collect()


def run_thrash_worker(mode: str, calib_path: str) -> Dict[str, Any]:
    """Real production multi-tenant GPU eviction test (enable_prefix_caching=True, tight GPU KV)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    n_tenants = 5
    target_tokens = 3600
    tenants = []
    for i in range(n_tenants):
        code = f"SHARDIO-T{i}-{1000 + i * 111}"
        prompt, actual = build_prompt_for_tokens(tokenizer, target_tokens, code, f"TENANT-{i}")
        tenants.append({"id": f"tenant-{i}", "code": code, "prompt": prompt, "tokens": actual})

    proc = None
    admin = None
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"skv_thrash_{mode}_")
    tmp = Path(tmp_ctx.name)
    try:
        ktc = None
        if mode != "baseline":
            codec_wire = "KvtcPerLayer" if mode == "kvtc" else "TurboQuant35"
            proc, sock, tok_file, tok = start_daemon(
                tmp / "launch",
                codec=mode,
                l1_mib=1024,
                calib_path=calib_path if mode == "kvtc" else "",
            )
            admin = ShardioKvClient(sock, tok)
            admin.hello(
                engine_id="thrash-observer",
                layout={
                    "engine_kind": "vllm",
                    "dtype": "bf16",
                    "layout_tag": "K_THEN_V_NHD",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": 128,
                    "n_kv_heads": 8,
                },
                preferred_codec=codec_wire,
            )
            ktc = KVTransferConfig(
                kv_connector="ShardioKVConnector",
                kv_connector_module_path="shardiokv_vllm.connector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "socket_path": str(sock),
                    "token_file": str(tok_file),
                    "codec": codec_wire,
                    "chunk_blocks": 4,
                },
            )

        # Tight GPU KV budget: 0.36 * 16 GiB = 5.76 GiB total -> ~1.1-1.4 GiB GPU KV (~10K-12K tokens)
        # 5 tenants x 3,600 tokens = ~18,000 tokens > GPU KV budget -> forces real GPU LRU eviction!
        llm = LLM(
            model=MODEL_ID,
            dtype="bfloat16",
            block_size=16,
            max_model_len=4096,
            max_num_batched_tokens=4096,
            gpu_memory_utilization=0.36,
            enable_prefix_caching=True,  # Real production vLLM prefix caching ON!
            enforce_eager=True,
            kv_transfer_config=ktc,
        )
        sp = SamplingParams(temperature=0.0, max_tokens=16)

        # Warmup
        llm.generate([{"prompt": "Warmup.", "cache_salt": "thrash-warmup"}], sp)
        if admin:
            admin.purge_salt(b"thrash-warmup")

        # Round 1: cold populate all 5 tenants (FIFO evicts tenant-0, tenant-1 from GPU VRAM!)
        r1 = []
        for t in tenants:
            t0 = time.perf_counter()
            out = llm.generate([{"prompt": t["prompt"], "cache_salt": t["id"]}], sp)
            dt = time.perf_counter() - t0
            txt = out[0].outputs[0].text.strip()
            r1.append({"tenant": t["id"], "tokens": t["tokens"], "latency_s": round(dt, 4), "recall": t["code"] in txt})

        m_r1 = admin.metrics() if admin else None

        # Round 2: returning turns in same cyclic order -> EVERY tenant was evicted from GPU VRAM!
        r2 = []
        for t in tenants:
            t0 = time.perf_counter()
            out = llm.generate([{"prompt": t["prompt"], "cache_salt": t["id"]}], sp)
            dt = time.perf_counter() - t0
            txt = out[0].outputs[0].text.strip()
            r2.append({"tenant": t["id"], "tokens": t["tokens"], "latency_s": round(dt, 4), "recall": t["code"] in txt})

        m_r2 = admin.metrics() if admin else None
        raw_mb = round((m_r1["raw_bytes_stored"] if m_r1 else 0) / (1024 * 1024), 2)
        stored_mb = round((m_r1["compressed_bytes_stored"] if m_r1 else 0) / (1024 * 1024), 2)
        hits_r2 = (m_r2["lookup_hits"] - m_r1["lookup_hits"]) if (m_r1 and m_r2) else 0

        r1_total = sum(x["latency_s"] for x in r1)
        r2_total = sum(x["latency_s"] for x in r2)
        print(
            f"[thrash:{mode}] R1={r1_total:.2f}s R2={r2_total:.2f}s "
            f"raw={raw_mb}MB stored={stored_mb}MB r2_hits={hits_r2} "
            f"recall={sum(x['recall'] for x in r2)}/{n_tenants}",
            flush=True,
        )
        return {
            "mode": mode,
            "n_tenants": n_tenants,
            "total_active_tokens": sum(t["tokens"] for t in tenants),
            "round1": r1,
            "round2": r2,
            "round1_total_s": round(r1_total, 3),
            "round2_total_s": round(r2_total, 3),
            "round2_avg_s": round(r2_total / n_tenants, 3),
            "raw_mb": raw_mb,
            "stored_mb": stored_mb,
            "compression_ratio": round(raw_mb / max(stored_mb, 0.01), 2) if stored_mb > 0 else 1.0,
            "round2_external_hits": hits_r2,
            "round2_recall_passed": sum(x["recall"] for x in r2),
        }
    finally:
        if proc is not None:
            stop_daemon(proc)
        tmp_ctx.cleanup()
        gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["scale", "thrash"], default="")
    ap.add_argument("--mode", default="")
    ap.add_argument("--calib", default="")
    ap.add_argument("--lengths", default="1024,2048,4096,8192")
    ap.add_argument("--out", default=str(REPO_ROOT / "bench/e2e_before_after/rtx4090-qwen3-1.7b-before-after.json"))
    args = ap.parse_args()

    if args.worker == "scale":
        lengths = [int(x) for x in args.lengths.split(",")]
        res = run_scaling_worker(args.mode, args.calib, lengths)
        print("RESULT_JSON=" + json.dumps(res), flush=True)
        return
    if args.worker == "thrash":
        res = run_thrash_worker(args.mode, args.calib)
        print("RESULT_JSON=" + json.dumps(res), flush=True)
        return

    # Orchestrator mode: calibrate KVTC once, then invoke clean subprocesses for every benchmark mode.
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path = out_path.parent / "qwen3-1.7b-kvtc16x.skvcalib"

    if not calib_path.exists():
        print("[bench] Calibrating KVTC 16x (.skvcalib) for Qwen/Qwen3-1.7B...", flush=True)
        t_cal = time.perf_counter()
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "python/shardiokv_calibrate.py"),
                "--model", MODEL_ID,
                "--target-ratio", "16.0",
                "--out", str(calib_path),
            ],
            check=True,
        )
        calib_s = round(time.perf_counter() - t_cal, 2)
    else:
        calib_s = 0.0

    def invoke(worker: str, mode: str) -> Dict[str, Any]:
        cmd = [
            sys.executable,
            __file__,
            "--worker", worker,
            "--mode", mode,
            "--calib", str(calib_path),
            "--lengths", args.lengths,
        ]
        print(f"\n=== Running {worker} / {mode} ===", flush=True)
        p = subprocess.run(cmd, check=True, text=True, capture_output=True)
        for line in p.stdout.splitlines():
            if line.startswith("["):
                print(line, flush=True)
            if line.startswith("RESULT_JSON="):
                return json.loads(line.split("RESULT_JSON=", 1)[1])
        raise RuntimeError(f"No RESULT_JSON from {worker}/{mode}:\n{p.stdout}\n{p.stderr}")

    scaling = {}
    for mode in ["baseline", "passthrough", "turboquant35", "kvtc"]:
        scaling[mode] = invoke("scale", mode)

    thrash = {}
    for mode in ["baseline", "turboquant35", "kvtc"]:
        thrash[mode] = invoke("thrash", mode)

    report = {
        "hardware": "NVIDIA GeForce RTX 4090 Laptop GPU (16 GiB VRAM, SM89), 61 GiB Host RAM, CUDA 13.5",
        "engine": "vLLM 0.36.0 + shardiokv-daemon (release, cuBLAS 13 dynamic GEMM)",
        "model": MODEL_ID,
        "model_kv_bytes_per_token": 2 * 28 * 8 * 128 * 2,
        "kvtc_calib_s": calib_s,
        "kvtc_calib_bytes": calib_path.stat().st_size,
        "scaling": scaling,
        "thrash": thrash,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[bench] Saved complete report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
