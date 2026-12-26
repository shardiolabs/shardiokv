#!/usr/bin/env python3
"""Before vs After live GPU benchmark on 121 GiB NVIDIA GB10:
Qwen3.8-27B-NVFP4 (27B hybrid: 16 full-attention + 48 linear-attention GDN layers)
under vLLM 0.35.0 with and without Shardio KV (`shardiokv-daemon`).

Runs two apples-to-apples live GPU experiments in isolated subprocesses:
  1. Context-length scaling (4K, 8K, 16K, 32K tokens):
     - Before: Baseline vLLM 0.35.0 (GPU-only recompute after eviction)
     - Reference: External Passthrough (1.0x uncompressed host offload)
     - After: Shardio KV TurboQuant35 (zero-calibration compressed AttentionKv + lossless GDN RecurrentState + verbatim chunk-0 sinks)
  2. Multi-tenant GPU prefix-cache eviction test (enable_prefix_caching=True, tight GPU KV budget):
     - 4 rotating 12K-token tenants (48K active context > GPU KV budget)
     - Before: Baseline vLLM 0.35.0 (GPU LRU thrashes -> full 12K recompute)
     - After:  vLLM 0.35.0 + Shardio KV TurboQuant35 (catches GPU evictions in compressed RAM)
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

MODEL_DIR = "/home/edurdias/.cache/huggingface/hub/models--RadixArk--Qwen3.8-27B-NVFP4-BF16-LMHead/snapshots/009632fef96dd349150baa780c984e62e70e91fe"
MODEL_LABEL = "RadixArk/Qwen3.8-27B-NVFP4-BF16-LMHead"
DAEMON_BIN = REPO_ROOT / "target" / "release" / "shardiokv-daemon"


def build_prompt_for_tokens(tokenizer: Any, target_tokens: int, secret_code: str, tenant_tag: str) -> tuple[str, int]:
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
    n_lines = max(16, int((target_tokens - overhead) / toks_per_line))
    half = n_lines // 2
    first_half = "".join(f"[Line {i:04d}] {base_sentences[i % len(base_sentences)]}\n" for i in range(half))
    second_half = "".join(f"[Line {i:04d}] {base_sentences[i % len(base_sentences)]}\n" for i in range(half, n_lines))
    user_msg = header + first_half + needle + second_half + footer
    try:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
    actual_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
    return prompt, actual_tokens


def start_daemon(launch_dir: Path, codec: str, l1_mib: int) -> tuple[subprocess.Popen, Path, Path, str]:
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
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 10.0
    while not sock.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("shardiokv-daemon socket timeout")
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


def make_ktc(sock: Path, tok_file: Path, codec_wire: str, chunk_blocks: int = 1) -> Any:
    from vllm.config import KVTransferConfig

    return KVTransferConfig(
        kv_connector="ShardioKVConnector",
        kv_connector_module_path="shardiokv_vllm.connector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "socket_path": str(sock),
            "token_file": str(tok_file),
            "codec": codec_wire,
            "chunk_blocks": chunk_blocks,
            "pool_slots": 64,
        },
    )


def run_scaling_worker(mode: str, lengths: List[int]) -> Dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    codec_wire = {"passthrough": "Passthrough", "turboquant35": "TurboQuant35"}.get(mode)

    proc = None
    admin = None
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"skv27b_{mode}_")
    tmp = Path(tmp_ctx.name)
    try:
        ktc = None
        if mode != "baseline":
            proc, sock, tok_file, tok = start_daemon(tmp / "launch", codec=mode, l1_mib=16384)
            admin = ShardioKvClient(sock, tok, timeout_s=60.0)
            admin.hello(
                engine_id="spark27b-observer",
                layout={
                    "engine_kind": "vllm",
                    "dtype": "bf16",
                    "layout_tag": "K_THEN_V_NHD",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": 256,
                    "n_kv_heads": 4,
                },
                preferred_codec=codec_wire,
            )
            ktc = make_ktc(sock, tok_file, codec_wire, chunk_blocks=1)

        max_len = max(lengths) + 2048
        t_boot = time.perf_counter()
        llm = LLM(
            model=MODEL_DIR,
            dtype="bfloat16",
            kv_cache_dtype="bfloat16",
            max_model_len=max_len,
            max_num_batched_tokens=max_len,
            gpu_memory_utilization=0.65,
            enable_prefix_caching=True,
            prefix_cache_retention_interval=832,
            enforce_eager=True,
            kernel_config={"enable_flashinfer_autotune": False, "enable_cutedsl_warmup": False},
            kv_transfer_config=ktc,
        )
        boot_s = time.perf_counter() - t_boot
        sp = SamplingParams(temperature=0.0, max_tokens=32)

        # Warmup
        llm.generate([{"prompt": "Warmup check: reply OK.", "cache_salt": "warmup-salt"}], sp)
        llm.reset_prefix_cache()
        if admin:
            admin.purge_salt(b"warmup-salt")

        rows = []
        for target_len in lengths:
            code = f"SHARDIO27B-{target_len}-9421"
            salt = f"scale27b-{target_len}"
            prompt, actual_toks = build_prompt_for_tokens(tokenizer, target_len, code, f"CTX-{target_len}")

            m_before = admin.metrics() if admin else None
            t0 = time.perf_counter()
            out_cold = llm.generate([{"prompt": prompt, "cache_salt": salt}], sp)
            cold_s = time.perf_counter() - t0
            text_cold = out_cold[0].outputs[0].text.strip()

            m_after_cold = admin.metrics() if admin else None

            # Evict GPU prefix cache (simulating multi-tenant GPU eviction) while external shardiokv retains KV!
            llm.reset_prefix_cache()

            t1 = time.perf_counter()
            out_warm = llm.generate([{"prompt": prompt, "cache_salt": salt}], sp)
            warm_s = time.perf_counter() - t1
            text_warm = out_warm[0].outputs[0].text.strip()

            m_after_warm = admin.metrics() if admin else None
            llm.reset_prefix_cache()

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
                "text_warm": text_warm[:80],
            }
            rows.append(row)
            print(
                f"[spark27b:{mode}] len={actual_toks} cold={cold_s:.3f}s warm={warm_s:.3f}s "
                f"raw={row['raw_mb']}MB stored={row['stored_mb']}MB ratio={row['compression_ratio']}x "
                f"hits={hits_delta} recall={row['recall_warm']}",
                flush=True,
            )

        iso_ok = True
        if admin is not None:
            iso_prompt, _ = build_prompt_for_tokens(tokenizer, 4096, "SHARDIO-ISO-8831", "ISO")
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


def run_thrash_worker(mode: str) -> Dict[str, Any]:
    """Multi-tenant GPU prefix-cache eviction test (enable_prefix_caching=True, tight GPU KV blocks)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    n_tenants = 4
    target_tokens = 8192
    tenants = []
    for i in range(n_tenants):
        code = f"SHARDIO27B-T{i}-{3000 + i * 222}"
        prompt, actual = build_prompt_for_tokens(tokenizer, target_tokens, code, f"TENANT-{i}")
        tenants.append({"id": f"tenant-{i}", "code": code, "prompt": prompt, "tokens": actual})

    proc = None
    admin = None
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"skv27b_thrash_{mode}_")
    tmp = Path(tmp_ctx.name)
    try:
        ktc = None
        if mode != "baseline":
            codec_wire = "TurboQuant35"
            proc, sock, tok_file, tok = start_daemon(tmp / "launch", codec="turboquant35", l1_mib=16384)
            admin = ShardioKvClient(sock, tok, timeout_s=60.0)
            admin.hello(
                engine_id="spark27b-thrash-observer",
                layout={
                    "engine_kind": "vllm",
                    "dtype": "bf16",
                    "layout_tag": "K_THEN_V_NHD",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": 256,
                    "n_kv_heads": 4,
                },
                preferred_codec=codec_wire,
            )
            ktc = make_ktc(sock, tok_file, codec_wire, chunk_blocks=1)

        # Constrain GPU KV to ~20K tokens via num_gpu_blocks_override so 4 x 8K = 32K active tokens
        # strictly exceeds GPU VRAM KV capacity and triggers real GPU prefix-cache LRU eviction!
        llm = LLM(
            model=MODEL_DIR,
            dtype="bfloat16",
            kv_cache_dtype="bfloat16",
            max_model_len=10240,
            max_num_batched_tokens=10240,
            gpu_memory_utilization=0.45,
            num_gpu_blocks_override=96,  # 96 blocks across 4 groups (~24 blocks/group x 832 = ~19.9K tokens < 32K)
            enable_prefix_caching=True,
            prefix_cache_retention_interval=832,
            enforce_eager=True,
            kernel_config={"enable_flashinfer_autotune": False, "enable_cutedsl_warmup": False},
            kv_transfer_config=ktc,
        )
        sp = SamplingParams(temperature=0.0, max_tokens=32)

        llm.generate([{"prompt": "Warmup.", "cache_salt": "thrash-warmup"}], sp)
        if admin:
            admin.purge_salt(b"thrash-warmup")

        r1 = []
        for t in tenants:
            t0 = time.perf_counter()
            out = llm.generate([{"prompt": t["prompt"], "cache_salt": t["id"]}], sp)
            dt = time.perf_counter() - t0
            txt = out[0].outputs[0].text.strip()
            r1.append({"tenant": t["id"], "tokens": t["tokens"], "latency_s": round(dt, 4), "recall": t["code"] in txt})

        m_r1 = admin.metrics() if admin else None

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
            f"[spark27b-thrash:{mode}] R1={r1_total:.2f}s R2={r2_total:.2f}s "
            f"raw={raw_mb}MB stored={stored_mb}MB hits={hits_r2} recall={sum(x['recall'] for x in r2)}/{n_tenants}",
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
    ap.add_argument("--lengths", default="4096,8192,16384,32768")
    ap.add_argument("--out", default="/tmp/shardiokv-bench/gb10-qwen38-27b-before-after.json")
    args = ap.parse_args()

    if args.worker == "scale":
        lengths = [int(x) for x in args.lengths.split(",")]
        res = run_scaling_worker(args.mode, lengths)
        print("RESULT_JSON=" + json.dumps(res), flush=True)
        return
    if args.worker == "thrash":
        res = run_thrash_worker(args.mode)
        print("RESULT_JSON=" + json.dumps(res), flush=True)
        return

    def invoke(worker: str, mode: str) -> Dict[str, Any]:
        cmd = [sys.executable, __file__, "--worker", worker, "--mode", mode, "--lengths", args.lengths]
        print(f"\n=== Running {worker} / {mode} ===", flush=True)
        p = subprocess.run(cmd, text=True, capture_output=True)
        if p.returncode != 0:
            print(f"=== FAILED {worker}/{mode} (rc={p.returncode}) ===\nSTDOUT:\n{p.stdout[-2000:]}\nSTDERR:\n{p.stderr[-2000:]}", flush=True)
            raise subprocess.CalledProcessError(p.returncode, cmd)
        for line in p.stdout.splitlines():
            if line.startswith("["):
                print(line, flush=True)
            if line.startswith("RESULT_JSON="):
                return json.loads(line.split("RESULT_JSON=", 1)[1])
        raise RuntimeError(f"No RESULT_JSON from {worker}/{mode}:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")

    scaling = {}
    for mode in ["baseline", "passthrough", "turboquant35"]:
        scaling[mode] = invoke("scale", mode)

    thrash = {}
    for mode in ["baseline", "turboquant35"]:
        thrash[mode] = invoke("thrash", mode)

    report = {
        "hardware": "NVIDIA GB10 (121 GiB unified memory, aarch64, 20-core Grace CPU)",
        "engine": "vLLM 0.35.0 + shardiokv-daemon (aarch64 release, Rayon multi-core)",
        "model": MODEL_LABEL,
        "model_arch": "Qwen3_5ForConditionalGeneration (27B NVFP4, 64L = 16 full-attention [kvh=4, hd=256] + 48 linear-attention GDN)",
        "scaling": scaling,
        "thrash": thrash,
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[bench] Saved complete 27B GB10 report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
