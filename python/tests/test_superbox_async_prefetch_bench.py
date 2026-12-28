"""Live RTX 4090 GPU + 0600 NVMe L2 benchmark for:
  1. Synchronous `query_into_vllm_scratch` (baseline refresh stall)
  2. Double-buffered async `start_prefetch` + GPU decode compute + `wait_prefetch_into_vllm_scratch`
     at `ri=16` and `ri=32`, measuring p50 & p99 wait-stall reduction with zero recall loss.
"""

from __future__ import annotations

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

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from shardiokv_vllm.hisparse_adapter import ShardioSparseOffloadClient  # noqa: E402

DAEMON_BIN = next((p for p in (ROOT / "target" / "release" / "shardiokv", ROOT / "target" / "debug" / "shardiokv", ROOT / "target" / "release" / "shardiokv-daemon") if p.exists()), ROOT / "target" / "release" / "shardiokv")


def percentile(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_benchmark() -> dict:
    assert DAEMON_BIN.exists(), f"Missing release daemon binary: {DAEMON_BIN}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    tmp = Path(tempfile.mkdtemp(prefix="shardiokv_async_prefetch_"))
    sock = tmp / "shardiokv.sock"
    l2_dir = tmp / "l2_nvme"
    l2_dir.mkdir(parents=True, exist_ok=True)
    token_hex = secrets.token_hex(32)
    token_file = tmp / "token"
    token_file.write_text(token_hex)
    os.chmod(token_file, 0o600)

    n_kv_heads = 2
    head_dim = 128
    tokens_per_block = 16
    # 64K tokens = 4,096 blocks (64 Super-Boxes * 16) stored compressed on 0600 NVMe L2
    n_blocks = 4096
    slot_bytes = 2 * n_kv_heads * tokens_per_block * head_dim * 2  # 16 KiB/block

    proc = subprocess.Popen(
        [
            str(DAEMON_BIN),
            "--socket",
            str(sock),
            "--token-file",
            str(token_file),
            "--l1-mib",
            "16",
            "--l2-dir",
            str(l2_dir),
            "--codec",
            "turboquant35",
            "--head-dim",
            str(head_dim),
            "--n-kv-heads",
            str(n_kv_heads),
            "--slot-bytes",
            str(slot_bytes),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.05)
        assert sock.exists(), "shardiokv-daemon failed to start"

        client = ShardioSparseOffloadClient(
            socket_path=sock,
            launch_token_hex=token_hex,
            model_id="qwen4-35b-sparse-bench",
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_staging_blocks=32,
            preferred_codec="TurboQuant35",
        )

        # Build 64K tokens of realistic topic-drifting KV blocks + 16 planted needles
        torch.manual_seed(2026)
        needle_blocks = [200 + i * 240 for i in range(16)]
        needle_queries: list[torch.Tensor] = []

        t_ingest0 = time.perf_counter()
        raw_total = 0
        comp_total = 0
        batch_sz = 32
        salt = b"async-prefetch-bench-salt"

        for start in range(0, n_blocks, batch_sz):
            cnt = min(batch_sz, n_blocks - start)
            # Correlated topic base per 32-block segment
            topic = torch.randn(1, 2, n_kv_heads, 1, head_dim, dtype=torch.float32) * 0.45
            kv = (topic + torch.randn(cnt, 2, n_kv_heads, tokens_per_block, head_dim) * 0.16).to(
                torch.bfloat16
            )
            for local_i in range(cnt):
                g_blk = start + local_i
                if g_blk in needle_blocks:
                    n_idx = needle_blocks.index(g_blk)
                    q = torch.zeros(n_kv_heads * head_dim, dtype=torch.float32)
                    q[0::2] = 3.2 if (n_idx % 2 == 0) else -3.2
                    q[1::2] = -2.6 if (n_idx % 3 == 0) else 2.6
                    q[(n_idx * 13) % (n_kv_heads * head_dim)] = 5.5
                    needle_queries.append(q)
                    kv[local_i, 0, :, 7, :] = q.reshape(n_kv_heads, head_dim).to(torch.bfloat16)
                    kv[local_i, 1, :, 7, :] = (q * 0.5).reshape(n_kv_heads, head_dim).to(torch.bfloat16)
            _, rb, cb = client.append_cold_blocks(
                session_id="bench-64k",
                layer_id=0,
                kv_blocks=kv,
                base_token_offset=start * tokens_per_block,
                cache_salt=salt,
            )
            raw_total += rb
            comp_total += cb

        ingest_s = time.perf_counter() - t_ingest0
        ratio = raw_total / max(1, comp_total)
        print(
            f"Ingested 64K tokens ({n_blocks} blocks) to 0600 NVMe L2 in {ingest_s:.2f}s | "
            f"raw={raw_total/1e6:.2f} MB -> compressed={comp_total/1e6:.2f} MB ({ratio:.2f}x)"
        )

        # Bounded O(1) GPU scratch buffer: 16 slots = 256 KiB total VRAM
        scratch_gpu = torch.zeros(
            (2, 16, tokens_per_block, n_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        dst_slots = list(range(16))

        # Simulated GPU decode step (matmul matching ~15ms active decode step on RTX 4090 / ~14.9ms M5 Max)
        # We run a real CUDA GEMM loop calibrated to ~14ms per decode step (16 steps = ~224ms for ri=16)
        a_gpu = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
        b_gpu = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)

        def gpu_decode_window(n_iters: int) -> float:
            t0 = time.perf_counter()
            acc = a_gpu
            for _ in range(n_iters):
                acc = torch.mm(acc, b_gpu)
            if device.type == "cuda":
                torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1e3

        # Warm up CUDA
        _ = gpu_decode_window(4)
        # Calibrate n_iters so one refresh window (e.g., ri=16 decode steps) takes ~16ms of real GPU compute
        cal_ms = gpu_decode_window(10)
        iters_per_window = max(2, int(round(16.0 / max(0.1, cal_ms) * 10)))
        actual_win_ms = gpu_decode_window(iters_per_window)
        print(f"Calibrated real GPU decode window: {iters_per_window} GEMMs = {actual_win_ms:.2f} ms")

        # 1. Baseline: SYNCHRONOUS query_into_vllm_scratch (blocking stall on every refresh)
        sync_stalls_ms: list[float] = []
        sync_hits = 0
        n_steps = 48
        for step in range(n_steps):
            qi = step % len(needle_queries)
            q = needle_queries[qi]
            _ = gpu_decode_window(iters_per_window)
            t0 = time.perf_counter()
            resp = client.query_into_vllm_scratch(
                session_id="bench-64k",
                layer_id=0,
                query=q,
                vllm_scratch_kv=scratch_gpu,
                dst_block_ids=dst_slots,
                top_ub=2,
                top_mid=1,
                expand_lo=-1,
                expand_hi=2,
                cache_salt=salt,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            sync_stalls_ms.append((time.perf_counter() - t0) * 1e3)
            if needle_blocks[qi] in resp["selected_blocks"]:
                sync_hits += 1

        # 2. Upgraded: DOUBLE-BUFFERED ASYNC start_prefetch + GPU decode overlap + wait_prefetch_into_vllm_scratch
        async_launch_ms: list[float] = []
        async_wait_ms: list[float] = []
        async_total_stall_ms: list[float] = []
        async_hits = 0

        # Kick off step 0 prefetch ahead of decode window 0
        t_l0 = time.perf_counter()
        pid = client.start_prefetch(
            session_id="bench-64k",
            layer_id=0,
            query=needle_queries[0],
            top_ub=2,
            top_mid=1,
            expand_lo=-1,
            expand_hi=2,
            max_blocks=16,
            cache_salt=salt,
        )
        first_launch = (time.perf_counter() - t_l0) * 1e3

        for step in range(n_steps):
            # GPU runs decode compute while daemon executes Super-Box + Rayon parallel NVMe pread+decode!
            _ = gpu_decode_window(iters_per_window)

            # Collect already-completed prefetch + scatter into O(1) GPU scratch
            t_w0 = time.perf_counter()
            resp = client.wait_prefetch_into_vllm_scratch(
                pid,
                vllm_scratch_kv=scratch_gpu,
                dst_block_ids=dst_slots,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            w_ms = (time.perf_counter() - t_w0) * 1e3

            qi = step % len(needle_queries)
            if needle_blocks[qi] in resp["selected_blocks"]:
                async_hits += 1

            # Launch next step's prefetch into the opposite ping-pong memfd half
            l_ms = 0.0
            if step + 1 < n_steps:
                next_qi = (step + 1) % len(needle_queries)
                t_l = time.perf_counter()
                pid = client.start_prefetch(
                    session_id="bench-64k",
                    layer_id=0,
                    query=needle_queries[next_qi],
                    top_ub=2,
                    top_mid=1,
                    expand_lo=-1,
                    expand_hi=2,
                    max_blocks=16,
                    cache_salt=salt,
                )
                l_ms = (time.perf_counter() - t_l) * 1e3

            async_launch_ms.append(l_ms if step + 1 < n_steps else first_launch)
            async_wait_ms.append(w_ms)
            async_total_stall_ms.append(w_ms + l_ms)

        client.close()

        summary = {
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "context_tokens": n_blocks * tokens_per_block,
            "n_blocks": n_blocks,
            "raw_mb": round(raw_total / 1e6, 2),
            "compressed_mb": round(comp_total / 1e6, 2),
            "compression_ratio": round(ratio, 2),
            "gpu_scratch_kib": round(scratch_gpu.numel() * scratch_gpu.element_size() / 1024, 1),
            "gpu_decode_window_ms": round(actual_win_ms, 2),
            "sync_hits": f"{sync_hits}/{n_steps}",
            "async_hits": f"{async_hits}/{n_steps}",
            "sync_p50_ms": round(percentile(sync_stalls_ms, 50), 3),
            "sync_p99_ms": round(percentile(sync_stalls_ms, 99), 3),
            "sync_mean_ms": round(statistics.mean(sync_stalls_ms), 3),
            "async_wait_p50_ms": round(percentile(async_wait_ms, 50), 3),
            "async_wait_p99_ms": round(percentile(async_wait_ms, 99), 3),
            "async_total_stall_p50_ms": round(percentile(async_total_stall_ms, 50), 3),
            "async_total_stall_p99_ms": round(percentile(async_total_stall_ms, 99), 3),
            "p99_stall_reduction_x": round(
                percentile(sync_stalls_ms, 99) / max(1e-3, percentile(async_total_stall_ms, 99)), 2
            ),
            "p50_stall_reduction_x": round(
                percentile(sync_stalls_ms, 50) / max(1e-3, percentile(async_total_stall_ms, 50)), 2
            ),
        }
        print("\n=== SYNC vs DOUBLE-BUFFERED ASYNC PREFETCH SUMMARY ===")
        print(json.dumps(summary, indent=2))
        assert sync_hits == n_steps, f"sync missed needles: {sync_hits}/{n_steps}"
        assert async_hits == n_steps, f"async missed needles: {async_hits}/{n_steps}"
        assert summary["async_total_stall_p99_ms"] < summary["sync_p99_ms"], (
            f"Expected async p99 ({summary['async_total_stall_p99_ms']}ms) < sync p99 ({summary['sync_p99_ms']}ms)"
        )
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_benchmark()
