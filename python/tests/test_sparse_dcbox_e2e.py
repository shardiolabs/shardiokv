#!/usr/bin/env python3
"""Phase 2 Sparse Offload E2E test: `DC-Box` (B=16) + compressed L2 NVMe in `shardiokv-daemon`.

Streams 16,384 tokens (1,024 blocks of 16 tokens) with 8 planted needles (including
block-boundary slot 15 whose [-1..+4] span crosses into block b+1) to `0600` L2 NVMe
(`POSIX_FADV_DONTNEED`) compressed via pure-Rust `TurboQuant35`, then queries each needle
through `ShardioSparseOffloadClient` and verifies:
  1. >98% DC-Box block pruning (<= 10 blocks loaded out of 1,024)
  2. 8/8 (100%) planted needle AND cross-block neighbor retrieval
  3. Compressed NVMe disk footprint (~3.5-4x smaller than BF16, ~2x smaller than int8)
  4. Strict `cache_salt` tenant isolation
"""

from __future__ import annotations

import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from shardiokv_vllm.hisparse_adapter import ShardioSparseOffloadClient


def _wait_for_socket(sock: Path, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock.exists():
            return
        time.sleep(0.02)
    raise TimeoutError(f"daemon socket {sock} did not appear")


def main() -> None:
    daemon_bin = next((p for p in (REPO_ROOT / "target" / "release" / "shardiokv", REPO_ROOT / "target" / "debug" / "shardiokv", REPO_ROOT / "target" / "release" / "shardiokv-daemon") if p.exists()), REPO_ROOT / "target" / "release" / "shardiokv")
    assert daemon_bin.exists(), f"Build release daemon first: {daemon_bin}"

    n_kv_heads = 2   # Matches Qwen4-35B-A3B QSA geometry (2 KV heads)
    head_dim = 128
    tokens_per_block = 16
    n_blocks = 1024  # 16,384 tokens per layer
    slot_bytes = 2 * n_kv_heads * tokens_per_block * head_dim * 2  # 16 KiB per block

    with tempfile.TemporaryDirectory(prefix="shardiokv_sparse_") as tmp_str:
        tmp = Path(tmp_str)
        sock = tmp / "run" / "shardiokv.sock"
        l2_dir = tmp / "nvme_l2"
        token = secrets.token_hex(32)
        token_file = tmp / "launch.token"
        token_file.write_text(token, encoding="utf-8")
        os.chmod(token_file, 0o600)

        proc = subprocess.Popen(
            [
                str(daemon_bin),
                "--socket",
                str(sock),
                "--token-file",
                str(token_file),
                "--l1-mib",
                "64",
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
            text=True,
        )
        try:
            _wait_for_socket(sock)
            client = ShardioSparseOffloadClient(
                socket_path=sock,
                launch_token_hex=token,
                model_id="Qwen/Qwen4-35B-A3B-QSA-sim",
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                tokens_per_block=tokens_per_block,
                max_staging_blocks=64,
                preferred_codec="TurboQuant35",
            )

            # Build 1,024 blocks (16,384 tokens) with 8 orthogonal planted needles at block boundary slot 15
            g = torch.Generator(device="cpu").manual_seed(2026)
            kv = (torch.randn((n_blocks, 2, n_kv_heads, tokens_per_block, head_dim), generator=g) * 0.25).to(
                torch.bfloat16
            )
            needle_blocks = [64, 192, 320, 448, 576, 704, 832, 960]
            needles = []
            for nb in needle_blocks:
                q_vec = F.normalize(torch.randn((n_kv_heads, head_dim), generator=g), dim=-1) * 6.0
                kv[nb, 0, :, 15, :] = q_vec.to(torch.bfloat16)  # Plant at slot 15 (block boundary!)
                needles.append((nb, q_vec))

            t0 = time.perf_counter()
            indexed, raw_b, comp_b = client.append_cold_blocks(
                session_id="sess-16k",
                layer_id=0,
                kv_blocks=kv,
                base_token_offset=0,
                cache_salt=b"tenant-alpha",
            )
            ingest_ms = (time.perf_counter() - t0) * 1000.0
            assert indexed == n_blocks
            nvme_ratio = raw_b / max(comp_b, 1)
            assert nvme_ratio > 3.0, f"expected >3.0x compressed NVMe ratio, got {nvme_ratio:.2f}x"

            # Verify strict salt isolation
            iso_resp, iso_t = client.query_and_load_blocks(
                session_id="sess-16k",
                layer_id=0,
                query=needles[0][1],
                cache_salt=b"tenant-beta",
            )
            assert iso_resp["total_blocks"] == 0 and iso_t.shape[0] == 0

            # Query all 8 needles and verify exact needle block + cross-block neighbor (nb + 1) retrieval
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            needle_hits = 0
            span_hits = 0
            prune_ratios = []
            query_times_ms = []

            for nb, q_vec in needles:
                tq0 = time.perf_counter()
                resp, loaded = client.query_and_load_blocks(
                    session_id="sess-16k",
                    layer_id=0,
                    query=q_vec,
                    top_ub=2,
                    top_mid=1,
                    expand_lo=-1,
                    expand_hi=4,
                    max_blocks=8,
                    cache_salt=b"tenant-alpha",
                    device=device,
                )
                query_times_ms.append((time.perf_counter() - tq0) * 1000.0)
                sel = resp["selected_blocks"]
                prune_ratios.append(resp["prune_ratio"])
                if nb in sel:
                    needle_hits += 1
                if (nb + 1) in sel:
                    span_hits += 1
                assert loaded.shape[0] == len(sel)

            avg_prune = 100.0 * sum(prune_ratios) / len(prune_ratios)
            avg_q_ms = sum(query_times_ms) / len(query_times_ms)
            assert needle_hits == len(needles), f"missed needles: {needle_hits}/{len(needles)}"
            assert span_hits == len(needles), f"missed cross-block spans: {span_hits}/{len(needles)}"
            assert avg_prune > 99.0, f"expected >99% pruning, got {avg_prune:.2f}%"

            client.close()
            print(
                f"[sparse-dcbox] PASS (device={device}, tokens=16384, nvme_ratio={nvme_ratio:.2f}x, "
                f"prune={avg_prune:.2f}%, needles={needle_hits}/{len(needles)}, "
                f"cross_block_spans={span_hits}/{len(needles)}, ingest={ingest_ms:.1f}ms, avg_query={avg_q_ms:.2f}ms)"
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
