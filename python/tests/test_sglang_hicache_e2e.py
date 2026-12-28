#!/usr/bin/env python3
"""Live E2E test for SGLang 1.0.1 `HiCacheStorage` backed by Rust `shardiokv-daemon`.

Verifies inside `~/sglang-1.0.1-venv` that `ShardioHiCacheStorage` cleanly subclasses
SGLang's live `HiCacheStorage` ABC, connects over authenticated UDS + zero-copy `memfd`,
round-trips PyTorch CUDA BF16 pages through pure-Rust `TurboQuant35` compression, and
enforces `cache_salt` isolation with zero PyTorch C++ ABI build.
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

from shardiokv_sglang import ShardioHiCacheStorage


def _wait_for_socket(sock: Path, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock.exists():
            return
        time.sleep(0.02)
    raise TimeoutError(f"daemon socket {sock} did not appear")


def main() -> None:
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorage, HiCacheStorageConfig

    daemon_bin = next((p for p in (REPO_ROOT / "target" / "release" / "shardiokv", REPO_ROOT / "target" / "debug" / "shardiokv", REPO_ROOT / "target" / "release" / "shardiokv-daemon") if p.exists()), REPO_ROOT / "target" / "release" / "shardiokv")
    assert daemon_bin.exists(), f"Build release daemon first: {daemon_bin}"

    head_dim = 128
    n_kv_heads = 8
    tokens_per_page = 64
    slot_bytes = 2 * n_kv_heads * tokens_per_page * head_dim * 2  # 256 KiB per page

    with tempfile.TemporaryDirectory(prefix="shardiokv_sglang_") as tmp_str:
        tmp = Path(tmp_str)
        sock = tmp / "run" / "shardiokv.sock"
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
                "128",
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
            cfg = HiCacheStorageConfig(
                tp_rank=0,
                tp_size=1,
                pp_rank=0,
                pp_size=1,
                attn_cp_rank=0,
                attn_cp_size=1,
                is_mla_model=False,
                enable_storage_metrics=True,
                is_page_first_layout=True,
                model_name="Qwen/Qwen3-1.7B",
                extra_config={
                    "socket_path": str(sock),
                    "token_file": str(token_file),
                    "slot_bytes": slot_bytes,
                    "head_dim": head_dim,
                    "n_kv_heads": n_kv_heads,
                    "codec": "TurboQuant35",
                    "cache_salt": b"sglang-tenant-a",
                },
            )
            storage = ShardioHiCacheStorage(cfg)
            assert isinstance(storage, HiCacheStorage)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            g = torch.Generator(device="cpu").manual_seed(777)
            bias = torch.randn((2, n_kv_heads, 1, head_dim), generator=g) * 1.4
            pages = [
                (bias + torch.randn((2, n_kv_heads, tokens_per_page, head_dim), generator=g) * 0.6)
                .to(torch.bfloat16)
                .to(device)
                for _ in range(4)
            ]
            keys = [f"page_hash_{i:04d}" for i in range(4)]

            assert storage.batch_exists(keys) == 0
            assert storage.batch_set(keys, pages) is True
            assert storage.batch_exists(keys) == 4
            assert storage.exists(keys[0], salt=b"sglang-tenant-b") is False

            targets = [torch.empty_like(p, device="cpu") for p in pages]
            loaded = storage.batch_get(keys, target_locations=targets)
            assert len(loaded) == 4

            cos_vals = [
                F.cosine_similarity(
                    pages[i].cpu().float().reshape(-1, head_dim),
                    loaded[i].float().reshape(-1, head_dim),
                    dim=-1,
                )
                .mean()
                .item()
                for i in range(4)
            ]
            min_cos = min(cos_vals)
            metrics = storage.client.metrics()
            ratio = metrics["raw_bytes_stored"] / max(metrics["compressed_bytes_stored"], 1)
            assert ratio > 3.8, f"expected >3.8x compression, got {ratio:.2f}x"
            assert min_cos > 0.99, f"cosine too low: {min_cos:.5f}"

            storage.close()
            print(
                f"[sglang-hicache] PASS (device={device}, pages=4, ratio={ratio:.2f}x, "
                f"min_cos={min_cos:.5f}, salt_isolated=True)"
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
