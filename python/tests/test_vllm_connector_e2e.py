#!/usr/bin/env python3
"""Live Python <-> Rust E2E test for `ShardioKVConnector` + `shardiokv-daemon`.

Spawns the real compiled Rust `shardiokv-daemon` binary over a private UDS + `memfd`
(`SCM_RIGHTS`) slab, sends real PyTorch BF16 tensors (GPU -> staging -> Rust daemon ->
staging -> GPU), and proves:
  1. Pure-Rust TurboQuant35 compression (>3.5x) and high cosine similarity (>0.985)
  2. Lossless bit-exact roundtrip for hybrid `RecurrentState` (GDN/SSM)
  3. Strict `cache_salt` tenant isolation
  4. Sleep/wake survival (`unregister_kv_caches` -> `register_kv_caches`)
  5. Synchronous `purge_salt` eviction
  6. `retention: zero` refusal at daemon launch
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

from shardiokv_vllm import ShardioKVConnector


def _wait_for_socket(sock: Path, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock.exists():
            return
        time.sleep(0.02)
    raise TimeoutError(f"daemon socket {sock} did not appear in {timeout_s}s")


def main() -> None:
    daemon_bin = next((p for p in (REPO_ROOT / "target" / "release" / "shardiokv", REPO_ROOT / "target" / "debug" / "shardiokv", REPO_ROOT / "target" / "debug" / "shardiokv-daemon") if p.exists()), REPO_ROOT / "target" / "debug" / "shardiokv")
    assert daemon_bin.exists(), f"Build daemon first: {daemon_bin}"

    head_dim = 128
    n_vecs_per_slot = 64
    slot_bytes = n_vecs_per_slot * head_dim * 2  # 16 KiB BF16 per slot

    with tempfile.TemporaryDirectory(prefix="shardiokv_e2e_") as tmp_str:
        tmp = Path(tmp_str)
        sock = tmp / "run" / "shardiokv.sock"
        l2_dir = tmp / "l2"
        token = secrets.token_hex(32)
        token_file = tmp / "launch.token"
        token_file.write_text(token)
        os.chmod(token_file, 0o600)

        # 1. Verify retention: zero refuses to start
        zero_proc = subprocess.run(
            [
                str(daemon_bin),
                "--socket",
                str(tmp / "zero" / "zero.sock"),
                "--token-file",
                str(token_file),
                "--retention",
                "zero",
            ],
            capture_output=True,
            text=True,
        )
        assert zero_proc.returncode != 0, "daemon must refuse --retention zero"
        assert "retention: zero" in zero_proc.stderr

        # 2. Launch real Rust shardiokv-daemon
        proc = subprocess.Popen(
            [
                str(daemon_bin),
                "--socket",
                str(sock),
                "--token-file",
                str(token_file),
                "--l1-mib",
                "16",
                "--per-salt-mib",
                "8",
                "--l2-dir",
                str(l2_dir),
                "--codec",
                "turboquant35",
                "--head-dim",
                str(head_dim),
                "--slot-bytes",
                str(slot_bytes),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_for_socket(sock)

            conn = ShardioKVConnector(
                socket_path=sock,
                launch_token_hex=token,
                model_id="Qwen/Qwen3-1.7B",
                n_layers=28,
                n_kv_heads=8,
                head_dim=head_dim,
                chunk_tokens=16,
                slot_bytes=slot_bytes,
                pool_slots=16,
                preferred_codec="TurboQuant35",
            )
            conn.register_kv_caches()

            # Create realistic QK-Norm-biased BF16 tensor on CUDA (if available) or CPU
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            g = torch.Generator(device="cpu").manual_seed(2026)
            bias = torch.randn((1, head_dim), generator=g) * 1.5
            kv_orig = (bias + torch.randn((n_vecs_per_slot, head_dim), generator=g) * 0.7).to(torch.bfloat16).to(device)
            raw_kv_bytes = kv_orig.cpu().view(torch.uint8).contiguous().numpy().tobytes()
            assert len(raw_kv_bytes) == slot_bytes

            # Synthetic hybrid GDN recurrent state (must round-trip bit-exact)
            gdn_orig = os.urandom(slot_bytes)

            prompt_tokens = list(range(100, 116))
            conn.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=raw_kv_bytes,
                token_ids=prompt_tokens,
                cache_salt=b"tenant-alpha",
                slot_id=0,
                channel="AttentionKv",
            )
            conn.save_kv_layer(
                layer_group_id=1,
                tensor_bytes=gdn_orig,
                token_ids=prompt_tokens,
                cache_salt=b"tenant-alpha",
                slot_id=1,
                channel="RecurrentState",
            )
            raw_b, comp_b = conn.wait_for_save()
            assert raw_b == slot_bytes * 2
            attn_comp_b = comp_b - slot_bytes  # GDN is verbatim slot_bytes
            attn_ratio = slot_bytes / attn_comp_b
            assert attn_ratio > 3.5, f"expected >3.5x compression, got {attn_ratio:.2f}x"

            # Verify strict salt isolation (vLLM V1 returns (matched_tokens, load_async=False))
            matched_a, async_a = conn.get_num_new_matched_tokens(prompt_tokens, 0, cache_salt=b"tenant-alpha")
            matched_b, async_b = conn.get_num_new_matched_tokens(prompt_tokens, 0, cache_salt=b"tenant-beta")
            assert (matched_a, async_a) == (16, False)
            assert (matched_b, async_b) == (0, False)

            # Simulate Keystone engine sleep (unregister memfd slab) -> wake (register fresh slab)
            conn.unregister_kv_caches()
            conn.register_kv_caches()

            conn.start_load_kv(
                request_id="req-post-wake",
                layer_group_id=0,
                token_ids=prompt_tokens,
                cache_salt=b"tenant-alpha",
                slot_id=4,
                channel="AttentionKv",
            )
            conn.start_load_kv(
                request_id="req-post-wake",
                layer_group_id=1,
                token_ids=prompt_tokens,
                cache_salt=b"tenant-alpha",
                slot_id=5,
                channel="RecurrentState",
            )
            rec_kv_bytes = conn.wait_for_layer_load("req-post-wake", 0, slot_id=4)
            rec_gdn_bytes = conn.wait_for_layer_load("req-post-wake", 1, slot_id=5)

            assert rec_gdn_bytes == gdn_orig, "GDN recurrent state must be bit-exact lossless"

            rec_kv = torch.frombuffer(bytearray(rec_kv_bytes), dtype=torch.bfloat16).reshape(
                n_vecs_per_slot, head_dim
            ).to(device)
            cos = F.cosine_similarity(kv_orig.float(), rec_kv.float(), dim=-1).mean().item()
            assert cos > 0.985, f"reconstructed KV cosine too low: {cos:.5f}"

            # Verify synchronous salt purge & metrics
            metrics = conn.client.metrics()
            assert metrics["lookup_hits"] == 2
            removed, freed = conn.client.purge_salt(b"tenant-alpha")
            assert removed == 2 and freed > 0
            matched_after, async_after = conn.get_num_new_matched_tokens(prompt_tokens, 0, cache_salt=b"tenant-alpha")
            assert (matched_after, async_after) == (0, False)

            conn.close()
            print(
                f"[e2e] PASS (device={device}, attn_ratio={attn_ratio:.2f}x, "
                f"kv_cos={cos:.5f}, gdn_bit_exact=True, sleep_wake=True, salt_isolated=True)"
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
