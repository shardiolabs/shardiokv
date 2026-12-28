"""Live RTX 4090 GPU E2E test for v0.2.0:
  1. Zero-memfd cross-process `PoolKind::CudaIpc` (`cudaIpcOpenMemHandle` inside `shardiokv-daemon`)
  2. All 4 zero-calib Rust codecs (`Passthrough`, `Fp8E4m3`, `TurboQuant35`, `TurboQuant25`)
  3. Clean `UnregisterPool` (`cudaIpcCloseMemHandle`) + `SIGTERM` daemon shutdown.
"""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from shardiokv_vllm.client import ShardioKvClient, derive_chunk_key  # noqa: E402

DAEMON_BIN = next((p for p in (ROOT / "target" / "release" / "shardiokv", ROOT / "target" / "debug" / "shardiokv", ROOT / "target" / "release" / "shardiokv-daemon") if p.exists()), ROOT / "target" / "release" / "shardiokv")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    assert DAEMON_BIN.exists(), f"Missing {DAEMON_BIN}"

    tmp = Path(tempfile.mkdtemp(prefix="shardiokv_cuda_ipc_"))
    sock = tmp / "shardiokv.sock"
    tok_hex = secrets.token_hex(32)
    tok_file = tmp / "launch.token"
    tok_file.write_text(tok_hex)
    os.chmod(tok_file, 0o600)

    n_kv_heads = 8
    head_dim = 128
    tokens_per_slot = 64
    slot_elems = 2 * n_kv_heads * tokens_per_slot * head_dim  # [2, H, T, D]
    slot_bytes = slot_elems * 2  # BF16 = 256 KiB per slot

    proc = subprocess.Popen(
        [
            str(DAEMON_BIN),
            "--socket",
            str(sock),
            "--token-file",
            str(tok_file),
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
        ]
    )

    try:
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.05)
        assert sock.exists(), "shardiokv-daemon did not start"

        torch.manual_seed(77)
        # Allocate 8 slots directly in GPU VRAM (zero memfd / zero host staging!)
        gpu_pool = torch.zeros((8, 2, n_kv_heads, tokens_per_slot, head_dim), dtype=torch.bfloat16, device="cuda")
        # Populate slot 0 with realistic QK-Norm-like BF16 KV tensors
        bias = torch.linspace(-1.5, 1.5, head_dim, device="cuda").view(1, 1, 1, head_dim)
        src_kv = (bias + torch.randn((2, n_kv_heads, tokens_per_slot, head_dim), device="cuda") * 0.7).to(torch.bfloat16)
        gpu_pool[0].copy_(src_kv)
        torch.cuda.synchronize()

        for codec, min_ratio, min_cos in [
            ("Passthrough", 0.99, 0.99999),
            ("Fp8E4m3", 1.90, 0.999),
            ("TurboQuant35", 3.50, 0.985),
            ("TurboQuant25", 4.80, 0.92),
        ]:
            cli = ShardioKvClient(sock, tok_hex)
            ack = cli.hello(
                engine_id=f"cuda-ipc-test-{codec}",
                layout={
                    "engine_kind": "vllm",
                    "dtype": "bf16",
                    "layout_tag": "K_THEN_V_NHD",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": head_dim,
                    "n_kv_heads": n_kv_heads,
                },
                preferred_codec=codec,
            )
            assert ack["active_codec"] == codec, f"negotiated {ack['active_codec']} != {codec}"

            # Register the live CUDA tensor directly via CUDA IPC!
            cli.register_cuda_ipc_pool(1, gpu_pool, slot_bytes=slot_bytes)

            key = derive_chunk_key(
                model_digest=b"\x11" * 32,
                layout_digest=b"\x22" * 32,
                channel_kind="AttentionKv",
                codec_id=codec,
                layer_group_id=0,
                token_ids=[1, 2, 3, 4],
                cache_salt=f"ipc-{codec}".encode(),
            )
            op = cli.start_save(
                [
                    {
                        "key": key,
                        "channel": "AttentionKv",
                        "pool_id": 1,
                        "slot_ids": [0],
                        "layer_group_id": 0,
                        "rope_offset": 0,
                        "cache_salt": list(f"ipc-{codec}".encode()),
                        "model_digest": [0x11] * 32,
                    }
                ]
            )
            raw_b, comp_b = cli.wait_save(op, timeout_ms=10000)
            ratio = raw_b / max(1, comp_b)
            assert ratio >= min_ratio, f"{codec}: ratio {ratio:.2f} < {min_ratio}"

            # Zero out destination GPU slot 1, then load directly into GPU VRAM via CUDA IPC!
            gpu_pool[1].zero_()
            torch.cuda.synchronize()
            op_l = cli.start_load(
                request_id=f"ipc-load-{codec}",
                transfers=[
                    {
                        "key": key,
                        "channel": "AttentionKv",
                        "pool_id": 1,
                        "slot_ids": [1],
                        "layer_group_id": 0,
                        "rope_offset": 0,
                        "cache_salt": list(f"ipc-{codec}".encode()),
                        "model_digest": [0x11] * 32,
                    }
                ],
            )
            cli.wait_layer(op_l, 0)
            torch.cuda.synchronize()

            cos = float(F.cosine_similarity(gpu_pool[0].float().flatten(), gpu_pool[1].float().flatten(), dim=0))
            if codec == "Passthrough":
                assert torch.equal(gpu_pool[0], gpu_pool[1]), "Passthrough must be bit-exact over CUDA IPC!"
            assert cos >= min_cos, f"{codec}: cos {cos:.5f} < {min_cos}"
            print(f"[cuda-ipc] {codec:<13} PASS | ratio={ratio:.2f}x | cos={cos:.5f} | {raw_b}B -> {comp_b}B")

            cli.unregister_pool(1)
            cli.close()

        print("=== ALL CUDA IPC + NATIVE RUST CODEC E2E CHECKS PASSED ===")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
