"""Unit + daemon-backed tests for native vLLM V1 `SHARDIO_SPARSE` attention backend."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

import pytest
import torch

from shardiokv_vllm.hisparse_adapter import ShardioSparseOffloadClient
from shardiokv_vllm.sparse_backend import (
    ShardioSparseAttentionImpl,
    ShardioSparseConfig,
    ShardioSparseMetadata,
    ShardioSparseRuntime,
    reset_global_runtime,
)


def _find_daemon_bin() -> Path:
    root = Path(__file__).resolve().parents[2]
    for profile in ("release", "debug"):
        for name in ("shardiokv", "shardiokv-daemon"):
            cand = root / "target" / profile / name
            if cand.is_file():
                return cand
    pytest.skip("shardiokv binary not built yet")


def _wait_socket(sock: Path, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock.exists():
            return
        time.sleep(0.05)
    raise TimeoutError(f"daemon socket did not appear: {sock}")


class _DummyLayer:
    def __init__(self, layer_name: str) -> None:
        self.layer_name = layer_name


def test_vllm_sparse_runtime_chunked_prefill_decode_and_slot_recycle():
    bin_path = _find_daemon_bin()
    with tempfile.TemporaryDirectory(prefix="skv_vllm_sp_") as td:
        tdir = Path(td)
        sock = tdir / "s.sock"
        tok_file = tdir / "launch.token"
        l2_dir = tdir / "l2"
        l2_dir.mkdir()
        tok = "a" * 64
        tok_file.write_text(tok + "\n", encoding="utf-8")

        proc = subprocess.Popen(
            [
                str(bin_path),
                "serve",
                "--socket",
                str(sock),
                "--token-file",
                str(tok_file),
                "--codec",
                "fp8",
                "--l1-mib",
                "64",
                "--l2-dir",
                str(l2_dir),
                "--head-dim",
                "64",
                "--n-kv-heads",
                "2",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_socket(sock)
            client = ShardioSparseOffloadClient(
                socket_path=sock,
                launch_token_hex=tok,
                model_id="unit-test-model",
                n_kv_heads=2,
                head_dim=64,
                tokens_per_block=16,
                max_staging_blocks=32,
                preferred_codec="Fp8E4m3",
            )
            cfg = ShardioSparseConfig(
                sink_tokens=32,
                recent_window=64,
                block_size=16,
                top_ub=4,
                top_mid=2,
                expand_lo=-1,
                expand_hi=2,
                max_cold_blocks=8,
                refresh_interval=4,
                stagger_async_prefetch=True,
            )
            rt = ShardioSparseRuntime(
                n_kv_heads=2,
                head_dim=64,
                num_layers=2,
                model_id="unit-test-model",
                config=cfg,
                sparse_client=client,
            )
            try:
                scale = 64.0**-0.5

                # 1. Dummy/profile run (slot_id=0) must NOT create a persistent session.
                q0 = torch.randn((16, 4, 64), dtype=torch.bfloat16)
                k0 = torch.randn((16, 2, 64), dtype=torch.bfloat16)
                v0 = torch.randn((16, 2, 64), dtype=torch.bfloat16)
                out0 = rt.forward_request(
                    slot_id=0, layer_idx=0, query=q0, key=k0, value=v0, seq_len=16, scale=scale
                )
                assert out0.shape == (16, 4, 64)
                assert torch.isfinite(out0).all()
                assert len(rt._sessions) == 0

                # 2. Chunked prefill (4 chunks x 64 tokens = 256 tokens) on slot 1 across 2 layers.
                for chunk_idx in range(4):
                    seq_len = (chunk_idx + 1) * 64
                    for layer_idx in range(2):
                        q = torch.randn((64, 4, 64), dtype=torch.bfloat16)
                        k = torch.randn((64, 2, 64), dtype=torch.bfloat16)
                        v = torch.randn((64, 2, 64), dtype=torch.bfloat16)
                        out = rt.forward_request(
                            slot_id=1,
                            layer_idx=layer_idx,
                            query=q,
                            key=k,
                            value=v,
                            seq_len=seq_len,
                            scale=scale,
                        )
                        assert out.shape == (64, 4, 64)
                        assert torch.isfinite(out).all()

                # Cold blocks must have been offloaded to packed .sseg files on L2 disk.
                sess1 = rt._sessions[1]
                assert sess1.cache._layer(0).evicted_tokens >= 128
                sseg_files_before = list(l2_dir.rglob("*.sseg"))
                assert len(sseg_files_before) == 2

                # 3. Live decode (12 tokens) with staggered async prefetch.
                for step in range(12):
                    seq_len = 256 + step + 1
                    for layer_idx in range(2):
                        q = torch.randn((1, 4, 64), dtype=torch.bfloat16)
                        k = torch.randn((1, 2, 64), dtype=torch.bfloat16)
                        v = torch.randn((1, 2, 64), dtype=torch.bfloat16)
                        out = rt.forward_request(
                            slot_id=1,
                            layer_idx=layer_idx,
                            query=q,
                            key=k,
                            value=v,
                            seq_len=seq_len,
                            scale=scale,
                        )
                        assert out.shape == (1, 4, 64)
                        assert torch.isfinite(out).all()

                assert sess1.cache.total_async_prefetches >= 1

                # 4. Slot recycling (past_len == 0 on layer 0 for slot 1) must purge old .sseg files.
                old_gen = sess1.generation
                q_new = torch.randn((32, 4, 64), dtype=torch.bfloat16)
                k_new = torch.randn((32, 2, 64), dtype=torch.bfloat16)
                v_new = torch.randn((32, 2, 64), dtype=torch.bfloat16)
                out_new = rt.forward_request(
                    slot_id=1,
                    layer_idx=0,
                    query=q_new,
                    key=k_new,
                    value=v_new,
                    seq_len=32,
                    scale=scale,
                )
                assert out_new.shape == (32, 4, 64)
                assert rt._sessions[1].generation == old_gen + 1
                assert list(l2_dir.rglob("*.sseg")) == []
            finally:
                rt.close()
        finally:
            proc.terminate()
            proc.wait(timeout=5)


def test_vllm_sparse_impl_batched_forward_and_profile_none():
    reset_global_runtime()
    impl = ShardioSparseAttentionImpl(
        num_heads=4,
        head_size=64,
        scale=64.0**-0.5,
        num_kv_heads=2,
    )
    layer = _DummyLayer("model.layers.0.self_attn.attn")
    q = torch.randn((5, 4, 64), dtype=torch.bfloat16)
    k = torch.randn((5, 2, 64), dtype=torch.bfloat16)
    v = torch.randn((5, 2, 64), dtype=torch.bfloat16)
    out = torch.ones_like(q)

    # None metadata -> memory profiling pass must zero-fill output.
    res = impl.forward(layer, q, k, v, torch.empty(0), None, output=out)
    assert torch.equal(res, torch.zeros_like(q))

    # Batched dummy slots (slot_id=0) with 2 requests (3 tokens + 2 tokens).
    meta = ShardioSparseMetadata(
        num_reqs=2,
        num_actual_tokens=5,
        max_query_len=3,
        max_seq_len=3,
        query_start_loc_cpu=[0, 3, 5],
        seq_lens_cpu=[3, 2],
        slot_ids_cpu=[0, 0],
    )
    out2 = torch.empty_like(q)
    res2 = impl.forward(layer, q, k, v, torch.empty(0), meta, output=out2)
    assert res2.shape == (5, 4, 64)
    assert torch.isfinite(res2).all()
    reset_global_runtime()


def test_sparse_async_prefetch_bank_isolation():
    """Launching >2 concurrent cross-layer prefetches + a sync append must never corrupt banks."""
    bin_path = _find_daemon_bin()
    with tempfile.TemporaryDirectory(prefix="skv_bank_iso_") as td:
        tdir = Path(td)
        sock = tdir / "s.sock"
        tok_file = tdir / "launch.token"
        l2_dir = tdir / "l2"
        l2_dir.mkdir()
        tok = "b" * 64
        tok_file.write_text(tok + "\n", encoding="utf-8")

        proc = subprocess.Popen(
            [
                str(bin_path),
                "serve",
                "--socket",
                str(sock),
                "--token-file",
                str(tok_file),
                "--codec",
                "passthrough",
                "--l1-mib",
                "64",
                "--l2-dir",
                str(l2_dir),
                "--head-dim",
                "64",
                "--n-kv-heads",
                "2",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_socket(sock)
            client = ShardioSparseOffloadClient(
                socket_path=sock,
                launch_token_hex=tok,
                model_id="bank-iso-model",
                n_kv_heads=2,
                head_dim=64,
                tokens_per_block=16,
                max_staging_blocks=8,
                num_prefetch_banks=4,
                preferred_codec="Passthrough",
            )
            try:
                # Populate 4 distinct layers with distinct constant values so any cross-layer
                # memfd bank overwrite is immediately detectable.
                for lid in range(4):
                    blk = torch.full((2, 2, 2, 16, 64), float(lid + 1), dtype=torch.bfloat16)
                    client.append_cold_blocks(
                        session_id="iso-sess",
                        layer_id=lid,
                        kv_blocks=blk,
                        base_token_offset=0,
                    )

                # Launch all 4 async prefetches concurrently (exhausting all 4 banks) AND run a
                # synchronous append on bank 0 while all 4 async prefetches are still in flight.
                q = torch.ones((2, 64), dtype=torch.float32)
                pids = [
                    client.start_prefetch(
                        session_id="iso-sess", layer_id=lid, query=q, max_blocks=2
                    )
                    for lid in range(4)
                ]
                assert not client.has_free_prefetch_bank()

                extra = torch.full((1, 2, 2, 16, 64), 99.0, dtype=torch.bfloat16)
                client.append_cold_blocks(
                    session_id="iso-sess", layer_id=9, kv_blocks=extra, base_token_offset=0
                )

                for lid, pid in enumerate(pids):
                    _, tensor = client.wait_prefetch_blocks(pid)
                    assert tensor.shape[0] == 2
                    assert torch.all(tensor == float(lid + 1)), f"bank corruption on layer {lid}"
                assert client.has_free_prefetch_bank()
            finally:
                client.close()
        finally:
            proc.terminate()
            proc.wait(timeout=5)


def test_vllm_sparse_hybrid_non_zero_first_layer_and_swa():
    """Verify hybrid models (e.g. GDN layers 0..2 + sparse layer 3) and interleaved SWA layers."""
    bin_path = _find_daemon_bin()
    with tempfile.TemporaryDirectory(prefix="skv_hyb_swa_") as td:
        tdir = Path(td)
        sock = tdir / "s.sock"
        tok_file = tdir / "launch.token"
        l2_dir = tdir / "l2"
        l2_dir.mkdir()
        tok = "c" * 64
        tok_file.write_text(tok + "\n", encoding="utf-8")

        proc = subprocess.Popen(
            [
                str(bin_path),
                "serve",
                "--socket",
                str(sock),
                "--token-file",
                str(tok_file),
                "--codec",
                "fp8",
                "--l1-mib",
                "64",
                "--l2-dir",
                str(l2_dir),
                "--head-dim",
                "64",
                "--n-kv-heads",
                "2",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_socket(sock)
            client = ShardioSparseOffloadClient(
                socket_path=sock,
                launch_token_hex=tok,
                model_id="hybrid-swa-model",
                n_kv_heads=2,
                head_dim=64,
                tokens_per_block=16,
                max_staging_blocks=32,
                preferred_codec="Fp8E4m3",
            )
            cfg = ShardioSparseConfig(
                sink_tokens=32,
                recent_window=64,
                block_size=16,
                top_ub=4,
                top_mid=2,
                max_cold_blocks=8,
                refresh_interval=4,
                stagger_async_prefetch=True,
            )
            rt = ShardioSparseRuntime(
                n_kv_heads=2,
                head_dim=64,
                num_layers=8,
                model_id="hybrid-swa-model",
                config=cfg,
                sparse_client=client,
            )
            try:
                scale = 64.0**-0.5
                # Layer 2 = SWA (sliding_window=64), Layer 3 = Full-Attn (first sparse layer, non-zero!)
                l_swa = rt.register_layer("model.layers.2.self_attn.attn", is_sliding=True)
                l_full = rt.register_layer("model.layers.3.self_attn.attn", is_sliding=False)
                assert l_swa == 2 and l_full == 3
                assert rt._first_layer_idx == 2
                assert rt._first_sparse_layer_idx == 3

                for chunk in range(4):
                    seq_len = (chunk + 1) * 64
                    q = torch.randn((64, 4, 64), dtype=torch.bfloat16)
                    k = torch.randn((64, 2, 64), dtype=torch.bfloat16)
                    v = torch.randn((64, 2, 64), dtype=torch.bfloat16)
                    o_swa = rt.forward_request(
                        slot_id=1, layer_idx=l_swa, query=q, key=k, value=v,
                        seq_len=seq_len, scale=scale, sliding_window=64,
                    )
                    o_full = rt.forward_request(
                        slot_id=1, layer_idx=l_full, query=q, key=k, value=v,
                        seq_len=seq_len, scale=scale, sliding_window=None,
                    )
                    assert o_swa.shape == (64, 4, 64) and torch.isfinite(o_swa).all()
                    assert o_full.shape == (64, 4, 64) and torch.isfinite(o_full).all()

                # SWA layer stays capped at sliding_window=64 with zero NVMe segments;
                # only the full-attention layer (layer 3) writes a .sseg segment.
                assert rt._sessions[1].swa_layers[l_swa].k.shape[2] == 64
                assert len(list(l2_dir.rglob("*.sseg"))) == 1

                # Decode 8 steps: decode_step must increment on non-zero first_sparse_layer_idx=3!
                for step in range(8):
                    q = torch.randn((1, 4, 64), dtype=torch.bfloat16)
                    k = torch.randn((1, 2, 64), dtype=torch.bfloat16)
                    v = torch.randn((1, 2, 64), dtype=torch.bfloat16)
                    rt.forward_request(
                        slot_id=1, layer_idx=l_swa, query=q, key=k, value=v,
                        seq_len=256 + step + 1, scale=scale, sliding_window=64,
                    )
                    rt.forward_request(
                        slot_id=1, layer_idx=l_full, query=q, key=k, value=v,
                        seq_len=256 + step + 1, scale=scale, sliding_window=None,
                    )
                assert rt._sessions[1].cache._decode_step == 8
                assert rt._sessions[1].cache.total_async_prefetches >= 1

                # Slot recycle on first_layer_idx=2 (SWA) with past_len=0 must purge layer 3's .sseg!
                q_new = torch.randn((16, 4, 64), dtype=torch.bfloat16)
                k_new = torch.randn((16, 2, 64), dtype=torch.bfloat16)
                v_new = torch.randn((16, 2, 64), dtype=torch.bfloat16)
                rt.forward_request(
                    slot_id=1, layer_idx=l_swa, query=q_new, key=k_new, value=v_new,
                    seq_len=16, scale=scale, sliding_window=64,
                )
                assert list(l2_dir.rglob("*.sseg")) == []
            finally:
                rt.close()
        finally:
            proc.terminate()
            proc.wait(timeout=5)


