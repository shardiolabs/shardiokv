#!/usr/bin/env python3
"""Regression tests for warm-hit TTFT optimizations in `shardiokv_vllm` + `shardiokv-daemon`.

Verifies:
1. Hex wire keys in `_batch_exists_layers_all_ranks()` / `locate_prefix()` and single-RPC
   combined hybrid probing (SWA + Mamba/GDN + Indexer).
2. Batched Mamba/GDN recurrent saves & loads (1 RPC per pool capacity batch, zero-copy
   pinned `memfd` DMA) + zero-copy Indexer loads.
3. Compact `raw_fp8_dst_offset` load + pure-PyTorch `_dequant_fp8m_gpu` bit-exact parity
   with Rust CPU `Fp8E4m3RustCodec::decode_slice_into` across all 256 FP8 byte codes and
   multi-layer bank batching.
4. Layer-wise `_copy_stream` overlap with `wait_for_layer_load()` and non-deadlocking
   error reporting via `get_block_ids_with_load_errors()`.
5. ZDR (`--retention memory-only`) compatibility with compact FP8 loads and batched Mamba.
"""

from __future__ import annotations

import os
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from shardiokv_vllm.client import MemfdPool
from shardiokv_vllm.connector import (
    AttnGroupSpec,
    ShardioKVConnector,
    ShardioKVConnectorMetadata,
    VllmReqTransfer,
    _DmaFenceUnrecoverable,
    _PoisonedDmaFence,
)

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def _find_daemon_bin() -> Path:
    env = os.environ.get("SHARDIOKV_DAEMON_BIN")
    if env and Path(env).exists():
        return Path(env)
    for cand in (
        REPO_ROOT / "target" / "release" / "shardiokv",
        REPO_ROOT / "target" / "debug" / "shardiokv",
        REPO_ROOT / "target" / "debug" / "shardiokv-daemon",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError("shardiokv binary not built; run `cargo build --bin shardiokv`")


def _wait_for_socket(sock: Path, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock.exists():
            return
        time.sleep(0.02)
    raise TimeoutError(f"daemon socket {sock} did not appear within {timeout_s}s")


class WarmHitTtftOptimizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shardiokv-warm-ttft-"))
        self._procs: List[subprocess.Popen[Any]] = []
        self.daemon_bin = _find_daemon_bin()

    def tearDown(self) -> None:
        for p in self._procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
            if p.stderr is not None:
                p.stderr.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _spawn_daemon(
        self,
        name: str,
        *,
        token_hex: str,
        codec: str = "fp8",
        head_dim: int = 128,
        n_kv_heads: int = 4,
        slot_bytes: int = 8192,
        extra_args: List[str] | None = None,
    ) -> tuple[Path, Path]:
        sock = self.tmp / f"{name}.sock"
        tok_file = self.tmp / f"{name}.token"
        tok_file.write_text(token_hex + "\n", encoding="utf-8")
        os.chmod(tok_file, 0o600)
        cmd = [
            str(self.daemon_bin),
            "serve",
            "--socket",
            str(sock),
            "--token-file",
            str(tok_file),
            "--l1-mib",
            "64",
            "--codec",
            codec,
            "--head-dim",
            str(head_dim),
            "--n-kv-heads",
            str(n_kv_heads),
            "--slot-bytes",
            str(slot_bytes),
        ]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self._procs.append(proc)
        _wait_for_socket(sock)
        return sock, tok_file

    def test_hex_probe_and_combined_hybrid_batch_exists(self) -> None:
        """Scheduler probes use 64-char hex keys and collapse SWA+Mamba+Indexer into 1 RPC."""
        token = secrets.token_hex(32)
        sock, _ = self._spawn_daemon("hex-probe", token_hex=token, codec="fp8")

        conn = ShardioKVConnector(
            socket_path=sock,
            launch_token_hex=token,
            model_id="test/hybrid-hex-probe",
            n_layers=6,
            n_kv_heads=4,
            head_dim=128,
            chunk_tokens=16,
            slot_bytes=8192,
            preferred_codec="Fp8E4m3",
        )
        try:
            self.assertTrue(conn.client.supports_hex_keys)
            self.assertTrue(conn.client.supports_raw_fp8_load)

            # Configure 1 full-attn group + 1 SWA group + 2 Mamba groups (6 layers) + 2 Indexer layers.
            full_grp = AttnGroupSpec(
                group_id=0,
                block_size=16,
                layer_names=["model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"],
                kv_dtype="bf16",
                n_kv_heads=4,
                head_dim=128,
                slot_bytes=8192,
                pool_id=1,
                chunk_blocks=1,
                use_compressed=True,
            )
            swa_grp = AttnGroupSpec(
                group_id=1,
                block_size=16,
                layer_names=["model.layers.2.self_attn.attn"],
                kv_dtype="bf16",
                n_kv_heads=4,
                head_dim=128,
                slot_bytes=8192,
                pool_id=2,
                chunk_blocks=1,
                sliding_window=32,
                use_compressed=True,
            )
            conn._attn_groups = [full_grp, swa_grp]
            conn._primary_attn_group = full_grp
            conn._probe_group = full_grp
            conn._mamba_groups = [
                (2, 16, [f"model.layers.{i}.linear_attn" for i in range(4)]),
                (3, 16, ["model.layers.0.ple.short_conv", "model.layers.1.ple.short_conv"]),
            ]
            conn._indexer_group_id = 4
            conn._indexer_layer_names = ["model.layers.0.indexer", "model.layers.1.indexer"]
            conn._is_multi_group = True

            tokens = list(range(100, 164))  # 4 chunks of 16 tokens
            salt = b"tenant-probe"

            # Intercept batch_exists & locate to inspect wire key format and RPC count.
            calls: List[List[Any]] = []
            orig_batch_exists = conn.client.batch_exists

            def _spy_batch_exists(keys: Any) -> List[bool]:
                key_list = list(keys)
                calls.append(key_list)
                # Every key sent must be a 64-char hex string when daemon supports hex_keys!
                self.assertTrue(all(isinstance(k, str) and len(k) == 64 for k in key_list))
                # Pretend chunks 0..3 present for full-attn, and chunks 0..2 present for hybrid.
                return [True] * len(key_list)

            conn.client.batch_exists = _spy_batch_exists  # type: ignore[method-assign]
            req = SimpleNamespace(
                request_id="req-hybrid-probe",
                prompt_token_ids=tokens,
                cache_salt=salt,
            )
            matched, is_async = conn.get_num_new_matched_tokens(req, 0)
            self.assertTrue(is_async)
            self.assertEqual(matched, 48)  # max_usable_tokens = 63 -> 3 full chunks = 48
            # Exactly 2 RPCs total: 1 for full-attn groups + 1 combined RPC for SWA + 2 Mamba + Indexer!
            self.assertEqual(len(calls), 2)

            locate_keys_seen: List[Any] = []
            orig_locate = conn.client.locate

            def _spy_locate(keys: Any) -> List[Any]:
                locate_keys_seen.extend(keys)
                return orig_locate(keys)

            conn.client.locate = _spy_locate  # type: ignore[method-assign]
            conn.locate_prefix(tokens, cache_salt=salt)
            self.assertTrue(locate_keys_seen)
            self.assertTrue(all(isinstance(k, str) and len(k) == 64 for k in locate_keys_seen))
        finally:
            conn.client.batch_exists = orig_batch_exists  # type: ignore[method-assign]
            conn.close()

    @unittest.skipIf(torch is None, "torch not installed")
    def test_batched_mamba_and_indexer_load_and_save_single_rpc(self) -> None:
        """All 20 Mamba/GDN tuple layers save & load in 1 single batched RPC via pinned memfd."""
        token = secrets.token_hex(32)
        slot_bytes = 2048
        sock, _ = self._spawn_daemon("mamba-batch", token_hex=token, codec="fp8", slot_bytes=slot_bytes)

        conn = ShardioKVConnector(
            socket_path=sock,
            launch_token_hex=token,
            model_id="test/mamba-20-layers",
            n_layers=20,
            n_kv_heads=4,
            head_dim=64,
            chunk_tokens=16,
            slot_bytes=slot_bytes,
            preferred_codec="Fp8E4m3",
        )
        try:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            n_mamba = 20
            m_lnames = [f"model.layers.{i}.linear_attn" for i in range(n_mamba)]
            idx_lnames = ["model.layers.0.indexer", "model.layers.1.indexer"]

            # Realistic tuple (conv_state, ssm_state) for each GDN layer + 1 indexer tensor per layer.
            mamba_caches = {}
            expected_mamba = {}
            g = torch.Generator(device="cpu").manual_seed(42)
            for i, ln in enumerate(m_lnames):
                conv = torch.randn((4, 8, 16), generator=g, dtype=torch.bfloat16).to(dev)
                ssm = torch.randn((4, 16, 16), generator=g, dtype=torch.bfloat16).to(dev)
                mamba_caches[ln] = (conv, ssm)
                expected_mamba[ln] = (conv[2].clone(), ssm[2].clone())

            idx_caches = {}
            expected_idx = {}
            for ln in idx_lnames:
                t = torch.randint(0, 255, (6, 32, 16), generator=g, dtype=torch.uint8).to(dev)
                idx_caches[ln] = t
                expected_idx[ln] = (t[1].clone(), t[3].clone())

            conn._standalone = False
            conn._attn_groups = []
            conn._mamba_groups = [(0, 16, m_lnames)]
            conn._indexer_group_id = 1
            conn._indexer_layer_names = idx_lnames
            conn._is_multi_group = True
            conn.register_kv_caches({**mamba_caches, **idx_caches})
            # Pool MUST have grown to hold all 20 Mamba layers in 1 batch!
            assert conn._mamba_pool is not None
            self.assertGreaterEqual(conn._mamba_pool.num_slots, n_mamba)

            tokens = list(range(1000, 1032))  # 2 chunks of 16 tokens
            salt = b"tenant-mamba"
            meta_save = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-m-save",
                        token_ids=tokens,
                        group_block_ids=[[1, 2], [1, 3]],
                        cache_salt=salt,
                        load_start_chunk=0,
                        load_chunks=0,
                        store_start_chunk=0,
                        total_chunks=2,
                        is_async_load=False,
                    )
                ]
            )
            save_calls: List[int] = []
            orig_save = conn.client.start_save

            def _spy_save(transfers: List[dict[str, Any]]) -> int:
                save_calls.append(len(transfers))
                return orig_save(transfers)

            conn.client.start_save = _spy_save  # type: ignore[method-assign]
            conn._connector_metadata = meta_save
            conn._save_recurrent_layers_if_needed()
            for op_id in list(conn._active_save_ops):
                conn.client.wait_save(op_id)
            conn._active_save_ops.clear()
            # First call MUST be 1 batched RPC with all 20 Mamba layers (+ 2 indexer calls).
            self.assertEqual(save_calls[0], n_mamba)

            # Wipe all destination blocks, then load back and verify 1 RPC + bit-exact restoration.
            for ln in m_lnames:
                mamba_caches[ln][0].zero_()
                mamba_caches[ln][1].zero_()
            for ln in idx_lnames:
                idx_caches[ln].zero_()

            load_calls: List[int] = []
            orig_load = conn.client.start_load

            def _spy_load(request_id: str, transfers: List[dict[str, Any]]) -> int:
                load_calls.append(len(transfers))
                return orig_load(request_id, transfers)

            conn.client.start_load = _spy_load  # type: ignore[method-assign]
            meta_load = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-m-load",
                        token_ids=tokens,
                        group_block_ids=[[1, 2], [1, 3]],
                        cache_salt=salt,
                        load_start_chunk=0,
                        load_chunks=2,
                        store_start_chunk=2,
                        total_chunks=2,
                        is_async_load=True,
                    )
                ]
            )
            conn.bind_connector_metadata(meta_load)
            conn.start_load_kv(forward_context=None)
            if dev.type == "cuda":
                self.assertIsNotNone(conn._mamba_load_event)
                self.assertIsNotNone(conn._aux_load_event)
                torch.cuda.synchronize(dev)

            # First load call MUST be 1 single batched RPC for all 20 Mamba layers!
            self.assertEqual(load_calls[0], n_mamba)
            for ln in m_lnames:
                self.assertTrue(torch.equal(mamba_caches[ln][0][2], expected_mamba[ln][0]))
                self.assertTrue(torch.equal(mamba_caches[ln][1][2], expected_mamba[ln][1]))
            for ln in idx_lnames:
                self.assertTrue(torch.equal(idx_caches[ln][1], expected_idx[ln][0]))
                self.assertTrue(torch.equal(idx_caches[ln][3], expected_idx[ln][1]))
            if dev.type == "cuda":
                conn.unregister_kv_caches()
                self.assertIsNone(conn._mamba_load_event)
                self.assertIsNone(conn._aux_load_event)
        finally:
            conn.close()

    @unittest.skipIf(torch is None, "torch not installed")
    def test_gpu_fp8_dequant_bit_exact_all_256_codes(self) -> None:
        """Pure-PyTorch `_dequant_fp8m_gpu` matches Rust `FP8_E4M3_LUT` bit-for-bit across all 256 byte codes."""
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn unavailable")
        d = 128
        n_vecs = 2  # 256 codes total
        fp8m_bytes = 10 + n_vecs * (2 + d)
        buf = bytearray(fp8m_bytes)
        buf[0:4] = b"FP8M"
        struct.pack_into("<IH", buf, 4, n_vecs, d)

        # Build Rust-equivalent LUT reference in Python.
        lut = []
        for b in range(256):
            sign = -1.0 if (b & 0x80) else 1.0
            exp = (b >> 3) & 0x0F
            mant = float(b & 0x07)
            if exp == 0:
                lut.append(sign * (mant / 512.0))
            elif exp == 15 and mant >= 7.0:
                lut.append(0.0)
            else:
                lut.append(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))

        scales_f32 = [0.5, 1.75]
        expected_vals = []
        pos = 10
        for v in range(n_vecs):
            s_t = torch.tensor([scales_f32[v]], dtype=torch.bfloat16)
            buf[pos : pos + 2] = s_t.view(torch.uint8).numpy().tobytes()
            s_eff = float(s_t.to(torch.float32).item())
            pos += 2
            for j in range(d):
                code = (v * d + j) & 0xFF
                buf[pos] = code
                pos += 1
                expected_vals.append(lut[code] * s_eff)

        expected_u8 = torch.tensor(expected_vals, dtype=torch.float32).to(torch.bfloat16).view(torch.uint8)
        devs = [torch.device("cpu")]
        if torch.cuda.is_available():
            devs.append(torch.device("cuda"))
        for dev in devs:
            raw_t = torch.frombuffer(bytearray(buf), dtype=torch.uint8).to(dev)
            got_u8 = ShardioKVConnector._dequant_fp8m_gpu(raw_t, 1, n_vecs, d).cpu()
            self.assertTrue(
                torch.equal(got_u8, expected_u8),
                f"FP8M GPU dequant bit mismatch on {dev}",
            )

    @unittest.skipIf(torch is None or not torch.cuda.is_available(), "CUDA unavailable")
    def test_gpu_fp8_multilayer_batching_layer_overlap_and_zdr(self) -> None:
        """End-to-end CUDA test: compact FP8 GPU dequant, multi-layer batching, 3-way
        `_copy_stream` overlap (`wait_for_layer_load`), non-deadlocking error path, and ZDR."""
        token = secrets.token_hex(32)
        n_layers = 6
        block_size = 16
        n_kv_heads = 4
        head_dim = 64
        # 5D vLLM layout: [2, num_blocks, block_size, n_kv_heads, head_dim] BF16
        slot_bytes = 2 * block_size * n_kv_heads * head_dim * 2
        sock, _ = self._spawn_daemon(
            "cuda-overlap-zdr",
            token_hex=token,
            codec="fp8",
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            slot_bytes=slot_bytes,
            extra_args=["--retention", "memory-only", "--allow-swap", "--max-ttl-secs", "60"],
        )

        conn = ShardioKVConnector(
            socket_path=sock,
            launch_token_hex=token,
            model_id="test/cuda-overlap",
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            chunk_tokens=block_size,
            slot_bytes=slot_bytes,
            preferred_codec="Fp8E4m3",
        )
        try:
            dev = torch.device("cuda")
            lnames = [f"model.layers.{i}.self_attn.attn" for i in range(n_layers)]
            kv_caches = {}
            g = torch.Generator(device="cpu").manual_seed(2026)
            for ln in lnames:
                kv_caches[ln] = torch.randn(
                    (2, 10, block_size, n_kv_heads, head_dim),
                    generator=g,
                    dtype=torch.bfloat16,
                ).to(dev)

            grp = AttnGroupSpec(
                group_id=0,
                block_size=block_size,
                layer_names=lnames,
                kv_dtype="bf16",
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                slot_bytes=slot_bytes,
                pool_id=1,
                chunk_blocks=1,
                use_compressed=True,
            )
            conn._standalone = False
            conn._attn_groups = [grp]
            conn._layer_to_group = {ln: grp for ln in lnames}
            conn._primary_attn_group = grp
            conn._probe_group = grp
            conn._attn_layer_names = list(lnames)
            conn._is_multi_group = False
            conn.register_kv_caches(kv_caches)

            tokens = list(range(500, 564))  # 4 chunks of 16 tokens (chunk 0 verbatim, chunks 1..3 FP8)
            salt = b"tenant-zdr-cuda"
            blocks = [1, 2, 3, 4]

            # 1. Save all 6 layers.
            meta_save = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-save",
                        token_ids=tokens,
                        group_block_ids=[blocks],
                        cache_salt=salt,
                        load_start_chunk=0,
                        load_chunks=0,
                        store_start_chunk=0,
                        total_chunks=4,
                        is_async_load=False,
                    )
                ]
            )
            conn.bind_connector_metadata(meta_save)
            for ln in lnames:
                conn.save_kv_layer(ln, kv_caches[ln], None)
            conn.wait_for_save()

            # 2. Baseline load: CPU FP8 decode + no layer overlap -> capture exact reference tensors.
            for ln in lnames:
                kv_caches[ln].zero_()
            conn._use_gpu_fp8_dequant = False
            conn._layer_overlap_enabled = False
            meta_load = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-load-cpu",
                        token_ids=tokens,
                        group_block_ids=[blocks],
                        cache_salt=salt,
                        load_start_chunk=0,
                        load_chunks=4,
                        store_start_chunk=4,
                        total_chunks=4,
                        is_async_load=False,
                    )
                ]
            )
            conn.bind_connector_metadata(meta_load)
            conn.start_load_kv(forward_context=SimpleNamespace())
            torch.cuda.synchronize(dev)
            ref_layers = {ln: kv_caches[ln][:, blocks].clone() for ln in lnames}

            # 3. Optimized load: GPU FP8 dequant + multi-layer batching + 3-way `_copy_stream` overlap!
            for ln in lnames:
                kv_caches[ln].zero_()
            conn._use_gpu_fp8_dequant = True
            conn._layer_overlap_enabled = True

            rpc_records: List[List[dict[str, Any]]] = []
            assert conn._io_client is not None
            orig_io_load = conn._io_client.start_load

            def _spy_io_load(request_id: str, transfers: List[dict[str, Any]]) -> int:
                rpc_records.append(list(transfers))
                return orig_io_load(request_id, transfers)

            conn._io_client.start_load = _spy_io_load  # type: ignore[method-assign]
            try:
                conn.bind_connector_metadata(meta_load)
                conn.start_load_kv(forward_context=SimpleNamespace())
                # Simulate vLLM executing layers 0..5 with per-layer `wait_for_layer_load`.
                for ln in lnames:
                    conn.wait_for_layer_load(ln)
                    # On `current_stream`, layer tensor MUST be bit-identical to CPU decode!
                    self.assertTrue(
                        torch.equal(kv_caches[ln][:, blocks], ref_layers[ln]),
                        f"GPU FP8 + layer overlap mismatch on {ln}",
                    )
                self.assertEqual(conn.get_block_ids_with_load_errors(), set())
            finally:
                conn._io_client.start_load = orig_io_load  # type: ignore[method-assign]

            # Verify multi-layer batching: 6 layers MUST take strictly fewer than 6 RPCs
            # (batch 0 = 1 layer for instant layer-0 start, batch 1 = 4 layers, batch 2 = 1 layer -> 3 RPCs).
            self.assertEqual(len(rpc_records), 3)
            # Verify chunk 0 had NO raw_fp8_dst_offset and chunks 1..3 HAD raw_fp8_dst_offset.
            all_trs = [tr for batch in rpc_records for tr in batch]
            c0_trs = [tr for tr in all_trs if tr["rope_offset"] == 0]
            fp8_trs = [tr for tr in all_trs if tr["rope_offset"] > 0]
            self.assertEqual(len(c0_trs), n_layers)
            self.assertEqual(len(fp8_trs), n_layers * 3)
            self.assertTrue(all("raw_fp8_dst_offset" not in tr for tr in c0_trs))
            self.assertTrue(all("raw_fp8_dst_offset" in tr for tr in fp8_trs))

            # 4. Error-path test under background layer overlap: MUST NOT deadlock and MUST report blocks.
            call_n = 0

            def _boom_on_second(request_id: str, transfers: List[dict[str, Any]]) -> int:
                nonlocal call_n
                call_n += 1
                if call_n == 2:
                    raise RuntimeError("injected background layer failure")
                return orig_io_load(request_id, transfers)

            conn._io_client.start_load = _boom_on_second  # type: ignore[method-assign]
            try:
                conn.bind_connector_metadata(meta_load)
                conn.start_load_kv(forward_context=SimpleNamespace())
                for ln in lnames:
                    conn.wait_for_layer_load(ln)
                self.assertEqual(conn.get_block_ids_with_load_errors(), set(blocks))
            finally:
                conn._io_client.start_load = orig_io_load  # type: ignore[method-assign]

            # 5. Staging tensors allocated under `torch.inference_mode()` on main thread MUST be
            #    reusable by `_bg_load_layers` without triggering inference-tensor in-place errors.
            conn._gpu_load_staging_banks.clear()
            with torch.inference_mode():
                # Pre-allocate inference-mode staging buffer via sync path, then reuse in overlap worker.
                conn._layer_overlap_enabled = False
                conn.bind_connector_metadata(meta_load)
                conn.start_load_kv(forward_context=SimpleNamespace())
                torch.cuda.synchronize(dev)

            for ln in lnames:
                kv_caches[ln].zero_()
            conn._layer_overlap_enabled = True
            with torch.inference_mode():
                conn.bind_connector_metadata(meta_load)
                conn.start_load_kv(forward_context=SimpleNamespace())
                for ln in lnames:
                    conn.wait_for_layer_load(ln)
                    self.assertTrue(torch.equal(kv_caches[ln][:, blocks], ref_layers[ln]))
                self.assertEqual(conn.get_block_ids_with_load_errors(), set())

            # 6. Executor submit failure MUST NOT leave unsignaled `_layer_ready_events` that deadlock.
            assert conn._io_executor is not None
            orig_submit = conn._io_executor.submit

            def _boom_submit(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("injected submit failure")

            conn._io_executor.submit = _boom_submit  # type: ignore[method-assign]
            try:
                conn.bind_connector_metadata(meta_load)
                conn.start_load_kv(forward_context=SimpleNamespace())
                for ln in lnames:
                    conn.wait_for_layer_load(ln)
                self.assertEqual(conn.get_block_ids_with_load_errors(), set(blocks))
            finally:
                conn._io_executor.submit = orig_submit  # type: ignore[method-assign]
        finally:
            conn.close()

    def test_requires_piecewise_for_cudagraph_tracks_layer_overlap(self) -> None:
        """`requires_piecewise_for_cudagraph()` defaults to False (preserving FULL_AND_PIECEWISE
        decode CUDA graphs) and returns True only when opt-in layer_overlap is enabled."""
        old_env = os.environ.get("SHARDIOKV_LAYER_OVERLAP")
        try:
            os.environ.pop("SHARDIOKV_LAYER_OVERLAP", None)
            self.assertFalse(ShardioKVConnector.requires_piecewise_for_cudagraph({}))
            self.assertTrue(ShardioKVConnector.requires_piecewise_for_cudagraph({"layer_overlap": True}))
            self.assertTrue(ShardioKVConnector.requires_piecewise_for_cudagraph({"layer_overlap": "true"}))
            self.assertFalse(ShardioKVConnector.requires_piecewise_for_cudagraph({"layer_overlap": False}))
            self.assertFalse(ShardioKVConnector.requires_piecewise_for_cudagraph({"layer_overlap": "false"}))

            os.environ["SHARDIOKV_LAYER_OVERLAP"] = "1"
            self.assertTrue(ShardioKVConnector.requires_piecewise_for_cudagraph({}))
            self.assertFalse(
                ShardioKVConnector.requires_piecewise_for_cudagraph({"layer_overlap": False})
            )

            os.environ["SHARDIOKV_LAYER_OVERLAP"] = "0"
            self.assertFalse(ShardioKVConnector.requires_piecewise_for_cudagraph({}))
            self.assertTrue(
                ShardioKVConnector.requires_piecewise_for_cudagraph({"layer_overlap": True})
            )
        finally:
            if old_env is None:
                os.environ.pop("SHARDIOKV_LAYER_OVERLAP", None)
            else:
                os.environ["SHARDIOKV_LAYER_OVERLAP"] = old_env

    @unittest.skipIf(torch is None or not torch.cuda.is_available(), "CUDA unavailable")
    def test_dma_fence_fallback_stream_sync_and_poisoned_fence_blocks_reuse(self) -> None:
        """Fault-injection test: failed Event.record falls back to stream.synchronize(); if both
        fail, `_PoisonedDmaFence` prevents unsafe pool/bank reuse and fails closed on layer wait."""
        token = secrets.token_hex(32)
        sock, _ = self._spawn_daemon("dma-fence-fault", token_hex=token, codec="fp8")
        conn = ShardioKVConnector(
            socket_path=sock,
            launch_token_hex=token,
            model_id="test/dma-fence-fault",
            n_layers=2,
            n_kv_heads=4,
            head_dim=128,
            chunk_tokens=16,
            slot_bytes=8192,
            preferred_codec="Fp8E4m3",
        )
        try:
            dev = torch.device("cuda")
            orig_event_cls = torch.cuda.Event

            class _BrokenEvent:
                def record(self, _stream: Any = None) -> None:
                    raise RuntimeError("injected cudaEventRecord failure")

            # Tier 1: Event.record fails -> fallback stream.synchronize() succeeds -> returns None!
            synced = {"count": 0}

            class _GoodStream:
                def synchronize(self) -> None:
                    synced["count"] += 1

            torch.cuda.Event = _BrokenEvent  # type: ignore[misc]
            try:
                res = conn._record_dma_fence_or_sync(_GoodStream(), dev)
                self.assertIsNone(res)
                self.assertEqual(synced["count"], 1)

                # Tier 2: BOTH Event.record AND stream.synchronize fail -> returns _PoisonedDmaFence!
                class _BrokenStream:
                    def synchronize(self) -> None:
                        raise RuntimeError("injected cudaStreamSynchronize failure")

                poisoned = conn._record_dma_fence_or_sync(_BrokenStream(), dev)
                self.assertIsInstance(poisoned, _PoisonedDmaFence)
            finally:
                torch.cuda.Event = orig_event_cls  # type: ignore[misc]

            # Verify poisoned fence blocks reuse on Mamba pool, Aux pool, and layer wait (fail-closed).
            conn._mamba_load_event = poisoned
            with self.assertRaises(_DmaFenceUnrecoverable):
                conn._drain_mamba_load_event()
            # Must remain poisoned after first refusal (never silently cleared!).
            self.assertIsInstance(conn._mamba_load_event, _PoisonedDmaFence)
            with self.assertRaises(_DmaFenceUnrecoverable):
                conn._drain_mamba_load_event()

            conn._aux_load_event = poisoned
            with self.assertRaises(_DmaFenceUnrecoverable):
                conn._drain_aux_load_event()
            self.assertIsInstance(conn._aux_load_event, _PoisonedDmaFence)

            # Layer waiter must fail closed on initial AND repeated calls (never silently popping).
            import gc
            import threading
            import weakref

            conn._standalone = False
            ev_ready = threading.Event()
            ev_ready.set()
            conn._layer_ready_events = {"model.layers.0.self_attn.attn": ev_ready}
            conn._layer_load_cuda_events = {"model.layers.0.self_attn.attn": poisoned}
            conn._layer_load_devices = {"model.layers.0.self_attn.attn": dev}
            with self.assertRaises(_DmaFenceUnrecoverable):
                conn.wait_for_layer_load("model.layers.0.self_attn.attn")
            with self.assertRaises(_DmaFenceUnrecoverable):
                conn.wait_for_layer_load("model.layers.0.self_attn.attn")

            # Cleanup must quarantine poisoned pools (preventing GC/__del__ munmap/unpin under live DMA).
            poisoned_mamba_pool = MemfdPool(num_slots=2, slot_bytes=4096)
            pool_ref = weakref.ref(poisoned_mamba_pool)
            conn._mamba_pool = poisoned_mamba_pool
            conn.client.register_memfd_pool(conn._mamba_pool_id, poisoned_mamba_pool)
            del poisoned_mamba_pool
            conn._mamba_load_event = poisoned
            conn._aux_load_event = poisoned
            conn.unregister_kv_caches()
            gc.collect()
            self.assertIsNone(conn._mamba_load_event)
            self.assertIsNone(conn._aux_load_event)
            self.assertIsNone(conn._mamba_pool)
            # Even with no external references, the quarantined pool remains alive and open!
            retained = pool_ref()
            self.assertIsNotNone(retained)
            assert retained is not None
            self.assertGreaterEqual(retained.fd, 0)
            self.assertIn(retained, conn._quarantined_pools)
            # Release test quarantine explicitly after assertion so test leaves no fd leak.
            conn._quarantined_pools.clear()
            retained.close()
        finally:
            conn.close()

    @unittest.skipIf(torch is None or not torch.cuda.is_available(), "CUDA unavailable")
    def test_greedy_fp8m_bank_packing_fits_more_chunks_per_bank_and_stays_in_bounds(self) -> None:
        """Compact FP8M bank packing packs >`bank_chunks` chunks into one bank RPC without overflow."""
        token = secrets.token_hex(32)
        dev = torch.device("cuda:0")
        n_layers = 2
        block_size = 16
        chunk_blocks = 2
        n_kv_heads = 2
        head_dim = 64
        num_chunks = 6  # 12 blocks total
        slot_bytes = 2 * block_size * n_kv_heads * head_dim * 2
        sock, _ = self._spawn_daemon(
            "cuda-fp8-bank-pack",
            token_hex=token,
            codec="fp8",
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            slot_bytes=slot_bytes,
        )
        # Pool has 2 banks × 8 slots/bank -> uncompressed `bank_chunks = 4` (8 slots),
        # so 6 chunks (12 blocks) would split into 2 batches/layer without FP8M packing.
        # With FP8M packing: chunk 0 verbatim (2 slots) + 5 FP8M chunks (ceil(5 * 1.035) = 6 slots)
        # = 8 slots <= bank_slot_stride (8) -> fits in 1 single batch per layer!
        conn = ShardioKVConnector(
            socket_path=sock,
            launch_token_hex=token,
            model_id="test/fp8-bank-pack",
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            chunk_tokens=chunk_blocks * block_size,
            slot_bytes=slot_bytes,
            preferred_codec="Fp8E4m3",
        )
        try:
            conn._standalone = False
            conn._extra_pool_slots_override = 16
            conn._use_gpu_fp8_dequant = True
            conn._layer_overlap_enabled = False
            num_blocks = num_chunks * chunk_blocks + 4
            lnames = [f"model.layers.{i}.self_attn.attn" for i in range(n_layers)]
            kv_caches: Dict[str, torch.Tensor] = {}
            g = torch.Generator(device="cpu").manual_seed(99)
            for ln in lnames:
                kv_caches[ln] = torch.randn(
                    (2, num_blocks, block_size, n_kv_heads, head_dim),
                    generator=g,
                    dtype=torch.bfloat16,
                ).to(dev)
            grp = AttnGroupSpec(
                group_id=0,
                block_size=block_size,
                layer_names=lnames,
                kv_dtype="bf16",
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                slot_bytes=slot_bytes,
                pool_id=1,
                chunk_blocks=chunk_blocks,
                use_compressed=True,
            )
            conn._attn_groups = [grp]
            conn._layer_to_group = {ln: grp for ln in lnames}
            conn._primary_attn_group = grp
            conn._probe_group = grp
            conn._attn_layer_names = list(lnames)
            conn._is_multi_group = False
            conn.register_kv_caches(kv_caches)
            self.assertEqual(grp.bank_slot_stride, 8)
            self.assertEqual(grp.bank_chunks, 4)

            tokens = [200 + i for i in range(num_chunks * chunk_blocks * block_size)]
            blocks = list(range(1, 1 + num_chunks * chunk_blocks))
            salt = b"tenant-pack-test"

            # Save all 6 chunks.
            meta_save = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-pack-save",
                        token_ids=tokens,
                        group_block_ids=[blocks],
                        cache_salt=salt,
                        load_start_chunk=0,
                        load_chunks=0,
                        store_start_chunk=0,
                        total_chunks=num_chunks,
                    )
                ]
            )
            conn.bind_connector_metadata(meta_save)
            conn.wait_for_save()

            # Baseline CPU FP8 reference.
            for ln in lnames:
                kv_caches[ln].zero_()
            conn._use_gpu_fp8_dequant = False
            meta_load = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-pack-load",
                        token_ids=tokens,
                        group_block_ids=[blocks],
                        cache_salt=salt,
                        load_start_chunk=0,
                        load_chunks=num_chunks,
                        store_start_chunk=num_chunks,
                        total_chunks=num_chunks,
                        is_async_load=False,
                    )
                ]
            )
            conn.bind_connector_metadata(meta_load)
            conn.start_load_kv(forward_context=SimpleNamespace())
            torch.cuda.synchronize(dev)
            ref_layers = {ln: kv_caches[ln][:, blocks].clone() for ln in lnames}

            # Greedy FP8M bank packing load: must issue 1 RPC per layer (2 total, not 4)
            # and keep every `raw_fp8_dst_offset + fp8m_bytes` strictly within bank bounds.
            for ln in lnames:
                kv_caches[ln].zero_()
            conn._use_gpu_fp8_dequant = True
            rpc_records: List[List[dict[str, Any]]] = []
            assert conn._io_client is not None
            orig_io_load = conn._io_client.start_load

            def _spy_io_load(request_id: str, transfers: List[dict[str, Any]]) -> int:
                rpc_records.append(list(transfers))
                return orig_io_load(request_id, transfers)

            conn._io_client.start_load = _spy_io_load  # type: ignore[method-assign]
            try:
                conn.bind_connector_metadata(meta_load)
                conn.start_load_kv(forward_context=SimpleNamespace())
                torch.cuda.synchronize(dev)
            finally:
                conn._io_client.start_load = orig_io_load  # type: ignore[method-assign]

            self.assertEqual(len(rpc_records), n_layers)
            fp8_n_vecs = (chunk_blocks * grp.slot_bytes) // (2 * head_dim)
            fp8m_bytes = 10 + fp8_n_vecs * (2 + head_dim)
            for batch_idx, trs in enumerate(rpc_records):
                self.assertEqual(len(trs), num_chunks)
                bank_slot_start = (batch_idx % grp.num_banks) * grp.bank_slot_stride
                bank_slot_end = bank_slot_start + grp.bank_slot_stride
                bank_start = bank_slot_start * grp.slot_bytes
                bank_end = bank_slot_end * grp.slot_bytes
                compact_count = 0
                verbatim_count = 0
                for tr in trs:
                    if "raw_fp8_dst_offset" in tr:
                        compact_count += 1
                        off = tr["raw_fp8_dst_offset"]
                        self.assertGreaterEqual(off, bank_start)
                        self.assertLessEqual(off + fp8m_bytes, bank_end)
                    else:
                        verbatim_count += 1
                        slot_ids = tr["slot_ids"]
                        self.assertEqual(len(slot_ids), chunk_blocks)
                        for sid in slot_ids:
                            self.assertGreaterEqual(sid, bank_slot_start)
                            self.assertLess(sid, bank_slot_end)
                self.assertEqual(compact_count, num_chunks - 1)
                self.assertEqual(verbatim_count, 1)

            for ln in lnames:
                self.assertTrue(
                    torch.equal(kv_caches[ln][:, blocks], ref_layers[ln]),
                    f"Greedy FP8M bank packing mismatch on {ln}",
                )
            self.assertEqual(conn.get_block_ids_with_load_errors(), set())
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
