"""End-to-end stdlib integration tests for TP>=2 / PP>=2 multi-rank connectors,
multi-node peer KV pool (TCP + Locate + propagated Purge), and durable L2 persistence.

Spawns real `shardiokv` daemon processes over UDS + memfd + TCP (zero PyTorch/CUDA/engine
install required). These tests verify daemon protocol, multi-rank keying, scheduler
all-rank intersection, peer transfer, and restart durability on CPU; live multi-GPU /
multi-host engine qualification is tracked separately.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from typing import List, Tuple

from shardiokv_sglang.hicache import ShardioHiCacheStorage
from shardiokv_vllm.connector import KVConnectorRole, ShardioKVConnector


def _find_daemon() -> str:
    env = os.environ.get("SHARDIOKV_DAEMON_BIN")
    if env and os.path.isfile(env):
        return env
    repo = Path(__file__).resolve().parents[2]
    for cand in (
        repo / "target-ci" / "release" / "shardiokv",
        repo / "target" / "release" / "shardiokv",
        repo / "target" / "debug" / "shardiokv",
    ):
        if cand.is_file():
            return str(cand)
    found = shutil.which("shardiokv")
    if found:
        return found
    raise RuntimeError("shardiokv binary not found; set SHARDIOKV_DAEMON_BIN")


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_socket(sock_path: Path, proc: subprocess.Popen, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise RuntimeError(
                f"shardiokv exited early ({proc.returncode}): stdout={out!r} stderr={err!r}"
            )
        if sock_path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(0.5)
                    s.connect(str(sock_path))
                return
            except OSError:
                pass
        time.sleep(0.02)
    raise TimeoutError(f"timed out waiting for {sock_path}")


def _stop_daemon(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if proc.stdout is not None:
        proc.stdout.close()
    if proc.stderr is not None:
        proc.stderr.close()


class MultiNodeTpAndDurableL2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="skv_mn_tp_"))
        self.procs: List[subprocess.Popen] = []

    def tearDown(self) -> None:
        for p in reversed(self.procs):
            _stop_daemon(p)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _spawn_daemon(
        self,
        name: str,
        *,
        token_hex: str,
        extra_args: List[str] | None = None,
    ) -> Tuple[subprocess.Popen, Path, Path]:
        sock = self.tmp / f"{name}.sock"
        tok = self.tmp / f"{name}.token"
        tok.write_text(token_hex + "\n", encoding="utf-8")
        os.chmod(tok, 0o600)
        cmd = [
            _find_daemon(),
            "serve",
            "--socket",
            str(sock),
            "--token-file",
            str(tok),
            "--l1-mib",
            "64",
            "--codec",
            "turboquant35",
            "--slot-bytes",
            "16384",
        ]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.procs.append(proc)
        _wait_for_socket(sock, proc)
        return proc, sock, tok

    def test_vllm_tp2_single_daemon_all_rank_intersection_and_partial_eviction(self) -> None:
        token = secrets.token_hex(32)
        _, sock, _ = self._spawn_daemon("tp2_single", token_hex=token)

        common = dict(
            socket_path=sock,
            launch_token_hex=token,
            model_id="Qwen/Qwen3-32B",
            n_layers=4,
            n_kv_heads=4,
            head_dim=128,
            chunk_tokens=16,
            slot_bytes=16384,
            preferred_codec="TurboQuant35",
            tp_size=2,
        )
        sched = ShardioKVConnector(role=KVConnectorRole.SCHEDULER, kv_rank=0, **common)
        rank0 = ShardioKVConnector(role=KVConnectorRole.WORKER, kv_rank=0, **common)
        rank1 = ShardioKVConnector(role=KVConnectorRole.WORKER, kv_rank=1, **common)
        try:
            rank0.register_kv_caches()
            rank1.register_kv_caches()

            tokens = list(range(100, 132))  # 2 chunks of 16 tokens
            salt = b"tenant-tp2"
            r0_c0 = bytes([(i * 3 + 1) & 0xFF for i in range(16384)])
            r0_c1 = bytes([(i * 5 + 2) & 0xFF for i in range(16384)])
            r1_c0 = bytes([(i * 7 + 3) & 0xFF for i in range(16384)])
            r1_c1 = bytes([(i * 11 + 4) & 0xFF for i in range(16384)])

            # Rank 0 saves BOTH chunks; Rank 1 has saved NOTHING yet.
            rank0.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=r0_c0,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=0,
                channel="RecurrentState",
            )
            rank0.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=r0_c1,
                token_ids=tokens[:32],
                cache_salt=salt,
                slot_id=1,
                channel="AttentionKv",
            )
            rank0.wait_for_save()

            # Save AttentionKv for chunk 0 on rank0 too so probe matches AttentionKv channel.
            rank0.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=r0_c0,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=0,
                channel="AttentionKv",
            )
            rank0.wait_for_save()

            # Scheduler MUST return 0 matched tokens because rank 1 is missing!
            matched, _ = sched.get_num_new_matched_tokens(tokens, 0, cache_salt=salt)
            self.assertEqual(matched, 0)

            # Now rank 1 saves ONLY chunk 0 (simulating partial eviction of chunk 1 on rank 1).
            rank1.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=r1_c0,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=0,
                channel="AttentionKv",
            )
            rank1.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=r1_c0,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=1,
                channel="RecurrentState",
            )
            rank1.wait_for_save()

            # Scheduler MUST intersect across ranks and return exactly 16 tokens (1 chunk), NOT 32!
            matched, _ = sched.get_num_new_matched_tokens(tokens, 0, cache_salt=salt)
            self.assertEqual(matched, 16)

            # Once rank 1 also saves chunk 1, Scheduler matches all 32 tokens.
            rank1.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=r1_c1,
                token_ids=tokens[:32],
                cache_salt=salt,
                slot_id=2,
                channel="AttentionKv",
            )
            rank1.wait_for_save()
            matched, _ = sched.get_num_new_matched_tokens(tokens, 0, cache_salt=salt)
            self.assertEqual(matched, 32)

            # Verify rank 0 and rank 1 load their own distinct lossless payloads (no cross-rank aliasing).
            rank0.start_load_kv(
                request_id="r0-load",
                layer_group_id=0,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=3,
                channel="RecurrentState",
            )
            rank1.start_load_kv(
                request_id="r1-load",
                layer_group_id=0,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=3,
                channel="RecurrentState",
            )
            got_r0 = rank0.wait_for_layer_load("r0-load", 0, slot_id=3)
            got_r1 = rank1.wait_for_layer_load("r1-load", 0, slot_id=3)
            self.assertEqual(got_r0, r0_c0)
            self.assertEqual(got_r1, r1_c0)
            self.assertNotEqual(got_r0, got_r1)
        finally:
            sched.close()
            rank0.close()
            rank1.close()

    def test_vllm_tp2_pp2_disjoint_stage_layer_ownership_intersection(self) -> None:
        token = secrets.token_hex(32)
        _, sock, _ = self._spawn_daemon("tp2_pp2", token_hex=token)

        common = dict(
            socket_path=sock,
            launch_token_hex=token,
            model_id="Qwen/Qwen3-72B",
            n_layers=8,
            n_kv_heads=4,
            head_dim=128,
            chunk_tokens=16,
            slot_bytes=16384,
            preferred_codec="TurboQuant35",
            tp_size=2,
            pp_size=2,
        )
        # Stage 0 owns layers 0..4 (probe layer 0); Stage 1 owns layers 4..8 (probe layer 4).
        sched = ShardioKVConnector(role=KVConnectorRole.SCHEDULER, kv_rank=0, pp_rank=0, **common)
        workers = [
            (
                pp_r,
                ShardioKVConnector(
                    role=KVConnectorRole.WORKER, kv_rank=tp_r, pp_rank=pp_r, **common
                ),
            )
            for pp_r in range(2)
            for tp_r in range(2)
        ]
        try:
            tokens = list(range(300, 316))
            salt = b"tenant-tp2-pp2"
            blob = bytes([(i * 5 + 3) & 0xFF for i in range(16384)])

            # Each stage saves ONLY its own disjoint layer (layer 0 for pp_rank=0, layer 4 for pp_rank=1).
            # Saving 3 of 4 workers must still return 0.
            for pp_r, w in workers[:3]:
                w.register_kv_caches()
                stage_layer = 0 if pp_r == 0 else 4
                w.save_kv_layer(
                    layer_group_id=stage_layer,
                    tensor_bytes=blob,
                    token_ids=tokens,
                    cache_salt=salt,
                    slot_id=0,
                    channel="AttentionKv",
                )
                w.wait_for_save()
            matched, _ = sched.get_num_new_matched_tokens(tokens, 0, cache_salt=salt)
            self.assertEqual(matched, 0)

            # Save layer 4 on the 4th worker (pp_rank=1, tp_rank=1) -> Scheduler matches all 16 tokens!
            pp_last, w_last = workers[3]
            self.assertEqual(pp_last, 1)
            w_last.register_kv_caches()
            w_last.save_kv_layer(
                layer_group_id=4,
                tensor_bytes=blob,
                token_ids=tokens,
                cache_salt=salt,
                slot_id=0,
                channel="AttentionKv",
            )
            w_last.wait_for_save()
            matched, _ = sched.get_num_new_matched_tokens(tokens, 0, cache_salt=salt)
            self.assertEqual(matched, 16)
        finally:
            sched.close()
            for _, w in workers:
                w.close()

    def test_vllm_hybrid_swa_gdn_ple_simultaneous_boundary_intersection(self) -> None:
        from shardiokv_vllm.connector import AttnGroupSpec

        token = secrets.token_hex(32)
        _, sock, _ = self._spawn_daemon("hybrid_inter", token_hex=token)
        common = dict(
            socket_path=sock,
            launch_token_hex=token,
            model_id="Hybrid/SWA-GDN-PLE",
            n_layers=8,
            n_kv_heads=4,
            head_dim=128,
            chunk_tokens=16,
            slot_bytes=16384,
            preferred_codec="TurboQuant35",
        )
        conn = ShardioKVConnector(role=KVConnectorRole.SCHEDULER, **common)
        try:
            conn.register_kv_caches()
            # Configure 1 full-attention group (layer 0), 1 SWA group (layers 1, 2; window=16 = 1 chunk),
            # and 2 recurrent groups (GDN layers 3, 4 and PLE layer 5 -> lid 20005).
            full_grp = AttnGroupSpec(
                group_id=0,
                block_size=16,
                layer_names=["model.layers.0.self_attn.attn"],
                sliding_window=None,
                n_kv_heads=4,
                head_dim=128,
                slot_bytes=16384,
                use_compressed=True,
            )
            swa_grp = AttnGroupSpec(
                group_id=1,
                block_size=16,
                layer_names=["model.layers.1.self_attn.attn", "model.layers.2.self_attn.attn"],
                sliding_window=16,
                n_kv_heads=4,
                head_dim=128,
                slot_bytes=16384,
                use_compressed=True,
            )
            conn._attn_groups = [full_grp, swa_grp]
            conn._primary_attn_group = full_grp
            conn._mamba_groups = [
                (2, 16, ["model.layers.3.linear_attn", "model.layers.4.linear_attn"]),
                (3, 16, ["model.layers.5.ple.short_conv"]),
            ]

            tokens = list(range(600, 648))  # 3 chunks: c=1 (0..16), c=2 (0..32), c=3 (0..48)
            salt = b"hybrid-boundary"
            blob = bytes([(i * 7 + 1) & 0xFF for i in range(16384)])

            def _save(lid: int, n_tok: int, ch: str) -> None:
                conn.save_kv_layer(
                    layer_group_id=lid,
                    tensor_bytes=blob,
                    token_ids=tokens[:n_tok],
                    cache_salt=salt,
                    slot_id=0,
                    channel=ch,
                )
                conn.wait_for_save()

            # Full-attn layer 0 has all 3 chunks.
            for n_tok in (16, 32, 48):
                _save(0, n_tok, "AttentionKv")

            # SWA layers 1 & 2:
            # - chunk 0 (16) present on BOTH layer 1 & layer 2
            # - chunk 1 (32) present on layer 1 ONLY (layer 2 evicted!)
            # - chunk 2 (48) present on BOTH layer 1 & layer 2
            for n_tok in (16, 32, 48):
                _save(1, n_tok, "AttentionKv")
            for n_tok in (16, 48):
                _save(2, n_tok, "AttentionKv")

            # Recurrent groups:
            # - GDN layers 3 & 4 have checkpoints at chunks 0 (16) and 1 (32), NOT chunk 2 (48).
            # - PLE layer 5 (lid 20005) has checkpoints at chunks 0 (16) and 1 (32), NOT chunk 2 (48).
            for lid in (3, 4, 20005):
                for n_tok in (16, 32):
                    _save(lid, n_tok, "RecurrentState")

            # Crucial intersection test:
            # - c=3 (48 tok) satisfies SWA (chunk 2 present on layers 1 & 2) but FAILS recurrent (no c=3 checkpoint).
            # - c=2 (32 tok) satisfies recurrent (GDN+PLE present at c=2) but FAILS SWA (layer 2 missing chunk 1!).
            # - c=1 (16 tok) satisfies ALL constraints simultaneously -> MUST return exactly 16!
            matched, _ = conn.get_num_new_matched_tokens(tokens, 0, cache_salt=salt)
            self.assertEqual(matched, 16)

            # Now restore SWA layer 2 at chunk 1 (32 tok) -> c=2 satisfies everything -> returns 32!
            _save(2, 32, "AttentionKv")
            matched, _ = conn.get_num_new_matched_tokens(tokens, 0, cache_salt=salt)
            self.assertEqual(matched, 32)
        finally:
            conn.close()

    def test_invalid_rank_ranges_rejected(self) -> None:
        token = secrets.token_hex(32)
        _, sock, _ = self._spawn_daemon("bad_ranks", token_hex=token)
        with self.assertRaises(ValueError):
            ShardioKVConnector(
                socket_path=sock,
                launch_token_hex=token,
                model_id="m",
                n_layers=2,
                n_kv_heads=4,
                head_dim=128,
                tp_size=2,
                kv_rank=2,
            )
        with self.assertRaises(ValueError):
            ShardioHiCacheStorage(
                socket_path=sock,
                launch_token_hex=token,
                model_name="m",
                tp_size=2,
                tp_rank=3,
            )
        with self.assertRaises(ValueError):
            ShardioHiCacheStorage(
                socket_path=sock,
                launch_token_hex=token,
                model_name="m",
                tp_size=2,
            )

    def test_vllm_pp_uneven_splits_and_env_override_match_vllm(self) -> None:
        token = secrets.token_hex(32)
        _, sock, _ = self._spawn_daemon("pp_splits", token_hex=token)

        def _ranges(n_layers: int, pp_size: int) -> List[Tuple[int, int]]:
            c = ShardioKVConnector(
                socket_path=sock,
                launch_token_hex=token,
                model_id="m",
                n_layers=n_layers,
                n_kv_heads=4,
                head_dim=128,
                pp_size=pp_size,
                pp_rank=0,
            )
            try:
                return [c._pp_stage_range(r) for r in range(pp_size)]
            finally:
                c.close()

        # Exact vLLM 0.36.0 `get_default_pp_partition` outputs (middle stages get extra layers, never last):
        # 28 / 3 -> [9, 10, 9]
        self.assertEqual(_ranges(28, 3), [(0, 9), (9, 19), (19, 28)])
        # 61 / 4 -> [15, 15, 16, 15]
        self.assertEqual(_ranges(61, 4), [(0, 15), (15, 30), (30, 46), (46, 61)])
        # 62 / 4 -> [15, 16, 16, 15]
        self.assertEqual(_ranges(62, 4), [(0, 15), (15, 31), (31, 47), (47, 62)])

        # VLLM_PP_LAYER_PARTITION env override:
        prev = os.environ.get("VLLM_PP_LAYER_PARTITION")
        try:
            os.environ["VLLM_PP_LAYER_PARTITION"] = "4,12,12"
            self.assertEqual(_ranges(28, 3), [(0, 4), (4, 16), (16, 28)])
        finally:
            if prev is None:
                os.environ.pop("VLLM_PP_LAYER_PARTITION", None)
            else:
                os.environ["VLLM_PP_LAYER_PARTITION"] = prev

    def test_vllm_load_error_reports_failed_blocks_when_peer_dies_after_exists(self) -> None:
        from shardiokv_vllm.connector import (
            AttnGroupSpec,
            ShardioKVConnectorMetadata,
            VllmReqTransfer,
        )

        token = secrets.token_hex(32)
        peer_tok = self.tmp / "load_err_peer.token"
        peer_tok.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
        os.chmod(peer_tok, 0o600)
        port_a = _free_tcp_port()

        proc_a, sock_a, _ = self._spawn_daemon(
            "le_a",
            token_hex=token,
            extra_args=["--peer-listen", f"127.0.0.1:{port_a}", "--peer-token-file", str(peer_tok)],
        )
        _, sock_b, _ = self._spawn_daemon(
            "le_b",
            token_hex=token,
            extra_args=[
                "--peer",
                f"127.0.0.1:{port_a}",
                "--peer-token-file",
                str(peer_tok),
                "--peer-timeout-ms",
                "300",
            ],
        )

        writer = ShardioKVConnector(
            socket_path=sock_a,
            launch_token_hex=token,
            model_id="Qwen/Qwen3-8B",
            n_layers=1,
            n_kv_heads=4,
            head_dim=128,
            chunk_tokens=16,
            slot_bytes=16384,
            preferred_codec="TurboQuant35",
        )
        reader = ShardioKVConnector(
            socket_path=sock_b,
            launch_token_hex=token,
            model_id="Qwen/Qwen3-8B",
            n_layers=1,
            n_kv_heads=4,
            head_dim=128,
            chunk_tokens=16,
            slot_bytes=16384,
            preferred_codec="TurboQuant35",
        )
        try:
            tokens = list(range(700, 716))
            salt = b"load-err-tenant"
            blob = bytes([(i * 11 + 3) & 0xFF for i in range(16384)])
            writer.register_kv_caches()
            writer.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=blob,
                token_ids=tokens,
                cache_salt=salt,
                slot_id=0,
                channel="AttentionKv",
            )
            writer.wait_for_save()

            # 1. BatchExists on Node B succeeds via remote Peer A.
            matched, _ = reader.get_num_new_matched_tokens(tokens, 0, cache_salt=salt)
            self.assertEqual(matched, 16)

            # 2. Peer A dies BEFORE start_load_kv runs on Node B!
            _stop_daemon(proc_a)

            # 3a. Single-group model: start_load_kv reports block-level errors via
            # get_block_ids_with_load_errors() and leaves failed_recving empty.
            reader.register_kv_caches()
            reader._standalone = False
            reader._is_multi_group = False
            grp = AttnGroupSpec(
                group_id=0,
                block_size=16,
                layer_names=["model.layers.0.self_attn.attn"],
                n_kv_heads=4,
                head_dim=128,
                slot_bytes=16384,
                pool_id=reader._pool_id,
                pool=reader._pool,
                chunk_blocks=1,
                use_compressed=True,
            )
            reader._attn_groups = [grp]
            reader._registered_kv_caches = {"model.layers.0.self_attn.attn": object()}
            reader._connector_metadata = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-single-group-died",
                        token_ids=tokens,
                        group_block_ids=[[11, 12]],
                        cache_salt=salt,
                        load_chunks=1,
                        store_start_chunk=1,
                        total_chunks=1,
                        is_async_load=False,
                    )
                ]
            )
            reader.start_load_kv(forward_context=None)
            # Only externally loaded chunk [0, 1) (block 11) is reported; tail block 12 is untouched.
            self.assertEqual(reader.get_block_ids_with_load_errors(), {11})
            self.assertEqual(reader.get_block_ids_with_load_errors(), set())

            # 3b. Multi-group (hybrid) model: MUST report request-level failure via
            # get_transfer_results() (both finished_recving & failed_recving) and MUST keep
            # get_block_ids_with_load_errors() empty (otherwise vLLM 0.36.0 raises RuntimeError!).
            reader._is_multi_group = True
            reader._connector_metadata = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-hybrid-died",
                        token_ids=tokens,
                        group_block_ids=[[11, 12], [25]],
                        cache_salt=salt,
                        load_chunks=1,
                        store_start_chunk=1,
                        total_chunks=1,
                        is_async_load=True,
                    )
                ]
            )
            reader.start_load_kv(forward_context=None)
            self.assertEqual(reader.get_block_ids_with_load_errors(), set())
            res = reader.get_transfer_results(set())
            self.assertEqual(res.finished_recving, {"req-hybrid-died"})
            self.assertEqual(res.failed_recving, {"req-hybrid-died"})
            # Cleared on subsequent poll.
            res2 = reader.get_transfer_results(set())
            self.assertEqual(res2.finished_recving, set())
            self.assertEqual(res2.failed_recving, set())
        finally:
            writer.close()
            reader.close()

    def test_vllm_partial_local_prefix_hit_sync_and_async_scheduler_flow(self) -> None:
        from types import SimpleNamespace

        token = secrets.token_hex(32)
        _, sock, _ = self._spawn_daemon("partial_local", token_hex=token)

        # chunk_tokens=64 (chunk_blocks=4 x block_size=16) matching default vLLM serving.
        conn = ShardioKVConnector(
            socket_path=sock,
            launch_token_hex=token,
            model_id="Qwen/Qwen3-8B",
            n_layers=2,
            n_kv_heads=4,
            head_dim=128,
            chunk_tokens=64,
            slot_bytes=16384,
            preferred_codec="TurboQuant35",
        )
        try:
            conn.register_kv_caches()
            conn._chunk_blocks = 4
            tokens = list(range(1000, 1260))  # 260 tokens -> 4 full chunks (256 usable)
            salt = b"partial-local-salt"
            blob = bytes([(i * 13 + 7) & 0xFF for i in range(16384)])

            # Populate 3 chunks (0..64, 64..128, 128..192 = 192 tokens) in shardiokv.
            for end_tok in (64, 128, 192):
                conn.save_kv_layer(
                    layer_group_id=0,
                    tensor_bytes=blob,
                    token_ids=tokens[:end_tok],
                    cache_salt=salt,
                    slot_id=0,
                    channel="AttentionKv",
                )
            conn.wait_for_save()

            req_mid = SimpleNamespace(
                request_id="req-mid-16",
                prompt_token_ids=tokens,
                cache_salt=salt,
            )
            req_aligned = SimpleNamespace(
                request_id="req-aligned-64",
                prompt_token_ids=tokens,
                cache_salt=salt,
            )

            # --- A. Sync single-group path ---
            conn._is_multi_group = False
            # Mid-chunk local hit (16 tokens) MUST return (0, False) so shared local blocks are untouched.
            self.assertEqual(conn.get_num_new_matched_tokens(req_mid, 16), (0, False))

            # Chunk-aligned local hit (64 tokens), external match 192 tokens -> (128, False).
            self.assertEqual(conn.get_num_new_matched_tokens(req_aligned, 64), (128, False))
            conn.update_state_after_alloc(req_aligned, blocks=[[1, 2, 3, 4] * 4], num_external_tokens=128)
            sched_out = SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="req-aligned-64",
                        prompt_token_ids=tokens,
                        block_ids=[list(range(1, 17))],
                        cache_salt=salt,
                        num_computed_tokens=192,
                    )
                ]
            )
            meta_sync = conn.build_connector_meta(sched_out)
            self.assertEqual(len(meta_sync.requests), 1)
            tr_sync = meta_sync.requests[0]
            self.assertFalse(tr_sync.is_async_load)
            self.assertEqual(tr_sync.load_start_chunk, 1)  # Skip local chunk 0!
            self.assertEqual(tr_sync.load_chunks, 3)  # Load chunks 1 and 2 (up to 192)!
            self.assertEqual(tr_sync.store_start_chunk, 3)  # Save delta chunk 3!
            self.assertEqual(tr_sync.total_chunks, 4)

            # --- B. Async multi-group (hybrid) path ---
            conn._is_multi_group = True
            # Mid-chunk local hit (16 tokens) MUST return (0, False) — NEVER (48, True) which would hang!
            self.assertEqual(conn.get_num_new_matched_tokens(req_mid, 16), (0, False))

            # Chunk-aligned local hit (64 tokens), external match 192 tokens -> (128, True).
            self.assertEqual(conn.get_num_new_matched_tokens(req_aligned, 64), (128, True))
            fake_blocks = SimpleNamespace(
                get_block_ids=lambda: (list(range(1, 17)), list(range(101, 117)))
            )
            conn.update_state_after_alloc(req_aligned, blocks=fake_blocks, num_external_tokens=128)
            # Step 1: while request is in WAITING_FOR_REMOTE_KVS, scheduled_new_reqs is empty,
            # and build_connector_meta emits the async load for chunks [1, 3)!
            meta_async = conn.build_connector_meta(SimpleNamespace(scheduled_new_reqs=[]))
            self.assertEqual(len(meta_async.requests), 1)
            tr_async = meta_async.requests[0]
            self.assertTrue(tr_async.is_async_load)
            self.assertEqual(tr_async.load_start_chunk, 1)
            self.assertEqual(tr_async.load_chunks, 3)
            self.assertEqual(tr_async.store_start_chunk, 3)

            # Step 2 (success case): after finished_recving, request enters scheduled_new_reqs with
            # num_computed_tokens=192 -> saves only delta chunk 3 (store_start_chunk=3).
            meta_post_ok = conn.build_connector_meta(sched_out)
            self.assertEqual(len(meta_post_ok.requests), 1)
            self.assertEqual(meta_post_ok.requests[0].load_chunks, 0)
            self.assertEqual(meta_post_ok.requests[0].store_start_chunk, 3)
            self.assertEqual(meta_post_ok.requests[0].total_chunks, 4)

            # Step 2 (failed-load retry case): after failed_recving + recompute, vLLM reschedules with
            # num_computed_tokens=0 -> build_connector_meta resets store_start_chunk=0!
            self.assertEqual(conn.get_num_new_matched_tokens(req_aligned, 64), (128, True))
            conn.update_state_after_alloc(req_aligned, blocks=fake_blocks, num_external_tokens=128)
            _ = conn.build_connector_meta(SimpleNamespace(scheduled_new_reqs=[]))
            sched_retry = SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="req-aligned-64",
                        prompt_token_ids=tokens,
                        block_ids=[list(range(1, 17)), list(range(101, 117))],
                        cache_salt=salt,
                        num_computed_tokens=0,
                    )
                ]
            )
            meta_retry = conn.build_connector_meta(sched_retry)
            self.assertEqual(len(meta_retry.requests), 1)
            self.assertEqual(meta_retry.requests[0].load_chunks, 0)
            self.assertEqual(meta_retry.requests[0].store_start_chunk, 0)
            self.assertEqual(meta_retry.requests[0].total_chunks, 4)

            # --- C. Worker start_load_kv data placement & failure block-scoping ---
            # Verify chunks [1, 3) receive distinct chunk-1 / chunk-2 payloads while local
            # chunk 0 blocks (1..4) remain completely untouched!
            conn._is_multi_group = False
            from shardiokv_vllm.connector import AttnGroupSpec, _pool_write_prefix
            try:
                import torch
            except ImportError:
                torch = None
            if torch is not None:
                from shardiokv_vllm.client import MemfdPool

                # 1 layer, 17 blocks, block_size=16, 4 kv_heads, head_dim=8, uint8 -> 2*16*4*8 = 1024 B/block.
                kv_cache = torch.full((2, 17, 16, 4, 8), 99, dtype=torch.uint8)
                pool_id = 77
                slot_bytes = 2 * 16 * 4 * 8
                pool = MemfdPool(num_slots=16, slot_bytes=slot_bytes)
                conn.client.register_memfd_pool(pool_id, pool)
                grp = AttnGroupSpec(
                    group_id=0,
                    block_size=16,
                    layer_names=["model.layers.0.self_attn.attn"],
                    n_kv_heads=4,
                    head_dim=8,
                    slot_bytes=slot_bytes,
                    pool_id=pool_id,
                    pool=pool,
                    chunk_blocks=4,
                    use_compressed=False,
                )
                conn._attn_groups = [grp]
                conn._registered_kv_caches = {"model.layers.0.self_attn.attn": kv_cache}
                conn._primary_attn_group = grp
                conn._probe_group = grp

                # Save distinct bytes per chunk (0 -> 0x10, 1 -> 0x20, 2 -> 0x30).
                lid = conn._attn_layer_id("model.layers.0.self_attn.attn", grp)
                keys = conn._chunk_keys_for_request(
                    tokens, cache_salt=salt, layer_group_id=lid, max_chunks=3, grp=grp
                )
                for ci, val in ((0, 0x10), (1, 0x20), (2, 0x30)):
                    payload = bytes([val]) * (4 * slot_bytes)
                    _pool_write_prefix(pool, payload)
                    op = conn.client.start_save(
                        transfers=[
                            {
                                "key": keys[ci],
                                "channel": conn._chunk_channel_for_group(ci, grp),
                                "pool_id": pool_id,
                                "slot_ids": [0, 1, 2, 3],
                                "layer_group_id": lid,
                                "rope_offset": ci * 64,
                                "cache_salt": list(salt),
                                "model_digest": list(conn.model_digest),
                            }
                        ],
                    )
                    conn.client.wait_save(op)

                # Load tr_sync (load_start_chunk=1, load_chunks=3, blocks 1..16):
                # chunk 0 blocks (1..4) MUST stay 99, chunk 1 blocks (5..8) MUST become 0x20,
                # chunk 2 blocks (9..12) MUST become 0x30, chunk 3 blocks (13..16) MUST stay 99!
                conn._standalone = False
                conn.bind_connector_metadata(meta_sync)
                conn.start_load_kv(forward_context=None)
                self.assertTrue(torch.all(kv_cache[:, 1:5] == 99).item())
                self.assertTrue(torch.all(kv_cache[:, 5:9] == 0x20).item())
                self.assertTrue(torch.all(kv_cache[:, 9:13] == 0x30).item())
                self.assertTrue(torch.all(kv_cache[:, 13:17] == 99).item())

                # On load failure for [1, 3), get_block_ids_with_load_errors() MUST report ONLY
                # external blocks {5..12}, never shared local blocks {1..4} or delta {13..16}!
                orig_start_load = conn.client.start_load
                def _boom(*args, **kwargs):
                    raise RuntimeError("injected load error")
                conn.client.start_load = _boom
                try:
                    conn.bind_connector_metadata(meta_sync)
                    conn.start_load_kv(None)
                finally:
                    conn.client.start_load = orig_start_load
                self.assertEqual(conn.get_block_ids_with_load_errors(), set(range(5, 13)))
                conn.client.unregister_pool(pool_id)
                pool.close()
        finally:
            conn.close()

    def test_vllm_tp2_multinode_peer_pool_locate_and_propagated_purge(self) -> None:
        token = secrets.token_hex(32)
        peer_tok_file = self.tmp / "cluster.token"
        peer_tok_file.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
        os.chmod(peer_tok_file, 0o600)

        port_a = _free_tcp_port()
        port_b = _free_tcp_port()

        _, sock_a, tok_a = self._spawn_daemon(
            "node_a",
            token_hex=token,
            extra_args=[
                "--peer-listen",
                f"127.0.0.1:{port_a}",
                "--peer",
                f"127.0.0.1:{port_b}",
                "--peer-token-file",
                str(peer_tok_file),
                "--peer-timeout-ms",
                "1000",
            ],
        )
        _, sock_b, tok_b = self._spawn_daemon(
            "node_b",
            token_hex=token,
            extra_args=[
                "--peer-listen",
                f"127.0.0.1:{port_b}",
                "--peer",
                f"127.0.0.1:{port_a}",
                "--peer-token-file",
                str(peer_tok_file),
                "--peer-timeout-ms",
                "1000",
            ],
        )

        common = dict(
            launch_token_hex=token,
            model_id="Qwen/Qwen3-32B",
            n_layers=4,
            n_kv_heads=4,
            head_dim=128,
            chunk_tokens=16,
            slot_bytes=16384,
            preferred_codec="TurboQuant35",
            tp_size=2,
        )
        # Node A holds TP rank 0; Node B holds TP rank 1 + Scheduler!
        rank0_on_a = ShardioKVConnector(
            socket_path=sock_a, role=KVConnectorRole.WORKER, kv_rank=0, **common
        )
        rank1_on_b = ShardioKVConnector(
            socket_path=sock_b, role=KVConnectorRole.WORKER, kv_rank=1, **common
        )
        sched_on_b = ShardioKVConnector(
            socket_path=sock_b, role=KVConnectorRole.SCHEDULER, kv_rank=0, **common
        )
        # Fresh rank 0 worker connecting to Node B must pull rank 0's chunk across TCP from Node A!
        rank0_on_b = ShardioKVConnector(
            socket_path=sock_b, role=KVConnectorRole.WORKER, kv_rank=0, **common
        )
        try:
            rank0_on_a.register_kv_caches()
            rank1_on_b.register_kv_caches()
            rank0_on_b.register_kv_caches()

            tokens = list(range(200, 232))  # 2 chunks
            salt = b"tenant-multinode"
            blob_r0 = bytes([(i * 13 + 5) & 0xFF for i in range(16384)])
            blob_r1 = bytes([(i * 17 + 9) & 0xFF for i in range(16384)])

            for prefix in (tokens[:16], tokens[:32]):
                rank0_on_a.save_kv_layer(
                    layer_group_id=0,
                    tensor_bytes=blob_r0,
                    token_ids=prefix,
                    cache_salt=salt,
                    slot_id=0,
                    channel="AttentionKv",
                )
                rank1_on_b.save_kv_layer(
                    layer_group_id=0,
                    tensor_bytes=blob_r1,
                    token_ids=prefix,
                    cache_salt=salt,
                    slot_id=0,
                    channel="AttentionKv",
                )
            rank0_on_a.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=blob_r0,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=1,
                channel="RecurrentState",
            )
            rank0_on_a.wait_for_save()
            rank1_on_b.wait_for_save()

            # Scheduler on Node B intersects Rank 0 (on Node A via peer TCP) + Rank 1 (local on Node B)!
            matched, _ = sched_on_b.get_num_new_matched_tokens(tokens, 0, cache_salt=salt)
            self.assertEqual(matched, 32)

            # Locate from Node B for Rank 0 keys shows local=0, Node A=2 (reachable).
            loc = rank0_on_b.locate_prefix(tokens, cache_salt=salt)
            self.assertEqual(len(loc), 2)
            self.assertEqual(loc[0]["node_id"], "local")
            self.assertEqual(loc[0]["matched_prefix_chunks"], 0)
            self.assertEqual(loc[1]["node_id"], f"127.0.0.1:{port_a}")
            self.assertEqual(loc[1]["matched_prefix_chunks"], 2)
            self.assertTrue(loc[1]["reachable"])

            # Load Rank 0's lossless RecurrentState from Node B -> fetched compressed over TCP from Node A!
            rank0_on_b.start_load_kv(
                request_id="remote-r0",
                layer_group_id=0,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=2,
                channel="RecurrentState",
            )
            got = rank0_on_b.wait_for_layer_load("remote-r0", 0, slot_id=2)
            self.assertEqual(got, blob_r0)

            # `shardiokv status --json` on Node B reports peer metrics.
            st_out = subprocess.check_output(
                [
                    _find_daemon(),
                    "status",
                    "--socket",
                    str(sock_b),
                    "--token-file",
                    str(tok_b),
                    "--json",
                ],
                text=True,
            )
            st = json.loads(st_out)
            self.assertEqual(st["metrics"]["peers_configured"], 1)
            self.assertGreaterEqual(st["metrics"]["peer_hits"], 1)
            self.assertGreater(st["metrics"]["peer_bytes_received"], 0)

            # `shardiokv purge --salt ... --propagate` clears BOTH Node B and Node A synchronously!
            purge_out = subprocess.check_output(
                [
                    _find_daemon(),
                    "purge",
                    "--socket",
                    str(sock_b),
                    "--token-file",
                    str(tok_b),
                    "--salt",
                    "tenant-multinode",
                    "--propagate",
                    "--json",
                ],
                text=True,
            )
            p_res = json.loads(purge_out)
            self.assertGreaterEqual(p_res["chunks_removed"], 5)

            # Both nodes now report 0 matched tokens.
            matched_after, _ = sched_on_b.get_num_new_matched_tokens(tokens, 0, cache_salt=salt)
            self.assertEqual(matched_after, 0)
            st_a = json.loads(
                subprocess.check_output(
                    [
                        _find_daemon(),
                        "status",
                        "--socket",
                        str(sock_a),
                        "--token-file",
                        str(tok_a),
                        "--json",
                    ],
                    text=True,
                )
            )
            self.assertEqual(st_a["metrics"]["l1_used_bytes"], 0)
        finally:
            rank0_on_a.close()
            rank1_on_b.close()
            sched_on_b.close()
            rank0_on_b.close()

    def test_sglang_tp2_multirank_isolation_and_all_ranks_exists(self) -> None:
        token = secrets.token_hex(32)
        _, sock, _ = self._spawn_daemon("sglang_tp2", token_hex=token)

        r0 = ShardioHiCacheStorage(
            socket_path=sock,
            launch_token_hex=token,
            model_name="Qwen/Qwen3-32B",
            slot_bytes=16384,
            tp_size=2,
            tp_rank=0,
            cache_salt=b"sg-tenant",
        )
        r1 = ShardioHiCacheStorage(
            socket_path=sock,
            launch_token_hex=token,
            model_name="Qwen/Qwen3-32B",
            slot_bytes=16384,
            tp_size=2,
            tp_rank=1,
            cache_salt=b"sg-tenant",
        )
        try:
            p0 = bytes([(i * 3) & 0xFF for i in range(16384)])
            p1 = bytes([(i * 9 + 1) & 0xFF for i in range(16384)])

            self.assertTrue(r0.set("page-0", p0, channel="SinkTailVerbatim"))
            self.assertTrue(r0.set("page-1", p0, channel="SinkTailVerbatim"))
            # Rank 1 has not saved page-0 yet -> all-ranks intersection must return 0.
            self.assertEqual(r0.batch_exists_all_ranks(["page-0", "page-1"]), 0)

            self.assertTrue(r1.set("page-0", p1, channel="SinkTailVerbatim"))
            # Both ranks have page-0, only rank 0 has page-1 -> must return 1.
            self.assertEqual(r0.batch_exists_all_ranks(["page-0", "page-1"]), 1)

            self.assertTrue(r1.set("page-1", p1, channel="SinkTailVerbatim"))
            self.assertEqual(r0.batch_exists_all_ranks(["page-0", "page-1"]), 2)

            # Distinct rank payloads round-trip without aliasing.
            self.assertEqual(r0.get("page-0", channel="SinkTailVerbatim"), p0)
            self.assertEqual(r1.get("page-0", channel="SinkTailVerbatim"), p1)

            loc = r0.locate(["page-0", "page-1"])
            self.assertEqual(loc[0]["node_id"], "local")
            self.assertEqual(loc[0]["matched_prefix_chunks"], 2)
        finally:
            r0.close()
            r1.close()

    def test_cli_durable_l2_survives_daemon_sigterm_restart(self) -> None:
        token = secrets.token_hex(32)
        l2_dir = self.tmp / "durable_l2"
        proc1, sock1, tok1 = self._spawn_daemon(
            "dur1",
            token_hex=token,
            extra_args=["--l2-dir", str(l2_dir), "--l2-durable"],
        )

        # Save two chunks into L1 and verify `status --json` reports `l2_durable: true`.
        conn1 = ShardioKVConnector(
            socket_path=sock1,
            launch_token_hex=token,
            model_id="Qwen/Qwen3-8B",
            n_layers=2,
            n_kv_heads=8,
            head_dim=128,
            chunk_tokens=16,
            slot_bytes=16384,
            preferred_codec="TurboQuant35",
        )
        tokens = list(range(500, 532))
        salt = b"durable-cli"
        payload = bytes([(i * 19 + 7) & 0xFF for i in range(16384)])
        try:
            conn1.register_kv_caches()
            conn1.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=payload,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=0,
                channel="RecurrentState",
            )
            conn1.save_kv_layer(
                layer_group_id=0,
                tensor_bytes=payload,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=1,
                channel="AttentionKv",
            )
            conn1.wait_for_save()
            st1 = json.loads(
                subprocess.check_output(
                    [
                        _find_daemon(),
                        "status",
                        "--socket",
                        str(sock1),
                        "--token-file",
                        str(tok1),
                        "--json",
                    ],
                    text=True,
                )
            )
            self.assertTrue(st1["l2_durable"])
        finally:
            conn1.close()

        # Graceful SIGTERM flushes L1 -> durable L2 + manifest.v2.bin.
        _stop_daemon(proc1)
        self.assertTrue((l2_dir / "manifest.v2.bin").is_file())

        # Restart a brand-new daemon pointing at the same durable L2 dir.
        _, sock2, tok2 = self._spawn_daemon(
            "dur2",
            token_hex=token,
            extra_args=["--l2-dir", str(l2_dir), "--l2-durable"],
        )
        st2 = json.loads(
            subprocess.check_output(
                [
                    _find_daemon(),
                    "status",
                    "--socket",
                    str(sock2),
                    "--token-file",
                    str(tok2),
                    "--json",
                ],
                text=True,
            )
        )
        self.assertTrue(st2["l2_durable"])
        self.assertEqual(st2["metrics"]["l2_durable_recovered_chunks"], 2)

        conn2 = ShardioKVConnector(
            socket_path=sock2,
            launch_token_hex=token,
            model_id="Qwen/Qwen3-8B",
            n_layers=2,
            n_kv_heads=8,
            head_dim=128,
            chunk_tokens=16,
            slot_bytes=16384,
            preferred_codec="TurboQuant35",
        )
        try:
            conn2.register_kv_caches()
            matched, _ = conn2.get_num_new_matched_tokens(tokens[:16], 0, cache_salt=salt)
            self.assertEqual(matched, 16)
            conn2.start_load_kv(
                request_id="after-restart",
                layer_group_id=0,
                token_ids=tokens[:16],
                cache_salt=salt,
                slot_id=0,
                channel="RecurrentState",
            )
            recovered = conn2.wait_for_layer_load("after-restart", 0, slot_id=0)
            self.assertEqual(recovered, payload)
        finally:
            conn2.close()

    def test_vllm_chunked_prefill_multistep_saves_and_abort_cleanup(self) -> None:
        from types import SimpleNamespace

        token = secrets.token_hex(32)
        _, sock, _ = self._spawn_daemon("chunked_prefill", token_hex=token)

        conn = ShardioKVConnector(
            socket_path=sock,
            launch_token_hex=token,
            model_id="Qwen/Qwen3-4B",
            n_layers=2,
            n_kv_heads=4,
            head_dim=128,
            chunk_tokens=64,
            slot_bytes=16384,
            preferred_codec="TurboQuant35",
        )
        try:
            conn.register_kv_caches()
            conn._chunk_blocks = 4
            tokens = list(range(2000, 2260))  # 260 tokens -> 4 full 64-token chunks
            salt = b"chunked-tenant"

            # Step 1: vLLM chunked prefill schedules only the first 128 tokens (chunks 0..2, blocks 1..8).
            req = SimpleNamespace(request_id="req-cp-1", prompt_token_ids=tokens, cache_salt=salt)
            self.assertEqual(conn.get_num_new_matched_tokens(req, 0), (0, False))
            sched_step1 = SimpleNamespace(
                scheduled_new_reqs=[
                    SimpleNamespace(
                        req_id="req-cp-1",
                        prompt_token_ids=tokens,
                        block_ids=[list(range(1, 9))],
                        cache_salt=salt,
                        num_computed_tokens=0,
                    )
                ],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[], new_block_ids=[], num_computed_tokens=[]
                ),
                num_scheduled_tokens={"req-cp-1": 128},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
            meta1 = conn.build_connector_meta(sched_step1)
            self.assertEqual(len(meta1.requests), 1)
            self.assertEqual(meta1.requests[0].store_start_chunk, 0)
            self.assertEqual(meta1.requests[0].total_chunks, 2)
            self.assertIn("req-cp-1", conn._inflight_prefill_reqs)

            # Step 2: vLLM schedules the next 128 tokens (chunks 2..4) via scheduled_cached_reqs.
            sched_step2 = SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req-cp-1"],
                    new_block_ids=[(list(range(9, 17)),)],
                    num_computed_tokens=[128],
                ),
                num_scheduled_tokens={"req-cp-1": 132},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
            meta2 = conn.build_connector_meta(sched_step2)
            self.assertEqual(len(meta2.requests), 1)
            self.assertEqual(meta2.requests[0].load_chunks, 0)
            self.assertEqual(meta2.requests[0].store_start_chunk, 2)
            self.assertEqual(meta2.requests[0].total_chunks, 4)
            self.assertEqual(meta2.requests[0].group_block_ids[0], list(range(1, 17)))
            # Prompt fully saved -> evicted from _inflight_prefill_reqs so decode has zero overhead!
            self.assertNotIn("req-cp-1", conn._inflight_prefill_reqs)

            # Step 3 (decode): scheduled_cached_reqs emits zero transfers.
            sched_decode = SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req-cp-1"],
                    new_block_ids=[None],
                    num_computed_tokens=[260],
                ),
                num_scheduled_tokens={"req-cp-1": 1},
                finished_req_ids=set(),
                preempted_req_ids=set(),
            )
            meta3 = conn.build_connector_meta(sched_decode)
            self.assertEqual(len(meta3.requests), 0)

            # Step 4 (abort / preemption cleanup): per-request tracking dicts must not leak!
            req_abort = SimpleNamespace(request_id="req-aborted", prompt_token_ids=tokens, cache_salt=salt)
            conn.get_num_new_matched_tokens(req_abort, 0)
            self.assertIn("req-aborted", conn._req_salts)
            conn.request_finished(req_abort, [])
            self.assertNotIn("req-aborted", conn._req_salts)
            self.assertNotIn("req-aborted", conn._req_load_ranges)

            # Preempted mid-prefill request cleaned up via scheduler_output.preempted_req_ids.
            req_preempt = SimpleNamespace(request_id="req-preempt", prompt_token_ids=tokens, cache_salt=salt)
            conn.get_num_new_matched_tokens(req_preempt, 0)
            conn.build_connector_meta(
                SimpleNamespace(
                    scheduled_new_reqs=[
                        SimpleNamespace(
                            req_id="req-preempt",
                            prompt_token_ids=tokens,
                            block_ids=[list(range(1, 9))],
                            cache_salt=salt,
                            num_computed_tokens=0,
                        )
                    ],
                    scheduled_cached_reqs=SimpleNamespace(
                        req_ids=[], new_block_ids=[], num_computed_tokens=[]
                    ),
                    num_scheduled_tokens={"req-preempt": 128},
                    finished_req_ids=set(),
                    preempted_req_ids=set(),
                )
            )
            self.assertIn("req-preempt", conn._inflight_prefill_reqs)
            conn.build_connector_meta(
                SimpleNamespace(
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=SimpleNamespace(
                        req_ids=[], new_block_ids=[], num_computed_tokens=[]
                    ),
                    num_scheduled_tokens={},
                    finished_req_ids=set(),
                    preempted_req_ids={"req-preempt"},
                )
            )
            self.assertNotIn("req-preempt", conn._inflight_prefill_reqs)

            # Step 5 (same-step resume): req_id present in BOTH preempted_req_ids AND scheduled_new_reqs
            # MUST preserve its newly planned load [0, 2) and tenant salt (never drop load or revert to b"")!
            blob = bytes([(i * 19 + 3) & 0xFF for i in range(16384)])
            for end_tok in (64, 128):
                conn.save_kv_layer(
                    layer_group_id=0,
                    tensor_bytes=blob,
                    token_ids=tokens[:end_tok],
                    cache_salt=b"tenantA",
                    slot_id=0,
                    channel="AttentionKv",
                )
            conn.wait_for_save()

            req_resume = SimpleNamespace(
                request_id="req-same-step-resume",
                prompt_token_ids=tokens,
                cache_salt=b"tenantA",
            )
            self.assertEqual(conn.get_num_new_matched_tokens(req_resume, 0), (128, False))
            conn.update_state_after_alloc(req_resume, blocks=[list(range(1, 17))], num_external_tokens=128)
            meta_resume = conn.build_connector_meta(
                SimpleNamespace(
                    scheduled_new_reqs=[
                        SimpleNamespace(
                            req_id="req-same-step-resume",
                            prompt_token_ids=tokens,
                            block_ids=[list(range(1, 17))],
                            num_computed_tokens=128,
                        )
                    ],
                    scheduled_cached_reqs=SimpleNamespace(
                        req_ids=[], new_block_ids=[], num_computed_tokens=[]
                    ),
                    num_scheduled_tokens={"req-same-step-resume": 132},
                    finished_req_ids=set(),
                    preempted_req_ids={"req-same-step-resume"},
                )
            )
            self.assertEqual(len(meta_resume.requests), 1)
            tr_res = meta_resume.requests[0]
            self.assertEqual(tr_res.load_start_chunk, 0)
            self.assertEqual(tr_res.load_chunks, 2)
            self.assertEqual(tr_res.store_start_chunk, 2)
            self.assertEqual(tr_res.total_chunks, 4)
            self.assertEqual(tr_res.cache_salt, b"tenantA")

            # Step 6 (fail-closed unknown salt): NewRequestData without cache_salt attribute and
            # missing from _req_salts MUST NOT store under default b"" salt.
            meta_unknown = conn.build_connector_meta(
                SimpleNamespace(
                    scheduled_new_reqs=[
                        SimpleNamespace(
                            req_id="req-unknown-salt",
                            prompt_token_ids=tokens,
                            block_ids=[list(range(1, 17))],
                            num_computed_tokens=0,
                        )
                    ],
                    scheduled_cached_reqs=SimpleNamespace(
                        req_ids=[], new_block_ids=[], num_computed_tokens=[]
                    ),
                    num_scheduled_tokens={"req-unknown-salt": 260},
                    finished_req_ids=set(),
                    preempted_req_ids=set(),
                )
            )
            self.assertEqual(len(meta_unknown.requests), 0)
        finally:
            conn.close()

    def test_prefix_key_chaining_and_zero_copy_memfd_close(self) -> None:
        """Verify O(N) prefix digests are order/salt sensitive, v1 key parity holds, and memfd closes cleanly."""
        import hashlib
        import struct

        from shardiokv_vllm.client import (
            MemfdPool,
            compute_prefix_token_digests,
            derive_chunk_key,
            derive_chunk_key_from_prefix_digest,
        )

        m = b"\x11" * 32
        l = b"\x22" * 32
        toks_a = list(range(100, 356))  # 4 chunks of 64
        toks_b = list(toks_a)
        toks_b[10] ^= 1  # flip one token in chunk 0

        # 1. derive_chunk_key must remain bit-identical to the reference v1 wire formula
        ref = hashlib.sha256()
        ref.update(b"shardiokv:pykey:v1")
        ref.update(m)
        ref.update(l)
        ref.update(b"AttentionKv")
        ref.update(b"TurboQuant35")
        ref.update(b"\x00" * 32)
        ref.update(struct.pack("<HIQ", 3, 64, len(toks_a[:128])))
        for tid in toks_a[:128]:
            ref.update(struct.pack("<I", tid))
        ref.update(struct.pack("<Q", len(b"salt-x")))
        ref.update(b"salt-x")
        self.assertEqual(
            derive_chunk_key(
                model_digest=m,
                layout_digest=l,
                channel_kind="AttentionKv",
                codec_id="TurboQuant35",
                layer_group_id=3,
                token_ids=toks_a[:128],
                cache_salt=b"salt-x",
                chunk_token_offset=64,
            ),
            list(ref.digest()),
        )

        # 2. Chained v2 prefix digests commit to every preceding chunk & isolate salts
        da = compute_prefix_token_digests(toks_a, chunk_tokens=64)
        db = compute_prefix_token_digests(toks_b, chunk_tokens=64)
        self.assertEqual(len(da), 4)
        for ci in range(4):
            self.assertNotEqual(da[ci], db[ci])
        ka_s1 = derive_chunk_key_from_prefix_digest(
            model_digest=m,
            layout_digest=l,
            channel_kind="AttentionKv",
            codec_id="TurboQuant35",
            layer_group_id=0,
            prefix_digest=da[3],
            prefix_token_len=256,
            cache_salt=b"tenant-1",
            chunk_token_offset=192,
        )
        ka_s2 = derive_chunk_key_from_prefix_digest(
            model_digest=m,
            layout_digest=l,
            channel_kind="AttentionKv",
            codec_id="TurboQuant35",
            layer_group_id=0,
            prefix_digest=da[3],
            prefix_token_len=256,
            cache_salt=b"tenant-2",
            chunk_token_offset=192,
        )
        self.assertNotEqual(ka_s1, ka_s2)

        # 3. Zero-copy torch view over MemfdPool reads/writes directly and closes without BufferError
        pool = MemfdPool(4, 4096, name="skv_zerocopy_test")
        try:
            try:
                import torch
            except Exception:
                torch = None
            if torch is not None:
                view = pool.as_torch_u8()
                self.assertEqual(view.numel(), 16384)
                view[:16].copy_(torch.arange(16, dtype=torch.uint8))
                self.assertEqual(pool.read_slot(0)[:16], bytes(range(16)))
                del view
        finally:
            pool.close()

    def test_failed_sync_load_skips_delta_save_and_unregistered_io_falls_back(self) -> None:
        """Failed sync load must not save poisoned delta chunks; io_registered=False must stay on main client."""
        from types import SimpleNamespace
        from shardiokv_vllm.connector import ShardioKVConnectorMetadata, VllmReqTransfer

        try:
            import torch
        except Exception:
            self.skipTest("torch required")

        token = secrets.token_hex(32)
        _, sock, tok = self._spawn_daemon("poison_guard", token_hex=token)
        vcfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={
                    "socket_path": str(sock),
                    "token_file": str(tok),
                    "codec": "Passthrough",
                    "chunk_blocks": 2,
                }
            ),
            cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
            model_config=SimpleNamespace(
                model="Qwen/Qwen3-0.6B",
                dtype="bfloat16",
                hf_text_config=SimpleNamespace(
                    num_hidden_layers=2,
                    num_key_value_heads=2,
                    head_dim=64,
                    hidden_size=128,
                    num_attention_heads=2,
                ),
            ),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        )
        attn_spec = SimpleNamespace(
            block_size=16, sliding_window=None, head_size=64, num_kv_heads=2, dtype=torch.bfloat16
        )
        kcfg = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    kv_cache_spec=attn_spec,
                    layer_names=["layers.0.self_attn", "layers.1.self_attn"],
                )
            ]
        )
        conn = ShardioKVConnector(vcfg, role=KVConnectorRole.WORKER, kv_cache_config=kcfg)
        try:
            kv0 = torch.randn((2, 16, 16, 2, 64), dtype=torch.bfloat16)
            kv1 = torch.randn((2, 16, 16, 2, 64), dtype=torch.bfloat16)
            conn.register_kv_caches({"layers.0.self_attn": kv0, "layers.1.self_attn": kv1})
            self.assertFalse(conn._attn_groups[0].io_registered)

            tokens = list(range(500, 628))  # 4 chunks of 32 tokens
            salt = b"tenant-poison-check"
            # Request claims chunks 0..2 should load (will fail with cache_miss!) and 2..4 should save.
            meta = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-fail-sync-load",
                        token_ids=tokens,
                        group_block_ids=[[1, 2, 3, 4, 5, 6, 7, 8]],
                        cache_salt=salt,
                        load_start_chunk=0,
                        load_chunks=2,
                        store_start_chunk=2,
                        total_chunks=4,
                        is_async_load=False,
                    )
                ]
            )
            conn._connector_metadata = meta
            conn.start_load_kv(forward_context=None)
            self.assertEqual(conn.get_block_ids_with_load_errors(), {1, 2, 3, 4})
            conn.save_kv_layer("layers.0.self_attn", kv0)
            conn.save_kv_layer("layers.1.self_attn", kv1)
            conn.wait_for_save()

            # None of chunks 0..4 may have been persisted (delta chunks 2..3 must NOT poison cache).
            keys_l0 = conn._chunk_keys_for_request(tokens, salt, layer_group_id=0, max_chunks=4, grp=conn._attn_groups[0])
            self.assertEqual(conn.client.batch_exists(keys_l0), [False, False, False, False])

            # Now save a healthy request cleanly and verify multi-layer load works with io_registered=False.
            conn._connector_metadata = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-clean-save",
                        token_ids=tokens,
                        group_block_ids=[[1, 2, 3, 4, 5, 6, 7, 8]],
                        cache_salt=salt,
                        load_start_chunk=0,
                        load_chunks=0,
                        store_start_chunk=0,
                        total_chunks=4,
                        is_async_load=False,
                    )
                ]
            )
            conn.save_kv_layer("layers.0.self_attn", kv0)
            conn.save_kv_layer("layers.1.self_attn", kv1)
            conn.wait_for_save()
            self.assertEqual(conn.client.batch_exists(keys_l0), [True, True, True, True])

            dst0 = torch.zeros_like(kv0)
            dst1 = torch.zeros_like(kv1)
            conn._registered_kv_caches = {"layers.0.self_attn": dst0, "layers.1.self_attn": dst1}
            conn._connector_metadata = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="req-clean-load",
                        token_ids=tokens,
                        group_block_ids=[[1, 2, 3, 4, 5, 6, 7, 8]],
                        cache_salt=salt,
                        load_start_chunk=0,
                        load_chunks=4,
                        store_start_chunk=4,
                        total_chunks=4,
                        is_async_load=False,
                    )
                ]
            )
            conn.start_load_kv(forward_context=None)
            self.assertEqual(conn.get_block_ids_with_load_errors(), set())
            self.assertTrue(torch.equal(dst0[:, 1:9], kv0[:, 1:9]))
            self.assertTrue(torch.equal(dst1[:, 1:9], kv1[:, 1:9]))
        finally:
            conn.close()

    def test_hex_key_batch_parity_legacy_fallback_and_bank_event_guards(self) -> None:
        """Hex batched keys match legacy byte-array keys, legacy daemons fall back cleanly,
        and wait_for_save / unregister synchronize copy & load events without racing memfd."""
        from shardiokv_vllm.client import (
            compute_prefix_token_digests,
            derive_chunk_key_from_prefix_digest,
            derive_chunk_key_hex_from_prefix_digest,
            derive_chunk_keys_hex_batch,
        )

        tokens = list(range(100, 100 + 256))
        digests = compute_prefix_token_digests(tokens, 64, max_chunks=4)
        md = b"\x33" * 32
        ld = b"\x44" * 32
        salt = b"tenant-hex-parity"
        hex_keys = derive_chunk_keys_hex_batch(
            model_digest=md,
            layout_digest=ld,
            layer_group_id=7,
            prefix_digests=digests,
            chunk_tokens=64,
            cache_salt=salt,
            channel_for_index=lambda i: "SinkTailVerbatim" if i == 0 else "AttentionKv",
            preferred_codec="Fp8E4m3",
        )
        for ci, hk in enumerate(hex_keys):
            ch = "SinkTailVerbatim" if ci == 0 else "AttentionKv"
            codec = "Passthrough" if ch != "AttentionKv" else "Fp8E4m3"
            ref = derive_chunk_key_from_prefix_digest(
                model_digest=md,
                layout_digest=ld,
                channel_kind=ch,
                codec_id=codec,
                layer_group_id=7,
                prefix_digest=digests[ci],
                prefix_token_len=(ci + 1) * 64,
                cache_salt=salt,
                chunk_token_offset=ci * 64,
            )
            self.assertEqual(list(bytes.fromhex(hk)), ref)
            self.assertEqual(
                derive_chunk_key_hex_from_prefix_digest(
                    model_digest=md,
                    layout_digest=ld,
                    channel_kind=ch,
                    codec_id=codec,
                    layer_group_id=7,
                    prefix_digest=digests[ci],
                    prefix_token_len=(ci + 1) * 64,
                    cache_salt=salt,
                    chunk_token_offset=ci * 64,
                ),
                hk,
            )

        # Verify HelloAck advertises hex_keys=True, legacy [u8; 32] and hex wire saves/exists
        # interoperate cleanly (even without torch installed), and wait_for_save drains pending
        # async submissions before a synchronous purge so revoked entries cannot be resurrected.
        import importlib.util
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from shardiokv_vllm.client import MemfdPool, ShardioKvClient

        token = secrets.token_hex(32)
        _proc, sock, _tok = self._spawn_daemon("hex-fallback", token_hex=token)
        raw_cli = ShardioKvClient(sock, token)
        pool = MemfdPool(4, 16384)
        try:
            ack = raw_cli.hello(
                engine_id="hex-wire-test",
                layout={
                    "engine_kind": "vllm",
                    "dtype": "bf16",
                    "layout_tag": "NHD",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": 128,
                    "n_kv_heads": 8,
                },
                preferred_codec="Passthrough",
            )
            self.assertTrue(ack.get("hex_keys"))
            self.assertTrue(raw_cli.supports_hex_keys)
            raw_cli.register_memfd_pool(1, pool)
            pool.write_slot(0, b"\x5a" * 16384)
            # Save chunk 0 via legacy [u8; 32] array and chunk 1 via 64-char hex string.
            op0 = raw_cli.start_save(
                [
                    {
                        "key": list(bytes.fromhex(hex_keys[0])),
                        "channel": "SinkTailVerbatim",
                        "pool_id": 1,
                        "slot_ids": [0],
                        "layer_group_id": 7,
                        "rope_offset": 0,
                        "cache_salt": list(salt),
                        "model_digest": list(md),
                    }
                ]
            )
            op1 = raw_cli.start_save(
                [
                    {
                        "key": hex_keys[1],
                        "channel": "AttentionKv",
                        "pool_id": 1,
                        "slot_ids": [0],
                        "layer_group_id": 7,
                        "rope_offset": 64,
                        "cache_salt": list(salt),
                        "model_digest": md.hex(),
                    }
                ]
            )
            raw_cli.wait_save(op0)
            raw_cli.wait_save(op1)
            self.assertEqual(
                raw_cli.batch_exists([hex_keys[0], list(bytes.fromhex(hex_keys[1]))]),
                [True, True],
            )
            raw_cli.purge_salt(salt)
            self.assertEqual(raw_cli.batch_exists([hex_keys[0], hex_keys[1]]), [False, False])
        finally:
            try:
                raw_cli.unregister_pool(1)
            except Exception:
                pass
            pool.close()
            raw_cli.close()

        conn = ShardioKVConnector(
            socket_path=sock,
            launch_token_hex=token,
            model_id="test/hex-fallback",
            n_layers=2,
            n_kv_heads=2,
            head_dim=8,
            dtype="uint8",
            chunk_tokens=32,
            slot_bytes=2 * 16 * 2 * 8,
            pool_slots=32,
            preferred_codec="Passthrough",
        )
        try:
            self.assertTrue(conn.client.supports_hex_keys)
            from shardiokv_vllm.connector import (
                AttnGroupSpec,
                ShardioKVConnectorMetadata,
                VllmReqTransfer,
            )

            conn._standalone = False
            conn._chunk_blocks = 2
            conn._attn_block_size = 16
            conn._attn_groups = [
                AttnGroupSpec(
                    group_id=0,
                    block_size=16,
                    layer_names=[f"layers.{i}.self_attn" for i in range(6)],
                    kv_dtype="uint8",
                    n_kv_heads=2,
                    head_dim=8,
                    slot_bytes=2 * 16 * 2 * 8,
                    pool_id=1,
                    chunk_blocks=2,
                    use_compressed=False,
                )
            ]
            conn._primary_attn_group = conn._attn_groups[0]
            conn._layer_to_group = {
                ln: conn._attn_groups[0] for ln in conn._attn_groups[0].layer_names
            }

            # Regression test for purge-resurrection safety: block a pending async StartSave on
            # a 6-layer (> num_banks) group, verify wait_for_save() drains it before returning so
            # a subsequent purge_salt permanently deletes the chunk.
            conn.register_kv_caches(None)
            grp = conn._attn_groups[0]
            assert grp.pool is not None
            grp.pool.write_slot(0, b"\x7c" * grp.pool.slot_bytes)
            gate = threading.Event()
            bg_exec = ThreadPoolExecutor(max_workers=1)
            purge_key = hex_keys[2]

            def _delayed_save() -> int:
                gate.wait(timeout=5.0)
                return conn.client.start_save(
                    [
                        {
                            "key": purge_key,
                            "channel": "AttentionKv",
                            "pool_id": grp.pool_id,
                            "slot_ids": [0],
                            "layer_group_id": 0,
                            "rope_offset": 0,
                            "cache_salt": list(salt),
                            "model_digest": md.hex(),
                        }
                    ]
                )

            grp.bank_futures = [bg_exec.submit(_delayed_save)]
            wait_done = threading.Event()

            def _run_wait() -> None:
                conn.wait_for_save()
                wait_done.set()

            waiter = threading.Thread(target=_run_wait)
            waiter.start()
            # wait_for_save() MUST still be blocked while _delayed_save hasn't submitted yet.
            self.assertFalse(wait_done.wait(timeout=0.1))
            gate.set()
            waiter.join(timeout=5.0)
            self.assertTrue(wait_done.is_set())
            bg_exec.shutdown(wait=True)
            self.assertEqual(conn.client.batch_exists([purge_key]), [True])
            conn.client.purge_salt(salt)
            self.assertEqual(conn.client.batch_exists([purge_key]), [False])

            # Verify unregister_kv_caches drains pending bank_load_events before closing pools.
            synced: List[str] = []

            class _FakeEvent:
                def __init__(self, name: str) -> None:
                    self.name = name

                def synchronize(self) -> None:
                    synced.append(self.name)

            grp.bank_load_events = [_FakeEvent("load-b0")]
            conn.unregister_kv_caches()
            self.assertEqual(synced, ["load-b0"])

            if importlib.util.find_spec("torch") is not None:
                import torch

                conn._attn_groups[0].layer_names = ["layers.0.self_attn"]
                conn._layer_to_group = {"layers.0.self_attn": conn._attn_groups[0]}
                kv0 = torch.randint(0, 250, (2, 10, 16, 2, 8), dtype=torch.uint8)
                conn.register_kv_caches({"layers.0.self_attn": kv0})

                # Simulate an older v0.6.0 daemon by disabling hex_keys negotiation.
                conn.client.supports_hex_keys = False
                conn._connector_metadata = ShardioKVConnectorMetadata(
                    requests=[
                        VllmReqTransfer(
                            req_id="req-legacy-save",
                            token_ids=tokens[:128],
                            group_block_ids=[[1, 2, 3, 4, 5, 6, 7, 8]],
                            cache_salt=salt,
                            load_start_chunk=0,
                            load_chunks=0,
                            store_start_chunk=0,
                            total_chunks=4,
                            is_async_load=False,
                        )
                    ]
                )
                conn.save_kv_layer("layers.0.self_attn", kv0)
                conn.wait_for_save()

                # Re-enable hex keys and load the exact same chunks saved via legacy arrays!
                conn.client.supports_hex_keys = True
                dst0 = torch.zeros_like(kv0)
                conn._registered_kv_caches = {"layers.0.self_attn": dst0}
                conn._connector_metadata = ShardioKVConnectorMetadata(
                    requests=[
                        VllmReqTransfer(
                            req_id="req-hex-load",
                            token_ids=tokens[:128],
                            group_block_ids=[[1, 2, 3, 4, 5, 6, 7, 8]],
                            cache_salt=salt,
                            load_start_chunk=0,
                            load_chunks=4,
                            store_start_chunk=4,
                            total_chunks=4,
                            is_async_load=False,
                        )
                    ]
                )
                conn.start_load_kv(forward_context=None)
                self.assertTrue(torch.equal(dst0[:, 1:9], kv0[:, 1:9]))
        finally:
            conn.shutdown()


if __name__ == "__main__":
    unittest.main()
