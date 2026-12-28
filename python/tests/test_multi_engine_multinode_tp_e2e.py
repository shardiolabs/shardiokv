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
            self.assertEqual(reader.get_block_ids_with_load_errors(), {11, 12})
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


if __name__ == "__main__":
    unittest.main()
