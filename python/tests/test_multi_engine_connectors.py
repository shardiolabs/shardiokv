"""End-to-end stdlib integration tests for TensorRT-LLM, llama.cpp, TensorFold, and MLX connectors.

Spawns a real `shardiokv-daemon` binary over UDS + memfd (zero PyTorch/CUDA/engine install
required) and validates every connector's save, prefix-match, load, salt isolation, and purge.
"""

from __future__ import annotations

import os
import secrets
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from shardiokv_llamacpp import ShardioLlamaCppBridge
from shardiokv_mlx import ShardioMlxCache
from shardiokv_tensorfold import ShardioTensorFoldBridge
from shardiokv_trtllm import (
    ShardioTrtLlmConfig,
    ShardioTrtLlmScheduler,
    ShardioTrtLlmWorker,
)


def _find_daemon() -> str:
    env = os.environ.get("SHARDIOKV_DAEMON_BIN")
    if env and os.path.isfile(env):
        return env
    repo = Path(__file__).resolve().parents[2]
    for cand in (
        repo / "target-ci" / "release" / "shardiokv",
        repo / "target" / "release" / "shardiokv",
        repo / "target" / "debug" / "shardiokv",
        repo / "target-ci" / "release" / "shardiokv-daemon",
        repo / "target" / "release" / "shardiokv-daemon",
    ):
        if cand.is_file():
            return str(cand)
    found = shutil.which("shardiokv") or shutil.which("shardiokv-daemon")
    if found:
        return found
    raise RuntimeError("shardiokv-daemon binary not found; set SHARDIOKV_DAEMON_BIN")


class _MockKvTensor:
    """Pure-Python stand-in for TensorRT-LLM `[num_blocks, num_layers, bytes]` KV pool."""

    def __init__(self, num_blocks: int, num_layers: int, slot_bytes: int) -> None:
        self.shape = (num_blocks, num_layers, slot_bytes)
        self.ndim = 3
        self.is_cuda = False
        self._buf = [
            [bytearray(slot_bytes) for _ in range(num_layers)]
            for _ in range(num_blocks)
        ]

    def __getitem__(self, idx):
        b, l = idx
        return memoryview(self._buf[b][l])


class _FakeReq:
    def __init__(self, token_ids, cache_salt=b""):
        self.prompt_token_ids = list(token_ids)
        self.cache_salt = cache_salt


class MultiEngineConnectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="skv_multi_"))
        self.sock = self.tmp / "d.sock"
        self.tok = self.tmp / "launch.token"
        self.tok.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
        os.chmod(self.tok, 0o600)
        self.proc = subprocess.Popen(
            [
                _find_daemon(),
                "--socket",
                str(self.sock),
                "--token-file",
                str(self.tok),
                "--l1-mib",
                "128",
                "--codec",
                "turboquant35",
                "--head-dim",
                "64",
                "--n-kv-heads",
                "2",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.time() + 10.0
        while not self.sock.exists():
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"daemon exited early: {err}")
            if time.time() > deadline:
                raise TimeoutError("shardiokv-daemon did not bind socket")
            time.sleep(0.02)

    def tearDown(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.proc.stderr:
            self.proc.stderr.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_trtllm_scheduler_and_worker_roundtrip_and_salt_isolation(self) -> None:
        cfg = ShardioTrtLlmConfig(
            socket_path=str(self.sock),
            token_file=str(self.tok),
            model_id="llama-3.1-8b-trtllm",
            codec="TurboQuant35",
            block_size=16,
            head_dim=64,
            n_kv_heads=2,
            dtype="bf16",
        )
        sched = ShardioTrtLlmScheduler(config=cfg)
        worker = ShardioTrtLlmWorker(config=cfg)
        try:
            # 2 layers, 4 blocks, each slot = 2 (K+V) * 16 tok * 2 heads * 64 dim * 2B = 8192 bytes
            slot_bytes = 2 * 16 * 2 * 64 * 2
            kv_src = _MockKvTensor(4, 2, slot_bytes)
            for b in range(2):
                for l in range(2):
                    # Valid BF16-encoded pattern (non-NaN exponent 0x3F80 = 1.0)
                    kv_src._buf[b][l][:] = struct.pack("<H", 0x3F80 + ((b + l) % 7)) * (slot_bytes // 2)
            worker.register_kv_caches(kv_src)

            tokens = list(range(100, 132))  # 2 full blocks of 16 tokens
            matched0, _ = sched.get_num_new_matched_tokens(_FakeReq(tokens, b"tenant-A"), 0)
            self.assertEqual(matched0, 0)

            sched.register_request_blocks(
                request_id="req-1",
                token_ids=tokens,
                block_ids=[0, 1],
                num_layers=2,
                save_from_block=0,
                cache_salt=b"tenant-A",
            )
            meta = sched.build_connector_meta()
            worker.bind_connector_metadata(meta)
            self.assertEqual(worker.save_kv_layer(0), 2)
            self.assertEqual(worker.save_kv_layer(1), 2)

            # Same tenant hits all 32 tokens; other tenant sees 0!
            matched_a, _ = sched.get_num_new_matched_tokens(_FakeReq(tokens, b"tenant-A"), 0)
            matched_b, _ = sched.get_num_new_matched_tokens(_FakeReq(tokens, b"tenant-B"), 0)
            self.assertEqual(matched_a, 32)
            self.assertEqual(matched_b, 0)

            # Load into clean blocks [2, 3]
            sched.register_request_blocks(
                request_id="req-2",
                token_ids=tokens,
                block_ids=[2, 3],
                num_layers=2,
                load_block_count=2,
                save_from_block=2,
                cache_salt=b"tenant-A",
            )
            worker.bind_connector_metadata(sched.build_connector_meta())
            self.assertEqual(worker.start_load_kv(), 4)
            # Non-zero reconstructed BF16 bytes written into block 2 layer 0
            self.assertNotEqual(bytes(kv_src._buf[2][0]), bytes(slot_bytes))

            removed, _ = worker.purge_salt(b"tenant-A")
            self.assertGreaterEqual(removed, 4)
            matched_after, _ = sched.get_num_new_matched_tokens(_FakeReq(tokens, b"tenant-A"), 0)
            self.assertEqual(matched_after, 0)
        finally:
            worker.close()
            sched.close()

    def test_llamacpp_bridge_blob_roundtrip_and_salt_isolation(self) -> None:
        slot_dir = self.tmp / "llama_slots"
        slot_dir.mkdir()
        bridge = ShardioLlamaCppBridge(
            llama_url="http://127.0.0.1:1",
            slot_save_path=slot_dir,
            socket_path=self.sock,
            token_file=self.tok,
            model_id="qwen3-0.6b-gguf",
        )
        src = slot_dir / "slot0.bin"
        payload = b"LLAMACPP_SLOT_HEADER" + os.urandom(250_000)
        src.write_bytes(payload)

        stored = bridge.save_blob_file("prefix-sys-v1", src, cache_salt=b"user-1")
        self.assertEqual(stored, len(payload))

        # Wrong salt misses
        dst_miss = slot_dir / "miss.bin"
        self.assertIsNone(bridge.load_blob_file("prefix-sys-v1", dst_miss, cache_salt=b"user-2"))
        self.assertFalse(dst_miss.exists())

        # Right salt restores bit-for-bit exact
        dst_hit = slot_dir / "hit.bin"
        got = bridge.load_blob_file("prefix-sys-v1", dst_hit, cache_salt=b"user-1")
        self.assertEqual(got, len(payload))
        self.assertEqual(dst_hit.read_bytes(), payload)

        removed, _ = bridge.purge_salt(b"user-1")
        self.assertGreaterEqual(removed, 2)
        self.assertIsNone(bridge.load_blob_file("prefix-sys-v1", dst_miss, cache_salt=b"user-1"))

    def test_tensorfold_bridge_sync_hydrate_and_purge(self) -> None:
        tf_dir = self.tmp / "tf_prompt_cache"
        tf_dir.mkdir()
        f1 = tf_dir / "prefix_a.tfcache"
        f2 = tf_dir / "nested" / "prefix_b.tfcache"
        f2.parent.mkdir()
        p1 = b"TF_NATIVE_CACHE_V1" + os.urandom(64_000)
        p2 = b"TF_HYBRID_STATE_V1" + os.urandom(32_000)
        f1.write_bytes(p1)
        f2.write_bytes(p2)

        bridge = ShardioTensorFoldBridge(
            prompt_cache_dir=tf_dir,
            socket_path=self.sock,
            token_file=self.tok,
            model_id="qwen3-0.6b-bf16",
        )
        res = bridge.sync_to_daemon(cache_salt=b"tf-salt-1")
        self.assertEqual(res["files_synced"], 2)
        self.assertEqual(res["bytes_synced"], len(p1) + len(p2))

        # Wipe local disk cache, hydrate into clean dir, verify byte-exact integrity
        shutil.rmtree(tf_dir)
        hyd_miss = bridge.hydrate_from_daemon(res["entries"], cache_salt=b"tf-salt-other")
        self.assertEqual(hyd_miss["files_restored"], 0)

        hyd = bridge.hydrate_from_daemon(res["entries"], cache_salt=b"tf-salt-1")
        self.assertEqual(hyd["files_restored"], 2)
        self.assertEqual((tf_dir / "prefix_a.tfcache").read_bytes(), p1)
        self.assertEqual((tf_dir / "nested" / "prefix_b.tfcache").read_bytes(), p2)

        removed, _ = bridge.purge_salt(b"tf-salt-1", clear_local_dir=True)
        self.assertGreaterEqual(removed, 4)
        self.assertFalse((tf_dir / "prefix_a.tfcache").exists())

    def test_mlx_hybrid_attention_and_recurrent_roundtrip(self) -> None:
        cache = ShardioMlxCache(
            socket_path=self.sock,
            token_file=self.tok,
            model_id="qwen3.5-27b-mlx-4bit",
            codec="TurboQuant35",
            head_dim=64,
            n_kv_heads=2,
        )
        try:
            attn_bytes = struct.pack("<H", 0x3F80) * 4096  # 8192B BF16 attention KV
            ssm_bytes = b"EXACT_GDN_STATE_BYTES_" + os.urandom(1024)
            tokens = [1, 2, 3, 4, 5, 6, 7, 8]
            raw, comp = cache.save_layers(
                token_ids=tokens,
                layers=[
                    (0, "AttentionKv", attn_bytes),
                    (1, "RecurrentState", ssm_bytes),
                ],
                cache_salt=b"mac-session-1",
            )
            self.assertEqual(raw, len(attn_bytes) + len(ssm_bytes))
            self.assertLess(comp, raw)  # Attention layer compressed!

            # Wrong salt misses
            self.assertIsNone(
                cache.load_layers(
                    token_ids=tokens,
                    layer_specs=[(0, "AttentionKv", len(attn_bytes)), (1, "RecurrentState", len(ssm_bytes))],
                    cache_salt=b"mac-session-2",
                )
            )
            # Right salt returns exact bit-identical recurrent state + reconstructed attention KV
            loaded = cache.load_layers(
                token_ids=tokens,
                layer_specs=[(0, "AttentionKv", len(attn_bytes)), (1, "RecurrentState", len(ssm_bytes))],
                cache_salt=b"mac-session-1",
            )
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded[1], ssm_bytes)  # Enforced lossless!
            self.assertEqual(len(loaded[0]), len(attn_bytes))
        finally:
            cache.close()

    def test_unified_cli_status_and_purge(self) -> None:
        import json as _json

        cli = _find_daemon()
        st_out = subprocess.check_output(
            [cli, "status", "--socket", str(self.sock), "--token-file", str(self.tok), "--json"],
            text=True,
        )
        parsed = _json.loads(st_out)
        self.assertEqual(parsed["active_codec"], "TurboQuant35")
        self.assertIn("l1_capacity_bytes", parsed["metrics"])

        purge_out = subprocess.check_output(
            [cli, "purge", "--socket", str(self.sock), "--token-file", str(self.tok), "--all", "--json"],
            text=True,
        )
        pjson = _json.loads(purge_out)
        self.assertEqual(pjson["status"], "purged")


if __name__ == "__main__":
    unittest.main()
