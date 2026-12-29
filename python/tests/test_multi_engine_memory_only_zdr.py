"""Zero-torch E2E tests for `--retention memory-only` (ADR 0059 A3 ZDR mode)."""

from __future__ import annotations

import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest

from shardiokv_vllm.client import (
    MemfdPool,
    ShardioKvClient,
    derive_chunk_key,
)
from shardiokv_vllm.connector import AttnGroupSpec, ShardioKVConnector


def _find_daemon_bin() -> Path:
    env_bin = os.environ.get("SHARDIOKV_DAEMON_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    repo = Path(__file__).resolve().parents[2]
    for rel in ("target/release/shardiokv", "target/debug/shardiokv"):
        cand = repo / rel
        if cand.is_file():
            return cand
    raise unittest.SkipTest("shardiokv binary not built")


def _wait_for_socket(path: Path, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.02)
    raise TimeoutError(f"daemon socket did not appear at {path}")


def _make_stub_connector(retention_mode: str, *, exists_return: bool = True) -> ShardioKVConnector:
    conn = ShardioKVConnector.__new__(ShardioKVConnector)
    conn._standalone = True
    conn._block_size = 16
    conn._chunk_blocks = 2
    conn.chunk_tokens = 32
    conn._attn_group_id = 0
    conn._is_multi_group = False
    conn._probe_layer_id = 0
    conn._probe_group = AttnGroupSpec(
        group_id=0,
        block_size=16,
        layer_names=["layer.0"],
        sliding_window=None,
    )
    conn._attn_groups = [conn._probe_group]
    conn._primary_attn_group = conn._probe_group
    conn._mamba_groups = []
    conn._indexer_layer_names = []
    conn._registered_kv_caches = {}
    conn._layer_name_to_id = {"layer.0": 0}
    conn.pp_size = 1
    conn.pp_rank = 0
    conn.preferred_codec = "Passthrough"
    conn._probe_rank_specs = [(0, 0, b"\x01" * 32)]
    conn._pp_stage_layers = {0: [0]}
    conn.model_digest = b"\x02" * 32
    conn.layout_digest = b"\x01" * 32
    conn.calib_digest = b"\x00" * 32
    conn._sink_chunks = 1
    conn._req_salts = {}
    conn._req_load_ranges = {}
    conn._requests_need_load = {}
    conn._requests_skip_store = set()
    conn._async_pending_loads = {}
    conn._async_loaded_chunks = {}
    conn._inflight_prefill_reqs = {}
    conn._failed_load_reqs = set()
    conn._max_tracked_reqs = 256
    conn._probe_calls = 0

    class _FakeClient:
        supports_hex_keys = True

        def __init__(self) -> None:
            self.retention_mode = retention_mode

        def batch_exists(self, keys):
            conn._probe_calls += 1
            return [exists_return] * len(keys)

    conn.client = _FakeClient()
    return conn


class MemoryOnlyZdrTests(unittest.TestCase):
    def test_cli_negative_guards(self) -> None:
        daemon_bin = _find_daemon_bin()
        with tempfile.TemporaryDirectory(prefix="skv_memonly_cli_") as tmp:
            tok = Path(tmp) / "launch.token"
            tok.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
            os.chmod(tok, 0o600)
            sock = Path(tmp) / "s.sock"

            # --max-ttl-secs out of bounds -> exit 2
            res = subprocess.run(
                [str(daemon_bin), "serve", "--retention", "memory-only", "--max-ttl-secs", "10"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2, res.stderr)

            # --allow-swap without memory-only -> exit 2
            res = subprocess.run(
                [
                    str(daemon_bin),
                    "serve",
                    "--socket",
                    str(sock),
                    "--token-file",
                    str(tok),
                    "--allow-swap",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2, res.stderr)

            # memory-only + --l2-dir -> refused
            res = subprocess.run(
                [
                    str(daemon_bin),
                    "serve",
                    "--socket",
                    str(sock),
                    "--token-file",
                    str(tok),
                    "--retention",
                    "memory-only",
                    "--allow-swap",
                    "--l2-dir",
                    str(Path(tmp) / "l2"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("forbids L2", res.stderr)

            # memory-only + --peer -> refused
            res = subprocess.run(
                [
                    str(daemon_bin),
                    "serve",
                    "--socket",
                    str(sock),
                    "--token-file",
                    str(tok),
                    "--retention",
                    "memory-only",
                    "--allow-swap",
                    "--peer",
                    "127.0.0.1:19850",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("forbids peer", res.stderr)

            # `shardiokv run --attach --retention memory-only` -> exit 2
            res = subprocess.run(
                [
                    str(daemon_bin),
                    "run",
                    "--attach",
                    "--retention",
                    "memory-only",
                    "--",
                    "vllm",
                    "serve",
                    "org/model",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2, res.stderr)

            # `shardiokv run --retention memory-only --sparse` -> exit 2
            res = subprocess.run(
                [
                    str(daemon_bin),
                    "run",
                    "--retention",
                    "memory-only",
                    "--sparse",
                    "--",
                    "vllm",
                    "serve",
                    "org/model",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2, res.stderr)

            # `shardiokv run --retention memory-only` refuses file-backed llama.cpp / TensorFold,
            # explicit --slot-save-path, child --prompt-cache-disk, --l2-dir, and --peer (even on --dry-run).
            for bad_args in [
                ["--retention", "memory-only", "--dry-run", "--", "llama-server", "-m", "m.gguf"],
                ["--retention", "memory-only", "--dry-run", "--", "tensorfold", "serve", "m"],
                [
                    "--retention",
                    "memory-only",
                    "--slot-save-path",
                    str(Path(tmp) / "slots"),
                    "--dry-run",
                    "--",
                    "vllm",
                    "serve",
                    "org/model",
                ],
                [
                    "--retention",
                    "memory-only",
                    "--dry-run",
                    "--",
                    "vllm",
                    "serve",
                    "org/model",
                    "--prompt-cache-disk",
                    "/tmp/cache",
                ],
                [
                    "--retention",
                    "memory-only",
                    "--l2-dir",
                    str(Path(tmp) / "l2"),
                    "--dry-run",
                    "--",
                    "vllm",
                    "serve",
                    "org/model",
                ],
                [
                    "--retention",
                    "memory-only",
                    "--peer",
                    "127.0.0.1:19850",
                    "--dry-run",
                    "--",
                    "vllm",
                    "serve",
                    "org/model",
                ],
            ]:
                res = subprocess.run(
                    [str(daemon_bin), "run", *bad_args],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 2, f"expected exit 2 for {bad_args}, got {res.stderr}")

    def test_live_daemon_memory_only_hello_and_empty_salt_refusal(self) -> None:
        daemon_bin = _find_daemon_bin()
        with tempfile.TemporaryDirectory(prefix="skv_memonly_live_") as tmp:
            tok_hex = secrets.token_hex(32)
            tok = Path(tmp) / "launch.token"
            tok.write_text(tok_hex + "\n", encoding="utf-8")
            os.chmod(tok, 0o600)
            sock = Path(tmp) / "s.sock"

            proc = subprocess.Popen(
                [
                    str(daemon_bin),
                    "serve",
                    "--socket",
                    str(sock),
                    "--token-file",
                    str(tok),
                    "--l1-mib",
                    "16",
                    "--codec",
                    "passthrough",
                    "--retention",
                    "memory-only",
                    "--max-ttl-secs",
                    "120",
                    "--allow-swap",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                _wait_for_socket(sock)
                client = ShardioKvClient(sock, tok_hex)
                try:
                    layout = {
                        "engine_kind": "vllm",
                        "dtype": "bf16",
                        "layout_tag": "test",
                        "tp_size": 1,
                        "kv_rank": 0,
                        "head_dim": 128,
                        "n_kv_heads": 8,
                    }
                    ack = client.hello(
                        engine_id="vllm-zdr-test",
                        layout=layout,
                        preferred_codec="Passthrough",
                    )
                    self.assertEqual(ack.get("retention"), "memory_only")
                    self.assertEqual(ack.get("max_ttl_secs"), 120)
                    self.assertFalse(ack.get("l2_enabled"))
                    self.assertFalse(ack.get("l2_durable"))
                    self.assertEqual(client.retention_mode, "memory_only")
                    self.assertEqual(client.max_ttl_secs, 120)

                    pool = MemfdPool(num_slots=2, slot_bytes=16384)
                    try:
                        client.register_memfd_pool(1, pool)
                        pool.write_slot(0, b"\x5a" * 16384)
                        md = b"\x11" * 32
                        ld = b"\x22" * 32

                        # Empty salt is refused synchronously by the daemon.
                        empty_key = derive_chunk_key(
                            model_digest=md,
                            layout_digest=ld,
                            channel_kind="AttentionKv",
                            codec_id="Passthrough",
                            layer_group_id=0,
                            token_ids=[1, 2, 3, 4],
                            cache_salt=b"",
                        )
                        with self.assertRaisesRegex(RuntimeError, "empty_salt_forbidden"):
                            client.start_save(
                                [
                                    {
                                        "key": empty_key,
                                        "channel": "AttentionKv",
                                        "layer_group_id": 0,
                                        "rope_offset": 0,
                                        "pool_id": 1,
                                        "slot_ids": [0],
                                        "cache_salt": [],
                                        "model_digest": list(md),
                                    }
                                ]
                            )

                        # Non-empty salt saves and hits cleanly.
                        salted_key = derive_chunk_key(
                            model_digest=md,
                            layout_digest=ld,
                            channel_kind="AttentionKv",
                            codec_id="Passthrough",
                            layer_group_id=0,
                            token_ids=[1, 2, 3, 4],
                            cache_salt=b"tenant-alpha",
                        )
                        op_id = client.start_save(
                            [
                                {
                                    "key": salted_key,
                                    "channel": "AttentionKv",
                                    "layer_group_id": 0,
                                    "rope_offset": 0,
                                    "pool_id": 1,
                                    "slot_ids": [0],
                                    "cache_salt": list(b"tenant-alpha"),
                                    "model_digest": list(md),
                                }
                            ]
                        )
                        client.wait_save(op_id)
                        self.assertEqual(client.batch_exists([salted_key]), [True])
                    finally:
                        pool.close()
                finally:
                    client.close()
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

    def test_connector_bypasses_empty_salt_under_memory_only(self) -> None:
        conn = _make_stub_connector("memory_only", exists_return=True)
        tokens = list(range(65))  # 2 full 32-token chunks + 1 tail token

        # Unsalted request: never probes daemon and never emits a store transfer.
        unsalted_req = SimpleNamespace(request_id="req-unsalted", prompt_token_ids=tokens, cache_salt=None)
        matched, is_async = conn.get_num_new_matched_tokens(unsalted_req, 0)
        self.assertEqual((matched, is_async), (0, False))
        self.assertEqual(conn._probe_calls, 0)

        sched_out_unsalted = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="req-unsalted",
                    prompt_token_ids=tokens,
                    block_ids=[[0, 1, 2, 3]],
                    num_computed_tokens=0,
                )
            ],
            finished_req_ids=[],
            preempted_req_ids=[],
            num_scheduled_tokens={"req-unsalted": 65},
        )
        meta_unsalted = conn.build_connector_meta(sched_out_unsalted)
        self.assertEqual(meta_unsalted.requests, [])

        # Salted request: probes daemon and emits transfer with the tenant salt.
        salted_req = SimpleNamespace(
            request_id="req-salted",
            prompt_token_ids=tokens,
            cache_salt="tenant-zdr",
        )
        matched_s, _ = conn.get_num_new_matched_tokens(salted_req, 0)
        self.assertEqual(matched_s, 64)
        self.assertGreater(conn._probe_calls, 0)

        sched_out_salted = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="req-salted",
                    prompt_token_ids=tokens,
                    block_ids=[[0, 1, 2, 3]],
                    num_computed_tokens=0,
                )
            ],
            finished_req_ids=[],
            preempted_req_ids=[],
            num_scheduled_tokens={"req-salted": 65},
        )
        meta_salted = conn.build_connector_meta(sched_out_salted)
        self.assertEqual(len(meta_salted.requests), 1)
        self.assertEqual(meta_salted.requests[0].cache_salt, b"tenant-zdr")


if __name__ == "__main__":
    unittest.main()
