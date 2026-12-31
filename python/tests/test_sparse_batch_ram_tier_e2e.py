"""E2E tests for Slice 3 sparse upgrades: L1-RAM-first tier, SparseQueryBlocksBatch, cross-layer hints, and zero-cat LSE."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

try:
    import torch

    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _find_daemon_bin() -> Path | None:
    root = Path(__file__).resolve().parents[2]
    for profile in ("debug", "release"):
        cand = root / "target" / profile / "shardiokv"
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for sparse E2E test")
class TestSparseBatchRamTierAndHints(unittest.TestCase):
    def _start_daemon(
        self,
        tmp_dir: Path,
        *,
        sparse_ram_mib: int,
        codec: str = "fp8",
        l2_dir: Path | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[subprocess.Popen, Path, str]:
        bin_path = _find_daemon_bin()
        if bin_path is None:
            self.skipTest("shardiokv binary not built")
        sock = tmp_dir / "s.sock"
        tok_file = tmp_dir / "launch.token"
        tok_hex = "ab" * 32
        tok_file.write_text(tok_hex, encoding="utf-8")
        os.chmod(tok_file, 0o600)

        cmd = [
            str(bin_path),
            "serve",
            "--socket",
            str(sock),
            "--token-file",
            str(tok_file),
            "--codec",
            codec,
            "--l1-mib",
            "64",
            "--sparse-ram-mib",
            str(sparse_ram_mib),
            "--head-dim",
            "64",
            "--n-kv-heads",
            "2",
            "--slot-bytes",
            str(2 * 2 * 16 * 64 * 2),
        ]
        if l2_dir is not None:
            cmd.extend(["--l2-dir", str(l2_dir)])
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if sock.exists():
                break
            if proc.poll() is not None:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"daemon exited early: {err}")
            time.sleep(0.05)
        self.assertTrue(sock.exists(), "daemon socket did not appear")
        return proc, sock, tok_hex

    def test_l1_ram_first_tier_and_batched_query_and_cross_layer_hints(self) -> None:
        from shardiokv_vllm.hisparse_adapter import ShardioSparseOffloadClient

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            l2_dir = root / "l2"
            l2_dir.mkdir(mode=0o700)
            proc, sock, tok_hex = self._start_daemon(
                root, sparse_ram_mib=16, codec="fp8", l2_dir=l2_dir
            )
            try:
                client = ShardioSparseOffloadClient(
                    socket_path=sock,
                    launch_token_hex=tok_hex,
                    model_id="test-sparse-batch",
                    n_kv_heads=2,
                    head_dim=64,
                    tokens_per_block=16,
                    max_staging_blocks=16,
                    num_prefetch_banks=4,
                    preferred_codec="Fp8E4m3",
                )
                try:
                    torch.manual_seed(7)
                    # Append 32 cold blocks across 4 concurrent sessions on layer 0 & layer 1
                    n_blocks = 32
                    needle_blocks = [5, 11, 19, 27]
                    queries = []
                    for s_idx, needle_b in enumerate(needle_blocks):
                        kv = torch.randn((n_blocks, 2, 2, 16, 64), dtype=torch.bfloat16) * 0.1
                        q_vec = torch.randn((2, 64), dtype=torch.float32)
                        q_vec = q_vec / q_vec.norm(dim=-1, keepdim=True)
                        # Plant strong needle in block `needle_b`
                        kv[needle_b, 0, :, 4, :] = (q_vec * 6.0).to(torch.bfloat16)
                        queries.append(q_vec)
                        for lid in (0, 1):
                            idx_n, _rb, _cb = client.append_cold_blocks(
                                session_id=f"sess-{s_idx}",
                                layer_id=lid,
                                kv_blocks=kv,
                                base_token_offset=64,
                                cache_salt=f"salt-{s_idx}".encode(),
                            )
                            self.assertEqual(idx_n, n_blocks)

                    # 1. Because `--sparse-ram-mib 16` easily fits these compressed blocks,
                    #    ZERO `.sseg` files should have been spilled to L2 NVMe!
                    sseg_files = list(l2_dir.rglob("*.sseg"))
                    self.assertEqual(
                        sseg_files,
                        [],
                        f"expected L1-RAM-first tier to avoid NVMe spill, found {sseg_files}",
                    )

                    # 2. Batched `SparseQueryBlocksBatch` across all 4 sessions in ONE RPC
                    specs = [
                        {
                            "session_id": f"sess-{s_idx}",
                            "layer_id": 0,
                            "query": queries[s_idx],
                            "top_ub": 4,
                            "top_mid": 2,
                            "expand_lo": 0,
                            "expand_hi": 0,
                            "max_blocks": 8,
                            "cache_salt": f"salt-{s_idx}".encode(),
                        }
                        for s_idx in range(len(needle_blocks))
                    ]
                    batch_res = client.query_and_load_blocks_batch(specs)
                    self.assertEqual(len(batch_res), 4)
                    for s_idx, (resp, loaded) in enumerate(batch_res):
                        self.assertIn(needle_blocks[s_idx], resp["selected_blocks"])
                        self.assertEqual(loaded.shape[0], len(resp["selected_blocks"]))

                    # 3. Cross-layer scout hints: pass explicit hint_blocks=[3, 29] to layer 1
                    resp_hint, loaded_hint = client.query_and_load_blocks(
                        session_id="sess-0",
                        layer_id=1,
                        query=queries[0],
                        top_ub=2,
                        top_mid=1,
                        expand_lo=0,
                        expand_hi=0,
                        max_blocks=8,
                        cache_salt=b"salt-0",
                        hint_blocks=[3, 29],
                    )
                    self.assertIn(3, resp_hint["selected_blocks"])
                    self.assertIn(29, resp_hint["selected_blocks"])
                    self.assertEqual(loaded_hint.shape[0], len(resp_hint["selected_blocks"]))

                    # 4. Exclusive bank leasing: while a batch leases all banks, start_prefetch
                    #    cannot borrow a bank in use; and a timed-out prefetch quarantines its bank
                    #    until reap_quarantined_prefetches() confirms daemon completion!
                    leased = client._acquire_banks(1 + client.num_prefetch_banks)
                    self.assertEqual(len(leased), 1 + client.num_prefetch_banks)
                    self.assertFalse(client.has_free_prefetch_bank())
                    with self.assertRaises(RuntimeError):
                        client.start_prefetch(
                            session_id="sess-0",
                            layer_id=0,
                            query=queries[0],
                            max_blocks=4,
                            cache_salt=b"salt-0",
                        )
                    client._release_banks(leased)
                    self.assertTrue(client.has_free_prefetch_bank())

                    # Simulate a timeout on wait_prefetch_blocks -> bank MUST be quarantined, then reaped!
                    pid = client.start_prefetch(
                        session_id="sess-0",
                        layer_id=0,
                        query=queries[0],
                        max_blocks=4,
                        cache_salt=b"salt-0",
                    )
                    orig_wait = client.client.sparse_prefetch_wait
                    free_before = len(client._free_prefetch_banks)
                    try:
                        client.client.sparse_prefetch_wait = lambda *_a, **_kw: (_ for _ in ()).throw(
                            RuntimeError("shardiokv error [prefetch_timeout]: simulated timeout")
                        )
                        with self.assertRaises(RuntimeError):
                            client.wait_prefetch_blocks(pid, timeout_ms=0)
                    finally:
                        client.client.sparse_prefetch_wait = orig_wait
                    # Bank was NOT returned to the free pool while quarantined.
                    self.assertEqual(len(client._free_prefetch_banks), free_before)
                    self.assertIn(pid, client._quarantined_prefetches)
                    # Once the daemon completes, reap releases the bank safely.
                    deadline = time.time() + 5.0
                    while pid in client._quarantined_prefetches and time.time() < deadline:
                        client.reap_quarantined_prefetches()
                        time.sleep(0.02)
                    self.assertNotIn(pid, client._quarantined_prefetches)
                    self.assertEqual(len(client._free_prefetch_banks), free_before + 1)

                    # 5. Concurrent multi-threaded RPCs over the shared client socket stay serialized.
                    import concurrent.futures

                    def _worker_query(w_idx: int) -> list[int]:
                        resp_w, _ = client.query_and_load_blocks(
                            session_id=f"sess-{w_idx % 4}",
                            layer_id=0,
                            query=queries[w_idx % 4],
                            top_ub=4,
                            top_mid=2,
                            expand_lo=0,
                            expand_hi=0,
                            max_blocks=4,
                            cache_salt=f"salt-{w_idx % 4}".encode(),
                        )
                        return list(resp_w["selected_blocks"])

                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                        futs = [ex.submit(_worker_query, i) for i in range(12)]
                        for i, fut in enumerate(futs):
                            sel = fut.result()
                            self.assertIn(needle_blocks[i % 4], sel)
                finally:
                    client.close()
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

    def test_overlapping_append_and_async_prefetch_never_deadlock_under_single_rayon_thread(
        self,
    ) -> None:
        from shardiokv_vllm.hisparse_adapter import ShardioSparseOffloadClient

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc, sock, tok_hex = self._start_daemon(
                root,
                sparse_ram_mib=16,
                codec="fp8",
                extra_env={"RAYON_NUM_THREADS": "1"},
            )
            try:
                client = ShardioSparseOffloadClient(
                    socket_path=sock,
                    launch_token_hex=tok_hex,
                    model_id="test-no-deadlock",
                    n_kv_heads=2,
                    head_dim=64,
                    tokens_per_block=16,
                    max_staging_blocks=16,
                    num_prefetch_banks=4,
                    preferred_codec="Fp8E4m3",
                )
                try:
                    torch.manual_seed(19)
                    kv = torch.randn((16, 2, 2, 16, 64), dtype=torch.bfloat16) * 0.2
                    q = torch.randn((2, 64), dtype=torch.float32)
                    client.append_cold_blocks(
                        session_id="dl-a",
                        layer_id=0,
                        kv_blocks=kv,
                        base_token_offset=0,
                        cache_salt=b"dl",
                    )
                    # Overlap async prefetch with synchronous append repeatedly under RAYON_NUM_THREADS=1.
                    for step in range(4):
                        pid = client.start_prefetch(
                            session_id="dl-a",
                            layer_id=0,
                            query=q,
                            max_blocks=8,
                            cache_salt=b"dl",
                        )
                        client.append_cold_blocks(
                            session_id=f"dl-b-{step}",
                            layer_id=0,
                            kv_blocks=kv,
                            base_token_offset=0,
                            cache_salt=b"dl",
                        )
                        resp, loaded = client.wait_prefetch_blocks(pid, timeout_ms=2000)
                        self.assertGreater(len(resp["selected_blocks"]), 0)
                        self.assertEqual(loaded.shape[0], len(resp["selected_blocks"]))
                finally:
                    client.close()
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

    def test_concurrent_salt_purge_fences_in_flight_sparse_append(self) -> None:
        import concurrent.futures
        from shardiokv_vllm.client import ShardioKvClient
        from shardiokv_vllm.hisparse_adapter import ShardioSparseOffloadClient

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc, sock, tok_hex = self._start_daemon(
                root,
                sparse_ram_mib=32,
                codec="turboquant35",
                extra_env={"RAYON_NUM_THREADS": "1"},
            )
            try:
                writer = ShardioSparseOffloadClient(
                    socket_path=sock,
                    launch_token_hex=tok_hex,
                    model_id="test-purge-fence",
                    n_kv_heads=2,
                    head_dim=64,
                    tokens_per_block=16,
                    max_staging_blocks=256,
                    num_prefetch_banks=2,
                    preferred_codec="TurboQuant35",
                )
                purger = ShardioKvClient(sock, tok_hex, timeout_s=10.0)
                purger.hello(
                    engine_id="test-purger",
                    layout={
                        "engine_kind": "vllm_hisparse",
                        "dtype": "bf16",
                        "layout_tag": "K_THEN_V_HTD",
                        "tp_size": 1,
                        "kv_rank": 0,
                        "head_dim": 64,
                        "n_kv_heads": 2,
                    },
                    preferred_codec="TurboQuant35",
                )
                try:
                    torch.manual_seed(31)
                    # Large batch (256 blocks) with TurboQuant35 under 1 Rayon thread takes ~100-300ms
                    # to compress, giving client 2's salt purge a clean window to race mid-flight.
                    kv_big = torch.randn((256, 2, 2, 16, 64), dtype=torch.bfloat16) * 0.2
                    q = torch.randn((2, 64), dtype=torch.float32)

                    def _do_append() -> str:
                        try:
                            writer.append_cold_blocks(
                                session_id="race-sess",
                                layer_id=0,
                                kv_blocks=kv_big,
                                base_token_offset=0,
                                cache_salt=b"victim-salt",
                            )
                            return "committed"
                        except RuntimeError as exc:
                            if "[sparse_append_purged]" in str(exc):
                                return "fenced"
                            raise

                    # 1. Concurrent purge of an UNRELATED salt MUST NEVER abort an in-flight append!
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                        f_app = ex.submit(_do_append)
                        for _ in range(3):
                            time.sleep(0.015)
                            purger.purge_salt(b"unrelated-salt")
                        unrelated_outcome = f_app.result()
                    self.assertEqual(
                        unrelated_outcome,
                        "committed",
                        "unrelated salt purge must not invalidate an active sparse append",
                    )
                    resp_ok, _ = writer.query_and_load_blocks(
                        session_id="race-sess",
                        layer_id=0,
                        query=q,
                        max_blocks=8,
                        cache_salt=b"victim-salt",
                    )
                    self.assertEqual(resp_ok["total_blocks"], 256)
                    purger.purge_salt(b"victim-salt")

                    # 2. Concurrent purge of the MATCHING salt MUST fence the in-flight append!
                    fenced_hits = 0
                    for delay_s in (0.015, 0.03, 0.05, 0.08, 0.005):
                        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                            f_app = ex.submit(_do_append)
                            time.sleep(delay_s)
                            purger.purge_salt(b"victim-salt")
                            outcome = f_app.result()
                        if outcome == "fenced":
                            fenced_hits += 1
                            resp, _ = writer.query_and_load_blocks(
                                session_id="race-sess",
                                layer_id=0,
                                query=q,
                                max_blocks=8,
                                cache_salt=b"victim-salt",
                            )
                            self.assertEqual(resp["total_blocks"], 0)
                            break
                        else:
                            # If append finished before or started after purge, clean up and retry.
                            purger.purge_salt(b"victim-salt")
                            resp, _ = writer.query_and_load_blocks(
                                session_id="race-sess",
                                layer_id=0,
                                query=q,
                                max_blocks=8,
                                cache_salt=b"victim-salt",
                            )
                            self.assertEqual(resp["total_blocks"], 0)
                    self.assertGreaterEqual(
                        fenced_hits,
                        1,
                        "expected at least one mid-flight sparse append to be fenced by concurrent purge_salt",
                    )
                finally:
                    purger.close()
                    writer.close()
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

    def test_concurrent_same_layer_appends_preserve_chronological_order_and_model_isolation(self) -> None:
        import concurrent.futures
        from shardiokv_vllm.hisparse_adapter import ShardioSparseOffloadClient

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc, sock, tok_hex = self._start_daemon(
                root,
                sparse_ram_mib=64,
                codec="turboquant35",
                extra_env={"RAYON_NUM_THREADS": "2"},
            )
            try:
                w1 = ShardioSparseOffloadClient(
                    socket_path=sock,
                    launch_token_hex=tok_hex,
                    model_id="model-alpha",
                    n_kv_heads=2,
                    head_dim=64,
                    tokens_per_block=16,
                    max_staging_blocks=256,
                    num_prefetch_banks=2,
                    preferred_codec="TurboQuant35",
                )
                w2 = ShardioSparseOffloadClient(
                    socket_path=sock,
                    launch_token_hex=tok_hex,
                    model_id="model-alpha",
                    n_kv_heads=2,
                    head_dim=64,
                    tokens_per_block=16,
                    max_staging_blocks=256,
                    num_prefetch_banks=2,
                    preferred_codec="TurboQuant35",
                )
                w_other_model = ShardioSparseOffloadClient(
                    socket_path=sock,
                    launch_token_hex=tok_hex,
                    model_id="model-beta",
                    n_kv_heads=2,
                    head_dim=64,
                    tokens_per_block=16,
                    max_staging_blocks=8,
                    num_prefetch_banks=2,
                    preferred_codec="TurboQuant35",
                )
                try:
                    torch.manual_seed(77)
                    kv_256 = torch.randn((256, 2, 2, 16, 64), dtype=torch.bfloat16) * 0.1
                    kv_tail = torch.randn((1, 2, 2, 16, 64), dtype=torch.bfloat16) * 0.1
                    # Plant a strong needle in the tail block at offset 4096.
                    needle = torch.zeros((2, 64), dtype=torch.float32)
                    needle[:, 0] = 20.0
                    kv_tail[0, 0, :, :, 0] = 20.0

                    # Fire large offset-0 append and tiny offset-4096 append concurrently under 2 Rayon threads.
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                        f1 = ex.submit(
                            w1.append_cold_blocks,
                            session_id="chrono-sess",
                            layer_id=0,
                            kv_blocks=kv_256,
                            base_token_offset=0,
                            cache_salt=b"chrono-salt",
                        )
                        time.sleep(0.01)
                        f2 = ex.submit(
                            w2.append_cold_blocks,
                            session_id="chrono-sess",
                            layer_id=0,
                            kv_blocks=kv_tail,
                            base_token_offset=4096,
                            cache_salt=b"chrono-salt",
                        )
                        r1 = None
                        r2 = None
                        e1 = None
                        e2 = None
                        try:
                            r1 = f1.result()
                        except RuntimeError as exc:
                            e1 = str(exc)
                        try:
                            r2 = f2.result()
                        except RuntimeError as exc:
                            e2 = str(exc)

                    # Either both committed in strict chronological order (r1 then r2), OR if
                    # r2 arrived first, r1 was cleanly rejected as non-monotonic. In BOTH cases,
                    # querying the needle with span expansion MUST return the block at offset 4096!
                    self.assertIsNotNone(r2, f"offset-4096 append failed unexpectedly: {e2}")
                    if e1 is not None:
                        self.assertIn("non-monotonic", e1)
                    resp, _ = w1.query_and_load_blocks(
                        session_id="chrono-sess",
                        layer_id=0,
                        query=needle,
                        top_ub=4,
                        top_mid=1,
                        expand_lo=-16,
                        expand_hi=16,
                        max_blocks=4,
                        cache_salt=b"chrono-salt",
                    )
                    last_idx = resp["total_blocks"] - 1
                    self.assertIn(
                        last_idx,
                        resp["selected_blocks"],
                        f"expected chronological tail block {last_idx} in {resp['selected_blocks']} (spans={resp['token_spans']})",
                    )

                    # Distinct model appending to the same (session, salt, layer) MUST be rejected!
                    with self.assertRaises(RuntimeError) as ctx:
                        w_other_model.append_cold_blocks(
                            session_id="chrono-sess",
                            layer_id=0,
                            kv_blocks=kv_tail,
                            base_token_offset=4112,
                            cache_salt=b"chrono-salt",
                        )
                    self.assertIn("model_digest mismatch", str(ctx.exception))
                finally:
                    w_other_model.close()
                    w2.close()
                    w1.close()
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
