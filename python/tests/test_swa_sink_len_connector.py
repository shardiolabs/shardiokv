"""Unit tests for `sink_len`-pinned SWA groups (LastKV / StreamingLLM-SWA / CLA / YOCO) in ShardioKVConnector."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

from shardiokv_vllm.connector import ShardioKVConnector


class _FakeClient:
    """In-memory fake daemon client tracking stored keys, channels, and real slot payloads."""

    def __init__(self, shared_store: Dict[Any, Any] | None = None) -> None:
        if shared_store is None:
            shared_store = {"stored": {}, "payloads": {}}
        self.stored: Dict[Any, str] = shared_store["stored"]
        self.payloads: Dict[Any, List[bytes]] = shared_store["payloads"]
        self.pools: Dict[int, Any] = {}
        self.supports_hex_keys = True

    def hello(self, **_kwargs: Any) -> Dict[str, Any]:
        return {"hex_keys": True, "retention": "standard"}

    def register_memfd_pool(self, pool_id: int, pool: Any) -> None:
        self.pools[int(pool_id)] = pool

    def unregister_pool(self, pool_id: int) -> None:
        self.pools.pop(int(pool_id), None)

    def batch_exists(self, keys: Sequence[Any]) -> List[bool]:
        return [(tuple(k) if isinstance(k, list) else k) in self.stored for k in keys]

    def start_save(self, transfers: Sequence[Dict[str, Any]]) -> int:
        for tr in transfers:
            k = tr["key"]
            key_id = tuple(k) if isinstance(k, list) else k
            self.stored[key_id] = str(tr.get("channel", "AttentionKv"))
            pool = self.pools.get(int(tr.get("pool_id", -1)))
            if pool is not None and "slot_ids" in tr:
                self.payloads[key_id] = [pool.read_slot(int(sid)) for sid in tr["slot_ids"]]
        return 1

    def wait_save(self, _op_id: int) -> Dict[str, Any]:
        return {}

    def start_load(self, request_id: str = "", transfers: Sequence[Dict[str, Any]] = ()) -> int:
        _ = request_id
        for tr in transfers:
            k = tr["key"]
            key_id = tuple(k) if isinstance(k, list) else k
            slots = self.payloads.get(key_id)
            if slots is None:
                raise RuntimeError(f"missing key {key_id}")
            pool = self.pools[int(tr["pool_id"])]
            for sid, raw in zip(tr["slot_ids"], slots):
                pool.write_slot(int(sid), raw)
        return 1


def _build_lastkv_style_connector(sink_len: int = 128, sliding_window: int = 128) -> ShardioKVConnector:
    """Build a mocked-client ShardioKVConnector with 1 FullAttention donor + 1 SWA+sink consumer group."""
    import tempfile
    from pathlib import Path

    donor_spec = SimpleNamespace(
        block_size=16,
        sliding_window=None,
        num_kv_heads=2,
        head_size=64,
        dtype="bfloat16",
    )
    consumer_spec = SimpleNamespace(
        block_size=16,
        sliding_window=sliding_window,
        num_kv_heads=2,
        head_size=64,
        dtype="bfloat16",
    )
    donor_grp = SimpleNamespace(
        kv_cache_spec=donor_spec,
        layer_names=["model.layers.27.self_attn"],
        manager_config=SimpleNamespace(params=SimpleNamespace()),
    )
    consumer_grp = SimpleNamespace(
        kv_cache_spec=consumer_spec,
        layer_names=["model.layers.3.self_attn", "model.layers.7.self_attn"],
        manager_config=SimpleNamespace(params=SimpleNamespace(sink_len=sink_len)),
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[donor_grp, consumer_grp],
        prefix_cacheable_group_ids=(0, 1),
    )

    tmp_tok = tempfile.NamedTemporaryFile("w", delete=False)
    tmp_tok.write("00" * 32)
    tmp_tok.close()
    kv_transfer_cfg = SimpleNamespace(
        kv_connector_extra_config={
            "socket_path": "/tmp/fake-shardiokv.sock",
            "token_file": tmp_tok.name,
            "codec": "TurboQuant35",
            "chunk_blocks": 4,  # chunk_tokens = 64
        }
    )
    hf_cfg = SimpleNamespace(
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=64,
        hidden_size=1024,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="test/lastkv-model",
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            dtype="bfloat16",
        ),
        cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        kv_transfer_config=kv_transfer_cfg,
    )

    conn = ShardioKVConnector.__new__(ShardioKVConnector)
    conn._kv_transfer_config = kv_transfer_cfg
    fake_client = _FakeClient()

    import shardiokv_vllm.connector as cmod

    orig_cls = cmod.ShardioKvClient
    try:
        cmod.ShardioKvClient = lambda *a, **kw: fake_client  # type: ignore[assignment]
        conn.__init__(vllm_config=vllm_config, role=0, kv_cache_config=kv_cache_config)
    finally:
        cmod.ShardioKvClient = orig_cls
        Path(tmp_tok.name).unlink(missing_ok=True)
    return conn


class TestSwaSinkLenConnector(unittest.TestCase):
    def test_discovers_sink_len_from_manager_params_and_protects_sink_chunks(self) -> None:
        conn = _build_lastkv_style_connector(sink_len=128, sliding_window=128)
        self.assertEqual(conn.chunk_tokens, 64)
        self.assertEqual(len(conn._attn_groups), 2)
        donor, consumer = conn._attn_groups
        self.assertIsNone(donor.sliding_window)
        self.assertEqual(donor.sink_len, 0)
        self.assertEqual(consumer.sliding_window, 128)
        self.assertEqual(consumer.sink_len, 128)

        # sink_len=128 with chunk_tokens=64 -> chunks 0 and 1 must be SinkTailVerbatim; chunk 2+ AttentionKv
        self.assertEqual(conn._chunk_channel_for_group(0, consumer), "SinkTailVerbatim")
        self.assertEqual(conn._chunk_channel_for_group(1, consumer), "SinkTailVerbatim")
        self.assertEqual(conn._chunk_channel_for_group(2, consumer), "AttentionKv")

    def test_probe_requires_both_leading_sink_and_trailing_window(self) -> None:
        conn = _build_lastkv_style_connector(sink_len=128, sliding_window=128)
        donor, consumer = conn._attn_groups
        fake: _FakeClient = conn.client  # type: ignore[assignment]

        # 8 chunks * 64 tokens = 512 tokens (+1 tail token so max_chunks=8)
        token_ids = list(range(1, 514))
        salt = b"tenant-a"
        n_chunks = 8

        # Populate ALL 8 donor chunks
        donor_lid = conn._attn_layer_id(donor.layer_names[0], donor)
        for k in conn._chunk_keys_hex_for_request(
            token_ids, cache_salt=salt, layer_group_id=donor_lid, max_chunks=n_chunks, grp=donor
        ):
            fake.stored[k] = "AttentionKv"

        # Populate consumer ONLY for sink chunks [0, 1] and trailing window chunks [6, 7]
        # (middle gap chunks [2, 3, 4, 5] were evicted/null-gapped!)
        consumer_keys_by_layer: List[List[str]] = []
        for ln in consumer.layer_names:
            lid = conn._attn_layer_id(ln, consumer)
            ks = conn._chunk_keys_hex_for_request(
                token_ids, cache_salt=salt, layer_group_id=lid, max_chunks=n_chunks, grp=consumer
            )
            consumer_keys_by_layer.append(ks)
            for ci in (0, 1, 6, 7):
                fake.stored[ks[ci]] = conn._chunk_channel_for_group(ci, consumer)

        req = SimpleNamespace(
            request_id="req-1",
            prompt_token_ids=token_ids,
            all_token_ids=token_ids,
            cache_salt=salt,
        )
        matched, _async = conn.get_num_new_matched_tokens(req, num_computed_tokens=0)
        # Should match all 8 chunks (512 tokens) despite middle gap [2..5] being absent!
        self.assertEqual(matched, 8 * 64)

        # Now evict sink chunk 1 from one consumer layer while leaving trailing window [6, 7] intact.
        del fake.stored[consumer_keys_by_layer[1][1]]
        matched_after_sink_evict, _ = conn.get_num_new_matched_tokens(req, num_computed_tokens=0)
        # At c=8..2, sink chunk 1 is required and missing -> falls back to c=1 (64 tokens, where min(c, 2)==1 is present).
        self.assertEqual(matched_after_sink_evict, 64)

        # Evict sink chunk 0 -> must fail-closed to 0 matched tokens!
        del fake.stored[consumer_keys_by_layer[0][0]]
        matched_no_sink, _ = conn.get_num_new_matched_tokens(req, num_computed_tokens=0)
        self.assertEqual(matched_no_sink, 0)

    def test_partial_sink_chunk_fails_closed_and_locally_satisfied_sink_hits(self) -> None:
        # 1. Partial sink chunk (sink_len=16, chunk_tokens=64) on a long SWA prefix (c=8 > win_c=2)
        #    cannot be restored because worker skips chunks containing null evicted blocks.
        conn_partial = _build_lastkv_style_connector(sink_len=16, sliding_window=128)
        donor, consumer = conn_partial._attn_groups
        fake: _FakeClient = conn_partial.client  # type: ignore[assignment]
        token_ids = list(range(1, 514))  # 8 chunks * 64 + 1
        salt = b"tenant-partial"
        donor_lid = conn_partial._attn_layer_id(donor.layer_names[0], donor)
        for k in conn_partial._chunk_keys_hex_for_request(
            token_ids, cache_salt=salt, layer_group_id=donor_lid, max_chunks=8, grp=donor
        ):
            fake.stored[k] = "AttentionKv"
        for ln in consumer.layer_names:
            lid = conn_partial._attn_layer_id(ln, consumer)
            ks = conn_partial._chunk_keys_hex_for_request(
                token_ids, cache_salt=salt, layer_group_id=lid, max_chunks=8, grp=consumer
            )
            for ci in (0, 6, 7):
                fake.stored[ks[ci]] = conn_partial._chunk_channel_for_group(ci, consumer)
        req = SimpleNamespace(
            request_id="req-partial",
            prompt_token_ids=token_ids,
            all_token_ids=token_ids,
            cache_salt=salt,
        )
        # At local_chunks=0, c=8..3 all have c > win_c=2 and partial_sink=True -> must reject them!
        # At c=2, chunk 1 is missing (only 0, 6, 7 stored) -> falls back to c=1 (within window, all blocks live).
        matched_partial, _ = conn_partial.get_num_new_matched_tokens(req, num_computed_tokens=0)
        self.assertEqual(matched_partial, 64)

        # 2. If chunk 0 (the sink chunk) is ALREADY locally satisfied (num_computed_tokens=64),
        #    the worker starts at load_start_chunk=1 and only needs trailing window [6, 7] externally!
        matched_local_sink, _ = conn_partial.get_num_new_matched_tokens(req, num_computed_tokens=64)
        self.assertEqual(matched_local_sink, 7 * 64)

        # 3. Aligned sink_len=64, chunk_tokens=64: even if external daemon evicted chunk 0,
        #    locally satisfied num_computed_tokens=64 still hits [1..8), AND for local_chunks=0
        #    worker's valid_cis filter selects live sink chunk 0 and live window chunks [6, 7].
        conn_aligned = _build_lastkv_style_connector(sink_len=64, sliding_window=128)
        d2, c2 = conn_aligned._attn_groups
        fake2: _FakeClient = conn_aligned.client  # type: ignore[assignment]
        d2_lid = conn_aligned._attn_layer_id(d2.layer_names[0], d2)
        for k in conn_aligned._chunk_keys_hex_for_request(
            token_ids, cache_salt=salt, layer_group_id=d2_lid, max_chunks=8, grp=d2
        ):
            fake2.stored[k] = "AttentionKv"
        for ln in c2.layer_names:
            lid = conn_aligned._attn_layer_id(ln, c2)
            ks = conn_aligned._chunk_keys_hex_for_request(
                token_ids, cache_salt=salt, layer_group_id=lid, max_chunks=8, grp=c2
            )
            # Only trailing window [6, 7] stored externally (sink chunk 0 missing externally).
            for ci in (6, 7):
                fake2.stored[ks[ci]] = "AttentionKv"
        # local_chunks=0 must fail closed because sink chunk 0 is missing externally.
        self.assertEqual(conn_aligned.get_num_new_matched_tokens(req, num_computed_tokens=0)[0], 0)
        # local_chunks=1 has chunk 0 locally -> hits all remaining 7 chunks (448 new tokens)!
        self.assertEqual(conn_aligned.get_num_new_matched_tokens(req, num_computed_tokens=64)[0], 7 * 64)

        # Verify worker valid_cis filtering matches aligned sink + null middle + live window blocks:
        # 8 chunks * 4 blocks/chunk = 32 blocks; chunk 0 live (1..4), chunks 1..5 null (0), chunks 6..7 live.
        cb = c2.chunk_blocks
        grp_blocks = [1, 2, 3, 4] + [0] * (5 * cb) + [25, 26, 27, 28, 29, 30, 31, 32]
        valid_cis = [
            ci
            for ci in range(0, 8)
            if all(b != 0 for b in grp_blocks[ci * cb : (ci + 1) * cb])
        ]
        self.assertEqual(valid_cis, [0, 6, 7])

    def test_packed_kv_formats_have_distinct_layout_digests_and_preserve_dtype(self) -> None:
        import os
        import tempfile
        from pathlib import Path
        import shardiokv_vllm.connector as cmod

        def _make_packed_conn(state_cb: int, *, inline_env: str = "", packed_fmt: str | None = None):
            spec = SimpleNamespace(
                block_size=16,
                sliding_window=None,
                num_kv_heads=8,
                head_size=128,
                dtype="uint8",
                state_content_bytes=state_cb,
                packed_format=packed_fmt,
            )
            grp = SimpleNamespace(
                kv_cache_spec=spec,
                layer_names=["model.layers.0.self_attn"],
                manager_config=SimpleNamespace(params=SimpleNamespace()),
            )
            kv_cfg = SimpleNamespace(kv_cache_groups=[grp], prefix_cacheable_group_ids=(0,))
            tmp_tok = tempfile.NamedTemporaryFile("w", delete=False)
            tmp_tok.write("00" * 32)
            tmp_tok.close()
            kv_tcfg = SimpleNamespace(
                kv_connector_extra_config={
                    "socket_path": "/tmp/fake-packed.sock",
                    "token_file": tmp_tok.name,
                    "codec": "Passthrough",
                    "chunk_blocks": 4,
                }
            )
            hf = SimpleNamespace(
                num_hidden_layers=1,
                num_attention_heads=16,
                num_key_value_heads=8,
                head_dim=128,
                hidden_size=2048,
            )
            vcfg = SimpleNamespace(
                model_config=SimpleNamespace(
                    model="test/packed-model", hf_config=hf, hf_text_config=hf, dtype="bfloat16"
                ),
                cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
                parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                kv_transfer_config=kv_tcfg,
            )
            old_env = os.environ.get("SHARDIOKV_INLINE_KV")
            orig_cls = cmod.ShardioKvClient
            try:
                if inline_env:
                    os.environ["SHARDIOKV_INLINE_KV"] = inline_env
                else:
                    os.environ.pop("SHARDIOKV_INLINE_KV", None)
                cmod.ShardioKvClient = lambda *a, **kw: _FakeClient()  # type: ignore[assignment]
                conn = ShardioKVConnector.__new__(ShardioKVConnector)
                conn._kv_transfer_config = kv_tcfg
                conn.__init__(vllm_config=vcfg, role=0, kv_cache_config=kv_cfg)
                return conn
            finally:
                cmod.ShardioKvClient = orig_cls
                if old_env is None:
                    os.environ.pop("SHARDIOKV_INLINE_KV", None)
                else:
                    os.environ["SHARDIOKV_INLINE_KV"] = old_env
                Path(tmp_tok.name).unlink(missing_ok=True)

        c35 = _make_packed_conn(152, inline_env="turboquant35")
        c25 = _make_packed_conn(88, inline_env="turboquant25")
        c_alt = _make_packed_conn(152, packed_fmt="alt_packed:v2")

        self.assertEqual(c35.dtype, "packed_u8")
        self.assertEqual(c25.dtype, "packed_u8")
        self.assertNotEqual(c35.layout_digest, c25.layout_digest)
        self.assertNotEqual(c35.layout_digest, c_alt.layout_digest)

        # Verify live tensor discovery in register_kv_caches preserves `packed_u8`!
        try:
            import torch

            kv_t = torch.zeros((4, 8, 16, 152), dtype=torch.uint8)
            c35.register_kv_caches({"model.layers.0.self_attn": kv_t})
            self.assertEqual(c35._attn_groups[0].kv_dtype, "packed_u8")
            self.assertFalse(c35._attn_groups[0].use_compressed)
            c35.unregister_kv_caches()
        except ImportError:
            pass

    def test_unaligned_trailing_swa_window_fails_closed(self) -> None:
        # Reproduce Astra P1: sink_len=64, sliding_window=80, chunk_tokens=64, 512-token prefix (c=8).
        # At c=8..3, evict_end = c*64 - 80 is NOT a multiple of 64 -> partial trailing window chunk!
        conn = _build_lastkv_style_connector(sink_len=64, sliding_window=80)
        donor, consumer = conn._attn_groups
        fake: _FakeClient = conn.client  # type: ignore[assignment]
        token_ids = list(range(1, 514))  # 8 chunks * 64 + 1
        salt = b"tenant-unaligned-win"
        donor_lid = conn._attn_layer_id(donor.layer_names[0], donor)
        for k in conn._chunk_keys_hex_for_request(
            token_ids, cache_salt=salt, layer_group_id=donor_lid, max_chunks=8, grp=donor
        ):
            fake.stored[k] = "AttentionKv"
        for ln in consumer.layer_names:
            lid = conn._attn_layer_id(ln, consumer)
            ks = conn._chunk_keys_hex_for_request(
                token_ids, cache_salt=salt, layer_group_id=lid, max_chunks=8, grp=consumer
            )
            for ci in range(8):
                fake.stored[ks[ci]] = conn._chunk_channel_for_group(ci, consumer)
        req = SimpleNamespace(
            request_id="req-unaligned-win",
            prompt_token_ids=token_ids,
            all_token_ids=token_ids,
            cache_salt=salt,
        )
        matched, _ = conn.get_num_new_matched_tokens(req, num_computed_tokens=0)
        # c=8..3 must be rejected; c=2 (128 tokens) has evict_end = 128 - 80 = 48 <= sink_len=64
        # (zero evicted blocks -> all blocks in chunks 0 and 1 are live).
        self.assertEqual(matched, 2 * 64)

    def test_genuine_vllm_kv_cache_group_packed_identity_and_swa_classification(self) -> None:
        try:
            import torch
            from vllm.v1.core.single_type_kv_cache_manager import (
                FullAttentionManager,
                SlidingWindowManager,
            )
            from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
        except Exception:
            self.skipTest("vLLM 0.36+ KVCacheGroup API not installed")

        import os
        import tempfile
        from pathlib import Path
        import shardiokv_vllm.connector as cmod
        from shardiokv_vllm.turboquant_backend import ShardioTurboQuantAttentionBackend

        def _make_real_vllm_conn(mode: str, role: int, *, with_swa: bool = False):
            old_env = os.environ.get("SHARDIOKV_INLINE_KV")
            orig_cls = cmod.ShardioKvClient
            tmp_tok = tempfile.NamedTemporaryFile("w", delete=False)
            tmp_tok.write("00" * 32)
            tmp_tok.close()
            try:
                os.environ["SHARDIOKV_INLINE_KV"] = mode
                base_spec = AttentionSpec(
                    block_size=16,
                    num_kv_heads=8,
                    head_size=128,
                    dtype=torch.bfloat16,
                )
                packed_spec = ShardioTurboQuantAttentionBackend.customize_spec(base_spec)
                full_grp = KVCacheGroup.from_layers(
                    {"model.layers.0.self_attn": FullAttentionManager.layer_config(packed_spec)}
                )
                groups = [full_grp]
                if with_swa:
                    swa_grp = KVCacheGroup.from_layers(
                        {
                            "model.layers.1.self_attn": SlidingWindowManager.layer_config(
                                base_spec, sliding_window=128
                            )
                        }
                    )
                    groups.append(swa_grp)
                kv_cfg = SimpleNamespace(
                    kv_cache_groups=groups,
                    prefix_cacheable_group_ids=tuple(range(len(groups))),
                )
                kv_tcfg = SimpleNamespace(
                    kv_connector_extra_config={
                        "socket_path": "/tmp/fake-vllm-real.sock",
                        "token_file": tmp_tok.name,
                        "codec": "Passthrough",
                        "chunk_blocks": 4,
                    }
                )
                hf = SimpleNamespace(
                    num_hidden_layers=2 if with_swa else 1,
                    num_attention_heads=16,
                    num_key_value_heads=8,
                    head_dim=128,
                    hidden_size=2048,
                )
                vcfg = SimpleNamespace(
                    model_config=SimpleNamespace(
                        model="test/real-vllm-model",
                        hf_config=hf,
                        hf_text_config=hf,
                        dtype=torch.bfloat16,
                    ),
                    cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
                    parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                    kv_transfer_config=kv_tcfg,
                )
                cmod.ShardioKvClient = lambda *a, **kw: _FakeClient()  # type: ignore[assignment]
                conn = ShardioKVConnector.__new__(ShardioKVConnector)
                conn._kv_transfer_config = kv_tcfg
                conn.__init__(vllm_config=vcfg, role=role, kv_cache_config=kv_cfg)
                return conn
            finally:
                cmod.ShardioKvClient = orig_cls
                if old_env is None:
                    os.environ.pop("SHARDIOKV_INLINE_KV", None)
                else:
                    os.environ["SHARDIOKV_INLINE_KV"] = old_env
                Path(tmp_tok.name).unlink(missing_ok=True)

        sched_35 = _make_real_vllm_conn("turboquant35", role=0)
        sched_25 = _make_real_vllm_conn("turboquant25", role=0)
        worker_35 = _make_real_vllm_conn("turboquant35", role=1)
        swa_conn = _make_real_vllm_conn("turboquant35", role=0, with_swa=True)

        # 1. Genuine vLLM KVCacheGroup resolves packed_u8 + distinct layout_digests and keys!
        self.assertEqual(sched_35.dtype, "packed_u8")
        self.assertEqual(sched_25.dtype, "packed_u8")
        self.assertNotEqual(sched_35.layout_digest, sched_25.layout_digest)

        toks = list(range(1, 257))
        k_s35 = sched_35._chunk_keys_hex_for_request(
            toks, cache_salt=b"s", layer_group_id=0, max_chunks=2, grp=sched_35._attn_groups[0]
        )
        k_s25 = sched_25._chunk_keys_hex_for_request(
            toks, cache_salt=b"s", layer_group_id=0, max_chunks=2, grp=sched_25._attn_groups[0]
        )
        self.assertNotEqual(k_s35, k_s25)

        # 2. Worker register_kv_caches preserves packed_u8 and produces IDENTICAL chunk keys as scheduler!
        kv_t = torch.zeros((8, 8, 16, 152), dtype=torch.uint8)
        worker_35.register_kv_caches({"model.layers.0.self_attn": kv_t})
        try:
            self.assertEqual(worker_35._attn_groups[0].kv_dtype, "packed_u8")
            k_w35 = worker_35._chunk_keys_hex_for_request(
                toks, cache_salt=b"s", layer_group_id=0, max_chunks=2, grp=worker_35._attn_groups[0]
            )
            self.assertEqual(k_s35, k_w35)
        finally:
            worker_35.unregister_kv_caches()

        # 3. Genuine vLLM SlidingWindowManager group is classified as SWA (NOT full attention)!
        self.assertEqual(len(swa_conn._attn_groups), 2)
        self.assertIsNone(swa_conn._attn_groups[0].sliding_window)
        self.assertEqual(swa_conn._attn_groups[1].sliding_window, 128)

        # 4. Cross-block-size isolation: producer (block_size=16, chunk_blocks=4 -> 64 tok) vs
        #    consumer (block_size=32, chunk_blocks=2 -> 64 tok) MUST NOT share chunk keys!
        def _make_bs_conn(bs: int, cb: int):
            old_env = os.environ.get("SHARDIOKV_INLINE_KV")
            orig_cls = cmod.ShardioKvClient
            tmp_tok = tempfile.NamedTemporaryFile("w", delete=False)
            tmp_tok.write("00" * 32)
            tmp_tok.close()
            try:
                os.environ["SHARDIOKV_INLINE_KV"] = "turboquant35"
                base_spec = AttentionSpec(block_size=bs, num_kv_heads=8, head_size=128, dtype=torch.bfloat16)
                packed_spec = ShardioTurboQuantAttentionBackend.customize_spec(base_spec)
                grp = KVCacheGroup.from_layers(
                    {"model.layers.0.self_attn": FullAttentionManager.layer_config(packed_spec)}
                )
                kv_cfg = SimpleNamespace(kv_cache_groups=[grp], prefix_cacheable_group_ids=(0,))
                kv_tcfg = SimpleNamespace(
                    kv_connector_extra_config={
                        "socket_path": "/tmp/fake-vllm-bs.sock",
                        "token_file": tmp_tok.name,
                        "codec": "Passthrough",
                        "chunk_blocks": cb,
                    }
                )
                hf = SimpleNamespace(
                    num_hidden_layers=1,
                    num_attention_heads=16,
                    num_key_value_heads=8,
                    head_dim=128,
                    hidden_size=2048,
                )
                vcfg = SimpleNamespace(
                    model_config=SimpleNamespace(
                        model="test/real-vllm-bs", hf_config=hf, hf_text_config=hf, dtype=torch.bfloat16
                    ),
                    cache_config=SimpleNamespace(block_size=bs, cache_dtype="auto"),
                    parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                    kv_transfer_config=kv_tcfg,
                )
                cmod.ShardioKvClient = lambda *a, **kw: _FakeClient()  # type: ignore[assignment]
                conn = ShardioKVConnector.__new__(ShardioKVConnector)
                conn._kv_transfer_config = kv_tcfg
                conn.__init__(vllm_config=vcfg, role=0, kv_cache_config=kv_cfg)
                return conn
            finally:
                cmod.ShardioKvClient = orig_cls
                if old_env is None:
                    os.environ.pop("SHARDIOKV_INLINE_KV", None)
                else:
                    os.environ["SHARDIOKV_INLINE_KV"] = old_env
                Path(tmp_tok.name).unlink(missing_ok=True)

        prod_16x4 = _make_bs_conn(16, 4)
        cons_32x2 = _make_bs_conn(32, 2)
        self.assertEqual(prod_16x4.chunk_tokens, 64)
        self.assertEqual(cons_32x2.chunk_tokens, 64)
        self.assertNotEqual(prod_16x4.layout_digest, cons_32x2.layout_digest)
        k_16x4 = prod_16x4._chunk_keys_hex_for_request(
            toks, cache_salt=b"s", layer_group_id=0, max_chunks=2, grp=prod_16x4._attn_groups[0]
        )
        k_32x2 = cons_32x2._chunk_keys_hex_for_request(
            toks, cache_salt=b"s", layer_group_id=0, max_chunks=2, grp=cons_32x2._attn_groups[0]
        )
        self.assertNotEqual(k_16x4, k_32x2)

    def test_local_prefix_hit_does_not_require_external_donor_chunk_zero(self) -> None:
        # Reproduce Astra P2: 64-token local prefix (chunk 0 local) with donor chunks [1..7] and
        # SWA trailing chunks [6, 7] present externally (chunk 0 absent externally on both!).
        conn = _build_lastkv_style_connector(sink_len=64, sliding_window=128)
        donor, consumer = conn._attn_groups
        fake: _FakeClient = conn.client  # type: ignore[assignment]
        token_ids = list(range(1, 514))  # 8 chunks * 64 + 1
        salt = b"tenant-local-donor"

        donor_lid = conn._attn_layer_id(donor.layer_names[0], donor)
        donor_ks = conn._chunk_keys_hex_for_request(
            token_ids, cache_salt=salt, layer_group_id=donor_lid, max_chunks=8, grp=donor
        )
        # Only chunks 1..7 exist externally on donor (chunk 0 was evicted externally!).
        for ci in range(1, 8):
            fake.stored[donor_ks[ci]] = "AttentionKv"

        for ln in consumer.layer_names:
            lid = conn._attn_layer_id(ln, consumer)
            ks = conn._chunk_keys_hex_for_request(
                token_ids, cache_salt=salt, layer_group_id=lid, max_chunks=8, grp=consumer
            )
            for ci in (6, 7):
                fake.stored[ks[ci]] = "AttentionKv"

        req = SimpleNamespace(
            request_id="req-local-donor",
            prompt_token_ids=token_ids,
            all_token_ids=token_ids,
            cache_salt=salt,
        )
        matched, _ = conn.get_num_new_matched_tokens(req, num_computed_tokens=64)
        self.assertEqual(matched, 7 * 64)

    def test_mixed_bf16_and_packed_vllm_group_partitions_pools_and_keys(self) -> None:
        try:
            import torch
            from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
            from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
        except Exception:
            self.skipTest("vLLM 0.36+ KVCacheGroup API not installed")

        import os
        import tempfile
        from pathlib import Path
        import shardiokv_vllm.connector as cmod
        from shardiokv_vllm.connector import ShardioKVConnectorMetadata, VllmReqTransfer
        from shardiokv_vllm.turboquant_backend import ShardioTurboQuantAttentionBackend

        def _make_mixed_conn(
            mode: str,
            *,
            reverse_layers: bool = False,
            n_bf16: int = 1,
            n_packed: int = 1,
            chunk_blocks: int = 4,
            shared_store: Dict[Any, Any] | None = None,
        ):
            old_env = os.environ.get("SHARDIOKV_INLINE_KV")
            orig_cls = cmod.ShardioKvClient
            tmp_tok = tempfile.NamedTemporaryFile("w", delete=False)
            tmp_tok.write("00" * 32)
            tmp_tok.close()
            try:
                os.environ["SHARDIOKV_INLINE_KV"] = mode
                bf16_spec = AttentionSpec(
                    block_size=16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
                )
                packed_spec = ShardioTurboQuantAttentionBackend.customize_spec(bf16_spec)
                entries = []
                idx = 0
                for _ in range(n_bf16):
                    entries.append((f"model.layers.{idx}.self_attn", FullAttentionManager.layer_config(bf16_spec)))
                    idx += 1
                for _ in range(n_packed):
                    entries.append((f"model.layers.{idx}.self_attn", FullAttentionManager.layer_config(packed_spec)))
                    idx += 1
                if reverse_layers:
                    entries.reverse()
                # Genuine vLLM 0.36 group mixing BF16 boundary and packed interior layers!
                mixed_grp = KVCacheGroup.from_layers(dict(entries))
                kv_cfg = SimpleNamespace(kv_cache_groups=[mixed_grp], prefix_cacheable_group_ids=(0,))
                kv_tcfg = SimpleNamespace(
                    kv_connector_extra_config={
                        "socket_path": "/tmp/fake-vllm-mixed.sock",
                        "token_file": tmp_tok.name,
                        "codec": "Passthrough",
                        "chunk_blocks": chunk_blocks,
                    }
                )
                hf = SimpleNamespace(
                    num_hidden_layers=n_bf16 + n_packed,
                    num_attention_heads=16,
                    num_key_value_heads=8,
                    head_dim=128,
                    hidden_size=2048,
                )
                vcfg = SimpleNamespace(
                    model_config=SimpleNamespace(
                        model="test/mixed-vllm-model",
                        hf_config=hf,
                        hf_text_config=hf,
                        dtype=torch.bfloat16,
                    ),
                    cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
                    parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                    kv_transfer_config=kv_tcfg,
                )
                cmod.ShardioKvClient = lambda *a, **kw: _FakeClient(shared_store)  # type: ignore[assignment]
                conn = ShardioKVConnector.__new__(ShardioKVConnector)
                conn._kv_transfer_config = kv_tcfg
                conn.__init__(vllm_config=vcfg, role=1, kv_cache_config=kv_cfg)
                return conn
            finally:
                cmod.ShardioKvClient = orig_cls
                if old_env is None:
                    os.environ.pop("SHARDIOKV_INLINE_KV", None)
                else:
                    os.environ["SHARDIOKV_INLINE_KV"] = old_env
                Path(tmp_tok.name).unlink(missing_ok=True)

        shared_store: Dict[Any, Any] = {"stored": {}, "payloads": {}}
        c35 = _make_mixed_conn("turboquant35", reverse_layers=False, shared_store=shared_store)
        c35_rev = _make_mixed_conn("turboquant35", reverse_layers=True, shared_store=shared_store)
        c25 = _make_mixed_conn("turboquant25")

        # Must partition into 2 AttnGroupSpecs both pointing to group_id=0 with distinct pools & slot_bytes!
        self.assertEqual(len(c35._attn_groups), 2)
        g_bf16 = c35._layer_to_group["model.layers.0.self_attn"]
        g_tq35 = c35._layer_to_group["model.layers.1.self_attn"]
        g_tq25 = c25._layer_to_group["model.layers.1.self_attn"]
        self.assertEqual(g_bf16.group_id, 0)
        self.assertEqual(g_tq35.group_id, 0)
        self.assertNotEqual(g_bf16.pool_id, g_tq35.pool_id)
        self.assertEqual(g_bf16.kv_dtype, "bf16")
        self.assertEqual(g_tq35.kv_dtype, "packed_u8")
        self.assertEqual(g_bf16.slot_bytes, 2 * 16 * 8 * 128 * 2)  # 65536
        self.assertEqual(g_tq35.slot_bytes, 16 * 8 * 152)          # 19456
        self.assertEqual(g_tq25.slot_bytes, 16 * 8 * 88)           # 11264

        # Interior packed layer keys MUST differ between turboquant35 and turboquant25!
        toks = list(range(1, 129))
        k35 = c35._chunk_keys_hex_for_request(toks, cache_salt=b"s", layer_group_id=1, max_chunks=2, grp=g_tq35)
        k25 = c25._chunk_keys_hex_for_request(toks, cache_salt=b"s", layer_group_id=1, max_chunks=2, grp=g_tq25)
        self.assertNotEqual(k35, k25)

        # Dense BF16 layers ALWAYS use canonical K_THEN_V_NHD wire serialization regardless of
        # whether the connector's primary group is packed_u8 or bf16, so chunk 0 shares cleanly
        # while chunk 1 differs by channel (SinkTailVerbatim vs compressed AttentionKv).
        shared_cross_layout: Dict[Any, Any] = {"stored": {}, "payloads": {}}
        c_pack_maj_5d = _make_mixed_conn("turboquant35", n_bf16=1, n_packed=2, shared_store=shared_cross_layout)
        c_pack_maj_4d = _make_mixed_conn("turboquant35", n_bf16=1, n_packed=2, shared_store=shared_cross_layout)
        c_bf16_maj = _make_mixed_conn("turboquant35", n_bf16=2, n_packed=1)
        g_bf16_pack = c_pack_maj_5d._layer_to_group["model.layers.0.self_attn"]
        g_bf16_comp = c_bf16_maj._layer_to_group["model.layers.0.self_attn"]
        self.assertFalse(g_bf16_pack.use_compressed)
        self.assertTrue(g_bf16_pack.use_canonical_ktv)
        self.assertTrue(g_bf16_comp.use_compressed)
        self.assertTrue(g_bf16_comp.use_canonical_ktv)
        k_bf16_pack = c_pack_maj_5d._chunk_keys_hex_for_request(
            toks, cache_salt=b"s", layer_group_id=0, max_chunks=2, grp=g_bf16_pack
        )
        k_bf16_comp = c_bf16_maj._chunk_keys_hex_for_request(
            toks, cache_salt=b"s", layer_group_id=0, max_chunks=2, grp=g_bf16_comp
        )
        self.assertEqual(k_bf16_pack[0], k_bf16_comp[0])
        self.assertNotEqual(k_bf16_pack[1], k_bf16_comp[1])

        # Saving 5D BF16 (2, 8, 16, 8, 128) on one packed-majority connector and restoring into
        # 4D HND BF16 (8, 8, 16, 256) on another MUST restore ALL 131,072 elements bit-identically!
        torch.manual_seed(123)
        kv_bf16_5d = torch.randn((2, 8, 16, 8, 128), dtype=torch.bfloat16)
        kv_tq_p1 = torch.randint(0, 256, (8, 8, 16, 152), dtype=torch.uint8)
        kv_tq_p2 = torch.randint(0, 256, (8, 8, 16, 152), dtype=torch.uint8)
        kv_bf16_4d_dst = torch.zeros((8, 8, 16, 256), dtype=torch.bfloat16)
        kv_tq_p1_dst = torch.zeros_like(kv_tq_p1)
        kv_tq_p2_dst = torch.zeros_like(kv_tq_p2)
        c_pack_maj_5d.register_kv_caches(
            {
                "model.layers.0.self_attn": kv_bf16_5d,
                "model.layers.1.self_attn": kv_tq_p1,
                "model.layers.2.self_attn": kv_tq_p2,
            }
        )
        c_pack_maj_4d.register_kv_caches(
            {
                "model.layers.0.self_attn": kv_bf16_4d_dst,
                "model.layers.1.self_attn": kv_tq_p1_dst,
                "model.layers.2.self_attn": kv_tq_p2_dst,
            }
        )
        try:
            req_s5 = VllmReqTransfer(
                req_id="cross-5d-save",
                token_ids=toks,
                group_block_ids=[[1, 2, 3, 4]],
                cache_salt=b"s",
                load_chunks=0,
                store_start_chunk=0,
                total_chunks=1,
            )
            c_pack_maj_5d._connector_metadata = ShardioKVConnectorMetadata(requests=[req_s5])
            c_pack_maj_5d.save_kv_layer("model.layers.0.self_attn", kv_bf16_5d, None)
            c_pack_maj_5d.save_kv_layer("model.layers.1.self_attn", kv_tq_p1, None)
            c_pack_maj_5d.save_kv_layer("model.layers.2.self_attn", kv_tq_p2, None)

            req_l4 = VllmReqTransfer(
                req_id="cross-4d-load",
                token_ids=toks,
                group_block_ids=[[2, 3, 4, 5]],
                cache_salt=b"s",
                load_chunks=1,
                store_start_chunk=1,
                total_chunks=1,
            )
            c_pack_maj_4d._connector_metadata = ShardioKVConnectorMetadata(requests=[req_l4])
            c_pack_maj_4d.start_load_kv(forward_context=None)

            # In 4D HND (blk, H=8, B=16, 2*D=256), [..., :128] is K and [..., 128:] is V.
            expected_k = kv_bf16_5d[0, 1:5].permute(0, 2, 1, 3).contiguous()
            expected_v = kv_bf16_5d[1, 1:5].permute(0, 2, 1, 3).contiguous()
            self.assertTrue(
                torch.equal(kv_bf16_4d_dst[2:6, :, :, :128], expected_k),
                "5D->4D packed-majority BF16 K restoration must be bit-identical",
            )
            self.assertTrue(
                torch.equal(kv_bf16_4d_dst[2:6, :, :, 128:], expected_v),
                "5D->4D packed-majority BF16 V restoration must be bit-identical",
            )
        finally:
            c_pack_maj_5d.unregister_kv_caches()
            c_pack_maj_4d.unregister_kv_caches()

        # Regression: 5D (num_blocks=8, 2, 16, 8, 128) (kv_axis == 1) with chunk_blocks in {1, 2, 4}:
        # gathering 2 blocks produces shape (2, 2, 16, 8, 128) and MUST NOT swap K and V!
        for cb in (1, 2, 4):
            cb_store: Dict[Any, Any] = {"stored": {}, "payloads": {}}
            c_save_cb = _make_mixed_conn("turboquant35", n_bf16=1, n_packed=1, chunk_blocks=cb, shared_store=cb_store)
            c_load_cb = _make_mixed_conn("turboquant35", n_bf16=1, n_packed=1, chunk_blocks=cb, shared_store=cb_store)
            torch.manual_seed(200 + cb)
            kv_n2_src = torch.randn((8, 2, 16, 8, 128), dtype=torch.bfloat16)
            kv_n2_dst = torch.zeros_like(kv_n2_src)
            kv_tq_s = torch.randint(0, 256, (8, 8, 16, 152), dtype=torch.uint8)
            kv_tq_d = torch.zeros_like(kv_tq_s)
            c_save_cb.register_kv_caches({"model.layers.0.self_attn": kv_n2_src, "model.layers.1.self_attn": kv_tq_s})
            c_load_cb.register_kv_caches({"model.layers.0.self_attn": kv_n2_dst, "model.layers.1.self_attn": kv_tq_d})
            try:
                toks_cb = list(range(1, cb * 16 + 1))
                src_blks = list(range(1, 1 + cb))
                dst_blks = list(range(2, 2 + cb))
                c_save_cb._connector_metadata = ShardioKVConnectorMetadata(
                    requests=[
                        VllmReqTransfer(
                            req_id=f"n2-save-{cb}",
                            token_ids=toks_cb,
                            group_block_ids=[src_blks],
                            cache_salt=b"s",
                            load_chunks=0,
                            store_start_chunk=0,
                            total_chunks=1,
                        )
                    ]
                )
                c_save_cb.save_kv_layer("model.layers.0.self_attn", kv_n2_src, None)
                c_save_cb.save_kv_layer("model.layers.1.self_attn", kv_tq_s, None)

                c_load_cb._connector_metadata = ShardioKVConnectorMetadata(
                    requests=[
                        VllmReqTransfer(
                            req_id=f"n2-load-{cb}",
                            token_ids=toks_cb,
                            group_block_ids=[dst_blks],
                            cache_salt=b"s",
                            load_chunks=1,
                            store_start_chunk=1,
                            total_chunks=1,
                        )
                    ]
                )
                c_load_cb.start_load_kv(forward_context=None)
                self.assertTrue(
                    torch.equal(kv_n2_dst[2 : 2 + cb], kv_n2_src[1 : 1 + cb]),
                    f"5D (N, 2, B, H, D) save/load must preserve K and V bit-identically for chunk_blocks={cb}",
                )
            finally:
                c_save_cb.unregister_kv_caches()
                c_load_cb.unregister_kv_caches()

        # Cross-connector save -> load roundtrip with REVERSED layer insertion order and nonzero
        # BF16 + uint8 tensors MUST restore every single BF16 element & packed byte bit-identically!
        torch.manual_seed(99)
        kv_bf16_src = torch.randn((2, 8, 16, 8, 128), dtype=torch.bfloat16)
        kv_tq35_src = torch.randint(0, 256, (8, 8, 16, 152), dtype=torch.uint8)
        kv_bf16_dst = torch.zeros_like(kv_bf16_src)
        kv_tq35_dst = torch.zeros_like(kv_tq35_src)

        c35.register_kv_caches(
            {"model.layers.0.self_attn": kv_bf16_src, "model.layers.1.self_attn": kv_tq35_src}
        )
        c35_rev.register_kv_caches(
            {"model.layers.1.self_attn": kv_tq35_dst, "model.layers.0.self_attn": kv_bf16_dst}
        )
        try:
            self.assertEqual(g_bf16.kv_dtype, "bf16")
            self.assertEqual(g_tq35.kv_dtype, "packed_u8")
            req_save = VllmReqTransfer(
                req_id="mixed-save",
                token_ids=toks,
                group_block_ids=[[1, 2, 3, 4]],
                cache_salt=b"s",
                load_chunks=0,
                store_start_chunk=0,
                total_chunks=1,
            )
            c35._connector_metadata = ShardioKVConnectorMetadata(requests=[req_save])
            c35.save_kv_layer("model.layers.0.self_attn", kv_bf16_src, None)
            c35.save_kv_layer("model.layers.1.self_attn", kv_tq35_src, None)
            self.assertEqual(len(shared_store["stored"]), 2)

            probe_req = SimpleNamespace(
                request_id="mixed-load",
                prompt_token_ids=toks,
                all_token_ids=toks,
                cache_salt="s",
            )
            matched, _ = c35_rev.get_num_new_matched_tokens(probe_req, num_computed_tokens=0)
            self.assertEqual(matched, 64)

            req_load = VllmReqTransfer(
                req_id="mixed-load",
                token_ids=toks,
                group_block_ids=[[2, 3, 4, 5]],
                cache_salt=b"s",
                load_chunks=1,
                store_start_chunk=1,
                total_chunks=1,
            )
            c35_rev._connector_metadata = ShardioKVConnectorMetadata(requests=[req_load])
            c35_rev.start_load_kv(forward_context=None)

            self.assertTrue(
                torch.equal(kv_bf16_dst[:, 2:6], kv_bf16_src[:, 1:5]),
                "reversed-order mixed group BF16 restoration must be bit-identical",
            )
            self.assertTrue(
                torch.equal(kv_tq35_dst[2:6], kv_tq35_src[1:5]),
                "reversed-order mixed group packed_u8 restoration must be bit-identical",
            )
        finally:
            c35.unregister_kv_caches()
            c35_rev.unregister_kv_caches()

    def test_heterogeneous_hf_config_runtime_error_gemma4_init(self) -> None:
        """Transformers 5.27+ raises AmbiguousGlobalPerLayerAttributeError(RuntimeError) on
        global `num_key_value_heads` / `head_dim` reads for heterogeneous models like Gemma 4,
        and returns a custom `collections.abc.Sequence` view (`_PerLayerConfigView`) from
        `per_layer_config`. `ShardioKVConnector` must resolve dimensions from that view or
        authoritative `model_config` methods before guessing from `num_attention_heads`."""
        import os
        import tempfile
        from collections.abc import Sequence as AbcSequence
        from pathlib import Path
        import shardiokv_vllm.connector as cmod

        class _AmbiguousGlobalPerLayerAttributeError(RuntimeError):
            pass

        class _PerLayerConfigView(AbcSequence):
            """Mimics transformers 5.27+ `_PerLayerConfigView(Sequence)` (not a list/tuple)."""

            def __init__(self, items: List[Any]) -> None:
                self._items = items

            def __getitem__(self, idx: int) -> Any:
                return self._items[idx]

            def __len__(self) -> int:
                return len(self._items)

        class _HeterogeneousHfConfig:
            def __init__(
                self,
                *,
                with_per_layer: bool,
                omit_num_hidden_layers: bool = False,
                partial_per_layer: bool = False,
            ) -> None:
                if not omit_num_hidden_layers:
                    object.__setattr__(self, "num_hidden_layers", 30)
                object.__setattr__(self, "num_attention_heads", 16)
                object.__setattr__(self, "hidden_size", 2816)  # 2816 // 16 = 176 (wrong guess!)
                if partial_per_layer:
                    object.__setattr__(
                        self,
                        "per_layer_config",
                        _PerLayerConfigView(
                            [SimpleNamespace(num_attention_heads=16, hidden_size=2816)] * 30
                        ),
                    )
                elif with_per_layer:
                    object.__setattr__(
                        self,
                        "per_layer_config",
                        _PerLayerConfigView(
                            [
                                SimpleNamespace(num_key_value_heads=8, head_dim=256),
                                SimpleNamespace(num_key_value_heads=2, head_dim=512),
                            ]
                            * 15
                        ),
                    )

            def __getattribute__(self, name: str) -> Any:
                if name in ("num_key_value_heads", "head_dim", "layer_types"):
                    raise _AmbiguousGlobalPerLayerAttributeError(
                        f"Attribute '{name}' differs across layers"
                    )
                return object.__getattribute__(self, name)

        old_env = os.environ.get("SHARDIOKV_LAYER_OVERLAP")
        try:
            os.environ.pop("SHARDIOKV_LAYER_OVERLAP", None)

            # Case 1: populated per-layer KVCacheSpecs + _PerLayerConfigView (non-list Sequence)
            swa_spec = SimpleNamespace(
                block_size=64,
                sliding_window=512,
                num_kv_heads=8,
                head_size=256,
                dtype="bfloat16",
            )
            full_spec = SimpleNamespace(
                block_size=128,
                sliding_window=None,
                num_kv_heads=2,
                head_size=512,
                dtype="bfloat16",
            )
            swa_grp = SimpleNamespace(
                kv_cache_spec=swa_spec,
                layer_names=["model.layers.0.self_attn", "model.layers.1.self_attn"],
                manager_config=SimpleNamespace(params=SimpleNamespace()),
            )
            full_grp = SimpleNamespace(
                kv_cache_spec=full_spec,
                layer_names=["model.layers.5.self_attn"],
                manager_config=SimpleNamespace(params=SimpleNamespace()),
            )
            kv_cfg = SimpleNamespace(
                kv_cache_groups=[swa_grp, full_grp],
                prefix_cacheable_group_ids=(0, 1),
            )

            # Case 2: missing/None KVCacheSpec dimensions across multiple layers -> exercises
            # per-layer index resolution from `_PerLayerConfigView` (layer 0 -> (8, 256),
            # layer 1 -> (2, 512)) and `model_config` fallback precedence when `per_layer_config`
            # is absent!
            sparse_spec = SimpleNamespace(
                block_size=64,
                sliding_window=None,
                num_kv_heads=None,
                head_size=None,
                dtype="bfloat16",
            )
            sparse_kv_cfg = SimpleNamespace(
                kv_cache_groups=[
                    SimpleNamespace(
                        kv_cache_spec=sparse_spec,
                        layer_names=["model.layers.0.self_attn", "model.layers.1.self_attn"],
                        manager_config=SimpleNamespace(params=SimpleNamespace()),
                    )
                ],
                prefix_cacheable_group_ids=(0,),
            )

            for with_per_layer, partial_per_layer, omit_n_layers, cfg_obj, exp_layers, exp_by_layer in (
                # Full specs + _PerLayerConfigView
                (
                    True,
                    False,
                    False,
                    kv_cfg,
                    30,
                    {
                        "model.layers.0.self_attn": (8, 256),
                        "model.layers.5.self_attn": (2, 512),
                    },
                ),
                # Missing spec fields + _PerLayerConfigView: layer 0 MUST get (8, 256) and
                # layer 1 MUST get (2, 512) from `per_layer_config[layer_idx]`, not layer 0 for both!
                (
                    True,
                    False,
                    True,
                    sparse_kv_cfg,
                    30,
                    {
                        "model.layers.0.self_attn": (8, 256),
                        "model.layers.1.self_attn": (2, 512),
                    },
                ),
                # Partial per_layer_config (only num_attention_heads=16 / hidden_size=2816):
                # MUST preserve authoritative model_config (4, 256), never override with (16, 176)!
                (
                    False,
                    True,
                    True,
                    sparse_kv_cfg,
                    30,
                    {
                        "model.layers.0.self_attn": (4, 256),
                        "model.layers.1.self_attn": (4, 256),
                    },
                ),
                # Missing spec fields + NO per_layer_config (must prefer get_total_num_hidden_layers=42,
                # get_total_num_kv_heads=4, get_head_size=256 over num_attention_heads=16 / 2816//16=176!)
                (
                    False,
                    False,
                    True,
                    sparse_kv_cfg,
                    42,
                    {
                        "model.layers.0.self_attn": (4, 256),
                        "model.layers.1.self_attn": (4, 256),
                    },
                ),
            ):
                tmp_tok = tempfile.NamedTemporaryFile("w", delete=False)
                tmp_tok.write("00" * 32)
                tmp_tok.close()
                kv_tcfg = SimpleNamespace(
                    kv_connector_extra_config={
                        "socket_path": "/tmp/fake-gemma4.sock",
                        "token_file": tmp_tok.name,
                        "codec": "Fp8E4m3",
                        "chunk_blocks": 4,
                    }
                )
                mc = SimpleNamespace(
                    model="test/gemma4-heterogeneous",
                    hf_text_config=_HeterogeneousHfConfig(
                        with_per_layer=with_per_layer,
                        omit_num_hidden_layers=omit_n_layers,
                        partial_per_layer=partial_per_layer,
                    ),
                    dtype="bfloat16",
                    get_total_num_hidden_layers=lambda: 42,
                    get_total_num_kv_heads=lambda: 4,
                    get_head_size=lambda: 256,
                )
                vcfg = SimpleNamespace(
                    model_config=mc,
                    cache_config=SimpleNamespace(block_size=128, cache_dtype="auto"),
                    parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                    kv_transfer_config=kv_tcfg,
                )
                orig_cls = cmod.ShardioKvClient
                try:
                    cmod.ShardioKvClient = lambda *a, **kw: _FakeClient()  # type: ignore[assignment]
                    conn = ShardioKVConnector.__new__(ShardioKVConnector)
                    conn._kv_transfer_config = kv_tcfg
                    conn.__init__(vllm_config=vcfg, role=0, kv_cache_config=cfg_obj)
                    self.assertEqual(conn.n_layers, exp_layers)
                    for ln, (exp_kvh, exp_hd) in exp_by_layer.items():
                        grp = conn._layer_to_group[ln]
                        self.assertEqual(
                            (grp.n_kv_heads, grp.head_dim),
                            (exp_kvh, exp_hd),
                            f"mismatch on {ln} (with_per_layer={with_per_layer})",
                        )
                    self.assertFalse(conn._layer_overlap_enabled)
                finally:
                    cmod.ShardioKvClient = orig_cls
                    Path(tmp_tok.name).unlink(missing_ok=True)
        finally:
            if old_env is None:
                os.environ.pop("SHARDIOKV_LAYER_OVERLAP", None)
            else:
                os.environ["SHARDIOKV_LAYER_OVERLAP"] = old_env

    def test_swa_chunk_tokens_auto_aligns_with_sliding_window_gpt_oss(self) -> None:
        """Models like GPT-OSS-20B (block_size=64, sliding_window=128) with default chunk_blocks=4
        (256 tokens) must auto-align chunk_tokens to gcd(256, 128)=128 so SWA eviction boundaries
        land on chunk boundaries and external restores match instead of failing closed to 0."""
        import tempfile
        from pathlib import Path
        import shardiokv_vllm.connector as cmod

        def _make_gpt_oss_conn(*, sliding_window: int, reverse_groups: bool = False) -> ShardioKVConnector:
            full_spec = SimpleNamespace(
                block_size=64,
                sliding_window=None,
                num_kv_heads=8,
                head_size=64,
                dtype="bfloat16",
            )
            swa_spec = SimpleNamespace(
                block_size=64,
                sliding_window=sliding_window,
                num_kv_heads=8,
                head_size=64,
                dtype="bfloat16",
            )
            full_grp = SimpleNamespace(
                kv_cache_spec=full_spec,
                layer_names=["model.layers.1.self_attn"],
                manager_config=SimpleNamespace(params=SimpleNamespace()),
            )
            swa_grp = SimpleNamespace(
                kv_cache_spec=swa_spec,
                layer_names=["model.layers.0.self_attn"],
                manager_config=SimpleNamespace(params=SimpleNamespace()),
            )
            grps = [swa_grp, full_grp] if reverse_groups else [full_grp, swa_grp]
            kv_cfg = SimpleNamespace(kv_cache_groups=grps, prefix_cacheable_group_ids=(0, 1))
            tmp_tok = tempfile.NamedTemporaryFile("w", delete=False)
            tmp_tok.write("00" * 32)
            tmp_tok.close()
            kv_tcfg = SimpleNamespace(
                kv_connector_extra_config={
                    "socket_path": "/tmp/fake-gpt-oss.sock",
                    "token_file": tmp_tok.name,
                    "codec": "Fp8E4m3",
                    "chunk_blocks": 4,  # 4 * 64 = 256 > sliding_window=128
                }
            )
            hf = SimpleNamespace(
                num_hidden_layers=24,
                num_attention_heads=64,
                num_key_value_heads=8,
                head_dim=64,
                hidden_size=4096,
            )
            vcfg = SimpleNamespace(
                model_config=SimpleNamespace(
                    model="test/gpt-oss-20b",
                    hf_config=hf,
                    hf_text_config=hf,
                    dtype="bfloat16",
                ),
                cache_config=SimpleNamespace(block_size=64, cache_dtype="auto"),
                parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                kv_transfer_config=kv_tcfg,
            )
            orig_cls = cmod.ShardioKvClient
            try:
                cmod.ShardioKvClient = lambda *a, **kw: _FakeClient()  # type: ignore[assignment]
                conn = ShardioKVConnector.__new__(ShardioKVConnector)
                conn._kv_transfer_config = kv_tcfg
                conn.__init__(vllm_config=vcfg, role=0, kv_cache_config=kv_cfg)
                return conn
            finally:
                cmod.ShardioKvClient = orig_cls
                Path(tmp_tok.name).unlink(missing_ok=True)

        # GPT-OSS-20B shape: block_size=64, sliding_window=128, chunk_blocks=4 -> aligned to 128 (cb=2)
        conn = _make_gpt_oss_conn(sliding_window=128, reverse_groups=False)
        conn_rev = _make_gpt_oss_conn(sliding_window=128, reverse_groups=True)
        self.assertEqual(conn.chunk_tokens, 128)
        self.assertEqual(conn._chunk_blocks, 2)
        self.assertEqual(conn_rev.chunk_tokens, 128)
        self.assertEqual(conn_rev._chunk_blocks, 2)

        full_g = next(g for g in conn._attn_groups if g.sliding_window is None)
        swa_g = next(g for g in conn._attn_groups if g.sliding_window == 128)
        self.assertEqual(full_g.chunk_blocks, 2)
        self.assertEqual(swa_g.chunk_blocks, 2)

        # Probe an 8-chunk (1024-token) prompt with all full chunks and only trailing SWA chunk [7]
        fake: _FakeClient = conn.client  # type: ignore[assignment]
        token_ids = list(range(1, 1026))
        salt = b"tenant-gpt-oss"
        full_lid = conn._attn_layer_id(full_g.layer_names[0], full_g)
        for k in conn._chunk_keys_hex_for_request(
            token_ids, cache_salt=salt, layer_group_id=full_lid, max_chunks=8, grp=full_g
        ):
            fake.stored[k] = "AttentionKv"
        swa_lid = conn._attn_layer_id(swa_g.layer_names[0], swa_g)
        swa_keys = conn._chunk_keys_hex_for_request(
            token_ids, cache_salt=salt, layer_group_id=swa_lid, max_chunks=8, grp=swa_g
        )
        fake.stored[swa_keys[7]] = "AttentionKv"

        req = SimpleNamespace(
            request_id="req-gpt-oss",
            prompt_token_ids=token_ids,
            all_token_ids=token_ids,
            cache_salt=salt,
        )
        matched, _ = conn.get_num_new_matched_tokens(req, num_computed_tokens=0)
        self.assertEqual(matched, 8 * 128)

        # Non-divisible sliding_window=100 (not a multiple of min_unit=64): keep chunk_tokens=256 safely.
        conn_nondiv = _make_gpt_oss_conn(sliding_window=100)
        self.assertEqual(conn_nondiv.chunk_tokens, 256)
        self.assertEqual(conn_nondiv._chunk_blocks, 4)

        # Heterogeneous SWA block sizes (64 and 128, both sw=512, chunk_blocks=4): chunk_tokens
        # MUST be identical regardless of group enumeration order (512 in both orders).
        def _make_mixed_swa_conn(reverse_order: bool) -> ShardioKVConnector:
            g64 = SimpleNamespace(
                kv_cache_spec=SimpleNamespace(
                    block_size=64, sliding_window=512, num_kv_heads=8, head_size=64, dtype="bfloat16"
                ),
                layer_names=["model.layers.0.self_attn"],
                manager_config=SimpleNamespace(params=SimpleNamespace()),
            )
            g128 = SimpleNamespace(
                kv_cache_spec=SimpleNamespace(
                    block_size=128, sliding_window=512, num_kv_heads=8, head_size=64, dtype="bfloat16"
                ),
                layer_names=["model.layers.1.self_attn"],
                manager_config=SimpleNamespace(params=SimpleNamespace()),
            )
            grps = [g128, g64] if reverse_order else [g64, g128]
            kv_cfg = SimpleNamespace(kv_cache_groups=grps, prefix_cacheable_group_ids=(0, 1))
            tmp_tok = tempfile.NamedTemporaryFile("w", delete=False)
            tmp_tok.write("00" * 32)
            tmp_tok.close()
            kv_tcfg = SimpleNamespace(
                kv_connector_extra_config={
                    "socket_path": "/tmp/fake-mixed-swa.sock",
                    "token_file": tmp_tok.name,
                    "codec": "Fp8E4m3",
                    "chunk_blocks": 4,
                }
            )
            hf = SimpleNamespace(
                num_hidden_layers=2,
                num_attention_heads=16,
                num_key_value_heads=8,
                head_dim=64,
                hidden_size=1024,
            )
            vcfg = SimpleNamespace(
                model_config=SimpleNamespace(
                    model="test/mixed-swa", hf_config=hf, hf_text_config=hf, dtype="bfloat16"
                ),
                cache_config=SimpleNamespace(block_size=64, cache_dtype="auto"),
                parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                kv_transfer_config=kv_tcfg,
            )
            orig_cls = cmod.ShardioKvClient
            try:
                cmod.ShardioKvClient = lambda *a, **kw: _FakeClient()  # type: ignore[assignment]
                c = ShardioKVConnector.__new__(ShardioKVConnector)
                c._kv_transfer_config = kv_tcfg
                c.__init__(vllm_config=vcfg, role=0, kv_cache_config=kv_cfg)
                return c
            finally:
                cmod.ShardioKvClient = orig_cls
                Path(tmp_tok.name).unlink(missing_ok=True)

        c_fwd = _make_mixed_swa_conn(reverse_order=False)
        c_rev = _make_mixed_swa_conn(reverse_order=True)
        self.assertEqual(c_fwd.chunk_tokens, 512)
        self.assertEqual(c_rev.chunk_tokens, 512)


if __name__ == "__main__":
    unittest.main()
