"""Unit tests for `sink_len`-pinned SWA groups (LastKV / StreamingLLM-SWA / CLA / YOCO) in ShardioKVConnector."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

from shardiokv_vllm.connector import ShardioKVConnector


class _FakeClient:
    """In-memory fake daemon client tracking stored keys and channel names."""

    def __init__(self) -> None:
        self.stored: Dict[Any, str] = {}
        self.supports_hex_keys = True

    def hello(self, **_kwargs: Any) -> Dict[str, Any]:
        return {"hex_keys": True, "retention": "standard"}

    def register_memfd_pool(self, _pool_id: int, _pool: Any) -> None:
        pass

    def batch_exists(self, keys: Sequence[Any]) -> List[bool]:
        return [(tuple(k) if isinstance(k, list) else k) in self.stored for k in keys]

    def start_save(self, transfers: Sequence[Dict[str, Any]]) -> int:
        for tr in transfers:
            k = tr["key"]
            self.stored[tuple(k) if isinstance(k, list) else k] = str(tr.get("channel", "AttentionKv"))
        return 1

    def wait_save(self, _op_id: int) -> Dict[str, Any]:
        return {}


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


if __name__ == "__main__":
    unittest.main()
