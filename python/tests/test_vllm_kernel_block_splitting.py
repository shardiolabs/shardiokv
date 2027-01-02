"""Regression tests for vLLM kernel-block splitting and detached Mamba/GDN prefill checkpoints."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence
from unittest.mock import patch

from shardiokv_vllm.connector import AttnGroupSpec, ShardioKVConnector, _HAS_VLLM

try:
    import torch

    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

_HAS_TORCH_AND_VLLM = _HAS_TORCH and _HAS_VLLM


class _FakeClient:
    """In-memory fake daemon client storing exact slot bytes."""

    def __init__(self, shared_store: Dict[Any, Any] | None = None) -> None:
        if shared_store is None:
            shared_store = {"stored": {}, "payloads": {}}
        self.stored: Dict[Any, str] = shared_store["stored"]
        self.payloads: Dict[Any, List[bytes]] = shared_store["payloads"]
        self.pools: Dict[int, Any] = {}
        self.supports_hex_keys = True
        self.supports_raw_fp8_load = False
        self.retention_mode = "standard"

    def hello(self, **_kwargs: Any) -> Dict[str, Any]:
        return {"hex_keys": True, "retention": self.retention_mode}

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


def _build_hybrid_gdn_connector(
    *,
    block_size: int = 1600,
    kv_dtype: str = "fp8",
    codec: str = "Passthrough",
    chunk_blocks: int = 1,
    num_blocks: int = 16,
    n_kv_heads: int = 4,
    head_dim: int = 16,
    kv_head_major_slots: bool = False,
    tokens_per_state: int = 1,
    shared_store: Dict[Any, Any] | None = None,
    retention_mode: str = "standard",
) -> tuple[ShardioKVConnector, _FakeClient, str]:
    """Build a mocked-client hybrid GDN + FullAttention ShardioKVConnector."""
    mamba_spec = SimpleNamespace(
        block_size=block_size,
        mamba_type="gdn_attn",
        shapes=((3, 128), (4, 8, 8)),
        dtypes=("bfloat16", "float32"),
    )
    attn_spec = SimpleNamespace(
        block_size=block_size,
        sliding_window=None,
        num_kv_heads=n_kv_heads,
        head_size=head_dim,
        dtype="float8_e4m3fn" if kv_dtype == "fp8" else "bfloat16",
        kv_head_major_slots=kv_head_major_slots,
        tokens_per_state=tokens_per_state,
    )
    mamba_grp = SimpleNamespace(
        kv_cache_spec=mamba_spec,
        layer_names=["model.layers.0.linear_attn", "model.layers.1.linear_attn"],
        manager_config=SimpleNamespace(params=SimpleNamespace()),
    )
    attn_grp = SimpleNamespace(
        kv_cache_spec=attn_spec,
        layer_names=["model.layers.3.self_attn"],
        manager_config=SimpleNamespace(params=SimpleNamespace()),
    )
    kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[mamba_grp, attn_grp],
        prefix_cacheable_group_ids=(0, 1),
    )

    tmp_tok = tempfile.NamedTemporaryFile("w", delete=False)
    tmp_tok.write("00" * 32)
    tmp_tok.close()

    kv_transfer_cfg = SimpleNamespace(
        kv_connector_extra_config={
            "socket_path": "/tmp/fake-shardiokv.sock",
            "token_file": tmp_tok.name,
            "codec": codec,
            "chunk_blocks": chunk_blocks,
        }
    )
    vllm_config = SimpleNamespace(
        kv_transfer_config=kv_transfer_cfg,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        cache_config=SimpleNamespace(
            block_size=block_size,
            cache_dtype="fp8" if kv_dtype == "fp8" else "auto",
        ),
        model_config=SimpleNamespace(
            model="test/hybrid-gdn",
            dtype="bfloat16",
            hf_text_config=SimpleNamespace(
                num_hidden_layers=4,
                num_key_value_heads=n_kv_heads,
                num_attention_heads=max(16, n_kv_heads),
                head_dim=head_dim,
                hidden_size=max(256, n_kv_heads * head_dim),
            ),
        ),
    )

    fake_client = _FakeClient(shared_store=shared_store)
    fake_client.retention_mode = retention_mode
    conn = ShardioKVConnector.__new__(ShardioKVConnector)
    conn._kv_transfer_config = kv_transfer_cfg
    with patch("shardiokv_vllm.connector.ShardioKvClient", return_value=fake_client):
        conn.__init__(
            vllm_config=vllm_config,
            role=0,
            kv_cache_config=kv_cache_config,
        )
    return conn, fake_client, tmp_tok.name


class TestVllmKernelBlockSplittingAndMambaCheckpoints(unittest.TestCase):
    def test_infer_kernel_block_splitting_all_layouts(self) -> None:
        conn, _, tok_path = _build_hybrid_gdn_connector(block_size=1600, num_blocks=16)
        self.addCleanup(lambda: os.path.exists(tok_path) and os.unlink(tok_path))
        grp = AttnGroupSpec(
            group_id=1,
            block_size=1600,
            layer_names=["model.layers.3.self_attn"],
            n_kv_heads=4,
            head_dim=256,
        )

        # 5D axis-0: [2, num_blocks * 25, 64, 4, 256]
        t_5d_a0 = SimpleNamespace(ndim=5, shape=(2, 400, 64, 4, 256))
        self.assertEqual(conn._infer_kernel_block_splitting(t_5d_a0, grp), (64, 25))

        # 5D axis-1: [num_blocks * 25, 2, 64, 4, 256]
        t_5d_a1 = SimpleNamespace(ndim=5, shape=(400, 2, 64, 4, 256))
        self.assertEqual(conn._infer_kernel_block_splitting(t_5d_a1, grp), (64, 25))

        # 4D NHD: [num_blocks * 25, 64, 4, 512]
        t_4d_nhd = SimpleNamespace(ndim=4, shape=(400, 64, 4, 512))
        self.assertEqual(conn._infer_kernel_block_splitting(t_4d_nhd, grp), (64, 25))

        # 4D HND: [num_blocks * 25, 4, 64, 512]
        t_4d_hnd = SimpleNamespace(ndim=4, shape=(400, 4, 64, 512))
        self.assertEqual(conn._infer_kernel_block_splitting(t_4d_hnd, grp), (64, 25))

        # 3D MLA: [num_blocks * 25, 64, 576]
        t_3d_mla = SimpleNamespace(ndim=3, shape=(400, 64, 576))
        self.assertEqual(conn._infer_kernel_block_splitting(t_3d_mla, grp), (64, 25))

        # Unsplit (ratio == 1): [2, num_blocks, 1600, 4, 256]
        t_unsplit = SimpleNamespace(ndim=5, shape=(2, 16, 1600, 4, 256))
        self.assertEqual(conn._infer_kernel_block_splitting(t_unsplit, grp), (1600, 1))

        # Fallback via kv_cache_config.num_blocks when dim sizes do not match n_kv_heads.
        t_fallback = SimpleNamespace(ndim=4, shape=(400, 99, 99, 512))
        self.assertEqual(conn._infer_kernel_block_splitting(t_fallback, grp), (64, 25))

        # Compressed MLA (e.g. DeepSeek-V4.1 tokens_per_state=4): unsplit [128, 1, 16, C]
        # with mgr block_size=64 MUST stay ratio=1 (both with and without num_blocks!).
        conn_mla, _, tok_mla = _build_hybrid_gdn_connector(
            block_size=64, num_blocks=128, n_kv_heads=1, head_dim=512, tokens_per_state=4
        )
        self.addCleanup(lambda: os.path.exists(tok_mla) and os.unlink(tok_mla))
        mla_grp = AttnGroupSpec(
            group_id=1,
            block_size=64,
            layer_names=["model.layers.3.self_attn"],
            n_kv_heads=1,
            head_dim=512,
            tokens_per_state=4,
        )
        t_mla_unsplit = SimpleNamespace(ndim=4, shape=(128, 1, 16, 512))
        self.assertEqual(conn_mla._infer_kernel_block_splitting(t_mla_unsplit, mla_grp), (64, 1))
        # Also without kv_cache_config.num_blocks: tokens_per_state=4 prevents false ratio=4!
        conn_mla._kv_cache_config.num_blocks = 0
        self.assertEqual(conn_mla._infer_kernel_block_splitting(t_mla_unsplit, mla_grp), (64, 1))
        # Split compressed MLA (num_blocks=128 -> 256 kernel blocks, 8 states per kernel block):
        conn_mla._kv_cache_config.num_blocks = 128
        t_mla_split = SimpleNamespace(ndim=4, shape=(256, 1, 8, 512))
        self.assertEqual(conn_mla._infer_kernel_block_splitting(t_mla_split, mla_grp), (32, 2))
        # Non-divisible / smaller capacity fails safe to ratio=1.
        t_mla_small = SimpleNamespace(ndim=4, shape=(64, 1, 16, 512))
        self.assertEqual(conn_mla._infer_kernel_block_splitting(t_mla_small, mla_grp), (64, 1))

        # Manager -> kernel block ID expansion.
        self.assertEqual(conn._expand_kernel_block_ids([1, 3], 1), [1, 3])
        self.assertEqual(
            conn._expand_kernel_block_ids([1, 3], 4),
            [4, 5, 6, 7, 12, 13, 14, 15],
        )

    def test_build_connector_meta_captures_detached_boundary_offloads_and_skips_reloaded(self) -> None:
        conn, _, tok_path = _build_hybrid_gdn_connector(block_size=1600, num_blocks=16)
        self.addCleanup(lambda: os.path.exists(tok_path) and os.unlink(tok_path))

        # Prompt of 3300 tokens -> 2 full 1600-token chunks (1600, 3200).
        prompt = list(range(3300))
        req = SimpleNamespace(request_id="r1", prompt_token_ids=prompt, cache_salt="tenant-a")
        self.assertEqual(conn.get_num_new_matched_tokens(req, 0), (0, False))

        # Single-step prefill 0..3300: mamba_blocks=[0, 0, 7] (index 1 is null!), while vLLM
        # exports the exact token-3200 checkpoint to detached block 12 via boundary_state_offloads.
        sched_out = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="r1",
                    prompt_token_ids=prompt,
                    block_ids=[[0, 0, 7], [1, 2, 3]],
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=None,
            num_scheduled_tokens={"r1": 3300},
            finished_req_ids=set(),
            preempted_req_ids=None,
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={"r1": [(0, 12, 3200)]}
            ),
            mamba_prefill_checkpoints={0: {"r1": (3200, 12)}},
        )
        meta = conn.build_connector_meta(sched_out)
        self.assertEqual(len(meta.requests), 1)
        # Deduplicated: (m_gid=0, ci=1, block_id=12) appears exactly once.
        self.assertEqual(meta.requests[0].mamba_checkpoint_saves, [(0, 1, 12)])

        # Also verify mamba_prefill_checkpoints fallback when boundary_state_offloads is absent
        # during a subsequent chunked-prefill step.
        req2 = SimpleNamespace(request_id="r2", prompt_token_ids=prompt, cache_salt="tenant-a")
        conn.get_num_new_matched_tokens(req2, 0)
        step1 = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="r2",
                    prompt_token_ids=prompt,
                    block_ids=[[5], [1]],
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=None,
            num_scheduled_tokens={"r2": 1600},
            finished_req_ids=set(),
            preempted_req_ids=None,
            kv_connector_block_state=None,
            mamba_prefill_checkpoints=None,
        )
        m1 = conn.build_connector_meta(step1)
        self.assertEqual(m1.requests[0].total_chunks, 1)
        self.assertEqual(m1.requests[0].mamba_checkpoint_saves, [])

        step2 = SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["r2"],
                new_block_ids=[[[0, 9], [2, 3]]],
                num_computed_tokens=[1600],
            ),
            num_scheduled_tokens={"r2": 1700},
            finished_req_ids=set(),
            preempted_req_ids=None,
            kv_connector_block_state=None,
            mamba_prefill_checkpoints={0: {"r2": (1600, 14)}},
        )
        m2 = conn.build_connector_meta(step2)
        self.assertEqual(len(m2.requests), 1)
        self.assertEqual(m2.requests[0].store_start_chunk, 1)
        self.assertEqual(m2.requests[0].total_chunks, 2)
        self.assertEqual(m2.requests[0].mamba_checkpoint_saves, [(0, 1, 14)])

        # Warm reload case: already loaded up to chunk 2 (3200 tokens); vLLM re-announces
        # boundary_state_offloads at 3200 -> must NOT emit redundant re-save for ci=1 < store_start=2.
        conn._async_loaded_chunks["r3"] = (2, b"tenant-a")
        warm_step = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="r3",
                    prompt_token_ids=prompt,
                    block_ids=[[0, 8, 9], [4, 5, 6]],
                    num_computed_tokens=3200,
                )
            ],
            scheduled_cached_reqs=None,
            num_scheduled_tokens={"r3": 100},
            finished_req_ids=set(),
            preempted_req_ids=None,
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={"r3": [(0, 8, 3200)]}
            ),
            mamba_prefill_checkpoints=None,
        )
        mw = conn.build_connector_meta(warm_step)
        self.assertEqual(mw.requests, [])

    @unittest.skipUnless(_HAS_TORCH_AND_VLLM, "requires torch and vllm")
    def test_split_kernel_blocks_and_detached_mamba_roundtrip_bit_exact(self) -> None:
        """End-to-end tensor save/load with ratio=4 kernel block splitting + detached Mamba ckpt."""
        shared_store: Dict[Any, Any] = {"stored": {}, "payloads": {}}
        # Manager block_size=64, kernel_block_size=16 => ratio=4 kernel blocks per manager block!
        block_size = 64
        kbs = 16
        ratio = block_size // kbs
        num_mgr_blocks = 12

        conn, _, tok_path = _build_hybrid_gdn_connector(
            block_size=block_size,
            kv_dtype="fp8",
            codec="Passthrough",
            chunk_blocks=1,
            num_blocks=num_mgr_blocks,
            shared_store=shared_store,
        )
        self.addCleanup(lambda: os.path.exists(tok_path) and os.unlink(tok_path))

        # 5D axis-0 FP8 attention tensor: [2, num_mgr_blocks * ratio, kbs, H=4, D=16] (uint8)
        attn_kv = torch.zeros((2, num_mgr_blocks * ratio, kbs, 4, 16), dtype=torch.uint8)
        # Fill manager blocks 1 and 2 (kernel blocks 4..7 and 8..11) with distinct non-zero data.
        # Manager block 0 (kernel blocks 0..3) MUST remain zero (untouched null block)!
        torch.manual_seed(42)
        src_blk1 = torch.randint(1, 250, (2, ratio, kbs, 4, 16), dtype=torch.uint8)
        src_blk2 = torch.randint(1, 250, (2, ratio, kbs, 4, 16), dtype=torch.uint8)
        attn_kv[:, 1 * ratio : 2 * ratio] = src_blk1
        attn_kv[:, 2 * ratio : 3 * ratio] = src_blk2

        # Mamba/GDN recurrent state tensors: (conv_state, ssm_state) for 2 layers.
        # Detached checkpoint sits in block 10 (NOT in req.group_block_ids[0]!).
        m0_conv = torch.zeros((num_mgr_blocks, 3, 128), dtype=torch.bfloat16)
        m0_ssm = torch.zeros((num_mgr_blocks, 4, 8, 8), dtype=torch.float32)
        m1_conv = torch.zeros((num_mgr_blocks, 3, 128), dtype=torch.bfloat16)
        m1_ssm = torch.zeros((num_mgr_blocks, 4, 8, 8), dtype=torch.float32)
        m0_conv[10] = torch.randn((3, 128), dtype=torch.bfloat16)
        m0_ssm[10] = torch.randn((4, 8, 8), dtype=torch.float32)
        m1_conv[10] = torch.randn((3, 128), dtype=torch.bfloat16)
        m1_ssm[10] = torch.randn((4, 8, 8), dtype=torch.float32)

        kv_caches = {
            "model.layers.3.self_attn": attn_kv,
            "model.layers.0.linear_attn": (m0_conv, m0_ssm),
            "model.layers.1.linear_attn": (m1_conv, m1_ssm),
        }
        conn.register_kv_caches(kv_caches)

        grp = conn._primary_attn_group
        assert grp is not None
        self.assertEqual(grp.kernel_block_size, kbs)
        self.assertEqual(grp.kernel_blocks_per_block, ratio)
        self.assertEqual(grp.slot_bytes, 2 * block_size * 4 * 16)

        prompt = list(range(140))  # 2 full 64-token chunks (128 tokens) + 12 tail tokens
        req_save = SimpleNamespace(request_id="save-1", prompt_token_ids=prompt, cache_salt="s1")
        self.assertEqual(conn.get_num_new_matched_tokens(req_save, 0), (0, False))

        # mamba_blocks=[0, 0, 11] (index 1 is null!), detached ckpt at block 10 for 128 tokens.
        sched_save = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="save-1",
                    prompt_token_ids=prompt,
                    block_ids=[[0, 0, 11], [1, 2, 3]],
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=None,
            num_scheduled_tokens={"save-1": 140},
            finished_req_ids=set(),
            preempted_req_ids=None,
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={"save-1": [(0, 10, 128)]}
            ),
            mamba_prefill_checkpoints=None,
        )
        meta_save = conn.build_connector_meta(sched_save)
        conn.bind_connector_metadata(meta_save)
        conn.save_kv_layer("model.layers.3.self_attn", attn_kv)
        conn.wait_for_save()
        conn.clear_connector_metadata()

        # Now probe a returning request under the same salt: MUST match ALL 128 tokens (2/2 chunks)!
        req_load = SimpleNamespace(request_id="load-1", prompt_token_ids=prompt, cache_salt="s1")
        matched_tok, is_async = conn.get_num_new_matched_tokens(req_load, 0)
        self.assertEqual(matched_tok, 128)
        self.assertTrue(is_async)

        # Allocate DIFFERENT destination manager blocks: attn=[5, 6], mamba=[0, 7].
        blocks = SimpleNamespace(get_block_ids=lambda: [[0, 7], [5, 6]])
        conn.update_state_after_alloc(req_load, blocks, matched_tok)
        meta_load = conn.build_connector_meta(None)
        conn.bind_connector_metadata(meta_load)
        conn.start_load_kv(None)
        conn.clear_connector_metadata()

        # Verify bit-exact restoration into kernel blocks 20..23 (mgr 5) and 24..27 (mgr 6)!
        self.assertTrue(torch.equal(attn_kv[:, 5 * ratio : 6 * ratio], src_blk1))
        self.assertTrue(torch.equal(attn_kv[:, 6 * ratio : 7 * ratio], src_blk2))
        # Verify null block (kernel blocks 0..3) and unrelated blocks were NEVER corrupted!
        self.assertEqual(int(attn_kv[:, 0:ratio].sum().item()), 0)
        self.assertEqual(int(attn_kv[:, 3 * ratio : 5 * ratio].sum().item()), 0)

        # Verify detached Mamba checkpoint (block 10) restored bit-exact into block 7!
        self.assertTrue(torch.equal(m0_conv[7], m0_conv[10]))
        self.assertTrue(torch.equal(m0_ssm[7], m0_ssm[10]))
        self.assertTrue(torch.equal(m1_conv[7], m1_conv[10]))
        self.assertTrue(torch.equal(m1_ssm[7], m1_ssm[10]))

    @unittest.skipUnless(_HAS_TORCH_AND_VLLM, "requires torch and vllm")
    def test_split_kernel_blocks_bf16_4d_ktv_roundtrip(self) -> None:
        """Verify 4D NHD BF16 canonical K-then-V round-trip under kernel block splitting."""
        shared_store: Dict[Any, Any] = {"stored": {}, "payloads": {}}
        block_size = 64
        kbs = 16
        ratio = 4
        num_mgr_blocks = 8

        conn, _, tok_path = _build_hybrid_gdn_connector(
            block_size=block_size,
            kv_dtype="bf16",
            codec="Passthrough",
            chunk_blocks=1,
            num_blocks=num_mgr_blocks,
            shared_store=shared_store,
        )
        self.addCleanup(lambda: os.path.exists(tok_path) and os.unlink(tok_path))

        # 4D NHD BF16: [num_mgr_blocks * ratio, kbs, H=4, 2*D=32]
        attn_kv = torch.zeros((num_mgr_blocks * ratio, kbs, 4, 32), dtype=torch.bfloat16)
        torch.manual_seed(7)
        src_blk = torch.randn((ratio, kbs, 4, 32), dtype=torch.bfloat16)
        attn_kv[1 * ratio : 2 * ratio] = src_blk

        m0 = (
            torch.randn((num_mgr_blocks, 3, 128), dtype=torch.bfloat16),
            torch.randn((num_mgr_blocks, 4, 8, 8), dtype=torch.float32),
        )
        m1 = (
            torch.randn((num_mgr_blocks, 3, 128), dtype=torch.bfloat16),
            torch.randn((num_mgr_blocks, 4, 8, 8), dtype=torch.float32),
        )
        conn.register_kv_caches(
            {
                "model.layers.3.self_attn": attn_kv,
                "model.layers.0.linear_attn": m0,
                "model.layers.1.linear_attn": m1,
            }
        )
        grp = conn._primary_attn_group
        assert grp is not None
        self.assertEqual(grp.kernel_block_size, kbs)
        self.assertEqual(grp.kernel_blocks_per_block, ratio)
        self.assertTrue(grp.use_canonical_ktv)

        prompt = list(range(80))
        req_save = SimpleNamespace(request_id="s4d", prompt_token_ids=prompt, cache_salt="s4d")
        conn.get_num_new_matched_tokens(req_save, 0)
        sched_save = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="s4d",
                    prompt_token_ids=prompt,
                    block_ids=[[1], [1]],
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=None,
            num_scheduled_tokens={"s4d": 80},
            finished_req_ids=set(),
            preempted_req_ids=None,
            kv_connector_block_state=None,
            mamba_prefill_checkpoints=None,
        )
        conn.bind_connector_metadata(conn.build_connector_meta(sched_save))
        conn.save_kv_layer("model.layers.3.self_attn", attn_kv)
        conn.wait_for_save()
        conn.clear_connector_metadata()

        req_load = SimpleNamespace(request_id="l4d", prompt_token_ids=prompt, cache_salt="s4d")
        matched_tok, _ = conn.get_num_new_matched_tokens(req_load, 0)
        self.assertEqual(matched_tok, 64)
        blocks = SimpleNamespace(get_block_ids=lambda: [[4], [4]])
        conn.update_state_after_alloc(req_load, blocks, matched_tok)
        conn.bind_connector_metadata(conn.build_connector_meta(None))
        conn.start_load_kv(None)
        conn.clear_connector_metadata()

        self.assertTrue(torch.equal(attn_kv[4 * ratio : 5 * ratio], src_blk))
        self.assertEqual(float(attn_kv[0:ratio].abs().sum().item()), 0.0)

    @unittest.skipUnless(_HAS_TORCH_AND_VLLM, "requires torch and vllm")
    def test_split_4d_hnd_and_5d_axis1_raw_interoperate_with_unsplit_consumer(self) -> None:
        """Split 4D HND and 5D axis-1 raw producers must match unsplit consumers bit-for-bit."""
        block_size = 64
        kbs = 16
        ratio = 4
        num_mgr_blocks = 8
        prompt = list(range(80))

        # --- Case A: 4D HND split [B*4, H=4, kbs=16, C=32] -> unsplit [B, H=4, N=64, C=32] ---
        store_hnd: Dict[Any, Any] = {"stored": {}, "payloads": {}}
        prod_hnd, _, t1 = _build_hybrid_gdn_connector(
            block_size=block_size, kv_dtype="fp8", num_blocks=num_mgr_blocks,
            n_kv_heads=4, head_dim=16, kv_head_major_slots=True, shared_store=store_hnd,
        )
        cons_hnd, _, t2 = _build_hybrid_gdn_connector(
            block_size=block_size, kv_dtype="fp8", num_blocks=num_mgr_blocks,
            n_kv_heads=4, head_dim=16, kv_head_major_slots=True, shared_store=store_hnd,
        )
        self.addCleanup(lambda: os.path.exists(t1) and os.unlink(t1))
        self.addCleanup(lambda: os.path.exists(t2) and os.unlink(t2))

        torch.manual_seed(101)
        # Logical manager block 1: [H=4, N=64, C=32] split into [ratio=4, H=4, kbs=16, C=32].
        logical_hnd = torch.randint(1, 250, (4, block_size, 32), dtype=torch.uint8)
        split_hnd_kv = torch.zeros((num_mgr_blocks * ratio, 4, kbs, 32), dtype=torch.uint8)
        split_hnd_kv[1 * ratio : 2 * ratio] = (
            logical_hnd.reshape(4, ratio, kbs, 32).permute(1, 0, 2, 3).contiguous()
        )
        unsplit_hnd_kv = torch.zeros((num_mgr_blocks, 4, block_size, 32), dtype=torch.uint8)

        m_dummy = (
            torch.zeros((num_mgr_blocks, 3, 128), dtype=torch.bfloat16),
            torch.zeros((num_mgr_blocks, 4, 8, 8), dtype=torch.float32),
        )
        prod_hnd.register_kv_caches(
            {"model.layers.3.self_attn": split_hnd_kv, "model.layers.0.linear_attn": m_dummy, "model.layers.1.linear_attn": m_dummy}
        )
        cons_hnd.register_kv_caches(
            {"model.layers.3.self_attn": unsplit_hnd_kv, "model.layers.0.linear_attn": m_dummy, "model.layers.1.linear_attn": m_dummy}
        )
        req_s = SimpleNamespace(request_id="hnd-s", prompt_token_ids=prompt, cache_salt="hnd")
        prod_hnd.get_num_new_matched_tokens(req_s, 0)
        sched_s = SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="hnd-s", prompt_token_ids=prompt, block_ids=[[1], [1]], num_computed_tokens=0)],
            scheduled_cached_reqs=None, num_scheduled_tokens={"hnd-s": 80},
            finished_req_ids=set(), preempted_req_ids=None,
            kv_connector_block_state=None, mamba_prefill_checkpoints=None,
        )
        prod_hnd.bind_connector_metadata(prod_hnd.build_connector_meta(sched_s))
        prod_hnd.save_kv_layer("model.layers.3.self_attn", split_hnd_kv)
        prod_hnd.wait_for_save()
        prod_hnd.clear_connector_metadata()

        req_l = SimpleNamespace(request_id="hnd-l", prompt_token_ids=prompt, cache_salt="hnd")
        matched, _ = cons_hnd.get_num_new_matched_tokens(req_l, 0)
        self.assertEqual(matched, 64)
        cons_hnd.update_state_after_alloc(req_l, SimpleNamespace(get_block_ids=lambda: [[3], [3]]), matched)
        cons_hnd.bind_connector_metadata(cons_hnd.build_connector_meta(None))
        cons_hnd.start_load_kv(None)
        cons_hnd.clear_connector_metadata()
        self.assertTrue(torch.equal(unsplit_hnd_kv[3], logical_hnd))

        # --- Case B: 5D axis-1 split [B*4, 2, kbs=16, H=4, D=16] -> unsplit [B, 2, N=64, H=4, D=16] ---
        store_5d: Dict[Any, Any] = {"stored": {}, "payloads": {}}
        prod_5d, _, t3 = _build_hybrid_gdn_connector(
            block_size=block_size, kv_dtype="fp8", num_blocks=num_mgr_blocks,
            n_kv_heads=4, head_dim=16, shared_store=store_5d,
        )
        cons_5d, _, t4 = _build_hybrid_gdn_connector(
            block_size=block_size, kv_dtype="fp8", num_blocks=num_mgr_blocks,
            n_kv_heads=4, head_dim=16, shared_store=store_5d,
        )
        self.addCleanup(lambda: os.path.exists(t3) and os.unlink(t3))
        self.addCleanup(lambda: os.path.exists(t4) and os.unlink(t4))

        logical_5d = torch.randint(1, 250, (2, block_size, 4, 16), dtype=torch.uint8)
        split_5d_kv = torch.zeros((num_mgr_blocks * ratio, 2, kbs, 4, 16), dtype=torch.uint8)
        split_5d_kv[1 * ratio : 2 * ratio] = (
            logical_5d.reshape(2, ratio, kbs, 4, 16).permute(1, 0, 2, 3, 4).contiguous()
        )
        unsplit_5d_kv = torch.zeros((num_mgr_blocks, 2, block_size, 4, 16), dtype=torch.uint8)
        prod_5d.register_kv_caches(
            {"model.layers.3.self_attn": split_5d_kv, "model.layers.0.linear_attn": m_dummy, "model.layers.1.linear_attn": m_dummy}
        )
        cons_5d.register_kv_caches(
            {"model.layers.3.self_attn": unsplit_5d_kv, "model.layers.0.linear_attn": m_dummy, "model.layers.1.linear_attn": m_dummy}
        )
        req_s5 = SimpleNamespace(request_id="5d-s", prompt_token_ids=prompt, cache_salt="5d")
        prod_5d.get_num_new_matched_tokens(req_s5, 0)
        sched_s5 = SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="5d-s", prompt_token_ids=prompt, block_ids=[[1], [1]], num_computed_tokens=0)],
            scheduled_cached_reqs=None, num_scheduled_tokens={"5d-s": 80},
            finished_req_ids=set(), preempted_req_ids=None,
            kv_connector_block_state=None, mamba_prefill_checkpoints=None,
        )
        prod_5d.bind_connector_metadata(prod_5d.build_connector_meta(sched_s5))
        prod_5d.save_kv_layer("model.layers.3.self_attn", split_5d_kv)
        prod_5d.wait_for_save()
        prod_5d.clear_connector_metadata()

        req_l5 = SimpleNamespace(request_id="5d-l", prompt_token_ids=prompt, cache_salt="5d")
        matched5, _ = cons_5d.get_num_new_matched_tokens(req_l5, 0)
        self.assertEqual(matched5, 64)
        cons_5d.update_state_after_alloc(req_l5, SimpleNamespace(get_block_ids=lambda: [[4], [4]]), matched5)
        cons_5d.bind_connector_metadata(cons_5d.build_connector_meta(None))
        cons_5d.start_load_kv(None)
        cons_5d.clear_connector_metadata()
        self.assertTrue(torch.equal(unsplit_5d_kv[4], logical_5d))

    @unittest.skipUnless(_HAS_TORCH_AND_VLLM, "requires torch and vllm")
    def test_square_4d_hnd_bf16_interoperates_with_5d_canonical_consumer(self) -> None:
        """Split 4D HND with dim1==dim2==kvh==16 must not swap heads/tokens vs a 5D consumer."""
        block_size = 64
        kbs = 16
        ratio = 4
        n_heads = 16  # Equals kbs (square 4D dims!)
        head_dim = 8
        num_mgr_blocks = 6
        prompt = list(range(80))

        store: Dict[Any, Any] = {"stored": {}, "payloads": {}}
        prod, _, t1 = _build_hybrid_gdn_connector(
            block_size=block_size, kv_dtype="bf16", num_blocks=num_mgr_blocks,
            n_kv_heads=n_heads, head_dim=head_dim, kv_head_major_slots=False, shared_store=store,
        )
        cons, _, t2 = _build_hybrid_gdn_connector(
            block_size=block_size, kv_dtype="bf16", num_blocks=num_mgr_blocks,
            n_kv_heads=n_heads, head_dim=head_dim, kv_head_major_slots=False, shared_store=store,
        )
        self.addCleanup(lambda: os.path.exists(t1) and os.unlink(t1))
        self.addCleanup(lambda: os.path.exists(t2) and os.unlink(t2))

        torch.manual_seed(2027)
        # Ground truth logical [2(K/V), N=64, H=16, D=8]
        logical_kv = torch.randn((2, block_size, n_heads, head_dim), dtype=torch.bfloat16)
        # Pack into split 4D HND: [B*4, H=16, kbs=16, 2*D=16]
        split_4d_hnd = torch.zeros((num_mgr_blocks * ratio, n_heads, kbs, 2 * head_dim), dtype=torch.bfloat16)
        # logical [2, ratio, kbs, H, D] -> [ratio, H, kbs, 2, D] -> [ratio, H, kbs, 2*D]
        split_4d_hnd[1 * ratio : 2 * ratio] = (
            logical_kv.reshape(2, ratio, kbs, n_heads, head_dim)
            .permute(1, 3, 2, 0, 4)
            .reshape(ratio, n_heads, kbs, 2 * head_dim)
            .contiguous()
        )
        # Consumer is unsplit 5D axis-0: [2, B, N=64, H=16, D=8]
        unsplit_5d = torch.zeros((2, num_mgr_blocks, block_size, n_heads, head_dim), dtype=torch.bfloat16)
        m_dummy = (
            torch.zeros((num_mgr_blocks, 3, 128), dtype=torch.bfloat16),
            torch.zeros((num_mgr_blocks, 4, 8, 8), dtype=torch.float32),
        )
        prod.register_kv_caches(
            {"model.layers.3.self_attn": split_4d_hnd, "model.layers.0.linear_attn": m_dummy, "model.layers.1.linear_attn": m_dummy}
        )
        cons.register_kv_caches(
            {"model.layers.3.self_attn": unsplit_5d, "model.layers.0.linear_attn": m_dummy, "model.layers.1.linear_attn": m_dummy}
        )

        with patch.dict(os.environ, {"VLLM_KV_CACHE_LAYOUT": "HND"}):
            req_s = SimpleNamespace(request_id="sq-s", prompt_token_ids=prompt, cache_salt="sq")
            prod.get_num_new_matched_tokens(req_s, 0)
            sched_s = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="sq-s", prompt_token_ids=prompt, block_ids=[[1], [1]], num_computed_tokens=0)],
                scheduled_cached_reqs=None, num_scheduled_tokens={"sq-s": 80},
                finished_req_ids=set(), preempted_req_ids=None,
                kv_connector_block_state=None, mamba_prefill_checkpoints=None,
            )
            prod.bind_connector_metadata(prod.build_connector_meta(sched_s))
            prod.save_kv_layer("model.layers.3.self_attn", split_4d_hnd)
            prod.wait_for_save()
            prod.clear_connector_metadata()

            req_l = SimpleNamespace(request_id="sq-l", prompt_token_ids=prompt, cache_salt="sq")
            matched, _ = cons.get_num_new_matched_tokens(req_l, 0)
            self.assertEqual(matched, 64)
            cons.update_state_after_alloc(req_l, SimpleNamespace(get_block_ids=lambda: [[2], [2]]), matched)
            cons.bind_connector_metadata(cons.build_connector_meta(None))
            cons.start_load_kv(None)
            cons.clear_connector_metadata()

        self.assertTrue(torch.equal(unsplit_5d[:, 2], logical_kv))


if __name__ == "__main__":
    unittest.main()
