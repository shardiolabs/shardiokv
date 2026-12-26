"""Phase 2 Sparse Offload Bridge (`DC-Box` + compressed L2 NVMe + HiSparse page loading).

Connects sparse-attention models (Qwen4-35B-A3B QSA, DeepSeek MLA, or dense GQA with
page-level Top-K retrieval) to `shardiokv-daemon`'s `SparseAppendBlocks` and
`SparseQueryBlocks` RPCs over zero-copy `memfd`, keeping GPU VRAM O(1) while storing
cold blocks compressed (`TurboQuant35` 4.3x or `KVTC` 14-20x) on `0600` NVMe (`DONTNEED`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .client import MemfdPool, ShardioKvClient


class ShardioSparseOffloadClient:
    """Zero-copy `memfd` sparse-block offload engine backed by `shardiokv-daemon` `DC-Box`."""

    def __init__(
        self,
        *,
        socket_path: str | Path,
        launch_token_hex: str,
        model_id: str,
        n_kv_heads: int,
        head_dim: int,
        tokens_per_block: int = 16,
        max_staging_blocks: int = 64,
        preferred_codec: str = "TurboQuant35",
    ):
        self.model_digest = list(hashlib.sha256(model_id.encode("utf-8")).digest())
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.tokens_per_block = int(tokens_per_block)
        # One block = [2, H, tokens_per_block, D] BF16
        self.slot_bytes = 2 * self.n_kv_heads * self.tokens_per_block * self.head_dim * 2
        self.max_staging_blocks = int(max_staging_blocks)

        self.client = ShardioKvClient(socket_path, launch_token_hex)
        self.client.hello(
            engine_id=f"hisparse:{model_id}",
            layout={
                "engine_kind": "vllm_hisparse",
                "dtype": "bf16",
                "layout_tag": "K_THEN_V_HTD",
                "tp_size": 1,
                "kv_rank": 0,
                "head_dim": self.head_dim,
                "n_kv_heads": self.n_kv_heads,
            },
            preferred_codec=preferred_codec,
        )
        self._pool_id = 201
        self._pool = MemfdPool(self.max_staging_blocks, self.slot_bytes, name="shardiokv_sparse_slab")
        self.client.register_memfd_pool(self._pool_id, self._pool)

    def append_cold_blocks(
        self,
        *,
        session_id: str,
        layer_id: int,
        kv_blocks: torch.Tensor,
        base_token_offset: int,
        cache_salt: bytes = b"",
    ) -> Tuple[int, int, int]:
        """Appends `kv_blocks: [n_blocks, 2, H, tokens_per_block, D]` BF16 into `shardiokv-daemon`."""
        n_blocks = int(kv_blocks.shape[0])
        total_indexed = 0
        total_raw = 0
        total_comp = 0
        cpu_blocks = kv_blocks.detach().cpu().to(torch.bfloat16).contiguous()

        for start in range(0, n_blocks, self.max_staging_blocks):
            end = min(start + self.max_staging_blocks, n_blocks)
            cnt = end - start
            slot_ids = list(range(cnt))
            for i in range(cnt):
                raw = cpu_blocks[start + i].view(torch.uint8).numpy().tobytes()
                self._pool.write_slot(i, raw)
            idx, rb, cb = self.client.sparse_append_blocks(
                session_id=session_id,
                layer_id=layer_id,
                pool_id=self._pool_id,
                slot_ids=slot_ids,
                token_offset=base_token_offset + start * self.tokens_per_block,
                tokens_per_block=self.tokens_per_block,
                cache_salt=cache_salt,
                model_digest=self.model_digest,
            )
            total_indexed += idx
            total_raw += rb
            total_comp += cb
        return total_indexed, total_raw, total_comp

    def query_and_load_blocks(
        self,
        *,
        session_id: str,
        layer_id: int,
        query: torch.Tensor,
        top_ub: int = 4,
        top_mid: int = 2,
        expand_lo: int = -1,
        expand_hi: int = 4,
        max_blocks: int = 16,
        cache_salt: bytes = b"",
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[str, Any], torch.Tensor]:
        """Prunes cold blocks via `DC-Box` (`UB U Midpoint`) and decodes only surviving blocks."""
        q_flat = query.detach().cpu().float().reshape(-1).tolist()
        dst_slots = list(range(min(max_blocks, self.max_staging_blocks)))
        resp = self.client.sparse_query_blocks(
            session_id=session_id,
            layer_id=layer_id,
            query=q_flat,
            top_ub=top_ub,
            top_mid=top_mid,
            expand_lo=expand_lo,
            expand_hi=expand_hi,
            pool_id=self._pool_id,
            dst_slot_ids=dst_slots,
            cache_salt=cache_salt,
        )
        n_sel = len(resp["selected_blocks"])
        if n_sel == 0:
            empty = torch.empty(
                (0, 2, self.n_kv_heads, self.tokens_per_block, self.head_dim),
                dtype=torch.bfloat16,
                device=device or torch.device("cpu"),
            )
            return resp, empty

        raw_cat = b"".join(self._pool.read_slot(i) for i in range(n_sel))
        tensor = torch.frombuffer(bytearray(raw_cat), dtype=torch.bfloat16).reshape(
            n_sel, 2, self.n_kv_heads, self.tokens_per_block, self.head_dim
        )
        if device is not None:
            tensor = tensor.to(device)
        return resp, tensor

    def close(self) -> None:
        if self._pool is not None:
            self.client.unregister_pool(self._pool_id)
            self._pool.close()
            self._pool = None
        self.client.close()
