"""vLLM V1 `KVConnectorBase_V1` implementation backed by `shardiokv-daemon`.

Rendered by Keystone (or any vLLM V1 launcher) via:
    --kv-transfer-config '{
        "kv_connector": "ShardioKVConnector",
        "kv_connector_module_path": "shardiokv_vllm.connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "socket_path": "/run/keystone/launch/shardiokv.sock",
            "token_file": "/run/keystone/launch/shardiokv.token",
            "codec": "TurboQuant35",
            "chunk_tokens": 256
        }
    }'
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .client import MemfdPool, ShardioKvClient, derive_chunk_key

try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorMetadata,
    )
except Exception:  # Standalone mode without vLLM imported
    class KVConnectorMetadata:  # type: ignore[no-redef]
        pass

    class KVConnectorBase_V1:  # type: ignore[no-redef]
        def __init__(self, vllm_config: Any = None, role: Any = None):
            self._vllm_config = vllm_config
            self._role = role


@dataclass
class RequestTransferPlan:
    request_id: str
    cache_salt: bytes
    chunk_keys: List[List[int]]
    slot_ids: List[int]
    channel: str = "AttentionKv"


@dataclass
class ShardioKVConnectorMetadata(KVConnectorMetadata):
    loads: List[RequestTransferPlan] = field(default_factory=list)
    saves: List[RequestTransferPlan] = field(default_factory=list)


class ShardioKVConnector(KVConnectorBase_V1):
    """Thin, zero-ABI-dependency vLLM V1 connector talking to `shardiokv-daemon` over UDS + memfd."""

    def __init__(
        self,
        *,
        socket_path: str | Path,
        launch_token_hex: str,
        model_id: str,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: str = "bf16",
        chunk_tokens: int = 256,
        slot_bytes: int = 16384,
        pool_slots: int = 64,
        preferred_codec: str = "TurboQuant35",
        vllm_config: Any = None,
        role: Any = None,
        kv_cache_config: Any = None,
    ):
        if vllm_config is not None:
            super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        else:
            self._vllm_config = None
            self._role = role
            self._kv_cache_config = kv_cache_config
        self.model_digest = hashlib.sha256(model_id.encode("utf-8")).digest()
        self.n_layers = int(n_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.chunk_tokens = int(chunk_tokens)
        self.slot_bytes = int(slot_bytes)
        self.preferred_codec = preferred_codec
        self.layout = {
            "engine_kind": "vllm",
            "dtype": dtype,
            "layout_tag": "NHD",
            "tp_size": 1,
            "kv_rank": 0,
            "head_dim": self.head_dim,
            "n_kv_heads": self.n_kv_heads,
        }
        self.layout_digest = hashlib.sha256(repr(sorted(self.layout.items())).encode("utf-8")).digest()

        self.client = ShardioKvClient(socket_path, launch_token_hex)
        self.hello_ack = self.client.hello(
            engine_id=f"vllm:{model_id}",
            layout=self.layout,
            preferred_codec=preferred_codec,
        )
        self._pool_id = 1
        self._pool: Optional[MemfdPool] = None
        self._pool_slots = int(pool_slots)
        self._active_load_ops: Dict[str, int] = {}
        self._active_save_ops: List[int] = []
        self._pending_loads: List[RequestTransferPlan] = []
        self._pending_saves: List[RequestTransferPlan] = []

    def register_kv_caches(self, kv_caches: Optional[Dict[str, Any]] = None) -> None:
        """Registers a zero-copy `memfd` staging slab with `shardiokv-daemon`."""
        if self._pool is not None:
            self.unregister_kv_caches()
        self._pool = MemfdPool(self._pool_slots, self.slot_bytes)
        self.client.register_memfd_pool(self._pool_id, self._pool)

    def unregister_kv_caches(self) -> None:
        """Releases shared-memory mappings cleanly before engine deep-sleep (`torch-memory-saver`)."""
        if self._pool is not None:
            self.client.unregister_pool(self._pool_id)
            self._pool.close()
            self._pool = None
            self._pool_id += 1

    def _chunk_keys_for_request(
        self,
        token_ids: Sequence[int],
        cache_salt: bytes,
        layer_group_id: int = 0,
        channel: str = "AttentionKv",
    ) -> List[List[int]]:
        n_full = len(token_ids) // self.chunk_tokens
        keys: List[List[int]] = []
        codec = "Passthrough" if channel != "AttentionKv" else self.preferred_codec
        for idx in range(n_full):
            prefix = token_ids[: (idx + 1) * self.chunk_tokens]
            keys.append(
                derive_chunk_key(
                    model_digest=self.model_digest,
                    layout_digest=self.layout_digest,
                    channel_kind=channel,
                    codec_id=codec,
                    layer_group_id=layer_group_id,
                    token_ids=prefix,
                    cache_salt=cache_salt,
                    chunk_token_offset=idx * self.chunk_tokens,
                )
            )
        return keys

    # -- Scheduler-side vLLM V1 hooks ----------------------------------------
    def get_num_new_matched_tokens(
        self,
        token_ids: Sequence[int],
        num_computed_tokens: int,
        cache_salt: bytes = b"",
    ) -> Tuple[int, bool]:
        """Probes `shardiokv-daemon` for longest contiguous cached prefix under `cache_salt`."""
        keys = self._chunk_keys_for_request(token_ids, cache_salt=cache_salt)
        if not keys:
            return 0, False
        present = self.client.batch_exists(keys)
        matched_chunks = 0
        for hit in present:
            if hit:
                matched_chunks += 1
            else:
                break
        matched_tokens = matched_chunks * self.chunk_tokens
        new_matched = max(0, matched_tokens - num_computed_tokens)
        return new_matched, new_matched > 0

    def update_state_after_alloc(
        self,
        request: Any,
        blocks: Any,
        num_external_tokens: int,
    ) -> None:
        """Records scheduler-allocated block IDs for pending external loads."""
        if num_external_tokens <= 0:
            return
        req_id = getattr(request, "request_id", str(request))
        salt_raw = getattr(request, "cache_salt", b"") or b""
        cache_salt = salt_raw.encode("utf-8") if isinstance(salt_raw, str) else bytes(salt_raw)
        token_ids = getattr(request, "prompt_token_ids", ())
        block_ids = list(blocks.get_block_ids()[0]) if hasattr(blocks, "get_block_ids") else list(blocks)
        keys = self._chunk_keys_for_request(token_ids[:num_external_tokens], cache_salt=cache_salt)
        if keys:
            self._pending_loads.append(
                RequestTransferPlan(
                    request_id=req_id,
                    cache_salt=cache_salt,
                    chunk_keys=keys,
                    slot_ids=block_ids[: len(keys)],
                )
            )

    def build_connector_meta(self, scheduler_output: Any = None) -> ShardioKVConnectorMetadata:
        _ = scheduler_output
        meta = ShardioKVConnectorMetadata(
            loads=list(self._pending_loads),
            saves=list(self._pending_saves),
        )
        self._pending_loads.clear()
        self._pending_saves.clear()
        return meta

    # -- Worker-side vLLM V1 hooks -------------------------------------------
    def save_kv_layer(
        self,
        *,
        layer_group_id: int,
        tensor_bytes: bytes,
        token_ids: Sequence[int],
        cache_salt: bytes = b"",
        slot_id: int = 0,
        channel: str = "AttentionKv",
    ) -> int:
        """Stages a layer chunk into the zero-copy `memfd` slab and triggers `StartSave`."""
        assert self._pool is not None, "register_kv_caches() must be called first"
        keys = self._chunk_keys_for_request(
            token_ids, cache_salt=cache_salt, layer_group_id=layer_group_id, channel=channel
        )
        if not keys:
            raise ValueError("token_ids shorter than chunk_tokens")
        self._pool.write_slot(slot_id, tensor_bytes)
        op_id = self.client.start_save(
            [
                {
                    "key": keys[-1],
                    "channel": channel,
                    "pool_id": self._pool_id,
                    "slot_ids": [slot_id],
                    "layer_group_id": layer_group_id,
                    "rope_offset": 0,
                    "cache_salt": list(cache_salt),
                    "model_digest": list(self.model_digest),
                }
            ]
        )
        self._active_save_ops.append(op_id)
        return op_id

    def wait_for_save(self) -> Tuple[int, int]:
        total_raw = 0
        total_comp = 0
        for op_id in self._active_save_ops:
            r, c = self.client.wait_save(op_id)
            total_raw += r
            total_comp += c
        self._active_save_ops.clear()
        return total_raw, total_comp

    def start_load_kv(
        self,
        *,
        request_id: str,
        layer_group_id: int,
        token_ids: Sequence[int],
        cache_salt: bytes = b"",
        slot_id: int = 0,
        channel: str = "AttentionKv",
    ) -> int:
        assert self._pool is not None, "register_kv_caches() must be called first"
        keys = self._chunk_keys_for_request(
            token_ids, cache_salt=cache_salt, layer_group_id=layer_group_id, channel=channel
        )
        op_id = self.client.start_load(
            request_id=request_id,
            transfers=[
                {
                    "key": keys[-1],
                    "channel": channel,
                    "pool_id": self._pool_id,
                    "slot_ids": [slot_id],
                    "layer_group_id": layer_group_id,
                    "rope_offset": 0,
                    "cache_salt": list(cache_salt),
                    "model_digest": list(self.model_digest),
                }
            ],
        )
        self._active_load_ops[f"{request_id}:{layer_group_id}"] = op_id
        return op_id

    def wait_for_layer_load(self, request_id: str, layer_group_id: int, slot_id: int = 0) -> bytes:
        assert self._pool is not None, "register_kv_caches() must be called first"
        op_id = self._active_load_ops.pop(f"{request_id}:{layer_group_id}")
        self.client.wait_layer(op_id, layer_group_id)
        return self._pool.read_slot(slot_id)

    def close(self) -> None:
        self.unregister_kv_caches()
        self.client.close()
