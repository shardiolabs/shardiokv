"""Live vLLM V1 `KVConnectorBase_V1` implementation backed by `shardiokv-daemon`.

Drop-in external connector for vLLM 0.36.0+ V1 engines:
    --kv-transfer-config '{
        "kv_connector": "ShardioKVConnector",
        "kv_connector_module_path": "shardiokv_vllm.connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "socket_path": "/run/shardiokv/shardiokv.sock",
            "token_file": "/run/shardiokv/launch.token",
            "codec": "TurboQuant35",
            "chunk_blocks": 4
        }
    }'

Zero PyTorch C++ ABI build: pure Python + UDS + `memfd` (`SCM_RIGHTS`).
"""

from __future__ import annotations

import contextlib
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .client import MemfdPool, ShardioKvClient, derive_chunk_key

try:
    import torch
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorMetadata,
        KVConnectorRole,
    )
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    _HAS_VLLM = True
except Exception:  # Standalone mode without vLLM imported
    _HAS_VLLM = False
    torch = None  # type: ignore[assignment]

    @contextlib.contextmanager
    def gpu_sync_allowed():  # type: ignore[no-redef]
        yield

    class KVConnectorRole:  # type: ignore[no-redef]
        SCHEDULER = 0
        WORKER = 1

    class KVConnectorMetadata:  # type: ignore[no-redef]
        pass

    class KVConnectorBase_V1:  # type: ignore[no-redef]
        def __init__(self, vllm_config: Any = None, role: Any = None, kv_cache_config: Any = None):
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._connector_metadata: Optional[KVConnectorMetadata] = None

        def _get_connector_metadata(self) -> KVConnectorMetadata:
            assert self._connector_metadata is not None
            return self._connector_metadata


@dataclass
class VllmReqTransfer:
    """Per-request chunk load/save metadata passed from Scheduler to Worker."""

    req_id: str
    token_ids: List[int]
    block_ids: List[int]
    cache_salt: bytes
    is_store: bool
    num_chunks: int


@dataclass
class ShardioKVConnectorMetadata(KVConnectorMetadata):
    requests: List[VllmReqTransfer] = field(default_factory=list)


class ShardioKVConnector(KVConnectorBase_V1):
    """Production vLLM V1 KVConnectorBase_V1 talking to `shardiokv-daemon` over UDS + memfd."""

    if _HAS_VLLM:
        _cache_hit_source = CacheHitSource.HOST

    def __init__(
        self,
        vllm_config: Any = None,
        role: Any = None,
        kv_cache_config: Any = None,
        *,
        # Optional direct-constructor overrides for standalone testing
        socket_path: Optional[str | Path] = None,
        launch_token_hex: Optional[str] = None,
        model_id: Optional[str] = None,
        n_layers: Optional[int] = None,
        n_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        dtype: str = "bf16",
        chunk_tokens: Optional[int] = None,
        slot_bytes: Optional[int] = None,
        pool_slots: int = 64,
        preferred_codec: Optional[str] = None,
    ):
        self._standalone = vllm_config is None
        if not self._standalone:
            super().__init__(
                vllm_config=vllm_config,
                role=role,
                kv_cache_config=kv_cache_config,
            )
            extra = getattr(self._kv_transfer_config, "kv_connector_extra_config", None) or {}
            socket_path = extra.get("socket_path")
            token_file = extra.get("token_file")
            if not socket_path or not token_file:
                raise ValueError(
                    "ShardioKVConnector requires kv_connector_extra_config.socket_path and token_file"
                )
            launch_token_hex = Path(token_file).read_text(encoding="utf-8").strip()
            preferred_codec = extra.get("codec", "TurboQuant35")
            self._block_size = int(vllm_config.cache_config.block_size)
            self._chunk_blocks = int(extra.get("chunk_blocks", 4))
            self.chunk_tokens = self._block_size * self._chunk_blocks

            mc = vllm_config.model_config
            model_id = str(mc.model)
            hf = mc.hf_text_config
            n_layers = int(hf.num_hidden_layers)
            n_kv_heads = int(getattr(hf, "num_key_value_heads", hf.num_attention_heads))
            head_dim = int(getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads))
            elem_bytes = 2  # bf16 / fp16
            slot_bytes = 2 * self._block_size * n_kv_heads * head_dim * elem_bytes
            pool_slots = max(int(extra.get("pool_slots", 64)), self._chunk_blocks)
        else:
            self._vllm_config = None
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._block_size = 16
            self._chunk_blocks = 1
            self.chunk_tokens = int(chunk_tokens or 16)
            assert socket_path is not None and launch_token_hex is not None
            assert model_id is not None and n_layers is not None
            assert n_kv_heads is not None and head_dim is not None
            slot_bytes = int(slot_bytes or 16384)
            preferred_codec = preferred_codec or "TurboQuant35"

        self.model_digest = hashlib.sha256(model_id.encode("utf-8")).digest()
        self.n_layers = int(n_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.slot_bytes = int(slot_bytes)
        self.preferred_codec = str(preferred_codec)

        self.layout = {
            "engine_kind": "vllm",
            "dtype": dtype,
            "layout_tag": "K_THEN_V_NHD",
            "tp_size": 1,
            "kv_rank": 0,
            "head_dim": self.head_dim,
            "n_kv_heads": self.n_kv_heads,
        }
        self.layout_digest = hashlib.sha256(
            repr(sorted(self.layout.items())).encode("utf-8")
        ).digest()

        self.client = ShardioKvClient(socket_path, launch_token_hex)
        self.hello_ack = self.client.hello(
            engine_id=f"vllm:{model_id}",
            layout=self.layout,
            preferred_codec=self.preferred_codec,
        )

        self._pool_id = 1
        self._pool: Optional[MemfdPool] = None
        self._pool_slots = int(pool_slots)
        self._layer_name_to_id: Dict[str, int] = {}
        self._active_load_ops: Dict[str, int] = {}
        self._active_save_ops: List[int] = []
        # Scheduler-side pending state
        self._requests_need_load: Dict[str, Tuple[int, bytes]] = {}
        self._req_salts: Dict[str, bytes] = {}

        # Auto-register worker memfd staging slab in live vLLM worker role
        if not self._standalone and role == KVConnectorRole.WORKER:
            self.register_kv_caches()

    # ------------------------------------------------------------------
    # Pool lifecycle (supports Keystone sleep/wake cleanly)
    # ------------------------------------------------------------------
    def register_kv_caches(self, kv_caches: Optional[Dict[str, Any]] = None) -> None:
        if self._pool is not None:
            self.unregister_kv_caches()
        self._pool = MemfdPool(self._pool_slots, self.slot_bytes)
        self.client.register_memfd_pool(self._pool_id, self._pool)

    def unregister_kv_caches(self) -> None:
        if self._pool is not None:
            self.client.unregister_pool(self._pool_id)
            self._pool.close()
            self._pool = None
            self._pool_id += 1

    def _layer_id(self, layer_name: str) -> int:
        if layer_name not in self._layer_name_to_id:
            # Parse numeric layer index if present (e.g. "model.layers.12.self_attn.attn")
            idx = len(self._layer_name_to_id)
            for part in layer_name.split("."):
                if part.isdigit():
                    idx = int(part)
                    break
            self._layer_name_to_id[layer_name] = idx
        return self._layer_name_to_id[layer_name]

    def _extract_salt(self, obj: Any) -> bytes:
        salt = getattr(obj, "cache_salt", None)
        if not salt:
            return b""
        return salt.encode("utf-8") if isinstance(salt, str) else bytes(salt)

    def _chunk_channel(self, chunk_idx: int) -> str:
        """Keep chunk 0 verbatim (`SinkTailVerbatim`) to protect attention sinks (tokens 0..3)."""
        if not self._standalone and chunk_idx == 0:
            return "SinkTailVerbatim"
        return "AttentionKv"

    def _chunk_keys_for_request(
        self,
        token_ids: Sequence[int],
        cache_salt: bytes,
        layer_group_id: int = 0,
        channel: Optional[str] = None,
        max_chunks: Optional[int] = None,
    ) -> List[List[int]]:
        n_full = len(token_ids) // self.chunk_tokens
        if max_chunks is not None:
            n_full = min(n_full, max_chunks)
        keys: List[List[int]] = []
        for idx in range(n_full):
            ch = channel if channel is not None else self._chunk_channel(idx)
            codec = "Passthrough" if ch != "AttentionKv" else self.preferred_codec
            prefix = token_ids[: (idx + 1) * self.chunk_tokens]
            keys.append(
                derive_chunk_key(
                    model_digest=self.model_digest,
                    layout_digest=self.layout_digest,
                    channel_kind=ch,
                    codec_id=codec,
                    layer_group_id=layer_group_id,
                    token_ids=prefix,
                    cache_salt=cache_salt,
                    chunk_token_offset=idx * self.chunk_tokens,
                )
            )
        return keys

    # ------------------------------------------------------------------
    # Scheduler-side vLLM V1 hooks
    # ------------------------------------------------------------------
    def get_num_new_matched_tokens(
        self,
        request: Any,
        num_computed_tokens: int,
        cache_salt: Optional[bytes] = None,
    ) -> Tuple[int, bool]:
        """Probes `shardiokv-daemon` for longest contiguous cached prefix under `cache_salt`."""
        if isinstance(request, (list, tuple)):
            # Standalone test call signature: (token_ids, num_computed_tokens, cache_salt=...)
            token_ids: Sequence[int] = request
            salt = cache_salt if cache_salt is not None else b""
            max_usable_tokens = len(token_ids)
        else:
            token_ids = request.prompt_token_ids or []
            salt = self._extract_salt(request)
            req_id = getattr(request, "request_id", None)
            if req_id is not None:
                self._req_salts[req_id] = salt
            # Leave at least 1 prompt token for prefill so vLLM emits first-token logits
            max_usable_tokens = max(0, len(token_ids) - 1)

        max_chunks = max_usable_tokens // self.chunk_tokens
        if max_chunks <= 0:
            return 0, False

        # Probe last layer (layer_id = n_layers - 1) so partial saves never false-hit
        probe_layer = 0 if self._standalone else (self.n_layers - 1)
        keys = self._chunk_keys_for_request(
            token_ids, cache_salt=salt, layer_group_id=probe_layer, max_chunks=max_chunks
        )
        present = self.client.batch_exists(keys)
        matched_chunks = 0
        for hit in present:
            if hit:
                matched_chunks += 1
            else:
                break
        matched_tokens = matched_chunks * self.chunk_tokens
        new_matched = max(0, matched_tokens - int(num_computed_tokens))
        return new_matched, False

    def update_state_after_alloc(
        self,
        request: Any,
        blocks: Any,
        num_external_tokens: int,
    ) -> None:
        if num_external_tokens > 0:
            req_id = getattr(request, "request_id", str(request))
            n_chunks = num_external_tokens // self.chunk_tokens
            if n_chunks > 0:
                self._requests_need_load[req_id] = (n_chunks, self._extract_salt(request))

    def build_connector_meta(
        self,
        scheduler_output: Any = None,
    ) -> ShardioKVConnectorMetadata:
        meta = ShardioKVConnectorMetadata()
        if scheduler_output is None:
            return meta

        for new_req in scheduler_output.scheduled_new_reqs:
            token_ids = list(new_req.prompt_token_ids or [])
            block_ids = list(new_req.block_ids[0])
            req_id = new_req.req_id
            if req_id in self._requests_need_load:
                n_chunks, salt = self._requests_need_load.pop(req_id)
                self._req_salts.pop(req_id, None)
                meta.requests.append(
                    VllmReqTransfer(
                        req_id=req_id,
                        token_ids=token_ids,
                        block_ids=block_ids,
                        cache_salt=salt,
                        is_store=False,
                        num_chunks=n_chunks,
                    )
                )
            else:
                salt = self._req_salts.pop(req_id, self._extract_salt(new_req))
                n_chunks = len(token_ids) // self.chunk_tokens
                if n_chunks > 0:
                    meta.requests.append(
                        VllmReqTransfer(
                            req_id=req_id,
                            token_ids=token_ids,
                            block_ids=block_ids,
                            cache_salt=salt,
                            is_store=True,
                            num_chunks=n_chunks,
                        )
                    )

        self._requests_need_load.clear()
        return meta

    # ------------------------------------------------------------------
    # Worker-side vLLM V1 hooks (supports live vLLM AND standalone mode)
    # ------------------------------------------------------------------
    def _pack_blocks_k_then_v(self, kv_blocks: Any) -> bytes:
        """Reorder vLLM standardized [n_blocks, H, N, 2*D] -> [2, H, n_blocks, N, D] (K/V grouped by head)."""
        n_blocks, h, n, c = kv_blocks.shape
        d = c // 2
        t = kv_blocks.reshape(n_blocks, h, n, 2, d).permute(3, 1, 0, 2, 4).contiguous()
        return t.view(torch.uint8).numpy().tobytes()

    def _unpack_blocks_k_then_v(self, raw: bytes, n_blocks: int, layer_shape: Tuple[int, ...], dtype: Any) -> Any:
        # layer_shape is [num_blocks, H, N, 2*D]
        _, h, n, c = layer_shape
        d = c // 2
        t = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(2, h, n_blocks, n, d)
        return t.permute(2, 1, 3, 0, 4).reshape(n_blocks, h, n, c).contiguous()

    def start_load_kv(
        self,
        forward_context: Any = None,
        *,
        # Standalone kwargs
        request_id: Optional[str] = None,
        layer_group_id: Optional[int] = None,
        token_ids: Optional[Sequence[int]] = None,
        cache_salt: bytes = b"",
        slot_id: int = 0,
        channel: str = "AttentionKv",
        **kwargs: Any,
    ) -> Any:
        assert self._pool is not None, "register_kv_caches() must be called first"
        if self._standalone:
            assert request_id is not None and layer_group_id is not None and token_ids is not None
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

        # Live vLLM V1 worker path
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ShardioKVConnectorMetadata)
        if not metadata.requests:
            return

        for req in metadata.requests:
            if req.is_store or req.num_chunks <= 0:
                continue
            for layer_name, layer in forward_context.no_compile_layers.items():
                kv_cache_layer = getattr(layer, "kv_cache", None)
                if kv_cache_layer is None:
                    continue
                if isinstance(kv_cache_layer, (list, tuple)):
                    kv_cache_layer = kv_cache_layer[0]
                lid = self._layer_id(layer_name)
                keys = self._chunk_keys_for_request(
                    req.token_ids,
                    cache_salt=req.cache_salt,
                    layer_group_id=lid,
                    max_chunks=req.num_chunks,
                )
                cb = self._chunk_blocks
                slot_ids = list(range(cb))
                for ci, key in enumerate(keys):
                    ch = self._chunk_channel(ci)
                    op_id = self.client.start_load(
                        request_id=req.req_id,
                        transfers=[
                            {
                                "key": key,
                                "channel": ch,
                                "pool_id": self._pool_id,
                                "slot_ids": slot_ids,
                                "layer_group_id": lid,
                                "rope_offset": ci * self.chunk_tokens,
                                "cache_salt": list(req.cache_salt),
                                "model_digest": list(self.model_digest),
                            }
                        ],
                    )
                    self.client.wait_layer(op_id, lid)
                    raw = b"".join(self._pool.read_slot(s) for s in slot_ids)
                    blk_slice = req.block_ids[ci * cb : (ci + 1) * cb]
                    kv_cpu = self._unpack_blocks_k_then_v(
                        raw, cb, tuple(kv_cache_layer.shape), kv_cache_layer.dtype
                    )
                    with gpu_sync_allowed():
                        kv_gpu = kv_cpu.to(kv_cache_layer.device, non_blocking=True)
                        blk_idx = torch.tensor(blk_slice, dtype=torch.long, device=kv_cache_layer.device)
                        kv_cache_layer[blk_idx] = kv_gpu

    def wait_for_layer_load(
        self,
        layer_name_or_req_id: str,
        layer_group_id: Optional[int] = None,
        slot_id: int = 0,
    ) -> Any:
        if self._standalone:
            assert self._pool is not None and layer_group_id is not None
            op_id = self._active_load_ops.pop(f"{layer_name_or_req_id}:{layer_group_id}")
            self.client.wait_layer(op_id, layer_group_id)
            return self._pool.read_slot(slot_id)
        return None

    def save_kv_layer(
        self,
        layer_name: Optional[str] = None,
        kv_layer: Any = None,
        attn_metadata: Any = None,
        *,
        # Standalone kwargs
        layer_group_id: Optional[int] = None,
        tensor_bytes: Optional[bytes] = None,
        token_ids: Optional[Sequence[int]] = None,
        cache_salt: bytes = b"",
        slot_id: int = 0,
        channel: str = "AttentionKv",
        **kwargs: Any,
    ) -> Any:
        assert self._pool is not None, "register_kv_caches() must be called first"
        if self._standalone:
            assert layer_group_id is not None and tensor_bytes is not None and token_ids is not None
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

        # Live vLLM V1 worker path
        assert layer_name is not None and kv_layer is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ShardioKVConnectorMetadata)
        lid = self._layer_id(layer_name)
        cb = self._chunk_blocks
        slot_ids = list(range(cb))

        for req in metadata.requests:
            if not req.is_store or req.num_chunks <= 0:
                continue
            keys = self._chunk_keys_for_request(
                req.token_ids,
                cache_salt=req.cache_salt,
                layer_group_id=lid,
                max_chunks=req.num_chunks,
            )
            for ci, key in enumerate(keys):
                ch = self._chunk_channel(ci)
                blk_slice = req.block_ids[ci * cb : (ci + 1) * cb]
                with gpu_sync_allowed():
                    blk_idx = torch.tensor(blk_slice, dtype=torch.long, device=kv_layer.device)
                    kv_cpu = kv_layer[blk_idx].detach().cpu()
                raw = self._pack_blocks_k_then_v(kv_cpu)
                for s in slot_ids:
                    off = s * self.slot_bytes
                    self._pool.write_slot(s, raw[off : off + self.slot_bytes])
                op_id = self.client.start_save(
                    [
                        {
                            "key": key,
                            "channel": ch,
                            "pool_id": self._pool_id,
                            "slot_ids": slot_ids,
                            "layer_group_id": lid,
                            "rope_offset": ci * self.chunk_tokens,
                            "cache_salt": list(req.cache_salt),
                            "model_digest": list(self.model_digest),
                        }
                    ]
                )
                self._active_save_ops.append(op_id)

    def wait_for_save(self) -> Any:
        total_raw = 0
        total_comp = 0
        for op_id in self._active_save_ops:
            r, c = self.client.wait_save(op_id)
            total_raw += r
            total_comp += c
        self._active_save_ops.clear()
        if self._standalone:
            return total_raw, total_comp
        return None

    def close(self) -> None:
        self.unregister_kv_caches()
        self.client.close()
