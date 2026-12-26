"""Live vLLM V1 `KVConnectorBase_V1` implementation backed by `shardiokv-daemon`.

Drop-in external connector for vLLM 0.35.0+ / 0.36.0+ V1 engines:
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

Features:
- Zero PyTorch C++ ABI build: pure Python stdlib + UDS + `memfd` (`SCM_RIGHTS`).
- Batched per-layer GPU<->CPU copies and batched `StartSave`/`StartLoad` UDS RPCs
  (exploiting Rayon multi-core parallel compression/decompression in `shardiokv-daemon`).
- Hybrid model safety (e.g. Qwen3.8-27B / Qwen4-35B-A3B): full-attention KV layers use
  compressed `AttentionKv` (with chunk 0 verbatim `SinkTailVerbatim`), while linear-attention /
  Mamba / Gated DeltaNet recurrent state groups stay 100% lossless on `RecurrentState`.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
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
    # Per KV-cache group block IDs (group 0 = attention; optional group 1 = Mamba/GDN)
    group_block_ids: List[List[int]]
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
        pool_slots: int = 256,
        preferred_codec: Optional[str] = None,
    ):
        self._standalone = vllm_config is None
        self._attn_group_id: int = 0
        self._mamba_group_id: Optional[int] = None
        self._attn_block_size: int = 16
        self._mamba_block_size: Optional[int] = None
        self._attn_layer_names: List[str] = []
        self._mamba_layer_names: List[str] = []
        self._probe_layer_id: int = 0
        self._registered_kv_caches: Dict[str, Any] = {}
        self._mamba_pool_id: int = 1000
        self._mamba_pool: Optional[MemfdPool] = None
        self._mamba_slot_bytes: int = 0
        self._mamba_pool_slots: int = 16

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
            self._attn_block_size = self._block_size
            self._chunk_blocks = int(extra.get("chunk_blocks", 4))

            # Inspect KV cache groups to support both pure attention and hybrid GDN/Mamba models.
            groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
            for gid, grp in enumerate(groups):
                spec = getattr(grp, "kv_cache_spec", None)
                spec_name = type(spec).__name__.lower() if spec is not None else ""
                layer_names = list(getattr(grp, "layer_names", []) or [])
                if "mamba" in spec_name or "linear" in spec_name:
                    self._mamba_group_id = gid
                    self._mamba_block_size = int(getattr(spec, "block_size", self._block_size))
                    self._mamba_layer_names = layer_names
                elif "attention" in spec_name or not self._attn_layer_names:
                    self._attn_group_id = gid
                    self._attn_block_size = int(getattr(spec, "block_size", self._block_size))
                    self._attn_layer_names = layer_names

            base_chunk = self._attn_block_size * self._chunk_blocks
            if self._mamba_block_size is not None and self._mamba_block_size > 0:
                self.chunk_tokens = math.lcm(base_chunk, self._mamba_block_size)
                self._chunk_blocks = self.chunk_tokens // self._attn_block_size
            else:
                self.chunk_tokens = base_chunk

            mc = vllm_config.model_config
            model_id = str(mc.model)
            hf = mc.hf_text_config
            n_layers = int(hf.num_hidden_layers)
            n_kv_heads = int(getattr(hf, "num_key_value_heads", hf.num_attention_heads))
            head_dim = int(getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads))
            elem_bytes = 2  # bf16 / fp16
            slot_bytes = 2 * self._attn_block_size * n_kv_heads * head_dim * elem_bytes
            pool_slots = max(int(extra.get("pool_slots", 256)), self._chunk_blocks * 4)

            # Determine the last full-attention layer ID for existence probing.
            layer_types = getattr(hf, "layer_types", None)
            if self._attn_layer_names:
                self._probe_layer_id = self._parse_layer_idx(self._attn_layer_names[-1], n_layers - 1)
            elif layer_types:
                full_idxs = [i for i, t in enumerate(layer_types) if "full" in str(t) or "attention" == str(t)]
                self._probe_layer_id = full_idxs[-1] if full_idxs else (n_layers - 1)
            else:
                self._probe_layer_id = n_layers - 1
        else:
            self._vllm_config = None
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._block_size = 16
            self._attn_block_size = 16
            self._chunk_blocks = 1
            self.chunk_tokens = int(chunk_tokens or 16)
            assert socket_path is not None and launch_token_hex is not None
            assert model_id is not None and n_layers is not None
            assert n_kv_heads is not None and head_dim is not None
            slot_bytes = int(slot_bytes or 16384)
            preferred_codec = preferred_codec or "TurboQuant35"
            self._probe_layer_id = 0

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

        self.client = ShardioKvClient(socket_path, launch_token_hex, timeout_s=60.0)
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
        self._requests_need_load: Dict[str, Tuple[int, bytes]] = {}
        self._req_salts: Dict[str, bytes] = {}

        if not self._standalone and role == KVConnectorRole.WORKER:
            self.register_kv_caches()

    # ------------------------------------------------------------------
    # Pool lifecycle (supports Keystone sleep/wake & hybrid GDN/Mamba)
    # ------------------------------------------------------------------
    def register_kv_caches(self, kv_caches: Optional[Dict[str, Any]] = None) -> None:
        if self._pool is not None:
            self.unregister_kv_caches()
        if kv_caches:
            self._registered_kv_caches = dict(kv_caches)
            # Refresh attention slot_bytes from actual registered attention layer if available.
            for lname in self._attn_layer_names or list(kv_caches.keys()):
                layer = kv_caches.get(lname)
                if layer is None or isinstance(layer, (list, tuple)):
                    continue
                if hasattr(layer, "shape") and len(layer.shape) == 4:
                    # [num_blocks, H, N, 2*D]
                    self.slot_bytes = int(layer[0].numel() * layer.element_size())
                    break
                if hasattr(layer, "shape") and len(layer.shape) == 5 and layer.shape[0] == 2:
                    # [2, num_blocks, N, H, D]
                    self.slot_bytes = int(2 * layer[0, 0].numel() * layer.element_size())
                    break

            # Detect Mamba/GDN recurrent state tensor size for lossless ChannelKind::RecurrentState pool.
            if self._mamba_layer_names:
                sample = kv_caches.get(self._mamba_layer_names[0])
                if sample is not None:
                    self._mamba_slot_bytes = self._recurrent_block_bytes(sample)
                    if self._mamba_slot_bytes > 0:
                        self._mamba_pool = MemfdPool(
                            self._mamba_pool_slots,
                            self._mamba_slot_bytes,
                            name="shardiokv_mamba_slab",
                        )
                        self.client.register_memfd_pool(self._mamba_pool_id, self._mamba_pool)

        self._pool = MemfdPool(self._pool_slots, self.slot_bytes)
        self.client.register_memfd_pool(self._pool_id, self._pool)

    def unregister_kv_caches(self) -> None:
        if self._pool is not None:
            self.client.unregister_pool(self._pool_id)
            self._pool.close()
            self._pool = None
            self._pool_id += 1
        if self._mamba_pool is not None:
            self.client.unregister_pool(self._mamba_pool_id)
            self._mamba_pool.close()
            self._mamba_pool = None
            self._mamba_pool_id += 1

    @staticmethod
    def _parse_layer_idx(layer_name: str, fallback: int) -> int:
        for part in layer_name.split("."):
            if part.isdigit():
                return int(part)
        return fallback

    def _layer_id(self, layer_name: str) -> int:
        if layer_name not in self._layer_name_to_id:
            self._layer_name_to_id[layer_name] = self._parse_layer_idx(
                layer_name, len(self._layer_name_to_id)
            )
        return self._layer_name_to_id[layer_name]

    @staticmethod
    def _recurrent_block_bytes(layer_cache: Any) -> int:
        if isinstance(layer_cache, (list, tuple)):
            return sum(int(t[0].numel() * t.element_size()) for t in layer_cache)
        if hasattr(layer_cache, "shape"):
            return int(layer_cache[0].numel() * layer_cache.element_size())
        return 0

    @staticmethod
    def _pack_recurrent_blocks(layer_cache: Any, block_ids: List[int]) -> List[bytes]:
        tensors = layer_cache if isinstance(layer_cache, (list, tuple)) else (layer_cache,)
        with gpu_sync_allowed():
            dev = tensors[0].device
            idx = torch.tensor(block_ids, dtype=torch.long, device=dev)
            cpu_slices = [t[idx].detach().contiguous().cpu().view(torch.uint8).numpy() for t in tensors]
        out: List[bytes] = []
        for bi in range(len(block_ids)):
            out.append(b"".join(arr[bi].tobytes() for arr in cpu_slices))
        return out

    @staticmethod
    def _unpack_recurrent_blocks(layer_cache: Any, block_ids: List[int], raw_blocks: List[bytes]) -> None:
        tensors = layer_cache if isinstance(layer_cache, (list, tuple)) else (layer_cache,)
        n = len(block_ids)
        sizes = [int(t[0].numel() * t.element_size()) for t in tensors]
        dev = tensors[0].device
        with gpu_sync_allowed():
            idx = torch.tensor(block_ids, dtype=torch.long, device=dev)
            offset = 0
            for t, sz in zip(tensors, sizes):
                joined = b"".join(rb[offset : offset + sz] for rb in raw_blocks)
                arr = torch.frombuffer(bytearray(joined), dtype=t.dtype).reshape((n,) + tuple(t.shape[1:]))
                t[idx] = arr.to(dev, non_blocking=True)
                offset += sz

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
            token_ids: Sequence[int] = request
            salt = cache_salt if cache_salt is not None else b""
            max_usable_tokens = len(token_ids)
        else:
            token_ids = request.prompt_token_ids or []
            salt = self._extract_salt(request)
            req_id = getattr(request, "request_id", None)
            if req_id is not None:
                self._req_salts[req_id] = salt
            max_usable_tokens = max(0, len(token_ids) - 1)

        max_chunks = max_usable_tokens // self.chunk_tokens
        if max_chunks <= 0:
            return 0, False

        # Probe last full-attention layer (and last Mamba/GDN layer if hybrid) so partial saves never false-hit.
        keys = self._chunk_keys_for_request(
            token_ids, cache_salt=salt, layer_group_id=self._probe_layer_id, max_chunks=max_chunks
        )
        present = self.client.batch_exists(keys)
        if self._mamba_layer_names:
            mamba_probe_lid = self._parse_layer_idx(self._mamba_layer_names[-1], self.n_layers - 1)
            mamba_keys = self._chunk_keys_for_request(
                token_ids,
                cache_salt=salt,
                layer_group_id=mamba_probe_lid,
                channel="RecurrentState",
                max_chunks=max_chunks,
            )
            mamba_present = self.client.batch_exists(mamba_keys)
            present = [a and b for a, b in zip(present, mamba_present)]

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
            group_block_ids = [list(g) for g in new_req.block_ids]
            req_id = new_req.req_id
            if req_id in self._requests_need_load:
                n_chunks, salt = self._requests_need_load.pop(req_id)
                self._req_salts.pop(req_id, None)
                meta.requests.append(
                    VllmReqTransfer(
                        req_id=req_id,
                        token_ids=token_ids,
                        group_block_ids=group_block_ids,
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
                            group_block_ids=group_block_ids,
                            cache_salt=salt,
                            is_store=True,
                            num_chunks=n_chunks,
                        )
                    )

        self._requests_need_load.clear()
        return meta

    # ------------------------------------------------------------------
    # Worker-side tensor packing (4D [B,H,N,2*D] & 5D [2,B,N,H,D])
    # ------------------------------------------------------------------
    def _pack_chunks_k_then_v(self, kv_all_cpu: Any, n_chunks: int, cb: int) -> List[bytes]:
        """Pack [n_chunks * cb, ...] CPU tensor into per-chunk [2, H, cb, N, D] byte slabs."""
        if kv_all_cpu.ndim == 4:
            # Standardized vLLM 4D: [total_blocks, H, N, 2*D]
            total_b, h, n, c = kv_all_cpu.shape
            d = c // 2
            t = (
                kv_all_cpu.reshape(n_chunks, cb, h, n, 2, d)
                .permute(0, 4, 2, 1, 3, 5)
                .contiguous()
                .view(torch.uint8)
                .numpy()
            )
            return [t[i].tobytes() for i in range(n_chunks)]
        if kv_all_cpu.ndim == 5 and kv_all_cpu.shape[0] == 2:
            # Legacy/alt 5D: [2, total_blocks, N, H, D]
            _, total_b, n, h, d = kv_all_cpu.shape
            t = (
                kv_all_cpu.reshape(2, n_chunks, cb, n, h, d)
                .permute(1, 0, 4, 2, 3, 5)
                .contiguous()
                .view(torch.uint8)
                .numpy()
            )
            return [t[i].tobytes() for i in range(n_chunks)]
        raise ValueError(f"Unsupported attention KV cache tensor shape: {tuple(kv_all_cpu.shape)}")

    def _unpack_chunks_k_then_v(
        self, raw_joined: bytes, n_chunks: int, cb: int, layer_shape: Tuple[int, ...], dtype: Any
    ) -> Any:
        if len(layer_shape) == 4:
            _, h, n, c = layer_shape
            d = c // 2
            t = torch.frombuffer(bytearray(raw_joined), dtype=dtype).reshape(n_chunks, 2, h, cb, n, d)
            return t.permute(0, 3, 2, 4, 1, 5).reshape(n_chunks * cb, h, n, c).contiguous()
        if len(layer_shape) == 5 and layer_shape[0] == 2:
            _, _, n, h, d = layer_shape
            t = torch.frombuffer(bytearray(raw_joined), dtype=dtype).reshape(n_chunks, 2, h, cb, n, d)
            return t.permute(1, 0, 3, 4, 2, 5).reshape(2, n_chunks * cb, n, h, d).contiguous()
        raise ValueError(f"Unsupported attention KV cache tensor shape: {layer_shape}")

    def _gather_attn_blocks_cpu(self, kv_layer: Any, block_ids: List[int]) -> Any:
        with gpu_sync_allowed():
            blk_idx = torch.tensor(block_ids, dtype=torch.long, device=kv_layer.device)
            if kv_layer.ndim == 5 and kv_layer.shape[0] == 2:
                return kv_layer[:, blk_idx].detach().cpu()
            return kv_layer[blk_idx].detach().cpu()

    def _scatter_attn_blocks_gpu(self, kv_layer: Any, block_ids: List[int], kv_cpu: Any) -> None:
        with gpu_sync_allowed():
            blk_idx = torch.tensor(block_ids, dtype=torch.long, device=kv_layer.device)
            kv_gpu = kv_cpu.to(kv_layer.device, non_blocking=True)
            if kv_layer.ndim == 5 and kv_layer.shape[0] == 2:
                kv_layer[:, blk_idx] = kv_gpu
            else:
                kv_layer[blk_idx] = kv_gpu

    def _iter_attention_layers(self, forward_context: Any) -> List[Tuple[str, Any]]:
        if self._attn_layer_names and self._registered_kv_caches:
            return [
                (lname, self._registered_kv_caches[lname])
                for lname in self._attn_layer_names
                if lname in self._registered_kv_caches
            ]
        out: List[Tuple[str, Any]] = []
        for layer_name, layer in forward_context.no_compile_layers.items():
            kv_cache_layer = getattr(layer, "kv_cache", None)
            if kv_cache_layer is None:
                continue
            if isinstance(kv_cache_layer, (list, tuple)):
                kv_cache_layer = kv_cache_layer[0]
            out.append((layer_name, kv_cache_layer))
        return out

    # ------------------------------------------------------------------
    # Worker-side vLLM V1 hooks (supports live vLLM AND standalone mode)
    # ------------------------------------------------------------------
    def start_load_kv(
        self,
        forward_context: Any = None,
        *,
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

        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ShardioKVConnectorMetadata)
        if not metadata.requests:
            return

        cb = self._chunk_blocks
        max_batch_chunks = max(1, self._pool.num_slots // cb)
        attn_layers = self._iter_attention_layers(forward_context)

        for req in metadata.requests:
            if req.is_store or req.num_chunks <= 0:
                continue
            attn_blocks = req.group_block_ids[self._attn_group_id]

            # 1. Load compressed Full-Attention KV layers in large batched RPCs.
            for layer_name, kv_cache_layer in attn_layers:
                lid = self._layer_id(layer_name)
                keys = self._chunk_keys_for_request(
                    req.token_ids,
                    cache_salt=req.cache_salt,
                    layer_group_id=lid,
                    max_chunks=req.num_chunks,
                )
                for start_ci in range(0, len(keys), max_batch_chunks):
                    end_ci = min(len(keys), start_ci + max_batch_chunks)
                    batch_n = end_ci - start_ci
                    transfers = []
                    for bi, ci in enumerate(range(start_ci, end_ci)):
                        s0 = bi * cb
                        transfers.append(
                            {
                                "key": keys[ci],
                                "channel": self._chunk_channel(ci),
                                "pool_id": self._pool_id,
                                "slot_ids": list(range(s0, s0 + cb)),
                                "layer_group_id": lid,
                                "rope_offset": ci * self.chunk_tokens,
                                "cache_salt": list(req.cache_salt),
                                "model_digest": list(self.model_digest),
                            }
                        )
                    op_id = self.client.start_load(request_id=req.req_id, transfers=transfers)
                    self.client.wait_layer(op_id, lid)
                    total_bytes = batch_n * cb * self.slot_bytes
                    raw_joined = bytes(self._pool.mm[:total_bytes])
                    kv_cpu = self._unpack_chunks_k_then_v(
                        raw_joined, batch_n, cb, tuple(kv_cache_layer.shape), kv_cache_layer.dtype
                    )
                    blk_slice = attn_blocks[start_ci * cb : end_ci * cb]
                    self._scatter_attn_blocks_gpu(kv_cache_layer, blk_slice, kv_cpu)

            # 2. Load hybrid Mamba/GDN recurrent state layers 100% LOSSLESS (ChannelKind::RecurrentState).
            if (
                self._mamba_group_id is not None
                and self._mamba_pool is not None
                and self._mamba_block_size is not None
                and self._mamba_group_id < len(req.group_block_ids)
            ):
                mamba_blocks = req.group_block_ids[self._mamba_group_id]
                mcb = max(1, self.chunk_tokens // self._mamba_block_size)
                # Only the boundary block at the end of the matched prefix is needed for recurrent state,
                # plus any aligned prefix blocks within req.num_chunks.
                m_batch_cap = max(1, self._mamba_pool.num_slots)
                for lname in self._mamba_layer_names:
                    layer_cache = self._registered_kv_caches.get(lname)
                    if layer_cache is None:
                        continue
                    lid = self._layer_id(lname)
                    m_keys = self._chunk_keys_for_request(
                        req.token_ids,
                        cache_salt=req.cache_salt,
                        layer_group_id=lid,
                        channel="RecurrentState",
                        max_chunks=req.num_chunks,
                    )
                    for start_ci in range(0, len(m_keys), m_batch_cap):
                        end_ci = min(len(m_keys), start_ci + m_batch_cap)
                        batch_n = end_ci - start_ci
                        transfers = []
                        dst_blocks = []
                        for bi, ci in enumerate(range(start_ci, end_ci)):
                            mb_idx = (ci + 1) * mcb - 1
                            if mb_idx >= len(mamba_blocks):
                                break
                            dst_blocks.append(mamba_blocks[mb_idx])
                            transfers.append(
                                {
                                    "key": m_keys[ci],
                                    "channel": "RecurrentState",
                                    "pool_id": self._mamba_pool_id,
                                    "slot_ids": [bi],
                                    "layer_group_id": lid,
                                    "rope_offset": ci * self.chunk_tokens,
                                    "cache_salt": list(req.cache_salt),
                                    "model_digest": list(self.model_digest),
                                }
                            )
                        if not transfers:
                            continue
                        op_id = self.client.start_load(request_id=req.req_id, transfers=transfers)
                        self.client.wait_layer(op_id, lid)
                        raw_blocks = [self._mamba_pool.read_slot(bi) for bi in range(len(transfers))]
                        self._unpack_recurrent_blocks(layer_cache, dst_blocks, raw_blocks)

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

        assert layer_name is not None and kv_layer is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ShardioKVConnectorMetadata)
        lid = self._layer_id(layer_name)
        cb = self._chunk_blocks
        max_batch_chunks = max(1, self._pool.num_slots // cb)

        for req in metadata.requests:
            if not req.is_store or req.num_chunks <= 0:
                continue
            attn_blocks = req.group_block_ids[self._attn_group_id]
            keys = self._chunk_keys_for_request(
                req.token_ids,
                cache_salt=req.cache_salt,
                layer_group_id=lid,
                max_chunks=req.num_chunks,
            )
            total_blocks = len(keys) * cb
            # Single GPU -> CPU copy for the entire layer!
            kv_all_cpu = self._gather_attn_blocks_cpu(kv_layer, attn_blocks[:total_blocks])
            chunk_blobs = self._pack_chunks_k_then_v(kv_all_cpu, len(keys), cb)

            for start_ci in range(0, len(keys), max_batch_chunks):
                end_ci = min(len(keys), start_ci + max_batch_chunks)
                transfers = []
                joined = b"".join(chunk_blobs[start_ci:end_ci])
                self._pool.mm[: len(joined)] = joined
                for bi, ci in enumerate(range(start_ci, end_ci)):
                    s0 = bi * cb
                    transfers.append(
                        {
                            "key": keys[ci],
                            "channel": self._chunk_channel(ci),
                            "pool_id": self._pool_id,
                            "slot_ids": list(range(s0, s0 + cb)),
                            "layer_group_id": lid,
                            "rope_offset": ci * self.chunk_tokens,
                            "cache_salt": list(req.cache_salt),
                            "model_digest": list(self.model_digest),
                        }
                    )
                op_id = self.client.start_save(transfers)
                self._active_save_ops.append(op_id)

    def _save_recurrent_layers_if_needed(self) -> None:
        if (
            self._standalone
            or self._mamba_group_id is None
            or self._mamba_pool is None
            or self._mamba_block_size is None
        ):
            return
        metadata = self._connector_metadata
        if not isinstance(metadata, ShardioKVConnectorMetadata) or not metadata.requests:
            return
        mcb = max(1, self.chunk_tokens // self._mamba_block_size)
        m_batch_cap = max(1, self._mamba_pool.num_slots)

        for req in metadata.requests:
            if not req.is_store or req.num_chunks <= 0:
                continue
            if self._mamba_group_id >= len(req.group_block_ids):
                continue
            mamba_blocks = req.group_block_ids[self._mamba_group_id]
            for lname in self._mamba_layer_names:
                layer_cache = self._registered_kv_caches.get(lname)
                if layer_cache is None:
                    continue
                lid = self._layer_id(lname)
                m_keys = self._chunk_keys_for_request(
                    req.token_ids,
                    cache_salt=req.cache_salt,
                    layer_group_id=lid,
                    channel="RecurrentState",
                    max_chunks=req.num_chunks,
                )
                src_blocks = []
                valid_cis = []
                for ci in range(len(m_keys)):
                    mb_idx = (ci + 1) * mcb - 1
                    if mb_idx < len(mamba_blocks):
                        src_blocks.append(mamba_blocks[mb_idx])
                        valid_cis.append(ci)
                if not src_blocks:
                    continue
                raw_blocks = self._pack_recurrent_blocks(layer_cache, src_blocks)
                for start_i in range(0, len(valid_cis), m_batch_cap):
                    end_i = min(len(valid_cis), start_i + m_batch_cap)
                    transfers = []
                    for bi, idx in enumerate(range(start_i, end_i)):
                        ci = valid_cis[idx]
                        self._mamba_pool.write_slot(bi, raw_blocks[idx])
                        transfers.append(
                            {
                                "key": m_keys[ci],
                                "channel": "RecurrentState",
                                "pool_id": self._mamba_pool_id,
                                "slot_ids": [bi],
                                "layer_group_id": lid,
                                "rope_offset": ci * self.chunk_tokens,
                                "cache_salt": list(req.cache_salt),
                                "model_digest": list(self.model_digest),
                            }
                        )
                    op_id = self.client.start_save(transfers)
                    self._active_save_ops.append(op_id)

    def wait_for_save(self) -> Any:
        self._save_recurrent_layers_if_needed()
        total_raw = 0
        total_comp = 0
        for op_id in self._active_save_ops:
            r, c = self.client.wait_save(op_id, timeout_ms=30000)
            total_raw += r
            total_comp += c
        self._active_save_ops.clear()
        if self._standalone:
            return total_raw, total_comp
        return None

    def close(self) -> None:
        self.unregister_kv_caches()
        self.client.close()
