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
import os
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
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
    except ImportError:
        class SupportsHMA:  # type: ignore[no-redef]
            pass
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    _HAS_VLLM = True
except Exception:  # Standalone mode without vLLM imported
    _HAS_VLLM = False
    torch = None  # type: ignore[assignment]

    @contextlib.contextmanager
    def gpu_sync_allowed():  # type: ignore[no-redef]
        yield

    class SupportsHMA:  # type: ignore[no-redef]
        pass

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
    """Per-request chunk load/save metadata passed from Scheduler to Worker.

    Supports multi-turn growing-prefix agentic trajectories: a single turn can
    restore `0..load_chunks` from `shardiokv-daemon` before forward AND asynchronously
    persist newly computed delta chunks `store_start_chunk..total_chunks` after forward.
    """

    req_id: str
    token_ids: List[int]
    # Per KV-cache group block IDs (group 0..k = Mamba/GDN, attn_group_id = full attention)
    group_block_ids: List[List[int]]
    cache_salt: bytes
    load_chunks: int
    store_start_chunk: int
    total_chunks: int


@dataclass
class ShardioKVConnectorMetadata(KVConnectorMetadata):
    requests: List[VllmReqTransfer] = field(default_factory=list)


class ShardioKVConnector(KVConnectorBase_V1, SupportsHMA):
    """Production vLLM V1 KVConnectorBase_V1 (+ HMA hybrid support) talking to `shardiokv-daemon`."""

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
        self._mamba_groups: List[Tuple[int, int, List[str]]] = []
        self._attn_block_size: int = 16
        self._attn_layer_names: List[str] = []
        self._indexer_layer_names: List[str] = []
        self._probe_layer_id: int = 0
        self._registered_kv_caches: Dict[str, Any] = {}
        self._mamba_pool_id: int = 1000
        self._mamba_pool: Optional[MemfdPool] = None
        self._mamba_slot_bytes: int = 0
        self._mamba_pool_slots: int = 16
        self._aux_pool_id: int = 2000
        self._aux_pool: Optional[MemfdPool] = None
        self._aux_slot_bytes: int = 0
        self._aux_pool_slots: int = 64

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

            # Inspect ALL KV cache groups to support pure attention, hybrid GDN/Mamba, and Qwen4 QSA+Indexer models.
            groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
            if os.environ.get("SHARDIOKV_DEBUG"):
                g_summary = [
                    (gid, type(getattr(g, "kv_cache_spec", None)).__name__, getattr(getattr(g, "kv_cache_spec", None), "block_size", None), list(getattr(g, "layer_names", []) or [])[:2])
                    for gid, g in enumerate(groups)
                ]
                print(f"[SHARDIOKV_DBG groups] prefix_cacheable={getattr(kv_cache_config, 'prefix_cacheable_group_ids', None)} groups={g_summary}", flush=True)
            for gid, grp in enumerate(groups):
                spec = getattr(grp, "kv_cache_spec", None)
                spec_name = type(spec).__name__.lower() if spec is not None else ""
                layer_names = list(getattr(grp, "layer_names", []) or [])
                bs = int(getattr(spec, "block_size", self._block_size))
                is_recurrent = (
                    any(k in spec_name for k in ("mamba", "linear", "delta", "ssm", "recurrent"))
                    or any(
                        any(k in ln for k in ("linear_attn", "mamba", "ssm", "deltanet", ".ple"))
                        for ln in layer_names
                    )
                )
                is_transient_small = (
                    any("raw_key_cache" in ln.lower() or "conv" in ln.lower() for ln in layer_names)
                    and bs < 64
                )
                if is_recurrent:
                    self._mamba_groups.append((gid, bs, layer_names))
                elif is_transient_small:
                    continue
                else:
                    attn_only = [ln for ln in layer_names if "indexer" not in ln and "compressed_key" not in ln]
                    idx_only = [ln for ln in layer_names if "indexer" in ln or "compressed_key" in ln]
                    if attn_only:
                        self._attn_group_id = gid
                        self._attn_block_size = bs
                        self._attn_layer_names = attn_only
                        self._indexer_layer_names = idx_only

            base_chunk = self._attn_block_size * self._chunk_blocks
            for _, mbs, _ in self._mamba_groups:
                if mbs > 0:
                    base_chunk = math.lcm(base_chunk, mbs)
            self.chunk_tokens = base_chunk
            self._chunk_blocks = max(1, self.chunk_tokens // self._attn_block_size)

            mc = vllm_config.model_config
            model_id = str(mc.model)
            hf = mc.hf_text_config
            n_layers = int(hf.num_hidden_layers)
            n_kv_heads = int(getattr(hf, "num_key_value_heads", hf.num_attention_heads))
            head_dim = int(getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads))
            elem_bytes = 2  # bf16 / fp16
            slot_bytes = 2 * self._attn_block_size * n_kv_heads * head_dim * elem_bytes
            default_slots = 32 if slot_bytes >= 1024 * 1024 else 256
            pool_slots = max(int(extra.get("pool_slots", default_slots)), self._chunk_blocks * 4)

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
        self._saved_attn_layers_this_step: set[str] = set()
        self._requests_need_load: Dict[str, Tuple[int, bytes]] = {}
        self._requests_skip_store: set[str] = set()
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
            if self._mamba_groups:
                max_mamba_bytes = 0
                for _, _, lnames in self._mamba_groups:
                    for lname in lnames:
                        sample = kv_caches.get(lname)
                        if sample is not None:
                            max_mamba_bytes = max(max_mamba_bytes, self._recurrent_block_bytes(sample))
                            break
                if max_mamba_bytes > 0:
                    self._mamba_slot_bytes = max_mamba_bytes
                    self._mamba_pool = MemfdPool(
                        self._mamba_pool_slots,
                        self._mamba_slot_bytes,
                        name="shardiokv_mamba_slab",
                    )
                    self.client.register_memfd_pool(self._mamba_pool_id, self._mamba_pool)

            # Register dedicated lossless pool for Qwen4 QSA indexer compressed_key_cache layers.
            if self._indexer_layer_names:
                sample_idx = kv_caches.get(self._indexer_layer_names[0])
                if sample_idx is not None:
                    self._aux_slot_bytes = self._recurrent_block_bytes(sample_idx)
                    if self._aux_slot_bytes > 0:
                        self._aux_pool = MemfdPool(
                            self._aux_pool_slots,
                            self._aux_slot_bytes,
                            name="shardiokv_aux_slab",
                        )
                        self.client.register_memfd_pool(self._aux_pool_id, self._aux_pool)

        self._pool = MemfdPool(self._pool_slots, self.slot_bytes)
        self.client.register_memfd_pool(self._pool_id, self._pool)
        if os.environ.get("SHARDIOKV_DEBUG") and kv_caches:
            attn_sample = [
                (k, tuple(kv_caches[k].shape), str(kv_caches[k].dtype))
                for k in self._attn_layer_names[:2]
                if k in kv_caches
            ]
            print(
                f"[SHARDIOKV_DBG reg] attn_gid={self._attn_group_id} attn_bs={self._attn_block_size} "
                f"chunk_tok={self.chunk_tokens} slot_bytes={self.slot_bytes} "
                f"mamba_groups={[(g, b, len(l)) for g, b, l in self._mamba_groups]} "
                f"mamba_slot={self._mamba_slot_bytes} attn_samples={attn_sample}",
                flush=True,
            )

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
        if self._aux_pool is not None:
            self.client.unregister_pool(self._aux_pool_id)
            self._aux_pool.close()
            self._aux_pool = None
            self._aux_pool_id += 1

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

    def _recurrent_layer_id(self, layer_name: str) -> int:
        """Disjoint layer_group_id namespace for recurrent groups (GDN/Mamba vs PLE short_conv)."""
        lid = self._layer_id(layer_name)
        if ".ple" in layer_name:
            return 20000 + lid
        return lid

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

        # Probe last full-attention layer for longest contiguous prefix.
        keys = self._chunk_keys_for_request(
            token_ids, cache_salt=salt, layer_group_id=self._probe_layer_id, max_chunks=max_chunks
        )
        present = self.client.batch_exists(keys)
        attn_matched = 0
        for hit in present:
            if hit:
                attn_matched += 1
            else:
                break

        # For hybrid GDN/Mamba models, recurrent state is O(1) at any prefix boundary:
        # find the deepest chunk <= attn_matched that has a saved lossless RecurrentState checkpoint.
        matched_chunks = attn_matched
        if self._mamba_groups and attn_matched > 0:
            last_mamba_names = self._mamba_groups[-1][2]
            if last_mamba_names:
                mamba_probe_lid = self._recurrent_layer_id(last_mamba_names[-1])
                mamba_keys = self._chunk_keys_for_request(
                    token_ids,
                    cache_salt=salt,
                    layer_group_id=mamba_probe_lid,
                    channel="RecurrentState",
                    max_chunks=attn_matched,
                )
                mamba_present = self.client.batch_exists(mamba_keys)
                matched_chunks = 0
                for idx in range(len(mamba_present) - 1, -1, -1):
                    if mamba_present[idx]:
                        matched_chunks = idx + 1
                        break

        matched_tokens = matched_chunks * self.chunk_tokens
        new_matched = max(0, matched_tokens - int(num_computed_tokens))
        if not isinstance(request, (list, tuple)):
            req_id = getattr(request, "request_id", None)
            if req_id is not None and new_matched == 0 and matched_chunks >= max_chunks and int(num_computed_tokens) > 0:
                # Already present in both local GPU prefix cache and shardiokv-daemon; skip redundant re-save.
                self._requests_skip_store.add(req_id)
        if os.environ.get("SHARDIOKV_DEBUG"):
            print(
                f"[SHARDIOKV_DBG match] len={len(token_ids)} chunk_tok={self.chunk_tokens} "
                f"probe_lid={self._probe_layer_id} attn_matched={attn_matched}/{len(present)} "
                f"matched_chunks={matched_chunks} new_matched={new_matched}",
                flush=True,
            )
        return new_matched, False

    def request_finished_all_groups(
        self,
        request: Any,
        block_ids: Tuple[List[int], ...],
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """SupportsHMA hook: saves complete synchronously in wait_for_save(), so blocks can free immediately."""
        return False, None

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
            attn_cap = (
                len(group_block_ids[self._attn_group_id]) // self._chunk_blocks
                if self._attn_group_id < len(group_block_ids)
                else 0
            )
            total_chunks = min(len(token_ids) // self.chunk_tokens, attn_cap)
            if req_id in self._requests_need_load:
                load_chunks, salt = self._requests_need_load.pop(req_id)
                self._req_salts.pop(req_id, None)
                self._requests_skip_store.discard(req_id)
                load_chunks = min(load_chunks, attn_cap)
                # Load cached prefix 0..load_chunks AND persist any newly appended delta chunks load_chunks..total_chunks!
                if load_chunks > 0 or total_chunks > load_chunks:
                    meta.requests.append(
                        VllmReqTransfer(
                            req_id=req_id,
                            token_ids=token_ids,
                            group_block_ids=group_block_ids,
                            cache_salt=salt,
                            load_chunks=load_chunks,
                            store_start_chunk=load_chunks,
                            total_chunks=total_chunks,
                        )
                    )
            else:
                salt = self._req_salts.pop(req_id, self._extract_salt(new_req))
                if req_id in self._requests_skip_store:
                    self._requests_skip_store.discard(req_id)
                    continue
                if total_chunks > 0:
                    meta.requests.append(
                        VllmReqTransfer(
                            req_id=req_id,
                            token_ids=token_ids,
                            group_block_ids=group_block_ids,
                            cache_salt=salt,
                            load_chunks=0,
                            store_start_chunk=0,
                            total_chunks=total_chunks,
                        )
                    )

        self._requests_need_load.clear()
        return meta

    # ------------------------------------------------------------------
    # Worker-side tensor packing (4D [B,H,N,2*D] & 5D [2,B,N,H,D])
    # ------------------------------------------------------------------
    def _pack_chunks_k_then_v(self, kv_all_cpu: Any, n_chunks: int, cb: int) -> List[bytes]:
        """Pack [n_chunks * cb, ...] CPU tensor into per-chunk [2, H, cb, N, D] byte slabs.

        Auto-detects both standardized vLLM 4D layouts:
          - LBNHC (NHD): [B, N, H, 2*D]
          - LBHNC (HND): [B, H, N, 2*D]
        as well as 5D [2, B, N, H, D].
        """
        if kv_all_cpu.ndim == 4:
            total_b, dim1, dim2, c = kv_all_cpu.shape
            d = c // 2
            if dim1 == self._attn_block_size and dim2 == self.n_kv_heads:
                # LBNHC (NHD): [total_b, N, H, 2*D] -> [n_chunks, 2, H, cb, N, D]
                t = (
                    kv_all_cpu.reshape(n_chunks, cb, dim1, dim2, 2, d)
                    .permute(0, 4, 3, 1, 2, 5)
                    .contiguous()
                    .view(torch.uint8)
                    .numpy()
                )
            else:
                # LBHNC (HND): [total_b, H, N, 2*D] -> [n_chunks, 2, H, cb, N, D]
                t = (
                    kv_all_cpu.reshape(n_chunks, cb, dim1, dim2, 2, d)
                    .permute(0, 4, 2, 1, 3, 5)
                    .contiguous()
                    .view(torch.uint8)
                    .numpy()
                )
            return [t[i].tobytes() for i in range(n_chunks)]
        if kv_all_cpu.ndim == 5 and kv_all_cpu.shape[0] == 2:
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
            _, dim1, dim2, c = layer_shape
            d = c // 2
            if dim1 == self._attn_block_size and dim2 == self.n_kv_heads:
                # LBNHC (NHD): [n_chunks, 2, H, cb, N, D] -> [n_chunks*cb, N, H, 2*D]
                n, h = dim1, dim2
                t = torch.frombuffer(bytearray(raw_joined), dtype=dtype).reshape(n_chunks, 2, h, cb, n, d)
                return t.permute(0, 3, 4, 2, 1, 5).reshape(n_chunks * cb, n, h, c).contiguous()
            # LBHNC (HND): [n_chunks, 2, H, cb, N, D] -> [n_chunks*cb, H, N, 2*D]
            h, n = dim1, dim2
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
            if req.load_chunks <= 0:
                continue
            attn_blocks = req.group_block_ids[self._attn_group_id]

            # 1. Load compressed Full-Attention KV layers in large batched RPCs.
            for layer_name, kv_cache_layer in attn_layers:
                lid = self._layer_id(layer_name)
                keys = self._chunk_keys_for_request(
                    req.token_ids,
                    cache_salt=req.cache_salt,
                    layer_group_id=lid,
                    max_chunks=req.load_chunks,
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

            # 2. Load ALL hybrid Mamba/GDN recurrent state groups 100% LOSSLESS (O(1) boundary checkpoint!).
            if self._mamba_groups and self._mamba_pool is not None:
                last_ci = req.load_chunks - 1
                for m_gid, m_bs, m_lnames in self._mamba_groups:
                    if m_gid >= len(req.group_block_ids) or m_bs <= 0:
                        continue
                    mamba_blocks = req.group_block_ids[m_gid]
                    mcb = max(1, self.chunk_tokens // m_bs)
                    mb_idx = (last_ci + 1) * mcb - 1
                    if mb_idx >= len(mamba_blocks):
                        continue
                    dst_block = mamba_blocks[mb_idx]
                    dst_blocks = []
                    if dst_block != 0:
                        dst_blocks.append(dst_block)
                    # Also populate the active running state block because vLLM's
                    # Mamba/GDN/PLE pre-copy kernel runs in prepare_inputs() before
                    # start_load_kv(). On growing multi-turn prefixes with
                    # prefix_cache_retention_interval, intermediate blocks between
                    # mb_idx and the end are null (0) and the active running state
                    # slot is the trailing non-zero block (mamba_blocks[-1]).
                    if mb_idx + 1 < len(mamba_blocks) and mamba_blocks[mb_idx + 1] != 0:
                        if mamba_blocks[mb_idx + 1] not in dst_blocks:
                            dst_blocks.append(mamba_blocks[mb_idx + 1])
                    if mamba_blocks and mamba_blocks[-1] != 0 and mamba_blocks[-1] not in dst_blocks:
                        dst_blocks.append(mamba_blocks[-1])
                    if os.environ.get("SHARDIOKV_DEBUG") and m_gid == self._mamba_groups[0][0]:
                        print(f"[SHARDIOKV_DBG load_mamba] gid={m_gid} mamba_blocks={mamba_blocks} mb_idx={mb_idx} dst_blocks={dst_blocks}", flush=True)
                    if not dst_blocks:
                        continue
                    for lname in m_lnames:
                        layer_cache = self._registered_kv_caches.get(lname)
                        if layer_cache is None:
                            continue
                        lid = self._recurrent_layer_id(lname)
                        m_key = derive_chunk_key(
                            model_digest=self.model_digest,
                            layout_digest=self.layout_digest,
                            channel_kind="RecurrentState",
                            codec_id="Passthrough",
                            layer_group_id=lid,
                            token_ids=req.token_ids[: (last_ci + 1) * self.chunk_tokens],
                            cache_salt=req.cache_salt,
                            chunk_token_offset=last_ci * self.chunk_tokens,
                        )
                        op_id = self.client.start_load(
                            request_id=req.req_id,
                            transfers=[
                                {
                                    "key": m_key,
                                    "channel": "RecurrentState",
                                    "pool_id": self._mamba_pool_id,
                                    "slot_ids": [0],
                                    "layer_group_id": lid,
                                    "rope_offset": last_ci * self.chunk_tokens,
                                    "cache_salt": list(req.cache_salt),
                                    "model_digest": list(self.model_digest),
                                }
                            ],
                        )
                        self.client.wait_layer(op_id, lid)
                        raw_block = self._mamba_pool.read_slot(0)
                        self._unpack_recurrent_blocks(layer_cache, dst_blocks, [raw_block] * len(dst_blocks))

            # 3. Load QSA Indexer compressed_key_cache layers 100% LOSSLESS (all cached prefix blocks).
            if self._indexer_layer_names and self._aux_pool is not None:
                aux_cap = max(1, self._aux_pool.num_slots)
                for lname in self._indexer_layer_names:
                    layer_cache = self._registered_kv_caches.get(lname)
                    if layer_cache is None:
                        continue
                    # Offset layer_group_id by 10000 so indexer keys never collide with self_attn keys!
                    lid = 10000 + self._layer_id(lname)
                    idx_keys = self._chunk_keys_for_request(
                        req.token_ids,
                        cache_salt=req.cache_salt,
                        layer_group_id=lid,
                        channel="RecurrentState",
                        max_chunks=req.load_chunks,
                    )
                    for start_ci in range(0, len(idx_keys), aux_cap):
                        end_ci = min(len(idx_keys), start_ci + aux_cap)
                        transfers = []
                        dst_b = []
                        for bi, ci in enumerate(range(start_ci, end_ci)):
                            blk_id = attn_blocks[ci * cb]
                            dst_b.append(blk_id)
                            transfers.append(
                                {
                                    "key": idx_keys[ci],
                                    "channel": "RecurrentState",
                                    "pool_id": self._aux_pool_id,
                                    "slot_ids": [bi],
                                    "layer_group_id": lid,
                                    "rope_offset": ci * self.chunk_tokens,
                                    "cache_salt": list(req.cache_salt),
                                    "model_digest": list(self.model_digest),
                                }
                            )
                        op_id = self.client.start_load(request_id=req.req_id, transfers=transfers)
                        self.client.wait_layer(op_id, lid)
                        raw_blocks = [self._aux_pool.read_slot(bi) for bi in range(len(transfers))]
                        self._unpack_recurrent_blocks(layer_cache, dst_b, raw_blocks)

            if torch is not None and torch.cuda.is_available():
                with gpu_sync_allowed():
                    torch.cuda.synchronize()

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
        # Only process full-attention layers here; recurrent layers are saved losslessly in wait_for_save().
        if self._attn_layer_names and layer_name not in self._attn_layer_names:
            return
        self._saved_attn_layers_this_step.add(layer_name)
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ShardioKVConnectorMetadata)
        lid = self._layer_id(layer_name)
        cb = self._chunk_blocks
        max_batch_chunks = max(1, self._pool.num_slots // cb)

        for req in metadata.requests:
            if req.total_chunks <= req.store_start_chunk:
                continue
            attn_blocks = req.group_block_ids[self._attn_group_id]
            all_keys = self._chunk_keys_for_request(
                req.token_ids,
                cache_salt=req.cache_salt,
                layer_group_id=lid,
                max_chunks=req.total_chunks,
            )
            delta_start = req.store_start_chunk
            delta_keys = all_keys[delta_start:]
            if not delta_keys:
                continue
            blk_start = delta_start * cb
            blk_end = req.total_chunks * cb
            # Single GPU -> CPU copy for ONLY the newly computed delta chunks!
            kv_delta_cpu = self._gather_attn_blocks_cpu(kv_layer, attn_blocks[blk_start:blk_end])
            chunk_blobs = self._pack_chunks_k_then_v(kv_delta_cpu, len(delta_keys), cb)

            for batch_off in range(0, len(delta_keys), max_batch_chunks):
                batch_end = min(len(delta_keys), batch_off + max_batch_chunks)
                transfers = []
                joined = b"".join(chunk_blobs[batch_off:batch_end])
                self._pool.mm[: len(joined)] = joined
                for bi, rel_i in enumerate(range(batch_off, batch_end)):
                    ci = delta_start + rel_i
                    s0 = bi * cb
                    transfers.append(
                        {
                            "key": delta_keys[rel_i],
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
        """Save O(1) lossless RecurrentState checkpoint at the final chunk boundary of each request."""
        if self._standalone or not self._mamba_groups or self._mamba_pool is None:
            return
        metadata = self._connector_metadata
        if not isinstance(metadata, ShardioKVConnectorMetadata) or not metadata.requests:
            return

        for req in metadata.requests:
            if req.total_chunks <= req.store_start_chunk or req.total_chunks <= 0:
                continue
            last_ci = req.total_chunks - 1
            for m_gid, m_bs, m_lnames in self._mamba_groups:
                if m_gid >= len(req.group_block_ids) or m_bs <= 0:
                    continue
                mamba_blocks = req.group_block_ids[m_gid]
                mcb = max(1, self.chunk_tokens // m_bs)
                mb_idx = (last_ci + 1) * mcb - 1
                if mb_idx >= len(mamba_blocks):
                    continue
                src_block = mamba_blocks[mb_idx]
                if os.environ.get("SHARDIOKV_DEBUG") and m_gid == self._mamba_groups[0][0]:
                    print(f"[SHARDIOKV_DBG save_mamba] gid={m_gid} mamba_blocks={mamba_blocks} mb_idx={mb_idx} src_block={src_block}", flush=True)
                if src_block == 0:
                    continue
                for lname in m_lnames:
                    layer_cache = self._registered_kv_caches.get(lname)
                    if layer_cache is None:
                        continue
                    lid = self._recurrent_layer_id(lname)
                    m_key = derive_chunk_key(
                        model_digest=self.model_digest,
                        layout_digest=self.layout_digest,
                        channel_kind="RecurrentState",
                        codec_id="Passthrough",
                        layer_group_id=lid,
                        token_ids=req.token_ids[: (last_ci + 1) * self.chunk_tokens],
                        cache_salt=req.cache_salt,
                        chunk_token_offset=last_ci * self.chunk_tokens,
                    )
                    blob = self._pack_recurrent_blocks(layer_cache, [src_block])[0]
                    if len(blob) < self._mamba_slot_bytes:
                        blob = blob + bytes(self._mamba_slot_bytes - len(blob))
                    self._mamba_pool.write_slot(0, blob)
                    op_id = self.client.start_save(
                        [
                            {
                                "key": m_key,
                                "channel": "RecurrentState",
                                "pool_id": self._mamba_pool_id,
                                "slot_ids": [0],
                                "layer_group_id": lid,
                                "rope_offset": last_ci * self.chunk_tokens,
                                "cache_salt": list(req.cache_salt),
                                "model_digest": list(self.model_digest),
                            }
                        ]
                    )
                    self._active_save_ops.append(op_id)

        # Save newly computed delta chunks for QSA Indexer compressed_key_cache layers 100% LOSSLESS.
        if self._indexer_layer_names and self._aux_pool is not None:
            cb = self._chunk_blocks
            aux_cap = max(1, self._aux_pool.num_slots)
            for req in metadata.requests:
                if req.total_chunks <= req.store_start_chunk or req.total_chunks <= 0:
                    continue
                attn_blocks = req.group_block_ids[self._attn_group_id]
                delta_start = req.store_start_chunk
                for lname in self._indexer_layer_names:
                    layer_cache = self._registered_kv_caches.get(lname)
                    if layer_cache is None:
                        continue
                    lid = 10000 + self._layer_id(lname)
                    all_keys = self._chunk_keys_for_request(
                        req.token_ids,
                        cache_salt=req.cache_salt,
                        layer_group_id=lid,
                        channel="RecurrentState",
                        max_chunks=req.total_chunks,
                    )
                    delta_keys = all_keys[delta_start:]
                    src_blocks = [attn_blocks[(delta_start + i) * cb] for i in range(len(delta_keys))]
                    if not src_blocks:
                        continue
                    raw_blocks = self._pack_recurrent_blocks(layer_cache, src_blocks)
                    for start_i in range(0, len(delta_keys), aux_cap):
                        end_i = min(len(delta_keys), start_i + aux_cap)
                        transfers = []
                        for bi, rel_i in enumerate(range(start_i, end_i)):
                            ci = delta_start + rel_i
                            self._aux_pool.write_slot(bi, raw_blocks[rel_i])
                            transfers.append(
                                {
                                    "key": delta_keys[rel_i],
                                    "channel": "RecurrentState",
                                    "pool_id": self._aux_pool_id,
                                    "slot_ids": [bi],
                                    "layer_group_id": lid,
                                    "rope_offset": ci * self.chunk_tokens,
                                    "cache_salt": list(req.cache_salt),
                                    "model_digest": list(self.model_digest),
                                }
                            )
                        op_id = self.client.start_save(transfers)
                        self._active_save_ops.append(op_id)

    def _save_unsaved_attention_layers_if_needed(self) -> None:
        """Fallback for custom attention backends (e.g., Qwen4 QSA) that do not call save_kv_layer()."""
        if self._standalone or not self._attn_layer_names or not self._registered_kv_caches:
            return
        metadata = self._connector_metadata
        if not isinstance(metadata, ShardioKVConnectorMetadata) or not metadata.requests:
            return
        if not any(req.total_chunks > req.store_start_chunk for req in metadata.requests):
            return
        for lname in self._attn_layer_names:
            if lname in self._saved_attn_layers_this_step:
                continue
            kv_layer = self._registered_kv_caches.get(lname)
            if kv_layer is not None:
                self.save_kv_layer(layer_name=lname, kv_layer=kv_layer)

    def wait_for_save(self) -> Any:
        self._save_unsaved_attention_layers_if_needed()
        self._saved_attn_layers_this_step.clear()
        self._save_recurrent_layers_if_needed()
        total_raw = 0
        total_comp = 0
        # Live vLLM uses non-blocking timeout_ms=0 so background Rayon compression
        # overlaps with decode/response; subsequent BatchExists/StartLoad/Metrics
        # synchronize on the daemon's in-flight save barrier automatically.
        wait_timeout = 30000 if self._standalone else 0
        for op_id in self._active_save_ops:
            r, c = self.client.wait_save(op_id, timeout_ms=wait_timeout)
            total_raw += r
            total_comp += c
        self._active_save_ops.clear()
        if self._standalone:
            return total_raw, total_comp
        return None

    def close(self) -> None:
        self.unregister_kv_caches()
        self.client.close()
