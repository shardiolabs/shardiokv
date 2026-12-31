"""Native vLLM V1 constant-VRAM (`O(1)`) sparse attention backend powered by `shardiokv-daemon`.

Activated seamlessly via:

    shardiokv run --sparse -- vllm serve Qwen/Qwen3-0.6B --max-model-len 131072

Architecture:
- Registered as `--attention-backend SHARDIO_SPARSE` via `vllm.general_plugins` (zero edits to vLLM).
- Pairs with vLLM V1's `CircularBufferManager` (`1` block per active request), keeping vLLM's
  scheduler & physical block pool `O(1)` regardless of `max_model_len` (32K, 64K, 128K+).
- Uses each request's unique ring `slot_id = block_table[req_idx, 0]` as its lifecycle key:
  - `past_len == 0` on layer 0 resets/purges any recycled slot's previous NVMe segment in
    `shardiokv-daemon` and creates a clean `ShardioSparseCache` session.
  - Chunked prefill streams overflow blocks (`block_size=16`) over zero-copy `memfd` into
    `shardiokv-daemon` (`Super-Box` + outward-rounded `DC-Box` + `Fp8E4m3`/codec packed `.sseg`
    NVMe with `POSIX_FADV_DONTNEED`).
  - Decode runs staggered double-buffered async NVMe prefetch and exact SDPA over the bounded
    `[sink | cold_retrieved | recent]` working set.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .hisparse_adapter import ShardioSparseOffloadClient
from .lse_merge import triton_sparse_batched_decode
from .sparse_cache import ShardioSparseCache, _repeat_kv
from .sparse_guard import enforce_sparse_nope_guard

logger = logging.getLogger(__name__)

try:
    from vllm.v1.attention.backend import (
        AttentionBackend,
        AttentionCGSupport,
        AttentionImpl,
        AttentionMetadataBuilder,
        AttentionType,
        CommonAttentionMetadata,
        MultipleOf,
    )

    _HAS_VLLM_BACKEND = True
except Exception:  # pragma: no cover - standalone test environments without vLLM
    _HAS_VLLM_BACKEND = False

    class AttentionCGSupport:  # type: ignore[no-redef]
        NEVER = "NEVER"

    class AttentionType:  # type: ignore[no-redef]
        DECODER = "decoder"
        ENCODER = "encoder"
        ENCODER_ONLY = "encoder_only"

    class MultipleOf:  # type: ignore[no-redef]
        def __init__(self, base: int) -> None:
            self.base = base

    class AttentionBackend:  # type: ignore[no-redef]
        forward_includes_kv_cache_update: bool = True

    class AttentionMetadataBuilder:  # type: ignore[no-redef]
        _cudagraph_support = AttentionCGSupport.NEVER

        def __init__(self, kv_cache_spec: Any, layer_names: List[str], vllm_config: Any, device: Any):
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device

    class AttentionImpl:  # type: ignore[no-redef]
        pass

    class CommonAttentionMetadata:  # type: ignore[no-redef]
        pass


_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")
_CIRCULAR_HOOK_INSTALLED = False


def install_circular_buffer_hook() -> None:
    """Use `CircularBufferManager` (1 block/request) ONLY for `SHARDIO_SPARSE` attention layers."""
    global _CIRCULAR_HOOK_INSTALLED
    if _CIRCULAR_HOOK_INSTALLED:
        return
    try:
        from vllm.model_executor.layers.attention.attention import Attention
        from vllm.v1.attention.backend import AttentionType as VllmAttnType
        from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
        from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode
    except Exception:
        return

    orig_get_kv_cache_config = Attention.get_kv_cache_config

    def _shardiokv_get_kv_cache_config(self: Any, vllm_config: Any) -> Any:
        backend = getattr(self, "attn_backend", None)
        if (
            isinstance(backend, type)
            and issubclass(backend, ShardioSparseAttentionBackend)
            and self.attn_type == VllmAttnType.DECODER
        ):
            block_size = vllm_config.cache_config.block_size
            quant_mode = get_kv_quant_mode(self.kv_cache_dtype)
            spec = AttentionSpec(
                block_size=block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
                head_size_v=self.head_size_v,
                dtype=self.kv_cache_torch_dtype,
                kv_quant_mode=quant_mode,
            )
            return CircularBufferManager.layer_config(spec)
        return orig_get_kv_cache_config(self, vllm_config)

    Attention.get_kv_cache_config = _shardiokv_get_kv_cache_config  # type: ignore[method-assign]
    _CIRCULAR_HOOK_INSTALLED = True


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _parse_layer_idx(layer_name: str, fallback_map: Dict[str, int]) -> int:
    if layer_name in fallback_map:
        return fallback_map[layer_name]
    m = _LAYER_IDX_RE.search(layer_name)
    if m is not None:
        idx = int(m.group(1))
    else:
        idx = len(fallback_map)
    fallback_map[layer_name] = idx
    return idx


@dataclass
class ShardioSparseConfig:
    sink_tokens: int = 64
    recent_window: int = 512
    block_size: int = 16
    top_ub: int = 24
    top_mid: int = 12
    expand_lo: int = -16
    expand_hi: int = 32
    max_cold_blocks: int = 48
    refresh_interval: int = 8
    stagger_async_prefetch: bool = True
    cross_layer_hints: bool = False

    @classmethod
    def from_env(cls) -> "ShardioSparseConfig":
        return cls(
            sink_tokens=_env_int("SHARDIOKV_SPARSE_SINK", 64, minimum=16),
            recent_window=_env_int("SHARDIOKV_SPARSE_RECENT", 512, minimum=32),
            block_size=_env_int("SHARDIOKV_SPARSE_BLOCK_SIZE", 16, minimum=16),
            top_ub=_env_int("SHARDIOKV_SPARSE_TOP_UB", 24, minimum=1),
            top_mid=_env_int("SHARDIOKV_SPARSE_TOP_MID", 12, minimum=0),
            expand_lo=int(os.environ.get("SHARDIOKV_SPARSE_EXPAND_LO", "-16")),
            expand_hi=int(os.environ.get("SHARDIOKV_SPARSE_EXPAND_HI", "32")),
            max_cold_blocks=_env_int("SHARDIOKV_SPARSE_MAX_BLOCKS", 48, minimum=1),
            refresh_interval=_env_int("SHARDIOKV_SPARSE_REFRESH", 8, minimum=1),
            stagger_async_prefetch=_env_bool("SHARDIOKV_SPARSE_ASYNC", True),
            cross_layer_hints=_env_bool("SHARDIOKV_SPARSE_CROSS_LAYER_HINTS", False),
        )


@dataclass
class _SwaLayerBuf:
    k: Optional[torch.Tensor] = None  # [1, H_kv, <= sliding_window, D]
    v: Optional[torch.Tensor] = None
    total_tokens: int = 0


@dataclass
class _SlotSession:
    slot_id: int
    generation: int
    salt_bytes: bytes
    cache: ShardioSparseCache
    swa_layers: Dict[int, _SwaLayerBuf] = None  # type: ignore[assignment]
    flushed_after_prefill: bool = False

    def __post_init__(self) -> None:
        if self.swa_layers is None:
            self.swa_layers = {}


class ShardioSparseRuntime:
    """Process-local coordinator connecting vLLM attention layers to `shardiokv-daemon`."""

    def __init__(
        self,
        *,
        n_kv_heads: int,
        head_dim: int,
        num_layers: int,
        model_id: str = "vllm-sparse",
        config: Optional[ShardioSparseConfig] = None,
        sparse_client: Optional[ShardioSparseOffloadClient] = None,
    ) -> None:
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.num_layers = max(1, int(num_layers))
        self.model_id = model_id
        self.config = config or ShardioSparseConfig.from_env()
        self._lock = threading.Lock()
        self._layer_map: Dict[str, int] = {}
        self._first_layer_idx: Optional[int] = None
        self._first_sparse_layer_idx: Optional[int] = None
        self._sessions: Dict[int, _SlotSession] = {}
        self._gen_counter = 0
        self._client: Optional[ShardioSparseOffloadClient] = sparse_client

    def _ensure_client(self) -> ShardioSparseOffloadClient:
        if self._client is None:
            self._client = ShardioSparseOffloadClient.from_env(
                model_id=self.model_id,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                tokens_per_block=self.config.block_size,
                max_staging_blocks=max(64, self.config.max_cold_blocks),
            )
        return self._client

    def register_layer(self, layer_name: str, *, is_sliding: bool = False) -> int:
        idx = _parse_layer_idx(layer_name, self._layer_map)
        if idx + 1 > self.num_layers:
            self.num_layers = idx + 1
        if self._first_layer_idx is None or idx < self._first_layer_idx:
            self._first_layer_idx = idx
        if not is_sliding and (
            self._first_sparse_layer_idx is None or idx < self._first_sparse_layer_idx
        ):
            self._first_sparse_layer_idx = idx
        return idx

    def _reset_slot(self, slot_id: int) -> _SlotSession:
        client = self._ensure_client()
        prev = self._sessions.pop(slot_id, None)
        if prev is not None:
            prev.cache.clear_pending_prefetches()
            try:
                client.client.purge_salt(prev.salt_bytes)
            except Exception as exc:
                logger.debug("Ignoring sparse slot purge error for slot %d: %s", slot_id, exc)
        self._gen_counter += 1
        gen = self._gen_counter
        session_id = f"vllm-slot-{slot_id}-g{gen}"
        salt_bytes = f"shardiokv-vllm-sparse:{os.getpid()}:{session_id}".encode("utf-8")
        cache = ShardioSparseCache(
            client,
            session_id=session_id,
            num_hidden_layers=self.num_layers,
            sink_tokens=self.config.sink_tokens,
            recent_window=self.config.recent_window,
            block_size=self.config.block_size,
            top_ub=self.config.top_ub,
            top_mid=self.config.top_mid,
            expand_lo=self.config.expand_lo,
            expand_hi=self.config.expand_hi,
            max_cold_blocks=self.config.max_cold_blocks,
            refresh_interval=self.config.refresh_interval,
            stagger_async_prefetch=self.config.stagger_async_prefetch,
            cross_layer_hints=self.config.cross_layer_hints,
            cache_salt=salt_bytes,
        )
        sess = _SlotSession(
            slot_id=slot_id,
            generation=gen,
            salt_bytes=salt_bytes,
            cache=cache,
        )
        self._sessions[slot_id] = sess
        return sess

    def _get_or_create_session(self, slot_id: int, layer_idx: int, past_len: int) -> _SlotSession:
        sess = self._sessions.get(slot_id)
        if sess is None:
            return self._reset_slot(slot_id)
        is_first = self._first_layer_idx is None or layer_idx == self._first_layer_idx
        if is_first and past_len == 0:
            existing_toks = sess.cache.get_seq_length(layer_idx)
            if existing_toks == 0 and layer_idx in sess.swa_layers:
                existing_toks = sess.swa_layers[layer_idx].total_tokens
            if existing_toks > 0:
                # vLLM's CircularBufferManager recycled this slot for a brand-new request.
                return self._reset_slot(slot_id)
        return sess

    def batch_warm_cold_decode(
        self,
        *,
        slot_ids: List[int],
        q_starts: List[int],
        seq_lens: List[int],
        layer_idx: int,
        query: torch.Tensor,
    ) -> int:
        """Coalesce cold-block initial loads across `B > 1` concurrent decode requests into ONE batch RPC."""
        batch_specs: List[Dict[str, Any]] = []
        targets: List[Tuple[_SlotSession, Any]] = []
        is_first_sparse = self._first_sparse_layer_idx is None or layer_idx == self._first_sparse_layer_idx
        for r in range(len(slot_ids)):
            s, e = q_starts[r], q_starts[r + 1]
            if (e - s) != 1 or slot_ids[r] <= 0:
                continue
            sess = self._sessions.get(slot_ids[r])
            if sess is None:
                continue
            cache = sess.cache
            if is_first_sparse and not sess.flushed_after_prefill:
                cache.flush_excess_to_cold()
                sess.flushed_after_prefill = True
            lb = cache._layer(layer_idx)
            if lb.evicted_tokens <= 0 or lb.cold_k is not None or lb.pending_prefetch_id is not None:
                continue
            n_kv_heads = int(lb.sink_k.shape[1]) if lb.sink_k is not None else self.n_kv_heads
            q_bh = query[s:e].transpose(0, 1).unsqueeze(0)
            q_probe = cache._build_kv_query(q_bh, n_kv_heads, token_index=-1)
            batch_specs.append(
                {
                    "session_id": cache.session_id,
                    "layer_id": layer_idx,
                    "query": q_probe,
                    "top_ub": cache.top_ub,
                    "top_mid": cache.top_mid,
                    "expand_lo": cache.expand_lo,
                    "expand_hi": cache.expand_hi,
                    "max_blocks": cache.max_cold_blocks,
                    "cache_salt": cache.cache_salt,
                    "hint_blocks": cache._scout_hint_blocks(layer_idx),
                }
            )
            targets.append((sess, lb))

        if len(batch_specs) < 2:
            return 0
        client = self._ensure_client()
        results = client.query_and_load_blocks_batch(batch_specs, device=query.device)
        for (sess, lb), (resp, loaded) in zip(targets, results):
            sess.cache.total_queries += 1
            sess.cache._apply_loaded_blocks(lb, resp, loaded, query.dtype)
        return len(batch_specs)

    def forward_decode_batch(
        self,
        *,
        slot_ids: List[int],
        seq_lens: List[int],
        layer_idx: int,
        query: torch.Tensor,  # [B, H_q, D]
        key: torch.Tensor,    # [B, H_kv, D]
        value: torch.Tensor,  # [B, H_kv, D]
        scale: float,
        out: torch.Tensor,    # [B, H_q, D]
    ) -> None:
        """Batched pure-decode fast path: zero-cat rolling append + ONE Triton 3-zone decode kernel."""
        if self._first_layer_idx is None:
            self._first_layer_idx = layer_idx
        if self._first_sparse_layer_idx is None:
            self._first_sparse_layer_idx = layer_idx
        is_first_sparse = layer_idx == self._first_sparse_layer_idx
        num_reqs = len(slot_ids)
        q_starts = list(range(num_reqs + 1))

        # 1. Coalesce initial cold loads across all B requests into ONE `SparseQueryBlocksBatch` RPC.
        if num_reqs > 1:
            self.batch_warm_cold_decode(
                slot_ids=slot_ids,
                q_starts=q_starts,
                seq_lens=seq_lens,
                layer_idx=layer_idx,
                query=query,
            )

        # 2. Append 1 decode token in-place per slot (zero `torch.cat`) & drive staggered async prefetch.
        zones_per_req = []
        for r in range(num_reqs):
            past_len = max(0, int(seq_lens[r]) - 1)
            sess = self._get_or_create_session(slot_ids[r], layer_idx, past_len)
            cache = sess.cache
            if is_first_sparse and not sess.flushed_after_prefill:
                cache.flush_excess_to_cold()
                sess.flushed_after_prefill = True
            k_bh = key[r : r + 1].transpose(0, 1).unsqueeze(0)
            v_bh = value[r : r + 1].transpose(0, 1).unsqueeze(0)
            cache.update(k_bh, v_bh, layer_idx)
            q_bh = query[r : r + 1].transpose(0, 1).unsqueeze(0)
            lb = cache.step_decode_prefetch(
                layer_idx=layer_idx,
                query_states=q_bh,
                is_first_layer=is_first_sparse,
            )
            zones_per_req.append((lb.sink_k, lb.sink_v, lb.cold_k, lb.cold_v, lb.recent_k, lb.recent_v))

        # 3. Execute ALL B requests across `[sink | cold | recent]` in ONE Triton GPU kernel launch!
        triton_sparse_batched_decode(
            query[:num_reqs],
            zones_per_req,
            num_kv_heads=self.n_kv_heads,
            scale=scale,
            out=out[:num_reqs],
        )

    def _forward_swa_layer(
        self,
        *,
        sess: _SlotSession,
        layer_idx: int,
        q_bh: torch.Tensor,  # [1, H_q, q_len, D]
        k_bh: torch.Tensor,  # [1, H_kv, q_len, D]
        v_bh: torch.Tensor,  # [1, H_kv, q_len, D]
        sliding_window: int,
        scale: float,
    ) -> torch.Tensor:
        """Pure in-VRAM O(1) sliding-window attention (zero daemon RPC / NVMe traffic)."""
        q_len = int(q_bh.shape[2])
        buf = sess.swa_layers.get(layer_idx)
        if buf is None:
            buf = _SwaLayerBuf()
            sess.swa_layers[layer_idx] = buf
        if buf.k is None:
            k_cat, v_cat = k_bh, v_bh
        else:
            k_cat = torch.cat([buf.k, k_bh], dim=2)
            v_cat = torch.cat([buf.v, v_bh], dim=2)  # type: ignore[arg-type]
        buf.total_tokens += q_len
        # Keep enough trailing tokens so every query in this chunk sees its full sliding window.
        keep_for_attn = max(sliding_window, q_len + sliding_window - 1)
        if k_cat.shape[2] > keep_for_attn:
            k_cat = k_cat[:, :, -keep_for_attn:, :].contiguous()
            v_cat = v_cat[:, :, -keep_for_attn:, :].contiguous()
        n_rep = int(q_bh.shape[1]) // int(k_cat.shape[1])
        k_exp = _repeat_kv(k_cat, n_rep)
        v_exp = _repeat_kv(v_cat, n_rep)
        s_eff = int(k_cat.shape[2])
        if q_len == 1:
            out = F.scaled_dot_product_attention(
                q_bh, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale
            )
        else:
            eff_past = s_eff - q_len
            q_pos = torch.arange(eff_past, s_eff, device=q_bh.device)[:, None]
            k_pos = torch.arange(0, s_eff, device=q_bh.device)[None, :]
            mask = (k_pos <= q_pos) & ((q_pos - k_pos) < sliding_window)
            out = F.scaled_dot_product_attention(
                q_bh,
                k_exp,
                v_exp,
                attn_mask=mask.unsqueeze(0).unsqueeze(0),
                dropout_p=0.0,
                is_causal=False,
                scale=scale,
            )
        # Retain at most `sliding_window` tokens in VRAM for future steps.
        if k_cat.shape[2] > sliding_window:
            buf.k = k_cat[:, :, -sliding_window:, :].contiguous()
            buf.v = v_cat[:, :, -sliding_window:, :].contiguous()
        else:
            buf.k = k_cat
            buf.v = v_cat
        return out[0].transpose(0, 1).contiguous()

    def forward_request(
        self,
        *,
        slot_id: int,
        layer_idx: int,
        query: torch.Tensor,  # [q_len, H_q, D]
        key: torch.Tensor,    # [q_len, H_kv, D]
        value: torch.Tensor,  # [q_len, H_kv, D]
        seq_len: int,
        scale: float,
        sliding_window: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute O(1)-VRAM sparse (or SWA) attention for a single request slice `[q_len, H_q, D]`."""
        q_len = int(query.shape[0])
        past_len = max(0, int(seq_len) - q_len)

        # Dummy/profile run (block_id == 0 is vLLM's null block): run pure local SDPA
        # without mutating daemon state or allocating persistent session caches.
        if slot_id <= 0:
            q_bh = query.transpose(0, 1).unsqueeze(0)  # [1, H_q, q_len, D]
            k_bh = key.transpose(0, 1).unsqueeze(0)    # [1, H_kv, q_len, D]
            v_bh = value.transpose(0, 1).unsqueeze(0)
            n_rep = int(q_bh.shape[1]) // int(k_bh.shape[1])
            out = F.scaled_dot_product_attention(
                q_bh,
                _repeat_kv(k_bh, n_rep),
                _repeat_kv(v_bh, n_rep),
                attn_mask=None,
                dropout_p=0.0,
                is_causal=(q_len > 1),
                scale=scale,
            )
            return out[0].transpose(0, 1).contiguous()

        if self._first_layer_idx is None:
            self._first_layer_idx = layer_idx
        sess = self._get_or_create_session(slot_id, layer_idx, past_len)
        cache = sess.cache

        # [q_len, H, D] -> [1, H, q_len, D]. Clone K/V because vLLM reuses its
        # activation scratch buffers across forward steps and chunked prefill passes.
        q_bh = query.transpose(0, 1).unsqueeze(0).contiguous()
        k_bh = key.transpose(0, 1).unsqueeze(0).contiguous().clone()
        v_bh = value.transpose(0, 1).unsqueeze(0).contiguous().clone()

        # Interleaved sliding-window layers (e.g. Muse-Glimmer / Gemma 4) are already O(1)
        # VRAM; keep them in a pure GPU rolling window with zero daemon/NVMe overhead.
        if sliding_window is not None and sliding_window > 0:
            return self._forward_swa_layer(
                sess=sess,
                layer_idx=layer_idx,
                q_bh=q_bh,
                k_bh=k_bh,
                v_bh=v_bh,
                sliding_window=int(sliding_window),
                scale=scale,
            )

        if self._first_sparse_layer_idx is None:
            self._first_sparse_layer_idx = layer_idx
        is_first_sparse = layer_idx == self._first_sparse_layer_idx
        # First decode step after a multi-token prefill chunk: trim any prefill overhang
        # back to `recent_window` across all layers so active GPU KV immediately flattens to O(1).
        if q_len == 1 and is_first_sparse and not sess.flushed_after_prefill:
            cache.flush_excess_to_cold()
            sess.flushed_after_prefill = True
        elif q_len > 1 and is_first_sparse:
            sess.flushed_after_prefill = False

        cache.update(k_bh, v_bh, layer_idx)

        # During chunked prefill, query cold NVMe on any chunk when cold blocks exist
        # using the chunk's final token so the last prefill token (which predicts output
        # token #1) attends to retrieved cold needles even when q_len > 512.
        lb = cache._layer(layer_idx)
        if q_len > 1 and lb.evicted_tokens > 0:
            n_kv_heads = int(lb.sink_k.shape[1]) if lb.sink_k is not None else self.n_kv_heads
            q_probe = cache._build_kv_query(q_bh, n_kv_heads, token_index=-1)
            cache._refresh_cold_sync(lb, layer_idx, q_probe, query.device, query.dtype)
            # Run causal SDPA directly over [sink | cold | recent] without re-querying inside attend().
            k_parts = []
            v_parts = []
            if lb.sink_k is not None:
                k_parts.append(lb.sink_k)
                v_parts.append(lb.sink_v)
            if lb.cold_k is not None:
                k_parts.append(lb.cold_k)
                v_parts.append(lb.cold_v)
            if lb.recent_k is not None:
                k_parts.append(lb.recent_k)
                v_parts.append(lb.recent_v)
            k_eff = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
            v_eff = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
            n_rep = int(q_bh.shape[1]) // int(k_eff.shape[1])
            k_exp = _repeat_kv(k_eff, n_rep)
            v_exp = _repeat_kv(v_eff, n_rep)
            s_eff = int(k_eff.shape[2])
            eff_past = s_eff - q_len
            if eff_past <= 0:
                out = F.scaled_dot_product_attention(
                    q_bh, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scale
                )
            else:
                mask = torch.ones((q_len, s_eff), dtype=torch.bool, device=query.device)
                mask[:, eff_past:] = torch.tril(
                    torch.ones((q_len, q_len), dtype=torch.bool, device=query.device)
                )
                out = F.scaled_dot_product_attention(
                    q_bh,
                    k_exp,
                    v_exp,
                    attn_mask=mask.unsqueeze(0).unsqueeze(0),
                    dropout_p=0.0,
                    is_causal=False,
                    scale=scale,
                )
            return out[0].transpose(0, 1).contiguous()

        # Standard prefill (no evicted blocks yet) or live decode (q_len == 1, staggered async prefetch).
        out_bt = cache.attend(
            layer_idx=layer_idx,
            query_states=q_bh,
            scaling=scale,
            is_first_layer=is_first_sparse,
        )
        # out_bt: [1, q_len, H_q, D] -> [q_len, H_q, D]
        return out_bt[0]

    def total_active_gpu_kv_bytes(self) -> int:
        total = 0
        for s in self._sessions.values():
            total += s.cache.active_gpu_kv_bytes()
            for swa in s.swa_layers.values():
                if swa.k is not None:
                    total += swa.k.numel() * swa.k.element_size()
                if swa.v is not None:
                    total += swa.v.numel() * swa.v.element_size()
        return total

    def close(self) -> None:
        for sess in list(self._sessions.values()):
            sess.cache.clear_pending_prefetches()
            if self._client is not None:
                try:
                    self._client.client.purge_salt(sess.salt_bytes)
                except Exception:
                    pass
        self._sessions.clear()
        if self._client is not None:
            self._client.close()
            self._client = None


_RUNTIME_LOCK = threading.Lock()
_GLOBAL_RUNTIMES: Dict[Tuple[int, int], ShardioSparseRuntime] = {}


def get_or_init_runtime(
    *,
    n_kv_heads: int,
    head_dim: int,
    num_layers: int = 1,
    model_id: str = "vllm-sparse",
) -> ShardioSparseRuntime:
    key = (int(n_kv_heads), int(head_dim))
    with _RUNTIME_LOCK:
        rt = _GLOBAL_RUNTIMES.get(key)
        if rt is None:
            rt = ShardioSparseRuntime(
                n_kv_heads=key[0],
                head_dim=key[1],
                num_layers=num_layers,
                model_id=model_id,
            )
            _GLOBAL_RUNTIMES[key] = rt
        return rt


def reset_global_runtime() -> None:
    with _RUNTIME_LOCK:
        for rt in _GLOBAL_RUNTIMES.values():
            rt.close()
        _GLOBAL_RUNTIMES.clear()


@dataclass
class ShardioSparseMetadata:
    num_reqs: int
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    query_start_loc_cpu: List[int]
    seq_lens_cpu: List[int]
    slot_ids_cpu: List[int]


class ShardioSparseMetadataBuilder(AttentionMetadataBuilder):
    _cudagraph_support: ClassVar[Any] = AttentionCGSupport.NEVER

    def __init__(
        self,
        kv_cache_spec: Any,
        layer_names: List[str],
        vllm_config: Any,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        enforce_sparse_nope_guard(vllm_config)
        model_id = "vllm-sparse"
        try:
            model_id = str(vllm_config.model_config.model)
        except Exception:
            pass
        get_or_init_runtime(
            n_kv_heads=int(getattr(kv_cache_spec, "num_kv_heads", 8)),
            head_dim=int(getattr(kv_cache_spec, "head_size", 128)),
            num_layers=max(1, len(layer_names)),
            model_id=model_id,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> ShardioSparseMetadata:
        _ = (common_prefix_len, fast_build)
        num_reqs = int(common_attn_metadata.num_reqs)
        q_starts = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1].tolist()
        seq_lens = common_attn_metadata.seq_lens[:num_reqs].detach().cpu().tolist()
        bt = common_attn_metadata.block_table_tensor
        if bt is not None and bt.numel() > 0 and bt.shape[0] >= num_reqs and bt.shape[1] >= 1:
            slot_ids = bt[:num_reqs, 0].detach().cpu().tolist()
        else:
            slot_ids = [0] * num_reqs
        return ShardioSparseMetadata(
            num_reqs=num_reqs,
            num_actual_tokens=int(common_attn_metadata.num_actual_tokens),
            max_query_len=int(common_attn_metadata.max_query_len),
            max_seq_len=int(common_attn_metadata.max_seq_len),
            query_start_loc_cpu=[int(x) for x in q_starts],
            seq_lens_cpu=[int(x) for x in seq_lens],
            slot_ids_cpu=[int(x) for x in slot_ids],
        )


class ShardioSparseAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: Optional[List[float]] = None,
        sliding_window: Optional[int] = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: Optional[float] = None,
        attn_type: Any = AttentionType.DECODER,
        kv_sharing_target_layer_name: Optional[str] = None,
        sinks: Optional[torch.Tensor] = None,
        use_alibi_sqrt: bool = False,
        chunk_lookback: int = -1,
        **kwargs: Any,
    ) -> None:
        _ = (
            alibi_slopes,
            sliding_window,
            logits_soft_cap,
            kv_sharing_target_layer_name,
            sinks,
            use_alibi_sqrt,
            chunk_lookback,
            kwargs,
        )
        self.num_heads = int(num_heads)
        self.head_size = int(head_size)
        self.scale = float(scale)
        self.num_kv_heads = int(num_kv_heads)
        self.sliding_window = int(sliding_window) if sliding_window is not None else None
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        self._layer_idx_cache: Optional[int] = None

    def forward(
        self,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Optional[ShardioSparseMetadata],
        output: Optional[torch.Tensor] = None,
        output_scale: Optional[torch.Tensor] = None,
        output_block_scale: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        _ = (kv_cache, output_scale, output_block_scale, kwargs)
        if output is None:
            output = torch.empty_like(query)
        if attn_metadata is None:
            # vLLM memory profiling / dummy warmup pass.
            return output.fill_(0)

        num_actual = attn_metadata.num_actual_tokens
        if num_actual == 0:
            return output

        # Multimodal vision encoders (e.g. Muse-Glimmer / Qwen-VL): bidirectional local SDPA
        # with no KV cache state.
        if self.attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
            q_starts = attn_metadata.query_start_loc_cpu
            for r in range(attn_metadata.num_reqs):
                s = q_starts[r]
                e = q_starts[r + 1]
                if e <= s:
                    continue
                q_bh = query[s:e].transpose(0, 1).unsqueeze(0)
                k_bh = key[s:e].transpose(0, 1).unsqueeze(0)
                v_bh = value[s:e].transpose(0, 1).unsqueeze(0)
                n_rep = int(q_bh.shape[1]) // int(k_bh.shape[1])
                out_r = F.scaled_dot_product_attention(
                    q_bh,
                    _repeat_kv(k_bh, n_rep),
                    _repeat_kv(v_bh, n_rep),
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.scale,
                )
                output[s:e].copy_(out_r[0].transpose(0, 1))
            return output

        runtime = get_or_init_runtime(
            n_kv_heads=self.num_kv_heads,
            head_dim=self.head_size,
        )
        if self._layer_idx_cache is None:
            layer_name = str(getattr(layer, "layer_name", f"layer_{id(layer)}"))
            self._layer_idx_cache = runtime.register_layer(
                layer_name, is_sliding=(self.sliding_window is not None)
            )
        layer_idx = self._layer_idx_cache

        q_starts = attn_metadata.query_start_loc_cpu
        seq_lens = attn_metadata.seq_lens_cpu
        slot_ids = attn_metadata.slot_ids_cpu

        # Batched pure-decode GPU fast path: ONE Triton 3-zone kernel launch for all B requests!
        is_pure_decode = (
            self.sliding_window is None
            and attn_metadata.max_query_len == 1
            and attn_metadata.num_reqs > 0
            and attn_metadata.num_actual_tokens == attn_metadata.num_reqs
            and all(sid > 0 for sid in slot_ids)
        )
        if is_pure_decode:
            runtime.forward_decode_batch(
                slot_ids=slot_ids,
                seq_lens=seq_lens,
                layer_idx=layer_idx,
                query=query[: attn_metadata.num_actual_tokens],
                key=key[: attn_metadata.num_actual_tokens],
                value=value[: attn_metadata.num_actual_tokens],
                scale=self.scale,
                out=output[: attn_metadata.num_actual_tokens],
            )
            return output

        # Mixed prefill + decode batch: coalesce any decode cold loads into ONE batch RPC.
        if self.sliding_window is None and attn_metadata.num_reqs > 1:
            runtime.batch_warm_cold_decode(
                slot_ids=slot_ids,
                q_starts=q_starts,
                seq_lens=seq_lens,
                layer_idx=layer_idx,
                query=query,
            )

        for r in range(attn_metadata.num_reqs):
            s = q_starts[r]
            e = q_starts[r + 1]
            if e <= s:
                continue
            out_r = runtime.forward_request(
                slot_id=slot_ids[r],
                layer_idx=layer_idx,
                query=query[s:e],
                key=key[s:e],
                value=value[s:e],
                seq_len=seq_lens[r],
                scale=self.scale,
                sliding_window=self.sliding_window,
            )
            output[s:e].copy_(out_r)

        return output


class ShardioSparseAttentionBackend(AttentionBackend):
    """vLLM V1 attention backend providing constant-VRAM sparse offload via `shardiokv-daemon`."""

    supported_dtypes: ClassVar[List[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[List[str]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]
    forward_includes_kv_cache_update: bool = True

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type[ShardioSparseAttentionImpl]:
        return ShardioSparseAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[ShardioSparseMetadataBuilder]:
        return ShardioSparseMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> List[Any]:
        _ = kv_cache_spec
        return [MultipleOf(16)]

    @classmethod
    def supports_block_size(cls, block_size: Optional[int]) -> bool:
        if block_size is None:
            return True
        return block_size % 16 == 0

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size >= 32

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
        )

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return True
