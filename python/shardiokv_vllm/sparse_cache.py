"""Phase 2 Constant-VRAM (`O(1)`) Sparse Attention Cache backed by `shardiokv-daemon`.

Provides `ShardioSparseCache` and `install_shardiokv_sparse_attention(model, cache)` for any
frozen HuggingFace Transformers causal LM (`Qwen3`, `Llama-3`, `Mistral`, `Gemma`, etc.) with
zero retraining and zero model weight/code edits:

- **Flat `O(1)` GPU KV VRAM:** retains only `[sink_tokens | active_cold_blocks | recent_window]`
  on GPU regardless of total context length (32K, 64K, 128K+).
- **Zero permanent Host RAM:** evicted middle blocks (`block_size=16`) stream over zero-copy
  `memfd` into `shardiokv-daemon`, where Rust builds the outward-rounded 2-level `Super-Box (B=64)`
  + `DC-Box (B=16)` index and compresses `(K, V)` (`Fp8E4m3`, `TurboQuant35`, `TurboQuant25`, or
  `KvtcPerLayer`) onto `0600` NVMe (`POSIX_FADV_DONTNEED`).
- **Staggered double-buffered async NVMe prefetch:** during decode, layers stagger their
  `start_prefetch()` calls modulo `refresh_interval` into ping-pong `memfd` buffers so NVMe
  reads + Rayon decompression overlap with GPU compute and eliminate synchronized refresh spikes.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .hisparse_adapter import ShardioSparseOffloadClient
from .lse_merge import merge_lse_2way, merge_lse_3way, sdpa_with_lse

try:
    from transformers.cache_utils import Cache as _HfCache
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
except Exception:  # pragma: no cover - optional runtime dependency
    _HfCache = object  # type: ignore[assignment,misc]
    ALL_ATTENTION_FUNCTIONS = None  # type: ignore[assignment]


_ACTIVE_CACHE_LOCK = threading.Lock()
_ACTIVE_SPARSE_CACHE: Optional["ShardioSparseCache"] = None


@dataclass
class _SparseLayerBuf:
    sink_k: Optional[torch.Tensor] = None  # [1, H, S_sink, D]
    sink_v: Optional[torch.Tensor] = None
    recent_k: Optional[torch.Tensor] = None  # [1, H, S_recent, D]
    recent_v: Optional[torch.Tensor] = None
    recent_k_cap: Optional[torch.Tensor] = None  # pre-allocated rolling capacity buffer for zero-cat decode append
    recent_v_cap: Optional[torch.Tensor] = None
    recent_len: int = 0
    cold_k: Optional[torch.Tensor] = None  # [1, H, S_cold, D]
    cold_v: Optional[torch.Tensor] = None
    evicted_tokens: int = 0
    total_tokens: int = 0
    pending_prefetch_id: Optional[int] = None
    last_selected_blocks: List[int] = field(default_factory=list)
    last_prune_ratio: float = 0.0


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, num_kv_heads, n_rep, slen, head_dim)
        .reshape(batch, num_kv_heads * n_rep, slen, head_dim)
    )


class ShardioSparseCache(_HfCache):
    """Constant-VRAM `O(1)` HuggingFace `Cache` backed by `shardiokv-daemon` `Super-Box + DC-Box`."""

    def __init__(
        self,
        sparse_client: ShardioSparseOffloadClient,
        *,
        session_id: str,
        num_hidden_layers: int,
        sink_tokens: int = 64,
        recent_window: int = 512,
        block_size: int = 16,
        top_ub: int = 24,
        top_mid: int = 12,
        expand_lo: int = -8,
        expand_hi: int = 24,
        max_cold_blocks: int = 48,
        refresh_interval: int = 16,
        stagger_async_prefetch: bool = True,
        cross_layer_hints: bool = False,
        cache_salt: bytes = b"",
    ) -> None:
        # Initialize HF Cache base safely across transformers 4.x and 5.x.
        if _HfCache is not object:
            try:
                super().__init__(layers=[])
            except TypeError:
                try:
                    super().__init__()
                except Exception:
                    pass
        self.sparse = sparse_client
        self.session_id = session_id
        self.num_hidden_layers = int(num_hidden_layers)
        self.sink_tokens = int(sink_tokens)
        self.recent_window = int(recent_window)
        self.block_size = int(block_size)
        self.top_ub = int(top_ub)
        self.top_mid = int(top_mid)
        self.expand_lo = int(expand_lo)
        self.expand_hi = int(expand_hi)
        self.max_cold_blocks = int(max_cold_blocks)
        self.refresh_interval = max(1, int(refresh_interval))
        self.stagger_async_prefetch = bool(stagger_async_prefetch)
        self.cross_layer_hints = bool(cross_layer_hints)
        self.cache_salt = bytes(cache_salt)

        self._layers: Dict[int, _SparseLayerBuf] = {
            i: _SparseLayerBuf() for i in range(self.num_hidden_layers)
        }
        self._decode_step = 0
        self.total_offloaded_raw_bytes = 0
        self.total_offloaded_comp_bytes = 0
        self.total_queries = 0
        self.total_async_prefetches = 0
        self.prune_ratios: List[float] = []

    def _layer(self, layer_idx: int) -> _SparseLayerBuf:
        if layer_idx not in self._layers:
            self._layers[layer_idx] = _SparseLayerBuf()
        return self._layers[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._layer(layer_idx).total_tokens

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> Tuple[int, int]:
        # Our `shardiokv_sparse` backend constructs its own O(1) causal mask internally,
        # avoiding transformers' O(Q * T) dense mask allocation at 64K-128K+.
        _ = layer_idx
        return int(query_length), 0

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_max_length(self) -> Optional[int]:
        return None

    def is_compileable(self) -> bool:
        return False

    def is_initialized(self) -> bool:
        return self.get_seq_length(0) > 0

    @property
    def is_sliding(self) -> List[bool]:
        return [False] * self.num_hidden_layers

    @property
    def is_linear(self) -> List[bool]:
        return [False] * self.num_hidden_layers

    @property
    def is_dummy(self) -> List[bool]:
        return [False] * self.num_hidden_layers

    def __len__(self) -> int:
        return self.num_hidden_layers

    def active_gpu_kv_bytes(self) -> int:
        """Exact byte footprint of all unique KV backing allocations resident in GPU VRAM."""
        total = 0
        seen_storages: set[tuple[str, int]] = set()
        for lb in self._layers.values():
            rec_k = lb.recent_k_cap if lb.recent_k_cap is not None else lb.recent_k
            rec_v = lb.recent_v_cap if lb.recent_v_cap is not None else lb.recent_v
            for t in (lb.sink_k, lb.sink_v, rec_k, rec_v, lb.cold_k, lb.cold_v):
                if t is None:
                    continue
                st = t.untyped_storage()
                key = (str(t.device), int(st.data_ptr()))
                if key not in seen_storages:
                    seen_storages.add(key)
                    total += int(st.nbytes())
        return total

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _ = (cache_kwargs, kwargs)
        lb = self._layer(layer_idx)
        new_len = int(key_states.shape[2])

        # 1. Fill initial sink tokens verbatim on GPU.
        sink_cur = 0 if lb.sink_k is None else int(lb.sink_k.shape[2])
        rem_k, rem_v = key_states, value_states
        if sink_cur < self.sink_tokens:
            need = min(self.sink_tokens - sink_cur, new_len)
            add_k = rem_k[:, :, :need, :]
            add_v = rem_v[:, :, :need, :]
            lb.sink_k = add_k.contiguous().clone() if lb.sink_k is None else torch.cat([lb.sink_k, add_k], dim=2)
            lb.sink_v = add_v.contiguous().clone() if lb.sink_v is None else torch.cat([lb.sink_v, add_v], dim=2)
            rem_k = rem_k[:, :, need:, :]
            rem_v = rem_v[:, :, need:, :]

        # 2. Append remainder to the hot recent window (zero-cat in-place append on decode!).
        rem_len = int(rem_k.shape[2])
        if rem_len > 0:
            cap_needed = self.recent_window + 2 * self.block_size
            if rem_len == 1 and lb.recent_k is not None:
                # Lazily promote `recent_k` into a static rolling capacity buffer on decode so
                # single-token appends do zero allocations and zero `torch.cat` copies.
                cur_len = int(lb.recent_k.shape[2])
                if lb.recent_k_cap is None or int(lb.recent_k_cap.shape[2]) < cur_len + 1:
                    new_cap = max(cap_needed, cur_len + self.block_size)
                    _, h, _, d = rem_k.shape
                    lb.recent_k_cap = torch.empty((1, h, new_cap, d), dtype=rem_k.dtype, device=rem_k.device)
                    lb.recent_v_cap = torch.empty((1, h, new_cap, d), dtype=rem_v.dtype, device=rem_v.device)
                    lb.recent_k_cap[:, :, :cur_len, :].copy_(lb.recent_k)
                    lb.recent_v_cap[:, :, :cur_len, :].copy_(lb.recent_v)
                    lb.recent_len = cur_len
                pos = lb.recent_len
                lb.recent_k_cap[:, :, pos : pos + 1, :].copy_(rem_k)
                lb.recent_v_cap[:, :, pos : pos + 1, :].copy_(rem_v)  # type: ignore[union-attr]
                lb.recent_len = pos + 1
                lb.recent_k = lb.recent_k_cap[:, :, : lb.recent_len, :]
                lb.recent_v = lb.recent_v_cap[:, :, : lb.recent_len, :]  # type: ignore[union-attr]
            else:
                lb.recent_k_cap = None
                lb.recent_v_cap = None
                lb.recent_k = rem_k.contiguous().clone() if lb.recent_k is None else torch.cat([lb.recent_k, rem_k], dim=2)
                lb.recent_v = rem_v.contiguous().clone() if lb.recent_v is None else torch.cat([lb.recent_v, rem_v], dim=2)
                lb.recent_len = int(lb.recent_k.shape[2])

        lb.total_tokens += new_len

        # 3. Evict overflow full blocks strictly BEFORE attention only for tokens strictly older
        #    than `max(recent_window, new_len)` so the entire current chunk stays intact for causal attention.
        keep_recent = max(self.recent_window, new_len)
        if lb.recent_k is not None and int(lb.recent_k.shape[2]) >= keep_recent + self.block_size:
            overflow = int(lb.recent_k.shape[2]) - keep_recent
            n_evict_blocks = overflow // self.block_size
            evict_toks = n_evict_blocks * self.block_size
            if evict_toks > 0:
                # Always `.clone()` before shifting the rolling capacity buffer: for `H_kv == 1`,
                # `lb.recent_k[:, :, :evict_toks, :]` is already contiguous so `.contiguous()` alone
                # would preserve an alias into `lb.recent_k_cap` and get overwritten by the shift.
                ev_k = lb.recent_k[:, :, :evict_toks, :].contiguous().clone()
                ev_v = lb.recent_v[:, :, :evict_toks, :].contiguous().clone()
                rem_after = int(lb.recent_k.shape[2]) - evict_toks
                if lb.recent_k_cap is not None and lb.recent_v_cap is not None:
                    # Shift surviving recent tokens in-place inside the static rolling buffer.
                    surv_k = lb.recent_k_cap[:, :, evict_toks : evict_toks + rem_after, :].clone()
                    surv_v = lb.recent_v_cap[:, :, evict_toks : evict_toks + rem_after, :].clone()
                    lb.recent_k_cap[:, :, :rem_after, :].copy_(surv_k)
                    lb.recent_v_cap[:, :, :rem_after, :].copy_(surv_v)
                    lb.recent_len = rem_after
                    lb.recent_k = lb.recent_k_cap[:, :, :rem_after, :]
                    lb.recent_v = lb.recent_v_cap[:, :, :rem_after, :]
                else:
                    lb.recent_k = lb.recent_k[:, :, evict_toks:, :].contiguous()
                    lb.recent_v = lb.recent_v[:, :, evict_toks:, :].contiguous()
                    lb.recent_len = rem_after
                self._offload_blocks(lb, layer_idx, ev_k, ev_v, n_evict_blocks)

        return key_states, value_states

    def flush_excess_to_cold(self) -> None:
        """Trim any temporary prefill-chunk recent overhang back to `recent_window` after prefill."""
        for layer_idx, lb in self._layers.items():
            if lb.recent_k is not None and int(lb.recent_k.shape[2]) >= self.recent_window + self.block_size:
                overflow = int(lb.recent_k.shape[2]) - self.recent_window
                n_evict_blocks = overflow // self.block_size
                evict_toks = n_evict_blocks * self.block_size
                if evict_toks > 0:
                    ev_k = lb.recent_k[:, :, :evict_toks, :].contiguous().clone()
                    ev_v = lb.recent_v[:, :, :evict_toks, :].contiguous().clone()
                    lb.recent_k_cap = None
                    lb.recent_v_cap = None
                    lb.recent_k = lb.recent_k[:, :, evict_toks:, :].contiguous()
                    lb.recent_v = lb.recent_v[:, :, evict_toks:, :].contiguous()
                    lb.recent_len = int(lb.recent_k.shape[2])
                    self._offload_blocks(lb, layer_idx, ev_k, ev_v, n_evict_blocks)

    def _offload_blocks(
        self,
        lb: _SparseLayerBuf,
        layer_idx: int,
        ev_k: torch.Tensor,
        ev_v: torch.Tensor,
        n_blocks: int,
    ) -> None:
        # ev_k, ev_v: [1, H, n_blocks * block_size, D] -> [n_blocks, 2, H, block_size, D]
        _, h, _, d = ev_k.shape
        k_blk = ev_k[0].reshape(h, n_blocks, self.block_size, d).permute(1, 0, 2, 3)
        v_blk = ev_v[0].reshape(h, n_blocks, self.block_size, d).permute(1, 0, 2, 3)
        kv_blk = torch.stack([k_blk, v_blk], dim=1).contiguous()
        base_tok = self.sink_tokens + lb.evicted_tokens
        _, rb, cb = self.sparse.append_cold_blocks(
            session_id=self.session_id,
            layer_id=layer_idx,
            kv_blocks=kv_blk,
            base_token_offset=base_tok,
            cache_salt=self.cache_salt,
        )
        lb.evicted_tokens += n_blocks * self.block_size
        self.total_offloaded_raw_bytes += rb
        self.total_offloaded_comp_bytes += cb

    def _build_kv_query(
        self, query_states: torch.Tensor, n_kv_heads: int, *, token_index: int = -1
    ) -> torch.Tensor:
        """Fold GQA query heads at a single exact token `[1, H_q, Q_len, D]` -> `[H_kv, D]`.

        Selecting a single token preserves exact RoPE phase with zero cross-position averaging.
        """
        _, h_q, _, d = query_states.shape
        q_tok = query_states[0, :, token_index, :].float()  # [H_q, D]
        if h_q == n_kv_heads:
            return q_tok
        group = h_q // n_kv_heads
        return q_tok.view(n_kv_heads, group, d).mean(dim=1)

    def _apply_loaded_blocks(
        self,
        lb: _SparseLayerBuf,
        resp: Dict[str, Any],
        loaded: torch.Tensor,
        dtype: torch.dtype,
    ) -> None:
        lb.last_selected_blocks = list(resp.get("selected_blocks", []))
        pr = float(resp.get("prune_ratio", 0.0))
        lb.last_prune_ratio = pr
        self.prune_ratios.append(pr)
        if loaded.shape[0] == 0:
            lb.cold_k = None
            lb.cold_v = None
            return
        # loaded: [n_sel, 2, H, B, D] -> [1, H, n_sel * B, D]
        n_sel, _, h, b, d = loaded.shape
        k_cold = loaded[:, 0].permute(1, 0, 2, 3).reshape(1, h, n_sel * b, d).to(dtype)
        v_cold = loaded[:, 1].permute(1, 0, 2, 3).reshape(1, h, n_sel * b, d).to(dtype)
        lb.cold_k = k_cold.contiguous()
        lb.cold_v = v_cold.contiguous()

    def _scout_hint_blocks(self, layer_idx: int) -> List[int]:
        if not self.cross_layer_hints or layer_idx <= 0:
            return []
        prev = self._layers.get(layer_idx - 1)
        if prev is None or not prev.last_selected_blocks:
            return []
        # Share up to half of max_cold_blocks from the immediately preceding scout layer.
        cap = max(1, self.max_cold_blocks // 2)
        return list(prev.last_selected_blocks[:cap])

    def _refresh_cold_sync(
        self, lb: _SparseLayerBuf, layer_idx: int, q_probe: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> None:
        resp, loaded = self.sparse.query_and_load_blocks(
            session_id=self.session_id,
            layer_id=layer_idx,
            query=q_probe,
            top_ub=self.top_ub,
            top_mid=self.top_mid,
            expand_lo=self.expand_lo,
            expand_hi=self.expand_hi,
            max_blocks=self.max_cold_blocks,
            cache_salt=self.cache_salt,
            hint_blocks=self._scout_hint_blocks(layer_idx),
            device=device,
        )
        self.total_queries += 1
        self._apply_loaded_blocks(lb, resp, loaded, dtype)

    def step_decode_prefetch(
        self,
        *,
        layer_idx: int,
        query_states: torch.Tensor,  # [1, H_q, 1, D]
        is_first_layer: Optional[bool] = None,
    ) -> _SparseLayerBuf:
        """Advance decode step counter and collect/launch staggered async cold prefetch."""
        lb = self._layer(layer_idx)
        if lb.evicted_tokens <= 0:
            return lb
        device = query_states.device
        dtype = query_states.dtype
        n_kv_heads = int(lb.sink_k.shape[1]) if lb.sink_k is not None else self.sparse.n_kv_heads
        step_leader = (layer_idx == 0) if is_first_layer is None else bool(is_first_layer)
        if step_leader:
            self._decode_step += 1

        if self.stagger_async_prefetch:
            if lb.pending_prefetch_id is not None:
                pid = lb.pending_prefetch_id
                lb.pending_prefetch_id = None
                resp, loaded = self.sparse.wait_prefetch_blocks(pid, device=device)
                self._apply_loaded_blocks(lb, resp, loaded, dtype)
            if lb.cold_k is None:
                q_probe = self._build_kv_query(query_states, n_kv_heads)
                self._refresh_cold_sync(lb, layer_idx, q_probe, device, dtype)
            elif (self._decode_step + layer_idx) % self.refresh_interval == 0:
                q_probe = self._build_kv_query(query_states, n_kv_heads)
                if self.sparse.has_free_prefetch_bank():
                    lb.pending_prefetch_id = self.sparse.start_prefetch(
                        session_id=self.session_id,
                        layer_id=layer_idx,
                        query=q_probe,
                        top_ub=self.top_ub,
                        top_mid=self.top_mid,
                        expand_lo=self.expand_lo,
                        expand_hi=self.expand_hi,
                        max_blocks=self.max_cold_blocks,
                        cache_salt=self.cache_salt,
                        hint_blocks=self._scout_hint_blocks(layer_idx),
                    )
                    self.total_async_prefetches += 1
                else:
                    self._refresh_cold_sync(lb, layer_idx, q_probe, device, dtype)
        else:
            if lb.cold_k is None or (self._decode_step % self.refresh_interval == 0):
                q_probe = self._build_kv_query(query_states, n_kv_heads)
                self._refresh_cold_sync(lb, layer_idx, q_probe, device, dtype)
        return lb

    def attend(
        self,
        *,
        layer_idx: int,
        query_states: torch.Tensor,
        scaling: float,
        is_first_layer: Optional[bool] = None,
    ) -> torch.Tensor:
        """Compute O(1)-VRAM sparse attention over `[sink | cold_retrieved | recent]`."""
        lb = self._layer(layer_idx)
        q_len = int(query_states.shape[2])
        device = query_states.device
        dtype = query_states.dtype

        if lb.evicted_tokens > 0:
            n_kv_heads = int(lb.sink_k.shape[1]) if lb.sink_k is not None else self.sparse.n_kv_heads
            if q_len > 1:
                # Prefill chunk: only query cold NVMe on compact question/follow-up chunks
                # (or when no cold working set is populated yet and chunk is <= 512 tokens).
                if q_len <= 512:
                    q_probe = self._build_kv_query(query_states, n_kv_heads)
                    self._refresh_cold_sync(lb, layer_idx, q_probe, device, dtype)
            else:
                # Live decode step (q_len == 1)
                step_leader = (layer_idx == 0) if is_first_layer is None else bool(is_first_layer)
                if step_leader:
                    self._decode_step += 1

                if self.stagger_async_prefetch:
                    # 1. Collect any async prefetch launched on this layer's prior refresh pass.
                    if lb.pending_prefetch_id is not None:
                        pid = lb.pending_prefetch_id
                        lb.pending_prefetch_id = None
                        resp, loaded = self.sparse.wait_prefetch_blocks(pid, device=device)
                        self._apply_loaded_blocks(lb, resp, loaded, dtype)

                    # 2. If cold scratch is still empty on the first decode token, load once synchronously.
                    if lb.cold_k is None:
                        q_probe = self._build_kv_query(query_states, n_kv_heads)
                        self._refresh_cold_sync(lb, layer_idx, q_probe, device, dtype)
                    elif (self._decode_step + layer_idx) % self.refresh_interval == 0:
                        # Launch staggered non-blocking NVMe prefetch into a dedicated staging bank
                        # (falling back cleanly to sync refresh if all async banks are busy).
                        q_probe = self._build_kv_query(query_states, n_kv_heads)
                        if self.sparse.has_free_prefetch_bank():
                            lb.pending_prefetch_id = self.sparse.start_prefetch(
                                session_id=self.session_id,
                                layer_id=layer_idx,
                                query=q_probe,
                                top_ub=self.top_ub,
                                top_mid=self.top_mid,
                                expand_lo=self.expand_lo,
                                expand_hi=self.expand_hi,
                                max_blocks=self.max_cold_blocks,
                                cache_salt=self.cache_salt,
                                hint_blocks=self._scout_hint_blocks(layer_idx),
                            )
                            self.total_async_prefetches += 1
                        else:
                            self._refresh_cold_sync(lb, layer_idx, q_probe, device, dtype)
                else:
                    if lb.cold_k is None or (self._decode_step % self.refresh_interval == 0):
                        q_probe = self._build_kv_query(query_states, n_kv_heads)
                        self._refresh_cold_sync(lb, layer_idx, q_probe, device, dtype)

        # Zero-cat multi-zone online-softmax LSE merge on decode (`q_len == 1`):
        # keeps `[sink, cold, recent]` in disjoint GPU buffers without per-step `torch.cat`.
        if q_len == 1:
            zones: List[Tuple[torch.Tensor, torch.Tensor]] = []
            if lb.sink_k is not None and lb.sink_k.shape[2] > 0:
                zones.append((lb.sink_k, lb.sink_v))  # type: ignore[arg-type]
            if lb.cold_k is not None and lb.cold_k.shape[2] > 0:
                zones.append((lb.cold_k, lb.cold_v))  # type: ignore[arg-type]
            if lb.recent_k is not None and lb.recent_k.shape[2] > 0:
                zones.append((lb.recent_k, lb.recent_v))  # type: ignore[arg-type]
            if len(zones) == 1:
                zk, zv = zones[0]
                n_rep = int(query_states.shape[1]) // int(zk.shape[1])
                out = F.scaled_dot_product_attention(
                    query_states,
                    _repeat_kv(zk, n_rep),
                    _repeat_kv(zv, n_rep),
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=scaling,
                )
            elif len(zones) == 2:
                o1, l1 = sdpa_with_lse(query_states, zones[0][0], zones[0][1], scale=scaling, is_causal=False)
                o2, l2 = sdpa_with_lse(query_states, zones[1][0], zones[1][1], scale=scaling, is_causal=False)
                out = merge_lse_2way(o1, l1, o2, l2)
            else:
                o1, l1 = sdpa_with_lse(query_states, zones[0][0], zones[0][1], scale=scaling, is_causal=False)
                o2, l2 = sdpa_with_lse(query_states, zones[1][0], zones[1][1], scale=scaling, is_causal=False)
                o3, l3 = sdpa_with_lse(query_states, zones[2][0], zones[2][1], scale=scaling, is_causal=False)
                out = merge_lse_3way(o1, l1, o2, l2, o3, l3)
            return out.transpose(1, 2).contiguous()

        k_parts: List[torch.Tensor] = []
        v_parts: List[torch.Tensor] = []
        if lb.sink_k is not None:
            k_parts.append(lb.sink_k)
            v_parts.append(lb.sink_v)  # type: ignore[arg-type]
        if lb.cold_k is not None:
            k_parts.append(lb.cold_k)
            v_parts.append(lb.cold_v)  # type: ignore[arg-type]
        if lb.recent_k is not None:
            k_parts.append(lb.recent_k)
            v_parts.append(lb.recent_v)  # type: ignore[arg-type]

        k_eff = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
        v_eff = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)

        n_rep = int(query_states.shape[1]) // int(k_eff.shape[1])
        k_exp = _repeat_kv(k_eff, n_rep)
        v_exp = _repeat_kv(v_eff, n_rep)

        s_eff = int(k_eff.shape[2])
        past_len = s_eff - q_len
        if past_len <= 0:
            out = F.scaled_dot_product_attention(
                query_states, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scaling
            )
        else:
            mask = torch.ones((q_len, s_eff), dtype=torch.bool, device=device)
            mask[:, past_len:] = torch.tril(
                torch.ones((q_len, q_len), dtype=torch.bool, device=device)
            )
            out = F.scaled_dot_product_attention(
                query_states,
                k_exp,
                v_exp,
                attn_mask=mask.unsqueeze(0).unsqueeze(0),
                dropout_p=0.0,
                is_causal=False,
                scale=scaling,
            )

        return out.transpose(1, 2).contiguous()

    def clear_pending_prefetches(self) -> None:
        for lb in self._layers.values():
            if lb.pending_prefetch_id is not None:
                try:
                    self.sparse.wait_prefetch_blocks(lb.pending_prefetch_id)
                except Exception:
                    pass
                lb.pending_prefetch_id = None


def _shardiokv_sparse_attention_forward(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None]:
    _ = (key, value, attention_mask, dropout, kwargs)
    cache = _ACTIVE_SPARSE_CACHE
    if cache is None:
        raise RuntimeError(
            "shardiokv_sparse attention backend invoked outside `use_shardiokv_sparse_cache(cache)`"
        )
    out = cache.attend(layer_idx=int(module.layer_idx), query_states=query, scaling=float(scaling))
    return out, None


def register_shardiokv_sparse_attention() -> str:
    """Register `shardiokv_sparse` in HuggingFace `ALL_ATTENTION_FUNCTIONS` (idempotent)."""
    if ALL_ATTENTION_FUNCTIONS is None:
        raise RuntimeError("transformers>=4.48 with ALL_ATTENTION_FUNCTIONS is required")
    ALL_ATTENTION_FUNCTIONS["shardiokv_sparse"] = _shardiokv_sparse_attention_forward
    return "shardiokv_sparse"


@contextlib.contextmanager
def use_shardiokv_sparse_cache(model: Any, cache: ShardioSparseCache):
    """Context manager activating `ShardioSparseCache` on any frozen HuggingFace causal LM."""
    global _ACTIVE_SPARSE_CACHE
    name = register_shardiokv_sparse_attention()
    prev_impl = getattr(model.config, "_attn_implementation", "sdpa")
    with _ACTIVE_CACHE_LOCK:
        prev_cache = _ACTIVE_SPARSE_CACHE
        _ACTIVE_SPARSE_CACHE = cache
        model.config._attn_implementation = name
    try:
        yield cache
    finally:
        cache.clear_pending_prefetches()
        with _ACTIVE_CACHE_LOCK:
            model.config._attn_implementation = prev_impl
            _ACTIVE_SPARSE_CACHE = prev_cache
