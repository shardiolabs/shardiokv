"""Phase 2 Sparse Offload Bridge (`DC-Box` + compressed L2 NVMe + vLLM MultiConnector/HiSparse).

Connects sparse-attention models (Qwen4-35B-A3B QSA, DeepSeek MLA, or dense GQA with
page-level Top-K retrieval) to `shardiokv-daemon`'s `SparseAppendBlocks` and
`SparseQueryBlocks` RPCs over zero-copy `memfd`, keeping GPU VRAM O(1) while storing
cold blocks compressed (`TurboQuant35` ~3.5-4.3x or `KVTC` 14-20x) on `0600` NVMe (`DONTNEED`).

Also provides `build_hisparse_multiconnector_config()` to compose `ShardioKVConnector`
cleanly with vLLM's `MultiConnector` / `HiSparseConnector`.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import torch
else:
    try:
        import torch
    except ImportError:  # pragma: no cover - optional for config-only callers
        torch = None  # type: ignore[assignment]

from .client import MemfdPool, ShardioKvClient


def build_hisparse_multiconnector_config(
    *,
    socket_path: str | Path,
    token_file: str | Path,
    codec: str = "TurboQuant35",
    chunk_blocks: int = 4,
    include_hisparse: bool = True,
    hisparse_extra_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a vLLM V1 `MultiConnector` dict composing `HiSparseConnector` + `ShardioKVConnector`."""
    connectors: List[Dict[str, Any]] = []
    if include_hisparse:
        connectors.append(
            {
                "kv_connector": "HiSparseConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": dict(hisparse_extra_config or {}),
            }
        )
    connectors.append(
        {
            "kv_connector": "ShardioKVConnector",
            "kv_connector_module_path": "shardiokv_vllm.connector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "socket_path": str(socket_path),
                "token_file": str(token_file),
                "codec": codec,
                "chunk_blocks": int(chunk_blocks),
            },
        }
    )
    return {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "connectors": connectors,
        },
    }


def render_hisparse_multiconnector_json(**kwargs: Any) -> str:
    return json.dumps(build_hisparse_multiconnector_config(**kwargs))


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
        num_prefetch_banks: int = 8,
        preferred_codec: str = "TurboQuant35",
    ):
        self.model_digest = list(hashlib.sha256(model_id.encode("utf-8")).digest())
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.tokens_per_block = int(tokens_per_block)
        # One block = [2, H, tokens_per_block, D] BF16
        self.slot_bytes = 2 * self.n_kv_heads * self.tokens_per_block * self.head_dim * 2
        self.max_staging_blocks = int(max_staging_blocks)
        self.num_prefetch_banks = max(2, int(num_prefetch_banks))

        # Use a 60s UDS timeout (above `sparse_prefetch_wait`'s 30s timeout) so slow cold NVMe
        # prefetches never trigger a premature client socket close.
        self.client = ShardioKvClient(socket_path, launch_token_hex, timeout_s=60.0)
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
        # Bank 0 is reserved exclusively for synchronous RPCs (`append_cold_blocks` and
        # `query_and_load_blocks`). Banks 1..=num_prefetch_banks are dedicated per-request
        # async prefetch arenas so concurrent staggered prefetches across layers can NEVER
        # overwrite each other or collide with synchronous evictions.
        total_slots = self.max_staging_blocks * (1 + self.num_prefetch_banks)
        self._pool = MemfdPool(
            total_slots, self.slot_bytes, name="shardiokv_sparse_slab"
        )
        self.client.register_memfd_pool(self._pool_id, self._pool)
        self._bank_lock = threading.Lock()
        self._sync_bank_in_use: bool = False
        self._free_prefetch_banks: List[int] = list(range(1, 1 + self.num_prefetch_banks))
        self._pending_prefetches: Dict[int, Tuple[int, List[int]]] = {}
        # Timed-out prefetches whose background daemon work may still be writing into `bank_id`.
        # Quarantined banks are never reused until a non-blocking reap confirms completion.
        self._quarantined_prefetches: Dict[int, int] = {}

    def reap_quarantined_prefetches(self) -> int:
        """Non-blockingly poll timed-out prefetches and release banks once daemon ops finish."""
        with self._bank_lock:
            pending = list(self._quarantined_prefetches.items())
        reaped = 0
        for pid, bank_id in pending:
            try:
                self.client.sparse_prefetch_wait(pid, timeout_ms=0)
                done = True
            except RuntimeError as exc:
                msg = str(exc)
                if "[prefetch_timeout]" in msg:
                    done = False
                elif "[unknown_prefetch]" in msg:
                    done = True
                else:
                    # Fatal socket/protocol error: keep bank quarantined so we never alias it.
                    done = False
            if done:
                with self._bank_lock:
                    if self._quarantined_prefetches.pop(pid, None) is not None:
                        self._free_prefetch_banks.append(bank_id)
                        reaped += 1
        return reaped

    def _acquire_sync_bank(self) -> int:
        """Acquire exclusive ownership of a bank for a synchronous RPC (Bank 0 preferred)."""
        self.reap_quarantined_prefetches()
        with self._bank_lock:
            if not self._sync_bank_in_use:
                self._sync_bank_in_use = True
                return 0
            if self._free_prefetch_banks:
                return self._free_prefetch_banks.pop()
            raise RuntimeError("all sparse staging banks are currently leased")

    def _acquire_banks(self, max_count: int) -> List[int]:
        """Acquire exclusive leases on up to `max_count` banks (Bank 0 + free prefetch banks)."""
        self.reap_quarantined_prefetches()
        need = max(1, int(max_count))
        leased: List[int] = []
        with self._bank_lock:
            if not self._sync_bank_in_use:
                self._sync_bank_in_use = True
                leased.append(0)
            while len(leased) < need and self._free_prefetch_banks:
                leased.append(self._free_prefetch_banks.pop())
        if not leased:
            raise RuntimeError("all sparse staging banks are currently leased")
        return leased

    def _release_banks(self, bank_ids: Sequence[int]) -> None:
        with self._bank_lock:
            for bid in bank_ids:
                if bid == 0:
                    self._sync_bank_in_use = False
                elif bid not in self._free_prefetch_banks:
                    self._free_prefetch_banks.append(bid)

    @classmethod
    def from_env(
        cls,
        *,
        model_id: str,
        n_kv_heads: int,
        head_dim: int,
        tokens_per_block: int = 16,
        max_staging_blocks: int = 64,
        preferred_codec: Optional[str] = None,
    ) -> "ShardioSparseOffloadClient":
        """Connect using `SHARDIOKV_SOCKET` / `SHARDIOKV_TOKEN_FILE` exported by `shardiokv run`."""
        import os

        sock = os.environ.get("SHARDIOKV_SOCKET")
        tok_file = os.environ.get("SHARDIOKV_TOKEN_FILE")
        if not sock or not tok_file:
            raise ValueError(
                "SHARDIOKV_SOCKET and SHARDIOKV_TOKEN_FILE must be set (or run under `shardiokv run -- ...`)"
            )
        tok = Path(tok_file).read_text(encoding="utf-8").strip()
        codec = preferred_codec or os.environ.get("SHARDIOKV_WIRE_CODEC", "TurboQuant35")
        return cls(
            socket_path=sock,
            launch_token_hex=tok,
            model_id=model_id,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_staging_blocks=max_staging_blocks,
            preferred_codec=codec,
        )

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

        bank_id = self._acquire_sync_bank()
        base = bank_id * self.max_staging_blocks
        try:
            for start in range(0, n_blocks, self.max_staging_blocks):
                end = min(start + self.max_staging_blocks, n_blocks)
                cnt = end - start
                slot_ids = [base + i for i in range(cnt)]
                for i in range(cnt):
                    raw = cpu_blocks[start + i].view(torch.uint8).numpy().tobytes()
                    self._pool.write_slot(base + i, raw)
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
        finally:
            self._release_banks([bank_id])
        return total_indexed, total_raw, total_comp

    def offload_vllm_paged_blocks(
        self,
        *,
        session_id: str,
        layer_id: int,
        vllm_kv_layer: torch.Tensor,
        block_ids: Sequence[int],
        base_token_offset: int,
        cache_salt: bytes = b"",
    ) -> Tuple[int, int, int]:
        """Evict cold vLLM paged KV blocks (`[B, H, N, 2*D]` or `[2, B, N, H, D]`) straight to `DC-Box` + L2."""
        idx = torch.tensor(list(block_ids), dtype=torch.long, device=vllm_kv_layer.device)
        if vllm_kv_layer.ndim == 5 and vllm_kv_layer.shape[0] == 2:
            # [2, n_b, N, H, D] -> [n_b, 2, H, N, D]
            blocks = vllm_kv_layer[:, idx].permute(1, 0, 3, 2, 4).contiguous()
        elif vllm_kv_layer.ndim == 4:
            # [n_b, H, N, 2*D] -> [n_b, 2, H, N, D]
            n_b, h, n, c = vllm_kv_layer[idx].shape
            blocks = vllm_kv_layer[idx].reshape(n_b, h, n, 2, c // 2).permute(0, 3, 1, 2, 4).contiguous()
        else:
            raise ValueError(f"Unsupported vLLM paged KV shape: {tuple(vllm_kv_layer.shape)}")
        return self.append_cold_blocks(
            session_id=session_id,
            layer_id=layer_id,
            kv_blocks=blocks,
            base_token_offset=base_token_offset,
            cache_salt=cache_salt,
        )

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
        hint_blocks: Optional[Sequence[int]] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[str, Any], torch.Tensor]:
        """Prunes cold blocks via `DC-Box` (`UB U Midpoint`) and decodes only surviving blocks."""
        q_flat = query.detach().cpu().float().reshape(-1).tolist()
        bank_id = self._acquire_sync_bank()
        base = bank_id * self.max_staging_blocks
        dst_slots = [base + i for i in range(min(max_blocks, self.max_staging_blocks))]
        try:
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
                hint_blocks=hint_blocks,
            )
            n_sel = len(resp["selected_blocks"])
            if n_sel == 0:
                empty = torch.empty(
                    (0, 2, self.n_kv_heads, self.tokens_per_block, self.head_dim),
                    dtype=torch.bfloat16,
                    device=device or torch.device("cpu"),
                )
                return resp, empty

            raw_cat = b"".join(self._pool.read_slot(dst_slots[i]) for i in range(n_sel))
        finally:
            self._release_banks([bank_id])
        tensor = torch.frombuffer(bytearray(raw_cat), dtype=torch.bfloat16).reshape(
            n_sel, 2, self.n_kv_heads, self.tokens_per_block, self.head_dim
        )
        if device is not None:
            tensor = tensor.to(device)
        return resp, tensor

    def query_and_load_blocks_batch(
        self,
        batch_specs: Sequence[Dict[str, Any]],
        *,
        device: Optional[torch.device] = None,
    ) -> List[Tuple[Dict[str, Any], torch.Tensor]]:
        """Batch N concurrent requests' sparse cold queries into ONE UDS round-trip + Rayon decode.

        Each item in `batch_specs` contains: `session_id`, `layer_id`, `query`, `top_ub`,
        `top_mid`, `expand_lo`, `expand_hi`, `max_blocks`, optional `cache_salt`, `hint_blocks`.
        """
        if not batch_specs:
            return []
        # Exclusively lease Bank 0 and available prefetch banks for the duration of the batch
        # so concurrent `start_prefetch()` calls can never double-allocate the same slots.
        leased_banks = self._acquire_banks(len(batch_specs))
        results_all: List[Tuple[Dict[str, Any], torch.Tensor]] = []
        idx = 0
        total = len(batch_specs)
        try:
            while idx < total:
                sub_items: List[Dict[str, Any]] = []
                sub_slot_lists: List[List[int]] = []
                for bank_id in leased_banks:
                    if idx >= total:
                        break
                    spec = batch_specs[idx]
                    idx += 1
                    max_b = min(int(spec.get("max_blocks", 16)), self.max_staging_blocks)
                    base = bank_id * self.max_staging_blocks
                    dst_slots = [base + i for i in range(max_b)]
                    sub_slot_lists.append(dst_slots)
                    q_t = spec["query"]
                    q_flat = (
                        q_t.detach().cpu().float().reshape(-1).tolist()
                        if hasattr(q_t, "detach")
                        else [float(x) for x in q_t]
                    )
                    item: Dict[str, Any] = {
                        "session_id": str(spec["session_id"]),
                        "layer_id": int(spec["layer_id"]),
                        "query": q_flat,
                        "top_ub": int(spec.get("top_ub", 4)),
                        "top_mid": int(spec.get("top_mid", 2)),
                        "expand_lo": int(spec.get("expand_lo", -1)),
                        "expand_hi": int(spec.get("expand_hi", 4)),
                        "pool_id": self._pool_id,
                        "dst_slot_ids": dst_slots,
                        "cache_salt": list(spec.get("cache_salt", b"")),
                    }
                    hints = spec.get("hint_blocks")
                    if hints:
                        item["hint_blocks"] = [int(b) for b in hints]
                    sub_items.append(item)

                resps = self.client.sparse_query_blocks_batch(sub_items)
                for resp, dst_slots in zip(resps, sub_slot_lists):
                    n_sel = len(resp["selected_blocks"])
                    if n_sel == 0:
                        empty = torch.empty(
                            (0, 2, self.n_kv_heads, self.tokens_per_block, self.head_dim),
                            dtype=torch.bfloat16,
                            device=device or torch.device("cpu"),
                        )
                        results_all.append((resp, empty))
                    else:
                        raw_cat = b"".join(self._pool.read_slot(dst_slots[i]) for i in range(n_sel))
                        tensor = torch.frombuffer(bytearray(raw_cat), dtype=torch.bfloat16).reshape(
                            n_sel, 2, self.n_kv_heads, self.tokens_per_block, self.head_dim
                        )
                        if device is not None:
                            tensor = tensor.to(device)
                        results_all.append((resp, tensor))
        finally:
            self._release_banks(leased_banks)
        return results_all

    def query_into_vllm_scratch(
        self,
        *,
        session_id: str,
        layer_id: int,
        query: torch.Tensor,
        vllm_scratch_kv: torch.Tensor,
        dst_block_ids: Sequence[int],
        top_ub: int = 4,
        top_mid: int = 2,
        expand_lo: int = -1,
        expand_hi: int = 4,
        cache_salt: bytes = b"",
    ) -> Dict[str, Any]:
        """DC-Box prune + scatter surviving compressed blocks straight into O(1) GPU scratch slots."""
        resp, loaded = self.query_and_load_blocks(
            session_id=session_id,
            layer_id=layer_id,
            query=query,
            top_ub=top_ub,
            top_mid=top_mid,
            expand_lo=expand_lo,
            expand_hi=expand_hi,
            max_blocks=len(dst_block_ids),
            cache_salt=cache_salt,
            device=vllm_scratch_kv.device,
        )
        n_sel = int(loaded.shape[0])
        if n_sel == 0:
            return resp
        idx = torch.tensor(list(dst_block_ids[:n_sel]), dtype=torch.long, device=vllm_scratch_kv.device)
        if vllm_scratch_kv.ndim == 5 and vllm_scratch_kv.shape[0] == 2:
            # [n_sel, 2, H, N, D] -> [2, n_sel, N, H, D]
            vllm_scratch_kv[:, idx] = loaded.permute(1, 0, 3, 2, 4).contiguous()
        elif vllm_scratch_kv.ndim == 4:
            # [n_sel, 2, H, N, D] -> [n_sel, H, N, 2*D]
            n_s, _, h, n, d = loaded.shape
            vllm_scratch_kv[idx] = loaded.permute(0, 2, 3, 1, 4).reshape(n_s, h, n, 2 * d).contiguous()
        else:
            raise ValueError(f"Unsupported vLLM scratch KV shape: {tuple(vllm_scratch_kv.shape)}")
        return resp

    def has_free_prefetch_bank(self) -> bool:
        """Returns True if a dedicated async prefetch staging bank is currently available."""
        self.reap_quarantined_prefetches()
        with self._bank_lock:
            return len(self._free_prefetch_banks) > 0

    def start_prefetch(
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
        hint_blocks: Optional[Sequence[int]] = None,
    ) -> int:
        """Launches a non-blocking NVMe prefetch into a dedicated free `memfd` staging bank.

        Each in-flight prefetch exclusively owns its staging bank until `wait_prefetch_blocks`
        finishes copying the decoded tensor out, preventing cross-layer corruption when
        multiple layers stagger prefetches concurrently.
        """
        self.reap_quarantined_prefetches()
        with self._bank_lock:
            if not self._free_prefetch_banks:
                raise RuntimeError(
                    f"all {self.num_prefetch_banks} async prefetch staging banks are in use; "
                    "collect pending prefetches before launching another"
                )
            bank_id = self._free_prefetch_banks.pop()
        n_slots = min(int(max_blocks), self.max_staging_blocks)
        base = bank_id * self.max_staging_blocks
        dst_slots = [base + i for i in range(n_slots)]
        q_flat = query.detach().cpu().float().reshape(-1).tolist()
        try:
            pid = self.client.sparse_prefetch_start(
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
                hint_blocks=hint_blocks,
            )
        except Exception:
            self._release_banks([bank_id])
            raise
        with self._bank_lock:
            self._pending_prefetches[pid] = (bank_id, dst_slots)
        return pid

    def wait_prefetch_blocks(
        self,
        prefetch_id: int,
        *,
        timeout_ms: int = 30000,
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[str, Any], torch.Tensor]:
        """Collects an async prefetch, copies out its tensor, and releases its staging bank.

        If waiting times out while the daemon's background task may still be writing into the
        bank, the bank is quarantined instead of freed until a subsequent reap confirms
        daemon completion.
        """
        pid = int(prefetch_id)
        with self._bank_lock:
            bank_id, dst_slots = self._pending_prefetches.pop(pid)
        quarantine = False
        try:
            try:
                resp = self.client.sparse_prefetch_wait(pid, timeout_ms=timeout_ms)
            except Exception as exc:
                # Timeout or transport error leaves daemon-side completion unproven: quarantine!
                if "[unknown_prefetch]" not in str(exc):
                    quarantine = True
                raise
            n_sel = len(resp["selected_blocks"])
            if n_sel == 0:
                empty = torch.empty(
                    (0, 2, self.n_kv_heads, self.tokens_per_block, self.head_dim),
                    dtype=torch.bfloat16,
                    device=device or torch.device("cpu"),
                )
                return resp, empty
            raw_cat = b"".join(self._pool.read_slot(dst_slots[i]) for i in range(n_sel))
            tensor = torch.frombuffer(bytearray(raw_cat), dtype=torch.bfloat16).reshape(
                n_sel, 2, self.n_kv_heads, self.tokens_per_block, self.head_dim
            )
            if device is not None:
                tensor = tensor.to(device, non_blocking=True)
            return resp, tensor
        finally:
            if quarantine:
                with self._bank_lock:
                    self._quarantined_prefetches[pid] = bank_id
            else:
                self._release_banks([bank_id])

    def wait_prefetch_into_vllm_scratch(
        self,
        prefetch_id: int,
        *,
        vllm_scratch_kv: torch.Tensor,
        dst_block_ids: Sequence[int],
        timeout_ms: int = 30000,
    ) -> Dict[str, Any]:
        """Collects a double-buffered async prefetch and scatters it straight into GPU scratch slots."""
        resp, loaded = self.wait_prefetch_blocks(
            prefetch_id, timeout_ms=timeout_ms, device=vllm_scratch_kv.device
        )
        n_sel = int(loaded.shape[0])
        if n_sel == 0:
            return resp
        idx = torch.tensor(list(dst_block_ids[:n_sel]), dtype=torch.long, device=vllm_scratch_kv.device)
        if vllm_scratch_kv.ndim == 5 and vllm_scratch_kv.shape[0] == 2:
            vllm_scratch_kv[:, idx] = loaded.permute(1, 0, 3, 2, 4).contiguous()
        elif vllm_scratch_kv.ndim == 4:
            n_s, _, h, n, d = loaded.shape
            vllm_scratch_kv[idx] = loaded.permute(0, 2, 3, 1, 4).reshape(n_s, h, n, 2 * d).contiguous()
        else:
            raise ValueError(f"Unsupported vLLM scratch KV shape: {tuple(vllm_scratch_kv.shape)}")
        return resp

    def close(self) -> None:
        if self._pool is not None:
            self.client.unregister_pool(self._pool_id)
            self._pool.close()
            self._pool = None
        self.client.close()
