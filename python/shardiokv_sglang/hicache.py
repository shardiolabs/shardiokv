"""SGLang 1.0.1 `HiCacheStorage` L3 backend talking to `shardiokv-daemon` over UDS + memfd.

Eliminates SGLang's PyTorch/LMCache wheel ABI coupling: pure Python stdlib + zero-copy `memfd`
(`SCM_RIGHTS`) slab speaking to the exact same compiled Rust `shardiokv-daemon` binary used by vLLM.

Usage with SGLang 1.0.1 (`--enable-hierarchical-cache`):
    --hicache-storage-backend dynamic
    --hicache-storage-backend-extra-config '{
        "backend_name": "shardiokv",
        "module_path": "shardiokv_sglang.hicache",
        "class_name": "ShardioHiCacheStorage",
        "socket_path": "/run/shardiokv/shardiokv.sock",
        "token_file": "/run/shardiokv/launch.token",
        "codec": "TurboQuant35"
    }'
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any, List, Optional, Sequence

from shardiokv_vllm.client import MemfdPool, ShardioKvClient

try:
    import torch
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorage, HiCacheStorageConfig

    _HAS_SGLANG = True
except Exception:
    _HAS_SGLANG = False
    torch = None  # type: ignore[assignment]

    class HiCacheStorageConfig:  # type: ignore[no-redef]
        pass

    class HiCacheStorage:  # type: ignore[no-redef]
        pass


class ShardioHiCacheStorage(HiCacheStorage):
    """Engine-independent SGLang L3 HiCacheStorage backed by `shardiokv-daemon`."""

    def __init__(
        self,
        storage_config: Optional[Any] = None,
        dynamic_kwargs: Optional[Any] = None,
        *,
        socket_path: Optional[str | Path] = None,
        token_file: Optional[str | Path] = None,
        launch_token_hex: Optional[str] = None,
        model_name: Optional[str] = None,
        slot_bytes: int = 65536,
        pool_slots: int = 64,
        head_dim: int = 128,
        n_kv_heads: int = 8,
        preferred_codec: str = "TurboQuant35",
        cache_salt: bytes = b"",
        tp_size: Optional[int] = None,
        tp_rank: Optional[int] = None,
        pp_size: Optional[int] = None,
        pp_rank: Optional[int] = None,
    ):
        _ = dynamic_kwargs
        extra = (getattr(storage_config, "extra_config", None) or {}) if storage_config else {}
        sock = socket_path or extra.get("socket_path")
        tfile = token_file or extra.get("token_file")
        tok = launch_token_hex or (Path(tfile).read_text(encoding="utf-8").strip() if tfile else None)
        if not sock or not tok:
            raise ValueError("ShardioHiCacheStorage requires socket_path and token_file/launch_token_hex")

        model = model_name or (getattr(storage_config, "model_name", None) if storage_config else None) or "unknown"
        self.model_digest = hashlib.sha256(str(model).encode("utf-8")).digest()
        self.slot_bytes = int(extra.get("slot_bytes", slot_bytes))
        self.pool_slots = int(extra.get("pool_slots", pool_slots))
        self.head_dim = int(extra.get("head_dim", head_dim))
        self.n_kv_heads = int(extra.get("n_kv_heads", n_kv_heads))
        self.preferred_codec = str(extra.get("codec", preferred_codec))
        raw_salt = extra.get("cache_salt", cache_salt)
        self.default_salt = raw_salt.encode("utf-8") if isinstance(raw_salt, str) else bytes(raw_salt)
        self.mem_pool_host: Optional[Any] = None

        resolved_tp_size = int(
            tp_size
            if tp_size is not None
            else extra.get(
                "tp_size",
                getattr(storage_config, "tp_size", 1) if storage_config else 1,
            )
        )
        raw_tp_rank = (
            tp_rank
            if tp_rank is not None
            else extra.get(
                "tp_rank",
                getattr(storage_config, "tp_rank", None) if storage_config else None,
            )
        )
        if raw_tp_rank is None:
            if resolved_tp_size > 1:
                raise ValueError(
                    f"ShardioHiCacheStorage requires explicit tp_rank when tp_size={resolved_tp_size}; "
                    "refusing to alias rank 0"
                )
            resolved_tp_rank = 0
        else:
            resolved_tp_rank = int(raw_tp_rank)
        resolved_pp_size = int(
            pp_size
            if pp_size is not None
            else extra.get(
                "pp_size",
                getattr(storage_config, "pp_size", 1) if storage_config else 1,
            )
        )
        raw_pp_rank = (
            pp_rank
            if pp_rank is not None
            else extra.get(
                "pp_rank",
                getattr(storage_config, "pp_rank", None) if storage_config else None,
            )
        )
        if raw_pp_rank is None:
            if resolved_pp_size > 1:
                raise ValueError(
                    f"ShardioHiCacheStorage requires explicit pp_rank when pp_size={resolved_pp_size}; "
                    "refusing to alias stage 0"
                )
            resolved_pp_rank = 0
        else:
            resolved_pp_rank = int(raw_pp_rank)
        if resolved_tp_size < 1 or not (0 <= resolved_tp_rank < resolved_tp_size):
            raise ValueError(
                f"invalid SGLang TP rank {resolved_tp_rank} for tp_size={resolved_tp_size}"
            )
        if resolved_pp_size < 1 or not (0 <= resolved_pp_rank < resolved_pp_size):
            raise ValueError(
                f"invalid SGLang PP rank {resolved_pp_rank} for pp_size={resolved_pp_size}"
            )
        self.tp_size = resolved_tp_size
        self.kv_rank = resolved_tp_rank
        self.pp_size = resolved_pp_size
        self.pp_rank = resolved_pp_rank
        self.dtype = str(extra.get("dtype", "bf16"))

        self.layout = self._build_layout(self.kv_rank, self.pp_rank)
        self.layout_digest = self._layout_digest_for_rank(self.kv_rank, self.pp_rank)

        engine_tag = f"sglang:{model}:tp{self.kv_rank}of{self.tp_size}"
        if self.pp_size > 1:
            engine_tag = f"{engine_tag}:pp{self.pp_rank}of{self.pp_size}"

        self._lock = threading.Lock()
        self._fail_open_warnings = 0
        self.client = ShardioKvClient(sock, tok, timeout_s=60.0)
        self.hello_ack = self.client.hello(
            engine_id=engine_tag,
            layout=self.layout,
            preferred_codec=self.preferred_codec,
        )
        self._pool_id = 101
        self._pool: Optional[MemfdPool] = MemfdPool(
            self.pool_slots,
            self.slot_bytes,
            name=f"shardiokv_sglang_tp{self.kv_rank}_slab",
        )
        self.client.register_memfd_pool(self._pool_id, self._pool)

    def _build_layout(self, kv_rank: int, pp_rank: int = 0) -> dict:
        layout_tag = (
            "HICACHE_PAGE"
            if self.pp_size <= 1
            else f"HICACHE_PAGE:pp{int(pp_rank)}of{self.pp_size}"
        )
        return {
            "engine_kind": "sglang",
            "dtype": self.dtype,
            "layout_tag": layout_tag,
            "tp_size": self.tp_size,
            "kv_rank": int(kv_rank),
            "head_dim": self.head_dim,
            "n_kv_heads": self.n_kv_heads,
        }

    def _layout_digest_for_rank(self, kv_rank: int, pp_rank: int = 0) -> bytes:
        layout = self._build_layout(kv_rank, pp_rank)
        return hashlib.sha256(repr(sorted(layout.items())).encode("utf-8")).digest()

    def _ensure_pool_for_page_bytes(self, page_bytes: int) -> int:
        """Resize/re-register the memfd pool cleanly if SGLang's page size differs from default slot_bytes."""
        if page_bytes <= 0:
            raise ValueError(f"Invalid SGLang page_bytes={page_bytes}")
        if (
            self._pool is not None
            and page_bytes % self.slot_bytes == 0
            and (page_bytes // self.slot_bytes) <= self._pool.num_slots
        ):
            return page_bytes // self.slot_bytes
        # Re-register pool with exact page_bytes per slot (up to 32 pages per batch).
        if self._pool is not None:
            self.client.unregister_pool(self._pool_id)
            self._pool.close()
            self._pool_id += 1
        self.slot_bytes = page_bytes
        slots = max(4, min(32, (64 * 1024 * 1024) // max(page_bytes, 1)))
        self.pool_slots = slots
        self._pool = MemfdPool(
            self.pool_slots,
            self.slot_bytes,
            name=f"shardiokv_sglang_tp{self.kv_rank}_slab",
        )
        self.client.register_memfd_pool(self._pool_id, self._pool)
        return 1

    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        self.mem_pool_host = mem_pool_host
        try:
            dummy = mem_pool_host.get_dummy_flat_data_page()
            if dummy is not None and hasattr(dummy, "nbytes") and dummy.nbytes > 0:
                with self._lock:
                    self._ensure_pool_for_page_bytes(int(dummy.nbytes))
        except Exception:
            pass

    def _resolve_channel(self, tensor_or_bytes: Any, channel: Optional[str]) -> str:
        if channel is not None:
            return channel
        # Keep non-BF16 (e.g. FP8) pages lossless verbatim; BF16 pages matching codec alignment use AttentionKv.
        if torch is not None and isinstance(tensor_or_bytes, torch.Tensor):
            if tensor_or_bytes.dtype != torch.bfloat16:
                return "SinkTailVerbatim"
            # TurboQuant35 expects exact multiple of 2 * head_dim * 2 bytes (K+V pairs of head_dim bf16).
            if tensor_or_bytes.nbytes % (4 * self.head_dim) != 0:
                return "SinkTailVerbatim"
        return "AttentionKv"

    def _key_bytes(
        self,
        key: str,
        salt: Optional[bytes] = None,
        layout_digest: Optional[bytes] = None,
    ) -> List[int]:
        eff_salt = self.default_salt if salt is None else salt
        eff_layout = self.layout_digest if layout_digest is None else layout_digest
        h = hashlib.sha256()
        h.update(b"shardiokv:sglang:v1")
        h.update(self.model_digest)
        h.update(eff_layout)
        h.update(self.preferred_codec.encode("utf-8"))
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        h.update(eff_salt)
        return list(h.digest())

    def batch_exists_all_ranks(
        self,
        keys: Sequence[str],
        *,
        salt: Optional[bytes] = None,
    ) -> int:
        """Return longest contiguous prefix present across ALL TP/PP ranks."""
        if not keys:
            return 0
        digests = [
            self._layout_digest_for_rank(r, p)
            for p in range(self.pp_size)
            for r in range(self.tp_size)
        ]
        n_keys = len(keys)
        flat = [self._key_bytes(k, salt=salt, layout_digest=ld) for ld in digests for k in keys]
        try:
            with self._lock:
                present = self.client.batch_exists(flat)
        except Exception as exc:
            self._warn_fail_open("batch_exists_all_ranks", exc)
            return 0
        n_ranks = len(digests)
        hits = 0
        for idx in range(n_keys):
            if all(present[r * n_keys + idx] for r in range(n_ranks)):
                hits += 1
            else:
                break
        return hits

    def locate(self, keys: Sequence[str], *, salt: Optional[bytes] = None) -> List[dict]:
        """Query per-node prefix locality across local and configured peer daemons."""
        if not keys:
            return []
        try:
            with self._lock:
                return self.client.locate([self._key_bytes(k, salt=salt) for k in keys])
        except Exception as exc:
            self._warn_fail_open("locate", exc)
            return []

    def _tensor_to_bytes(self, value: Any) -> bytes:
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value)
        return value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()

    def _bytes_to_tensor(self, raw: bytes, target: Optional[Any] = None) -> Any:
        if target is not None and torch is not None and isinstance(target, torch.Tensor):
            t = torch.frombuffer(bytearray(raw), dtype=target.dtype).reshape(target.shape)
            target.copy_(t)
            return target
        if torch is not None:
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
        return raw

    def _warn_fail_open(self, op: str, exc: Exception) -> None:
        self._fail_open_warnings += 1
        if self._fail_open_warnings <= 8 or (self._fail_open_warnings % 64) == 0:
            import sys

            print(
                f"[shardiokv-sglang] fail-open on {op} (#{self._fail_open_warnings}): {exc}",
                file=sys.stderr,
                flush=True,
            )

    # -- SGLang HiCacheStorage abstract API ----------------------------------
    def exists(self, key: str, salt: Optional[bytes] = None) -> bool:
        try:
            with self._lock:
                return self.client.batch_exists([self._key_bytes(key, salt=salt)])[0]
        except Exception as exc:
            self._warn_fail_open("exists", exc)
            return False

    def batch_exists(self, keys: Sequence[str], extra_info: Optional[Any] = None) -> int:
        """Rank-local contiguous prefix check matching SGLang's per-rank HiCacheStorage API.

        For explicit multi-rank intersection across all (tp_rank, pp_rank) shards, call
        `batch_exists_all_ranks()`.
        """
        _ = extra_info
        if not keys:
            return 0
        try:
            with self._lock:
                present = self.client.batch_exists([self._key_bytes(k) for k in keys])
        except Exception as exc:
            self._warn_fail_open("batch_exists", exc)
            return 0
        hits = 0
        for ok in present:
            if ok:
                hits += 1
            else:
                break
        return hits

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
        *,
        layer_group_id: int = 0,
        channel: Optional[str] = None,
        salt: Optional[bytes] = None,
    ) -> bool:
        _ = (target_location, target_sizes)
        if value is None:
            return False
        raw = self._tensor_to_bytes(value)
        ch = self._resolve_channel(value, channel)
        eff_salt = self.default_salt if salt is None else salt
        try:
            with self._lock:
                n_slots = self._ensure_pool_for_page_bytes(len(raw))
                assert self._pool is not None
                slot_ids = list(range(n_slots))
                for s in slot_ids:
                    self._pool.write_slot(s, raw[s * self.slot_bytes : (s + 1) * self.slot_bytes])
                op_id = self.client.start_save(
                    [
                        {
                            "key": self._key_bytes(key, salt=eff_salt),
                            "channel": ch,
                            "pool_id": self._pool_id,
                            "slot_ids": slot_ids,
                            "layer_group_id": layer_group_id,
                            "rope_offset": 0,
                            "cache_salt": list(eff_salt),
                            "model_digest": list(self.model_digest),
                        }
                    ]
                )
                self.client.wait_save(op_id, timeout_ms=0)
            return True
        except Exception as exc:
            self._warn_fail_open("set", exc)
            return False

    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
        *,
        n_slots: int = 1,
        layer_group_id: int = 0,
        channel: Optional[str] = None,
        salt: Optional[bytes] = None,
    ) -> Any:
        _ = target_sizes
        eff_salt = self.default_salt if salt is None else salt
        ch = self._resolve_channel(target_location, channel)
        try:
            with self._lock:
                if not self.client.batch_exists([self._key_bytes(key, salt=eff_salt)])[0]:
                    return None
                if target_location is not None and torch is not None and isinstance(target_location, torch.Tensor):
                    n_slots = self._ensure_pool_for_page_bytes(int(target_location.nbytes))
                assert self._pool is not None
                slot_ids = list(range(max(1, n_slots)))
                op_id = self.client.start_load(
                    request_id=f"sglang:{key[:16]}",
                    transfers=[
                        {
                            "key": self._key_bytes(key, salt=eff_salt),
                            "channel": ch,
                            "pool_id": self._pool_id,
                            "slot_ids": slot_ids,
                            "layer_group_id": layer_group_id,
                            "rope_offset": 0,
                            "cache_salt": list(eff_salt),
                            "model_digest": list(self.model_digest),
                        }
                    ],
                )
                self.client.wait_layer(op_id, layer_group_id)
                raw = b"".join(self._pool.read_slot(s) for s in slot_ids)
            return self._bytes_to_tensor(raw, target=target_location)
        except Exception as exc:
            self._warn_fail_open("get", exc)
            return None

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        _ = (target_locations, target_sizes)
        if values is None:
            return False
        for k, v in zip(keys, values):
            if not self.set(k, v):
                return False
        return True

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[Any]:
        _ = target_sizes
        out = []
        for i, k in enumerate(keys):
            tgt = target_locations[i] if target_locations is not None else None
            out.append(self.get(k, target_location=tgt))
        return out

    def clear(self, *, propagate: bool = False) -> None:
        with self._lock:
            self.client.purge_salt(self.default_salt, propagate=propagate)

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                self.client.unregister_pool(self._pool_id)
                self._pool.close()
                self._pool = None
            self.client.close()
