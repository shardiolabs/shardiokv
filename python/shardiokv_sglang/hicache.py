"""SGLang 1.0.1 `HiCacheStorage` L3 backend talking to `shardiokv-daemon` over UDS + memfd.

Eliminates SGLang's PyTorch/LMCache wheel ABI coupling: pure Python stdlib + zero-copy `memfd`
(`SCM_RIGHTS`) slab speaking to the exact same compiled Rust `shardiokv-daemon` binary used by vLLM.
"""

from __future__ import annotations

import hashlib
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
    ):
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
        self.default_salt = bytes(extra.get("cache_salt", cache_salt))

        self.layout = {
            "engine_kind": "sglang",
            "dtype": "bf16",
            "layout_tag": "HICACHE_PAGE",
            "tp_size": int(getattr(storage_config, "tp_size", 1)) if storage_config else 1,
            "kv_rank": int(getattr(storage_config, "tp_rank", 0)) if storage_config else 0,
            "head_dim": self.head_dim,
            "n_kv_heads": self.n_kv_heads,
        }
        self.layout_digest = hashlib.sha256(
            repr(sorted(self.layout.items())).encode("utf-8")
        ).digest()

        self.client = ShardioKvClient(sock, tok)
        self.hello_ack = self.client.hello(
            engine_id=f"sglang:{model}",
            layout=self.layout,
            preferred_codec=self.preferred_codec,
        )
        self._pool_id = 101
        self._pool = MemfdPool(self.pool_slots, self.slot_bytes, name="shardiokv_sglang_slab")
        self.client.register_memfd_pool(self._pool_id, self._pool)

    def _key_bytes(self, key: str, salt: Optional[bytes] = None) -> List[int]:
        eff_salt = self.default_salt if salt is None else salt
        h = hashlib.sha256()
        h.update(b"shardiokv:sglang:v1")
        h.update(self.model_digest)
        h.update(self.layout_digest)
        h.update(self.preferred_codec.encode("utf-8"))
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        h.update(eff_salt)
        return list(h.digest())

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

    # -- SGLang HiCacheStorage abstract API ----------------------------------
    def exists(self, key: str, salt: Optional[bytes] = None) -> bool:
        return self.client.batch_exists([self._key_bytes(key, salt=salt)])[0]

    def batch_exists(self, keys: Sequence[str], extra_info: Optional[Any] = None) -> int:
        if not keys:
            return 0
        present = self.client.batch_exists([self._key_bytes(k) for k in keys])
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
        channel: str = "AttentionKv",
        salt: Optional[bytes] = None,
    ) -> bool:
        _ = (target_location, target_sizes)
        if value is None:
            return False
        raw = self._tensor_to_bytes(value)
        n_slots = len(raw) // self.slot_bytes
        if n_slots == 0 or len(raw) != n_slots * self.slot_bytes:
            raise ValueError(f"SGLang page len {len(raw)} not a multiple of slot_bytes {self.slot_bytes}")
        slot_ids = list(range(n_slots))
        for s in slot_ids:
            self._pool.write_slot(s, raw[s * self.slot_bytes : (s + 1) * self.slot_bytes])
        eff_salt = self.default_salt if salt is None else salt
        op_id = self.client.start_save(
            [
                {
                    "key": self._key_bytes(key, salt=eff_salt),
                    "channel": channel,
                    "pool_id": self._pool_id,
                    "slot_ids": slot_ids,
                    "layer_group_id": layer_group_id,
                    "rope_offset": 0,
                    "cache_salt": list(eff_salt),
                    "model_digest": list(self.model_digest),
                }
            ]
        )
        self.client.wait_save(op_id)
        return True

    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
        *,
        n_slots: int = 1,
        layer_group_id: int = 0,
        channel: str = "AttentionKv",
        salt: Optional[bytes] = None,
    ) -> Any:
        _ = target_sizes
        if not self.exists(key, salt=salt):
            return None
        if target_location is not None and torch is not None and isinstance(target_location, torch.Tensor):
            n_slots = (target_location.numel() * target_location.element_size()) // self.slot_bytes
        slot_ids = list(range(max(1, n_slots)))
        eff_salt = self.default_salt if salt is None else salt
        op_id = self.client.start_load(
            request_id=f"sglang:{key[:16]}",
            transfers=[
                {
                    "key": self._key_bytes(key, salt=eff_salt),
                    "channel": channel,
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

    def close(self) -> None:
        if self._pool is not None:
            self.client.unregister_pool(self._pool_id)
            self._pool.close()
            self._pool = None
        self.client.close()
