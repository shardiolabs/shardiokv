"""NVIDIA TensorRT-LLM (PyTorch executor) KV-cache connector for `shardiokv-daemon`.

Implements TensorRT-LLM 1.2+ `KvCacheConnectorScheduler` and `KvCacheConnectorWorker`
(`tensorrt_llm._torch.pyexecutor.kv_cache_connector`) with zero compiled ABI dependency.
Supports both `memfd` shared-memory pools and v0.2 zero-copy `CUDA IPC` pools, plus
`TurboQuant35`, `TurboQuant25`, `Fp8E4m3`, `KvtcPerLayer`, and `Passthrough` codecs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shardiokv_vllm.client import MemfdPool, ShardioKvClient, derive_chunk_key

logger = logging.getLogger(__name__)

try:
    from tensorrt_llm._torch.pyexecutor.kv_cache_connector import (  # type: ignore[import-not-found]
        KvCacheConnectorScheduler as _BaseScheduler,
        KvCacheConnectorWorker as _BaseWorker,
    )
except Exception:  # pragma: no cover - optional runtime dependency
    class _BaseScheduler:  # type: ignore[no-redef]
        def __init__(self, llm_args: Any = None) -> None:
            self.llm_args = llm_args

    class _BaseWorker:  # type: ignore[no-redef]
        def __init__(self, llm_args: Any = None) -> None:
            self.llm_args = llm_args


def _read_token_file(token_file: str) -> str:
    return Path(token_file).read_text(encoding="utf-8").strip()


@dataclass
class ShardioTrtLlmConfig:
    """Configuration for `ShardioTrtLlmScheduler` and `ShardioTrtLlmWorker`."""

    socket_path: str
    token_file: str
    model_id: str = "trtllm-model"
    codec: str = "TurboQuant35"
    block_size: int = 32
    head_dim: int = 128
    n_kv_heads: int = 8
    dtype: str = "bf16"
    tp_size: int = 1
    kv_rank: int = 0
    pool_slots: int = 64
    use_cuda_ipc: bool = False
    calib_digest_hex: str = ""
    timeout_s: float = 10.0

    @classmethod
    def from_env(cls, **overrides: Any) -> "ShardioTrtLlmConfig":
        """Build a config from `SHARDIOKV_*` environment variables (exported by `shardiokv run`)."""
        socket_path = overrides.pop("socket_path", None) or os.environ.get("SHARDIOKV_SOCKET")
        token_file = overrides.pop("token_file", None) or os.environ.get("SHARDIOKV_TOKEN_FILE")
        if not socket_path or not token_file:
            raise ValueError(
                "SHARDIOKV_SOCKET and SHARDIOKV_TOKEN_FILE must be set (or run under `shardiokv run -- ...`)"
            )
        codec = overrides.pop("codec", None) or os.environ.get("SHARDIOKV_WIRE_CODEC", "TurboQuant35")
        return cls(
            socket_path=str(socket_path),
            token_file=str(token_file),
            codec=str(codec),
            **overrides,
        )

    @classmethod
    def from_llm_args(cls, llm_args: Any) -> "ShardioTrtLlmConfig":
        extra: Dict[str, Any] = {}
        kv_cfg = getattr(llm_args, "kv_connector_config", None)
        if kv_cfg is not None:
            raw = getattr(kv_cfg, "extra_config", None) or getattr(kv_cfg, "connector_extra_config", None)
            if isinstance(raw, str):
                extra = json.loads(raw)
            elif isinstance(raw, dict):
                extra = dict(raw)
        elif isinstance(llm_args, dict):
            extra = dict(llm_args)
        return cls(
            socket_path=str(extra["socket_path"]),
            token_file=str(extra["token_file"]),
            model_id=str(extra.get("model_id", "trtllm-model")),
            codec=str(extra.get("codec", "TurboQuant35")),
            block_size=int(extra.get("block_size", 32)),
            head_dim=int(extra.get("head_dim", 128)),
            n_kv_heads=int(extra.get("n_kv_heads", 8)),
            dtype=str(extra.get("dtype", "bf16")),
            tp_size=int(extra.get("tp_size", 1)),
            kv_rank=int(extra.get("kv_rank", 0)),
            pool_slots=int(extra.get("pool_slots", 64)),
            use_cuda_ipc=bool(extra.get("use_cuda_ipc", False)),
            calib_digest_hex=str(extra.get("calib_digest_hex", "")),
            timeout_s=float(extra.get("timeout_s", 10.0)),
        )


@dataclass
class _BlockTransferPlan:
    request_id: str
    layer_idx: int
    block_id: int
    token_offset: int
    chunk_key: List[int]
    cache_salt: bytes


@dataclass
class ShardioTrtLlmMeta:
    """Picklable per-step metadata returned by `build_connector_meta`."""

    loads: List[_BlockTransferPlan] = field(default_factory=list)
    saves: List[_BlockTransferPlan] = field(default_factory=list)


def _digests_for_config(cfg: ShardioTrtLlmConfig) -> Tuple[bytes, bytes, bytes]:
    model_digest = hashlib.sha256(cfg.model_id.encode("utf-8")).digest()
    layout_str = f"trtllm:{cfg.dtype}:B={cfg.block_size}:H={cfg.n_kv_heads}:D={cfg.head_dim}:TP={cfg.tp_size}:R={cfg.kv_rank}"
    layout_digest = hashlib.sha256(layout_str.encode("utf-8")).digest()
    calib_digest = bytes.fromhex(cfg.calib_digest_hex) if cfg.calib_digest_hex else (b"\x00" * 32)
    return model_digest, layout_digest, calib_digest


def _extract_request_salt(request: Any) -> bytes:
    for attr in ("cache_salt", "kv_cache_salt"):
        val = getattr(request, attr, None)
        if isinstance(val, bytes):
            return val
        if isinstance(val, str) and val:
            return val.encode("utf-8")
    return b""


class ShardioTrtLlmScheduler(_BaseScheduler):
    """Scheduler-side TensorRT-LLM KV connector querying `shardiokv-daemon`."""

    def __init__(self, llm_args: Any = None, config: Optional[ShardioTrtLlmConfig] = None) -> None:
        super().__init__(llm_args)
        self.cfg = config or ShardioTrtLlmConfig.from_llm_args(llm_args)
        self._model_digest, self._layout_digest, self._calib_digest = _digests_for_config(self.cfg)
        self._client: Optional[ShardioKvClient] = None
        self._active_codec: str = self.cfg.codec
        self._pending_loads: Dict[str, List[_BlockTransferPlan]] = {}
        self._pending_saves: Dict[str, List[_BlockTransferPlan]] = {}
        self._connect()

    def _connect(self) -> None:
        try:
            token = _read_token_file(self.cfg.token_file)
            client = ShardioKvClient(self.cfg.socket_path, token, timeout_s=self.cfg.timeout_s)
            ack = client.hello(
                engine_id=f"trtllm-sched:{self.cfg.model_id}",
                layout={
                    "engine_kind": "trtllm",
                    "dtype": self.cfg.dtype,
                    "layout_tag": f"TRTLLM_B{self.cfg.block_size}",
                    "tp_size": self.cfg.tp_size,
                    "kv_rank": self.cfg.kv_rank,
                    "head_dim": self.cfg.head_dim,
                    "n_kv_heads": self.cfg.n_kv_heads,
                },
                preferred_codec=self.cfg.codec,
                calib_digest=list(self._calib_digest),
            )
            self._active_codec = str(ack.get("active_codec", self.cfg.codec))
            if isinstance(ack.get("calib_digest"), list) and len(ack["calib_digest"]) == 32:
                self._calib_digest = bytes(ack["calib_digest"])
            self._client = client
        except Exception as exc:
            logger.warning("ShardioTrtLlmScheduler fail-open: cannot connect to daemon: %s", exc)
            self._client = None

    def _block_key(self, token_prefix: Sequence[int], layer_idx: int, token_offset: int, salt: bytes) -> List[int]:
        return derive_chunk_key(
            model_digest=self._model_digest,
            layout_digest=self._layout_digest,
            channel_kind="AttentionKv",
            codec_id=self._active_codec,
            layer_group_id=layer_idx,
            token_ids=token_prefix,
            cache_salt=salt,
            calib_digest=self._calib_digest,
            chunk_token_offset=token_offset,
        )

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> Tuple[int, bool]:
        """Queries `shardiokv-daemon` for longest contiguous prefix beyond `num_computed_tokens`."""
        if self._client is None:
            return 0, False
        token_ids: Sequence[int] = getattr(request, "prompt_token_ids", None) or getattr(
            request, "input_token_ids", ()
        )
        bs = self.cfg.block_size
        start_blk = num_computed_tokens // bs
        total_full_blks = len(token_ids) // bs
        if total_full_blks <= start_blk:
            return 0, False

        salt = _extract_request_salt(request)
        keys: List[List[int]] = []
        offsets: List[int] = []
        for b in range(start_blk, total_full_blks):
            end_tok = (b + 1) * bs
            keys.append(self._block_key(token_ids[:end_tok], 0, b * bs, salt))
            offsets.append(b * bs)

        try:
            present = self._client.batch_exists(keys)
        except Exception as exc:
            logger.warning("ShardioTrtLlmScheduler batch_exists fail-open: %s", exc)
            return 0, False

        matched_blks = 0
        for ok in present:
            if not ok:
                break
            matched_blks += 1
        return matched_blks * bs, False

    def register_request_blocks(
        self,
        *,
        request_id: str,
        token_ids: Sequence[int],
        block_ids: Sequence[int],
        num_layers: int,
        load_block_count: int = 0,
        save_from_block: int = 0,
        cache_salt: bytes = b"",
    ) -> None:
        """Queues layer-block load and save descriptors for the next `build_connector_meta` call."""
        bs = self.cfg.block_size
        loads: List[_BlockTransferPlan] = []
        for b_idx in range(min(load_block_count, len(block_ids))):
            end_tok = (b_idx + 1) * bs
            if end_tok > len(token_ids):
                break
            for layer_idx in range(num_layers):
                loads.append(
                    _BlockTransferPlan(
                        request_id=request_id,
                        layer_idx=layer_idx,
                        block_id=int(block_ids[b_idx]),
                        token_offset=b_idx * bs,
                        chunk_key=self._block_key(token_ids[:end_tok], layer_idx, b_idx * bs, cache_salt),
                        cache_salt=cache_salt,
                    )
                )
        if loads:
            self._pending_loads[request_id] = loads

        saves: List[_BlockTransferPlan] = []
        for b_idx in range(save_from_block, len(block_ids)):
            end_tok = (b_idx + 1) * bs
            if end_tok > len(token_ids):
                break
            for layer_idx in range(num_layers):
                saves.append(
                    _BlockTransferPlan(
                        request_id=request_id,
                        layer_idx=layer_idx,
                        block_id=int(block_ids[b_idx]),
                        token_offset=b_idx * bs,
                        chunk_key=self._block_key(token_ids[:end_tok], layer_idx, b_idx * bs, cache_salt),
                        cache_salt=cache_salt,
                    )
                )
        if saves:
            self._pending_saves[request_id] = saves

    def build_connector_meta(self, scheduler_output: Any = None) -> ShardioTrtLlmMeta:
        loads: List[_BlockTransferPlan] = []
        saves: List[_BlockTransferPlan] = []
        for items in self._pending_loads.values():
            loads.extend(items)
        for items in self._pending_saves.values():
            saves.extend(items)
        self._pending_loads.clear()
        self._pending_saves.clear()
        return ShardioTrtLlmMeta(loads=loads, saves=saves)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


class ShardioTrtLlmWorker(_BaseWorker):
    """Worker-side TensorRT-LLM KV connector transferring blocks to/from `shardiokv-daemon`."""

    def __init__(self, llm_args: Any = None, config: Optional[ShardioTrtLlmConfig] = None) -> None:
        super().__init__(llm_args)
        self.cfg = config or ShardioTrtLlmConfig.from_llm_args(llm_args)
        self._model_digest, self._layout_digest, self._calib_digest = _digests_for_config(self.cfg)
        self._client: Optional[ShardioKvClient] = None
        self._active_codec: str = self.cfg.codec
        self._kv_cache_tensor: Any = None
        self._slot_bytes: int = 0
        self._pool: Optional[MemfdPool] = None
        self._pool_id: int = 1
        self._using_cuda_ipc: bool = False
        self._current_meta: Optional[ShardioTrtLlmMeta] = None
        self._inflight_saves: List[int] = []
        self._connect()

    def _connect(self) -> None:
        try:
            token = _read_token_file(self.cfg.token_file)
            client = ShardioKvClient(self.cfg.socket_path, token, timeout_s=self.cfg.timeout_s)
            ack = client.hello(
                engine_id=f"trtllm-worker:{self.cfg.model_id}:r{self.cfg.kv_rank}",
                layout={
                    "engine_kind": "trtllm",
                    "dtype": self.cfg.dtype,
                    "layout_tag": f"TRTLLM_B{self.cfg.block_size}",
                    "tp_size": self.cfg.tp_size,
                    "kv_rank": self.cfg.kv_rank,
                    "head_dim": self.cfg.head_dim,
                    "n_kv_heads": self.cfg.n_kv_heads,
                },
                preferred_codec=self.cfg.codec,
                calib_digest=list(self._calib_digest),
            )
            self._active_codec = str(ack.get("active_codec", self.cfg.codec))
            self._client = client
        except Exception as exc:
            logger.warning("ShardioTrtLlmWorker fail-open: cannot connect to daemon: %s", exc)
            self._client = None

    def register_kv_caches(self, kv_cache_tensor: Any) -> None:
        """Registers TensorRT-LLM's KV cache tensor `[num_blocks, num_layers, 2, block_size, ...]`."""
        self._kv_cache_tensor = kv_cache_tensor
        if self._client is None:
            return
        # Compute per-(block, layer) slice byte size
        if hasattr(kv_cache_tensor, "ndim") and kv_cache_tensor.ndim >= 3:
            sample = kv_cache_tensor[0, 0]
            self._slot_bytes = int(sample.numel() * sample.element_size()) if hasattr(sample, "numel") else int(sample.nbytes)
        else:
            self._slot_bytes = int(getattr(kv_cache_tensor, "nbytes", 0))
        if self._slot_bytes <= 0:
            return

        if self.cfg.use_cuda_ipc and getattr(kv_cache_tensor, "is_cuda", False) and kv_cache_tensor.is_contiguous():
            try:
                self._client.register_cuda_ipc_pool(
                    self._pool_id, kv_cache_tensor, slot_bytes=self._slot_bytes
                )
                self._using_cuda_ipc = True
                return
            except Exception as exc:
                logger.warning("ShardioTrtLlmWorker CUDA IPC registration fell back to memfd: %s", exc)

        self._pool = MemfdPool(self.cfg.pool_slots, self._slot_bytes, name="shardiokv_trtllm")
        self._client.register_memfd_pool(self._pool_id, self._pool)
        self._using_cuda_ipc = False

    def bind_connector_metadata(self, meta: ShardioTrtLlmMeta) -> None:
        self._current_meta = meta

    def _flat_slot(self, block_id: int, layer_idx: int) -> int:
        num_layers = int(self._kv_cache_tensor.shape[1])
        return block_id * num_layers + layer_idx

    def _slice_to_bytes(self, block_id: int, layer_idx: int) -> bytes:
        sl = self._kv_cache_tensor[block_id, layer_idx]
        if hasattr(sl, "detach"):
            import torch  # type: ignore[import-not-found]
            return sl.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        return memoryview(sl).tobytes()

    def _bytes_into_slice(self, block_id: int, layer_idx: int, raw: bytes) -> None:
        sl = self._kv_cache_tensor[block_id, layer_idx]
        if hasattr(sl, "detach"):
            import numpy as np  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]
            arr = np.frombuffer(raw, dtype=np.uint8).copy()
            t = torch.from_numpy(arr).view(sl.dtype).view(sl.shape)
            sl.copy_(t, non_blocking=False)
        else:
            sl[:] = raw

    def start_load_kv(self, stream: Any = None) -> int:
        """Loads all scheduled blocks into GPU KV cache tensors. Returns blocks loaded."""
        if self._client is None or self._kv_cache_tensor is None or self._current_meta is None:
            return 0
        loads = self._current_meta.loads
        if not loads:
            return 0
        loaded = 0
        if self._using_cuda_ipc:
            transfers = [
                {
                    "key": item.chunk_key,
                    "channel": "AttentionKv",
                    "pool_id": self._pool_id,
                    "slot_ids": [self._flat_slot(item.block_id, item.layer_idx)],
                    "layer_group_id": item.layer_idx,
                    "rope_offset": item.token_offset,
                    "cache_salt": list(item.cache_salt),
                    "model_digest": list(self._model_digest),
                }
                for item in loads
            ]
            op_id = self._client.start_load(loads[0].request_id, transfers)
            for lid in sorted({item.layer_idx for item in loads}):
                self._client.wait_layer(op_id, lid)
            loaded = len(loads)
        else:
            assert self._pool is not None
            cap = self._pool.num_slots
            for off in range(0, len(loads), cap):
                batch = loads[off : off + cap]
                transfers = [
                    {
                        "key": item.chunk_key,
                        "channel": "AttentionKv",
                        "pool_id": self._pool_id,
                        "slot_ids": [idx],
                        "layer_group_id": item.layer_idx,
                        "rope_offset": item.token_offset,
                        "cache_salt": list(item.cache_salt),
                        "model_digest": list(self._model_digest),
                    }
                    for idx, item in enumerate(batch)
                ]
                op_id = self._client.start_load(batch[0].request_id, transfers)
                for lid in sorted({item.layer_idx for item in batch}):
                    self._client.wait_layer(op_id, lid)
                for idx, item in enumerate(batch):
                    self._bytes_into_slice(item.block_id, item.layer_idx, self._pool.read_slot(idx))
                    loaded += 1
        return loaded

    def save_kv_layer(self, layer_idx: int, stream: Any = None) -> int:
        """Saves scheduled blocks for `layer_idx` into `shardiokv-daemon`. Returns blocks saved."""
        if self._client is None or self._kv_cache_tensor is None or self._current_meta is None:
            return 0
        layer_saves = [s for s in self._current_meta.saves if s.layer_idx == layer_idx]
        if not layer_saves:
            return 0
        if stream is not None and hasattr(stream, "synchronize"):
            stream.synchronize()
        if self._using_cuda_ipc:
            transfers = [
                {
                    "key": item.chunk_key,
                    "channel": "AttentionKv",
                    "pool_id": self._pool_id,
                    "slot_ids": [self._flat_slot(item.block_id, item.layer_idx)],
                    "layer_group_id": layer_idx,
                    "rope_offset": item.token_offset,
                    "cache_salt": list(item.cache_salt),
                    "model_digest": list(self._model_digest),
                }
                for item in layer_saves
            ]
            op_id = self._client.start_save(transfers)
            self._inflight_saves.append(op_id)
            return len(layer_saves)

        assert self._pool is not None
        cap = self._pool.num_slots
        saved = 0
        for off in range(0, len(layer_saves), cap):
            batch = layer_saves[off : off + cap]
            transfers = []
            for idx, item in enumerate(batch):
                self._pool.write_slot(idx, self._slice_to_bytes(item.block_id, layer_idx))
                transfers.append(
                    {
                        "key": item.chunk_key,
                        "channel": "AttentionKv",
                        "pool_id": self._pool_id,
                        "slot_ids": [idx],
                        "layer_group_id": layer_idx,
                        "rope_offset": item.token_offset,
                        "cache_salt": list(item.cache_salt),
                        "model_digest": list(self._model_digest),
                    }
                )
            op_id = self._client.start_save(transfers)
            self._client.wait_save(op_id)
            saved += len(batch)
        return saved

    def wait_for_save(self) -> Tuple[int, int]:
        """Waits for any in-flight async CUDA IPC saves."""
        raw_total = 0
        comp_total = 0
        if self._client is not None:
            for op_id in self._inflight_saves:
                raw, comp = self._client.wait_save(op_id)
                raw_total += raw
                comp_total += comp
        self._inflight_saves.clear()
        return raw_total, comp_total

    def purge_salt(self, cache_salt: bytes) -> Tuple[int, int]:
        if self._client is None:
            return 0, 0
        return self._client.purge_salt(cache_salt)

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.unregister_pool(self._pool_id)
            except Exception:
                pass
            self._client.close()
            self._client = None
        if self._pool is not None:
            self._pool.close()
            self._pool = None
