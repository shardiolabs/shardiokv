"""Engine-independent prompt-cache adapter for Apple Silicon `mlx-lm` and generic KV tensors.

Routes full-attention `(K, V)` cache layers (`KVCache` / `RotatingKVCache`) through
`Channel::AttentionKv` (compressed via `TurboQuant35`, `TurboQuant25`, `Fp8E4m3`, or
`KvtcPerLayer`), while routing hybrid SSM/linear-attention layers (`ArraysCache` /
`MambaCache`) strictly through `Channel::RecurrentState` (enforced lossless).

Zero hard dependency on `mlx` or `torch` — works with `mlx.core.array`, `numpy.ndarray`,
`torch.Tensor`, or raw `bytes`/`memoryview` buffers.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shardiokv_vllm.client import MemfdPool, ShardioKvClient, derive_chunk_key


def _to_bytes(arr: Any) -> bytes:
    if isinstance(arr, (bytes, bytearray)):
        return bytes(arr)
    if isinstance(arr, memoryview):
        return arr.tobytes()
    if hasattr(arr, "tolist") and type(arr).__module__.startswith("mlx"):
        import numpy as np  # type: ignore[import-not-found]
        return np.asarray(arr).tobytes()
    if hasattr(arr, "detach"):
        import torch  # type: ignore[import-not-found]
        return arr.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    if hasattr(arr, "tobytes"):
        return arr.tobytes()
    raise TypeError(f"unsupported tensor/array type: {type(arr)!r}")


class ShardioMlxCache:
    """Stores and restores `mlx-lm` prompt caches (`make_prompt_cache`) in `shardiokv-daemon`."""

    def __init__(
        self,
        *,
        socket_path: str | Path,
        token_file: str | Path,
        model_id: str,
        codec: str = "TurboQuant35",
        dtype: str = "bf16",
        head_dim: int = 128,
        n_kv_heads: int = 8,
        timeout_s: float = 15.0,
    ) -> None:
        self.socket_path = str(socket_path)
        self.token_file = str(token_file)
        self.model_id = model_id
        self.codec = codec
        self.dtype = dtype
        self.head_dim = int(head_dim)
        self.n_kv_heads = int(n_kv_heads)
        self.timeout_s = float(timeout_s)
        self._model_digest = hashlib.sha256(model_id.encode("utf-8")).digest()
        self._layout_digest = hashlib.sha256(
            f"mlx:{dtype}:H={n_kv_heads}:D={head_dim}".encode("utf-8")
        ).digest()
        token = Path(self.token_file).read_text(encoding="utf-8").strip()
        self.client = ShardioKvClient(self.socket_path, token, timeout_s=self.timeout_s)
        ack = self.client.hello(
            engine_id=f"mlx:{model_id}",
            layout={
                "engine_kind": "mlx",
                "dtype": dtype,
                "layout_tag": "MLX_PROMPT_CACHE_V1",
                "tp_size": 1,
                "kv_rank": 0,
                "head_dim": self.head_dim,
                "n_kv_heads": self.n_kv_heads,
            },
            preferred_codec=codec,
        )
        self.active_codec = str(ack.get("active_codec", codec))

    @classmethod
    def from_env(
        cls,
        *,
        model_id: str = "mlx-model",
        codec: Optional[str] = None,
        dtype: str = "bf16",
        head_dim: int = 128,
        n_kv_heads: int = 8,
        timeout_s: float = 15.0,
    ) -> "ShardioMlxCache":
        """Connect using `SHARDIOKV_*` environment variables (exported by `shardiokv run`)."""
        sock = os.environ.get("SHARDIOKV_SOCKET")
        tok = os.environ.get("SHARDIOKV_TOKEN_FILE")
        if not sock or not tok:
            raise ValueError(
                "SHARDIOKV_SOCKET and SHARDIOKV_TOKEN_FILE must be set (or run under `shardiokv run -- ...`)"
            )
        resolved_codec = codec or os.environ.get("SHARDIOKV_WIRE_CODEC", "TurboQuant35")
        return cls(
            socket_path=sock,
            token_file=tok,
            model_id=model_id,
            codec=resolved_codec,
            dtype=dtype,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            timeout_s=timeout_s,
        )

    def _layer_key(
        self, token_ids: Sequence[int], layer_idx: int, channel: str, cache_salt: bytes
    ) -> List[int]:
        return derive_chunk_key(
            model_digest=self._model_digest,
            layout_digest=self._layout_digest,
            channel_kind=channel,
            codec_id="Passthrough" if channel == "RecurrentState" else self.active_codec,
            layer_group_id=layer_idx,
            token_ids=token_ids,
            cache_salt=cache_salt,
        )

    def save_layers(
        self,
        *,
        token_ids: Sequence[int],
        layers: Sequence[Tuple[int, str, Any]],
        cache_salt: bytes = b"",
    ) -> Tuple[int, int]:
        """Saves per-layer `(layer_idx, channel, payload)` buffers into `shardiokv-daemon`.

        `channel` must be `"AttentionKv"` (compressed) or `"RecurrentState"` (lossless).
        """
        raw_total = 0
        comp_total = 0
        for layer_idx, channel, payload in layers:
            buf = _to_bytes(payload)
            if not buf:
                continue
            pool = MemfdPool(1, len(buf), name="shardiokv_mlx_save")
            try:
                self.client.register_memfd_pool(1, pool)
                pool.write_slot(0, buf)
                key = self._layer_key(token_ids, layer_idx, channel, cache_salt)
                op = self.client.start_save(
                    [
                        {
                            "key": key,
                            "channel": channel,
                            "pool_id": 1,
                            "slot_ids": [0],
                            "layer_group_id": int(layer_idx),
                            "rope_offset": 0,
                            "cache_salt": list(cache_salt),
                            "model_digest": list(self._model_digest),
                        }
                    ]
                )
                r, c = self.client.wait_save(op, timeout_ms=int(self.timeout_s * 1000))
                raw_total += r
                comp_total += c
                self.client.unregister_pool(1)
            finally:
                pool.close()
        return raw_total, comp_total

    def load_layers(
        self,
        *,
        token_ids: Sequence[int],
        layer_specs: Sequence[Tuple[int, str, int]],
        cache_salt: bytes = b"",
    ) -> Optional[Dict[int, bytes]]:
        """Loads per-layer `(layer_idx, channel, expected_bytes)` buffers; returns `None` if any misses."""
        keys = [
            self._layer_key(token_ids, lid, ch, cache_salt) for lid, ch, _ in layer_specs
        ]
        if not all(self.client.batch_exists(keys)):
            return None

        out: Dict[int, bytes] = {}
        for (layer_idx, channel, nbytes), key in zip(layer_specs, keys):
            pool = MemfdPool(1, nbytes, name="shardiokv_mlx_load")
            try:
                self.client.register_memfd_pool(1, pool)
                op = self.client.start_load(
                    f"mlx:{layer_idx}",
                    [
                        {
                            "key": key,
                            "channel": channel,
                            "pool_id": 1,
                            "slot_ids": [0],
                            "layer_group_id": int(layer_idx),
                            "rope_offset": 0,
                            "cache_salt": list(cache_salt),
                            "model_digest": list(self._model_digest),
                        }
                    ],
                )
                self.client.wait_layer(op, int(layer_idx), timeout_ms=int(self.timeout_s * 1000))
                out[layer_idx] = pool.read_slot(0)
                self.client.unregister_pool(1)
            finally:
                pool.close()
        return out

    def purge_salt(self, cache_salt: bytes) -> Tuple[int, int]:
        return self.client.purge_salt(cache_salt)

    def close(self) -> None:
        self.client.close()
