"""vLLM general plugin entry point for Shardio KV custom attention backends.

Discovered automatically by vLLM (`vllm.general_plugins` entry point in `pyproject.toml`)
across the CLI process, EngineCore, and GPU worker processes with zero patches to vLLM.

Supports two mutually exclusive modes on `AttentionBackendEnum.CUSTOM`:
1. `SHARDIOKV_SPARSE=1` (`shardiokv run --sparse`): constant-VRAM (`O(1)`) sparse offload
   paired with `CircularBufferManager` (`1` physical block per active request).
2. `SHARDIOKV_INLINE_KV=turboquant35|turboquant25` (`shardiokv run --inline-kv ...`):
   inline in-HBM TurboQuant (`4.27x`–`5.82x` smaller active GPU KV cache) via vLLM V1's
   native `AttentionBackend.customize_spec` (`state_content_bytes`) + fused Triton decode.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_REGISTERED = False


def register() -> None:
    """Register the selected Shardio KV attention backend on `AttentionBackendEnum.CUSTOM`."""
    global _REGISTERED
    if _REGISTERED:
        return

    use_sparse = os.environ.get("SHARDIOKV_SPARSE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    inline_kv = os.environ.get("SHARDIOKV_INLINE_KV", "").strip().lower()
    if use_sparse and inline_kv:
        raise ValueError(
            "SHARDIOKV_SPARSE and SHARDIOKV_INLINE_KV are mutually exclusive; pick one."
        )
    if not use_sparse and not inline_kv:
        return

    try:
        from vllm.v1.attention.backends.registry import (
            AttentionBackendEnum,
            register_backend,
        )
    except Exception:
        # Running outside a vLLM V1 environment (e.g. standalone daemon/CLI tests).
        return

    if inline_kv:
        from .turboquant_kernels import normalize_tq_mode

        mode = normalize_tq_mode(inline_kv)
        backend_path = "shardiokv_vllm.turboquant_backend.ShardioTurboQuantAttentionBackend"
        register_backend(AttentionBackendEnum.CUSTOM, backend_path)
        _REGISTERED = True
        logger.debug(
            "Registered Shardio KV inline TurboQuant attention backend (CUSTOM -> %s)", mode
        )
        return

    backend_path = "shardiokv_vllm.sparse_backend.ShardioSparseAttentionBackend"
    register_backend(AttentionBackendEnum.CUSTOM, backend_path)

    from .sparse_backend import install_circular_buffer_hook

    install_circular_buffer_hook()
    _REGISTERED = True
    logger.debug("Registered Shardio KV vLLM sparse attention backend (CUSTOM -> SHARDIO_SPARSE)")
