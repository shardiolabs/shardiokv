"""vLLM general plugin entry point for Shardio KV constant-VRAM sparse offload.

Discovered automatically by vLLM (`vllm.general_plugins` entry point in `pyproject.toml`)
across the CLI process, EngineCore, and GPU worker processes with zero patches to vLLM.

Registers the `SHARDIO_SPARSE` attention backend and activates `CircularBufferManager`
(`1` physical block per active request, `O(1)` GPU KV allocation regardless of context length)
only on layers whose resolved backend is `SHARDIO_SPARSE`.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_REGISTERED = False


def register() -> None:
    """Register the Shardio KV sparse attention backend on `AttentionBackendEnum.CUSTOM`."""
    global _REGISTERED
    if _REGISTERED:
        return
    # Only bind AttentionBackendEnum.CUSTOM when Shardio KV sparse offload is requested
    # (e.g. via `shardiokv run --sparse` or `SHARDIOKV_SPARSE=1`), leaving other vLLM
    # plugins untouched in standard runs.
    if os.environ.get("SHARDIOKV_SPARSE", "").strip().lower() not in ("1", "true", "yes", "on"):
        return
    try:
        from vllm.v1.attention.backends.registry import (
            AttentionBackendEnum,
            register_backend,
        )
    except Exception:
        # Running outside a vLLM V1 environment (e.g. standalone daemon/CLI tests).
        return

    backend_path = "shardiokv_vllm.sparse_backend.ShardioSparseAttentionBackend"
    register_backend(AttentionBackendEnum.CUSTOM, backend_path)

    from .sparse_backend import install_circular_buffer_hook

    install_circular_buffer_hook()
    _REGISTERED = True
    logger.debug("Registered Shardio KV vLLM sparse attention backend (CUSTOM -> SHARDIO_SPARSE)")
