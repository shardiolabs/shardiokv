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
- Multi-group heterogeneous attention (`SupportsHMA`):
  - Full-attention BF16 groups: compressed `AttentionKv` (`TurboQuant35` / `KvtcPerLayer`),
    with chunk 0 verbatim (`SinkTailVerbatim`) to protect attention sinks.
  - Sliding-window attention (SWA) & mixed `head_dim` groups (e.g., Gemma 4 26B/31B,
    Muse-Glimmer-1.5, GPT-OSS, MiMo): per-group `memfd` pools, trailing-window null-block
    skipping, and boundary-window verification on prefix probe.
  - Quantized KV dtypes (`fp8` / `fp8_e4m3` / `nvfp4_swa_fp8`) and 3D MLA latent caches
    (DeepSeek-V4.1, GLM-5.3): bit-exact lossless storage (`SinkTailVerbatim`) with zero
    re-quantization loss.
  - Hybrid recurrent groups (Mamba / GDN / PLE short-conv, e.g. Qwen3.8, Qwen4, Nemotron):
    100% lossless O(1) boundary checkpoints with disjoint `layer_group_id` namespaces.
  - Multi-GPU tensor parallelism (`TP > 1`): per-rank `tp_size` / `kv_rank` layout keying.
  - Speculative drafter layers (`mtp` / `dflash` / `dspark` / `eagle`): isolated namespace.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import threading
from collections.abc import Sequence as AbcSequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .client import (
    CudaIpcPool,
    MemfdPool,
    ShardioKvClient,
    compute_prefix_token_digests,
    derive_chunk_key,
    derive_chunk_key_from_prefix_digest,
    derive_chunk_key_hex_from_prefix_digest,
    derive_chunk_keys_hex_batch,
)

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
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            KVConnectorTransferResults,
        )
    except ImportError:
        @dataclass
        class KVConnectorTransferResults:  # type: ignore[no-redef]
            finished_sending: set[str] = field(default_factory=set)
            finished_recving: set[str] = field(default_factory=set)
            failed_recving: set[str] = field(default_factory=set)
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

    @dataclass
    class KVConnectorTransferResults:  # type: ignore[no-redef]
        finished_sending: set[str] = field(default_factory=set)
        finished_recving: set[str] = field(default_factory=set)
        failed_recving: set[str] = field(default_factory=set)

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


class _DmaFenceUnrecoverable(RuntimeError):
    """Raised when both CUDA event fence recording and fallback stream sync fail."""


class _PoisonedDmaFence:
    """Fail-closed sentinel stored in place of a CUDA Event when DMA completion cannot be proved."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def synchronize(self) -> None:
        raise _DmaFenceUnrecoverable(
            f"cannot safely reuse pool after unrecoverable DMA fence failure: {self.exc}"
        ) from self.exc


@dataclass
class AttnGroupSpec:
    """Per-KV-cache-group descriptor supporting heterogeneous attention, SWA, FP8/NVFP4, and MLA."""

    group_id: int
    block_size: int
    layer_names: List[str]
    sliding_window: Optional[int] = None
    sink_len: int = 0
    is_mla: bool = False
    is_draft: bool = False
    kv_dtype: str = "bf16"
    packed_format: Optional[str] = None
    n_kv_heads: int = 0
    head_dim: int = 0
    slot_bytes: int = 0
    kernel_block_size: int = 0
    kernel_blocks_per_block: int = 1
    tokens_per_state: int = 1
    is_hnd: Optional[bool] = None
    pool_id: int = 1
    pool: Optional[Any] = None
    chunk_blocks: int = 1
    use_compressed: bool = True
    use_canonical_ktv: bool = True
    num_banks: int = 1
    bank_chunks: int = 1
    bank_slot_stride: int = 0
    bank_futures: List[Optional[Future]] = field(default_factory=list)
    bank_load_events: List[Optional[Any]] = field(default_factory=list)
    bank_cursor: int = 0
    io_registered: bool = False


def _pool_write_prefix(pool: Any, data: bytes) -> None:
    if isinstance(pool, CudaIpcPool):
        pool.write_bytes(data)
    else:
        pool.mm[: len(data)] = data


def _pool_read_prefix(pool: Any, n: int) -> bytes:
    if isinstance(pool, CudaIpcPool):
        return pool.read_bytes(n)
    return bytes(pool.mm[:n])


@dataclass
class VllmReqTransfer:
    """Per-request chunk load/save metadata passed from Scheduler to Worker.

    Supports multi-turn growing-prefix agentic trajectories: a single turn can
    restore `0..load_chunks` from `shardiokv-daemon` before forward AND asynchronously
    persist newly computed delta chunks `store_start_chunk..total_chunks` after forward.
    """

    req_id: str
    token_ids: List[int]
    group_block_ids: List[List[int]]
    cache_salt: bytes
    load_chunks: int
    store_start_chunk: int
    total_chunks: int
    load_start_chunk: int = 0
    is_async_load: bool = False
    mamba_checkpoint_saves: List[Tuple[int, int, int]] = field(default_factory=list)
    _prefix_digests: Optional[List[bytes]] = field(default=None, repr=False, compare=False)
    _save_plans: Dict[int, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass
class _InflightPrefillReq:
    """Scheduler-side tracking for multi-step chunked prefill and PP>=2 microbatches."""

    req_id: str
    token_ids: List[int]
    group_block_ids: List[List[int]]
    cache_salt: bytes
    saved_end_chunk: int
    total_prompt_chunks: int


@dataclass
class ShardioKVConnectorMetadata(KVConnectorMetadata):
    requests: List[VllmReqTransfer] = field(default_factory=list)


def _normalize_dtype_tag(raw_dtype: Any, fallback: str = "bf16") -> str:
    if raw_dtype is None:
        return fallback
    s = str(raw_dtype).lower()
    if "turboquant" in s or "ultraquant" in s or "octave" in s:
        return "packed_u8"
    if "nvfp4" in s or "fp4" in s:
        return "nvfp4"
    if "fp8" in s or "float8" in s or "e4m3" in s or "e5m2" in s:
        return "fp8"
    if "uint8" in s:
        # vLLM stores FP8/NVFP4 packed caches in uint8 when native float8 dtype isn't used.
        return "fp8"
    if "bfloat16" in s or "bf16" in s:
        return "bf16"
    if "float16" in s or "fp16" in s or "half" in s:
        return "fp16"
    if "float32" in s or "fp32" in s:
        return "fp32"
    return fallback


def _extract_group_spec(grp: Any, layer_names: Sequence[str] = ()) -> Any:
    """Resolve the representative `KVCacheSpec` from either vLLM 0.35 (`kv_cache_spec`) or
    vLLM 0.36+ (`kv_cache_specs: dict[str, KVCacheSpec]`)."""
    spec = getattr(grp, "kv_cache_spec", None)
    if spec is not None:
        return spec
    specs_map = getattr(grp, "kv_cache_specs", None)
    if isinstance(specs_map, dict) and specs_map:
        for ln in layer_names:
            if ln in specs_map and specs_map[ln] is not None:
                return specs_map[ln]
        return next(iter(specs_map.values()))
    return None


def _extract_group_layer_names(grp: Any) -> List[str]:
    names = list(getattr(grp, "layer_names", None) or ())
    if names:
        return names
    specs_map = getattr(grp, "kv_cache_specs", None)
    if isinstance(specs_map, dict):
        return list(specs_map.keys())
    return []


def _resolve_packed_format_tag(
    spec: Any,
    cache_kv_dtype_cfg: str,
    state_cb: Optional[int],
    head_dim: int,
    block_size: int = 16,
) -> Optional[str]:
    """Build an unambiguous packed-KV format identity for scheduler/worker layout fingerprints.

    Includes the block size and head-major flag because raw packed serialization is block-major,
    so two configurations with the same `chunk_tokens` but different `(block_size, chunk_blocks)`
    have incompatible byte orderings and must never share chunk keys.
    """
    if state_cb is None:
        return None
    bs = int(block_size)
    hm = 1 if bool(getattr(spec, "kv_head_major_slots", False)) else 0
    explicit = getattr(spec, "packed_format", None)
    if explicit:
        return f"{explicit}:sb{state_cb}:bs{bs}:hm{hm}"
    inline_env = os.environ.get("SHARDIOKV_INLINE_KV", "").strip()
    if inline_env:
        try:
            from .turboquant_kernels import normalize_tq_mode, tq_slot_bytes

            tq_mode = normalize_tq_mode(inline_env)
            if tq_slot_bytes(head_dim, tq_mode) == state_cb:
                return f"inline_tq:{tq_mode}:v2:sb{state_cb}:bs{bs}:hm{hm}:center=none"
        except Exception:
            pass
    spec_cls = type(spec).__name__ if spec is not None else "unknown"
    quant_mode = getattr(spec, "kv_quant_mode", None) or cache_kv_dtype_cfg or "auto"
    return f"packed_u8:{str(quant_mode).lower()}:{spec_cls}:sb{state_cb}:bs{bs}:hm{hm}"


def _is_draft_layer_name(layer_name: str) -> bool:
    low = layer_name.lower()
    return any(tok in low for tok in (".mtp.", "mtp_layers", "draft_model", "dflash", "dspark", "eagle"))


def _parse_bool_flag(val: Any) -> bool:
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def _safe_hf_attr(obj: Any, attr: str, default: Any = None) -> Any:
    """Read a HuggingFace config attribute safely, tolerating heterogeneous-config RuntimeErrors.

    Transformers 5.27+ raises `AmbiguousGlobalPerLayerAttributeError(RuntimeError)` from
    `__getattribute__` on models with per-layer heterogeneous dimensions (e.g. Gemma 4
    mixed SWA/global `head_dim` and `num_key_value_heads`). Because that exception subclasses
    `RuntimeError` rather than `AttributeError`, `getattr(obj, attr, default)` does not catch it.
    """
    if obj is None:
        return default
    try:
        val = getattr(obj, attr)
    except (AttributeError, RuntimeError):
        return default
    return default if val is None else val


def _safe_hf_positive_int(obj: Any, attr: str) -> Optional[int]:
    val = _safe_hf_attr(obj, attr, None)
    if val is None or isinstance(val, bool):
        return None
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


def _hf_per_layer_config(hf: Any) -> Optional[AbcSequence[Any]]:
    per_layer = _safe_hf_attr(hf, "per_layer_config", None)
    if (
        isinstance(per_layer, AbcSequence)
        and not isinstance(per_layer, (str, bytes, bytearray))
        and len(per_layer) > 0
    ):
        return per_layer
    return None


def _resolve_layer_hf_dims(
    per_layer: Optional[AbcSequence[Any]],
    layer_name: str,
    fallback_kvh: int,
    fallback_hd: int,
) -> Tuple[int, int]:
    """Resolve per-layer `(num_kv_heads, head_dim)` from `hf.per_layer_config[layer_idx]` when available."""
    if per_layer is None:
        return fallback_kvh, fallback_hd
    layer_idx: Optional[int] = None
    for part in layer_name.split("."):
        if part.isdigit():
            layer_idx = int(part)
            break
    if layer_idx is None or not (0 <= layer_idx < len(per_layer)):
        return fallback_kvh, fallback_hd
    lc = per_layer[layer_idx]
    kvh = (
        _safe_hf_positive_int(lc, "num_key_value_heads")
        or _safe_hf_positive_int(lc, "num_attention_heads")
        or fallback_kvh
    )
    hd = _safe_hf_positive_int(lc, "head_dim")
    if hd is None:
        hs = _safe_hf_positive_int(lc, "hidden_size")
        ah = _safe_hf_positive_int(lc, "num_attention_heads")
        if hs is not None and ah is not None and (hs // ah) > 0:
            hd = hs // ah
    return kvh, (hd if hd is not None else fallback_hd)


def _resolve_hf_dims(
    mc: Any, hf: Any, parallel_config: Any = None
) -> Tuple[int, int, int]:
    """Resolve fallback `(n_layers, n_kv_heads, head_dim)` without crashing on heterogeneous configs."""
    per_layer = _hf_per_layer_config(hf)
    first_layer = per_layer[0] if per_layer is not None else None

    n_layers = _safe_hf_positive_int(hf, "num_hidden_layers")
    if n_layers is None and per_layer is not None:
        n_layers = len(per_layer)
    if n_layers is None and hasattr(mc, "get_total_num_hidden_layers"):
        try:
            v = int(mc.get_total_num_hidden_layers())
            if v > 0:
                n_layers = v
        except Exception:
            pass
    if n_layers is None:
        n_layers = _safe_hf_positive_int(mc, "num_hidden_layers")
    if n_layers is None and hasattr(mc, "get_num_layers"):
        try:
            v = int(mc.get_num_layers(parallel_config))
            if v > 0:
                n_layers = v
        except Exception:
            pass
    if n_layers is None:
        n_layers = 1

    n_attn_heads = (
        _safe_hf_positive_int(hf, "num_attention_heads")
        or _safe_hf_positive_int(first_layer, "num_attention_heads")
    )
    hf_n_kv_heads = (
        _safe_hf_positive_int(hf, "num_key_value_heads")
        or _safe_hf_positive_int(first_layer, "num_key_value_heads")
    )
    if hf_n_kv_heads is None and hasattr(mc, "get_total_num_kv_heads"):
        try:
            v = int(mc.get_total_num_kv_heads())
            if v > 0:
                hf_n_kv_heads = v
        except Exception:
            pass
    if hf_n_kv_heads is None:
        hf_n_kv_heads = n_attn_heads
    if hf_n_kv_heads is None:
        hf_n_kv_heads = 1

    hf_head_dim = (
        _safe_hf_positive_int(hf, "head_dim")
        or _safe_hf_positive_int(first_layer, "head_dim")
    )
    if hf_head_dim is None and hasattr(mc, "get_head_size"):
        try:
            v = int(mc.get_head_size())
            if v > 0:
                hf_head_dim = v
        except Exception:
            pass
    if hf_head_dim is None:
        hf_head_dim = _safe_hf_positive_int(hf, "global_head_dim")
    if hf_head_dim is None:
        hidden_size = (
            _safe_hf_positive_int(hf, "hidden_size")
            or _safe_hf_positive_int(first_layer, "hidden_size")
        )
        if hidden_size is not None and n_attn_heads is not None:
            q = hidden_size // n_attn_heads
            if q > 0:
                hf_head_dim = q
    if hf_head_dim is None:
        hf_head_dim = 128

    return n_layers, hf_n_kv_heads, hf_head_dim


class ShardioKVConnector(KVConnectorBase_V1, SupportsHMA):
    """Production vLLM V1 KVConnectorBase_V1 (+ HMA hybrid/SWA/FP8/MLA/TP) talking to `shardiokv-daemon`."""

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
        tp_size: Optional[int] = None,
        kv_rank: Optional[int] = None,
        pp_size: Optional[int] = None,
        pp_rank: Optional[int] = None,
        probe_all_ranks: Optional[bool] = None,
        pp_stage_probe_layers: Optional[Sequence[int]] = None,
    ):
        self._standalone = vllm_config is None
        self._attn_groups: List[AttnGroupSpec] = []
        self._layer_to_group: Dict[str, AttnGroupSpec] = {}
        self._primary_attn_group: Optional[AttnGroupSpec] = None
        self._attn_group_id: int = 0
        self._attn_block_size: int = 16
        self._attn_layer_names: List[str] = []
        self._mamba_groups: List[Tuple[int, int, List[str]]] = []
        self._indexer_group_id: int = 0
        self._indexer_layer_names: List[str] = []
        self._probe_layer_id: int = 0
        self._probe_group: Optional[AttnGroupSpec] = None
        self._registered_kv_caches: Dict[str, Any] = {}
        self._mamba_pool_id: int = 1000
        self._mamba_pool: Optional[MemfdPool] = None
        self._mamba_slot_bytes: int = 0
        self._mamba_pool_slots: int = 16
        self._mamba_load_event: Optional[Any] = None
        self._aux_pool_id: int = 2000
        self._aux_pool: Optional[MemfdPool] = None
        self._aux_slot_bytes: int = 0
        self._aux_pool_slots: int = 64
        self._aux_load_event: Optional[Any] = None
        self._next_attn_pool_id: int = 1
        self._is_multi_group: bool = False
        self._extra_pool_slots_override: Optional[int] = None
        self._use_cuda_ipc: bool = os.environ.get("SHARDIOKV_USE_CUDA_IPC", "").lower() in (
            "1",
            "true",
            "yes",
        )
        self._use_gpu_fp8_dequant: bool = os.environ.get("SHARDIOKV_GPU_FP8_DEQUANT", "1").lower() not in (
            "0",
            "false",
            "no",
        )
        self._layer_overlap_enabled: bool = self._resolve_layer_overlap(None)
        self._layer_name_to_id: Dict[str, int] = {}

        resolved_tp_size = int(tp_size or 1)
        resolved_kv_rank = int(kv_rank or 0)
        resolved_pp_size = int(pp_size or 1)
        resolved_pp_rank = int(pp_rank or 0)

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
            if "pool_slots" in extra:
                self._extra_pool_slots_override = int(extra["pool_slots"])
            if "use_cuda_ipc" in extra:
                self._use_cuda_ipc = bool(extra["use_cuda_ipc"])
            if "gpu_fp8_dequant" in extra:
                self._use_gpu_fp8_dequant = bool(extra["gpu_fp8_dequant"])
            self._layer_overlap_enabled = self._resolve_layer_overlap(extra)

            # Resolve real multi-GPU tensor & pipeline parallel world size and rank.
            pc = getattr(vllm_config, "parallel_config", None)
            cfg_tp_size = int(getattr(pc, "tensor_parallel_size", 1)) if pc is not None else 1
            cfg_pp_size = int(getattr(pc, "pipeline_parallel_size", 1)) if pc is not None else 1
            try:
                from vllm.distributed import (
                    get_tensor_model_parallel_rank,
                    get_tensor_model_parallel_world_size,
                )

                resolved_tp_size = int(get_tensor_model_parallel_world_size())
                resolved_kv_rank = int(get_tensor_model_parallel_rank())
            except Exception as exc:
                if role == KVConnectorRole.SCHEDULER or (cfg_tp_size <= 1 and cfg_pp_size <= 1):
                    resolved_tp_size = cfg_tp_size
                    resolved_kv_rank = 0
                else:
                    raise RuntimeError(
                        f"ShardioKVConnector worker failed to resolve TP rank under tp_size={cfg_tp_size}; "
                        "refusing to alias rank 0"
                    ) from exc
            try:
                from vllm.distributed import get_pp_group

                pp_grp = get_pp_group()
                ws = getattr(pp_grp, "world_size", None)
                rk = getattr(pp_grp, "rank_in_group", None)
                if ws is None or rk is None:
                    raise RuntimeError("pp_group missing world_size or rank_in_group")
                resolved_pp_size = int(ws)
                resolved_pp_rank = int(rk)
            except Exception as exc:
                if role == KVConnectorRole.SCHEDULER or cfg_pp_size <= 1:
                    resolved_pp_size = cfg_pp_size
                    resolved_pp_rank = 0
                else:
                    raise RuntimeError(
                        f"ShardioKVConnector worker failed to resolve PP rank under pp_size={cfg_pp_size}; "
                        "refusing to alias stage 0"
                    ) from exc
            if pp_stage_probe_layers is None and "pp_stage_probe_layers" in extra:
                pp_stage_probe_layers = [int(x) for x in extra["pp_stage_probe_layers"]]

            self._block_size = int(vllm_config.cache_config.block_size)
            self._attn_block_size = self._block_size
            self._chunk_blocks = max(1, int(extra.get("chunk_blocks", 4)))

            mc = vllm_config.model_config
            model_id = str(mc.model)
            hf = _safe_hf_attr(mc, "hf_text_config", None) or _safe_hf_attr(mc, "hf_config", None)
            hf_per_layer = _hf_per_layer_config(hf)
            n_layers, hf_n_kv_heads, hf_head_dim = _resolve_hf_dims(mc, hf, parallel_config=pc)
            cache_kv_dtype_cfg = str(getattr(vllm_config.cache_config, "cache_dtype", "auto"))
            model_dtype_tag = _normalize_dtype_tag(getattr(mc, "dtype", None), "bf16")
            default_kv_dtype = (
                model_dtype_tag if cache_kv_dtype_cfg == "auto" else _normalize_dtype_tag(cache_kv_dtype_cfg, model_dtype_tag)
            )

            # Inspect ALL KV cache groups: pure attention, SWA + global heterogeneous head_dim,
            # FP8/NVFP4, 3D MLA, hybrid GDN/Mamba/PLE, QSA indexer, and speculative draft groups.
            groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
            self._is_multi_group = len(groups) > 1
            if os.environ.get("SHARDIOKV_DEBUG"):
                g_summary = []
                for gid, g in enumerate(groups):
                    glns = _extract_group_layer_names(g)
                    gspec = _extract_group_spec(g, glns)
                    gmgr = getattr(getattr(g, "manager_config", None), "params", None)
                    g_summary.append(
                        (
                            gid,
                            type(gspec).__name__,
                            getattr(g, "block_size", getattr(gspec, "block_size", None)),
                            getattr(gspec, "sliding_window", None)
                            or getattr(gmgr, "sliding_window", None),
                            getattr(gspec, "head_size", None),
                            getattr(gspec, "dtype", None),
                            getattr(gspec, "state_content_bytes", None),
                            glns[:2],
                        )
                    )
                print(
                    f"[SHARDIOKV_DBG groups] tp={resolved_kv_rank}/{resolved_tp_size} "
                    f"prefix_cacheable={getattr(kv_cache_config, 'prefix_cacheable_group_ids', None)} "
                    f"groups={g_summary}",
                    flush=True,
                )

            prefix_cacheable = getattr(kv_cache_config, "prefix_cacheable_group_ids", None)
            for gid, grp in enumerate(groups):
                if getattr(grp, "enable_kv_transfer", True) is False:
                    continue
                if getattr(grp, "prefix_cacheable", True) is False:
                    continue
                layer_names = _extract_group_layer_names(grp)
                attn_only = [ln for ln in layer_names if "indexer" not in ln and "compressed_key" not in ln]
                idx_only = [ln for ln in layer_names if "indexer" in ln or "compressed_key" in ln]
                spec = _extract_group_spec(grp, attn_only or layer_names)
                spec_name = type(spec).__name__.lower() if spec is not None else ""
                bs = int(
                    getattr(grp, "block_size", None)
                    or getattr(spec, "block_size", None)
                    or self._block_size
                )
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
                    continue
                if is_transient_small:
                    continue
                if prefix_cacheable is not None and gid not in prefix_cacheable:
                    # Skip non-prefix-cacheable transient groups (e.g., QSA raw_key_cache).
                    continue

                if idx_only:
                    self._indexer_group_id = gid
                    self._indexer_layer_names.extend(idx_only)
                if not attn_only:
                    continue

                mgr_cfg = getattr(grp, "manager_config", None)
                mgr_params = getattr(mgr_cfg, "params", None)
                sw_raw = (
                    getattr(spec, "sliding_window", None)
                    or getattr(mgr_params, "sliding_window", None)
                    or getattr(grp, "sliding_window", None)
                )
                sliding_window = int(sw_raw) if (sw_raw is not None and int(sw_raw) > 0) else None
                sink_raw = (
                    getattr(spec, "sink_len", None)
                    or getattr(mgr_params, "sink_len", None)
                    or getattr(grp, "sink_len", None)
                )
                sink_len = int(sink_raw) if (sink_raw is not None and int(sink_raw) > 0) else 0
                # Partition layers within this block-table group by their actual per-layer
                # `KVCacheSpec` representation (dtype, packed_format, head shape, MLA, draft,
                # slot_bytes) so heterogeneous groups (e.g., BF16 boundary layers sharing a
                # block table with TurboQuant packed interior layers in vLLM 0.36+) each get
                # their own accurate layout fingerprint and staging pool while referencing the
                # same `group_id` block table.
                specs_map = getattr(grp, "kv_cache_specs", None)
                has_per_layer_specs = isinstance(specs_map, dict) and bool(specs_map)
                part_order: List[Tuple[Any, ...]] = []
                part_layers: Dict[Tuple[Any, ...], List[str]] = {}
                part_meta: Dict[Tuple[Any, ...], Tuple[bool, bool, str, Optional[str], int, int, int]] = {}
                for ln in attn_only:
                    l_spec = specs_map.get(ln, spec) if has_per_layer_specs else spec
                    l_spec_name = type(l_spec).__name__.lower() if l_spec is not None else spec_name
                    l_is_mla = ("mla" in l_spec_name) or bool(getattr(l_spec, "use_mla", False))
                    l_is_draft = _is_draft_layer_name(ln)
                    l_fallback_kvh, l_fallback_hd = (
                        (hf_n_kv_heads, hf_head_dim)
                        if l_is_draft
                        else _resolve_layer_hf_dims(hf_per_layer, ln, hf_n_kv_heads, hf_head_dim)
                    )
                    l_kvh = int(getattr(l_spec, "num_kv_heads", None) or l_fallback_kvh)
                    l_hd = int(getattr(l_spec, "head_size", None) or l_fallback_hd)
                    raw_tps = getattr(l_spec, "tokens_per_state", 1)
                    l_tps = (
                        int(raw_tps)
                        if (isinstance(raw_tps, int) and not isinstance(raw_tps, bool) and raw_tps > 1)
                        else 1
                    )
                    l_is_hnd = True if bool(getattr(l_spec, "kv_head_major_slots", False)) else None
                    l_scb_raw = getattr(l_spec, "state_content_bytes", None)
                    l_scb = int(l_scb_raw) if (l_scb_raw is not None and int(l_scb_raw) > 0) else None
                    l_dtype = _normalize_dtype_tag(getattr(l_spec, "dtype", None), default_kv_dtype)
                    if "nvfp4" in cache_kv_dtype_cfg.lower() and sliding_window is None:
                        l_dtype = "nvfp4"
                    if l_scb is not None and (
                        l_dtype == "packed_u8"
                        or "uint8" in str(getattr(l_spec, "dtype", "")).lower()
                        or "turboquant" in cache_kv_dtype_cfg.lower()
                        or "ultraquant" in cache_kv_dtype_cfg.lower()
                    ):
                        l_dtype = "packed_u8"
                        l_packed_fmt = _resolve_packed_format_tag(
                            l_spec, cache_kv_dtype_cfg, l_scb, l_hd, block_size=bs
                        )
                        l_slot_bytes = bs * max(1, l_kvh) * l_scb
                    else:
                        l_packed_fmt = None
                        elem_b = 1 if l_dtype in ("fp8", "nvfp4") else (4 if l_dtype == "fp32" else 2)
                        l_slot_bytes = (
                            bs * l_hd * elem_b
                            if l_is_mla
                            else 2 * bs * max(1, l_kvh) * l_hd * elem_b
                        )
                    pkey = (l_is_mla, l_is_draft, l_dtype, l_packed_fmt, l_kvh, l_hd, l_slot_bytes, l_tps, l_is_hnd)
                    if pkey not in part_layers:
                        part_order.append(pkey)
                        part_layers[pkey] = []
                        part_meta[pkey] = pkey
                    part_layers[pkey].append(ln)

                for pkey in part_order:
                    l_is_mla, l_is_draft, l_dtype, l_packed_fmt, l_kvh, l_hd, l_slot_bytes, l_tps, l_is_hnd = part_meta[pkey]
                    p_lns = part_layers[pkey]
                    ag = AttnGroupSpec(
                        group_id=gid,
                        block_size=bs,
                        layer_names=p_lns,
                        sliding_window=sliding_window,
                        sink_len=sink_len,
                        is_mla=l_is_mla,
                        is_draft=l_is_draft,
                        kv_dtype=l_dtype,
                        packed_format=l_packed_fmt,
                        n_kv_heads=l_kvh,
                        head_dim=l_hd,
                        slot_bytes=l_slot_bytes,
                        tokens_per_state=l_tps,
                        is_hnd=l_is_hnd,
                        pool_id=self._next_attn_pool_id,
                    )
                    self._next_attn_pool_id += 1
                    self._attn_groups.append(ag)
                    for ln in p_lns:
                        self._layer_to_group[ln] = ag

            self._is_multi_group = len(groups) > 1 or len(self._attn_groups) > 1

            # Choose the primary full-attention group deterministically (independent of layer
            # dict insertion order so reversed-order heterogeneous KVCacheGroups negotiate
            # identical primary dtype and wire serialization).
            def _primary_rank(g: AttnGroupSpec) -> Tuple[int, int, int, str, int]:
                return (
                    int(g.group_id),
                    len(g.layer_names),
                    1 if g.kv_dtype == "bf16" else 0,
                    g.packed_format or "",
                    int(g.slot_bytes),
                )

            full_target_groups = [g for g in self._attn_groups if g.sliding_window is None and not g.is_draft]
            if full_target_groups:
                self._primary_attn_group = max(full_target_groups, key=_primary_rank)
            elif self._attn_groups:
                self._primary_attn_group = max(self._attn_groups, key=_primary_rank)

            if self._primary_attn_group is not None:
                pg = self._primary_attn_group
                self._attn_group_id = pg.group_id
                self._attn_block_size = pg.block_size
                n_kv_heads = pg.n_kv_heads
                head_dim = pg.head_dim
                dtype = pg.kv_dtype
                slot_bytes = pg.slot_bytes
            else:
                n_kv_heads = hf_n_kv_heads
                head_dim = hf_head_dim
                dtype = default_kv_dtype
                elem_b = 1 if dtype in ("fp8", "nvfp4") else 2
                slot_bytes = 2 * self._attn_block_size * n_kv_heads * head_dim * elem_b

            self._attn_layer_names = [ln for g in self._attn_groups for ln in g.layer_names]

            # Align chunk_tokens across all attention groups and recurrent groups
            # independently of KV-cache group enumeration order.
            all_block_sizes = [g.block_size for g in self._attn_groups if g.block_size > 0]
            all_block_sizes.extend(mbs for _, mbs, _ in self._mamba_groups if mbs > 0)
            min_unit = math.lcm(*all_block_sizes) if all_block_sizes else self._attn_block_size

            full_block_sizes = [g.block_size for g in full_target_groups if g.block_size > 0]
            attn_block_sizes = [g.block_size for g in self._attn_groups if g.block_size > 0]
            chunk_base_bs = (
                max(full_block_sizes)
                if full_block_sizes
                else (max(attn_block_sizes) if attn_block_sizes else self._attn_block_size)
            )
            base_chunk = math.lcm(chunk_base_bs * self._chunk_blocks, min_unit)
            # Reduce chunk_tokens when needed so every SWA group whose sliding_window is a
            # multiple of `min_unit` lands on an exact chunk boundary (`sw % chunk_tokens == 0`).
            # Otherwise `evict_end = c * chunk_tokens - sw` can never align to a chunk boundary
            # (e.g. GPT-OSS-20B: block_size=64, sliding_window=128, default chunk_blocks=4 -> 256),
            # causing the fail-closed SWA guard to reject every external restore.
            for g in self._attn_groups:
                sw = g.sliding_window
                if sw is not None and sw > 0 and (sw % min_unit) == 0 and (sw % base_chunk) != 0:
                    base_chunk = math.gcd(base_chunk, sw)

            self.chunk_tokens = base_chunk
            self._chunk_blocks = max(1, self.chunk_tokens // self._attn_block_size)
            for g in self._attn_groups:
                g.chunk_blocks = max(1, self.chunk_tokens // g.block_size)
                # Canonical `K_THEN_V_NHD` wire packing applies to ALL dense BF16 attention
                # layers (4D NHD/HND and 5D), independent of whether the daemon session
                # compresses them (`AttentionKv`) or stores them verbatim (`SinkTailVerbatim`).
                g.use_canonical_ktv = (
                    g.kv_dtype == "bf16"
                    and not g.is_mla
                    and not g.is_draft
                )
                # Compressed AttentionKv requires BOTH the group AND the negotiated session
                # dtype to be BF16 with matching (head_dim, n_kv_heads).
                g.use_compressed = (
                    g.use_canonical_ktv
                    and dtype == "bf16"
                    and g.head_dim == int(head_dim)
                    and g.n_kv_heads == int(n_kv_heads)
                )

            default_slots = 32 if slot_bytes >= 1024 * 1024 else 256
            pool_slots = max(int(extra.get("pool_slots", default_slots)), self._chunk_blocks * 4)

            # Determine the probe layer (first owner layer of primary full-attention group,
            # avoiding Gemma-4-style trailing KV-shared alias layers).
            if self._primary_attn_group is not None and self._primary_attn_group.layer_names:
                self._probe_group = self._primary_attn_group
                self._probe_layer_id = self._attn_layer_id(
                    self._primary_attn_group.layer_names[0], self._primary_attn_group
                )
            else:
                layer_types = _safe_hf_attr(hf, "layer_types", None)
                if layer_types:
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
        self.dtype = str(dtype)
        self.packed_format: Optional[str] = (
            self._primary_attn_group.packed_format if self._primary_attn_group is not None else None
        )
        self.slot_bytes = int(slot_bytes)
        self.preferred_codec = str(preferred_codec)
        self.tp_size = resolved_tp_size
        self.kv_rank = resolved_kv_rank
        self.pp_size = resolved_pp_size
        self.pp_rank = resolved_pp_rank
        if self.tp_size < 1 or not (0 <= self.kv_rank < self.tp_size):
            raise ValueError(f"invalid TP rank {self.kv_rank} for tp_size={self.tp_size}")
        if self.pp_size < 1 or not (0 <= self.pp_rank < self.pp_size):
            raise ValueError(f"invalid PP rank {self.pp_rank} for pp_size={self.pp_size}")
        self._pp_stage_probe_layers: Optional[List[int]] = (
            [int(x) for x in pp_stage_probe_layers] if pp_stage_probe_layers is not None else None
        )
        if self._pp_stage_probe_layers is not None and len(self._pp_stage_probe_layers) != self.pp_size:
            raise ValueError(
                f"pp_stage_probe_layers length {len(self._pp_stage_probe_layers)} != pp_size={self.pp_size}"
            )

        self.layout = self._build_layout(self.kv_rank, self.pp_rank, grp=self._primary_attn_group)
        self.layout_digest = self._layout_digest_for_rank(
            self.kv_rank, self.pp_rank, grp=self._primary_attn_group
        )

        # On TP >= 2 or PP >= 2, the Scheduler must intersect chunk availability across EVERY
        # (pp_rank, tp_rank) pair so a partial-rank eviction or missing peer never triggers a worker cache_miss.
        if probe_all_ranks is not None:
            self._probe_all_ranks = bool(probe_all_ranks)
        else:
            self._probe_all_ranks = (self.tp_size > 1 or self.pp_size > 1) and (
                role == KVConnectorRole.SCHEDULER or (not self._standalone and role is None)
            )
        if self._probe_all_ranks:
            self._probe_rank_specs: List[Tuple[int, int, bytes]] = [
                (p, r, self._layout_digest_for_rank(r, p, grp=self._primary_attn_group))
                for p in range(self.pp_size)
                for r in range(self.tp_size)
            ]
        else:
            self._probe_rank_specs = [(self.pp_rank, self.kv_rank, self.layout_digest)]

        engine_tag = f"vllm:{model_id}:tp{self.kv_rank}of{self.tp_size}"
        if self.pp_size > 1:
            engine_tag = f"{engine_tag}:pp{self.pp_rank}of{self.pp_size}"
        self._socket_path: Optional[str | Path] = socket_path
        self._launch_token_hex: Optional[str] = launch_token_hex
        self._engine_tag: str = engine_tag
        self.client = ShardioKvClient(socket_path, launch_token_hex, timeout_s=60.0)
        self.hello_ack = self.client.hello(
            engine_id=engine_tag,
            layout=self.layout,
            preferred_codec=self.preferred_codec,
        )
        self._io_client: Optional[ShardioKvClient] = None
        self._io_executor: Optional[ThreadPoolExecutor] = None
        self._copy_stream: Optional[Any] = None
        self._gpu_load_staging: Optional[Any] = None
        self._gpu_load_staging_banks: Dict[int, Any] = {}
        self._active_layer_load_fut: Optional[Future] = None
        self._layer_ready_events: Dict[str, threading.Event] = {}
        self._layer_load_cuda_events: Dict[str, Any] = {}
        self._layer_load_devices: Dict[str, Any] = {}
        self._quarantined_pools: List[Any] = []
        raw_calib = self.hello_ack.get("calib_digest")
        self.calib_digest: bytes = (
            bytes(raw_calib) if isinstance(raw_calib, list) and len(raw_calib) == 32 else b"\x00" * 32
        )
        self._fail_open_warnings = 0

        self._pool_id = 1
        self._pool: Optional[MemfdPool] = None
        self._pool_slots = int(pool_slots)
        self._active_load_ops: Dict[str, int] = {}
        self._active_save_ops: List[int] = []
        self._saved_attn_layers_this_step: set[str] = set()
        self._requests_need_load: Dict[str, Tuple[int, int, bytes]] = {}
        self._req_load_ranges: Dict[str, Tuple[int, int, bytes]] = {}
        self._async_pending_loads: Dict[str, VllmReqTransfer] = {}
        self._async_loaded_chunks: Dict[str, Tuple[int, bytes]] = {}
        self._requests_skip_store: set[str] = set()
        self._req_salts: Dict[str, bytes] = {}
        self._inflight_prefill_reqs: Dict[str, _InflightPrefillReq] = {}
        self._max_tracked_reqs: int = 65536
        self._load_error_block_ids: set[int] = set()
        self._failed_load_req_ids: set[str] = set()
        self._finished_recving: set[str] = set()
        self._failed_recving: set[str] = set()

        if not self._standalone and role == KVConnectorRole.WORKER:
            self.register_kv_caches()

    @classmethod
    def _resolve_layer_overlap(cls, extra_config: Optional[Dict[str, Any]] = None) -> bool:
        cfg = extra_config or {}
        if "layer_overlap" in cfg:
            return _parse_bool_flag(cfg["layer_overlap"])
        return os.environ.get("SHARDIOKV_LAYER_OVERLAP", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: Optional[Dict[str, Any]] = None) -> bool:
        """Require PIECEWISE CUDA graphs only when opt-in layer-wise overlap is enabled.

        By default (`layer_overlap: false`), `ShardioKVConnector` finishes its batched GPU
        staging-bank restores synchronously inside `start_load_kv()` before model execution,
        so vLLM preserves `FULL_AND_PIECEWISE` decode CUDA graphs at full native decode speed.
        Opting into `layer_overlap: true` in `kv_connector_extra_config` (or
        `SHARDIOKV_LAYER_OVERLAP=1`) overlaps background layer loads with forward compute and
        requires `PIECEWISE` CUDA graphs so Python `wait_for_layer_load()` calls are not skipped.
        """
        return cls._resolve_layer_overlap(extra_config)

    def _record_dma_fence_or_sync(self, stream: Any, device: Any) -> Optional[Any]:
        """Record a CUDA completion event on `stream`, falling back to `stream.synchronize()`.

        Returns:
          - a recorded `torch.cuda.Event` on the normal path,
          - `None` if event recording failed but `stream.synchronize()` drained the stream, or
          - `_PoisonedDmaFence` if both failed (fail-closed against unsafe pool reuse/reads).
        """
        try:
            with gpu_sync_allowed():
                ev = torch.cuda.Event()
                ev.record(stream)
            return ev
        except Exception:
            try:
                with gpu_sync_allowed():
                    stream.synchronize()
                return None
            except Exception as sync_exc:
                self._warn_fail_open(f"dma_fence_fallback_sync({device})", sync_exc)
                return _PoisonedDmaFence(sync_exc)

    def _drain_mamba_load_event(self) -> None:
        ev = getattr(self, "_mamba_load_event", None)
        if ev is not None:
            if isinstance(ev, _PoisonedDmaFence):
                ev.synchronize()
            self._mamba_load_event = None
            with gpu_sync_allowed():
                ev.synchronize()

    def _drain_aux_load_event(self) -> None:
        ev = getattr(self, "_aux_load_event", None)
        if ev is not None:
            if isinstance(ev, _PoisonedDmaFence):
                ev.synchronize()
            self._aux_load_event = None
            with gpu_sync_allowed():
                ev.synchronize()

    # ------------------------------------------------------------------
    # Pool lifecycle (supports sleep/wake, multi-group SWA/FP8/MLA, hybrid)
    # ------------------------------------------------------------------
    def _infer_layer_slot_bytes(self, layer: Any) -> Tuple[int, Optional[str], bool]:
        """Return (kernel_slot_bytes, detected_dtype_tag, is_mla_3d) from a live PyTorch KV tensor."""
        if layer is None or isinstance(layer, (list, tuple)) or not hasattr(layer, "shape"):
            return 0, None, False
        det_dtype = _normalize_dtype_tag(getattr(layer, "dtype", None), self.dtype)
        if layer.ndim == 3:
            # 3D MLA latent KV cache: [num_blocks, block_size, latent_dim]
            return int(layer[0].numel() * layer.element_size()), det_dtype, True
        if layer.ndim == 4:
            return int(layer[0].numel() * layer.element_size()), det_dtype, False
        if layer.ndim == 5 and layer.shape[0] == 2:
            return int(2 * layer[0, 0].numel() * layer.element_size()), det_dtype, False
        # Generic fallback: [num_blocks, ...]
        return int(layer[0].numel() * layer.element_size()), det_dtype, False

    def _is_4d_hnd_layout(
        self, shape_4d: Tuple[int, ...], grp: Optional[AttnGroupSpec] = None
    ) -> bool:
        """Resolve whether a 4D attention KV tensor is HND `[B, H, N, C]` vs NHD `[B, N, H, C]`."""
        if grp is not None and grp.is_hnd is not None:
            return bool(grp.is_hnd)
        _, dim1, dim2, _ = shape_4d
        block_sz = (
            grp.kernel_block_size
            if (grp is not None and grp.kernel_block_size > 0)
            else (grp.block_size if grp is not None else self._attn_block_size)
        )
        tps = max(1, int(grp.tokens_per_state)) if grp is not None else 1
        eff_states = (block_sz // tps) if (tps > 1 and block_sz % tps == 0) else block_sz
        kvh = grp.n_kv_heads if (grp is not None and grp.n_kv_heads > 0) else self.n_kv_heads
        if dim1 != dim2:
            if dim1 == eff_states and dim2 == kvh:
                return False
            if dim1 == kvh and dim2 == eff_states:
                return True
        env_layout = os.environ.get("VLLM_KV_CACHE_LAYOUT", "").strip().upper()
        if env_layout == "HND":
            return True
        if env_layout == "NHD":
            return False
        if _HAS_VLLM:
            try:
                from vllm.v1.attention.backends.utils import get_kv_cache_layout

                return str(get_kv_cache_layout()).upper() == "HND"
            except Exception:
                pass
        return False

    def _infer_kernel_block_splitting(
        self, layer: Any, grp: AttnGroupSpec
    ) -> Tuple[int, int]:
        """Return (kernel_block_size, kernel_blocks_per_mgr_block) for a live attention KV tensor.

        vLLM V1 splits large manager blocks (e.g. hybrid GDN/Mamba groups with block_size=832 or
        1600) into `ratio = block_size // kernel_block_size` contiguous kernel blocks along the
        block axis (`[num_blocks * ratio, ...]`). Each manager block ID `b` owns kernel blocks
        `[b * ratio, ..., (b + 1) * ratio - 1]`.

        Validates against `kv_cache_config.num_blocks` first (matching vLLM's own
        `group_kernel_blocks`) so compressed MLA caches with `tokens_per_state > 1` (e.g.
        DeepSeek-V4.1) can never be misclassified as split and address unrelated blocks.
        """
        mgr_bs = int(grp.block_size)
        if (
            layer is None
            or isinstance(layer, (list, tuple))
            or not hasattr(layer, "shape")
            or mgr_bs <= 0
        ):
            return mgr_bs, 1

        num_kblocks = (
            int(layer.shape[1])
            if (layer.ndim == 5 and layer.shape[0] == 2)
            else int(layer.shape[0])
        )
        num_mgr_blocks = int(getattr(self._kv_cache_config, "num_blocks", 0) or 0)
        if num_mgr_blocks > 0:
            if num_kblocks == num_mgr_blocks:
                return mgr_bs, 1
            if num_kblocks > num_mgr_blocks and (num_kblocks % num_mgr_blocks == 0):
                ratio = num_kblocks // num_mgr_blocks
                if ratio > 1 and (mgr_bs % ratio == 0):
                    return mgr_bs // ratio, ratio
            # Never expand beyond allocated block-axis capacity.
            return mgr_bs, 1

        # Fallback when kv_cache_config.num_blocks is unavailable (synthetic/unit setups):
        # account for tokens_per_state (e.g. compressed MLA) before deriving ratio from shape.
        tps = max(1, int(getattr(grp, "tokens_per_state", 1) or 1))
        if mgr_bs % tps != 0:
            return mgr_bs, 1
        eff_mgr_states = mgr_bs // tps

        state_dim = 0
        if layer.ndim == 5 and (layer.shape[0] == 2 or layer.shape[1] == 2):
            state_dim = int(layer.shape[2])
        elif layer.ndim == 3:
            state_dim = int(layer.shape[1])
        elif layer.ndim == 4:
            dim1, dim2 = int(layer.shape[1]), int(layer.shape[2])
            kvh = int(grp.n_kv_heads) if grp.n_kv_heads > 0 else int(self.n_kv_heads)
            if grp.is_hnd is True and dim2 > 0 and eff_mgr_states % dim2 == 0:
                state_dim = dim2
            elif grp.is_hnd is False and dim1 > 0 and eff_mgr_states % dim1 == 0:
                state_dim = dim1
            elif dim2 == kvh and dim1 > 0 and eff_mgr_states % dim1 == 0:
                state_dim = dim1
            elif dim1 == kvh and dim2 > 0 and eff_mgr_states % dim2 == 0:
                state_dim = dim2

        if state_dim > 0 and eff_mgr_states >= state_dim and (eff_mgr_states % state_dim == 0):
            ratio = eff_mgr_states // state_dim
            if ratio >= 1 and (mgr_bs % ratio == 0) and (num_kblocks >= ratio):
                return mgr_bs // ratio, ratio

        return mgr_bs, 1

    @staticmethod
    def _expand_kernel_block_ids(mgr_blocks: Sequence[int], ratio: int) -> List[int]:
        """Expand manager block IDs into their contiguous kernel block IDs when ratio > 1."""
        if ratio <= 1:
            return list(mgr_blocks)
        return [b * ratio + r for b in mgr_blocks for r in range(ratio)]

    def _ensure_io_worker(self) -> bool:
        """Lazily open dedicated secondary UDS client + 1-thread executor for pipelined GPU I/O."""
        if self._standalone or not getattr(self, "_socket_path", None) or not getattr(self, "_launch_token_hex", None):
            return False
        if getattr(self, "_io_client", None) is None:
            try:
                cli = ShardioKvClient(self._socket_path, self._launch_token_hex, timeout_s=60.0)
                cli.hello(
                    engine_id=f"{self._engine_tag}:io",
                    layout=self.layout,
                    preferred_codec=self.preferred_codec,
                )
                self._io_client = cli
            except Exception as exc:
                self._warn_fail_open("open_io_client", exc)
                self._io_client = None
                return False
        if getattr(self, "_io_executor", None) is None:
            self._io_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shardiokv-io")
        return True

    def _configure_group_banks(self, grp: AttnGroupSpec) -> None:
        cb = max(1, grp.chunk_blocks)
        total_chunks_cap = (grp.pool.num_slots // cb) if grp.pool is not None else 1
        if not self._standalone and isinstance(grp.pool, MemfdPool):
            if (
                total_chunks_cap >= 4
                and (total_chunks_cap // 4) * cb * max(1, grp.slot_bytes) >= 4 * 1024 * 1024
            ):
                grp.num_banks = 4
                grp.bank_chunks = total_chunks_cap // 4
            elif total_chunks_cap >= 2:
                grp.num_banks = 2
                grp.bank_chunks = total_chunks_cap // 2
            else:
                grp.num_banks = 1
                grp.bank_chunks = max(1, total_chunks_cap)
        else:
            grp.num_banks = 1
            grp.bank_chunks = max(1, total_chunks_cap)
        grp.bank_slot_stride = grp.bank_chunks * cb
        grp.bank_futures = [None] * grp.num_banks
        grp.bank_load_events = [None] * grp.num_banks
        grp.bank_cursor = 0

    def _collect_save_future(self, fut: Future, op_label: str = "async_save") -> None:
        try:
            op_id = fut.result()
            if isinstance(op_id, int):
                self._active_save_ops.append(op_id)
        except Exception as exc:
            self._warn_fail_open(op_label, exc)

    def _drain_async_saves(self) -> None:
        for grp in getattr(self, "_attn_groups", ()):
            for i, fut in enumerate(grp.bank_futures):
                if fut is not None:
                    grp.bank_futures[i] = None
                    self._collect_save_future(fut, f"async_save(g{grp.group_id}:b{i})")

    def _use_hex_wire_keys(self) -> bool:
        if not bool(getattr(self.client, "supports_hex_keys", False)):
            return False
        io_cli = getattr(self, "_io_client", None)
        if io_cli is not None and not bool(getattr(io_cli, "supports_hex_keys", False)):
            return False
        return True

    def _can_use_gpu_fp8_dequant(self, grp: AttnGroupSpec, is_cuda_layer: bool) -> bool:
        if not getattr(self, "_use_gpu_fp8_dequant", False):
            return False
        if not is_cuda_layer or torch is None or not hasattr(torch, "float8_e4m3fn"):
            return False
        if not isinstance(grp.pool, MemfdPool):
            return False
        if not grp.use_compressed or self.preferred_codec != "Fp8E4m3":
            return False
        if not bool(getattr(self.client, "supports_raw_fp8_load", False)):
            return False
        io_cli = getattr(self, "_io_client", None)
        if io_cli is not None and not bool(getattr(io_cli, "supports_raw_fp8_load", False)):
            return False
        d = grp.head_dim if grp.head_dim > 0 else self.head_dim
        chunk_bytes = grp.chunk_blocks * grp.slot_bytes
        if d <= 0 or chunk_bytes <= 0 or (chunk_bytes % (2 * d) != 0):
            return False
        n_vecs = chunk_bytes // (2 * d)
        fp8m_bytes = 10 + n_vecs * (2 + d)
        return fp8m_bytes <= chunk_bytes

    def _drain_active_layer_load(self) -> None:
        """Wait for any background layer-wise load thread and synchronize unconsumed layer events."""
        fut = getattr(self, "_active_layer_load_fut", None)
        if fut is not None:
            self._active_layer_load_fut = None
            try:
                fut.result()
            except Exception as exc:
                self._warn_fail_open("background_layer_load", exc)
        # Ensure any layer whose wait_for_layer_load() was skipped is still ordered before current_stream.
        cuda_events = getattr(self, "_layer_load_cuda_events", None)
        devices = getattr(self, "_layer_load_devices", None)
        if cuda_events and torch is not None and torch.cuda.is_available():
            with gpu_sync_allowed():
                for lname, ev in list(cuda_events.items()):
                    if isinstance(ev, _PoisonedDmaFence):
                        self._warn_fail_open(f"drain_layer_load({lname})", ev.exc)
                    elif ev is not None:
                        dev = devices.get(lname) if devices is not None else None
                        torch.cuda.current_stream(dev).wait_event(ev)
        if cuda_events is not None:
            cuda_events.clear()
        if devices is not None:
            devices.clear()
        ready_events = getattr(self, "_layer_ready_events", None)
        if ready_events is not None:
            ready_events.clear()

    def _drain_bank_load_events(self, target_grp: Optional[AttnGroupSpec] = None) -> bool:
        """Wait for pinned-memfd/CUDA-IPC -> GPU H2D DMA completion before reusing/closing banks.

        Returns False if any bank held a `_PoisonedDmaFence` (DMA completion could not be proved).
        """
        all_drained = True
        groups = (target_grp,) if target_grp is not None else getattr(self, "_attn_groups", ())
        for grp in groups:
            for i, ev in enumerate(grp.bank_load_events):
                if ev is not None:
                    if isinstance(ev, _PoisonedDmaFence):
                        all_drained = False
                        self._warn_fail_open(f"drain_bank_load_events(g{grp.group_id}:b{i})", ev.exc)
                        continue
                    grp.bank_load_events[i] = None
                    with gpu_sync_allowed():
                        ev.synchronize()
        return all_drained

    def register_kv_caches(self, kv_caches: Optional[Dict[str, Any]] = None) -> None:
        if self._pool is not None or any(g.pool is not None for g in self._attn_groups):
            self.unregister_kv_caches()

        if kv_caches:
            self._registered_kv_caches = dict(kv_caches)
            has_cuda_kv = (
                torch is not None
                and torch.cuda.is_available()
                and any(
                    hasattr(t, "device") and getattr(t.device, "type", "") == "cuda"
                    for t in kv_caches.values()
                )
            )
            io_ready = self._ensure_io_worker() if has_cuda_kv else False
            if has_cuda_kv and getattr(self, "_copy_stream", None) is None:
                self._copy_stream = torch.cuda.Stream()

            # Register one appropriately sized (and double-buffered CUDA-pinned when on GPU) pool per group.
            for grp in self._attn_groups:
                for lname in grp.layer_names:
                    layer = kv_caches.get(lname)
                    k_sb, det_dtype, is_mla = self._infer_layer_slot_bytes(layer)
                    if k_sb > 0:
                        kbs, ratio = self._infer_kernel_block_splitting(layer, grp)
                        grp.kernel_block_size = kbs
                        grp.kernel_blocks_per_block = ratio
                        grp.slot_bytes = k_sb * ratio
                        if det_dtype is not None:
                            if grp.kv_dtype not in ("nvfp4", "packed_u8"):
                                grp.kv_dtype = det_dtype
                        if is_mla:
                            grp.is_mla = True
                        grp.use_canonical_ktv = (
                            grp.kv_dtype == "bf16"
                            and not grp.is_mla
                            and not grp.is_draft
                            and (
                                layer.ndim == 4
                                or (layer.ndim == 5 and (layer.shape[0] == 2 or layer.shape[1] == 2))
                            )
                        )
                        grp.use_compressed = (
                            grp.use_canonical_ktv
                            and self.dtype == "bf16"
                            and grp.head_dim == self.head_dim
                            and grp.n_kv_heads == self.n_kv_heads
                        )
                        break
                # Target ~128 MiB total staging (4 x 32 MiB banks) so multiple 8K-16K layers
                # overlap in flight between GPU copy_stream and the daemon without forward stalls,
                # while keeping worker RSS bounded far below multi-GiB pre-allocations.
                target_slots = max(32, min(4096, (128 * 1024 * 1024) // max(1, grp.slot_bytes)))
                if self._extra_pool_slots_override is not None:
                    g_slots = max(self._extra_pool_slots_override, grp.chunk_blocks * 4)
                else:
                    g_slots = max(target_slots, grp.chunk_blocks * 4)
                registered_ipc = False
                if self._use_cuda_ipc and torch is not None and torch.cuda.is_available():
                    try:
                        sample_dev = next(
                            (
                                kv_caches[ln].device
                                for ln in grp.layer_names
                                if ln in kv_caches and hasattr(kv_caches[ln], "device")
                            ),
                            torch.device("cuda"),
                        )
                        ipc_pool = CudaIpcPool(g_slots, max(1, grp.slot_bytes), device=sample_dev)
                        self.client.register_cuda_ipc_pool(
                            grp.pool_id, ipc_pool.tensor, slot_bytes=max(1, grp.slot_bytes)
                        )
                        grp.pool = ipc_pool
                        registered_ipc = True
                    except Exception as exc:
                        self._warn_fail_open("register_cuda_ipc_pool (falling back to memfd)", exc)
                if not registered_ipc:
                    grp.pool = MemfdPool(
                        g_slots,
                        max(1, grp.slot_bytes),
                        name=f"shardiokv_attn_tp{self.kv_rank}_g{grp.group_id}_p{grp.pool_id}",
                    )
                    if has_cuda_kv:
                        grp.pool.pin_cuda()
                    self.client.register_memfd_pool(grp.pool_id, grp.pool)
                    grp.io_registered = False
                    if io_ready and self._io_client is not None:
                        try:
                            self._io_client.register_memfd_pool(grp.pool_id, grp.pool)
                            grp.io_registered = True
                        except Exception as exc:
                            self._warn_fail_open("io_client.register_memfd_pool", exc)
                            io_ready = False
                self._configure_group_banks(grp)
                if grp is self._primary_attn_group:
                    self.slot_bytes = grp.slot_bytes
                    self._pool = grp.pool
                    self._pool_id = grp.pool_id

            # Detect Mamba/GDN/PLE recurrent state tensor size for lossless ChannelKind::RecurrentState pool.
            if self._mamba_groups:
                max_mamba_bytes = 0
                total_mamba_layers = 0
                for _, _, lnames in self._mamba_groups:
                    total_mamba_layers += len(lnames)
                    for lname in lnames:
                        sample = kv_caches.get(lname)
                        if sample is not None:
                            max_mamba_bytes = max(max_mamba_bytes, self._recurrent_block_bytes(sample))
                            break
                if max_mamba_bytes > 0:
                    self._mamba_slot_bytes = max_mamba_bytes
                    mamba_slots = max(self._mamba_pool_slots, total_mamba_layers)
                    self._mamba_pool = MemfdPool(
                        mamba_slots,
                        self._mamba_slot_bytes,
                        name=f"shardiokv_mamba_tp{self.kv_rank}_slab",
                    )
                    if has_cuda_kv:
                        self._mamba_pool.pin_cuda()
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
                            name=f"shardiokv_aux_tp{self.kv_rank}_slab",
                        )
                        if has_cuda_kv:
                            self._aux_pool.pin_cuda()
                        self.client.register_memfd_pool(self._aux_pool_id, self._aux_pool)

        # Standalone mode or pre-registration fallback before kv_caches dict is passed.
        if self._pool is None:
            self._pool = MemfdPool(self._pool_slots, self.slot_bytes)
            self.client.register_memfd_pool(self._pool_id, self._pool)
            io_cli = getattr(self, "_io_client", None)
            fallback_io_reg = False
            if io_cli is not None and not self._standalone:
                try:
                    io_cli.register_memfd_pool(self._pool_id, self._pool)
                    fallback_io_reg = True
                except Exception as exc:
                    self._warn_fail_open("io_client.register_memfd_pool(fallback)", exc)
            if self._primary_attn_group is not None and self._primary_attn_group.pool is None:
                self._primary_attn_group.pool = self._pool
                self._primary_attn_group.pool_id = self._pool_id
                self._primary_attn_group.io_registered = fallback_io_reg
                self._configure_group_banks(self._primary_attn_group)

        if os.environ.get("SHARDIOKV_DEBUG") and kv_caches:
            grp_dbg = [
                (
                    g.group_id,
                    g.block_size,
                    g.kv_dtype,
                    g.sliding_window,
                    g.is_mla,
                    g.use_compressed,
                    g.head_dim,
                    g.n_kv_heads,
                    g.slot_bytes,
                    g.kernel_block_size,
                    g.kernel_blocks_per_block,
                    len(g.layer_names),
                )
                for g in self._attn_groups
            ]
            print(
                f"[SHARDIOKV_DBG reg] chunk_tok={self.chunk_tokens} tp={self.kv_rank}/{self.tp_size} "
                f"attn_groups={grp_dbg} mamba_groups={[(g, b, len(l)) for g, b, l in self._mamba_groups]}",
                flush=True,
            )

    def _safe_unregister_pool(self, pool_id: int) -> None:
        try:
            self.client.unregister_pool(pool_id)
        except Exception:
            pass
        io_cli = getattr(self, "_io_client", None)
        if io_cli is not None:
            try:
                io_cli.unregister_pool(pool_id)
            except Exception:
                pass

    def unregister_kv_caches(self) -> None:
        self._drain_active_layer_load()
        self._drain_async_saves()
        self._drain_bank_load_events()
        self._gpu_load_staging = None
        if hasattr(self, "_gpu_load_staging_banks"):
            self._gpu_load_staging_banks.clear()
        if hasattr(self, "_failed_load_req_ids"):
            self._failed_load_req_ids.clear()
        closed_pool_ids: set[int] = set()
        for grp in self._attn_groups:
            if grp.pool is not None:
                has_poisoned = any(isinstance(ev, _PoisonedDmaFence) for ev in grp.bank_load_events)
                if grp.pool_id not in closed_pool_ids:
                    self._safe_unregister_pool(grp.pool_id)
                    if has_poisoned:
                        # Retain strong reference so GC/__del__ cannot munmap/unpin under live DMA.
                        self._quarantined_pools.append(grp.pool)
                    else:
                        grp.pool.close()
                    closed_pool_ids.add(grp.pool_id)
                grp.pool = None
                grp.bank_futures = []
                grp.bank_load_events = []
                grp.io_registered = False
                grp.pool_id = self._next_attn_pool_id
                self._next_attn_pool_id += 1
        if self._pool is not None:
            if self._pool_id not in closed_pool_ids:
                self._safe_unregister_pool(self._pool_id)
                self._pool.close()
                closed_pool_ids.add(self._pool_id)
            self._pool = None
            self._pool_id = self._next_attn_pool_id
            self._next_attn_pool_id += 1
        if self._mamba_pool is not None:
            mamba_poisoned = isinstance(self._mamba_load_event, _PoisonedDmaFence)
            if not mamba_poisoned:
                self._drain_mamba_load_event()
            self._safe_unregister_pool(self._mamba_pool_id)
            if mamba_poisoned:
                self._quarantined_pools.append(self._mamba_pool)
            else:
                self._mamba_pool.close()
            self._mamba_pool = None
            self._mamba_pool_id += 1
        self._mamba_load_event = None
        if self._aux_pool is not None:
            aux_poisoned = isinstance(self._aux_load_event, _PoisonedDmaFence)
            if not aux_poisoned:
                self._drain_aux_load_event()
            self._safe_unregister_pool(self._aux_pool_id)
            if aux_poisoned:
                self._quarantined_pools.append(self._aux_pool)
            else:
                self._aux_pool.close()
            self._aux_pool = None
            self._aux_pool_id += 1
        self._aux_load_event = None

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

    def _attn_layer_id(self, layer_name: str, grp: Optional[AttnGroupSpec] = None) -> int:
        lid = self._layer_id(layer_name)
        if (grp is not None and grp.is_draft) or _is_draft_layer_name(layer_name):
            return 30000 + lid
        return lid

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

    @staticmethod
    def _unpack_recurrent_single_from_u8(
        layer_cache: Any,
        block_ids: List[int],
        slot_u8: Any,
        idx_t: Optional[Any] = None,
    ) -> None:
        """Zero-copy scatter of one recurrent state slot from pinned `memfd` uint8 view to GPU/CPU."""
        tensors = layer_cache if isinstance(layer_cache, (list, tuple)) else (layer_cache,)
        dev = tensors[0].device
        n = len(block_ids)
        with gpu_sync_allowed():
            idx = idx_t if idx_t is not None else torch.tensor(block_ids, dtype=torch.long, device=dev)
            offset = 0
            for t in tensors:
                sz = int(t[0].numel() * t.element_size())
                src = slot_u8[offset : offset + sz].view(t.dtype).reshape(tuple(t.shape[1:]))
                if dev.type == "cuda":
                    gpu_blk = src.to(dev, non_blocking=True)
                    if n == 1:
                        t[block_ids[0]].copy_(gpu_blk, non_blocking=True)
                    else:
                        t[idx] = gpu_blk.unsqueeze(0).expand((n,) + tuple(t.shape[1:]))
                else:
                    if n == 1:
                        t[block_ids[0]].copy_(src)
                    else:
                        t[idx] = src.unsqueeze(0).expand((n,) + tuple(t.shape[1:]))
                offset += sz

    @staticmethod
    def _unpack_recurrent_batch_from_u8(
        layer_cache: Any,
        block_ids: List[int],
        slots_u8: Any,
        slot_bytes: int,
    ) -> None:
        """Zero-copy scatter of N distinct recurrent/indexer slots from pinned `memfd` uint8 view."""
        tensors = layer_cache if isinstance(layer_cache, (list, tuple)) else (layer_cache,)
        n = len(block_ids)
        if n <= 0:
            return
        dev = tensors[0].device
        mat = slots_u8.reshape(n, slot_bytes)
        with gpu_sync_allowed():
            idx = torch.tensor(block_ids, dtype=torch.long, device=dev)
            offset = 0
            for t in tensors:
                sz = int(t[0].numel() * t.element_size())
                sl = mat[:, offset : offset + sz]
                if not sl.is_contiguous():
                    sl = sl.contiguous()
                arr = sl.view(t.dtype).reshape((n,) + tuple(t.shape[1:]))
                t[idx] = arr.to(dev, non_blocking=(dev.type == "cuda")) if dev.type == "cuda" else arr
                offset += sz

    @staticmethod
    def _pack_recurrent_single_into_u8(
        layer_cache: Any,
        src_block: int,
        slot_u8: Any,
    ) -> None:
        """Zero-copy pack of one recurrent state block directly into a pinned `memfd` uint8 slot."""
        tensors = layer_cache if isinstance(layer_cache, (list, tuple)) else (layer_cache,)
        with gpu_sync_allowed():
            offset = 0
            for t in tensors:
                sz = int(t[0].numel() * t.element_size())
                blk = t[src_block].detach().contiguous().view(torch.uint8).reshape(-1)
                slot_u8[offset : offset + sz].copy_(blk, non_blocking=False)
                offset += sz
            if offset < slot_u8.numel():
                slot_u8[offset:].zero_()

    @staticmethod
    def _dequant_fp8m_gpu(raw_fp8_u8: Any, batch_n: int, n_vecs: int, d: int) -> Any:
        """Pure-PyTorch GPU FP8M -> BF16 dequantization matching `Fp8E4m3RustCodec` bit-for-bit.

        Payload per chunk: 10-byte `FP8M` header + `n_vecs` records of `[scale_bf16(2) | fp8(d)]`.
        Uses branchless `torch.nan_to_num` (zero host sync) to match Rust `FP8_E4M3_LUT`.
        """
        fp8m_bytes = 10 + n_vecs * (2 + d)
        body = raw_fp8_u8.reshape(batch_n, fp8m_bytes)[:, 10:].reshape(batch_n * n_vecs, 2 + d)
        scales = body[:, :2].contiguous().view(torch.bfloat16).to(torch.float32)
        q_f32 = torch.nan_to_num(
            body[:, 2:].contiguous().view(torch.float8_e4m3fn).to(torch.float32),
            nan=0.0,
        )
        return (q_f32 * scales).to(torch.bfloat16).view(torch.uint8).reshape(-1)

    def _extract_salt(self, obj: Any) -> bytes:
        salt = getattr(obj, "cache_salt", None)
        if not salt:
            return b""
        return salt.encode("utf-8") if isinstance(salt, str) else bytes(salt)

    def _chunk_channel_for_group(self, chunk_idx: int, grp: Optional[AttnGroupSpec] = None) -> str:
        """Keep sink chunks verbatim (`SinkTailVerbatim`), and force lossless verbatim for FP8/NVFP4/MLA/SWA-mismatch."""
        if grp is not None and not grp.use_compressed:
            return "SinkTailVerbatim"
        if not self._standalone:
            if chunk_idx == 0:
                return "SinkTailVerbatim"
            if grp is not None and grp.sink_len > 0 and self.chunk_tokens > 0:
                sink_chunks = math.ceil(grp.sink_len / self.chunk_tokens)
                if chunk_idx < sink_chunks:
                    return "SinkTailVerbatim"
        return "AttentionKv"

    def _chunk_channel(self, chunk_idx: int) -> str:
        return self._chunk_channel_for_group(chunk_idx, self._primary_attn_group)

    def _warn_fail_open(self, op: str, exc: Exception) -> None:
        self._fail_open_warnings += 1
        if self._fail_open_warnings <= 8 or (self._fail_open_warnings % 64) == 0:
            import sys

            print(
                f"[shardiokv] fail-open on {op} (#{self._fail_open_warnings}): {exc}",
                file=sys.stderr,
                flush=True,
            )

    def _build_layout(
        self,
        kv_rank: int,
        pp_rank: int = 0,
        packed_format: Optional[str] = None,
        *,
        dtype_override: Optional[str] = None,
        head_dim_override: Optional[int] = None,
        n_kv_heads_override: Optional[int] = None,
        grp: Optional[AttnGroupSpec] = None,
    ) -> Dict[str, Any]:
        layout_tag = (
            "K_THEN_V_NHD"
            if self.pp_size <= 1
            else f"K_THEN_V_NHD:pp{int(pp_rank)}of{self.pp_size}"
        )
        if grp is not None:
            eff_pf = grp.packed_format if grp.packed_format is not None else ""
            if dtype_override is None:
                dtype_override = grp.kv_dtype
            if head_dim_override is None and grp.head_dim > 0:
                head_dim_override = grp.head_dim
            if n_kv_heads_override is None and grp.n_kv_heads > 0:
                n_kv_heads_override = grp.n_kv_heads
        else:
            eff_pf = getattr(self, "packed_format", None) if packed_format is None else packed_format
        if eff_pf:
            layout_tag = f"{layout_tag}:pf={eff_pf}"
        elif grp is not None and not grp.use_canonical_ktv:
            # Distinguish raw-slot wire serialization (`_pack_tensor_raw`) from canonical
            # `K_THEN_V_NHD` serialization (`_pack_tensor_k_then_v`) so non-canonical raw
            # groups (FP8/NVFP4/MLA/draft) can never collide with canonical K-then-V bytes.
            layout_tag = f"{layout_tag}:wire=raw:bs{int(grp.block_size)}"
        return {
            "engine_kind": "vllm",
            "dtype": self.dtype if dtype_override is None else str(dtype_override),
            "layout_tag": layout_tag,
            "tp_size": self.tp_size,
            "kv_rank": int(kv_rank),
            "head_dim": self.head_dim if head_dim_override is None else int(head_dim_override),
            "n_kv_heads": self.n_kv_heads if n_kv_heads_override is None else int(n_kv_heads_override),
        }

    def _layout_digest_for_rank(
        self,
        kv_rank: int,
        pp_rank: int = 0,
        packed_format: Optional[str] = None,
        *,
        grp: Optional[AttnGroupSpec] = None,
    ) -> bytes:
        layout = self._build_layout(
            kv_rank,
            pp_rank,
            packed_format=packed_format,
            grp=grp,
        )
        return hashlib.sha256(repr(sorted(layout.items())).encode("utf-8")).digest()

    def _group_needs_custom_layout(self, grp: Optional[AttnGroupSpec]) -> bool:
        if grp is None:
            return False
        self_pf = getattr(self, "packed_format", None)
        self_dtype = getattr(self, "dtype", None)
        self_hd = getattr(self, "head_dim", 0)
        self_kvh = getattr(self, "n_kv_heads", 0)
        primary_grp = getattr(self, "_primary_attn_group", None)
        self_use_ktv = (
            primary_grp.use_canonical_ktv
            if primary_grp is not None
            else (self_dtype == "bf16" if self_dtype is not None else grp.use_canonical_ktv)
        )
        self_bs = getattr(self, "_attn_block_size", 0)
        return (
            grp.packed_format != self_pf
            or (self_dtype is not None and grp.kv_dtype != self_dtype)
            or (grp.use_canonical_ktv != self_use_ktv)
            or (not grp.use_canonical_ktv and not grp.packed_format and self_bs > 0 and grp.block_size != self_bs)
            or (grp.head_dim > 0 and self_hd > 0 and grp.head_dim != self_hd)
            or (grp.n_kv_heads > 0 and self_kvh > 0 and grp.n_kv_heads != self_kvh)
        )

    def _get_prefix_digests(
        self,
        token_ids: Sequence[int],
        max_chunks: Optional[int] = None,
        req: Optional[VllmReqTransfer] = None,
    ) -> List[bytes]:
        n_full = len(token_ids) // self.chunk_tokens
        if max_chunks is not None:
            n_full = min(n_full, max_chunks)
        if n_full <= 0:
            return []
        if req is not None:
            cached = req._prefix_digests
            if cached is not None and len(cached) >= n_full:
                return cached[:n_full]
            want = max(n_full, req.total_chunks, req.load_chunks)
            digests = compute_prefix_token_digests(token_ids, self.chunk_tokens, max_chunks=want)
            req._prefix_digests = digests
            return digests[:n_full]
        return compute_prefix_token_digests(token_ids, self.chunk_tokens, max_chunks=n_full)

    def _chunk_keys_for_request(
        self,
        token_ids: Sequence[int],
        cache_salt: bytes,
        layer_group_id: int = 0,
        channel: Optional[str] = None,
        max_chunks: Optional[int] = None,
        grp: Optional[AttnGroupSpec] = None,
        layout_digest: Optional[bytes] = None,
        prefix_digests: Optional[List[bytes]] = None,
    ) -> List[List[int]]:
        n_full = len(token_ids) // self.chunk_tokens
        if max_chunks is not None:
            n_full = min(n_full, max_chunks)
        if n_full <= 0:
            return []
        eff_layout_digest = (
            self._layout_digest_for_rank(self.kv_rank, self.pp_rank, grp=grp)
            if (layout_digest is None and self._group_needs_custom_layout(grp))
            else (self.layout_digest if layout_digest is None else layout_digest)
        )
        digests = (
            prefix_digests
            if (prefix_digests is not None and len(prefix_digests) >= n_full)
            else compute_prefix_token_digests(token_ids, self.chunk_tokens, max_chunks=n_full)
        )
        keys: List[List[int]] = []
        ct = self.chunk_tokens
        for idx in range(n_full):
            ch = channel if channel is not None else self._chunk_channel_for_group(idx, grp)
            codec = "Passthrough" if ch != "AttentionKv" else self.preferred_codec
            calib_d = self.calib_digest if (ch == "AttentionKv" and codec == "KvtcPerLayer") else b"\x00" * 32
            keys.append(
                derive_chunk_key_from_prefix_digest(
                    model_digest=self.model_digest,
                    layout_digest=eff_layout_digest,
                    channel_kind=ch,
                    codec_id=codec,
                    layer_group_id=layer_group_id,
                    prefix_digest=digests[idx],
                    prefix_token_len=(idx + 1) * ct,
                    cache_salt=cache_salt,
                    calib_digest=calib_d,
                    chunk_token_offset=idx * ct,
                )
            )
        return keys

    def _chunk_keys_hex_for_request(
        self,
        token_ids: Sequence[int],
        cache_salt: bytes,
        layer_group_id: int = 0,
        channel: Optional[str] = None,
        max_chunks: Optional[int] = None,
        grp: Optional[AttnGroupSpec] = None,
        layout_digest: Optional[bytes] = None,
        prefix_digests: Optional[List[bytes]] = None,
    ) -> List[str]:
        n_full = len(token_ids) // self.chunk_tokens
        if max_chunks is not None:
            n_full = min(n_full, max_chunks)
        if n_full <= 0:
            return []
        eff_layout_digest = (
            self._layout_digest_for_rank(self.kv_rank, self.pp_rank, grp=grp)
            if (layout_digest is None and self._group_needs_custom_layout(grp))
            else (self.layout_digest if layout_digest is None else layout_digest)
        )
        digests = (
            prefix_digests[:n_full]
            if (prefix_digests is not None and len(prefix_digests) >= n_full)
            else compute_prefix_token_digests(token_ids, self.chunk_tokens, max_chunks=n_full)
        )
        ch_fn = (
            (lambda _idx, c=channel: c)
            if channel is not None
            else (lambda idx, g=grp: self._chunk_channel_for_group(idx, g))
        )
        return derive_chunk_keys_hex_batch(
            model_digest=self.model_digest,
            layout_digest=eff_layout_digest,
            layer_group_id=layer_group_id,
            prefix_digests=digests,
            chunk_tokens=self.chunk_tokens,
            cache_salt=cache_salt,
            channel_for_index=ch_fn,
            preferred_codec=self.preferred_codec,
            calib_digest=self.calib_digest,
        )

    def _pp_stage_range(self, pp_rank: int) -> Tuple[int, int]:
        """Return [start, end) layer range matching vLLM's `vllm.distributed.utils.get_pp_indices`."""
        if self.pp_size <= 1:
            return 0, self.n_layers
        if _HAS_VLLM:
            try:
                from vllm.distributed.utils import get_pp_indices

                start, end = get_pp_indices(self.n_layers, pp_rank, self.pp_size)
                return int(start), int(end)
            except Exception:
                pass
        # Exact standalone mirror of vLLM's get_pp_indices / get_default_pp_partition.
        partition_env = os.environ.get("VLLM_PP_LAYER_PARTITION")
        if partition_env is not None and partition_env.strip():
            partitions = [int(p.strip()) for p in partition_env.split(",")]
            if len(partitions) != self.pp_size:
                raise ValueError(
                    f"VLLM_PP_LAYER_PARTITION length {len(partitions)} != pp_size={self.pp_size}"
                )
            if sum(partitions) != self.n_layers:
                raise ValueError(
                    f"VLLM_PP_LAYER_PARTITION sum {sum(partitions)} != n_layers={self.n_layers}"
                )
            if any(p < 0 for p in partitions):
                raise ValueError(f"Negative layer count in VLLM_PP_LAYER_PARTITION={partition_env!r}")
        else:
            partitions = [self.n_layers // self.pp_size] * self.pp_size
            for i in range(2, (self.n_layers % self.pp_size) + 2):
                partitions[-i] += 1
        start = sum(partitions[:pp_rank])
        return start, start + partitions[pp_rank]

    def _stage_layer_ids_for_group(
        self,
        layer_ids: Sequence[int],
        *,
        is_primary: bool = False,
    ) -> Dict[int, List[int]]:
        """Partition layer_ids by PP stage ownership so stage `p` only probes layers owned by stage `p`.

        When explicit `pp_stage_probe_layers` is configured on the primary group, it overrides the
        per-stage primary probe layer. Otherwise, when explicit `self._attn_groups` exist, stages
        with zero layers in this group receive an empty list rather than inventing a synthetic layer.
        """
        if self.pp_size <= 1:
            return {0: list(layer_ids)}
        out: Dict[int, List[int]] = {}
        for p in range(self.pp_size):
            if is_primary and self._pp_stage_probe_layers is not None:
                out[p] = [self._pp_stage_probe_layers[p]]
                continue
            start, end = self._pp_stage_range(p)
            owned = [lid for lid in layer_ids if start <= (lid % 10000) < end]
            if not owned and is_primary and not self._attn_groups and start < end:
                owned = [start]
            out[p] = owned
        return out

    def _build_probe_keys_all_ranks(
        self,
        token_ids: Sequence[int],
        cache_salt: bytes,
        stage_layer_ids: Dict[int, List[int]],
        max_chunks: int,
        *,
        channel: Optional[str] = None,
        grp: Optional[AttnGroupSpec] = None,
        prefix_digests: Optional[List[bytes]] = None,
        use_hex: Optional[bool] = None,
    ) -> Tuple[List[Any], int, int]:
        """Build flat probe keys across all required `(pp_rank, tp_rank, layer_id)` tuples."""
        n_chunks = min(len(token_ids) // self.chunk_tokens, max_chunks)
        if n_chunks <= 0:
            return [], 0, 0
        digests = (
            prefix_digests
            if (prefix_digests is not None and len(prefix_digests) >= n_chunks)
            else compute_prefix_token_digests(token_ids, self.chunk_tokens, max_chunks=n_chunks)
        )
        hex_mode = self._use_hex_wire_keys() if use_hex is None else use_hex
        flat_keys: List[Any] = []
        n_series = 0
        custom_grp = self._group_needs_custom_layout(grp)
        for pp_r, tp_r, ld in self._probe_rank_specs:
            eff_ld = (
                self._layout_digest_for_rank(tp_r, pp_r, grp=grp)
                if custom_grp
                else ld
            )
            lids = stage_layer_ids.get(pp_r, [])
            for lid in lids:
                keys: Sequence[Any] = (
                    self._chunk_keys_hex_for_request(
                        token_ids,
                        cache_salt=cache_salt,
                        layer_group_id=lid,
                        channel=channel,
                        max_chunks=n_chunks,
                        grp=grp,
                        layout_digest=eff_ld,
                        prefix_digests=digests,
                    )
                    if hex_mode
                    else self._chunk_keys_for_request(
                        token_ids,
                        cache_salt=cache_salt,
                        layer_group_id=lid,
                        channel=channel,
                        max_chunks=n_chunks,
                        grp=grp,
                        layout_digest=eff_ld,
                        prefix_digests=digests,
                    )
                )
                flat_keys.extend(keys)
                n_series += 1
        return flat_keys, n_series, n_chunks

    def _batch_exists_layers_all_ranks(
        self,
        token_ids: Sequence[int],
        cache_salt: bytes,
        stage_layer_ids: Dict[int, List[int]],
        max_chunks: int,
        *,
        channel: Optional[str] = None,
        grp: Optional[AttnGroupSpec] = None,
        prefix_digests: Optional[List[bytes]] = None,
    ) -> List[bool]:
        """Probe chunk availability across all required (pp_rank, tp_rank, layer_id) tuples in one RPC."""
        flat_keys, n_series, n_chunks = self._build_probe_keys_all_ranks(
            token_ids,
            cache_salt=cache_salt,
            stage_layer_ids=stage_layer_ids,
            max_chunks=max_chunks,
            channel=channel,
            grp=grp,
            prefix_digests=prefix_digests,
        )
        if n_chunks <= 0:
            return []
        if n_series == 0:
            return [True] * n_chunks
        flat_present = self.client.batch_exists(flat_keys)
        return [
            all(flat_present[s * n_chunks + c] for s in range(n_series))
            for c in range(n_chunks)
        ]

    def locate_prefix(
        self,
        token_ids: Sequence[int],
        cache_salt: bytes = b"",
    ) -> List[Dict[str, Any]]:
        """Query per-node prefix affinity across local + configured peer daemons."""
        keys: Sequence[Any] = (
            self._chunk_keys_hex_for_request(
                token_ids,
                cache_salt=cache_salt,
                layer_group_id=self._probe_layer_id,
                grp=self._probe_group,
            )
            if self._use_hex_wire_keys()
            else self._chunk_keys_for_request(
                token_ids,
                cache_salt=cache_salt,
                layer_group_id=self._probe_layer_id,
                grp=self._probe_group,
            )
        )
        if not keys:
            return []
        return self.client.locate(keys)

    # ------------------------------------------------------------------
    # Scheduler-side vLLM V1 hooks
    # ------------------------------------------------------------------
    def _group_probe_layer_ids(self, grp: AttnGroupSpec) -> List[int]:
        """Return deduplicated owner layer IDs to probe for `grp` (skipping shared-KV alias layers)."""
        if self._registered_kv_caches:
            owners = [ln for ln, _ in self._iter_group_layers(grp)]
            if owners:
                return sorted({self._attn_layer_id(ln, grp) for ln in owners})
        return sorted({self._attn_layer_id(ln, grp) for ln in grp.layer_names})

    def _is_memory_only_retention(self) -> bool:
        return getattr(self.client, "retention_mode", "standard") == "memory_only"

    def get_num_new_matched_tokens(
        self,
        request: Any,
        num_computed_tokens: int,
        cache_salt: Optional[bytes] = None,
    ) -> Tuple[int, bool]:
        """Probes `shardiokv-daemon` for longest contiguous cached prefix under `cache_salt`."""
        req_id = None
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

        if self._is_memory_only_retention() and not salt:
            if req_id is not None:
                self._requests_skip_store.add(str(req_id))
            return 0, False

        local_tokens = int(num_computed_tokens)
        if local_tokens < 0:
            local_tokens = 0
        # If the local GPU prefix cache ended mid-chunk, skip external loading rather than
        # overwriting shared local prefix blocks or misaligning chunk boundaries.
        if local_tokens % self.chunk_tokens != 0:
            return 0, False
        local_chunks = local_tokens // self.chunk_tokens

        max_chunks = max_usable_tokens // self.chunk_tokens
        if max_chunks <= local_chunks:
            return 0, False

        # Compute chained SHA-256 prefix digests ONCE for all groups, layers, and ranks (O(N)).
        req_prefix_digests = compute_prefix_token_digests(
            token_ids, self.chunk_tokens, max_chunks=max_chunks
        )

        # 1. Probe ALL full-attention (non-SWA) groups across all owned layers & all TP/PP ranks
        #    in ONE combined `batch_exists` RPC (hex keys when supported).
        full_groups = [g for g in self._attn_groups if g.sliding_window is None and g.layer_names]
        use_hex = self._use_hex_wire_keys()
        try:
            if full_groups:
                full_keys: List[Any] = []
                full_series = 0
                for fg in full_groups:
                    fg_lids = self._group_probe_layer_ids(fg)
                    stage_map = self._stage_layer_ids_for_group(
                        fg_lids, is_primary=(fg is self._primary_attn_group)
                    )
                    fk, ns, _ = self._build_probe_keys_all_ranks(
                        token_ids,
                        cache_salt=salt,
                        stage_layer_ids=stage_map,
                        max_chunks=max_chunks,
                        grp=fg,
                        prefix_digests=req_prefix_digests,
                        use_hex=use_hex,
                    )
                    full_keys.extend(fk)
                    full_series += ns
                if full_series == 0:
                    present = [True] * max_chunks
                else:
                    flat_p = self.client.batch_exists(full_keys)
                    present = [
                        all(flat_p[s * max_chunks + c] for s in range(full_series))
                        for c in range(max_chunks)
                    ]
            else:
                stage_map = self._stage_layer_ids_for_group(
                    [self._probe_layer_id], is_primary=True
                )
                present = self._batch_exists_layers_all_ranks(
                    token_ids,
                    cache_salt=salt,
                    stage_layer_ids=stage_map,
                    max_chunks=max_chunks,
                    grp=self._probe_group,
                    prefix_digests=req_prefix_digests,
                )
        except Exception as exc:
            if self._standalone:
                raise
            self._warn_fail_open("get_num_new_matched_tokens", exc)
            return 0, False

        # Only chunks at or after `local_chunks` need to be present externally; leading
        # chunks already covered by an aligned local GPU prefix cache are locally satisfied.
        attn_matched = local_chunks
        for hit in present[local_chunks:]:
            if hit:
                attn_matched += 1
            else:
                break

        # 2. Pre-fetch presence across EVERY layer of EVERY SWA, recurrent (GDN/Mamba/PLE),
        # and indexer group in ONE combined `batch_exists` RPC, then intersect ALL group
        # constraints simultaneously at each candidate boundary `c` from `attn_matched` down to 1.
        matched_chunks = attn_matched
        if attn_matched > 0:
            try:
                hybrid_keys: List[Any] = []
                # Each entry: (kind, meta, start_idx, n_series)
                hybrid_slices: List[Tuple[str, Any, int, int]] = []
                for swa_grp in self._attn_groups:
                    if swa_grp.sliding_window is None or not swa_grp.layer_names:
                        continue
                    swa_lids = self._group_probe_layer_ids(swa_grp)
                    swa_stage_map = self._stage_layer_ids_for_group(swa_lids)
                    sk, ns, _ = self._build_probe_keys_all_ranks(
                        token_ids,
                        cache_salt=salt,
                        stage_layer_ids=swa_stage_map,
                        max_chunks=attn_matched,
                        grp=swa_grp,
                        prefix_digests=req_prefix_digests,
                        use_hex=use_hex,
                    )
                    win_chunks = max(1, math.ceil(swa_grp.sliding_window / self.chunk_tokens))
                    sink_chunks = (
                        math.ceil(swa_grp.sink_len / self.chunk_tokens)
                        if swa_grp.sink_len > 0
                        else 0
                    )
                    hybrid_slices.append(
                        (
                            "swa",
                            (win_chunks, sink_chunks, int(swa_grp.sliding_window), int(swa_grp.sink_len)),
                            len(hybrid_keys),
                            ns,
                        )
                    )
                    hybrid_keys.extend(sk)

                for _m_gid, _m_bs, m_lnames in self._mamba_groups:
                    if not m_lnames:
                        continue
                    m_lids = sorted({self._recurrent_layer_id(ln) for ln in m_lnames})
                    m_stage_map = self._stage_layer_ids_for_group(m_lids)
                    mk, ns, _ = self._build_probe_keys_all_ranks(
                        token_ids,
                        cache_salt=salt,
                        stage_layer_ids=m_stage_map,
                        channel="RecurrentState",
                        max_chunks=attn_matched,
                        prefix_digests=req_prefix_digests,
                        use_hex=use_hex,
                    )
                    hybrid_slices.append(("mamba", None, len(hybrid_keys), ns))
                    hybrid_keys.extend(mk)

                if self._indexer_layer_names:
                    idx_lids = sorted({10000 + self._layer_id(ln) for ln in self._indexer_layer_names})
                    idx_stage_map = self._stage_layer_ids_for_group(idx_lids)
                    ik, ns, _ = self._build_probe_keys_all_ranks(
                        token_ids,
                        cache_salt=salt,
                        stage_layer_ids=idx_stage_map,
                        channel="RecurrentState",
                        max_chunks=attn_matched,
                        prefix_digests=req_prefix_digests,
                        use_hex=use_hex,
                    )
                    hybrid_slices.append(("indexer", None, len(hybrid_keys), ns))
                    hybrid_keys.extend(ik)

                swa_constraints: List[Tuple[int, int, int, int, List[bool]]] = []
                mamba_constraints: List[List[bool]] = []
                indexer_present: Optional[List[bool]] = None
                if hybrid_slices:
                    flat_hp = self.client.batch_exists(hybrid_keys) if hybrid_keys else []
                    for kind, meta_val, base_i, ns in hybrid_slices:
                        if ns == 0:
                            vec = [True] * attn_matched
                        else:
                            vec = [
                                all(flat_hp[base_i + s * attn_matched + c] for s in range(ns))
                                for c in range(attn_matched)
                            ]
                        if kind == "swa":
                            win_c, sink_c, sw_toks, sink_toks = meta_val
                            swa_constraints.append(
                                (int(win_c), int(sink_c), int(sw_toks), int(sink_toks), vec)
                            )
                        elif kind == "mamba":
                            mamba_constraints.append(vec)
                        elif kind == "indexer":
                            indexer_present = vec
            except Exception as exc:
                if self._standalone:
                    raise
                self._warn_fail_open("get_num_new_matched_tokens(hybrid)", exc)
                return 0, False

            if swa_constraints or mamba_constraints or indexer_present is not None:
                best_c = 0
                ct = self.chunk_tokens
                for c in range(attn_matched, local_chunks, -1):
                    if indexer_present is not None and not all(indexer_present[local_chunks:c]):
                        continue
                    if any(not mp[c - 1] for mp in mamba_constraints):
                        continue
                    swa_ok = True
                    prefix_toks = c * ct
                    for win_c, sink_c, sw_toks, sink_toks, sp in swa_constraints:
                        # Evicted SWA token range is [evict_start, evict_end). Whenever eviction
                        # splits a chunk that must be restored externally (>= local_chunks) at
                        # either the sink boundary or the trailing window boundary, the worker
                        # skips chunks containing null blocks; fail closed before advertising a hit.
                        evict_start = sink_toks
                        evict_end = prefix_toks - sw_toks
                        if evict_end > evict_start:
                            if (evict_start % ct) != 0 and (evict_start // ct) >= local_chunks:
                                swa_ok = False
                                break
                            if (evict_end % ct) != 0 and (evict_end // ct) >= local_chunks:
                                swa_ok = False
                                break
                        # Only chunks >= local_chunks require external restore; leading chunks
                        # already covered by an aligned local prefix are locally satisfied.
                        ext_win_start = max(local_chunks, c - win_c)
                        if not all(sp[ext_win_start:c]):
                            swa_ok = False
                            break
                        if sink_c > 0 and local_chunks < min(c, sink_c):
                            if not all(sp[local_chunks : min(c, sink_c)]):
                                swa_ok = False
                                break
                    if not swa_ok:
                        continue
                    best_c = c
                    break
                matched_chunks = best_c

        matched_tokens = matched_chunks * self.chunk_tokens
        new_matched = max(0, matched_tokens - local_tokens)
        ext_chunks = new_matched // self.chunk_tokens
        if not isinstance(request, (list, tuple)):
            req_id = getattr(request, "request_id", None)
            if req_id is not None:
                if ext_chunks > 0:
                    self._req_load_ranges[req_id] = (local_chunks, matched_chunks, salt)
                    self._bound_tracking_map(self._req_load_ranges)
                else:
                    self._req_load_ranges.pop(req_id, None)
                    if matched_chunks >= max_chunks and local_tokens > 0:
                        # Already present in both local GPU prefix cache and shardiokv-daemon; skip redundant re-save.
                        self._requests_skip_store.add(req_id)
                self._bound_tracking_map(self._req_salts)

        is_async_load = bool(ext_chunks > 0 and self._is_multi_group)
        if os.environ.get("SHARDIOKV_DEBUG"):
            print(
                f"[SHARDIOKV_DBG match] len={len(token_ids)} chunk_tok={self.chunk_tokens} "
                f"probe_lid={self._probe_layer_id} local_chunks={local_chunks} "
                f"attn_matched={attn_matched}/{len(present)} matched_chunks={matched_chunks} "
                f"new_matched={new_matched} async={is_async_load}",
                flush=True,
            )
        return new_matched, is_async_load

    def _clear_req_state(self, req_id: str) -> None:
        """Release all per-request scheduler tracking entries on finish, abort, or preemption."""
        self._req_salts.pop(req_id, None)
        self._req_load_ranges.pop(req_id, None)
        self._requests_need_load.pop(req_id, None)
        self._requests_skip_store.discard(req_id)
        self._async_pending_loads.pop(req_id, None)
        self._async_loaded_chunks.pop(req_id, None)
        self._inflight_prefill_reqs.pop(req_id, None)

    def _bound_tracking_map(self, mapping: Dict[str, Any]) -> None:
        while len(mapping) > self._max_tracked_reqs:
            oldest = next(iter(mapping))
            mapping.pop(oldest, None)

    def request_finished(
        self,
        request: Any,
        block_ids: List[int],
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Release per-request scheduler tracking state when a request finishes or aborts."""
        _ = block_ids
        req_id = getattr(request, "request_id", None)
        if req_id is not None:
            self._clear_req_state(str(req_id))
        return False, None

    def request_finished_all_groups(
        self,
        request: Any,
        block_ids: Tuple[List[int], ...],
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """SupportsHMA hook: saves dispatch before returning from wait_for_save()."""
        _ = block_ids
        req_id = getattr(request, "request_id", None)
        if req_id is not None:
            self._clear_req_state(str(req_id))
        return False, None

    def update_state_after_alloc(
        self,
        request: Any,
        blocks: Any,
        num_external_tokens: int,
    ) -> None:
        req_id = getattr(request, "request_id", str(request))
        recorded = self._req_load_ranges.pop(req_id, None)
        if num_external_tokens <= 0:
            return
        ext_chunks = num_external_tokens // self.chunk_tokens
        if ext_chunks <= 0:
            return
        if recorded is not None:
            load_start_chunk, recorded_end, salt = recorded
            load_end_chunk = min(recorded_end, load_start_chunk + ext_chunks)
        else:
            local_tok = int(getattr(request, "num_computed_tokens", 0) or 0)
            load_start_chunk = local_tok // self.chunk_tokens if (local_tok % self.chunk_tokens == 0) else 0
            load_end_chunk = load_start_chunk + ext_chunks
            salt = self._extract_salt(request)
        if load_end_chunk <= load_start_chunk:
            return
        if self._is_multi_group:
            raw_blocks = blocks.get_block_ids() if hasattr(blocks, "get_block_ids") else blocks
            group_block_ids = [list(g) for g in raw_blocks]
            token_ids = list(getattr(request, "prompt_token_ids", None) or [])
            self._async_pending_loads[req_id] = VllmReqTransfer(
                req_id=req_id,
                token_ids=token_ids,
                group_block_ids=group_block_ids,
                cache_salt=salt,
                load_start_chunk=load_start_chunk,
                load_chunks=load_end_chunk,
                store_start_chunk=load_end_chunk,
                total_chunks=load_end_chunk,
                is_async_load=True,
            )
            self._async_loaded_chunks[req_id] = (load_end_chunk, salt)
        else:
            self._requests_need_load[req_id] = (load_start_chunk, load_end_chunk, salt)

    def build_connector_meta(
        self,
        scheduler_output: Any = None,
    ) -> ShardioKVConnectorMetadata:
        meta = ShardioKVConnectorMetadata()
        # Emit pending async multi-group loads (WAITING_FOR_REMOTE_KVS) first.
        if self._async_pending_loads:
            for tr in self._async_pending_loads.values():
                meta.requests.append(tr)
            self._async_pending_loads.clear()
        if scheduler_output is None:
            return meta

        # Reclaim per-request tracking for finished requests, and drop stale in-flight
        # prefill state for preempted requests. If a preempted request resumes in the same
        # scheduling step (`req_id` in both `preempted_req_ids` and `scheduled_new_reqs`),
        # preserve its freshly populated admission state (`_requests_need_load`, `_req_salts`,
        # `_async_loaded_chunks`) from this step's `get_num_new_matched_tokens`/`update_state_after_alloc`.
        new_req_ids = {str(nr.req_id) for nr in scheduler_output.scheduled_new_reqs}
        for done_id in getattr(scheduler_output, "finished_req_ids", None) or ():
            self._clear_req_state(str(done_id))
        for preempt_id in getattr(scheduler_output, "preempted_req_ids", None) or ():
            pid = str(preempt_id)
            if pid in new_req_ids:
                self._inflight_prefill_reqs.pop(pid, None)
            else:
                self._clear_req_state(pid)

        num_sched_map = getattr(scheduler_output, "num_scheduled_tokens", None)
        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        boundary_offloads = getattr(block_state, "boundary_state_offloads", None) or {}
        mamba_prefill_ckpts = getattr(scheduler_output, "mamba_prefill_checkpoints", None) or {}
        mamba_gids = {m_gid for m_gid, _, _ in self._mamba_groups}

        def _collect_mamba_ckpts(
            rid: str,
            max_prompt_chunks: int,
            computed_before_step: Optional[int] = None,
            min_ci: int = 0,
        ) -> List[Tuple[int, int, int]]:
            """Collect newly computed detached Mamba/GDN boundary checkpoints from vLLM 0.36+."""
            if not mamba_gids or max_prompt_chunks <= 0:
                return []
            out: List[Tuple[int, int, int]] = []
            seen: set[Tuple[int, int]] = set()
            for gid, blk_id, boundary_tok in boundary_offloads.get(rid, ()) or ():
                if (
                    gid not in mamba_gids
                    or blk_id == 0
                    or boundary_tok <= 0
                    or (boundary_tok % self.chunk_tokens != 0)
                ):
                    continue
                ci = (boundary_tok // self.chunk_tokens) - 1
                if min_ci <= ci < max_prompt_chunks and (gid, ci) not in seen:
                    seen.add((gid, ci))
                    out.append((int(gid), ci, int(blk_id)))
            if computed_before_step is not None and mamba_prefill_ckpts:
                for gid, req_map in mamba_prefill_ckpts.items():
                    if gid not in mamba_gids or rid not in req_map:
                        continue
                    q_off, blk_id = req_map[rid]
                    boundary_tok = int(computed_before_step) + int(q_off)
                    if (
                        blk_id == 0
                        or boundary_tok <= 0
                        or (boundary_tok % self.chunk_tokens != 0)
                    ):
                        continue
                    ci = (boundary_tok // self.chunk_tokens) - 1
                    if min_ci <= ci < max_prompt_chunks and (gid, ci) not in seen:
                        seen.add((gid, ci))
                        out.append((int(gid), ci, int(blk_id)))
            return out

        for new_req in scheduler_output.scheduled_new_reqs:
            token_ids = list(new_req.prompt_token_ids or [])
            group_block_ids = [list(g) for g in new_req.block_ids]
            req_id = new_req.req_id
            attn_cap = (
                len(group_block_ids[self._attn_group_id]) // self._chunk_blocks
                if self._attn_group_id < len(group_block_ids)
                else 0
            )
            total_prompt_chunks = len(token_ids) // self.chunk_tokens
            has_step_sched = isinstance(num_sched_map, dict) and req_id in num_sched_map
            step_sched_tok = int(num_sched_map[req_id]) if has_step_sched else len(token_ids)

            if req_id in self._async_loaded_chunks:
                loaded_end, salt = self._async_loaded_chunks.pop(req_id)
                self._req_salts.pop(req_id, None)
                self._requests_skip_store.discard(req_id)
                computed_tok = int(
                    getattr(new_req, "num_computed_tokens", loaded_end * self.chunk_tokens) or 0
                )
                step_end_tok = (
                    min(len(token_ids), computed_tok + step_sched_tok)
                    if has_step_sched
                    else len(token_ids)
                )
                step_end_chunk = min(step_end_tok // self.chunk_tokens, total_prompt_chunks, attn_cap)
                # If async load failed and vLLM reset num_computed_tokens to 0 (or local prefix),
                # re-save from computed_tok // chunk_tokens instead of skipping loaded_end.
                store_start = min(loaded_end, computed_tok // self.chunk_tokens, step_end_chunk)
                m_ckpts = _collect_mamba_ckpts(
                    req_id, total_prompt_chunks, computed_tok, min_ci=store_start
                )
                if step_end_chunk > store_start or m_ckpts:
                    meta.requests.append(
                        VllmReqTransfer(
                            req_id=req_id,
                            token_ids=token_ids,
                            group_block_ids=group_block_ids,
                            cache_salt=salt,
                            load_start_chunk=0,
                            load_chunks=0,
                            store_start_chunk=store_start,
                            total_chunks=step_end_chunk,
                            is_async_load=False,
                            mamba_checkpoint_saves=m_ckpts,
                        )
                    )
                if step_end_chunk < total_prompt_chunks:
                    self._inflight_prefill_reqs[req_id] = _InflightPrefillReq(
                        req_id=req_id,
                        token_ids=token_ids,
                        group_block_ids=[list(g) for g in group_block_ids],
                        cache_salt=salt,
                        saved_end_chunk=max(store_start, step_end_chunk),
                        total_prompt_chunks=total_prompt_chunks,
                    )
                    self._bound_tracking_map(self._inflight_prefill_reqs)
                else:
                    self._inflight_prefill_reqs.pop(req_id, None)
            elif req_id in self._requests_need_load:
                load_start, load_end, salt = self._requests_need_load.pop(req_id)
                self._req_salts.pop(req_id, None)
                self._requests_skip_store.discard(req_id)
                load_end = min(load_end, attn_cap)
                computed_before = max(
                    int(getattr(new_req, "num_computed_tokens", 0) or 0),
                    load_end * self.chunk_tokens,
                )
                step_end_tok = (
                    min(len(token_ids), computed_before + step_sched_tok)
                    if has_step_sched
                    else len(token_ids)
                )
                step_end_chunk = max(
                    load_end,
                    min(step_end_tok // self.chunk_tokens, total_prompt_chunks, attn_cap),
                )
                m_ckpts = _collect_mamba_ckpts(
                    req_id, total_prompt_chunks, computed_before, min_ci=load_end
                )
                if load_end > load_start or step_end_chunk > load_end or m_ckpts:
                    meta.requests.append(
                        VllmReqTransfer(
                            req_id=req_id,
                            token_ids=token_ids,
                            group_block_ids=group_block_ids,
                            cache_salt=salt,
                            load_start_chunk=min(load_start, load_end),
                            load_chunks=load_end,
                            store_start_chunk=load_end,
                            total_chunks=step_end_chunk,
                            is_async_load=False,
                            mamba_checkpoint_saves=m_ckpts,
                        )
                    )
                if step_end_chunk < total_prompt_chunks:
                    self._inflight_prefill_reqs[req_id] = _InflightPrefillReq(
                        req_id=req_id,
                        token_ids=token_ids,
                        group_block_ids=[list(g) for g in group_block_ids],
                        cache_salt=salt,
                        saved_end_chunk=step_end_chunk,
                        total_prompt_chunks=total_prompt_chunks,
                    )
                    self._bound_tracking_map(self._inflight_prefill_reqs)
                else:
                    self._inflight_prefill_reqs.pop(req_id, None)
            else:
                if req_id in self._req_salts:
                    salt = self._req_salts.pop(req_id)
                elif hasattr(new_req, "cache_salt"):
                    salt = self._extract_salt(new_req)
                else:
                    # Fail closed on tenant isolation: vLLM's NewRequestData omits cache_salt,
                    # so never store under a default b"" salt when request salt is unknown.
                    self._requests_skip_store.discard(req_id)
                    self._inflight_prefill_reqs.pop(req_id, None)
                    continue
                if req_id in self._requests_skip_store or (
                    self._is_memory_only_retention() and not salt
                ):
                    self._requests_skip_store.discard(req_id)
                    self._inflight_prefill_reqs.pop(req_id, None)
                    continue
                computed_before = int(getattr(new_req, "num_computed_tokens", 0) or 0)
                step_end_tok = (
                    min(len(token_ids), computed_before + step_sched_tok)
                    if has_step_sched
                    else len(token_ids)
                )
                step_end_chunk = min(step_end_tok // self.chunk_tokens, total_prompt_chunks, attn_cap)
                m_ckpts = _collect_mamba_ckpts(
                    req_id, total_prompt_chunks, computed_before, min_ci=0
                )
                if step_end_chunk > 0 or m_ckpts:
                    meta.requests.append(
                        VllmReqTransfer(
                            req_id=req_id,
                            token_ids=token_ids,
                            group_block_ids=group_block_ids,
                            cache_salt=salt,
                            load_start_chunk=0,
                            load_chunks=0,
                            store_start_chunk=0,
                            total_chunks=step_end_chunk,
                            is_async_load=False,
                            mamba_checkpoint_saves=m_ckpts,
                        )
                    )
                if step_end_chunk < total_prompt_chunks:
                    self._inflight_prefill_reqs[req_id] = _InflightPrefillReq(
                        req_id=req_id,
                        token_ids=token_ids,
                        group_block_ids=[list(g) for g in group_block_ids],
                        cache_salt=salt,
                        saved_end_chunk=step_end_chunk,
                        total_prompt_chunks=total_prompt_chunks,
                    )
                    self._bound_tracking_map(self._inflight_prefill_reqs)
                else:
                    self._inflight_prefill_reqs.pop(req_id, None)

        # Continue saving subsequent chunked-prefill / PP>=2 microbatch steps for in-flight prompts.
        cached_reqs = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached_reqs is not None and self._inflight_prefill_reqs:
            cached_ids = getattr(cached_reqs, "req_ids", None) or ()
            new_blocks_list = getattr(cached_reqs, "new_block_ids", None) or ()
            num_comp_list = getattr(cached_reqs, "num_computed_tokens", None) or ()
            for idx, req_id in enumerate(cached_ids):
                st = self._inflight_prefill_reqs.get(req_id)
                if st is None:
                    continue
                comp_before = int(num_comp_list[idx]) if idx < len(num_comp_list) else 0
                if idx < len(new_blocks_list) and new_blocks_list[idx] is not None:
                    incoming = new_blocks_list[idx]
                    while len(st.group_block_ids) < len(incoming):
                        st.group_block_ids.append([])
                    for gid, added in enumerate(incoming):
                        if added:
                            st.group_block_ids[gid].extend(added)
                step_sched = (
                    int(num_sched_map.get(req_id, 0))
                    if isinstance(num_sched_map, dict)
                    else 0
                )
                attn_cap = (
                    len(st.group_block_ids[self._attn_group_id]) // self._chunk_blocks
                    if self._attn_group_id < len(st.group_block_ids)
                    else 0
                )
                step_end_tok = min(len(st.token_ids), comp_before + step_sched)
                step_end_chunk = min(
                    step_end_tok // self.chunk_tokens,
                    st.total_prompt_chunks,
                    attn_cap,
                )
                m_ckpts = _collect_mamba_ckpts(
                    req_id, st.total_prompt_chunks, comp_before, min_ci=st.saved_end_chunk
                )
                if step_end_chunk > st.saved_end_chunk or m_ckpts:
                    meta.requests.append(
                        VllmReqTransfer(
                            req_id=req_id,
                            token_ids=st.token_ids,
                            group_block_ids=[list(g) for g in st.group_block_ids],
                            cache_salt=st.cache_salt,
                            load_start_chunk=0,
                            load_chunks=0,
                            store_start_chunk=st.saved_end_chunk,
                            total_chunks=step_end_chunk,
                            is_async_load=False,
                            mamba_checkpoint_saves=m_ckpts,
                        )
                    )
                    if step_end_chunk > st.saved_end_chunk:
                        st.saved_end_chunk = step_end_chunk
                if st.saved_end_chunk >= st.total_prompt_chunks:
                    self._inflight_prefill_reqs.pop(req_id, None)

        self._requests_need_load.clear()
        return meta

    # ------------------------------------------------------------------
    # Worker-side tensor packing (BF16 K-then-V + lossless raw FP8/NVFP4/MLA)
    # ------------------------------------------------------------------
    def _pack_tensor_k_then_v(
        self,
        kv_t: Any,
        n_chunks: int,
        cb: int,
        grp: Optional[AttnGroupSpec] = None,
        kv_axis: Optional[int] = None,
    ) -> Any:
        """Pack [n_chunks * cb, ...] tensor (GPU or CPU) into flat contiguous uint8 [2, H, cb, N, D]."""
        if kv_t.ndim == 4:
            _, dim1, dim2, c = kv_t.shape
            d = c // 2
            if self._is_4d_hnd_layout(tuple(kv_t.shape), grp=grp):
                t = kv_t.reshape(n_chunks, cb, dim1, dim2, 2, d).permute(0, 4, 2, 1, 3, 5).contiguous()
            else:
                t = kv_t.reshape(n_chunks, cb, dim1, dim2, 2, d).permute(0, 4, 3, 1, 2, 5).contiguous()
            return t.view(torch.uint8).reshape(-1)
        if kv_t.ndim == 5:
            eff_kv_axis = kv_axis if kv_axis is not None else (0 if kv_t.shape[0] == 2 else 1)
            if eff_kv_axis == 0 and kv_t.shape[0] == 2:
                _, _, n, h, d = kv_t.shape
                t = kv_t.reshape(2, n_chunks, cb, n, h, d).permute(1, 0, 4, 2, 3, 5).contiguous()
                return t.view(torch.uint8).reshape(-1)
            if eff_kv_axis == 1 and kv_t.shape[1] == 2:
                _, _, n, h, d = kv_t.shape
                t = kv_t.reshape(n_chunks, cb, 2, n, h, d).permute(0, 2, 4, 1, 3, 5).contiguous()
                return t.view(torch.uint8).reshape(-1)
        raise ValueError(f"Unsupported attention KV cache tensor shape: {tuple(kv_t.shape)}")

    def _unpack_tensor_k_then_v(
        self,
        flat_u8: Any,
        n_chunks: int,
        cb: int,
        layer_shape: Tuple[int, ...],
        dtype: Any,
        grp: Optional[AttnGroupSpec] = None,
    ) -> Any:
        """Unpack flat contiguous uint8 tensor (GPU or CPU) back into vLLM layer block layout."""
        if len(layer_shape) == 4:
            _, dim1, dim2, c = layer_shape
            d = c // 2
            if self._is_4d_hnd_layout(layer_shape, grp=grp):
                h, n = dim1, dim2
                t = flat_u8.view(dtype).reshape(n_chunks, 2, h, cb, n, d)
                return t.permute(0, 3, 2, 4, 1, 5).reshape(n_chunks * cb, h, n, c).contiguous()
            n, h = dim1, dim2
            t = flat_u8.view(dtype).reshape(n_chunks, 2, h, cb, n, d)
            return t.permute(0, 3, 4, 2, 1, 5).reshape(n_chunks * cb, n, h, c).contiguous()
        if len(layer_shape) == 5 and layer_shape[0] == 2:
            _, _, n, h, d = layer_shape
            t = flat_u8.view(dtype).reshape(n_chunks, 2, h, cb, n, d)
            return t.permute(1, 0, 3, 4, 2, 5).reshape(2, n_chunks * cb, n, h, d).contiguous()
        if len(layer_shape) == 5 and layer_shape[1] == 2:
            _, _, n, h, d = layer_shape
            t = flat_u8.view(dtype).reshape(n_chunks, 2, h, cb, n, d)
            return t.permute(0, 3, 1, 4, 2, 5).reshape(n_chunks * cb, 2, n, h, d).contiguous()
        raise ValueError(f"Unsupported attention KV cache tensor shape: {layer_shape}")

    @staticmethod
    def _pack_tensor_raw(
        kv_t: Any,
        n_chunks: int,
        cb: int,
        kv_axis: Optional[int] = None,
        *,
        k_ratio: int = 1,
        is_hnd: bool = False,
    ) -> Any:
        """Bit-exact manager-block-normalized tensor packing (GPU or CPU) into flat uint8.

        When kernel block splitting (`k_ratio > 1`) subdivides each manager block into `k_ratio`
        contiguous kernel blocks, 4D HND `[B*r, H, kbs, C]` and 5D axis-1 `[B*r, 2, kbs, H, D]`
        are normalized to manager-block order (`[B, H, r*kbs, C]` / `[B, 2, r*kbs, H, D]`) so
        split and unsplit workers produce identical wire bytes under the same layout fingerprint.
        """
        eff_kv_axis = kv_axis if kv_axis is not None else (0 if (kv_t.ndim == 5 and kv_t.shape[0] == 2) else 1)
        if kv_t.ndim == 5 and eff_kv_axis == 0 and kv_t.shape[0] == 2:
            _, _, n, h, d = kv_t.shape
            t = kv_t.reshape(2, n_chunks, cb, n, h, d).permute(1, 0, 2, 3, 4, 5).contiguous()
            return t.view(torch.uint8).reshape(-1)
        if k_ratio > 1 and (cb % k_ratio == 0):
            mgr_cb = cb // k_ratio
            if kv_t.ndim == 5 and eff_kv_axis == 1 and kv_t.shape[1] == 2:
                _, _, n, h, d = kv_t.shape
                t = (
                    kv_t.reshape(n_chunks, mgr_cb, k_ratio, 2, n, h, d)
                    .permute(0, 1, 3, 2, 4, 5, 6)
                    .contiguous()
                )
                return t.view(torch.uint8).reshape(-1)
            if kv_t.ndim == 4 and is_hnd:
                _, h, n, c = kv_t.shape
                t = (
                    kv_t.reshape(n_chunks, mgr_cb, k_ratio, h, n, c)
                    .permute(0, 1, 3, 2, 4, 5)
                    .contiguous()
                )
                return t.view(torch.uint8).reshape(-1)
        return kv_t.contiguous().view(torch.uint8).reshape(-1)

    @staticmethod
    def _unpack_tensor_raw(
        flat_u8: Any,
        n_chunks: int,
        cb: int,
        layer_shape: Tuple[int, ...],
        dtype: Any,
        *,
        k_ratio: int = 1,
        is_hnd: bool = False,
    ) -> Any:
        if len(layer_shape) == 5 and layer_shape[0] == 2:
            _, _, n, h, d = layer_shape
            t = flat_u8.view(dtype).reshape(n_chunks, 2, cb, n, h, d)
            return t.permute(1, 0, 2, 3, 4, 5).reshape(2, n_chunks * cb, n, h, d).contiguous()
        if k_ratio > 1 and (cb % k_ratio == 0):
            mgr_cb = cb // k_ratio
            if len(layer_shape) == 5 and layer_shape[1] == 2:
                _, _, n, h, d = layer_shape
                t = flat_u8.view(dtype).reshape(n_chunks, mgr_cb, 2, k_ratio, n, h, d)
                return (
                    t.permute(0, 1, 3, 2, 4, 5, 6)
                    .reshape(n_chunks * cb, 2, n, h, d)
                    .contiguous()
                )
            if len(layer_shape) == 4 and is_hnd:
                _, h, n, c = layer_shape
                t = flat_u8.view(dtype).reshape(n_chunks, mgr_cb, h, k_ratio, n, c)
                return (
                    t.permute(0, 1, 3, 2, 4, 5)
                    .reshape(n_chunks * cb, h, n, c)
                    .contiguous()
                )
        return flat_u8.view(dtype).reshape((n_chunks * cb,) + tuple(layer_shape[1:])).contiguous()

    def _get_gpu_load_staging(self, nbytes: int, device: Any, bank: int = 0) -> Any:
        banks = getattr(self, "_gpu_load_staging_banks", None)
        if banks is None:
            banks = {}
            self._gpu_load_staging_banks = banks
        buf = banks.get(bank)
        if buf is None or buf.device != device or buf.numel() < nbytes:
            buf = torch.empty((nbytes,), dtype=torch.uint8, device=device)
            banks[bank] = buf
            if bank == 0:
                self._gpu_load_staging = buf
        return buf[:nbytes]

    def _pack_chunks_k_then_v(
        self, kv_all_cpu: Any, n_chunks: int, cb: int, grp: Optional[AttnGroupSpec] = None
    ) -> List[bytes]:
        """Pack [n_chunks * cb, ...] CPU tensor into per-chunk [2, H, cb, N, D] byte slabs."""
        arr = self._pack_tensor_k_then_v(kv_all_cpu, n_chunks, cb, grp=grp).reshape(n_chunks, -1).numpy()
        return [arr[i].tobytes() for i in range(n_chunks)]

    def _unpack_chunks_k_then_v(
        self,
        raw_joined: bytes,
        n_chunks: int,
        cb: int,
        layer_shape: Tuple[int, ...],
        dtype: Any,
        grp: Optional[AttnGroupSpec] = None,
    ) -> Any:
        flat_u8 = torch.frombuffer(bytearray(raw_joined), dtype=torch.uint8)
        return self._unpack_tensor_k_then_v(flat_u8, n_chunks, cb, layer_shape, dtype, grp=grp)

    @staticmethod
    def _pack_chunks_raw(kv_all_cpu: Any, n_chunks: int, cb: int) -> List[bytes]:
        """Bit-exact layout-agnostic packing for FP8, NVFP4, 3D MLA, or heterogeneous lossless groups."""
        arr = ShardioKVConnector._pack_tensor_raw(kv_all_cpu, n_chunks, cb).reshape(n_chunks, -1).numpy()
        return [arr[i].tobytes() for i in range(n_chunks)]

    @staticmethod
    def _unpack_chunks_raw(
        raw_joined: bytes, n_chunks: int, cb: int, layer_shape: Tuple[int, ...], dtype: Any
    ) -> Any:
        flat_u8 = torch.frombuffer(bytearray(raw_joined), dtype=torch.uint8)
        return ShardioKVConnector._unpack_tensor_raw(flat_u8, n_chunks, cb, layer_shape, dtype)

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

    def _iter_group_layers(self, grp: AttnGroupSpec) -> List[Tuple[str, Any]]:
        """Yield unique (layer_name, kv_tensor) pairs for `grp`, deduplicating shared-KV aliases."""
        seen_tensor_ids: set[int] = set()
        out: List[Tuple[str, Any]] = []
        for lname in grp.layer_names:
            t = self._registered_kv_caches.get(lname)
            if t is None:
                continue
            tid = id(t)
            if tid in seen_tensor_ids:
                continue
            seen_tensor_ids.add(tid)
            out.append((lname, t))
        return out

    def _iter_fallback_attention_layers(self, forward_context: Any) -> List[Tuple[str, Any]]:
        out: List[Tuple[str, Any]] = []
        if forward_context is None or not hasattr(forward_context, "no_compile_layers"):
            return out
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
        if not self._standalone and self._pool is None and self._registered_kv_caches:
            # vLLM sleep/wake (torch-memory-saver) calls unregister_kv_caches() on sleep
            # and resumes GPU KV allocations in-place on wake without re-invoking register_kv_caches().
            self.register_kv_caches(self._registered_kv_caches)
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
        if not metadata.requests or not any(
            req.load_chunks > req.load_start_chunk for req in metadata.requests
        ):
            return
        self._drain_active_layer_load()
        self._drain_async_saves()

        # Build group list (fallback to single primary group if kv_cache_groups was empty).
        active_groups = self._attn_groups
        if not active_groups:
            fallback_layers = self._iter_fallback_attention_layers(forward_context)
            fallback_grp = AttnGroupSpec(
                group_id=self._attn_group_id,
                block_size=self._attn_block_size,
                layer_names=[ln for ln, _ in fallback_layers],
                kv_dtype=self.dtype,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                slot_bytes=self.slot_bytes,
                pool_id=self._pool_id,
                pool=self._pool,
                chunk_blocks=self._chunk_blocks,
                use_compressed=(self.dtype == "bf16"),
                use_canonical_ktv=(self.dtype == "bf16"),
                io_registered=False,
            )
            self._configure_group_banks(fallback_grp)
            for ln, t in fallback_layers:
                self._registered_kv_caches.setdefault(ln, t)
            active_groups = [fallback_grp]

        io_exec = getattr(self, "_io_executor", None)
        io_cli = getattr(self, "_io_client", None)
        copy_stream = getattr(self, "_copy_stream", None)
        has_saves_this_step = any(
            r.total_chunks > r.store_start_chunk for r in metadata.requests
        )

        use_hex = self._use_hex_wire_keys()
        for req in metadata.requests:
            if req.load_chunks <= req.load_start_chunk:
                continue

            try:
                prefix_digests = self._get_prefix_digests(
                    req.token_ids, max_chunks=req.load_chunks, req=req
                )
                salt_list = list(req.cache_salt)
                md_wire: Any = self.model_digest.hex() if use_hex else list(self.model_digest)

                # 1. Load ALL attention groups (full-attention, SWA, FP8/NVFP4, MLA) for
                # chunks [load_start_chunk, load_chunks), never overwriting local prefix blocks.
                for grp in active_groups:
                    if grp.pool is None or grp.group_id >= len(req.group_block_ids):
                        continue
                    grp_blocks = req.group_block_ids[grp.group_id]
                    cb = grp.chunk_blocks
                    k_ratio = max(1, grp.kernel_blocks_per_block)
                    eff_cb = cb * k_ratio
                    num_banks = max(1, grp.num_banks) if grp.bank_slot_stride > 0 else 1
                    bank_chunks = grp.bank_chunks if grp.bank_slot_stride > 0 else max(1, grp.pool.num_slots // cb)
                    bank_slot_stride = grp.bank_slot_stride if grp.bank_slot_stride > 0 else (bank_chunks * cb)
                    if len(grp.bank_load_events) < num_banks:
                        grp.bank_load_events = [None] * num_banks
                    # Filter to chunks whose allocated GPU block IDs are all non-null (critical for SWA!).
                    valid_cis: List[int] = []
                    for ci in range(req.load_start_chunk, req.load_chunks):
                        end_b = (ci + 1) * cb
                        if end_b > len(grp_blocks):
                            break
                        blk_slice = grp_blocks[ci * cb : end_b]
                        if all(b != 0 for b in blk_slice):
                            valid_cis.append(ci)
                    if not valid_cis:
                        continue

                    group_layers = self._iter_group_layers(grp)
                    if not group_layers:
                        continue

                    # Prebuild per-batch destination block indices on the target device once per group.
                    sample_dev = getattr(group_layers[0][1], "device", None)
                    is_cuda_layer = getattr(sample_dev, "type", "") == "cuda"
                    use_gpu_fp8 = self._can_use_gpu_fp8_dequant(grp, is_cuda_layer)
                    fp8_d = grp.head_dim if grp.head_dim > 0 else self.head_dim
                    fp8_n_vecs = (cb * grp.slot_bytes) // (2 * fp8_d) if use_gpu_fp8 else 0
                    fp8m_bytes = (10 + fp8_n_vecs * (2 + fp8_d)) if use_gpu_fp8 else 0

                    # Each batch_spec: (batch_cis, raw_cis, fp8_cis, blk_idx_t, raw_blk_idx_t, fp8_blk_idx_t)
                    # When GPU FP8M dequant is active, compact chunks occupy ~51% of raw slot bytes,
                    # so pack greedily against `bank_slot_stride` to halve per-layer launch count.
                    chunk_groups: List[Tuple[List[int], List[int], List[int]]] = []
                    if use_gpu_fp8 and grp.slot_bytes > 0:
                        cur_all: List[int] = []
                        cur_raw: List[int] = []
                        cur_fp8: List[int] = []
                        for ci in valid_cis:
                            is_fp8 = self._chunk_channel_for_group(ci, grp) == "AttentionKv"
                            next_raw_n = len(cur_raw) + (0 if is_fp8 else 1)
                            next_fp8_n = len(cur_fp8) + (1 if is_fp8 else 0)
                            next_slots = next_raw_n * cb + (
                                math.ceil((next_fp8_n * fp8m_bytes) / grp.slot_bytes) if next_fp8_n else 0
                            )
                            if cur_all and next_slots > bank_slot_stride:
                                chunk_groups.append((cur_all, cur_raw, cur_fp8))
                                cur_all = []
                                cur_raw = []
                                cur_fp8 = []
                            cur_all.append(ci)
                            if is_fp8:
                                cur_fp8.append(ci)
                            else:
                                cur_raw.append(ci)
                        if cur_all:
                            chunk_groups.append((cur_all, cur_raw, cur_fp8))
                    else:
                        for start_i in range(0, len(valid_cis), bank_chunks):
                            batch_cis = valid_cis[start_i : start_i + bank_chunks]
                            chunk_groups.append((batch_cis, batch_cis, []))

                    batch_specs: List[Tuple[List[int], List[int], List[int], Any, Any, Any]] = []
                    for batch_cis, raw_cis, fp8_cis in chunk_groups:
                        dst_blocks = self._expand_kernel_block_ids(
                            [b for ci in batch_cis for b in grp_blocks[ci * cb : (ci + 1) * cb]],
                            k_ratio,
                        )
                        raw_blocks = self._expand_kernel_block_ids(
                            [b for ci in raw_cis for b in grp_blocks[ci * cb : (ci + 1) * cb]],
                            k_ratio,
                        )
                        fp8_blocks = self._expand_kernel_block_ids(
                            [b for ci in fp8_cis for b in grp_blocks[ci * cb : (ci + 1) * cb]],
                            k_ratio,
                        )
                        if torch is not None and sample_dev is not None:
                            with gpu_sync_allowed():
                                blk_idx_t = torch.tensor(dst_blocks, dtype=torch.long, device=sample_dev)
                                raw_blk_idx_t = (
                                    blk_idx_t
                                    if not fp8_blocks
                                    else (
                                        torch.tensor(raw_blocks, dtype=torch.long, device=sample_dev)
                                        if raw_blocks
                                        else None
                                    )
                                )
                                fp8_blk_idx_t = (
                                    blk_idx_t
                                    if (fp8_blocks and not raw_blocks)
                                    else (
                                        torch.tensor(fp8_blocks, dtype=torch.long, device=sample_dev)
                                        if fp8_blocks
                                        else None
                                    )
                                )
                        else:
                            blk_idx_t = None
                            raw_blk_idx_t = None
                            fp8_blk_idx_t = None
                        batch_specs.append((batch_cis, raw_cis, fp8_cis, blk_idx_t, raw_blk_idx_t, fp8_blk_idx_t))

                    # Flatten (layer, chunk_batch) work items, then pack multiple layers per bank RPC.
                    work_items: List[Tuple[str, Any, int, List[int], List[int], List[int], Any, Any, Any, Sequence[Any]]] = []
                    for layer_name, kv_cache_layer in group_layers:
                        lid = self._attn_layer_id(layer_name, grp)
                        all_keys: Sequence[Any] = (
                            self._chunk_keys_hex_for_request(
                                req.token_ids,
                                cache_salt=req.cache_salt,
                                layer_group_id=lid,
                                max_chunks=req.load_chunks,
                                grp=grp,
                                prefix_digests=prefix_digests,
                            )
                            if use_hex
                            else self._chunk_keys_for_request(
                                req.token_ids,
                                cache_salt=req.cache_salt,
                                layer_group_id=lid,
                                max_chunks=req.load_chunks,
                                grp=grp,
                                prefix_digests=prefix_digests,
                            )
                        )
                        for batch_cis, raw_cis, fp8_cis, blk_idx_t, raw_blk_idx_t, fp8_blk_idx_t in batch_specs:
                            work_items.append(
                                (
                                    layer_name,
                                    kv_cache_layer,
                                    lid,
                                    batch_cis,
                                    raw_cis,
                                    fp8_cis,
                                    blk_idx_t,
                                    raw_blk_idx_t,
                                    fp8_blk_idx_t,
                                    all_keys,
                                )
                            )

                    can_pipeline = (
                        is_cuda_layer
                        and num_banks >= 2
                        and grp.io_registered
                        and isinstance(grp.pool, MemfdPool)
                        and io_exec is not None
                        and io_cli is not None
                        and len(work_items) > 1
                    )
                    want_layer_overlap = (
                        not self._standalone
                        and can_pipeline
                        and copy_stream is not None
                        and not req.is_async_load
                        and not self._is_multi_group
                        and not has_saves_this_step
                        and len(metadata.requests) == 1
                        and len(active_groups) == 1
                        and not self._mamba_groups
                        and not self._indexer_layer_names
                        and self._layer_overlap_enabled
                        and forward_context is not None
                    )

                    # Pack consecutive layers into one bank RPC (up to 4 layers per bank; batch 0
                    # holds 1 layer under layer-wise overlap so layer 0 starts GPU compute immediately).
                    bank_batches: List[List[Tuple[Any, ...]]] = []
                    cur_batch: List[Tuple[Any, ...]] = []
                    cur_slots_used = 0
                    for wi in work_items:
                        _ln, _kv, _lid, batch_cis, raw_cis, fp8_cis, _bi, _rbi, _fbi, _ak = wi
                        if use_gpu_fp8:
                            fp8_slots = math.ceil((len(fp8_cis) * fp8m_bytes) / max(1, grp.slot_bytes)) if fp8_cis else 0
                            slots_need = len(raw_cis) * cb + fp8_slots
                        else:
                            slots_need = len(batch_cis) * cb
                        max_layers = 1 if (want_layer_overlap and not bank_batches) else 4
                        if cur_batch and (
                            cur_slots_used + slots_need > bank_slot_stride
                            or len(cur_batch) >= max_layers
                        ):
                            bank_batches.append(cur_batch)
                            cur_batch = []
                            cur_slots_used = 0
                        cur_batch.append(wi)
                        cur_slots_used += slots_need
                    if cur_batch:
                        bank_batches.append(cur_batch)

                    def _prepare_bank_batch(
                        batch_items: List[Tuple[Any, ...]], bank_slot_off: int
                    ) -> Tuple[List[Dict[str, Any]], List[Tuple[str, Any, int, int, Any, Any, int, int]]]:
                        """Build one multi-layer `start_load` transfer list + per-layer scatter descriptors."""
                        trs: List[Dict[str, Any]] = []
                        scatter_plan: List[Tuple[str, Any, int, int, Any, Any, int, int]] = []
                        ct = self.chunk_tokens
                        pid = grp.pool_id
                        sb = grp.slot_bytes
                        cur_slot = bank_slot_off
                        for (
                            layer_name,
                            kv_cache_layer,
                            lid,
                            batch_cis,
                            raw_cis,
                            fp8_cis,
                            blk_idx_t,
                            raw_blk_idx_t,
                            fp8_blk_idx_t,
                            all_keys,
                        ) in batch_items:
                            raw_byte_off = cur_slot * sb
                            for bi, ci in enumerate(raw_cis):
                                s0 = cur_slot + bi * cb
                                spec: Dict[str, Any] = {
                                    "key": all_keys[ci],
                                    "channel": self._chunk_channel_for_group(ci, grp),
                                    "pool_id": pid,
                                    "slot_ids": list(range(s0, s0 + cb)),
                                    "layer_group_id": lid,
                                    "rope_offset": ci * ct,
                                    "model_digest": md_wire,
                                }
                                if salt_list:
                                    spec["cache_salt"] = salt_list
                                trs.append(spec)
                            cur_slot += len(raw_cis) * cb

                            fp8_byte_off = cur_slot * sb
                            if fp8_cis:
                                fp8_cursor = fp8_byte_off
                                for bi, ci in enumerate(fp8_cis):
                                    # slot_ids carry expected uncompressed chunk size (cb * slot_bytes)
                                    # while raw_fp8_dst_offset packs compact FP8M bytes contiguously.
                                    s0 = cur_slot
                                    spec = {
                                        "key": all_keys[ci],
                                        "channel": "AttentionKv",
                                        "pool_id": pid,
                                        "slot_ids": list(range(s0, s0 + cb)),
                                        "layer_group_id": lid,
                                        "rope_offset": ci * ct,
                                        "model_digest": md_wire,
                                        "raw_fp8_dst_offset": fp8_cursor,
                                    }
                                    if salt_list:
                                        spec["cache_salt"] = salt_list
                                    trs.append(spec)
                                    fp8_cursor += fp8m_bytes
                                cur_slot += math.ceil((fp8_cursor - fp8_byte_off) / max(1, sb))

                            scatter_plan.append(
                                (
                                    layer_name,
                                    kv_cache_layer,
                                    len(raw_cis),
                                    len(fp8_cis),
                                    raw_blk_idx_t if use_gpu_fp8 else blk_idx_t,
                                    fp8_blk_idx_t,
                                    raw_byte_off,
                                    fp8_byte_off,
                                )
                            )
                        return trs, scatter_plan

                    def _scatter_layer_from_bank(
                        kv_cache_layer: Any,
                        raw_n: int,
                        fp8_n: int,
                        raw_blk_idx_t: Any,
                        fp8_blk_idx_t: Any,
                        raw_byte_off: int,
                        fp8_byte_off: int,
                        bank_idx: int,
                        target_stream: Optional[Any] = None,
                    ) -> Optional[Any]:
                        pool_u8 = grp.pool.as_torch_u8()
                        with gpu_sync_allowed():
                            if is_cuda_layer and isinstance(grp.pool, CudaIpcPool):
                                total_bytes = raw_n * cb * grp.slot_bytes
                                gpu_u8 = pool_u8[raw_byte_off : raw_byte_off + total_bytes]
                                kv_gpu = (
                                    self._unpack_tensor_k_then_v(
                                        gpu_u8, raw_n, eff_cb, tuple(kv_cache_layer.shape), kv_cache_layer.dtype, grp=grp
                                    )
                                    if grp.use_canonical_ktv
                                    else self._unpack_tensor_raw(
                                        gpu_u8,
                                        raw_n,
                                        eff_cb,
                                        tuple(kv_cache_layer.shape),
                                        kv_cache_layer.dtype,
                                        k_ratio=k_ratio,
                                        is_hnd=(kv_cache_layer.ndim == 4 and self._is_4d_hnd_layout(tuple(kv_cache_layer.shape), grp=grp)),
                                    )
                                )
                                if kv_cache_layer.ndim == 5 and kv_cache_layer.shape[0] == 2:
                                    kv_cache_layer[:, raw_blk_idx_t] = kv_gpu
                                else:
                                    kv_cache_layer[raw_blk_idx_t] = kv_gpu
                                return self._record_dma_fence_or_sync(
                                    target_stream or torch.cuda.current_stream(kv_cache_layer.device),
                                    kv_cache_layer.device,
                                )
                            if is_cuda_layer:
                                st = target_stream or torch.cuda.current_stream(kv_cache_layer.device)
                                if raw_n > 0:
                                    raw_bytes = raw_n * cb * grp.slot_bytes
                                    gpu_u8 = self._get_gpu_load_staging(
                                        raw_bytes, kv_cache_layer.device, bank=bank_idx
                                    )
                                    if target_stream is not None:
                                        gpu_u8.record_stream(target_stream)
                                    gpu_u8.copy_(pool_u8[raw_byte_off : raw_byte_off + raw_bytes], non_blocking=True)
                                    kv_gpu = (
                                        self._unpack_tensor_k_then_v(
                                            gpu_u8, raw_n, eff_cb, tuple(kv_cache_layer.shape), kv_cache_layer.dtype, grp=grp
                                        )
                                        if grp.use_canonical_ktv
                                        else self._unpack_tensor_raw(
                                            gpu_u8,
                                            raw_n,
                                            eff_cb,
                                            tuple(kv_cache_layer.shape),
                                            kv_cache_layer.dtype,
                                            k_ratio=k_ratio,
                                            is_hnd=(kv_cache_layer.ndim == 4 and self._is_4d_hnd_layout(tuple(kv_cache_layer.shape), grp=grp)),
                                        )
                                    )
                                    if kv_cache_layer.ndim == 5 and kv_cache_layer.shape[0] == 2:
                                        kv_cache_layer[:, raw_blk_idx_t] = kv_gpu
                                    else:
                                        kv_cache_layer[raw_blk_idx_t] = kv_gpu
                                if fp8_n > 0:
                                    # Compact FP8M H2D (~50% PCIe bytes) + pure-PyTorch GPU dequant!
                                    compact_bytes = fp8_n * fp8m_bytes
                                    gpu_fp8_u8 = self._get_gpu_load_staging(
                                        compact_bytes, kv_cache_layer.device, bank=bank_idx
                                    )
                                    if target_stream is not None:
                                        gpu_fp8_u8.record_stream(target_stream)
                                    gpu_fp8_u8.copy_(
                                        pool_u8[fp8_byte_off : fp8_byte_off + compact_bytes],
                                        non_blocking=True,
                                    )
                                    bf16_u8 = self._dequant_fp8m_gpu(gpu_fp8_u8, fp8_n, fp8_n_vecs, fp8_d)
                                    kv_gpu = self._unpack_tensor_k_then_v(
                                        bf16_u8, fp8_n, eff_cb, tuple(kv_cache_layer.shape), kv_cache_layer.dtype, grp=grp
                                    )
                                    if kv_cache_layer.ndim == 5 and kv_cache_layer.shape[0] == 2:
                                        kv_cache_layer[:, fp8_blk_idx_t] = kv_gpu
                                    else:
                                        kv_cache_layer[fp8_blk_idx_t] = kv_gpu
                                return self._record_dma_fence_or_sync(st, kv_cache_layer.device)
                            # CPU tensor fallback (zero bytearray/bytes copy via memfd tensor view).
                            total_bytes = raw_n * cb * grp.slot_bytes
                            host_u8 = pool_u8[raw_byte_off : raw_byte_off + total_bytes]
                            kv_cpu = (
                                self._unpack_tensor_k_then_v(
                                    host_u8, raw_n, eff_cb, tuple(kv_cache_layer.shape), kv_cache_layer.dtype, grp=grp
                                )
                                if grp.use_canonical_ktv
                                else self._unpack_tensor_raw(
                                    host_u8,
                                    raw_n,
                                    eff_cb,
                                    tuple(kv_cache_layer.shape),
                                    kv_cache_layer.dtype,
                                    k_ratio=k_ratio,
                                    is_hnd=(kv_cache_layer.ndim == 4 and self._is_4d_hnd_layout(tuple(kv_cache_layer.shape), grp=grp)),
                                )
                            )
                            if kv_cache_layer.ndim == 5 and kv_cache_layer.shape[0] == 2:
                                kv_cache_layer[:, raw_blk_idx_t] = kv_cpu
                            else:
                                kv_cache_layer[raw_blk_idx_t] = kv_cpu
                            return None

                    if want_layer_overlap and len(bank_batches) > 1:
                        # 3-way hardware overlap:
                        #   1) Rust daemon decodes/copies bank (b+1) on Rayon threads
                        #   2) CUDA copy_stream H2D DMAs + GPU-dequants + scatters bank b
                        #   3) vLLM main stream executes forward kernels on layers 0..L-1
                        # Each layer waits on its own CUDA event inside `wait_for_layer_load()`.
                        layer_names_ordered = [ln for ln, _ in group_layers]
                        ready_map = {ln: threading.Event() for ln in layer_names_ordered}
                        cuda_ev_map: Dict[str, Any] = {}
                        devices_map = {ln: sample_dev for ln in layer_names_ordered}
                        # Track how many chunk-batches belong to each layer (normally 1).
                        layer_remaining: Dict[str, int] = {}
                        for wi in work_items:
                            layer_remaining[wi[0]] = layer_remaining.get(wi[0], 0) + 1

                        # Perform all CUDA stream setup BEFORE publishing `_layer_ready_events`
                        # so a setup failure can never leave unsignaled events that deadlock waiters.
                        with gpu_sync_allowed():
                            start_ev = torch.cuda.Event()
                            start_ev.record(torch.cuda.current_stream(sample_dev))
                            copy_stream.wait_event(start_ev)
                            for _bc, _rc, _fc, bi_t, rbi_t, fbi_t in batch_specs:
                                if bi_t is not None:
                                    bi_t.record_stream(copy_stream)
                                if rbi_t is not None and rbi_t is not bi_t:
                                    rbi_t.record_stream(copy_stream)
                                if fbi_t is not None and fbi_t is not bi_t:
                                    fbi_t.record_stream(copy_stream)

                        # Capture request/group state for background worker thread.
                        _req_id = req.req_id
                        _req_start_b = req.load_start_chunk * cb
                        _req_end_b = req.load_chunks * cb
                        _req_blocks = list(grp_blocks[_req_start_b:_req_end_b])
                        _batches = bank_batches
                        _ready_map = dict(ready_map)
                        _all_ready_events = list(ready_map.values())
                        _cuda_ev_map = cuda_ev_map
                        _dev = sample_dev
                        _cstream = copy_stream
                        _grp = grp

                        def _bg_load_layers() -> None:
                            enqueued_any_gpu = False
                            try:
                                with torch.inference_mode(), torch.cuda.device(_dev):
                                    for bi_idx, batch_items in enumerate(_batches):
                                        bank = bi_idx % num_banks
                                        prev_ev = _grp.bank_load_events[bank]
                                        if prev_ev is not None:
                                            prev_ev.synchronize()
                                            _grp.bank_load_events[bank] = None
                                        slot_off = bank * bank_slot_stride
                                        trs, scatter_plan = _prepare_bank_batch(batch_items, slot_off)
                                        io_cli.start_load(_req_id, trs)
                                        batch_enqueued = False
                                        with torch.cuda.stream(_cstream):
                                            try:
                                                for (
                                                    lname,
                                                    kv_layer,
                                                    raw_n,
                                                    fp8_n,
                                                    r_idx,
                                                    f_idx,
                                                    r_off,
                                                    f_off,
                                                ) in scatter_plan:
                                                    batch_enqueued = True
                                                    enqueued_any_gpu = True
                                                    ev = _scatter_layer_from_bank(
                                                        kv_layer,
                                                        raw_n,
                                                        fp8_n,
                                                        r_idx,
                                                        f_idx,
                                                        r_off,
                                                        f_off,
                                                        bank,
                                                        target_stream=_cstream,
                                                    )
                                                    if ev is not None:
                                                        _grp.bank_load_events[bank] = ev
                                                    layer_remaining[lname] -= 1
                                                    if layer_remaining[lname] <= 0:
                                                        _cuda_ev_map[lname] = ev
                                                        _ready_map[lname].set()
                                            finally:
                                                if batch_enqueued:
                                                    fence = self._record_dma_fence_or_sync(_cstream, _dev)
                                                    _grp.bank_load_events[bank] = fence
                            except Exception as exc:
                                failed_set = getattr(self, "_failed_load_req_ids", None)
                                if failed_set is not None:
                                    failed_set.add(_req_id)
                                for b in _req_blocks:
                                    if b != 0:
                                        self._load_error_block_ids.add(int(b))
                                if enqueued_any_gpu:
                                    with torch.cuda.device(_dev):
                                        err_fence = self._record_dma_fence_or_sync(_cstream, _dev)
                                    if err_fence is not None:
                                        for ln_rem, rem_cnt in layer_remaining.items():
                                            if rem_cnt > 0 and ln_rem not in _cuda_ev_map:
                                                _cuda_ev_map[ln_rem] = err_fence
                                self._warn_fail_open(f"start_load_kv({_req_id}:overlap)", exc)
                            finally:
                                for ev_obj in _all_ready_events:
                                    ev_obj.set()

                        self._layer_ready_events = ready_map
                        self._layer_load_cuda_events = cuda_ev_map
                        self._layer_load_devices = devices_map
                        try:
                            self._active_layer_load_fut = io_exec.submit(_bg_load_layers)
                        except Exception:
                            self._layer_ready_events = {}
                            self._layer_load_cuda_events = {}
                            self._layer_load_devices = {}
                            for ev_obj in _all_ready_events:
                                ev_obj.set()
                            raise
                        # Return immediately; vLLM synchronizes each layer via `wait_for_layer_load`.
                        return

                    if can_pipeline and len(bank_batches) > 1:
                        # Multi-bank pipelining: daemon Rayon decodes batch k+1 into bank (k+1)%num_banks
                        # while GPU DMAs (+ GPU FP8 dequant) & scatters batch k from bank k%num_banks.
                        pending_fut: Optional[Future] = None
                        pending_plan: Optional[List[Tuple[str, Any, int, int, Any, Any, int, int]]] = None
                        try:
                            prev_ev0 = grp.bank_load_events[0]
                            if prev_ev0 is not None:
                                with gpu_sync_allowed():
                                    prev_ev0.synchronize()
                                grp.bank_load_events[0] = None
                            trs0, pending_plan = _prepare_bank_batch(bank_batches[0], 0)
                            pending_fut = io_exec.submit(io_cli.start_load, req.req_id, trs0)
                            for bi_idx in range(len(bank_batches)):
                                bank = bi_idx % num_banks
                                cur_fut = pending_fut
                                cur_plan = pending_plan
                                pending_fut = None
                                pending_plan = None
                                assert cur_fut is not None and cur_plan is not None
                                cur_fut.result()

                                if bi_idx + 1 < len(bank_batches):
                                    next_bank = (bi_idx + 1) % num_banks
                                    prev_ev = grp.bank_load_events[next_bank]
                                    if prev_ev is not None:
                                        with gpu_sync_allowed():
                                            prev_ev.synchronize()
                                        grp.bank_load_events[next_bank] = None
                                    next_trs, pending_plan = _prepare_bank_batch(
                                        bank_batches[bi_idx + 1], next_bank * bank_slot_stride
                                    )
                                    pending_fut = io_exec.submit(io_cli.start_load, req.req_id, next_trs)

                                batch_enqueued = False
                                try:
                                    for (
                                        _lname,
                                        kv_layer,
                                        raw_n,
                                        fp8_n,
                                        r_idx,
                                        f_idx,
                                        r_off,
                                        f_off,
                                    ) in cur_plan:
                                        batch_enqueued = True
                                        ev = _scatter_layer_from_bank(
                                            kv_layer, raw_n, fp8_n, r_idx, f_idx, r_off, f_off, bank
                                        )
                                        if ev is not None:
                                            grp.bank_load_events[bank] = ev
                                finally:
                                    if batch_enqueued and is_cuda_layer:
                                        grp.bank_load_events[bank] = self._record_dma_fence_or_sync(
                                            torch.cuda.current_stream(sample_dev), sample_dev
                                        )
                        finally:
                            if pending_fut is not None:
                                try:
                                    pending_fut.result()
                                except Exception:
                                    pass
                    else:
                        for batch_items in bank_batches:
                            prev_ev = grp.bank_load_events[0]
                            if prev_ev is not None:
                                with gpu_sync_allowed():
                                    prev_ev.synchronize()
                                grp.bank_load_events[0] = None
                            trs, scatter_plan = _prepare_bank_batch(batch_items, 0)
                            self.client.start_load(request_id=req.req_id, transfers=trs)
                            batch_enqueued = False
                            try:
                                for (
                                    _lname,
                                    kv_layer,
                                    raw_n,
                                    fp8_n,
                                    r_idx,
                                    f_idx,
                                    r_off,
                                    f_off,
                                ) in scatter_plan:
                                    batch_enqueued = True
                                    ev = _scatter_layer_from_bank(
                                        kv_layer, raw_n, fp8_n, r_idx, f_idx, r_off, f_off, 0
                                    )
                                    if ev is not None:
                                        grp.bank_load_events[0] = ev
                            finally:
                                if batch_enqueued and is_cuda_layer:
                                    grp.bank_load_events[0] = self._record_dma_fence_or_sync(
                                        torch.cuda.current_stream(sample_dev), sample_dev
                                    )
                            if grp.bank_load_events[0] is not None:
                                # Synchronize before the next iteration overwrites bank 0 slots.
                                with gpu_sync_allowed():
                                    grp.bank_load_events[0].synchronize()
                                grp.bank_load_events[0] = None

                # 2. Load ALL hybrid Mamba/GDN/PLE recurrent state groups 100% LOSSLESS
                #    in batched RPCs (1 RPC per pool capacity batch) with zero-copy pinned memfd DMA!
                if self._mamba_groups and self._mamba_pool is not None:
                    last_ci = req.load_chunks - 1
                    m_prefix_digest = prefix_digests[last_ci]
                    m_cap = max(1, self._mamba_pool.num_slots)
                    m_slot_bytes = self._mamba_slot_bytes
                    m_pool_u8 = self._mamba_pool.as_torch_u8() if torch is not None else None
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
                        if mb_idx + 1 < len(mamba_blocks) and mamba_blocks[mb_idx + 1] != 0:
                            if mamba_blocks[mb_idx + 1] not in dst_blocks:
                                dst_blocks.append(mamba_blocks[mb_idx + 1])
                        if mamba_blocks and mamba_blocks[-1] != 0 and mamba_blocks[-1] not in dst_blocks:
                            dst_blocks.append(mamba_blocks[-1])
                        if os.environ.get("SHARDIOKV_DEBUG") and m_gid == self._mamba_groups[0][0]:
                            print(
                                f"[SHARDIOKV_DBG load_mamba] gid={m_gid} mamba_blocks={mamba_blocks} "
                                f"mb_idx={mb_idx} dst_blocks={dst_blocks}",
                                flush=True,
                            )
                        if not dst_blocks:
                            continue
                        present_layers: List[Tuple[str, Any]] = [
                            (ln, self._registered_kv_caches[ln])
                            for ln in m_lnames
                            if ln in self._registered_kv_caches
                        ]
                        if not present_layers:
                            continue
                        first_t = (
                            present_layers[0][1][0]
                            if isinstance(present_layers[0][1], (list, tuple))
                            else present_layers[0][1]
                        )
                        m_dev = getattr(first_t, "device", None)
                        m_idx_t = (
                            torch.tensor(dst_blocks, dtype=torch.long, device=m_dev)
                            if (torch is not None and m_dev is not None)
                            else None
                        )
                        for b_start in range(0, len(present_layers), m_cap):
                            batch_layers = present_layers[b_start : b_start + m_cap]
                            m_transfers: List[Dict[str, Any]] = []
                            for slot_i, (lname, _lc) in enumerate(batch_layers):
                                lid = self._recurrent_layer_id(lname)
                                m_key: Any = (
                                    derive_chunk_key_hex_from_prefix_digest(
                                        model_digest=self.model_digest,
                                        layout_digest=self.layout_digest,
                                        channel_kind="RecurrentState",
                                        codec_id="Passthrough",
                                        layer_group_id=lid,
                                        prefix_digest=m_prefix_digest,
                                        prefix_token_len=(last_ci + 1) * self.chunk_tokens,
                                        cache_salt=req.cache_salt,
                                        chunk_token_offset=last_ci * self.chunk_tokens,
                                    )
                                    if use_hex
                                    else derive_chunk_key_from_prefix_digest(
                                        model_digest=self.model_digest,
                                        layout_digest=self.layout_digest,
                                        channel_kind="RecurrentState",
                                        codec_id="Passthrough",
                                        layer_group_id=lid,
                                        prefix_digest=m_prefix_digest,
                                        prefix_token_len=(last_ci + 1) * self.chunk_tokens,
                                        cache_salt=req.cache_salt,
                                        chunk_token_offset=last_ci * self.chunk_tokens,
                                    )
                                )
                                m_spec: Dict[str, Any] = {
                                    "key": m_key,
                                    "channel": "RecurrentState",
                                    "pool_id": self._mamba_pool_id,
                                    "slot_ids": [slot_i],
                                    "layer_group_id": lid,
                                    "rope_offset": last_ci * self.chunk_tokens,
                                    "model_digest": md_wire,
                                }
                                if salt_list:
                                    m_spec["cache_salt"] = salt_list
                                m_transfers.append(m_spec)
                            self._drain_mamba_load_event()
                            self.client.start_load(
                                request_id=req.req_id,
                                transfers=m_transfers,
                            )
                            if m_pool_u8 is not None:
                                m_enqueued = False
                                try:
                                    for slot_i, (_lname, layer_cache) in enumerate(batch_layers):
                                        s_off = slot_i * m_slot_bytes
                                        m_enqueued = True
                                        self._unpack_recurrent_single_from_u8(
                                            layer_cache,
                                            dst_blocks,
                                            m_pool_u8[s_off : s_off + m_slot_bytes],
                                            idx_t=m_idx_t,
                                        )
                                finally:
                                    if (
                                        m_enqueued
                                        and m_dev is not None
                                        and getattr(m_dev, "type", "") == "cuda"
                                    ):
                                        self._mamba_load_event = self._record_dma_fence_or_sync(
                                            torch.cuda.current_stream(m_dev), m_dev
                                        )
                            else:
                                for slot_i, (_lname, layer_cache) in enumerate(batch_layers):
                                    raw_block = self._mamba_pool.read_slot(slot_i)
                                    self._unpack_recurrent_blocks(
                                        layer_cache, dst_blocks, [raw_block] * len(dst_blocks)
                                    )

                # 3. Load QSA Indexer compressed_key_cache layers 100% LOSSLESS (zero-copy pinned memfd DMA).
                if self._indexer_layer_names and self._aux_pool is not None:
                    idx_blocks = req.group_block_ids[self._indexer_group_id]
                    cb = self._chunk_blocks
                    aux_cap = max(1, self._aux_pool.num_slots)
                    aux_slot_bytes = self._aux_slot_bytes
                    aux_pool_u8 = self._aux_pool.as_torch_u8() if torch is not None else None
                    for lname in self._indexer_layer_names:
                        layer_cache = self._registered_kv_caches.get(lname)
                        if layer_cache is None:
                            continue
                        lid = 10000 + self._layer_id(lname)
                        idx_keys: Sequence[Any] = (
                            self._chunk_keys_hex_for_request(
                                req.token_ids,
                                cache_salt=req.cache_salt,
                                layer_group_id=lid,
                                channel="RecurrentState",
                                max_chunks=req.load_chunks,
                                prefix_digests=prefix_digests,
                            )
                            if use_hex
                            else self._chunk_keys_for_request(
                                req.token_ids,
                                cache_salt=req.cache_salt,
                                layer_group_id=lid,
                                channel="RecurrentState",
                                max_chunks=req.load_chunks,
                                prefix_digests=prefix_digests,
                            )
                        )
                        for start_ci in range(req.load_start_chunk, len(idx_keys), aux_cap):
                            end_ci = min(len(idx_keys), start_ci + aux_cap)
                            transfers = []
                            dst_b = []
                            for bi, ci in enumerate(range(start_ci, end_ci)):
                                blk_id = idx_blocks[ci * cb]
                                dst_b.append(blk_id)
                                ispec: Dict[str, Any] = {
                                    "key": idx_keys[ci],
                                    "channel": "RecurrentState",
                                    "pool_id": self._aux_pool_id,
                                    "slot_ids": [bi],
                                    "layer_group_id": lid,
                                    "rope_offset": ci * self.chunk_tokens,
                                    "model_digest": md_wire,
                                }
                                if salt_list:
                                    ispec["cache_salt"] = salt_list
                                transfers.append(ispec)
                            self._drain_aux_load_event()
                            self.client.start_load(request_id=req.req_id, transfers=transfers)
                            if aux_pool_u8 is not None:
                                n_tr = len(transfers)
                                first_t = layer_cache[0] if isinstance(layer_cache, (list, tuple)) else layer_cache
                                a_dev = getattr(first_t, "device", None)
                                try:
                                    self._unpack_recurrent_batch_from_u8(
                                        layer_cache,
                                        dst_b,
                                        aux_pool_u8[: n_tr * aux_slot_bytes],
                                        aux_slot_bytes,
                                    )
                                finally:
                                    if a_dev is not None and getattr(a_dev, "type", "") == "cuda":
                                        self._aux_load_event = self._record_dma_fence_or_sync(
                                            torch.cuda.current_stream(a_dev), a_dev
                                        )
                            else:
                                raw_blocks = [self._aux_pool.read_slot(bi) for bi in range(len(transfers))]
                                self._unpack_recurrent_blocks(layer_cache, dst_b, raw_blocks)
            except Exception as exc:
                failed_set = getattr(self, "_failed_load_req_ids", None)
                if failed_set is not None:
                    failed_set.add(req.req_id)
                if req.is_async_load or self._is_multi_group or len(req.group_block_ids) > 1:
                    # Multi-group models MUST report request-level failures via
                    # `KVConnectorTransferResults.failed_recving` (vLLM 0.36.0 raises RuntimeError
                    # if block-level `invalid_block_ids` is non-empty when len(kv_cache_groups) > 1).
                    self._finished_recving.add(req.req_id)
                    self._failed_recving.add(req.req_id)
                elif req.group_block_ids:
                    # Single-group model: report only non-zero destination block IDs for
                    # externally loaded chunks [load_start_chunk, load_chunks), preserving
                    # shared local prefix blocks [0, load_start_chunk).
                    cb = active_groups[0].chunk_blocks if active_groups else self._chunk_blocks
                    start_b = req.load_start_chunk * cb
                    end_b = req.load_chunks * cb
                    for b in req.group_block_ids[0][start_b:end_b]:
                        if b != 0:
                            self._load_error_block_ids.add(int(b))
                self._warn_fail_open(f"start_load_kv({req.req_id})", exc)
                continue

            if req.is_async_load:
                self._finished_recving.add(req.req_id)

            # All attention/recurrent GPU scatters execute on `current_stream`, which hardware-orders
            # strictly before subsequent model forward kernels; per-bank `grp.bank_load_events`
            # guard memfd H2D DMA completion before bank reuse or unregistration without a
            # full-device CPU stall here.

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        """Return and clear async receive completions and multi-group receive failures."""
        _ = finished_req_ids
        self._drain_active_layer_load()
        done = set(self._finished_recving)
        failed = set(self._failed_recving)
        self._finished_recving.clear()
        self._failed_recving.clear()
        return KVConnectorTransferResults(
            finished_sending=set(),
            finished_recving=done,
            failed_recving=failed,
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return and clear GPU block IDs whose external KV load failed (single-group models only).

        Multi-group (hybrid SWA/GDN/Mamba/PLE) models report failures via
        `get_transfer_results().failed_recving` instead, matching vLLM 0.36.0's scheduler contract.
        """
        self._drain_active_layer_load()
        failed = set(self._load_error_block_ids)
        self._load_error_block_ids.clear()
        return failed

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
        ready_ev = self._layer_ready_events.get(layer_name_or_req_id)
        if ready_ev is not None:
            ready_ev.wait()
            cuda_ev = self._layer_load_cuda_events.get(layer_name_or_req_id)
            if isinstance(cuda_ev, _PoisonedDmaFence):
                cuda_ev.synchronize()
            self._layer_load_cuda_events.pop(layer_name_or_req_id, None)
            dev = self._layer_load_devices.pop(layer_name_or_req_id, None)
            if cuda_ev is not None and torch is not None and torch.cuda.is_available():
                with gpu_sync_allowed():
                    torch.cuda.current_stream(dev).wait_event(cuda_ev)
        return None

    def _save_attention_layer(self, layer_name: str, kv_layer: Any, grp: Optional[AttnGroupSpec]) -> None:
        self._drain_active_layer_load()
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ShardioKVConnectorMetadata)
        pool = grp.pool if (grp is not None and grp.pool is not None) else self._pool
        pool_id = grp.pool_id if (grp is not None and grp.pool is not None) else self._pool_id
        if pool is None:
            return
        gid = grp.group_id if grp is not None else self._attn_group_id
        cb = grp.chunk_blocks if grp is not None else self._chunk_blocks
        k_ratio = max(1, grp.kernel_blocks_per_block) if grp is not None else 1
        eff_cb = cb * k_ratio
        slot_bytes = grp.slot_bytes if (grp is not None and grp.slot_bytes > 0) else self.slot_bytes
        use_canonical_ktv = grp.use_canonical_ktv if grp is not None else (self.dtype == "bf16")
        lid = self._attn_layer_id(layer_name, grp)
        num_banks = max(1, grp.num_banks) if (grp is not None and grp.bank_slot_stride > 0) else 1
        bank_chunks = (
            grp.bank_chunks
            if (grp is not None and grp.bank_slot_stride > 0)
            else max(1, pool.num_slots // cb)
        )
        bank_slot_stride = (
            grp.bank_slot_stride if (grp is not None and grp.bank_slot_stride > 0) else (bank_chunks * cb)
        )

        is_cuda_layer = getattr(getattr(kv_layer, "device", None), "type", "") == "cuda"
        io_exec = getattr(self, "_io_executor", None)
        io_cli = getattr(self, "_io_client", None)
        copy_stream = getattr(self, "_copy_stream", None)
        use_async_dma = (
            grp is not None
            and grp.io_registered
            and is_cuda_layer
            and isinstance(pool, MemfdPool)
            and io_exec is not None
            and io_cli is not None
            and copy_stream is not None
        )
        use_hex = self._use_hex_wire_keys()
        md_wire: Any = self.model_digest.hex() if use_hex else list(self.model_digest)
        failed_loads = getattr(self, "_failed_load_req_ids", ())
        ct = self.chunk_tokens

        for req in metadata.requests:
            if req.req_id in failed_loads:
                continue
            if req.total_chunks <= req.store_start_chunk or gid >= len(req.group_block_ids):
                continue

            # Build and cache (batch_cis, blk_idx) once per (req, pool_id) so heterogeneous
            # partitions sharing a block-table `gid` keep independent bank_chunks save plans.
            plan_key = grp.pool_id if grp is not None else gid
            save_plan = req._save_plans.get(plan_key)
            if save_plan is None:
                grp_blocks = req.group_block_ids[gid]
                valid_cis: List[int] = []
                for ci in range(req.store_start_chunk, req.total_chunks):
                    end_b = (ci + 1) * cb
                    if end_b > len(grp_blocks):
                        break
                    blk_slice = grp_blocks[ci * cb : end_b]
                    if all(b != 0 for b in blk_slice):
                        valid_cis.append(ci)
                batch_specs: List[Tuple[List[int], Any]] = []
                for batch_off in range(0, len(valid_cis), bank_chunks):
                    batch_cis = valid_cis[batch_off : batch_off + bank_chunks]
                    batch_blocks = self._expand_kernel_block_ids(
                        [b for ci in batch_cis for b in grp_blocks[ci * cb : (ci + 1) * cb]],
                        k_ratio,
                    )
                    with gpu_sync_allowed():
                        blk_idx_t = torch.tensor(batch_blocks, dtype=torch.long, device=kv_layer.device)
                    batch_specs.append((batch_cis, blk_idx_t))
                save_plan = batch_specs
                req._save_plans[plan_key] = save_plan
            if not save_plan:
                continue

            prefix_digests = self._get_prefix_digests(
                req.token_ids, max_chunks=req.total_chunks, req=req
            )
            all_keys: Sequence[Any] = (
                self._chunk_keys_hex_for_request(
                    req.token_ids,
                    cache_salt=req.cache_salt,
                    layer_group_id=lid,
                    max_chunks=req.total_chunks,
                    grp=grp,
                    prefix_digests=prefix_digests,
                )
                if use_hex
                else self._chunk_keys_for_request(
                    req.token_ids,
                    cache_salt=req.cache_salt,
                    layer_group_id=lid,
                    max_chunks=req.total_chunks,
                    grp=grp,
                    prefix_digests=prefix_digests,
                )
            )
            salt_list = list(req.cache_salt)
            pool_u8 = pool.as_torch_u8()
            # Resolve K/V axis from the un-gathered layer tensor so gathering 2 blocks from an
            # `(num_blocks, 2, B, H, D)` tensor (`shape == (2, 2, ...)`) never swaps K and V!
            kv_axis = (
                0
                if (kv_layer.ndim == 5 and kv_layer.shape[0] == 2)
                else (1 if (kv_layer.ndim == 5 and kv_layer.shape[1] == 2) else None)
            )

            for batch_cis, blk_idx in save_plan:
                batch_n = len(batch_cis)
                nbytes = batch_n * cb * slot_bytes

                if use_async_dma and grp is not None:
                    bank = grp.bank_cursor % num_banks
                    grp.bank_cursor += 1
                    prev_fut = grp.bank_futures[bank]
                    if prev_fut is not None:
                        grp.bank_futures[bank] = None
                        self._collect_save_future(prev_fut, f"save_attention({layer_name})")
                    prev_load_ev = grp.bank_load_events[bank]
                    if prev_load_ev is not None:
                        with gpu_sync_allowed():
                            prev_load_ev.synchronize()
                        grp.bank_load_events[bank] = None
                    slot_off = bank * bank_slot_stride
                    byte_off = slot_off * slot_bytes
                    transfers = []
                    for bi, ci in enumerate(batch_cis):
                        s0 = slot_off + bi * cb
                        tspec: Dict[str, Any] = {
                            "key": all_keys[ci],
                            "channel": self._chunk_channel_for_group(ci, grp),
                            "pool_id": pool_id,
                            "slot_ids": list(range(s0, s0 + cb)),
                            "layer_group_id": lid,
                            "rope_offset": ci * ct,
                            "model_digest": md_wire,
                        }
                        if salt_list:
                            tspec["cache_salt"] = salt_list
                        transfers.append(tspec)
                    # Pack on GPU + async DMA into CUDA-pinned memfd on dedicated copy stream so
                    # vLLM immediately launches the next transformer layer with zero GPU stall!
                    with gpu_sync_allowed():
                        cur_stream = torch.cuda.current_stream(kv_layer.device)
                        copy_stream.wait_stream(cur_stream)
                        with torch.cuda.stream(copy_stream):
                            kv_gpu = kv_layer[:, blk_idx] if kv_axis == 0 else kv_layer[blk_idx]
                            packed_u8 = (
                                self._pack_tensor_k_then_v(kv_gpu, batch_n, eff_cb, grp=grp, kv_axis=kv_axis)
                                if use_canonical_ktv
                                else self._pack_tensor_raw(
                                    kv_gpu,
                                    batch_n,
                                    eff_cb,
                                    kv_axis=kv_axis,
                                    k_ratio=k_ratio,
                                    is_hnd=(kv_gpu.ndim == 4 and self._is_4d_hnd_layout(tuple(kv_gpu.shape), grp=grp)),
                                )
                            )
                            packed_u8.record_stream(copy_stream)
                            pool_u8[byte_off : byte_off + nbytes].copy_(packed_u8, non_blocking=True)
                            copy_ev = torch.cuda.Event()
                            copy_ev.record(copy_stream)

                    def _submit_save(
                        ev: Any = copy_ev, trs: List[Dict[str, Any]] = transfers, keep: Any = packed_u8
                    ) -> int:
                        _ = keep
                        ev.synchronize()
                        return io_cli.start_save(trs)

                    grp.bank_futures[bank] = io_exec.submit(_submit_save)
                else:
                    # Synchronous zero-copy path (CPU tensor, CudaIpcPool, or standalone).
                    if grp is not None and grp.bank_load_events:
                        prev_load_ev = grp.bank_load_events[0]
                        if prev_load_ev is not None:
                            with gpu_sync_allowed():
                                prev_load_ev.synchronize()
                            grp.bank_load_events[0] = None
                    with gpu_sync_allowed():
                        kv_sel = kv_layer[:, blk_idx] if kv_axis == 0 else kv_layer[blk_idx]
                        packed_u8 = (
                            self._pack_tensor_k_then_v(kv_sel, batch_n, eff_cb, grp=grp, kv_axis=kv_axis)
                            if use_canonical_ktv
                            else self._pack_tensor_raw(
                                kv_sel,
                                batch_n,
                                eff_cb,
                                kv_axis=kv_axis,
                                k_ratio=k_ratio,
                                is_hnd=(kv_sel.ndim == 4 and self._is_4d_hnd_layout(tuple(kv_sel.shape), grp=grp)),
                            )
                        )
                        pool_u8[:nbytes].copy_(packed_u8, non_blocking=False)
                        if is_cuda_layer and isinstance(pool, CudaIpcPool):
                            torch.cuda.synchronize(kv_layer.device)
                    transfers = []
                    for bi, ci in enumerate(batch_cis):
                        s0 = bi * cb
                        tspec = {
                            "key": all_keys[ci],
                            "channel": self._chunk_channel_for_group(ci, grp),
                            "pool_id": pool_id,
                            "slot_ids": list(range(s0, s0 + cb)),
                            "layer_group_id": lid,
                            "rope_offset": ci * ct,
                            "model_digest": md_wire,
                        }
                        if salt_list:
                            tspec["cache_salt"] = salt_list
                        transfers.append(tspec)
                    try:
                        op_id = self.client.start_save(transfers)
                        self._active_save_ops.append(op_id)
                    except Exception as exc:
                        self._warn_fail_open(f"save_attention({layer_name})", exc)
                        return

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
        if not self._standalone and self._pool is None and self._registered_kv_caches:
            # vLLM sleep/wake (torch-memory-saver) calls unregister_kv_caches() on sleep
            # and resumes GPU KV allocations in-place on wake without re-invoking register_kv_caches().
            self.register_kv_caches(self._registered_kv_caches)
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
        if self._attn_layer_names and layer_name not in self._layer_to_group:
            return
        self._saved_attn_layers_this_step.add(layer_name)
        grp = self._layer_to_group.get(layer_name, self._primary_attn_group)
        self._save_attention_layer(layer_name, kv_layer, grp)

    def _save_recurrent_layers_if_needed(self) -> None:
        """Save O(1) lossless RecurrentState checkpoint at the final chunk boundary of each request."""
        if self._standalone:
            return
        metadata = self._connector_metadata
        if not isinstance(metadata, ShardioKVConnectorMetadata) or not metadata.requests:
            return

        failed_loads = getattr(self, "_failed_load_req_ids", ())
        if self._mamba_groups and self._mamba_pool is not None:
            mamba_group_map = {m_gid: (m_bs, m_lnames) for m_gid, m_bs, m_lnames in self._mamba_groups}
            for req in metadata.requests:
                if req.req_id in failed_loads:
                    continue
                max_prompt_chunks = len(req.token_ids) // self.chunk_tokens
                targets: List[Tuple[int, int, int]] = []
                seen_targets: set[Tuple[int, int]] = set()
                for m_gid, ci, src_block in getattr(req, "mamba_checkpoint_saves", ()) or ():
                    if (
                        m_gid in mamba_group_map
                        and src_block != 0
                        and 0 <= ci < max_prompt_chunks
                        and (m_gid, ci) not in seen_targets
                    ):
                        seen_targets.add((m_gid, ci))
                        targets.append((m_gid, ci, src_block))

                if req.total_chunks > req.store_start_chunk and req.total_chunks > 0:
                    last_ci = req.total_chunks - 1
                    for m_gid, m_bs, _m_lnames in self._mamba_groups:
                        if (m_gid, last_ci) in seen_targets:
                            continue
                        if m_gid >= len(req.group_block_ids) or m_bs <= 0:
                            continue
                        mamba_blocks = req.group_block_ids[m_gid]
                        mcb = max(1, self.chunk_tokens // m_bs)
                        mb_idx = (last_ci + 1) * mcb - 1
                        if mb_idx >= len(mamba_blocks):
                            continue
                        src_block = mamba_blocks[mb_idx]
                        if os.environ.get("SHARDIOKV_DEBUG") and m_gid == self._mamba_groups[0][0]:
                            print(
                                f"[SHARDIOKV_DBG save_mamba] gid={m_gid} mamba_blocks={mamba_blocks} "
                                f"mb_idx={mb_idx} src_block={src_block}",
                                flush=True,
                            )
                        if src_block == 0:
                            continue
                        seen_targets.add((m_gid, last_ci))
                        targets.append((m_gid, last_ci, src_block))

                if not targets:
                    continue
                max_ci = max(ci + 1 for _, ci, _ in targets)
                prefix_digests = self._get_prefix_digests(
                    req.token_ids, max_chunks=max_ci, req=req
                )
                use_hex = self._use_hex_wire_keys()
                md_wire: Any = self.model_digest.hex() if use_hex else list(self.model_digest)
                salt_list = list(req.cache_salt)
                m_cap = max(1, self._mamba_pool.num_slots)
                m_slot_bytes = self._mamba_slot_bytes
                m_pool_u8 = self._mamba_pool.as_torch_u8() if torch is not None else None
                for m_gid, target_ci, src_block in targets:
                    _m_bs, m_lnames = mamba_group_map[m_gid]
                    m_prefix_digest = prefix_digests[target_ci]
                    if os.environ.get("SHARDIOKV_DEBUG") and m_gid == self._mamba_groups[0][0]:
                        print(
                            f"[SHARDIOKV_DBG save_mamba_ckpt] gid={m_gid} ci={target_ci} "
                            f"tok={(target_ci + 1) * self.chunk_tokens} src_block={src_block}",
                            flush=True,
                        )
                    present_layers: List[Tuple[str, Any]] = [
                        (ln, self._registered_kv_caches[ln])
                        for ln in m_lnames
                        if ln in self._registered_kv_caches
                    ]
                    for b_start in range(0, len(present_layers), m_cap):
                        self._drain_mamba_load_event()
                        batch_layers = present_layers[b_start : b_start + m_cap]
                        m_transfers: List[Dict[str, Any]] = []
                        for slot_i, (lname, layer_cache) in enumerate(batch_layers):
                            lid = self._recurrent_layer_id(lname)
                            m_key: Any = (
                                derive_chunk_key_hex_from_prefix_digest(
                                    model_digest=self.model_digest,
                                    layout_digest=self.layout_digest,
                                    channel_kind="RecurrentState",
                                    codec_id="Passthrough",
                                    layer_group_id=lid,
                                    prefix_digest=m_prefix_digest,
                                    prefix_token_len=(target_ci + 1) * self.chunk_tokens,
                                    cache_salt=req.cache_salt,
                                    chunk_token_offset=target_ci * self.chunk_tokens,
                                )
                                if use_hex
                                else derive_chunk_key_from_prefix_digest(
                                    model_digest=self.model_digest,
                                    layout_digest=self.layout_digest,
                                    channel_kind="RecurrentState",
                                    codec_id="Passthrough",
                                    layer_group_id=lid,
                                    prefix_digest=m_prefix_digest,
                                    prefix_token_len=(target_ci + 1) * self.chunk_tokens,
                                    cache_salt=req.cache_salt,
                                    chunk_token_offset=target_ci * self.chunk_tokens,
                                )
                            )
                            if m_pool_u8 is not None:
                                s_off = slot_i * m_slot_bytes
                                self._pack_recurrent_single_into_u8(
                                    layer_cache,
                                    src_block,
                                    m_pool_u8[s_off : s_off + m_slot_bytes],
                                )
                            else:
                                blob = self._pack_recurrent_blocks(layer_cache, [src_block])[0]
                                if len(blob) < m_slot_bytes:
                                    blob = blob + bytes(m_slot_bytes - len(blob))
                                self._mamba_pool.write_slot(slot_i, blob)
                            mspec: Dict[str, Any] = {
                                "key": m_key,
                                "channel": "RecurrentState",
                                "pool_id": self._mamba_pool_id,
                                "slot_ids": [slot_i],
                                "layer_group_id": lid,
                                "rope_offset": target_ci * self.chunk_tokens,
                                "model_digest": md_wire,
                            }
                            if salt_list:
                                mspec["cache_salt"] = salt_list
                            m_transfers.append(mspec)
                        if m_transfers:
                            op_id = self.client.start_save(m_transfers)
                            self._active_save_ops.append(op_id)

        # Save newly computed delta chunks for QSA Indexer compressed_key_cache layers 100% LOSSLESS.
        if self._indexer_layer_names and self._aux_pool is not None:
            cb = self._chunk_blocks
            aux_cap = max(1, self._aux_pool.num_slots)
            for req in metadata.requests:
                if req.req_id in failed_loads:
                    continue
                if req.total_chunks <= req.store_start_chunk or req.total_chunks <= 0:
                    continue
                idx_blocks = req.group_block_ids[self._indexer_group_id]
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
                        prefix_digests=self._get_prefix_digests(
                            req.token_ids, max_chunks=req.total_chunks, req=req
                        ),
                    )
                    delta_keys = all_keys[delta_start:]
                    src_blocks = [idx_blocks[(delta_start + i) * cb] for i in range(len(delta_keys))]
                    if not src_blocks:
                        continue
                    raw_blocks = self._pack_recurrent_blocks(layer_cache, src_blocks)
                    for start_i in range(0, len(delta_keys), aux_cap):
                        self._drain_aux_load_event()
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
        if self._standalone or not self._attn_groups or not self._registered_kv_caches:
            return
        metadata = self._connector_metadata
        if not isinstance(metadata, ShardioKVConnectorMetadata) or not metadata.requests:
            return
        if not any(req.total_chunks > req.store_start_chunk for req in metadata.requests):
            return
        for grp in self._attn_groups:
            for lname, kv_layer in self._iter_group_layers(grp):
                if lname in self._saved_attn_layers_this_step:
                    continue
                self._save_attention_layer(lname, kv_layer, grp)

    def wait_for_save(self) -> Any:
        self._drain_active_layer_load()
        try:
            self._save_unsaved_attention_layers_if_needed()
            self._saved_attn_layers_this_step.clear()
            self._save_recurrent_layers_if_needed()
        except Exception as exc:
            if self._standalone:
                raise
            self._warn_fail_open("save_aux_layers", exc)
        # Drain all async GPU->pinned-memfd DMA + UDS `StartSave` submissions before returning so
        # every saved chunk is registered in the daemon ahead of any subsequent synchronous
        # `Purge`, `BatchExists`, or `StartLoad` (Rayon compression + arena insert still overlap
        # asynchronously in the daemon while vLLM decodes/streams).
        self._drain_async_saves()
        if hasattr(self, "_failed_load_req_ids"):
            self._failed_load_req_ids.clear()
        total_raw = 0
        total_comp = 0
        if self._standalone:
            for op_id in self._active_save_ops:
                r, c = self.client.wait_save(op_id, timeout_ms=30000)
                total_raw += r
                total_comp += c
            self._active_save_ops.clear()
            return total_raw, total_comp
        self._active_save_ops.clear()
        return None

    def shutdown(self) -> None:
        """vLLM V1 worker teardown hook: drain pending saves/events and close daemon sockets."""
        self.close()

    def close(self) -> None:
        self.unregister_kv_caches()
        io_exec = getattr(self, "_io_executor", None)
        if io_exec is not None:
            try:
                io_exec.shutdown(wait=True)
            except Exception:
                pass
            self._io_executor = None
        io_cli = getattr(self, "_io_client", None)
        if io_cli is not None:
            try:
                io_cli.close()
            except Exception:
                pass
            self._io_client = None
        self.client.close()
