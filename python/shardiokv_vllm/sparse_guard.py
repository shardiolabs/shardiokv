"""Pure-Python fail-closed NoPE (no-RoPE) architecture guard for `shardiokv run --sparse`.

Kept free of PyTorch/vLLM imports so it can be unit-tested in zero-dependency environments
and invoked before `ShardioSparseMetadataBuilder` allocates any GPU or memfd resources.
"""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Sequence


def _env_allow_nope() -> bool:
    raw = os.environ.get("SHARDIOKV_SPARSE_ALLOW_NOPE")
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _is_zero_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) == 0.0


def _check_rope_param_entry(entry: Any, label: str) -> Optional[str]:
    if not isinstance(entry, Mapping):
        return None
    rope_type = entry.get("rope_type", entry.get("type"))
    if isinstance(rope_type, str) and rope_type.strip().lower() in ("none", "nope"):
        return f"{label}.rope_type={rope_type!r}"
    if _is_zero_number(entry.get("rope_theta")):
        return f"{label}.rope_theta=0"
    if _is_zero_number(entry.get("partial_rotary_factor")):
        return f"{label}.partial_rotary_factor=0"
    return None


def detect_nope_reason(hf_config: Any) -> Optional[str]:
    """Return a short diagnostic string if `hf_config` declares NoPE full-attention layers, else `None`.

    Inspects the text sub-config when present (for multimodal configs such as `Muse-Glimmer-1.5`
    or `Gemma-4`) as well as the top-level config. Standard RoPE models return `None`.
    """
    if hf_config is None:
        return None

    # Prefer nested text_config when inspecting a multimodal composite config, falling back to top-level.
    candidates = []
    text_cfg = _get_field(hf_config, "text_config")
    if text_cfg is not None:
        candidates.append(text_cfg)
    candidates.append(hf_config)

    for cfg in candidates:
        if _get_field(cfg, "use_rope") is False:
            return "use_rope=False"

        pos_type = _get_field(cfg, "positional_embedding_type")
        if isinstance(pos_type, str) and pos_type.strip().lower() in ("none", "nope"):
            return f"positional_embedding_type={pos_type!r}"

        for bool_flag in ("global_attn_nope", "full_attention_nope", "use_nope"):
            if _get_field(cfg, bool_flag) is True:
                return f"{bool_flag}=True"

        # Top-level rope_theta == 0 (explicitly numeric 0, never None).
        if _is_zero_number(_get_field(cfg, "rope_theta")):
            return "rope_theta=0"

        # Per-layer rope_theta (Muse-Glimmer-1.5 / Gemma-4 / custom configs).
        layer_thetas = _get_field(cfg, "layer_rope_theta")
        if _is_zero_number(layer_thetas):
            return "layer_rope_theta=0"
        if isinstance(layer_thetas, Sequence) and not isinstance(layer_thetas, (str, bytes)):
            layer_types = _get_field(cfg, "layer_types")
            for idx, theta in enumerate(layer_thetas):
                is_sliding = (
                    isinstance(layer_types, Sequence)
                    and not isinstance(layer_types, (str, bytes))
                    and idx < len(layer_types)
                    and "sliding" in str(layer_types[idx]).lower()
                )
                if not is_sliding and _is_zero_number(theta):
                    return f"layer_rope_theta[{idx}]=0"

        # Transformers v5 `rope_parameters` dict (flat or keyed by attention layer type).
        rope_params = _get_field(cfg, "rope_parameters")
        if isinstance(rope_params, Mapping):
            hit = _check_rope_param_entry(rope_params, "rope_parameters")
            if hit:
                return hit
            for attn_key in ("full_attention", "global_attention", "full"):
                if attn_key in rope_params:
                    hit = _check_rope_param_entry(
                        rope_params[attn_key], f"rope_parameters[{attn_key!r}]"
                    )
                    if hit:
                        return hit

        # Explicit `no_rope_layers` takes precedence over `no_rope_layer_interval` (HuggingFace
        # Llama4TextConfig / SmolLM3Config keep `no_rope_layer_interval=4` as a default even when
        # `no_rope_layers=[1, 1, ...]` explicitly enables RoPE on every layer).
        layer_types = _get_field(cfg, "layer_types")
        num_layers = _get_field(cfg, "num_hidden_layers")
        no_rope_layers = _get_field(cfg, "no_rope_layers")
        has_explicit_no_rope_layers = (
            isinstance(no_rope_layers, Sequence)
            and not isinstance(no_rope_layers, (str, bytes))
            and len(no_rope_layers) > 0
        )
        if has_explicit_no_rope_layers:
            is_binary_mask = (
                isinstance(num_layers, int)
                and not isinstance(num_layers, bool)
                and len(no_rope_layers) == num_layers
                and all(
                    isinstance(v, (bool, int)) and v in (0, 1, False, True)
                    for v in no_rope_layers
                )
            )
            if is_binary_mask:
                nope_full_count = 0
                for idx, v in enumerate(no_rope_layers):
                    is_sliding = (
                        isinstance(layer_types, Sequence)
                        and not isinstance(layer_types, (str, bytes))
                        and idx < len(layer_types)
                        and "sliding" in str(layer_types[idx]).lower()
                    )
                    if not is_sliding and not bool(v):
                        nope_full_count += 1
                if nope_full_count > 0:
                    return f"no_rope_layers mask has {nope_full_count}/{num_layers} NoPE full-attention layers"
            else:
                return f"no_rope_layers={list(no_rope_layers)[:8]}"
        else:
            # Llama-4 / SmolLM3 iRoPE interval (every Nth layer `(i + 1) % interval == 0` omits RoPE).
            interval = _get_field(cfg, "no_rope_layer_interval")
            if isinstance(interval, int) and not isinstance(interval, bool) and interval > 0:
                if (
                    isinstance(num_layers, int)
                    and not isinstance(num_layers, bool)
                    and num_layers >= 0
                ):
                    has_full_nope = False
                    for idx in range(num_layers):
                        if (idx + 1) % interval == 0:
                            is_sliding = (
                                isinstance(layer_types, Sequence)
                                and not isinstance(layer_types, (str, bytes))
                                and idx < len(layer_types)
                                and "sliding" in str(layer_types[idx]).lower()
                            )
                            if not is_sliding:
                                has_full_nope = True
                                break
                    if has_full_nope:
                        return f"no_rope_layer_interval={interval}"
                else:
                    return f"no_rope_layer_interval={interval}"

    return None


def enforce_sparse_nope_guard(
    vllm_config: Any,
    *,
    allow_nope: Optional[bool] = None,
) -> None:
    """Fail closed when `--sparse` is launched on a NoPE model unless explicitly overridden."""
    override = _env_allow_nope() if allow_nope is None else bool(allow_nope)
    if override:
        return

    model_cfg = _get_field(vllm_config, "model_config")
    model_id = str(_get_field(model_cfg, "model", "unknown-model"))
    hf_text = _get_field(model_cfg, "hf_text_config")
    hf_root = _get_field(model_cfg, "hf_config")

    reason = detect_nope_reason(hf_text) or detect_nope_reason(hf_root)
    if reason is not None:
        raise ValueError(
            f"Shardio KV --sparse refused on model {model_id!r}: detected NoPE (no-RoPE) "
            f"full-attention layers ({reason}). Approximate DC-Box sparse retrieval loses recall "
            f"on NoPE layers (0/6 probes passed on Muse-Glimmer-1.5). Use standard "
            f"`shardiokv run -- ...` (SupportsHMA) for exact prefix caching, or pass "
            f"`--sparse-allow-nope` (or set SHARDIOKV_SPARSE_ALLOW_NOPE=1) to override."
        )
