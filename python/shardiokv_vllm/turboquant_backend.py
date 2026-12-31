"""Native vLLM V1 Inline In-HBM TurboQuant (`3.37x`–`5.82x`) Paged Attention Backend.

Activated cleanly via:

    shardiokv run --inline-kv turboquant35 -- vllm serve Qwen/Qwen3-1.7B
    shardiokv run --inline-kv turboquant25 -- vllm serve Qwen/Qwen3-1.7B

Architecture:
- Registered as `--attention-backend CUSTOM` via `vllm.general_plugins` (zero edits to vLLM).
- Uses vLLM V1's native `AttentionBackend.customize_spec` (`state_content_bytes`) +
  `KVCacheLayout.LBNHC` so vLLM's own KV cache manager automatically allocates `3.37x`
  (`turboquant35`, stateless `K6+V3`, `152 B/tok/head` at `D=128`) or `5.82x` (`turboquant25`,
  `K3+V2`, `88 B/tok/head`) more physical KV blocks in HBM — unlocking 3.4x–5.8x higher
  concurrent long-context sessions on any frozen model (including BF16/FP8/NVFP4 weights and
  NoPE layers) with zero retraining and zero mutable per-layer centering state.
- Decode runs a fused split-K Triton paged-attention kernel directly in rotated TurboQuant
  space (zero per-token FWHT inside the inner loop; one inverse rotation matmul at the end),
  cutting HBM read bandwidth 4x–6x on long-context decode.
- Composes with `ShardioKVConnector` for external L1/L2/peer persistence of packed blocks.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from typing import Any, ClassVar, List, Optional

import torch
import torch.nn.functional as F

from .turboquant_kernels import (
    normalize_tq_mode,
    tq_paged_decode_attention,
    tq_paged_prefill_with_history,
    tq_quantize_and_store_paged,
    tq_slot_bytes,
)

logger = logging.getLogger(__name__)

try:
    from vllm.v1.attention.backend import (
        AttentionBackend,
        AttentionCGSupport,
        AttentionImpl,
        AttentionMetadataBuilder,
        AttentionType,
        CommonAttentionMetadata,
        MultipleOf,
    )
    from vllm.v1.kv_cache_interface import KVCacheLayout

    _HAS_VLLM_TQ = True
except Exception:  # pragma: no cover - standalone test environments without vLLM
    _HAS_VLLM_TQ = False

    class AttentionCGSupport:  # type: ignore[no-redef]
        NEVER = "NEVER"
        UNIFORM_SINGLE_TOKEN_DECODE = "UNIFORM_SINGLE_TOKEN_DECODE"
        UNIFORM_BATCH = "UNIFORM_BATCH"

    class AttentionType:  # type: ignore[no-redef]
        DECODER = "decoder"
        ENCODER = "encoder"
        ENCODER_ONLY = "encoder_only"

    class MultipleOf:  # type: ignore[no-redef]
        def __init__(self, base: int) -> None:
            self.base = base

    class KVCacheLayout:  # type: ignore[no-redef]
        LBNHC = "LBNHC"

    class AttentionBackend:  # type: ignore[no-redef]
        forward_includes_kv_cache_update: bool = True

    class AttentionMetadataBuilder:  # type: ignore[no-redef]
        _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

        def __init__(self, kv_cache_spec: Any, layer_names: List[str], vllm_config: Any, device: Any):
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device

    class AttentionImpl:  # type: ignore[no-redef]
        pass

    class CommonAttentionMetadata:  # type: ignore[no-redef]
        pass


def get_inline_tq_mode() -> str:
    raw = os.environ.get("SHARDIOKV_INLINE_KV", "turboquant35")
    return normalize_tq_mode(raw)


@dataclass
class ShardioTurboQuantMetadata:
    num_reqs: int
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc_cpu: List[int]
    seq_lens_cpu: List[int]
    is_pure_decode: bool


class ShardioTurboQuantMetadataBuilder(AttentionMetadataBuilder):
    _cudagraph_support: ClassVar[Any] = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def __init__(
        self,
        kv_cache_spec: Any,
        layer_names: List[str],
        vllm_config: Any,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.mode = get_inline_tq_mode()

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> ShardioTurboQuantMetadata:
        _ = (common_prefix_len, fast_build)
        num_reqs = int(common_attn_metadata.num_reqs)
        num_actual = int(common_attn_metadata.num_actual_tokens)
        max_q = int(common_attn_metadata.max_query_len)
        max_seq = int(common_attn_metadata.max_seq_len)
        q_starts = [int(x) for x in common_attn_metadata.query_start_loc_cpu[: num_reqs + 1].tolist()]
        is_pure_decode = (max_q == 1) and (num_actual == num_reqs) and (num_reqs > 0)
        seq_lens_cpu = (
            []
            if is_pure_decode
            else [int(x) for x in common_attn_metadata.seq_lens[:num_reqs].detach().cpu().tolist()]
        )
        return ShardioTurboQuantMetadata(
            num_reqs=num_reqs,
            num_actual_tokens=num_actual,
            max_query_len=max_q,
            max_seq_len=max_seq,
            slot_mapping=common_attn_metadata.slot_mapping[:num_actual],
            block_table=common_attn_metadata.block_table_tensor[:num_reqs],
            seq_lens=common_attn_metadata.seq_lens[:num_reqs],
            query_start_loc_cpu=q_starts,
            seq_lens_cpu=seq_lens_cpu,
            is_pure_decode=is_pure_decode,
        )


class ShardioTurboQuantAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: Optional[List[float]] = None,
        sliding_window: Optional[int] = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: Optional[float] = None,
        attn_type: Any = AttentionType.DECODER,
        kv_sharing_target_layer_name: Optional[str] = None,
        sinks: Optional[torch.Tensor] = None,
        use_alibi_sqrt: bool = False,
        chunk_lookback: int = -1,
        **kwargs: Any,
    ) -> None:
        _ = kwargs
        if alibi_slopes is not None:
            raise ValueError("ShardioTurboQuantAttentionBackend does not support alibi_slopes")
        if use_alibi_sqrt:
            raise ValueError("ShardioTurboQuantAttentionBackend does not support use_alibi_sqrt")
        if logits_soft_cap is not None and float(logits_soft_cap) != 0.0:
            raise ValueError("ShardioTurboQuantAttentionBackend does not support logits_soft_cap")
        if sinks is not None:
            raise ValueError("ShardioTurboQuantAttentionBackend does not support attention sinks")
        if kv_sharing_target_layer_name is not None:
            raise ValueError(
                "ShardioTurboQuantAttentionBackend does not support kv_sharing_target_layer_name"
            )
        if int(chunk_lookback) not in (-1, 0):
            raise ValueError("ShardioTurboQuantAttentionBackend does not support chunk_lookback")
        self.num_heads = int(num_heads)
        self.head_size = int(head_size)
        self.scale = float(scale)
        self.num_kv_heads = int(num_kv_heads)
        if self.num_kv_heads <= 0 or self.num_heads <= 0 or (self.num_heads % self.num_kv_heads) != 0:
            raise ValueError(
                f"ShardioTurboQuantAttentionBackend requires num_heads ({self.num_heads}) "
                f"divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if not ShardioTurboQuantAttentionBackend.supports_head_size(self.head_size):
            raise ValueError(
                f"ShardioTurboQuantAttentionBackend requires power-of-2 head_size >= 32, got {self.head_size}"
            )
        self.sliding_window = int(sliding_window) if sliding_window is not None else None
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        self.mode = get_inline_tq_mode()
        # Stateless, immutable per-token quantization (no mutable runtime centering vector),
        # guaranteeing identical packed representations across interleaved requests and
        # cross-worker ShardioKVConnector prefix restoration.
        self._k_mean_rot: Optional[torch.Tensor] = None

    def forward(
        self,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Optional[ShardioTurboQuantMetadata],
        output: Optional[torch.Tensor] = None,
        output_scale: Optional[torch.Tensor] = None,
        output_block_scale: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        _ = (layer, output_scale, output_block_scale, kwargs)
        if output is None:
            output = torch.empty_like(query)
        if attn_metadata is None or attn_metadata.num_actual_tokens == 0:
            return output.zero_()

        num_actual = attn_metadata.num_actual_tokens
        q = query[:num_actual]
        k = key[:num_actual]
        v = value[:num_actual]

        # Multimodal vision encoders: bidirectional local SDPA, no KV cache writes.
        if self.attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
            q_starts = attn_metadata.query_start_loc_cpu
            n_rep = self.num_heads // self.num_kv_heads
            for r in range(attn_metadata.num_reqs):
                s, e = q_starts[r], q_starts[r + 1]
                if e <= s:
                    continue
                q_bh = q[s:e].transpose(0, 1).unsqueeze(0)
                k_bh = k[s:e].transpose(0, 1).unsqueeze(0).repeat_interleave(n_rep, dim=1)
                v_bh = v[s:e].transpose(0, 1).unsqueeze(0).repeat_interleave(n_rep, dim=1)
                out_r = F.scaled_dot_product_attention(
                    q_bh, k_bh, v_bh, attn_mask=None, dropout_p=0.0, is_causal=False, scale=self.scale
                )
                output[s:e].copy_(out_r[0].transpose(0, 1))
            return output

        # 1. Pack & scatter new K/V tokens directly into vLLM's uint8 paged KV pool.
        # vLLM V1 RFC #42082 passes per-layer views in logical `[B, H, N, C]` order with
        # `LBNHC` physical strides (`stride(H) < stride(N)`); transpose to `[B, N, H, C]`!
        slot_b = tq_slot_bytes(self.head_size, self.mode)
        kv_u8 = kv_cache.view(torch.uint8)
        if kv_u8.ndim == 4:
            if kv_u8.shape[2] == self.num_kv_heads and kv_u8.shape[3] == slot_b and kv_u8.stride(2) <= kv_u8.stride(1):
                kv_4d = kv_u8
            elif kv_u8.shape[1] == self.num_kv_heads and kv_u8.shape[3] == slot_b:
                kv_4d = kv_u8.transpose(1, 2)
            elif kv_u8.shape[2] == self.num_kv_heads and kv_u8.shape[3] >= slot_b:
                kv_4d = kv_u8[..., :slot_b]
            elif kv_u8.shape[1] == self.num_kv_heads and kv_u8.shape[3] >= slot_b:
                kv_4d = kv_u8.transpose(1, 2)[..., :slot_b]
            else:
                raise ValueError(
                    f"Incompatible TurboQuant kv_cache shape {tuple(kv_u8.shape)} for "
                    f"num_kv_heads={self.num_kv_heads}, slot_bytes={slot_b}"
                )
        else:
            kv_4d = kv_u8.reshape(-1, kv_u8.shape[1], self.num_kv_heads, slot_b)

        tq_quantize_and_store_paged(
            k,
            v,
            kv_4d,
            attn_metadata.slot_mapping,
            mode=self.mode,
            k_mean_rot=self._k_mean_rot,
        )

        # 2. Fast path: pure decode batch (1 token/req, CUDA-Graph safe, zero CPU sync!).
        if attn_metadata.is_pure_decode:
            out_dec = tq_paged_decode_attention(
                q,
                kv_4d,
                attn_metadata.block_table,
                attn_metadata.seq_lens,
                scale=self.scale,
                mode=self.mode,
                sliding_window=self.sliding_window,
                max_seq_len_hint=attn_metadata.max_seq_len,
            )
            output[:num_actual].copy_(out_dec)
            return output

        # 3. Mixed prefill + decode batch: batch all decode rows into one fused Triton launch
        #    and run tiled LSE-merged prefill on prefill rows.
        q_starts = attn_metadata.query_start_loc_cpu
        seq_lens_cpu = attn_metadata.seq_lens_cpu
        decode_req_idxs: List[int] = []
        decode_tok_idxs: List[int] = []

        for r in range(attn_metadata.num_reqs):
            s, e = q_starts[r], q_starts[r + 1]
            q_len = e - s
            if q_len <= 0:
                continue
            if q_len == 1:
                decode_req_idxs.append(r)
                decode_tok_idxs.append(s)
            else:
                out_r = tq_paged_prefill_with_history(
                    q[s:e],
                    k[s:e],
                    v[s:e],
                    kv_4d,
                    attn_metadata.block_table[r],
                    seq_len=seq_lens_cpu[r],
                    scale=self.scale,
                    mode=self.mode,
                    sliding_window=self.sliding_window,
                    k_mean_rot=self._k_mean_rot,
                )
                output[s:e].copy_(out_r)

        if decode_req_idxs:
            req_t = torch.tensor(decode_req_idxs, dtype=torch.long, device=q.device)
            tok_t = torch.tensor(decode_tok_idxs, dtype=torch.long, device=q.device)
            out_dec = tq_paged_decode_attention(
                q.index_select(0, tok_t),
                kv_4d,
                attn_metadata.block_table.index_select(0, req_t),
                attn_metadata.seq_lens.index_select(0, req_t),
                scale=self.scale,
                mode=self.mode,
                sliding_window=self.sliding_window,
                max_seq_len_hint=attn_metadata.max_seq_len,
            )
            output.index_copy_(0, tok_t, out_dec)

        return output


class ShardioTurboQuantAttentionBackend(AttentionBackend):
    """vLLM V1 attention backend storing active HBM KV cache in packed TurboQuant (4.27x–5.82x)."""

    accept_output_buffer: bool = True
    forward_includes_kv_cache_update: bool = True

    supported_dtypes: ClassVar[List[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[List[str]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]

    @classmethod
    def customize_spec(cls, spec: Any) -> Any:
        """Override per-token-per-head HBM bytes to packed TurboQuant slot size (`4.27x`–`5.82x` smaller)."""
        if getattr(spec, "state_content_bytes", None) is not None:
            return spec
        head_size = int(getattr(spec, "head_size", 128))
        mode = get_inline_tq_mode()
        slot_b = tq_slot_bytes(head_size, mode)
        return replace(spec, dtype=torch.uint8, state_content_bytes=slot_b)

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[Any, ...]:
        return (KVCacheLayout.LBNHC,)

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type[ShardioTurboQuantAttentionImpl]:
        return ShardioTurboQuantAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[ShardioTurboQuantMetadataBuilder]:
        return ShardioTurboQuantMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> List[Any]:
        _ = kv_cache_spec
        return [MultipleOf(16)]

    @classmethod
    def supports_block_size(cls, block_size: Optional[int]) -> bool:
        if block_size is None:
            return True
        return block_size % 16 == 0

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size >= 32 and (head_size & (head_size - 1)) == 0

    @classmethod
    def supports_alibi_sqrt(cls) -> bool:
        return False

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
        )

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return True
