"""Unit & GPU/Triton tests for `lse_merge`, inline `TurboQuant` kernels, and `ShardioTurboQuantAttentionBackend`."""

from __future__ import annotations

import math
import os
import unittest
from dataclasses import dataclass
from typing import Optional

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for TurboQuant kernel tests")
class TestLseMerge(unittest.TestCase):
    def _run_lse_checks(self, device: str) -> None:
        from shardiokv_vllm.lse_merge import merge_lse_2way, merge_lse_3way, sdpa_with_lse

        torch.manual_seed(42)
        b, h_q, h_kv, q_len, d = 2, 8, 2, 4, 64
        s1, s2, s3 = 16, 24, 20
        scale = 1.0 / math.sqrt(d)

        q = torch.randn((b, h_q, q_len, d), device=device, dtype=torch.bfloat16)
        k1 = torch.randn((b, h_kv, s1, d), device=device, dtype=torch.bfloat16)
        v1 = torch.randn((b, h_kv, s1, d), device=device, dtype=torch.bfloat16)
        k2 = torch.randn((b, h_kv, s2, d), device=device, dtype=torch.bfloat16)
        v2 = torch.randn((b, h_kv, s2, d), device=device, dtype=torch.bfloat16)
        k3 = torch.randn((b, h_kv, s3, d), device=device, dtype=torch.bfloat16)
        v3 = torch.randn((b, h_kv, s3, d), device=device, dtype=torch.bfloat16)

        # Reference concatenated SDPA (non-causal over all 3 zones)
        k_all = torch.cat([k1, k2, k3], dim=2)
        v_all = torch.cat([v1, v2, v3], dim=2)
        ref_out, ref_lse = sdpa_with_lse(q, k_all, v_all, scale=scale, is_causal=False)

        o1, l1 = sdpa_with_lse(q, k1, v1, scale=scale, is_causal=False)
        o2, l2 = sdpa_with_lse(q, k2, v2, scale=scale, is_causal=False)
        o3, l3 = sdpa_with_lse(q, k3, v3, scale=scale, is_causal=False)

        # 3-way merge matches exact concatenated SDPA
        m3, l3_tot = merge_lse_3way(o1, l1, o2, l2, o3, l3, return_lse=True)
        max_diff_3 = (m3.float() - ref_out.float()).abs().max().item()
        max_lse_diff = (l3_tot - ref_lse).abs().max().item()
        self.assertLess(max_diff_3, 2e-2, f"3-way LSE merge diff too large on {device}: {max_diff_3}")
        self.assertLess(max_lse_diff, 1e-4, f"3-way LSE scalar diff too large on {device}: {max_lse_diff}")

        # 2-way merge with empty (-inf) zone produces exact identity (zero NaN)
        empty_o = torch.zeros_like(o1)
        empty_lse = torch.full_like(l1, float("-inf"))
        m2_id, l2_id = merge_lse_2way(o1, l1, empty_o, empty_lse, return_lse=True)
        self.assertFalse(torch.isnan(m2_id).any().item())
        self.assertLess((m2_id.float() - o1.float()).abs().max().item(), 1e-3)
        self.assertLess((l2_id - l1).abs().max().item(), 1e-5)

        # Both empty -> zero output, -inf LSE, zero NaN
        m2_empty, l2_empty = merge_lse_2way(empty_o, empty_lse, empty_o, empty_lse, return_lse=True)
        self.assertFalse(torch.isnan(m2_empty).any().item())
        self.assertTrue(torch.isneginf(l2_empty).all().item())

    def test_lse_merge_cpu(self) -> None:
        self._run_lse_checks("cpu")

    def test_lse_merge_cuda(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._run_lse_checks("cuda")

    def _run_batched_sparse_3zone_decode(self, device: str) -> None:
        from shardiokv_vllm.lse_merge import triton_sparse_batched_decode

        torch.manual_seed(77)
        b, h_q, h_kv, d = 6, 16, 8, 128
        scale = 1.0 / math.sqrt(d)
        q = torch.randn((b, h_q, d), device=device, dtype=torch.bfloat16)

        zones = []
        refs = []
        configs = [
            (64, 128, 37),
            (64, 0, 51),     # no cold blocks yet
            (32, 48, 0),     # no recent tokens yet
            (64, 256, 129),  # rolling capacity view with non-compact stride(1)!
            (16, 16, 16),
            (64, 64, 73),
        ]
        for s_len, c_len, r_len in configs:
            sk = torch.randn((1, h_kv, s_len, d), device=device, dtype=torch.bfloat16) if s_len else None
            sv = torch.randn((1, h_kv, s_len, d), device=device, dtype=torch.bfloat16) if s_len else None
            ck = torch.randn((1, h_kv, c_len, d), device=device, dtype=torch.bfloat16) if c_len else None
            cv = torch.randn((1, h_kv, c_len, d), device=device, dtype=torch.bfloat16) if c_len else None
            if r_len:
                # Slice from larger capacity buffer to test non-compact stride(1) explicitly!
                cap = r_len + 64
                rk_cap = torch.randn((1, h_kv, cap, d), device=device, dtype=torch.bfloat16)
                rv_cap = torch.randn((1, h_kv, cap, d), device=device, dtype=torch.bfloat16)
                rk = rk_cap[:, :, :r_len, :]
                rv = rv_cap[:, :, :r_len, :]
            else:
                rk = rv = None
            zones.append((sk, sv, ck, cv, rk, rv))

            ks = [t for t in (sk, ck, rk) if t is not None]
            vs = [t for t in (sv, cv, rv) if t is not None]
            k_all = torch.cat(ks, dim=2).repeat_interleave(h_q // h_kv, dim=1)
            v_all = torch.cat(vs, dim=2).repeat_interleave(h_q // h_kv, dim=1)
            q_bi = q[len(refs) : len(refs) + 1].transpose(0, 1).unsqueeze(0)
            out_ref = F.scaled_dot_product_attention(q_bi, k_all, v_all, scale=scale)[0, :, 0, :]
            refs.append(out_ref)

        out_batched = triton_sparse_batched_decode(q, zones, num_kv_heads=h_kv, scale=scale)
        ref_t = torch.stack(refs, dim=0)
        max_diff = (out_batched.float() - ref_t.float()).abs().max().item()
        self.assertLess(max_diff, 2e-2, f"batched 3-zone sparse decode diff on {device}: {max_diff}")

    def test_batched_sparse_3zone_decode_cpu(self) -> None:
        self._run_batched_sparse_3zone_decode("cpu")

    def test_batched_sparse_3zone_decode_cuda_triton(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._run_batched_sparse_3zone_decode("cuda")


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for TurboQuant kernel tests")
class TestInlineTurboQuantKernels(unittest.TestCase):
    def test_slot_bytes_and_compression_ratios(self) -> None:
        from shardiokv_vllm.turboquant_kernels import tq_compression_ratio, tq_slot_bytes

        # D=128: BF16 is 512 B/tok/head
        self.assertEqual(tq_slot_bytes(128, "turboquant35"), 120)
        self.assertEqual(tq_slot_bytes(128, "turboquant25"), 88)
        self.assertGreater(tq_compression_ratio(128, "turboquant35"), 4.25)
        self.assertGreater(tq_compression_ratio(128, "turboquant25"), 5.80)
        # 8-byte alignment across all standard head_dims
        for d in (64, 128, 256):
            for mode in ("turboquant35", "turboquant25"):
                self.assertEqual(tq_slot_bytes(d, mode) % 8, 0)

    def _run_paged_decode_and_prefill_parity(self, device: str, mode: str) -> None:
        from shardiokv_vllm.turboquant_kernels import (
            tq_paged_decode_attention,
            tq_paged_prefill_with_history,
            tq_quantize_and_store_paged,
            tq_slot_bytes,
        )

        torch.manual_seed(123)
        batch = 4
        h_q, h_kv, d = 8, 2, 128
        block_size = 16
        seq_lens_list = [48, 80, 128, 192]
        max_seq = max(seq_lens_list)
        max_blocks = (max_seq + block_size - 1) // block_size
        num_blocks = batch * max_blocks + 4
        slot_b = tq_slot_bytes(d, mode)
        scale = 1.0 / math.sqrt(d)

        kv_cache = torch.zeros((num_blocks, block_size, h_kv, slot_b), dtype=torch.uint8, device=device)
        block_tables = torch.zeros((batch, max_blocks), dtype=torch.int32, device=device)

        # Allocate non-contiguous physical blocks and store per-request KV with realistic DC bias + needle
        ref_k_list = []
        ref_v_list = []
        q_dec = torch.randn((batch, h_q, d), device=device, dtype=torch.bfloat16)
        next_blk = 1
        for bi, slen in enumerate(seq_lens_list):
            n_blks = (slen + block_size - 1) // block_size
            blks = list(range(next_blk, next_blk + n_blks))
            next_blk += n_blks
            block_tables[bi, :n_blks] = torch.tensor(blks, dtype=torch.int32, device=device)

            # Inject strong per-channel DC offset on K + realistic attention needle
            dc_bias = torch.randn((1, h_kv, d), device=device, dtype=torch.bfloat16) * 2.0
            k_seq = torch.randn((slen, h_kv, d), device=device, dtype=torch.bfloat16) + dc_bias
            v_seq = torch.randn((slen, h_kv, d), device=device, dtype=torch.bfloat16)
            for hkv in range(h_kv):
                k_seq[slen // 3, hkv] = q_dec[bi, hkv * (h_q // h_kv)] * 2.0 + dc_bias[0, hkv]
            ref_k_list.append(k_seq)
            ref_v_list.append(v_seq)

            slots = torch.tensor(
                [blks[pos // block_size] * block_size + (pos % block_size) for pos in range(slen)],
                dtype=torch.long,
                device=device,
            )
            tq_quantize_and_store_paged(k_seq, v_seq, kv_cache, slots, mode=mode)

        # 1. Batched decode parity vs exact BF16 attention
        seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
        out_tq = tq_paged_decode_attention(
            q_dec, kv_cache, block_tables, seq_lens, scale=scale, mode=mode
        )

        # If CUDA/Triton ran, verify exact agreement against CPU PyTorch reference path!
        if device == "cuda":
            out_cpu = tq_paged_decode_attention(
                q_dec.cpu(), kv_cache.cpu(), block_tables.cpu(), seq_lens.cpu(), scale=scale, mode=mode
            )
            triton_vs_ref = (out_tq.float().cpu() - out_cpu.float()).abs().max().item()
            self.assertLess(
                triton_vs_ref,
                5e-2,
                f"Triton split-K decode diverged from PyTorch ref ({mode}): {triton_vs_ref}",
            )

        min_cos = 1.0
        for bi, slen in enumerate(seq_lens_list):
            q_ref = q_dec[bi : bi + 1].transpose(0, 1).unsqueeze(0)  # [1, H_q, 1, D]
            k_ref = ref_k_list[bi].transpose(0, 1).unsqueeze(0).repeat_interleave(h_q // h_kv, dim=1)
            v_ref = ref_v_list[bi].transpose(0, 1).unsqueeze(0).repeat_interleave(h_q // h_kv, dim=1)
            out_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, scale=scale)[0, :, 0, :]
            cos = F.cosine_similarity(
                out_tq[bi].float().reshape(-1), out_ref.float().reshape(-1), dim=0
            ).item()
            min_cos = min(min_cos, cos)

        cos_floor = 0.96 if mode == "turboquant35" else 0.88
        self.assertGreater(
            min_cos,
            cos_floor,
            f"decode cosine {min_cos:.4f} below {cos_floor} for {mode} on {device}",
        )

        # 2. Chunked continuation prefill parity (past_len=128, cur_q=32)
        bi = 2
        past_len = seq_lens_list[bi]
        q_cur = torch.randn((32, h_q, d), device=device, dtype=torch.bfloat16)
        k_cur = torch.randn((32, h_kv, d), device=device, dtype=torch.bfloat16)
        v_cur = torch.randn((32, h_kv, d), device=device, dtype=torch.bfloat16)
        out_pf = tq_paged_prefill_with_history(
            q_cur,
            k_cur,
            v_cur,
            kv_cache,
            block_tables[bi],
            seq_len=past_len + 32,
            scale=scale,
            mode=mode,
        )
        k_full = torch.cat([ref_k_list[bi], k_cur], dim=0).transpose(0, 1).unsqueeze(0).repeat_interleave(
            h_q // h_kv, dim=1
        )
        v_full = torch.cat([ref_v_list[bi], v_cur], dim=0).transpose(0, 1).unsqueeze(0).repeat_interleave(
            h_q // h_kv, dim=1
        )
        q_full = q_cur.transpose(0, 1).unsqueeze(0)
        qi = (past_len + torch.arange(32, device=device))[:, None]
        ki = torch.arange(past_len + 32, device=device)[None, :]
        mask = (ki <= qi).unsqueeze(0).unsqueeze(0)
        out_pf_ref = F.scaled_dot_product_attention(q_full, k_full, v_full, attn_mask=mask, scale=scale)[
            0
        ].transpose(0, 1)
        pf_cos = F.cosine_similarity(
            out_pf.float().reshape(-1), out_pf_ref.float().reshape(-1), dim=0
        ).item()
        pf_floor = 0.93 if mode == "turboquant35" else 0.82
        self.assertGreater(
            pf_cos,
            pf_floor,
            f"continuation prefill cosine {pf_cos:.4f} below {pf_floor} for {mode} on {device}",
        )

    def test_paged_decode_prefill_cpu_tq35(self) -> None:
        self._run_paged_decode_and_prefill_parity("cpu", "turboquant35")

    def test_paged_decode_prefill_cpu_tq25(self) -> None:
        self._run_paged_decode_and_prefill_parity("cpu", "turboquant25")

    def test_paged_decode_prefill_cuda_triton_tq35(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._run_paged_decode_and_prefill_parity("cuda", "turboquant35")

    def test_paged_decode_prefill_cuda_triton_tq25(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._run_paged_decode_and_prefill_parity("cuda", "turboquant25")

    def test_backend_customize_spec_shrinks_hbm_bytes(self) -> None:
        from shardiokv_vllm.turboquant_backend import ShardioTurboQuantAttentionBackend

        @dataclass(frozen=True)
        class _DummySpec:
            block_size: int = 16
            num_kv_heads: int = 8
            head_size: int = 128
            dtype: object = torch.bfloat16
            state_content_bytes: Optional[int] = None

        old = os.environ.get("SHARDIOKV_INLINE_KV")
        try:
            os.environ["SHARDIOKV_INLINE_KV"] = "turboquant35"
            s35 = ShardioTurboQuantAttentionBackend.customize_spec(_DummySpec())
            self.assertEqual(s35.dtype, torch.uint8)
            self.assertEqual(s35.state_content_bytes, 120)

            os.environ["SHARDIOKV_INLINE_KV"] = "turboquant25"
            s25 = ShardioTurboQuantAttentionBackend.customize_spec(_DummySpec())
            self.assertEqual(s25.dtype, torch.uint8)
            self.assertEqual(s25.state_content_bytes, 88)
        finally:
            if old is None:
                os.environ.pop("SHARDIOKV_INLINE_KV", None)
            else:
                os.environ["SHARDIOKV_INLINE_KV"] = old


if __name__ == "__main__":
    unittest.main()
