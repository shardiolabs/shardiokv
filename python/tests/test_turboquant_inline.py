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
        self.assertEqual(tq_slot_bytes(128, "turboquant35"), 152)
        self.assertEqual(tq_slot_bytes(128, "turboquant25"), 88)
        self.assertGreater(tq_compression_ratio(128, "turboquant35"), 3.35)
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
            self.assertEqual(s35.state_content_bytes, 152)

            os.environ["SHARDIOKV_INLINE_KV"] = "turboquant25"
            s25 = ShardioTurboQuantAttentionBackend.customize_spec(_DummySpec())
            self.assertEqual(s25.dtype, torch.uint8)
            self.assertEqual(s25.state_content_bytes, 88)
        finally:
            if old is None:
                os.environ.pop("SHARDIOKV_INLINE_KV", None)
            else:
                os.environ["SHARDIOKV_INLINE_KV"] = old

    def test_interleaved_short_and_long_requests_are_bit_identical(self) -> None:
        from shardiokv_vllm.turboquant_backend import (
            ShardioTurboQuantAttentionImpl,
            ShardioTurboQuantMetadata,
        )
        from shardiokv_vllm.turboquant_kernels import tq_slot_bytes

        torch.manual_seed(11)
        h_q, h_kv, d, bs = 4, 2, 64, 16
        slot_b = tq_slot_bytes(d, "turboquant35")
        scale = 1.0 / math.sqrt(d)

        q0 = torch.randn((1, h_q, d), dtype=torch.bfloat16)
        k0 = torch.randn((1, h_kv, d), dtype=torch.bfloat16) + 5.0
        v0 = torch.randn((1, h_kv, d), dtype=torch.bfloat16)
        q1 = torch.randn((1, h_q, d), dtype=torch.bfloat16)
        k1 = torch.randn((1, h_kv, d), dtype=torch.bfloat16) - 3.0
        v1 = torch.randn((1, h_kv, d), dtype=torch.bfloat16)

        k_other = torch.randn((16, h_kv, d), dtype=torch.bfloat16) + 25.0
        v_other = torch.randn((16, h_kv, d), dtype=torch.bfloat16)
        q_other = torch.randn((16, h_q, d), dtype=torch.bfloat16)

        def _run_session(*, interleave: bool) -> torch.Tensor:
            impl = ShardioTurboQuantAttentionImpl(
                num_heads=h_q, head_size=d, scale=scale, num_kv_heads=h_kv
            )
            kv = torch.zeros((4, bs, h_kv, slot_b), dtype=torch.uint8)
            m0 = ShardioTurboQuantMetadata(
                num_reqs=1,
                num_actual_tokens=1,
                max_query_len=1,
                max_seq_len=1,
                slot_mapping=torch.tensor([0], dtype=torch.long),
                block_table=torch.tensor([[0]], dtype=torch.int32),
                seq_lens=torch.tensor([1], dtype=torch.int32),
                query_start_loc_cpu=[0, 1],
                seq_lens_cpu=[1],
                is_pure_decode=True,
            )
            impl.forward(None, q0, k0, v0, kv, m0)
            if interleave:
                m_other = ShardioTurboQuantMetadata(
                    num_reqs=1,
                    num_actual_tokens=16,
                    max_query_len=16,
                    max_seq_len=16,
                    slot_mapping=torch.arange(16, 32, dtype=torch.long),
                    block_table=torch.tensor([[1]], dtype=torch.int32),
                    seq_lens=torch.tensor([16], dtype=torch.int32),
                    query_start_loc_cpu=[0, 16],
                    seq_lens_cpu=[16],
                    is_pure_decode=False,
                )
                impl.forward(None, q_other, k_other, v_other, kv, m_other)
            m1 = ShardioTurboQuantMetadata(
                num_reqs=1,
                num_actual_tokens=1,
                max_query_len=1,
                max_seq_len=2,
                slot_mapping=torch.tensor([1], dtype=torch.long),
                block_table=torch.tensor([[0]], dtype=torch.int32),
                seq_lens=torch.tensor([2], dtype=torch.int32),
                query_start_loc_cpu=[0, 1],
                seq_lens_cpu=[2],
                is_pure_decode=True,
            )
            return impl.forward(None, q1, k1, v1, kv, m1)

        out_clean = _run_session(interleave=False)
        out_interleaved = _run_session(interleave=True)
        self.assertTrue(
            torch.equal(out_clean, out_interleaved),
            f"interleaved prefill altered session output: max diff={(out_clean.float() - out_interleaved.float()).abs().max().item()}",
        )

    def test_cross_worker_prefix_restoration_is_bit_identical(self) -> None:
        from shardiokv_vllm.turboquant_backend import (
            ShardioTurboQuantAttentionImpl,
            ShardioTurboQuantMetadata,
        )
        from shardiokv_vllm.turboquant_kernels import tq_slot_bytes

        torch.manual_seed(29)
        h_q, h_kv, d, bs = 4, 2, 64, 16
        slot_b = tq_slot_bytes(d, "turboquant35")
        scale = 1.0 / math.sqrt(d)

        # Worker A prefills a 16-token prefix; Worker B runs an unrelated prefill first,
        # then restores Worker A's raw packed uint8 prefix bytes and decodes token 17.
        worker_a = ShardioTurboQuantAttentionImpl(num_heads=h_q, head_size=d, scale=scale, num_kv_heads=h_kv)
        worker_b = ShardioTurboQuantAttentionImpl(num_heads=h_q, head_size=d, scale=scale, num_kv_heads=h_kv)
        kv_a = torch.zeros((4, bs, h_kv, slot_b), dtype=torch.uint8)
        kv_b = torch.zeros((4, bs, h_kv, slot_b), dtype=torch.uint8)

        q_p = torch.randn((16, h_q, d), dtype=torch.bfloat16)
        k_p = torch.randn((16, h_kv, d), dtype=torch.bfloat16) + 12.0
        v_p = torch.randn((16, h_kv, d), dtype=torch.bfloat16)
        meta_p = ShardioTurboQuantMetadata(
            num_reqs=1,
            num_actual_tokens=16,
            max_query_len=16,
            max_seq_len=16,
            slot_mapping=torch.arange(0, 16, dtype=torch.long),
            block_table=torch.tensor([[0]], dtype=torch.int32),
            seq_lens=torch.tensor([16], dtype=torch.int32),
            query_start_loc_cpu=[0, 16],
            seq_lens_cpu=[16],
            is_pure_decode=False,
        )
        worker_a.forward(None, q_p, k_p, v_p, kv_a, meta_p)

        # Worker B runs a wildly different prefill into block 2 first.
        worker_b.forward(
            None,
            torch.randn((16, h_q, d), dtype=torch.bfloat16),
            torch.randn((16, h_kv, d), dtype=torch.bfloat16) - 40.0,
            torch.randn((16, h_kv, d), dtype=torch.bfloat16),
            kv_b,
            ShardioTurboQuantMetadata(
                num_reqs=1,
                num_actual_tokens=16,
                max_query_len=16,
                max_seq_len=16,
                slot_mapping=torch.arange(32, 48, dtype=torch.long),
                block_table=torch.tensor([[2]], dtype=torch.int32),
                seq_lens=torch.tensor([16], dtype=torch.int32),
                query_start_loc_cpu=[0, 16],
                seq_lens_cpu=[16],
                is_pure_decode=False,
            ),
        )
        # External restore: copy raw packed block 0 bytes from Worker A into Worker B block 0.
        kv_b[0].copy_(kv_a[0])

        q_d = torch.randn((1, h_q, d), dtype=torch.bfloat16)
        k_d = torch.randn((1, h_kv, d), dtype=torch.bfloat16) + 12.0
        v_d = torch.randn((1, h_kv, d), dtype=torch.bfloat16)
        meta_d = ShardioTurboQuantMetadata(
            num_reqs=1,
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=17,
            slot_mapping=torch.tensor([16], dtype=torch.long),
            block_table=torch.tensor([[0, 1]], dtype=torch.int32),
            seq_lens=torch.tensor([17], dtype=torch.int32),
            query_start_loc_cpu=[0, 1],
            seq_lens_cpu=[17],
            is_pure_decode=True,
        )
        out_a = worker_a.forward(None, q_d, k_d, v_d, kv_a, meta_d)
        out_b = worker_b.forward(None, q_d, k_d, v_d, kv_b, meta_d)
        self.assertTrue(torch.equal(out_a, out_b))

    def test_chunked_prefill_sliding_window_matches_dense_reference(self) -> None:
        from shardiokv_vllm.turboquant_kernels import (
            tq_paged_prefill_with_history,
            tq_quantize_and_store_paged,
            tq_slot_bytes,
        )

        # Reproduce exact P1 #5 scenario: 1 historical token, 4 active tokens, sliding_window=2.
        h_q, h_kv, d, bs = 2, 2, 64, 16
        slot_b = tq_slot_bytes(d, "turboquant35")
        kv = torch.zeros((2, bs, h_kv, slot_b), dtype=torch.uint8)
        scale = 1.0 / math.sqrt(d)

        q_hist = torch.zeros((1, h_q, d), dtype=torch.bfloat16)
        k_hist = torch.zeros((1, h_kv, d), dtype=torch.bfloat16)
        v_hist = torch.full((1, h_kv, d), 5.0, dtype=torch.bfloat16)
        tq_quantize_and_store_paged(k_hist, v_hist, kv, torch.tensor([0], dtype=torch.long), mode="turboquant35")

        q_cur = torch.zeros((4, h_q, d), dtype=torch.bfloat16)
        k_cur = torch.zeros((4, h_kv, d), dtype=torch.bfloat16)
        # Put non-zero value ONLY at active-chunk token 0 (absolute pos 1), which is OUTSIDE
        # the window of 2 for the final query (absolute pos 4 -> sees only pos 3 and 4).
        v_cur = torch.zeros((4, h_kv, d), dtype=torch.bfloat16)
        v_cur[0] = 1.0

        out = tq_paged_prefill_with_history(
            q_cur,
            k_cur,
            v_cur,
            kv,
            torch.tensor([0], dtype=torch.int32),
            seq_len=5,
            scale=scale,
            mode="turboquant35",
            sliding_window=2,
        )
        # Final query (pos 4) may attend ONLY to pos 3 and pos 4 (both V=0), never pos 0 or 1!
        self.assertLess(out[3].abs().max().item(), 1e-5)

        # Compare chunked execution directly against dense masked reference using identical
        # dequantized history + active chunk across realistic random tensors and sliding_window=6.
        from shardiokv_vllm.turboquant_kernels import _cached_rotations, tq_dequantize_slots_rotated

        torch.manual_seed(91)
        past_len, cur_len, sw = 10, 12, 6
        kv2 = torch.zeros((4, bs, h_kv, slot_b), dtype=torch.uint8)
        k_p = torch.randn((past_len, h_kv, d), dtype=torch.bfloat16)
        v_p = torch.randn((past_len, h_kv, d), dtype=torch.bfloat16)
        tq_quantize_and_store_paged(
            k_p, v_p, kv2, torch.arange(past_len, dtype=torch.long), mode="turboquant35"
        )
        q_c = torch.randn((cur_len, h_q, d), dtype=torch.bfloat16)
        k_c = torch.randn((cur_len, h_kv, d), dtype=torch.bfloat16)
        v_c = torch.randn((cur_len, h_kv, d), dtype=torch.bfloat16)
        out_chunked = tq_paged_prefill_with_history(
            q_c,
            k_c,
            v_c,
            kv2,
            torch.tensor([0, 1], dtype=torch.int32),
            seq_len=past_len + cur_len,
            scale=scale,
            mode="turboquant35",
            sliding_window=sw,
        )
        # Reconstruct exact dequantized history K/V in unrotated space for dense masked reference.
        _, r_inv = _cached_rotations(d, "cpu", torch.float32)
        kh_rot, vh_rot = tq_dequantize_slots_rotated(kv2[0, :past_len], d, mode="turboquant35")
        k_all = torch.cat([torch.matmul(kh_rot, r_inv), k_c.float()], dim=0).transpose(0, 1).unsqueeze(0)
        v_all = torch.cat([torch.matmul(vh_rot, r_inv), v_c.float()], dim=0).transpose(0, 1).unsqueeze(0)
        q_all = q_c.float().transpose(0, 1).unsqueeze(0)
        qi = (past_len + torch.arange(cur_len))[:, None]
        ki = torch.arange(past_len + cur_len)[None, :]
        mask = ((ki <= qi) & (ki > qi - sw)).unsqueeze(0).unsqueeze(0)
        out_dense = F.scaled_dot_product_attention(q_all, k_all, v_all, attn_mask=mask, scale=scale)[0].transpose(0, 1)
        self.assertLess((out_chunked.float() - out_dense.float()).abs().max().item(), 2e-2)
        _ = q_hist

    def test_head_dim_alignment_and_validation(self) -> None:
        from shardiokv_vllm.turboquant_backend import (
            AttentionCGSupport,
            ShardioTurboQuantAttentionBackend,
            ShardioTurboQuantAttentionImpl,
            ShardioTurboQuantMetadataBuilder,
        )
        from shardiokv_vllm.turboquant_kernels import (
            tq_dequantize_slots_rotated,
            tq_paged_decode_attention,
            tq_quantize_and_store_paged,
            tq_slot_bytes,
        )

        # P1 #11: CUDA graph advertisement must be UNIFORM_SINGLE_TOKEN_DECODE.
        self.assertEqual(
            ShardioTurboQuantMetadataBuilder._cudagraph_support,
            AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE,
        )

        # P1 #12: D=16 rejected; D=32, 64, 128, 256 roundtrip singleton slots cleanly.
        self.assertFalse(ShardioTurboQuantAttentionBackend.supports_head_size(16))
        with self.assertRaises(ValueError):
            tq_slot_bytes(16, "turboquant35")
        with self.assertRaises(ValueError):
            tq_slot_bytes(16, "turboquant25")

        for d in (32, 64, 128, 256):
            self.assertTrue(ShardioTurboQuantAttentionBackend.supports_head_size(d))
            for mode in ("turboquant35", "turboquant25"):
                sb = tq_slot_bytes(d, mode)
                self.assertEqual(sb % 4, 0)
                kv = torch.zeros((1, 16, 1, sb), dtype=torch.uint8)
                k = torch.randn((1, 1, d), dtype=torch.bfloat16)
                v = torch.randn((1, 1, d), dtype=torch.bfloat16)
                tq_quantize_and_store_paged(k, v, kv, torch.tensor([0], dtype=torch.long), mode=mode)
                kh, vh = tq_dequantize_slots_rotated(kv[0, 0], d, mode=mode)
                self.assertEqual(kh.shape, (1, d))
                self.assertEqual(vh.shape, (1, d))

        # Invalid GQA / slot width rejected.
        kv32 = torch.zeros((1, 16, 3, tq_slot_bytes(32, "turboquant35")), dtype=torch.uint8)
        with self.assertRaises(ValueError):
            tq_paged_decode_attention(
                torch.randn((1, 4, 32), dtype=torch.bfloat16),
                kv32,
                torch.zeros((1, 1), dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
                scale=1.0,
            )
        with self.assertRaises(ValueError):
            ShardioTurboQuantAttentionImpl(num_heads=4, head_size=16, scale=1.0, num_kv_heads=2)

    def test_backend_rejects_unsupported_attention_semantics(self) -> None:
        from shardiokv_vllm.turboquant_backend import (
            ShardioTurboQuantAttentionBackend,
            ShardioTurboQuantAttentionImpl,
        )

        self.assertFalse(ShardioTurboQuantAttentionBackend.supports_alibi_sqrt())
        self.assertFalse(ShardioTurboQuantAttentionBackend.supports_sink())

        base = dict(num_heads=8, head_size=64, scale=0.125, num_kv_heads=2)
        for bad_kw in (
            {"alibi_slopes": [0.5] * 8},
            {"use_alibi_sqrt": True},
            {"logits_soft_cap": 30.0},
            {"sinks": torch.zeros(8)},
            {"kv_sharing_target_layer_name": "model.layers.0.self_attn"},
            {"chunk_lookback": 0},
            {"chunk_lookback": 1},
        ):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad_kw}"):
                ShardioTurboQuantAttentionImpl(**base, **bad_kw)

    def test_batched_sparse_3zone_decode_validation_and_empty_row(self) -> None:
        from shardiokv_vllm.lse_merge import triton_sparse_batched_decode

        b, h_q, h_kv, d = 2, 4, 2, 32
        scale = 1.0 / math.sqrt(d)
        q = torch.randn((b, h_q, d), dtype=torch.bfloat16)
        sk = torch.randn((1, h_kv, 4, d), dtype=torch.bfloat16)
        sv = torch.randn((1, h_kv, 4, d), dtype=torch.bfloat16)

        # All-empty request must overwrite supplied output sentinel (42) with 0!
        out_sentinel = torch.full_like(q, 42.0)
        triton_sparse_batched_decode(
            q,
            [(sk, sv, None, None, None, None), (None, None, None, None, None, None)],
            num_kv_heads=h_kv,
            scale=scale,
            out=out_sentinel,
        )
        self.assertTrue(torch.all(out_sentinel[1] == 0.0).item())

        # Batch cardinality mismatch raises ValueError.
        with self.assertRaises(ValueError):
            triton_sparse_batched_decode(q, [(sk, sv, None, None, None, None)], num_kv_heads=h_kv, scale=scale)

        # Half-missing pair raises ValueError.
        with self.assertRaises(ValueError):
            triton_sparse_batched_decode(
                q,
                [(sk, None, None, None, None, None), (None, None, None, None, None, None)],
                num_kv_heads=h_kv,
                scale=scale,
            )

        # Mismatched K/V head strides on CUDA/CPU still compute exact result via fallback.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        qd = q[:1].to(device)
        k_cap = torch.randn((1, h_kv, 12, d), device=device, dtype=torch.bfloat16)
        v_cap = torch.randn((1, h_kv, 20, d), device=device, dtype=torch.bfloat16)
        k_view = k_cap[:, :, :4, :]
        v_view = v_cap[:, :, :4, :]
        out_mm = triton_sparse_batched_decode(
            qd, [(k_view, v_view, None, None, None, None)], num_kv_heads=h_kv, scale=scale
        )
        ref = F.scaled_dot_product_attention(
            qd.transpose(0, 1).unsqueeze(0),
            k_view.repeat_interleave(h_q // h_kv, dim=1),
            v_view.repeat_interleave(h_q // h_kv, dim=1),
            scale=scale,
        )[0, :, 0, :]
        self.assertLess((out_mm[0].float() - ref.float()).abs().max().item(), 2e-2)

        # Strided `out` buffer (backing[..., ::2]): must NOT clobber outside view and must be exact!
        backing = torch.full((1, h_q, d * 2), 99.0, device=device, dtype=torch.bfloat16)
        out_strided = backing[..., ::2]
        triton_sparse_batched_decode(
            qd,
            [(sk.to(device), sv.to(device), None, None, None, None)],
            num_kv_heads=h_kv,
            scale=scale,
            out=out_strided,
        )
        self.assertTrue(torch.all(backing[..., 1::2] == 99.0).item())
        ref_s = F.scaled_dot_product_attention(
            qd.transpose(0, 1).unsqueeze(0),
            sk.to(device).repeat_interleave(h_q // h_kv, dim=1),
            sv.to(device).repeat_interleave(h_q // h_kv, dim=1),
            scale=scale,
        )[0, :, 0, :]
        self.assertLess((out_strided[0].float() - ref_s.float()).abs().max().item(), 2e-2)

    def test_sparse_cache_single_kv_head_rolling_eviction_and_active_bytes(self) -> None:
        from shardiokv_vllm.sparse_cache import ShardioSparseCache

        offloaded: list[torch.Tensor] = []

        class _FakeSparseClient:
            def append_cold_blocks(self, *, kv_blocks: torch.Tensor, **_kw):
                offloaded.append(kv_blocks.clone())
                return int(kv_blocks.shape[0]), int(kv_blocks.numel() * 2), int(kv_blocks.numel())

        # Reproduce exact P1 #4 & P2 #1 case: H_kv=1, recent_window=4, block_size=2, sink=0.
        cache = ShardioSparseCache(
            sparse_client=_FakeSparseClient(),  # type: ignore[arg-type]
            session_id="mqa-1h",
            num_hidden_layers=1,
            sink_tokens=0,
            recent_window=4,
            block_size=2,
        )
        d = 16
        # Prefill 2 tokens (values 0, 1), then single-token decode tokens 2, 3, 4, 5.
        k01 = torch.stack([torch.full((d,), 0.0), torch.full((d,), 1.0)], dim=0).view(1, 1, 2, d).to(torch.bfloat16)
        cache.update(k01, k01, layer_idx=0)
        for tok_val in (2.0, 3.0, 4.0, 5.0):
            kt = torch.full((1, 1, 1, d), tok_val, dtype=torch.bfloat16)
            cache.update(kt, kt, layer_idx=0)

        # Must have evicted tokens [0, 1], NOT [2, 3]!
        self.assertEqual(len(offloaded), 1)
        evicted_vals = offloaded[0][0, 0, 0, :, 0].float().tolist()
        self.assertEqual(evicted_vals, [0.0, 1.0])
        lb = cache._layers[0]
        assert lb.recent_k is not None and lb.recent_k_cap is not None
        recent_vals = lb.recent_k[0, 0, :, 0].float().tolist()
        self.assertEqual(recent_vals, [2.0, 3.0, 4.0, 5.0])

        # active_gpu_kv_bytes must count full backing capacity buffers, not just logical views.
        expected_cap_bytes = lb.recent_k_cap.untyped_storage().nbytes() + lb.recent_v_cap.untyped_storage().nbytes()
        self.assertEqual(cache.active_gpu_kv_bytes(), expected_cap_bytes)

    def test_cuda_graph_replay_across_changing_seq_lens(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        from shardiokv_vllm.turboquant_backend import (
            ShardioTurboQuantAttentionImpl,
            ShardioTurboQuantMetadata,
        )
        from shardiokv_vllm.turboquant_kernels import tq_slot_bytes

        torch.manual_seed(55)
        h_q, h_kv, d, bs = 8, 2, 64, 16
        slot_b = tq_slot_bytes(d, "turboquant35")
        scale = 1.0 / math.sqrt(d)
        impl = ShardioTurboQuantAttentionImpl(num_heads=h_q, head_size=d, scale=scale, num_kv_heads=h_kv)
        kv = torch.zeros((4, bs, h_kv, slot_b), dtype=torch.uint8, device="cuda")

        q_buf = torch.randn((1, h_q, d), dtype=torch.bfloat16, device="cuda")
        k_buf = torch.randn((1, h_kv, d), dtype=torch.bfloat16, device="cuda")
        v_buf = torch.randn((1, h_kv, d), dtype=torch.bfloat16, device="cuda")
        out_buf = torch.empty_like(q_buf)
        slot_map = torch.tensor([0], dtype=torch.long, device="cuda")
        bt = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
        seq_lens = torch.tensor([1], dtype=torch.int32, device="cuda")
        meta = ShardioTurboQuantMetadata(
            num_reqs=1,
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=32,
            slot_mapping=slot_map,
            block_table=bt,
            seq_lens=seq_lens,
            query_start_loc_cpu=[0, 1],
            seq_lens_cpu=[],
            is_pure_decode=True,
        )

        # Warmup before capture
        impl.forward(None, q_buf, k_buf, v_buf, kv, meta, output=out_buf)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            impl.forward(None, q_buf, k_buf, v_buf, kv, meta, output=out_buf)
        torch.cuda.synchronize()

        # Replay across increasing sequence lengths (1 -> 2 -> 18) and compare against eager!
        for step in (1, 2, 18):
            q_buf.copy_(torch.randn_like(q_buf))
            k_buf.copy_(torch.randn_like(k_buf))
            v_buf.copy_(torch.randn_like(v_buf))
            slot_map.fill_(step - 1)
            seq_lens.fill_(step)
            g.replay()
            torch.cuda.synchronize()
            graph_out = out_buf.clone()
            eager_out = impl.forward(None, q_buf, k_buf, v_buf, kv, meta)
            self.assertLess((graph_out.float() - eager_out.float()).abs().max().item(), 1e-3)

    def test_strided_slot_mapping_and_bounded_chunked_prefill_memory(self) -> None:
        from shardiokv_vllm.turboquant_kernels import (
            tq_paged_prefill_with_history,
            tq_quantize_and_store_paged,
            tq_slot_bytes,
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        h_q, h_kv, d, bs = 16, 8, 64, 16
        slot_b = tq_slot_bytes(d, "turboquant35")
        kv = torch.zeros((2, bs, h_kv, slot_b), dtype=torch.uint8, device=device)

        # Reproduce Astra P1: strided slot_mapping with logical slots [0, 1] (stride 2 over [0, 99, 1, 99]).
        raw_slots = torch.tensor([0, 3, 1, 3], dtype=torch.int64, device=device)
        strided_slots = raw_slots[::2]  # logical [0, 1], stride 2
        k2 = torch.ones((2, h_kv, d), dtype=torch.bfloat16, device=device)
        v2 = torch.ones((2, h_kv, d), dtype=torch.bfloat16, device=device)
        tq_quantize_and_store_paged(k2, v2, kv, strided_slots, mode="turboquant35")
        self.assertGreater(int(kv[0, 0].sum().item()), 0)
        self.assertGreater(int(kv[0, 1].sum().item()), 0)
        self.assertEqual(int(kv[0, 3].sum().item()), 0, "strided slot_mapping leaked write to slot 3")

        # Invalid slot_mapping cardinality/dtype raises ValueError.
        with self.assertRaises(ValueError):
            tq_quantize_and_store_paged(k2, v2, kv, torch.tensor([0], dtype=torch.int64, device=device))
        with self.assertRaises(ValueError):
            tq_quantize_and_store_paged(k2, v2, kv, torch.tensor([0.0, 1.0], dtype=torch.float32, device=device))

        # Bounded temporary CUDA memory on large chunked prefill (Q=2048, H_q=16, past_len=1).
        if device == "cuda":
            q_big = torch.randn((2048, h_q, d), dtype=torch.bfloat16, device="cuda")
            k_big = torch.randn((2048, h_kv, d), dtype=torch.bfloat16, device="cuda")
            v_big = torch.randn((2048, h_kv, d), dtype=torch.bfloat16, device="cuda")
            bt = torch.tensor([0], dtype=torch.int32, device="cuda")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            out_big = tq_paged_prefill_with_history(
                q_big, k_big, v_big, kv, bt, seq_len=2049, scale=1.0 / math.sqrt(d), mode="turboquant35"
            )
            torch.cuda.synchronize()
            peak_delta_mib = (torch.cuda.max_memory_allocated() - before) / (1024 * 1024)
            self.assertEqual(out_big.shape, (2048, h_q, d))
            self.assertLess(
                peak_delta_mib,
                128.0,
                f"chunked prefill temp CUDA memory {peak_delta_mib:.1f} MiB too large (expected bounded tiled < 128 MiB)",
            )

            # Bounded temporary CUDA memory on first-chunk SWA prefill (past_len=0, Q=4096, sw=512).
            q_swa = torch.randn((4096, 2, 64), dtype=torch.bfloat16, device="cuda")
            k_swa = torch.randn((4096, 2, 64), dtype=torch.bfloat16, device="cuda")
            v_swa = torch.randn((4096, 2, 64), dtype=torch.bfloat16, device="cuda")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before_swa = torch.cuda.memory_allocated()
            out_swa = tq_paged_prefill_with_history(
                q_swa,
                k_swa,
                v_swa,
                kv,
                bt,
                seq_len=4096,
                scale=1.0 / math.sqrt(64),
                mode="turboquant35",
                sliding_window=512,
            )
            torch.cuda.synchronize()
            swa_peak_mib = (torch.cuda.max_memory_allocated() - before_swa) / (1024 * 1024)
            self.assertEqual(out_swa.shape, (4096, 2, 64))
            self.assertLess(
                swa_peak_mib,
                32.0,
                f"first-chunk SWA prefill temp CUDA memory {swa_peak_mib:.1f} MiB too large (expected bounded < 32 MiB)",
            )


if __name__ == "__main__":
    unittest.main()
