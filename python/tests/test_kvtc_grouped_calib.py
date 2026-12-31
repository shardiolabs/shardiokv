"""Tests for cross-layer grouped KVTC calibration (`--group-size`, `--shared-basis`) and v2 `.skvcalib` Rust roundtrip."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch

    _HAS_TORCH_NP = True
except Exception:
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    _HAS_TORCH_NP = False


def _find_daemon_bin() -> Path | None:
    root = Path(__file__).resolve().parents[2]
    for profile in ("debug", "release"):
        cand = root / "target" / profile / "shardiokv"
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


@unittest.skipUnless(_HAS_TORCH_NP, "PyTorch + NumPy required for KVTC calibration tests")
class TestKvtcGroupedCalib(unittest.TestCase):
    def test_cross_layer_joint_dp_reallocates_bits_and_v2_shared_basis_roundtrips_daemon(self) -> None:
        from shardiokv_calibrate.cli import KvtcPerLayerCalibrator, write_skvcalib
        from shardiokv_vllm.client import MemfdPool, ShardioKvClient, derive_chunk_key

        torch.manual_seed(99)
        n_layers, n_kv_heads, seq_len, head_dim = 4, 2, 256, 32
        d_cat = n_kv_heads * head_dim

        # Shared low-rank subspace across 4 layers with heterogeneous per-layer energy
        # (layer 3 = high-energy donor/anchor; layers 0..2 = lower-energy correlated layers).
        shared_u, _ = torch.linalg.qr(torch.randn(d_cat, 12))
        layer_scales = [0.25, 0.35, 0.50, 2.50]
        kv_data = torch.zeros((n_layers, 2, n_kv_heads, seq_len, head_dim), dtype=torch.bfloat16)
        for l_idx, sc in enumerate(layer_scales):
            for is_v in (0, 1):
                z = torch.randn(seq_len, 12) * sc
                mat = z @ shared_u.T + torch.randn(seq_len, d_cat) * (0.02 * sc)
                kv_data[l_idx, is_v] = mat.reshape(seq_len, n_kv_heads, head_dim).permute(1, 0, 2).to(torch.bfloat16)

        cal_v1_ind = KvtcPerLayerCalibrator(target_ratio=8.0, use_unrope=False, group_size=1)
        cal_v1_ind.calibrate(kv_data)

        cal_v1_joint = KvtcPerLayerCalibrator(target_ratio=8.0, use_unrope=False, group_size=4, shared_basis=False)
        cal_v1_joint.calibrate(kv_data)

        cal_v2_shared = KvtcPerLayerCalibrator(target_ratio=8.0, use_unrope=False, group_size=4, shared_basis=True)
        cal_v2_shared.calibrate(kv_data)

        # Joint cross-layer greedy allocation must assign strictly more total bits to high-energy layer 3 than low-energy layer 0!
        bits_l0 = int(cal_v1_joint.calib_k[0].bit_alloc.sum())
        bits_l3 = int(cal_v1_joint.calib_k[3].bit_alloc.sum())
        self.assertGreater(bits_l3, bits_l0, f"expected layer 3 ({bits_l3}b) > layer 0 ({bits_l0}b)")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_v1 = root / "calib_v1.skvcalib"
            p_v2 = root / "calib_v2.skvcalib"
            raw_v1 = write_skvcalib(
                p_v1,
                cal_v1_joint,
                n_layers=n_layers,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                rope_theta=1_000_000.0,
                use_unrope=False,
                target_ratio=8.0,
            )
            raw_v2 = write_skvcalib(
                p_v2,
                cal_v2_shared,
                n_layers=n_layers,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                rope_theta=1_000_000.0,
                use_unrope=False,
                target_ratio=8.0,
            )
            # v2 shared-basis calibration file must be significantly smaller than v1!
            self.assertLess(len(raw_v2), len(raw_v1))

            # Verify the real Rust daemon loads v2 `.skvcalib` and roundtrips encode/decode cleanly!
            bin_path = _find_daemon_bin()
            if bin_path is None:
                self.skipTest("shardiokv binary not built")
            sock = root / "s.sock"
            tok_file = root / "launch.token"
            tok_hex = "cd" * 32
            tok_file.write_text(tok_hex, encoding="utf-8")
            os.chmod(tok_file, 0o600)
            t_chunk = 32
            slot_bytes = 2 * n_kv_heads * t_chunk * head_dim * 2
            proc = subprocess.Popen(
                [
                    str(bin_path),
                    "serve",
                    "--socket",
                    str(sock),
                    "--token-file",
                    str(tok_file),
                    "--codec",
                    "kvtc",
                    "--kvtc-calib",
                    str(p_v2),
                    "--kvtc-device",
                    "cpu",
                    "--head-dim",
                    str(head_dim),
                    "--n-kv-heads",
                    str(n_kv_heads),
                    "--slot-bytes",
                    str(slot_bytes),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    if sock.exists():
                        break
                    if proc.poll() is not None:
                        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                        raise RuntimeError(f"kvtc v2 daemon exited early: {err}")
                    time.sleep(0.05)
                self.assertTrue(sock.exists())

                client = ShardioKvClient(sock, tok_hex)
                pool = MemfdPool(4, slot_bytes, name="kvtc_v2_test")
                try:
                    client.hello(
                        engine_id="kvtc-v2-test",
                        layout={
                            "engine_kind": "vllm",
                            "dtype": "bf16",
                            "layout_tag": "K_THEN_V_NHD",
                            "tp_size": 1,
                            "kv_rank": 0,
                            "head_dim": head_dim,
                            "n_kv_heads": n_kv_heads,
                        },
                        preferred_codec="KvtcPerLayer",
                    )
                    client.register_memfd_pool(1, pool)

                    # Save and reload ALL 4 layers through Rust v2 KVTC codec and check
                    # aggregate compression ratio + layer-3 anchor fidelity.
                    total_raw = 0
                    total_comp = 0
                    layer_ratios = []
                    for lid in range(n_layers):
                        sample = kv_data[lid, :, :, :t_chunk, :].contiguous()  # [2, H, T, D]
                        raw_in = sample.view(torch.uint8).numpy().tobytes()
                        pool.write_slot(0, raw_in)
                        key = derive_chunk_key(
                            model_digest=b"\x11" * 32,
                            layout_digest=b"\x22" * 32,
                            channel_kind="AttentionKv",
                            codec_id="KvtcPerLayer",
                            layer_group_id=lid,
                            token_ids=list(range(t_chunk)),
                            cache_salt=b"kvtc-v2",
                        )
                        op_id = client.start_save(
                            [
                                {
                                    "key": key,
                                    "channel": "AttentionKv",
                                    "pool_id": 1,
                                    "slot_ids": [0],
                                    "layer_group_id": lid,
                                    "rope_offset": 0,
                                    "cache_salt": list(b"kvtc-v2"),
                                    "model_digest": [0x11] * 32,
                                }
                            ]
                        )
                        raw_b, comp_b = client.wait_save(op_id)
                        total_raw += raw_b
                        total_comp += comp_b
                        layer_ratios.append(raw_b / max(1, comp_b))

                        client.start_load(
                            request_id=f"r-{lid}",
                            transfers=[
                                {
                                    "key": key,
                                    "channel": "AttentionKv",
                                    "pool_id": 1,
                                    "slot_ids": [1],
                                    "layer_group_id": lid,
                                    "rope_offset": 0,
                                    "cache_salt": list(b"kvtc-v2"),
                                    "model_digest": [0x11] * 32,
                                }
                            ],
                        )
                        raw_out = pool.read_slot(1)
                        rec = torch.frombuffer(bytearray(raw_out), dtype=torch.bfloat16).reshape(sample.shape)
                        if lid == 3:
                            cos = torch.nn.functional.cosine_similarity(
                                sample.float().reshape(-1), rec.float().reshape(-1), dim=0
                            ).item()
                            self.assertGreater(
                                cos, 0.99, f"expected near-lossless v2 KVTC cosine on anchor layer 3, got {cos:.4f}"
                            )

                    agg_ratio = total_raw / max(1, total_comp)
                    self.assertGreater(
                        agg_ratio, 6.0, f"expected high aggregate v2 KVTC ratio across 4 layers, got {agg_ratio:.2f}x"
                    )
                    # Low-energy layer 0 should compress strictly more aggressively than anchor layer 3!
                    self.assertGreater(
                        layer_ratios[0],
                        layer_ratios[3],
                        f"expected layer 0 ratio ({layer_ratios[0]:.2f}x) > layer 3 ({layer_ratios[3]:.2f}x)",
                    )
                finally:
                    pool.close()
                    client.close()
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

    def test_shared_basis_singleton_final_group_and_invalid_group_size_rejected(self) -> None:
        from shardiokv_calibrate.cli import KvtcPerLayerCalibrator, write_skvcalib
        from shardiokv_vllm.client import MemfdPool, ShardioKvClient, derive_chunk_key

        # Validation: invalid group_size and shared_basis without group_size >= 2 must fail.
        for bad_g in (0, -2, 256):
            with self.assertRaises(ValueError):
                KvtcPerLayerCalibrator(target_ratio=8.0, group_size=bad_g)
        with self.assertRaises(ValueError):
            KvtcPerLayerCalibrator(target_ratio=8.0, group_size=1, shared_basis=True)

        # Uneven layer count (3 layers, group_size=2 -> group 0 has 2 layers, final group 1 is singleton).
        torch.manual_seed(101)
        n_layers, n_kv_heads, seq_len, head_dim = 3, 2, 128, 32
        kv_data = torch.randn((n_layers, 2, n_kv_heads, seq_len, head_dim), dtype=torch.bfloat16)
        cal = KvtcPerLayerCalibrator(target_ratio=8.0, use_unrope=False, group_size=2, shared_basis=True)
        cal.calibrate(kv_data)
        self.assertEqual(len(cal.calib_k), 3)
        self.assertEqual(len(cal.group_bases_k), 2)
        self.assertEqual(len(cal.group_bases_v), 2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_v2 = root / "uneven_v2.skvcalib"
            raw = write_skvcalib(
                p_v2,
                cal,
                n_layers=n_layers,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                rope_theta=1_000_000.0,
                use_unrope=False,
                target_ratio=8.0,
            )
            self.assertGreater(len(raw), 32)

            bin_path = _find_daemon_bin()
            if bin_path is None:
                return
            sock = root / "s.sock"
            tok_file = root / "launch.token"
            tok_hex = "ef" * 32
            tok_file.write_text(tok_hex, encoding="utf-8")
            os.chmod(tok_file, 0o600)
            t_chunk = 16
            slot_bytes = 2 * n_kv_heads * t_chunk * head_dim * 2
            proc = subprocess.Popen(
                [
                    str(bin_path),
                    "serve",
                    "--socket",
                    str(sock),
                    "--token-file",
                    str(tok_file),
                    "--codec",
                    "kvtc",
                    "--kvtc-calib",
                    str(p_v2),
                    "--kvtc-device",
                    "cpu",
                    "--head-dim",
                    str(head_dim),
                    "--n-kv-heads",
                    str(n_kv_heads),
                    "--slot-bytes",
                    str(slot_bytes),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                deadline = time.time() + 10.0
                while time.time() < deadline and not sock.exists():
                    if proc.poll() is not None:
                        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                        raise RuntimeError(f"daemon exited early: {err}")
                    time.sleep(0.05)
                self.assertTrue(sock.exists())
                client = ShardioKvClient(sock, tok_hex)
                pool = MemfdPool(2, slot_bytes, name="kvtc_v2_singleton")
                try:
                    client.hello(
                        engine_id="kvtc-singleton",
                        layout={
                            "engine_kind": "vllm",
                            "dtype": "bf16",
                            "layout_tag": "K_THEN_V_NHD",
                            "tp_size": 1,
                            "kv_rank": 0,
                            "head_dim": head_dim,
                            "n_kv_heads": n_kv_heads,
                        },
                        preferred_codec="KvtcPerLayer",
                    )
                    client.register_memfd_pool(1, pool)
                    # Exercise the final singleton group's layer (layer_id=2).
                    sample = kv_data[2, :, :, :t_chunk, :].contiguous()
                    pool.write_slot(0, sample.view(torch.uint8).numpy().tobytes())
                    key = derive_chunk_key(
                        model_digest=b"\x33" * 32,
                        layout_digest=b"\x44" * 32,
                        channel_kind="AttentionKv",
                        codec_id="KvtcPerLayer",
                        layer_group_id=2,
                        token_ids=list(range(t_chunk)),
                        cache_salt=b"singleton",
                    )
                    op_id = client.start_save(
                        [
                            {
                                "key": key,
                                "channel": "AttentionKv",
                                "pool_id": 1,
                                "slot_ids": [0],
                                "layer_group_id": 2,
                                "rope_offset": 0,
                                "cache_salt": list(b"singleton"),
                                "model_digest": [0x33] * 32,
                            }
                        ]
                    )
                    client.wait_save(op_id)
                    client.start_load(
                        request_id="singleton-l2",
                        transfers=[
                            {
                                "key": key,
                                "channel": "AttentionKv",
                                "pool_id": 1,
                                "slot_ids": [1],
                                "layer_group_id": 2,
                                "rope_offset": 0,
                                "cache_salt": list(b"singleton"),
                                "model_digest": [0x33] * 32,
                            }
                        ],
                    )
                    rec = torch.frombuffer(bytearray(pool.read_slot(1)), dtype=torch.bfloat16).reshape(sample.shape)
                    self.assertEqual(rec.shape, sample.shape)
                finally:
                    pool.close()
                    client.close()
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

    def test_grouped_kvtc_respects_total_bit_budget_under_extreme_imbalance(self) -> None:
        from shardiokv_calibrate.cli import KvtcPerLayerCalibrator

        torch.manual_seed(77)
        n_layers, n_kv_heads, seq_len, head_dim = 2, 1, 128, 32
        d_cat = n_kv_heads * head_dim
        kv = torch.zeros((n_layers, 2, n_kv_heads, seq_len, head_dim), dtype=torch.bfloat16)
        # Layer 0 has massive variance; Layer 1 has near-zero variance.
        kv[0] = torch.randn((2, n_kv_heads, seq_len, head_dim), dtype=torch.bfloat16) * 20.0
        kv[1] = torch.randn((2, n_kv_heads, seq_len, head_dim), dtype=torch.bfloat16) * 1e-3

        # target_ratio=16 -> target_avg_bits = 1.0 -> budget across 2 layers * 32 dims = 64 bits.
        for shared in (False, True):
            cal = KvtcPerLayerCalibrator(
                target_ratio=16.0, use_unrope=False, group_size=2, shared_basis=shared
            )
            cal.calibrate(kv)
            for store in (cal.calib_k, cal.calib_v):
                per_layer = [int(c.bit_alloc.sum()) for c in store]
                self.assertTrue(
                    all(b >= 1 for b in per_layer),
                    f"shared={shared}: every layer must keep >= 1 active bit, got {per_layer}",
                )
                self.assertLessEqual(
                    sum(per_layer),
                    n_layers * d_cat,
                    f"shared={shared}: total bits {per_layer} exceeded budget {n_layers * d_cat}",
                )

        # Extreme target_ratio=4096 (0-bit budget) must raise ValueError instead of emitting
        # an invalid zero-active-bit calibration artifact rejected by the Rust parser.
        for shared in (False, True):
            cal_zero = KvtcPerLayerCalibrator(
                target_ratio=4096.0, use_unrope=False, group_size=2, shared_basis=shared
            )
            with self.assertRaises(ValueError):
                cal_zero.calibrate(kv)


if __name__ == "__main__":
    unittest.main()
