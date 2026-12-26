# Shardio KV — Milestone 0 Live Codec Benchmark

- **GPU:** `NVIDIA GeForce RTX 4090 Laptop GPU` (`torch 2.14.0+cu130`)
- **Model:** `Qwen/Qwen3-1.7B` (28L × 8 KVH × 128d = 112.0 KiB/tok BF16)
- **Eval setup:** 8192-tok prefix + 512-tok PPL continuation; 8279-tok multi-needle recall (12 random 6-digit vault codes); protection window = first 4 sinks + last 128 tail tokens; KVTC calibration = 4096 disjoint tokens (`un-RoPE=True`).

| Codec | Packed Ratio | +DEFLATE Ratio | GPU Enc (ms / GB/s) | GPU Dec (ms / GB/s) | KV Cos Sim | PPL (Delta) | Multi-Needle Recall | Calib Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16_baseline` | 1.00× | 1.00× | — | — | 1.00000 | 1.1051 (+0.0000) | **12/12** (100%) | 0.0 MiB |
| `fp8_e4m3` | 1.97× | 1.97× | 30.5 ms (30.8) | 17.5 ms (53.7) | 0.99976 | 1.1050 (-0.0001) | **12/12** (100%) | 0.0 MiB |
| `int4_kivi_g64` | 3.41× | 3.41× | 51.5 ms (18.2) | 32.8 ms (28.6) | 0.99706 | 1.1051 (-0.0000) | **12/12** (100%) | 0.0 MiB |
| `turboquant_3.0b` | 4.71× | 5.17× | 67.3 ms (14.0) | 67.8 ms (13.8) | 0.98969 | 1.1032 (-0.0019) | **11/12** (92%) | 0.0 MiB |
| `turboquant_3.5b_qjl` | 4.05× | 4.39× | 101.1 ms (9.3) | 90.3 ms (10.4) | 0.99119 | 1.1053 (+0.0002) | **12/12** (100%) | 0.0 MiB |
| `turboquant_2.0b` | 6.64× | 7.66× | 66.8 ms (14.1) | 67.8 ms (13.9) | 0.96411 | 60.7144 (+59.6093) | **0/12** (0%) | 0.0 MiB |
| `kvtc_10x` | 8.74× | 9.33× | 55.6 ms (16.9) | 48.3 ms (19.4) | 0.96693 | 1.1050 (-0.0001) | **12/12** (100%) | 58.8 MiB |
| `kvtc_16x` | 12.89× | 14.08× | 46.5 ms (20.2) | 43.5 ms (21.6) | 0.95316 | 1.1050 (-0.0002) | **12/12** (100%) | 42.8 MiB |
| `kvtc_20x` | 15.31× | 16.88× | 44.9 ms (20.9) | 41.9 ms (22.4) | 0.94529 | 1.1098 (+0.0047) | **12/12** (100%) | 36.7 MiB |

> Note: Ratios include all metadata, scales/norms, and the uncompressed sink+tail protection window (132/8192 tokens = 1.6% of a 8192-tok sequence; at 128K tokens the protection window shrinks to 0.1% and effective ratios approach asymptotic codec limits).
