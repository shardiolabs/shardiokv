# Independent RTX 4090 CUDA MLA Baseline — `ashhart/HKV` (`v0.2.0`, MIT)

Measured on idle `NVIDIA GeForce RTX 4090 Laptop GPU` (16 GiB VRAM, `torch 2.14.0+cu130`, Linux NVMe with `posix_fadvise(POSIX_FADV_DONTNEED)`) running `ashhart/HKV`'s `scripts/bench_cuda_mla.py` (`610,000` tokens × `8` MLA layers, `r_kv=512`, `d_pe=64`, `H=16`, `bfloat16`, `B=16` `DC-Box`).

Receipts:
- [rtx4090-hkv-cuda-mla-610k-8l.json](rtx4090-hkv-cuda-mla-610k-8l.json) (`--box-scan-device auto -> cpu`)
- [rtx4090-hkv-cuda-mla-610k-8l-cudascan.json](rtx4090-hkv-cuda-mla-610k-8l-cudascan.json) (`--box-scan-device cuda`)

| Metric (`610,000 tok × 8L MLA`) | HKV CUDA (`--box-scan-device cpu`, default) | HKV CUDA (`--box-scan-device cuda`) |
|---|---:|---:|
| Prefill + NVMe stream | 12.45 s (48,994 tok/s) | 12.62 s (48,322 tok/s) |
| Dense FP16 Full KV | 5,361.33 MiB | 5,361.33 MiB |
| GPU KV VRAM (`O(1)`) | **4.657 MiB** (1,151.3×) | **4.657 MiB** (1,151.3×) |
| Permanent Host RAM | **0.000 MiB** | **0.000 MiB** |
| NVMe Disk (`.blk` + `.box`) | 3,051.50 MiB (`2,715.5 + 336.0`) | 3,051.50 MiB (`2,715.5 + 336.0`) |
| Cold Session Open | 9.96 ms | 10.09 ms |
| **Cold First Query (8 layers)** | **1,327.64 ms** (`166 ms/layer`) | **773.32 ms** (`96.7 ms/layer`, **1.72× faster**) |
| **Extrapolated 60L DeepSeek Cold TTFT** | ~10.0 s | ~5.8 s |
| PCIe KV Transferred (8 layers) | 1.024 MiB (`5,238×` less) | 1.025 MiB (`5,230×` less) |
| Box-Bound Prune Ratio | 99.83% | 99.83% |
| Planted Needle & `[-1..+4]` Span Recall | **64/64 (100%)** | **64/64 (100%)** |
| Head-0 Output Cosine | 0.99997 | 0.99997 |

## Design Takeaways for `shardiokv`
1. **`DC-Box` (`UB ∪ Midpoint`, `B=16`) works on NVIDIA CUDA as advertised:** 99.83% pruning, 100% planted needle & cross-block span recall, and 5,230× PCIe transfer reduction — adopted as `shardiokv-core::dcbox` for Phase 2 sparse offload.
2. **Where `shardiokv` improves on HKV's Python/Linux path:**
   - **Cold disk size & I/O:** HKV stores uncompressed `int8` blocks (`3.05 GiB` for 8 layers = `~22.9 GiB` for 60 layers at 610K). Pairing `DC-Box` with `shardiokv`'s `TurboQuant35` (`4.4×`) / `KVTC` (`14–20×`) shrinks cold NVMe footprint 2–10×.
   - **Cold TTFT bottleneck:** HKV's Linux synchronous Python `.box` scan + `os.pread` costs `96.7–166 ms/layer` (`~5.8–10.0 s` across 60 layers). Moving the store to Rust (`shardiokv-daemon`) with `io_uring` `O_DIRECT` + layer-by-layer async pipelining (`start_load` / `wait_layer`) targets overlapping Layer `N+1` box scan with Layer `N` attention.
