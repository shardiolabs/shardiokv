# Shardio KV (`shardiokv`)

An engine-independent, Rust + CUDA external KV-cache storage, transform-coding, and sparse-offload daemon built by Shardio Labs.

## Motivation

Modern long-context inference hits two hard walls on prosumer and workstation GPUs:
1. **Cold/warm storage bloat:** Uncompressed BF16 KV caches consume 16 GiB per 128K Llama-3.1-8B session (40 GiB for 70B), exhausting host RAM across concurrent sessions or parked models.
2. **Engine coupling & Python fragility:** Existing external KV layers couple tightly to specific PyTorch/vLLM/SGLang ABI versions and omit non-Python engines (`llama.cpp`, `TensorFold`).

`shardiokv` decouples KV-cache storage, compression, and isolation into a single compiled Rust + CUDA daemon speaking a zero-copy UDS + `CUDA IPC` / `memfd` wire protocol to thin engine connector shims.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete Phase B codec analysis and Phase A wire-protocol specification.

- **Core crate (`crates/shardiokv-core`)**: Canonical BLAKE3 `ChunkKey` derivation with mandatory `cache_salt`, `model_digest`, `kv_layout_fingerprint`, `channel_kind` (enforcing lossless storage for hybrid GDN/SSM recurrent states and sink/tail protection windows), `RetentionMode::Zero` guards, `DC-Box` (`B=16` exact `[bmin, bmax]` + midpoint sparse block index), `KvCodec` trait, and `WireRequest`/`WireResponse` v1 types.
- **Rust daemon (`crates/shardiokv-daemon`)**: Standalone zero-Python UDS server (`0700` dir, `0600` socket, `SO_PEERCRED` UID verification, constant-time launch-token auth) with zero-copy `memfd` (`SCM_RIGHTS`) shared memory pools, synchronous hard per-salt quotas, LRU eviction + optional `0600` L2 NVMe spillover (`posix_fadvise(POSIX_FADV_DONTNEED)`), native Rust `TurboQuant35`, runtime `dlopen` **cuBLAS GPU-accelerated `KVTC`** (with `rayon` CPU fallback), Phase 2 `DC-Box` sparse block RPCs, and clean `UnregisterPool` sleep/wake survival.
- **Engine connector shims (zero PyTorch C++ ABI build)**:
  - **vLLM 0.36.0 (`python/shardiokv_vllm/`)**: live `KVConnectorBase_V1` + Phase 2 `ShardioSparseOffloadClient` (`HiSparse` / `DC-Box` bridge).
  - **SGLang 1.0.1 (`python/shardiokv_sglang/`)**: live `HiCacheStorage` L3 backend talking to the exact same Rust daemon.
- **Pluggable codecs**:
  - `Passthrough` — mandatory lossless channel for hybrid recurrent states (e.g. Qwen4-35B-A3B Gated DeltaNet layers) and sink/tail tokens.
  - `TurboQuantStorage` (arXiv:2504.19874) — zero-calibration day-1 default (chunk-centered orthogonal rotation + 3-bit Lloyd-Max + 1-bit QJL).
  - `KvtcStorage` (arXiv:2511.01815) — calibrated high-density tier (un-RoPE + per-layer PCA on cuBLAS GPU + DP bit allocation + `flate2` DEFLATE).
- **Milestone 0 benchmark (`bench/m0_codec_bench/`)**: End-to-end live-model GPU benchmark plus independent RTX 4090 CUDA MLA baseline ([rtx4090-hkv-cuda-mla-baseline.md](bench/m0_codec_bench/results/rtx4090-hkv-cuda-mla-baseline.md)).
- **KVTC calibration CLI (`python/shardiokv_calibrate.py`)**: One-time per-model un-RoPE + per-layer PCA calibration tool writing compact `.skvcalib` binary artifacts consumed directly by `shardiokv-daemon --codec kvtc --kvtc-calib <path>` (zero Python inside the daemon).

## Live Multi-Engine E2E Results (`RTX 4090 Laptop`)

### 1. Live vLLM 0.36.0 + `shardiokv-daemon` (`Qwen/Qwen3-1.7B`)

Verified via [test_live_vllm_server_e2e.py](python/tests/test_live_vllm_server_e2e.py) with `enable_prefix_caching=False` (100% of warm KV hits loaded from `shardiokv-daemon` over UDS + zero-copy `memfd`, chunk 0 protected verbatim as `SinkTailVerbatim`, secret passcode `SHARDIO-849201` buried inside middle compressed chunks):

| Codec in `shardiokv-daemon` | Stored Bytes (`raw → compressed`) | Overall / Compressed-Chunk Ratio | External Hits | Warm Recall | `cache_salt` Isolation | Daemon Decode p50 |
|---|---:|---:|---:|---:|---:|---:|
| `Passthrough` | 95.42 MB → 95.42 MB | 1.00× / 1.00× | **364/364** | **Exact** (`SHARDIO-849201`) | **0 leaks** | ~0.05 ms |
| `TurboQuant35` (zero-calib, CPU Rust) | 95.42 MB → 29.02 MB | **3.29×** / **4.06×** | **364/364** | **Exact** (`SHARDIO-849201`) | **0 leaks** | 3.02 ms |
| `KvtcPerLayer` (`16×` calib, **cuBLAS GPU**) | 95.42 MB → **12.51 MB** | **7.63×** / **17.04×** | **364/364** | **Exact** (`SHARDIO-849201`) | **0 leaks** | **0.85 ms** *(47.5× faster than CPU)* |

### 2. SGLang 1.0.1 `HiCacheStorage` & Phase 2 `DC-Box` Compressed NVMe Sparse Offload

- **SGLang 1.0.1 `HiCacheStorage`** ([test_sglang_hicache_e2e.py](python/tests/test_sglang_hicache_e2e.py)): `PASS` on CUDA against the exact same `shardiokv-daemon` binary — `4.06×` compression, `min_cos = 0.99799`, strict `cache_salt` isolation.
- **Phase 2 `DC-Box` Compressed NVMe Sparse Offload** ([test_sparse_dcbox_e2e.py](python/tests/test_sparse_dcbox_e2e.py)): `16,384` tokens (`1,024` `B=16` blocks) spilled to `0600` L2 NVMe (`POSIX_FADV_DONTNEED`) at **`3.40×` compressed** — **`99.41%` block pruning**, **`8/8` planted needles**, **`8/8` cross-block `[-1..+4]` spans**, **`37.2 ms`** avg query, strict `cache_salt` isolation.

## Milestone 0 Live GPU Results (`RTX 4090 Laptop`, `Qwen/Qwen3-1.7B`)

Measured on `Qwen/Qwen3-1.7B` (28L × 8 KVH × 128d = 112 KiB/tok BF16; 8,192-tok prefix + 512-tok PPL continuation; 8,279-tok 12-needle exact recall; first 4 sinks + last 128 tail tokens protected verbatim; KVTC calibrated on 4,096 disjoint tokens with exact `un-RoPE` verified to `6.10e-05`). Full data in [rtx4090-qwen3-1.7b-m0.md](bench/m0_codec_bench/results/rtx4090-qwen3-1.7b-m0.md) and [rtx4090-qwen3-1.7b-m0.json](bench/m0_codec_bench/results/rtx4090-qwen3-1.7b-m0.json).

| Codec | Packed Ratio | +DEFLATE Ratio | GPU Enc (ms / GB/s) | GPU Dec (ms / GB/s) | PPL (Delta) | Multi-Needle Recall | Calib Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_baseline` | 1.00× | 1.00× | — | — | 1.1051 (+0.0000) | **12/12** (100%) | 0.0 MiB |
| `fp8_e4m3` | 1.97× | 1.97× | 30.5 ms (30.8) | 17.5 ms (53.7) | 1.1050 (-0.0001) | **12/12** (100%) | 0.0 MiB |
| `int4_kivi_g64` | 3.41× | 3.41× | 51.5 ms (18.2) | 32.8 ms (28.6) | 1.1051 (-0.0000) | **12/12** (100%) | 0.0 MiB |
| `turboquant_3.0b` | 4.71× | 5.17× | 67.3 ms (14.0) | 67.8 ms (13.8) | 1.1032 (-0.0019) | **11/12** (92%) | 0.0 MiB |
| `turboquant_3.5b_qjl` | 4.05× | 4.39× | 101.1 ms (9.3) | 90.3 ms (10.4) | 1.1053 (+0.0002) | **12/12** (100%) | 0.0 MiB |
| `turboquant_2.0b` | 6.64× | 7.66× | 66.8 ms (14.1) | 67.8 ms (13.9) | 60.7144 (+59.61) | **0/12** (0%) | 0.0 MiB |
| `kvtc_10x` | 8.74× | 9.33× | 55.6 ms (16.9) | 48.3 ms (19.4) | 1.1050 (-0.0001) | **12/12** (100%) | 58.8 MiB (0.85s) |
| `kvtc_16x` | 12.89× | 14.08× | 46.5 ms (20.2) | 43.5 ms (21.6) | 1.1050 (-0.0002) | **12/12** (100%) | 42.8 MiB (0.64s) |
| `kvtc_20x` | 15.31× | **16.88×** | 44.9 ms (20.9) | 41.9 ms (22.4) | 1.1098 (+0.0047) | **12/12** (100%) | 36.7 MiB (0.63s) |

Key empirical takeaways from M0:
- **Per-chunk mean centering is mandatory for TurboQuant on QK-Norm / Qwen3 Keys:** uncentered 3-bit Haar rotation collapsed PPL to `1920.65` due to per-channel Key DC bias; adding per-chunk FP16 mean subtraction restored PPL to `1.1053` and `12/12` recall (with 1-bit QJL recovering the 1 needle dropped by pure 3-bit MSE).
- **KVTC dominates high-density offloaded storage:** `kvtc_16x` delivers **14.08×** at `-0.0002` PPL delta and `12/12` recall; `kvtc_20x` delivers **16.88×** at 8K (~19.5× asymptotically at 128K) with `+0.0047` PPL delta, `12/12` recall, `22.4 GB/s` PyTorch-eager GPU decode, and `0.63s` one-time calibration.

## Quickstart

```bash
# Run Rust core tests and clippy
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Run Milestone 0 live GPU codec benchmark
python bench/m0_codec_bench/run_bench.py \
  --model Qwen/Qwen3-1.7B \
  --calib-tokens 4096 \
  --ppl-prefix-tokens 8192 \
  --niah-tokens 8192
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
