# Shardio KV (`shardiokv`)

An engine-independent, zero-Python Rust external KV-cache storage, transform-coding, and sparse-offload daemon built by Shardio Labs.

## Motivation

Modern long-context inference hits two hard walls on workstation and prosumer GPUs:
1. **Cold/warm storage bloat:** Uncompressed BF16 KV caches consume 16 GiB per 128K Llama-3.1-8B session (40 GiB for 70B), exhausting host RAM across concurrent sessions or parked models.
2. **Engine coupling & Python fragility:** Existing external KV layers couple tightly to specific PyTorch/vLLM/SGLang C++ ABI builds and omit non-Python engines (`llama.cpp`, `TensorFold`).

`shardiokv` decouples KV-cache storage, compression, and isolation into a single compiled Rust daemon speaking a length-prefixed JSON control plane over authenticated Unix Domain Sockets (`0700` dir, `0600` socket, `SO_PEERCRED`, constant-time launch token) paired with zero-copy Linux `memfd` (`SCM_RIGHTS`) data slabs.

## `v0.1.0` Support Matrix (Honest Qualification Status)

> CPU and synthetic unit tests are **not** live GPU qualification. Each tier below states its exact verification level.

| Target / Capability | `v0.1.0` Tier | Verification |
|---|---|---|
| **vLLM `0.35.0–0.36.0` (`TP=1`)** (`ShardioKVConnector`) | **Supported (Live-GPU Qualified)** | Live RTX 4090 (`Qwen3-1.7B` BF16/FP8, `TurboQuant35`, `KVTC` + L2 spill, `cumem` sleep/wake + `PURGE(Salt)`) & live GB10 (`Qwen3.8-27B-NVFP4` 4K–32K + thrash, `Qwen4-35B-A3B-NVFP4` 5-turn 38K agentic GDN+QSA+PLE) |
| **SGLang `1.0.1` (`TP=1`)** (`ShardioHiCacheStorage`) | **Supported (Live-GPU Qualified)** | Live RTX 4090 (`Qwen3-1.7B` BF16 & `fp8_e4m3` dynamic L3). *Note: deployment-scoped cache; per-request `cache_salt` awaits SGLang upstream support.* |
| **C-ABI (`libshardiokv_client.so`) + `shardiokv-llamacpp-slot`** | **Experimental Preview** | Live RTX 4090 against unmodified `llama-server` (`LFM2.5-24B-A2B-Q4_0`, `4.4×` prefill speedup) |
| **Multi-GPU `TP > 1`** | **Experimental Preview** | Per-connection `(conn_id, pool_id)` pool & op isolation verified in multi-connection daemon tests; live multi-GPU run pending |
| **Phase 2 `Super-Box (B=64)` / `DC-Box (B=16)` + Async Prefetch SDK** | **Experimental Preview** | Native 64K–1M exact Top-UB benchmark (`5.3×–6.0×` faster scan, `99.99%` leaf pruning) + RTX 4090 synthetic 64K NVMe prefetch bench (`60.7×` p99 stall reduction); live 1M vLLM `HiSparseConnector` serving deferred to `v0.2.0` |
| **`CUDA IPC` pools, native Rust `Fp8E4m3`, in-process `llama.cpp`/TensorFold hooks** | **Deferred to `v0.2.0`** | Reserved in protocol/roadmap; `PoolKind::CudaIpc` returns `unsupported_pool` in `v0.1.0` |

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the codec analysis and wire-protocol specification, and [NOTICE](NOTICE) for third-party / paper attributions.

- **`crates/shardiokv-core`**: Canonical BLAKE3 `ChunkKey` derivation, `KvLayoutFingerprint`, `ChannelKind` (enforcing lossless storage for hybrid GDN/SSM/PLE recurrent states and sink/tail protection windows), `RetentionMode::Zero` guards, 2-level `Super-Box (B=64)` + `DC-Box (B=16)` sparse index, and wire-v1 types.
- **`crates/shardiokv-ipc`**: Minimal zero-bloat UDS `SCM_RIGHTS` (`MSG_CMSG_CLOEXEC`) + `fstat`-validated `memfd` (`MappedPool`) transport crate shared by the daemon and C-ABI client.
- **`crates/shardiokv-daemon`**: Standalone zero-Python Rust daemon (`SIGTERM`/`SIGINT` graceful shutdown, per-connection `(conn_id, pool_id)` pools, true L1 LRU with `BatchExists→StartLoad` read-lease pinning, atomic `0600` L2 NVMe spillover with `--l2-max-mib` & `POSIX_FADV_DONTNEED`, native `TurboQuant35`, runtime-`dlopen` cuBLAS/CPU `KVTC` with `--kvtc-device auto|cpu|cuda`, and lock-free Rayon async save/prefetch).
- **`crates/shardiokv-capi` + `cpp/shardiokv_llamacpp/`**: Zero-Python C-ABI shared library (`libshardiokv_client.so` + `include/shardiokv.h`) and standalone C++17 `llama-server` slot bridge (`shardiokv-llamacpp-slot`).
- **Python package (`pyproject.toml`, zero compiled C++/PyTorch ABI deps)**:
  - `shardiokv_vllm`: `ShardioKVConnector` (`KVConnectorBase_V1`, fail-open RPC guards, `HelloAck` `calib_digest` binding) + `ShardioSparseOffloadClient`.
  - `shardiokv_sglang`: `ShardioHiCacheStorage` (`HiCacheStorage` dynamic L3 backend, fail-open RPC guards).
  - `shardiokv_calibrate`: Self-contained `shardiokv-calibrate` CLI generating `.skvcalib` artifacts for `--codec kvtc`.

## Live GPU Highlights

### 1. Live vLLM 0.36.0 (`RTX 4090 Laptop`, `Qwen/Qwen3-1.7B`)
Verified via [test_live_vllm_server_e2e.py](python/tests/test_live_vllm_server_e2e.py) (`enable_prefix_caching=False`, chunk 0 verbatim):

| Codec in `shardiokv-daemon` | Stored Bytes (`raw → compressed`) | Overall / Compressed Ratio | External Hits | Warm Recall | `cache_salt` Leaks | Daemon Decode p50 |
|---|---:|---:|---:|---:|---:|---:|
| `Passthrough` | 95.42 MB → 95.42 MB | 1.00× / 1.00× | **364/364** | **Exact** | **0** | ~0.05 ms |
| `TurboQuant35` (zero-calib, Rust CPU) | 95.42 MB → 29.02 MB | **3.29×** / **4.06×** | **364/364** | **Exact** | **0** | 3.02 ms |
| `KvtcPerLayer` (`16×` calib, **cuBLAS**) | 95.42 MB → **12.51 MB** | **7.63×** / **17.04×** | **364/364** | **Exact** | **0** | **0.85 ms** |

### 2. Live GB10 Hybrid Agentic Serving (`Qwen4-35B-A3B-NVFP4`, 30 GDN + 10 QSA + PLE)
5-turn 38K agentic coding + subagent fork workflow ([gb10-qwen4-35b-agentic-before-after.json](bench/e2e_before_after/results/gb10-qwen4-35b-agentic-before-after.json)):
- **5/5 exact pass**, **`28.36 s`** total vs `61.96 s` raw (`41.13 s` steady-state), **`6,916 tok/s` (`1.88×`)** on the T5 subagent fork, **`461 MB`** across 4 branching checkpoints (`6.47×` vs naive), **`0`** cross-salt leaks.

### 3. Live SGLang 1.0.1 & `llama.cpp` 1.2.0 (`RTX 4090 Laptop`)
- **SGLang 1.0.1 `HiCacheStorage`** ([test_live_sglang_hicache_e2e.py](python/tests/test_live_sglang_hicache_e2e.py)): `Qwen3-1.7B` BF16 `4.33×` (`58.22 / 252 MB`, `21` L3 hits after `/flush_cache`) & `fp8_e4m3` (`35` hits, bit-exact).
- **`llama.cpp` 1.2.0 `llama-server`** ([test_live_llamacpp_slot_e2e.py](python/tests/test_live_llamacpp_slot_e2e.py)): `LFM2.5-24B-A2B-Q4_0` `24.70 MB` saved in `98.7 ms`, restored in `104.6 ms` (`380.7 ms → 86.9 ms` = `4.4×` prefill), `0` cross-salt leaks.

## Quickstart

```bash
# 1. Build & test Rust daemon + C-ABI library
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo build --release --workspace --locked

# 2. Install zero-ABI Python connectors (+ optional KVTC calibrator)
pip install .
# pip install ".[calibrate]"   # adds numpy, torch, transformers for shardiokv-calibrate

# 3. Optional: build standalone C++17 llama-server slot adapter
make -C cpp/shardiokv_llamacpp

# 4. Run shardiokv-daemon
shardiokv-daemon --version
shardiokv-daemon \
  --socket /tmp/shardiokv/shardiokv.sock \
  --token-file /tmp/shardiokv/launch.token \
  --l1-mib 4096 \
  --l2-dir /tmp/shardiokv/l2 \
  --l2-max-mib 16384 \
  --codec turboquant35
```

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
