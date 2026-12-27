# Shardio KV v0.4.0

Phase 2 live constant-VRAM (`O(1)`) sparse KV offload, direct `CUDA IPC` pools in `shardiokv_vllm`, multi-slot LRU `llama.cpp` proxy, and Prometheus `/shardiokv/metrics`.

## Highlights

- **Phase 2 Constant-VRAM (`O(1)`) Sparse Offload (`ShardioSparseCache` + Rust `Super-Box`/`DC-Box`)**
  - **Outward-rounded IEEE-754 `DC-Box` bounds** guaranteeing zero underestimation against raw unquantized FP32/BF16 keys (`shardiokv-core`).
  - **Per-KV-head independent `Super-Box (B=64)` + `DC-Box (B=16)`** with excess-margin (`UB_h - floor_h`) ranking so sparse retrieval heads are never diluted by non-retrieval heads.
  - **Packed per-layer `0600` NVMe segment files (`.sseg`)** with lock-free parallel Rayon `pread` and range `POSIX_FADV_DONTNEED`, replacing per-block `fsync`/`rename` storms for fast 32K–128K+ prefill ingestion.
  - **`ShardioSparseCache`** (`shardiokv_vllm.sparse_cache`) registering a `shardiokv_sparse` HuggingFace `ALL_ATTENTION_FUNCTIONS` backend with staggered double-buffered async NVMe prefetch — zero retraining, zero model code edits.
- **Direct `CUDA IPC` Pools in `shardiokv_vllm`**
  - Added `CudaIpcPool` and opt-in `use_cuda_ipc` in `ShardioKVConnector` (`kv_connector_extra_config` or `SHARDIOKV_USE_CUDA_IPC=1`) with automatic fallback to `MemfdPool`.
- **Multi-Slot LRU & Prometheus Metrics in `shardiokv proxy`**
  - `--slots <N>`: manages an LRU pool of `N` `llama-server` slots (`-np N`) transparently across concurrent users.
  - `GET /shardiokv/metrics` (configurable via `--metrics-path`): Prometheus 0.0.4 scrape endpoint exporting proxy hit/miss/salt counters and live daemon metrics (`L1`/`L2`, compression, lookup hits/misses, encode/decode p50).

## Live RTX 4090 Phase 2 Receipts (`Qwen3-0.6B`, `Fp8E4m3`, Verified via `benchmarks/verify_receipts.py`)

| Context | Mode | Active GPU KV | Reduction vs Full-KV | Peak GPU VRAM | `DC-Box` Prune | `p99 ms` | Accuracy |
|---|---|---:|---:|---:|---:|---:|---|
| **32K** | Stock Full-KV | `3,584.0 MiB` | `1.0×` | `5,327.0 MiB` | `0%` | `69.3 ms` | `4/4` needles, multi-hop ✓, absent ✓ |
| **32K** | Phase 2 (sync) | `147.1 MiB` | **`24.4×`** | `2,191.0 MiB` | `97.62%` | `511.7 ms` | — |
| **32K** | **Phase 2 (async stagger)** | **`147.7 MiB`** | **`24.3×`** | **`2,191.0 MiB`** (`-58.9%`) | **`97.63%`** | **`110.3 ms`** (`4.64×` lower) | `3/4` needles, multi-hop ✓, absent ✓ |
| **64K** | **Phase 2 (async stagger)** | **`147.3 MiB`** | **`48.6×`** | **`2,191.0 MiB`** (flat) | **`98.82%`** | **`83.9 ms`** | — |
| **128K** | **Phase 2 (async stagger)** | **`147.1 MiB`** | **`97.5×`** | **`2,191.0 MiB`** (flat) | **`99.41%`** | `141.7 ms` | — |

## Install

```bash
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.4.0/install.sh | sh
pip install https://github.com/shardiolabs/shardiokv/releases/download/v0.4.0/shardiokv-0.4.0-py3-none-any.whl
docker pull ghcr.io/shardiolabs/shardiokv:v0.4.0
```
