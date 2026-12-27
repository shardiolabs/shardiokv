# Shardio KV — Current Status

Single authoritative status record for `shardiokv`. Pending pull-request entries
live under [docs/changes/](../changes/README.md).

**CPU and synthetic unit tests are not live GPU qualification.** Every item
below states explicitly what was proved live on GPU vs. unit-tested.

## 0.1.0 Release Readiness — 2026-12-26 (`main`)

### Live-GPU Qualified (`TP=1`)
- **vLLM `0.36.0` (`RTX 4090 Laptop`, `Qwen/Qwen3-1.7B`)**:
  - `Passthrough`, `TurboQuant35` (`3.29×` overall / `4.06×` non-sink, `364/364` hits, exact recall, `0` cross-salt leaks), and `KvtcPerLayer` (`7.63×` overall / `17.04×` non-sink, `0.85 ms` cuBLAS decode p50, `364/364` hits, `0` leaks).
  - `kv_cache_dtype=fp8` (`224/224` bit-exact hits, `112 MB`, `0` leaks).
  - `KvtcPerLayer` + `0600` NVMe L2 spill (`--l1-mib 8`, `19.35×` non-sink / `5.34×` overall, `148` `0600` files, `196/196` hits).
  - `cumem` deep-park `sleep`/`wake_up` (`8.12 GiB → 0.45 GiB`, `0.33s` wake, auto-re-registered `memfd` pools, `196/196` hits, synchronous `PURGE(Salt)` removed `196` chunks, `0` post-purge hits).
- **vLLM `0.35.0` (`GB10 aarch64`)**:
  - `Qwen3.8-27B-NVFP4` (4K–32K + 4-tenant 48K GPU LRU thrash).
  - `Qwen4-35B-A3B-NVFP4` (5-turn 38K agentic coding + subagent fork across 30 GDN + 10 QSA + PLE layers: `5/5` pass, `28.36s` vs `61.96s` raw, `6,916 tok/s` `1.88×` on T5 fork, `461 MB` across 4 branching checkpoints = `6.47×`, `0` leaks).
- **SGLang `1.0.1` (`RTX 4090 Laptop`, `Qwen/Qwen3-1.7B`)**:
  - Dynamic `HiCacheStorage` (`ShardioHiCacheStorage`): BF16 `4.33×` (`58.22 / 252 MB`, `21/21` warm L3 hits after `/flush_cache`) and `fp8_e4m3` (`35/35` bit-exact hits, `126 MB`). Deployment-scoped cache (`cache_salt` per-request awaits SGLang upstream support).

### Experimental Preview in `0.1.0`
- **C-ABI (`libshardiokv_client.so`) + `shardiokv-llamacpp-slot`**: live-verified on RTX 4090 against unmodified `llama-server` (`LFM2.5-24B-A2B-Q4_0`, `24.70 MB` saved in `98.7 ms`, restored in `104.6 ms`, `4.4×` prefill speedup, `0` leaks).
- **Multi-GPU `TP > 1`**: per-connection `(conn_id, pool_id)` pool and op isolation verified in multi-connection daemon tests; live multi-GPU run queued.
- **Phase 2 `Super-Box (B=64)` / `DC-Box (B=16)` + Async Prefetch SDK**: native 64K–1M exact Top-UB benchmark (`5.30×–6.01×` speedup, `99.99%` leaf pruning, `4.78 ms` at 1M tokens) and synthetic 64K RTX 4090 NVMe prefetch benchmark (`71.98 ms → 1.19 ms` p99 visible stall = `60.66×` reduction). Live 1M-token vLLM `HiSparseConnector` serving deferred to `0.2.0`.

### Queued for `0.2.0` (In Progress on `feat/v0.2-cuda-ipc-codecs`)
- Zero-SDK `dlopen` `CUDA IPC` pools (`PoolKind::CudaIpc`) and native Rust `Fp8E4m3` (`1.97×`, `cos=0.99966`) + `TurboQuant25` (`5.44×`, `cos=0.98253`) codecs — implemented and live-verified on RTX 4090 on branch `feat/v0.2-cuda-ipc-codecs`.
- Live 256K–1M vLLM `HiSparseConnector` serving, in-process `llama.cpp` C-API / `TensorFold` Zig hooks, live 3D MLA / 4D NVFP4 / `TP=2` qualification, and distributed L3.
