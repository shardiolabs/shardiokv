# Shardio KV 0.1.0 Release Notes

## Remarks

Shardio KV `0.1.0` is the first release of Shardio Labs' standalone, zero-Python
Rust external KV-cache daemon (`shardiokv-daemon`), lean UDS+`memfd` transport
(`shardiokv-ipc`), C-ABI client library (`libshardiokv_client.so`), and zero-ABI
pure-Python connectors for vLLM (`shardiokv_vllm`) and SGLang (`shardiokv_sglang`).

**Qualification scope & known limits (CPU and synthetic tests are not live GPU qualification):**
- **Live-GPU Qualified (`TP=1`):**
  - **vLLM `0.35.0–0.36.0`** (`ShardioKVConnector`): dense BF16 & FP8 KV, SWA/heterogeneous `head_dim`/KV-sharing, hybrid GDN+QSA+PLE models (`Qwen3.8-27B-NVFP4`, `Qwen4-35B-A3B-NVFP4`), `TurboQuant35` & `KVTC` + `0600` NVMe L2 spill, `cumem` deep-park `sleep`/`wake_up`, and synchronous `PURGE(Salt)`.
  - **SGLang `1.0.1`** (`ShardioHiCacheStorage`): BF16 & `fp8_e4m3` dynamic L3 storage. *Known limit:* SGLang 1.0.1 caches are deployment-scoped until upstream SGLang exposes per-request `cache_salt`.
- **Experimental Preview:**
  - `TP > 1` multi-GPU (per-connection `(conn_id, pool_id)` isolation verified in multi-connection daemon tests; live multi-GPU receipt pending).
  - C-ABI (`libshardiokv_client.so`) + standalone `shardiokv-llamacpp-slot` CLI (live-verified on RTX 4090 with `llama-server` on `LFM2.5-24B-A2B-Q4_0`).
  - Phase 2 2-level `Super-Box (B=64)` / `DC-Box (B=16)` + double-buffered async NVMe prefetch SDK (verified on 64K–1M synthetic benchmarks; live 1M-token vLLM `HiSparseConnector` serving is deferred to `0.2.0`).
- **Deferred to `0.2.0`:** `CUDA IPC` GPU-to-GPU pools (`PoolKind::CudaIpc` returns `unsupported_pool` in `0.1.0`), native Rust `Fp8E4m3` / `TurboQuant25`, in-process `llama.cpp` / `TensorFold` hooks, and distributed L3.

## Highlights

- **Zero-Python Rust Daemon (`shardiokv-daemon 0.1.0`):**
  - Authenticated local UDS (`0700` dir, `0600` socket, `SO_PEERCRED` UID check, constant-time 256-bit launch token via `0600` file, `SIGTERM`/`SIGINT` graceful shutdown, `--version`, connection cap, and handshake timeouts).
  - Zero-copy Linux `memfd` (`SCM_RIGHTS` with `MSG_CMSG_CLOEXEC` and `fstat` size validation) scoped per-connection `(conn_id, pool_id)`.
  - True L1 LRU with synchronous hard per-salt quotas, 5-second `BatchExists → StartLoad` pin leases, atomic `0600` L2 NVMe spillover (`POSIX_FADV_DONTNEED`), startup orphan L2 cleanup, and `--l2-max-mib`.
  - Native `Passthrough`, `TurboQuant35` (zero-calibration chunk-centered FWHT + 3-bit Lloyd-Max + 1-bit QJL), and `KvtcPerLayer` (un-RoPE + per-layer PCA + DP + DEFLATE with `--kvtc-device auto|cpu|cuda`).
- **Zero-ABI Engine Connectors & Calibrator (`shardiokv` Python wheel):**
  - `shardiokv_vllm.connector:ShardioKVConnector` with fail-open RPC guards and `HelloAck` `calib_digest` binding.
  - `shardiokv_sglang.hicache:ShardioHiCacheStorage` with fail-open RPC guards.
  - Self-contained `shardiokv-calibrate` CLI (`pip install ".[calibrate]"`) producing `.skvcalib` files.
- **Zero-Python C-ABI & C++ Adapter:**
  - Lean `libshardiokv_client.so` + `include/shardiokv.h` (backed by `shardiokv-ipc` without daemon dependencies) and `cpp/shardiokv_llamacpp/Makefile` for `shardiokv-llamacpp-slot`.
- **Reproducible Packaging & Installer:**
  - Reproducible `packaging/release.sh` tarballs with `BUILDINFO` glibc checks and `SHA256SUMS`, plus POSIX `packaging/install.sh` with checksum verification and `--uninstall`.
