# Changelog

All notable changes to `shardiokv` are documented in this file.

## [0.1.0] - 2026-12-26

### Added
- **Zero-Python Rust Daemon (`shardiokv-daemon`)**:
  - Authenticated local Unix Domain Socket (`0700` dir, `0600` socket, `SO_PEERCRED` UID check, constant-time launch token, `SIGTERM`/`SIGINT` graceful shutdown, `--version`, connection caps, and handshake timeouts).
  - Zero-copy Linux `memfd` (`SCM_RIGHTS` with `MSG_CMSG_CLOEXEC` and `fstat` size validation) scoped per-connection `(conn_id, pool_id)` for safe multi-rank `TP > 1` operation.
  - True L1 LRU arena with synchronous hard per-salt quotas, 5-second `BatchExists → StartLoad` read-lease pinning, atomic `0600` L2 NVMe spillover (`POSIX_FADV_DONTNEED`), startup orphan L2 cleanup, and `--l2-max-mib` capping.
  - Pluggable native codecs: `Passthrough` (mandatory lossless channel for hybrid recurrent states and sink/tail tokens), `TurboQuant35` (zero-calibration chunk-centered FWHT + 3-bit Lloyd-Max + 1-bit QJL), and `KvtcPerLayer` (un-RoPE + per-layer PCA + DP bit allocation + DEFLATE with runtime-`dlopen` cuBLAS or CPU fallback via `--kvtc-device auto|cpu|cuda`).
- **Engine Shims & C-ABI**:
  - Pure-Python `shardiokv_vllm` (`ShardioKVConnector` for vLLM V1 with fail-open RPC guards, hybrid GDN/Mamba/PLE/QSA support, SWA/mixed-`head_dim`/KV-sharing, FP8/NVFP4 raw channels, `cumem` sleep/wake pool re-registration, and `HelloAck` `calib_digest` binding).
  - Pure-Python `shardiokv_sglang` (`ShardioHiCacheStorage` dynamic L3 backend for SGLang 1.0.1 with fail-open RPC guards).
  - Self-contained `shardiokv_calibrate` package (`shardiokv-calibrate` CLI) generating `.skvcalib` calibration files.
  - Lean `shardiokv-ipc` transport crate, zero-Python C-ABI (`shardiokv-capi` → `libshardiokv_client.so` + `include/shardiokv.h`), and standalone C++17 `llama-server` slot bridge (`cpp/shardiokv_llamacpp`).
- **Experimental Phase 2 Sparse SDK**:
  - 2-level `Super-Box (B=64)` + `DC-Box (B=16)` exact branch-and-bound index (`shardiokv-core`) with BLAKE3-hashed disk filenames, memory/quota caps, and double-buffered async NVMe prefetch (`SparsePrefetchStart` / `SparsePrefetchWait`).
