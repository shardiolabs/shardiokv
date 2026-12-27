# Changelog

All notable changes to `shardiokv` are documented in this file.

## [0.3.0] - 2026-12-27

### Added
- **`shardiokv run [OPTIONS] -- <engine command...>`**: zero-boilerplate engine launcher that starts a managed in-process daemon (or `--attach`es to an existing one), auto-detects `vllm`, `sglang`, `llama-server`, `tensorfold-native`, or generic commands, runs a fail-fast Python connector import preflight, auto-injects the engine's KV-cache flags, exports `SHARDIOKV_*` environment variables, supports `--dry-run`, and tears down both engine and daemon cleanly on `SIGTERM`/`SIGINT` with zero orphans.
- **`shardiokv proxy [OPTIONS]`**: lightweight zero-dependency HTTP/1.1 streaming reverse proxy in front of any OpenAI-compatible engine:
  - `--salt-from-bearer`: derives a non-reversible 32-hex BLAKE3 `cache_salt` from `Authorization: Bearer <token>` (or respects explicit `X-Shardio-Cache-Salt`) and injects it into `/v1/chat/completions` and `/v1/completions` without ever leaking raw API keys.
  - `--engine llamacpp --slot-save-path <dir>`: transparent automatic `llama-server` KV slot persistence into `shardiokv` over UDS + `memfd` so long prefixes survive slot eviction and full cold `llama-server` restarts with zero client-side `/slots/{id}` calls.
- **`shardiokv doctor [--json]`**: verifies daemon connectivity, runtime `dlopen` availability of `libcuda.so.1` / `libcudart.so` / `libcublas.so`, detected engine binaries on `PATH`, and installed `shardiokv_*` Python packages.
- **`from_env()` constructors** on `ShardioTrtLlmConfig`, `ShardioLlamaCppBridge`, `ShardioTensorFoldBridge`, and `ShardioMlxCache` reading `SHARDIOKV_*` environment variables exported by `shardiokv run`.

### Live GPU Verification (`RTX 4090 Laptop`)
- **`shardiokv run` + `vLLM 0.36.0` (`Qwen3-0.6B`, `TurboQuant35`) + `shardiokv proxy --salt-from-bearer`**: zero `--kv-transfer-config` typed by hand, `205.52 MB → 70.65 MB` (`2.91×`), `196` lookup hits, exact passkey recall, clean `SIGTERM` exit (`rc=0`, `0` orphans, ephemeral socket removed).
- **`shardiokv proxy --engine llamacpp --salt-from-bearer` + unmodified `llama-server v1.2.0` (`Qwen3-0.6B-Q8_0.gguf`)**: cold turn (`MISS`, `prompt_ms = 77.9 ms`) → full cold `llama-server` kill & restart → warm turn transparently restored **`1,937` tokens** (`X-Shardio-Cache-Status: HIT`, `prompt_ms = 26.6 ms`, **2.93× faster prompt eval**, exact passkey recall) and enforced cross-tenant Bearer isolation (`tenant-beta` → `MISS`, `cache_n = 0`).

## [0.2.1] - 2026-12-26

### Changed
- **Unified `shardiokv` CLI**: replaced `shardiokv-daemon` / `shardiokv-calibrate` UX with a single `shardiokv` binary supporting `shardiokv serve`, `shardiokv status [--json]`, `shardiokv purge (--all | --salt | --model-digest)`, `shardiokv calibrate`, and `shardiokv --version` / `shardiokv --help`.
- `shardiokv serve` now defaults to `$XDG_RUNTIME_DIR/shardiokv/shardiokv.sock` and `~/.local/state/shardiokv/launch.token` (auto-creating `0700` dir and `0600` token on first start when omitted).
- Renamed `systemd` service units to `shardiokv.service` (`systemctl --user enable --now shardiokv`).
- Retained `bin/shardiokv-daemon` as a POSIX compatibility alias (`exec shardiokv "$@"`) and `shardiokv-calibrate` wheel entrypoint so existing scripts and orchestrators (including Keystone) continue working unchanged.

## [0.2.0] - 2026-12-26

### Added
- **Zero-SDK `CUDA IPC` pools (`PoolKind::CudaIpc`)**: runtime-`dlopen` `libcudart.so` + `libcuda.so.1` GPU-to-daemon IPC pools with zero compile-time CUDA SDK dependency, plus automatic `memfd` fallback.
- **Native Rust `Fp8E4m3` (`~1.97×`, `cos=0.99966`) and `TurboQuant25` (`~5.44×`, `cos=0.98253`) codecs** alongside `Passthrough`, `TurboQuant35`, and `KvtcPerLayer`.
- **Expanded zero-ABI engine connectors** in the pure-Python `shardiokv` wheel:
  - `shardiokv_trtllm`: NVIDIA TensorRT-LLM PyTorch backend `KvCacheConnectorScheduler` + `KvCacheConnectorWorker` (`memfd` + `CUDA IPC`, `cache_salt`).
  - `shardiokv_llamacpp`: `ShardioLlamaCppBridge` coordinating `llama-server --slot-save-path` with `shardiokv-daemon` (live RTX 4090 verified across full cold server restart).
  - `shardiokv_tensorfold`: `ShardioTensorFoldBridge` syncing/hydrating `tensorfold-native --prompt-cache-disk` snapshots with atomic `0600` SHA-256 restore and `purge_salt`.
  - `shardiokv_mlx`: `ShardioMlxCache` hybrid attention (compressed) + recurrent (lossless) prompt-cache adapter for Apple Silicon `mlx-lm`.
- **Standalone product packaging & documentation**:
  - Hardened `systemd` user & system service units (`packaging/systemd/{user,system}/shardiokv-daemon.service`) + `install.sh --systemd` and unit invariant verification.
  - Multi-stage non-root `Dockerfile`, manual multi-arch GHCR container workflow (`.github/workflows/container.yml`), and OIDC PyPI Trusted Publishing workflow (`.github/workflows/publish-pypi.yml`).
  - Complete operator documentation (`docs/guide/{install,engines,codecs-and-tuning,security-and-isolation,benchmarks}.md`) and copy-paste examples under `examples/`.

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
