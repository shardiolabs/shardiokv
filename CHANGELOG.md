# Changelog

All notable changes to `shardiokv` are documented in this file.

## [0.5.0] - 2026-12-27

### Added
- **Native vLLM Constant-VRAM Sparse Offload (`shardiokv run --sparse`)**:
  - Added automatic `vllm.general_plugins` registration (`shardiokv_vllm.plugin:register`) binding `ShardioSparseAttentionBackend` onto `AttentionBackendEnum.CUSTOM` when `SHARDIOKV_SPARSE=1`, with zero edits to vLLM.
  - Pairs with vLLM V1's `CircularBufferManager` (`1` physical block per active request) so vLLM's scheduler and block pool remain `O(1)` regardless of `max_model_len`, while `ShardioSparseRuntime` offloads cold full-attention blocks to `0600` packed `.sseg` NVMe files (`Fp8E4m3` by default) and automatically purges old segments on slot recycle.
  - Supports **dense**, **hybrid linear+attention** (non-zero `first_layer_idx`, e.g. 48 GDN + 16 full-attention), **interleaved SWA + full-attention** (native in-VRAM rolling window for SWA layers with zero daemon RPCs), **multimodal vision encoders** (`ENCODER` / `ENCODER_ONLY` passthrough), and **FP8 KV dtypes** required by ModelOpt NVFP4 checkpoints.
  - Added `--sparse`, `--sparse-sink`, `--sparse-recent`, `--sparse-max-blocks`, `--sparse-refresh` (default `8`), and `--kv-cache-mib` (default `512`) to `shardiokv run`.
- **Unified New-User Documentation**:
  - Added [docs/guide/getting-started.md](docs/guide/getting-started.md) with step-by-step vLLM and zero-Python `llama.cpp` walkthroughs, rewrote [README.md](README.md) for first-time users, and updated [docs/guide/engines.md](docs/guide/engines.md), [docs/guide/install.md](docs/guide/install.md), and [docs/guide/benchmarks.md](docs/guide/benchmarks.md).

### Fixed
- **Isolated Async Prefetch Staging Banks (`shardiokv_vllm.hisparse_adapter`)**: replaced the 2-slot ping-pong parity toggle with a free-list bank allocator (Bank 0 exclusively for synchronous RPCs, 8 exclusive banks for in-flight async prefetches), eliminating cross-layer `memfd` overwrites when multiple layers stagger prefetches concurrently.
- **Cloned vLLM K/V scratch views**: `ShardioSparseRuntime` now clones incoming vLLM `key`/`value` tensors before storing them in `[sink | recent]`, preventing vLLM activation buffer reuse from corrupting cached tokens across steps.

### Live GPU Verification (`RTX 4090 Laptop` & `GB10 121 GiB`, `vLLM 0.35.0–0.36.0`)
- **RTX 4090 (`vLLM 0.36.0`, `Qwen3-0.6B`, `shardiokv run --sparse`)**: dead-flat `2,485 MiB` total VRAM across `32,071 → 64,064 → 120,072` tokens (`0 MiB` VRAM growth, `6.48 GiB` FP8 cold NVMe); native ~30K ChatML recall hit 15% & 80% needles + absent-fact refusal (`2,461 MiB` VRAM).
- **GB10 Dense 32B (`vLLM 0.35.0`, `Qwen3-32B-NVFP4`, 64 full-attn)**: `31.4 → 32.1 → 32.7 GiB` (`+3.1 → +4.4 GiB` vs boot, `14.38 GiB` FP8 cold NVMe vs `~29.3 GiB` theoretical full BF16 KV), `3/4` exact at 30K + exact `COBALT-8841-RIDGE` at `64,132` tokens + `NOT PRESENT` at 120K.
- **GB10 Hybrid 27B (`vLLM 0.35.0`, `Qwen3.8-27B-NVFP4`, 48 GDN + 16 full-attn)**: `44.8 → 45.2 → 45.6 GiB` (`+219 → +936 MiB` vs boot, `5.84 GiB` FP8 cold NVMe), exact `VAULT_CODE_ALPHA: COBALT-8841-RIDGE` at `124,421` tokens (`75.4 s`, `1,650 tok/s`).
- **GB10 Glimmer 1.5 (`vLLM 0.35.0`, `Muse-Glimmer-1.5-30B-fp8`, 39 SWA + 13 NoPE full-attn)**: standard `shardiokv run` (`TurboQuant35`, `SupportsHMA`) achieved **`3.54×`** (`208.00 → 58.72 MiB`), **`416/416` hits (`0` misses)**, `decode p50 = 1.01 ms`, and exact recall on both 28K turns; `--sparse` held memory dead-flat at `39.3 GiB` across `30K → 120K`, while showing NoPE full-attention layers degrade sparse needle recall (use standard HMA mode for Glimmer 1.5).

## [0.4.0] - 2026-12-27

### Added
- **Phase 2 Constant-VRAM (`O(1)`) Sparse Offload Engine (`ShardioSparseCache` + upgraded Rust `Super-Box`/`DC-Box`)**:
  - **IEEE-754 outward-rounded `DC-Box` bounds** (`floor`/`ceil` + `1 + 1e-6` scale margin in `shardiokv-core`) guaranteeing zero underestimation against raw unquantized FP32/BF16 keys.
  - **Per-KV-head independent `Super-Box (B=64)` + `DC-Box (B=16)` indexing** with excess-margin (`UB_h - floor_h`) ranking so sparse retrieval heads are never drowned out by non-retrieval heads.
  - **Packed per-layer `0600` NVMe segment files (`.sseg`)** with lock-free parallel Rayon `pread` and range `POSIX_FADV_DONTNEED`, replacing per-block `fsync` + `rename` storms for ~100× faster prefill ingestion at 32K–128K+.
  - **`ShardioSparseCache` + `shardiokv_sparse` HuggingFace `ALL_ATTENTION_FUNCTIONS` backend** (`python/shardiokv_vllm/sparse_cache.py`) with staggered per-layer double-buffered async NVMe prefetch, plus `ShardioSparseOffloadClient.from_env()`.
  - **Reproducible live GPU benchmark & verifier** (`benchmarks/phase2_live_receipts.py`, `benchmarks/verify_receipts.py`, `benchmarks/receipts/phase2_live_receipt.json`).
- **Direct `CUDA IPC` (`PoolKind::CudaIpc`) support in `shardiokv_vllm`**:
  - Added `CudaIpcPool` (`python/shardiokv_vllm/client.py`) and opt-in `use_cuda_ipc` in `ShardioKVConnector` (`kv_connector_extra_config` or `SHARDIOKV_USE_CUDA_IPC=1`) with automatic fallback to `MemfdPool`.
- **Multi-slot LRU pool & Prometheus `/shardiokv/metrics` in `shardiokv proxy`**:
  - Added `--slots <N>` LRU slot manager for concurrent `llama-server -np N` deployments.
  - Added built-in Prometheus 0.0.4 metrics endpoint (`GET /shardiokv/metrics`, configurable via `--metrics-path`) exporting both proxy counters and live daemon metrics (`L1`/`L2` bytes, compression, lookup hits/misses, encode/decode p50).

### Live GPU Verification (`RTX 4090 Laptop`, Frozen `Qwen3-0.6B`, `Fp8E4m3`)
- **32K Stock Full-KV**: `3,584.0 MiB` GPU KV, `5,327.0 MiB` peak GPU VRAM, `35.0 tok/s`, `4/4` needles, `multihop=True`, `absent=True`.
- **32K Phase 2 (sync vs. staggered async prefetch)**: `147.7 MiB` GPU KV (**`24.3×`** smaller), `2,191.0 MiB` peak GPU VRAM (`-58.9%`), **`p99` slashed `511.7 ms → 110.3 ms` (`4.64×`)**, `3/4` needles + `multihop=True` (`SHARDIO-A4821` & `SHARDIO-D8613` verbatim) + `absent=True`.
- **64K & 128K Phase 2 (staggered async prefetch)**: strictly flat **`147.3 MiB` (`48.6×` smaller at 64K)** and **`147.1 MiB` (`97.5×` smaller than 14.3 GiB Full-KV at 128K)**, flat **`2,191.0 MiB` peak GPU VRAM**, `98.82%` / `99.41%` pruning, `25.1` / `21.9 tok/s`, verified by `benchmarks/verify_receipts.py`.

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
