# Shardio KV — Current Status

Single authoritative status record for `shardiokv`. Pending pull-request entries
live under [docs/changes/](../changes/README.md).

**CPU and synthetic unit tests are not live GPU qualification.** Every item
below states explicitly what was proved live on GPU vs. unit-tested.

## 0.5.0 Native vLLM Constant-VRAM Sparse Offload (`shardiokv run --sparse`) & 27B–32B GB10 Qualification — 2026-12-27

### Live-GPU Verified (`RTX 4090 Laptop` & `GB10 121 GiB`, `vLLM 0.35.0–0.36.0`)
- **`shardiokv run --sparse` native vLLM plugin (`SHARDIO_SPARSE` on `AttentionBackendEnum.CUSTOM` + `CircularBufferManager` + 8-bank isolated async prefetch allocator)**:
  - **RTX 4090 (`vLLM 0.36.0`, `Qwen3-0.6B`)**: dead-flat `2,485 MiB` total VRAM across `32,071 → 64,064 → 120,072` tokens (`0 MiB` growth, `6.48 GiB` FP8 cold NVMe); ~30K ChatML exact recall at 15% & 80% depth + absent-fact refusal (`2,461 MiB` VRAM).
  - **GB10 Dense 32B (`vLLM 0.35.0`, `Qwen3-32B-NVFP4`, 64 full-attn)**: `31.4 → 32.1 → 32.7 GiB` (`+3.1 → +4.4 GiB` vs boot, `14.38 GiB` FP8 NVMe), `3/4` exact at 30K, exact recall at `64,132` tokens, `NOT PRESENT` at 120K.
  - **GB10 Hybrid 27B (`vLLM 0.35.0`, `Qwen3.8-27B-NVFP4`, 48 GDN + 16 full-attn)**: `44.8 → 45.2 → 45.6 GiB` (`+219 → +936 MiB` vs boot, `5.84 GiB` FP8 NVMe), exact recall at `124,421` tokens (`75.4 s`, `1,650 tok/s`).
  - **GB10 `Muse-Glimmer-1.5-30B-fp8` (`39` SWA + `13` NoPE full-attn)**: standard `shardiokv run` (`SupportsHMA`, `TurboQuant35`) live-qualified at **`3.54×`** (`208.00 → 58.72 MiB`), **`416/416` hits (`0` misses)**, `decode p50 = 1.01 ms`, exact recall across 28K turns; `--sparse` held dead-flat `39.3 GiB` across `30K–120K` with NoPE needle-recall degradation documented honestly (recommend standard HMA mode for Glimmer 1.5).
- **Documentation & Onboarding**: shipped `docs/guide/getting-started.md`, rewrote `README.md` without internal phase labels, updated `install.md`/`engines.md`/`benchmarks.md`, and shipped the Shardio Labs `/projects/shardiokv` page + `/shardiokv/install.sh` redirect (`shardioai/platform#1735`).

## 0.4.0 Phase 2 Live Constant-VRAM Sparse Offload, vLLM CUDA IPC & Multi-Slot Proxy — 2026-12-27

### Live-GPU Verified (`RTX 4090 Laptop`, Frozen `Qwen3-0.6B`, `Fp8E4m3`)
- **Phase 2 Constant-VRAM Sparse Offload (`ShardioSparseCache` + packed `.sseg` NVMe segments + per-head excess-margin `Super-Box`/`DC-Box` + staggered async NVMe prefetch)**:
  - **32K**: `3,584.0 MiB → 147.7 MiB` active GPU KV (**`24.3×`**), `5,327.0 MiB → 2,191.0 MiB` peak GPU VRAM (`-58.9%`), `p99` latency `511.7 ms → 110.3 ms` (`4.64×` reduction vs sync refresh), `3/4` needles + `multihop=True` + `absent=True`.
  - **64K**: **`147.3 MiB`** flat GPU KV (**`48.6×`** vs `7,168 MiB` / `7.0 GiB` theoretical Full-KV), `2,191.0 MiB` flat peak VRAM, `98.82%` pruning, `25.1 tok/s`, `p99 = 83.9 ms`.
  - **128K**: **`147.1 MiB`** flat GPU KV (**`97.5×`** vs `14,336 MiB` / `14.0 GiB` theoretical Full-KV), `2,191.0 MiB` flat peak VRAM, `99.41%` pruning, `21.9 tok/s`, `7,252.9 MiB` (`7.08 GiB`) cold `0600` NVMe (`1.97×`).
  - Verified automatically via `benchmarks/verify_receipts.py` against `benchmarks/receipts/phase2_live_receipt.json`.
- **vLLM `CUDA IPC` opt-in fast path**: `CudaIpcPool` + `use_cuda_ipc` wired into `ShardioKVConnector` with automatic fallback to `MemfdPool`.
- **`shardiokv proxy` upgrades**: multi-slot LRU manager (`--slots <N>`) for concurrent `llama-server -np N` and built-in Prometheus 0.0.4 `/shardiokv/metrics` endpoint (verified in CI E2E tests).

## 0.3.0 Zero-Boilerplate `run`, `proxy`, and `doctor` — 2026-12-27

### Live-GPU Verified (`RTX 4090 Laptop`)
- **`shardiokv run` + `shardiokv proxy` with `vLLM 0.36.0` (`Qwen3-0.6B`, `TurboQuant35`)**:
  - Single-command launch with zero `--kv-transfer-config` JSON typed; `shardiokv run` passed Python preflight, started the managed daemon, auto-injected `--kv-transfer-config`, and paired with `shardiokv proxy --engine vllm --salt-from-bearer`.
  - `205.52 MB → 70.65 MB` (`2.91×`), `196` lookup hits, exact passkey recall, clean `SIGTERM` shutdown (`code=0`, `0` orphans, ephemeral socket removed).
- **`shardiokv proxy --engine llamacpp --salt-from-bearer` with unmodified `llama-server v1.2.0` (`Qwen3-0.6B-Q8_0.gguf`)**:
  - Cold Turn 1 (`Bearer tenant-alpha`): `MISS`, `cache_n = 0`, `prompt_ms = 77.9 ms`, exact passkey recall.
  - After full cold kill & restart of `llama-server`: Turn 2 transparently restored `1,937` tokens (`X-Shardio-Cache-Status: HIT`, `prompt_ms = 26.6 ms`, `2.93×` faster prompt eval) with zero manual `/slots` calls.
  - Cross-tenant Bearer check (`Bearer tenant-beta`, identical system document): `MISS`, `cache_n = 0`.
- **CLI & Python connectors**: added `shardiokv doctor [--json]` and `from_env()` on `ShardioTrtLlmConfig`, `ShardioLlamaCppBridge`, `ShardioTensorFoldBridge`, and `ShardioMlxCache`.

## 0.2.0 Standalone Product & Multi-Engine Coverage — 2026-12-26

### Live-GPU Qualified / Verified (`TP=1`)
- **Zero-SDK `CUDA IPC` pools (`PoolKind::CudaIpc`) + `Fp8E4m3` / `TurboQuant25` (`RTX 4090 Laptop`)**:
  - Cross-process GPU-to-GPU IPC via runtime-`dlopen` `libcudart.so` + `libcuda.so.1` verified live.
  - `Fp8E4m3`: `1.97×`, `cos = 0.99966`; `TurboQuant25`: `5.44×`, `cos = 0.98253`.
- **vLLM `0.36.0` (`RTX 4090 Laptop`)**:
  - `Qwen/Qwen3-1.7B`: `Passthrough`, `TurboQuant35` (`3.29×` / `4.06×`, `364/364` hits), `KvtcPerLayer` (`7.63×` / `17.04×`, `0.85 ms` cuBLAS p50, `364/364` hits), `kv_cache_dtype=fp8` (`224/224` hits), L2 NVMe spill (`19.35×` non-sink, `196/196` hits), `cumem` sleep/wake + synchronous `PURGE(Salt)` (`0` leaks).
  - **Keystone standalone (`shardiolabs/keystone#537`)** + published `shardiokv v0.1.0` (`Qwen/Qwen3-0.6B`, `TurboQuant35`): `264.2 MB → 84.4 MB` (`3.13×`), `encode_p50 = 29.5 ms`, exact passkey recall, `0` orphan daemons on `keystone stop deployment`.
- **vLLM `0.35.0` (`GB10 aarch64`)**:
  - `Qwen3.8-27B-NVFP4` (4K–32K + 4-tenant 48K GPU LRU thrash).
  - `Qwen4-35B-A3B-NVFP4` (5-turn 38K agentic coding + subagent fork across 30 GDN + 10 QSA + PLE layers: `5/5` pass, `28.36 s` vs `61.96 s` raw, `6,916 tok/s` `1.88×` on T5 fork, `461 MB` across 4 branching checkpoints = `6.47×`, `0` leaks).
- **SGLang `1.0.1` (`RTX 4090 Laptop`, `Qwen/Qwen3-1.7B`)**:
  - Dynamic `HiCacheStorage` (`ShardioHiCacheStorage`): BF16 `4.33×` (`58.22 / 252 MB`, `21/21` L3 hits) and `fp8_e4m3` (`35/35` bit-exact hits). Deployment-scoped cache.
- **`llama.cpp` `v1.2.0` (`RTX 4090 Laptop`)**:
  - C++17 `shardiokv-llamacpp-slot` on `LFM2.5-24B-A2B-Q4_0` (`24.70 MB` saved in `98.7 ms`, restored in `104.6 ms`, `4.4×` prefill speedup).
  - `ShardioLlamaCppBridge` on `Qwen3-0.6B-Q8_0.gguf`: saved `232.6 MB` (`2,028` tokens), killed & restarted `llama-server` cold, rejected wrong `cache_salt`, restored `2,028` tokens in `54.3 ms`, warm request hit `cache_n = 2,000` (`prompt_n = 5` vs `2,005` cold) with exact passkey recall.

### Preview / Daemon-E2E Tested (Not Yet Live-GPU Qualified on Target Engine)
- **`shardiokv_tensorfold` (`ShardioTensorFoldBridge`)**: daemon E2E verified (`sync_to_daemon`, atomic `0600` SHA-256 `hydrate_from_daemon`, `purge_salt`). Confirmed on `tensorfold-native 1.4.10` that CUDA `--prompt-cache-disk` targets hybrid/stateful families (Nemotron, GLM-5.3, Qwen3.5/4 hybrids, Gemma 4, Dory, Spark2.5). Live hybrid checkpoint run queued.
- **`shardiokv_trtllm` (`ShardioTrtLlmScheduler` + `ShardioTrtLlmWorker`)**: daemon E2E verified (prefix matching, load/save, `cache_salt` isolation, `purge_salt`, `CUDA IPC` + `memfd` paths). Live TensorRT-LLM GPU run queued.
- **`shardiokv_mlx` (`ShardioMlxCache`)**: daemon E2E verified (compressed `AttentionKv` + lossless `RecurrentState`). Live Apple Silicon run queued.
- **Phase 2 Sparse Offload (`Super-Box B=64` + `DC-Box B=16` + Async Prefetch)**: native 1M exact Top-UB benchmark (`4.78 ms`, `99.99%` pruning) + synthetic 64K RTX 4090 NVMe prefetch (`60.66×` p99 stall reduction). Live 1M vLLM `HiSparseConnector` serving queued.

### Standalone Packaging & Distribution (`0.2.0`)
- Reproducible dual-arch Linux tarballs (`x86_64` + `aarch64`, glibc `<= 2.35`), POSIX `install.sh` with `--systemd` user/system unit support, pure-Python wheel, multi-stage `Dockerfile`, manual GHCR container & PyPI OIDC Trusted Publishing workflows, operator guides (`docs/guide/`), and runnable engine examples (`examples/`).
