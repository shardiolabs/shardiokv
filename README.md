# Shardio KV (`shardiokv`)

**Engine-independent, zero-Python Rust external KV-cache storage, transform-coding, and sparse-offload daemon.**

Shardio KV decouples KV-cache storage, compression, and multi-tenant isolation from your inference engine into a single ~800 KB compiled Rust daemon (`shardiokv-daemon`). Engines connect over an authenticated local Unix Domain Socket (`0700` dir, `0600` socket, `SO_PEERCRED`, constant-time launch token) paired with zero-copy Linux `memfd` (`SCM_RIGHTS`) or zero-SDK `CUDA IPC` pools—requiring **zero compiled PyTorch/C++ ABI bindings** so upgrading vLLM, SGLang, llama.cpp, TensorFold, TensorRT-LLM, or MLX never breaks your cache layer.

---

## Install in 30 Seconds

```bash
# 1. Install the stripped Rust daemon, C-ABI library, header, and llama.cpp slot CLI (Linux x86_64 / aarch64)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/latest/download/install.sh | sh
# Optional: also install the systemd user service unit (not auto-enabled)
# curl -fsSL https://github.com/shardiolabs/shardiokv/releases/latest/download/install.sh | sh -s -- --systemd

# 2. Install the zero-ABI pure-Python engine connectors (vLLM, SGLang, TensorRT-LLM, llama.cpp, TensorFold, MLX)
pip install https://github.com/shardiolabs/shardiokv/releases/latest/download/shardiokv-0.4.0-py3-none-any.whl
# Or from source: pip install .  (add ".[calibrate]" for shardiokv-calibrate)
```

Verify the installation:

```bash
shardiokv --version
shardiokv doctor
```

See [docs/guide/install.md](docs/guide/install.md) for system-wide `--system --systemd` installs, Docker/GHCR containers, and source builds.

---

## Why Shardio KV?

1. **Shrink external KV 2×–19× without retraining:** Native Rust `Fp8E4m3` (`~2.0×`), zero-calibration `TurboQuant35` (`~3.3×–4.1×`) & `TurboQuant25` (`~5.4×`), and calibrated `KvtcPerLayer` (`~7.6×` overall / `17×–19×` non-sink with runtime-`dlopen` cuBLAS or CPU fallback).
2. **Safe on hybrid models by construction:** Full-attention `(K, V)` layers ride `Channel::AttentionKv` (compressed), while recurrent/SSM/linear-attention/PLE states (`Qwen3.5`, `Qwen4`, `Nemotron-H`, `LFM2`, `Mamba`) and attention sinks ride `Channel::RecurrentState` / `Channel::SinkOrTail` where the daemon **forbids lossy codecs**.
3. **One daemon across every engine:** Works with **vLLM**, **SGLang**, **llama.cpp**, **TensorFold**, **NVIDIA TensorRT-LLM**, and **Apple Silicon MLX** via zero-ABI pure-Python connectors or `libshardiokv_client.so` (C-ABI).
4. **Hard multi-tenant isolation:** Every chunk key commits to `model_digest`, `layout_digest`, `codec_id`, `calib_digest`, prefix chain, and `cache_salt`, backed by hard per-salt quotas, synchronous `PURGE(Salt | Model | All)`, and `retention: zero` refusal.

---

## `v0.4.0` Support Matrix (Honest Qualification Status)

> **CPU and synthetic unit tests are not live GPU qualification.** Every row below states explicitly what was proved live on GPU hardware vs. daemon-E2E unit-tested.

| Engine / Capability | Tier | Verification |
|---|---|---|
| **vLLM `0.35.0–0.36.0` (`TP=1`)** (`shardiokv_vllm`) | **Supported (Live-GPU Qualified)** | Live RTX 4090 (`Qwen3-1.7B` BF16/FP8, `TurboQuant35`, `KVTC` + L2 NVMe, `cumem` sleep/wake + `PURGE(Salt)`), live Keystone standalone (`Qwen3-0.6B`, `3.13×`, 0 orphans), live GB10 (`Qwen3.8-27B-NVFP4` & `Qwen4-35B-A3B-NVFP4` 5-turn 38K agentic fork) |
| **SGLang `1.0.1` (`TP=1`)** (`shardiokv_sglang`) | **Supported (Live-GPU Qualified)** | Live RTX 4090 (`Qwen3-1.7B` BF16 `4.33×` & `fp8_e4m3` bit-exact dynamic `HiCacheStorage` L3). *Deployment-scoped cache; per-request `cache_salt` awaits SGLang upstream.* |
| **`llama.cpp` `v1.2.0`** (`shardiokv-llamacpp-slot` + `shardiokv_llamacpp`) | **Supported (Live-GPU Verified)** | Live RTX 4090 against unmodified `llama-server`: `LFM2.5-24B-A2B-Q4_0` (`4.4×` prefill speedup) and `Qwen3-0.6B-Q8_0.gguf` full cold-restart slot restore (`232.6 MB` / `2,028` tokens in `54.3 ms`, `cache_n = 2,000` vs `prompt_n = 5`, wrong-salt miss) |
| **Zero-SDK `CUDA IPC` Pools + `Fp8E4m3` / `TurboQuant25`** | **Live-GPU Verified (v0.2)** | Live RTX 4090 cross-process GPU-to-GPU IPC (`PoolKind::CudaIpc`) and `Fp8E4m3` (`1.97×`, `cos=0.99966`) / `TurboQuant25` (`5.44×`, `cos=0.98253`) |
| **`TensorFold` `1.4.10`** (`shardiokv_tensorfold`) | **Preview (Daemon E2E Tested)** | Sync/hydrate bridge over `--prompt-cache-disk` (`0600` atomic restore + SHA-256 + `purge_salt`). Confirmed on `tensorfold-native 1.4.10` that CUDA `--prompt-cache-disk` targets hybrid/stateful families (Nemotron, GLM-5.3, Qwen3.5/4 hybrids, Gemma 4, Dory, Spark2.5). |
| **NVIDIA `TensorRT-LLM`** (`shardiokv_trtllm`) | **Preview (Daemon E2E Tested)** | Implements `KvCacheConnectorScheduler` + `KvCacheConnectorWorker` (`memfd` + `CUDA IPC` + `cache_salt`). Live GPU run on a TensorRT-LLM install pending. |
| **Apple Silicon `MLX`** (`shardiokv_mlx`) | **Preview (Daemon E2E Tested)** | Hybrid `AttentionKv` (compressed) + `RecurrentState` (lossless) prompt-cache adapter for `mlx-lm`. Live Apple Silicon run pending. |
| **Phase 2 Constant-VRAM Sparse Offload (`ShardioSparseCache` + `Super-Box`/`DC-Box`)** | **Live-GPU Verified (v0.4)** | Live RTX 4090 on frozen `Qwen3-0.6B` (`32K → 64K → 128K`): flat **`147 MiB` GPU KV (`97.5×` smaller than 14.3 GiB Full-KV at 128K)**, flat `2,191 MiB` peak VRAM (`-58.9%`), `99.41%` pruning, staggered async NVMe prefetch (`4.64×` lower p99 stall vs sync refresh), `3/4` needles + `multihop=True` + `absent=True` verified by [benchmarks/verify_receipts.py](benchmarks/verify_receipts.py). Live 1M vLLM `HiSparseConnector` serving in progress. |

---

## Quickstart: One-Command Launch (`shardiokv run` & `shardiokv proxy`)

Launch vLLM, SGLang, `llama-server`, or `tensorfold-native` with a managed daemon and **zero JSON flags to type**:

```bash
# 1. vLLM — auto-starts daemon, runs preflight, injects --kv-transfer-config, cleans up on SIGTERM
shardiokv run --codec turboquant35 --l1-mib 4096 -- vllm serve Qwen/Qwen3-8B

# 2. SGLang — auto-injects --enable-hierarchical-cache & dynamic HiCache L3 config
shardiokv run --codec turboquant35 --l1-mib 4096 -- python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B

# 3. Preview exact injected flags without launching anything
shardiokv run --dry-run -- vllm serve Qwen/Qwen3-8B
```

Need multi-tenant Bearer isolation or **transparent `llama.cpp` KV persistence across restarts**? Put `shardiokv proxy` in front of any OpenAI-compatible engine:

```bash
# Derive a non-reversible BLAKE3 cache_salt from Authorization: Bearer <key>
shardiokv proxy --listen 127.0.0.1:8080 --upstream http://127.0.0.1:8000 --engine vllm --salt-from-bearer

# Transparent llama-server KV slot persistence across slot evictions & cold restarts
shardiokv proxy --listen 127.0.0.1:8080 --upstream http://127.0.0.1:8081 \
  --engine llamacpp --slot-save-path /tmp/llama-slots --salt-from-bearer
```

Prefer a long-lived daemon (or `systemd` service) shared across multiple engines?

```bash
shardiokv serve --l1-mib 4096 --codec turboquant35   # auto-provisions 0700 socket + 0600 token
shardiokv run --attach -- vllm serve Qwen/Qwen3-8B   # attach to the running daemon
shardiokv status                                     # live memory, compression ratio & hit counts
shardiokv purge --salt tenant-a                      # synchronous tenant eviction
shardiokv doctor                                     # check daemon, CUDA dlopen, engines & Python wheel
```

*(Existing scripts invoking `shardiokv-daemon` continue to work via the included compatibility alias.)*

For full runnable scripts for every engine, see [`examples/`](examples/) and [docs/guide/engines.md](docs/guide/engines.md).

---

## Documentation

| Guide | What it covers |
|---|---|
| [Installation & systemd](docs/guide/install.md) | `install.sh`, `--systemd`, `--system`, Python wheel/PyPI, Docker/GHCR, source builds, uninstall |
| [Engine Integrations](docs/guide/engines.md) | Setup & examples for vLLM, SGLang, `llama.cpp`, `TensorFold`, `TensorRT-LLM`, and `MLX` |
| [Codecs, CUDA IPC & Tuning](docs/guide/codecs-and-tuning.md) | `Passthrough`, `Fp8E4m3`, `TurboQuant35`, `TurboQuant25`, `KvtcPerLayer` calibration, L1/L2 NVMe sizing |
| [Security & Isolation](docs/guide/security-and-isolation.md) | `0700`/`0600` UDS auth, `cache_salt`, hard per-salt quotas, `PurgeScope`, `retention: zero`, systemd hardening |
| [Benchmarks & Receipts](docs/guide/benchmarks.md) | Live RTX 4090 & GB10 numbers, hybrid Qwen4-35B-A3B agentic flows, 1M Super-Box sparse numbers |
| [Architecture & Wire Protocol](docs/ARCHITECTURE.md) | Wire protocol v1, canonical BLAKE3 keys, codec math, isolation invariants |
| [Releasing & Verification](docs/operations/releasing.md) | Reproducible builds, `scripts/ci-local.sh`, `scripts/verify-packaging.sh` |
| [Current Status](docs/runbooks/current-status.md) | Authoritative status ledger (live-qualified vs. preview vs. roadmap) |

## Repository Layout

- `crates/shardiokv-core`: Canonical BLAKE3 `ChunkKey`, `ChannelKind`, `RetentionMode`, 2-level `Super-Box` + `DC-Box` sparse index, wire protocol v1 types.
- `crates/shardiokv-ipc`: Minimal UDS `SCM_RIGHTS` (`MSG_CMSG_CLOEXEC`) + `fstat`-guarded `memfd` transport.
- `crates/shardiokv-daemon`: Standalone Rust daemon (L1 LRU + L2 NVMe spillover, `TurboQuant35`/`TurboQuant25`/`Fp8E4m3`/`KVTC`, zero-SDK `dlopen` `CUDA IPC` + cuBLAS, Rayon async save/prefetch).
- `crates/shardiokv-capi` + `include/shardiokv.h` + `cpp/shardiokv_llamacpp/`: Zero-Python C-ABI library (`libshardiokv_client.so`) and C++17 `llama-server` slot CLI.
- `python/`: Zero-ABI pure-Python connectors (`shardiokv_vllm`, `shardiokv_sglang`, `shardiokv_trtllm`, `shardiokv_llamacpp`, `shardiokv_tensorfold`, `shardiokv_mlx`, `shardiokv_calibrate`).
- `packaging/`: Reproducible tarball builder, POSIX `install.sh`, and hardened `systemd` user/system service units.
- `examples/`: Copy-paste runnable scripts for every supported engine.

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
