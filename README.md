# Shardio KV (`shardiokv`)

**Reuse long prompts without keeping every cached token on your GPU.**

Imagine asking five questions about the same 100-page document. Your model has to read the document before it can answer the first question. Ideally, it should be able to reuse that work for the next four.

Inference engines store this work in a key-value cache, usually called the **KV cache**. Long prompts and multiple conversations can fill GPU memory quickly. When the engine evicts cached data or restarts, it may have to process the same text all over again.

**Shardio KV** is a local, open-source (Apache-2.0) service that stores reusable cache data outside your inference engine. It keeps cached prompts in system RAM, optionally spills older entries to disk, and supports native Rust compression so more sessions fit in the same memory.

It works independently of Keystone. The native binary runs without Python, and the vLLM and SGLang connectors are pure Python with no compiled PyTorch C++ extensions.

---

## What Can It Do for Me?

- **Spend less time processing repeated prompts:** In a live `llama.cpp v1.2.0` test on an RTX 4090, restoring 1,937 cached tokens after a cold `llama-server` restart cut prompt evaluation from **77.9 ms to 26.6 ms** (`2.93×` faster).
- **Store more cached prompts in the same RAM:** In a live `vLLM 0.36.0` test with `Qwen3-0.6B`, the default `TurboQuant35` codec compressed **205.5 MB down to 70.7 MB** (`2.91×`, zero calibration), and calibrated `KvtcPerLayer` reached `7.63×` overall (`17×–19×` on compressed non-sink chunks) on `Qwen3-1.7B`.
- **Safe on hybrid models by construction:** Full-attention `(K, V)` layers use the configured codec while recurrent/SSM/linear-attention states (`Qwen3.5`, `Qwen4`, `Nemotron-H`, `LFM2`, `Mamba`) and attention sinks ride lossless channels where lossy codecs are refused.
- **Keep your engine environment simpler:** The Python connector wheel has zero required dependencies and ships no compiled PyTorch extensions, so upgrading your engine does not require rebuilding a KV extension. (Check the tested engine versions below before upgrading.)
- **Run longer contexts in flat VRAM (`shardiokv run --sparse`):** Pass `--sparse` with vLLM to keep active GPU KV memory flat as prompts grow. In live `vLLM 0.36.0` tests (`Qwen3-0.6B` on an RTX 4090 Laptop GPU), total VRAM stayed flat at **2,485 MiB** from 32K to 120K tokens while cold blocks spilled to NVMe (where a full 128K KV cache needs 14.0 GiB on its own). Sparse offload has prefill, decode speed, and retrieval tradeoffs; see [docs/guide/benchmarks.md](docs/guide/benchmarks.md).

*Results depend on your model, engine, hardware, and workload.*

---

## Get Started in 3 Steps

Start on a Linux (`x86_64` or `aarch64`) machine where your inference engine already works. See [docs/guide/getting-started.md](docs/guide/getting-started.md) for full walkthroughs including a zero-Python `llama.cpp` example.

### 1. Install the native `shardiokv` binary

```bash
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.5.0/install.sh \
  | sh -s -- --version v0.5.0
```

*(Installs `shardiokv`, the `shardiokv-daemon` compatibility alias, `libshardiokv_client.so`, `shardiokv.h`, and `shardiokv-llamacpp-slot` under `~/.local`. Leaves your engines, models, and GPU drivers untouched.)*

### 2. Install the Python connector (vLLM / SGLang only)

Activate the Python `>= 3.10` environment that runs vLLM or SGLang, then install the pure-Python wheel. **Using `llama.cpp` via `shardiokv proxy`? Skip this step — no Python wheel is needed.**

```bash
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.5.0/shardiokv-0.5.0-py3-none-any.whl
```

### 3. Check your setup and launch your model

```bash
shardiokv doctor
shardiokv run -- vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1
```

`shardiokv run` starts a temporary local cache service, wires vLLM to it automatically (with zero JSON flags to type), and cleans up when vLLM exits. Send requests to your usual vLLM endpoint.

Want cached prompts to survive an engine restart, or want to watch live cache metrics with `shardiokv status`? Start a long-lived service in Terminal 1 (`shardiokv serve`), attach your engine in Terminal 2 (`shardiokv run --attach -- vllm serve ...`), and inspect live hit/compression stats in Terminal 3 (`shardiokv status`).

---

## Which Mode Should I Use?

| What you want | Start with | What you need |
|---|---|---|
| Try external caching with vLLM or SGLang | `shardiokv run -- <engine cmd>` | Native binary + Python wheel. The temporary cache service exits with your engine. |
| Run long contexts in flat GPU VRAM with vLLM | `shardiokv run --sparse -- vllm serve ...` | Native binary + Python wheel. Offloads cold KV blocks to NVMe and retrieves relevant blocks on demand (trades speed and some retrieval recall for flat VRAM). |
| Keep cached prompts across engine restarts & check `shardiokv status` | `shardiokv serve` (or `systemd` unit), then `shardiokv run --attach -- <engine cmd>` | Keep the same `shardiokv serve` process running. Entries remain subject to L1/L2 eviction; restarting `shardiokv` clears the cache. |
| Restore `llama.cpp` prompt data after restarting `llama-server` | `shardiokv serve --codec passthrough` + `shardiokv proxy --engine llamacpp` | Native binary, running `llama-server --slots --slot-save-path ...`, and a shared slot directory. **No Python wheel needed.** |
| Derive per-tenant `cache_salt` from vLLM client API keys | `shardiokv proxy --engine vllm --salt-from-bearer` | A running vLLM server configured with the connector. *(Derives cache isolation keys; not client authentication.)* |
| Let Shardio Keystone manage the cache | Opt into `shardiokv.mode: on` on a compatible Keystone build | Currently available on Keystone's development integration branch for vLLM and SGLang. |

---

## `v0.5.0` Support Matrix (Honest Qualification Status)

> **CPU and synthetic unit tests are not live GPU qualification.** Every row below states explicitly what was proved live on GPU hardware vs. daemon-E2E unit-tested.

### Live-GPU Verified (`TP=1`)

| Engine / Capability | Status | Live Hardware Evidence |
|---|---|---|
| **vLLM `0.35.0–0.36.0`** (`shardiokv_vllm`) | **Supported** | Live RTX 4090 (`Qwen3-1.7B` BF16/FP8, `TurboQuant35`, `KVTC` + L2 NVMe, `cumem` sleep/wake + `PURGE(Salt)`, `shardiokv run` + `proxy` on `Qwen3-0.6B`), live GB10 (`Qwen3.8-27B-NVFP4`, `Qwen4-35B-A3B-NVFP4` 5-turn 38K agentic fork, and `Muse-Glimmer-1.5-30B-fp8` 52L HMA `3.54×` with `416/416` hits) |
| **SGLang `1.0.1`** (`shardiokv_sglang`) | **Supported** | Live RTX 4090 (`Qwen3-1.7B` BF16 `4.33×` & `fp8_e4m3` bit-exact dynamic `HiCacheStorage` L3). *Deployment-scoped cache; per-request `cache_salt` awaits upstream SGLang support.* |
| **`llama.cpp` `v1.2.0`** (`shardiokv proxy`, `shardiokv-llamacpp-slot`, `shardiokv_llamacpp`) | **Supported** | Live RTX 4090 against unmodified `llama-server`: `shardiokv proxy --engine llamacpp --salt-from-bearer` transparently restored `1,937` tokens across a full cold server restart (`77.9 ms → 26.6 ms`, cross-tenant Bearer miss); C++17 CLI `4.4×` prefill speedup on `LFM2.5-24B-A2B-Q4_0` |
| **Zero-SDK `CUDA IPC` + `Fp8E4m3` / `TurboQuant25`** | **Verified** | Live RTX 4090 cross-process GPU-to-GPU IPC (`PoolKind::CudaIpc`) and `Fp8E4m3` (`1.97×`, `cos=0.99966`) / `TurboQuant25` (`5.44×`, `cos=0.98253`) |
| **Constant-VRAM Sparse Offload (`shardiokv run --sparse` & `ShardioSparseCache`)** | **Supported (vLLM) / Verified** | Live `vLLM 0.35.0–0.36.0`: RTX 4090 `Qwen3-0.6B` flat `2,485 MiB` across `32K → 120K`; GB10 **Dense `Qwen3-32B-NVFP4`** (`64L`, `30K → 64K → 120K`, `+3.1 → +4.4 GiB` vs boot, `14.38 GiB` FP8 NVMe, `3/4` at 30K + exact `64K` recall); GB10 **Hybrid `Qwen3.8-27B-NVFP4`** (`48 GDN + 16 full-attn`, `31K → 124K`, `+219 → +936 MiB` vs boot, exact `124,421`-token recall); GB10 **`Muse-Glimmer-1.5-30B-fp8`** (`39 SWA + 13 NoPE`, flat `39.3 GiB` across `30K → 120K`, *NoPE layers degraded needle recall — use standard HMA mode for Glimmer*). |

### Preview (Daemon-E2E Unit-Tested — Live Target-Engine GPU Run Pending)

| Engine | Connector | Notes |
|---|---|---|
| **`TensorFold` `1.4.10`** | `shardiokv_tensorfold` | Sync/hydrate bridge over `--prompt-cache-disk` (`0600` atomic restore + SHA-256 + `purge_salt`). CUDA `--prompt-cache-disk` targets hybrid/stateful families. |
| **NVIDIA `TensorRT-LLM`** | `shardiokv_trtllm` | `KvCacheConnectorScheduler` + `KvCacheConnectorWorker` (`memfd` + `CUDA IPC` + `cache_salt`). |
| **Apple Silicon `MLX`** | `shardiokv_mlx` | Hybrid `AttentionKv` (compressed) + `RecurrentState` (lossless) prompt-cache adapter for `mlx-lm`. |

---

## Documentation

| Guide | What it covers |
|---|---|
| **[Getting Started](docs/guide/getting-started.md)** | Plain-English intro, 3-step install, mode chooser, and step-by-step vLLM + zero-Python `llama.cpp` walkthroughs |
| [Installation & systemd](docs/guide/install.md) | `install.sh`, `--systemd`, `--system`, Python wheel, Docker/GHCR, source builds, uninstall |
| [Engine Integrations](docs/guide/engines.md) | Setup & examples for vLLM, SGLang, `llama.cpp`, `TensorFold`, `TensorRT-LLM`, `MLX`, and C-ABI |
| [Codecs, CUDA IPC & Tuning](docs/guide/codecs-and-tuning.md) | `Passthrough`, `Fp8E4m3`, `TurboQuant35`, `TurboQuant25`, `KvtcPerLayer` calibration, L1/L2 NVMe sizing |
| [Security & Isolation](docs/guide/security-and-isolation.md) | `0700`/`0600` UDS auth, `cache_salt`, hard per-salt quotas, `PurgeScope`, `retention: zero`, systemd hardening |
| [Benchmarks & Receipts](docs/guide/benchmarks.md) | Live RTX 4090 & GB10 measurements, hybrid Qwen4-35B-A3B agentic flows, constant-VRAM sparse offload receipts |
| [Architecture & Wire Protocol](docs/ARCHITECTURE.md) | Wire protocol v1, canonical BLAKE3 keys, codec math, isolation invariants |
| [Releasing & Verification](docs/operations/releasing.md) | Reproducible builds, `scripts/ci-local.sh`, `scripts/verify-packaging.sh` |
| [Current Status](docs/runbooks/current-status.md) | Authoritative status ledger (live-qualified vs. preview vs. roadmap) |

## Repository Layout

- `crates/shardiokv-core`: Canonical BLAKE3 `ChunkKey`, `ChannelKind`, `RetentionMode`, outward-rounded 2-level `Super-Box` + `DC-Box` sparse index, wire protocol v1 types.
- `crates/shardiokv-ipc`: Minimal UDS `SCM_RIGHTS` (`MSG_CMSG_CLOEXEC`) + `fstat`-guarded `memfd` transport.
- `crates/shardiokv-daemon`: Standalone Rust `shardiokv` CLI & daemon (`run`, `proxy`, `serve`, `status`, `purge`, `doctor`, `calibrate`), L1 LRU + L2 NVMe spillover, native codecs, zero-SDK `dlopen` `CUDA IPC` + cuBLAS, packed `.sseg` sparse store.
- `crates/shardiokv-capi` + `include/shardiokv.h` + `cpp/shardiokv_llamacpp/`: Zero-Python C-ABI library (`libshardiokv_client.so`) and C++17 `llama-server` slot CLI.
- `python/`: Zero-ABI pure-Python connectors (`shardiokv_vllm`, `shardiokv_sglang`, `shardiokv_trtllm`, `shardiokv_llamacpp`, `shardiokv_tensorfold`, `shardiokv_mlx`, `shardiokv_calibrate`).
- `benchmarks/`: Live GPU constant-VRAM sparse offload benchmark (`phase2_live_receipts.py`), receipts, and automated verifier (`verify_receipts.py`).
- `packaging/` & `examples/`: Reproducible tarball builder, POSIX `install.sh`, hardened `systemd` units, and runnable engine scripts.

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
