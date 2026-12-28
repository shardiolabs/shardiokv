# Shardio KV v0.5.0

Native vLLM constant-VRAM sparse offload (`shardiokv run --sparse`) across dense and hybrid architectures, isolated async prefetch staging banks, live 27B–32B GB10 qualification (including `Muse-Glimmer-1.5` HMA), and unified new-user onboarding docs.

## Highlights

- **Native vLLM Constant-VRAM Sparse Offload (`shardiokv run --sparse`)**
  - Launch any supported vLLM model with flat-VRAM long-context offload using a single flag and zero edits to vLLM:
    ```bash
    shardiokv run --sparse -- vllm serve Qwen/Qwen3-0.6B --max-model-len 40960
    ```
  - Auto-discovered via vLLM's `vllm.general_plugins` entry point (`shardiokv_vllm.plugin:register`), pairing `ShardioSparseAttentionBackend` with vLLM V1's `CircularBufferManager` (`1` physical block per active request, default `--kv-cache-mib 512`).
  - Supports dense models, hybrid linear+attention models (non-zero first attention layer, e.g. GDN/Mamba + full-attention), interleaved sliding-window layers (native in-VRAM rolling window with zero daemon RPCs), vision encoders, and FP8 KV dtypes required by ModelOpt NVFP4 checkpoints.
  - Tunables: `--sparse-sink`, `--sparse-recent`, `--sparse-max-blocks`, `--sparse-refresh` (default `8`), and `--kv-cache-mib` (default `512`).
- **Isolated Async Prefetch Staging Banks**
  - Replaced the 2-slot ping-pong parity toggle in `ShardioSparseOffloadClient` with a dedicated free-list bank allocator (Bank 0 exclusively for synchronous RPCs, 8 exclusive banks for in-flight async prefetches), preventing cross-layer `memfd` collisions during staggered multi-layer refresh.
- **Unified New-User Documentation**
  - New [Getting Started Guide](../../docs/guide/getting-started.md) with 3-terminal vLLM and zero-Python `llama.cpp` walkthroughs, rewritten plain-English [README.md](../../README.md), and explicit mode/tradeoff guidance across [engines.md](../../docs/guide/engines.md) and [benchmarks.md](../../docs/guide/benchmarks.md).

## Live GPU Receipts (`vLLM 0.35.0–0.36.0`)

| Hardware / Model | Mode | Context | Memory | Cold NVMe / Stored | Live Recall & Notes |
|---|---|---|---:|---:|---|
| **RTX 4090** — `Qwen3-0.6B` | `shardiokv run --sparse` | `32K → 64K → 120K` | **`2,485 MiB` flat** (`0 MiB` growth) | `1.71 → 3.45 → 6.48 GiB` FP8 | ~30K ChatML: exact 15% & 80% needles + absent refusal (`2,461 MiB`) |
| **GB10 121 GiB** — `Qwen3-32B-NVFP4` (Dense, 64L) | `shardiokv run --sparse` | `30K → 64K → 120K` | `31.4 → 32.1 → 32.7 GiB` (`+3.1 → +4.4 GiB`) | `3.67 → 7.88 → 14.38 GiB` FP8 | `3/4` exact at 30K, **exact `COBALT-8841-RIDGE` at 64K**, `NOT PRESENT` at 120K |
| **GB10 121 GiB** — `Qwen3.8-27B-NVFP4` (Hybrid, 48 GDN + 16 full-attn) | `shardiokv run --sparse` | `31K → 66K → 124K` | `44.8 → 45.2 → 45.6 GiB` (`+219 → +936 MiB`) | `0.94 → 2.97 → 5.84 GiB` FP8 | **Exact `COBALT-8841-RIDGE` at `124,421` tokens** (`75.4 s`, `1,650 tok/s`) |
| **GB10 121 GiB** — `Muse-Glimmer-1.5-30B-fp8` (39 SWA + 13 NoPE) | Standard `shardiokv run` (`TurboQuant35`, `SupportsHMA`) | `28K` (2 turns) | Default vLLM pool | **`208.00 → 58.72 MiB` (`3.54×`)** | **`416/416` hits (`0` misses)**, `decode p50 = 1.01 ms`, exact recall on both turns *(recommended over `--sparse` for NoPE full-attention layers)* |

> **Honest tradeoffs:** When active context already fits comfortably in VRAM, or on NoPE (`layer_rope_theta=0`) full-attention models like `Muse-Glimmer-1.5`, use standard `shardiokv run` for full-KV speed and exactness. Use `--sparse` on dense or RoPE hybrid models when long-context KV cache would otherwise exhaust VRAM.

## Install

```bash
curl -fsSL https://labs.shardio.ai/shardiokv/install.sh | sh -s -- --version v0.5.0
python -m pip install --no-deps https://github.com/shardiolabs/shardiokv/releases/download/v0.5.0/shardiokv-0.5.0-py3-none-any.whl
docker pull ghcr.io/shardiolabs/shardiokv:v0.5.0
```
