# Shardio KV 0.2.0

Standalone, zero-Python Rust external KV-cache storage, transform-coding, and sparse-offload daemon (`shardiokv-daemon`), C-ABI client library (`libshardiokv_client.so`), hardened `systemd` units, and zero-ABI pure-Python connectors for **vLLM**, **SGLang**, **`llama.cpp`**, **`TensorFold`**, **NVIDIA `TensorRT-LLM`**, and **Apple Silicon `MLX`**.

## Highlights

- **Zero-SDK `CUDA IPC` Pools (`PoolKind::CudaIpc`)**: runtime-`dlopen` GPU-to-daemon IPC pools with zero compile-time CUDA SDK dependency and automatic `memfd` fallback (live-verified on RTX 4090).
- **Two New Zero-Calibration Rust Codecs**:
  - `Fp8E4m3`: `~1.97×` compression (`cos = 0.99966`)
  - `TurboQuant25`: `~5.44×` compression (`cos = 0.98253`)
  - Alongside `Passthrough` (enforced lossless on recurrent/sink channels), `TurboQuant35`, and calibrated `KvtcPerLayer`.
- **Six-Engine Coverage in One Zero-ABI Wheel (`shardiokv-0.2.0-py3-none-any.whl`)**:
  - `shardiokv_vllm` — **Live-GPU Qualified** (vLLM `0.35–0.36`, RTX 4090 + GB10 + Keystone standalone).
  - `shardiokv_sglang` — **Live-GPU Qualified** (SGLang `1.0.1` dynamic `HiCacheStorage`, RTX 4090).
  - `shardiokv_llamacpp` + `shardiokv-llamacpp-slot` — **Live-GPU Verified** (`llama.cpp v1.2.0`: full cold server restart restored `232.6 MB` / `2,028` tokens in `54.3 ms`, `cache_n = 2,000` vs `prompt_n = 5`, wrong-salt miss).
  - `shardiokv_tensorfold` — **Preview (Daemon E2E Tested)** (`--prompt-cache-disk` sync/hydrate bridge; on CUDA targets TensorFold hybrid/stateful families).
  - `shardiokv_trtllm` — **Preview (Daemon E2E Tested)** (`KvCacheConnectorScheduler` + `KvCacheConnectorWorker`, `memfd` + `CUDA IPC`).
  - `shardiokv_mlx` — **Preview (Daemon E2E Tested)** (`mlx-lm` hybrid attention + lossless recurrent prompt-cache adapter).
- **Standalone Product Packaging & Docs**:
  - Hardened `systemd` user & system service units + `install.sh --systemd` (`--system --systemd` for system-wide installs).
  - Multi-stage non-root `Dockerfile`, manual multi-arch GHCR workflow, and OIDC PyPI Trusted Publishing workflow.
  - Operator guides (`docs/guide/{install,engines,codecs-and-tuning,security-and-isolation,benchmarks}.md`) and copy-paste scripts in `examples/`.

## Quick Install

```bash
# Native daemon + C-ABI + llama.cpp slot CLI (+ optional --systemd user unit)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.2.0/install.sh | sh -s -- --version v0.2.0 --systemd

# Zero-ABI pure-Python connectors (all 6 engines + shardiokv-calibrate CLI)
pip install --no-deps https://github.com/shardiolabs/shardiokv/releases/download/v0.2.0/shardiokv-0.2.0-py3-none-any.whl
```

## Verification Scope

- Hosted `CI` + `scripts/ci-local.sh` (all 7 gates including reproducible double-build byte comparison, `systemd` unit invariants, `install.sh --systemd` + `--uninstall` roundtrip, and real-daemon E2E tests for all new connectors).
- *CPU and synthetic unit tests are not live GPU qualification.* Live GPU results are documented in [docs/guide/benchmarks.md](https://github.com/shardiolabs/shardiokv/blob/main/docs/guide/benchmarks.md) and [docs/runbooks/current-status.md](https://github.com/shardiolabs/shardiokv/blob/main/docs/runbooks/current-status.md).
