# Shardio KV (`shardiokv`)

**A single-node external KV cache daemon in Rust for vLLM, SGLang and llama.cpp — no compiled PyTorch extensions.**

Inference engines evict KV cache when VRAM fills up and lose it when the engine process exits. Shardio KV stores reusable prefix blocks out-of-process in host DRAM (with optional local disk spill) and loads matching blocks back instead of running prefill again.

The Python connector wheel has zero required dependencies and ships no compiled PyTorch C++ extensions (it uses the `torch` already installed in your engine environment). The `llama.cpp` proxy and C-ABI client library require no Python at all.

```bash
# 1. Install native binary, C-ABI library, and llama.cpp slot CLI (~/.local)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.5.0/install.sh \
  | sh -s -- --version v0.5.0

# 2. vLLM / SGLang only: install the pure-Python connector wheel in your engine venv
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.5.0/shardiokv-0.5.0-py3-none-any.whl

# 3. Verify and launch (or use `shardiokv serve` + `shardiokv run --attach` for restart persistence)
shardiokv doctor
shardiokv run -- vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1
```

---

## Architecture

```text
             Standard external prefix caching

 vLLM V1 connector     SGLang HiCache L3     llama.cpp proxy / C ABI
         |                     |                      |
         +---------------------+----------------------+
                               |
 Control   AF_UNIX / length-prefixed JSON v1 / peer UID + launch token
 Payload   shared memfd + SCM_RIGHTS (or opt-in CUDA IPC w/ host copy)
                               |
                    shardiokv daemon (Rust)
                               |
              scoped lookup / per-salt quotas / LRU
                               |
             Attention KV ---> selected Rust codec
             Recurrent + protected state ---> verbatim
                               |
                L1 DRAM <---> optional 0600 L2 files


             Separate vLLM V1 sparse attention path (--sparse)

 CUSTOM backend ---> sink + recent + retrieved GPU blocks (no prefix reuse)
        |                                  ^
        v                                  |
 cold FP8 blocks ---> .sseg files ---> indexed async prefetch
```

- **Control plane:** Authenticated Unix domain socket (`AF_UNIX`) with peer UID verification, `0600` launch token, and connection-scoped pools.
- **Data plane:** Linux `memfd` mappings transferred via `SCM_RIGHTS`, plus opt-in `CUDA IPC` (`dlopen`, explicit D2H/H2D transfers). L1 holds compressed blocks in host RAM; optional L2 spills to `0600` files (`POSIX_FADV_DONTNEED`) when `--l2-dir` points to local disk/NVMe.
- **Channel-enforced codecs:** Lossy codecs (`turboquant35`, `turboquant25`, `fp8e4m3`, calibrated `kvtc`) apply only to attention KV. On `RecurrentState` (Mamba/GDN) and `SinkTailVerbatim`, the daemon automatically forces `passthrough` storage and Rust key derivation rejects lossy codecs with `LossyCodecOnLosslessChannel`.
- **Two distinct vLLM paths:** Standard `shardiokv run` wires the V1 KV connector for cross-request prefix reuse. `shardiokv run --sparse` installs a separate vLLM `CUSTOM` attention backend (`vllm.general_plugins`), disables prefix caching (`--no-enable-prefix-caching`), and bounds active GPU KV per sequence with approximate retrieval (no cross-request prefix reuse).

---

## Measured Results

### Standard External Prefix Caching

| Workload | Measurement | Outcome & Caveats |
|---|---|---|
| **GB10, vLLM `0.35.0`, `Qwen3.8-27B-NVFP4` (32,751 tok)** | Baseline cold/warm `25.73 s / 25.69 s` (GPU cache reset) → `Passthrough` `28.37 s / 4.88 s`; `TurboQuant35` **`43.73 s / 4.88 s`** (`2,174.81 → 645.03 MiB`) | `672` external hits, exact passkey. Cold write adds latency (default codec saves memory, not cold time); see `benchmarks.md` for the 4-tenant thrash caveat (`0` external hits under that config). |
| **RTX 4090 Laptop, vLLM `0.36.0`, `Qwen3-1.7B`** | `Passthrough`: `95.42 MB` (`1.00×`, `~0.05 ms` decode p50); `TurboQuant35`: **`29.02 MB` (`3.29×`, `3.02 ms`)**; `KvtcPerLayer` (cuBLAS): **`12.51 MB` (`7.63×`, `0.85 ms`)** | `364/364` hits, exact recall, `0` cross-salt leaks. `cumem` sleep `8.12 → 0.45 GiB`, wake `0.33 s`, `196/196` warm hits, `PURGE(Salt)` cleared all `196`. |
| **GB10, vLLM `0.35.0`, `Muse-Glimmer-1.5-30B-fp8` (HMA)** | `208.00 → 58.72 MiB` (`3.54×`, `TurboQuant35`) | `416/416` external hits, `0` misses, exact recall at 28K. |
| **RTX 4090 Laptop, SGLang `1.0.1`, `Qwen3-1.7B`** | `252 → 58.22 MiB` (`4.33×`, `ShardioHiCacheStorage` L3) | `21/21` warm hits after `/flush_cache`; `fp8_e4m3`: `35/35` bit-exact hits. |
| **RTX 4090 Laptop, `llama.cpp v1.2.0`, `Qwen3-0.6B-Q8`** | Restored `1,937` tokens after cold `llama-server` restart; server prompt eval **`77.9 ms → 26.6 ms`** | Different Bearer token missed. Server prompt-eval timing excludes full proxy/restore latency. |

### vLLM `--sparse` Mode (Bounded Active GPU KV, Approximate Retrieval)

| Hardware & Model | Memory & Cold Disk Files | Retrieval Result (Misses Included) |
|---|---|---|
| **RTX 4090 Laptop, vLLM `0.36.0`, `Qwen3-0.6B`** (`64 MiB` KV pool) | `2,485 MiB` total VRAM at `32K / 64K / 120K`; cold FP8 files `1.71 / 3.45 / 6.48 GiB`; elapsed `21.72 / 45.14 / 99.44 s` | Separate 30K ChatML test: `2/3` needles + absent control passed; 50% depth missed. |
| **GB10, vLLM `0.35.0`, `Qwen3-32B-NVFP4` (dense)** | `+3.0 to +4.4 GiB` unified memory over boot across `30K–120K`; `14.38 GiB` cold FP8 at 120K (`292.97 s`) | 30K: `2/3` needles + absent control. 64K: exact. **120K: missed.** |
| **GB10, vLLM `0.35.0`, `Qwen3.8-27B-NVFP4` (hybrid)** | `+219 to +936 MiB` unified memory over boot across `31K–124K`; `5.84 GiB` cold FP8 at 124K (`75.43 s`) | **31K: `0/3` positive probes** (absent control passed). **66K: missed.** 124K: exact. |
| **GB10, vLLM `0.35.0`, `Muse-Glimmer-1.5-30B-fp8` (NoPE)** | `39,198–39,340 MiB` unified memory across `30K–120K` | **`0/6` probes passed** (absent control also failed). Use standard mode. |

Full hardware configs, standalone Hugging Face full-KV vs. sparse comparisons, and JSON receipts: [docs/guide/benchmarks.md](docs/guide/benchmarks.md).

---

## Use Something Else When

- **Your prefixes already fit in GPU VRAM:** engine-native prefix caching has lower latency and zero serialization overhead.
- **You need multi-node shared KV, RDMA transfer, GPUDirect Storage, or P/D disaggregation:** use **LMCache**, **Mooncake**, or **NVIDIA Dynamo / NIXL**. Shardio KV is intentionally single-host today.
- **You need durable storage across daemon restarts:** standard L2 `.skv` disk spill is overflow capacity; restarting `shardiokv` clears L1 and deletes old `.skv` spill files on startup.
- **You need exact long-context recall:** do not use `--sparse`; sparse retrieval is approximate, slower when full KV fits, and turns off cross-request prefix caching.

---

## Modes & Codecs

| Command | Use Case | Notes |
|---|---|---|
| `shardiokv run -- vllm serve ...` | Single-command external KV cache | Private temporary daemon; exits with the engine. |
| `shardiokv serve` + `shardiokv run --attach -- ...` | Persist cache across engine restarts + `shardiokv status` | Survives engine restarts while `shardiokv serve` stays up. |
| `shardiokv run --sparse -- vllm serve ...` | Bounded active GPU KV on long contexts (vLLM only) | Disables prefix caching; pass `--l2-dir` on local NVMe/SSD for cold `.sseg` spill. |
| `shardiokv serve --codec passthrough` + `shardiokv proxy --engine llamacpp` | Cold-restart slot restore for `llama-server` | Zero Python; shares `--slot-save-path` with `llama-server --slots`. |
| `shardiokv proxy --engine vllm --salt-from-bearer` | Derive per-tenant `cache_salt` from Bearer keys | Cache namespace isolation only — not client authentication. |

| Codec | Calibration | Observed Ratio / Scope |
|---|---|---|
| `passthrough` | None | `1.00×`, bit-exact (forced for `RecurrentState`, `SinkTailVerbatim`, and `llama.cpp` slots) |
| `fp8e4m3` | None | `1.97×`, `cos = 0.99966` (synthetic GPU tensor test) |
| `turboquant35` *(default)* | None | `3.29×` on `Qwen3-1.7B`, `3.54×` on `Muse-Glimmer-1.5-30B-fp8` |
| `turboquant25` | None | `5.44×`, `cos = 0.98253` (synthetic GPU tensor test) |
| `kvtc` | Per-model `.skvcalib` | `7.63×` overall (`17.04×` compressed non-sink chunks) on `Qwen3-1.7B` |

---

## `v0.5.0` Support Matrix

CPU and synthetic daemon tests do not establish live GPU engine qualification.

### Live-GPU Verified (`TP=1`)

| Engine | Integration | Tested Versions & Hardware | Scope & Limits |
|---|---|---|---|
| **vLLM** | V1 `KVConnector` (`shardiokv_vllm.connector`) | `0.35.0`, `0.36.0` (RTX 4090 Laptop, GB10) | Per-request `cache_salt`, `SupportsHMA`, `fp8`, `cumem` sleep/wake, `PURGE(Salt)`. |
| **vLLM (`--sparse`)** | `vllm.general_plugins` (`CUSTOM` backend) | `0.35.0`, `0.36.0` (RTX 4090 Laptop, GB10) | Dense & hybrid models; no cross-request prefix reuse; approximate recall (not for NoPE models). |
| **SGLang** | Dynamic `HiCacheStorage` L3 (`shardiokv_sglang.hicache`) | `1.0.1` (RTX 4090 Laptop) | Deployment-scoped salt; BF16 & `fp8_e4m3`. |
| **`llama.cpp`** | Native `shardiokv proxy` + C++17 `shardiokv-llamacpp-slot` | `v1.2.0` (RTX 4090 Laptop) | Opaque passthrough slot snapshots; requires shared `--slot-save-path`. |

### Preview (Daemon-E2E Tested; Live Target-Engine GPU Runs Pending)

| Engine | Integration |
|---|---|
| **TensorFold** (`1.4.10`) | `shardiokv_tensorfold` prompt-cache snapshot bridge (`passthrough`) |
| **TensorRT-LLM** | `shardiokv_trtllm` external store & connector adapter |
| **MLX** | `shardiokv_mlx` per-layer buffer prompt-cache adapter |
| **Custom native engines** | C-ABI shared library (`libshardiokv_client.so` + `include/shardiokv.h`) |

---

## Documentation

| Guide | Contents |
|---|---|
| [Quickstart](docs/guide/getting-started.md) | Verify a vLLM external hit, restart-only-vLLM test, zero-Python `llama.cpp` proxy |
| [Installation & systemd](docs/guide/install.md) | `install.sh`, `--systemd`, `--system`, wheel, GHCR container, source builds |
| [Engine Integrations](docs/guide/engines.md) | vLLM, SGLang, `llama.cpp`, TensorFold, TensorRT-LLM, MLX, C-ABI, Keystone opt-in |
| [Codecs, CUDA IPC & Tuning](docs/guide/codecs-and-tuning.md) | Codec selection, `kvtc` calibration, CUDA IPC, L1/L2 sizing |
| [Security & Isolation](docs/guide/security-and-isolation.md) | UDS peer UID, launch tokens, `cache_salt`, `--per-salt-mib`, `PURGE(Salt)` |
| [Benchmarks & Receipts](docs/guide/benchmarks.md) | Full hardware configs, cold/warm timings, sparse tradeoffs, JSON receipts |
| [Architecture Notes](docs/ARCHITECTURE.md) | Design rationale and historical codec feasibility tables |
| [Releasing](docs/operations/releasing.md) | Reproducible builds, release-docs CI guard, GHCR & Labs sync checklist |

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
