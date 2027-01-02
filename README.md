# Shardio KV (`shardiokv`)

**An external KV cache daemon in Rust for vLLM, SGLang and llama.cpp — no compiled PyTorch extensions, `~4 MiB` boot RSS, built-in compression, durable NVMe L2, and opt-in TCP peer pooling.**

Inference engines evict KV cache when VRAM fills up and lose it when the engine process exits. Shardio KV stores reusable prefix blocks out-of-process in host DRAM and optional durable NVMe L2 (or shares them across hosts via an opt-in peer pool), loading matching blocks back over CUDA-pinned `memfd` instead of running prefill again.

The Python connector wheel has zero required dependencies and ships no compiled PyTorch C++ extensions (it uses the `torch` already installed in your engine environment and pins `memfd` via stdlib `ctypes` `cudaHostRegister`). The `llama.cpp` proxy and C-ABI client library require no Python at all.

```bash
# 1. Install native binary, C-ABI library, and llama.cpp slot CLI (~/.local)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.9.2/install.sh \
  | sh -s -- --version v0.9.2

# 2. vLLM / SGLang only: install the pure-Python connector wheel in your engine venv
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.9.2/shardiokv-0.9.2-py3-none-any.whl

# 3. Verify and launch (or use `shardiokv serve --l2-dir ... --l2-durable` + `shardiokv run --attach`)
shardiokv doctor
shardiokv run -- vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1
```

---

## Architecture

![Shardio KV v0.9.2 architecture](docs/assets/shardiokv-architecture.svg)

- **Control plane:** Authenticated Unix domain socket (`AF_UNIX`) with peer UID verification, `0600` launch token, and connection-scoped pools. Zero network listeners open by default; optional multi-node peer serving (`--peer-listen` / `--peer`) supports constant-time shared-token auth with built-in pure-Rust TLS / mutual TLS (`--peer-tls-cert`, `--peer-tls-key`, `--peer-tls-ca`).
- **Data plane:** Multi-bank (`4 × 32 MiB`) Linux `memfd` pools transferred via `SCM_RIGHTS` and page-locked via stdlib `ctypes` `cudaHostRegister` (`10.8 GB/s` H2D on a 16 GiB discrete GPU, matching `torch.empty(..., pin_memory=True)`), greedy compact `FP8M` bank packing with GPU dequantization (`~2×` less PCIe H2D traffic), multi-layer bank batching (completing synchronously in `start_load_kv()` by default so vLLM preserves `FULL_AND_PIECEWISE` decode CUDA graphs, with opt-in `layer_overlap: true` / `SHARDIOKV_LAYER_OVERLAP=1` for `_copy_stream` overlap), batched CUDA-pinned Mamba/GDN DMA (including split kernel blocks and detached prefill checkpoints), O(1) LRU `Arc<Vec<u8>>` L1 arena with lazy L2 BLAKE3 hashing, negotiated 64-char hex wire keys with combined hybrid probing, parallel direct-into-`memfd` Rayon decode, plus opt-in `CUDA IPC`. Optional L2 spills to `0600` files (`POSIX_FADV_DONTNEED`, parallel lock-free NVMe reads); `--l2-durable` adds a BLAKE3-checksummed binary snapshot (`manifest.v2.bin`) + WAL (`manifest.v2.wal`) surviving graceful daemon restarts.
- **Channel-enforced codecs:** Lossy codecs (`fp8e4m3`, `turboquant35`, `turboquant25`, calibrated `kvtc` v1/v2) apply only to attention KV. On `RecurrentState` (Mamba/GDN/PLE) and `SinkTailVerbatim`, the daemon automatically forces `passthrough` storage and Rust key derivation rejects lossy codecs with `LossyCodecOnLosslessChannel`.
- **Three vLLM paths:** Standard `shardiokv run` wires the V1 KV connector for cross-request prefix reuse (supporting `TP >= 2`, `PP >= 2`, chunked prefill, `sink_len` SWA, and `SupportsHMA`). `shardiokv run --inline-kv turboquant35|turboquant25` adds in-HBM Triton TurboQuant paged attention (`3.37×` GPU KV capacity with CUDA Graphs ON for `turboquant35`, `5.83×` with `--enforce-eager` for `turboquant25`, and full `ShardioKVConnector` compatibility). `shardiokv run --sparse` installs a separate vLLM `CUSTOM` attention backend (`vllm.general_plugins`), disables prefix caching (`--no-enable-prefix-caching`), supports an opt-in L1-RAM cold tier (`--sparse-ram-mib`) and batched 3-zone Triton decode, fails closed on NoPE full-attention architectures unless `--sparse-allow-nope` is passed, and bounds active GPU KV per sequence with approximate retrieval (no cross-request prefix reuse).

---

## Measured Results

### Standard External Prefix Caching & Inline TurboQuant (`v0.6.0`–`v0.9.2`)

| Workload | Measurement | Outcome & Caveats |
|---|---|---|
| **RTX PRO 6000 Blackwell Max-Q (`96 GiB`), vLLM `0.36.0` & `llama.cpp` (`v0.9.2`, `eec6e71`)** | **`GPT-OSS-20B`** (`1 GiB` BF16 KV, auto-aligned SWA-128 `chunk_tokens=128`): Stock (`13,122–13,631` tok) `T4/T5/T7` `0.5011 / 0.5061 / 0.5226 s` (`256.28 tok/s` mean) → Standard (`13,855–14,354` tok) **`0.1780 / 0.1495 / 0.1517 s`** (`2.82–3.44×`, `255.80 tok/s`, `-0.19%`) → ZDR (`14,096–14,586` tok, `--allow-swap` container test) **`0.1682 / 0.0967 / 0.0843 s`** (`2.98–6.20×`, `255.69 tok/s`, `-0.23%`). **`Gemma-4-26B-A4B-NVFP4`** (`2 GiB` FP8 KV): Stock (`22,430–22,699` tok) `T4/T5` `0.9491 / 0.9494 s` (`166.68 tok/s`) → Standard (`23,301–23,877` tok) **`0.1530 / 0.1147 s`** (**`6.20× / 8.28×`**, `23,552` tok restored, **`167.05 tok/s`**, `+0.22%`; `T7` missed at `1.0381 s` with `0` ext hits). **`llama-server` proxy** (8,146 tok): `--cache-ram 0` auto-injected, `T1b` `HIT-RESIDENT`, cross-tenant live-slot `T6` `MISS` with **`0`** cached tokens, `T4` `HIT` (`8,141/8,146` tok), `/slots` `403`, bad JSON `400`, `/v1/responses` `BYPASS` → `HIT`. | `10/10` exact passkeys on every vLLM arm (`0` cross-salt hits on `T6`) and `FULL_AND_PIECEWISE` CUDA graphs preserved (`piecewise_override_detected=false`). Prompt lengths differed slightly across arms because the harness seeded text per arm name (`~5%` longer on Shardio KV arms). Session environment details (`transformers 5.27.1`, `llama.cpp v1.2.0`, GGUF filename, `--l1-mib 16384`, container swap/memlock) were recorded outside the JSON receipt: [rtxpro6000-v092-qual.json](bench/e2e_before_after/results/rtxpro6000-v092-qual.json). |
| **16 GiB discrete GPU (RTX 4090 Mobile), vLLM `0.36.0`, `Qwen3-0.6B` (`v0.9.1` greedy `FP8M` packing & `LMCache 0.6.0rc2` MP, 7,962 tok chat)** | Stock `0.2396–0.2423 s`; **LMCache MP** (`chunk=256`, `3.02 GiB` boot / `4.87 GiB` 4×8K RSS): `0.1430–0.1453 s` warm (`0.2901 s` post-restart); **Shardio KV `Fp8E4m3 cb=4`** (`v0.9.1` greedy `FP8M` packing): **`0.1277–0.1335 s`** (`overlap_on`) / **`0.1300–0.1308 s`** (`overlap_off`, **`0.1417 s` Warm1**, **`0.1502 s`** post-restart); **`Fp8E4m3 cb=16`** (`#20`, `4.27 MiB` boot / `1,932 MiB` 4×8K RSS, `2.58×` less RAM): **`0.1286–0.1304 s`** warm (`0.1887 s` post-restart); **`Passthrough cb=4`**: `0.1455–0.1459 s` warm (**`0.1614 s`** post-restart). | 100% exact needle recall across all arms; beats `LMCache 0.6.0rc2` MP warm TTFT even at default `cb=4` with zero compiled PyTorch extensions. Receipts: [rtx4090-fp8-bank-packing-ablation.json](bench/e2e_before_after/results/rtx4090-fp8-bank-packing-ablation.json), [rtx4090-shardiokv-vs-lmcache-060rc2-v090-chat.json](bench/e2e_before_after/results/rtx4090-shardiokv-vs-lmcache-060rc2-v090-chat.json). |
| **GB10 (`121.7 GiB`), vLLM `0.35.0`, `Qwen4-35B-A3B-NVFP4` (`#20` hybrid 30-GDN + 10-QSA Standard & ZDR, 15.5K tok, `704 MiB` GPU KV)** | `0.0%` GPU prefix hit rate (`14,784/15,511` tokens restored from RAM). Post-eviction warm TTFT (`T4 / T5`): Stock `3.241 / 3.249 s` → Standard **`0.250 / 0.247 s`** (`13.0–13.2×`) → ZDR **`0.242 / 0.242 s`** (**`13.4×` faster than stock**). Cold prefill+save dropped `-160.7 ms` (Standard) / `-56.0 ms` (ZDR) vs `v0.8.0`. | `20/20` exact passkeys, `PIECEWISE` CUDA graphs (`-1.5%` decode), ZDR `4.13 GiB VmLck` / `0 kB` swap / `0` disk logs, `HTTP 400` unsalted refusal (`0.6 ms` stream / `14.6 ms` non-stream), `0` cross-salt hits, `0` orphans. Receipt: [gb10-qwen4-35b-a3b-zdr-v090.json](bench/e2e_before_after/results/gb10-qwen4-35b-a3b-zdr-v090.json). |
| **16 GiB discrete GPU (RTX 4090 Laptop), vLLM `0.36.0`, `Qwen3-0.6B` (`v0.9.0` warm TTFT, KVTC v2, ZDR, & inline TurboQuant)** | **Warm TTFT (7,966 tok chat):** Stock `0.301 s` / `0.242 s` → `Fp8E4m3` (`4.14 MiB` boot, `1.91×`) `0.312 s` / **`0.176 s` Turn 2 / `0.148 s` Turn 1 (`1.63×` vs stock, `decode_p50 = 444 µs`, `0.186 s` post-restart)**; `Passthrough` **`0.153 s / 0.153 s`** (`0.182 s` post-restart). **Grouped KVTC v2 (`--group-size 4 --shared-basis`, `15.35 MiB` artifact):** **`11.14×`** stored KV (`3.50 GiB → 321.7 MiB`, `2,604/2,604` hits). **Inline `--inline-kv turboquant35` (2 GiB KV, CUDA Graphs ON):** **`63,040` GPU KV tokens (`3.37×` vs stock `18,688`)**, `B=8` **`8/8` recall** at **`179.3` agg tok/s**. **`--retention memory-only` ZDR:** unsalted bypassed (`0` B), salted warm `0.169 s` (`868` hits) + combined with `--inline-kv turboquant35` (`63,040` KV tok, `924` hits). | 100% exact bare-code recall across Stock, `Fp8E4m3`, `Passthrough`, KVTC v2, ZDR, and inline `turboquant35` (`B=8`). Receipt: [rtx4090-v090-qual.json](bench/e2e_before_after/results/rtx4090-v090-qual.json). `--inline-kv turboquant25` (`5.83×`, `108,928` KV tok) hit `1/4` at `B=4` (expected 2.5-bit tradeoff on 0.6B). |
| **GB10, vLLM `0.35.0`, `Muse-Glimmer-1.5-30B-fp8` (27,960 tok, HMA)** | Stock `19.33 s` cold / `19.38–19.42 s` warm → `Passthrough` `19.88 s` / **`0.296–0.326 s`** (**`65×`**); `Fp8E4m3` (`1.95×`) **`19.33 s` / `0.310–0.319 s`** (**`63×`**, `37 µs` decode p50); `TurboQuant35` (`4.14×`) `19.21 s` / `0.344–0.350 s` (`2.14 GiB` vs `7.04 GiB` 5×28K RSS); Durable NVMe L2 (`--l1-mib 64 --l2-durable` across `SIGTERM`) **`0.445 s`** (**`44×`**) | `2.8 MiB` boot RSS, `3,458/3,458` hits (`0` cross-tenant). `Passthrough` and `Fp8E4m3` passed 100% of needle turns; under aggressive 3.5-bit `TurboQuant35` on Glimmer's NoPE `head_dim=512` layers, Turn 1 passed while Turn 2 missed on raw completions. |
| **16 GiB discrete GPU (RTX 4090 Mobile), vLLM `0.36.0`, `Qwen3-0.6B` (7,962 tok, chat) vs. `LMCache 0.6.0rc2 MP`** | Stock `0.300 s` / `0.251–0.252 s`; **LMCache MP** (`2.43 GiB` boot / `4.87 GiB` loaded RSS): `0.313 s` / **`0.152–0.156 s`** (`0.297 s` post-restart); **Shardio KV `Fp8E4m3`** (`3.89 MiB` boot / `2.42 GiB` 4×8K RSS): **`0.339 s`** (`0.291 s` cross-tenant cold) / **`0.160–0.168 s`** (`1.58×` vs stock on Turn 2, **`0.182 s`** post-restart); `Passthrough`: `0.364 s` / **`0.161–0.224 s`** (`0.191 s` post-restart); `TurboQuant35` (`3.86×`, `1.26 GiB` 4×8K RSS): `0.404 s` / `0.370–0.423 s` | **100% exact needle containment** on all recorded turns (`3/3` Stock without restart; `4/4` including post-engine-restart for LMCache and all three Shardio KV codecs; `TurboQuant35` wrapped Turn 2 / restart in a short sentence) over `/v1/chat/completions` (`enable_thinking=false`), `1,736` hits, zero compiled PyTorch extensions and zero required wheel dependencies. |
| **2× GB10 (200 GbE), vLLM `0.35.0`, `Qwen3-4B` (11,992 tok, `TurboQuant35`)** | Durable L2 (`--l1-mib 16`, `SIGTERM` + restart): `21.11 s → 6.61 s` (`1,656/1,656` recovered); Two-host Peer Pool: `7.04 s → 4.36 s` (`1,656` remote hits, `purge --propagate` cleared `3,312` chunks); `TP=2`: `3.42 s → 2.92 s`; `PP=2`: `3.51 s → 3.39 s` | Exact needle recall across all four suites, exact 50/50 shard/stage split, `0` cross-tenant hits. *(Run on `386515a` ahead of the `v0.6.0` data-plane rewrite.)* |
| **16 GiB discrete GPU (RTX 4090 Mobile), vLLM `0.36.0`, `Qwen3-0.6B` 16-Tenant NVMe & Chunked-Prefill Soak** | 4-step 8,007-tok chunked prefill (`--max-num-batched-tokens 2048`): `4.36 s → 3.02 s` (`868/868` hits, `800` NVMe reads); 16-tenant churn (`14,688` spills, `12,687` evictions): GPU VRAM flat `5,627 MiB`, `L1 = 15.94/16 MiB`, `L2 = 511.89/512 MiB`, daemon RSS `183 → 170 MiB` (`114 MiB` after `purge --all`, `0` `.skv` left) | Exact needle recall on cold, warm, and post-churn NVMe replays (`2.87 s` / `2.97 s`). |
| **16 GiB discrete GPU (RTX 4090 Mobile), vLLM `0.36.0`, `Qwen3-1.7B` & SGLang `1.0.1` & `llama.cpp v1.2.0`** | vLLM `KvtcPerLayer` (cuBLAS): **`7.63×`** (`95.42 → 12.51 MB`, `0.85 ms` decode p50, `364/364` hits, `cumem` sleep/wake); SGLang `HiCache` L3: **`4.33×`** (`252 → 58.22 MiB`, `21/21` hits); `llama.cpp` cold restart: `1,937` tokens restored, prompt eval **`77.9 ms → 26.6 ms`** | Exact recall, `0` cross-salt leaks. Server prompt-eval timing on `llama.cpp` excludes full proxy/restore latency. |

### vLLM `--sparse` Mode (Bounded Active GPU KV, Approximate Retrieval)

| Hardware & Model | Memory & Cold Disk Files | Retrieval Result (Misses Included) |
|---|---|---|
| **16 GiB discrete GPU (RTX 4090 Mobile), vLLM `0.36.0`, `Qwen3-0.6B`** (`64 MiB` KV pool) | `2,485 MiB` total VRAM at `32K / 64K / 120K`; cold FP8 files `1.71 / 3.45 / 6.48 GiB`; elapsed `21.72 / 45.14 / 99.44 s` | Separate 30K ChatML test: `2/3` needles + absent control passed; 50% depth missed. |
| **GB10, vLLM `0.35.0`, `Qwen3-32B-NVFP4` (dense)** | `+3.0 to +4.4 GiB` unified memory over boot across `30K–120K`; `14.38 GiB` cold FP8 at 120K (`292.97 s`) | 30K: `2/3` needles + absent control. 64K: exact. **120K: missed.** |
| **GB10, vLLM `0.35.0`, `Qwen3.8-27B-NVFP4` (hybrid)** | `+219 to +936 MiB` unified memory over boot across `31K–124K`; `5.84 GiB` cold FP8 at 124K (`75.43 s`) | **31K: `0/3` positive probes** (absent control passed). **66K: missed.** 124K: exact. |
| **GB10, vLLM `0.35.0`, `Muse-Glimmer-1.5-30B-fp8` (NoPE)** | `39,198–39,340 MiB` unified memory across `30K–120K` | **`0/6` probes passed** (absent control also failed). Use standard mode. |

Full hardware configs, standalone Hugging Face full-KV vs. sparse comparisons, and JSON receipts: [docs/guide/benchmarks.md](docs/guide/benchmarks.md).

---

## Use Something Else When

- **Your prefixes already fit in GPU VRAM:** engine-native prefix caching has lower latency and zero serialization overhead.
- **You need RDMA fabric transfers, GPUDirect Storage, CacheBlend non-prefix reuse, or prefill/decode disaggregation:** use **LMCache**, **Mooncake**, or **NVIDIA Dynamo / NIXL**. Shardio KV's opt-in peer pool uses TCP (with optional built-in TLS / mTLS) for small clusters without RDMA/GDS infrastructure.
- **You need cross-engine KV interchange:** blocks written by vLLM are read by compatible vLLM configs; SGLang and `llama.cpp` maintain their own layouts.
- **You need exact long-context recall:** do not use `--sparse`; sparse retrieval is approximate, slower when full KV fits, and turns off cross-request prefix caching.

---

## Modes & Codecs

| Command | Use Case | Notes |
|---|---|---|
| `shardiokv run -- vllm serve ...` | Single-command external KV cache | Private temporary daemon; exits with the engine. |
| `shardiokv serve --l2-dir /nvme/skv --l2-durable` + `shardiokv run --attach -- ...` | Persist cache across engine **and** daemon restarts | WAL + BLAKE3 binary snapshot (`manifest.v2.bin`) survives graceful `SIGTERM`; omit `--l2-durable` for ephemeral overflow. |
| `shardiokv serve --peer-listen ... --peer ... --peer-token-file ... [--peer-tls-cert ... --peer-tls-key ... --peer-tls-ca ...]` | Multi-node peer KV pool (TCP or built-in TLS/mTLS) | Shares compressed chunks over authenticated TCP or built-in `rustls` TLS/mTLS with `Locate` affinity and `shardiokv purge --propagate`. |
| `shardiokv run --inline-kv turboquant35 -- vllm serve ...` | Expand active GPU HBM KV capacity (`3.37×` `turboquant35` / `5.83×` `turboquant25`) | Pure-Triton vLLM `CUSTOM` backend (`turboquant35` with CUDA Graphs ON recommended for exact recall; `turboquant25` tested with `--enforce-eager`); compatible with `ShardioKVConnector` and `--retention memory-only`. |
| `shardiokv serve --retention memory-only --max-ttl-secs 1800` | Bounded-TTL RAM-only ZDR mode | Refuses L2 disk, peers, sparse RPCs, and file-backed engines; requires non-empty `cache_salt`, volatile-zeros L1 payloads on eviction/expiry/shutdown, and hardens against core dumps and swap. Live-GPU verified on RTX 4090 (including with `--inline-kv turboquant35`). |
| `shardiokv run --sparse --sparse-ram-mib 512 --l2-dir /nvme/skv -- vllm serve ...` | Bounded active GPU KV on long contexts (vLLM only) | Disables prefix caching; approximate retrieval; `--sparse-ram-mib` keeps compressed cold blocks in L1 RAM before spilling `.sseg` files to `--l2-dir`; add `--sparse-cross-layer-hints` for batched decode. |
| `shardiokv serve --codec passthrough` + `shardiokv proxy --engine llamacpp` | Cold-restart slot restore for `llama-server` | Zero Python; shares `--slot-save-path` with `llama-server --slots`. |
| `shardiokv proxy --engine vllm --salt-from-bearer` | Derive per-tenant `cache_salt` from Bearer keys | Cache namespace isolation only — not client authentication. |

| Codec | Calibration | Observed Ratio / Scope |
|---|---|---|
| `passthrough` | None | `1.00×`, bit-exact (`0.296 s` warm on GB10 Glimmer 1.5; forced for `RecurrentState`, `SinkTailVerbatim`, and `llama.cpp` slots) |
| `fp8e4m3` | None | `1.91×–1.97×`, `cos = 0.99966` (fastest compressed codec: `0.128–0.134 s` warm on 16 GiB discrete GPU, `0.310 s` warm & exact recall on GB10 Glimmer 1.5) |
| `turboquant35` *(default)* | None | `2.91×–4.33×` (`4.14×` on GB10 Glimmer 1.5, `3.86×` on 16 GiB discrete GPU Qwen3-0.6B; see NoPE raw-completion caveat in `benchmarks.md`) |
| `turboquant25` | None | `5.44×`, `cos = 0.98253` (synthetic GPU tensor test) |
| `kvtc` | Per-model `.skvcalib` (v1 or grouped v2) | `7.63×` overall (`17.04×` non-sink) on `Qwen3-1.7B` v1; **`11.14×`** overall on `Qwen3-0.6B` grouped v2 (`--group-size 4 --shared-basis`, `2.68×` smaller artifact) |

---

## `v0.9.2` Support Matrix

CPU and synthetic daemon tests do not establish live GPU engine qualification.

### Live-GPU Verified (`TP=1` and Two-Host `TP=2` / `PP=2`)

| Engine | Integration | Tested Versions & Hardware | Scope & Limits |
|---|---|---|---|
| **vLLM** | V1 `KVConnector` (`shardiokv_vllm.connector`) | `0.35.0`, `0.36.0` (1× & 2× GB10, 16 GiB discrete GPU / RTX 4090 Laptop) | Per-request `cache_salt`, `SupportsHMA`, `fp8` GPU dequant, `cumem` sleep/wake, `PURGE(Salt)`, chunked prefill, durable L2, 2-host peer pool, `TP=2`, `PP=2`, grouped KVTC v2, `--retention memory-only` ZDR. *(Built-in peer TLS/mTLS and `sink_len`-pinned SWA probing are CPU/synthetic-tested only.)* |
| **vLLM (`--inline-kv`)** | `vllm.general_plugins` (`CUSTOM` Triton backend) | `0.36.0` (16 GiB discrete GPU / RTX 4090 Laptop) | `turboquant35` (`3.37×` HBM, CUDA Graphs ON, `8/8` batch recall) and `turboquant25` (`5.83×` HBM, accuracy tradeoff); works with `ShardioKVConnector` and `--retention memory-only`. |
| **vLLM (`--sparse`)** | `vllm.general_plugins` (`CUSTOM` backend) | `0.35.0`, `0.36.0` (GB10, 16 GiB discrete GPU / RTX 4090 Laptop) | Dense & hybrid models; batched 3-zone Triton decode, `--sparse-ram-mib`, `--sparse-cross-layer-hints`; no cross-request prefix reuse; approximate recall. *(Default NoPE refusal guard and `--sparse-allow-nope` override are CPU/synthetic-tested only.)* |
| **SGLang** | Dynamic `HiCacheStorage` L3 (`shardiokv_sglang.hicache`) | `1.0.1` (16 GiB discrete GPU / RTX 4090 Mobile, `TP=1`) | Deployment-scoped salt; BF16 & `fp8_e4m3`. Multi-rank `batch_exists_all_ranks()` / `locate()` CPU-tested only. |
| **`llama.cpp`** | Native `shardiokv proxy` + C++17 `shardiokv-llamacpp-slot` | `v1.2.0` (16 GiB discrete GPU / RTX 4090 Mobile) | Opaque passthrough slot snapshots; requires shared `--slot-save-path`. |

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
| [Quickstart](docs/guide/getting-started.md) | Verify a vLLM external hit, restart-only-vLLM test, durable L2, zero-Python `llama.cpp` proxy |
| [Installation & systemd](docs/guide/install.md) | `install.sh`, `--systemd`, `--system`, wheel, GHCR container, source builds |
| [Engine Integrations](docs/guide/engines.md) | vLLM, SGLang, `llama.cpp`, TensorFold, TensorRT-LLM, MLX, C-ABI, Keystone opt-in |
| [Codecs, CUDA IPC & Tuning](docs/guide/codecs-and-tuning.md) | Codec selection, `kvtc` calibration, CUDA-pinned `memfd` & CUDA IPC, durable L2, peer pools |
| [Security & Isolation](docs/guide/security-and-isolation.md) | UDS peer UID, launch tokens, `cache_salt`, `--per-salt-mib`, `PURGE(Salt)`, `--propagate` |
| [Benchmarks & Receipts](docs/guide/benchmarks.md) | Full hardware configs, cold/warm timings, LMCache comparison, sparse tradeoffs, JSON receipts |
| [Architecture Notes](docs/ARCHITECTURE.md) | Design rationale and historical codec feasibility tables |
| [Releasing](docs/operations/releasing.md) | Reproducible builds, release-docs CI guard, GHCR & Labs sync checklist |

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
