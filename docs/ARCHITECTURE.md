# Shardio KV — Phase B Codec Evaluation & Phase A Architecture Spec

**Date:** 2026-12-26  
**Scope:** Engineering feasibility spike for an engine-independent, Rust + CUDA external KV-cache daemon for Shardio Labs (`Keystone`), modeled on the LMCache decoupling pattern while eliminating Python/PyTorch ABI fragility and adding compression-at-rest and future sparse-offload support.

> [!NOTE]
> **Historical feasibility note (2026-12-26):** The analytical tables and projections below were written ahead of implementation. For shipped `v0.9.1` behavior and live GPU measurements, see [README.md](../README.md) and [docs/guide/benchmarks.md](guide/benchmarks.md). Notably:
> - `CUDA IPC` pools shipped in `v0.2.0` (`dlopen` runtime CUDA lookup with explicit D2H/H2D transfers); `v0.6.0` added CUDA-pinned `MemfdPool` (`cudaHostRegister`), GPU-side pack/unpack, double-buffered async pipelining, durable L2 persistence (`--l2-durable`), and an opt-in TCP peer KV pool (`--peer-listen`/`--peer`); `v0.7.0` added lazy L2 BLAKE3 hashing, O(1) arena LRU, `4 × 32 MiB` staging with negotiated hex wire keys, a fail-closed `--sparse` NoPE guard, and built-in `rustls` peer TLS/mTLS; `v0.8.0` added bounded-TTL RAM-only ZDR mode (`--retention memory-only`); `v0.9.0` added compact `FP8M` GPU dequantization and layer-wise `_copy_stream` overlap, inline in-HBM TurboQuant paged attention (`--inline-kv turboquant35|turboquant25`), batched L1-RAM-tiered `--sparse` upgrades, `sink_len`-aware SWA probing, and compact `.skvcalib` v2 grouped KVTC calibration; `v0.9.1` added greedy compact `FP8M` staging-bank packing.
> - Standard external loads execute parallel direct-into-`memfd` decode in `StartLoad` (`WaitLayer` returns immediately) and overlap across banks with GPU H2D DMA; background compression runs on saves.
> - Python vLLM/SGLang connectors hash chunk keys with SHA-256 (`O(N)` chained prefix digests `shardiokv:pykey:v2` in `ShardioKVConnector`; native Rust components use BLAKE3); Python model identity derives from model identifier strings rather than weight digests.

---

## Part B: Codec Evaluation — KVTC vs. TurboQuant (and Baselines)

### 1. Algorithmic Comparison

| Dimension | FP8 (Baseline) | TurboQuant (ICLR 2026, arXiv:2504.19874) | KVTC (ICLR 2026, arXiv:2511.01815) |
|---|---|---|---|
| **Core Mechanism** | Per-tensor / per-head E4M3/E5M2 cast | Data-oblivious random orthogonal / Hadamard rotation (PolarQuant) + Lloyd-Max scalar quant + 1-bit QJL residual correction | Un-RoPE Keys → per-layer/group PCA decorrelation → DP adaptive bit allocation → entropy coding (ANS / DEFLATE via nvCOMP) |
| **Calibration Required** | None | **None (data-oblivious)** | **One-time per model** (~100K–500K tokens, ~1–3 min, produces ~30–100 MiB calibration matrix) |
| **Typical Ratio (vs. BF16)** | 2.0× | **4.5× (3.5-bit lossless) – 6.4× (2.5-bit)**; ~6–8× if followed by lightweight entropy coding | **16×–20× (quality-neutral)**, up to **40×+** on high-redundancy GQA |
| **GQA Models (Llama-3.1, Qwen3)** | 2× | Strong (4.5×–6.4×) | **Best-in-class (16×–40×)** — exploits heavy cross-head/channel correlation |
| **MLA Models (DeepSeek, GLM MLA)** | 2× | **Strong (4.5×–6×)** — relies on coordinate uniformity, not low rank | **Diminished (~6×–12×)** — MLA latents are already low-rank projected during training |
| **Hybrid SSM/GDN (Qwen4-35B-A3B)** | Lossless only | Attention layers only; **GDN states must stay verbatim** | Attention layers (10 QSA layers) only; **GDN states must stay verbatim** |
| **Protection Windows Needed** | No | Minimal (optional sinks) | **Yes** — first ~4 attention sinks + last ~128 tokens kept uncompressed |
| **Pre-RoPE Position Independence** | No (post-RoPE) | Post-RoPE unless explicitly un-RoPEd | **Yes (native un-RoPE / re-RoPE)** — makes CacheBlend non-prefix reuse natural |
| **Inline Active-Decode Use** | Native in vLLM/SGLang | **Yes** (with fused attention kernels) | **No** (storage/offload/transfer codec only; decompresses to BF16/FP8 on load) |
| **License / IP Risk** | Open | Paper CC BY 4.0; clean math, easy clean-room CUDA/Rust implementation | Paper + PoC (`kvtc-poc`, NVIDIA authors); standard PCA + DP quant + ANS/nvCOMP, clean-room implementable |

---

### 2. Memory Footprint on Shardio Labs Target Models

Exact uncompressed BF16 KV cache sizes per token (`2 × n_attn_layers × n_kv_heads × head_dim × 2 bytes`) and projected compressed sizes at **128K tokens** (single session and **8 warm sessions**):

| Model Architecture | Attention KV Layers / Shape | BF16 / tok | 1×128K BF16 | 1×128K TurboQuant (3.5b, ~4.5×) | 1×128K KVTC (20× GQA / 10× MLA) | 8×128K BF16 → KVTC |
|---|---|---|---|---|---|---|
| **Llama-3.1-8B** (Dense GQA) | 32L × 8 KVH × 128d | 128 KiB | **16.00 GiB** | **3.56 GiB** | **0.80 GiB** | 128.0 GiB → **6.4 GiB** |
| **Qwen4-35B-A3B** (Hybrid 3:1 GDN+QSA) | **10 QSA L** × 2 KVH × 256d *(+ 30 GDN recurrent states)* | 20 KiB *(+ fixed GDN state)* | **2.50 GiB** *(+ ~50–100 MiB GDN)* | **0.56 GiB** *(+ GDN verbatim)* | **0.13 GiB** *(+ GDN verbatim)* | 20.0 GiB → **~1.8 GiB** *(incl. GDN)* |
| **Qwen4-35B-A3B at 1M** (native max) | 10 QSA L × 2 KVH × 256d | 20 KiB | **20.00 GiB** | **4.44 GiB** | **1.00 GiB** | 160.0 GiB → **~8.8 GiB** |
| **70B Dense GQA** (Llama-3.3-70B class) | 80L × 8 KVH × 128d | 320 KiB | **40.00 GiB** | **8.89 GiB** | **2.00 GiB** | 320.0 GiB → **16.0 GiB** |
| **DeepSeek MLA** (61L, d_c=512+d_R=64) | 61L × 576 latent | 68.6 KiB | **8.58 GiB** | **1.91 GiB** | **~0.86 GiB** *(est. 10× on MLA)* | 68.6 GiB → **~6.9 GiB** |

> [!IMPORTANT]
> **Critical Hybrid-Model Catch (Qwen4-35B-A3B & Nemotron 3.5):**
> In Qwen4-35B-A3B, 30 of 40 layers are **Gated DeltaNet (GDN)** recurrent layers. Unlike attention KV caches, errors in a recurrent state matrix compound exponentially across all subsequent tokens. Any external KV daemon supporting Keystone's flagship recipes **must treat recurrent/SSM/conv states as a separate lossless channel** alongside compressed attention KV blocks.

---

### 3. Bandwidth & Encode/Decode Latency Math (128K Llama-3.1-8B = 16 GiB Raw)

Comparing the wall-clock cost of restoring a warm 128K session from storage vs. recomputing prefill:

| Path | Payload Moved | Compute Overhead (GPU) | Transfer Time | Total Restore Time | Speedup vs. 128K Re-Prefill (~20–40 s) |
|---|---|---|---|---|---|
| **Re-prefill (no external cache)** | 0 | 20,000–40,000 ms | 0 | **20–40 s** | 1× |
| **Raw BF16 — GB10 Unified RAM (~150 GB/s)** | 16.0 GiB | ~0 ms | ~107 ms | **~110 ms** *(but 8 sessions = OOM)* | ~200× |
| **Raw BF16 — Discrete PCIe Gen4 x16 (~24 GB/s)** | 16.0 GiB | ~0 ms | ~670 ms | **~670 ms** | ~35× |
| **Raw BF16 — Gen4 NVMe (~6 GB/s)** | 16.0 GiB | ~0 ms | ~2,670 ms | **~2.7 s** | ~10× |
| **TurboQuant 3.5b — Discrete PCIe Gen4** | 3.56 GiB | ~35–60 ms *(FWHT + LUT, overlapped)* | ~148 ms | **~160–190 ms** | ~150× |
| **TurboQuant 3.5b — Gen4 NVMe** | 3.56 GiB | ~35–60 ms *(overlapped)* | ~590 ms | **~610 ms** | ~45× |
| **KVTC 20× — Discrete PCIe Gen4** | 0.80 GiB | ~75–160 ms *(per-layer GEMM + nvCOMP ANS)* | ~33 ms | **~110–180 ms** | ~160× |
| **KVTC 20× — Gen4 NVMe** | 0.80 GiB | ~75–160 ms *(overlapped layer-by-layer)* | ~133 ms | **~180–260 ms** | **~110×** |

#### Key Compute Insights
1. **Why per-layer PCA beats full cross-layer PCA in KVTC:** Concatenating all 32 layers of Llama-3.1-8B gives `d = 32,768` (a `32768 × 32768` FP16 matrix is **2 GiB**!). Using **per-layer (or 4-layer-group) PCA** keeps the projection matrix at `1024 × 1024` per layer (**64 MiB total** across 32 layers) and executes on FP16 Tensor Cores in **~45–90 ms** for 128K tokens — easily pipelined layer-by-layer behind NVMe/PCIe transfers.
2. **Why TurboQuant is so fast:** Fast Walsh-Hadamard Transform (FWHT) costs $O(d \log d)$ ops per head (`128 × 7 = 896` adds/subs per vector) with zero external matrix memory reads, running memory-bandwidth-bound on GPU.
3. **Chunk-granularity pipelining:** Compressing/decompressing in **256-token chunks per layer group** matches vLLM/SGLang's layer-by-layer async hooks (`start_load_kv` / `wait_for_layer_load`), hiding nearly all GPU codec compute behind storage I/O.

---

### 4. Recommended Codec Strategy: Pluggable `KvCodec` Trait

Do **not** pick only one codec. Both solve complementary operational constraints:

| Tier | Codec | Default Use Case | Ratio | Calibration |
|---|---|---|---|---|
| **Tier 0** | `Passthrough` (+ optional LZ4) | Hybrid GDN/SSM recurrent states, first 4 sink tokens, last 128 tail tokens, small contexts (`< 2K` tokens) | 1.0×–1.3× | None |
| **Tier 1 (Default)** | `TurboQuantStorage` (chunk-centered Haar rotation + 3-bit Lloyd-Max + 1-bit QJL on K + optional ANS) | **Zero-config day-1 default** for every model (GQA and MLA), zero calibration files required. *(M0 empirical requirement: per-chunk mean centering on Keys is mandatory on QK-Norm models like Qwen3 to prevent channel DC-bias collapse.)* | **4.4×–5.2×** | **None** |
| **Tier 2 (High-Density)** | `KvtcStorage` (un-RoPE + per-layer PCA + DP quant + nvCOMP ANS) | **Opt-in / recipe-bundled** for long-context GQA & high-concurrency parking; calibration file (`kvtc-calib.safetensors`) ships with or is generated once per model digest | **16×–40×** | One-time (~2 min) |

---

## Part A: Phase 1 Architecture & Wire-Protocol Specification (`shardiokv`)

### 1. System Architecture

`shardiokv` is a standalone **Rust + optional runtime-`dlopen` cuBLAS** daemon (zero Python/PyTorch in the server process) supervised by Keystone under the same private-process-group security contract as Keystone ADR 0033 / ADR 0059.

```mermaid
flowchart TB
    subgraph Keystone["Keystone Controller (Rust)"]
        Sup["Process Supervisor & Budget Accounting"]
        Rec["ADR 0058 Router Recall (Plane 1)"]
    end

    subgraph Engine["Inference Engine Process (vLLM / SGLang / Future llama.cpp & TensorFold)"]
        Attn["Paged KV HBM Pool"]
        Shim["Thin Engine Connector Shim\n(vLLM KVConnectorBase_V1 | SGLang HiCacheStorage)"]
        Attn <-->|"GPU ptr / CUDA IPC / memfd"| Shim
    end

    subgraph Daemon["shardiokv Daemon (Rust + CUDA/C++ FFI — Zero Python)"]
        UDS["Control Plane (UDS + PeerCred / Token Auth)"]
        DataPlane["Data Plane (CUDA IPC / memfd / Pinned DMA)"]
        Index["Salt-Scoped Chunk Index + Hard Quota Evictor (ARC / IsolatedLRU)"]
        Codec["Pluggable KvCodec Engine\n(Passthrough | TurboQuant FWHT | KVTC PCA+nvCOMP)"]
        L1["L1 Tier: Pinned Host DRAM Pool (Compressed)"]
        L2["L2 Tier: Encrypted/0600 NVMe Arena (Optional, Disabled under retention: zero)"]
        Sparse["Phase 2 Hook: Page Summary / Wave Index\n(HiSparseConnector / RetroInfer)"]

        UDS --> Index
        DataPlane <--> Codec
        Codec <--> L1
        L1 <--> L2
        Index --> L1
        Index -.-> Sparse
    end

    Sup -->|"spawn, UDS health, /metrics, SIGTERM"| Daemon
    Sup -->|"render connector config"| Engine
    Shim <-->|"Control RPC (UDS)"| UDS
    Shim <-->|"Zero-Copy Tensor Slab"| DataPlane
```

### 2. Why This Eliminates LMCache's Production Pain Points
- **Zero PyTorch ABI coupling:** The daemon is a single static Rust binary linked only against CUDA driver/runtime (`cudart` / `nvcomp` loaded dynamically or bundled). Engine Python shims use **pure Python + `ctypes` / DLPack / `torch.cuda.ipc`** — never compiled against a specific PyTorch wheel, so upgrading vLLM `0.35 → 0.36` or SGLang `0.5.23 → 1.0.1` never breaks the KV server.
- **Native parking survival:** Owned by Keystone's launch incarnation; outlives engine sleep/wake (`torch-memory-saver`) and `restart_only` stops, releasing or keeping host pools deterministically under Keystone memory accounting.
- **Security by construction:** Binds **Unix Domain Sockets only** (`0700` launch directory, `SO_PEERCRED` UID check + per-launch 256-bit bearer token). No unauthenticated HTTP admin port; no remote script-execution routes; strict `retention: zero` enforcement (refuses starting or disables L2 disk cleanly).

---

### 3. Object Key, Scoping & Isolation Contract

Every stored chunk is addressed by a deterministic 32-byte BLAKE3 key derived from length-prefixed canonical inputs:

```text
ChunkKey = BLAKE3(
    schema_version          ||  // u16 (1)
    model_digest            ||  // SHA-256 of resolved weights / config.json
    kv_layout_fingerprint   ||  // (engine_kind, dtype, layout_tag, tp_size, kv_rank, head_dim, n_kv_heads)
    channel_kind            ||  // 0 = AttentionKV, 1 = RecurrentState (GDN/SSM), 2 = SinkTailVerbatim
    codec_id                ||  // 0 = Passthrough, 1 = TurboQuant3.5, 2 = KvtcPerLayer
    calib_digest            ||  // 32 zero bytes if uncalibrated, else SHA-256 of kvtc-calib.safetensors
    layer_group_id          ||  // u16 (supports layer-by-layer pipelining)
    prefix_token_hash       ||  // chained BLAKE3 over token IDs [0 .. chunk_end] (or chunk-local for CacheBlend)
    chunk_token_offset      ||  // u32 (0 for position-independent pre-RoPE chunks)
    cache_salt                  // mandatory length-prefixed bytes (up to 1024 B; no character restrictions)
)
```

**Isolation & Retention Invariants:**
1. **Hard salt isolation:** `cache_salt` is mandatory in the key hash — two callers with different salts can *never* collide, even in single-process or multi-tenant deployments (unlike LMCache's in-process connector bug #2878).
2. **Hard per-salt memory quotas:** Unlike LMCache's soft 1-second-delayed `IsolatedLRU`, `shardiokv` enforces synchronous admission quotas per salt group before allocating arena slabs.
3. **`retention: zero` compatibility:** Under `retention: zero`, Keystone does not start `shardiokv` (matching ADR 0033 §10). Under `retention: standard`, L2 NVMe is opt-in and uses `0600` files under `<state>/kv/<incarnation>/` purged on key revocation, deployment stop, or TTL expiry.

---

### 4. Control-Plane & Data-Plane Wire Protocol (v1)

#### Transport Split
- **Control Plane:** Length-prefixed JSON frames (`u32 LE` length + UTF-8 JSON) over **Unix Domain Socket** (`<launch_dir>/shardiokv.sock`), authenticated on `HELLO` with `SO_PEERCRED` UID verification, a 32-bit protocol version, and a constant-time 256-bit launch token.
- **Data Plane (Zero-Copy):** Tensor bytes **never** traverse the socket:
  - **`v0.1.0` — Linux `memfd` (`SCM_RIGHTS`):** Engine maps a pre-allocated Linux `memfd` shared memory slab (`RegisterPool(Memfd)`, fd passed via `SCM_RIGHTS` with `MSG_CMSG_CLOEXEC` and `fstat` size validation). Pools are scoped per-connection `(conn_id, pool_id)` for safe multi-rank `TP > 1` operation.
  - **`v0.2.0` (Deferred) — Discrete GPU (`CUDA IPC`):** Direct GPU-to-GPU `cudaIpcMemHandle_t` pool registration is reserved in wire-v1 (`PoolKind::CudaIpc`) and returns `unsupported_pool` in `v0.1.0`.

#### Core RPC Messages

| RPC | Direction | Purpose |
|---|---|---|
| `HELLO(token, engine_id, layout, capabilities)` | Engine → Daemon | Authenticates, negotiates codec (`TurboQuant` / `KVTC` / `Passthrough`), verifies `calib_digest`. |
| `REGISTER_POOL(pool_id, kind: CudaIpc \| Memfd, handle/fd, shape, dtype)` | Engine → Daemon | Registers KV buffers or staging slabs once per launch (re-called after sleep/wake!). |
| `UNREGISTER_POOL(pool_id)` | Engine → Daemon | Cleanly releases CUDA IPC mappings **before** engine deep-sleep (`torch-memory-saver`), fixing LMCache's sleep/wake unregister gap (#4071). |
| `BATCH_EXISTS(keys[]) → bitset` | Engine → Daemon | Fast prefix probe (microsecond lock-free hash lookup) used by vLLM/SGLang schedulers to compute cache-hit prefix length. |
| `START_LOAD(op_id, req_id, transfers[{key, pool_id, slot_ids[], layer_group, rope_offset}])` | Engine → Daemon | Launches async decode + H2D scatter for requested chunks/layers; returns immediately. |
| `WAIT_LAYER(op_id, layer_group, timeout_ms) → status` | Engine → Daemon | Signals when `layer_group`'s CUDA event / memfd barrier is ready for attention execution. |
| `START_SAVE(op_id, transfers[{key, pool_id, slot_ids[], layer_group, rope_offset, is_sink_or_tail}])` | Engine → Daemon | Launches async D2H/IPC gather + GPU codec encode into L1/L2 arena. |
| `WAIT_SAVE(op_id) → stats` | Engine → Daemon | Drains async saves before slots are recycled; returns compressed bytes & ratio. |
| `PURGE(scope: Salt \| Model \| All, propagate?: bool)` | Keystone → Daemon | Synchronous local purge (and optional full-mesh peer propagation returning `failed_peers` on partial failure) on inference-key revocation or deployment stop. |
| `LOCATE(keys[]) → NodePrefixMatch[]` | Router / Keystone → Daemon | Non-pinning prefix-affinity probe across `"local"` and configured peer daemons for KV-aware routing. |
| `METRICS() → ShardioKvMetrics` | Keystone → Daemon | Content-free telemetry: L1/L2 bytes, compression ratio, hit/miss by salt, codec encode/decode p50/p99 ms, eviction counts, durable L2 recovery count, and peer pool counters. |

When `--peer-listen <ip:port>` and/or `--peer <host:port>` are configured, daemons also speak a compact length-prefixed JSON + raw binary payload peer protocol over authenticated TCP (`Exists { keys, pin }`, `Get { keys }`, `Purge { scope, fence_ms }`) with constant-time shared-token auth, absolute deadlines, per-peer failure cooldowns, and fallback owners. Single-host daemons open zero network sockets by default.

---

### 5. Engine Connector Surfaces (Thin Shims)

#### A. vLLM (`KVConnectorBase_V1` — Zero C++ Build)
Rendered by Keystone via `--kv-transfer-config '{"kv_connector":"ShardioKVConnector","kv_connector_module_path":"shardiokv_vllm.connector",...}'`:
- **Scheduler side:**
  - `get_num_new_matched_tokens(request, num_computed_tokens)` → calls `BATCH_EXISTS` over UDS using `request.cache_salt` and block token hashes.
  - `build_connector_meta(scheduler_output)` → packs `(key, block_ids, rope_offset)` metadata for the worker.
- **Worker side:**
  - `register_kv_caches(kv_caches)` → calls `REGISTER_POOL` with `cudaIpcGetMemHandle` (or `memfd`).
  - `start_load_kv(forward_context)` → fires `START_LOAD` asynchronously across layer groups.
  - `wait_for_layer_load(layer_name)` → calls `WAIT_LAYER` (waits on CUDA IPC event — no CPU tensor copy!).
  - `save_kv_layer(layer_name, kv_layer, attn_metadata)` → fires `START_SAVE` on a side stream.
  - `wait_for_save()` → calls `WAIT_SAVE`.
- **Phase 2 extension:** Compose via vLLM's `MultiConnector` alongside `HiSparseConnector` so `shardiokv` backs sparse-attention Top-K page loads directly.

#### B. SGLang (`HiCacheStorage` L3 Backend)
Plugs into SGLang's native **HiCache** L3 interface (using SGLang's vendor-neutral UDS + `memfd` pattern, or `PUT /hicache/storage-backend` when idle):
- `batch_exists(keys)` → `BATCH_EXISTS` (with `cache_salt` namespace prefix).
- `batch_get(keys, target_buffers)` → `START_LOAD` + `WAIT_LAYER` into SGLang's pre-allocated L2 pinned buffer (zero Python object serialization).
- `batch_set(keys, source_buffers)` → `START_SAVE` + `WAIT_SAVE` asynchronously from L2.
- **Key benefit:** Completely bypasses SGLang's fragile `lmcache` wheel build and torch version pin!

#### C. Future Engines (llama.cpp & TensorFold)
- **llama.cpp:** Phase 1.5 bridge via llama-server's slot state save/restore buffer (or a small upstream C++ hook calling `libshardiokv_client.so` directly over UDS + `memfd`).
- **TensorFold:** Native Zig C-ABI client calling `libshardiokv_client.so` over UDS + `memfd` — zero Python anywhere in the stack.

---

### 6. Concrete Build & Validation Roadmap (Milestone 0 → Phase 2)

| Milestone | Deliverable | Pass Gate (Real Hardware — CPU/Fake Is Not Qualification) |
|---|---|---|
| **M0 — Offline Codec Benchmark** *(1–2 weeks)* | Standalone Python/CUDA + Rust benchmark harness on real captured KV tensors from **Llama-3.1-8B** and **Qwen4-35B-A3B** (QSA layers + verbatim GDN). Benchmarks **FP8 vs. TurboQuant (2.5b/3.5b) vs. KVTC (10×/20×/30×)** on LongBench, RULER/multi-needle, and GSM8K/Tools. | Measure actual compression ratio, perplexity/recall delta (`≤ 1–2 pts` vs BF16), and encode/decode GB/s on idle GB10 + discrete RTX GPU. Decide default bit-budgets. |
| **M1 — `shardiokv` Daemon + vLLM Shim** *(3–4 weeks)* | Rust daemon (`UDS` + `CUDA IPC` / `memfd`, L1 compressed DRAM arena, `Passthrough` + `TurboQuantStorage`, hard salt quotas, `UNREGISTER_POOL` sleep hook) + pure-Python `ShardioKVConnector`. | Passes Keystone LC-equivalent matrix on vLLM: `cache_salt` zero-leakage, wake-from-park cache hit, ≥4.5× L1 capacity vs raw BF16, zero torch ABI coupling. |
| **M2 — KVTC Codec + SGLang HiCache + NVMe L2** *(3–4 weeks)* | Add `shardiokv-calibrate` CLI + `KvtcStorage` (per-layer PCA + nvCOMP ANS) + SGLang `HiCacheStorage` shim + `0600` NVMe L2 tier. | ≥16× compressed warm storage on GQA, <300 ms 128K restore from NVMe, passes SGLang + vLLM multi-turn recall and `retention: zero` enforcement. |
| **M3 — Phase 2 Sparse Offload & Recall Unification** *(follow-on)* | Add page-summary / RetroInfer Wave Index to `shardiokv`; bind vLLM `HiSparseConnector` (native fit for Qwen4-35B-A3B QSA!); unify metrics & policies with Keystone ADR 0058. | Bounded GPU VRAM at 256K–1M tokens on GB10 with ≥95% multi-needle & multi-hop recall. |
