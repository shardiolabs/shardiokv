# Shardio KV — Current Status

Single authoritative status record for `shardiokv`. Pending pull-request entries
live under [docs/changes/](../changes/README.md).

**CPU and synthetic unit tests are not live GPU qualification.** Every item
below states explicitly what was proved live on GPU vs. unit-tested.

## 0.9.0 Inline TurboQuant Paged Attention, Warm-Hit TTFT Optimizations, Batched RAM-Tiered `--sparse`, Grouped KVTC v2 & Live ZDR Qualification — 2026-12-31

### Live-GPU Verified (`16 GiB discrete GPU (RTX 4090 Laptop)`, `vLLM 0.36.0`, `Qwen/Qwen3-0.6B`)
- **Warm-hit TTFT data-plane optimizations (`#20`):** Added compact `FP8M` loads (`HelloAck.raw_fp8_load` / `TransferSpec.raw_fp8_dst_offset`, ~50% less PCIe H2D traffic) with bit-exact pure-PyTorch GPU dequantization (`_dequant_fp8m_gpu`) and 8-wide unrolled CPU fallback, multi-layer bank batching per `StartLoad` RPC, layer-wise `_copy_stream` overlap (`wait_for_layer_load`), and hex-key probing (dense `Qwen/Qwen3-0.6B` path live-GPU verified below; single-RPC batched CUDA-pinned Mamba/GDN & Indexer transfers and combined hybrid `batch_exists` probing are synthetic-CUDA tested — see below).
  - **7,966-token chat benchmark (`enable_thinking=false`, `--no-enable-prefix-caching --enforce-eager`, receipt `bench/e2e_before_after/results/rtx4090-v090-qual.json`):** Stock `vLLM 0.36.0` `0.301 s` cold / `0.242 s` warm (`4/4` exact bare-code recall); `Fp8E4m3` (`cb=4`) **`4.14 MiB`** boot / `2,473.0 MiB` 4×8K RSS (`1.91×`), `0.312 s` cold / **`0.176 s` Turn 2 / `0.148 s` Turn 1 (`1.63×` vs stock)** / **`0.186 s`** post-engine-restart, daemon `decode_p50 = 444 µs` (down from `1,106 µs` in `v0.7.0`), `2,604/2,604` hits, `5/5` exact recall; `Passthrough` (`cb=4`) `3.95 MiB` boot, `0.310 s` cold / **`0.153 s` Turn 2 / `0.153 s` Turn 1 (`1.58×` vs stock)** / **`0.182 s`** post-engine-restart, `2,604/2,604` hits, `5/5` exact recall.
- **Inline in-HBM TurboQuant paged attention (`shardiokv run --inline-kv turboquant35|turboquant25`, `#21`):** Pure-Triton `ShardioTurboQuantAttentionBackend` registered via `vllm.general_plugins` on `AttentionBackendEnum.CUSTOM` with zero vLLM source patches, stateless immutable per-token rotated quantization, single-launch fused Triton store, block-tiled GQA-shared Split-K decode (`AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE`), bounded tiled chunked prefill, and heterogeneous BF16/packed `ShardioKVConnector` integration (canonical `K_THEN_V_NHD` dense BF16 wire serialization across 4D/5D layouts and format-distinct `packed_u8` fingerprinting).
  - **Raw kernel microbenchmark (`B=8`, `T=8,192`, `H_q=16`, `H_kv=8`, `D=128`):** Stateless `turboquant35` (`K6+V3`, `152 B`) store+decode measured **`0.451 ms`** vs **`1.181 ms`** BF16 `F.scaled_dot_product_attention` (`2.62×` faster while `3.37×` smaller HBM KV).
  - **`--inline-kv turboquant35` (CUDA Graphs ON, `2 GiB` KV pool):** **`63,040` GPU KV tokens (`3.37×` vs stock `18,688`)**, 4,076-token needle recall **`True`**, `B=8` unique concurrent prompts (`16,728` prompt + `419` output tokens with `ShardioKVConnector` saves active) **`8/8` exact recall** (`2.336 s`, **`179.3` agg tok/s**).
  - **`--inline-kv turboquant25` (`--enforce-eager`, `2 GiB` KV pool, `K3+V2` `88 B`):** **`108,928` GPU KV tokens (`5.83×` vs stock)**, 4,079-token needle recall `True`, `B=4` `1/4` exact recall (expected accuracy tradeoff of 2.5-bit compression on 0.6B; `turboquant35` recommended for exact recall).
- **High-concurrency `--sparse` upgrades (`#21`):** Exact 2-way/3-way online-softmax LSE merge + batched 3-zone (`[sink | cold | recent]`) Triton GQA decode (`lse_merge.py`), zero-cat rolling `recent` buffers, opt-in L1-RAM-first cold tier (`--sparse-ram-mib <N>`) with capacity-exact RAM accounting, read-only eviction planning, atomic `.sseg` spillover with rollback, single-model ownership per layer, per-layer FIFO chronological commit serialization, scope-aware purge fencing (`Salt`/`Model`/`All`), batched `SparseQueryBlocksBatch` RPCs, and `--sparse-cross-layer-hints`.
  - **`shardiokv run --sparse --sparse-ram-mib 512 --sparse-cross-layer-hints`:** 4,076-token needle recall **`True`**, `B=4` `4/4` exact recall with **`0` `.sseg` NVMe spills** (100% L1 RAM), `B=8` **`8/8` exact recall** (`23.0` agg tok/s, automatically spilling overflow to `224` `.sseg` files).
- **Grouped KVTC calibration & `.skvcalib` v2 live vLLM serving (`--group-size`, `--shared-basis`, `#21`):** Joint cross-layer greedy marginal-gain rate-distortion bit allocation + pooled shared-basis `.skvcalib` v2 (`15.35 MiB` vs `41.10 MiB` v1 = **`2.68×`** smaller artifact, `8.82 s` CLI wall time in `rtx4090-v090-qual.json`).
  - **Live 7,966-token chat serving (`rtx4090-v090-qual.json`):** **`11.14×`** effective stored KV compression (`3.50 GiB → 321.7 MiB` across 4×8K), `2,604/2,604` hits including full engine restart (`1.447 s`), **`5/5` exact bare-code recall** (`1.35 s` cold / `1.43–1.47 s` warm on 0.6B — intended for maximum storage density rather than sub-200 ms TTFT on tiny models).
- **Live `--retention memory-only` ZDR qualification (`#18` + `#21`, `rtx4090-v090-qual.json`, `--max-ttl-secs 1800`):**
  - `Fp8E4m3` + `shardiokv proxy --engine vllm --salt-from-bearer` (`7,967` tokens): unsalted request bypassed cleanly (`0` bytes stored, `0` hits, exact recall); `Bearer tenant-alpha` cold `0.327 s` (`910.2 MB` L1, `0` L2 bytes, exact recall) → warm **`0.169 s`** (`868` hits, exact recall); cross-tenant `Bearer tenant-beta` `0` additional hits; `shardiokv purge --all` cleared the arena to `0` raw bytes / `0` L1 bytes remaining.
  - Combined `--retention memory-only --inline-kv turboquant35` (`2 GiB` KV pool, CUDA Graphs ON, `8,513` tokens): **`63,040` GPU KV tokens (`3.37×`)**, unsalted bypassed (`0` bytes stored), salted cold `0.921 s` (`287.6 MB` packed_u8) → warm **`0.724 s`** (`924` hits), **`3/3` exact recall**.

### CPU / Synthetic Tested (Not Yet Live-GPU Qualified)
- **Batched Mamba/GDN & Indexer CUDA-pinned DMA and combined hybrid `batch_exists` probing (`#20`):** Verified via Rust/Python synthetic CUDA tensor E2E tests (`test_multi_engine_warm_ttft_optimizations.py`); live hybrid-model GPU re-measurement remains pending.
- **`sink_len`-aware SWA probing (`#21`):** Discovers `sink_len` on SWA KV groups, protects leading sink chunks under `SinkTailVerbatim`, accounts for local prefix hits, and fails closed on unaligned sink/window boundaries (`python/tests/test_swa_sink_len_connector.py` with mocked and genuine vLLM `KVCacheGroup` layouts; not yet live-GPU qualified on a `sink_len`-pinned SWA checkpoint).
- **Still pending live GPU qualification:** GB10 (`aarch64` / `vLLM 0.35.0`) inline TurboQuant + batched `--sparse` + two-host mTLS peer pool (`#16`) + `PP=2` chunked-prefill re-check + native `HiSparseConnector` (`QSAIndexer`) on Qwen4; live `sink_len`-pinned SWA checkpoint; SGLang multi-rank `TP >= 2`; live TensorFold/TensorRT-LLM/MLX GPU runs.

## 0.8.0 Bounded-TTL Memory-Only ZDR Mode (`--retention memory-only`) — 2026-12-29

### CPU / Synthetic Tested (Not Yet Live-GPU Qualified)
- **Bounded-TTL memory-only ZDR mode (`#18`):** Added `RetentionMode::MemoryOnly` (`--retention memory-only`) across `shardiokv-core`, `shardiokv-ipc`, `shardiokv-daemon`, and `shardiokv_vllm` while keeping `RetentionMode::Zero` strictly forbidden:
  - Unconditionally refuses `--l2-dir`, `--l2-durable`, `--l2-max-mib`, `--peer-listen`, `--peer`, `--peer-tls-*`, all sparse RPCs (`sparse_forbidden`), `shardiokv run --sparse`, file-backed engines (`llama.cpp`, `TensorFold`, `--slot-save-path`, `--prompt-cache-disk`, enforced before `--dry-run`), `--attach` with retention flags, and `shardiokv proxy --engine llamacpp` against a `memory-only` daemon.
  - Enforces non-empty `cache_salt` in Rust (`ChunkKey::derive` -> `KeyError::EmptySaltForbidden`, `KvArena::insert` -> `ArenaError::EmptySaltForbidden`) and wire handlers (`StartSave`/`StartLoad` -> `"empty_salt_forbidden"`, plus `"salt_mismatch"` on `StartLoad`), advertises `"retention": "memory_only"` and `"max_ttl_secs"` in `HelloAck`, and bypasses external lookup/save in `ShardioKVConnector` when `cache_salt` is absent or empty.
  - Enforces `--max-ttl-secs <60..=3600>` (default `1800` s) on lookup and via a dedicated sweeper thread, volatile-zeros L1 payloads and RAII-guarded temporary `StartSave`/`StartLoad` gather/encode/decode buffers on drop under `MemoryOnly` (including batch and early-return error paths), purges the arena on graceful shutdown, applies `RLIMIT_CORE=0` / `PR_SET_DUMPABLE=0` / `MADV_DONTDUMP`, and checks `RLIMIT_MEMLOCK` + `/proc/swaps` (`mlockall` or startup refusal unless `--allow-swap`).
  - Verified in Rust/Python unit and E2E suites (`cargo test --workspace --locked`, `test_multi_engine_memory_only_zdr.py`, `scripts/ci-local.sh`).
- **Still pending live GPU qualification:** Live GPU `--retention memory-only` ZDR run, two-host GB10 mTLS peer pool live GPU run, SGLang multi-rank `TP >= 2` (`batch_exists_all_ranks()` / `locate()`), live TensorFold/TensorRT-LLM/MLX GPU runs, and live two-host `PP >= 2` re-check under multi-step chunked prefill microbatches.

## 0.7.0 Built-In Peer TLS/mTLS, Data-Plane Latency Optimization & `--sparse` NoPE Guard — 2026-12-28

### Live-GPU Verified (`16 GiB discrete GPU (RTX 4090 Mobile)`, `vLLM 0.36.0`)
- **Data-plane latency optimizations (`#14`):** Deferred `payload_blake3` hashing in `KvArena` until L2 NVMe spillover, replaced `VecDeque<ChunkKey>` with an O(1) intrusive `LruQueue`, tuned Linux glibc `M_MMAP_THRESHOLD = 4 MiB`, pre-allocated `Fp8E4m3RustCodec::encode` writes, negotiated compact 64-char hex wire keys via `HelloAck.hex_keys` (`derive_chunk_keys_hex_batch`), upgraded vLLM staging to `4 × 32 MiB` banks with hoisted `_save_plans`, early pure-save return in `start_load_kv()`, per-bank `bank_load_events`, full `wait_for_save()` drain preserving synchronous `Purge`, fail-closed UDS socket teardown on RPC error, and `ShardioKVConnector.shutdown()`.
  - **Chat-formatted apples-to-apples vs. `LMCache 0.6.0rc2 MP` (`Qwen/Qwen3-0.6B`, `7,962` tokens, `/v1/chat/completions`, `enable_thinking=false`):** Exact needle containment on all recorded turns (`3/3` Stock without restart; `4/4` including post-engine-restart for LMCache MP and all three Shardio KV codecs; `TurboQuant35` embedded the needle in prose on Turn 2 / restart). `Fp8E4m3` measured **`3.89 MiB`** boot / **`2,473.2 MiB`** 4×8K RSS (vs LMCache `2,484.2 MiB` boot / `4,986.1 MiB` 4×8K RSS), `0.339 s` cold (`0.291 s` cross-tenant cold), **`0.160 s`** Turn 2 / `0.168 s` Turn 1 (`1.58×` vs stock `0.252 s`; LMCache `0.152–0.156 s`), and **`0.182 s`** post-engine-restart (**`1.64×`** faster than LMCache's `0.297 s`). `Passthrough` measured `3.83 MiB` boot / `3,604.2 MiB` 4×8K RSS, `0.364 s` cold / `0.224 s` Turn 2 / `0.161 s` Turn 1 / `0.191 s` post-restart. `TurboQuant35` measured `3.83 MiB` boot / `1,288.0 MiB` 4×8K RSS (`3.86×`), `0.404 s` cold / `0.423 s` Turn 2 / `0.370 s` Turn 1 / `0.438 s` post-restart. Receipt: `bench/e2e_before_after/results/rtx4090-shardiokv-vs-lmcache-060rc2-chat.json`.

### CPU / Synthetic Tested (Not Yet Live-GPU Qualified)
- **Built-in peer TLS and mutual TLS (`#16`, pure-Rust `rustls` with `ring` provider):** Added `--peer-tls-cert`, `--peer-tls-key`, `--peer-tls-ca`, and `--peer-tls-server-name` on `shardiokv serve` and `shardiokv run` (rejected with exit 2 under `shardiokv run --attach`). Verified in Rust/Python unit and E2E suites (`multinode_peer_mtls_and_negative_security_guards`, `tls_pem_and_host_extraction_validation`, `tls_absolute_deadlines_bound_fragmented_handshake_records_and_blocked_writes`) covering `rcgen` CA + mTLS `Exists`/`StartLoad`+promotion/`Locate`/`Purge --propagate`, per-operation wall-clock `DeadlineTcpStream` enforcement on trickled valid TLS records and blocked writes, single-fd `O_NOFOLLOW | O_NONBLOCK` bounded PEM reads with exact `0600`/`0400` (`0o7777` mask) key permissions, pre-bind TLS validation, and negative checks for plaintext clients, missing client certs, rogue CAs, wrong tokens inside mTLS, and wrong SNI.
- **Fail-closed `--sparse` NoPE architecture guard & `60 s` HiSparse UDS timeout (`#15`):** Verified in zero-dependency Python/CLI unit tests (`test_multi_engine_sparse_guard.py`) covering explicit `no_rope_layers` precedence over `no_rope_layer_interval`, sliding-only NoPE exemption, `layer_rope_theta == 0`, Transformers v5 `rope_parameters`, strict affirmative `SHARDIOKV_SPARSE_ALLOW_NOPE` parsing, and `--sparse-allow-nope` CLI validation.
- **Still pending live GPU qualification:** Two-host GB10 mTLS peer pool live GPU run, SGLang multi-rank `TP >= 2` (`batch_exists_all_ranks()` / `locate()`), live TensorFold/TensorRT-LLM/MLX GPU runs, and live two-host `PP >= 2` re-check under multi-step chunked prefill microbatches.

## 0.6.0 High-Throughput Data Plane, Durable L2, Multi-Node Peer Pool & Live `TP=2`/`PP=2` Qualification — 2026-12-28

### Live-GPU Verified (`RTX 4090 Laptop` & `1× / 2× GB10 121 GiB`, `vLLM 0.35.0–0.36.0`)
- **High-throughput vLLM data plane + zero-copy `Arc<Vec<u8>>` L1 arena + parallel direct-into-`memfd` decode + fast Rust codecs (`#11`):**
  - **GB10 `Muse-Glimmer-1.5-30B-fp8` (`vLLM 0.35.0`, `27,960` tok, 5×28K = `139.8K` tok, `SupportsHMA`):** Stock `19.33 s` cold / `19.38–19.42 s` warm → `Passthrough` **`0.296–0.326 s`** warm (`65.4×` vs stock, `0.372 s` post-restart, exact recall); `Fp8E4m3` (`1.95×`) **`19.33 s` cold (`+0.00 s` overhead) / `0.310–0.319 s` warm (`62.7×` vs stock, `0.346 s` post-restart, `decode p50 = 37 µs`, exact recall, `4,405 MiB` vs `7,210 MiB` 5×28K RSS)**; `TurboQuant35` (`4.14×`, `2,191 MiB` 5×28K RSS) `19.21 s` cold / `0.344–0.350 s` warm / `0.365 s` post-restart and **`0.445 s`** post-`SIGTERM` durable NVMe L2 (`1,729/1,729` parallel NVMe reads, `43.6×` vs stock; Turn 1 exact, Turn 2 missed on raw completion under 3.5-bit lossy quantization on NoPE `head_dim=512`). Receipt: `bench/e2e_before_after/results/gb10-muse-glimmer-15-30b-v060.json`.
  - **RTX 4090 Laptop `Qwen/Qwen3-0.6B` (`vLLM 0.36.0`, `7,944` tok) apples-to-apples vs. `LMCache 0.6.0rc2 MP`:** Stock `0.279 s` cold / `0.241–0.252 s` warm; LMCache MP (`3,142 MiB` boot / `4,987 MiB` loaded RSS) `0.293 s` cold / `0.147–0.149 s` warm (`0.292 s` post-restart); Shardio KV `Fp8E4m3` (`3.96 MiB` boot / `2,280 MiB` 4×8K RSS) `0.454 s` cold / **`0.164–0.194 s` warm (`1.47×` vs stock, `0.182 s` post-restart, `decode p50 = 0.95 ms`)**; `Passthrough` `0.684 s` cold / **`0.173–0.201 s` warm (`0.181 s` post-restart)**; `TurboQuant35` (`3.86×`, `1,241 MiB` 4×8K RSS) `0.421 s` cold / `0.346–0.380 s` warm. *(Caveat: all five configurations—including Stock vLLM—failed the raw `/v1/completions` needle string check on this prompt; TTFT, hit counts, and RSS are directly comparable.)* Receipt: `bench/e2e_before_after/results/rtx4090-shardiokv-vs-lmcache-060rc2.json`.
- **Two-host GB10 durable L2, peer KV pool, `TP=2`, and `PP=2` qualification (`#9`, `Qwen/Qwen3-4B`, `vLLM 0.35.0`, `11,992` tok, `200 GbE`):**
  - Durable L2 (`--l1-mib 16 --l2-durable`, `SIGTERM` + restart): `1,656/1,656` chunks (`415.72 MiB`) recovered, `21.11 s → 6.61 s` (`3.20×`), exact needle.
  - Two-host peer pool: `1,656` remote hits (`415.72 MiB` transferred & promoted), `7.04 s → 4.36 s` (`1.61×`), `0` cross-tenant hits, `purge --propagate` freed `3,312` chunks across both hosts (`0` post-purge hits), exact needle.
  - Two-host `TP=2`: exact 50/50 shard split (`211.04 MiB` / `1,656` hits per host), `3.42 s → 2.92 s` (`1.17×`), exact needle.
  - Two-host `PP=2`: exact 50/50 stage split (`110.82 MiB` / `414` hits per host), `3.51 s → 3.39 s` (`1.03×`), exact needle. Receipt: `bench/e2e_before_after/results/gb10-two-host-v060-qual.json`.
- **RTX 4090 Laptop chunked prefill & 16-tenant NVMe/RSS soak (`#10`, `vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `--max-num-batched-tokens 2048`, `--l1-mib 16 --l2-max-mib 512 --l2-durable`):**
  - 4-step 8,007-tok chunked prefill cached `868/868` chunks (`4.36 s → 3.02 s`, `800` parallel NVMe reads, exact needle); 16-tenant churn (`14,688` spills, `12,687` evictions) held GPU VRAM flat at `5,627 MiB` (`109 MiB` idle on shutdown), `L1 = 15.94/16 MiB`, `L2 = 511.89/512 MiB`, bounded daemon RSS (`183.3 → 170.1 MiB`, `114.1 MiB` after `purge --all` with `0` `.skv` left), and `868/868` post-churn NVMe replay hits (`2.87 s` / `2.97 s`, exact needle). Receipt: `bench/e2e_before_after/results/rtx4090-memory-nvme-soak.json`.
- **Documentation & release guard (`#7`, `#8`):** Shipped engineering-first README/Quickstart/benchmarks rewrite and automated `scripts/check-release-docs.sh` CI guard.
- **Still pending live GPU qualification:** SGLang multi-rank `TP >= 2` (`batch_exists_all_ranks()` / `locate()`), live TensorFold/TensorRT-LLM/MLX GPU runs, and live two-host `PP >= 2` re-check under multi-step chunked prefill microbatches.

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
