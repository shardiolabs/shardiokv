# Changelog

All notable changes to `shardiokv` are documented in this file.

## [0.9.2] - 2027-01-02

### Fixed
- **vLLM decode CUDA graphs preserved by default (`python/shardiokv_vllm/connector.py`, `#26`):**
  - Changed `ShardioKVConnector`'s `layer_overlap` default from enabled (`"1"`) to opt-in (`"0"` / `False`) via a shared `_resolve_layer_overlap()` helper in both `__init__` and `requires_piecewise_for_cudagraph()`, so default configurations complete batched GPU staging-bank restores synchronously in `start_load_kv()` and retain vLLM's `FULL_AND_PIECEWISE` decode CUDA graphs instead of downgrading to `PIECEWISE`. Opting in via `kv_connector_extra_config.layer_overlap: true` or `SHARDIOKV_LAYER_OVERLAP=1` still enables layer-wise overlap and returns `requires_piecewise_for_cudagraph() -> True`.
- **Heterogeneous Hugging Face configs on `transformers 5.27+` (`python/shardiokv_vllm/connector.py`, `#26`):**
  - Added `_safe_hf_attr()`, `_safe_hf_positive_int()`, `_hf_per_layer_config()`, `_resolve_layer_hf_dims()`, and `_resolve_hf_dims()` to catch `RuntimeError` subclasses (`AmbiguousGlobalPerLayerAttributeError`) on global `num_key_value_heads`, `head_dim`, and `layer_types`, read `collections.abc.Sequence` per-layer views (`_PerLayerConfigView`) by layer index, and prefer authoritative `model_config` helpers (`get_total_num_hidden_layers`, `get_total_num_kv_heads`, `get_head_size`) over inferred guesses—fixing startup crashes on heterogeneous SWA/global architectures such as Gemma 4.
- **Order-independent SWA `sliding_window` chunk-size alignment (`python/shardiokv_vllm/connector.py`, `#26`):**
  - Derives `min_unit` and starting attention chunk size independently of group enumeration order, and reduces `chunk_tokens` via `gcd(chunk_tokens, sliding_window)` for SWA groups whose `sliding_window` is a multiple of `min_unit` but not divisible by `chunk_tokens` (such as `GPT-OSS-20B`: `block_size=64, sliding_window=128`, default `chunk_blocks=4 -> 256` reduced to `128` / `chunk_blocks=2`), preventing external prefix probes from failing closed to zero matched tokens.
- **vLLM hybrid Mamba/GDN kernel-block splitting and detached prefill checkpoints (`python/shardiokv_vllm/connector.py`, `#25`):**
  - Infers `(kernel_block_size, kernel_blocks_per_block)` in `register_kv_caches()` validated against `kv_cache_config.num_blocks` and `tokens_per_state` (excluding compressed MLA caches), sizes `grp.slot_bytes` to the full manager block, expands manager block IDs via `_expand_kernel_block_ids()`, normalizes split 4D HND and 5D axis-1 raw payloads to manager-block order, and resolves 4D HND vs. NHD explicitly when `dim1 == dim2 == kvh`—fixing attention KV corruption on split-block layouts such as `Qwen3.8-27B` under `kv_cache_dtype=fp8` (`block_size=1600`, `kernel_block_size=64`, `ratio=25`).
  - Consumes vLLM `0.36+` detached `boundary_state_offloads` / `mamba_prefill_checkpoints` in `build_connector_meta()` and `_save_recurrent_layers_if_needed()` so final Mamba/GDN checkpoints are persisted and restored across full prompt prefixes while skipping redundant re-saves on warm hits.
- **Hardened `llama-server` cross-tenant slot isolation (`crates/shardiokv-daemon/src/cli_proxy.rs`, `cli_run.rs`, `#26`):**
  - Parses `llama-server` v1.2.0 `n_prompt_tokens` (plus legacy `n_past` / `next_token[0].n_past`) into tri-state `SlotOccupancy` (`Empty | Occupied | Unknown`) and validates managed slot IDs against upstream `/slots` inventory, refusing empty or out-of-range configurations (`exit 2` at startup or `HTTP 503` at runtime) that would wrap and alias physical slots.
  - Covers all `llama-server` slot-consuming routes (`/v1/chat/completions`, `/v1/completions`, `/completions`, `/completion`, `/chat/completions`, `/responses`, `/v1/responses`, `/v1/messages`, `/messages`, `/infill`), blocks client-facing `/slots` mutations (`HTTP 403`), strips UTF-8 BOMs before JSON parsing, and fails closed (`HTTP 400`) on unparseable or non-object bodies.
  - Clears tracked ownership and erases occupied/unknown slots (`POST /slots/{id}?action=erase`) on cache `MISS` (failing closed with `cache_prompt: false` and skipping save if erase fails, and cleaning up partial staging writes) and on uncached slot routes (returning `HTTP 503` on non-completion routes when inventory is unknown or erase fails).
  - `shardiokv run` automatically injects `--cache-ram 0` for `llama-server` unless `--cache-ram`, `--cache_ram`, or `-cram` is explicitly supplied.

### Live GPU Verification (`NVIDIA RTX PRO 6000 Blackwell Max-Q 96 GiB` & `RTX PRO 6000 Blackwell WS 96 GiB`)
- **`v0.9.2` fixes (`rtxpro6000-v092-qual.json`, `eec6e71`, `vLLM 0.36.0`; session harness also recorded `transformers 5.27.1`, `llama.cpp v1.2.0` commit `7b923e60a`, `gpt-oss-20b-MXFP4.gguf`, `--l1-mib 16384`, `shardiokv proxy --engine llamacpp --salt-from-bearer`, and container `8 GiB` swap / `8 MiB` `RLIMIT_MEMLOCK` outside the JSON schema):**
  - **`GPT-OSS-20B` (`openai/gpt-oss-20b`, `1 GiB` BF16 KV, `chunk_tokens=128`, `10/10` passkeys on all 3 arms; note unequal arm-seeded prompt lengths: `13,122–13,631` baseline vs. `13,855–14,354` Standard vs. `14,096–14,586` ZDR):** `FULL_AND_PIECEWISE` CUDA graphs preserved (`piecewise_override_detected=false`; baseline `256.28` vs. Standard `255.80` `-0.19%` and ZDR `255.69 tok/s` `-0.23%`). Post-eviction `T4 / T5 / T7` TTFT dropped from `0.5011 / 0.5061 / 0.5226 s` (`0` cached) to **`0.1780 / 0.1495 / 0.1517 s`** (`2.82× / 3.39× / 3.44×`, `13,824 / 13,824 / 14,208` external tokens restored) in Standard and **`0.1682 / 0.0967 / 0.0843 s`** (`2.98× / 5.23× / 6.20×`, `14,080 / 14,080 / 14,464` tokens restored, `--allow-swap` container test) in ZDR, with `0` cross-salt hits (`T6`).
  - **`Gemma-4-26B-A4B-NVFP4` (`nvidia/Gemma-4-26B-A4B-NVFP4`, `2 GiB` FP8 KV, `10/10` passkeys on both arms; unequal arm-seeded prompt lengths: `22,430–22,699` baseline vs. `23,301–23,877` Standard):** Started cleanly without `AmbiguousGlobalPerLayerAttributeError`, with `FULL_AND_PIECEWISE` CUDA graphs preserved (`167.05` vs. `166.68 tok/s` baseline, `+0.22%`). Post-eviction `T4 / T5` TTFT fell from `0.9491 / 0.9494 s` (`0` cached) to **`0.1530 / 0.1147 s`** (**`6.20× / 8.28×`**, `23,552 / 23,552` external tokens restored), with `0` cross-salt hits (`T6 = 1.0525 s`). `T7` (`E1` return) recorded `0` external hits (`1.0381 s`) with `17.00 GiB` daemon RSS under the harness's `--l1-mib 16384` cap (no eviction counter is recorded in the receipt, so L1 eviction is inferred rather than directly logged).
  - **`llama-server` proxy (`8,146`-token prompt, `shardiokv run` + `shardiokv proxy`; separately observed `llama.cpp v1.2.0`, `gpt-oss-20b-MXFP4.gguf`, and `--engine llamacpp --salt-from-bearer`):** Verified `--cache-ram 0` auto-injection, `T1b` `HIT-RESIDENT` (`8,141/8,146` cached via `n_prompt_tokens`), cross-tenant live-slot `T6` `MISS` with `0` cached tokens, post-eviction `T4` `HIT` (`8,141/8,146` cached), `HTTP 403` on client `POST /slots/0?action=erase`, `HTTP 400` on malformed JSON, and `/v1/responses` `BYPASS` followed by `HIT` (not stale `HIT-RESIDENT`).
- **`#25` hybrid split-block fix (separately observed during `#25` qualification on `a693a21`, not in `rtxpro6000-v092-qual.json`; RTX PRO 6000 Blackwell WS 96 GiB, `vLLM 0.36.0`, `nvidia/Qwen3.8-27B-NVFP4`):** Under `kv_cache_dtype=fp8` (`block_size=1600`, `kernel_block_size=64`, `ratio=25`, `1.7 GiB` KV, 4 evictors forcing `local_chunks=0`), `T4_A_warm` (`11,200/12,526`, `7/7` chunks) fell from `2.5635 s` to **`0.4239 s`** Standard (`6.05×`) / **`0.4265 s`** ZDR (`6.01×`) and `T5_B_warm` (`12,800/12,816`, `8/8` chunks) fell from `2.6330 s` to **`0.1185 s`** Standard (`22.22×`) / **`0.1226 s`** ZDR (`21.48×`), with `9/9` verbatim passkey recall and `0/7` cross-salt hits (`T6`). Also verified `kv_cache_dtype=auto` (BF16, `block_size=832`, `ratio=1`) + `Fp8E4m3` (`T4` `0.3878 s`, `14/14` chunks; `T5` `0.1321 s`, `15/15` chunks; `0/14` cross-salt hits). Pure-Python CI runs `test_vllm_kernel_block_splitting.py` with `2/2` passed and `4` skipped (`6/6` passed with PyTorch+vLLM).

## [0.9.1] - 2027-01-01

### Performance
- **Greedy compact `FP8M` staging-bank packing (`python/shardiokv_vllm/connector.py`, `#23`):**
  - Replaced fixed uncompressed `bank_chunks` slicing in `start_load_kv()` when `_can_use_gpu_fp8_dequant()` is active with greedy capacity packing against `bank_slot_stride` (`raw_n * chunk_blocks + ceil(fp8_n * fp8m_bytes / slot_bytes) <= bank_slot_stride`), halving per-layer GPU dequantization and scatter launches on long prompts while preserving strict bank byte bounds.
  - Added CUDA regression test `test_greedy_fp8m_bank_packing_fits_more_chunks_per_bank_and_stays_in_bounds` confirming `6` chunks (`1` verbatim sink + `5` compact `FP8M`) pack into `1` `StartLoad` RPC per layer inside an 8-slot bank (`bank_chunks = 4`) and produce bit-identical tensors to CPU FP8 decode.

### Live GPU Verification (`RTX 4090 Mobile` & `NVIDIA GB10 121.7 GiB`)
- **RTX 4090 Mobile greedy `FP8M` bank packing (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `7,962` chat tokens, `rtx4090-fp8-bank-packing-ablation.json`):** `Fp8E4m3 cb=4` steady-state warm TTFT dropped from `0.1553–0.1607 s` (`#20`, `6a7a141`) to **`0.1277–0.1335 s`** (`overlap_on`) / **`0.1300–0.1308 s`** (`overlap_off`, **`0.1417 s` Warm1**, **`0.1502 s` post-restart** — beating `LMCache 0.6.0rc2` MP even at default `cb=4`), with `100%` exact recall across all 4 arms.
- **RTX 4090 Mobile vs. `LMCache 0.6.0rc2` MP (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `7,962` chat tokens, `rtx4090-shardiokv-vs-lmcache-060rc2-v090-chat.json`):** Stock vLLM `0.2396–0.2423 s` warm; LMCache MP (`chunk=256`, `3,095 MiB` boot / `4,985 MiB` 4×8K RSS) `0.1430–0.1453 s` warm / `0.2901 s` post-restart; Shardio KV `#20` (`6a7a141`) `Fp8E4m3 cb=16` (`chunk=256`, `4.27 MiB` boot / `1,932 MiB` 4×8K RSS — `2.58×` less RAM) **`0.1286–0.1304 s`** steady-state warm (~10% faster than LMCache) / **`0.1887 s`** post-restart; `Passthrough cb=4` `0.1455–0.1459 s` warm / **`0.1614 s`** post-restart (`100%` exact recall).
- **NVIDIA GB10 hybrid 30-GDN + 10-QSA ZDR (`aarch64`, Keystone `v0.8.1` + `vLLM 0.35.0`, `Qwen4-35B-A3B-NVFP4`, `15.5K` prompts, `704 MiB` GPU KV forcing `0.0%` GPU prefix hits, `gb10-qwen4-35b-a3b-zdr-v090.json`):** Verified `#20` (`6a7a141`) live end-to-end (`14,784/15,511` tokens restored from RAM, `20/20` exact passkeys). Post-eviction warm TTFT (`T4 / T5`): Stock `3.241 / 3.249 s` → Standard **`0.250 / 0.247 s`** (`13.0–13.2×`) → ZDR **`0.242 / 0.242 s`** (**`13.4×` faster than stock**). Cold prefill + save (`T1–T3b` avg) dropped **`-160.7 ms`** in Standard (`3.570 → 3.410 s`) and **`-56.0 ms`** in ZDR (`3.539 → 3.483 s`) via batched 30-GDN recurrent saves. Verified `PIECEWISE` CUDA graph override (`-1.5%` decode delta `36.4–37.1` vs `37.0–37.8 tok/s`), ZDR `4.13 GiB VmLck` / `0 kB VmSwap` / `0` disk logs, `HTTP 400 cache_salt_required` on unsalted requests (`0.6 ms` streaming / `14.6 ms` non-streaming), `0` cached tokens on cross-salt `T6`, and `0` orphan processes on stop.

## [0.9.0] - 2026-12-31

### Added
- **Inline in-HBM TurboQuant paged attention (`shardiokv run --inline-kv turboquant35|turboquant25`, `#21`):**
  - Added pure-Triton `ShardioTurboQuantAttentionBackend` (`python/shardiokv_vllm/turboquant_backend.py`) and fused kernels (`python/shardiokv_vllm/turboquant_kernels.py`), registered via `vllm.general_plugins` on `AttentionBackendEnum.CUSTOM` with zero vLLM source patches.
  - Stateless immutable per-token rotated quantization (`turboquant35`: `K6+V3`, `152 B/tok/head` at `D=128`, `3.37×` smaller HBM KV, `UNIFORM_SINGLE_TOKEN_DECODE` CUDA Graphs ON; `turboquant25`: `K3+V2`, `88 B/tok/head`, `5.83×`), single-launch fused Triton store, block-tiled GQA-shared Split-K decode, and memory-bounded tiled chunked prefill.
  - Compatible with `ShardioKVConnector` external caching (`packed_u8` lossless storage, format-distinct layout fingerprints, heterogeneous BF16/packed group partitioning, canonical `K_THEN_V_NHD` dense BF16 wire serialization across 4D/5D layouts with `kv_axis` resolution before block gather) and `--retention memory-only`.
- **High-concurrency `--sparse` upgrades (`#21`):**
  - Added exact 2-way/3-way online-softmax LSE merge + single-launch batched 3-zone (`[sink | cold | recent]`) Triton GQA decode (`python/shardiokv_vllm/lse_merge.py`) and zero-cat rolling `recent` buffers (`ShardioSparseCache`).
  - Added opt-in L1-RAM-first cold tier (`--sparse-ram-mib <N>` on `shardiokv run` / `shardiokv serve`) with exact `Vec`-capacity RAM accounting, read-only eviction planning, atomic `.sseg` spillover with rollback, single-model ownership per `(session, salt, layer)`, per-layer FIFO chronological commit serialization, and scope-aware purge fencing (`Salt`/`Model`/`All`).
  - Added batched `WireRequest::SparseQueryBlocksBatch` RPCs with destination prevalidation, exclusive staging-bank leasing, timeout quarantine, and optional `--sparse-cross-layer-hints`.
- **Compact grouped KVTC calibration (`.skvcalib` v2, `#21`) & `sink_len`-aware SWA probing:**
  - Added `--group-size <G>` (joint cross-layer greedy marginal-gain rate-distortion bit allocation) and `--shared-basis` (`.skvcalib` v2 sharing one pooled PCA basis per group) in `shardiokv-calibrate` with strict v1/v2 validation in `KvtcCalibration::from_bytes`.
  - Added `sink_len` discovery on SWA groups, leading sink chunk protection (`SinkTailVerbatim`), local prefix hit accounting, and fail-closed unaligned sink/window boundary checks in `ShardioKVConnector`.

### Performance
- **Lower warm-hit TTFT on vLLM V1 (`#20`):**
  - Added compact `FP8M` load path (`HelloAck.raw_fp8_load` / `TransferSpec.raw_fp8_dst_offset`, ~50% less PCIe H2D traffic) with bit-exact pure-PyTorch GPU dequantization (`_dequant_fp8m_gpu`) and 8-wide unrolled CPU decode fallback.
  - Added multi-layer bank batching per `StartLoad` RPC, layer-wise `_copy_stream` overlap via `wait_for_layer_load()`, single-RPC batched CUDA-pinned Mamba/GDN & Indexer transfers, and hex-key combined hybrid `batch_exists` probing.

### Live GPU Verification (`16 GiB discrete GPU (RTX 4090 Laptop)`, `vLLM 0.36.0`, `Qwen/Qwen3-0.6B`)
- **Warm-hit TTFT (`7,966` chat tokens, `rtx4090-v090-qual.json`):** Stock `0.301 s` cold / `0.242 s` warm (`4/4` exact); `Fp8E4m3` (`4.14 MiB` boot / `2,473.0 MiB` 4×8K RSS, `1.91×`) `0.312 s` cold / **`0.176 s` Turn 2 / `0.148 s` Turn 1 (`1.63×` vs stock)** / **`0.186 s`** post-restart, daemon `decode_p50 = 444 µs` (down from `1,106 µs` in `v0.7.0`), `2,604/2,604` hits, `5/5` exact; `Passthrough` `0.310 s` cold / **`0.153 s` / `0.153 s`** warm / **`0.182 s`** post-restart, `5/5` exact.
- **Inline TurboQuant & batched `--sparse` (`2 GiB` KV pool):** `--inline-kv turboquant35` (CUDA Graphs ON) **`63,040` GPU KV tokens (`3.37×` vs stock `18,688`)**, 4K needle `True`, `B=8` **`8/8` exact recall** at **`179.3` agg tok/s** (`0.451 ms` vs `1.181 ms` BF16 SDPA raw kernel microbenchmark); `--inline-kv turboquant25` **`108,928` GPU KV tokens (`5.83×`)**, 4K needle `True`, `B=4` `1/4` recall; `--sparse --sparse-ram-mib 512 --sparse-cross-layer-hints` `B=4` `4/4` recall with **`0` NVMe spills**, `B=8` **`8/8` exact recall** (`23.0` agg tok/s).
- **Grouped KVTC v2 live vLLM serving (`rtx4090-v090-qual.json`):** `15.35 MiB` artifact (`2.68×` smaller than v1), **`11.14×`** effective stored KV compression (`3.50 GiB → 321.7 MiB` across 4×8K), `2,604/2,604` hits including post-restart, `5/5` exact bare-code recall.
- **Live `--retention memory-only` ZDR (`#18` + `#21`, `rtx4090-v090-qual.json`):** Verified both `Fp8E4m3` + `shardiokv proxy --salt-from-bearer` (unsalted bypassed `0` bytes, salted warm `0.169 s` / `868` hits, cross-tenant `0` hits, `purge --all` `0` bytes remaining) and `--retention memory-only --inline-kv turboquant35` (`63,040` KV tokens, CUDA Graphs ON, unsalted bypassed `0` bytes, salted warm `0.724 s` / `924` hits, `3/3` exact recall).
- **CPU / synthetic verification (not live GPU qualified):** Batched CUDA-pinned Mamba/GDN & Indexer transfers + combined hybrid `batch_exists` probing (`#20`, `test_multi_engine_warm_ttft_optimizations.py`) and `sink_len`-aware SWA probing (`#21`, `test_swa_sink_len_connector.py`) are verified via CPU/synthetic CUDA tests; live hybrid/SWA GPU serving qualification remains pending.

## [0.8.0] - 2026-12-29

### Added
- **Bounded-TTL memory-only ZDR mode (`--retention memory-only`):**
  - Added `RetentionMode::MemoryOnly` (`--retention memory-only`) across `shardiokv-core`, `shardiokv-ipc`, `shardiokv-daemon`, and `shardiokv_vllm` while keeping `--retention zero` strictly forbidden.
  - **No disk, no peers, no sparse, no file-backed engines:** Unconditionally refuses `--l2-dir`, `--l2-durable`, `--l2-max-mib`, `--peer-listen`, `--peer`, `--peer-tls-*`, all sparse RPCs (`sparse_forbidden`), `shardiokv run --sparse`, file-backed engines (`llama.cpp`, `TensorFold`, `--slot-save-path`, `--prompt-cache-disk`, enforced before `--dry-run`), `--attach` with retention flags, and `shardiokv proxy --engine llamacpp` against a `memory-only` daemon.
  - **Non-empty `cache_salt` enforced in depth:** `ChunkKey::derive` (`KeyError::EmptySaltForbidden`) and `KvArena::insert` (`ArenaError::EmptySaltForbidden`) reject empty salts in Rust, while `StartSave` and `StartLoad` wire handlers return `"empty_salt_forbidden"` (with `StartLoad` also verifying stored `salt_hash` parity and returning `"salt_mismatch"`); `HelloAck` advertises `"retention": "memory_only"` and `"max_ttl_secs"`, and `ShardioKVConnector` bypasses external lookup and save when `cache_salt` is absent or empty.
  - **Bounded TTL & memory zeroing:** Added `--max-ttl-secs <60..=3600>` (default `1800` s under `memory-only`), enforced on lookup and by a dedicated sweeper thread (`KvArena::evict_expired`); L1 payload buffers and RAII-guarded temporary `StartSave`/`StartLoad` gather/encode/decode buffers volatile-zero on drop under `MemoryOnly` (including batch and early-return error paths), and the arena is purged on graceful shutdown.
  - **Core-dump & swap hardening:** Applies `RLIMIT_CORE = 0`, `PR_SET_DUMPABLE = 0`, and `MADV_DONTDUMP` on daemon-mapped `memfd` transfer pools (`shardiokv-ipc`), and inspects `RLIMIT_MEMLOCK` + `/proc/swaps` on Linux (attempting `mlockall(MCL_CURRENT | MCL_FUTURE)` when `RLIMIT_MEMLOCK` covers L1 + 64 MiB headroom, and refusing startup when host swap is active and memory cannot be locked unless `--allow-swap` is passed for non-production testing).

### Verification
- **CPU / synthetic verification (not live GPU qualification):** Verified by Rust and zero-dependency Python unit/E2E suites (`cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo test --workspace --locked`, `python/tests/test_multi_engine_memory_only_zdr.py`, `scripts/check-release-docs.sh`, `scripts/verify-packaging.sh`). Live GPU ZDR qualification remains queued separately.

## [0.7.0] - 2026-12-28

### Added
- **Built-in TLS and mutual TLS (mTLS) for multi-node peer pools (`rustls`, `ring` provider):**
  - Added `--peer-tls-cert`, `--peer-tls-key`, `--peer-tls-ca`, and `--peer-tls-server-name` to both `shardiokv serve` and `shardiokv run` (rejected with exit 2 when combined with `shardiokv run --attach`).
  - Enforces fail-closed startup invariants before binding the local Unix socket: single-descriptor `O_NOFOLLOW | O_NONBLOCK` bounded PEM reads, exact `0600`/`0400` private key mode checks (masked with `0o7777` to reject special bits), matched cert/key validation, mandatory CA verification for outbound peer TLS, zero plaintext downgrade on TLS/mTLS listeners, per-operation absolute wall-clock deadlines (`DeadlineTcpStream`) across handshakes/reads/writes, and constant-time `peer_token_hex` authentication inside the TLS tunnel. Omitting `--peer-tls-*` preserves existing private-LAN plaintext behavior.
- **Fail-closed `--sparse` NoPE architecture guard & HiSparse UDS timeout hardening:**
  - Added pure-Python `detect_nope_reason()` / `enforce_sparse_nope_guard()` (`shardiokv_vllm.sparse_guard`) invoked before GPU/memfd allocation in `ShardioSparseMetadataBuilder`, refusing models with NoPE full-attention layers (`layer_rope_theta == 0`, Transformers v5 `rope_parameters` with `rope_type: "none"` / `rope_theta: 0` / `partial_rotary_factor: 0`, explicit `no_rope_layers` masks/lists evaluated ahead of `no_rope_layer_interval`, `use_rope=False`, `positional_embedding_type="none"`) and directing operators to standard `shardiokv run` (`SupportsHMA`).
  - Added explicit research override `--sparse-allow-nope` (requires `--sparse`, exports `SHARDIOKV_SPARSE_ALLOW_NOPE=1`; only explicit affirmative values `1`/`true`/`yes`/`on` are accepted).
  - Raised `ShardioSparseOffloadClient` UDS timeout from `10 s` to `60.0 s` (above `sparse_prefetch_wait`'s `30 s` budget).

### Performance & Reliability
- **Lower cold-save and warm-load latency with negotiated hex wire keys:**
  - Deferred `payload_blake3` hashing in `KvArena` until L2 NVMe spillover (`Option<[u8; 32]>`), removing serial BLAKE3 hashing under the global daemon mutex on L1 hits while preserving full L2 read integrity and snapshot compaction invariant checks.
  - Replaced `VecDeque<ChunkKey>` linear scans with an O(1) intrusive `LruQueue` for `l1_lru` and `l2_lru`, tuned Linux glibc `M_MMAP_THRESHOLD` to `4 MiB` on server startup, and switched `Fp8E4m3RustCodec::encode` to pre-allocated slice writes.
  - Added backwards-compatible hex-or-array deserialization for `ChunkKey` and `TransferSpec.model_digest` negotiated via `HelloAck.hex_keys` (default `false` for older daemons), plus batched SHA-256 base-state reuse (`derive_chunk_keys_hex_batch`) gated on both primary and I/O clients.
  - Upgraded vLLM staging to `4 × 32 MiB` banks, hoisted per-step save block index tensors (`_save_plans`), skipped redundant `start_load_kv` drains on pure-save steps, replaced the full-device end-of-load `torch.cuda.synchronize()` with per-bank `bank_load_events`, kept full `wait_for_save()` submission draining to preserve synchronous `Purge` semantics, closed UDS sockets on framing/timeout errors to prevent RPC desync, and wired `ShardioKVConnector.shutdown()`.

### Verification
- **Live GPU verification (`16 GiB discrete GPU (RTX 4090 Mobile)`, `vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `7,962` tokens over `/v1/chat/completions`, `enable_thinking=false`) vs. `LMCache 0.6.0rc2 MP`:**
  - Exact needle containment on all recorded turns (`3/3` Stock without restart; `4/4` including post-engine-restart for LMCache MP and all three Shardio KV codecs; `TurboQuant35` embedded the exact needle in a short sentence on Turn 2 and post-engine-restart).
  - `Fp8E4m3`: **`3.89 MiB`** boot RSS (`639×` less than LMCache's `2,484.2 MiB`), **`2,473.2 MiB`** 4×8K RSS (`2.02×` less than LMCache's `4,986.1 MiB`), `0.339 s` cold (`0.291 s` cross-tenant cold), **`0.160 s`** Turn 2 / `0.168 s` Turn 1 (`1.58×` vs stock `0.252 s`; LMCache `0.152–0.156 s`), and **`0.182 s`** post-engine-restart (**`1.64×`** faster than LMCache's `0.297 s`).
  - `Passthrough`: `3.83 MiB` boot / `3,604.2 MiB` 4×8K RSS, `0.364 s` cold / `0.224 s` Turn 2 / **`0.161 s`** Turn 1 / **`0.191 s`** post-engine-restart.
  - `TurboQuant35`: `3.83 MiB` boot / **`1,288.0 MiB`** 4×8K RSS (`3.87×` less than LMCache, `3.86×` stored compression), `0.404 s` cold / `0.423 s` Turn 2 / `0.370 s` Turn 1 / `0.438 s` post-engine-restart.
- **CPU / synthetic verification (not live GPU qualification):** Built-in peer TLS/mTLS (`#16`) and the `--sparse` NoPE guard / `60 s` HiSparse timeout (`#15`) are verified by Rust and zero-dependency Python unit/E2E suites (`multinode_peer_mtls_and_negative_security_guards`, `tls_pem_and_host_extraction_validation`, `tls_absolute_deadlines_bound_fragmented_handshake_records_and_blocked_writes`, `test_multi_engine_sparse_guard.py`).

## [0.6.0] - 2026-12-28

### Added
- **Durable L2 cache persistence (`--l2-durable`)**:
  - Standard L2 `.skv` files now survive graceful `shardiokv serve` restarts via an O(1) append-only WAL (`manifest.v2.wal`, 64-spill `Put` group-sync with immediate `Del` sync and fail-closed mid-WAL verification) and BLAKE3-checksummed fixed-width binary snapshot (`manifest.v2.bin`, bounded at 250,000 L2 entries via LRU eviction), with quiesced deadline-bounded shutdown flushing (`TimeoutStopSec=60s`), `O_NOFOLLOW` + BLAKE3 read integrity checks, fail-closed snapshot recovery, and `--retention zero` enforcement.
- **Opt-in multi-node peer KV pool (`--peer-listen`, `--peer`, `--peer-token-file`, `--peer-timeout-ms`, `--no-peer-promote`)**:
  - Connect multiple `shardiokv` daemons over an authenticated TCP mesh (for trusted private networks or tunnels; single-host daemons open zero network sockets by default) with split `Exists`/`Get` deadlines, per-peer failure cooldowns, fallback owners, verified remote promotion fenced against concurrent purges, propagated purges (`shardiokv purge --propagate`) with explicit `failed_peers` reporting, and non-pinning per-node prefix affinity via `Locate`.
- **Multi-rank `TP >= 2` and `PP >= 2` support**:
  - `ShardioKVConnector` resolves distributed TP/PP ranks (failing fast on multi-rank workers rather than aliasing rank 0), mirrors vLLM's `get_pp_indices` (including `VLLM_PP_LAYER_PARTITION`), probes stage-owned layers across all `(pp_rank, tp_rank)` shards, intersects full-attention, SWA, recurrent (GDN/Mamba/PLE), and indexer constraints simultaneously, and reports load failures via `get_block_ids_with_load_errors()` (single-group) or async `KVConnectorTransferResults.failed_recving` (multi-group hybrid models) while suppressing delta saves on failed synchronous loads.
  - `ShardioHiCacheStorage` adds multi-rank keying, `batch_exists_all_ranks()`, and `locate()`.
- **Automated release docs sync guard (`scripts/check-release-docs.sh`)**:
  - Enforces exact version parity across `Cargo.toml`, `pyproject.toml`, `README.md`, public guides, `CHANGELOG.md`, `docs/runbooks/current-status.md`, and `docs/operations/release-notes-<version>.md` in CI.

### Performance
- **High-throughput vLLM data plane**:
  - Replaced `O(L × C²)` per-token Python `struct.pack` hashing with `O(N)` chained prefix digests (`compute_prefix_token_digests` + `derive_chunk_key_from_prefix_digest`, `~15.0 s → ~3 ms` at 28K × 52 layers) and C-speed `array("I")` packing in `derive_chunk_key`.
  - Added best-effort CUDA host pinning (`MemfdPool.pin_cuda()` via stdlib `ctypes` `cudaHostRegister`, `10.8 GB/s` H2D on RTX 4090 Laptop with zero compiled PyTorch extensions), zero-copy `torch.frombuffer` views, GPU-side pack/unpack, direct GPU-to-GPU transfers for `CudaIpcPool`, a dedicated CUDA copy stream + secondary UDS I/O worker for double-buffered async save and pipelined load, and removal of redundant live-mode `WaitLayer`/`WaitSave(0)` roundtrips.
- **Zero-copy L1 arena, lock-free parallel NVMe L2, and fast Rust codecs**:
  - Stored L1 payloads in `Arc<Vec<u8>>` (`SharedEncodedChunk`), eliminated per-chunk `1 MiB` `mmap`/`munmap` output allocations via pairwise-disjoint parallel Rayon `decode_slice_into` directly into `memfd`, parallelized `StartSave` `memfd` gathers off the mutex with zero-clone `Passthrough` (`encode_with_codec_owned`), and made local `StartLoad` NVMe L2 reads lock-free and parallel.
  - Added a 256-entry `Fp8E4m3` decode LUT (`14.97 ms → 0.95 ms` on RTX 4090, `37 µs` on GB10) and vectorized `TurboQuant35`/`TurboQuant25` (`as_chunks` unscaled FWHT, fused scaling, branchless quantization, `~4×` faster).
  - Added throttled Linux glibc `malloc_trim(0)`, throttled read-lease pruning, and `process_rss_bytes`, `l2_spills_total`, and `l2_reads_total` in `shardiokv status`.
- **Full prompt caching under vLLM chunked prefill & `PP >= 2` microbatches**:
  - `ShardioKVConnector` continues saving across `scheduled_cached_reqs`, preserves load/salt state across same-step preemption resume, fails closed on unknown tenant salt, and cleans up all per-request scheduler state on finish/abort/preemption.

### Live GPU Verification (`RTX 4090 Laptop` & `1× / 2× GB10 121 GiB`, `vLLM 0.35.0–0.36.0`)
- **GB10 `Muse-Glimmer-1.5-30B-fp8` (`vLLM 0.35.0`, `27,960` tok, HMA):** Stock `19.33 s` cold / `19.38–19.42 s` warm → `Passthrough` **`0.296–0.326 s`** (`65×`, exact recall); `Fp8E4m3` (`1.95×`) **`19.33 s` cold (`+0.00 s`) / `0.310–0.319 s` warm (`63×`, exact recall, `37 µs` decode p50)**; `TurboQuant35` (`4.14×`, `2.14 GiB` vs `7.04 GiB` 5×28K RSS) `0.344–0.350 s` warm and **`0.445 s`** post-`SIGTERM` durable NVMe L2 (`44×`, `1,729` parallel NVMe reads; Turn 1 exact, Turn 2 missed on raw completion under 3.5-bit lossy quantization on NoPE `head_dim=512`).
- **RTX 4090 Laptop `Qwen/Qwen3-0.6B` (`vLLM 0.36.0`, `7,944` tok) vs. `LMCache 0.6.0rc2 MP`:** Stock `0.241–0.252 s` warm; LMCache MP (`3.07 GiB` boot / `4.87 GiB` loaded RSS) `0.147–0.149 s` warm (`0.292 s` post-restart); Shardio KV `Fp8E4m3` (`3.96 MiB` boot / `2.23 GiB` 4×8K RSS) **`0.164–0.194 s`** warm (`1.47×` vs stock) and **`0.182 s`** post-restart (`1.61×` faster than LMCache); `Passthrough` **`0.173–0.201 s`** warm (`0.181 s` post-restart); `TurboQuant35` (`3.86×`, `1.21 GiB` 4×8K RSS) `0.421 s` cold / `0.346–0.380 s` warm. *(Caveat: all five configurations—including Stock vLLM—failed the raw `/v1/completions` needle string check on this prompt; TTFT, hit counts, and RSS are directly comparable.)*
- **2× GB10 `Qwen/Qwen3-4B` (`vLLM 0.35.0`, `11,992` tok, `200 GbE`):** Durable L2 `SIGTERM` restart (`1,656/1,656` recovered, `21.11 s → 6.61 s`), two-host peer pool (`7.04 s → 4.36 s`, `purge --propagate` cleared `3,312` chunks), two-host `TP=2` (`3.42 s → 2.92 s`), and two-host `PP=2` (`3.51 s → 3.39 s`), all exact needle recall.
- **RTX 4090 Laptop 16-tenant NVMe/RSS soak (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `--l1-mib 16 --l2-max-mib 512 --l2-durable`):** 4-step 8,007-tok chunked prefill `4.36 s → 3.02 s` (`868/868` hits), 16-tenant churn (`14,688` spills, `12,687` evictions) held GPU VRAM flat at `5,627 MiB` and daemon RSS bounded (`183 → 170 MiB`, `114 MiB` after `purge --all` with `0` `.skv` files remaining), exact needle recall.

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
