# Status: Inline in-HBM TurboQuant paged attention, high-concurrency `--sparse` upgrades, `sink_len` SWA probing, and grouped KVTC v2 — 2026-12-30 (branch `feat/inline-turboquant-and-sparse-concurrency`)

## Summary of changes

- **`sink_len`-aware SWA probing (`ShardioKVConnector`):**
  - Discovers `sink_len` on sliding-window KV groups (from `kv_cache_spec.sink_len`, `manager_config.params.sink_len`, or group attributes) to support sink+window and cross-layer shared-KV architectures (e.g. `SINK_FULL_ATTENTION`, StreamingLLM-SWA, YOCO/CLA/LastKV-style layouts).
  - Protects all leading `ceil(sink_len / chunk_tokens)` sink chunks under `SinkTailVerbatim` and requires both leading sink chunks and trailing window chunks on scheduler prefix probes.
  - Recognizes packed `state_content_bytes` / `turboquant*` / `ultraquant*` `uint8` KV cache groups as lossless `packed_u8` in `ShardioKVConnector`.
- **Inline in-HBM TurboQuant paged attention (`shardiokv run --inline-kv turboquant35|turboquant25`):**
  - Added `ShardioTurboQuantAttentionBackend` (`python/shardiokv_vllm/turboquant_backend.py`) and fused Triton kernels (`python/shardiokv_vllm/turboquant_kernels.py`), registered cleanly via `vllm.general_plugins` on `AttentionBackendEnum.CUSTOM` with zero patches to vLLM.
  - Uses vLLM V1 `AttentionBackend.customize_spec` (`state_content_bytes`) + `KVCacheLayout.LBNHC` to pack active HBM KV at `120 B/tok/head` (`turboquant35`, `K4+V3`, `4.27×` smaller than BF16 at `D=128`) or `88 B/tok/head` (`turboquant25`, `K3+V2`, `5.82×` smaller at `D=128`), with fixed-address in-place softmax-invariant per-layer rotated key centering (`K_rot - mu_rot`, zero extra KV bytes, zero decode FLOPs), single-launch fused Triton store (`_tq_quantize_store_kernel`), and block-tiled (`BLOCK_N=16`) GQA-head-shared Split-K Triton decode (`_tq_paged_decode_splitk_kernel`) compatible with full vLLM `PIECEWISE` + `FULL` CUDA Graphs.
  - Added `--inline-kv <turboquant35|turboquant25>` to `shardiokv run` (mutually exclusive with `--sparse`, compatible with `--retention memory-only` and `ShardioKVConnector`).
- **High-concurrency `--sparse` upgrades:**
  - Added exact 2-way/3-way online-softmax LSE merge + single-launch pointer-table batched 3-zone (`[sink | cold | recent]`) GQA Triton decode kernel (`triton_sparse_batched_decode` in `python/shardiokv_vllm/lse_merge.py`), plus pre-allocated rolling `recent_k_cap`/`recent_v_cap` buffers in `ShardioSparseCache` (eliminating per-token decode `torch.cat`) wired via `ShardioSparseRuntime.forward_decode_batch`.
  - Added L1-RAM-first compressed cold tier (`--sparse-ram-mib <N>` in `shardiokv run` / `shardiokv serve`, `SparseSessionStore::with_ram_tier_bytes`) with automatic spillover to `0600` `.sseg` NVMe segments once the RAM tier fills.
  - Added batched `WireRequest::SparseQueryBlocksBatch` / `WireResponse::SparseQueryBlocksBatchAck` (single UDS round-trip + Rayon parallel decode across concurrent requests) and wired `batch_warm_cold_decode` in `ShardioSparseRuntime`.
  - Added optional cross-layer scout block-ID hints (`hint_blocks` on sparse query/prefetch RPCs, `--sparse-cross-layer-hints` / `SHARDIOKV_SPARSE_CROSS_LAYER_HINTS=1`).
- **Cross-layer grouped KVTC calibration & `.skvcalib` v2:**
  - Added `--group-size <G>` (joint cross-layer rate-distortion DP bit allocation across adjacent layers) and `--shared-basis` (compact `.skvcalib` v2 format sharing one pooled orthonormal PCA basis per group with per-layer means/stds/bit allocations) in `shardiokv-calibrate` and `KvtcCalibration::from_bytes` (`crates/shardiokv-daemon/src/kvtc.rs`), backward-compatible with v1 `.skvcalib`.

## Verification

### Live-GPU Verified (`16 GiB discrete GPU (RTX 4090 Laptop)`, `vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, fixed `2 GiB` KV cache pool for inline arms)
- **Raw kernel microbenchmark (`B=8`, `T=8,192`, `H_q=16`, `H_kv=8`, `D=128`, RTX 4090):** Block-tiled GQA-shared `turboquant35` (`tq_quantize_and_store_paged` + `tq_paged_decode_attention`) measured **`0.528 ms`** vs. **`0.506 ms`** for BF16 `F.scaled_dot_product_attention` (`0.96×` parity while including KV packing/scatter and `4.27×` smaller HBM KV).
- **Stock BF16 baseline (CUDA Graphs ON, `2 GiB` KV pool):** `18,688` GPU KV tokens; 4,076-token needle recall `True` (`0.155 s`); `B=8` unique concurrent prompts (`16,728` prompt + `416` output tokens) `8/8` exact recall (`0.503 s`, `827.1` agg tok/s).
- **`shardiokv run --inline-kv turboquant35` (FULL CUDA Graphs ON — 51/51 PIECEWISE + 35/35 FULL captured, `2 GiB` KV pool):** **`79,872` GPU KV tokens (`4.27×` HBM capacity vs. stock)**; 4,076-token needle recall **`True` (`FALCON-3819`, `0.148 s` standalone without connector saves)**; `B=8` unique concurrent prompts (`16,728` prompt + `457` output tokens, with `ShardioKVConnector` saves active) **`8/8` exact recall** (`119.2` agg tok/s, `2.72×` faster than the pre-tiled eager prototype's `43.9` tok/s).
- **`shardiokv run --inline-kv turboquant25` (`--enforce-eager`, `2 GiB` KV pool):** **`108,928` GPU KV tokens (`5.83×` HBM capacity vs. stock)**; 4,079-token needle recall **`True` (`ORION-6204`)**; `B=4` unique concurrent prompts `1/4` exact recall (expected accuracy tradeoff of aggressive `K3+V2` 2.5-bit compression on a 0.6B model; `turboquant35` is recommended for exact recall).
- **`shardiokv run --sparse --sparse-ram-mib 512 --sparse-cross-layer-hints` (batched 3-zone Triton decode + zero-cat rolling `recent`):** 4,076-token needle recall **`True` (`COBALT-5512`)**; `B=4` `4/4` exact recall with **`0` `.sseg` NVMe spills** (100% L1 RAM); `B=8` unique concurrent prompts **`8/8` exact recall** (`22.1` agg tok/s, `2.05×` faster than pre-batched `10.8` tok/s, automatically spilling overflow to `224` `.sseg` NVMe files once `512 MiB` RAM filled).
- **Grouped KVTC calibration (`shardiokv-calibrate --model Qwen/Qwen3-0.6B --target-ratio 16 --calib-tokens 2048`):** `v1` (`--group-size 1`) `41.10 MiB` (`799 ms` PCA), `v1` joint DP (`--group-size 4`) `41.03 MiB` (`843 ms` PCA), `v2` shared-basis (`--group-size 4 --shared-basis`) **`15.35 MiB`** (`2.68×` smaller calibration artifact, `441 ms` PCA).

### CPU / Synthetic / Daemon-E2E Tested (Not Yet Live-GPU Qualified)
- `sink_len`-aware SWA probing and leading-sink eviction fail-closed checks (`python/tests/test_swa_sink_len_connector.py`) — unit-tested with mocked vLLM `KVCacheGroup` layouts (not yet live-GPU qualified on a LastKV/StreamingLLM-SWA checkpoint).
- `SparseQueryBlocksBatch`, L1-RAM-first tier, and `hint_blocks` (`python/tests/test_sparse_batch_ram_tier_e2e.py`) — verified E2E against `shardiokv` daemon binary.
- Grouped KVTC v2 `.skvcalib` load + Rust encode/decode roundtrip (`python/tests/test_kvtc_grouped_calib.py`) — verified E2E against `shardiokv` daemon binary (live vLLM serving with a v2 `.skvcalib` file not yet run).
- Inline TurboQuant Triton kernels & LSE merge (`python/tests/test_turboquant_inline.py`) — verified on both CPU and RTX 4090 CUDA/Triton.
- Full `scripts/ci-local.sh` (`fmt`, `clippy`, `unit`, `capi`, `python`, `shellcheck`, `packaging`).

### Remaining follow-up
- Live-GPU qualification on `GB10` (`aarch64` / `vLLM 0.35.0`), live native `HiSparseConnector` (`QSAIndexer`) testing on Qwen4, and live vLLM serving qualification with a v2 grouped `.skvcalib` file and a `sink_len`-pinned SWA checkpoint.

# Release note: Features

- **Inline in-HBM TurboQuant paged attention (`shardiokv run --inline-kv turboquant35|turboquant25`):** Expands active GPU HBM KV capacity `4.27×` (`turboquant35`, `K4+V3` with softmax-invariant key centering) to `5.83×` (`turboquant25`, `K3+V2`) on frozen vLLM models with zero retraining and zero vLLM source patches (live-verified on RTX 4090 with `vLLM 0.36.0` on `Qwen/Qwen3-0.6B`: `18,688 → 79,872` KV tokens at `4/4` batch recall for `turboquant35`).
- **High-concurrency `--sparse` upgrades:** Added zero-cat 2-way/3-way Triton online-softmax LSE merge, an opt-in L1-RAM-first cold tier (`--sparse-ram-mib <N>`) with automatic NVMe `.sseg` spillover, batched `SparseQueryBlocksBatch` UDS RPCs, and `--sparse-cross-layer-hints` (live-verified on RTX 4090 with `4/4` batch recall and `0` NVMe spills).
- **Cross-layer grouped KVTC (`--group-size`, `--shared-basis`) and `sink_len` SWA probing:** Added joint cross-layer DP bit allocation and compact `.skvcalib` v2 shared-basis calibration (`2.68×` smaller calibration files on `Qwen/Qwen3-0.6B`), plus `sink_len`-aware SWA prefix probing and `packed_u8` KV group handling in `ShardioKVConnector`.
