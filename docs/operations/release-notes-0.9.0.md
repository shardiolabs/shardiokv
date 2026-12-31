# Shardio KV v0.9.0

Inline in-HBM TurboQuant paged attention (`--inline-kv turboquant35|turboquant25`), faster warm-hit TTFT via compact `FP8M` GPU dequantization and layer-wise overlap, high-concurrency L1-RAM-tiered `--sparse` upgrades, compact `.skvcalib` v2 grouped KVTC calibration, `sink_len`-aware SWA probing, and live GPU qualification of `--retention memory-only` ZDR — with zero vLLM source patches and zero compiled PyTorch extensions.

## Remarks

- **New inline HBM mode:** `shardiokv run --inline-kv turboquant35` (or `turboquant25`) registers a pure-Triton vLLM V1 `CUSTOM` attention backend via `vllm.general_plugins` that shrinks active GPU KV memory `3.37×` (`turboquant35`, stateless rotated `K6+V3`, CUDA Graphs ON) to `5.83×` (`turboquant25`, rotated `K3+V2`) on frozen models while remaining compatible with `ShardioKVConnector` external prefix reuse and `--retention memory-only`. Mutually exclusive with `--sparse`.
- **Faster warm-hit external loads:** `HelloAck.raw_fp8_load` / `TransferSpec.raw_fp8_dst_offset` copies compact `FP8M` payloads straight into `memfd` (~2× less PCIe H2D traffic) and dequantizes on GPU in pure PyTorch, paired with multi-layer bank batching, `_copy_stream` overlap (`wait_for_layer_load`), batched CUDA-pinned Mamba/GDN DMA, and combined hex-key hybrid probing.
- **Qualification scope:** Inline TurboQuant (`turboquant35`/`turboquant25`), batched L1-RAM-tiered `--sparse`, `#20` dense-model warm-hit TTFT (`Fp8E4m3` and `Passthrough`), grouped KVTC v2 live vLLM serving (`11.14×`), and `--retention memory-only` ZDR (both `Fp8E4m3` + proxy and paired with `--inline-kv turboquant35`) are live-GPU verified on RTX 4090 (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`). Batched CUDA-pinned Mamba/GDN & Indexer transfers + combined hybrid `batch_exists` probing (`#20`) and `sink_len`-pinned SWA probing (`#21`) are CPU/synthetic-CUDA tested only (live hybrid/SWA GPU qualification remains pending).

## Highlights

- **Inline in-HBM TurboQuant paged attention (`shardiokv run --inline-kv turboquant35|turboquant25`, `#21`):**
  - Stateless, immutable per-token rotated quantization (`turboquant35`: `K6+V3`, `152 B/tok/head` at `D=128`, `3.37×` smaller HBM KV, `UNIFORM_SINGLE_TOKEN_DECODE` CUDA Graphs ON; `turboquant25`: `K3+V2`, `88 B/tok/head`, `5.83×`), single-launch fused Triton store, block-tiled GQA-shared Split-K Triton decode, and memory-bounded tiled chunked prefill.
  - Works alongside `ShardioKVConnector` (`packed_u8` lossless storage + format-distinct layout fingerprints + heterogeneous BF16/packed group partitioning + canonical `K_THEN_V_NHD` dense BF16 wire serialization across 4D/5D layouts) and `--retention memory-only`.
- **Warm-hit TTFT data-plane optimizations (`#20`):**
  - Compact `FP8M` load path (`raw_fp8_dst_offset`) with bit-exact pure-PyTorch GPU dequantization (`_dequant_fp8m_gpu`) and 8-wide unrolled CPU fallback, cutting RTX 4090 daemon `decode_p50` from `1,106 µs` (`v0.7.0`) to **`444 µs`** (`2.49×`) and warm Turn 1 TTFT to **`0.148 s`** (`1.63×` vs stock `0.242 s`).
  - Multi-layer bank batching per `StartLoad` RPC, layer-wise `_copy_stream` overlap via `wait_for_layer_load()`, single-RPC batched CUDA-pinned Mamba/GDN & Indexer transfers, and hex-key combined hybrid `batch_exists` probing.
- **High-concurrency `--sparse` upgrades (`#21`):**
  - Exact 2-way/3-way online-softmax LSE merge + single-launch batched 3-zone (`[sink | cold | recent]`) Triton GQA decode (`lse_merge.py`) and zero-cat rolling `recent` buffers.
  - Opt-in L1-RAM-first cold tier (`--sparse-ram-mib <N>`) with capacity-exact RAM accounting, read-only eviction planning, atomic `.sseg` NVMe spillover with rollback, single-model ownership per layer, per-layer FIFO chronological commit serialization, and scope-aware purge fencing (`Salt`/`Model`/`All`).
  - Batched `SparseQueryBlocksBatch` RPCs with destination prevalidation and optional `--sparse-cross-layer-hints`.
- **Compact grouped KVTC calibration (`.skvcalib` v2, `#21`) & `sink_len` SWA probing:**
  - Added `--group-size <G>` (joint cross-layer greedy marginal-gain rate-distortion bit allocation) and `--shared-basis` (`.skvcalib` v2 sharing one pooled PCA basis per group, `2.68×` smaller artifact on `Qwen/Qwen3-0.6B`: `41.10 → 15.35 MiB`, **`11.14×`** live stored KV compression with 5/5 exact recall).
  - Added `sink_len`-aware SWA probing and fail-closed unaligned boundary checks in `ShardioKVConnector`.

## Verification

### Live GPU Verification (`16 GiB discrete GPU (RTX 4090 Laptop)`, `vLLM 0.36.0`, `Qwen/Qwen3-0.6B`)

Receipt: `bench/e2e_before_after/results/rtx4090-v090-qual.json` (plus inline/sparse batch runs recorded in `docs/runbooks/current-status.md`).

- **Warm-hit TTFT (`7,966` chat tokens, `enable_thinking=false`, `--no-enable-prefix-caching --enforce-eager`):**
  - Stock `vLLM 0.36.0`: `0.301 s` cold / `0.242 s` warm (exact bare-code recall `4/4`).
  - `Fp8E4m3` (`cb=4`): **`4.14 MiB`** boot RSS / `2,473.0 MiB` 4×8K RSS (`1.91×`), `0.312 s` cold / **`0.176 s` Turn 2 / `0.148 s` Turn 1** (`1.63×` vs stock) / **`0.186 s`** post-engine-restart, `decode_p50 = 444 µs`, `2,604/2,604` hits, exact recall `5/5`.
  - `Passthrough` (`cb=4`): **`3.95 MiB`** boot RSS, `0.310 s` cold / **`0.153 s` Turn 2 / `0.153 s` Turn 1** (`1.58×` vs stock) / **`0.182 s`** post-engine-restart, `2,604/2,604` hits, exact recall `5/5`.
- **Grouped KVTC v2 (`--group-size 4 --shared-basis`, `15.35 MiB` artifact, `7,966` chat tokens):** **`11.14×`** effective stored KV compression (`3.50 GiB → 321.7 MiB` across 4×8K), `2,604/2,604` hits including post-restart (`1.447 s`), exact bare-code recall `5/5` (`1.35 s` cold / `1.43–1.47 s` warm on 0.6B — optimize for density over sub-200 ms TTFT on tiny models).
- **Live `--retention memory-only` ZDR (`--max-ttl-secs 1800`):**
  - `Fp8E4m3` + `shardiokv proxy --salt-from-bearer` (`7,967` tokens): unsalted request bypassed (`0` bytes stored, `0` hits, exact recall); `Bearer tenant-alpha` cold `0.327 s` (`910.2 MB` L1, `0` L2 bytes) → warm **`0.169 s`** (`868` hits, exact recall); cross-tenant `Bearer tenant-beta` `0` additional hits; `shardiokv purge --all` cleared the arena to `0` raw bytes / `0` L1 bytes remaining.
  - Combined `--retention memory-only --inline-kv turboquant35` (`2 GiB` KV pool, CUDA Graphs ON, `8,513` tokens): **`63,040` GPU KV tokens (`3.37×`)**, unsalted bypassed (`0` bytes), salted cold `0.921 s` (`287.6 MB` packed_u8) → warm **`0.724 s`** (`924` hits), exact recall `3/3`.
- **Inline TurboQuant & high-concurrency `--sparse` batch runs (`2 GiB` KV pool):**
  - `--inline-kv turboquant35` (CUDA Graphs ON): **`63,040` GPU KV tokens (`3.37×` vs stock `18,688`)**, 4K needle `True`, `B=8` unique concurrent prompts **`8/8` exact recall** at **`179.3` agg tok/s** (raw kernel microbenchmark `0.451 ms` vs `1.181 ms` BF16 SDPA at `B=8, T=8,192`).
  - `--inline-kv turboquant25` (`--enforce-eager`): **`108,928` GPU KV tokens (`5.83×`)**, 4K needle `True`, `B=4` `1/4` exact recall (expected accuracy tradeoff of 2.5-bit compression on 0.6B).
  - `--sparse --sparse-ram-mib 512 --sparse-cross-layer-hints`: 4K needle `True`, `B=4` `4/4` exact recall with **`0` NVMe spills** (100% L1 RAM), `B=8` **`8/8` exact recall** (`23.0` agg tok/s, overflowing cleanly to `224` `.sseg` files).

### CPU & Synthetic Verification (Not Live GPU Qualification)

- Batched CUDA-pinned Mamba/GDN & Indexer transfers and combined hybrid `batch_exists` probing (`#20`, `test_multi_engine_warm_ttft_optimizations.py`), `sink_len`-aware SWA probing (`test_swa_sink_len_connector.py`), grouped KVTC v2 malformed-input & singleton-group tests (`test_kvtc_grouped_calib.py`, `kvtc::tests::*`), sparse concurrency/eviction/purge-fencing/model-isolation tests (`test_sparse_batch_ram_tier_e2e.py`, `sparse::tests::*`, `server::tests::*`), inline TurboQuant Triton/CUDA-Graph kernel tests (`test_turboquant_inline.py`), and full `scripts/ci-local.sh` (`fmt`, `clippy`, `unit` 53 Rust tests, `capi`, `python`, `docs`, `shellcheck`, `packaging`).

## Install (`v0.9.0`)

```bash
# Native binary, C-ABI library, and llama.cpp slot CLI (~/.local)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.9.0/install.sh \
  | sh -s -- --version v0.9.0

# Pure-Python engine connector wheel (vLLM / SGLang venvs; skip for llama.cpp)
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.9.0/shardiokv-0.9.0-py3-none-any.whl
```

Container image (multi-arch `linux/amd64` + `linux/arm64`):

```bash
docker pull ghcr.io/shardiolabs/shardiokv:v0.9.0
```
