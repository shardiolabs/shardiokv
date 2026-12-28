# Shardio KV v0.6.0

High-throughput vLLM data plane, durable NVMe L2 persistence (`--l2-durable`), opt-in multi-node TCP peer KV pooling, live two-host `TP=2` / `PP=2` qualification, and bounded daemon RSS / chunked-prefill hardening — with zero compiled PyTorch extensions and `~3–4 MiB` daemon boot RSS.

## Highlights

- **High-throughput vLLM data plane & zero-copy Rust daemon:**
  - `O(N)` chained prefix key derivation (`compute_prefix_token_digests` + `derive_chunk_key_from_prefix_digest`, `~15.0 s → ~3 ms` at 28K × 52 layers).
  - Best-effort CUDA-pinned `MemfdPool` (`cudaHostRegister` via stdlib `ctypes`, matching `torch.empty(..., pin_memory=True)` at `10.8 GB/s` H2D on RTX 4090 Laptop), GPU-side pack/unpack, dedicated CUDA copy stream + secondary UDS I/O worker for double-buffered async save and pipelined load, and zero-copy GPU transfers for `CudaIpcPool`.
  - `Arc<Vec<u8>>` zero-copy L1 arena reads, parallel direct-into-`memfd` Rayon decode (eliminating per-chunk `1 MiB` `mmap`/`munmap` churn), lock-free parallel NVMe L2 reads, 256-entry `Fp8E4m3` decode LUT (`14.97 ms → 0.95 ms` on RTX 4090, `37 µs` on GB10), and vectorized `TurboQuant35`/`TurboQuant25` (`~4×` faster).
- **Durable L2 cache persistence (`--l2-durable`):**
  - Standard L2 `.skv` files survive graceful `SIGTERM`/`SIGINT` daemon restarts via an O(1) append-only WAL (`manifest.v2.wal`, 64-spill `Put` group-sync, immediate `Del` sync, fail-closed mid-WAL check) and BLAKE3-checksummed binary snapshot (`manifest.v2.bin`, 250,000-entry LRU bound), with quiesced shutdown flushing (`TimeoutStopSec=60s`), `O_NOFOLLOW` + BLAKE3 read checks, and `--retention zero` enforcement.
- **Opt-in multi-node peer KV pool (`--peer-listen`, `--peer`, `--peer-token-file`):**
  - Authenticated TCP mesh for trusted private networks/tunnels (zero network sockets open by default) with split `Exists`/`Get` deadlines, per-peer failure cooldowns, fallback owners, purge-fenced remote promotion, `shardiokv purge --propagate`, and non-pinning `Locate` affinity.
- **Multi-rank `TP >= 2` / `PP >= 2` & full chunked-prefill caching:**
  - `ShardioKVConnector` resolves distributed TP/PP ranks, mirrors vLLM's `get_pp_indices` (including `VLLM_PP_LAYER_PARTITION`), probes stage-owned layers across all ranks, intersects all SWA/recurrent/indexer constraints simultaneously, caches multi-step chunked prefills across `scheduled_cached_reqs`, suppresses delta saves on failed synchronous loads, and reports load failures via `get_block_ids_with_load_errors()` (single-group) or `KVConnectorTransferResults.failed_recving` (multi-group hybrid).
- **Tighter daemon RSS control & observability:**
  - Throttled Linux glibc `malloc_trim(0)`, throttled read-lease pruning, and `process_rss_bytes`, `l2_spills_total`, and `l2_reads_total` in `shardiokv status`.

## Live GPU Verification

- **GB10 (`121 GiB`), `vLLM 0.35.0`, `Muse-Glimmer-1.5-30B-fp8` (`27,960`-token shared prefix, HMA):**
  - Stock vLLM: `19.33 s` cold / `19.38–19.42 s` warm (exact).
  - `Passthrough`: `2.80 MiB` boot RSS, `19.88 s` cold / **`0.296–0.326 s` warm (`65×`)** / **`0.372 s`** post-engine-restart, exact recall.
  - `Fp8E4m3` (`1.95×`): `2.83 MiB` boot RSS, **`19.33 s` cold (`+0.00 s`) / `0.310–0.319 s` warm (`63×`, `decode p50 = 37 µs`)** / **`0.346 s`** post-restart, `4.30 GiB` vs `7.04 GiB` 5×28K RSS, exact recall.
  - `TurboQuant35` (`4.14×`): `2.83 MiB` boot RSS, `19.21 s` cold / `0.344–0.350 s` warm (`56×`), `2.14 GiB` 5×28K RSS (`4.90 GiB` saved); durable NVMe L2 (`--l1-mib 64 --l2-durable` across `SIGTERM` + engine restart) hit `1,729/1,729` parallel NVMe reads in **`0.445 s`** (`44×`). *(Caveat: Turn 1 recalled accurately, Turn 2 missed on raw completion under 3.5-bit lossy quantization on NoPE `head_dim=512` layers.)*
- **RTX 4090 Laptop (`16 GiB`), `vLLM 0.36.0`, `Qwen/Qwen3-0.6B` (`7,944` tok) vs. `LMCache 0.6.0rc2 MP`:**
  - Stock `0.241–0.252 s` warm; LMCache MP (`3.07 GiB` boot / `4.87 GiB` loaded RSS) `0.147–0.149 s` warm (`0.292 s` post-restart).
  - Shardio KV `Fp8E4m3` (`3.96 MiB` boot / `2.23 GiB` 4×8K RSS): **`0.164–0.194 s`** warm (`1.47×` vs stock, **`0.182 s`** post-restart); `Passthrough`: **`0.173–0.201 s`** warm (`0.181 s` post-restart); `TurboQuant35` (`3.86×`, `1.21 GiB` 4×8K RSS): `0.421 s` cold / `0.346–0.380 s` warm. *(Caveat: all five configurations—including Stock vLLM—failed the raw `/v1/completions` needle string check on this prompt; TTFT, hit counts, and RSS are directly comparable.)*
- **2× GB10 (`200 GbE`), `vLLM 0.35.0`, `Qwen/Qwen3-4B` (`11,992` tok):** Durable L2 `SIGTERM` restart (`1,656/1,656` recovered, `21.11 s → 6.61 s`), two-host peer pool (`7.04 s → 4.36 s`, `purge --propagate` freed `3,312` chunks), two-host `TP=2` (`3.42 s → 2.92 s`), and two-host `PP=2` (`3.51 s → 3.39 s`), exact recall across all four suites.
- **RTX 4090 Laptop 16-tenant NVMe/RSS soak (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `--max-num-batched-tokens 2048`):** 4-step 8,007-tok chunked prefill `4.36 s → 3.02 s` (`868/868` hits), 16-tenant churn (`14,688` spills, `12,687` evictions) held GPU VRAM flat at `5,627 MiB` and daemon RSS bounded (`183 → 170 MiB`, `114 MiB` after `purge --all` with `0` `.skv` files left), exact recall.

## Install (`v0.6.0`)

```bash
# Native binary, C-ABI library, and llama.cpp slot CLI (~/.local)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.6.0/install.sh \
  | sh -s -- --version v0.6.0

# Pure-Python engine connector wheel (vLLM / SGLang venvs; skip for llama.cpp)
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.6.0/shardiokv-0.6.0-py3-none-any.whl
```

Container image (multi-arch `linux/amd64` + `linux/arm64`):

```bash
docker pull ghcr.io/shardiolabs/shardiokv:v0.6.0
```
