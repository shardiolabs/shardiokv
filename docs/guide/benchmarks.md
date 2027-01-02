# Benchmarks & Qualification Receipts

**Qualification rule:** CPU and synthetic unit tests are **never** counted as live GPU qualification. Every measurement below states the exact hardware, engine version, model, and whether it ran live end-to-end or in a microbenchmark.

---

## 0. `v0.9.0`–`v0.9.2` Live GPU Benchmarks (`FULL_AND_PIECEWISE` CUDA Graphs, Gemma 4 / GPT-OSS-20B, `llama-server` Isolation, Greedy `FP8M` Packing, GB10 Hybrid ZDR, LMCache Comparison, Inline TurboQuant, Batched RAM-Tiered `--sparse` & Grouped KVTC v2)

### 0-00. `v0.9.2` RTX PRO 6000 Blackwell (`96 GiB`): `FULL_AND_PIECEWISE` Decode CUDA Graphs, Heterogeneous Gemma 4, SWA-128 Alignment, Split-Block Hybrid Mamba/GDN & `llama-server` Isolation

Verified live end-to-end on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GiB, driver 620.73.04)` with `vLLM 0.36.0` (`eec6e71`). Receipt: [rtxpro6000-v092-qual.json](../../bench/e2e_before_after/results/rtxpro6000-v092-qual.json). Session harness details recorded outside the JSON receipt: `transformers 5.27.1`, `llama.cpp v1.2.0` (`7b923e60a`), `gpt-oss-20b-MXFP4.gguf`, `--l1-mib 16384`, `shardiokv proxy --engine llamacpp --salt-from-bearer`, and container host swap (`8 GiB`) / `RLIMIT_MEMLOCK` (`8 MiB`). Note: because the harness seeded synthetic prompt text per arm name, Shardio KV arms ran slightly longer prompts (`~5%`) than their stock baselines (`GPT-OSS-20B`: `13,122–13,631` baseline vs. `13,855–14,354` Standard vs. `14,096–14,586` ZDR; `Gemma-4`: `22,430–22,699` baseline vs. `23,301–23,877` Standard).

| Model & Arm | Prompt Tokens | Decode (`tok/s` mean / range) | `PIECEWISE` Override | Post-Eviction Warm TTFT | External Tokens Restored | Recall & Cross-Salt (`T6`) |
|---|---:|---:|:---:|---:|---:|---|
| **`GPT-OSS-20B` Baseline** (`1 GiB` BF16 KV) | `13,122–13,631` | `256.28` (`255.10–256.68`) | No | `T4/T5/T7`: `0.5011 / 0.5061 / 0.5226 s` | `0 / 0 / 0` | `10/10` passkeys; `T6 = 0.5036 s` |
| **`GPT-OSS-20B` Shardio KV Standard** (`Fp8E4m3`, `chunk_tokens=128`) | `13,855–14,354` | **`255.80`** (`-0.19%`, `255.47–256.29`) | **No** | **`0.1780 / 0.1495 / 0.1517 s`** (`2.82× / 3.39× / 3.44×`) | **`13,824 / 13,824 / 14,208`** (`99.2–99.8%`) | `10/10` passkeys; `T6 = 0.5447 s` (`0` ext hits); `3.17 GiB` daemon RSS |
| **`GPT-OSS-20B` Shardio KV ZDR** (`--retention memory-only --allow-swap` container test) | `14,096–14,586` | **`255.69`** (`-0.23%`, `255.11–256.36`) | **No** | **`0.1682 / 0.0967 / 0.0843 s`** (`2.98× / 5.23× / 6.20×`) | **`14,080 / 14,080 / 14,464`** (`99.3–99.9%`) | `10/10` passkeys; `T6 = 0.5356 s` (`0` ext hits); `3.23 GiB` RSS, `0` swap |
| **`Gemma-4-26B-A4B-NVFP4` Baseline** (`2 GiB` FP8 KV) | `22,430–22,699` | `166.68` (`166.23–167.10`) | No | `T4/T5`: `0.9491 / 0.9494 s` | `0 / 0` | `10/10` passkeys; `T6 = 0.9514 s` |
| **`Gemma-4-26B-A4B-NVFP4` Shardio KV Standard** (`Fp8E4m3`) | `23,301–23,877` | **`167.05`** (`+0.22%`, `166.51–167.68`) | **No** | **`0.1530 / 0.1147 s`** (**`6.20× / 8.28×`**) | **`23,552 / 23,552`** (`99.5–99.6%`) | `10/10` passkeys; `T6 = 1.0525 s` (`0` ext hits); `T7` recorded `0` ext hits (`1.0381 s`, `17.00 GiB` RSS; L1 eviction inferred, not logged in receipt) |

- **`llama-server` proxy (`8,146`-token prompt, same receipt; separately observed `llama.cpp v1.2.0` + `gpt-oss-20b-MXFP4.gguf`):** `shardiokv run` verified `--cache-ram 0` in `llama-server`'s `/proc/<pid>/cmdline`; `shardiokv proxy` verified `T1b` `HIT-RESIDENT` (`8,141/8,146` cached via `n_prompt_tokens`), cross-tenant live-slot `T6` `MISS` with **`0` cached tokens**, post-eviction `T4` `HIT` (`8,141/8,146` cached), `HTTP 403` on client `POST /slots/0?action=erase`, `HTTP 400` on malformed completion JSON, and `/v1/responses` `BYPASS` followed by `HIT` (`8,141` cached, not stale `HIT-RESIDENT`).
- **`#25` hybrid split-block & detached Mamba/GDN checkpoints (`a693a21`, separately observed on `RTX PRO 6000 Blackwell WS 96 GiB`, `vLLM 0.36.0`, `nvidia/Qwen3.8-27B-NVFP4`; not included in `rtxpro6000-v092-qual.json`):** Under `kv_cache_dtype=fp8` (`block_size=1600`, `kernel_block_size=64`, `ratio=25`, `1.7 GiB` KV, 4 evictors forcing `local_chunks=0`), `T4_A_warm` (`11,200/12,526`, `7/7` chunks) fell from `2.5635 s` to **`0.4239 s`** Standard (`6.05×`) / **`0.4265 s`** ZDR (`6.01×`) and `T5_B_warm` (`12,800/12,816`, `8/8` chunks) fell from `2.6330 s` to **`0.1185 s`** Standard (`22.22×`) / **`0.1226 s`** ZDR (`21.48×`), with `9/9` verbatim passkeys and `0/7` cross-salt hits (`T6`). Also verified `kv_cache_dtype=auto` (BF16, `block_size=832`, `ratio=1`) + `Fp8E4m3` (`T4` `0.3878 s`, `14/14` chunks; `T5` `0.1321 s`, `15/15` chunks; `0/14` cross-salt hits). Automated regression coverage (`test_vllm_kernel_block_splitting.py`, CPU/synthetic — not live GPU qualification): `6/6` passed with PyTorch+vLLM; `2/2` passed, `4` skipped in pure-Python CI.

### 0-0. `v0.9.1` Greedy Compact `FP8M` Bank Packing & `LMCache 0.6.0rc2` MP Comparison (`RTX 4090 Mobile`, `vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `7,962` Tokens)

Verified end-to-end over `/v1/chat/completions` (`chat_template_kwargs.enable_thinking=false`) on `16 GiB discrete GPU (RTX 4090 Mobile)` with `100%` exact needle recall across all recorded arms. Receipts: [rtx4090-fp8-bank-packing-ablation.json](../../bench/e2e_before_after/results/rtx4090-fp8-bank-packing-ablation.json) (`#23` greedy `FP8M` packing) and [rtx4090-shardiokv-vs-lmcache-060rc2-v090-chat.json](../../bench/e2e_before_after/results/rtx4090-shardiokv-vs-lmcache-060rc2-v090-chat.json) (`#20` `6a7a141` vs `LMCache 0.6.0rc2` MP).

| Setup | Boot RSS | Steady-State Warm TTFT | Warm1 / Post-Restart | 4×8K RSS | Recall & Notes |
|---|---:|---:|---:|---:|---|
| **Stock vLLM `0.36.0`** | `0 MiB` | `0.2396–0.2423 s` | — | `0 MiB` | `100%` exact needle recall |
| **LMCache `0.6.0rc2` MP** (`chunk=256`) | `3,095 MiB` | `0.1430–0.1453 s` | `0.2901 s` post-restart | `4,985 MiB` | `100%` exact needle recall |
| **Shardio KV `Fp8E4m3 cb=4`** (`#20`, `6a7a141`, pre-packing) | `~4 MiB` | `0.1553–0.1607 s` | — | — | Baseline before `#23` greedy `FP8M` bank packing |
| **Shardio KV `Fp8E4m3 cb=4`** (`v0.9.1` greedy packing, `overlap_on`) | `~4 MiB` | **`0.1277–0.1335 s`** | — | — | `100%` exact recall; halves per-layer `_dequant_fp8m_gpu` + scatter launches |
| **Shardio KV `Fp8E4m3 cb=4`** (`v0.9.1` greedy packing, `overlap_off`) | `~4 MiB` | **`0.1300–0.1308 s`** | **`0.1417 s` Warm1 / `0.1502 s` post-restart** | — | `100%` exact recall; beats `LMCache 0.6.0rc2` MP even at default `cb=4` |
| **Shardio KV `Fp8E4m3 cb=16`** (`#20`, `6a7a141`, `chunk=256`) | **`4.27 MiB`** | **`0.1286–0.1304 s`** (~10% faster than LMCache) | **`0.1887 s`** post-restart | **`1,932 MiB`** (`2.58×` less than LMCache) | `100%` exact recall |
| **Shardio KV `Passthrough cb=4`** (`#20`, `6a7a141`) | `~4 MiB` | `0.1455–0.1459 s` | **`0.1614 s`** post-restart | — | `100%` exact recall |

### 0-0B. NVIDIA GB10 (`121.7 GiB`, `aarch64`): Hybrid 30-GDN + 10-QSA Standard & ZDR (`vLLM 0.35.0`, `Qwen4-35B-A3B-NVFP4`, `15.5K` Prompts)

Verified live end-to-end on `#20` (`6a7a141`) via Keystone `v0.8.1` + `vLLM 0.35.0` with a `704 MiB` GPU KV budget forcing `0.0%` GPU prefix hit rate across intervening prompts (`14,784/15,511` tokens restored from RAM, `20/20` exact passkeys). Receipt: [gb10-qwen4-35b-a3b-zdr-v090.json](../../bench/e2e_before_after/results/gb10-qwen4-35b-a3b-zdr-v090.json).

| Arm | Cold Prefill+Save (`T1–T3b` avg) | Post-Eviction Warm TTFT (`T4 / T5`) | Speedup vs. Stock | Recall & ZDR Checks |
|---|---:|---:|---:|---|
| **Stock vLLM `0.35.0`** | — | `3.241 s / 3.249 s` | `1.0×` | Exact passkeys |
| **Shardio KV Standard** (`#20`, `6a7a141`) | `3.410 s` (`-160.7 ms` vs `v0.8.0` `3.570 s`) | **`0.250 s / 0.247 s`** (down from `0.271 / 0.250 s`) | **`13.0–13.2×`** | Exact passkeys; batched 30-GDN recurrent saves + `PIECEWISE` CUDA graphs (`36.4–37.0 tok/s`; pooled Standard + ZDR `-1.5%` decode, `36.4–37.1` vs `37.0–37.8 tok/s`) |
| **Shardio KV ZDR** (`retention: zero`, `#20`, `6a7a141`) | `3.483 s` (`-56.0 ms` vs `v0.8.0` `3.539 s`) | **`0.242 s / 0.242 s`** (down from `0.257 / 0.253 s`) | **`13.4×`** | `20/20` exact passkeys across all arms; `4.13 GiB VmLck`, `0 kB VmSwap`, `0` disk logs, `HTTP 400 cache_salt_required` on unsalted (`0.6 ms` stream / `14.6 ms` non-stream), `0` cross-salt hits (`T6`), `0` orphans |

### 0-I. 16 GiB Discrete GPU (`RTX 4090 Laptop`): Warm-Hit TTFT, Grouped KVTC v2 & `--retention memory-only` ZDR (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`)

Verified end-to-end over `/v1/chat/completions` (`chat_template_kwargs.enable_thinking=false`) on `a4721a1` with `--max-model-len 10240 --max-num-batched-tokens 8192 --no-enable-prefix-caching --enforce-eager` (`7,966` chat tokens). Receipt: [rtx4090-v090-qual.json](../../bench/e2e_before_after/results/rtx4090-v090-qual.json).

| Setup | Boot RSS | Cold TTFT / Cross-Tenant Cold | Warm TTFT (Turn 2 / Turn 1) | Post-Engine Restart | 4×8K RSS / Stored Ratio | Recall & Notes |
|---|---:|---:|---:|---:|---:|---|
| **Stock vLLM `0.36.0`** | `0 MiB` | `0.301 s` / `0.243 s` | `0.242 s` / `0.242 s` | — | `0 MiB` / — | Exact bare code (`4/4`) |
| **Shardio KV `Fp8E4m3`** (`cb=4`, compact `FP8M` GPU dequant + overlap) | **`4.14 MiB`** | **`0.312 s`** / **`0.281 s`** | **`0.176 s` / `0.148 s`** (**`1.63×`** vs stock) | **`0.186 s`** | **`2,473.0 MiB`** (`1.91×`) | Exact bare code (`5/5`), `2,604/2,604` hits, daemon `decode p50 = 444 µs` (vs `1,106 µs` in `v0.7.0`) |
| **Shardio KV `Passthrough`** (`cb=4`, multi-layer batching + overlap) | **`3.95 MiB`** | **`0.310 s`** / **`0.285 s`** | **`0.153 s` / `0.153 s`** (**`1.58×`** vs stock) | **`0.182 s`** | `3,720.5 MiB` (`1.00×`) | Exact bare code (`5/5`), `2,604/2,604` hits, daemon `decode p50 = 660 µs` |
| **Shardio KV `KvtcPerLayer` v2** (`--group-size 4 --shared-basis`, `15.35 MiB` calib) | `610.0 MiB` | `1.353 s` / `1.215 s` | `1.474 s` / `1.429 s` | `1.447 s` | `1,832.9 MiB` (**`11.14×`** stored: `3.50 GiB → 321.7 MiB`) | Exact bare code (`5/5`), `2,604/2,604` hits; `2.68×` smaller `.skvcalib` than v1 (`41.10 → 15.35 MiB`). Optimize for storage density rather than sub-200 ms TTFT on tiny models |

- **Live `--retention memory-only` ZDR (`--max-ttl-secs 1800`, same receipt):**
  - `Fp8E4m3` + `shardiokv proxy --engine vllm --salt-from-bearer` (`7,967` tokens): unsalted request bypassed (`0` B stored, `0` hits, `0.330 s`, exact passkey); `Bearer tenant-alpha` cold `0.327 s` (`910.2 MB` L1, `0` L2 bytes) → warm **`0.169 s`** (`868` hits, exact passkey); cross-tenant `Bearer tenant-beta` `0` additional hits; `shardiokv purge --all` cleared the arena to `0` raw bytes / `0` L1 bytes remaining.
  - Combined `--retention memory-only --inline-kv turboquant35` (`2 GiB` KV pool, CUDA Graphs ON, `8,513` tokens): **`63,040` GPU KV tokens (`3.37×`)**, unsalted bypassed (`0` B stored), salted cold `0.921 s` (`287.6 MB` packed_u8) → warm **`0.724 s`** (`924` hits), `3/3` exact passkey recall.

### 0-II. 16 GiB Discrete GPU (`RTX 4090 Laptop`): Inline TurboQuant (`--inline-kv`) & Batched RAM-Tiered `--sparse` (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `2 GiB` KV Pool)

| Setup | GPU KV Tokens (`2 GiB` pool) | 4K Needle Recall | Concurrent Batch Recall & Throughput | Notes |
|---|---:|---|---|---|
| **Stock BF16** (CUDA Graphs ON) | `18,688` (`1.00×`) | `True` (`0.157 s`) | `B=8`: `8/8` (`850.4` agg tok/s) | Baseline |
| **`--inline-kv turboquant35`** (stateless `K6+V3`, CUDA Graphs ON) | **`63,040` (`3.37×`)** | **`True`** | `B=8`: **`8/8`** (**`179.3` agg tok/s**, with `ShardioKVConnector` saves active) | Raw kernel microbenchmark (`B=8, T=8,192`): `0.451 ms` vs `1.181 ms` BF16 SDPA (`2.62×` faster) |
| **`--inline-kv turboquant25`** (rotated `K3+V2`, `--enforce-eager`) | **`108,928` (`5.83×`)** | `True` | `B=4`: `1/4` exact recall | Expected accuracy tradeoff of aggressive 2.5-bit compression on 0.6B; use `turboquant35` for exact recall |
| **`--sparse --sparse-ram-mib 512 --sparse-cross-layer-hints`** (batched 3-zone Triton decode) | Bounded active KV | **`True`** | `B=4`: **`4/4`** (`0` `.sseg` NVMe spills — 100% L1 RAM); `B=8`: **`8/8`** (`23.0` agg tok/s, spills overflow to `224` `.sseg` files) | Approximate retrieval; zero cross-request prefix caching |

---

## 0. `v0.6.0`–`v0.7.0` Live GPU Benchmarks (Data Plane, Durable L2, Peer Pool, `TP=2`/`PP=2`, and LMCache Comparison)

### 0A. GB10 Unified Memory (`121 GiB`): `Muse-Glimmer-1.5-30B-fp8` (`vLLM 0.35.0`, `27,960`-Token Shared Prefix)

Verified end-to-end with `--language-model-only --max-model-len 36864 --max-num-batched-tokens 8192 --no-enable-prefix-caching --enforce-eager` across 5 unique 28K prompts (`139,800` tokens total, `39` SWA `sw=2048` + `13` NoPE `head_dim=512` full-attention layers, `SupportsHMA`). Receipt: [gb10-muse-glimmer-15-30b-v060.json](../../bench/e2e_before_after/results/gb10-muse-glimmer-15-30b-v060.json).

| Setup | Boot RSS | Cold TTFT | Warm TTFT (Turn 2 / Turn 1) | Post-Engine Restart | 5×28K Daemon RSS | Stored Bytes (`5×28K`) | Recall & Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Stock vLLM `0.35.0`** (no prefix cache) | `0 MiB` | `19.33 s` | `19.42 s` / `19.38 s` | — | `0 MiB` | — | Exact on all turns |
| **Shardio KV `Passthrough`** (`--l1-mib 8192`) | **`2.80 MiB`** | `19.88 s` | **`0.326 s` / `0.296 s`** (**`65.4×`**) | **`0.372 s`** | `7,210.5 MiB` (`7.04 GiB`) | `6.92 GiB` (`1.00×`) | Exact on all turns (`3,458/3,458` hits, `decode p50 = 27 µs`, `0` cross-tenant hits) |
| **Shardio KV `Fp8E4m3`** (`--l1-mib 8192`) | **`2.83 MiB`** | **`19.33 s`** (`+0.00 s`) | **`0.310 s` / `0.319 s`** (**`62.7×`**) | **`0.346 s`** | **`4,404.8 MiB`** (`4.30 GiB`) | `3.55 GiB` (**`1.95×`**) | Exact on all turns (`3,458/3,458` hits, `decode p50 = 37 µs`, `2.74 GiB` RSS saved vs Passthrough) |
| **Shardio KV `TurboQuant35`** (`--l1-mib 8192`) | **`2.83 MiB`** | **`19.21 s`** (`-0.12 s`) | **`0.344 s` / `0.350 s`** (**`56.5×`**) | **`0.365 s`** | **`2,191.3 MiB`** (`2.14 GiB`) | `1.67 GiB` (**`4.14×`**) | `4.90 GiB` RSS saved vs Passthrough (`3,458/3,458` hits, `decode p50 = 195 µs`); Turn 1 (`warm2`) exact, Turn 2 (`warm1` / post-restart) missed on this raw-completion prompt under 3.5-bit lossy quantization on NoPE `head_dim=512` layers |
| **Shardio KV Durable NVMe L2** (`--l1-mib 64 --l2-durable`, `turboquant35`) | — | `22.14 s` | — | **`0.445 s`** after daemon `SIGTERM` + engine restart (**`43.6×`**) | `86.5 MiB` (post-restart) | `5,668/5,668` chunks recovered | `1,729/1,729` parallel NVMe L2 reads (`4,577` spills before stop, `L1 = 63.94/64 MiB`, `L2 = 278.21 MiB`); Turn 2 missed under `turboquant35` |

### 0B. 16 GiB Discrete GPU (`RTX 4090 Mobile`): Apples-to-Apples vs. `LMCache 0.6.0rc2 MP` (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `7,962` Tokens, Chat-Formatted)

Executed inside a single shared `vLLM 0.36.0` + `LMCache 0.6.0rc2` Python environment over `/v1/chat/completions` (`chat_template_kwargs.enable_thinking=false`) with `--max-model-len 10240 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.35 --no-enable-prefix-caching --enforce-eager` across 4×8K (`31,848` tokens). Recall is defined as **exact needle string containment** in the assistant reply: Stock vLLM passed `3/3` recorded turns (no restart run), and LMCache MP plus all three Shardio KV codecs passed `4/4` including post-engine-restart (`TurboQuant35` embedded the exact needle inside a short sentence on Turn 2 and post-engine-restart rather than emitting the bare code alone). Receipt: [rtx4090-shardiokv-vs-lmcache-060rc2-chat.json](../../bench/e2e_before_after/results/rtx4090-shardiokv-vs-lmcache-060rc2-chat.json) (prior `v0.6.0` raw-completion baseline before lazy-BLAKE3 / O(1) LRU / 4-bank / hex-key optimizations: [rtx4090-shardiokv-vs-lmcache-060rc2.json](../../bench/e2e_before_after/results/rtx4090-shardiokv-vs-lmcache-060rc2.json)).

| Setup | Boot RSS | Cold TTFT / Cross-Tenant Cold | Warm TTFT (Turn 2 / Turn 1) | Post-Engine Restart | 1×8K RSS | 4×8K RSS | Recall & Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Stock vLLM `0.36.0`** | `0 MiB` | `0.300 s` / `0.250 s` | `0.252 s` / `0.251 s` | — | `0 MiB` | `0 MiB` | Exact containment (`3/3`, bare code) |
| **LMCache `0.6.0rc2` MP** (`--l1-size-gb 4`, `--chunk-size 256`) | `2,484.2 MiB` (`2.43 GiB`) | **`0.313 s`** / **`0.255 s`** | **`0.152 s` / `0.156 s`** (`1.66×` Turn 2 vs stock) | `0.297 s` | `4,985.3 MiB` (`4.87 GiB`) | `4,986.1 MiB` (`4.87 GiB`) | Exact containment (`4/4`, bare code); `1.00×` uncompressed (receipt does not record LMCache hit counters) |
| **Shardio KV `Fp8E4m3`** (`--l1-mib 4096`, `chunk_blocks=4`) | **`3.89 MiB`** (`639×` less) | **`0.339 s`** / **`0.291 s`** | **`0.160 s` / `0.168 s`** (**`1.58×`** Turn 2 vs stock) | **`0.182 s`** (**`1.64×`** faster than LMCache) | **`739.6 MiB`** | **`2,473.2 MiB`** (`2.02×` less) | Exact containment (`4/4`, bare code); `1.91×` compressed (`1,736` hits, `decode p50 = 1.11 ms`) |
| **Shardio KV `Passthrough`** (`--l1-mib 4096`, `chunk_blocks=4`) | **`3.83 MiB`** (`649×` less) | `0.364 s` / `0.308 s` | `0.224 s` / **`0.161 s`** (`1.56×` Turn 1 vs stock) | **`0.191 s`** (`1.56×` faster than LMCache) | `998.2 MiB` | `3,604.2 MiB` (`3.52 GiB`) | Exact containment (`4/4`, bare code); `1.00×` lossless (`1,736` hits, `decode p50 = 0.63 ms`) |
| **Shardio KV `TurboQuant35`** (`--l1-mib 4096`, `chunk_blocks=4`) | **`3.83 MiB`** (`649×` less) | `0.404 s` / `0.389 s` | `0.423 s` / `0.370 s` | `0.438 s` | **`486.4 MiB`** | **`1,288.0 MiB`** (**`3.87×`** less) | Exact containment (`4/4`; Turn 2 / restart wrapped needle in prose); `3.86×` compressed (`1,736` hits, `decode p50 = 5.75 ms`) |

> **Chunk-size diagnostic note:** Raising `chunk_blocks=16` (`256` tokens/chunk to match LMCache) on `Fp8E4m3` reduced 4×8K RSS slightly (`1,931.4 MiB`) but measured slower (`0.739 s` cold, `0.205 s` Turn 2 / `0.201 s` Turn 1, `392` hits), likely because fewer larger chunks reduce per-layer Rayon parallelism (`31` vs `124` chunks/layer). The default `chunk_blocks=4` (`64` tokens/chunk) is both faster in this run and finer-grained.

### 0C. Two-Host GB10 (`200 GbE`, `0.56 ms` RTT): Durable L2, Peer KV Pool, `TP=2`, and `PP=2` (`vLLM 0.35.0`, `Qwen/Qwen3-4B`)

Four-suite live GPU qualification on `11,992`-token prompts (`TurboQuant35`, `chunk_blocks=4`, `--no-enable-prefix-caching --enforce-eager --max-num-batched-tokens 16384`; run on `386515a` ahead of the data-plane rewrite). Receipt: [gb10-two-host-v060-qual.json](../../bench/e2e_before_after/results/gb10-two-host-v060-qual.json).

| Suite | Measurement | Result |
|---|---|---|
| **1. Durable L2 (`--l1-mib 16 --l2-durable`, `SIGTERM` + restart)** | Cold `21.11 s` → post-restart warm **`6.61 s`** (`3.20×`); `1,656/1,656` chunks (`415.72 MiB`) recovered from `manifest.v2.bin` | Exact needle (`SPARK-DURABLE-7429`) |
| **2. Two-Host Peer KV Pool (Host A → Host B)** | Host A cold `7.04 s` → Host B remote peer hit **`4.36 s`** (`1.61×`, `1,656` remote hits, `415.72 MiB` transferred & promoted); cross-tenant `tenant-beta`: `0` hits; `purge --propagate` freed `3,312` chunks across both hosts (`0` post-purge hits) | Exact needle (`SPARK-PEER-8841`) |
| **3. Two-Host `TP=2` (`--tensor-parallel-size 2 --nnodes 2`)** | Cold `3.42 s` → warm **`2.92 s`** (`1.17×`); exact 50/50 shard split (`211.04 MiB` / `1,656` hits per host) | Exact needle (`SPARK-TP2-5319`) |
| **4. Two-Host `PP=2` (`--pipeline-parallel-size 2 --nnodes 2`)** | Cold `3.51 s` → warm **`3.39 s`** (`1.03×`); exact 50/50 stage split (`110.82 MiB` / `414` hits per host) | Exact needle (`SPARK-PP2-6194`) |

### 0D. 16 GiB Discrete GPU (`RTX 4090 Mobile`): Chunked Prefill & 16-Tenant Bounded NVMe/RSS Soak (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`)

Verified under default `--max-num-batched-tokens 2048 --no-enable-prefix-caching --enforce-eager` with `--l1-mib 16 --l2-max-mib 512 --l2-durable` (run on `611f1fc` ahead of the final review and data-plane commits). Receipt: [rtx4090-memory-nvme-soak.json](../../bench/e2e_before_after/results/rtx4090-memory-nvme-soak.json).

- **4-step `8,007`-token chunked prefill:** cached `868/868` chunks (`4.36 s` cold → **`3.02 s`** warm, `800` parallel NVMe L2 reads, exact needle).
- **16-tenant NVMe churn soak (`14,688` spills, `12,687` evictions):** GPU VRAM stayed flat at `5,627 MiB` (`109 MiB` idle on shutdown), `L1 = 15.94 / 16 MiB`, `L2 = 511.89 / 512 MiB`, daemon RSS stayed bounded with zero drift (`183.3 → 170.1 MiB`, dropping `193.4 → 114.1 MiB` on `purge --all` with `0` `.skv` files remaining), and post-churn NVMe replays hit `868/868` (`2.87 s` / `2.97 s`, exact needle).

---

## 1. Live GPU: vLLM `0.36.0` on 16 GiB Discrete GPU (`RTX 4090 Mobile`, `Qwen/Qwen3-1.7B`)

Verified end-to-end with `enable_prefix_caching=False` (forcing all prefix hits through `shardiokv-daemon`), chunk 0 verbatim sink protection:

| Codec | Raw → Stored | Overall / Compressed Ratio | External Hits | Recall | Cross-Salt Leaks | Decode p50 |
|---|---:|---:|---:|---:|---:|---:|
| `Passthrough` | 95.42 MB → 95.42 MB | `1.00×` / `1.00×` | 364/364 | Exact | 0 | ~0.05 ms |
| `TurboQuant35` (zero-calib, Rust CPU) | 95.42 MB → 29.02 MB | **`3.29×`** / **`4.06×`** | 364/364 | Exact | 0 | 3.02 ms |
| `KvtcPerLayer` (`16×` calib, **cuBLAS**) | 95.42 MB → **12.51 MB** | **`7.63×`** / **`17.04×`** | 364/364 | Exact | 0 | **0.85 ms** |
| `KvtcPerLayer` + `0600` L2 NVMe spill (`--l1-mib 8`) | — | **`5.34×`** / **`19.35×`** | 196/196 | Exact | 0 | — |

- **`kv_cache_dtype=fp8`:** `224/224` bit-exact hits (`112 MB`), `0` leaks.
- **`cumem` deep-park `sleep`/`wake_up`:** `8.12 GiB → 0.45 GiB` VRAM, `0.33 s` wake, auto-re-registered `memfd` pools, `196/196` warm hits, synchronous `PURGE(Salt)` removed `196` chunks (`0` post-purge hits).
- **`Qwen/Qwen3-0.6B` (`TurboQuant35`, zero calibration):** `205.5 MB → 70.7 MB` (`2.91×`).

---

## 2. Live GPU: Keystone Standalone + Published `shardiokv v0.1.0` + vLLM `0.36.0` (16 GiB Discrete GPU, `RTX 4090 Mobile`)

End-to-end orchestrated deployment (`Qwen/Qwen3-0.6B`, `TurboQuant35`, `pool_mib: 512`):
- Supervised `shardiokv-daemon 0.1.0` spawned via `keystone deploy model --activate --wait`.
- **264.2 MB raw KV → 84.4 MB compressed (`3.13×`)**, `encode_p50 = 29.5 ms`, exact passkey recall (`ALPHA-0042-OMEGA`, `ALPHA-0073-OMEGA`).
- `keystone stop deployment`: **0 orphan daemons**, GPU memory returned to `109 MiB` idle.

---

## 3. Live GPU: GB10 Unified Memory (`aarch64`, 121 GiB)

- **Qwen4-35B-A3B-NVFP4 (vLLM `0.35.0`, 30 GDN + 10 QSA + PLE hybrid):**
  - 5-turn 38K agentic coding + subagent fork with forced GPU prefix-cache resets between turns ([gb10-qwen4-35b-agentic-before-after.json](../../bench/e2e_before_after/results/gb10-qwen4-35b-agentic-before-after.json)):
  - **5/5 expected-substring checks passed** (baseline passed **4/5**), **`28.36 s`** total vs `61.96 s` raw baseline (`41.13 s` adjusted steady-state estimate replacing Turn 3's `29.18 s` kernel-compilation spike with Turn 5's `8.35 s`), **`6,916 tok/s` (`1.88×`)** on the T5 subagent fork, **`461.25 MiB`** across 4 branching checkpoints (**`6.47×`** vs naive), `0` cross-salt leaks.
- **Qwen3.8-27B-NVFP4 (vLLM `0.35.0`, 16 full-attn + 48 GDN hybrid):**
  - 32,751-token cold/warm external prefix reuse with GPU prefix cache deliberately reset between requests ([gb10-qwen38-27b-before-after.json](../../bench/e2e_before_after/results/gb10-qwen38-27b-before-after.json)): baseline cold/warm `25.73 s / 25.69 s` vs `Passthrough` **`28.37 s / 4.88 s`** and `TurboQuant35` **`43.73 s / 4.88 s`** (`2,174.81 → 645.03 MiB`, `672` external hits, exact passkey; default codec saves memory while adding cold-write latency).
  - 4-tenant `32,716`-token GPU LRU thrash in the same receipt: round 2 averaged `1.589 s` baseline vs `4.318 s` with `TurboQuant35` (`0` external hits — this run did not trigger external reload under that engine config).
- **Muse-Glimmer-1.5-30B-fp8 (vLLM `0.35.0`, 39 SWA `sw=2048` + 13 NoPE full-attn, `SupportsHMA`):**
  - 28K two-turn shared-prefix run (`--no-enable-prefix-caching`, `TurboQuant35`): **`208.00 MiB → 58.72 MiB` (`3.54×`)**, **`416/416` external hits (`0` misses)**, `encode p50 = 3.40 ms` / `decode p50 = 1.01 ms`, exact recall on Turn 1 (`COBALT-8841-RIDGE`) and Turn 2 (`QUARTZ-2073-EAST`).

---

## 4. Live GPU: SGLang `1.0.1` & `llama.cpp` `v1.2.0` (16 GiB Discrete GPU, `RTX 4090 Mobile`)

- **SGLang `1.0.1` (`ShardioHiCacheStorage` dynamic L3, `Qwen/Qwen3-1.7B`):**
  - BF16: **`4.33×`** (`58.22 MiB / 252 MiB`), `21/21` warm L3 hits after `/flush_cache`.
  - `fp8_e4m3`: `35/35` bit-exact hits (`126 MB`).
- **`llama.cpp` `v1.2.0` (`llama-server`):**
  - `LFM2.5-24B-A2B-Q4_0` via C++17 `shardiokv-llamacpp-slot`: `24.70 MB` saved in `98.7 ms`, restored in `104.6 ms`, **`4.4×`** prefill speedup (`380.7 ms → 86.9 ms`), `0` leaks.
  - `Qwen3-0.6B-Q8_0.gguf` via `shardiokv proxy --engine llamacpp` (zero Python): restored `1,937` tokens after cold `llama-server` restart, cutting server prompt evaluation from **`77.9 ms` to `26.6 ms`** (`2.93×`; server prompt-eval timing excludes full proxy/restore latency), while a different Bearer token missed (`0` cross-salt leaks).
  - `Qwen3-0.6B-Q8_0.gguf` via `ShardioLlamaCppBridge`: saved `232.6 MB` (`2,028` tokens), killed and restarted `llama-server` completely cold, rejected wrong `cache_salt`, restored `2,028` tokens in **`54.3 ms`**, warm request hit **`cache_n = 2,000`** (`prompt_n = 5` vs `2,005` cold) with exact passkey recall.

---

## 5. Live GPU: Bounded Active GPU KV Sparse Offload (16 GiB Discrete GPU, `RTX 4090 Mobile`, Frozen `Qwen3-0.6B`)

### Live `vLLM 0.36.0` via `shardiokv run --sparse`

Verified end-to-end against unmodified `vllm serve` over the OpenAI `/v1/completions` and `/v1/chat/completions` APIs (`--kv-cache-memory-bytes 67108864`, `Fp8E4m3` packed `.sseg` NVMe with `POSIX_FADV_DONTNEED`, 8 dedicated async prefetch banks):

| Context | Mode | Total GPU VRAM (`nvidia-smi`) | Cold NVMe (`Fp8`) | Elapsed | Notes |
|---|---|---:|---:|---:|---|
| **Boot / Short** | `shardiokv run --sparse` | `2,007 MiB` | `0 MiB` | `0.08 s` | `--max-model-len 131072` (YaRN 4×) boots on 16 GiB GPU |
| **32K (`32,071` tok)** | `shardiokv run --sparse` | **`2,485 MiB`** | `1,750.3 MiB` | `21.72 s` | Flat VRAM |
| **64K (`64,064` tok)** | `shardiokv run --sparse` | **`2,485 MiB`** (flat) | `3,528.2 MiB` | `45.14 s` | `0 MiB` VRAM growth; slot recycled & old `.sseg` purged |
| **120K (`120,072` tok)** | `shardiokv run --sparse` | **`2,485 MiB`** (flat) | `6,639.5 MiB` | `99.44 s` | `0 MiB` VRAM growth (theoretical 128K full KV = `14.0 GiB`) |
| **~30K ChatML (native)** | `shardiokv run --sparse --sparse-refresh 8` | **`2,461 MiB`** | `1,585.0 MiB` | `23.4–24.9 s` | Exact needle recall at 15% (`COBALT-8841-RIDGE`) & 80% (`QUARTZ-2073-EAST`) + absent-fact refusal; 50% needle missed (`2/3` needles + absent guard). GPU returned to `109 MiB` idle on shutdown. |

### Live `vLLM 0.35.0` Large-Model Scaling on GB10 (`121 GiB`, `shardiokv run --sparse`)

Verified end-to-end across dense, hybrid linear+attention, and interleaved SWA+NoPE 27B–32B models (`--sparse-refresh 8`, `Fp8E4m3` packed `.sseg` NVMe, `--max-model-len 131072`):

| Model (Architecture) | Context | Total Mem (`MemUsed`, delta vs boot) | Cold NVMe (`Fp8`) | Elapsed | Live Recall & Notes |
|---|---|---:|---:|---:|---|
| **`Qwen3-32B-NVFP4`** (Dense, `64` full-attn, `kvh=8, hd=128`, YaRN 4×) | **30K** (`30,140–30,142` tok) | `31,282–31,500 MiB` (`+3,063–3,281 MiB`) | `3,754.9–3,758.9 MiB` | `70.7–75.7 s` | **`2/3` needles + absent control** (`ALPHA@15%`, `GAMMA@80%`, `ABSENT` passed; `BETA@50%` missed) |
| **`Qwen3-32B-NVFP4`** | **64K** (`64,132` tok) | `32,132 MiB` (`+3,913 MiB`) | `8,072.6 MiB` | `156.5 s` | **Exact `COBALT-8841-RIDGE`** (vs `16.0 GiB` full BF16 KV) |
| **`Qwen3-32B-NVFP4`** | **120K** (`120,132` tok) | `32,741 MiB` (`+4,522 MiB`) | `14,723.1 MiB` | `292.97 s` | **Missed** (`NOT PRESENT` returned for present needle; `14.38 GiB` cold FP8 vs `~29.3 GiB` theoretical full BF16 KV). Receipt: [gb10-qwen3-32b-dense-sparse.json](../../bench/e2e_before_after/results/gb10-qwen3-32b-dense-sparse.json) |
| **`Qwen3.8-27B-NVFP4`** (Hybrid, `48` GDN + `16` full-attn, `kvh=4, hd=256`) | **31K** (`31,215` tok) | `44,840–44,966 MiB` (`+219–345 MiB`) | `965.3–1,930.5 MiB` | `16.8–18.1 s` | **`0/3` exact positive probes** (`ALPHA@15%` partial `COBALT-8841`, `BETA@50%` & `GAMMA@80%` missed); `ABSENT` control passed |
| **`Qwen3.8-27B-NVFP4`** | **66K** (`66,421` tok) | `45,164 MiB` (`+543 MiB`) | `3,039.5 MiB` | `39.27 s` | **Missed** (`NOT PRESENT`) |
| **`Qwen3.8-27B-NVFP4`** | **124K** (`124,421` tok) | **`45,557 MiB` (`+936 MiB`)** | `5,976.1 MiB` | **`75.43 s`** | **Exact `VAULT_CODE_ALPHA: COBALT-8841-RIDGE`** at `124,421` tokens. Receipt: [gb10-qwen38-27b-hybrid-sparse.json](../../bench/e2e_before_after/results/gb10-qwen38-27b-hybrid-sparse.json) |
| **`Muse-Glimmer-1.5-30B-fp8`** (`39` SWA `2048` + `13` NoPE full-attn) | **30K → 64K → 120K** | **`39,198–39,340 MiB`** (boot `39,524 MiB`) | `191.9 → 411.2 → 772.7 MiB` | `24.1 → 46.3 → 83.4 s` | Memory bounded across `30K–120K`, **but** Glimmer's `13` full-attention layers are `NoPE` (`layer_rope_theta=0`) and **all `6/6` sparse probes failed** (including the absent-fact control). Use standard `shardiokv run` (`SupportsHMA`, `3.54×`, `416/416` hits, exact recall above) for Glimmer 1.5. Receipt: [gb10-muse-glimmer-15-30b-sparse.json](../../bench/e2e_before_after/results/gb10-muse-glimmer-15-30b-sparse.json) |

### Standalone Hugging Face Benchmark Receipts (`ShardioSparseCache`)

Reproducible receipts in [benchmarks/receipts/phase2_live_receipt.json](../../benchmarks/receipts/phase2_live_receipt.json), verified via `python3 benchmarks/verify_receipts.py` (`ShardioSparseCache` + per-head outward-rounded `Super-Box`/`DC-Box` + packed `.sseg` `0600` NVMe `POSIX_FADV_DONTNEED` + `Fp8E4m3`):

| Context | Mode | Active GPU KV | Reduction vs Full-KV | Peak GPU VRAM | Cold NVMe (`Fp8`) | `DC-Box` Prune | Decode `tok/s` | `p99 ms` | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **32K** | Stock Full-KV | `3,584.0 MiB` | `1.0×` | `5,327.0 MiB` | `0` | `0%` | `35.0` | `69.3 ms` | `4/4` needles, multi-hop ✓, absent ✓ |
| **32K** | Sparse (sync) | `147.1 MiB` | **`24.4×`** | `2,191.0 MiB` | `1,793.0 MiB` (`1.97×`) | `97.62%` | `22.1` | `511.7 ms` | — |
| **32K** | **Sparse (async stagger)** | **`147.7 MiB`** | **`24.3×`** | **`2,191.0 MiB`** (`-58.9%`) | `1,809.0 MiB` (`1.97×`) | **`97.63%`** | `20.2` | **`110.3 ms`** (`4.64×` vs sync) | `3/4` needles, multi-hop ✓, absent ✓ |
| **64K** | **Sparse (async stagger)** | **`147.3 MiB`** | **`48.6×`** | **`2,191.0 MiB`** (flat) | `3,613.5 MiB` (`1.97×`) | **`98.82%`** | `25.1` | **`83.9 ms`** | Unmeasured |
| **128K** | **Sparse (async stagger)** | **`147.1 MiB`** | **`97.5×`** | **`2,191.0 MiB`** (flat) | `7,252.9 MiB` (`1.97×`) | **`99.41%`** | `21.9` | `141.7 ms` | Unmeasured |

> **Important tradeoffs:** `97.5×` compares active GPU KV (`147.1 MiB`) against a theoretical `14,336 MiB` (`14.0 GiB`) full KV cache at 128K (not total VRAM). `4.64×` compares asynchronous staggered refresh (`110.3 ms`) against synchronous sparse refresh (`511.7 ms`) at 32K; when full KV fits in VRAM, standard full-KV decode still has lower p99 latency (`69.3 ms`), faster initial prefill (`4.82 s` vs `23.76 s`), and higher needle recall.

---

## 6. `v0.2` Codecs, CUDA IPC & Microbenchmarks

- **16 GiB Discrete GPU (`RTX 4090 Mobile`) `CUDA IPC` (explicit D2H/H2D host transfers) & Synthetic Tensor Codecs (`torch.randn`, `test_cuda_ipc_and_codecs_e2e.py`):**
  - Cross-process CUDA IPC pool transport (`PoolKind::CudaIpc`) verified via runtime `dlopen` (`cudaMemcpy` D2H/H2D transfers).
  - `Fp8E4m3`: **`1.97×`**, `cos = 0.99966`.
  - `TurboQuant25`: **`5.44×`**, `cos = 0.98253`.
- **Synthetic Sparse Index Microbenchmarks (`Super-Box B=64` + `DC-Box B=16`):**
  - Exact Top-UB branch-and-bound at 1M tokens: **`4.78 ms`** (`5.30×–6.01×` faster scan, `99.99%` leaf pruning, `0` underestimation).
  - Double-buffered async NVMe prefetch at 64K tokens (16 GiB discrete GPU, `RTX 4090 Mobile`): `71.98 ms → 1.19 ms` p99 visible stall (**`60.66×`** reduction).
