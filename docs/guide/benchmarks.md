# Benchmarks & Qualification Receipts

**Qualification rule:** CPU and synthetic unit tests are **never** counted as live GPU qualification. Every measurement below states the exact hardware, engine version, model, and whether it ran live end-to-end or in a microbenchmark.

---

## 1. Live GPU — vLLM `0.36.0` on RTX 4090 Laptop (`Qwen/Qwen3-1.7B`)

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

## 2. Live GPU — Keystone Standalone + Published `shardiokv v0.1.0` + vLLM `0.36.0` (RTX 4090 Laptop)

End-to-end orchestrated deployment (`Qwen/Qwen3-0.6B`, `TurboQuant35`, `pool_mib: 512`):
- Supervised `shardiokv-daemon 0.1.0` spawned via `keystone deploy model --activate --wait`.
- **264.2 MB raw KV → 84.4 MB compressed (`3.13×`)**, `encode_p50 = 29.5 ms`, exact passkey recall (`ALPHA-0042-OMEGA`, `ALPHA-0073-OMEGA`).
- `keystone stop deployment`: **0 orphan daemons**, GPU memory returned to `109 MiB` idle.

---

## 3. Live GPU — GB10 Unified Memory (`aarch64`, 121 GiB)

- **Qwen4-35B-A3B-NVFP4 (vLLM `0.35.0`, 30 GDN + 10 QSA + PLE hybrid):**
  - 5-turn 38K agentic coding + subagent fork with forced GPU prefix-cache resets between turns ([gb10-qwen4-35b-agentic-before-after.json](../../bench/e2e_before_after/results/gb10-qwen4-35b-agentic-before-after.json)):
  - **5/5 expected-substring checks passed** (baseline passed **4/5**), **`28.36 s`** total vs `61.96 s` raw baseline (`41.13 s` adjusted steady-state estimate replacing Turn 3's `29.18 s` kernel-compilation spike with Turn 5's `8.35 s`), **`6,916 tok/s` (`1.88×`)** on the T5 subagent fork, **`461.25 MiB`** across 4 branching checkpoints (**`6.47×`** vs naive), `0` cross-salt leaks.
- **Qwen3.8-27B-NVFP4 (vLLM `0.35.0`, 16 full-attn + 48 GDN hybrid):**
  - 32,751-token cold/warm external prefix reuse with GPU prefix cache deliberately reset between requests ([gb10-qwen38-27b-before-after.json](../../bench/e2e_before_after/results/gb10-qwen38-27b-before-after.json)): baseline cold/warm `25.73 s / 25.69 s` vs `Passthrough` **`28.37 s / 4.88 s`** and `TurboQuant35` **`43.73 s / 4.88 s`** (`2,174.81 → 645.03 MiB`, `672` external hits, exact passkey; default codec saves memory while adding cold-write latency).
  - 4-tenant `32,716`-token GPU LRU thrash in the same receipt: round 2 averaged `1.589 s` baseline vs `4.318 s` with `TurboQuant35` (`0` external hits — this run did not trigger external reload under that engine config).
- **Muse-Glimmer-1.5-30B-fp8 (vLLM `0.35.0`, 39 SWA `sw=2048` + 13 NoPE full-attn, `SupportsHMA`):**
  - 28K two-turn shared-prefix run (`--no-enable-prefix-caching`, `TurboQuant35`): **`208.00 MiB → 58.72 MiB` (`3.54×`)**, **`416/416` external hits (`0` misses)**, `encode p50 = 3.40 ms` / `decode p50 = 1.01 ms`, exact recall on Turn 1 (`COBALT-8841-RIDGE`) and Turn 2 (`QUARTZ-2073-EAST`).

---

## 4. Live GPU — SGLang `1.0.1` & `llama.cpp` `v1.2.0` (RTX 4090 Laptop)

- **SGLang `1.0.1` (`ShardioHiCacheStorage` dynamic L3, `Qwen/Qwen3-1.7B`):**
  - BF16: **`4.33×`** (`58.22 MiB / 252 MiB`), `21/21` warm L3 hits after `/flush_cache`.
  - `fp8_e4m3`: `35/35` bit-exact hits (`126 MB`).
- **`llama.cpp` `v1.2.0` (`llama-server`):**
  - `LFM2.5-24B-A2B-Q4_0` via C++17 `shardiokv-llamacpp-slot`: `24.70 MB` saved in `98.7 ms`, restored in `104.6 ms`, **`4.4×`** prefill speedup (`380.7 ms → 86.9 ms`), `0` leaks.
  - `Qwen3-0.6B-Q8_0.gguf` via `shardiokv proxy --engine llamacpp` (zero Python): restored `1,937` tokens after cold `llama-server` restart, cutting server prompt evaluation from **`77.9 ms` to `26.6 ms`** (`2.93×`; server prompt-eval timing excludes full proxy/restore latency), while a different Bearer token missed (`0` cross-salt leaks).
  - `Qwen3-0.6B-Q8_0.gguf` via `ShardioLlamaCppBridge`: saved `232.6 MB` (`2,028` tokens), killed and restarted `llama-server` completely cold, rejected wrong `cache_salt`, restored `2,028` tokens in **`54.3 ms`**, warm request hit **`cache_n = 2,000`** (`prompt_n = 5` vs `2,005` cold) with exact passkey recall.

---

## 5. Live GPU — Bounded Active GPU KV Sparse Offload (RTX 4090 Laptop, Frozen `Qwen3-0.6B`)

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
| **`Qwen3-32B-NVFP4`** (Dense, `64` full-attn, `kvh=8, hd=128`, YaRN 4×) | **30K** (`30,140` tok) | `31,282–31,500 MiB` (`+3,063–3,281 MiB`) | `3,756.9 MiB` | `70.7–75.7 s` | **`2/3` needles + absent control** (`ALPHA@15%`, `GAMMA@80%`, `ABSENT` passed; `BETA@50%` missed) |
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

- **RTX 4090 Laptop `CUDA IPC` (explicit D2H/H2D host transfers) & Synthetic Tensor Codecs (`torch.randn`, `test_cuda_ipc_and_codecs_e2e.py`):**
  - Cross-process CUDA IPC pool transport (`PoolKind::CudaIpc`) verified via runtime `dlopen` (`cudaMemcpy` D2H/H2D transfers).
  - `Fp8E4m3`: **`1.97×`**, `cos = 0.99966`.
  - `TurboQuant25`: **`5.44×`**, `cos = 0.98253`.
- **Synthetic Sparse Index Microbenchmarks (`Super-Box B=64` + `DC-Box B=16`):**
  - Exact Top-UB branch-and-bound at 1M tokens: **`4.78 ms`** (`5.30×–6.01×` faster scan, `99.99%` leaf pruning, `0` underestimation).
  - Double-buffered async NVMe prefetch at 64K tokens (RTX 4090 Laptop): `71.98 ms → 1.19 ms` p99 visible stall (**`60.66×`** reduction).
