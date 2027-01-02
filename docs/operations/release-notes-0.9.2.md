# Shardio KV v0.9.2

Patch release preserving vLLM `FULL_AND_PIECEWISE` decode CUDA graphs by default, fixing vLLM `0.36.0` + `transformers 5.27+` heterogeneous config startup, auto-aligning SWA chunk sizes, fixing vLLM hybrid Mamba/GDN kernel-block splitting and detached prefill checkpoints (`#25`), and hardening `llama-server` cross-tenant slot isolation (`#26`)—all live-GPU verified on NVIDIA RTX PRO 6000 Blackwell (`96 GiB`).

## Remarks

- **Drop-in upgrade from `v0.9.1`:** Zero wire-protocol or on-disk schema changes. Update the native binary and/or pure-Python connector wheel in place.
- **Full native vLLM decode throughput by default:** Previously, `ShardioKVConnector` defaulted `layer_overlap` to enabled, causing `requires_piecewise_for_cudagraph()` to downgrade vLLM from `FULL_AND_PIECEWISE` to `PIECEWISE` decode CUDA graphs. `v0.9.2` defaults `layer_overlap` to `false` (opt-in via `kv_connector_extra_config.layer_overlap: true` or `SHARDIOKV_LAYER_OVERLAP=1`), keeping synchronous batched GPU staging-bank restores in `start_load_kv()` while preserving full decode CUDA graphs (`-0.19%` on `GPT-OSS-20B`, `+0.22%` on `Gemma-4-26B-A4B-NVFP4`).
- **Qualification scope & harness notes:**
  - All four `#26` fixes (`GPT-OSS-20B`, `Gemma-4-26B-A4B-NVFP4`, and `llama-server` proxy isolation) are live-GPU verified in `bench/e2e_before_after/results/rtxpro6000-v092-qual.json` (`eec6e71`). Environment details recorded by the session harness outside that JSON schema: `transformers 5.27.1`, `llama.cpp v1.2.0` (commit `7b923e60a`), `gpt-oss-20b-MXFP4.gguf`, `--l1-mib 16384`, `shardiokv proxy --engine llamacpp --salt-from-bearer`, and container host swap (`8 GiB`) / `RLIMIT_MEMLOCK` (`8 MiB`), which required `--allow-swap` on the container `GPT-OSS-20B` ZDR arm.
  - Because the harness seeded synthetic prompt text per arm name, Shardio KV arms carried slightly longer prompts (`~5%` more tokens) than their stock baselines: `GPT-OSS-20B` `13,122–13,631` baseline vs. `13,855–14,354` Standard vs. `14,096–14,586` ZDR; `Gemma-4-26B-A4B-NVFP4` `22,430–22,699` baseline vs. `23,301–23,877` Standard.
  - The `#25` hybrid split-block and detached Mamba/GDN checkpoint fix (`a693a21`) was live-GPU verified separately on `Qwen3.8-27B-NVFP4` (not embedded in `rtxpro6000-v092-qual.json`).
  - `sink_len`-pinned SWA checkpoints (`#21`) and built-in peer TLS/mTLS (`#16`) remain CPU/synthetic-tested only.

## Highlights

- **Preserve vLLM `FULL_AND_PIECEWISE` decode CUDA graphs by default (`python/shardiokv_vllm/connector.py`, `#26`):**
  - Defaults `layer_overlap` to `False` (`SHARDIOKV_LAYER_OVERLAP=0`) consistently in `__init__` and `requires_piecewise_for_cudagraph()` via `_resolve_layer_overlap()`.
  - Live Blackwell (`vLLM 0.36.0`) decode throughput: `GPT-OSS-20B` **`255.80 tok/s`** Standard (`-0.19%`) / **`255.69 tok/s`** ZDR (`-0.23%`) vs. `256.28 tok/s` baseline; `Gemma-4-26B-A4B-NVFP4` **`167.05 tok/s`** (`+0.22%`) vs. `166.68 tok/s` baseline (`piecewise_override_detected=false` on every arm).
- **Guard heterogeneous `transformers 5.27+` configs (`python/shardiokv_vllm/connector.py`, `#26`):**
  - Catches `AmbiguousGlobalPerLayerAttributeError(RuntimeError)` on global `num_key_value_heads`, `head_dim`, and `layer_types`, reads `collections.abc.Sequence` `_PerLayerConfigView` entries by layer index, and prefers authoritative `model_config` helpers (`get_total_num_hidden_layers`, `get_total_num_kv_heads`, `get_head_size`) over inferred guesses.
  - Unblocks `nvidia/Gemma-4-26B-A4B-NVFP4` on `vLLM 0.36.0` (separately observed `transformers 5.27.1`): `2 GiB` FP8 KV, post-eviction `T4 / T5` TTFT dropped from `0.9491 / 0.9494 s` (`22,447 / 22,430` baseline tokens, `0` cached) to **`0.1530 / 0.1147 s`** (**`6.20× / 8.28×`**, `23,552 / 23,552` restored on `23,661 / 23,644`-token prompts), `10/10` passkeys, `0` cross-salt hits (`T6 = 1.0525 s`). `T7` (`E1` return, `23,301` tokens) recorded `0` external hits (`1.0381 s`) with `17.00 GiB` daemon RSS under the harness's `--l1-mib 16384` cap (no eviction counter is recorded in the receipt, so L1 capacity eviction is inferred rather than directly logged).
- **Order-independent SWA `sliding_window` chunk-size alignment (`python/shardiokv_vllm/connector.py`, `#26`):**
  - Computes `min_unit` and starting chunk size independently of group enumeration order, and reduces `chunk_tokens` via `gcd(chunk_tokens, sliding_window)` when `min_unit | sliding_window` (e.g., `GPT-OSS-20B`: `block_size=64, sliding_window=128, chunk_blocks=4 -> chunk_tokens=128, chunk_blocks=2`).
  - Live `GPT-OSS-20B` (`1 GiB` BF16 KV, `10/10` passkeys per arm): post-eviction `T4 / T5 / T7` TTFT dropped from `0.5011 / 0.5061 / 0.5226 s` (`13,122 / 13,123 / 13,613` baseline tokens, `0` cached) to **`0.1780 / 0.1495 / 0.1517 s`** (`2.82× / 3.39× / 3.44×`, `13,824 / 13,824 / 14,208` external tokens restored on `13,863 / 13,855 / 14,327`-token prompts) in Standard and **`0.1682 / 0.0967 / 0.0843 s`** (`2.98× / 5.23× / 6.20×`, `14,080 / 14,080 / 14,464` tokens restored on `14,113 / 14,096 / 14,568`-token prompts, `--allow-swap` container test) in ZDR, with `0` cross-salt hits (`T6`).
- **vLLM hybrid Mamba/GDN kernel-block splitting & detached prefill checkpoints (`python/shardiokv_vllm/connector.py`, `#25`):**
  - Infers `(kernel_block_size, kernel_blocks_per_block)` validated against `kv_cache_config.num_blocks` and `tokens_per_state`, sizes `slot_bytes` to the full manager block, expands manager block IDs on save/load, normalizes split 4D HND and 5D axis-1 raw payloads for cross-layout interoperability, and saves/restores detached `boundary_state_offloads` / `mamba_prefill_checkpoints`.
  - Separately live-verified during `#25` qualification on `Qwen3.8-27B-NVFP4` (`a693a21`, `vLLM 0.36.0`, `kv_cache_dtype=fp8`, `block_size=1600`, `kernel_block_size=64`, `ratio=25`, `1.7 GiB` KV): `T4_A_warm` (`11,200/12,526`, `7/7` chunks) dropped from `2.5635 s` to **`0.4239 s`** Standard (`6.05×`) / **`0.4265 s`** ZDR (`6.01×`) and `T5_B_warm` (`12,800/12,816`, `8/8` chunks) dropped from `2.6330 s` to **`0.1185 s`** Standard (`22.22×`) / **`0.1226 s`** ZDR (`21.48×`), `9/9` verbatim passkeys, `0/7` cross-salt hits (`T6`). Also verified `kv_cache_dtype=auto` (BF16, `block_size=832`, `ratio=1`) + `Fp8E4m3` (`T4` `0.3878 s`, `14/14` chunks; `T5` `0.1321 s`, `15/15` chunks; `0/14` cross-salt hits).
- **Hardened `llama-server` cross-tenant slot isolation (`cli_proxy.rs`, `cli_run.rs`, `#26`):**
  - Parses `llama-server` v1.2.0 `n_prompt_tokens` (plus legacy `n_past`) into tri-state `SlotOccupancy` (`Empty | Occupied | Unknown`) and refuses empty or out-of-range `/slots` inventories (`exit 2` at startup or `HTTP 503` at runtime) to prevent modulo slot aliasing.
  - Covers all slot-consuming routes (`/v1/chat/completions`, `/v1/completions`, `/completions`, `/completion`, `/chat/completions`, `/responses`, `/v1/responses`, `/v1/messages`, `/messages`, `/infill`), blocks client `/slots` mutations (`HTTP 403`), strips UTF-8 BOMs, rejects unparseable/non-object slot-route bodies (`HTTP 400`), erases occupied/unknown slots on `MISS` and uncached slot routes (failing closed on erase or unknown-inventory errors), and auto-injects `--cache-ram 0` in `shardiokv run` unless `--cache-ram` / `--cache_ram` / `-cram` is explicitly passed.
  - Live-verified on `llama-server` (`8,146`-token prompt; separately observed `llama.cpp v1.2.0` `7b923e60a` + `gpt-oss-20b-MXFP4.gguf`): `--cache-ram 0` auto-injected, `T1b` `HIT-RESIDENT` (`8,141/8,146`), cross-tenant live-slot `T6` `MISS` with **`0` cached tokens**, post-eviction `T4` `HIT` (`8,141/8,146`), `/slots` `403`, bad JSON `400`, and `/v1/responses` `BYPASS` → `HIT`.

## Verification

- **Live GPU verified:**
  - `bench/e2e_before_after/results/rtxpro6000-v092-qual.json` (`NVIDIA RTX PRO 6000 Blackwell Max-Q 96 GiB`, `eec6e71`, `vLLM 0.36.0` on `GPT-OSS-20B` and `Gemma-4-26B-A4B-NVFP4`, plus `llama-server` proxy isolation).
  - Separate `#25` (`a693a21`) live verification on `RTX PRO 6000 Blackwell WS 96 GiB` (`vLLM 0.36.0`, `nvidia/Qwen3.8-27B-NVFP4`, not embedded in `rtxpro6000-v092-qual.json`).
- **Automated suite (CPU & synthetic PyTorch/vLLM — not live GPU qualification):**
  - Full `scripts/ci-local.sh` (`fmt`, `clippy`, `unit`, `capi`, `python`, `docs`, `shellcheck`, `packaging`).
  - PyTorch + vLLM `0.36.0` CPU suites: `test_swa_sink_len_connector.py` (`10/10`), `test_vllm_kernel_block_splitting.py` (`6/6` with PyTorch+vLLM; `2/2` passed, `4` skipped in pure-Python CI), `test_multi_engine_warm_ttft_optimizations.py`, `test_vllm_p0_matrix.py --case unit`.

## Install (`v0.9.2`)

```bash
# Native binary, C-ABI library, and llama.cpp slot CLI (~/.local)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.9.2/install.sh \
  | sh -s -- --version v0.9.2

# Pure-Python engine connector wheel (vLLM / SGLang venvs; skip for llama.cpp)
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.9.2/shardiokv-0.9.2-py3-none-any.whl
```

Container image (multi-arch `linux/amd64` + `linux/arm64`):

```bash
docker pull ghcr.io/shardiolabs/shardiokv:v0.9.2
```
