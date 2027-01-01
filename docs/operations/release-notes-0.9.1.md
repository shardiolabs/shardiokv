# Shardio KV v0.9.1

Patch release shipping greedy compact `FP8M` staging-bank packing (`#23`) for lower warm-hit TTFT at the default `chunk_blocks=4`, along with live GPU qualification receipts for hybrid 30-GDN + 10-QSA ZDR on NVIDIA GB10 (`Qwen4-35B-A3B-NVFP4`) and updated RTX 4090 comparisons against `LMCache 0.6.0rc2` MP.

## Remarks

- **Drop-in upgrade from `v0.9.0`:** Zero protocol, CLI, or on-disk schema changes. Update the native binary and/or Python connector wheel in place.
- **Faster default `Fp8E4m3` loads (`chunk_blocks=4`):** Previously, `start_load_kv()` sliced compact `FP8M` chunks by uncompressed `bank_chunks` (`bank_slot_stride // chunk_blocks`), splitting an 8K layer into two staging-bank passes even though compact `FP8M` payloads occupy only ~51% of raw slot bytes. Greedy capacity packing fits nearly 2× as many compact chunks into each bank, halving per-layer `_dequant_fp8m_gpu` + scatter launches while strictly respecting `bank_slot_stride`.
- **Qualification scope:** Greedy compact `FP8M` bank packing (`#23`) and `cb=16` vs. `LMCache 0.6.0rc2` MP are live-GPU verified on RTX 4090 Mobile (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`). Batched 30-GDN recurrent DMA, `PIECEWISE` CUDA graph override, and `--retention memory-only` ZDR (`#20`, `6a7a141`) are live-GPU verified on NVIDIA GB10 (`aarch64`, `vLLM 0.35.0`, `Qwen4-35B-A3B-NVFP4`). `sink_len`-pinned SWA probing (`#21`) and built-in peer TLS/mTLS (`#16`) remain CPU/synthetic-tested only.

## Highlights

- **Greedy compact `FP8M` staging-bank packing (`python/shardiokv_vllm/connector.py`, `#23`):**
  - Replaces fixed `bank_chunks` slicing in `start_load_kv()` when `_can_use_gpu_fp8_dequant()` is active with greedy capacity packing against `bank_slot_stride` (`raw_n * chunk_blocks + ceil(fp8_n * fp8m_bytes / slot_bytes) <= bank_slot_stride`).
  - Lowers RTX 4090 Mobile `Fp8E4m3` (`cb=4`, `7,962`-token chat) steady-state warm TTFT from `0.1553–0.1607 s` (`#20`, `6a7a141`) to **`0.1277–0.1335 s`** (`overlap_on`) / **`0.1300–0.1308 s`** (`overlap_off`, **`0.1417 s` Warm1**, **`0.1502 s` post-restart** — beating `LMCache 0.6.0rc2` MP's `0.1430–0.1453 s` warm and `0.2901 s` post-restart even at default `cb=4`).
- **Live GB10 hybrid 30-GDN + 10-QSA ZDR qualification (`gb10-qwen4-35b-a3b-zdr-v090.json`):**
  - Verified `#20` (`6a7a141`) via Keystone `v0.8.1` + `vLLM 0.35.0` on `Qwen4-35B-A3B-NVFP4` (`15.5K` prompts, `704 MiB` GPU KV budget forcing `0.0%` GPU prefix hit rate, `14,784/15,511` tokens restored from RAM, `20/20` exact passkeys).
  - Post-eviction warm TTFT (`T4 / T5`): Stock `3.241 / 3.249 s` → Standard **`0.250 / 0.247 s`** (`13.0–13.2×`, down from `0.271 / 0.250 s` in `v0.8.0`) → ZDR (`retention: zero`) **`0.242 / 0.242 s`** (**`13.4×` faster than stock**, down from `0.257 / 0.253 s` in `v0.8.0`).
  - Cold prefill + save (`T1–T3b` avg): dropped **`-160.7 ms`** in Standard (`3.570 → 3.410 s`) and **`-56.0 ms`** in ZDR (`3.539 → 3.483 s`) via batched 30-GDN recurrent saves.
  - Verified `requires_piecewise_for_cudagraph()` live in vLLM (`PIECEWISE` override, `-1.5%` decode delta `36.4–37.1` vs `37.0–37.8 tok/s`), ZDR `4.13 GiB VmLck` / `0 kB VmSwap` / `0` disk logs, `HTTP 400 cache_salt_required` on unsalted requests (`0.6 ms` streaming / `14.6 ms` non-streaming), `0` cached tokens on cross-salt `T6`, and `0` orphan processes on stop.
- **Updated RTX 4090 apples-to-apples comparison vs. `LMCache 0.6.0rc2` MP (`rtx4090-shardiokv-vs-lmcache-060rc2-v090-chat.json`):**
  - On `Qwen/Qwen3-0.6B` (`vLLM 0.36.0`, `7,962`-token chat, `100%` exact needle recall): Stock vLLM `0.2396–0.2423 s` warm; LMCache `0.6.0rc2` MP (`chunk=256`, `3,095 MiB` boot / `4,985 MiB` 4×8K RSS) `0.1430–0.1453 s` warm / `0.2901 s` post-restart; Shardio KV `#20` `Fp8E4m3 cb=16` (`chunk=256`, `4.27 MiB` boot / `1,932 MiB` 4×8K RSS — `2.58×` less RAM) **`0.1286–0.1304 s`** steady-state warm (~10% faster than LMCache) / **`0.1887 s`** post-restart; `Passthrough cb=4` `0.1455–0.1459 s` warm / **`0.1614 s`** post-restart.

## Verification

- **Live GPU verified:**
  - `bench/e2e_before_after/results/rtx4090-fp8-bank-packing-ablation.json` (RTX 4090 Mobile, `vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, greedy `FP8M` bank packing `#23`, `100%` exact recall across all 4 arms).
  - `bench/e2e_before_after/results/rtx4090-shardiokv-vs-lmcache-060rc2-v090-chat.json` (RTX 4090 Mobile, `vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `#20` `6a7a141` vs `LMCache 0.6.0rc2` MP).
  - `bench/e2e_before_after/results/gb10-qwen4-35b-a3b-zdr-v090.json` (NVIDIA GB10 `aarch64`, `vLLM 0.35.0`, `Qwen4-35B-A3B-NVFP4`, `#20` `6a7a141` hybrid 30-GDN + 10-QSA Standard & ZDR).
- **Automated suite (CPU & synthetic CUDA):**
  - `test_greedy_fp8m_bank_packing_fits_more_chunks_per_bank_and_stays_in_bounds` (CUDA, verifying 6 chunks = 1 verbatim sink + 5 compact `FP8M` pack into 1 `StartLoad` RPC per layer inside an 8-slot bank, stay within bank byte bounds, and match CPU FP8 decode bit-for-bit).
  - Full `scripts/ci-local.sh` (`fmt`, `clippy`, `unit`, `capi`, `python`, `docs`, `shellcheck`, `packaging`).

## Install (`v0.9.1`)

```bash
# Native binary, C-ABI library, and llama.cpp slot CLI (~/.local)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.9.1/install.sh \
  | sh -s -- --version v0.9.1

# Pure-Python engine connector wheel (vLLM / SGLang venvs; skip for llama.cpp)
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.9.1/shardiokv-0.9.1-py3-none-any.whl
```

Container image (multi-arch `linux/amd64` + `linux/arm64`):

```bash
docker pull ghcr.io/shardiolabs/shardiokv:v0.9.1
```
