# Status: Greedy compact FP8M bank packing and live GB10 hybrid / RTX 4090 LMCache receipts — 2026-12-31 (branch `perf/fp8-bank-packing-and-receipts`)

## Summary of changes

- **Greedy compact `FP8M` staging-bank packing (`python/shardiokv_vllm/connector.py`):**
  - When `_can_use_gpu_fp8_dequant()` is active, `start_load_kv()` previously sliced `valid_cis` by uncompressed `bank_chunks` (`bank_slot_stride // chunk_blocks`), splitting an 8K layer into 2 work items even though compact `FP8M` payloads occupy only ~51% of raw slot bytes and fit inside a single bank.
  - Replaced that fixed stride with greedy capacity packing against `bank_slot_stride` (`raw_n * chunk_blocks + ceil(fp8_n * fp8m_bytes / slot_bytes) <= bank_slot_stride`), cutting per-layer `_dequant_fp8m_gpu` + scatter launches in half on long prompts while preserving strict bank byte bounds.
- **Unit & CUDA regression test (`python/tests/test_multi_engine_warm_ttft_optimizations.py`):**
  - Added `test_greedy_fp8m_bank_packing_fits_more_chunks_per_bank_and_stays_in_bounds` verifying that `6` chunks (`1` verbatim sink + `5` compact `FP8M`) pack into `1` single `StartLoad` RPC per layer inside an 8-slot bank (`bank_chunks = 4`), stay within bank byte bounds, and produce bit-identical tensors to CPU FP8 decode.
- **Live GPU benchmark receipts added under `bench/e2e_before_after/results/`:**
  - `rtx4090-shardiokv-vs-lmcache-060rc2-v090-chat.json`: apples-to-apples RTX 4090 Mobile (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `7,962`-token chat prompts, `100%` exact needle recall) comparing Stock vLLM (`0.2396–0.2423 s`), LMCache `0.6.0rc2` MP `chunk=256` (`0.1430–0.1453 s` warm, `0.2901 s` post-restart, `3,095 MiB` boot / `4,985 MiB` 4×8K RSS), and Shardio KV `#20` `Fp8E4m3 cb=16` (`chunk=256`, **`0.1286–0.1304 s`** steady-state warm — **~10% faster than LMCache**, `0.1887 s` post-restart, `4.27 MiB` boot / `1,932 MiB` 4×8K RSS) and `Passthrough cb=4` (`0.1455–0.1459 s` warm, `0.1614 s` post-restart).
  - `rtx4090-fp8-bank-packing-ablation.json`: live RTX 4090 Mobile verification of greedy compact `FP8M` bank packing on the same 7,962-token chat workload: `Fp8E4m3 cb=4` steady-state warm TTFT dropped from `0.1553–0.1607 s` (`#20`, `6a7a141`) to **`0.1277–0.1335 s`** (`overlap_on`) / **`0.1300–0.1308 s`** (`overlap_off`, **`0.1417 s` Warm1**, **`0.1502 s` post-restart** — beating LMCache `0.6.0rc2` even at default `cb=4`), with `100%` exact recall across all 4 arms.
  - `gb10-qwen4-35b-a3b-zdr-v090.json`: live NVIDIA GB10 (`121.7 GiB` unified memory, `aarch64`) hybrid 30-GDN + 10-QSA qualification of `#20` (`6a7a141`) via Keystone `v0.8.1` + `vLLM 0.35.0` on `Qwen4-35B-A3B-NVFP4` (`15.5K` prompts, `704 MiB` GPU KV budget forcing `0.0%` GPU prefix hit rate, `14,784/15,511` tokens restored from RAM, `20/20` exact passkeys):
    - Post-eviction warm TTFT (`T4 / T5`): Stock `3.241 / 3.249 s` → Standard **`0.250 / 0.247 s`** (`13.0–13.2×`, down from `0.271 / 0.250 s` in `v0.8.0`) → ZDR (`retention: zero`) **`0.242 / 0.242 s`** (**`13.4×` faster than stock**, down from `0.257 / 0.253 s` in `v0.8.0`).
    - Cold prefill + save (`T1–T3b` avg): dropped **`-160.7 ms`** in Standard (`3.570 → 3.410 s`) and **`-56.0 ms`** in ZDR (`3.539 → 3.483 s`) via batched 30-GDN recurrent saves.
    - Verified `requires_piecewise_for_cudagraph()` live in vLLM (`PIECEWISE` override, `-1.5%` decode delta `36.4–37.1` vs `37.0–37.8 tok/s`), ZDR `4.13 GiB VmLck` / `0 kB VmSwap` / `0` disk logs, `HTTP 400 cache_salt_required` on unsalted requests (`0.6 ms` streaming / `14.6 ms` non-streaming), `0` cached tokens on cross-salt `T6`, and `0` orphan processes on stop.

## Verification

- **Live GPU verified:** RTX 4090 Mobile (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`) for greedy `FP8M` bank packing (`rtx4090-fp8-bank-packing-ablation.json`) and `cb=16` vs LMCache `0.6.0rc2` (`rtx4090-shardiokv-vs-lmcache-060rc2-v090-chat.json`); NVIDIA GB10 (`vLLM 0.35.0`, `Qwen4-35B-A3B-NVFP4`) for `#20` batched GDN/Mamba hybrid + ZDR (`gb10-qwen4-35b-a3b-zdr-v090.json`).
- **Automated suite:** `test_multi_engine_warm_ttft_optimizations.py` (CUDA) and full `scripts/ci-local.sh` (`fmt`, `clippy`, `unit`, `capi`, `python`, `docs`, `shellcheck`, `packaging`).

# Release note: Performance

- **Greedy compact `FP8M` staging-bank packing:** Packs compact `FP8M` chunks against `bank_slot_stride` (~51% of raw slot bytes) instead of uncompressed `bank_chunks`, halving per-layer GPU dequantization and scatter launches on long prompts and lowering RTX 4090 `Fp8E4m3` (`cb=4`, 8K chat) steady-state warm TTFT from `0.155–0.161 s` (`#20`, `6a7a141`) to **`0.128–0.134 s`** (`0.142 s` Warm1, `0.150 s` post-restart with `layer_overlap=False`).
