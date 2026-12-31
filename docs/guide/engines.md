# Engine Integrations

Choose your engine below. For **vLLM** and **SGLang**, install the pure-Python connector wheel in your engine's Python `>= 3.10` environment and put `shardiokv run --` before your usual launch command. For **`llama.cpp`**, start `shardiokv serve` and place `shardiokv proxy --engine llamacpp` in front of `llama-server` (no Python wheel required).

If you already have a running `shardiokv serve` daemon (or `systemd` unit), pass `--attach` to `shardiokv run` so cached data persists when the engine exits.

> **Security note on `--salt-from-bearer`:** Deriving `cache_salt` from `Authorization: Bearer <token>` isolates cache keys between tenants, but **is not client authentication**. The proxy still accepts requests without a Bearer token, honors explicit `X-Shardio-Cache-Salt` headers, and preserves any `cache_salt` already present in the JSON body.

> **Linux socket path length note:** Linux caps Unix domain socket paths (`sun_path`) at 108 bytes. `shardiokv run` and `shardiokv serve` automatically place sockets under `$XDG_RUNTIME_DIR/shardiokv/` or `/tmp/skv-$UID-$PID/`.

---

## 1. vLLM (`0.35.0–0.36.0` Tested, V1 Engine) — *Live-GPU Qualified*

Install `shardiokv` into your vLLM venv, then launch with a single command:

```bash
shardiokv run --codec turboquant35 --l1-mib 4096 -- vllm serve Qwen/Qwen3-1.7B
```

Add `shardiokv proxy` in front of vLLM to automatically isolate tenants by API key (`Authorization: Bearer <token>`):

```bash
shardiokv proxy --listen 127.0.0.1:8080 --upstream http://127.0.0.1:8000 --engine vllm --salt-from-bearer
```

### Inline In-HBM TurboQuant Paged Attention (`shardiokv run --inline-kv`)

To multiply active GPU HBM KV capacity (`3.37×`–`5.83×`) on frozen vLLM models without retraining or patching vLLM, pass `--inline-kv`:

```bash
shardiokv run --inline-kv turboquant35 -- vllm serve Qwen/Qwen3-0.6B --kv-cache-memory-bytes 2147483648
```

`shardiokv run --inline-kv` registers `ShardioTurboQuantAttentionBackend` on vLLM's `AttentionBackendEnum.CUSTOM` via `vllm.general_plugins`:
- **`turboquant35` (recommended):** Stateless rotated `K6+V3` (`152 B/tok/head` at `D=128`, `3.37×` smaller GPU KV), single-launch fused Triton store + block-tiled GQA Split-K decode with `UNIFORM_SINGLE_TOKEN_DECODE` CUDA Graphs ON. Live-verified on RTX 4090 (`vLLM 0.36.0`, `Qwen/Qwen3-0.6B`, `2 GiB` KV pool): `18,688 → 63,040` GPU KV tokens and `8/8` batch recall (`179.3` agg tok/s).
- **`turboquant25`:** Rotated `K3+V2` (`88 B/tok/head`, `5.83×` smaller GPU KV, `108,928` GPU KV tokens in `2 GiB`); trades recall on small models (`1/4` at `B=4` on 0.6B) for maximum HBM density.
- Compatible with `ShardioKVConnector` external prefix caching (storing `packed_u8` blocks losslessly with format-distinct layout fingerprints and canonical `K_THEN_V_NHD` dense BF16 serialization for mixed boundary layers) and `--retention memory-only`. Mutually exclusive with `--sparse`.

### Constant-VRAM Sparse Offload (`shardiokv run --sparse`)

For long contexts that would otherwise exhaust GPU VRAM (32K–128K+ tokens), pass `--sparse`:

```bash
shardiokv run --sparse --sparse-ram-mib 512 --sparse-cross-layer-hints -- vllm serve Qwen/Qwen3-0.6B --max-model-len 40960
```

`shardiokv run --sparse` registers Shardio KV's vLLM attention plugin (`--attention-backend CUSTOM` via `vllm.general_plugins`), caps vLLM's internal KV pool to `--kv-cache-mib` (default `512 MiB`, accommodating both dense and hybrid Mamba/GDN states), keeps an optional L1-RAM-first compressed cold tier (`--sparse-ram-mib <N>`) before spilling full-attention cold KV blocks to `0600` packed NVMe segments (`Fp8E4m3` by default), keeps interleaved sliding-window layers in a rolling GPU window, and retrieves relevant cold blocks via batched `SparseQueryBlocksBatch` RPCs and 3-zone (`[sink | cold | recent]`) Triton GQA decode. Tunables: `--sparse-sink` (default `64`), `--sparse-recent` (default `512`), `--sparse-max-blocks` (default `48`), `--sparse-refresh` (default `8`), `--sparse-ram-mib` (default `0` = direct NVMe), `--sparse-cross-layer-hints`, and `--kv-cache-mib` (default `512`).

> **Tradeoffs:** Use default `shardiokv run` when your active context fits comfortably in VRAM, on models with NoPE (`layer_rope_theta=0` / `rope_type=none` / `no_rope_layer_interval`) full-attention layers such as `Muse-Glimmer-1.5` (where standard `SupportsHMA` caching achieves `3.54×` compression and exact recall; `--sparse` now refuses NoPE models by default unless `--sparse-allow-nope` / `SHARDIOKV_SPARSE_ALLOW_NOPE=1` is explicitly passed for experimentation), or on models with custom native sparse attention layers such as `Qwen4-35B-A3B` QSA. Use `--sparse` on dense or RoPE hybrid models when long-context KV cache would otherwise exhaust VRAM; initial prefill and decode are slower than in-VRAM full KV, and sparse retrieval may miss some needles compared to full attention.

*(Need explicit flags for an orchestrator or `systemd` service? Run `shardiokv run --dry-run -- vllm serve ...` to inspect the exact `--kv-transfer-config` JSON, or pass `--attach` to connect to an existing `shardiokv serve` daemon.)*

Key features:
- **Hybrid architectures (`Qwen3.5`, `Qwen4`, `Mamba`, `GDN`, `PLE`, `QSA`, `sink_len` SWA):** Full-attention layers use the configured codec; linear/recurrent/indexer layers automatically route to `Channel::RecurrentState` (lossless, batched over CUDA-pinned `memfd`); sliding-window groups with `sink_len` protect leading sink chunks under `SinkTailVerbatim` and fail closed on unaligned boundaries *(unit-tested; live `sink_len`-pinned SWA checkpoint qualification pending)*.
- **Per-request `cache_salt`:** Pass `cache_salt` directly or let `shardiokv proxy --salt-from-bearer` derive it from `Authorization: Bearer <token>`; chunks from different salts never collide and can be revoked synchronously via `shardiokv purge --salt <salt>` (add `--propagate` when using a multi-node peer pool).
- **Multi-rank tensor & pipeline parallelism (`TP >= 2`, `PP >= 2`):** Each worker keys chunks by `(tp_size, kv_rank, pp_size, pp_rank)` (failing fast if distributed rank resolution fails on a multi-rank worker rather than aliasing rank 0) and opens an isolated per-connection `memfd` pool. The vLLM V1 scheduler resolves PP stage layer ownership using vLLM's `get_pp_indices` (honoring `VLLM_PP_LAYER_PARTITION`), probes all `(tp_rank, pp_rank)` ranks across each stage's owned layers (and all SWA/recurrent/indexer groups simultaneously at the candidate boundary) in batched `BatchExists` RPCs, and reports failed `start_load_kv` transfers via `get_block_ids_with_load_errors()` on single-group models or `KVConnectorTransferResults.failed_recving` (async load) on multi-group hybrid models. *(Set `"kv_load_failure_policy": "recompute"` in vLLM's `--kv-transfer-config` if you want vLLM to recompute failed external loads instead of its default `"fail"` policy. Live two-host `TP=2` and `PP=2` GPU qualification passed on GB10 with `vLLM 0.35.0` and `Qwen/Qwen3-4B`; see [benchmarks.md](benchmarks.md).)*
- **`cumem` sleep/wake:** Automatically unregisters pools before sleep and re-registers on wake without losing cached chunks.
- Runnable script: [examples/vllm/start-vllm-with-shardiokv.sh](../../examples/vllm/start-vllm-with-shardiokv.sh).

---

## 2. SGLang (`1.0.1` Tested, Dynamic HiCache L3) — *Live-GPU Qualified*

Launch SGLang with one command (`shardiokv run` automatically injects `--enable-hierarchical-cache`, `--hicache-storage-backend dynamic`, and `--hicache-storage-backend-extra-config`):

```bash
shardiokv run --codec turboquant35 --l1-mib 4096 -- \
  python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B
```

*Caveat:* SGLang's current `HiCacheStorage` interface is deployment-scoped (per-request `cache_salt` awaits upstream SGLang support) and its built-in `batch_exists()` hook is rank-local. `ShardioHiCacheStorage` scopes chunk keys by `(tp_size, tp_rank, pp_size, pp_rank)` and exposes explicit `batch_exists_all_ranks()` and `locate()` helpers for multi-rank and multi-node callers *(CPU daemon E2E tested; live multi-GPU qualification pending)*. Runnable script: [examples/sglang/start-sglang-with-shardiokv.sh](../../examples/sglang/start-sglang-with-shardiokv.sh).

---

## 3. `llama.cpp` (`llama-server v1.2.0` Tested) — *Live-GPU Verified (Zero Python)*

Start `shardiokv serve`, start `llama-server` with `--slots --slot-save-path <dir>`, and put **`shardiokv proxy --engine llamacpp`** in front of it for transparent KV slot persistence across slot evictions and cold server restarts (no Python wheel required):

```bash
# Terminal 1
shardiokv serve --codec passthrough --l1-mib 4096

# Terminal 2
mkdir -p "$HOME/.local/state/shardiokv/llama-slots" && chmod 0700 "$HOME/.local/state/shardiokv/llama-slots"
llama-server -m model.gguf -ngl 99 -c 8192 -np 1 \
  --slots --slot-save-path "$HOME/.local/state/shardiokv/llama-slots" \
  --host 127.0.0.1 --port 8081

# Terminal 3 (pass --slots N if running llama-server -np N)
shardiokv proxy \
  --listen 127.0.0.1:8080 \
  --upstream http://127.0.0.1:8081 \
  --engine llamacpp \
  --model-id my-model-v1 \
  --slot-save-path "$HOME/.local/state/shardiokv/llama-slots" \
  --salt-from-bearer
```

Send standard OpenAI `/v1/chat/completions` requests to `http://127.0.0.1:8080`: `shardiokv proxy` sets `X-Shardio-Cache-Status` (`HIT` / `HIT-RESIDENT` / `MISS` / `BYPASS`), restores slots automatically after a cold `llama-server` restart, isolates cache keys by Bearer token, and exposes Prometheus metrics at `/shardiokv/metrics`. Use a distinct `--model-id` for each model or incompatible quantization.

You can also orchestrate slots directly via:
- **Python (`shardiokv_llamacpp.ShardioLlamaCppBridge.from_env()`):** programmatic save/restore/purge.
- **Zero-Python C++17 CLI (`shardiokv-llamacpp-slot`):** links `libshardiokv_client.so` directly.

Runnable example: [examples/llamacpp/slot_roundtrip.py](../../examples/llamacpp/slot_roundtrip.py).

---

## 4. `TensorFold` Native (`1.4.10+`) — *Preview (Daemon E2E Tested)*

TensorFold native persists prefix KV/recurrent prompt caches via `--prompt-cache-disk DIR --cache-salt-per-key`. `ShardioTensorFoldBridge` mirrors those snapshots into `shardiokv-daemon` L1 DRAM + L2 NVMe (lossless `RecurrentState`, atomic `0600` hydration, SHA-256 integrity verification, synchronous `purge_salt`) without modifying the `tensorfold-native` binary.

> **CUDA architecture note (verified live on `tensorfold-native 1.4.10`):** TensorFold's `--prompt-cache-disk` on CUDA targets hybrid/stateful model families (Nemotron, GLM-5.3, Qwen3.5/Qwen4 hybrids, Flash Next, Gemma 4, Dory, Spark2.5), not plain dense Qwen3 checkpoints.

Runnable example: [examples/tensorfold/prompt_cache_bridge.py](../../examples/tensorfold/prompt_cache_bridge.py).

---

## 5. NVIDIA `TensorRT-LLM` (`1.2+` PyTorch Backend) — *Preview (Daemon E2E Tested)*

`shardiokv_trtllm` implements TensorRT-LLM's `KvCacheConnectorScheduler` (`ShardioTrtLlmScheduler`) and `KvCacheConnectorWorker` (`ShardioTrtLlmWorker`) with zero compiled ABI dependency:
- Supports both Linux `memfd` pools and opt-in `v0.2` `CUDA IPC` pools (`use_cuda_ipc=True`, runtime `dlopen` with explicit D2H/H2D host transfers).
- Supports `TurboQuant35`, `TurboQuant25`, `Fp8E4m3`, `KvtcPerLayer`, and `Passthrough` plus per-request `cache_salt` isolation and `purge_salt`.

Runnable example: [examples/trtllm/trtllm_connector_example.py](../../examples/trtllm/trtllm_connector_example.py).

---

## 6. Apple Silicon `MLX` (`mlx-lm`) — *Preview (Daemon E2E Tested)*

`shardiokv_mlx.ShardioMlxCache` stores and restores `mlx-lm` prompt caches (`KVCache`, `RotatingKVCache`, `ArraysCache`) across sessions:
- Full-attention layers route to `Channel::AttentionKv` (compressed with `TurboQuant35`/`TurboQuant25`/`Fp8E4m3`/`KvtcPerLayer`).
- Hybrid SSM/linear-attention layers route to `Channel::RecurrentState` (enforced lossless).

Runnable example: [examples/mlx/mlx_cache_example.py](../../examples/mlx/mlx_cache_example.py).

---

## 7. C / C++ / Zig / Rust Custom Engines (`libshardiokv_client.so`)

Any native engine can link or `dlopen` `libshardiokv_client.so` using [include/shardiokv.h](../../include/shardiokv.h):
- `shardiokv_connect`, `shardiokv_close`
- `shardiokv_derive_blob_key`
- `shardiokv_exists`, `shardiokv_save_blob`, `shardiokv_load_blob`, `shardiokv_purge_salt`
