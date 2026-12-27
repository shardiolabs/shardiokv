# Engine Integrations

Shardio KV runs as a single external daemon (`shardiokv`) shared across engines. Every integration uses the same authenticated UDS control plane and enforces lossless storage on recurrent/SSM/sink channels.

The fastest way to integrate any engine is **`shardiokv run`** (auto-starts a managed daemon or `--attach`es to an existing one, runs preflight, injects exact KV flags, and cleans up on exit) and **`shardiokv proxy`** (injects non-reversible BLAKE3 `cache_salt` from `Authorization: Bearer <key>` and adds transparent `llama-server` KV slot persistence across restarts).

> **Linux socket path length note:** Linux caps Unix domain socket paths (`sun_path`) at 108 bytes. `shardiokv run` and `shardiokv serve` automatically place sockets under `$XDG_RUNTIME_DIR/shardiokv/` or `/tmp/skv-$UID-$PID/`.

---

## 1. vLLM (`0.35.0+`, V1 Engine) — *Live-GPU Qualified*

Install `shardiokv` into your vLLM venv, then launch with a single command:

```bash
shardiokv run --codec turboquant35 --l1-mib 4096 -- vllm serve Qwen/Qwen3-1.7B
```

Add `shardiokv proxy` in front of vLLM to automatically isolate tenants by API key (`Authorization: Bearer <token>`):

```bash
shardiokv proxy --listen 127.0.0.1:8080 --upstream http://127.0.0.1:8000 --engine vllm --salt-from-bearer
```

*(Need explicit flags for an orchestrator or `systemd` service? Run `shardiokv run --dry-run -- vllm serve ...` to inspect the exact `--kv-transfer-config` JSON, or pass `--attach` to connect to an existing `shardiokv serve` daemon.)*

Key features:
- **Hybrid architectures (`Qwen3.5`, `Qwen4`, `Mamba`, `GDN`, `PLE`, `QSA`):** Full-attention layers use the configured codec; linear/recurrent/indexer layers automatically route to `Channel::RecurrentState` (lossless).
- **Per-request `cache_salt`:** Pass `cache_salt` directly or let `shardiokv proxy --salt-from-bearer` derive it from `Authorization: Bearer <token>`; chunks from different salts never collide and can be revoked synchronously via `shardiokv purge --salt <salt>`.
- **`cumem` sleep/wake:** Automatically unregisters pools before sleep and re-registers on wake without losing cached chunks.
- Runnable script: [examples/vllm/start-vllm-with-shardiokv.sh](../../examples/vllm/start-vllm-with-shardiokv.sh).

---

## 2. SGLang (`1.0.1+`, Dynamic HiCache L3) — *Live-GPU Qualified*

Launch SGLang with one command (`shardiokv run` automatically injects `--enable-hierarchical-cache`, `--hicache-storage-backend dynamic`, and `--hicache-storage-backend-extra-config`):

```bash
shardiokv run --codec turboquant35 --l1-mib 4096 -- \
  python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B
```

*Caveat:* SGLang's current `HiCacheStorage` interface is deployment-scoped (per-request `cache_salt` awaits upstream SGLang support). Runnable script: [examples/sglang/start-sglang-with-shardiokv.sh](../../examples/sglang/start-sglang-with-shardiokv.sh).

---

## 3. `llama.cpp` (`llama-server v1.2.0+`) — *Live-GPU Verified*

Start `llama-server` with `--slots --slot-save-path <dir>` (or `shardiokv run -- llama-server -m model.gguf`), then put **`shardiokv proxy --engine llamacpp`** in front of it for completely transparent KV slot persistence across slot evictions and cold server restarts:

```bash
shardiokv serve --codec passthrough --l1-mib 4096 &
llama-server -m model.gguf -ngl 99 -c 8192 --slots --slot-save-path /tmp/llama-slots --port 8081 &
shardiokv proxy \
  --listen 127.0.0.1:8080 \
  --upstream http://127.0.0.1:8081 \
  --engine llamacpp \
  --slot-save-path /tmp/llama-slots \
  --salt-from-bearer
```

Send standard OpenAI `/v1/chat/completions` requests to `http://127.0.0.1:8080`: `shardiokv proxy` inspects `X-Shardio-Cache-Status` (`HIT` / `MISS`), restores slots automatically on restart, and isolates tenants cryptographically by Bearer token.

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
- Supports both Linux `memfd` pools and `v0.2` zero-copy `CUDA IPC` pools (`use_cuda_ipc=True`).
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
