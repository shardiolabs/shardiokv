# Engine Integrations

Shardio KV runs as a single external daemon (`shardiokv-daemon`) shared across engines. Every integration uses the same authenticated UDS control plane and enforces lossless storage on recurrent/SSM/sink channels.

> **Linux socket path length note:** Linux caps Unix domain socket paths (`sun_path`) at 108 bytes. Place `--socket` under `/run/user/$UID/shardiokv/shardiokv.sock` or `/run/shardiokv/shardiokv.sock` rather than deeply nested directories.

---

## 1. vLLM (`0.35.0+`, V1 Engine) — *Live-GPU Qualified*

Install `shardiokv` into your vLLM venv, start `shardiokv-daemon`, and pass `--kv-transfer-config`:

```bash
vllm serve Qwen/Qwen3-1.7B \
  --kv-transfer-config '{
    "kv_connector": "ShardioKVConnector",
    "kv_connector_module_path": "shardiokv_vllm.connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "socket_path": "/run/user/1000/shardiokv/shardiokv.sock",
      "token_file": "/run/user/1000/shardiokv/launch.token",
      "codec": "TurboQuant35",
      "chunk_blocks": 4
    }
  }'
```

Key features:
- **Hybrid architectures (`Qwen3.5`, `Qwen4`, `Mamba`, `GDN`, `PLE`, `QSA`):** Full-attention layers use the configured codec; linear/recurrent/indexer layers automatically route to `Channel::RecurrentState` (lossless).
- **Per-request `cache_salt`:** Pass `cache_salt` in OpenAI requests; chunks from different salts never collide and can be revoked synchronously via `purge_salt`.
- **`cumem` sleep/wake:** Automatically unregisters pools before sleep and re-registers on wake without losing cached chunks.
- Runnable script: [examples/vllm/start-vllm-with-shardiokv.sh](../../examples/vllm/start-vllm-with-shardiokv.sh).

---

## 2. SGLang (`1.0.1+`, Dynamic HiCache L3) — *Live-GPU Qualified*

Start SGLang with `--enable-hierarchical-cache` and `--hicache-storage-backend dynamic`:

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-1.7B \
  --enable-hierarchical-cache \
  --hicache-storage-backend dynamic \
  --hicache-storage-backend-extra-config '{
    "backend_name": "shardiokv",
    "module_path": "shardiokv_sglang.hicache",
    "class_name": "ShardioHiCacheStorage",
    "socket_path": "/run/user/1000/shardiokv/shardiokv.sock",
    "token_file": "/run/user/1000/shardiokv/launch.token",
    "codec": "TurboQuant35"
  }'
```

*Caveat:* SGLang's current `HiCacheStorage` interface is deployment-scoped (per-request `cache_salt` awaits upstream SGLang support). Runnable script: [examples/sglang/start-sglang-with-shardiokv.sh](../../examples/sglang/start-sglang-with-shardiokv.sh).

---

## 3. `llama.cpp` (`llama-server v1.2.0+`) — *Live-GPU Verified*

Start `llama-server` with `--slots --slot-save-path <dir>` and bridge slot snapshots into `shardiokv-daemon` using either:
- **Python orchestrator (`shardiokv_llamacpp.ShardioLlamaCppBridge`):** Calls `POST /slots/{id}?action=save|restore`, stores the snapshot losslessly in `shardiokv-daemon` L1+L2 under `Channel::RecurrentState` with `cache_salt` isolation, and deletes the temporary disk file immediately.
- **Zero-Python C++17 CLI (`shardiokv-llamacpp-slot`):** Links `libshardiokv_client.so` directly:
  ```bash
  shardiokv-llamacpp-slot save    /run/shardiokv/shardiokv.sock launch.token my-gguf tenant-a prefix-1 /tmp/slot0.bin
  shardiokv-llamacpp-slot restore /run/shardiokv/shardiokv.sock launch.token my-gguf tenant-a prefix-1 /tmp/slot0.bin
  shardiokv-llamacpp-slot purge   /run/shardiokv/shardiokv.sock launch.token tenant-a
  ```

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
