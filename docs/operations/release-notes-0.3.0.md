# Shardio KV v0.3.0

Zero-boilerplate engine integration: **`shardiokv run`**, **`shardiokv proxy`**, **`shardiokv doctor`**, and **`from_env()`** across all Python connectors.

## Highlights

- **One-Command Engine Launcher (`shardiokv run`)**
  - Launch any supported engine with zero hand-written JSON flags:
    ```bash
    shardiokv run --codec turboquant35 --l1-mib 4096 -- vllm serve Qwen/Qwen3-8B
    shardiokv run --codec turboquant35 --l1-mib 4096 -- python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B
    shardiokv run --dry-run -- vllm serve Qwen/Qwen3-8B
    ```
  - Auto-starts an ephemeral managed `ShardioKvServer` (or `--attach`es to an existing daemon), detects `vllm`, `sglang`, `llama-server`, `tensorfold-native`, or generic commands, runs a fail-fast Python connector preflight check, exports `SHARDIOKV_*` environment variables, and tears down both child and daemon cleanly on `SIGTERM`/`SIGINT` with zero orphans.
- **Streaming Reverse Proxy (`shardiokv proxy`)**
  - **`--salt-from-bearer`**: derives a non-reversible 32-hex BLAKE3 `cache_salt` from `Authorization: Bearer <token>` (or respects explicit `X-Shardio-Cache-Salt`) and injects it into `/v1/chat/completions` & `/v1/completions` for vLLM/SGLang/generic engines without ever leaking raw API keys.
  - **`--engine llamacpp --slot-save-path <dir>`**: transparent automatic `llama-server` KV slot persistence into `shardiokv` over UDS + `memfd` — prefixes survive slot eviction and full cold `llama-server` restarts with zero client-side `/slots/{id}` calls.
- **Diagnostics (`shardiokv doctor [--json]`)**
  - Checks daemon health, runtime `dlopen` availability of `libcuda.so.1` / `libcudart.so` / `libcublas.so`, detected engine binaries on `PATH`, and installed `shardiokv_*` Python packages.
- **`from_env()` Connectors**
  - Added `.from_env()` constructors on `ShardioTrtLlmConfig`, `ShardioLlamaCppBridge`, `ShardioTensorFoldBridge`, and `ShardioMlxCache`.

## Live RTX 4090 Verification

- **`shardiokv run` + `vLLM 0.36.0` (`Qwen3-0.6B`, `TurboQuant35`) + `shardiokv proxy --salt-from-bearer`**: zero `--kv-transfer-config` typed by hand, `205.52 MB → 70.65 MB` (`2.91×`), `196` lookup hits, exact passkey recall, clean `SIGTERM` exit (`code=0`, `0` orphans, ephemeral socket removed).
- **`shardiokv proxy --engine llamacpp --salt-from-bearer` + unmodified `llama-server v1.2.0` (`Qwen3-0.6B-Q8_0.gguf`)**: cold turn (`MISS`, `prompt_ms = 77.9 ms`) → full cold `llama-server` kill & restart → warm turn transparently restored **`1,937` tokens** (`X-Shardio-Cache-Status: HIT`, `prompt_ms = 26.6 ms`, **2.93× faster prompt eval**, exact passkey recall), plus verified cross-tenant Bearer isolation (`tenant-beta` → `MISS`, `cache_n = 0`).

## Install

```bash
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.3.0/install.sh | sh
pip install https://github.com/shardiolabs/shardiokv/releases/download/v0.3.0/shardiokv-0.3.0-py3-none-any.whl
```

Container image:

```bash
docker pull ghcr.io/shardiolabs/shardiokv:v0.3.0
```
