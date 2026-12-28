# Getting Started with Shardio KV

This guide walks you through what Shardio KV does, how to pick the right mode, and how to verify it live with **vLLM** or **llama.cpp** (no Python required for `llama.cpp`).

---

## What Problem Does Shardio KV Solve?

When a language model reads a long prompt — a 50-page document, a codebase, or a multi-turn conversation — it computes an internal record of those tokens called the **KV cache**.

- On a GPU, KV cache competes directly with model weights for VRAM.
- When the engine evicts an older conversation or restarts, that work is lost and the model has to re-read the entire prompt from scratch.

**Shardio KV** moves reusable KV cache outside your inference engine into a standalone local Rust service (`shardiokv`). It stores cached prompt blocks in system RAM, optionally compresses them (`2×–19×` depending on codec) and spills older entries to disk, and serves them back to your engine on demand.

---

## 1. Install

### Native binary (required for all engines)

Installs `shardiokv`, `shardiokv-daemon` (compatibility alias), `libshardiokv_client.so`, `shardiokv.h`, and `shardiokv-llamacpp-slot` under `~/.local`. Your engines, models, and GPU drivers are untouched.

```bash
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.4.0/install.sh \
  | sh -s -- --version v0.4.0
```

### Python connector wheel (required for vLLM & SGLang; skip for `llama.cpp` proxy)

Activate the Python `>= 3.10` environment that runs your engine:

```bash
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.4.0/shardiokv-0.4.0-py3-none-any.whl
```

Run `shardiokv doctor` to check your binary, CUDA runtime libraries, and Python connector imports. *(If you have not started `shardiokv serve` yet, `doctor` reporting that the daemon is not running is expected.)*

---

## 2. Pick Your Mode

| Goal | Command | Notes |
|---|---|---|
| Quick single-command trial with vLLM or SGLang | `shardiokv run -- vllm serve ...` | Starts a private temporary daemon; exits cleanly when the engine exits. |
| Flat-VRAM long-context serving with vLLM | `shardiokv run --sparse -- vllm serve ...` | Keeps active GPU KV memory constant as context grows by spilling cold blocks to NVMe and retrieving relevant blocks on demand. |
| Keep cache across engine restarts & inspect `shardiokv status` | `shardiokv serve` + `shardiokv run --attach -- ...` | Plain `shardiokv status` / `doctor` talk to the default `shardiokv serve` socket automatically. |
| Transparent `llama.cpp` KV persistence across restarts (zero Python) | `shardiokv serve` + `shardiokv proxy --engine llamacpp` | Saves and restores `llama-server` slots automatically behind an OpenAI-compatible HTTP endpoint. |
| Multi-tenant `cache_salt` from API keys in front of vLLM | `shardiokv proxy --engine vllm --salt-from-bearer` | Derives a non-reversible BLAKE3 `cache_salt` from `Authorization: Bearer <key>`. *(Cache isolation only — not client authentication.)* |

---

## 3. Walkthrough A: Verify External Caching with vLLM

To inspect live storage and hit counters with `shardiokv status`, run `shardiokv serve` in Terminal 1 and attach vLLM in Terminal 2:

```bash
# Terminal 1: start the long-lived cache service (uses default socket & auto-creates 0600 token)
shardiokv serve --l1-mib 4096 --codec turboquant35
```

```bash
# Terminal 2 (inside your vLLM Python environment): attach vLLM with zero JSON flags
shardiokv run --attach -- vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000
```

```bash
# Terminal 3: check health and live metrics
shardiokv doctor
shardiokv status
```

Send two `/v1/chat/completions` requests to `http://127.0.0.1:8000/v1/chat/completions` that share the same long system prompt (~1,500+ tokens) and ask different final questions, then run `shardiokv status` again and inspect `Stored` (raw vs. compressed bytes) and `Lookups`.

> **Note:** An external `Lookups` hit only fires when vLLM needs to retrieve blocks from Shardio KV rather than its own on-GPU prefix cache. To force external retrieval during a quick test, start vLLM with `--no-enable-prefix-caching`.
>
> If you used managed `shardiokv run -- ...` (without `--attach`), `shardiokv run` creates a private per-process socket and prints its path on startup; pass `--socket` and `--token-file` to `shardiokv status` to inspect that temporary daemon.

---

## 4. Walkthrough B: Try `llama.cpp` Without Python

This walkthrough requires only the native `shardiokv` binary and an unmodified `llama-server` (`v1.2.0+`), running under the same user account in three terminals. Replace `model.gguf` with your local GGUF path.

```bash
# Terminal 1: start the cache service (passthrough stores llama.cpp slots bit-exact)
shardiokv serve --codec passthrough --l1-mib 4096
```

```bash
# Terminal 2: start llama-server with slots enabled in a private 0700 directory
mkdir -p "$HOME/.local/state/shardiokv/llama-slots" && chmod 0700 "$HOME/.local/state/shardiokv/llama-slots"
llama-server -m model.gguf -ngl 99 -c 8192 -np 1 \
  --slots --slot-save-path "$HOME/.local/state/shardiokv/llama-slots" \
  --host 127.0.0.1 --port 8081
```

```bash
# Terminal 3: start the transparent streaming proxy in front of llama-server
shardiokv proxy \
  --listen 127.0.0.1:8080 \
  --upstream http://127.0.0.1:8081 \
  --engine llamacpp \
  --model-id my-model-v1 \
  --slot-save-path "$HOME/.local/state/shardiokv/llama-slots" \
  --salt-from-bearer
```

Now test persistence across a **full cold server restart**:

1. Point your OpenAI client at `http://127.0.0.1:8080/v1/chat/completions` with header `Authorization: Bearer tenant-a` and a long system message (`>= 128` bytes; ~1,500+ tokens recommended) plus Question 1. The response includes `X-Shardio-Cache-Status: MISS` and `X-Shardio-Cache-Saved: 1`.
2. Stop and restart **only `llama-server`** in Terminal 2 (leaving `shardiokv serve` and `shardiokv proxy` running).
3. Send Question 2 with the same system message and `Authorization: Bearer tenant-a`. Look for **`X-Shardio-Cache-Status: HIT`** in the response headers and `timings.cache_n > 0` in the response body.
4. Inspect live Prometheus metrics at `http://127.0.0.1:8080/shardiokv/metrics`.

### Understanding `X-Shardio-Cache-Status`

- **`MISS`**: Prefix was not cached in Shardio KV; the proxy saved the resulting slot snapshot after the response.
- **`HIT`**: Prefix was restored from Shardio KV into `llama-server` before forwarding the request.
- **`HIT-RESIDENT`**: Prefix was already warm in the assigned `llama-server` slot (zero restore overhead).
- **`BYPASS`**: Request was not a cacheable completion or its prefix was shorter than `--min-prefix-chars` (default `128`).

> **Important:** Use a distinct `--model-id` for each model file or incompatible quantization/context setup. If you run `llama-server -np 4`, pass `--slots 4` to `shardiokv proxy` so the proxy manages all four slots via LRU.

---

## Next Steps

- [Installation & systemd](install.md) — run `shardiokv serve` as a background user or system service.
- [Engine Integrations](engines.md) — SGLang, TensorFold, TensorRT-LLM, MLX, and C-ABI details.
- [Codecs, CUDA IPC & Tuning](codecs-and-tuning.md) — pick between `passthrough`, `fp8`, `turboquant35`, `turboquant25`, and calibrated `kvtc`.
- [Benchmarks & Receipts](benchmarks.md) — live GPU numbers and sparse-offload tradeoffs.
