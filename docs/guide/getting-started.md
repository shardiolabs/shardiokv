# Quickstart

Serve one long prefix twice, confirm an external hit in `shardiokv status`, and restart only the inference engine to verify the cache survives. You need Linux (`x86_64` or `aarch64`, glibc `>= 2.35`) and a working vLLM or `llama.cpp` setup.

---

## 1. Install

### Native binary (required for all engines)

Installs `shardiokv`, `shardiokv-daemon` (compatibility alias), `libshardiokv_client.so`, `shardiokv.h`, and `shardiokv-llamacpp-slot` under `~/.local`. Leaves existing engines, weights, and drivers untouched.

```bash
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.9.1/install.sh \
  | sh -s -- --version v0.9.1
```

### Python connector wheel (vLLM & SGLang only; skip for `llama.cpp`)

Activate your engine's Python `>= 3.10` environment. The wheel has zero required dependencies and no compiled PyTorch extensions:

```bash
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.9.1/shardiokv-0.9.1-py3-none-any.whl
```

Run `shardiokv doctor` to verify the binary, CUDA runtime discovery, and Python connector imports. *(If `shardiokv serve` is not running yet, `doctor` reporting no active daemon is expected.)*

---

## 2. Walkthrough A: Verify External Caching & Engine Restart with vLLM

### Step 1 — Start the daemon and attach vLLM

```bash
# Terminal 1: start the long-lived cache daemon (auto-creates 0600 launch token)
shardiokv serve --l1-mib 4096 --codec turboquant35
```

```bash
# Terminal 2 (inside your vLLM Python venv): attach vLLM
shardiokv run --attach -- vllm serve Qwen/Qwen3-0.6B \
  --host 127.0.0.1 --port 8000 \
  --no-enable-prefix-caching
```

`--no-enable-prefix-caching` is for this verification only so vLLM loads from Shardio KV rather than answering from its own GPU prefix cache. Remove it in normal serving so GPU L1 handles hot hits first and Shardio KV catches evictions and restarts.

### Step 2 — Send the same prefix twice and check `shardiokv status`

```bash
DOC=$(seq -s ' ' 1 1500)
ask() {
  curl -s http://127.0.0.1:8000/v1/completions \
    -H 'content-type: application/json' \
    -d "{\"model\":\"Qwen/Qwen3-0.6B\",\"prompt\":\"$DOC\n$1\",\"max_tokens\":16}" >/dev/null
}
ask "First number?"
ask "Last number?"
shardiokv status
```

`Lookups` reports external hits and `Stored` reports raw vs. compressed bytes across L1 and L2.

### Step 3 — Restart only vLLM

Stop vLLM in Terminal 2 (leaving `shardiokv serve` running in Terminal 1), start vLLM again with the same `shardiokv run --attach -- ...` command, and repeat `ask "Last number?"`. The hit count in `shardiokv status` increments again because the prefix blocks stayed in `shardiokv serve`.

> If you run plain `shardiokv run -- ...` (without `--attach`), Shardio KV spawns a private ephemeral daemon on a per-process socket and removes it when the engine exits.

---

## 3. Walkthrough B: Zero-Python `llama.cpp` Persistence Across Restarts

Requires only the native `shardiokv` binary and an unmodified `llama-server` (`v1.2.0+`) under the same user account:

```bash
# Terminal 1: passthrough stores llama.cpp slot snapshots bit-exact
shardiokv serve --codec passthrough --l1-mib 4096
```

```bash
# Terminal 2: start llama-server with a private 0700 slot directory
mkdir -p "$HOME/.local/state/shardiokv/llama-slots" && chmod 0700 "$HOME/.local/state/shardiokv/llama-slots"
llama-server -m model.gguf -ngl 99 -c 8192 -np 1 \
  --slots --slot-save-path "$HOME/.local/state/shardiokv/llama-slots" \
  --host 127.0.0.1 --port 8081
```

```bash
# Terminal 3: start the transparent streaming proxy
shardiokv proxy \
  --listen 127.0.0.1:8080 \
  --upstream http://127.0.0.1:8081 \
  --engine llamacpp \
  --model-id my-model-v1 \
  --slot-save-path "$HOME/.local/state/shardiokv/llama-slots" \
  --salt-from-bearer
```

Verify cold-restart persistence (use non-streaming `"stream": false` so buffered save headers and `timings.cache_n` appear directly in the response):

1. Send a non-streaming `/v1/chat/completions` request to `http://127.0.0.1:8080` with `Authorization: Bearer tenant-a` and a long system message (`>= 128` bytes; ~1,500+ tokens recommended). Response headers show `X-Shardio-Cache-Status: MISS` and `X-Shardio-Cache-Saved: 1` (confirming the buffered save succeeded).
2. Kill and restart **only `llama-server`** in Terminal 2.
3. Repeat with a new user turn under the same system message and Bearer header (`"stream": false`). Response headers show **`X-Shardio-Cache-Status: HIT`** and the JSON response body shows `timings.cache_n > 0`.
4. Scrape Prometheus metrics at `http://127.0.0.1:8080/shardiokv/metrics`.

### `X-Shardio-Cache-Status` Headers

- **`MISS`**: Prefix not cached (`X-Shardio-Cache-Saved: 1` confirms the buffered slot save succeeded).
- **`HIT`**: Prefix restored from Shardio KV into `llama-server` before forwarding.
- **`HIT-RESIDENT`**: Prefix already resident in the assigned `llama-server` slot.
- **`BYPASS`**: Non-cacheable request or prefix shorter than `--min-prefix-chars` (default `128`).

> Use a distinct `--model-id` for each GGUF / quantization / context size. With `llama-server -np 4`, pass `--slots 4` to `shardiokv proxy`.

---

## 4. Mode Reference

| Goal | Command | Key Behavior & Limits |
|---|---|---|
| Ephemeral external cache (vLLM / SGLang) | `shardiokv run -- vllm serve ...` | Private daemon exits with engine; zero cross-restart persistence. |
| Persistent cache across engine & daemon restarts | `shardiokv serve --l2-dir /path/on/nvme --l2-durable` + `shardiokv run --attach -- ...` | Survives both engine restarts and graceful daemon `SIGTERM` restarts via BLAKE3-checksummed binary snapshot + WAL (`manifest.v2.bin` + `manifest.v2.wal`). Omit `--l2-durable` for ephemeral overflow-only L2. |
| Opt-in multi-node peer KV pool (private LAN/tunnel) | `shardiokv serve --peer-listen <ip:port> --peer <host:port> --peer-token-file <path>` | Shares compressed KV chunks across hosts over authenticated TCP (plaintext TCP — run on private VLAN/WireGuard/Tailscale/TLS tunnel) with `shardiokv purge --propagate`. Single-host daemons open zero network sockets by default. |
| Expand active GPU HBM KV capacity (`3.37×` `turboquant35` / `5.83×` `turboquant25`, vLLM) | `shardiokv run --inline-kv turboquant35 -- vllm serve ...` | Pure-Triton `CUSTOM` backend (`turboquant35` with CUDA Graphs ON; `turboquant25` tested with `--enforce-eager`); works alongside external prefix reuse and `--retention memory-only`. |
| Bounded-TTL RAM-only ZDR mode | `shardiokv run --retention memory-only --max-ttl-secs 1800 -- vllm serve ...` | Refuses L2 disk, peers, sparse, and unsalted writes; volatile-zeros L1 memory on eviction/expiry/shutdown. |
| Bounded active GPU KV on long contexts (vLLM only) | `shardiokv run --sparse --sparse-ram-mib 512 --l2-dir /path/on/nvme -- vllm serve ...` | Separate `CUSTOM` backend; **disables prefix caching** (no cross-request reuse); approximate retrieval with latency/recall tradeoffs. `--sparse-ram-mib` serves cold blocks from L1 RAM first before spilling `.sseg` files to `--l2-dir`. |
| Zero-Python `llama.cpp` slot persistence | `shardiokv serve --codec passthrough` + `shardiokv proxy --engine llamacpp` | Restores opaque slot snapshots across `llama-server` restarts. |
| Per-tenant `cache_salt` from API keys (vLLM) | `shardiokv proxy --engine vllm --salt-from-bearer` | Derives a BLAKE3 `cache_salt` from `Authorization: Bearer <key>` unless overridden by explicit salt headers or request body. Cache namespace isolation only — authenticate clients upstream. |

---

## Next Steps

- [Installation & systemd](install.md) — user/system `systemd` units, GHCR container, source builds.
- [Engine Integrations](engines.md) — SGLang HiCache L3, TensorFold, TensorRT-LLM, MLX, C-ABI, Keystone opt-in.
- [Codecs, CUDA IPC & Tuning](codecs-and-tuning.md) — `passthrough`, `fp8`, `turboquant35`, `turboquant25`, calibrated `kvtc`, CUDA IPC.
- [Security & Isolation](security-and-isolation.md) — peer UID, tokens, `cache_salt`, `--per-salt-mib`, `PURGE(Salt)`.
- [Benchmarks & Receipts](benchmarks.md) — full hardware receipts and sparse-mode misses.
