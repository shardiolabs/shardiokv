# Shardio KV v0.7.0

Built-in pure-Rust `rustls` TLS and mutual TLS (mTLS) for multi-node peer pools, lower cold-save and warm-load data-plane latency with negotiated hex wire keys, a chat-verified apples-to-apples `LMCache 0.6.0rc2 MP` comparison, and a fail-closed `--sparse` NoPE architecture guard — keeping `~3–4 MiB` daemon boot RSS and zero compiled PyTorch extensions.

## Highlights

- **Built-in TLS and mutual TLS (mTLS) for `--peer-listen` / `--peer` (`rustls`, `ring` provider):**
  - Encrypt and mutually authenticate multi-node peer pools with `--peer-tls-cert`, `--peer-tls-key` (exact `0600` or `0400`), `--peer-tls-ca`, and optional `--peer-tls-server-name` on `shardiokv serve` and `shardiokv run` (rejected with exit 2 under `shardiokv run --attach`).
  - Zero plaintext downgrade on TLS/mTLS listeners while retaining constant-time shared-token authentication inside the TLS tunnel.
  - Enforces single-descriptor `O_NOFOLLOW | O_NONBLOCK` bounded PEM reads, exact `0o7777`-masked key permissions (`0600`/`0400`), pre-bind startup validation (leaving no stale Unix socket on failure), and per-operation absolute wall-clock deadlines (`DeadlineTcpStream`) across handshakes, reads, and writes. Omitting `--peer-tls-*` preserves existing private-LAN plaintext behavior.
- **Faster cold-save and warm-load data plane with negotiated hex wire keys:**
  - Deferred `payload_blake3` hashing in `KvArena` until L2 NVMe spillover (`Option<[u8; 32]>`), switched arena LRU tracking to an O(1) intrusive `LruQueue`, tuned Linux glibc `M_MMAP_THRESHOLD = 4 MiB`, and switched `Fp8E4m3RustCodec::encode` to pre-allocated slice writes.
  - Negotiated compact 64-char hex wire keys via `HelloAck.hex_keys` (automatic fallback for older daemons) with batched SHA-256 base-state reuse (`derive_chunk_keys_hex_batch`), upgraded vLLM staging to `4 × 32 MiB` banks with hoisted save indices (`_save_plans`), skipped redundant `start_load_kv` drains on pure-save steps, replaced end-of-load full-device `torch.cuda.synchronize()` with per-bank CUDA load events, preserved full `wait_for_save()` submission draining for synchronous `Purge`, closed UDS sockets on RPC framing/timeout errors, and wired `ShardioKVConnector.shutdown()`.
- **Fail-closed `--sparse` NoPE architecture guard & `60 s` HiSparse UDS timeout:**
  - `shardiokv run --sparse` detects NoPE full-attention architectures (such as `Muse-Glimmer-1.5` or iRoPE/Llama-4 configs) before GPU/memfd allocation and refuses launch with an actionable message pointing to standard `shardiokv run` (`SupportsHMA`), unless explicitly overridden with `--sparse-allow-nope` (`SHARDIOKV_SPARSE_ALLOW_NOPE=1`).
  - Raised `ShardioSparseOffloadClient` UDS timeout to `60.0 s` (above `sparse_prefetch_wait`'s `30 s` budget).

## Verification

### Live GPU Verification (`16 GiB discrete GPU (RTX 4090 Mobile)`, `vLLM 0.36.0`)

- **Apples-to-apples vs. `LMCache 0.6.0rc2 MP` (`Qwen/Qwen3-0.6B`, `7,962` tokens, `/v1/chat/completions`, `enable_thinking=false`):**
  - Exact needle containment on all recorded turns (`3/3` Stock without restart; `4/4` including post-engine-restart for LMCache MP and all three Shardio KV codecs; `TurboQuant35` embedded the exact needle inside a short sentence on Turn 2 and post-engine-restart).
  - **Stock vLLM `0.36.0`:** `0.300 s` cold (`0.250 s` cross-tenant cold), `0.252 s` Turn 2 / `0.251 s` Turn 1.
  - **`LMCache 0.6.0rc2 MP` (`--l1-size-gb 4`, `--chunk-size 256`):** `2,484.2 MiB` (`2.43 GiB`) boot RSS, `4,986.1 MiB` (`4.87 GiB`) 4×8K RSS, `0.313 s` cold (`0.255 s` cross-tenant cold), **`0.152 s`** Turn 2 / `0.156 s` Turn 1, `0.297 s` post-engine-restart.
  - **Shardio KV `Fp8E4m3` (`--l1-mib 4096`, `chunk_blocks=4`):** **`3.89 MiB`** boot RSS (`639×` less), **`2,473.2 MiB`** (`2.42 GiB`) 4×8K RSS (`2.02×` less), `0.339 s` cold (`0.291 s` cross-tenant cold), **`0.160 s`** Turn 2 / `0.168 s` Turn 1 (`1.58×` vs stock), **`0.182 s`** post-engine-restart (**`1.64×`** faster than LMCache), `1.91×` compressed (`1,736` hits, `decode p50 = 1.11 ms`).
  - **Shardio KV `Passthrough` (`--l1-mib 4096`, `chunk_blocks=4`):** `3.83 MiB` boot / `3,604.2 MiB` (`3.52 GiB`) 4×8K RSS, `0.364 s` cold / `0.224 s` Turn 2 / **`0.161 s`** Turn 1 / **`0.191 s`** post-engine-restart (`1,736` hits, `decode p50 = 0.63 ms`).
  - **Shardio KV `TurboQuant35` (`--l1-mib 4096`, `chunk_blocks=4`):** `3.83 MiB` boot / **`1,288.0 MiB`** (`1.26 GiB`) 4×8K RSS (`3.87×` less than LMCache, `3.86×` compressed), `0.404 s` cold / `0.423 s` Turn 2 / `0.370 s` Turn 1 / `0.438 s` post-engine-restart (`1,736` hits, `decode p50 = 5.75 ms`).
  - Receipt: `bench/e2e_before_after/results/rtx4090-shardiokv-vs-lmcache-060rc2-chat.json`.

### CPU & Synthetic Verification (Not Live GPU Qualification)

- Built-in peer TLS/mTLS (`#16`) and the `--sparse` NoPE guard / `60 s` HiSparse UDS timeout (`#15`) are verified by Rust and zero-dependency Python unit/E2E suites (`multinode_peer_mtls_and_negative_security_guards`, `tls_pem_and_host_extraction_validation`, `tls_absolute_deadlines_bound_fragmented_handshake_records_and_blocked_writes`, `test_multi_engine_sparse_guard.py`), `scripts/check-release-docs.sh`, and local PyPI wheel/sdist build + `twine check` + clean-venv smoke testing.

## Install (`v0.7.0`)

```bash
# Native binary, C-ABI library, and llama.cpp slot CLI (~/.local)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.7.0/install.sh \
  | sh -s -- --version v0.7.0

# Pure-Python engine connector wheel (vLLM / SGLang venvs; skip for llama.cpp)
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.7.0/shardiokv-0.7.0-py3-none-any.whl
```

Container image (multi-arch `linux/amd64` + `linux/arm64`):

```bash
docker pull ghcr.io/shardiolabs/shardiokv:v0.7.0
```
