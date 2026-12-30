# Shardio KV v0.8.0

Bounded-TTL RAM-only zero-data-retention mode (`--retention memory-only`) with mandatory per-tenant `cache_salt` isolation, volatile memory zeroing on eviction/expiry/shutdown, and Linux core-dump and swap hardening — keeping `--retention zero` strictly forbidden, `~3–4 MiB` daemon boot RSS, and zero compiled PyTorch extensions.

## Remarks

- **New behavior:** `shardiokv serve --retention memory-only` (and `shardiokv run --retention memory-only`) enables ephemeral, RAM-only local L1 prefix caching for zero-data-retention environments where disk persistence, peer sharing, sparse disk offload, and unsalted cross-tenant caching are forbidden.
- **Fail-closed swap check:** Under `--retention memory-only` on Linux, if host swap is active (`/proc/swaps`) and `RLIMIT_MEMLOCK` is too low to lock the L1 arena + 64 MiB headroom (`mlockall`), startup fails closed unless `--allow-swap` is passed explicitly for non-production testing.
- **Qualification scope:** `--retention memory-only` has been verified with Rust and Python CPU/synthetic unit and daemon E2E suites only; it is **not** yet live-GPU qualified. Existing `v0.6.0`–`v0.7.0` standard external KV caching live-GPU measurements remain unchanged.

## Highlights

- **Bounded-TTL memory-only ZDR mode (`--retention memory-only`, `#18`):**
  - **No disk, no peers, no sparse, no file-backed engines:** Unconditionally refuses `--l2-dir`, `--l2-durable`, `--l2-max-mib`, `--peer-listen`, `--peer`, `--peer-tls-*`, all sparse RPCs (`sparse_forbidden`), `shardiokv run --sparse`, file-backed engines (`llama.cpp`, `TensorFold`, `--slot-save-path`, `--prompt-cache-disk`, enforced before `--dry-run`), `--attach` with retention flags, and `shardiokv proxy --engine llamacpp` against a `memory-only` daemon.
  - **Non-empty `cache_salt` enforced in depth:** `ChunkKey::derive` (`KeyError::EmptySaltForbidden`) and `KvArena::insert` (`ArenaError::EmptySaltForbidden`) reject empty salts in Rust, while the daemon wire handlers (`StartSave` and `StartLoad`) return `"empty_salt_forbidden"` (with `StartLoad` additionally verifying stored `salt_hash` parity and returning `"salt_mismatch"`). `HelloAck` advertises `"retention": "memory_only"` and `"max_ttl_secs"`, and `ShardioKVConnector` bypasses external lookup and save when `cache_salt` is absent or empty.
  - **Bounded TTL & volatile memory zeroing:** Added `--max-ttl-secs <60..=3600>` (default `1800` s under `memory-only`), enforced on lookup and by a dedicated sweeper thread (`KvArena::evict_expired`); stored L1 payloads and RAII-guarded temporary `StartSave`/`StartLoad` gather/encode/decode buffers volatile-zero on drop under `MemoryOnly` (including batch and early-return error paths), and the arena is purged on graceful shutdown.
  - **Core-dump & swap hardening:** Applies `RLIMIT_CORE = 0`, `PR_SET_DUMPABLE = 0`, and `MADV_DONTDUMP` on daemon-mapped `memfd` transfer pools (`shardiokv-ipc`), and checks `RLIMIT_MEMLOCK` + `/proc/swaps` on Linux (`mlockall(MCL_CURRENT | MCL_FUTURE)` when allowed, or fail-closed startup refusal when swap is active unless `--allow-swap` is explicitly passed).

## Verification

### CPU & Synthetic Verification (Not Live GPU Qualification)

- `--retention memory-only` (`#18`) is verified by Rust and zero-dependency Python unit/E2E suites (`cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo test --workspace --locked`, `python/tests/test_multi_engine_memory_only_zdr.py`), `scripts/check-release-docs.sh`, `scripts/verify-packaging.sh` (with `SHARDIOKV_VERIFY_STRICT=1`), and clean-venv wheel + `twine check` smoke tests. Live GPU ZDR qualification remains queued separately.

## Install (`v0.8.0`)

```bash
# Native binary, C-ABI library, and llama.cpp slot CLI (~/.local)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.8.0/install.sh \
  | sh -s -- --version v0.8.0

# Pure-Python engine connector wheel (vLLM / SGLang venvs; skip for llama.cpp)
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.8.0/shardiokv-0.8.0-py3-none-any.whl
```

Container image (multi-arch `linux/amd64` + `linux/arm64`):

```bash
docker pull ghcr.io/shardiolabs/shardiokv:v0.8.0
```
