# Status: Add `--retention memory-only` ZDR mode with bounded TTL, salt enforcement, and dump/swap hardening — 2026-12-29 (branch `feat/memory-only-zdr`)

Adds a dedicated `RetentionMode::MemoryOnly` (`--retention memory-only`) mode across `shardiokv-core`, `shardiokv-ipc`, `shardiokv-daemon`, and `shardiokv_vllm` while keeping `RetentionMode::Zero` strictly forbidden:

- **No disk / no peers:** `--retention memory-only` unconditionally refuses `--l2-dir`, `--l2-durable`, `--l2-max-mib`, `--peer-listen`, `--peer`, `--peer-tls-*`, and `shardiokv run --sparse` (and is rejected with `--attach`).
- **Non-empty `cache_salt` enforced in depth:** `ChunkKey::derive`, `KvArena::insert`, `StartSave`, and sparse RPCs reject empty salts with `empty_salt_forbidden`; `HelloAck` reports `"retention": "memory_only"` and `"max_ttl_secs"`, and `ShardioKVConnector` bypasses external lookup and save when `cache_salt` is absent or empty.
- **Bounded TTL & memory zeroing:** Adds `--max-ttl-secs <60..=3600>` (default `1800` s under `memory-only`), enforced on lookup and via periodic 1 s sweeps (`KvArena::evict_expired`); L1 payload buffers volatile-zero on `Drop` under `MemoryOnly` and are purged on graceful shutdown.
- **Core-dump & swap hardening:** Applies `RLIMIT_CORE = 0`, `PR_SET_DUMPABLE = 0`, `MADV_DONTDUMP` on mapped `memfd` transfer pools (`shardiokv-ipc`), and checks `/proc/swaps` on Linux (attempting `mlockall(MCL_CURRENT | MCL_FUTURE)` when swap is active and failing closed unless `--allow-swap` is passed for non-production testing).
- **Verification (CPU / synthetic only — not live GPU qualification):** `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo test --workspace --locked`, and `python/tests/test_multi_engine_memory_only_zdr.py` (CLI negative checks, live `shardiokv serve --retention memory-only` handshake/salt refusal/TTL, and zero-torch connector bypass tests). Live GPU ZDR qualification remains queued separately.

# Release note: Security

- **Bounded-TTL memory-only ZDR mode (`--retention memory-only`).** Enforces RAM-only local caching (forbidding L2 disk and peer networking), non-empty `cache_salt`, configurable `--max-ttl-secs` (`60..=3600`, default `1800` s), volatile payload zeroing on drop/shutdown, `RLIMIT_CORE=0` / `PR_SET_DUMPABLE=0` / `MADV_DONTDUMP`, and swap protection (`mlockall` or startup refusal when swap is active).
