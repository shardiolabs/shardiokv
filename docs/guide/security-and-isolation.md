# Security & Multi-Tenant Isolation

Shardio KV is designed for local workstations, prosumer GPU servers, and orchestrated multi-tenant hosts (including [Keystone](https://github.com/shardiolabs/keystone)) where different users, API keys, or deployments share one host.

---

## 1. Local Control-Plane Authentication

- **No network listener by default:** Single-host `shardiokv` daemons bind **only** a local Unix Domain Socket (`AF_UNIX`) and open zero TCP/UDP ports. Multi-node peer serving is strictly opt-in via `--peer-listen <ip:port>` and enforces constant-time shared-token authentication (`--peer-token-file`, owner-only `0600`/`0400`, >= 32 non-whitespace ASCII chars), aggregate key/byte caps (`4096` keys / `256 MiB` per batch), connection caps, and absolute fail-open deadlines (`--peer-timeout-ms`).
- **Built-in Peer TLS / mTLS (`rustls` + `ring`):** Pass `--peer-tls-cert <pem>`, `--peer-tls-key <pem>` (strictly validated as a non-symlink owner-only `0600`/`0400` file), `--peer-tls-ca <pem>`, and optionally `--peer-tls-server-name <name>` to encrypt and mutually authenticate peer connections with zero plaintext downgrade while retaining constant-time shared-token auth inside the TLS tunnel. When `--peer-tls-*` flags are omitted, peer links use plaintext TCP and should only be exposed on loopback, an isolated private VLAN, WireGuard/Tailscale, or an external TLS tunnel.
- **Directory & socket permissions:** Run with `UMask=0077` inside an owner-only `0700` directory; the daemon creates its socket `0600` and verifies `SO_PEERCRED` UID matching.
- **Per-launch secret token (`--token-file`):** Tokens are read from a `0600` file, **never** passed on `argv` (avoiding `/proc/<pid>/cmdline` leaks), and verified in constant time during `HELLO`.
- **Bounded handshakes & connections:** Idle/unauthenticated clients time out promptly; connection counts, frame sizes, and in-flight op trackers are strictly bounded.
- **Memory safety (`SIGBUS` protection):** Every `SCM_RIGHTS` `memfd` is received with `MSG_CMSG_CLOEXEC` and validated via `fstat` against the declared `byte_len` before `mmap`.

---

## 2. Cryptographic Key Scoping (`cache_salt`)

Every stored chunk is keyed by a canonical 32-byte BLAKE3 digest committing to:
1. `model_digest` (model weights identity)
2. `layout_digest` (engine kind, dtype, `head_dim`, `n_kv_heads`, `tp_size`, `kv_rank`)
3. `channel_kind` (`AttentionKv`, `RecurrentState`, `SinkOrTail`)
4. `codec_id` and `calib_digest`
5. Full token prefix chain (order-sensitive)
6. `cache_salt` (up to 1024 arbitrary bytes—e.g. per-API-key or per-tenant secret)

Because `cache_salt` is bound into both the key hash and the daemon's quota/eviction index:
- Two tenants sending identical prompts **never** share KV cache entries.
- Setting `--per-salt-mib` enforces a synchronous hard memory cap per salt.
- Revoking a user or API key calls `PurgeScope::Salt(salt)` (`shardiokv purge --salt <salt>`) to synchronously delete every local L1 and L2 entry belonging to that salt (surfacing any disk unlink or durable-manifest write errors instead of silently ignoring them) and advance the daemon's purge generation fence; add `--propagate` in a full-mesh multi-node peer pool to fan out the purge with cluster-wide promotion-suppression fences and report any unreachable `failed_peers` with a non-zero exit code.
- Durable L2 (`--l2-durable`) enforces a real non-symlink `0700` directory, `O_NOFOLLOW` reads, `O_CREAT|O_EXCL|O_NOFOLLOW` `0600` temp writes with `sync_data` + parent-directory `fsync`, BLAKE3-checksummed binary snapshot (`manifest.v2.bin`) + append-only WAL (`manifest.v2.wal`) failing closed on corrupt snapshots instead of wiping `.skv` files, BLAKE3 verification on every L2 read, and unconditional rejection under `--retention zero`.
- Unloading a model calls `PurgeScope::Model(model_digest)`.

---

## 3. Retention Modes (`--retention zero` and `--retention memory-only`)

When compliance or host policy restricts how prompt-derived KV state may be retained:

- **Strict zero retention (`--retention zero`):** `shardiokv-core` refuses `ChunkKey` derivation and all external KV writes, failing closed.
- **Bounded-TTL memory-only ZDR (`--retention memory-only`, live-GPU verified on RTX 4090 and GB10 hybrid in `v0.9.0`–`v0.9.1`):** Permits ephemeral RAM-only local L1 prefix caching (including paired with `--inline-kv turboquant35`) while enforcing strict zero-data-retention boundaries:
  - Unconditionally refuses `--l2-dir`, `--l2-durable`, `--l2-max-mib`, `--peer-listen`, `--peer`, `--peer-tls-*`, all sparse RPCs (`sparse_forbidden`), `shardiokv run --sparse`, file-backed engines (`llama.cpp`, `TensorFold`, `--slot-save-path`, `--prompt-cache-disk`), `--attach` combined with retention flags, and `shardiokv proxy --engine llamacpp` against a `memory-only` daemon.
  - Enforces non-empty `cache_salt` in depth (`ChunkKey::derive` / `KvArena::insert` return `EmptySaltForbidden`, `StartSave` / `StartLoad` return wire `"empty_salt_forbidden"` with stored `salt_hash` `"salt_mismatch"` verification on load, and `ShardioKVConnector` bypasses external lookup/save when `cache_salt` is absent or empty) and advertises `"retention": "memory_only"` + `"max_ttl_secs"` in `HelloAck`.
  - Bounds residency via `--max-ttl-secs <60..=3600>` (default `1800` s) enforced on lookup and by a dedicated sweeper thread, volatile-zeros L1 payloads and RAII-guarded temporary `StartSave`/`StartLoad` gather/encode/decode buffers on drop (including batch and early-return error paths), and purges the arena on graceful shutdown.
  - Applies Linux process hardening (`RLIMIT_CORE = 0`, `PR_SET_DUMPABLE = 0`, `MADV_DONTDUMP` on daemon-mapped `memfd` transfer pools) and checks `RLIMIT_MEMLOCK` + `/proc/swaps` (calling `mlockall(MCL_CURRENT | MCL_FUTURE)` when `RLIMIT_MEMLOCK` covers L1 + 64 MiB headroom, and refusing startup if host swap is active and memory cannot be locked unless `--allow-swap` is explicitly passed for non-production testing).

---

## 4. `systemd` Hardening

The shipped system unit ([packaging/systemd/system/shardiokv.service](../../packaging/systemd/system/shardiokv.service)) runs as an unprivileged `shardiokv:shardiokv` user with:
- `UMask=0077`, `RuntimeDirectoryMode=0700`, `StateDirectoryMode=0700`
- `NoNewPrivileges=yes`, `ProtectSystem=strict`, `ProtectHome=yes`
- `ProtectKernelModules=yes`, `ProtectKernelLogs=yes`, `ProtectKernelTunables=yes`, `ProtectControlGroups=yes`, `ProtectHostname=yes`
- `RestrictSUIDSGID=yes`, `RestrictRealtime=yes`, `LockPersonality=yes`, `CapabilityBoundingSet=`, `AmbientCapabilities=`
