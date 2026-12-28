# Security & Multi-Tenant Isolation

Shardio KV is designed for local workstations, prosumer GPU servers, and orchestrated multi-tenant hosts (including [Keystone](https://github.com/shardiolabs/keystone)) where different users, API keys, or deployments share one host.

---

## 1. Local Control-Plane Authentication

- **No network listener by default:** Single-host `shardiokv` daemons bind **only** a local Unix Domain Socket (`AF_UNIX`) and open zero TCP/UDP ports. Multi-node peer serving is strictly opt-in via `--peer-listen <ip:port>` and enforces constant-time shared-token authentication (`--peer-token-file`, mode `0600`), bounded frame/chunk sizes, connection caps, and fail-open timeouts (`--peer-timeout-ms`).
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
- Revoking a user or API key calls `PurgeScope::Salt(salt)` (`shardiokv purge --salt <salt>`) to synchronously delete every L1 and L2 entry belonging to that salt; add `--propagate` in multi-node peer pools to purge all peer daemons synchronously.
- Durable L2 (`--l2-durable`) preserves the same `0700` directory / `0600` file permissions, rejects symlinks, verifies BLAKE3 payload hashes on every L2 read, and is unconditionally rejected under `--retention zero`.
- Unloading a model calls `PurgeScope::Model(model_digest)`.

---

## 3. Zero-Retention Mode (`--retention zero`)

When compliance or host policy forbids retaining prompt-derived KV state:
- Start the daemon with `--retention zero` (or refuse external KV entirely, as Keystone does under `retention: zero`).
- `shardiokv-core` refuses `ChunkKey` derivation and writes under `RetentionMode::Zero`, failing closed.

---

## 4. `systemd` Hardening

The shipped system unit ([packaging/systemd/system/shardiokv.service](../../packaging/systemd/system/shardiokv.service)) runs as an unprivileged `shardiokv:shardiokv` user with:
- `UMask=0077`, `RuntimeDirectoryMode=0700`, `StateDirectoryMode=0700`
- `NoNewPrivileges=yes`, `ProtectSystem=strict`, `ProtectHome=yes`
- `ProtectKernelModules=yes`, `ProtectKernelLogs=yes`, `ProtectKernelTunables=yes`, `ProtectControlGroups=yes`, `ProtectHostname=yes`
- `RestrictSUIDSGID=yes`, `RestrictRealtime=yes`, `LockPersonality=yes`, `CapabilityBoundingSet=`, `AmbientCapabilities=`
