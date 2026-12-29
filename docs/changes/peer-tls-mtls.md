# Status: Built-in peer TLS and mutual TLS (`rustls`) — 2026-12-28 (branch `feat/peer-tls-mtls`)

- **Peer transport security (`crates/shardiokv-daemon/src/peer.rs`, `server.rs`, `main.rs`, `cli_run.rs`):**
  - Added pure-Rust `rustls` (`ring` provider, TLS 1.3/1.2) support via `PeerTlsConfig` and CLI flags `--peer-tls-cert`, `--peer-tls-key`, `--peer-tls-ca`, and `--peer-tls-server-name` on both `shardiokv serve` and `shardiokv run`.
  - Fail-closed startup invariants: rejects symlinked PEMs, non-owner-only private key modes (must be `0600`/`0400`), mismatched cert/key pairs, listener CA without cert/key, outbound peer TLS without CA verification, and `--peer-tls-*` without `--peer-listen` or `--peer`.
  - Zero plaintext downgrade: TLS/mTLS listeners complete the TLS handshake under `INBOUND_REQUEST_DEADLINE` and enforce constant-time `peer_token_hex` authentication inside the TLS tunnel. When `--peer-tls-*` flags are omitted, existing plaintext private-LAN behavior remains unchanged.
- **Verification:**
  - CPU/synthetic tests (not live GPU qualification): `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo test --workspace --locked` including `multinode_peer_mtls_and_negative_security_guards` (real `rcgen` CA + mTLS `Exists`/`StartLoad`+promotion/`Locate`/`Purge --propagate`, plus negative checks for plaintext client, missing client cert, rogue CA, wrong token inside mTLS, wrong SNI, `0644` key, symlink key, and missing paired flags), `scripts/check-release-docs.sh`, and zero-dependency Python tests.

# Release note: Security & Multi-Node

- **Built-in TLS and mutual TLS (mTLS) for multi-node peer pools.** Pass `--peer-tls-cert`, `--peer-tls-key` (`0600`/`0400`), `--peer-tls-ca`, and optional `--peer-tls-server-name` to `shardiokv serve` or `shardiokv run` to encrypt and mutually authenticate `--peer-listen` / `--peer` traffic using pure-Rust `rustls` with zero plaintext downgrade while retaining constant-time shared-token auth inside the tunnel.
