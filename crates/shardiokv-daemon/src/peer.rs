//! Opt-in authenticated TCP / TLS / mTLS peer KV pool for multi-node `shardiokv` deployments.
//!
//! Disabled by default (single-host daemons open zero network sockets). When enabled via
//! `--peer-listen <ip:port>` and/or `--peer <host:port>`, daemons form a flat peer mesh
//! that transfers already-compressed [`EncodedChunk`] payloads without decompressing,
//! answers cross-node `BatchExists` / `StartLoad` lookups with strict absolute deadlines,
//! per-peer failure cooldowns, fallback owners, and fail-open behavior, propagates `Purge`
//! requests with explicit partial-failure reporting, and exposes non-pinning per-node prefix
//! affinity via `Locate`.
//!
//! Transport security:
//! - Built-in TLS 1.3/1.2 and mutual TLS (mTLS) are supported via `--peer-tls-cert`,
//!   `--peer-tls-key` (strict owner-only `0600`/`0400`), `--peer-tls-ca`, and
//!   `--peer-tls-server-name` (pure-Rust `rustls` + `ring`, zero plaintext downgrade).
//! - Constant-time shared-token auth (`--peer-token-file`) is always enforced on every RPC,
//!   including inside TLS/mTLS tunnels (defense in depth).
//! - When `--peer-tls-*` flags are omitted, peer links use plaintext TCP and should only run
//!   over loopback, a private cluster VLAN, WireGuard/Tailscale, or an external TLS tunnel.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{self, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use rustls::server::WebPkiClientVerifier;
use rustls::{ClientConfig, ClientConnection, RootCertStore, ServerConfig, ServerConnection};
use serde::{Deserialize, Serialize};
use shardiokv_core::{
    ChannelKind, ChunkKey, CodecId, Digest32, EncodedChunk, NodePrefixMatch, PROTOCOL_VERSION,
    PurgeScope,
};

/// Maximum PEM file size accepted for peer TLS certificates, keys, and CA bundles (4 MiB).
const MAX_TLS_PEM_BYTES: u64 = 4 * 1024 * 1024;

#[allow(deprecated)]
fn tls_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    // Use `ring` to keep pure-Cargo builds free of CMake/Go/NASM toolchains across Linux arches.
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Optional TLS / mTLS configuration for multi-node peer TCP connections.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PeerTlsConfig {
    /// PEM-encoded certificate chain (server cert for `--peer-listen`, client cert for mTLS).
    pub cert_path: Option<PathBuf>,
    /// PEM-encoded private key matching `cert_path` (must be owner-only `0600`/`0400`, not symlink).
    pub key_path: Option<PathBuf>,
    /// PEM-encoded CA certificate bundle (enables mTLS client verification on `--peer-listen`
    /// and verifies remote peer server certificates on outbound `--peer` connections).
    pub ca_path: Option<PathBuf>,
    /// Optional TLS SNI / server name override for outbound `--peer` connections.
    pub server_name: Option<String>,
}

impl PeerTlsConfig {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cert_path.is_none()
            && self.key_path.is_none()
            && self.ca_path.is_none()
            && self.server_name.is_none()
    }

    /// Validates cross-field invariants regardless of server/client role.
    pub fn validate_common(&self) -> io::Result<()> {
        if self.cert_path.is_some() != self.key_path.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "--peer-tls-cert and --peer-tls-key must be provided together",
            ));
        }
        if let Some(ref sni) = self.server_name {
            if sni.trim().is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "--peer-tls-server-name must not be empty",
                ));
            }
            ServerName::try_from(sni.clone()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid --peer-tls-server-name: {sni:?}"),
                )
            })?;
        }
        Ok(())
    }

    /// Builds a strict TLS (or mTLS when `ca_path` is set) `rustls::ServerConfig` for `--peer-listen`.
    pub fn build_server_config(&self) -> io::Result<Arc<ServerConfig>> {
        self.validate_common()?;
        let (Some(cert_path), Some(key_path)) = (&self.cert_path, &self.key_path) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "--peer-listen with --peer-tls-* requires both --peer-tls-cert and --peer-tls-key",
            ));
        };
        let certs = load_pem_certs(cert_path)?;
        let key = load_pem_private_key(key_path)?;
        let provider = tls_crypto_provider();
        let builder = ServerConfig::builder_with_provider(Arc::clone(&provider))
            .with_safe_default_protocol_versions()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;

        let cfg = if let Some(ref ca_path) = self.ca_path {
            let roots = load_root_store(ca_path)?;
            let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                .build()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
            builder
                .with_client_cert_verifier(verifier)
                .with_single_cert(certs, key)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?
        } else {
            builder
                .with_no_client_auth()
                .with_single_cert(certs, key)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?
        };
        Ok(Arc::new(cfg))
    }

    /// Builds a strict TLS (or mTLS when `cert_path`/`key_path` are also set) `rustls::ClientConfig`.
    pub fn build_client_config(
        &self,
    ) -> io::Result<(Arc<ClientConfig>, Option<ServerName<'static>>)> {
        self.validate_common()?;
        let Some(ref ca_path) = self.ca_path else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "outbound --peer with --peer-tls-* requires --peer-tls-ca to verify peer certificates",
            ));
        };
        let roots = load_root_store(ca_path)?;
        let provider = tls_crypto_provider();
        let builder = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?
            .with_root_certificates(roots);

        let cfg = if let (Some(cert_path), Some(key_path)) = (&self.cert_path, &self.key_path) {
            let certs = load_pem_certs(cert_path)?;
            let key = load_pem_private_key(key_path)?;
            builder
                .with_client_auth_cert(certs, key)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?
        } else {
            builder.with_no_client_auth()
        };
        let sni = match &self.server_name {
            Some(s) => Some(ServerName::try_from(s.clone()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid --peer-tls-server-name: {s:?}"),
                )
            })?),
            None => None,
        };
        Ok((Arc::new(cfg), sni))
    }
}

fn read_strict_pem_bytes(
    path: &Path,
    require_owner_only: bool,
    label: &str,
) -> io::Result<Vec<u8>> {
    // Open once with O_NOFOLLOW | O_NONBLOCK so symlink, file-type, permission, and size
    // checks inspect the exact file descriptor being read (no TOCTOU or FIFO hang).
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let file = opts.open(path).map_err(|e| {
        if e.raw_os_error() == Some(libc::ELOOP) {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{label} {} must be a regular file (not a symlink)",
                    path.display()
                ),
            )
        } else {
            io::Error::new(
                e.kind(),
                format!("failed to open {label} {}: {e}", path.display()),
            )
        }
    })?;
    let meta = file.metadata().map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("failed to fstat {label} {}: {e}", path.display()),
        )
    })?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{label} {} must be a regular file", path.display()),
        ));
    }
    #[cfg(unix)]
    if require_owner_only {
        let mode = meta.permissions().mode() & 0o7777;
        if !matches!(mode, 0o600 | 0o400) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "{label} {} has unsafe permissions {:04o}; expected exact 0600 or 0400",
                    path.display(),
                    mode
                ),
            ));
        }
    }
    let mut buf = Vec::new();
    file.take(MAX_TLS_PEM_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("failed to read {label} {}: {e}", path.display()),
            )
        })?;
    if buf.is_empty() || buf.len() as u64 > MAX_TLS_PEM_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{label} {} has invalid size {} bytes (must be 1..={MAX_TLS_PEM_BYTES})",
                path.display(),
                buf.len()
            ),
        ));
    }
    Ok(buf)
}

fn load_pem_certs(path: &Path) -> io::Result<Vec<CertificateDer<'static>>> {
    let bytes = read_strict_pem_bytes(path, false, "peer TLS certificate")?;
    let mut reader = BufReader::new(bytes.as_slice());
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("failed to parse PEM certs from {}: {e}", path.display()),
            )
        })?;
    if certs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("no PEM certificates found in {}", path.display()),
        ));
    }
    Ok(certs)
}

fn load_pem_private_key(path: &Path) -> io::Result<PrivateKeyDer<'static>> {
    let bytes = read_strict_pem_bytes(path, true, "peer TLS private key")?;
    let mut reader = BufReader::new(bytes.as_slice());
    rustls_pemfile::private_key(&mut reader)
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "failed to parse PEM private key from {}: {e}",
                    path.display()
                ),
            )
        })?
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("no PEM private key found in {}", path.display()),
            )
        })
}

fn load_root_store(path: &Path) -> io::Result<RootCertStore> {
    let certs = load_pem_certs(path)?;
    let mut roots = RootCertStore::empty();
    let (added, _) = roots.add_parsable_certificates(certs);
    if added == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("no valid CA certificates found in {}", path.display()),
        ));
    }
    Ok(roots)
}

fn server_name_for_peer_addr(addr: &str) -> io::Result<ServerName<'static>> {
    let host = if let Some(rest) = addr.strip_prefix('[') {
        rest.split_once(']').map(|(h, _)| h).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("malformed bracketed peer address: {addr}"),
            )
        })?
    } else {
        addr.rsplit_once(':').map(|(h, _)| h).unwrap_or(addr)
    };
    ServerName::try_from(host.to_owned()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("cannot derive TLS server name from peer address {addr:?}; set --peer-tls-server-name"),
        )
    })
}

/// `TcpStream` wrapper that recomputes and applies the remaining absolute wall-clock deadline
/// before EVERY underlying socket `read`, `write`, or `flush` — including multi-syscall loops
/// inside `rustls` (`complete_io`, `read`, `write`, `flush`).
struct DeadlineTcpStream {
    inner: TcpStream,
    deadline: Instant,
}

impl DeadlineTcpStream {
    fn new(inner: TcpStream, deadline: Instant) -> Self {
        Self { inner, deadline }
    }

    fn set_deadline(&mut self, deadline: Instant) {
        self.deadline = deadline;
    }
}

impl Read for DeadlineTcpStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        apply_deadline(&self.inner, self.deadline)?;
        self.inner.read(buf)
    }
}

impl Write for DeadlineTcpStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        apply_deadline(&self.inner, self.deadline)?;
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        apply_deadline(&self.inner, self.deadline)?;
        self.inner.flush()
    }
}

/// Transport stream abstracting plaintext TCP and `rustls` TLS/mTLS with absolute per-syscall deadlines.
enum PeerStream {
    Plain(DeadlineTcpStream),
    TlsClient(Box<rustls::StreamOwned<ClientConnection, DeadlineTcpStream>>),
    TlsServer(Box<rustls::StreamOwned<ServerConnection, DeadlineTcpStream>>),
}

impl PeerStream {
    fn set_deadline(&mut self, deadline: Instant) {
        match self {
            Self::Plain(s) => s.set_deadline(deadline),
            Self::TlsClient(s) => s.sock.set_deadline(deadline),
            Self::TlsServer(s) => s.sock.set_deadline(deadline),
        }
    }

    fn complete_handshake_deadline(&mut self, deadline: Instant) -> io::Result<()> {
        self.set_deadline(deadline);
        match self {
            Self::Plain(_) => Ok(()),
            Self::TlsClient(s) => {
                while s.conn.is_handshaking() {
                    let _ = remaining_until(deadline)?;
                    match s.conn.complete_io(&mut s.sock) {
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
                Ok(())
            }
            Self::TlsServer(s) => {
                while s.conn.is_handshaking() {
                    let _ = remaining_until(deadline)?;
                    match s.conn.complete_io(&mut s.sock) {
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
                Ok(())
            }
        }
    }
}

impl Read for PeerStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::TlsClient(s) => s.read(buf),
            Self::TlsServer(s) => s.read(buf),
        }
    }
}

impl Write for PeerStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::TlsClient(s) => s.write(buf),
            Self::TlsServer(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::TlsClient(s) => s.flush(),
            Self::TlsServer(s) => s.flush(),
        }
    }
}

/// Maximum JSON header frame size over the peer TCP link (16 MiB).
const MAX_PEER_HEADER_BYTES: usize = 16 * 1024 * 1024;
/// Maximum single compressed chunk payload size over the peer TCP link (128 MiB).
const MAX_PEER_CHUNK_BYTES: usize = 128 * 1024 * 1024;
/// Maximum aggregate payload bytes accepted in a single peer `Get` response (256 MiB).
pub const MAX_PEER_BATCH_BYTES: usize = 256 * 1024 * 1024;
/// Maximum number of keys accepted in a single peer `Exists` / `Get` RPC.
pub const MAX_PEER_KEYS_PER_REQ: usize = 4096;
/// Maximum concurrent inbound peer TCP connections.
const MAX_PEER_CONNECTIONS: usize = 64;
/// Minimum required peer token length (32 non-whitespace ASCII chars / >= 128-bit hex secret).
pub const MIN_PEER_TOKEN_LEN: usize = 32;
/// Maximum number of peers queried concurrently per RPC (bounds OS threads spawned per call).
const MAX_PEER_FANOUT_THREADS: usize = 16;
/// Inbound peer request total deadline (prevents Slowloris trickle attacks holding slots).
const INBOUND_REQUEST_DEADLINE: Duration = Duration::from_secs(10);

/// Verified chunk + identity metadata returned over the peer TCP wire.
#[derive(Debug, Clone)]
pub struct VerifiedPeerChunk {
    pub key: ChunkKey,
    pub salt_hash: Digest32,
    pub model_digest: Digest32,
    pub chunk: EncodedChunk,
}

/// Validates a peer cluster authentication secret before binding or connecting.
pub fn validate_peer_token(token: &str) -> Result<(), String> {
    if token.len() < MIN_PEER_TOKEN_LEN {
        return Err(format!(
            "peer auth token must be at least {MIN_PEER_TOKEN_LEN} non-whitespace characters (got {})",
            token.len()
        ));
    }
    if token
        .bytes()
        .any(|b| b.is_ascii_whitespace() || !b.is_ascii_graphic())
    {
        return Err(
            "peer auth token must contain printable non-whitespace ASCII characters".into(),
        );
    }
    Ok(())
}

/// Backend callbacks supplied by the daemon server to handle inbound peer RPCs.
pub trait PeerHandler: Send + Sync + 'static {
    /// Checks key membership; when `pin` is true, refreshes LRU and short read-lease pin.
    fn handle_exists(&self, keys: &[ChunkKey], pin: bool) -> Vec<bool>;
    /// Fetches verified compressed chunks up to `max_total_bytes` aggregate payload budget.
    fn handle_get(
        &self,
        keys: &[ChunkKey],
        max_total_bytes: usize,
    ) -> Vec<Option<VerifiedPeerChunk>>;
    fn handle_purge(&self, scope: &PurgeScope, fence_ms: u64) -> Result<(u64, u64), String>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PeerRequest {
    protocol_version: u32,
    token_hex: String,
    op: PeerOp,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PeerOp {
    Exists {
        keys: Vec<ChunkKey>,
        #[serde(default = "default_true")]
        pin: bool,
    },
    Get {
        keys: Vec<ChunkKey>,
    },
    Purge {
        scope: PurgeScope,
        /// Duration (ms) for which the receiving peer suppresses remote promotions after purging
        /// so no in-flight cross-peer fetch can repopulate a revoked scope during propagation.
        #[serde(default)]
        fence_ms: u64,
    },
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PeerChunkMeta {
    key: ChunkKey,
    salt_hash: Digest32,
    model_digest: Digest32,
    codec: CodecId,
    channel: ChannelKind,
    raw_bytes: usize,
    payload_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum PeerResponse {
    Exists {
        present: Vec<bool>,
    },
    Chunks {
        chunks: Vec<Option<PeerChunkMeta>>,
    },
    Purged {
        chunks_removed: u64,
        bytes_freed: u64,
    },
    Error {
        code: String,
        message: String,
    },
}

/// Snapshot of peer pool counters merged into [`shardiokv_core::ShardioKvMetrics`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PeerMetricsSnapshot {
    pub peer_hits: u64,
    pub peer_misses: u64,
    pub peer_bytes_received: u64,
    pub peer_errors: u64,
    pub peers_configured: u32,
}

/// Outbound fail-open multi-node peer pool client.
///
/// Uses dedicated bounded scoped OS threads (never Rayon's CPU compression pool), enforces
/// absolute per-RPC wall-clock deadlines across resolution/connect/write/read, splits `Exists`
/// vs `Get` budgets so one black-holed peer cannot starve healthy peers, applies per-peer
/// failure cooldowns, and falls back to secondary owning peers if a primary `Get` fails.
pub struct PeerPool {
    peers: Vec<String>,
    token_hex: String,
    timeout: Duration,
    cooldown_duration: Duration,
    promote_to_local: bool,
    tls_client: Option<(Arc<ClientConfig>, Option<ServerName<'static>>)>,
    cooldowns: Mutex<HashMap<String, Instant>>,
    peer_hits: AtomicU64,
    peer_misses: AtomicU64,
    peer_bytes_received: AtomicU64,
    peer_errors: AtomicU64,
}

impl PeerPool {
    #[must_use]
    pub fn new(
        peers: Vec<String>,
        token_hex: String,
        timeout_ms: u64,
        promote_to_local: bool,
    ) -> Self {
        Self::with_tls(peers, token_hex, timeout_ms, promote_to_local, None)
            .expect("plaintext PeerPool construction cannot fail")
    }

    pub fn with_tls(
        peers: Vec<String>,
        token_hex: String,
        timeout_ms: u64,
        promote_to_local: bool,
        tls_cfg: Option<&PeerTlsConfig>,
    ) -> io::Result<Self> {
        let tls_client = match tls_cfg {
            Some(cfg) if !cfg.is_empty() && !peers.is_empty() => Some(cfg.build_client_config()?),
            Some(cfg) if !cfg.is_empty() => {
                cfg.validate_common()?;
                None
            }
            _ => None,
        };
        let timeout = Duration::from_millis(timeout_ms.max(50));
        let cooldown_duration = (timeout * 2).max(Duration::from_secs(2));
        Ok(Self {
            peers,
            token_hex,
            timeout,
            cooldown_duration,
            promote_to_local,
            tls_client,
            cooldowns: Mutex::new(HashMap::new()),
            peer_hits: AtomicU64::new(0),
            peer_misses: AtomicU64::new(0),
            peer_bytes_received: AtomicU64::new(0),
            peer_errors: AtomicU64::new(0),
        })
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.peers.is_empty()
    }

    #[must_use]
    pub fn promote_to_local(&self) -> bool {
        self.promote_to_local
    }

    #[must_use]
    pub fn timeout_ms(&self) -> u64 {
        self.timeout.as_millis() as u64
    }

    #[must_use]
    pub fn peers(&self) -> &[String] {
        &self.peers
    }

    #[must_use]
    pub fn metrics(&self) -> PeerMetricsSnapshot {
        PeerMetricsSnapshot {
            peer_hits: self.peer_hits.load(Ordering::Relaxed),
            peer_misses: self.peer_misses.load(Ordering::Relaxed),
            peer_bytes_received: self.peer_bytes_received.load(Ordering::Relaxed),
            peer_errors: self.peer_errors.load(Ordering::Relaxed),
            peers_configured: self.peers.len() as u32,
        }
    }

    fn is_in_cooldown(&self, addr: &str) -> bool {
        let now = Instant::now();
        let mut map = self.cooldowns.lock().unwrap();
        match map.get(addr).copied() {
            Some(until) if now < until => true,
            Some(_) => {
                map.remove(addr);
                false
            }
            None => false,
        }
    }

    fn record_peer_failure(&self, addr: &str) {
        self.peer_errors.fetch_add(1, Ordering::Relaxed);
        let until = Instant::now() + self.cooldown_duration;
        self.cooldowns
            .lock()
            .unwrap()
            .insert(addr.to_owned(), until);
    }

    fn record_peer_success(&self, addr: &str) {
        self.cooldowns.lock().unwrap().remove(addr);
    }

    /// Probes active (non-cooldown) peers in parallel for `keys` (with pinning) and returns OR.
    /// Each peer worker loops over 4096-key slices independently so one black-holed peer cannot
    /// consume the deadline for a healthy peer's subsequent slices.
    pub fn batch_exists_any(&self, keys: &[ChunkKey]) -> Vec<bool> {
        let mut combined = vec![false; keys.len()];
        if self.peers.is_empty() || keys.is_empty() {
            return combined;
        }
        let active_peers: Vec<String> = self
            .peers
            .iter()
            .filter(|a| !self.is_in_cooldown(a))
            .cloned()
            .collect();
        if active_peers.is_empty() {
            return combined;
        }
        let deadline = Instant::now() + self.timeout;
        let per_peer = fanout_bounded(&active_peers, |addr| {
            let mut acc = Vec::with_capacity(keys.len());
            for key_slice in keys.chunks(MAX_PEER_KEYS_PER_REQ) {
                let part = self.rpc_exists(addr, key_slice, true, deadline)?;
                acc.extend(part);
            }
            Some(acc)
        });
        for res in per_peer.into_iter().flatten() {
            for (dst, src) in combined.iter_mut().zip(res) {
                *dst |= src;
            }
        }
        combined
    }

    /// Evaluates non-pinning prefix locality across `"local"` and every configured peer in parallel.
    pub fn locate_all(&self, local_present: &[bool], keys: &[ChunkKey]) -> Vec<NodePrefixMatch> {
        let mut out = Vec::with_capacity(1 + self.peers.len());
        out.push(summarize_node("local".to_owned(), Some(local_present)));
        if self.peers.is_empty() {
            return out;
        }
        let deadline = Instant::now() + self.timeout;
        let remote = fanout_bounded(&self.peers, |addr| {
            if self.is_in_cooldown(addr) {
                return summarize_node(addr.clone(), None);
            }
            let mut combined: Option<Vec<bool>> = Some(Vec::with_capacity(keys.len()));
            for key_slice in keys.chunks(MAX_PEER_KEYS_PER_REQ) {
                match self.rpc_exists(addr, key_slice, false, deadline) {
                    Some(bits) => {
                        if let Some(ref mut acc) = combined {
                            acc.extend(bits);
                        }
                    }
                    None => {
                        combined = None;
                        break;
                    }
                }
            }
            summarize_node(addr.clone(), combined.as_deref())
        });
        out.extend(remote);
        out
    }

    /// Fetches compressed `VerifiedPeerChunk`s for `missing_keys` from peers without decompressing.
    ///
    /// - Single peer: 1-RTT direct `PeerOp::Get`.
    /// - Multiple peers: bounded-fraction `Exists` fan-out (so a black-holed peer cannot exhaust
    ///   the `Get` budget for healthy peers), followed by parallel `Get` to primary owners with
    ///   automatic fallback to secondary owners if a primary `Get` fails.
    pub fn fetch_missing(&self, missing_keys: &[ChunkKey]) -> Vec<Option<VerifiedPeerChunk>> {
        let mut out: Vec<Option<VerifiedPeerChunk>> = vec![None; missing_keys.len()];
        if self.peers.is_empty() || missing_keys.is_empty() {
            return out;
        }
        let active_indices: Vec<usize> = self
            .peers
            .iter()
            .enumerate()
            .filter(|(_, a)| !self.is_in_cooldown(a))
            .map(|(i, _)| i)
            .collect();
        if active_indices.is_empty() {
            self.peer_misses
                .fetch_add(missing_keys.len() as u64, Ordering::Relaxed);
            return out;
        }

        let now = Instant::now();
        let deadline = now + self.timeout;

        if active_indices.len() == 1 {
            let addr = &self.peers[active_indices[0]];
            for (chunk_start, key_slice) in missing_keys
                .chunks(MAX_PEER_KEYS_PER_REQ)
                .enumerate()
                .map(|(i, s)| (i * MAX_PEER_KEYS_PER_REQ, s))
            {
                if let Some(fetched) = self.rpc_get(addr, key_slice, deadline) {
                    for (offset, item) in fetched.into_iter().enumerate() {
                        if let Some(vchunk) = item {
                            self.peer_hits.fetch_add(1, Ordering::Relaxed);
                            self.peer_bytes_received
                                .fetch_add(vchunk.chunk.payload.len() as u64, Ordering::Relaxed);
                            out[chunk_start + offset] = Some(vchunk);
                        } else {
                            self.peer_misses.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                } else {
                    self.peer_misses
                        .fetch_add(key_slice.len() as u64, Ordering::Relaxed);
                }
            }
            return out;
        }

        // Multi-peer: cap `Exists` fan-out to <= 1/3 of total timeout (at most 500ms, at least 50ms)
        // so one black-holed peer can NEVER starve `Get` transfers from healthy peers!
        let exists_budget = (self.timeout / 3)
            .min(Duration::from_millis(500))
            .max(Duration::from_millis(50))
            .min(self.timeout);
        let exists_deadline = now + exists_budget;

        let exists_results = fanout_bounded(&active_indices, |&pidx| {
            let addr = &self.peers[pidx];
            let mut bits = Vec::with_capacity(missing_keys.len());
            for key_slice in missing_keys.chunks(MAX_PEER_KEYS_PER_REQ) {
                let part = self.rpc_exists(addr, key_slice, true, exists_deadline)?;
                bits.extend(part);
            }
            Some((pidx, bits))
        });

        // Record ALL candidate owning peers per key (for automatic fallback if primary Get fails).
        let mut owners_per_key: Vec<Vec<usize>> = vec![Vec::new(); missing_keys.len()];
        for maybe in exists_results {
            let Some((pidx, present)) = maybe else {
                continue;
            };
            for (kidx, &hit) in present.iter().enumerate() {
                if hit {
                    owners_per_key[kidx].push(pidx);
                }
            }
        }

        // Round-robin fallback over candidate owner rank, dividing remaining deadline across
        // remaining attempts so a stalled primary owner leaves budget for secondary fallback owners.
        let max_attempts = owners_per_key.iter().map(Vec::len).max().unwrap_or(0);
        for attempt in 0..max_attempts {
            let now_attempt = Instant::now();
            if now_attempt >= deadline {
                break;
            }
            let remaining_attempts = (max_attempts - attempt) as u32;
            let rem_total = deadline.saturating_duration_since(now_attempt);
            let attempt_deadline = if remaining_attempts > 1 {
                let slice = (rem_total / remaining_attempts)
                    .max(Duration::from_millis(100))
                    .min(rem_total);
                now_attempt + slice
            } else {
                deadline
            };
            let mut per_peer_assignments: HashMap<usize, Vec<(usize, ChunkKey)>> = HashMap::new();
            for (kidx, owners) in owners_per_key.iter().enumerate() {
                if out[kidx].is_some() {
                    continue;
                }
                if let Some(&pidx) = owners.get(attempt)
                    && !self.is_in_cooldown(&self.peers[pidx])
                {
                    per_peer_assignments
                        .entry(pidx)
                        .or_default()
                        .push((kidx, missing_keys[kidx]));
                }
            }
            if per_peer_assignments.is_empty() {
                continue;
            }
            let work: Vec<(usize, Vec<(usize, ChunkKey)>)> =
                per_peer_assignments.into_iter().collect();
            let fetches = fanout_bounded(&work, |(pidx, items)| {
                let mut results: Vec<(usize, Option<VerifiedPeerChunk>)> =
                    Vec::with_capacity(items.len());
                for slice in items.chunks(MAX_PEER_KEYS_PER_REQ) {
                    let keys: Vec<ChunkKey> = slice.iter().map(|(_, k)| *k).collect();
                    if let Some(resp) = self.rpc_get(&self.peers[*pidx], &keys, attempt_deadline) {
                        for ((orig_idx, _), item) in slice.iter().zip(resp) {
                            results.push((*orig_idx, item));
                        }
                    }
                }
                results
            });
            for peer_items in fetches {
                for (orig_idx, item) in peer_items {
                    if out[orig_idx].is_none()
                        && let Some(vchunk) = item
                    {
                        self.peer_hits.fetch_add(1, Ordering::Relaxed);
                        self.peer_bytes_received
                            .fetch_add(vchunk.chunk.payload.len() as u64, Ordering::Relaxed);
                        out[orig_idx] = Some(vchunk);
                    }
                }
            }
        }

        let misses = out.iter().filter(|x| x.is_none()).count() as u64;
        if misses > 0 {
            self.peer_misses.fetch_add(misses, Ordering::Relaxed);
        }
        out
    }

    /// Fans out `PeerOp::Purge` in parallel across ALL configured peers (ignoring cooldown so
    /// revocations never skip a recovering peer) and returns `(chunks_removed, bytes_freed, failed_peers)`.
    pub fn propagate_purge(&self, scope: &PurgeScope, fence_ms: u64) -> (u64, u64, Vec<String>) {
        if self.peers.is_empty() {
            return (0, 0, Vec::new());
        }
        let deadline = Instant::now() + self.timeout;
        let results = fanout_bounded(&self.peers, |addr| {
            (
                addr.clone(),
                self.rpc_purge(addr, scope, fence_ms, deadline),
            )
        });
        let mut total_chunks = 0u64;
        let mut total_bytes = 0u64;
        let mut failed_peers = Vec::new();
        for (addr, outcome) in results {
            match outcome {
                Some((c, b)) => {
                    total_chunks += c;
                    total_bytes += b;
                }
                None => failed_peers.push(addr),
            }
        }
        (total_chunks, total_bytes, failed_peers)
    }

    fn connect(&self, addr: &str, deadline: Instant) -> io::Result<PeerStream> {
        let remaining = remaining_until(deadline)?;
        let sock_addr = resolve_addr_bounded(addr, remaining)?;
        let rem_conn = remaining_until(deadline)?;
        let tcp = TcpStream::connect_timeout(&sock_addr, rem_conn)?;
        let _ = tcp.set_nodelay(true);
        apply_deadline(&tcp, deadline)?;
        let d_tcp = DeadlineTcpStream::new(tcp, deadline);
        if let Some((ref client_cfg, ref sni_override)) = self.tls_client {
            let server_name = match sni_override {
                Some(s) => s.clone(),
                None => server_name_for_peer_addr(addr)?,
            };
            let conn = ClientConnection::new(Arc::clone(client_cfg), server_name)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
            let mut stream = PeerStream::TlsClient(Box::new(rustls::StreamOwned::new(conn, d_tcp)));
            stream.complete_handshake_deadline(deadline)?;
            Ok(stream)
        } else {
            Ok(PeerStream::Plain(d_tcp))
        }
    }

    fn rpc_exists(
        &self,
        addr: &str,
        keys: &[ChunkKey],
        pin: bool,
        deadline: Instant,
    ) -> Option<Vec<bool>> {
        // Do not penalize a peer with cooldown if the caller's deadline had already expired before
        // this RPC even started (e.g., queued behind a slow earlier fanout batch).
        if Instant::now() >= deadline {
            return None;
        }
        let res = (|| -> io::Result<Vec<bool>> {
            let mut stream = self.connect(addr, deadline)?;
            let req = PeerRequest {
                protocol_version: PROTOCOL_VERSION,
                token_hex: self.token_hex.clone(),
                op: PeerOp::Exists {
                    keys: keys.to_vec(),
                    pin,
                },
            };
            write_json_frame_deadline(&mut stream, &req, deadline)?;
            let resp: PeerResponse = read_json_frame_deadline(&mut stream, deadline)?;
            match resp {
                PeerResponse::Exists { present } if present.len() == keys.len() => Ok(present),
                PeerResponse::Error { code, message } => Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("peer {addr} error [{code}]: {message}"),
                )),
                _ => Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected peer response to Exists",
                )),
            }
        })();
        match res {
            Ok(v) => {
                self.record_peer_success(addr);
                Some(v)
            }
            Err(_) => {
                self.record_peer_failure(addr);
                None
            }
        }
    }

    fn rpc_get(
        &self,
        addr: &str,
        keys: &[ChunkKey],
        deadline: Instant,
    ) -> Option<Vec<Option<VerifiedPeerChunk>>> {
        if Instant::now() >= deadline {
            return None;
        }
        let res = (|| -> io::Result<Vec<Option<VerifiedPeerChunk>>> {
            let mut stream = self.connect(addr, deadline)?;
            let req = PeerRequest {
                protocol_version: PROTOCOL_VERSION,
                token_hex: self.token_hex.clone(),
                op: PeerOp::Get {
                    keys: keys.to_vec(),
                },
            };
            write_json_frame_deadline(&mut stream, &req, deadline)?;
            let resp: PeerResponse = read_json_frame_deadline(&mut stream, deadline)?;
            let metas = match resp {
                PeerResponse::Chunks { chunks } if chunks.len() == keys.len() => chunks,
                PeerResponse::Error { code, message } => {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("peer {addr} error [{code}]: {message}"),
                    ));
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unexpected peer response to Get",
                    ));
                }
            };
            let mut total_payload_bytes: usize = 0;
            let mut out = Vec::with_capacity(metas.len());
            for (expected_key, maybe_meta) in keys.iter().zip(metas) {
                if let Some(meta) = maybe_meta {
                    if meta.key != *expected_key {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "peer returned mismatched chunk key",
                        ));
                    }
                    if meta.payload_len > MAX_PEER_CHUNK_BYTES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "peer chunk exceeds maximum size",
                        ));
                    }
                    total_payload_bytes = total_payload_bytes
                        .checked_add(meta.payload_len)
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "peer batch size overflow")
                        })?;
                    if total_payload_bytes > MAX_PEER_BATCH_BYTES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "peer response exceeds aggregate MAX_PEER_BATCH_BYTES",
                        ));
                    }
                    let mut payload = vec![0u8; meta.payload_len];
                    read_exact_deadline(&mut stream, &mut payload, deadline)?;
                    out.push(Some(VerifiedPeerChunk {
                        key: meta.key,
                        salt_hash: meta.salt_hash,
                        model_digest: meta.model_digest,
                        chunk: EncodedChunk {
                            codec: meta.codec,
                            channel: meta.channel,
                            raw_bytes: meta.raw_bytes,
                            payload,
                        },
                    }));
                } else {
                    out.push(None);
                }
            }
            Ok(out)
        })();
        match res {
            Ok(v) => {
                self.record_peer_success(addr);
                Some(v)
            }
            Err(_) => {
                self.record_peer_failure(addr);
                None
            }
        }
    }

    fn rpc_purge(
        &self,
        addr: &str,
        scope: &PurgeScope,
        fence_ms: u64,
        deadline: Instant,
    ) -> Option<(u64, u64)> {
        if Instant::now() >= deadline {
            return None;
        }
        let res = (|| -> io::Result<(u64, u64)> {
            let mut stream = self.connect(addr, deadline)?;
            let req = PeerRequest {
                protocol_version: PROTOCOL_VERSION,
                token_hex: self.token_hex.clone(),
                op: PeerOp::Purge {
                    scope: scope.clone(),
                    fence_ms,
                },
            };
            write_json_frame_deadline(&mut stream, &req, deadline)?;
            let resp: PeerResponse = read_json_frame_deadline(&mut stream, deadline)?;
            match resp {
                PeerResponse::Purged {
                    chunks_removed,
                    bytes_freed,
                } => Ok((chunks_removed, bytes_freed)),
                PeerResponse::Error { code, message } => Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("peer {addr} error [{code}]: {message}"),
                )),
                _ => Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected peer response to Purge",
                )),
            }
        })();
        match res {
            Ok(v) => {
                self.record_peer_success(addr);
                Some(v)
            }
            Err(_) => {
                self.record_peer_failure(addr);
                None
            }
        }
    }
}

/// Running authenticated TCP peer server bound when `--peer-listen` is configured.
pub struct PeerServer {
    local_addr: SocketAddr,
    stop_flag: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl PeerServer {
    pub fn start(
        listen_addr: &str,
        token_hex: String,
        handler: Arc<dyn PeerHandler>,
    ) -> io::Result<Self> {
        Self::start_with_tls(listen_addr, token_hex, None, handler)
    }

    pub fn start_with_tls(
        listen_addr: &str,
        token_hex: String,
        tls_cfg: Option<&PeerTlsConfig>,
        handler: Arc<dyn PeerHandler>,
    ) -> io::Result<Self> {
        validate_peer_token(&token_hex)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let tls_server_cfg = match tls_cfg {
            Some(cfg) if !cfg.is_empty() => Some(cfg.build_server_config()?),
            _ => None,
        };
        let listener = TcpListener::bind(listen_addr)?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_flag);
        let active_conns = Arc::new(AtomicUsize::new(0));
        let token_arc = Arc::new(token_hex);

        let handle = thread::spawn(move || {
            let mut accept_err_count: u64 = 0;
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let prev = active_conns.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_PEER_CONNECTIONS {
                            active_conns.fetch_sub(1, Ordering::AcqRel);
                            if tls_server_cfg.is_none() {
                                let err_deadline = Instant::now() + Duration::from_secs(2);
                                let mut s =
                                    PeerStream::Plain(DeadlineTcpStream::new(stream, err_deadline));
                                let _ = write_json_frame_deadline(
                                    &mut s,
                                    &PeerResponse::Error {
                                        code: "too_many_connections".into(),
                                        message: "peer connection limit reached".into(),
                                    },
                                    err_deadline,
                                );
                            }
                            continue;
                        }
                        let conns = Arc::clone(&active_conns);
                        let tok = Arc::clone(&token_arc);
                        let h = Arc::clone(&handler);
                        let tls = tls_server_cfg.clone();
                        thread::spawn(move || {
                            let _guard = PeerConnGuard { conns };
                            let _ = handle_peer_connection(stream, &tok, tls.as_ref(), h.as_ref());
                        });
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => {
                        // Never exit on transient EMFILE / ECONNABORTED: back off and keep serving.
                        accept_err_count += 1;
                        if accept_err_count <= 5 || accept_err_count.is_multiple_of(100) {
                            eprintln!("shardiokv peer accept error (#{accept_err_count}): {e}");
                        }
                        thread::sleep(Duration::from_millis(50));
                    }
                }
            }
        });

        Ok(Self {
            local_addr,
            stop_flag,
            handle: Some(handle),
        })
    }

    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for PeerServer {
    fn drop(&mut self) {
        self.stop();
    }
}

struct PeerConnGuard {
    conns: Arc<AtomicUsize>,
}

impl Drop for PeerConnGuard {
    fn drop(&mut self) {
        self.conns.fetch_sub(1, Ordering::AcqRel);
    }
}

fn handle_peer_connection(
    tcp: TcpStream,
    expected_token_hex: &str,
    tls_server_cfg: Option<&Arc<ServerConfig>>,
    handler: &dyn PeerHandler,
) -> io::Result<()> {
    tcp.set_nonblocking(false)?;
    let _ = tcp.set_nodelay(true);
    let read_deadline = Instant::now() + INBOUND_REQUEST_DEADLINE;
    let write_deadline = Instant::now() + Duration::from_secs(30);

    let d_tcp = DeadlineTcpStream::new(tcp, read_deadline);
    let mut stream = if let Some(cfg) = tls_server_cfg {
        let conn = ServerConnection::new(Arc::clone(cfg))
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        let mut s = PeerStream::TlsServer(Box::new(rustls::StreamOwned::new(conn, d_tcp)));
        s.complete_handshake_deadline(read_deadline)?;
        s
    } else {
        PeerStream::Plain(d_tcp)
    };

    // Enforce absolute request-read deadline (defends against Slowloris trickle connections).
    let req: PeerRequest = match read_json_frame_deadline(&mut stream, read_deadline) {
        Ok(r) => r,
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
        Err(e) => {
            let _ = write_json_frame_deadline(
                &mut stream,
                &PeerResponse::Error {
                    code: "bad_request".into(),
                    message: e.to_string(),
                },
                Instant::now() + Duration::from_secs(2),
            );
            return Ok(());
        }
    };

    if req.protocol_version != PROTOCOL_VERSION {
        let _ = write_json_frame_deadline(
            &mut stream,
            &PeerResponse::Error {
                code: "version_mismatch".into(),
                message: format!(
                    "expected protocol {PROTOCOL_VERSION}, got {}",
                    req.protocol_version
                ),
            },
            write_deadline,
        );
        return Ok(());
    }

    if !constant_time_eq(req.token_hex.as_bytes(), expected_token_hex.as_bytes()) {
        let _ = write_json_frame_deadline(
            &mut stream,
            &PeerResponse::Error {
                code: "unauthorized".into(),
                message: "invalid peer token".into(),
            },
            write_deadline,
        );
        return Ok(());
    }

    match req.op {
        PeerOp::Exists { keys, pin } => {
            if keys.len() > MAX_PEER_KEYS_PER_REQ {
                let _ = write_json_frame_deadline(
                    &mut stream,
                    &PeerResponse::Error {
                        code: "too_many_keys".into(),
                        message: format!(
                            "peer Exists key count {} exceeds limit {MAX_PEER_KEYS_PER_REQ}",
                            keys.len()
                        ),
                    },
                    write_deadline,
                );
                return Ok(());
            }
            let present = handler.handle_exists(&keys, pin);
            write_json_frame_deadline(
                &mut stream,
                &PeerResponse::Exists { present },
                write_deadline,
            )?;
        }
        PeerOp::Get { keys } => {
            if keys.len() > MAX_PEER_KEYS_PER_REQ {
                let _ = write_json_frame_deadline(
                    &mut stream,
                    &PeerResponse::Error {
                        code: "too_many_keys".into(),
                        message: format!(
                            "peer Get key count {} exceeds limit {MAX_PEER_KEYS_PER_REQ}",
                            keys.len()
                        ),
                    },
                    write_deadline,
                );
                return Ok(());
            }
            let found = handler.handle_get(&keys, MAX_PEER_BATCH_BYTES);
            let mut metas = Vec::with_capacity(found.len());
            let mut payloads = Vec::new();
            for item in found {
                if let Some(vchunk) = item {
                    metas.push(Some(PeerChunkMeta {
                        key: vchunk.key,
                        salt_hash: vchunk.salt_hash,
                        model_digest: vchunk.model_digest,
                        codec: vchunk.chunk.codec,
                        channel: vchunk.chunk.channel,
                        raw_bytes: vchunk.chunk.raw_bytes,
                        payload_len: vchunk.chunk.payload.len(),
                    }));
                    payloads.push(vchunk.chunk.payload);
                } else {
                    metas.push(None);
                }
            }
            write_json_frame_deadline(
                &mut stream,
                &PeerResponse::Chunks { chunks: metas },
                write_deadline,
            )?;
            for payload in payloads {
                write_all_deadline(&mut stream, &payload, write_deadline)?;
            }
            stream.set_deadline(write_deadline);
            stream.flush()?;
        }
        PeerOp::Purge { scope, fence_ms } => match handler.handle_purge(&scope, fence_ms) {
            Ok((chunks_removed, bytes_freed)) => {
                write_json_frame_deadline(
                    &mut stream,
                    &PeerResponse::Purged {
                        chunks_removed,
                        bytes_freed,
                    },
                    write_deadline,
                )?;
            }
            Err(msg) => {
                write_json_frame_deadline(
                    &mut stream,
                    &PeerResponse::Error {
                        code: "purge_failed".into(),
                        message: msg,
                    },
                    write_deadline,
                )?;
            }
        },
    }

    Ok(())
}

/// Runs `f` over `items` in bounded parallel batches using scoped OS threads so peer network I/O
/// never competes with Rayon's CPU compression workers.
fn fanout_bounded<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    if items.len() <= 1 {
        return items.iter().map(&f).collect();
    }
    let mut out = Vec::with_capacity(items.len());
    for batch in items.chunks(MAX_PEER_FANOUT_THREADS) {
        thread::scope(|s| {
            let handles: Vec<_> = batch.iter().map(|item| s.spawn(|| f(item))).collect();
            for h in handles {
                out.push(h.join().expect("peer fanout worker panicked"));
            }
        });
    }
    out
}

fn remaining_until(deadline: Instant) -> io::Result<Duration> {
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "peer RPC deadline exceeded",
        ));
    }
    Ok(rem)
}

fn apply_deadline(stream: &TcpStream, deadline: Instant) -> io::Result<()> {
    let rem = remaining_until(deadline)?;
    stream.set_read_timeout(Some(rem))?;
    stream.set_write_timeout(Some(rem))?;
    Ok(())
}

fn resolve_addr_bounded(addr: &str, timeout: Duration) -> io::Result<SocketAddr> {
    if let Ok(sock_addr) = addr.parse::<SocketAddr>() {
        return Ok(sock_addr);
    }
    let addr_owned = addr.to_owned();
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let res = addr_owned.to_socket_addrs().and_then(|mut it| {
            it.next().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "no resolved socket address")
            })
        });
        let _ = tx.send(res);
    });
    match rx.recv_timeout(timeout) {
        Ok(res) => res,
        Err(_) => Err(io::Error::new(
            io::ErrorKind::TimedOut,
            format!("DNS resolution timed out for {addr}"),
        )),
    }
}

fn summarize_node(node_id: String, present: Option<&[bool]>) -> NodePrefixMatch {
    match present {
        Some(bits) => {
            let matched_prefix = bits.iter().take_while(|&&b| b).count() as u32;
            let total_present = bits.iter().filter(|&&b| b).count() as u32;
            NodePrefixMatch {
                node_id,
                matched_prefix_chunks: matched_prefix,
                total_present_chunks: total_present,
                reachable: true,
            }
        }
        None => NodePrefixMatch {
            node_id,
            matched_prefix_chunks: 0,
            total_present_chunks: 0,
            reachable: false,
        },
    }
}

fn write_all_deadline(
    stream: &mut PeerStream,
    mut buf: &[u8],
    deadline: Instant,
) -> io::Result<()> {
    stream.set_deadline(deadline);
    while !buf.is_empty() {
        let _ = remaining_until(deadline)?;
        match stream.write(buf) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "peer closed connection during write",
                ));
            }
            Ok(n) => buf = &buf[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn read_exact_deadline(
    stream: &mut PeerStream,
    mut buf: &mut [u8],
    deadline: Instant,
) -> io::Result<()> {
    stream.set_deadline(deadline);
    while !buf.is_empty() {
        let _ = remaining_until(deadline)?;
        match stream.read(buf) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "peer closed connection during read",
                ));
            }
            Ok(n) => {
                let (_, rest) = buf.split_at_mut(n);
                buf = rest;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn write_json_frame_deadline<T: Serialize>(
    stream: &mut PeerStream,
    msg: &T,
    deadline: Instant,
) -> io::Result<()> {
    let body = serde_json::to_vec(msg).map_err(io::Error::other)?;
    if body.len() > MAX_PEER_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "peer frame exceeds MAX_PEER_HEADER_BYTES",
        ));
    }
    let len = u32::try_from(body.len()).map_err(io::Error::other)?;
    write_all_deadline(stream, &len.to_le_bytes(), deadline)?;
    write_all_deadline(stream, &body, deadline)?;
    stream.set_deadline(deadline);
    stream.flush()
}

fn read_json_frame_deadline<T: for<'de> Deserialize<'de>>(
    stream: &mut PeerStream,
    deadline: Instant,
) -> io::Result<T> {
    let mut hdr = [0u8; 4];
    read_exact_deadline(stream, &mut hdr, deadline)?;
    let len = u32::from_le_bytes(hdr) as usize;
    if len == 0 || len > MAX_PEER_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid peer frame size: {len}"),
        ));
    }
    let mut buf = vec![0u8; len];
    read_exact_deadline(stream, &mut buf, deadline)?;
    serde_json::from_slice(&buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgen::{BasicConstraints, CertificateParams, IsCa, KeyPair, SanType};
    use std::fs;
    use std::net::{IpAddr, Ipv4Addr};

    fn mint_test_certs(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let write_pem = |name: &str, pem: &str, mode: u32| -> PathBuf {
            let p = dir.join(name);
            fs::write(&p, pem.as_bytes()).unwrap();
            #[cfg(unix)]
            fs::set_permissions(&p, fs::Permissions::from_mode(mode)).unwrap();
            p
        };
        let mut ca_params = CertificateParams::default();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let ca_kp = KeyPair::generate().unwrap();
        let ca_cert = ca_params.self_signed(&ca_kp).unwrap();
        let ca_path = write_pem("ca.pem", &ca_cert.pem(), 0o644);

        let mut leaf_params = CertificateParams::new(vec!["peer.internal".to_string()]).unwrap();
        leaf_params
            .subject_alt_names
            .push(SanType::IpAddress(IpAddr::V4(Ipv4Addr::LOCALHOST)));
        let leaf_kp = KeyPair::generate().unwrap();
        let leaf_cert = leaf_params.signed_by(&leaf_kp, &ca_cert, &ca_kp).unwrap();
        let cert_path = write_pem("leaf.crt", &leaf_cert.pem(), 0o644);
        let key_path = write_pem("leaf.key", &leaf_kp.serialize_pem(), 0o600);
        (ca_path, cert_path, key_path)
    }

    #[test]
    fn tls_pem_and_host_extraction_validation() {
        let dir = std::env::temp_dir().join(format!("skv_peer_tls_val_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (ca_path, cert_path, key_path) = mint_test_certs(&dir);

        // Bracketed IPv6, IPv4, and DNS extraction.
        assert!(matches!(
            server_name_for_peer_addr("[::1]:7755").unwrap(),
            ServerName::IpAddress(_)
        ));
        assert!(matches!(
            server_name_for_peer_addr("127.0.0.1:7755").unwrap(),
            ServerName::IpAddress(_)
        ));
        assert!(matches!(
            server_name_for_peer_addr("node-b.internal:7755").unwrap(),
            ServerName::DnsName(_)
        ));
        assert!(server_name_for_peer_addr("[::1").is_err());

        // Strict exact key mode: 0700, 0500, and special-bit modes (e.g. 01600) must be rejected;
        // only exact 0600 or 0400 are allowed.
        for bad_mode in [0o700u32, 0o500u32, 0o1600u32] {
            let bad_key = dir.join(format!("key_{bad_mode:04o}.pem"));
            fs::copy(&key_path, &bad_key).unwrap();
            #[cfg(unix)]
            fs::set_permissions(&bad_key, fs::Permissions::from_mode(bad_mode)).unwrap();
            assert!(
                load_pem_private_key(&bad_key).is_err(),
                "private key with mode {bad_mode:04o} must be rejected"
            );
        }

        let key_0400 = dir.join("key0400.pem");
        fs::copy(&key_path, &key_0400).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&key_0400, fs::Permissions::from_mode(0o400)).unwrap();
        assert!(load_pem_private_key(&key_0400).is_ok());

        // Empty, malformed, and oversized (> 4 MiB) PEMs fail closed.
        let empty = dir.join("empty.pem");
        fs::write(&empty, b"").unwrap();
        assert!(load_pem_certs(&empty).is_err());

        let malformed = dir.join("malformed.pem");
        fs::write(&malformed, b"not a pem block").unwrap();
        assert!(load_pem_certs(&malformed).is_err());

        let oversized = dir.join("oversized.pem");
        fs::write(&oversized, vec![b'A'; (MAX_TLS_PEM_BYTES as usize) + 16]).unwrap();
        assert!(load_pem_certs(&oversized).is_err());

        // Invalid SNI fails validation immediately.
        let bad_sni = PeerTlsConfig {
            cert_path: None,
            key_path: None,
            ca_path: Some(ca_path.clone()),
            server_name: Some("bad host name!".into()),
        };
        assert!(bad_sni.build_client_config().is_err());

        // Server-only TLS (no ca_path on server -> client needs only ca_path, no client cert).
        let server_only = PeerTlsConfig {
            cert_path: Some(cert_path),
            key_path: Some(key_path),
            ca_path: None,
            server_name: None,
        };
        let client_only = PeerTlsConfig {
            cert_path: None,
            key_path: None,
            ca_path: Some(ca_path),
            server_name: None,
        };
        assert!(server_only.build_server_config().is_ok());
        assert!(client_only.build_client_config().is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tls_absolute_deadlines_bound_fragmented_handshake_records_and_blocked_writes() {
        let dir = std::env::temp_dir().join(format!("skv_peer_tls_dl_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (ca_path, cert_path, key_path) = mint_test_certs(&dir);
        let server_cfg = PeerTlsConfig {
            cert_path: Some(cert_path),
            key_path: Some(key_path),
            ca_path: None,
            server_name: None,
        }
        .build_server_config()
        .unwrap();
        let (client_cfg, _) = PeerTlsConfig {
            cert_path: None,
            key_path: None,
            ca_path: Some(ca_path),
            server_name: None,
        }
        .build_client_config()
        .unwrap();

        // 1. Fragmented valid TLS ClientHello record (trickled 1 byte every 40ms) MUST time out
        //    strictly near 250ms with TimedOut/WouldBlock, NOT reject early as invalid TLS and
        //    NOT reset the timeout on every byte!
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let sni = server_name_for_peer_addr(&addr.to_string()).unwrap();
            let mut probe_client = ClientConnection::new(Arc::clone(&client_cfg), sni).unwrap();
            let mut valid_client_hello = Vec::new();
            probe_client.write_tls(&mut valid_client_hello).unwrap();
            assert!(
                valid_client_hello.len() > 40,
                "expected full rustls ClientHello record"
            );
            let trickle = thread::spawn(move || {
                let mut client = TcpStream::connect(addr).unwrap();
                let _ = client.set_nodelay(true);
                // Trickle a strict prefix of the valid ClientHello record so rustls stays in
                // handshake read loops waiting for the remaining bytes of the record.
                let prefix_len = valid_client_hello.len().min(40);
                for &b in &valid_client_hello[..prefix_len] {
                    if client.write_all(&[b]).is_err() {
                        break;
                    }
                    let _ = client.flush();
                    thread::sleep(Duration::from_millis(40));
                }
            });
            let (srv_tcp, _) = listener.accept().unwrap();
            let t0 = Instant::now();
            let deadline = t0 + Duration::from_millis(250);
            let conn = ServerConnection::new(Arc::clone(&server_cfg)).unwrap();
            let mut s = PeerStream::TlsServer(Box::new(rustls::StreamOwned::new(
                conn,
                DeadlineTcpStream::new(srv_tcp, deadline),
            )));
            let err = s
                .complete_handshake_deadline(deadline)
                .expect_err("fragmented valid handshake must time out at deadline");
            let elapsed = t0.elapsed();
            assert!(
                matches!(
                    err.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ),
                "expected timeout error on fragmented handshake, got: {err:?}"
            );
            assert!(
                elapsed >= Duration::from_millis(200) && elapsed < Duration::from_millis(700),
                "fragmented handshake fell outside absolute deadline window: {elapsed:?}"
            );
            drop(s);
            let _ = trickle.join();
        }

        // 2. Fragmented valid encrypted TLS application record (trickled 2 bytes every 40ms across
        //    multiple underlying reads) MUST time out strictly near 250ms with TimedOut/WouldBlock.
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let scfg = Arc::clone(&server_cfg);
            let srv_thread = thread::spawn(move || {
                let (mut srv_tcp, _) = listener.accept().unwrap();
                let _ = srv_tcp.set_nodelay(true);
                let mut sconn = ServerConnection::new(scfg).unwrap();
                while sconn.is_handshaking() {
                    if sconn.complete_io(&mut srv_tcp).is_err() {
                        return;
                    }
                }
                // Encrypt one valid TLS application record into an in-memory buffer, then trickle
                // its ciphertext 2 bytes at a time so rustls cannot assemble the record before the
                // client's 250ms absolute deadline expires.
                sconn.writer().write_all(&[0x42u8; 256]).unwrap();
                let mut encrypted_record = Vec::new();
                sconn.write_tls(&mut encrypted_record).unwrap();
                assert!(encrypted_record.len() > 256);
                for chunk in encrypted_record[..encrypted_record.len() - 1].chunks(2) {
                    if srv_tcp.write_all(chunk).is_err() {
                        break;
                    }
                    let _ = srv_tcp.flush();
                    thread::sleep(Duration::from_millis(40));
                }
            });

            let cli_tcp = TcpStream::connect(addr).unwrap();
            let hs_dl = Instant::now() + Duration::from_secs(5);
            let sni = server_name_for_peer_addr(&addr.to_string()).unwrap();
            let cconn = ClientConnection::new(Arc::clone(&client_cfg), sni).unwrap();
            let mut cs = PeerStream::TlsClient(Box::new(rustls::StreamOwned::new(
                cconn,
                DeadlineTcpStream::new(cli_tcp, hs_dl),
            )));
            cs.complete_handshake_deadline(hs_dl).unwrap();

            let t_read = Instant::now();
            let mut app_buf = [0u8; 256];
            let err =
                read_exact_deadline(&mut cs, &mut app_buf, t_read + Duration::from_millis(250))
                    .expect_err("fragmented encrypted TLS record read must time out");
            let read_elapsed = t_read.elapsed();
            assert!(
                matches!(
                    err.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ),
                "expected timeout error on fragmented app record, got: {err:?}"
            );
            assert!(
                read_elapsed >= Duration::from_millis(200)
                    && read_elapsed < Duration::from_millis(700),
                "fragmented app record read fell outside absolute deadline window: {read_elapsed:?}"
            );
            drop(cs);
            let _ = srv_thread.join();
        }

        // 3. Blocked TLS write into a full socket buffer with a non-reading peer MUST time out
        //    strictly near 250ms with TimedOut/WouldBlock.
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let scfg = Arc::clone(&server_cfg);
            let hold = Arc::new(AtomicBool::new(true));
            let hold_bg = Arc::clone(&hold);
            let srv_thread = thread::spawn(move || {
                let (srv_tcp, _) = listener.accept().unwrap();
                let dl = Instant::now() + Duration::from_secs(5);
                let conn = ServerConnection::new(scfg).unwrap();
                let mut s = PeerStream::TlsServer(Box::new(rustls::StreamOwned::new(
                    conn,
                    DeadlineTcpStream::new(srv_tcp, dl),
                )));
                s.complete_handshake_deadline(dl).unwrap();
                while hold_bg.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(25));
                }
            });

            let cli_tcp = TcpStream::connect(addr).unwrap();
            let hs_dl = Instant::now() + Duration::from_secs(5);
            let sni = server_name_for_peer_addr(&addr.to_string()).unwrap();
            let cconn = ClientConnection::new(Arc::clone(&client_cfg), sni).unwrap();
            let mut cs = PeerStream::TlsClient(Box::new(rustls::StreamOwned::new(
                cconn,
                DeadlineTcpStream::new(cli_tcp, hs_dl),
            )));
            cs.complete_handshake_deadline(hs_dl).unwrap();

            let t_write = Instant::now();
            let big = vec![0xABu8; 32 * 1024 * 1024];
            let err = write_all_deadline(&mut cs, &big, t_write + Duration::from_millis(250))
                .expect_err("blocked TLS write must time out");
            let write_elapsed = t_write.elapsed();
            assert!(
                matches!(
                    err.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ),
                "expected timeout error on blocked TLS write, got: {err:?}"
            );
            assert!(
                write_elapsed >= Duration::from_millis(200)
                    && write_elapsed < Duration::from_millis(900),
                "blocked TLS write fell outside absolute deadline window: {write_elapsed:?}"
            );

            hold.store(false, Ordering::Release);
            let _ = srv_thread.join();
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
