//! Opt-in authenticated TCP peer KV pool for multi-node `shardiokv` deployments.
//!
//! Disabled by default (single-host daemons open zero network sockets). When enabled via
//! `--peer-listen <ip:port>` and/or `--peer <host:port>`, daemons form a flat peer mesh
//! that transfers already-compressed [`EncodedChunk`] payloads over TCP without decompressing,
//! answers cross-node `BatchExists` / `StartLoad` lookups with fail-open timeouts, propagates
//! `Purge` requests when requested, and exposes per-node prefix affinity via `Locate`.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shardiokv_core::{
    ChannelKind, ChunkKey, CodecId, Digest32, EncodedChunk, NodePrefixMatch, PROTOCOL_VERSION,
    PurgeScope,
};

/// Maximum JSON header frame size over the peer TCP link (16 MiB).
const MAX_PEER_HEADER_BYTES: usize = 16 * 1024 * 1024;
/// Maximum single compressed chunk payload size over the peer TCP link (128 MiB).
const MAX_PEER_CHUNK_BYTES: usize = 128 * 1024 * 1024;
/// Maximum concurrent inbound peer TCP connections.
const MAX_PEER_CONNECTIONS: usize = 64;

type PeerChunkItem = Option<(EncodedChunk, Digest32)>;
type PeerBatchFetch = (Vec<usize>, Option<Vec<PeerChunkItem>>);

/// Backend callbacks supplied by the daemon server to handle inbound peer RPCs.
pub trait PeerHandler: Send + Sync + 'static {
    fn handle_exists(&self, keys: &[ChunkKey]) -> Vec<bool>;
    fn handle_get(&self, keys: &[ChunkKey]) -> Vec<Option<(EncodedChunk, Digest32)>>;
    fn handle_purge(&self, scope: &PurgeScope) -> (u64, u64);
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
    Exists { keys: Vec<ChunkKey> },
    Get { keys: Vec<ChunkKey> },
    Purge { scope: PurgeScope },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PeerChunkMeta {
    codec: CodecId,
    channel: ChannelKind,
    raw_bytes: usize,
    payload_len: usize,
    model_digest: Digest32,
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
pub struct PeerPool {
    peers: Vec<String>,
    token_hex: String,
    timeout: Duration,
    promote_to_local: bool,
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
        Self {
            peers,
            token_hex,
            timeout: Duration::from_millis(timeout_ms.max(50)),
            promote_to_local,
            peer_hits: AtomicU64::new(0),
            peer_misses: AtomicU64::new(0),
            peer_bytes_received: AtomicU64::new(0),
            peer_errors: AtomicU64::new(0),
        }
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

    /// Probes all configured peers in parallel for `keys` and returns element-wise logical OR.
    /// Unreachable or timed-out peers fail open as misses.
    pub fn batch_exists_any(&self, keys: &[ChunkKey]) -> Vec<bool> {
        let mut combined = vec![false; keys.len()];
        if self.peers.is_empty() || keys.is_empty() {
            return combined;
        }
        let per_peer: Vec<Option<Vec<bool>>> = self
            .peers
            .par_iter()
            .map(|addr| self.rpc_exists(addr, keys))
            .collect();
        for res in per_peer.into_iter().flatten() {
            for (dst, src) in combined.iter_mut().zip(res) {
                *dst |= src;
            }
        }
        combined
    }

    /// Evaluates prefix locality across `"local"` and every configured peer in parallel.
    pub fn locate_all(&self, local_present: &[bool], keys: &[ChunkKey]) -> Vec<NodePrefixMatch> {
        let mut out = Vec::with_capacity(1 + self.peers.len());
        out.push(summarize_node("local".to_owned(), Some(local_present)));
        if self.peers.is_empty() {
            return out;
        }
        let remote: Vec<NodePrefixMatch> = self
            .peers
            .par_iter()
            .map(|addr| {
                let res = self.rpc_exists(addr, keys);
                summarize_node(addr.clone(), res.as_deref())
            })
            .collect();
        out.extend(remote);
        out
    }

    /// Fetches compressed `EncodedChunk`s for `missing_keys` from peers without decompressing.
    ///
    /// - Single peer: 1-RTT direct `PeerOp::Get`.
    /// - Multiple peers: parallel `PeerOp::Exists` to assign each key to an owning peer, followed
    ///   by parallel `PeerOp::Get` only to owning peers (zero duplicate payload transfers).
    pub fn fetch_missing(
        &self,
        missing_keys: &[ChunkKey],
    ) -> Vec<Option<(EncodedChunk, Digest32)>> {
        let mut out: Vec<Option<(EncodedChunk, Digest32)>> = vec![None; missing_keys.len()];
        if self.peers.is_empty() || missing_keys.is_empty() {
            return out;
        }

        if self.peers.len() == 1 {
            if let Some(fetched) = self.rpc_get(&self.peers[0], missing_keys) {
                for (dst, item) in out.iter_mut().zip(fetched) {
                    if let Some((chunk, md)) = item {
                        self.peer_hits.fetch_add(1, Ordering::Relaxed);
                        self.peer_bytes_received
                            .fetch_add(chunk.payload.len() as u64, Ordering::Relaxed);
                        *dst = Some((chunk, md));
                    } else {
                        self.peer_misses.fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else {
                self.peer_misses
                    .fetch_add(missing_keys.len() as u64, Ordering::Relaxed);
            }
            return out;
        }

        // Multi-peer: parallel exists fan-out, then route each key to its first owning peer.
        let exists_results: Vec<(usize, Option<Vec<bool>>)> = self
            .peers
            .par_iter()
            .enumerate()
            .map(|(pidx, addr)| (pidx, self.rpc_exists(addr, missing_keys)))
            .collect();

        let mut per_peer_assignments: HashMap<usize, Vec<(usize, ChunkKey)>> = HashMap::new();
        let mut assigned = vec![false; missing_keys.len()];
        for (pidx, maybe_present) in exists_results {
            let Some(present) = maybe_present else {
                continue;
            };
            for (kidx, &hit) in present.iter().enumerate() {
                if hit && !assigned[kidx] {
                    assigned[kidx] = true;
                    per_peer_assignments
                        .entry(pidx)
                        .or_default()
                        .push((kidx, missing_keys[kidx]));
                }
            }
        }

        let fetches: Vec<PeerBatchFetch> = per_peer_assignments
            .into_par_iter()
            .map(|(pidx, items)| {
                let indices: Vec<usize> = items.iter().map(|(i, _)| *i).collect();
                let keys: Vec<ChunkKey> = items.iter().map(|(_, k)| *k).collect();
                let resp = self.rpc_get(&self.peers[pidx], &keys);
                (indices, resp)
            })
            .collect();

        for (indices, maybe_chunks) in fetches {
            let Some(chunks) = maybe_chunks else {
                continue;
            };
            for (orig_idx, item) in indices.into_iter().zip(chunks) {
                if let Some((chunk, md)) = item {
                    self.peer_hits.fetch_add(1, Ordering::Relaxed);
                    self.peer_bytes_received
                        .fetch_add(chunk.payload.len() as u64, Ordering::Relaxed);
                    out[orig_idx] = Some((chunk, md));
                }
            }
        }

        let misses = out.iter().filter(|x| x.is_none()).count() as u64;
        if misses > 0 {
            self.peer_misses.fetch_add(misses, Ordering::Relaxed);
        }
        out
    }

    /// Fans out `PeerOp::Purge` in parallel across all peers and aggregates `(chunks_removed, bytes_freed)`.
    pub fn propagate_purge(&self, scope: &PurgeScope) -> (u64, u64) {
        if self.peers.is_empty() {
            return (0, 0);
        }
        let results: Vec<(u64, u64)> = self
            .peers
            .par_iter()
            .filter_map(|addr| self.rpc_purge(addr, scope))
            .collect();
        results
            .into_iter()
            .fold((0u64, 0u64), |(ac, ab), (c, b)| (ac + c, ab + b))
    }

    fn connect(&self, addr: &str) -> io::Result<TcpStream> {
        let sock_addr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no resolved address"))?;
        let stream = TcpStream::connect_timeout(&sock_addr, self.timeout)?;
        let _ = stream.set_nodelay(true);
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        Ok(stream)
    }

    fn rpc_exists(&self, addr: &str, keys: &[ChunkKey]) -> Option<Vec<bool>> {
        let res = (|| -> io::Result<Vec<bool>> {
            let mut stream = self.connect(addr)?;
            let req = PeerRequest {
                protocol_version: PROTOCOL_VERSION,
                token_hex: self.token_hex.clone(),
                op: PeerOp::Exists {
                    keys: keys.to_vec(),
                },
            };
            write_json_frame(&mut stream, &req)?;
            let resp: PeerResponse = read_json_frame(&mut stream)?;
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
            Ok(v) => Some(v),
            Err(_) => {
                self.peer_errors.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    fn rpc_get(
        &self,
        addr: &str,
        keys: &[ChunkKey],
    ) -> Option<Vec<Option<(EncodedChunk, Digest32)>>> {
        let res = (|| -> io::Result<Vec<Option<(EncodedChunk, Digest32)>>> {
            let mut stream = self.connect(addr)?;
            let req = PeerRequest {
                protocol_version: PROTOCOL_VERSION,
                token_hex: self.token_hex.clone(),
                op: PeerOp::Get {
                    keys: keys.to_vec(),
                },
            };
            write_json_frame(&mut stream, &req)?;
            let resp: PeerResponse = read_json_frame(&mut stream)?;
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
            let mut out = Vec::with_capacity(metas.len());
            for maybe_meta in metas {
                if let Some(meta) = maybe_meta {
                    if meta.payload_len > MAX_PEER_CHUNK_BYTES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "peer chunk exceeds maximum size",
                        ));
                    }
                    let mut payload = vec![0u8; meta.payload_len];
                    stream.read_exact(&mut payload)?;
                    out.push(Some((
                        EncodedChunk {
                            codec: meta.codec,
                            channel: meta.channel,
                            raw_bytes: meta.raw_bytes,
                            payload,
                        },
                        meta.model_digest,
                    )));
                } else {
                    out.push(None);
                }
            }
            Ok(out)
        })();
        match res {
            Ok(v) => Some(v),
            Err(_) => {
                self.peer_errors.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    fn rpc_purge(&self, addr: &str, scope: &PurgeScope) -> Option<(u64, u64)> {
        let res = (|| -> io::Result<(u64, u64)> {
            let mut stream = self.connect(addr)?;
            let req = PeerRequest {
                protocol_version: PROTOCOL_VERSION,
                token_hex: self.token_hex.clone(),
                op: PeerOp::Purge {
                    scope: scope.clone(),
                },
            };
            write_json_frame(&mut stream, &req)?;
            let resp: PeerResponse = read_json_frame(&mut stream)?;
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
            Ok(v) => Some(v),
            Err(_) => {
                self.peer_errors.fetch_add(1, Ordering::Relaxed);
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
        let listener = TcpListener::bind(listen_addr)?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_flag);
        let active_conns = Arc::new(AtomicUsize::new(0));
        let token_arc = Arc::new(token_hex);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let prev = active_conns.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_PEER_CONNECTIONS {
                            active_conns.fetch_sub(1, Ordering::AcqRel);
                            let mut s = stream;
                            let _ = write_json_frame(
                                &mut s,
                                &PeerResponse::Error {
                                    code: "too_many_connections".into(),
                                    message: "peer connection limit reached".into(),
                                },
                            );
                            continue;
                        }
                        let conns = Arc::clone(&active_conns);
                        let tok = Arc::clone(&token_arc);
                        let h = Arc::clone(&handler);
                        thread::spawn(move || {
                            let _guard = PeerConnGuard { conns };
                            let _ = handle_peer_connection(stream, &tok, h.as_ref());
                        });
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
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
    mut stream: TcpStream,
    expected_token_hex: &str,
    handler: &dyn PeerHandler,
) -> io::Result<()> {
    stream.set_nonblocking(false)?;
    let _ = stream.set_nodelay(true);
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;

    let req: PeerRequest = match read_json_frame(&mut stream) {
        Ok(r) => r,
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
        Err(e) => {
            let _ = write_json_frame(
                &mut stream,
                &PeerResponse::Error {
                    code: "bad_request".into(),
                    message: e.to_string(),
                },
            );
            return Ok(());
        }
    };

    if req.protocol_version != PROTOCOL_VERSION {
        let _ = write_json_frame(
            &mut stream,
            &PeerResponse::Error {
                code: "version_mismatch".into(),
                message: format!(
                    "expected protocol {PROTOCOL_VERSION}, got {}",
                    req.protocol_version
                ),
            },
        );
        return Ok(());
    }

    if !constant_time_eq(req.token_hex.as_bytes(), expected_token_hex.as_bytes()) {
        let _ = write_json_frame(
            &mut stream,
            &PeerResponse::Error {
                code: "unauthorized".into(),
                message: "invalid peer token".into(),
            },
        );
        return Ok(());
    }

    match req.op {
        PeerOp::Exists { keys } => {
            let present = handler.handle_exists(&keys);
            write_json_frame(&mut stream, &PeerResponse::Exists { present })?;
        }
        PeerOp::Get { keys } => {
            let found = handler.handle_get(&keys);
            let mut metas = Vec::with_capacity(found.len());
            let mut payloads = Vec::new();
            for item in found {
                if let Some((chunk, model_digest)) = item {
                    metas.push(Some(PeerChunkMeta {
                        codec: chunk.codec,
                        channel: chunk.channel,
                        raw_bytes: chunk.raw_bytes,
                        payload_len: chunk.payload.len(),
                        model_digest,
                    }));
                    payloads.push(chunk.payload);
                } else {
                    metas.push(None);
                }
            }
            write_json_frame(&mut stream, &PeerResponse::Chunks { chunks: metas })?;
            for payload in payloads {
                stream.write_all(&payload)?;
            }
            stream.flush()?;
        }
        PeerOp::Purge { scope } => {
            let (chunks_removed, bytes_freed) = handler.handle_purge(&scope);
            write_json_frame(
                &mut stream,
                &PeerResponse::Purged {
                    chunks_removed,
                    bytes_freed,
                },
            )?;
        }
    }

    Ok(())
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

fn write_json_frame<T: Serialize>(stream: &mut TcpStream, msg: &T) -> io::Result<()> {
    let body = serde_json::to_vec(msg).map_err(io::Error::other)?;
    if body.len() > MAX_PEER_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "peer frame exceeds MAX_PEER_HEADER_BYTES",
        ));
    }
    let len = u32::try_from(body.len()).map_err(io::Error::other)?;
    stream.write_all(&len.to_le_bytes())?;
    stream.write_all(&body)?;
    stream.flush()
}

fn read_json_frame<T: for<'de> Deserialize<'de>>(stream: &mut TcpStream) -> io::Result<T> {
    let mut hdr = [0u8; 4];
    stream.read_exact(&mut hdr)?;
    let len = u32::from_le_bytes(hdr) as usize;
    if len == 0 || len > MAX_PEER_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid peer frame size: {len}"),
        ));
    }
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf)?;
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
