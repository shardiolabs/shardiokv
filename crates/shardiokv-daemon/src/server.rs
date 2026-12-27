//! Authenticated UDS control server with `SO_PEERCRED` + launch-token verification,
//! per-connection `(conn_id, pool_id)` zero-copy `memfd` (`SCM_RIGHTS`) pools,
//! bounded connection/tracker state, and lock-free parallel Rayon encode/decode.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use shardiokv_core::{
    CodecId, PROTOCOL_VERSION, PoolKind, RetentionMode, WireRequest, WireResponse,
};

use crate::arena::{ArenaConfig, ArenaError, KvArena};
use crate::codecs::{decode_with_codec, encode_with_codec};
use crate::cuda_ipc::CudaIpcPool;
use crate::kvtc::{KvtcCalibration, KvtcPerLayerRustCodec};
use crate::shm::{MappedPool, ShmError, recv_frame_with_fd, send_frame_with_fd, verify_peer_uid};
use crate::sparse::{SparseSessionStore, execute_sparse_decode_plan};

/// Maximum control frame size (16 MiB).
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Backpressure cap on uncompressed bytes queued in async background save workers (2 GiB).
const MAX_INFLIGHT_SAVE_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Maximum simultaneous client connections accepted by the daemon.
const MAX_CONNECTIONS: usize = 128;
/// Bounded FIFO history for completed async saves (`(conn_id, op_id)`).
const MAX_COMPLETED_SAVES: usize = 4096;
/// Bounded FIFO history for completed async sparse prefetches (`(conn_id, prefetch_id)`).
const MAX_COMPLETED_PREFETCHES: usize = 1024;
/// Maximum age of an uncollected async sparse prefetch before automatic eviction.
const PREFETCH_TTL: Duration = Duration::from_secs(60);

#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub socket_path: PathBuf,
    pub launch_token_hex: String,
    pub l1_capacity_bytes: u64,
    pub per_salt_quota_bytes: Option<u64>,
    pub l2_dir: Option<PathBuf>,
    /// Optional cap on total bytes stored in `l2_dir`.
    pub l2_max_bytes: Option<u64>,
    pub retention: RetentionMode,
    pub codec: CodecId,
    pub head_dim: usize,
    pub n_kv_heads: usize,
    pub slot_bytes: usize,
    /// Optional path to a `.skvcalib` file when `codec == CodecId::KvtcPerLayer`.
    pub kvtc_calib_path: Option<PathBuf>,
    /// Whether `KvtcPerLayerRustCodec` may initialize a CUDA/cuBLAS context (false = CPU-only).
    pub kvtc_use_gpu: bool,
}

enum PoolBackend {
    Memfd(MappedPool),
    CudaIpc(CudaIpcPool),
}

impl PoolBackend {
    fn gather_slots(&self, slot_ids: &[u32], slot_bytes: usize) -> Result<Vec<u8>, ShmError> {
        match self {
            Self::Memfd(p) => p.gather_slots(slot_ids, slot_bytes),
            Self::CudaIpc(p) => p.gather_slots(slot_ids, slot_bytes),
        }
    }

    fn scatter_slots(
        &mut self,
        slot_ids: &[u32],
        slot_bytes: usize,
        src: &[u8],
    ) -> Result<(), ShmError> {
        match self {
            Self::Memfd(p) => p.scatter_slots(slot_ids, slot_bytes, src),
            Self::CudaIpc(p) => p.scatter_slots(slot_ids, slot_bytes, src),
        }
    }
}

struct RegisteredPool {
    pool: PoolBackend,
    slot_bytes: Option<usize>,
}

#[derive(Default)]
struct SaveTracker {
    in_flight_ops: usize,
    in_flight_bytes: usize,
    completed: HashMap<(u64, u64), Result<(u64, u64), String>>,
    completed_order: VecDeque<(u64, u64)>,
}

impl SaveTracker {
    fn record(&mut self, key: (u64, u64), outcome: Result<(u64, u64), String>) {
        if self.completed.insert(key, outcome).is_none() {
            self.completed_order.push_back(key);
        }
        while self.completed_order.len() > MAX_COMPLETED_SAVES {
            if let Some(old) = self.completed_order.pop_front() {
                self.completed.remove(&old);
            }
        }
    }

    fn take(&mut self, key: (u64, u64)) -> Option<Result<(u64, u64), String>> {
        self.completed.remove(&key)
    }

    fn clear_conn(&mut self, conn_id: u64) {
        self.completed.retain(|&(cid, _), _| cid != conn_id);
        self.completed_order.retain(|&(cid, _)| cid != conn_id);
    }
}

#[derive(Default)]
struct PrefetchTracker {
    in_flight_ops: usize,
    completed: HashMap<(u64, u64), (Instant, WireResponse)>,
    completed_order: VecDeque<(u64, u64)>,
}

impl PrefetchTracker {
    fn prune(&mut self, now: Instant) {
        while let Some(&front) = self.completed_order.front() {
            let expired = match self.completed.get(&front) {
                Some((ts, _)) => now.saturating_duration_since(*ts) >= PREFETCH_TTL,
                None => true,
            };
            if expired || self.completed.len() > MAX_COMPLETED_PREFETCHES {
                self.completed_order.pop_front();
                self.completed.remove(&front);
            } else {
                break;
            }
        }
    }

    fn record(&mut self, key: (u64, u64), resp: WireResponse) {
        let now = Instant::now();
        if self.completed.insert(key, (now, resp)).is_none() {
            self.completed_order.push_back(key);
        }
        self.prune(now);
    }

    fn take(&mut self, key: (u64, u64)) -> Option<WireResponse> {
        self.completed.remove(&key).map(|(_, resp)| resp)
    }

    fn clear_conn(&mut self, conn_id: u64) {
        self.completed.retain(|&(cid, _), _| cid != conn_id);
        self.completed_order.retain(|&(cid, _)| cid != conn_id);
    }
}

struct DaemonState {
    arena: KvArena,
    sparse: SparseSessionStore,
    /// Per-connection scoped `memfd` pools (`(conn_id, pool_id)`) so multi-GPU TP ranks and
    /// concurrent C-ABI clients registering identical `pool_id`s never collide.
    pools: HashMap<(u64, u32), RegisteredPool>,
}

struct SharedDaemon {
    cfg: DaemonConfig,
    kvtc: Option<KvtcPerLayerRustCodec>,
    next_conn_id: AtomicU64,
    active_conns: AtomicUsize,
    state: Mutex<DaemonState>,
    saves: (Mutex<SaveTracker>, Condvar),
    prefetches: (Mutex<PrefetchTracker>, Condvar),
}

impl SharedDaemon {
    /// Wait until all in-flight background `StartSave` compression jobs have committed to `arena`.
    fn wait_all_saves(&self) {
        let (lock, cvar) = &self.saves;
        let mut tr = lock.lock().unwrap();
        while tr.in_flight_ops > 0 {
            tr = cvar.wait(tr).unwrap();
        }
    }

    /// Wait until all in-flight background `SparsePrefetchStart` jobs finish before pool unregister or purge.
    fn wait_all_prefetches(&self) {
        let (lock, cvar) = &self.prefetches;
        let mut tr = lock.lock().unwrap();
        while tr.in_flight_ops > 0 {
            tr = cvar.wait(tr).unwrap();
        }
    }
}

struct ConnGuard {
    conn_id: u64,
    shared: Arc<SharedDaemon>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        // Ensure no background prefetch worker still scatters into this connection's pools.
        self.shared.wait_all_prefetches();
        {
            let mut st = self.shared.state.lock().unwrap();
            st.pools.retain(|&(cid, _), _| cid != self.conn_id);
        }
        {
            let (lock, _) = &self.shared.saves;
            lock.lock().unwrap().clear_conn(self.conn_id);
        }
        {
            let (lock, _) = &self.shared.prefetches;
            lock.lock().unwrap().clear_conn(self.conn_id);
        }
        self.shared.active_conns.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Running `shardiokv` Unix Domain Socket server.
pub struct ShardioKvServer {
    socket_path: PathBuf,
    stop_flag: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl ShardioKvServer {
    /// Starts the daemon on `cfg.socket_path` (`0700` parent dir, `0600` socket).
    pub fn start(cfg: DaemonConfig) -> Result<Self, io::Error> {
        let arena = KvArena::new(ArenaConfig {
            l1_capacity_bytes: cfg.l1_capacity_bytes,
            per_salt_quota_bytes: cfg.per_salt_quota_bytes,
            l2_dir: cfg.l2_dir.clone(),
            l2_max_bytes: cfg.l2_max_bytes,
            retention: cfg.retention,
        })
        .map_err(|e| match e {
            ArenaError::ZeroRetentionForbidden => {
                io::Error::new(io::ErrorKind::PermissionDenied, e.to_string())
            }
            other => io::Error::other(other.to_string()),
        })?;

        let kvtc = if let Some(path) = &cfg.kvtc_calib_path {
            let calib = KvtcCalibration::load_file(path)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            Some(KvtcPerLayerRustCodec::with_gpu(calib, cfg.kvtc_use_gpu))
        } else {
            None
        };
        if cfg.codec == CodecId::KvtcPerLayer && kvtc.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CodecId::KvtcPerLayer requires --kvtc-calib <path>",
            ));
        }

        if let Some(parent) = cfg.socket_path.parent() {
            fs::create_dir_all(parent)?;
            fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
        }
        if cfg.socket_path.exists() {
            fs::remove_file(&cfg.socket_path)?;
        }

        let listener = UnixListener::bind(&cfg.socket_path)?;
        fs::set_permissions(&cfg.socket_path, fs::Permissions::from_mode(0o600))?;
        listener.set_nonblocking(true)?;

        let socket_path = cfg.socket_path.clone();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_flag);
        let sparse = SparseSessionStore::new(
            cfg.head_dim,
            cfg.n_kv_heads,
            cfg.l2_dir.clone(),
            cfg.l1_capacity_bytes,
            cfg.l2_max_bytes,
            cfg.per_salt_quota_bytes,
        );
        let shared = Arc::new(SharedDaemon {
            cfg,
            kvtc,
            next_conn_id: AtomicU64::new(1),
            active_conns: AtomicUsize::new(0),
            state: Mutex::new(DaemonState {
                arena,
                sparse,
                pools: HashMap::new(),
            }),
            saves: (Mutex::new(SaveTracker::default()), Condvar::new()),
            prefetches: (Mutex::new(PrefetchTracker::default()), Condvar::new()),
        });

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _addr)) => {
                        let prev = shared.active_conns.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_CONNECTIONS {
                            shared.active_conns.fetch_sub(1, Ordering::AcqRel);
                            let _ = send_resp(
                                &stream,
                                &WireResponse::Error {
                                    code: "too_many_connections".into(),
                                    message: format!(
                                        "daemon connection limit ({MAX_CONNECTIONS}) reached"
                                    ),
                                },
                            );
                            continue;
                        }
                        let conn_id = shared.next_conn_id.fetch_add(1, Ordering::Relaxed);
                        let sh = Arc::clone(&shared);
                        thread::spawn(move || {
                            let _guard = ConnGuard {
                                conn_id,
                                shared: Arc::clone(&sh),
                            };
                            let _ = handle_connection(stream, sh, conn_id);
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
            socket_path,
            stop_flag,
            handle: Some(handle),
        })
    }

    #[must_use]
    pub fn socket_path(&self) -> &PathBuf {
        &self.socket_path
    }

    /// Gracefully stops the listener thread and removes the socket file.
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = fs::remove_file(&self.socket_path);
    }
}

impl Drop for ShardioKvServer {
    fn drop(&mut self) {
        self.stop();
    }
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

fn handle_connection(
    stream: UnixStream,
    shared: Arc<SharedDaemon>,
    conn_id: u64,
) -> io::Result<()> {
    verify_peer_uid(&stream)?;
    stream.set_nonblocking(false)?;
    // Bound unauthenticated handshake to 10s and writes to 30s so hung peers cannot wedge threads.
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;

    let mut authenticated = false;
    let mut conn_codec = shared.cfg.codec;
    let (mut conn_head_dim, mut conn_n_kv_heads) = (shared.cfg.head_dim, shared.cfg.n_kv_heads);

    while let Some((frame, attached_fd)) = recv_frame_with_fd(&stream, MAX_FRAME_BYTES)? {
        let req: WireRequest = match serde_json::from_slice(&frame) {
            Ok(r) => r,
            Err(e) => {
                send_resp(
                    &stream,
                    &WireResponse::Error {
                        code: "bad_request".into(),
                        message: e.to_string(),
                    },
                )?;
                continue;
            }
        };

        if !authenticated {
            match req {
                WireRequest::Hello {
                    protocol_version,
                    launch_token_hex,
                    layout,
                    preferred_codec,
                    ..
                } => {
                    if protocol_version != PROTOCOL_VERSION {
                        send_resp(
                            &stream,
                            &WireResponse::Error {
                                code: "version_mismatch".into(),
                                message: format!(
                                    "expected protocol {PROTOCOL_VERSION}, got {protocol_version}"
                                ),
                            },
                        )?;
                        return Ok(());
                    }
                    if !constant_time_eq(
                        launch_token_hex.as_bytes(),
                        shared.cfg.launch_token_hex.as_bytes(),
                    ) {
                        send_resp(
                            &stream,
                            &WireResponse::Error {
                                code: "unauthorized".into(),
                                message: "invalid launch token".into(),
                            },
                        )?;
                        return Ok(());
                    }
                    authenticated = true;
                    // Authenticated engine workers stay connected across idle periods.
                    stream.set_read_timeout(None)?;
                    if layout.head_dim > 0 {
                        conn_head_dim = usize::from(layout.head_dim);
                    }
                    if layout.n_kv_heads > 0 {
                        conn_n_kv_heads = usize::from(layout.n_kv_heads);
                    }
                    conn_codec = if layout.engine_kind == "cli" {
                        shared.cfg.codec
                    } else {
                        match preferred_codec {
                            CodecId::Passthrough
                            | CodecId::Fp8E4m3
                            | CodecId::TurboQuant35
                            | CodecId::TurboQuant25 => preferred_codec,
                            CodecId::KvtcPerLayer if shared.kvtc.is_some() => CodecId::KvtcPerLayer,
                            _ => shared.cfg.codec,
                        }
                    };
                    send_resp(
                        &stream,
                        &WireResponse::HelloAck {
                            protocol_version: PROTOCOL_VERSION,
                            active_codec: conn_codec,
                            l1_capacity_bytes: shared.cfg.l1_capacity_bytes,
                            l2_enabled: shared.cfg.l2_dir.is_some(),
                            calib_digest: shared.kvtc.as_ref().map(|k| k.calib_digest()),
                        },
                    )?;
                }
                _ => {
                    send_resp(
                        &stream,
                        &WireResponse::Error {
                            code: "unauthenticated".into(),
                            message: "HELLO must be the first request".into(),
                        },
                    )?;
                    return Ok(());
                }
            }
            continue;
        }

        let resp = dispatch(
            req,
            attached_fd,
            &shared,
            conn_id,
            conn_codec,
            conn_head_dim,
            conn_n_kv_heads,
        );
        send_resp(&stream, &resp)?;
    }

    Ok(())
}

fn dispatch(
    req: WireRequest,
    attached_fd: Option<std::os::unix::io::OwnedFd>,
    shared: &Arc<SharedDaemon>,
    conn_id: u64,
    conn_codec: CodecId,
    conn_head_dim: usize,
    conn_n_kv_heads: usize,
) -> WireResponse {
    match req {
        WireRequest::Hello { .. } => WireResponse::Error {
            code: "already_authenticated".into(),
            message: "HELLO already completed".into(),
        },
        WireRequest::RegisterPool {
            pool_id,
            kind,
            byte_len,
            ipc_handle,
            slot_bytes,
        } => match kind {
            PoolKind::Memfd => {
                let Some(fd) = attached_fd else {
                    return WireResponse::Error {
                        code: "missing_fd".into(),
                        message: "RegisterPool(Memfd) requires an SCM_RIGHTS fd".into(),
                    };
                };
                match MappedPool::from_fd(fd, byte_len as usize) {
                    Ok(pool) => {
                        shared.state.lock().unwrap().pools.insert(
                            (conn_id, pool_id),
                            RegisteredPool {
                                pool: PoolBackend::Memfd(pool),
                                slot_bytes: slot_bytes.filter(|&s| s > 0).map(|s| s as usize),
                            },
                        );
                        WireResponse::Ok
                    }
                    Err(e) => WireResponse::Error {
                        code: "mmap_failed".into(),
                        message: e.to_string(),
                    },
                }
            }
            PoolKind::CudaIpc => match CudaIpcPool::from_handle(&ipc_handle, byte_len as usize) {
                Ok(pool) => {
                    shared.state.lock().unwrap().pools.insert(
                        (conn_id, pool_id),
                        RegisteredPool {
                            pool: PoolBackend::CudaIpc(pool),
                            slot_bytes: slot_bytes.filter(|&s| s > 0).map(|s| s as usize),
                        },
                    );
                    WireResponse::Ok
                }
                Err(e) => WireResponse::Error {
                    code: "cuda_ipc_failed".into(),
                    message: e.to_string(),
                },
            },
        },
        WireRequest::UnregisterPool { pool_id } => {
            shared.wait_all_prefetches();
            shared
                .state
                .lock()
                .unwrap()
                .pools
                .remove(&(conn_id, pool_id));
            WireResponse::Ok
        }
        WireRequest::BatchExists { keys } => {
            shared.wait_all_saves();
            let mut st = shared.state.lock().unwrap();
            let present = keys.iter().map(|k| st.arena.contains_and_pin(k)).collect();
            WireResponse::ExistsResult { present }
        }
        WireRequest::StartSave { op_id, transfers } => {
            let codec_id = conn_codec;
            let default_slot_bytes = shared.cfg.slot_bytes;

            // Backpressure: bound raw uncompressed bytes queued across background workers.
            {
                let (lock, cvar) = &shared.saves;
                let mut tr = lock.lock().unwrap();
                while tr.in_flight_bytes >= MAX_INFLIGHT_SAVE_BYTES && tr.in_flight_ops > 0 {
                    tr = cvar.wait(tr).unwrap();
                }
            }

            // 1. Synchronously gather raw bytes out of memfd so the caller can reuse slots immediately.
            let mut gathered = Vec::with_capacity(transfers.len());
            let mut batch_raw_bytes: usize = 0;
            {
                let st = shared.state.lock().unwrap();
                for tr in transfers {
                    let raw = match st.pools.get(&(conn_id, tr.pool_id)) {
                        Some(reg) => {
                            let slot_bytes = reg.slot_bytes.unwrap_or(default_slot_bytes);
                            match reg.pool.gather_slots(&tr.slot_ids, slot_bytes) {
                                Ok(b) => b,
                                Err(e) => {
                                    return WireResponse::Error {
                                        code: "gather_failed".into(),
                                        message: e.to_string(),
                                    };
                                }
                            }
                        }
                        None => {
                            return WireResponse::Error {
                                code: "unknown_pool".into(),
                                message: format!("pool {} not registered", tr.pool_id),
                            };
                        }
                    };
                    batch_raw_bytes = batch_raw_bytes.saturating_add(raw.len());
                    gathered.push((tr, raw));
                }
            }

            if codec_id == CodecId::KvtcPerLayer
                && gathered
                    .iter()
                    .any(|(tr, _)| tr.channel == shardiokv_core::ChannelKind::AttentionKv)
                && shared.kvtc.is_none()
            {
                return WireResponse::Error {
                    code: "missing_calib".into(),
                    message: "KVTC codec requested without loaded .skvcalib".into(),
                };
            }

            // 2. Register in-flight job and offload multi-core compression + arena insert to Rayon.
            {
                let (lock, _) = &shared.saves;
                let mut tr = lock.lock().unwrap();
                tr.in_flight_ops += 1;
                tr.in_flight_bytes = tr.in_flight_bytes.saturating_add(batch_raw_bytes);
            }

            let sh = Arc::clone(shared);
            let save_key = (conn_id, op_id);
            rayon::spawn(move || {
                let kvtc_ref = sh.kvtc.as_ref();
                let encoded_res: Result<Vec<_>, String> = gathered
                    .into_par_iter()
                    .map(|(tr, raw)| {
                        let t0 = Instant::now();
                        let encoded = if codec_id == CodecId::KvtcPerLayer
                            && tr.channel == shardiokv_core::ChannelKind::AttentionKv
                        {
                            kvtc_ref
                                .expect("checked before spawn")
                                .encode_layer(
                                    tr.channel,
                                    usize::from(tr.layer_group_id),
                                    tr.rope_offset,
                                    &raw,
                                )
                                .map_err(|e| e.to_string())?
                        } else {
                            encode_with_codec(
                                codec_id,
                                tr.channel,
                                &raw,
                                conn_head_dim,
                                conn_n_kv_heads,
                            )
                            .map_err(|e| e.to_string())?
                        };
                        let elapsed_us = t0.elapsed().as_micros() as u64;
                        Ok((tr, encoded, elapsed_us))
                    })
                    .collect();

                let outcome: Result<(u64, u64), String> = match encoded_res {
                    Ok(items) => {
                        let mut st = sh.state.lock().unwrap();
                        let mut total_raw = 0u64;
                        let mut total_comp = 0u64;
                        let mut err_msg = None;
                        for (tr, encoded, elapsed_us) in items {
                            st.arena.record_encode_us(elapsed_us);
                            total_raw += encoded.raw_bytes as u64;
                            total_comp += encoded.payload.len() as u64;
                            if let Err(e) =
                                st.arena
                                    .insert(tr.key, &tr.cache_salt, tr.model_digest, encoded)
                            {
                                err_msg = Some(e.to_string());
                                break;
                            }
                        }
                        match err_msg {
                            Some(m) => Err(m),
                            None => Ok((total_raw, total_comp)),
                        }
                    }
                    Err(e) => Err(e),
                };

                let (lock, cvar) = &sh.saves;
                let mut tr = lock.lock().unwrap();
                tr.in_flight_ops = tr.in_flight_ops.saturating_sub(1);
                tr.in_flight_bytes = tr.in_flight_bytes.saturating_sub(batch_raw_bytes);
                tr.record(save_key, outcome);
                cvar.notify_all();
            });

            WireResponse::Ok
        }
        WireRequest::WaitSave { op_id, timeout_ms } => {
            let save_key = (conn_id, op_id);
            let (lock, cvar) = &shared.saves;
            let mut tr = lock.lock().unwrap();
            if timeout_ms == 0 {
                return match tr.take(save_key) {
                    Some(Ok((raw_bytes, compressed_bytes))) => WireResponse::SaveComplete {
                        raw_bytes,
                        compressed_bytes,
                    },
                    Some(Err(msg)) => WireResponse::Error {
                        code: "save_failed".into(),
                        message: msg,
                    },
                    None => WireResponse::SaveComplete {
                        raw_bytes: 0,
                        compressed_bytes: 0,
                    },
                };
            }
            let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
            while !tr.completed.contains_key(&save_key) && tr.in_flight_ops > 0 {
                let now = Instant::now();
                if now >= deadline {
                    return WireResponse::Error {
                        code: "wait_save_timeout".into(),
                        message: format!("save op {op_id} timed out after {timeout_ms}ms"),
                    };
                }
                let (guard, _) = cvar.wait_timeout(tr, deadline - now).unwrap();
                tr = guard;
            }
            match tr.take(save_key) {
                Some(Ok((raw_bytes, compressed_bytes))) => WireResponse::SaveComplete {
                    raw_bytes,
                    compressed_bytes,
                },
                Some(Err(msg)) => WireResponse::Error {
                    code: "save_failed".into(),
                    message: msg,
                },
                None => WireResponse::SaveComplete {
                    raw_bytes: 0,
                    compressed_bytes: 0,
                },
            }
        }
        WireRequest::StartLoad { transfers, .. } => {
            shared.wait_all_saves();
            let head_dim = conn_head_dim;
            let n_kv_heads = conn_n_kv_heads;
            let default_slot_bytes = shared.cfg.slot_bytes;

            // 1. Fetch all compressed chunks from the arena.
            let mut fetched = Vec::with_capacity(transfers.len());
            {
                let mut st = shared.state.lock().unwrap();
                for tr in transfers {
                    let encoded = match st.arena.get(&tr.key) {
                        Ok(Some(c)) => c,
                        Ok(None) => {
                            return WireResponse::Error {
                                code: "cache_miss".into(),
                                message: format!("chunk {} not found", tr.key.to_hex()),
                            };
                        }
                        Err(e) => {
                            return WireResponse::Error {
                                code: "arena_get_failed".into(),
                                message: e.to_string(),
                            };
                        }
                    };
                    if encoded.codec == CodecId::KvtcPerLayer && shared.kvtc.is_none() {
                        return WireResponse::Error {
                            code: "missing_calib".into(),
                            message: "KVTC chunk cannot decode without loaded .skvcalib".into(),
                        };
                    }
                    fetched.push((tr, encoded));
                }
            }

            // 2. Decode all chunks in parallel across CPU cores (or cuBLAS for KVTC) without holding state lock.
            let kvtc_ref = shared.kvtc.as_ref();
            let decoded_res: Result<Vec<_>, String> = fetched
                .into_par_iter()
                .map(|(tr, encoded)| {
                    let t0 = Instant::now();
                    let decoded = if encoded.codec == CodecId::KvtcPerLayer {
                        kvtc_ref
                            .expect("checked above")
                            .decode_layer(&encoded, Some(tr.rope_offset))
                            .map_err(|e| e.to_string())?
                    } else {
                        decode_with_codec(&encoded, head_dim, n_kv_heads)
                            .map_err(|e| e.to_string())?
                    };
                    let elapsed_us = t0.elapsed().as_micros() as u64;
                    Ok((tr, decoded, elapsed_us))
                })
                .collect();

            let decoded_items = match decoded_res {
                Ok(v) => v,
                Err(msg) => {
                    return WireResponse::Error {
                        code: "decode_failed".into(),
                        message: msg,
                    };
                }
            };

            // 3. Scatter decoded chunks back into this connection's registered memfd pools.
            let mut st = shared.state.lock().unwrap();
            for (tr, decoded, elapsed_us) in decoded_items {
                st.arena.record_decode_us(elapsed_us);
                let Some(reg) = st.pools.get_mut(&(conn_id, tr.pool_id)) else {
                    return WireResponse::Error {
                        code: "unknown_pool".into(),
                        message: format!("pool {} not registered", tr.pool_id),
                    };
                };
                let slot_bytes = reg.slot_bytes.unwrap_or(default_slot_bytes);
                if let Err(e) = reg.pool.scatter_slots(&tr.slot_ids, slot_bytes, &decoded) {
                    return WireResponse::Error {
                        code: "scatter_failed".into(),
                        message: e.to_string(),
                    };
                }
            }
            WireResponse::Ok
        }
        WireRequest::WaitLayer { .. } => WireResponse::Ok,
        WireRequest::Purge { scope } => {
            shared.wait_all_saves();
            shared.wait_all_prefetches();
            let mut st = shared.state.lock().unwrap();
            let (mut chunks_removed, bytes_freed) = st.arena.purge(&scope);
            match &scope {
                shardiokv_core::PurgeScope::Salt(salt) => {
                    chunks_removed += st.sparse.purge_salt(salt);
                }
                shardiokv_core::PurgeScope::Model(md) => {
                    chunks_removed += st.sparse.purge_model(*md);
                }
                shardiokv_core::PurgeScope::All => {
                    chunks_removed += st.sparse.purge_all();
                }
            }
            WireResponse::Purged {
                chunks_removed,
                bytes_freed,
            }
        }
        WireRequest::SparseAppendBlocks {
            session_id,
            layer_id,
            pool_id,
            slot_ids,
            token_offset,
            tokens_per_block,
            cache_salt,
            model_digest,
        } => {
            let mut st = shared.state.lock().unwrap();
            let default_slot_bytes = shared.cfg.slot_bytes;
            let codec_id = conn_codec;
            let mut blocks_raw = Vec::with_capacity(slot_ids.len());
            for &sid in &slot_ids {
                let raw = match st.pools.get(&(conn_id, pool_id)) {
                    Some(reg) => {
                        let slot_bytes = reg.slot_bytes.unwrap_or(default_slot_bytes);
                        match reg.pool.gather_slots(&[sid], slot_bytes) {
                            Ok(b) => b,
                            Err(e) => {
                                return WireResponse::Error {
                                    code: "gather_failed".into(),
                                    message: e.to_string(),
                                };
                            }
                        }
                    }
                    None => {
                        return WireResponse::Error {
                            code: "unknown_pool".into(),
                            message: format!("pool {pool_id} not registered"),
                        };
                    }
                };
                blocks_raw.push(raw);
            }
            match st.sparse.append_blocks(
                &session_id,
                &cache_salt,
                model_digest,
                layer_id,
                conn_head_dim,
                conn_n_kv_heads,
                &blocks_raw,
                token_offset,
                tokens_per_block,
                codec_id,
                shared.kvtc.as_ref(),
            ) {
                Ok((blocks_indexed, raw_bytes, compressed_bytes)) => {
                    WireResponse::SparseAppendAck {
                        blocks_indexed,
                        raw_bytes,
                        compressed_bytes,
                    }
                }
                Err(e) => WireResponse::Error {
                    code: "sparse_append_failed".into(),
                    message: e.to_string(),
                },
            }
        }
        WireRequest::SparseQueryBlocks {
            session_id,
            layer_id,
            query,
            top_ub,
            top_mid,
            expand_lo,
            expand_hi,
            pool_id,
            dst_slot_ids,
            cache_salt,
        } => run_sparse_query_and_scatter(
            shared,
            conn_id,
            &session_id,
            &cache_salt,
            layer_id,
            &query,
            top_ub,
            top_mid,
            expand_lo,
            expand_hi,
            pool_id,
            &dst_slot_ids,
        ),
        WireRequest::SparsePrefetchStart {
            prefetch_id,
            session_id,
            layer_id,
            query,
            top_ub,
            top_mid,
            expand_lo,
            expand_hi,
            pool_id,
            dst_slot_ids,
            cache_salt,
        } => {
            {
                let (lock, _) = &shared.prefetches;
                let mut tr = lock.lock().unwrap();
                tr.in_flight_ops += 1;
            }
            let sh = Arc::clone(shared);
            let pf_key = (conn_id, prefetch_id);
            rayon::spawn(move || {
                let resp = run_sparse_query_and_scatter(
                    &sh,
                    conn_id,
                    &session_id,
                    &cache_salt,
                    layer_id,
                    &query,
                    top_ub,
                    top_mid,
                    expand_lo,
                    expand_hi,
                    pool_id,
                    &dst_slot_ids,
                );
                let (lock, cvar) = &sh.prefetches;
                let mut tr = lock.lock().unwrap();
                tr.record(pf_key, resp);
                tr.in_flight_ops = tr.in_flight_ops.saturating_sub(1);
                cvar.notify_all();
            });
            WireResponse::Ok
        }
        WireRequest::SparsePrefetchWait {
            prefetch_id,
            timeout_ms,
        } => {
            let pf_key = (conn_id, prefetch_id);
            let (lock, cvar) = &shared.prefetches;
            let mut tr = lock.lock().unwrap();
            let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
            loop {
                if let Some(resp) = tr.take(pf_key) {
                    return resp;
                }
                if tr.in_flight_ops == 0 {
                    return WireResponse::Error {
                        code: "unknown_prefetch".into(),
                        message: format!("prefetch_id {prefetch_id} not found"),
                    };
                }
                let now = Instant::now();
                if now >= deadline {
                    return WireResponse::Error {
                        code: "prefetch_timeout".into(),
                        message: format!(
                            "prefetch_id {prefetch_id} timed out after {timeout_ms}ms"
                        ),
                    };
                }
                let (guard, _) = cvar.wait_timeout(tr, deadline - now).unwrap();
                tr = guard;
            }
        }
        WireRequest::Metrics => {
            // Non-blocking snapshot so health probes never stall behind background save workers.
            let st = shared.state.lock().unwrap();
            WireResponse::Metrics(st.arena.metrics())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_query_and_scatter(
    shared: &Arc<SharedDaemon>,
    conn_id: u64,
    session_id: &str,
    cache_salt: &[u8],
    layer_id: u16,
    query: &[f32],
    top_ub: usize,
    top_mid: usize,
    expand_lo: i32,
    expand_hi: i32,
    pool_id: u32,
    dst_slot_ids: &[u32],
) -> WireResponse {
    // 1. Hold state mutex only for the microseconds-scale 2-level Super-Box + DC-Box scan.
    let plan = {
        let st = shared.state.lock().unwrap();
        if !st.pools.contains_key(&(conn_id, pool_id)) {
            return WireResponse::Error {
                code: "unknown_pool".into(),
                message: format!("pool {pool_id} not registered"),
            };
        }
        match st.sparse.plan_query(
            session_id,
            cache_salt,
            layer_id,
            query,
            top_ub,
            top_mid,
            expand_lo,
            expand_hi,
            dst_slot_ids.len(),
        ) {
            Ok(p) => p,
            Err(e) => {
                return WireResponse::Error {
                    code: "sparse_query_failed".into(),
                    message: e.to_string(),
                };
            }
        }
    };

    // 2. Lock-free parallel NVMe pread (POSIX_FADV_DONTNEED) + Rayon codec decode.
    let qout = match execute_sparse_decode_plan(plan, shared.kvtc.as_ref()) {
        Ok(q) => q,
        Err(e) => {
            return WireResponse::Error {
                code: "sparse_query_failed".into(),
                message: e.to_string(),
            };
        }
    };

    // 3. Re-lock briefly to scatter decoded blocks into the caller's memfd slots.
    let mut st = shared.state.lock().unwrap();
    let Some(reg) = st.pools.get_mut(&(conn_id, pool_id)) else {
        return WireResponse::Error {
            code: "unknown_pool".into(),
            message: format!("pool {pool_id} not registered"),
        };
    };
    let slot_bytes = reg.slot_bytes.unwrap_or(shared.cfg.slot_bytes);
    let mut bytes_loaded = 0u64;
    for (raw, &slot) in qout.decoded_blocks.iter().zip(dst_slot_ids.iter()) {
        if let Err(e) = reg.pool.scatter_slots(&[slot], slot_bytes, raw) {
            return WireResponse::Error {
                code: "scatter_failed".into(),
                message: e.to_string(),
            };
        }
        bytes_loaded += raw.len() as u64;
    }

    let prune_ratio = if qout.total_blocks == 0 {
        0.0
    } else {
        1.0 - (qout.selected_blocks.len() as f32 / qout.total_blocks as f32)
    };

    WireResponse::SparseQueryResult {
        total_blocks: qout.total_blocks,
        selected_blocks: qout.selected_blocks,
        token_spans: qout.token_spans,
        bytes_loaded,
        prune_ratio,
    }
}

fn send_resp(stream: &UnixStream, resp: &WireResponse) -> io::Result<()> {
    let bytes = serde_json::to_vec(resp).map_err(io::Error::other)?;
    send_frame_with_fd(stream, &bytes, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shardiokv_core::{
        ChannelKind, ChunkKey, ChunkKeyInput, KvLayoutFingerprint, TransferSpec, chain_prefix_hash,
    };
    use std::ffi::CString;
    use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};

    fn create_memfd(size: usize) -> OwnedFd {
        let name = CString::new("shardiokv_test_pool").unwrap();
        let fd = unsafe { libc::memfd_create(name.as_ptr(), 0) };
        assert!(fd >= 0);
        let rc = unsafe { libc::ftruncate(fd, size as libc::off_t) };
        assert_eq!(rc, 0);
        unsafe { OwnedFd::from_raw_fd(fd) }
    }

    fn rpc(stream: &UnixStream, req: &WireRequest, fd: Option<i32>) -> WireResponse {
        let payload = serde_json::to_vec(req).unwrap();
        send_frame_with_fd(stream, &payload, fd).unwrap();
        let (resp_bytes, _) = recv_frame_with_fd(stream, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        serde_json::from_slice(&resp_bytes).unwrap()
    }

    fn base_cfg(
        sock: PathBuf,
        token: String,
        l2: Option<PathBuf>,
        slot_bytes: usize,
    ) -> DaemonConfig {
        DaemonConfig {
            socket_path: sock,
            launch_token_hex: token,
            l1_capacity_bytes: 2 * 1024 * 1024,
            per_salt_quota_bytes: Some(512 * 1024),
            l2_dir: l2,
            l2_max_bytes: None,
            retention: RetentionMode::Standard,
            codec: CodecId::TurboQuant35,
            head_dim: 128,
            n_kv_heads: 8,
            slot_bytes,
            kvtc_calib_path: None,
            kvtc_use_gpu: false,
        }
    }

    #[test]
    fn uds_memfd_e2e_save_sleep_wake_load_salt_isolation_and_purge() {
        let tmp = std::env::temp_dir().join(format!(
            "shardiokv_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sock = tmp.join("shardiokv.sock");
        let l2 = tmp.join("l2");
        let token = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string();

        let head_dim = 128usize;
        let slot_bytes = 64 * head_dim * 2; // 64 BF16 vectors per slot = 16 KiB
        let cfg = base_cfg(sock.clone(), token.clone(), Some(l2), slot_bytes);
        let mut srv = ShardioKvServer::start(cfg).unwrap();

        // 1. Unauthorized token must fail
        let bad_stream = UnixStream::connect(&sock).unwrap();
        let layout = KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "NHD".into(),
            tp_size: 1,
            kv_rank: 0,
            head_dim: head_dim as u16,
            n_kv_heads: 8,
        };
        let bad_ack = rpc(
            &bad_stream,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: "wrong".into(),
                engine_id: "vllm-test".into(),
                layout: layout.clone(),
                preferred_codec: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
            },
            None,
        );
        assert!(matches!(bad_ack, WireResponse::Error { code, .. } if code == "unauthorized"));

        // 2. Authenticated session + memfd registration
        let stream = UnixStream::connect(&sock).unwrap();
        let ack = rpc(
            &stream,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token,
                engine_id: "vllm-test".into(),
                layout: layout.clone(),
                preferred_codec: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
            },
            None,
        );
        assert!(matches!(
            ack,
            WireResponse::HelloAck {
                active_codec: CodecId::TurboQuant35,
                ..
            }
        ));

        let pool_bytes = slot_bytes * 8;
        let memfd = create_memfd(pool_bytes);
        let mut client_map = MappedPool::from_fd(memfd.try_clone().unwrap(), pool_bytes).unwrap();
        let mut attn_data = vec![0u8; slot_bytes * 2];
        let (chunks, _) = attn_data.as_chunks_mut::<2>();
        for (i, chunk) in chunks.iter_mut().enumerate() {
            let val = ((i % 97) as f32 - 48.0) * 0.05;
            let bits = (val.to_bits() >> 16) as u16;
            *chunk = bits.to_le_bytes();
        }
        let gdn_data: Vec<u8> = (0..slot_bytes).map(|i| (i % 251) as u8).collect();
        client_map
            .scatter_slots(&[0, 1], slot_bytes, &attn_data)
            .unwrap();
        client_map
            .scatter_slots(&[2], slot_bytes, &gdn_data)
            .unwrap();

        assert_eq!(
            rpc(
                &stream,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: pool_bytes as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(memfd.as_raw_fd()),
            ),
            WireResponse::Ok
        );

        let key_attn = ChunkKey::derive(
            &ChunkKeyInput {
                model_digest: [0x22; 32],
                layout_digest: layout.digest(),
                channel_kind: ChannelKind::AttentionKv,
                codec_id: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
                layer_group_id: 0,
                prefix_token_hash: chain_prefix_hash(None, &[10, 20, 30]),
                chunk_token_offset: 0,
                cache_salt: b"tenant-alpha",
            },
            RetentionMode::Standard,
        )
        .unwrap();
        let key_other_salt = ChunkKey::derive(
            &ChunkKeyInput {
                model_digest: [0x22; 32],
                layout_digest: layout.digest(),
                channel_kind: ChannelKind::AttentionKv,
                codec_id: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
                layer_group_id: 0,
                prefix_token_hash: chain_prefix_hash(None, &[10, 20, 30]),
                chunk_token_offset: 0,
                cache_salt: b"tenant-beta",
            },
            RetentionMode::Standard,
        )
        .unwrap();
        let key_gdn = ChunkKey::derive(
            &ChunkKeyInput {
                model_digest: [0x22; 32],
                layout_digest: layout.digest(),
                channel_kind: ChannelKind::RecurrentState,
                codec_id: CodecId::Passthrough,
                calib_digest: [0u8; 32],
                layer_group_id: 1,
                prefix_token_hash: chain_prefix_hash(None, &[10, 20, 30]),
                chunk_token_offset: 0,
                cache_salt: b"tenant-alpha",
            },
            RetentionMode::Standard,
        )
        .unwrap();

        // 3. Save attention KV (compressed) + GDN recurrent state (enforced lossless)
        assert_eq!(
            rpc(
                &stream,
                &WireRequest::StartSave {
                    op_id: 1,
                    transfers: vec![
                        TransferSpec {
                            key: key_attn,
                            channel: ChannelKind::AttentionKv,
                            pool_id: 1,
                            slot_ids: vec![0, 1],
                            layer_group_id: 0,
                            rope_offset: 0,
                            cache_salt: b"tenant-alpha".to_vec(),
                            model_digest: [0x22; 32],
                        },
                        TransferSpec {
                            key: key_gdn,
                            channel: ChannelKind::RecurrentState,
                            pool_id: 1,
                            slot_ids: vec![2],
                            layer_group_id: 1,
                            rope_offset: 0,
                            cache_salt: b"tenant-alpha".to_vec(),
                            model_digest: [0x22; 32],
                        },
                    ],
                },
                None,
            ),
            WireResponse::Ok
        );
        let save_resp = rpc(
            &stream,
            &WireRequest::WaitSave {
                op_id: 1,
                timeout_ms: 5000,
            },
            None,
        );
        match save_resp {
            WireResponse::SaveComplete {
                raw_bytes,
                compressed_bytes,
            } => {
                assert_eq!(raw_bytes, (slot_bytes * 3) as u64);
                assert!(compressed_bytes < raw_bytes);
            }
            other => panic!("unexpected save resp: {other:?}"),
        }

        // 4. Verify salt isolation via BatchExists
        assert_eq!(
            rpc(
                &stream,
                &WireRequest::BatchExists {
                    keys: vec![key_attn, key_other_salt, key_gdn],
                },
                None,
            ),
            WireResponse::ExistsResult {
                present: vec![true, false, true],
            }
        );

        // 5. Simulate Keystone engine sleep (UnregisterPool) and wake (RegisterPool fresh slab)
        assert_eq!(
            rpc(&stream, &WireRequest::UnregisterPool { pool_id: 1 }, None),
            WireResponse::Ok
        );
        let wake_fd = create_memfd(pool_bytes);
        let wake_map = MappedPool::from_fd(wake_fd.try_clone().unwrap(), pool_bytes).unwrap();
        assert_eq!(
            rpc(
                &stream,
                &WireRequest::RegisterPool {
                    pool_id: 2,
                    kind: PoolKind::Memfd,
                    byte_len: pool_bytes as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(wake_fd.as_raw_fd()),
            ),
            WireResponse::Ok
        );

        // 6. Load into fresh post-wake slab and verify bit-exact GDN state + reconstructed KV
        assert_eq!(
            rpc(
                &stream,
                &WireRequest::StartLoad {
                    op_id: 2,
                    request_id: "req-wake-1".into(),
                    transfers: vec![
                        TransferSpec {
                            key: key_attn,
                            channel: ChannelKind::AttentionKv,
                            pool_id: 2,
                            slot_ids: vec![4, 5],
                            layer_group_id: 0,
                            rope_offset: 0,
                            cache_salt: vec![],
                            model_digest: [0u8; 32],
                        },
                        TransferSpec {
                            key: key_gdn,
                            channel: ChannelKind::RecurrentState,
                            pool_id: 2,
                            slot_ids: vec![6],
                            layer_group_id: 1,
                            rope_offset: 0,
                            cache_salt: vec![],
                            model_digest: [0u8; 32],
                        },
                    ],
                },
                None,
            ),
            WireResponse::Ok
        );
        let recovered_gdn = wake_map.gather_slots(&[6], slot_bytes).unwrap();
        assert_eq!(recovered_gdn, gdn_data);
        let recovered_attn = wake_map.gather_slots(&[4, 5], slot_bytes).unwrap();
        assert_eq!(recovered_attn.len(), attn_data.len());
        assert_ne!(recovered_attn, vec![0u8; attn_data.len()]);

        // 7. Synchronous salt purge
        let purged = rpc(
            &stream,
            &WireRequest::Purge {
                scope: shardiokv_core::PurgeScope::Salt(b"tenant-alpha".to_vec()),
            },
            None,
        );
        assert!(matches!(
            purged,
            WireResponse::Purged {
                chunks_removed: 2,
                ..
            }
        ));
        assert_eq!(
            rpc(
                &stream,
                &WireRequest::BatchExists {
                    keys: vec![key_attn, key_gdn],
                },
                None,
            ),
            WireResponse::ExistsResult {
                present: vec![false, false],
            }
        );

        srv.stop();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn async_start_save_barriers_before_exists_and_load() {
        let tmp =
            std::env::temp_dir().join(format!("shardiokv_async_save_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let sock = tmp.join("run/shardiokv.sock");
        let head_dim = 128usize;
        let slot_bytes = 64 * head_dim * 2;
        let mut cfg = base_cfg(sock.clone(), "asynctoken".into(), None, slot_bytes);
        cfg.l1_capacity_bytes = 32 * 1024 * 1024;
        cfg.per_salt_quota_bytes = None;
        let mut srv = ShardioKvServer::start(cfg).unwrap();

        let stream = UnixStream::connect(&sock).unwrap();
        let layout = KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "K_THEN_V_NHD".into(),
            tp_size: 1,
            kv_rank: 0,
            head_dim: head_dim as u16,
            n_kv_heads: 8,
        };
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::Hello {
                    protocol_version: PROTOCOL_VERSION,
                    launch_token_hex: "asynctoken".into(),
                    engine_id: "async-worker".into(),
                    layout: layout.clone(),
                    preferred_codec: CodecId::TurboQuant35,
                    calib_digest: [0u8; 32],
                },
                None,
            ),
            WireResponse::HelloAck { .. }
        ));

        let n_chunks = 16usize;
        let pool_bytes = slot_bytes * n_chunks;
        let memfd = create_memfd(pool_bytes);
        let mut client_map = MappedPool::from_fd(memfd.try_clone().unwrap(), pool_bytes).unwrap();
        let mut payload = vec![0u8; slot_bytes];
        let (chunks, _) = payload.as_chunks_mut::<2>();
        for (i, chunk) in chunks.iter_mut().enumerate() {
            let val = ((i % 73) as f32 - 36.0) * 0.04;
            *chunk = ((val.to_bits() >> 16) as u16).to_le_bytes();
        }
        for s in 0..n_chunks {
            client_map
                .scatter_slots(&[s as u32], slot_bytes, &payload)
                .unwrap();
        }

        assert_eq!(
            rpc(
                &stream,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: pool_bytes as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(memfd.as_raw_fd()),
            ),
            WireResponse::Ok
        );

        let keys: Vec<ChunkKey> = (0..n_chunks)
            .map(|i| {
                ChunkKey::derive(
                    &ChunkKeyInput {
                        model_digest: [0x33; 32],
                        layout_digest: layout.digest(),
                        channel_kind: ChannelKind::AttentionKv,
                        codec_id: CodecId::TurboQuant35,
                        calib_digest: [0u8; 32],
                        layer_group_id: 0,
                        prefix_token_hash: chain_prefix_hash(None, &[i as u32, 99]),
                        chunk_token_offset: (i * 64) as u32,
                        cache_salt: b"async-salt",
                    },
                    RetentionMode::Standard,
                )
                .unwrap()
            })
            .collect();

        let transfers: Vec<TransferSpec> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| TransferSpec {
                key: *k,
                channel: ChannelKind::AttentionKv,
                pool_id: 1,
                slot_ids: vec![i as u32],
                layer_group_id: 0,
                rope_offset: (i * 64) as u32,
                cache_salt: b"async-salt".to_vec(),
                model_digest: [0x33; 32],
            })
            .collect();

        assert_eq!(
            rpc(
                &stream,
                &WireRequest::StartSave {
                    op_id: 1,
                    transfers,
                },
                None,
            ),
            WireResponse::Ok
        );
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::WaitSave {
                    op_id: 1,
                    timeout_ms: 0,
                },
                None,
            ),
            WireResponse::SaveComplete { .. }
        ));

        assert_eq!(
            rpc(
                &stream,
                &WireRequest::BatchExists { keys: keys.clone() },
                None
            ),
            WireResponse::ExistsResult {
                present: vec![true; n_chunks],
            }
        );

        srv.stop();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tp_ranks_same_pool_id_isolated_and_negotiated_codec_and_short_memfd_guarded() {
        let tmp = std::env::temp_dir().join(format!(
            "shardiokv_p0_hardening_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sock = tmp.join("shardiokv.sock");
        let l2 = tmp.join("l2");
        fs::create_dir_all(&l2).unwrap();
        // Plant an orphaned .skv file + .skv.tmp file to verify startup sweep
        let orphan_file = l2.join("deadbeef.skv");
        let orphan_tmp = l2.join("deadbeef.skv.tmp");
        fs::write(&orphan_file, b"stale").unwrap();
        fs::write(&orphan_tmp, b"partial").unwrap();

        let slot_bytes = 4096usize;
        let mut cfg = base_cfg(
            sock.clone(),
            "tp-token".into(),
            Some(l2.clone()),
            slot_bytes,
        );
        // Daemon defaults to TurboQuant35, but rank connections below negotiate Passthrough!
        cfg.codec = CodecId::TurboQuant35;
        let mut srv = ShardioKvServer::start(cfg).unwrap();

        assert!(
            !orphan_file.exists(),
            "startup must sweep orphan .skv files"
        );
        assert!(
            !orphan_tmp.exists(),
            "startup must sweep orphan .skv.tmp files"
        );

        let layout = KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "NHD".into(),
            tp_size: 2,
            kv_rank: 0,
            head_dim: 128,
            n_kv_heads: 4,
        };

        // Two concurrent TP ranks both using pool_id=1 and op_id=1!
        let rank0 = UnixStream::connect(&sock).unwrap();
        let rank1 = UnixStream::connect(&sock).unwrap();
        for (i, s) in [&rank0, &rank1].iter().enumerate() {
            let mut l = layout.clone();
            l.kv_rank = i as u16;
            let ack = rpc(
                s,
                &WireRequest::Hello {
                    protocol_version: PROTOCOL_VERSION,
                    launch_token_hex: "tp-token".into(),
                    engine_id: format!("vllm-rank-{i}"),
                    layout: l,
                    preferred_codec: CodecId::Passthrough,
                    calib_digest: [0u8; 32],
                },
                None,
            );
            assert!(matches!(
                ack,
                WireResponse::HelloAck {
                    active_codec: CodecId::Passthrough,
                    ..
                }
            ));
        }

        // Undersized memfd must be rejected cleanly via fstat (no SIGBUS!)
        let short_fd = create_memfd(512);
        let short_resp = rpc(
            &rank0,
            &WireRequest::RegisterPool {
                pool_id: 99,
                kind: PoolKind::Memfd,
                byte_len: 8192,
                ipc_handle: vec![],
                slot_bytes: Some(slot_bytes as u32),
            },
            Some(short_fd.as_raw_fd()),
        );
        assert!(matches!(short_resp, WireResponse::Error { code, .. } if code == "mmap_failed"));

        // Both ranks register pool_id=1 with distinct data
        let fd0 = create_memfd(slot_bytes * 2);
        let fd1 = create_memfd(slot_bytes * 2);
        let mut map0 = MappedPool::from_fd(fd0.try_clone().unwrap(), slot_bytes * 2).unwrap();
        let mut map1 = MappedPool::from_fd(fd1.try_clone().unwrap(), slot_bytes * 2).unwrap();
        let data0 = vec![0xAAu8; slot_bytes];
        let data1 = vec![0x55u8; slot_bytes];
        map0.scatter_slots(&[0], slot_bytes, &data0).unwrap();
        map1.scatter_slots(&[0], slot_bytes, &data1).unwrap();

        assert_eq!(
            rpc(
                &rank0,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: (slot_bytes * 2) as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(fd0.as_raw_fd()),
            ),
            WireResponse::Ok
        );
        assert_eq!(
            rpc(
                &rank1,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: (slot_bytes * 2) as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(fd1.as_raw_fd()),
            ),
            WireResponse::Ok
        );

        let key0 = ChunkKey::derive(
            &ChunkKeyInput {
                model_digest: [0x44; 32],
                layout_digest: layout.digest(),
                channel_kind: ChannelKind::AttentionKv,
                codec_id: CodecId::Passthrough,
                calib_digest: [0u8; 32],
                layer_group_id: 0,
                prefix_token_hash: chain_prefix_hash(None, &[1, 2, 3]),
                chunk_token_offset: 0,
                cache_salt: b"tp-salt",
            },
            RetentionMode::Standard,
        )
        .unwrap();
        let mut l1 = layout.clone();
        l1.kv_rank = 1;
        let key1 = ChunkKey::derive(
            &ChunkKeyInput {
                model_digest: [0x44; 32],
                layout_digest: l1.digest(),
                channel_kind: ChannelKind::AttentionKv,
                codec_id: CodecId::Passthrough,
                calib_digest: [0u8; 32],
                layer_group_id: 0,
                prefix_token_hash: chain_prefix_hash(None, &[1, 2, 3]),
                chunk_token_offset: 0,
                cache_salt: b"tp-salt",
            },
            RetentionMode::Standard,
        )
        .unwrap();
        for (s, key) in [(&rank0, key0), (&rank1, key1)] {
            assert_eq!(
                rpc(
                    s,
                    &WireRequest::StartSave {
                        op_id: 1,
                        transfers: vec![TransferSpec {
                            key,
                            channel: ChannelKind::AttentionKv,
                            pool_id: 1,
                            slot_ids: vec![0],
                            layer_group_id: 0,
                            rope_offset: 0,
                            cache_salt: b"tp-salt".to_vec(),
                            model_digest: [0x44; 32],
                        }],
                    },
                    None,
                ),
                WireResponse::Ok
            );
            assert!(matches!(
                rpc(
                    s,
                    &WireRequest::WaitSave {
                        op_id: 1,
                        timeout_ms: 5000,
                    },
                    None,
                ),
                WireResponse::SaveComplete { .. }
            ));
        }

        // Load back into slot 1 on each rank: must be BIT-EXACT (proving BOTH per-conn pool
        // isolation AND that HELLO-negotiated Passthrough was honored on AttentionKv!)
        for (s, key) in [(&rank0, key0), (&rank1, key1)] {
            assert_eq!(
                rpc(
                    s,
                    &WireRequest::StartLoad {
                        op_id: 2,
                        request_id: "tp-load".into(),
                        transfers: vec![TransferSpec {
                            key,
                            channel: ChannelKind::AttentionKv,
                            pool_id: 1,
                            slot_ids: vec![1],
                            layer_group_id: 0,
                            rope_offset: 0,
                            cache_salt: vec![],
                            model_digest: [0u8; 32],
                        }],
                    },
                    None,
                ),
                WireResponse::Ok
            );
        }
        assert_eq!(map0.gather_slots(&[1], slot_bytes).unwrap(), data0);
        assert_eq!(map1.gather_slots(&[1], slot_bytes).unwrap(), data1);

        // Path traversal attempt in SparseAppendBlocks must stay inside l2_dir
        let sparse_slot = 2 * 4 * 16 * 128 * 2; // 32 KiB
        let sfd = create_memfd(sparse_slot);
        assert_eq!(
            rpc(
                &rank0,
                &WireRequest::RegisterPool {
                    pool_id: 50,
                    kind: PoolKind::Memfd,
                    byte_len: sparse_slot as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(sparse_slot as u32),
                },
                Some(sfd.as_raw_fd()),
            ),
            WireResponse::Ok
        );
        let traversal_resp = rpc(
            &rank0,
            &WireRequest::SparseAppendBlocks {
                session_id: "../../../escape_me".into(),
                layer_id: 0,
                pool_id: 50,
                slot_ids: vec![0],
                token_offset: 0,
                tokens_per_block: 16,
                cache_salt: b"s".to_vec(),
                model_digest: [0x99; 32],
            },
            None,
        );
        assert!(matches!(
            traversal_resp,
            WireResponse::SparseAppendAck {
                blocks_indexed: 1,
                ..
            }
        ));
        assert!(!tmp.join("escape_me_l0_b0.sblk").exists());

        // PurgeScope::Model removes sparse blocks for model_digest=[0x99; 32]
        let p_mod = rpc(
            &rank0,
            &WireRequest::Purge {
                scope: shardiokv_core::PurgeScope::Model([0x99; 32]),
            },
            None,
        );
        assert!(matches!(
            p_mod,
            WireResponse::Purged {
                chunks_removed: 1,
                ..
            }
        ));

        srv.stop();
        let _ = fs::remove_dir_all(&tmp);
    }
}
