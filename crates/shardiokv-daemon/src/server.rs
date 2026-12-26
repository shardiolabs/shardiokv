//! Authenticated UDS control server with `SO_PEERCRED` + launch-token verification
//! and zero-copy `memfd` (`SCM_RIGHTS`) data plane.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use shardiokv_core::{
    CodecId, PROTOCOL_VERSION, PoolKind, RetentionMode, WireRequest, WireResponse,
};

use crate::arena::{ArenaConfig, ArenaError, KvArena};
use crate::codecs::{decode_with_codec, encode_with_codec};
use crate::kvtc::{KvtcCalibration, KvtcPerLayerRustCodec};
use crate::shm::{MappedPool, recv_frame_with_fd, send_frame_with_fd, verify_peer_uid};
use crate::sparse::{SparseSessionStore, execute_sparse_decode_plan};

/// Maximum control frame size (16 MiB).
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Backpressure cap on uncompressed bytes queued in async background save workers (2 GiB).
const MAX_INFLIGHT_SAVE_BYTES: usize = 2 * 1024 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub socket_path: PathBuf,
    pub launch_token_hex: String,
    pub l1_capacity_bytes: u64,
    pub per_salt_quota_bytes: Option<u64>,
    pub l2_dir: Option<PathBuf>,
    pub retention: RetentionMode,
    pub codec: CodecId,
    pub head_dim: usize,
    pub n_kv_heads: usize,
    pub slot_bytes: usize,
    /// Optional path to a `.skvcalib` file when `codec == CodecId::KvtcPerLayer`.
    pub kvtc_calib_path: Option<PathBuf>,
}

struct RegisteredPool {
    pool: MappedPool,
    slot_bytes: Option<usize>,
}

#[derive(Default)]
struct SaveTracker {
    in_flight_ops: usize,
    in_flight_bytes: usize,
    completed: HashMap<u64, Result<(u64, u64), String>>,
}

#[derive(Default)]
struct PrefetchTracker {
    in_flight_ops: usize,
    completed: HashMap<u64, WireResponse>,
}

struct DaemonState {
    arena: KvArena,
    sparse: SparseSessionStore,
    pools: HashMap<u32, RegisteredPool>,
}

struct SharedDaemon {
    cfg: DaemonConfig,
    kvtc: Option<KvtcPerLayerRustCodec>,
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
            Some(KvtcPerLayerRustCodec::new(calib))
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
        let sparse = SparseSessionStore::new(cfg.head_dim, cfg.n_kv_heads, cfg.l2_dir.clone());
        let shared = Arc::new(SharedDaemon {
            cfg,
            kvtc,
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
                        let sh = Arc::clone(&shared);
                        thread::spawn(move || {
                            let _ = handle_connection(stream, sh);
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

fn handle_connection(stream: UnixStream, shared: Arc<SharedDaemon>) -> io::Result<()> {
    verify_peer_uid(&stream)?;
    stream.set_nonblocking(false)?;
    let mut authenticated = false;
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
                    if layout.head_dim > 0 {
                        conn_head_dim = usize::from(layout.head_dim);
                    }
                    if layout.n_kv_heads > 0 {
                        conn_n_kv_heads = usize::from(layout.n_kv_heads);
                    }
                    let active_codec = match preferred_codec {
                        CodecId::Passthrough | CodecId::TurboQuant35 => preferred_codec,
                        CodecId::KvtcPerLayer if shared.kvtc.is_some() => CodecId::KvtcPerLayer,
                        _ => shared.cfg.codec,
                    };
                    send_resp(
                        &stream,
                        &WireResponse::HelloAck {
                            protocol_version: PROTOCOL_VERSION,
                            active_codec,
                            l1_capacity_bytes: shared.cfg.l1_capacity_bytes,
                            l2_enabled: shared.cfg.l2_dir.is_some(),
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

        let resp = dispatch(req, attached_fd, &shared, conn_head_dim, conn_n_kv_heads);
        send_resp(&stream, &resp)?;
    }

    Ok(())
}

fn dispatch(
    req: WireRequest,
    attached_fd: Option<std::os::unix::io::OwnedFd>,
    shared: &Arc<SharedDaemon>,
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
            slot_bytes,
            ..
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
                            pool_id,
                            RegisteredPool {
                                pool,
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
            PoolKind::CudaIpc => WireResponse::Error {
                code: "unsupported_pool".into(),
                message: "CudaIpc pool registration requires CUDA runtime build".into(),
            },
        },
        WireRequest::UnregisterPool { pool_id } => {
            shared.wait_all_prefetches();
            shared.state.lock().unwrap().pools.remove(&pool_id);
            WireResponse::Ok
        }
        WireRequest::BatchExists { keys } => {
            shared.wait_all_saves();
            let st = shared.state.lock().unwrap();
            let present = keys.iter().map(|k| st.arena.contains(k)).collect();
            WireResponse::ExistsResult { present }
        }
        WireRequest::StartSave { op_id, transfers } => {
            let codec_id = shared.cfg.codec;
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
                    let raw = match st.pools.get(&tr.pool_id) {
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
                tr.completed.insert(op_id, outcome);
                // Keep completed map bounded if callers use fire-and-forget (timeout_ms == 0).
                if tr.completed.len() > 4096 {
                    tr.completed.clear();
                }
                cvar.notify_all();
            });

            WireResponse::Ok
        }
        WireRequest::WaitSave { op_id, timeout_ms } => {
            let (lock, cvar) = &shared.saves;
            let mut tr = lock.lock().unwrap();
            if timeout_ms == 0 {
                // Non-blocking poll: lets live inference return immediately while background compression finishes.
                return match tr.completed.remove(&op_id) {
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
            while !tr.completed.contains_key(&op_id) && tr.in_flight_ops > 0 {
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
            match tr.completed.remove(&op_id) {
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

            // 3. Scatter decoded chunks back into registered memfd pools.
            let mut st = shared.state.lock().unwrap();
            for (tr, decoded, elapsed_us) in decoded_items {
                st.arena.record_decode_us(elapsed_us);
                let Some(reg) = st.pools.get_mut(&tr.pool_id) else {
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
                shardiokv_core::PurgeScope::All => {
                    chunks_removed += st.sparse.purge_all();
                }
                shardiokv_core::PurgeScope::Model(_) => {}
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
            ..
        } => {
            let mut st = shared.state.lock().unwrap();
            let default_slot_bytes = shared.cfg.slot_bytes;
            let codec_id = shared.cfg.codec;
            let mut blocks_raw = Vec::with_capacity(slot_ids.len());
            for &sid in &slot_ids {
                let raw = match st.pools.get(&pool_id) {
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
                layer_id,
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
            rayon::spawn(move || {
                let resp = run_sparse_query_and_scatter(
                    &sh,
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
                tr.completed.insert(prefetch_id, resp);
                tr.in_flight_ops = tr.in_flight_ops.saturating_sub(1);
                cvar.notify_all();
            });
            WireResponse::Ok
        }
        WireRequest::SparsePrefetchWait {
            prefetch_id,
            timeout_ms,
        } => {
            let (lock, cvar) = &shared.prefetches;
            let mut tr = lock.lock().unwrap();
            let deadline = std::time::Instant::now() + Duration::from_millis(u64::from(timeout_ms));
            loop {
                if let Some(resp) = tr.completed.remove(&prefetch_id) {
                    return resp;
                }
                if tr.in_flight_ops == 0 {
                    return WireResponse::Error {
                        code: "unknown_prefetch".into(),
                        message: format!("prefetch_id {prefetch_id} not found"),
                    };
                }
                let now = std::time::Instant::now();
                if now >= deadline {
                    return WireResponse::Error {
                        code: "prefetch_timeout".into(),
                        message: format!("prefetch_id {prefetch_id} timed out after {timeout_ms}ms"),
                    };
                }
                let (guard, _) = cvar.wait_timeout(tr, deadline - now).unwrap();
                tr = guard;
            }
        }
        WireRequest::Metrics => {
            shared.wait_all_saves();
            let st = shared.state.lock().unwrap();
            WireResponse::Metrics(st.arena.metrics())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_query_and_scatter(
    shared: &Arc<SharedDaemon>,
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
        if !st.pools.contains_key(&pool_id) {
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
    let Some(reg) = st.pools.get_mut(&pool_id) else {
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
    use std::os::unix::io::{FromRawFd, OwnedFd};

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
        let cfg = DaemonConfig {
            socket_path: sock.clone(),
            launch_token_hex: token.clone(),
            l1_capacity_bytes: 2 * 1024 * 1024,
            per_salt_quota_bytes: Some(512 * 1024),
            l2_dir: Some(l2),
            retention: RetentionMode::Standard,
            codec: CodecId::TurboQuant35,
            head_dim,
            n_kv_heads: 8,
            slot_bytes,
            kvtc_calib_path: None,
        };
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
        // Write deterministic BF16 data into slots 0 & 1 (attention KV) and slot 2 (GDN recurrent state)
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

        use std::os::unix::io::AsRawFd;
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
                // Attention KV compressed ~3.8x while GDN stayed verbatim 1x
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
        let mut srv = ShardioKvServer::start(DaemonConfig {
            socket_path: sock.clone(),
            launch_token_hex: "asynctoken".into(),
            l1_capacity_bytes: 32 * 1024 * 1024,
            per_salt_quota_bytes: None,
            l2_dir: None,
            retention: RetentionMode::Standard,
            codec: CodecId::TurboQuant35,
            head_dim,
            n_kv_heads: 8,
            slot_bytes,
            kvtc_calib_path: None,
        })
        .unwrap();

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

        use std::os::unix::io::AsRawFd;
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

        // Fire StartSave + non-blocking WaitSave(timeout_ms=0), then immediately issue BatchExists!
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

        // Barrier guarantees all 16 chunks are committed before BatchExists returns!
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
}
