//! Authenticated UDS control server with `SO_PEERCRED` + launch-token verification
//! and zero-copy `memfd` (`SCM_RIGHTS`) data plane.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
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
use crate::sparse::SparseSessionStore;

/// Maximum control frame size (16 MiB).
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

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

struct DaemonState {
    cfg: DaemonConfig,
    arena: KvArena,
    kvtc: Option<KvtcPerLayerRustCodec>,
    sparse: SparseSessionStore,
    pools: HashMap<u32, RegisteredPool>,
    last_save_stats: HashMap<u64, (u64, u64)>,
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
        let state = Arc::new(Mutex::new(DaemonState {
            cfg,
            arena,
            kvtc,
            sparse,
            pools: HashMap::new(),
            last_save_stats: HashMap::new(),
        }));

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _addr)) => {
                        let st = Arc::clone(&state);
                        thread::spawn(move || {
                            let _ = handle_connection(stream, st);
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

fn handle_connection(stream: UnixStream, state: Arc<Mutex<DaemonState>>) -> io::Result<()> {
    verify_peer_uid(&stream)?;
    stream.set_nonblocking(false)?;
    let mut authenticated = false;
    let (mut conn_head_dim, mut conn_n_kv_heads) = {
        let st = state.lock().unwrap();
        (st.cfg.head_dim, st.cfg.n_kv_heads)
    };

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
                    let st = state.lock().unwrap();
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
                        st.cfg.launch_token_hex.as_bytes(),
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
                        CodecId::KvtcPerLayer if st.kvtc.is_some() => CodecId::KvtcPerLayer,
                        _ => st.cfg.codec,
                    };
                    send_resp(
                        &stream,
                        &WireResponse::HelloAck {
                            protocol_version: PROTOCOL_VERSION,
                            active_codec,
                            l1_capacity_bytes: st.cfg.l1_capacity_bytes,
                            l2_enabled: st.cfg.l2_dir.is_some(),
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

        let resp = dispatch(req, attached_fd, &state, conn_head_dim, conn_n_kv_heads);
        send_resp(&stream, &resp)?;
    }

    Ok(())
}

fn dispatch(
    req: WireRequest,
    attached_fd: Option<std::os::unix::io::OwnedFd>,
    state: &Arc<Mutex<DaemonState>>,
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
                        state.lock().unwrap().pools.insert(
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
            state.lock().unwrap().pools.remove(&pool_id);
            WireResponse::Ok
        }
        WireRequest::BatchExists { keys } => {
            let st = state.lock().unwrap();
            let present = keys.iter().map(|k| st.arena.contains(k)).collect();
            WireResponse::ExistsResult { present }
        }
        WireRequest::StartSave { op_id, transfers } => {
            let mut st = state.lock().unwrap();
            let codec_id = st.cfg.codec;
            let head_dim = conn_head_dim;
            let n_kv_heads = conn_n_kv_heads;
            let default_slot_bytes = st.cfg.slot_bytes;

            // 1. Gather raw payloads from registered memfd pools.
            let mut gathered = Vec::with_capacity(transfers.len());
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
                gathered.push((tr, raw));
            }

            if codec_id == CodecId::KvtcPerLayer
                && gathered
                    .iter()
                    .any(|(tr, _)| tr.channel == shardiokv_core::ChannelKind::AttentionKv)
                && st.kvtc.is_none()
            {
                return WireResponse::Error {
                    code: "missing_calib".into(),
                    message: "KVTC codec requested without loaded .skvcalib".into(),
                };
            }

            // 2. Encode all chunks in parallel across CPU cores (or cuBLAS for KVTC).
            let kvtc_ref = st.kvtc.as_ref();
            let encoded_res: Result<Vec<_>, String> = gathered
                .into_par_iter()
                .map(|(tr, raw)| {
                    let t0 = Instant::now();
                    let encoded = if codec_id == CodecId::KvtcPerLayer
                        && tr.channel == shardiokv_core::ChannelKind::AttentionKv
                    {
                        kvtc_ref
                            .expect("checked above")
                            .encode_layer(
                                tr.channel,
                                usize::from(tr.layer_group_id),
                                tr.rope_offset,
                                &raw,
                            )
                            .map_err(|e| e.to_string())?
                    } else {
                        encode_with_codec(codec_id, tr.channel, &raw, head_dim, n_kv_heads)
                            .map_err(|e| e.to_string())?
                    };
                    let elapsed_us = t0.elapsed().as_micros() as u64;
                    Ok((tr, encoded, elapsed_us))
                })
                .collect();

            let encoded_items = match encoded_res {
                Ok(v) => v,
                Err(msg) => {
                    return WireResponse::Error {
                        code: "encode_failed".into(),
                        message: msg,
                    };
                }
            };

            // 3. Insert compressed chunks into the arena.
            let mut total_raw = 0u64;
            let mut total_comp = 0u64;
            for (tr, encoded, elapsed_us) in encoded_items {
                st.arena.record_encode_us(elapsed_us);
                total_raw += encoded.raw_bytes as u64;
                total_comp += encoded.payload.len() as u64;
                if let Err(e) = st
                    .arena
                    .insert(tr.key, &tr.cache_salt, tr.model_digest, encoded)
                {
                    return WireResponse::Error {
                        code: "arena_insert_failed".into(),
                        message: e.to_string(),
                    };
                }
            }
            st.last_save_stats.insert(op_id, (total_raw, total_comp));
            WireResponse::Ok
        }
        WireRequest::WaitSave { op_id, .. } => {
            let mut st = state.lock().unwrap();
            let (raw_bytes, compressed_bytes) = st.last_save_stats.remove(&op_id).unwrap_or((0, 0));
            WireResponse::SaveComplete {
                raw_bytes,
                compressed_bytes,
            }
        }
        WireRequest::StartLoad { transfers, .. } => {
            let mut st = state.lock().unwrap();
            let head_dim = conn_head_dim;
            let n_kv_heads = conn_n_kv_heads;
            let default_slot_bytes = st.cfg.slot_bytes;

            // 1. Fetch all compressed chunks from the arena.
            let mut fetched = Vec::with_capacity(transfers.len());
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
                if encoded.codec == CodecId::KvtcPerLayer && st.kvtc.is_none() {
                    return WireResponse::Error {
                        code: "missing_calib".into(),
                        message: "KVTC chunk cannot decode without loaded .skvcalib".into(),
                    };
                }
                fetched.push((tr, encoded));
            }

            // 2. Decode all chunks in parallel across CPU cores (or cuBLAS for KVTC).
            let kvtc_ref = st.kvtc.as_ref();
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
            let mut st = state.lock().unwrap();
            let (mut chunks_removed, bytes_freed) = st.arena.purge(&scope);
            if let shardiokv_core::PurgeScope::Salt(salt) = &scope {
                chunks_removed += st.sparse.purge_salt(salt);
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
            let mut st = state.lock().unwrap();
            let default_slot_bytes = st.cfg.slot_bytes;
            let codec_id = st.cfg.codec;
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
            let DaemonState { sparse, kvtc, .. } = &mut *st;
            match sparse.append_blocks(
                &session_id,
                &cache_salt,
                layer_id,
                &blocks_raw,
                token_offset,
                tokens_per_block,
                codec_id,
                kvtc.as_ref(),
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
        } => {
            let mut st = state.lock().unwrap();
            let default_slot_bytes = st.cfg.slot_bytes;
            let max_blocks = dst_slot_ids.len();
            let qout = {
                let DaemonState { sparse, kvtc, .. } = &*st;
                match sparse.query_blocks(
                    &session_id,
                    &cache_salt,
                    layer_id,
                    &query,
                    top_ub,
                    top_mid,
                    expand_lo,
                    expand_hi,
                    max_blocks,
                    kvtc.as_ref(),
                ) {
                    Ok(res) => res,
                    Err(e) => {
                        return WireResponse::Error {
                            code: "sparse_query_failed".into(),
                            message: e.to_string(),
                        };
                    }
                }
            };
            let Some(reg) = st.pools.get_mut(&pool_id) else {
                return WireResponse::Error {
                    code: "unknown_pool".into(),
                    message: format!("pool {pool_id} not registered"),
                };
            };
            let slot_bytes = reg.slot_bytes.unwrap_or(default_slot_bytes);
            let mut bytes_loaded = 0u64;
            for (i, blk) in qout.decoded_blocks.iter().enumerate() {
                if let Err(e) = reg.pool.scatter_slots(&[dst_slot_ids[i]], slot_bytes, blk) {
                    return WireResponse::Error {
                        code: "scatter_failed".into(),
                        message: e.to_string(),
                    };
                }
                bytes_loaded += blk.len() as u64;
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
                prune_ratio,
                bytes_loaded,
            }
        }
        WireRequest::Metrics => {
            let st = state.lock().unwrap();
            WireResponse::Metrics(st.arena.metrics())
        }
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
}
