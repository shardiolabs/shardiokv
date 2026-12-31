//! Zero-Python C-ABI client library (`libshardiokv_client.so`) for native C/C++/Zig engines
//! (`llama.cpp`, `TensorFold`, custom C++ servers) speaking wire-v1 over UDS + `memfd` (`SCM_RIGHTS`).

use std::ffi::CStr;
use std::fs;
use std::io;
use std::os::raw::c_char;
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::slice;
use std::time::Duration;

use shardiokv_core::{
    ChannelKind, ChunkKey, CodecId, KvLayoutFingerprint, PROTOCOL_VERSION, PoolKind, PurgeScope,
    TransferSpec, WireRequest, WireResponse,
};
use shardiokv_ipc::{MappedPool, recv_frame_with_fd, send_frame_with_fd};

const BLOB_SLOT_BYTES: usize = 1024 * 1024; // 1 MiB per memfd slot
const BLOB_POOL_SLOTS: usize = 32; // 32 MiB zero-copy slab per client handle
const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024;

/// Opaque client handle owned by C/C++/Zig callers.
pub struct ShardioKvHandle {
    stream: UnixStream,
    pool: MappedPool,
    pool_id: u32,
    next_op_id: u64,
    model_digest: [u8; 32],
    codec: CodecId,
}

fn create_memfd_slab(byte_len: usize) -> io::Result<(OwnedFd, MappedPool)> {
    let name = b"shardiokv_capi_slab\0";
    // SAFETY: valid nul-terminated name passed to memfd_create on Linux.
    let raw_fd = unsafe { libc::memfd_create(name.as_ptr().cast(), libc::MFD_CLOEXEC) };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw_fd` is newly created and owned.
    let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    // SAFETY: `fd` is valid and `byte_len` fits in off_t.
    let rc = unsafe { libc::ftruncate(fd.as_raw_fd(), byte_len as libc::off_t) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let dup_fd = unsafe { libc::dup(fd.as_raw_fd()) };
    if dup_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let dup_owned = unsafe { OwnedFd::from_raw_fd(dup_fd) };
    let pool =
        MappedPool::from_fd(dup_owned, byte_len).map_err(|e| io::Error::other(e.to_string()))?;
    Ok((fd, pool))
}

fn rpc(stream: &UnixStream, req: &WireRequest, fd: Option<i32>) -> io::Result<WireResponse> {
    let payload = serde_json::to_vec(req).map_err(|e| io::Error::other(e.to_string()))?;
    send_frame_with_fd(stream, &payload, fd)?;
    let (resp_bytes, _) = recv_frame_with_fd(stream, MAX_FRAME_BYTES)?
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "daemon closed socket"))?;
    let resp: WireResponse =
        serde_json::from_slice(&resp_bytes).map_err(|e| io::Error::other(e.to_string()))?;
    if let WireResponse::Error { code, message } = resp {
        return Err(io::Error::other(format!("{code}: {message}")));
    }
    Ok(resp)
}

fn subchunk_key(base_key: &[u8; 32], chunk_idx: u32) -> ChunkKey {
    let mut h = blake3::Hasher::new();
    h.update(b"shardiokv:blob:v1");
    h.update(base_key);
    h.update(&chunk_idx.to_le_bytes());
    ChunkKey(*h.finalize().as_bytes())
}

fn parse_codec(s: &str) -> CodecId {
    match s.to_ascii_lowercase().as_str() {
        "turboquant35" | "tq35" => CodecId::TurboQuant35,
        "kvtc" | "kvtcperlayer" => CodecId::KvtcPerLayer,
        _ => CodecId::Passthrough,
    }
}

fn parse_channel(kind: u32) -> ChannelKind {
    match kind {
        0 => ChannelKind::AttentionKv,
        2 => ChannelKind::SinkTailVerbatim,
        _ => ChannelKind::RecurrentState,
    }
}

/// Derive a deterministic 32-byte BLAKE3 key scoped by model, engine, prefix bytes, and `cache_salt`.
///
/// # Safety
/// Non-null string pointers must be valid NUL-terminated C strings; `prefix_bytes`/`salt` must be
/// readable for `prefix_len`/`salt_len` bytes when non-null; `out_key32` must be writable for 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shardiokv_derive_blob_key(
    model_id: *const c_char,
    engine_kind: *const c_char,
    prefix_bytes: *const u8,
    prefix_len: usize,
    salt: *const u8,
    salt_len: usize,
    out_key32: *mut u8,
) {
    if out_key32.is_null() {
        return;
    }
    let model = if model_id.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(model_id) }.to_str().unwrap_or("")
    };
    let eng = if engine_kind.is_null() {
        "llamacpp"
    } else {
        unsafe { CStr::from_ptr(engine_kind) }
            .to_str()
            .unwrap_or("llamacpp")
    };
    let prefix = if prefix_bytes.is_null() || prefix_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(prefix_bytes, prefix_len) }
    };
    let salt_slice = if salt.is_null() || salt_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(salt, salt_len) }
    };
    let mut h = blake3::Hasher::new();
    h.update(b"shardiokv:capi:key:v1");
    h.update(&(eng.len() as u32).to_le_bytes());
    h.update(eng.as_bytes());
    h.update(&(model.len() as u32).to_le_bytes());
    h.update(model.as_bytes());
    h.update(&(salt_slice.len() as u32).to_le_bytes());
    h.update(salt_slice);
    h.update(&(prefix.len() as u64).to_le_bytes());
    h.update(prefix);
    let digest = h.finalize();
    unsafe {
        std::ptr::copy_nonoverlapping(digest.as_bytes().as_ptr(), out_key32, 32);
    }
}

/// Connect to `shardiokv-daemon` over UDS, authenticate with `token_file`, and register a 32 MiB `memfd` pool.
/// Returns NULL on error.
///
/// # Safety
/// Non-null string arguments must be valid NUL-terminated C strings. The returned handle must be
/// freed exactly once with [`shardiokv_close`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shardiokv_connect(
    socket_path: *const c_char,
    token_file: *const c_char,
    engine_id: *const c_char,
    codec: *const c_char,
    head_dim: u32,
    n_kv_heads: u32,
) -> *mut ShardioKvHandle {
    if socket_path.is_null() || token_file.is_null() {
        return std::ptr::null_mut();
    }
    let sock_str = match unsafe { CStr::from_ptr(socket_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    let tok_path = match unsafe { CStr::from_ptr(token_file) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    let token_hex = match fs::read_to_string(tok_path) {
        Ok(s) => s.trim().to_owned(),
        Err(_) => return std::ptr::null_mut(),
    };
    let eng_id = if engine_id.is_null() {
        "llamacpp".to_owned()
    } else {
        unsafe { CStr::from_ptr(engine_id) }
            .to_str()
            .unwrap_or("llamacpp")
            .to_owned()
    };
    let codec_str = if codec.is_null() {
        "passthrough"
    } else {
        unsafe { CStr::from_ptr(codec) }
            .to_str()
            .unwrap_or("passthrough")
    };
    let codec_id = parse_codec(codec_str);

    let stream = match UnixStream::connect(sock_str) {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

    let layout = KvLayoutFingerprint {
        engine_kind: "llamacpp".to_owned(),
        dtype: "raw".to_owned(),
        layout_tag: "LLAMACPP_SLOT_STATE".to_owned(),
        tp_size: 1,
        kv_rank: 0,
        head_dim: head_dim.max(1) as u16,
        n_kv_heads: n_kv_heads.max(1) as u16,
    };
    let hello = WireRequest::Hello {
        protocol_version: PROTOCOL_VERSION,
        launch_token_hex: token_hex,
        engine_id: eng_id.clone(),
        layout,
        preferred_codec: codec_id,
        calib_digest: [0u8; 32],
    };
    if rpc(&stream, &hello, None).is_err() {
        return std::ptr::null_mut();
    }

    let total_bytes = BLOB_SLOT_BYTES * BLOB_POOL_SLOTS;
    let (memfd, pool) = match create_memfd_slab(total_bytes) {
        Ok(v) => v,
        Err(_) => return std::ptr::null_mut(),
    };
    let pool_id = 3001u32;
    let reg = WireRequest::RegisterPool {
        pool_id,
        kind: PoolKind::Memfd,
        byte_len: total_bytes as u64,
        ipc_handle: Vec::new(),
        slot_bytes: Some(BLOB_SLOT_BYTES as u32),
    };
    if rpc(&stream, &reg, Some(memfd.as_raw_fd())).is_err() {
        return std::ptr::null_mut();
    }
    let model_digest = *blake3::hash(eng_id.as_bytes()).as_bytes();
    Box::into_raw(Box::new(ShardioKvHandle {
        stream,
        pool,
        pool_id,
        next_op_id: 1,
        model_digest,
        codec: codec_id,
    }))
}

/// Check whether `key32`'s chunk 0 exists in `shardiokv-daemon`. Returns 1 if present, 0 if missing, -1 on error.
///
/// # Safety
/// `handle` must be a valid pointer returned by [`shardiokv_connect`]; `key32` must point to 32 readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shardiokv_exists(handle: *mut ShardioKvHandle, key32: *const u8) -> i32 {
    if handle.is_null() || key32.is_null() {
        return -1;
    }
    let h = unsafe { &mut *handle };
    let mut base = [0u8; 32];
    unsafe { std::ptr::copy_nonoverlapping(key32, base.as_mut_ptr(), 32) };
    let req = WireRequest::BatchExists {
        keys: vec![subchunk_key(&base, 0)],
    };
    match rpc(&h.stream, &req, None) {
        Ok(WireResponse::ExistsResult { present }) => i32::from(*present.first().unwrap_or(&false)),
        _ => -1,
    }
}

/// Save an arbitrary-length slot KV / recurrent state blob under `(key32, salt)` into `shardiokv-daemon`.
/// Returns 0 on success, -1 on error.
///
/// # Safety
/// `handle` must be a valid handle; `key32` must point to 32 readable bytes; `salt` and `data` must
/// be readable for `salt_len` and `len` bytes respectively when non-zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shardiokv_save_blob(
    handle: *mut ShardioKvHandle,
    key32: *const u8,
    salt: *const u8,
    salt_len: usize,
    data: *const u8,
    len: usize,
    channel_kind: u32,
) -> i32 {
    if handle.is_null() || key32.is_null() || (data.is_null() && len > 0) {
        return -1;
    }
    let h = unsafe { &mut *handle };
    let mut base = [0u8; 32];
    unsafe { std::ptr::copy_nonoverlapping(key32, base.as_mut_ptr(), 32) };
    let salt_vec = if salt.is_null() || salt_len == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(salt, salt_len) }.to_vec()
    };
    let payload = if len == 0 {
        &[][..]
    } else {
        unsafe { slice::from_raw_parts(data, len) }
    };
    let channel = parse_channel(channel_kind);

    // Frame with 8-byte exact length prefix so variable-size llama.cpp slot blobs round-trip bit-exact.
    let framed_len = 8 + payload.len();
    let total_chunks = framed_len.div_ceil(BLOB_SLOT_BYTES).max(1);
    let mut framed = Vec::with_capacity(total_chunks * BLOB_SLOT_BYTES);
    framed.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    framed.extend_from_slice(payload);
    framed.resize(total_chunks * BLOB_SLOT_BYTES, 0);

    for wave_start in (0..total_chunks).step_by(BLOB_POOL_SLOTS) {
        let wave_end = (wave_start + BLOB_POOL_SLOTS).min(total_chunks);
        let mut transfers = Vec::with_capacity(wave_end - wave_start);
        for (slot_i, ci) in (wave_start..wave_end).enumerate() {
            let src = &framed[ci * BLOB_SLOT_BYTES..(ci + 1) * BLOB_SLOT_BYTES];
            if h.pool
                .scatter_slots(&[slot_i as u32], BLOB_SLOT_BYTES, src)
                .is_err()
            {
                return -1;
            }
            transfers.push(TransferSpec {
                key: subchunk_key(&base, ci as u32),
                channel,
                pool_id: h.pool_id,
                slot_ids: vec![slot_i as u32],
                layer_group_id: 0,
                rope_offset: (ci as u32) * 1024,
                cache_salt: salt_vec.clone(),
                model_digest: h.model_digest,
                raw_fp8_dst_offset: None,
            });
        }
        let op_id = h.next_op_id;
        h.next_op_id += 1;
        if !matches!(
            rpc(
                &h.stream,
                &WireRequest::StartSave { op_id, transfers },
                None
            ),
            Ok(WireResponse::Ok)
        ) {
            return -1;
        }
        if rpc(
            &h.stream,
            &WireRequest::WaitSave {
                op_id,
                timeout_ms: 30_000,
            },
            None,
        )
        .is_err()
        {
            return -1;
        }
    }
    let _ = h.codec;
    0
}

/// Load a previously saved slot KV / recurrent state blob into `out_buf` (capacity `out_cap`).
/// Returns exact restored byte length (`>= 0`) on hit, or `-1` on miss / insufficient capacity / error.
///
/// # Safety
/// `handle` must be a valid handle; `key32` must point to 32 readable bytes; `salt` must be readable
/// for `salt_len` bytes when non-zero; `out_buf` must be writable for `out_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shardiokv_load_blob(
    handle: *mut ShardioKvHandle,
    key32: *const u8,
    salt: *const u8,
    salt_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
    channel_kind: u32,
) -> i64 {
    if handle.is_null() || key32.is_null() || out_buf.is_null() {
        return -1;
    }
    let h = unsafe { &mut *handle };
    let mut base = [0u8; 32];
    unsafe { std::ptr::copy_nonoverlapping(key32, base.as_mut_ptr(), 32) };
    let salt_vec = if salt.is_null() || salt_len == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(salt, salt_len) }.to_vec()
    };
    let channel = parse_channel(channel_kind);

    // 1. Load chunk 0 to read the exact 8-byte payload length.
    let op0 = h.next_op_id;
    h.next_op_id += 1;
    let load0 = WireRequest::StartLoad {
        op_id: op0,
        request_id: "capi-load-0".to_owned(),
        transfers: vec![TransferSpec {
            key: subchunk_key(&base, 0),
            channel,
            pool_id: h.pool_id,
            slot_ids: vec![0],
            layer_group_id: 0,
            rope_offset: 0,
            cache_salt: salt_vec.clone(),
            model_digest: h.model_digest,
            raw_fp8_dst_offset: None,
        }],
    };
    if !matches!(rpc(&h.stream, &load0, None), Ok(WireResponse::Ok)) {
        return -1;
    }
    if rpc(
        &h.stream,
        &WireRequest::WaitLayer {
            op_id: op0,
            layer_group_id: 0,
            timeout_ms: 30_000,
        },
        None,
    )
    .is_err()
    {
        return -1;
    }
    let chunk0 = match h.pool.gather_slots(&[0], BLOB_SLOT_BYTES) {
        Ok(b) => b,
        Err(_) => return -1,
    };
    if chunk0.len() < 8 {
        return -1;
    }
    let payload_len = u64::from_le_bytes(chunk0[0..8].try_into().unwrap()) as usize;
    if payload_len > out_cap {
        return -1;
    }
    let out_slice = unsafe { slice::from_raw_parts_mut(out_buf, payload_len) };
    let first_copy = payload_len.min(BLOB_SLOT_BYTES - 8);
    out_slice[..first_copy].copy_from_slice(&chunk0[8..8 + first_copy]);

    let total_chunks = (8 + payload_len).div_ceil(BLOB_SLOT_BYTES).max(1);
    let mut written = first_copy;
    for wave_start in (1..total_chunks).step_by(BLOB_POOL_SLOTS) {
        let wave_end = (wave_start + BLOB_POOL_SLOTS).min(total_chunks);
        let mut transfers = Vec::with_capacity(wave_end - wave_start);
        for (slot_i, ci) in (wave_start..wave_end).enumerate() {
            transfers.push(TransferSpec {
                key: subchunk_key(&base, ci as u32),
                channel,
                pool_id: h.pool_id,
                slot_ids: vec![slot_i as u32],
                layer_group_id: 0,
                rope_offset: (ci as u32) * 1024,
                cache_salt: salt_vec.clone(),
                model_digest: h.model_digest,
                raw_fp8_dst_offset: None,
            });
        }
        let op = h.next_op_id;
        h.next_op_id += 1;
        if !matches!(
            rpc(
                &h.stream,
                &WireRequest::StartLoad {
                    op_id: op,
                    request_id: "capi-load-wave".to_owned(),
                    transfers,
                },
                None,
            ),
            Ok(WireResponse::Ok)
        ) {
            return -1;
        }
        if rpc(
            &h.stream,
            &WireRequest::WaitLayer {
                op_id: op,
                layer_group_id: 0,
                timeout_ms: 30_000,
            },
            None,
        )
        .is_err()
        {
            return -1;
        }
        for slot_i in 0..(wave_end - wave_start) {
            let blk = match h.pool.gather_slots(&[slot_i as u32], BLOB_SLOT_BYTES) {
                Ok(b) => b,
                Err(_) => return -1,
            };
            let rem = payload_len - written;
            let take = rem.min(BLOB_SLOT_BYTES);
            out_slice[written..written + take].copy_from_slice(&blk[..take]);
            written += take;
        }
    }
    payload_len as i64
}

/// Synchronously purge all chunks belonging to `salt`. Returns removed chunk count or -1 on error.
///
/// # Safety
/// `handle` must be a valid handle; `salt` must be readable for `salt_len` bytes when non-zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shardiokv_purge_salt(
    handle: *mut ShardioKvHandle,
    salt: *const u8,
    salt_len: usize,
) -> i64 {
    if handle.is_null() {
        return -1;
    }
    let h = unsafe { &mut *handle };
    let salt_vec = if salt.is_null() || salt_len == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(salt, salt_len) }.to_vec()
    };
    match rpc(
        &h.stream,
        &WireRequest::Purge {
            scope: PurgeScope::Salt(salt_vec),
            propagate: false,
        },
        None,
    ) {
        Ok(WireResponse::Purged { chunks_removed, .. }) => chunks_removed as i64,
        _ => -1,
    }
}

/// Unregister the `memfd` pool and free the handle.
///
/// # Safety
/// `handle` must be NULL or a live pointer returned by [`shardiokv_connect`] not previously closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shardiokv_close(handle: *mut ShardioKvHandle) {
    if handle.is_null() {
        return;
    }
    let h = unsafe { Box::from_raw(handle) };
    let _ = rpc(
        &h.stream,
        &WireRequest::UnregisterPool { pool_id: h.pool_id },
        None,
    );
}
