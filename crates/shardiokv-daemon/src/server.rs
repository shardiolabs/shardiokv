//! Authenticated UDS control server with `SO_PEERCRED` + launch-token verification,
//! per-connection `(conn_id, pool_id)` zero-copy `memfd` (`SCM_RIGHTS`) pools,
//! bounded connection/tracker state, and lock-free parallel Rayon encode/decode.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use shardiokv_core::{
    ChunkKey, CodecId, Digest32, EncodedChunk, PROTOCOL_VERSION, PoolKind, PurgeScope,
    RetentionMode, WireRequest, WireResponse,
};

use crate::arena::{
    ArenaConfig, ArenaError, DEFAULT_MEMORY_ONLY_MAX_TTL_SECS, KvArena, ReadPlan,
    SharedEncodedChunk, execute_l2_read, zeroize_slice,
};

/// RAII buffer wrapper that volatile-zeros its backing bytes on drop when
/// `MemoryOnly` retention is active, covering both normal completion and every
/// batch/early-return error path.
struct ZeroizeBuf {
    buf: Vec<u8>,
    zeroize: bool,
}

impl ZeroizeBuf {
    fn new(buf: Vec<u8>, zeroize: bool) -> Self {
        Self { buf, zeroize }
    }

    fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    fn len(&self) -> usize {
        self.buf.len()
    }

    /// Transfers ownership of the backing bytes without zeroing (for moving
    /// raw bytes into an `EncodedChunk` whose own drop guard or `KvArena`
    /// handles zeroing).
    fn into_inner(mut self) -> Vec<u8> {
        self.zeroize = false;
        std::mem::take(&mut self.buf)
    }
}

impl Drop for ZeroizeBuf {
    fn drop(&mut self) {
        if self.zeroize {
            zeroize_slice(&mut self.buf);
        }
    }
}

/// RAII guard for an `EncodedChunk` before it is handed to `KvArena::insert`,
/// ensuring partial-batch encode or insert failures volatile-zero payloads
/// under `MemoryOnly` retention.
struct ZeroizeEncoded {
    chunk: Option<EncodedChunk>,
    zeroize: bool,
}

impl ZeroizeEncoded {
    fn new(chunk: EncodedChunk, zeroize: bool) -> Self {
        Self {
            chunk: Some(chunk),
            zeroize,
        }
    }

    fn raw_bytes(&self) -> usize {
        self.chunk.as_ref().map_or(0, |c| c.raw_bytes)
    }

    fn payload_len(&self) -> usize {
        self.chunk.as_ref().map_or(0, |c| c.payload.len())
    }

    fn into_inner(mut self) -> EncodedChunk {
        self.zeroize = false;
        self.chunk.take().expect("ZeroizeEncoded already consumed")
    }
}

impl Drop for ZeroizeEncoded {
    fn drop(&mut self) {
        if self.zeroize
            && let Some(chunk) = self.chunk.as_mut()
        {
            zeroize_slice(&mut chunk.payload);
        }
    }
}
use crate::codecs::{
    Fp8E4m3RustCodec, decode_slice_into, decode_with_codec, encode_with_codec,
    encode_with_codec_owned,
};
use crate::cuda_ipc::CudaIpcPool;
use crate::kvtc::{KvtcCalibration, KvtcPerLayerRustCodec};
use crate::peer::{
    PeerHandler, PeerPool, PeerServer, PeerTlsConfig, VerifiedPeerChunk, validate_peer_token,
};
use crate::shm::{MappedPool, ShmError, recv_frame_with_fd, send_frame_with_fd, verify_peer_uid};
use crate::sparse::{SparseSessionStore, execute_sparse_decode_plan, prepare_sparse_blocks};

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
    /// Persist L2 `.skv` files + atomic manifest across restarts (requires `l2_dir.is_some()`).
    pub l2_durable: bool,
    /// Optional L1-RAM-first compressed cold tier for `--sparse` (0 = direct NVMe when `l2_dir` is set).
    pub sparse_ram_tier_bytes: u64,
    pub retention: RetentionMode,
    /// Optional maximum chunk lifetime. Defaults to 1800s under `RetentionMode::MemoryOnly`.
    pub max_ttl: Option<Duration>,
    /// Allow starting `--retention memory-only` on a host with active swap when `mlockall` fails
    /// (for non-production / development testing only).
    pub allow_swap: bool,
    pub codec: CodecId,
    pub head_dim: usize,
    pub n_kv_heads: usize,
    pub slot_bytes: usize,
    /// Optional path to a `.skvcalib` file when `codec == CodecId::KvtcPerLayer`.
    pub kvtc_calib_path: Option<PathBuf>,
    /// Whether `KvtcPerLayerRustCodec` may initialize a CUDA/cuBLAS context (false = CPU-only).
    pub kvtc_use_gpu: bool,
    /// Optional TCP bind address for serving peer daemons (e.g. `"0.0.0.0:7755"`). Off by default.
    pub peer_listen: Option<String>,
    /// Optional list of peer daemon TCP addresses (e.g. `["10.0.0.2:7755"]`).
    pub peers: Vec<String>,
    /// Optional shared cluster auth token for peer TCP RPCs; defaults to `launch_token_hex`.
    pub peer_token_hex: Option<String>,
    /// Per-RPC connect/read/write timeout in milliseconds for peer requests (default 2000).
    pub peer_timeout_ms: u64,
    /// Promote compressed chunks fetched from peers into local L1/L2 arena (default true).
    pub peer_promote: bool,
    /// Optional built-in TLS / mTLS configuration for `--peer-listen` and `--peer`.
    pub peer_tls: Option<PeerTlsConfig>,
}

enum PoolBackend {
    Memfd(Arc<MappedPool>),
    CudaIpc(CudaIpcPool),
}

impl PoolBackend {
    fn len(&self) -> usize {
        match self {
            Self::Memfd(p) => p.len(),
            Self::CudaIpc(p) => p.len(),
        }
    }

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
            // SAFETY: Caller holds `&mut self` under the daemon state lock with no concurrent
            // direct-memfd writers on this connection's pool.
            Self::Memfd(p) => unsafe { p.scatter_slots_locked(slot_ids, slot_bytes, src) },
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

type SparseLayerQueueKey = (String, [u8; 32], u16);

struct InFlightSparseAppend {
    cache_salt: Vec<u8>,
    model_digest: Digest32,
    invalidated: bool,
}

struct SparseAppendFenceGuard<'a> {
    shared: &'a SharedDaemon,
    append_id: u64,
    layer_qkey: SparseLayerQueueKey,
    active: bool,
}

impl SparseAppendFenceGuard<'_> {
    fn remove_from_layer_queue(st: &mut DaemonState, qkey: &SparseLayerQueueKey, append_id: u64) {
        if let Some(q) = st.sparse_layer_queues.get_mut(qkey) {
            if q.front().copied() == Some(append_id) {
                q.pop_front();
            } else {
                q.retain(|&id| id != append_id);
            }
            if q.is_empty() {
                st.sparse_layer_queues.remove(qkey);
            }
        }
    }

    fn is_invalidated(&self, st: &DaemonState) -> bool {
        st.in_flight_sparse_appends
            .get(&self.append_id)
            .map(|entry| entry.invalidated)
            .unwrap_or(true)
    }

    fn finish(mut self, st: &mut DaemonState) {
        self.active = false;
        st.in_flight_sparse_appends.remove(&self.append_id);
        Self::remove_from_layer_queue(st, &self.layer_qkey, self.append_id);
        self.shared.sparse_commit_cvar.notify_all();
    }
}

impl Drop for SparseAppendFenceGuard<'_> {
    fn drop(&mut self) {
        if self.active
            && let Ok(mut st) = self.shared.state.lock()
        {
            st.in_flight_sparse_appends.remove(&self.append_id);
            Self::remove_from_layer_queue(&mut st, &self.layer_qkey, self.append_id);
            self.shared.sparse_commit_cvar.notify_all();
        }
    }
}

struct DaemonState {
    arena: KvArena,
    sparse: SparseSessionStore,
    /// Per-connection scoped `memfd` pools (`(conn_id, pool_id)`) so multi-GPU TP ranks and
    /// concurrent C-ABI clients registering identical `pool_id`s never collide.
    pools: HashMap<(u64, u32), RegisteredPool>,
    /// Until this deadline, remote peer promotions are suppressed so in-flight cross-peer
    /// fetches cannot repopulate a scope while a propagated purge converges across the mesh.
    promote_blocked_until: Option<Instant>,
    /// Active lock-free Rayon sparse appends fenced by exact `PurgeScope` (salt/model/all).
    next_sparse_append_id: u64,
    in_flight_sparse_appends: HashMap<u64, InFlightSparseAppend>,
    /// Per-layer FIFO commit queues ensuring concurrent same-layer appends commit strictly
    /// in submission order after lock-free Rayon preparation completes.
    sparse_layer_queues: HashMap<SparseLayerQueueKey, std::collections::VecDeque<u64>>,
}

struct SharedDaemon {
    cfg: DaemonConfig,
    kvtc: Option<KvtcPerLayerRustCodec>,
    peer_pool: PeerPool,
    next_conn_id: AtomicU64,
    active_conns: AtomicUsize,
    shutting_down: AtomicBool,
    purge_gen: AtomicU64,
    dispatches: (Mutex<usize>, Condvar),
    state: Mutex<DaemonState>,
    sparse_commit_cvar: Condvar,
    saves: (Mutex<SaveTracker>, Condvar),
    prefetches: (Mutex<PrefetchTracker>, Condvar),
}

struct DispatchGuard<'a> {
    shared: &'a SharedDaemon,
}

impl Drop for DispatchGuard<'_> {
    fn drop(&mut self) {
        let (lock, cvar) = &self.shared.dispatches;
        let mut count = lock.lock().unwrap();
        *count = count.saturating_sub(1);
        if *count == 0 {
            cvar.notify_all();
        }
    }
}

impl SharedDaemon {
    /// Atomically enters a request dispatch if the daemon is not shutting down.
    fn try_begin_dispatch(&self) -> Option<DispatchGuard<'_>> {
        let (lock, _) = &self.dispatches;
        let mut count = lock.lock().unwrap();
        if self.shutting_down.load(Ordering::Acquire) {
            return None;
        }
        *count += 1;
        Some(DispatchGuard { shared: self })
    }

    /// Closes admission for new dispatches and waits until all active UDS/peer dispatches complete.
    fn close_admission_and_drain(&self) {
        let (lock, cvar) = &self.dispatches;
        let mut count = lock.lock().unwrap();
        self.shutting_down.store(true, Ordering::Release);
        self.sparse_commit_cvar.notify_all();
        while *count > 0 {
            count = cvar.wait(count).unwrap();
        }
    }

    fn execute_local_purge(&self, scope: &PurgeScope, fence_ms: u64) -> Result<(u64, u64), String> {
        self.wait_all_saves();
        self.wait_all_prefetches();
        let mut st = self.state.lock().unwrap();
        let purge_res = st.arena.purge(scope);
        let sparse_removed = match scope {
            PurgeScope::Salt(salt) => st.sparse.purge_salt(salt),
            PurgeScope::Model(md) => st.sparse.purge_model(*md),
            PurgeScope::All => st.sparse.purge_all(),
        };
        // Scope-aware invalidation of any lock-free Rayon sparse appends currently in flight:
        // only appends whose (cache_salt, model_digest) fall within `scope` are fenced, so
        // unrelated tenants/slots recycling salts never abort active offloads.
        for entry in st.in_flight_sparse_appends.values_mut() {
            let matches = match scope {
                PurgeScope::All => true,
                PurgeScope::Salt(salt) => entry.cache_salt == *salt,
                PurgeScope::Model(md) => entry.model_digest == *md,
            };
            if matches {
                entry.invalidated = true;
            }
        }
        // Advance purge generation and extend the remote-promotion suppression fence while
        // holding state lock so no in-flight cross-peer load can resurrect revoked chunks.
        self.purge_gen.fetch_add(1, Ordering::AcqRel);
        if fence_ms > 0 {
            let until = Instant::now() + Duration::from_millis(fence_ms);
            st.promote_blocked_until = Some(match st.promote_blocked_until {
                Some(prev) if prev > until => prev,
                _ => until,
            });
        }
        let (chunks_removed, bytes_freed) = purge_res.map_err(|e| e.to_string())?;
        Ok((chunks_removed + sparse_removed, bytes_freed))
    }
}

impl PeerHandler for SharedDaemon {
    fn handle_exists(&self, keys: &[ChunkKey], pin: bool) -> Vec<bool> {
        let Some(_guard) = self.try_begin_dispatch() else {
            return vec![false; keys.len()];
        };
        self.wait_all_saves();
        let mut st = self.state.lock().unwrap();
        if pin {
            keys.iter().map(|k| st.arena.contains_and_pin(k)).collect()
        } else {
            keys.iter().map(|k| st.arena.contains(k)).collect()
        }
    }

    fn handle_get(
        &self,
        keys: &[ChunkKey],
        max_total_bytes: usize,
    ) -> Vec<Option<VerifiedPeerChunk>> {
        let Some(_guard) = self.try_begin_dispatch() else {
            return vec![None; keys.len()];
        };
        self.wait_all_saves();

        // Phase 1: hold state mutex briefly to check aggregate byte budget BEFORE cloning L1
        // payloads, then plan reads.
        let mut planned: Vec<Option<ReadPlan>> = Vec::with_capacity(keys.len());
        let mut budgeted_bytes: usize = 0;
        {
            let mut st = self.state.lock().unwrap();
            for key in keys {
                let Some(chunk_len) = st.arena.compressed_len(key) else {
                    st.arena.record_miss();
                    planned.push(None);
                    continue;
                };
                if budgeted_bytes
                    .checked_add(chunk_len)
                    .is_none_or(|tot| tot > max_total_bytes)
                {
                    planned.push(None);
                    continue;
                }
                match st.arena.plan_read(key) {
                    Some(plan) => {
                        budgeted_bytes += chunk_len;
                        planned.push(Some(plan));
                    }
                    None => {
                        st.arena.record_miss();
                        planned.push(None);
                    }
                }
            }
        }

        // Phase 2: perform any L2 disk reads + BLAKE3 checks OUTSIDE the state mutex.
        let mut out: Vec<Option<VerifiedPeerChunk>> = Vec::with_capacity(keys.len());
        let mut l2_outcomes: Vec<(ChunkKey, Digest32, bool, bool)> = Vec::new();
        for (key, maybe_plan) in keys.iter().zip(planned) {
            match maybe_plan {
                Some(ReadPlan::L1 { chunk, meta }) => {
                    out.push(Some(VerifiedPeerChunk {
                        key: *key,
                        salt_hash: meta.salt_hash,
                        model_digest: meta.model_digest,
                        chunk: chunk.to_owned_chunk(),
                    }));
                }
                Some(ReadPlan::L2 {
                    key: l2_key,
                    path,
                    codec,
                    channel,
                    raw_bytes,
                    compressed_bytes,
                    payload_blake3,
                    meta,
                }) => match execute_l2_read(
                    &path,
                    codec,
                    channel,
                    raw_bytes,
                    compressed_bytes,
                    payload_blake3,
                ) {
                    Ok(Some(chunk)) => {
                        l2_outcomes.push((l2_key, payload_blake3, true, false));
                        out.push(Some(VerifiedPeerChunk {
                            key: l2_key,
                            salt_hash: meta.salt_hash,
                            model_digest: meta.model_digest,
                            chunk,
                        }));
                    }
                    Ok(None) => {
                        l2_outcomes.push((l2_key, payload_blake3, false, true));
                        out.push(None);
                    }
                    Err(_) => {
                        l2_outcomes.push((l2_key, payload_blake3, false, false));
                        out.push(None);
                    }
                },
                None => out.push(None),
            }
        }

        if !l2_outcomes.is_empty() {
            let mut st = self.state.lock().unwrap();
            for (k, expected_b3, ok, evict) in l2_outcomes {
                st.arena.complete_l2_read(&k, expected_b3, ok, evict);
            }
        }
        out
    }

    fn handle_purge(&self, scope: &PurgeScope, fence_ms: u64) -> Result<(u64, u64), String> {
        let Some(_guard) = self.try_begin_dispatch() else {
            return Err("peer daemon is shutting down".into());
        };
        let eff_fence = fence_ms.max(self.peer_pool.timeout_ms().saturating_mul(2));
        self.execute_local_purge(scope, eff_fence)
    }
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

/// Running `shardiokv` Unix Domain Socket server (plus optional authenticated TCP peer server).
pub struct ShardioKvServer {
    socket_path: PathBuf,
    stop_flag: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    sweeper_handle: Option<thread::JoinHandle<()>>,
    peer_server: Option<PeerServer>,
    shared: Arc<SharedDaemon>,
}

/// Parses Linux `/proc/swaps` content and returns `true` if any active swap device/file is listed.
pub fn proc_swaps_has_active_swap(contents: &str) -> bool {
    contents.lines().skip(1).any(|line| !line.trim().is_empty())
}

#[cfg(target_os = "linux")]
fn apply_memory_only_hardening(l1_capacity_bytes: u64, allow_swap: bool) -> io::Result<()> {
    // Suppress core dumps even when kernel core_pattern pipes to an external handler.
    let zero_limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    let rc = unsafe { libc::setrlimit(libc::RLIMIT_CORE, &raw const zero_limit) };
    if rc != 0 {
        return Err(io::Error::other(format!(
            "failed to set RLIMIT_CORE=0 for memory-only retention: {}",
            io::Error::last_os_error()
        )));
    }
    let rc = unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) };
    if rc != 0 {
        return Err(io::Error::other(format!(
            "failed to set PR_SET_DUMPABLE=0 for memory-only retention: {}",
            io::Error::last_os_error()
        )));
    }

    let swap_active = match fs::read_to_string("/proc/swaps") {
        Ok(contents) => proc_swaps_has_active_swap(&contents),
        Err(e) => {
            if allow_swap {
                false
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "retention: memory-only cannot inspect /proc/swaps ({e}); \
                         verify swap is disabled or pass --allow-swap for non-production testing"
                    ),
                ));
            }
        }
    };

    // Only call mlockall(MCL_CURRENT | MCL_FUTURE) when RLIMIT_MEMLOCK covers L1 + 64 MiB
    // daemon headroom (or is unlimited); otherwise MCL_FUTURE can succeed while small and then
    // fail later allocations or thread spawns.
    let required_memlock = l1_capacity_bytes.saturating_add(64 * 1024 * 1024);
    let mut memlock_lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    let lim_ok = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut memlock_lim) } == 0;
    let memlock_sufficient = lim_ok
        && (memlock_lim.rlim_cur == libc::RLIM_INFINITY
            || memlock_lim.rlim_cur >= required_memlock);

    if memlock_sufficient {
        // Attempt mlockall regardless of current /proc/swaps state to also defend against later swapon.
        let rc = unsafe { libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) };
        if rc != 0 && swap_active && !allow_swap {
            let err = io::Error::last_os_error();
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "retention: memory-only refused because host swap is active and mlockall failed ({err}); \
                     disable swap, raise RLIMIT_MEMLOCK, or pass --allow-swap for non-production testing"
                ),
            ));
        }
    } else if swap_active && !allow_swap {
        let cur = if lim_ok { memlock_lim.rlim_cur } else { 0 };
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "retention: memory-only refused because host swap is active and RLIMIT_MEMLOCK ({cur} B) \
                 is below required L1 + headroom ({required_memlock} B); disable swap, raise RLIMIT_MEMLOCK \
                 (e.g. --ulimit memlock=-1), or pass --allow-swap for non-production testing"
            ),
        ));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn apply_memory_only_hardening(_l1_capacity_bytes: u64, _allow_swap: bool) -> io::Result<()> {
    #[cfg(unix)]
    unsafe {
        let zero_limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        let _ = libc::setrlimit(libc::RLIMIT_CORE, &raw const zero_limit);
    }
    Ok(())
}

impl ShardioKvServer {
    /// Starts the daemon on `cfg.socket_path` (`0700` parent dir, `0600` socket).
    pub fn start(mut cfg: DaemonConfig) -> Result<Self, io::Error> {
        if cfg.retention == RetentionMode::MemoryOnly {
            if cfg.l2_dir.is_some() || cfg.l2_durable || cfg.l2_max_bytes.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "retention: memory-only forbids L2 disk storage (--l2-dir / --l2-durable / --l2-max-mib)",
                ));
            }
            if cfg.peer_listen.is_some()
                || !cfg.peers.is_empty()
                || cfg.peer_tls.as_ref().is_some_and(|t| !t.is_empty())
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "retention: memory-only forbids peer networking (--peer-listen / --peer / --peer-tls-*)",
                ));
            }
            if cfg.max_ttl.is_none() {
                cfg.max_ttl = Some(Duration::from_secs(DEFAULT_MEMORY_ONLY_MAX_TTL_SECS));
            }
            apply_memory_only_hardening(cfg.l1_capacity_bytes, cfg.allow_swap)?;
        }

        let arena = KvArena::new(ArenaConfig {
            l1_capacity_bytes: cfg.l1_capacity_bytes,
            per_salt_quota_bytes: cfg.per_salt_quota_bytes,
            l2_dir: cfg.l2_dir.clone(),
            l2_max_bytes: cfg.l2_max_bytes,
            l2_durable: cfg.l2_durable,
            retention: cfg.retention,
            max_ttl: cfg.max_ttl,
        })
        .map_err(|e| match e {
            ArenaError::ZeroRetentionForbidden => {
                io::Error::new(io::ErrorKind::PermissionDenied, e.to_string())
            }
            ArenaError::MemoryOnlyForbidsL2
            | ArenaError::EmptySaltForbidden
            | ArenaError::InvalidMaxTtl
            | ArenaError::DurableRequiresL2Dir => {
                io::Error::new(io::ErrorKind::InvalidInput, e.to_string())
            }
            ArenaError::CorruptManifest(_) => {
                io::Error::new(io::ErrorKind::InvalidData, e.to_string())
            }
            other => io::Error::other(other.to_string()),
        })?;

        let effective_peer_token = cfg
            .peer_token_hex
            .clone()
            .unwrap_or_else(|| cfg.launch_token_hex.clone());
        if cfg.peer_listen.is_some() || !cfg.peers.is_empty() {
            validate_peer_token(&effective_peer_token)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        }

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

        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        unsafe {
            // Keep typical 128 KiB–2 MiB KV chunk buffers in glibc's thread-local arenas rather
            // than hitting per-chunk kernel mmap()/munmap() + TLB shootdowns across Rayon threads.
            // `KvArena::maybe_trim_allocator` calls `malloc_trim(0)` on L1->L2 spill and Purge.
            libc::mallopt(libc::M_MMAP_THRESHOLD, 4 * 1024 * 1024);
        }

        if let Some(ref tls) = cfg.peer_tls
            && !tls.is_empty()
        {
            if cfg.peer_listen.is_none() && cfg.peers.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "--peer-tls-* requires --peer-listen or --peer",
                ));
            }
            if cfg.peer_listen.is_some() {
                // Validate server PEMs/permissions before binding the Unix socket so a bad TLS
                // config never leaves a stale socket behind.
                let _ = tls.build_server_config()?;
            }
        }

        let peer_tls_cfg = cfg.peer_tls.clone();
        let peer_pool = PeerPool::with_tls(
            cfg.peers.clone(),
            effective_peer_token.clone(),
            if cfg.peer_timeout_ms == 0 {
                2000
            } else {
                cfg.peer_timeout_ms
            },
            cfg.peer_promote,
            peer_tls_cfg.as_ref(),
        )?;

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
        )
        .with_ram_tier_bytes(cfg.sparse_ram_tier_bytes);
        let peer_listen_opt = cfg.peer_listen.clone();
        let shared = Arc::new(SharedDaemon {
            cfg,
            kvtc,
            peer_pool,
            next_conn_id: AtomicU64::new(1),
            active_conns: AtomicUsize::new(0),
            shutting_down: AtomicBool::new(false),
            purge_gen: AtomicU64::new(0),
            dispatches: (Mutex::new(0), Condvar::new()),
            state: Mutex::new(DaemonState {
                arena,
                sparse,
                pools: HashMap::new(),
                promote_blocked_until: None,
                next_sparse_append_id: 1,
                in_flight_sparse_appends: HashMap::new(),
                sparse_layer_queues: HashMap::new(),
            }),
            sparse_commit_cvar: Condvar::new(),
            saves: (Mutex::new(SaveTracker::default()), Condvar::new()),
            prefetches: (Mutex::new(PrefetchTracker::default()), Condvar::new()),
        });

        let peer_server = if let Some(listen_addr) = peer_listen_opt {
            match PeerServer::start_with_tls(
                &listen_addr,
                effective_peer_token,
                peer_tls_cfg.as_ref(),
                Arc::clone(&shared) as Arc<dyn PeerHandler>,
            ) {
                Ok(ps) => Some(ps),
                Err(e) => {
                    let _ = fs::remove_file(&socket_path);
                    return Err(e);
                }
            }
        } else {
            None
        };

        let sweeper_handle = if let Some(ttl) = shared.cfg.max_ttl {
            let stop_sweep = Arc::clone(&stop_flag);
            let shared_sweep = Arc::clone(&shared);
            let sweep_interval = ttl
                .min(Duration::from_secs(1))
                .max(Duration::from_millis(25));
            Some(thread::spawn(move || {
                let mut last_sweep = Instant::now();
                while !stop_sweep.load(Ordering::Acquire) {
                    if last_sweep.elapsed() >= sweep_interval {
                        match shared_sweep.state.lock() {
                            Ok(mut st) => {
                                let _ = st.arena.evict_expired();
                            }
                            Err(_) => {
                                // Fail closed: stop accepting new work if daemon state mutex poisoned.
                                stop_sweep.store(true, Ordering::Release);
                                break;
                            }
                        }
                        last_sweep = Instant::now();
                    }
                    thread::sleep(Duration::from_millis(25));
                }
            }))
        } else {
            None
        };

        let shared_bg = Arc::clone(&shared);
        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _addr)) => {
                        let prev = shared_bg.active_conns.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_CONNECTIONS {
                            shared_bg.active_conns.fetch_sub(1, Ordering::AcqRel);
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
                        let conn_id = shared_bg.next_conn_id.fetch_add(1, Ordering::Relaxed);
                        let sh = Arc::clone(&shared_bg);
                        if thread::Builder::new()
                            .name(format!("skv-conn-{conn_id}"))
                            .spawn(move || {
                                let _guard = ConnGuard {
                                    conn_id,
                                    shared: Arc::clone(&sh),
                                };
                                let _ = handle_connection(stream, sh, conn_id);
                            })
                            .is_err()
                        {
                            shared_bg.active_conns.fetch_sub(1, Ordering::AcqRel);
                            thread::sleep(Duration::from_millis(10));
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted
                        ) || matches!(e.raw_os_error(), Some(libc::EMFILE | libc::ENFILE)) =>
                    {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            socket_path,
            stop_flag,
            handle: Some(handle),
            sweeper_handle,
            peer_server,
            shared,
        })
    }

    #[must_use]
    pub fn socket_path(&self) -> &PathBuf {
        &self.socket_path
    }

    #[must_use]
    pub fn peer_addr(&self) -> Option<SocketAddr> {
        self.peer_server.as_ref().map(PeerServer::local_addr)
    }

    /// Gracefully stops listener threads, quiesces active dispatches & background jobs,
    /// flushes durable L1->L2 if enabled, and removes the socket file.
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        // Close admission for all new UDS & peer dispatches and wait for in-flight dispatches to exit.
        self.shared.close_admission_and_drain();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if let Some(h) = self.sweeper_handle.take() {
            let _ = h.join();
        }
        if let Some(mut ps) = self.peer_server.take() {
            ps.stop();
        }
        self.shared.wait_all_saves();
        self.shared.wait_all_prefetches();
        if self.shared.cfg.retention == RetentionMode::MemoryOnly {
            let mut st = self.shared.state.lock().unwrap();
            let _ = st.arena.purge(&PurgeScope::All);
            let _ = st.sparse.purge_all();
        } else if self.shared.cfg.l2_durable {
            let mut st = self.shared.state.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(20);
            if let Err(e) = st.arena.flush_l1_to_l2_with_deadline(deadline) {
                eprintln!("shardiokv: failed to flush durable L2 on shutdown: {e}");
            }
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

    loop {
        if shared.shutting_down.load(Ordering::Acquire) {
            return Ok(());
        }
        let (frame, attached_fd) = match recv_frame_with_fd(&stream, MAX_FRAME_BYTES) {
            Ok(Some(pair)) => pair,
            Ok(None) => break,
            Err(e)
                if authenticated
                    && matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
            {
                continue;
            }
            Err(e) => return Err(e),
        };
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
                    // Authenticated connections stay open across idle periods while waking
                    // periodically to observe daemon shutdown cleanly.
                    stream.set_read_timeout(Some(Duration::from_millis(250)))?;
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
                            l2_durable: shared.cfg.l2_durable,
                            calib_digest: shared.kvtc.as_ref().map(|k| k.calib_digest()),
                            hex_keys: true,
                            raw_fp8_load: true,
                            retention: (shared.cfg.retention != RetentionMode::Standard)
                                .then_some(shared.cfg.retention),
                            max_ttl_secs: shared.cfg.max_ttl.map(|d| d.as_secs().max(1)),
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

        let Some(_dispatch_guard) = shared.try_begin_dispatch() else {
            let _ = send_resp(
                &stream,
                &WireResponse::Error {
                    code: "shutting_down".into(),
                    message: "daemon is shutting down".into(),
                },
            );
            return Ok(());
        };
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
                                pool: PoolBackend::Memfd(Arc::new(pool)),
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
            let mut present: Vec<bool> = {
                let mut st = shared.state.lock().unwrap();
                keys.iter().map(|k| st.arena.contains_and_pin(k)).collect()
            };
            if !shared.peer_pool.is_empty() {
                let missing: Vec<(usize, ChunkKey)> = present
                    .iter()
                    .enumerate()
                    .filter(|&(_, &hit)| !hit)
                    .map(|(idx, _)| (idx, keys[idx]))
                    .collect();
                if !missing.is_empty() {
                    let miss_keys: Vec<ChunkKey> = missing.iter().map(|(_, k)| *k).collect();
                    let remote_hits = shared.peer_pool.batch_exists_any(&miss_keys);
                    for ((orig_idx, _), hit) in missing.into_iter().zip(remote_hits) {
                        if hit {
                            present[orig_idx] = true;
                        }
                    }
                }
            }
            WireResponse::ExistsResult { present }
        }
        WireRequest::StartSave { op_id, transfers } => {
            if transfers.iter().any(|tr| tr.raw_fp8_dst_offset.is_some()) {
                return WireResponse::Error {
                    code: "invalid_request".into(),
                    message: "raw_fp8_dst_offset is only valid on StartLoad".into(),
                };
            }
            if shared.cfg.retention == RetentionMode::MemoryOnly
                && transfers.iter().any(|tr| tr.cache_salt.is_empty())
            {
                return WireResponse::Error {
                    code: "empty_salt_forbidden".into(),
                    message: "retention: memory-only requires a non-empty cache_salt".into(),
                };
            }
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

            // 1. Gather raw bytes out of memfd in parallel off the mutex so the caller can reuse
            //    slots immediately after `StartSave` returns `Ok`, then run codec compression +
            //    arena insertion asynchronously in `rayon::spawn`.
            enum GatherPlan {
                Memfd {
                    tr: shardiokv_core::TransferSpec,
                    pool: Arc<MappedPool>,
                    slot_bytes: usize,
                },
                Ready {
                    tr: shardiokv_core::TransferSpec,
                    raw: ZeroizeBuf,
                },
            }
            let zeroize_temps = shared.cfg.retention == RetentionMode::MemoryOnly;
            let mut plans = Vec::with_capacity(transfers.len());
            {
                let st = shared.state.lock().unwrap();
                for tr in transfers {
                    match st.pools.get(&(conn_id, tr.pool_id)) {
                        Some(reg) => {
                            let slot_bytes = reg.slot_bytes.unwrap_or(default_slot_bytes);
                            match &reg.pool {
                                PoolBackend::Memfd(p) => {
                                    plans.push(GatherPlan::Memfd {
                                        tr,
                                        pool: Arc::clone(p),
                                        slot_bytes,
                                    });
                                }
                                PoolBackend::CudaIpc(p) => {
                                    match p.gather_slots(&tr.slot_ids, slot_bytes) {
                                        Ok(raw) => plans.push(GatherPlan::Ready {
                                            tr,
                                            raw: ZeroizeBuf::new(raw, zeroize_temps),
                                        }),
                                        Err(e) => {
                                            return WireResponse::Error {
                                                code: "gather_failed".into(),
                                                message: e.to_string(),
                                            };
                                        }
                                    }
                                }
                            }
                        }
                        None => {
                            return WireResponse::Error {
                                code: "unknown_pool".into(),
                                message: format!("pool {} not registered", tr.pool_id),
                            };
                        }
                    }
                }
            }

            let gathered_res: Result<Vec<(shardiokv_core::TransferSpec, ZeroizeBuf)>, String> =
                plans
                    .into_par_iter()
                    .map(|plan| match plan {
                        GatherPlan::Memfd {
                            tr,
                            pool,
                            slot_bytes,
                        } => {
                            let raw = pool
                                .gather_slots(&tr.slot_ids, slot_bytes)
                                .map_err(|e| e.to_string())?;
                            Ok((tr, ZeroizeBuf::new(raw, zeroize_temps)))
                        }
                        GatherPlan::Ready { tr, raw } => Ok((tr, raw)),
                    })
                    .collect();
            let gathered = match gathered_res {
                Ok(g) => g,
                Err(msg) => {
                    return WireResponse::Error {
                        code: "gather_failed".into(),
                        message: msg,
                    };
                }
            };
            let batch_raw_bytes: usize = gathered
                .iter()
                .fold(0usize, |acc, (_, raw)| acc.saturating_add(raw.len()));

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
                                    raw.as_slice(),
                                )
                                .map_err(|e| e.to_string())?
                        } else if zeroize_temps
                            && codec_id != CodecId::Passthrough
                            && tr.channel == shardiokv_core::ChannelKind::AttentionKv
                        {
                            encode_with_codec(
                                codec_id,
                                tr.channel,
                                raw.as_slice(),
                                conn_head_dim,
                                conn_n_kv_heads,
                            )
                            .map_err(|e| e.to_string())?
                        } else {
                            encode_with_codec_owned(
                                codec_id,
                                tr.channel,
                                raw.into_inner(),
                                conn_head_dim,
                                conn_n_kv_heads,
                            )
                            .map_err(|e| e.to_string())?
                        };
                        let elapsed_us = t0.elapsed().as_micros() as u64;
                        Ok((tr, ZeroizeEncoded::new(encoded, zeroize_temps), elapsed_us))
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
                            total_raw += encoded.raw_bytes() as u64;
                            total_comp += encoded.payload_len() as u64;
                            if let Err(e) = st.arena.insert(
                                tr.key,
                                &tr.cache_salt,
                                tr.model_digest,
                                encoded.into_inner(),
                            ) {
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
            let is_memory_only = shared.cfg.retention == RetentionMode::MemoryOnly;
            if is_memory_only && transfers.iter().any(|tr| tr.cache_salt.is_empty()) {
                return WireResponse::Error {
                    code: "empty_salt_forbidden".into(),
                    message: "retention: memory-only requires a non-empty cache_salt".into(),
                };
            }
            shared.wait_all_saves();
            let head_dim = conn_head_dim;
            let n_kv_heads = conn_n_kv_heads;
            let default_slot_bytes = shared.cfg.slot_bytes;
            // Capture purge generation before any remote fetch so a concurrent Purge fences
            // remote promotion from repopulating revoked chunks.
            let purge_gen_before = shared.purge_gen.load(Ordering::Acquire);

            // 1. Plan local L1/L2 reads under the lock (zero-copy Arc clone for L1), and capture
            //    contiguous Memfd output ranges so Rayon can decode directly into `memfd` with
            //    zero per-chunk output Vec allocations and zero serial scatter under the mutex.
            enum LoadedChunk {
                Shared(SharedEncodedChunk),
                Owned(EncodedChunk),
            }
            impl LoadedChunk {
                fn codec(&self) -> CodecId {
                    match self {
                        Self::Shared(c) => c.codec,
                        Self::Owned(c) => c.codec,
                    }
                }
                fn raw_bytes(&self) -> usize {
                    match self {
                        Self::Shared(c) => c.raw_bytes,
                        Self::Owned(c) => c.raw_bytes,
                    }
                }
                fn payload(&self) -> &[u8] {
                    match self {
                        Self::Shared(c) => &c.payload,
                        Self::Owned(c) => &c.payload,
                    }
                }
                fn to_owned_chunk(&self) -> EncodedChunk {
                    match self {
                        Self::Shared(c) => c.to_owned_chunk(),
                        Self::Owned(c) => c.clone(),
                    }
                }
            }

            let mut slots: Vec<Option<(shardiokv_core::TransferSpec, LoadedChunk)>> =
                (0..transfers.len()).map(|_| None).collect();
            let mut expected_sizes: Vec<usize> = vec![0; transfers.len()];
            let mut direct_targets: Vec<Option<(Arc<MappedPool>, usize, usize)>> =
                vec![None; transfers.len()];
            let mut raw_fp8_pools: Vec<Option<Arc<MappedPool>>> = vec![None; transfers.len()];
            let mut missing_transfers: Vec<(usize, shardiokv_core::TransferSpec)> = Vec::new();
            let mut l2_jobs: Vec<(usize, shardiokv_core::TransferSpec, crate::arena::ReadPlan)> =
                Vec::new();
            {
                let mut st = shared.state.lock().unwrap();
                for (idx, tr) in transfers.into_iter().enumerate() {
                    let Some(reg) = st.pools.get(&(conn_id, tr.pool_id)) else {
                        return WireResponse::Error {
                            code: "unknown_pool".into(),
                            message: format!("pool {} not registered", tr.pool_id),
                        };
                    };
                    let slot_bytes = reg.slot_bytes.unwrap_or(default_slot_bytes);
                    expected_sizes[idx] = tr.slot_ids.len().saturating_mul(slot_bytes);
                    if tr.raw_fp8_dst_offset.is_some() {
                        match &reg.pool {
                            PoolBackend::Memfd(pool_arc) => {
                                raw_fp8_pools[idx] = Some(Arc::clone(pool_arc));
                            }
                            PoolBackend::CudaIpc(_) => {
                                return WireResponse::Error {
                                    code: "scatter_failed".into(),
                                    message: "raw_fp8_dst_offset requires a memfd pool".into(),
                                };
                            }
                        }
                    } else if let PoolBackend::Memfd(pool_arc) = &reg.pool {
                        match pool_arc.contiguous_slot_range(&tr.slot_ids, slot_bytes) {
                            Ok(Some((start, end))) => {
                                direct_targets[idx] = Some((Arc::clone(pool_arc), start, end));
                            }
                            Ok(None) => {}
                            Err(e) => {
                                return WireResponse::Error {
                                    code: "scatter_failed".into(),
                                    message: e.to_string(),
                                };
                            }
                        }
                    }
                    match st.arena.plan_read(&tr.key) {
                        Some(crate::arena::ReadPlan::L1 { chunk, meta }) => {
                            if is_memory_only
                                && *blake3::hash(&tr.cache_salt).as_bytes() != meta.salt_hash
                            {
                                return WireResponse::Error {
                                    code: "salt_mismatch".into(),
                                    message: format!(
                                        "cache_salt does not match stored chunk {}",
                                        tr.key.to_hex()
                                    ),
                                };
                            }
                            slots[idx] = Some((tr, LoadedChunk::Shared(chunk)));
                        }
                        Some(plan @ crate::arena::ReadPlan::L2 { .. }) => {
                            l2_jobs.push((idx, tr, plan));
                        }
                        None => {
                            st.arena.record_miss();
                            missing_transfers.push((idx, tr));
                        }
                    }
                }
            }

            if !l2_jobs.is_empty() {
                let l2_results: Vec<_> = l2_jobs
                    .into_par_iter()
                    .map(|(idx, tr, plan)| {
                        let crate::arena::ReadPlan::L2 {
                            key,
                            path,
                            codec,
                            channel,
                            raw_bytes,
                            compressed_bytes,
                            payload_blake3,
                            ..
                        } = plan
                        else {
                            unreachable!("only ReadPlan::L2 queued in l2_jobs");
                        };
                        let res = crate::arena::execute_l2_read(
                            &path,
                            codec,
                            channel,
                            raw_bytes,
                            compressed_bytes,
                            payload_blake3,
                        );
                        (idx, tr, key, payload_blake3, res)
                    })
                    .collect();

                let mut first_io_err: Option<String> = None;
                {
                    let mut st = shared.state.lock().unwrap();
                    for (idx, tr, key, payload_blake3, res) in l2_results {
                        match res {
                            Ok(Some(chunk)) => {
                                st.arena.complete_l2_read(&key, payload_blake3, true, false);
                                slots[idx] = Some((tr, LoadedChunk::Owned(chunk)));
                            }
                            Ok(None) => {
                                st.arena.complete_l2_read(&key, payload_blake3, false, true);
                                missing_transfers.push((idx, tr));
                            }
                            Err(e) => {
                                st.arena
                                    .complete_l2_read(&key, payload_blake3, false, false);
                                if first_io_err.is_none() {
                                    first_io_err = Some(e.to_string());
                                }
                            }
                        }
                    }
                }
                if let Some(msg) = first_io_err {
                    return WireResponse::Error {
                        code: "arena_get_failed".into(),
                        message: msg,
                    };
                }
            }

            // 1b. If multi-node peers are configured, fetch missing compressed chunks over TCP
            // and strictly verify identity, channel/codec invariants, and expected raw size.
            // Promotion into local arena is deferred until AFTER decode succeeds and purge_gen matches!
            let mut pending_promotions: Vec<(ChunkKey, Vec<u8>, Digest32, EncodedChunk)> =
                Vec::new();
            if !missing_transfers.is_empty() && !shared.peer_pool.is_empty() {
                let miss_keys: Vec<ChunkKey> =
                    missing_transfers.iter().map(|(_, tr)| tr.key).collect();
                let remote_chunks = shared.peer_pool.fetch_missing(&miss_keys);
                for ((orig_idx, tr), maybe_remote) in
                    missing_transfers.into_iter().zip(remote_chunks)
                {
                    let Some(vchunk) = maybe_remote else {
                        return WireResponse::Error {
                            code: "cache_miss".into(),
                            message: format!(
                                "chunk {} not found locally or on peers",
                                tr.key.to_hex()
                            ),
                        };
                    };
                    let expected_salt_hash = *blake3::hash(&tr.cache_salt).as_bytes();
                    let identity_ok = vchunk.key == tr.key
                        && vchunk.salt_hash == expected_salt_hash
                        && (tr.model_digest == [0u8; 32] || vchunk.model_digest == tr.model_digest)
                        && vchunk.chunk.channel == tr.channel
                        && (tr.channel == shardiokv_core::ChannelKind::AttentionKv
                            || vchunk.chunk.codec.is_lossless())
                        && vchunk.chunk.raw_bytes == expected_sizes[orig_idx];
                    if !identity_ok {
                        return WireResponse::Error {
                            code: "cache_miss".into(),
                            message: format!(
                                "remote peer returned mismatched metadata for chunk {}",
                                tr.key.to_hex()
                            ),
                        };
                    }
                    if shared.peer_pool.promote_to_local() {
                        pending_promotions.push((
                            tr.key,
                            tr.cache_salt.clone(),
                            vchunk.model_digest,
                            vchunk.chunk.clone(),
                        ));
                    }
                    slots[orig_idx] = Some((tr, LoadedChunk::Owned(vchunk.chunk)));
                }
            } else if let Some((_, tr)) = missing_transfers.first() {
                return WireResponse::Error {
                    code: "cache_miss".into(),
                    message: format!("chunk {} not found", tr.key.to_hex()),
                };
            }

            let mut fetched = Vec::with_capacity(slots.len());
            let mut any_raw_fp8 = false;
            for (idx, ((item, mut target), raw_pool)) in slots
                .into_iter()
                .zip(direct_targets)
                .zip(raw_fp8_pools)
                .enumerate()
            {
                let Some((tr, encoded)) = item else {
                    return WireResponse::Error {
                        code: "cache_miss".into(),
                        message: "chunk not found".into(),
                    };
                };
                if let Some(off) = tr.raw_fp8_dst_offset {
                    any_raw_fp8 = true;
                    if encoded.codec() != CodecId::Fp8E4m3 {
                        return WireResponse::Error {
                            code: "decode_failed".into(),
                            message: format!(
                                "raw_fp8_dst_offset requested for non-Fp8E4m3 chunk (got {:?})",
                                encoded.codec()
                            ),
                        };
                    }
                    if encoded.raw_bytes() != expected_sizes[idx] {
                        return WireResponse::Error {
                            code: "decode_failed".into(),
                            message: format!(
                                "decoded byte length {} != expected slot size {}",
                                encoded.raw_bytes(),
                                expected_sizes[idx]
                            ),
                        };
                    }
                    if let Err(e) = Fp8E4m3RustCodec::validate_payload_with_dim(
                        encoded.payload(),
                        expected_sizes[idx],
                        Some(head_dim),
                    ) {
                        return WireResponse::Error {
                            code: "decode_failed".into(),
                            message: e.to_string(),
                        };
                    }
                    let Some(pool_arc) = raw_pool else {
                        return WireResponse::Error {
                            code: "scatter_failed".into(),
                            message: "raw_fp8_dst_offset requires a memfd pool".into(),
                        };
                    };
                    let Ok(start) = usize::try_from(off) else {
                        return WireResponse::Error {
                            code: "scatter_failed".into(),
                            message: format!("raw_fp8_dst_offset {off} overflows usize"),
                        };
                    };
                    let Some(end) = start.checked_add(encoded.payload().len()) else {
                        return WireResponse::Error {
                            code: "scatter_failed".into(),
                            message: "raw_fp8_dst_offset end overflows usize".into(),
                        };
                    };
                    if end > pool_arc.len() {
                        return WireResponse::Error {
                            code: "scatter_failed".into(),
                            message: format!(
                                "raw_fp8_dst_offset range [{start}..{end}) exceeds pool length {}",
                                pool_arc.len()
                            ),
                        };
                    }
                    target = Some((pool_arc, start, end));
                } else if encoded.codec() == CodecId::KvtcPerLayer && shared.kvtc.is_none() {
                    return WireResponse::Error {
                        code: "missing_calib".into(),
                        message: "KVTC chunk cannot decode without loaded .skvcalib".into(),
                    };
                }
                fetched.push((tr, encoded, expected_sizes[idx], target));
            }

            // Check whether every transfer targets a pairwise-disjoint contiguous Memfd range
            // and uses either raw-FP8 copy-out or a direct-into-slice codec (eliminating all
            // per-chunk output Vec allocs!).
            let can_direct_memfd = !fetched.is_empty()
                && fetched.iter().all(|(tr, enc, exp_len, tgt)| {
                    if tr.raw_fp8_dst_offset.is_some() {
                        matches!(tgt, Some((_, s, e)) if e.saturating_sub(*s) == enc.payload().len())
                    } else {
                        enc.codec() != CodecId::KvtcPerLayer
                            && matches!(tgt, Some((_, s, e)) if e.saturating_sub(*s) == *exp_len)
                    }
                })
                && {
                    let mut ranges: Vec<((u64, u64), usize, usize)> = fetched
                        .iter()
                        .map(|(_, _, _, tgt)| {
                            let (p, s, e) = tgt.as_ref().expect("checked");
                            (p.backing_id(), *s, *e)
                        })
                        .collect();
                    ranges.sort_unstable();
                    ranges
                        .windows(2)
                        .all(|w| w[0].0 != w[1].0 || w[0].2 <= w[1].1)
                };

            if can_direct_memfd {
                // Drain any in-flight async sparse prefetches before lock-free direct Memfd writes
                // so a background sparse scatter cannot alias these slots.
                shared.wait_all_prefetches();
                // 2a. Zero-allocation parallel Rayon decode (or raw FP8M copy-out) directly into
                //     pairwise-disjoint Memfd slices!
                let decode_times_res: Result<Vec<u64>, String> = fetched
                    .into_par_iter()
                    .map(|(tr, encoded, exp_len, target)| {
                        let (pool_arc, start, end) = target.expect("checked");
                        let t0 = Instant::now();
                        if encoded.raw_bytes() != exp_len {
                            return Err(format!(
                                "decoded byte length {} != expected slot size {exp_len}",
                                encoded.raw_bytes()
                            ));
                        }
                        // SAFETY: All `(pool_arc.base_addr(), start, end)` ranges in this batch
                        // were verified pairwise disjoint above, and `pool_arc` keeps the mmap
                        // alive for the full duration of this Rayon task.
                        let dst = unsafe { pool_arc.disjoint_range_mut(start, end) }
                            .map_err(|e| e.to_string())?;
                        if tr.raw_fp8_dst_offset.is_some() {
                            dst.copy_from_slice(encoded.payload());
                        } else {
                            decode_slice_into(
                                encoded.codec(),
                                encoded.payload(),
                                exp_len,
                                head_dim,
                                n_kv_heads,
                                dst,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                        Ok(t0.elapsed().as_micros() as u64)
                    })
                    .collect();
                let decode_times = match decode_times_res {
                    Ok(v) => v,
                    Err(msg) => {
                        return WireResponse::Error {
                            code: "decode_failed".into(),
                            message: msg,
                        };
                    }
                };
                let mut st = shared.state.lock().unwrap();
                let promo_fenced = st
                    .promote_blocked_until
                    .is_some_and(|until| Instant::now() < until);
                if !pending_promotions.is_empty()
                    && !promo_fenced
                    && shared.purge_gen.load(Ordering::Acquire) == purge_gen_before
                    && !shared.shutting_down.load(Ordering::Acquire)
                {
                    for (key, salt, md, chunk) in pending_promotions {
                        let _ = st.arena.insert(key, &salt, md, chunk);
                    }
                }
                for elapsed_us in decode_times {
                    st.arena.record_decode_us(elapsed_us);
                }
                return WireResponse::Ok;
            }

            if any_raw_fp8 {
                return WireResponse::Error {
                    code: "scatter_failed".into(),
                    message: "raw_fp8_dst_offset requires pairwise-disjoint memfd ranges".into(),
                };
            }

            // 2b. Fallback path (CudaIpc, KvtcPerLayer, non-contiguous or overlapping slots).
            let kvtc_ref = shared.kvtc.as_ref();
            let decoded_res: Result<Vec<_>, String> = fetched
                .into_par_iter()
                .map(|(tr, encoded, exp_len, _)| {
                    let t0 = Instant::now();
                    let mut owned = encoded.to_owned_chunk();
                    let decoded_res = if owned.codec == CodecId::KvtcPerLayer {
                        kvtc_ref
                            .expect("checked above")
                            .decode_layer(&owned, Some(tr.rope_offset))
                            .map_err(|e| e.to_string())
                    } else {
                        decode_with_codec(&owned, head_dim, n_kv_heads).map_err(|e| e.to_string())
                    };
                    if is_memory_only {
                        zeroize_slice(&mut owned.payload);
                    }
                    let decoded = ZeroizeBuf::new(decoded_res?, is_memory_only);
                    if decoded.len() != exp_len {
                        let actual_len = decoded.len();
                        return Err(format!(
                            "decoded byte length {actual_len} != expected slot size {exp_len}"
                        ));
                    }
                    let elapsed_us = t0.elapsed().as_micros() as u64;
                    Ok((tr, decoded, elapsed_us))
                })
                .collect();

            let mut decoded_items = match decoded_res {
                Ok(v) => v,
                Err(msg) => {
                    return WireResponse::Error {
                        code: "decode_failed".into(),
                        message: msg,
                    };
                }
            };

            // 3. Re-lock state: promote validated remote chunks (fenced by purge_gen and
            // cluster purge promotion-suppression window) and scatter into pools.
            let mut st = shared.state.lock().unwrap();
            let promo_fenced = st
                .promote_blocked_until
                .is_some_and(|until| Instant::now() < until);
            if !pending_promotions.is_empty()
                && !promo_fenced
                && shared.purge_gen.load(Ordering::Acquire) == purge_gen_before
                && !shared.shutting_down.load(Ordering::Acquire)
            {
                for (key, salt, md, chunk) in pending_promotions {
                    let _ = st.arena.insert(key, &salt, md, chunk);
                }
            }
            let mut scatter_err: Option<WireResponse> = None;
            for (tr, decoded, elapsed_us) in decoded_items.drain(..) {
                st.arena.record_decode_us(elapsed_us);
                if scatter_err.is_none() {
                    if let Some(reg) = st.pools.get_mut(&(conn_id, tr.pool_id)) {
                        let slot_bytes = reg.slot_bytes.unwrap_or(default_slot_bytes);
                        if let Err(e) =
                            reg.pool
                                .scatter_slots(&tr.slot_ids, slot_bytes, decoded.as_slice())
                        {
                            scatter_err = Some(WireResponse::Error {
                                code: "scatter_failed".into(),
                                message: e.to_string(),
                            });
                        }
                    } else {
                        scatter_err = Some(WireResponse::Error {
                            code: "unknown_pool".into(),
                            message: format!("pool {} not registered", tr.pool_id),
                        });
                    }
                }
            }
            if let Some(err) = scatter_err {
                return err;
            }
            WireResponse::Ok
        }
        WireRequest::WaitLayer { .. } => WireResponse::Ok,
        WireRequest::Purge { scope, propagate } => {
            let fence_ms = if propagate && !shared.peer_pool.is_empty() {
                shared.peer_pool.timeout_ms().saturating_mul(2).max(1000)
            } else {
                0
            };
            let mut local_err: Option<String> = None;
            let (mut chunks_removed, mut bytes_freed) =
                match shared.execute_local_purge(&scope, fence_ms) {
                    Ok(v) => v,
                    Err(msg) => {
                        local_err = Some(msg);
                        (0, 0)
                    }
                };
            let mut failed_peers = Vec::new();
            if propagate && !shared.peer_pool.is_empty() {
                // Always propagate to peers even if local unlink hit an error so revoked data is
                // not left alive on remote peers.
                let (rc, rb, failed) = shared.peer_pool.propagate_purge(&scope, fence_ms);
                chunks_removed += rc;
                bytes_freed += rb;
                failed_peers = failed;
                if shared.peer_pool.peers().len() >= 2 {
                    let (rc_conv, rb_conv, failed_conv) =
                        shared.peer_pool.propagate_purge(&scope, fence_ms);
                    chunks_removed += rc_conv;
                    bytes_freed += rb_conv;
                    for fp in failed_conv {
                        if !failed_peers.contains(&fp) {
                            failed_peers.push(fp);
                        }
                    }
                }
                match shared.execute_local_purge(&scope, fence_ms) {
                    Ok((rc2, rb2)) => {
                        chunks_removed += rc2;
                        bytes_freed += rb2;
                    }
                    Err(msg) => {
                        if local_err.is_none() {
                            local_err = Some(msg);
                        }
                    }
                }
            }
            if let Some(msg) = local_err {
                return WireResponse::Error {
                    code: "purge_failed".into(),
                    message: if failed_peers.is_empty() {
                        msg
                    } else {
                        format!("{msg} (failed peers: {})", failed_peers.join(", "))
                    },
                };
            }
            WireResponse::Purged {
                chunks_removed,
                bytes_freed,
                failed_peers,
            }
        }
        WireRequest::Locate { keys } => {
            shared.wait_all_saves();
            let local_present: Vec<bool> = {
                let st = shared.state.lock().unwrap();
                keys.iter().map(|k| st.arena.contains(k)).collect()
            };
            let nodes = shared.peer_pool.locate_all(&local_present, &keys);
            WireResponse::LocateResult { nodes }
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
            if shared.cfg.retention == RetentionMode::MemoryOnly {
                return WireResponse::Error {
                    code: "sparse_forbidden".into(),
                    message: "retention: memory-only forbids sparse KV RPCs".into(),
                };
            }
            if slot_ids.is_empty() {
                return WireResponse::Error {
                    code: "sparse_append_failed".into(),
                    message: "sparse append requires at least one block".into(),
                };
            }
            // 1. Hold state mutex ONLY to gather raw block bytes and register a scope-aware
            //    in-flight append fence so only matching PurgeScopes (salt/model/all) cancel it.
            let (fence_guard, blocks_raw, eff_head_dim, eff_n_kv_heads) = {
                let mut st = shared.state.lock().unwrap();
                let default_slot_bytes = shared.cfg.slot_bytes;
                let Some(reg) = st.pools.get(&(conn_id, pool_id)) else {
                    return WireResponse::Error {
                        code: "unknown_pool".into(),
                        message: format!("pool {pool_id} not registered"),
                    };
                };
                let slot_bytes = reg.slot_bytes.unwrap_or(default_slot_bytes);
                let mut gathered = Vec::with_capacity(slot_ids.len());
                for &sid in &slot_ids {
                    match reg.pool.gather_slots(&[sid], slot_bytes) {
                        Ok(b) => gathered.push(b),
                        Err(e) => {
                            return WireResponse::Error {
                                code: "gather_failed".into(),
                                message: e.to_string(),
                            };
                        }
                    }
                }
                let (def_hd, def_kvh) = st.sparse.default_dims();
                let hd = if conn_head_dim > 0 {
                    conn_head_dim
                } else {
                    def_hd
                };
                let kvh = if conn_n_kv_heads > 0 {
                    conn_n_kv_heads
                } else {
                    def_kvh
                };
                let append_id = st.next_sparse_append_id;
                st.next_sparse_append_id = st.next_sparse_append_id.wrapping_add(1);
                let salt_hash = *blake3::hash(&cache_salt).as_bytes();
                let layer_qkey = (session_id.clone(), salt_hash, layer_id);
                st.in_flight_sparse_appends.insert(
                    append_id,
                    InFlightSparseAppend {
                        cache_salt: cache_salt.clone(),
                        model_digest,
                        invalidated: false,
                    },
                );
                st.sparse_layer_queues
                    .entry(layer_qkey.clone())
                    .or_default()
                    .push_back(append_id);
                let guard = SparseAppendFenceGuard {
                    shared,
                    append_id,
                    layer_qkey,
                    active: true,
                };
                (guard, gathered, hd, kvh)
            };

            // 2. Run Rayon-parallel key extraction + codec compression OUTSIDE the state mutex
            //    so concurrent async prefetch workers can never deadlock waiting for the mutex.
            let prepared = match prepare_sparse_blocks(
                &blocks_raw,
                layer_id,
                eff_head_dim,
                eff_n_kv_heads,
                token_offset,
                tokens_per_block,
                conn_codec,
                shared.kvtc.as_ref(),
            ) {
                Ok(p) => p,
                Err(e) => {
                    return WireResponse::Error {
                        code: "sparse_append_failed".into(),
                        message: e.to_string(),
                    };
                }
            };

            // 3. Re-acquire state mutex, wait for any earlier same-layer append to commit so
            //    chronological block order is preserved, verify no matching PurgeScope invalidated
            //    this append, then atomically admit and commit.
            let mut st = shared.state.lock().unwrap();
            while st
                .sparse_layer_queues
                .get(&fence_guard.layer_qkey)
                .and_then(|q| q.front().copied())
                != Some(fence_guard.append_id)
            {
                if shared.shutting_down.load(Ordering::Acquire) {
                    break;
                }
                st = shared.sparse_commit_cvar.wait(st).unwrap();
            }
            let invalidated = fence_guard.is_invalidated(&st);
            if invalidated || shared.shutting_down.load(Ordering::Acquire) {
                fence_guard.finish(&mut st);
                return WireResponse::Error {
                    code: "sparse_append_purged".into(),
                    message: "concurrent purge invalidated in-flight sparse append".into(),
                };
            }
            let commit_res = st.sparse.commit_prepared_blocks(
                &session_id,
                &cache_salt,
                model_digest,
                layer_id,
                eff_head_dim,
                eff_n_kv_heads,
                tokens_per_block,
                prepared,
            );
            fence_guard.finish(&mut st);
            match commit_res {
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
            hint_blocks,
        } => {
            if shared.cfg.retention == RetentionMode::MemoryOnly {
                return WireResponse::Error {
                    code: "sparse_forbidden".into(),
                    message: "retention: memory-only forbids sparse KV RPCs".into(),
                };
            }
            run_sparse_query_and_scatter(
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
                &hint_blocks,
            )
        }
        WireRequest::SparseQueryBlocksBatch { queries } => {
            if shared.cfg.retention == RetentionMode::MemoryOnly {
                return WireResponse::Error {
                    code: "sparse_forbidden".into(),
                    message: "retention: memory-only forbids sparse KV RPCs".into(),
                };
            }
            run_sparse_query_batch_and_scatter(shared, conn_id, &queries)
        }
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
            hint_blocks,
        } => {
            if shared.cfg.retention == RetentionMode::MemoryOnly {
                return WireResponse::Error {
                    code: "sparse_forbidden".into(),
                    message: "retention: memory-only forbids sparse KV RPCs".into(),
                };
            }
            if let Err(err_resp) = validate_sparse_single_request(
                shared,
                conn_id,
                pool_id,
                &dst_slot_ids,
                &hint_blocks,
            ) {
                return *err_resp;
            }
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
                    &hint_blocks,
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
            if shared.cfg.retention == RetentionMode::MemoryOnly {
                return WireResponse::Error {
                    code: "sparse_forbidden".into(),
                    message: "retention: memory-only forbids sparse KV RPCs".into(),
                };
            }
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
            let mut m = {
                let st = shared.state.lock().unwrap();
                st.arena.metrics()
            };
            let pm = shared.peer_pool.metrics();
            m.peer_hits = pm.peer_hits;
            m.peer_misses = pm.peer_misses;
            m.peer_bytes_received = pm.peer_bytes_received;
            m.peer_errors = pm.peer_errors;
            m.peers_configured = pm.peers_configured;
            WireResponse::Metrics(m)
        }
    }
}

const MAX_SPARSE_BATCH_QUERIES: usize = 256;
const MAX_SPARSE_DST_SLOTS_PER_QUERY: usize = 4096;
const MAX_SPARSE_TOTAL_DST_SLOTS: usize = 16_384;
const MAX_SPARSE_HINTS_PER_QUERY: usize = 4096;
const MAX_SPARSE_DECODED_BYTES_PER_RPC: usize = 256 * 1024 * 1024;

fn validate_sparse_dst_slots(
    pools: &HashMap<(u64, u32), RegisteredPool>,
    default_slot_bytes: usize,
    conn_id: u64,
    pool_id: u32,
    dst_slot_ids: &[u32],
    seen_dst: &mut std::collections::HashSet<(u32, u32)>,
) -> Result<usize, Box<WireResponse>> {
    if dst_slot_ids.len() > MAX_SPARSE_DST_SLOTS_PER_QUERY {
        return Err(Box::new(WireResponse::Error {
            code: "sparse_limit_exceeded".into(),
            message: format!(
                "dst_slot_ids length {} exceeds maximum {MAX_SPARSE_DST_SLOTS_PER_QUERY}",
                dst_slot_ids.len()
            ),
        }));
    }
    let Some(reg) = pools.get(&(conn_id, pool_id)) else {
        return Err(Box::new(WireResponse::Error {
            code: "unknown_pool".into(),
            message: format!("pool {pool_id} not registered"),
        }));
    };
    let slot_bytes = reg.slot_bytes.unwrap_or(default_slot_bytes);
    if slot_bytes == 0 {
        return Err(Box::new(WireResponse::Error {
            code: "invalid_pool".into(),
            message: format!("pool {pool_id} has zero slot_bytes"),
        }));
    }
    let pool_len = reg.pool.len();
    for &slot_id in dst_slot_ids {
        let in_bounds = (slot_id as usize)
            .checked_mul(slot_bytes)
            .and_then(|start| start.checked_add(slot_bytes))
            .is_some_and(|end| end <= pool_len);
        if !in_bounds {
            return Err(Box::new(WireResponse::Error {
                code: "scatter_failed".into(),
                message: format!(
                    "slot {slot_id} (stride {slot_bytes}) exceeds mapped pool length {pool_len}"
                ),
            }));
        }
        if !seen_dst.insert((pool_id, slot_id)) {
            return Err(Box::new(WireResponse::Error {
                code: "overlapping_dst_slot".into(),
                message: format!("duplicate destination (pool_id={pool_id}, slot_id={slot_id})"),
            }));
        }
    }
    Ok(slot_bytes)
}

fn validate_sparse_single_request(
    shared: &Arc<SharedDaemon>,
    conn_id: u64,
    pool_id: u32,
    dst_slot_ids: &[u32],
    hint_blocks: &[u32],
) -> Result<(), Box<WireResponse>> {
    if hint_blocks.len() > MAX_SPARSE_HINTS_PER_QUERY {
        return Err(Box::new(WireResponse::Error {
            code: "sparse_limit_exceeded".into(),
            message: format!(
                "hint_blocks length {} exceeds maximum {MAX_SPARSE_HINTS_PER_QUERY}",
                hint_blocks.len()
            ),
        }));
    }
    let st = shared.state.lock().unwrap();
    let mut seen_dst = std::collections::HashSet::with_capacity(dst_slot_ids.len());
    validate_sparse_dst_slots(
        &st.pools,
        shared.cfg.slot_bytes,
        conn_id,
        pool_id,
        dst_slot_ids,
        &mut seen_dst,
    )?;
    Ok(())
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
    hint_blocks: &[u32],
) -> WireResponse {
    if hint_blocks.len() > MAX_SPARSE_HINTS_PER_QUERY {
        return WireResponse::Error {
            code: "sparse_limit_exceeded".into(),
            message: format!(
                "hint_blocks length {} exceeds maximum {MAX_SPARSE_HINTS_PER_QUERY}",
                hint_blocks.len()
            ),
        };
    }

    // 1. Hold state mutex only for validation + microseconds-scale 2-level Super-Box + DC-Box scan.
    let plan = {
        let st = shared.state.lock().unwrap();
        let mut seen_dst = std::collections::HashSet::with_capacity(dst_slot_ids.len());
        if let Err(err_resp) = validate_sparse_dst_slots(
            &st.pools,
            shared.cfg.slot_bytes,
            conn_id,
            pool_id,
            dst_slot_ids,
            &mut seen_dst,
        ) {
            return *err_resp;
        }
        let plan = match st.sparse.plan_query_with_hints(
            session_id,
            cache_salt,
            layer_id,
            query,
            top_ub,
            top_mid,
            expand_lo,
            expand_hi,
            dst_slot_ids.len(),
            hint_blocks,
        ) {
            Ok(p) => p,
            Err(e) => {
                return WireResponse::Error {
                    code: "sparse_query_failed".into(),
                    message: e.to_string(),
                };
            }
        };
        if plan.planned_decoded_bytes > MAX_SPARSE_DECODED_BYTES_PER_RPC {
            return WireResponse::Error {
                code: "sparse_limit_exceeded".into(),
                message: format!(
                    "planned decoded bytes {} exceeds maximum {MAX_SPARSE_DECODED_BYTES_PER_RPC}",
                    plan.planned_decoded_bytes
                ),
            };
        }
        plan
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

    // 3. Re-lock once, prevalidate all destination slots & lengths before any write, then scatter.
    let mut st = shared.state.lock().unwrap();
    let mut seen_dst = std::collections::HashSet::with_capacity(qout.decoded_blocks.len());
    let slot_bytes = match validate_sparse_dst_slots(
        &st.pools,
        shared.cfg.slot_bytes,
        conn_id,
        pool_id,
        &dst_slot_ids[..qout.decoded_blocks.len()],
        &mut seen_dst,
    ) {
        Ok(sb) => sb,
        Err(err_resp) => return *err_resp,
    };
    for raw in &qout.decoded_blocks {
        if raw.len() != slot_bytes {
            return WireResponse::Error {
                code: "scatter_failed".into(),
                message: format!(
                    "decoded block length {} != pool slot_bytes {slot_bytes}",
                    raw.len()
                ),
            };
        }
    }
    let reg = st
        .pools
        .get_mut(&(conn_id, pool_id))
        .expect("pool validated");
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

fn run_sparse_query_batch_and_scatter(
    shared: &Arc<SharedDaemon>,
    conn_id: u64,
    queries: &[shardiokv_core::SparseBatchQueryItem],
) -> WireResponse {
    if queries.is_empty() {
        return WireResponse::SparseQueryBlocksBatchAck {
            results: Vec::new(),
        };
    }
    if queries.len() > MAX_SPARSE_BATCH_QUERIES {
        return WireResponse::Error {
            code: "sparse_limit_exceeded".into(),
            message: format!(
                "batch query count {} exceeds maximum {MAX_SPARSE_BATCH_QUERIES}",
                queries.len()
            ),
        };
    }
    let mut total_dst_slots = 0usize;
    for q in queries {
        if q.hint_blocks.len() > MAX_SPARSE_HINTS_PER_QUERY {
            return WireResponse::Error {
                code: "sparse_limit_exceeded".into(),
                message: format!(
                    "hint_blocks length {} exceeds maximum {MAX_SPARSE_HINTS_PER_QUERY}",
                    q.hint_blocks.len()
                ),
            };
        }
        if q.dst_slot_ids.len() > MAX_SPARSE_DST_SLOTS_PER_QUERY {
            return WireResponse::Error {
                code: "sparse_limit_exceeded".into(),
                message: format!(
                    "dst_slot_ids length {} exceeds maximum {MAX_SPARSE_DST_SLOTS_PER_QUERY}",
                    q.dst_slot_ids.len()
                ),
            };
        }
        total_dst_slots = total_dst_slots.saturating_add(q.dst_slot_ids.len());
        if total_dst_slots > MAX_SPARSE_TOTAL_DST_SLOTS {
            return WireResponse::Error {
                code: "sparse_limit_exceeded".into(),
                message: format!(
                    "aggregate dst_slot_ids count {total_dst_slots} exceeds maximum {MAX_SPARSE_TOTAL_DST_SLOTS}"
                ),
            };
        }
    }

    // 1. Validate all pools/slots/overlaps and plan ALL queries under ONE state lock acquisition.
    let plans: Vec<_> = {
        let st = shared.state.lock().unwrap();
        let mut seen_dst = std::collections::HashSet::with_capacity(total_dst_slots);
        let mut total_decoded_bytes = 0usize;
        let mut out = Vec::with_capacity(queries.len());
        for q in queries {
            if let Err(err_resp) = validate_sparse_dst_slots(
                &st.pools,
                shared.cfg.slot_bytes,
                conn_id,
                q.pool_id,
                &q.dst_slot_ids,
                &mut seen_dst,
            ) {
                return *err_resp;
            }
            let plan = match st.sparse.plan_query_with_hints(
                &q.session_id,
                &q.cache_salt,
                q.layer_id,
                &q.query,
                q.top_ub,
                q.top_mid,
                q.expand_lo,
                q.expand_hi,
                q.dst_slot_ids.len(),
                &q.hint_blocks,
            ) {
                Ok(p) => p,
                Err(e) => {
                    return WireResponse::Error {
                        code: "sparse_query_failed".into(),
                        message: e.to_string(),
                    };
                }
            };
            total_decoded_bytes = match total_decoded_bytes.checked_add(plan.planned_decoded_bytes)
            {
                Some(b) if b <= MAX_SPARSE_DECODED_BYTES_PER_RPC => b,
                _ => {
                    return WireResponse::Error {
                        code: "sparse_limit_exceeded".into(),
                        message: format!(
                            "aggregate planned decoded bytes exceeds maximum {MAX_SPARSE_DECODED_BYTES_PER_RPC}"
                        ),
                    };
                }
            };
            out.push(plan);
        }
        out
    };

    // 2. Execute ALL queries' RAM/NVMe decodes concurrently on Rayon with zero lock contention.
    let kvtc_ref = shared.kvtc.as_ref();
    let outputs: Result<Vec<_>, _> = plans
        .into_par_iter()
        .map(|plan| execute_sparse_decode_plan(plan, kvtc_ref))
        .collect();
    let outputs = match outputs {
        Ok(v) => v,
        Err(e) => {
            return WireResponse::Error {
                code: "sparse_query_failed".into(),
                message: e.to_string(),
            };
        }
    };

    // 3. Re-lock once, prevalidate EVERY destination & block size across the entire batch
    //    before mutating any pool, then scatter all decoded blocks.
    let mut st = shared.state.lock().unwrap();
    let mut seen_dst = std::collections::HashSet::with_capacity(total_dst_slots);
    let mut slot_bytes_per_query = Vec::with_capacity(outputs.len());
    for (q, qout) in queries.iter().zip(outputs.iter()) {
        let sb = match validate_sparse_dst_slots(
            &st.pools,
            shared.cfg.slot_bytes,
            conn_id,
            q.pool_id,
            &q.dst_slot_ids[..qout.decoded_blocks.len()],
            &mut seen_dst,
        ) {
            Ok(sb) => sb,
            Err(err_resp) => return *err_resp,
        };
        for raw in &qout.decoded_blocks {
            if raw.len() != sb {
                return WireResponse::Error {
                    code: "scatter_failed".into(),
                    message: format!("decoded block length {} != pool slot_bytes {sb}", raw.len()),
                };
            }
        }
        slot_bytes_per_query.push(sb);
    }

    let mut results = Vec::with_capacity(outputs.len());
    for ((q, qout), slot_bytes) in queries.iter().zip(outputs).zip(slot_bytes_per_query) {
        let reg = st
            .pools
            .get_mut(&(conn_id, q.pool_id))
            .expect("pool prevalidated");
        let mut bytes_loaded = 0u64;
        for (raw, &slot) in qout.decoded_blocks.iter().zip(q.dst_slot_ids.iter()) {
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
        results.push(shardiokv_core::SparseBatchQueryResult {
            total_blocks: qout.total_blocks,
            selected_blocks: qout.selected_blocks,
            token_spans: qout.token_spans,
            prune_ratio,
            bytes_loaded,
        });
    }

    WireResponse::SparseQueryBlocksBatchAck { results }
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
            l2_durable: false,
            sparse_ram_tier_bytes: 0,
            retention: RetentionMode::Standard,
            max_ttl: None,
            allow_swap: false,
            codec: CodecId::TurboQuant35,
            head_dim: 128,
            n_kv_heads: 8,
            slot_bytes,
            kvtc_calib_path: None,
            kvtc_use_gpu: false,
            peer_listen: None,
            peers: Vec::new(),
            peer_token_hex: None,
            peer_timeout_ms: 2000,
            peer_promote: true,
            peer_tls: None,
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
                            raw_fp8_dst_offset: None,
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
                            raw_fp8_dst_offset: None,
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
                            raw_fp8_dst_offset: None,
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
                            raw_fp8_dst_offset: None,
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
                propagate: false,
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
                raw_fp8_dst_offset: None,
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
                            raw_fp8_dst_offset: None,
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
                            raw_fp8_dst_offset: None,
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
                propagate: false,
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

    #[test]
    fn durable_l2_server_restart_preserves_l1_and_l2_chunks() {
        let tmp = std::env::temp_dir().join(format!(
            "shardiokv_durable_srv_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sock = tmp.join("shardiokv.sock");
        let l2 = tmp.join("l2");
        let token = "durabletoken0123456789abcdef0123456789abcdef0123456789abcdef0123".to_string();
        let head_dim = 128usize;
        let slot_bytes = 64 * head_dim * 2;

        let layout = KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "K_THEN_V_NHD".into(),
            tp_size: 1,
            kv_rank: 0,
            head_dim: head_dim as u16,
            n_kv_heads: 8,
        };
        let key_attn = ChunkKey::derive(
            &ChunkKeyInput {
                model_digest: [0x11; 32],
                layout_digest: layout.digest(),
                channel_kind: ChannelKind::AttentionKv,
                codec_id: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
                layer_group_id: 0,
                prefix_token_hash: chain_prefix_hash(None, &[1, 2, 3, 4]),
                cache_salt: b"tenant-durable",
                chunk_token_offset: 0,
            },
            RetentionMode::Standard,
        )
        .unwrap();
        let key_rec = ChunkKey::derive(
            &ChunkKeyInput {
                model_digest: [0x11; 32],
                layout_digest: layout.digest(),
                channel_kind: ChannelKind::RecurrentState,
                codec_id: CodecId::Passthrough,
                calib_digest: [0u8; 32],
                layer_group_id: 1,
                prefix_token_hash: chain_prefix_hash(None, &[1, 2, 3, 4]),
                cache_salt: b"tenant-durable",
                chunk_token_offset: 0,
            },
            RetentionMode::Standard,
        )
        .unwrap();

        let attn_data: Vec<u8> = (0..slot_bytes).map(|i| ((i * 13) & 0xff) as u8).collect();
        let rec_data: Vec<u8> = (0..slot_bytes)
            .map(|i| ((i * 29 + 7) & 0xff) as u8)
            .collect();

        // 1. Start durable server, write chunks (staying in L1), and gracefully stop.
        {
            let mut cfg = base_cfg(sock.clone(), token.clone(), Some(l2.clone()), slot_bytes);
            cfg.l2_durable = true;
            let mut srv = ShardioKvServer::start(cfg).unwrap();
            let stream = UnixStream::connect(&sock).unwrap();
            let ack = rpc(
                &stream,
                &WireRequest::Hello {
                    protocol_version: PROTOCOL_VERSION,
                    launch_token_hex: token.clone(),
                    engine_id: "durable-writer".into(),
                    layout: layout.clone(),
                    preferred_codec: CodecId::TurboQuant35,
                    calib_digest: [0u8; 32],
                },
                None,
            );
            assert!(matches!(
                ack,
                WireResponse::HelloAck {
                    l2_enabled: true,
                    l2_durable: true,
                    ..
                }
            ));

            let memfd = create_memfd(slot_bytes * 4);
            let mut map = MappedPool::from_fd(memfd.try_clone().unwrap(), slot_bytes * 4).unwrap();
            map.scatter_slots(&[0], slot_bytes, &attn_data).unwrap();
            map.scatter_slots(&[1], slot_bytes, &rec_data).unwrap();
            assert_eq!(
                rpc(
                    &stream,
                    &WireRequest::RegisterPool {
                        pool_id: 1,
                        kind: PoolKind::Memfd,
                        byte_len: (slot_bytes * 4) as u64,
                        ipc_handle: vec![],
                        slot_bytes: Some(slot_bytes as u32),
                    },
                    Some(memfd.as_raw_fd()),
                ),
                WireResponse::Ok
            );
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
                                slot_ids: vec![0],
                                layer_group_id: 0,
                                rope_offset: 0,
                                cache_salt: b"tenant-durable".to_vec(),
                                model_digest: [0x11; 32],
                                raw_fp8_dst_offset: None,
                            },
                            TransferSpec {
                                key: key_rec,
                                channel: ChannelKind::RecurrentState,
                                pool_id: 1,
                                slot_ids: vec![1],
                                layer_group_id: 1,
                                rope_offset: 0,
                                cache_salt: b"tenant-durable".to_vec(),
                                model_digest: [0x11; 32],
                                raw_fp8_dst_offset: None,
                            },
                        ],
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
                        timeout_ms: 5000,
                    },
                    None,
                ),
                WireResponse::SaveComplete { .. }
            ));
            // Graceful stop flushes L1 -> L2 + atomic manifest.v1.json.
            srv.stop();
        }

        // 2. Restart durable server on same l2_dir and verify full recovery.
        let mut cfg2 = base_cfg(sock.clone(), token.clone(), Some(l2.clone()), slot_bytes);
        cfg2.l2_durable = true;
        let mut srv2 = ShardioKvServer::start(cfg2).unwrap();
        let stream2 = UnixStream::connect(&sock).unwrap();
        let _ = rpc(
            &stream2,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token,
                engine_id: "durable-reader".into(),
                layout,
                preferred_codec: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
            },
            None,
        );
        let WireResponse::Metrics(m) = rpc(&stream2, &WireRequest::Metrics, None) else {
            panic!("expected metrics");
        };
        assert_eq!(m.l2_durable_recovered_chunks, 2);
        assert_eq!(
            rpc(
                &stream2,
                &WireRequest::BatchExists {
                    keys: vec![key_attn, key_rec],
                },
                None,
            ),
            WireResponse::ExistsResult {
                present: vec![true, true],
            }
        );

        let memfd2 = create_memfd(slot_bytes * 4);
        let map2 = MappedPool::from_fd(memfd2.try_clone().unwrap(), slot_bytes * 4).unwrap();
        assert_eq!(
            rpc(
                &stream2,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: (slot_bytes * 4) as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(memfd2.as_raw_fd()),
            ),
            WireResponse::Ok
        );
        assert_eq!(
            rpc(
                &stream2,
                &WireRequest::StartLoad {
                    op_id: 2,
                    request_id: "req-durable".into(),
                    transfers: vec![
                        TransferSpec {
                            key: key_attn,
                            channel: ChannelKind::AttentionKv,
                            pool_id: 1,
                            slot_ids: vec![2],
                            layer_group_id: 0,
                            rope_offset: 0,
                            cache_salt: b"tenant-durable".to_vec(),
                            model_digest: [0x11; 32],
                            raw_fp8_dst_offset: None,
                        },
                        TransferSpec {
                            key: key_rec,
                            channel: ChannelKind::RecurrentState,
                            pool_id: 1,
                            slot_ids: vec![3],
                            layer_group_id: 1,
                            rope_offset: 0,
                            cache_salt: b"tenant-durable".to_vec(),
                            model_digest: [0x11; 32],
                            raw_fp8_dst_offset: None,
                        },
                    ],
                },
                None,
            ),
            WireResponse::Ok
        );
        // RecurrentState is bit-exact across daemon restarts.
        assert_eq!(map2.gather_slots(&[3], slot_bytes).unwrap(), rec_data);
        assert_eq!(
            map2.gather_slots(&[2], slot_bytes).unwrap().len(),
            slot_bytes
        );

        srv2.stop();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn multinode_peer_pool_exists_load_promote_locate_purge_and_fail_open() {
        let tmp = std::env::temp_dir().join(format!(
            "shardiokv_peer_mesh_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sock_a = tmp.join("node_a.sock");
        let sock_b = tmp.join("node_b.sock");
        let sock_bad_auth = tmp.join("node_bad_auth.sock");
        let token = "peermeshtoken0123456789abcdef0123456789abcdef0123456789abcdef01".to_string();
        let peer_secret =
            "sharedclustersecret0123456789abcdef0123456789abcdef0123456789ab".to_string();
        let head_dim = 128usize;
        let slot_bytes = 64 * head_dim * 2;

        // 1. Start Node A with peer TCP listener on ephemeral localhost port.
        let mut cfg_a = base_cfg(sock_a.clone(), token.clone(), None, slot_bytes);
        cfg_a.peer_listen = Some("127.0.0.1:0".into());
        cfg_a.peer_token_hex = Some(peer_secret.clone());
        let mut node_a = ShardioKvServer::start(cfg_a).unwrap();
        let peer_a_addr = node_a.peer_addr().expect("node A peer addr").to_string();

        // 2. Start Node B pointing at Node A + an unreachable peer port (proves fail-open).
        let mut cfg_b = base_cfg(sock_b.clone(), token.clone(), None, slot_bytes);
        cfg_b.peer_listen = Some("127.0.0.1:0".into());
        cfg_b.peers = vec![peer_a_addr.clone(), "127.0.0.1:1".into()];
        cfg_b.peer_token_hex = Some(peer_secret.clone());
        cfg_b.peer_timeout_ms = 250;
        cfg_b.peer_promote = true;
        let mut node_b = ShardioKvServer::start(cfg_b).unwrap();

        // 3. Start Node C with WRONG peer token (valid length >= 32, wrong secret) pointing at Node A.
        let mut cfg_bad = base_cfg(sock_bad_auth.clone(), token.clone(), None, slot_bytes);
        cfg_bad.peers = vec![peer_a_addr.clone()];
        cfg_bad.peer_token_hex =
            Some("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".into());
        cfg_bad.peer_timeout_ms = 250;
        let mut node_bad = ShardioKvServer::start(cfg_bad).unwrap();

        // 3b. Empty/short peer token MUST be rejected at startup!
        let mut cfg_short = base_cfg(tmp.join("short.sock"), token.clone(), None, slot_bytes);
        cfg_short.peer_listen = Some("127.0.0.1:0".into());
        cfg_short.peer_token_hex = Some("   ".into());
        assert!(ShardioKvServer::start(cfg_short).is_err());

        let layout = KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "K_THEN_V_NHD".into(),
            tp_size: 2,
            kv_rank: 0,
            head_dim: head_dim as u16,
            n_kv_heads: 8,
        };
        let key_0 = ChunkKey::derive(
            &ChunkKeyInput {
                model_digest: [0x22; 32],
                layout_digest: layout.digest(),
                channel_kind: ChannelKind::RecurrentState,
                codec_id: CodecId::Passthrough,
                calib_digest: [0u8; 32],
                layer_group_id: 0,
                prefix_token_hash: chain_prefix_hash(None, &[10, 20, 30, 40]),
                cache_salt: b"tenant-mesh",
                chunk_token_offset: 0,
            },
            RetentionMode::Standard,
        )
        .unwrap();
        let key_1 = ChunkKey::derive(
            &ChunkKeyInput {
                model_digest: [0x22; 32],
                layout_digest: layout.digest(),
                channel_kind: ChannelKind::AttentionKv,
                codec_id: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
                layer_group_id: 0,
                prefix_token_hash: chain_prefix_hash(None, &[10, 20, 30, 40, 50, 60]),
                cache_salt: b"tenant-mesh",
                chunk_token_offset: 64,
            },
            RetentionMode::Standard,
        )
        .unwrap();
        let key_missing = ChunkKey([0xee; 32]);

        let raw_0: Vec<u8> = (0..slot_bytes)
            .map(|i| ((i * 7 + 3) & 0xff) as u8)
            .collect();
        let raw_1: Vec<u8> = (0..slot_bytes)
            .map(|i| ((i * 19 + 11) & 0xff) as u8)
            .collect();

        // Save key_0 and key_1 ONLY on Node A.
        let stream_a = UnixStream::connect(&sock_a).unwrap();
        let _ = rpc(
            &stream_a,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token.clone(),
                engine_id: "node-a-worker".into(),
                layout: layout.clone(),
                preferred_codec: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
            },
            None,
        );
        let memfd_a = create_memfd(slot_bytes * 2);
        let mut map_a = MappedPool::from_fd(memfd_a.try_clone().unwrap(), slot_bytes * 2).unwrap();
        map_a.scatter_slots(&[0], slot_bytes, &raw_0).unwrap();
        map_a.scatter_slots(&[1], slot_bytes, &raw_1).unwrap();
        assert_eq!(
            rpc(
                &stream_a,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: (slot_bytes * 2) as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(memfd_a.as_raw_fd()),
            ),
            WireResponse::Ok
        );
        assert_eq!(
            rpc(
                &stream_a,
                &WireRequest::StartSave {
                    op_id: 1,
                    transfers: vec![
                        TransferSpec {
                            key: key_0,
                            channel: ChannelKind::RecurrentState,
                            pool_id: 1,
                            slot_ids: vec![0],
                            layer_group_id: 0,
                            rope_offset: 0,
                            cache_salt: b"tenant-mesh".to_vec(),
                            model_digest: [0x22; 32],
                            raw_fp8_dst_offset: None,
                        },
                        TransferSpec {
                            key: key_1,
                            channel: ChannelKind::AttentionKv,
                            pool_id: 1,
                            slot_ids: vec![1],
                            layer_group_id: 0,
                            rope_offset: 64,
                            cache_salt: b"tenant-mesh".to_vec(),
                            model_digest: [0x22; 32],
                            raw_fp8_dst_offset: None,
                        },
                    ],
                },
                None,
            ),
            WireResponse::Ok
        );
        assert!(matches!(
            rpc(
                &stream_a,
                &WireRequest::WaitSave {
                    op_id: 1,
                    timeout_ms: 5000,
                },
                None,
            ),
            WireResponse::SaveComplete { .. }
        ));

        // Wrong-token Node C must NOT see Node A's chunks.
        let stream_bad = UnixStream::connect(&sock_bad_auth).unwrap();
        let _ = rpc(
            &stream_bad,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token.clone(),
                engine_id: "node-bad".into(),
                layout: layout.clone(),
                preferred_codec: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
            },
            None,
        );
        assert_eq!(
            rpc(
                &stream_bad,
                &WireRequest::BatchExists {
                    keys: vec![key_0, key_1],
                },
                None,
            ),
            WireResponse::ExistsResult {
                present: vec![false, false],
            }
        );

        // Connect to Node B and test Locate, BatchExists, StartLoad (remote fetch + promote), and Purge propagation.
        let stream_b = UnixStream::connect(&sock_b).unwrap();
        let _ = rpc(
            &stream_b,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token,
                engine_id: "node-b-worker".into(),
                layout,
                preferred_codec: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
            },
            None,
        );

        // Locate should report local=0, Node A=2 (reachable), dead peer=0 (unreachable).
        let WireResponse::LocateResult { nodes } = rpc(
            &stream_b,
            &WireRequest::Locate {
                keys: vec![key_0, key_1, key_missing],
            },
            None,
        ) else {
            panic!("expected LocateResult");
        };
        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[0].node_id, "local");
        assert_eq!(nodes[0].matched_prefix_chunks, 0);
        assert!(nodes[0].reachable);
        assert_eq!(nodes[1].node_id, peer_a_addr);
        assert_eq!(nodes[1].matched_prefix_chunks, 2);
        assert_eq!(nodes[1].total_present_chunks, 2);
        assert!(nodes[1].reachable);
        assert!(!nodes[2].reachable);

        // BatchExists on Node B sees Node A's chunks transparently across the peer pool.
        assert_eq!(
            rpc(
                &stream_b,
                &WireRequest::BatchExists {
                    keys: vec![key_0, key_1, key_missing],
                },
                None,
            ),
            WireResponse::ExistsResult {
                present: vec![true, true, false],
            }
        );

        // StartLoad on Node B fetches compressed bytes from Node A, promotes locally, and decodes into memfd.
        let memfd_b = create_memfd(slot_bytes * 2);
        let map_b = MappedPool::from_fd(memfd_b.try_clone().unwrap(), slot_bytes * 2).unwrap();
        assert_eq!(
            rpc(
                &stream_b,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: (slot_bytes * 2) as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(memfd_b.as_raw_fd()),
            ),
            WireResponse::Ok
        );
        assert_eq!(
            rpc(
                &stream_b,
                &WireRequest::StartLoad {
                    op_id: 10,
                    request_id: "remote-hit".into(),
                    transfers: vec![
                        TransferSpec {
                            key: key_0,
                            channel: ChannelKind::RecurrentState,
                            pool_id: 1,
                            slot_ids: vec![0],
                            layer_group_id: 0,
                            rope_offset: 0,
                            cache_salt: b"tenant-mesh".to_vec(),
                            model_digest: [0x22; 32],
                            raw_fp8_dst_offset: None,
                        },
                        TransferSpec {
                            key: key_1,
                            channel: ChannelKind::AttentionKv,
                            pool_id: 1,
                            slot_ids: vec![1],
                            layer_group_id: 0,
                            rope_offset: 64,
                            cache_salt: b"tenant-mesh".to_vec(),
                            model_digest: [0x22; 32],
                            raw_fp8_dst_offset: None,
                        },
                    ],
                },
                None,
            ),
            WireResponse::Ok
        );
        assert_eq!(map_b.gather_slots(&[0], slot_bytes).unwrap(), raw_0);
        assert_eq!(
            map_b.gather_slots(&[1], slot_bytes).unwrap().len(),
            slot_bytes
        );

        let WireResponse::Metrics(mb) = rpc(&stream_b, &WireRequest::Metrics, None) else {
            panic!("expected metrics");
        };
        assert_eq!(mb.peers_configured, 2);
        assert_eq!(mb.peer_hits, 2);
        assert!(mb.peer_bytes_received > 0);
        assert!(mb.peer_errors >= 1);

        // Propagated salt purge from Node B clears BOTH Node B (promoted) and Node A,
        // AND explicitly reports the unreachable dead peer ("127.0.0.1:1") in `failed_peers`!
        let purged = rpc(
            &stream_b,
            &WireRequest::Purge {
                scope: PurgeScope::Salt(b"tenant-mesh".to_vec()),
                propagate: true,
            },
            None,
        );
        assert!(matches!(
            purged,
            WireResponse::Purged {
                chunks_removed: 4,
                ref failed_peers,
                ..
            } if failed_peers == &vec!["127.0.0.1:1".to_string()]
        ));
        assert_eq!(
            rpc(
                &stream_a,
                &WireRequest::BatchExists {
                    keys: vec![key_0, key_1],
                },
                None,
            ),
            WireResponse::ExistsResult {
                present: vec![false, false],
            }
        );

        node_bad.stop();
        node_b.stop();
        node_a.stop();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn blackholed_peer_does_not_starve_healthy_peer_and_enters_cooldown() {
        let tmp = std::env::temp_dir().join(format!(
            "shardiokv_blackhole_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sock_a = tmp.join("healthy.sock");
        let sock_b = tmp.join("client.sock");
        let token = "blackholetoken0123456789abcdef0123456789abcdef0123456789abcdef01".to_string();
        let peer_secret =
            "clustersecret0123456789abcdef0123456789abcdef0123456789abcdef012".to_string();
        let head_dim = 128usize;
        let slot_bytes = 64 * head_dim * 2;

        // Black-hole TCP listener: accepts connections and NEVER sends a single byte.
        let bh_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let bh_addr = bh_listener.local_addr().unwrap().to_string();
        bh_listener.set_nonblocking(true).unwrap();
        let bh_stop = Arc::new(AtomicBool::new(false));
        let bh_stop_bg = Arc::clone(&bh_stop);
        let bh_handle = thread::spawn(move || {
            let mut held = Vec::new();
            while !bh_stop_bg.load(Ordering::Acquire) {
                match bh_listener.accept() {
                    Ok((s, _)) => held.push(s),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let mut cfg_a = base_cfg(sock_a.clone(), token.clone(), None, slot_bytes);
        cfg_a.peer_listen = Some("127.0.0.1:0".into());
        cfg_a.peer_token_hex = Some(peer_secret.clone());
        let mut node_a = ShardioKvServer::start(cfg_a).unwrap();
        let peer_a_addr = node_a.peer_addr().unwrap().to_string();

        // Node B lists the black-holed peer FIRST, then healthy Node A!
        let bh_addr_clone = bh_addr.clone();
        let peer_a_addr_clone = peer_a_addr.clone();
        let peer_secret_clone = peer_secret.clone();
        let mut cfg_b = base_cfg(sock_b.clone(), token.clone(), None, slot_bytes);
        cfg_b.peers = vec![bh_addr, peer_a_addr];
        cfg_b.peer_token_hex = Some(peer_secret);
        cfg_b.peer_timeout_ms = 600;
        cfg_b.peer_promote = false;
        let mut node_b = ShardioKvServer::start(cfg_b).unwrap();

        let layout = KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "K_THEN_V_NHD".into(),
            tp_size: 1,
            kv_rank: 0,
            head_dim: head_dim as u16,
            n_kv_heads: 8,
        };
        let layout_clone = layout.clone();
        let key = ChunkKey::derive(
            &ChunkKeyInput {
                model_digest: [0x33; 32],
                layout_digest: layout.digest(),
                channel_kind: ChannelKind::RecurrentState,
                codec_id: CodecId::Passthrough,
                calib_digest: [0u8; 32],
                layer_group_id: 0,
                prefix_token_hash: chain_prefix_hash(None, &[1, 2, 3, 4]),
                cache_salt: b"tenant-bh",
                chunk_token_offset: 0,
            },
            RetentionMode::Standard,
        )
        .unwrap();
        let raw: Vec<u8> = (0..slot_bytes)
            .map(|i| ((i * 5 + 9) & 0xff) as u8)
            .collect();

        // Save chunk on healthy Node A.
        let stream_a = UnixStream::connect(&sock_a).unwrap();
        let _ = rpc(
            &stream_a,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token.clone(),
                engine_id: "node-a".into(),
                layout: layout.clone(),
                preferred_codec: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
            },
            None,
        );
        let memfd_a = create_memfd(slot_bytes);
        let mut map_a = MappedPool::from_fd(memfd_a.try_clone().unwrap(), slot_bytes).unwrap();
        map_a.scatter_slots(&[0], slot_bytes, &raw).unwrap();
        assert_eq!(
            rpc(
                &stream_a,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: slot_bytes as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(memfd_a.as_raw_fd()),
            ),
            WireResponse::Ok
        );
        assert_eq!(
            rpc(
                &stream_a,
                &WireRequest::StartSave {
                    op_id: 1,
                    transfers: vec![TransferSpec {
                        key,
                        channel: ChannelKind::RecurrentState,
                        pool_id: 1,
                        slot_ids: vec![0],
                        layer_group_id: 0,
                        rope_offset: 0,
                        cache_salt: b"tenant-bh".to_vec(),
                        model_digest: [0x33; 32],
                        raw_fp8_dst_offset: None,
                    }],
                },
                None,
            ),
            WireResponse::Ok
        );
        assert!(matches!(
            rpc(
                &stream_a,
                &WireRequest::WaitSave {
                    op_id: 1,
                    timeout_ms: 5000,
                },
                None,
            ),
            WireResponse::SaveComplete { .. }
        ));

        // Node B issues StartLoad WITHOUT prior BatchExists (so blackhole has NOT entered cooldown yet).
        // Split Exists budget (200ms) MUST leave >= 400ms for Get from healthy Node A to succeed!
        let stream_b = UnixStream::connect(&sock_b).unwrap();
        let _ = rpc(
            &stream_b,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token.clone(),
                engine_id: "node-b".into(),
                layout,
                preferred_codec: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
            },
            None,
        );
        let memfd_b = create_memfd(slot_bytes);
        let map_b = MappedPool::from_fd(memfd_b.try_clone().unwrap(), slot_bytes).unwrap();
        assert_eq!(
            rpc(
                &stream_b,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: slot_bytes as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(memfd_b.as_raw_fd()),
            ),
            WireResponse::Ok
        );
        assert_eq!(
            rpc(
                &stream_b,
                &WireRequest::StartLoad {
                    op_id: 1,
                    request_id: "bh-resilient".into(),
                    transfers: vec![TransferSpec {
                        key,
                        channel: ChannelKind::RecurrentState,
                        pool_id: 1,
                        slot_ids: vec![0],
                        layer_group_id: 0,
                        rope_offset: 0,
                        cache_salt: b"tenant-bh".to_vec(),
                        model_digest: [0x33; 32],
                        raw_fp8_dst_offset: None,
                    }],
                },
                None,
            ),
            WireResponse::Ok
        );
        assert_eq!(map_b.gather_slots(&[0], slot_bytes).unwrap(), raw);

        // Second probe MUST skip the cooled-down black-holed peer and finish fast (< 150ms)!
        let t0 = Instant::now();
        assert_eq!(
            rpc(
                &stream_b,
                &WireRequest::BatchExists { keys: vec![key] },
                None,
            ),
            WireResponse::ExistsResult {
                present: vec![true],
            }
        );
        assert!(
            t0.elapsed() < Duration::from_millis(150),
            "cooldown should avoid stalling on black-holed peer (took {:?})",
            t0.elapsed()
        );

        // Also verify a >4096-key (5000-key) multi-slice BatchExists against a fresh client with
        // the black-holed peer FIRST (not yet in cooldown): healthy peer MUST succeed across BOTH
        // slices without being starved or falsely cooled down!
        let sock_c = tmp.join("large_probe.sock");
        let mut cfg_c = base_cfg(sock_c.clone(), token.clone(), None, slot_bytes);
        cfg_c.peers = vec![bh_addr_clone, peer_a_addr_clone];
        cfg_c.peer_token_hex = Some(peer_secret_clone);
        cfg_c.peer_timeout_ms = 600;
        let mut node_c = ShardioKvServer::start(cfg_c).unwrap();
        let stream_c = UnixStream::connect(&sock_c).unwrap();
        let _ = rpc(
            &stream_c,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token,
                engine_id: "node-c".into(),
                layout: layout_clone,
                preferred_codec: CodecId::TurboQuant35,
                calib_digest: [0u8; 32],
            },
            None,
        );
        let mut large_keys: Vec<ChunkKey> = (0..5000u32)
            .map(|i| {
                let mut b = [0u8; 32];
                b[..4].copy_from_slice(&i.to_le_bytes());
                ChunkKey(b)
            })
            .collect();
        large_keys[0] = key;
        large_keys[4500] = key; // In the SECOND 4096-key slice!
        let WireResponse::ExistsResult { present } = rpc(
            &stream_c,
            &WireRequest::BatchExists { keys: large_keys },
            None,
        ) else {
            panic!("expected ExistsResult");
        };
        assert_eq!(present.len(), 5000);
        assert!(present[0], "hit in slice 1 must succeed");
        assert!(
            present[4500],
            "hit in slice 2 must NOT be starved by blackhole in slice 1"
        );

        node_c.stop();
        bh_stop.store(true, Ordering::Release);
        let _ = bh_handle.join();
        node_b.stop();
        node_a.stop();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn multinode_peer_mtls_and_negative_security_guards() {
        use rcgen::{BasicConstraints, CertificateParams, IsCa, KeyPair, SanType};
        use std::net::IpAddr;

        let tmp = std::env::temp_dir().join(format!("shardiokv_mtls_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o700)).unwrap();

        let write_pem = |name: &str, pem: &str, mode: u32| -> PathBuf {
            let p = tmp.join(name);
            fs::write(&p, pem.as_bytes()).unwrap();
            fs::set_permissions(&p, fs::Permissions::from_mode(mode)).unwrap();
            p
        };

        // Mint cluster CA + leaf cert (IP SAN 127.0.0.1 + DNS SAN peer.internal) + rogue CA.
        let mut ca_params = CertificateParams::default();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let ca_kp = KeyPair::generate().unwrap();
        let ca_cert = ca_params.self_signed(&ca_kp).unwrap();
        let ca_path = write_pem("ca.pem", &ca_cert.pem(), 0o644);

        let mut leaf_params = CertificateParams::new(vec!["peer.internal".to_string()]).unwrap();
        leaf_params
            .subject_alt_names
            .push(SanType::IpAddress(IpAddr::V4(
                std::net::Ipv4Addr::LOCALHOST,
            )));
        let leaf_kp = KeyPair::generate().unwrap();
        let leaf_cert = leaf_params.signed_by(&leaf_kp, &ca_cert, &ca_kp).unwrap();
        let cert_path = write_pem("peer.crt", &leaf_cert.pem(), 0o644);
        let key_path = write_pem("peer.key", &leaf_kp.serialize_pem(), 0o600);
        let bad_mode_key = write_pem("bad_mode.key", &leaf_kp.serialize_pem(), 0o644);
        let symlink_key = tmp.join("symlink.key");
        std::os::unix::fs::symlink(&key_path, &symlink_key).unwrap();

        let mut rogue_ca_params = CertificateParams::default();
        rogue_ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let rogue_ca_kp = KeyPair::generate().unwrap();
        let rogue_ca_cert = rogue_ca_params.self_signed(&rogue_ca_kp).unwrap();
        let mut rogue_leaf_params =
            CertificateParams::new(vec!["peer.internal".to_string()]).unwrap();
        rogue_leaf_params
            .subject_alt_names
            .push(SanType::IpAddress(IpAddr::V4(
                std::net::Ipv4Addr::LOCALHOST,
            )));
        let rogue_leaf_kp = KeyPair::generate().unwrap();
        let rogue_leaf_cert = rogue_leaf_params
            .signed_by(&rogue_leaf_kp, &rogue_ca_cert, &rogue_ca_kp)
            .unwrap();
        let rogue_cert_path = write_pem("rogue.crt", &rogue_leaf_cert.pem(), 0o644);
        let rogue_key_path = write_pem("rogue.key", &rogue_leaf_kp.serialize_pem(), 0o600);

        let token = "99".repeat(32);
        let peer_secret = "88".repeat(32);
        let slot_bytes = 2 * 8 * 16 * 128 * 2;
        let layout = KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "NHD".into(),
            tp_size: 1,
            kv_rank: 0,
            head_dim: 128,
            n_kv_heads: 8,
        };

        // 1. Fail-closed startup validation checks (and verify no stale Unix socket is left behind!).
        let check_startup_rejected = |label: &str, cfg: DaemonConfig| {
            let sock = cfg.socket_path.clone();
            assert!(
                ShardioKvServer::start(cfg).is_err(),
                "expected startup failure for {label}"
            );
            assert!(
                !sock.exists(),
                "failed startup for {label} must not leave stale socket {}",
                sock.display()
            );
        };
        {
            let mut c = base_cfg(tmp.join("v1.sock"), token.clone(), None, slot_bytes);
            c.peer_tls = Some(PeerTlsConfig {
                cert_path: Some(cert_path.clone()),
                key_path: Some(key_path.clone()),
                ca_path: Some(ca_path.clone()),
                server_name: None,
            });
            check_startup_rejected("tls without peer-listen or peer", c);
        }
        {
            let mut c = base_cfg(tmp.join("v2.sock"), token.clone(), None, slot_bytes);
            c.peer_listen = Some("127.0.0.1:0".into());
            c.peer_token_hex = Some(peer_secret.clone());
            c.peer_tls = Some(PeerTlsConfig {
                cert_path: Some(cert_path.clone()),
                key_path: Some(bad_mode_key.clone()),
                ca_path: Some(ca_path.clone()),
                server_name: None,
            });
            check_startup_rejected("0644 key permissions", c);
        }
        {
            let mut c = base_cfg(tmp.join("v3.sock"), token.clone(), None, slot_bytes);
            c.peer_listen = Some("127.0.0.1:0".into());
            c.peer_token_hex = Some(peer_secret.clone());
            c.peer_tls = Some(PeerTlsConfig {
                cert_path: Some(cert_path.clone()),
                key_path: Some(symlink_key.clone()),
                ca_path: Some(ca_path.clone()),
                server_name: None,
            });
            check_startup_rejected("symlink key", c);
        }
        {
            let mut c = base_cfg(tmp.join("v4.sock"), token.clone(), None, slot_bytes);
            c.peer_listen = Some("127.0.0.1:0".into());
            c.peer_token_hex = Some(peer_secret.clone());
            c.peer_tls = Some(PeerTlsConfig {
                cert_path: Some(cert_path.clone()),
                key_path: None,
                ca_path: Some(ca_path.clone()),
                server_name: None,
            });
            check_startup_rejected("cert without key", c);
        }
        {
            let mut c = base_cfg(tmp.join("v5.sock"), token.clone(), None, slot_bytes);
            c.peer_listen = Some("127.0.0.1:0".into());
            c.peer_token_hex = Some(peer_secret.clone());
            c.peer_tls = Some(PeerTlsConfig {
                cert_path: None,
                key_path: None,
                ca_path: Some(ca_path.clone()),
                server_name: None,
            });
            check_startup_rejected("listener with ca but no cert/key", c);
        }
        {
            let mut c = base_cfg(tmp.join("v6.sock"), token.clone(), None, slot_bytes);
            c.peers = vec!["127.0.0.1:1".into()];
            c.peer_token_hex = Some(peer_secret.clone());
            c.peer_tls = Some(PeerTlsConfig {
                cert_path: Some(cert_path.clone()),
                key_path: Some(key_path.clone()),
                ca_path: None,
                server_name: None,
            });
            check_startup_rejected("outbound peer with cert/key but no ca", c);
        }

        // 2. Start Node A with mTLS (`--peer-listen` + cert + key + ca).
        let mtls_cfg = PeerTlsConfig {
            cert_path: Some(cert_path.clone()),
            key_path: Some(key_path.clone()),
            ca_path: Some(ca_path.clone()),
            server_name: None,
        };
        let sock_a = tmp.join("node_a.sock");
        let mut cfg_a = base_cfg(sock_a.clone(), token.clone(), None, slot_bytes);
        cfg_a.peer_listen = Some("127.0.0.1:0".into());
        cfg_a.peer_token_hex = Some(peer_secret.clone());
        cfg_a.peer_tls = Some(mtls_cfg.clone());
        let mut node_a = ShardioKvServer::start(cfg_a).unwrap();
        let peer_a_addr = node_a.peer_addr().unwrap().to_string();

        // Save one chunk on Node A.
        let stream_a = UnixStream::connect(&sock_a).unwrap();
        let _ = rpc(
            &stream_a,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token.clone(),
                engine_id: "mtls-a".into(),
                layout: layout.clone(),
                preferred_codec: CodecId::Passthrough,
                calib_digest: [0u8; 32],
            },
            None,
        );
        let fd_a = create_memfd(slot_bytes);
        let pool_a = MappedPool::from_fd(fd_a.try_clone().unwrap(), slot_bytes).unwrap();
        let payload = vec![0x5Au8; slot_bytes];
        unsafe {
            pool_a
                .scatter_slots_locked(&[0], slot_bytes, &payload)
                .unwrap()
        };
        assert_eq!(
            rpc(
                &stream_a,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: slot_bytes as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(fd_a.as_raw_fd()),
            ),
            WireResponse::Ok
        );
        let key = ChunkKey([0x77; 32]);
        let salt = b"tenant-mtls".to_vec();
        let md = [0x42; 32];
        assert_eq!(
            rpc(
                &stream_a,
                &WireRequest::StartSave {
                    op_id: 1,
                    transfers: vec![shardiokv_core::TransferSpec {
                        key,
                        channel: shardiokv_core::ChannelKind::AttentionKv,
                        pool_id: 1,
                        slot_ids: vec![0],
                        layer_group_id: 0,
                        rope_offset: 0,
                        cache_salt: salt.clone(),
                        model_digest: md,
                        raw_fp8_dst_offset: None,
                    }],
                },
                None,
            ),
            WireResponse::Ok
        );
        let _ = rpc(
            &stream_a,
            &WireRequest::WaitSave {
                op_id: 1,
                timeout_ms: 5000,
            },
            None,
        );

        // 3. Negative peer clients against mTLS Node A:
        //    (a) plaintext client, (b) TLS without client cert, (c) rogue CA client cert,
        //    (d) valid mTLS + wrong token, (e) valid mTLS + mismatched SNI.
        let neg_cases: Vec<(&str, String, Option<PeerTlsConfig>)> = vec![
            ("plaintext_client", peer_secret.clone(), None),
            (
                "tls_without_client_cert",
                peer_secret.clone(),
                Some(PeerTlsConfig {
                    cert_path: None,
                    key_path: None,
                    ca_path: Some(ca_path.clone()),
                    server_name: None,
                }),
            ),
            (
                "rogue_client_cert",
                peer_secret.clone(),
                Some(PeerTlsConfig {
                    cert_path: Some(rogue_cert_path),
                    key_path: Some(rogue_key_path),
                    ca_path: Some(ca_path.clone()),
                    server_name: None,
                }),
            ),
            (
                "valid_mtls_wrong_token",
                "77".repeat(32),
                Some(mtls_cfg.clone()),
            ),
            (
                "valid_mtls_wrong_sni",
                peer_secret.clone(),
                Some(PeerTlsConfig {
                    cert_path: Some(cert_path.clone()),
                    key_path: Some(key_path.clone()),
                    ca_path: Some(ca_path.clone()),
                    server_name: Some("wrong.internal".into()),
                }),
            ),
        ];
        for (label, tok_hex, tls_opt) in neg_cases {
            let pool = PeerPool::with_tls(
                vec![peer_a_addr.clone()],
                tok_hex,
                1500,
                true,
                tls_opt.as_ref(),
            )
            .unwrap();
            let hits = pool.batch_exists_any(&[key]);
            assert_eq!(hits, vec![false], "negative case {label} must not hit");
            assert!(
                pool.metrics().peer_errors >= 1,
                "negative case {label} must record peer error"
            );
        }

        // 4. Positive Node B with matching mTLS + DNS SNI (`peer.internal`): Exists, Load +
        //    local promotion, Locate, and Purge --propagate MUST all succeed end-to-end!
        let sock_b = tmp.join("node_b.sock");
        let mut cfg_b = base_cfg(sock_b.clone(), token.clone(), None, slot_bytes);
        cfg_b.peers = vec![peer_a_addr.clone()];
        cfg_b.peer_token_hex = Some(peer_secret);
        cfg_b.peer_tls = Some(PeerTlsConfig {
            cert_path: Some(cert_path),
            key_path: Some(key_path),
            ca_path: Some(ca_path),
            server_name: Some("peer.internal".into()),
        });
        let mut node_b = ShardioKvServer::start(cfg_b).unwrap();
        let stream_b = UnixStream::connect(&sock_b).unwrap();
        let _ = rpc(
            &stream_b,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token,
                engine_id: "mtls-b".into(),
                layout,
                preferred_codec: CodecId::Passthrough,
                calib_digest: [0u8; 32],
            },
            None,
        );
        let fd_b = create_memfd(slot_bytes);
        let pool_b = MappedPool::from_fd(fd_b.try_clone().unwrap(), slot_bytes).unwrap();
        assert_eq!(
            rpc(
                &stream_b,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: slot_bytes as u64,
                    ipc_handle: vec![],
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(fd_b.as_raw_fd()),
            ),
            WireResponse::Ok
        );

        let WireResponse::ExistsResult { present } = rpc(
            &stream_b,
            &WireRequest::BatchExists { keys: vec![key] },
            None,
        ) else {
            panic!("expected ExistsResult");
        };
        assert_eq!(present, vec![true]);

        assert_eq!(
            rpc(
                &stream_b,
                &WireRequest::StartLoad {
                    op_id: 2,
                    request_id: "mtls-req".into(),
                    transfers: vec![shardiokv_core::TransferSpec {
                        key,
                        channel: shardiokv_core::ChannelKind::AttentionKv,
                        pool_id: 1,
                        slot_ids: vec![0],
                        layer_group_id: 0,
                        rope_offset: 0,
                        cache_salt: salt.clone(),
                        model_digest: md,
                        raw_fp8_dst_offset: None,
                    }],
                },
                None,
            ),
            WireResponse::Ok
        );
        let loaded = pool_b.gather_slots(&[0], slot_bytes).unwrap();
        assert_eq!(loaded, payload);

        let WireResponse::LocateResult { nodes } =
            rpc(&stream_b, &WireRequest::Locate { keys: vec![key] }, None)
        else {
            panic!("expected LocateResult");
        };
        assert_eq!(nodes.len(), 2);
        assert!(
            nodes
                .iter()
                .all(|n| n.reachable && n.matched_prefix_chunks == 1)
        );

        let WireResponse::Purged {
            chunks_removed,
            failed_peers,
            ..
        } = rpc(
            &stream_b,
            &WireRequest::Purge {
                scope: PurgeScope::Salt(salt),
                propagate: true,
            },
            None,
        )
        else {
            panic!("expected Purged");
        };
        assert_eq!(failed_peers, Vec::<String>::new());
        assert_eq!(chunks_removed, 2);

        let WireResponse::ExistsResult { present: after } = rpc(
            &stream_a,
            &WireRequest::BatchExists { keys: vec![key] },
            None,
        ) else {
            panic!("expected ExistsResult");
        };
        assert_eq!(after, vec![false]);

        node_b.stop();
        node_a.stop();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn proc_swaps_parser_detects_active_swap_entries() {
        let no_swap = "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n";
        assert!(!proc_swaps_has_active_swap(no_swap));

        let with_swap = "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n\
                         /swapfile                               file            8388604         0               -2\n";
        assert!(proc_swaps_has_active_swap(with_swap));
    }

    #[test]
    fn memory_only_zdr_enforces_no_l2_no_peers_non_empty_salt_and_ttl() {
        let tmp = std::env::temp_dir().join(format!(
            "shardiokv_memonly_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sock = tmp.join("shardiokv.sock");
        let token = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789".to_string();
        let slot_bytes = 64 * 128 * 2;

        // 1. Refuse L2 and peers under MemoryOnly.
        let mut bad_l2 = base_cfg(
            sock.clone(),
            token.clone(),
            Some(tmp.join("l2")),
            slot_bytes,
        );
        bad_l2.retention = RetentionMode::MemoryOnly;
        bad_l2.allow_swap = true;
        assert!(ShardioKvServer::start(bad_l2).is_err());

        let mut bad_peer = base_cfg(sock.clone(), token.clone(), None, slot_bytes);
        bad_peer.retention = RetentionMode::MemoryOnly;
        bad_peer.allow_swap = true;
        bad_peer.peers = vec!["127.0.0.1:19850".into()];
        assert!(ShardioKvServer::start(bad_peer).is_err());

        // 2. Start MemoryOnly server with 400ms TTL for non-flaky expiry verification.
        let mut cfg = base_cfg(sock.clone(), token.clone(), None, slot_bytes);
        cfg.retention = RetentionMode::MemoryOnly;
        cfg.max_ttl = Some(Duration::from_millis(400));
        cfg.allow_swap = true;
        let mut srv = ShardioKvServer::start(cfg).unwrap();

        let stream = UnixStream::connect(&sock).unwrap();
        let layout = KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "test".into(),
            tp_size: 1,
            kv_rank: 0,
            head_dim: 128,
            n_kv_heads: 8,
        };
        let ack = rpc(
            &stream,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token,
                engine_id: "zdr-test".into(),
                layout: layout.clone(),
                preferred_codec: CodecId::Passthrough,
                calib_digest: [0u8; 32],
            },
            None,
        );
        assert!(matches!(
            ack,
            WireResponse::HelloAck {
                l2_enabled: false,
                l2_durable: false,
                retention: Some(RetentionMode::MemoryOnly),
                max_ttl_secs: Some(1),
                ..
            }
        ));

        let memfd = create_memfd(slot_bytes * 2);
        let reg_ack = rpc(
            &stream,
            &WireRequest::RegisterPool {
                pool_id: 1,
                kind: PoolKind::Memfd,
                byte_len: (slot_bytes * 2) as u64,
                ipc_handle: Vec::new(),
                slot_bytes: Some(slot_bytes as u32),
            },
            Some(memfd.as_raw_fd()),
        );
        assert!(matches!(reg_ack, WireResponse::Ok));

        let key_empty = ChunkKey([0xAA; 32]);
        let bad_save = rpc(
            &stream,
            &WireRequest::StartSave {
                op_id: 1,
                transfers: vec![TransferSpec {
                    key: key_empty,
                    channel: ChannelKind::AttentionKv,
                    layer_group_id: 0,
                    rope_offset: 0,
                    pool_id: 1,
                    slot_ids: vec![0],
                    cache_salt: Vec::new(),
                    model_digest: [0x11; 32],
                    raw_fp8_dst_offset: None,
                }],
            },
            None,
        );
        assert!(matches!(
            bad_save,
            WireResponse::Error { ref code, .. } if code == "empty_salt_forbidden"
        ));

        let key_ok = ChunkKey([0xBB; 32]);
        let ok_save = rpc(
            &stream,
            &WireRequest::StartSave {
                op_id: 2,
                transfers: vec![TransferSpec {
                    key: key_ok,
                    channel: ChannelKind::AttentionKv,
                    layer_group_id: 0,
                    rope_offset: 0,
                    pool_id: 1,
                    slot_ids: vec![0],
                    cache_salt: b"tenant-zdr".to_vec(),
                    model_digest: [0x11; 32],
                    raw_fp8_dst_offset: None,
                }],
            },
            None,
        );
        assert!(matches!(ok_save, WireResponse::Ok));
        let wait_ack = rpc(
            &stream,
            &WireRequest::WaitSave {
                op_id: 2,
                timeout_ms: 5000,
            },
            None,
        );
        assert!(matches!(wait_ack, WireResponse::SaveComplete { .. }));

        let WireResponse::ExistsResult { present: before } = rpc(
            &stream,
            &WireRequest::BatchExists { keys: vec![key_ok] },
            None,
        ) else {
            panic!("expected ExistsResult");
        };
        assert_eq!(before, vec![true]);

        // Sparse RPCs are unconditionally forbidden under MemoryOnly (even with non-empty salt).
        let sparse_append = rpc(
            &stream,
            &WireRequest::SparseAppendBlocks {
                session_id: "sess-1".into(),
                layer_id: 0,
                pool_id: 1,
                slot_ids: vec![0],
                token_offset: 0,
                tokens_per_block: 16,
                cache_salt: b"tenant-zdr".to_vec(),
                model_digest: [0x11; 32],
            },
            None,
        );
        assert!(matches!(
            sparse_append,
            WireResponse::Error { ref code, .. } if code == "sparse_forbidden"
        ));
        let sparse_wait = rpc(
            &stream,
            &WireRequest::SparsePrefetchWait {
                prefetch_id: 1,
                timeout_ms: 10,
            },
            None,
        );
        assert!(matches!(
            sparse_wait,
            WireResponse::Error { ref code, .. } if code == "sparse_forbidden"
        ));

        // StartLoad enforces non-empty salt AND stored salt_hash parity.
        let load_empty = rpc(
            &stream,
            &WireRequest::StartLoad {
                op_id: 3,
                request_id: "load-empty".into(),
                transfers: vec![TransferSpec {
                    key: key_ok,
                    channel: ChannelKind::AttentionKv,
                    layer_group_id: 0,
                    rope_offset: 0,
                    pool_id: 1,
                    slot_ids: vec![1],
                    cache_salt: Vec::new(),
                    model_digest: [0x11; 32],
                    raw_fp8_dst_offset: None,
                }],
            },
            None,
        );
        assert!(matches!(
            load_empty,
            WireResponse::Error { ref code, .. } if code == "empty_salt_forbidden"
        ));

        let load_wrong_salt = rpc(
            &stream,
            &WireRequest::StartLoad {
                op_id: 4,
                request_id: "load-wrong-salt".into(),
                transfers: vec![TransferSpec {
                    key: key_ok,
                    channel: ChannelKind::AttentionKv,
                    layer_group_id: 0,
                    rope_offset: 0,
                    pool_id: 1,
                    slot_ids: vec![1],
                    cache_salt: b"tenant-other".to_vec(),
                    model_digest: [0x11; 32],
                    raw_fp8_dst_offset: None,
                }],
            },
            None,
        );
        assert!(matches!(
            load_wrong_salt,
            WireResponse::Error { ref code, .. } if code == "salt_mismatch"
        ));

        let load_ok = rpc(
            &stream,
            &WireRequest::StartLoad {
                op_id: 5,
                request_id: "load-ok".into(),
                transfers: vec![TransferSpec {
                    key: key_ok,
                    channel: ChannelKind::AttentionKv,
                    layer_group_id: 0,
                    rope_offset: 0,
                    pool_id: 1,
                    slot_ids: vec![1],
                    cache_salt: b"tenant-zdr".to_vec(),
                    model_digest: [0x11; 32],
                    raw_fp8_dst_offset: None,
                }],
            },
            None,
        );
        assert!(matches!(load_ok, WireResponse::Ok));

        // Wait past TTL -> dedicated sweeper / lookup expires chunk automatically.
        std::thread::sleep(Duration::from_millis(550));
        let WireResponse::ExistsResult { present: after } = rpc(
            &stream,
            &WireRequest::BatchExists { keys: vec![key_ok] },
            None,
        ) else {
            panic!("expected ExistsResult");
        };
        assert_eq!(after, vec![false]);

        srv.stop();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn raw_fp8_dst_offset_copies_compact_fp8m_and_fails_closed_on_invalid_requests() {
        let tmp = std::env::temp_dir().join(format!(
            "shardiokv_raw_fp8_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sock = tmp.join("skv.sock");
        let token = "ee".repeat(32);
        let head_dim = 128usize;
        let slot_bytes = 2 * 16 * head_dim * 2; // 32 BF16 vectors of dim 128 = 8192 B
        let n_vecs = slot_bytes / (2 * head_dim);
        let fp8m_bytes = 10 + n_vecs * (2 + head_dim);
        let mut cfg = base_cfg(sock.clone(), token.clone(), None, slot_bytes);
        cfg.retention = RetentionMode::MemoryOnly;
        cfg.max_ttl = Some(Duration::from_secs(60));
        cfg.allow_swap = true;
        cfg.codec = CodecId::Fp8E4m3;
        cfg.head_dim = head_dim;
        cfg.n_kv_heads = 4;
        let mut srv = ShardioKvServer::start(cfg).unwrap();
        let stream = UnixStream::connect(&sock).unwrap();

        let layout = KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "test".into(),
            tp_size: 1,
            kv_rank: 0,
            head_dim: head_dim as u16,
            n_kv_heads: 4,
        };
        let hello_ack = rpc(
            &stream,
            &WireRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                launch_token_hex: token,
                engine_id: "raw-fp8-test".into(),
                layout,
                preferred_codec: CodecId::Fp8E4m3,
                calib_digest: [0u8; 32],
            },
            None,
        );
        assert!(matches!(
            hello_ack,
            WireResponse::HelloAck {
                hex_keys: true,
                raw_fp8_load: true,
                retention: Some(RetentionMode::MemoryOnly),
                ..
            }
        ));

        let pool_bytes = 8 * slot_bytes;
        let fd = create_memfd(pool_bytes);
        let pool = MappedPool::from_fd(fd.try_clone().unwrap(), pool_bytes).unwrap();
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: pool_bytes as u64,
                    ipc_handle: Vec::new(),
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(fd.as_raw_fd()),
            ),
            WireResponse::Ok
        ));

        // Build deterministic BF16 inputs for chunk 0 (SinkTailVerbatim) and chunk 1 (AttentionKv Fp8E4m3).
        let mut raw0 = vec![0u8; slot_bytes];
        let mut raw1 = vec![0u8; slot_bytes];
        for i in 0..(slot_bytes / 2) {
            let v0 = (((i % 37) as f32) - 18.0) * 0.05;
            let v1 = (((i % 53) as f32) - 26.0) * 0.07;
            let b0 = ((v0.to_bits() + 0x7FFF) >> 16) as u16;
            let b1 = ((v1.to_bits() + 0x7FFF) >> 16) as u16;
            raw0[2 * i..2 * i + 2].copy_from_slice(&b0.to_le_bytes());
            raw1[2 * i..2 * i + 2].copy_from_slice(&b1.to_le_bytes());
        }
        unsafe {
            pool.scatter_slots_locked(&[0], slot_bytes, &raw0).unwrap();
            pool.scatter_slots_locked(&[1], slot_bytes, &raw1).unwrap();
        }
        let k0 = ChunkKey([0xA0; 32]);
        let k1 = ChunkKey([0xA1; 32]);
        let salt = b"tenant-fp8".to_vec();

        // StartSave MUST reject raw_fp8_dst_offset.
        let bad_save = rpc(
            &stream,
            &WireRequest::StartSave {
                op_id: 1,
                transfers: vec![TransferSpec {
                    key: k1,
                    channel: ChannelKind::AttentionKv,
                    layer_group_id: 0,
                    rope_offset: 16,
                    pool_id: 1,
                    slot_ids: vec![1],
                    cache_salt: salt.clone(),
                    model_digest: [0x22; 32],
                    raw_fp8_dst_offset: Some(0),
                }],
            },
            None,
        );
        assert!(matches!(
            bad_save,
            WireResponse::Error { ref code, .. } if code == "invalid_request"
        ));

        // Save both chunks normally.
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::StartSave {
                    op_id: 2,
                    transfers: vec![
                        TransferSpec {
                            key: k0,
                            channel: ChannelKind::SinkTailVerbatim,
                            layer_group_id: 0,
                            rope_offset: 0,
                            pool_id: 1,
                            slot_ids: vec![0],
                            cache_salt: salt.clone(),
                            model_digest: [0x22; 32],
                            raw_fp8_dst_offset: None,
                        },
                        TransferSpec {
                            key: k1,
                            channel: ChannelKind::AttentionKv,
                            layer_group_id: 0,
                            rope_offset: 16,
                            pool_id: 1,
                            slot_ids: vec![1],
                            cache_salt: salt.clone(),
                            model_digest: [0x22; 32],
                            raw_fp8_dst_offset: None,
                        },
                    ],
                },
                None,
            ),
            WireResponse::Ok
        ));
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::WaitSave {
                    op_id: 2,
                    timeout_ms: 5000,
                },
                None,
            ),
            WireResponse::SaveComplete { .. }
        ));

        // Mixed StartLoad: chunk 0 verbatim into slot 2, chunk 1 compact FP8M at byte offset slot 3.
        let fp8_off = 3 * slot_bytes;
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::StartLoad {
                    op_id: 3,
                    request_id: "mixed-raw-fp8".into(),
                    transfers: vec![
                        TransferSpec {
                            key: k0,
                            channel: ChannelKind::SinkTailVerbatim,
                            layer_group_id: 0,
                            rope_offset: 0,
                            pool_id: 1,
                            slot_ids: vec![2],
                            cache_salt: salt.clone(),
                            model_digest: [0x22; 32],
                            raw_fp8_dst_offset: None,
                        },
                        TransferSpec {
                            key: k1,
                            channel: ChannelKind::AttentionKv,
                            layer_group_id: 0,
                            rope_offset: 16,
                            pool_id: 1,
                            slot_ids: vec![3],
                            cache_salt: salt.clone(),
                            model_digest: [0x22; 32],
                            raw_fp8_dst_offset: Some(fp8_off as u64),
                        },
                    ],
                },
                None,
            ),
            WireResponse::Ok
        ));

        // Verify chunk 0 verbatim and chunk 1 compact FP8M bytes match CPU decode bit-for-bit.
        assert_eq!(pool.gather_slots(&[2], slot_bytes).unwrap(), raw0);
        let slot3 = pool.gather_slots(&[3], slot_bytes).unwrap();
        let compact = &slot3[..fp8m_bytes];
        assert_eq!(&compact[..4], b"FP8M");
        Fp8E4m3RustCodec::validate_payload(compact, slot_bytes).unwrap();

        // Compare compact decode against regular CPU-decoded StartLoad into slot 4.
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::StartLoad {
                    op_id: 4,
                    request_id: "cpu-fp8".into(),
                    transfers: vec![TransferSpec {
                        key: k1,
                        channel: ChannelKind::AttentionKv,
                        layer_group_id: 0,
                        rope_offset: 16,
                        pool_id: 1,
                        slot_ids: vec![4],
                        cache_salt: salt.clone(),
                        model_digest: [0x22; 32],
                        raw_fp8_dst_offset: None,
                    }],
                },
                None,
            ),
            WireResponse::Ok
        ));
        let mut decoded_from_compact = vec![0u8; slot_bytes];
        Fp8E4m3RustCodec::new(head_dim)
            .unwrap()
            .decode_slice_into(compact, slot_bytes, &mut decoded_from_compact)
            .unwrap();
        assert_eq!(
            decoded_from_compact,
            pool.gather_slots(&[4], slot_bytes).unwrap()
        );

        // Negative: requesting raw_fp8_dst_offset on Passthrough chunk 0 fails closed.
        let non_fp8 = rpc(
            &stream,
            &WireRequest::StartLoad {
                op_id: 5,
                request_id: "bad-passthrough".into(),
                transfers: vec![TransferSpec {
                    key: k0,
                    channel: ChannelKind::SinkTailVerbatim,
                    layer_group_id: 0,
                    rope_offset: 0,
                    pool_id: 1,
                    slot_ids: vec![5],
                    cache_salt: salt.clone(),
                    model_digest: [0x22; 32],
                    raw_fp8_dst_offset: Some((5 * slot_bytes) as u64),
                }],
            },
            None,
        );
        assert!(matches!(
            non_fp8,
            WireResponse::Error { ref code, .. } if code == "decode_failed"
        ));

        // Negative: overlapping raw_fp8_dst_offset ranges fail closed.
        let overlap = rpc(
            &stream,
            &WireRequest::StartLoad {
                op_id: 6,
                request_id: "bad-overlap".into(),
                transfers: vec![
                    TransferSpec {
                        key: k1,
                        channel: ChannelKind::AttentionKv,
                        layer_group_id: 0,
                        rope_offset: 16,
                        pool_id: 1,
                        slot_ids: vec![5],
                        cache_salt: salt.clone(),
                        model_digest: [0x22; 32],
                        raw_fp8_dst_offset: Some((5 * slot_bytes) as u64),
                    },
                    TransferSpec {
                        key: k1,
                        channel: ChannelKind::AttentionKv,
                        layer_group_id: 0,
                        rope_offset: 16,
                        pool_id: 1,
                        slot_ids: vec![6],
                        cache_salt: salt.clone(),
                        model_digest: [0x22; 32],
                        raw_fp8_dst_offset: Some((5 * slot_bytes + 16) as u64),
                    },
                ],
            },
            None,
        );
        assert!(matches!(
            overlap,
            WireResponse::Error { ref code, .. } if code == "scatter_failed"
        ));

        // Negative: out-of-bounds offset fails closed.
        let oob = rpc(
            &stream,
            &WireRequest::StartLoad {
                op_id: 7,
                request_id: "bad-oob".into(),
                transfers: vec![TransferSpec {
                    key: k1,
                    channel: ChannelKind::AttentionKv,
                    layer_group_id: 0,
                    rope_offset: 16,
                    pool_id: 1,
                    slot_ids: vec![7],
                    cache_salt: salt.clone(),
                    model_digest: [0x22; 32],
                    raw_fp8_dst_offset: Some((8 * slot_bytes - 4) as u64),
                }],
            },
            None,
        );
        assert!(matches!(
            oob,
            WireResponse::Error { ref code, .. } if code == "scatter_failed"
        ));

        // Negative: wrong salt under MemoryOnly still fails closed with salt_mismatch.
        let wrong_salt = rpc(
            &stream,
            &WireRequest::StartLoad {
                op_id: 8,
                request_id: "bad-salt".into(),
                transfers: vec![TransferSpec {
                    key: k1,
                    channel: ChannelKind::AttentionKv,
                    layer_group_id: 0,
                    rope_offset: 16,
                    pool_id: 1,
                    slot_ids: vec![5],
                    cache_salt: b"other-tenant".to_vec(),
                    model_digest: [0x22; 32],
                    raw_fp8_dst_offset: Some((5 * slot_bytes) as u64),
                }],
            },
            None,
        );
        assert!(matches!(
            wrong_salt,
            WireResponse::Error { ref code, .. } if code == "salt_mismatch"
        ));

        // Negative: registering the SAME memfd fd under a second pool_id creates a distinct
        // virtual mapping of the same backing file; overlapping byte offsets MUST fail closed!
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::RegisterPool {
                    pool_id: 2,
                    kind: PoolKind::Memfd,
                    byte_len: pool_bytes as u64,
                    ipc_handle: Vec::new(),
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(fd.as_raw_fd()),
            ),
            WireResponse::Ok
        ));
        let aliased_overlap = rpc(
            &stream,
            &WireRequest::StartLoad {
                op_id: 9,
                request_id: "bad-aliased-memfd".into(),
                transfers: vec![
                    TransferSpec {
                        key: k1,
                        channel: ChannelKind::AttentionKv,
                        layer_group_id: 0,
                        rope_offset: 16,
                        pool_id: 1,
                        slot_ids: vec![5],
                        cache_salt: salt.clone(),
                        model_digest: [0x22; 32],
                        raw_fp8_dst_offset: Some((5 * slot_bytes) as u64),
                    },
                    TransferSpec {
                        key: k1,
                        channel: ChannelKind::AttentionKv,
                        layer_group_id: 0,
                        rope_offset: 16,
                        pool_id: 2,
                        slot_ids: vec![5],
                        cache_salt: salt.clone(),
                        model_digest: [0x22; 32],
                        raw_fp8_dst_offset: Some((5 * slot_bytes + 8) as u64),
                    },
                ],
            },
            None,
        );
        assert!(matches!(
            aliased_overlap,
            WireResponse::Error { ref code, .. } if code == "scatter_failed"
        ));

        // Negative: a client negotiating a different head_dim MUST NOT receive compact FP8M bytes
        // encoded with head_dim=128 even though total raw_bytes match.
        let stream_mismatch = UnixStream::connect(&sock).unwrap();
        let mismatch_layout = KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "test".into(),
            tp_size: 1,
            kv_rank: 0,
            head_dim: 64,
            n_kv_heads: 4,
        };
        assert!(matches!(
            rpc(
                &stream_mismatch,
                &WireRequest::Hello {
                    protocol_version: PROTOCOL_VERSION,
                    launch_token_hex: "ee".repeat(32),
                    engine_id: "raw-fp8-dim-mismatch".into(),
                    layout: mismatch_layout,
                    preferred_codec: CodecId::Fp8E4m3,
                    calib_digest: [0u8; 32],
                },
                None,
            ),
            WireResponse::HelloAck { .. }
        ));
        assert!(matches!(
            rpc(
                &stream_mismatch,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: pool_bytes as u64,
                    ipc_handle: Vec::new(),
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(fd.as_raw_fd()),
            ),
            WireResponse::Ok
        ));
        let dim_mismatch = rpc(
            &stream_mismatch,
            &WireRequest::StartLoad {
                op_id: 1,
                request_id: "bad-dim".into(),
                transfers: vec![TransferSpec {
                    key: k1,
                    channel: ChannelKind::AttentionKv,
                    layer_group_id: 0,
                    rope_offset: 16,
                    pool_id: 1,
                    slot_ids: vec![5],
                    cache_salt: salt,
                    model_digest: [0x22; 32],
                    raw_fp8_dst_offset: Some((5 * slot_bytes) as u64),
                }],
            },
            None,
        );
        assert!(matches!(
            dim_mismatch,
            WireResponse::Error { ref code, .. } if code == "decode_failed"
        ));

        srv.stop();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn sparse_batch_and_single_enforce_limits_and_reject_overlapping_destinations() {
        let tmp =
            std::env::temp_dir().join(format!("shardiokv_sparse_limits_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let sock = tmp.join("s.sock");
        let tok = "55".repeat(32);

        let head_dim = 16usize;
        let n_kv_heads = 2usize;
        let t_blk = 4usize;
        let slot_bytes = 2 * n_kv_heads * t_blk * head_dim * 2; // 512 B
        let mut srv = ShardioKvServer::start(DaemonConfig {
            socket_path: sock.clone(),
            launch_token_hex: tok.clone(),
            l1_capacity_bytes: 16 * 1024 * 1024,
            per_salt_quota_bytes: None,
            l2_dir: None,
            l2_max_bytes: None,
            l2_durable: false,
            sparse_ram_tier_bytes: 0,
            retention: RetentionMode::Standard,
            max_ttl: None,
            allow_swap: false,
            codec: CodecId::Passthrough,
            head_dim,
            n_kv_heads,
            slot_bytes,
            kvtc_calib_path: None,
            kvtc_use_gpu: false,
            peer_listen: None,
            peers: Vec::new(),
            peer_token_hex: None,
            peer_timeout_ms: 1000,
            peer_promote: false,
            peer_tls: None,
        })
        .unwrap();

        let stream = UnixStream::connect(&sock).unwrap();
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::Hello {
                    protocol_version: 1,
                    launch_token_hex: tok,
                    engine_id: "sparse-limit-test".into(),
                    layout: KvLayoutFingerprint {
                        engine_kind: "vllm".into(),
                        dtype: "bf16".into(),
                        layout_tag: "K_THEN_V_HTD".into(),
                        tp_size: 1,
                        kv_rank: 0,
                        head_dim: head_dim as u16,
                        n_kv_heads: n_kv_heads as u16,
                    },
                    preferred_codec: CodecId::Passthrough,
                    calib_digest: [0u8; 32],
                },
                None,
            ),
            WireResponse::HelloAck { .. }
        ));

        let n_slots = 8usize;
        let fd = create_memfd(n_slots * slot_bytes);
        let pool = MappedPool::from_fd(fd.try_clone().unwrap(), n_slots * slot_bytes).unwrap();
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::RegisterPool {
                    pool_id: 1,
                    kind: PoolKind::Memfd,
                    byte_len: (n_slots * slot_bytes) as u64,
                    ipc_handle: Vec::new(),
                    slot_bytes: Some(slot_bytes as u32),
                },
                Some(fd.as_raw_fd()),
            ),
            WireResponse::Ok
        ));

        // Seed 2 blocks into session "s0" and write sentinel 0xA5 into destination slots 2..6.
        let blk_data = vec![0x3Cu8; slot_bytes];
        unsafe {
            pool.scatter_slots_locked(&[0], slot_bytes, &blk_data)
                .unwrap();
            pool.scatter_slots_locked(&[1], slot_bytes, &blk_data)
                .unwrap();
        }
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::SparseAppendBlocks {
                    session_id: "s0".into(),
                    layer_id: 0,
                    pool_id: 1,
                    slot_ids: vec![0, 1],
                    token_offset: 0,
                    tokens_per_block: t_blk as u16,
                    cache_salt: b"salt".to_vec(),
                    model_digest: [0x11; 32],
                },
                None,
            ),
            WireResponse::SparseAppendAck {
                blocks_indexed: 2,
                ..
            }
        ));

        let sentinel = vec![0xA5u8; slot_bytes];
        for s in 2..6u32 {
            unsafe {
                pool.scatter_slots_locked(&[s], slot_bytes, &sentinel)
                    .unwrap();
            }
        }
        let q = vec![1.0f32; n_kv_heads * head_dim];

        // 1. Overlapping destination slots across two queries in a batch must fail BEFORE any write.
        let overlap_resp = rpc(
            &stream,
            &WireRequest::SparseQueryBlocksBatch {
                queries: vec![
                    shardiokv_core::SparseBatchQueryItem {
                        session_id: "s0".into(),
                        layer_id: 0,
                        query: q.clone(),
                        top_ub: 2,
                        top_mid: 1,
                        expand_lo: 0,
                        expand_hi: 0,
                        pool_id: 1,
                        dst_slot_ids: vec![2, 3],
                        cache_salt: b"salt".to_vec(),
                        hint_blocks: vec![],
                    },
                    shardiokv_core::SparseBatchQueryItem {
                        session_id: "s0".into(),
                        layer_id: 0,
                        query: q.clone(),
                        top_ub: 2,
                        top_mid: 1,
                        expand_lo: 0,
                        expand_hi: 0,
                        pool_id: 1,
                        dst_slot_ids: vec![3, 4],
                        cache_salt: b"salt".to_vec(),
                        hint_blocks: vec![],
                    },
                ],
            },
            None,
        );
        assert!(matches!(
            overlap_resp,
            WireResponse::Error { ref code, .. } if code == "overlapping_dst_slot"
        ));
        assert_eq!(pool.gather_slots(&[2], slot_bytes).unwrap(), sentinel);
        assert_eq!(pool.gather_slots(&[3], slot_bytes).unwrap(), sentinel);

        // 2. Late out-of-bounds slot in batch must reject BEFORE writing earlier query's slot 2.
        let oob_resp = rpc(
            &stream,
            &WireRequest::SparseQueryBlocksBatch {
                queries: vec![
                    shardiokv_core::SparseBatchQueryItem {
                        session_id: "s0".into(),
                        layer_id: 0,
                        query: q.clone(),
                        top_ub: 1,
                        top_mid: 0,
                        expand_lo: 0,
                        expand_hi: 0,
                        pool_id: 1,
                        dst_slot_ids: vec![2],
                        cache_salt: b"salt".to_vec(),
                        hint_blocks: vec![],
                    },
                    shardiokv_core::SparseBatchQueryItem {
                        session_id: "s0".into(),
                        layer_id: 0,
                        query: q.clone(),
                        top_ub: 1,
                        top_mid: 0,
                        expand_lo: 0,
                        expand_hi: 0,
                        pool_id: 1,
                        dst_slot_ids: vec![99],
                        cache_salt: b"salt".to_vec(),
                        hint_blocks: vec![],
                    },
                ],
            },
            None,
        );
        assert!(matches!(
            oob_resp,
            WireResponse::Error { ref code, .. } if code == "scatter_failed"
        ));
        assert_eq!(pool.gather_slots(&[2], slot_bytes).unwrap(), sentinel);

        // 3. Oversized batch count (> MAX_SPARSE_BATCH_QUERIES) rejected cleanly.
        let too_many: Vec<_> = (0..(MAX_SPARSE_BATCH_QUERIES + 1))
            .map(|_| shardiokv_core::SparseBatchQueryItem {
                session_id: "s0".into(),
                layer_id: 0,
                query: q.clone(),
                top_ub: 1,
                top_mid: 0,
                expand_lo: 0,
                expand_hi: 0,
                pool_id: 1,
                dst_slot_ids: vec![2],
                cache_salt: b"salt".to_vec(),
                hint_blocks: vec![],
            })
            .collect();
        let cap_resp = rpc(
            &stream,
            &WireRequest::SparseQueryBlocksBatch { queries: too_many },
            None,
        );
        assert!(matches!(
            cap_resp,
            WireResponse::Error { ref code, .. } if code == "sparse_limit_exceeded"
        ));

        // 4. SparsePrefetchStart synchronously rejects duplicate dst slots.
        let pf_dup = rpc(
            &stream,
            &WireRequest::SparsePrefetchStart {
                prefetch_id: 77,
                session_id: "s0".into(),
                layer_id: 0,
                query: q,
                top_ub: 1,
                top_mid: 0,
                expand_lo: 0,
                expand_hi: 0,
                pool_id: 1,
                dst_slot_ids: vec![2, 2],
                cache_salt: b"salt".to_vec(),
                hint_blocks: vec![],
            },
            None,
        );
        assert!(matches!(
            pf_dup,
            WireResponse::Error { ref code, .. } if code == "overlapping_dst_slot"
        ));

        // 5. Overlapping SparsePrefetchStart + SparseAppendBlocks must complete without deadlock.
        let q_ok = vec![1.0f32; n_kv_heads * head_dim];
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::SparsePrefetchStart {
                    prefetch_id: 78,
                    session_id: "s0".into(),
                    layer_id: 0,
                    query: q_ok,
                    top_ub: 2,
                    top_mid: 1,
                    expand_lo: 0,
                    expand_hi: 0,
                    pool_id: 1,
                    dst_slot_ids: vec![4, 5],
                    cache_salt: b"salt".to_vec(),
                    hint_blocks: vec![],
                },
                None,
            ),
            WireResponse::Ok
        ));
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::SparseAppendBlocks {
                    session_id: "s1".into(),
                    layer_id: 0,
                    pool_id: 1,
                    slot_ids: vec![0, 1],
                    token_offset: 0,
                    tokens_per_block: t_blk as u16,
                    cache_salt: b"salt".to_vec(),
                    model_digest: [0x11; 32],
                },
                None,
            ),
            WireResponse::SparseAppendAck {
                blocks_indexed: 2,
                ..
            }
        ));
        assert!(matches!(
            rpc(
                &stream,
                &WireRequest::SparsePrefetchWait {
                    prefetch_id: 78,
                    timeout_ms: 2000,
                },
                None,
            ),
            WireResponse::SparseQueryResult { .. }
        ));

        srv.stop();
        let _ = fs::remove_dir_all(&tmp);
    }
}
