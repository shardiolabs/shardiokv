//! L1 compressed DRAM arena + optional L2 NVMe Direct-I/O store with synchronous hard
//! per-salt quotas, true LRU eviction, short read-lease pinning between `BatchExists`
//! and `StartLoad`, atomic temp-file + `rename` L2 spills, optional durable L2 snapshot +
//! append-only WAL persistence (`--l2-durable`), and `retention: zero` enforcement.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use shardiokv_core::{
    ChannelKind, ChunkKey, CodecId, Digest32, EncodedChunk, PurgeScope, RetentionMode,
    ShardioKvMetrics,
};
use thiserror::Error;

/// Short lease preventing an L1 chunk matched by `BatchExists` from being evicted before the
/// matching `StartLoad` arrives from the GPU worker.
const EXISTS_PIN_LEASE: Duration = Duration::from_secs(5);
/// Binary durable L2 snapshot (`manifest.v2.bin`) and append-only journal (`manifest.v2.wal`).
const SNAPSHOT_FILENAME: &str = "manifest.v2.bin";
const WAL_FILENAME: &str = "manifest.v2.wal";
const LEGACY_MANIFEST_FILENAME: &str = "manifest.v1.json";
const SNAPSHOT_MAGIC: &[u8; 8] = b"SKVM0002";
const WAL_MAGIC: &[u8; 4] = b"SKVW";
const WAL_OP_PUT: u8 = 1;
const WAL_OP_DEL: u8 = 2;
/// Fixed serialized entry size: 4*32B hashes + 2*8B sizes + 2*1B enums = 146 bytes.
const ENTRY_BIN_LEN: usize = 32 * 4 + 8 * 2 + 2;
/// Hard cap on durable L2 entry count (~36.5 MiB snapshot; LRU-evicted before exceeding).
pub const DEFAULT_MAX_DURABLE_L2_ENTRIES: usize = 250_000;
/// Hard upper bound on durable snapshot/WAL read size (64 MiB).
const MAX_DURABLE_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Batch size for directory fsync + manifest checkpointing during graceful shutdown flush.
const SHUTDOWN_CHECKPOINT_BATCH: usize = 256;
/// Group-sync steady-state WAL `Put` records every 64 spills (bounding unsynced tail while
/// avoiding per-chunk WAL fsync stalls); `Del` records always sync immediately.
const WAL_PUT_SYNC_INTERVAL: usize = 64;
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Default bounded TTL (seconds) applied under `--retention memory-only` when `--max-ttl-secs` is omitted.
pub const DEFAULT_MEMORY_ONLY_MAX_TTL_SECS: u64 = 1800;
/// Minimum allowed CLI `--max-ttl-secs` value (60 seconds).
pub const MIN_MAX_TTL_SECS: u64 = 60;
/// Maximum allowed CLI `--max-ttl-secs` value (3600 seconds / 1 hour).
pub const MAX_MAX_TTL_SECS: u64 = 3600;

/// Configuration for [`KvArena`].
#[derive(Debug, Clone)]
pub struct ArenaConfig {
    pub l1_capacity_bytes: u64,
    /// Optional synchronous hard cap per `cache_salt` group.
    pub per_salt_quota_bytes: Option<u64>,
    /// Optional L2 NVMe spillover directory (`0700` dir, `0600` files, `POSIX_FADV_DONTNEED`).
    pub l2_dir: Option<PathBuf>,
    /// Optional cap on total bytes stored in `l2_dir`. Oldest L2 entries are evicted when exceeded.
    pub l2_max_bytes: Option<u64>,
    /// When true, L2 `.skv` files + durable binary snapshot/WAL survive daemon restarts
    /// and hot L1 chunks are flushed to L2 on graceful shutdown. Requires `l2_dir.is_some()`.
    pub l2_durable: bool,
    pub retention: RetentionMode,
    /// Optional maximum chunk lifetime. Always populated (default 1800s) under `RetentionMode::MemoryOnly`.
    pub max_ttl: Option<Duration>,
}

#[derive(Debug, Error)]
pub enum ArenaError {
    #[error("retention: zero prohibits starting an external KV arena")]
    ZeroRetentionForbidden,
    #[error(
        "retention: memory-only forbids L2 disk storage (--l2-dir / --l2-durable / --l2-max-mib)"
    )]
    MemoryOnlyForbidsL2,
    #[error("retention: memory-only requires a non-empty cache_salt")]
    EmptySaltForbidden,
    #[error("max_ttl must be greater than zero")]
    InvalidMaxTtl,
    #[error("--l2-durable requires --l2-dir to be configured")]
    DurableRequiresL2Dir,
    #[error("corrupt or unsupported durable L2 manifest: {0}")]
    CorruptManifest(String),
    #[error("chunk size {chunk_bytes} exceeds salt quota {quota_bytes}")]
    QuotaExceeded { chunk_bytes: u64, quota_bytes: u64 },
    #[error("chunk size {chunk_bytes} exceeds total L1 capacity {capacity_bytes}")]
    ExceedsCapacity {
        chunk_bytes: u64,
        capacity_bytes: u64,
    },
    #[error("L2 I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Verified chunk metadata returned alongside compressed bytes for local & peer reads.
#[derive(Debug, Clone, Copy)]
pub struct ChunkMeta {
    pub salt_hash: Digest32,
    pub model_digest: Digest32,
}

/// Volatile-zeroes every byte of `buf` with a compiler fence so dead-store elimination
/// cannot elide scrubbing of sensitive KV buffers.
pub fn zeroize_slice(buf: &mut [u8]) {
    for b in buf {
        // SAFETY: `b` is a valid, aligned mutable reference to a byte inside `buf`.
        unsafe {
            std::ptr::write_volatile(b, 0);
        }
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// Heap payload buffer that optionally volatile-zeroes its contents on `Drop`
/// (enabled for all L1 entries under `RetentionMode::MemoryOnly`).
#[derive(Debug, Clone)]
pub struct ZeroizingBytes {
    buf: Vec<u8>,
    zeroize_on_drop: bool,
}

impl ZeroizingBytes {
    #[must_use]
    pub fn new(buf: Vec<u8>, zeroize_on_drop: bool) -> Self {
        Self {
            buf,
            zeroize_on_drop,
        }
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }
}

impl std::ops::Deref for ZeroizingBytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.buf
    }
}

impl Drop for ZeroizingBytes {
    fn drop(&mut self) {
        if self.zeroize_on_drop {
            zeroize_slice(&mut self.buf);
        }
    }
}

/// Zero-copy handle to an L1 resident chunk (atomic refcount clone under the state lock).
#[derive(Debug, Clone)]
pub struct SharedEncodedChunk {
    pub codec: CodecId,
    pub channel: ChannelKind,
    pub raw_bytes: usize,
    pub payload: Arc<ZeroizingBytes>,
}

impl SharedEncodedChunk {
    pub fn to_owned_chunk(&self) -> EncodedChunk {
        EncodedChunk {
            codec: self.codec,
            channel: self.channel,
            raw_bytes: self.raw_bytes,
            payload: self.payload.as_slice().to_vec(),
        }
    }
}

/// Lock-free L2 read descriptor returned by [`KvArena::plan_read`] so callers can read disk
/// files without holding the global daemon mutex.
#[derive(Debug, Clone)]
pub enum ReadPlan {
    L1 {
        chunk: SharedEncodedChunk,
        meta: ChunkMeta,
    },
    L2 {
        key: ChunkKey,
        path: PathBuf,
        codec: CodecId,
        channel: ChannelKind,
        raw_bytes: usize,
        compressed_bytes: u64,
        payload_blake3: Digest32,
        meta: ChunkMeta,
    },
}

#[derive(Debug, Clone)]
struct StoredEntry {
    salt_hash: [u8; 32],
    model_digest: [u8; 32],
    codec: CodecId,
    channel: ChannelKind,
    raw_bytes: usize,
    compressed_bytes: u64,
    /// Lazily computed on L2 spill (always `Some` when resident in L2); avoids serial
    /// BLAKE3 hashing under the arena mutex for L1-only chunks.
    payload_blake3: Option<[u8; 32]>,
    /// `Some(Arc<Vec<u8>>)` when resident in L1 DRAM (O(1) zero-copy read sharing); `None` when spilled to L2 NVMe.
    l1_payload: Option<Arc<ZeroizingBytes>>,
    l2_path: Option<PathBuf>,
    stored_at: Instant,
}

/// O(1) intrusive doubly-linked LRU queue indexed by [`ChunkKey`] (front = oldest, back = newest).
#[derive(Debug, Default)]
struct LruQueue {
    nodes: Vec<Option<LruNode>>,
    free: Vec<usize>,
    index: HashMap<ChunkKey, usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct LruNode {
    key: ChunkKey,
    prev: Option<usize>,
    next: Option<usize>,
}

impl LruQueue {
    fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn front(&self) -> Option<&ChunkKey> {
        self.head
            .and_then(|i| self.nodes[i].as_ref().map(|n| &n.key))
    }

    fn push_back(&mut self, key: ChunkKey) {
        if self.index.contains_key(&key) {
            self.touch(&key);
            return;
        }
        let prev = self.tail;
        let node = LruNode {
            key,
            prev,
            next: None,
        };
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(node));
            slot
        };
        if let Some(t) = prev {
            if let Some(tn) = self.nodes[t].as_mut() {
                tn.next = Some(idx);
            }
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
        self.index.insert(key, idx);
    }

    fn remove(&mut self, key: &ChunkKey) -> bool {
        let Some(idx) = self.index.remove(key) else {
            return false;
        };
        let Some(node) = self.nodes[idx].take() else {
            return false;
        };
        match node.prev {
            Some(p) => {
                if let Some(pn) = self.nodes[p].as_mut() {
                    pn.next = node.next;
                }
            }
            None => self.head = node.next,
        }
        match node.next {
            Some(n) => {
                if let Some(nn) = self.nodes[n].as_mut() {
                    nn.prev = node.prev;
                }
            }
            None => self.tail = node.prev,
        }
        self.free.push(idx);
        true
    }

    fn touch(&mut self, key: &ChunkKey) {
        let Some(&idx) = self.index.get(key) else {
            return;
        };
        if self.tail == Some(idx) {
            return;
        }
        let Some(node) = self.nodes[idx] else {
            return;
        };
        match node.prev {
            Some(p) => {
                if let Some(pn) = self.nodes[p].as_mut() {
                    pn.next = node.next;
                }
            }
            None => self.head = node.next,
        }
        if let Some(n) = node.next
            && let Some(nn) = self.nodes[n].as_mut()
        {
            nn.prev = node.prev;
        }
        let old_tail = self.tail;
        if let Some(t) = old_tail
            && let Some(tn) = self.nodes[t].as_mut()
        {
            tn.next = Some(idx);
        } else {
            self.head = Some(idx);
        }
        if let Some(cur) = self.nodes[idx].as_mut() {
            cur.prev = old_tail;
            cur.next = None;
        }
        self.tail = Some(idx);
    }

    fn pop_front(&mut self) -> Option<ChunkKey> {
        let key = *self.front()?;
        self.remove(&key);
        Some(key)
    }

    fn pop_back(&mut self) -> Option<ChunkKey> {
        let key = self
            .tail
            .and_then(|i| self.nodes[i].as_ref().map(|n| n.key))?;
        self.remove(&key);
        Some(key)
    }

    fn iter(&self) -> LruIter<'_> {
        LruIter {
            queue: self,
            cur: self.head,
        }
    }
}

struct LruIter<'a> {
    queue: &'a LruQueue,
    cur: Option<usize>,
}

impl<'a> Iterator for LruIter<'a> {
    type Item = &'a ChunkKey;

    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.cur?;
        let node = self.queue.nodes[idx].as_ref()?;
        self.cur = node.next;
        Some(&node.key)
    }
}

#[derive(Debug, Clone, Copy)]
struct DiskEntryRecord {
    key: ChunkKey,
    salt_hash: [u8; 32],
    model_digest: [u8; 32],
    payload_blake3: [u8; 32],
    raw_bytes: usize,
    compressed_bytes: u64,
    codec: CodecId,
    channel: ChannelKind,
}

/// Thread-unsafe core arena (wrapped in a `Mutex` by the daemon server).
pub struct KvArena {
    cfg: ArenaConfig,
    max_l2_entries: usize,
    entries: HashMap<ChunkKey, StoredEntry>,
    /// True LRU order of L1-resident keys (front = oldest, back = most recently used).
    l1_lru: LruQueue,
    /// FIFO/LRU order of L2-resident keys for bounded `--l2-max-mib` & entry-cap eviction.
    l2_lru: LruQueue,
    /// Short read-lease deadlines protecting recently probed chunks from eviction races.
    pinned_until: HashMap<ChunkKey, Instant>,
    /// Number of WAL records appended since last snapshot compaction.
    wal_ops_since_compact: usize,
    /// Number of unsynced steady-state `WalOp::Put` records since last WAL `sync_data()`.
    wal_unsynced_puts: usize,
    last_pin_prune: Instant,
    l1_used_bytes: u64,
    l2_used_bytes: u64,
    raw_bytes_stored: u64,
    compressed_bytes_stored: u64,
    salt_used_bytes: HashMap<[u8; 32], u64>,
    lookup_hits: u64,
    lookup_misses: u64,
    evictions_total: u64,
    quota_rejections_total: u64,
    l2_durable_recovered_chunks: u64,
    l2_spills_total: u64,
    l2_reads_total: u64,
    freed_l1_since_trim: u64,
    last_trim: Instant,
    encode_samples_us: Vec<u64>,
    decode_samples_us: Vec<u64>,
}

impl KvArena {
    pub fn new(cfg: ArenaConfig) -> Result<Self, ArenaError> {
        Self::with_max_l2_entries(cfg, DEFAULT_MAX_DURABLE_L2_ENTRIES)
    }

    /// Creates a new arena with an explicit durable L2 entry cap (exposed for testing cap eviction).
    pub fn with_max_l2_entries(
        mut cfg: ArenaConfig,
        max_l2_entries: usize,
    ) -> Result<Self, ArenaError> {
        if cfg.retention == RetentionMode::Zero {
            return Err(ArenaError::ZeroRetentionForbidden);
        }
        if cfg.retention == RetentionMode::MemoryOnly {
            if cfg.l2_dir.is_some() || cfg.l2_durable || cfg.l2_max_bytes.is_some() {
                return Err(ArenaError::MemoryOnlyForbidsL2);
            }
            if cfg.max_ttl.is_none() {
                cfg.max_ttl = Some(Duration::from_secs(DEFAULT_MEMORY_ONLY_MAX_TTL_SECS));
            }
        }
        if cfg.max_ttl.is_some_and(|d| d.is_zero()) {
            return Err(ArenaError::InvalidMaxTtl);
        }
        if cfg.l2_durable && cfg.l2_dir.is_none() {
            return Err(ArenaError::DurableRequiresL2Dir);
        }
        let l2_dir_clone = cfg.l2_dir.clone();
        let l2_durable = cfg.l2_durable;

        if let Some(dir) = &l2_dir_clone {
            ensure_secure_l2_dir(dir)?;
            // Always sweep partial temp files left by an interrupted write.
            // Without `--l2-durable`, also sweep prior `.skv`, snapshot, and WAL files.
            for entry in fs::read_dir(dir)?.flatten() {
                let path = entry.path();
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if !meta.file_type().is_file() {
                    continue;
                }
                if let Some(name) = path.file_name().and_then(|n| n.to_str())
                    && (name.ends_with(".skv.tmp")
                        || name.starts_with("manifest.v2.bin.tmp")
                        || name.starts_with("manifest.v1.json.tmp")
                        || (!l2_durable
                            && (name.ends_with(".skv")
                                || name == SNAPSHOT_FILENAME
                                || name == WAL_FILENAME
                                || name == LEGACY_MANIFEST_FILENAME)))
                {
                    let _ = fs::remove_file(&path);
                }
            }
        }

        let mut arena = Self {
            cfg,
            max_l2_entries: max_l2_entries.max(1),
            entries: HashMap::new(),
            l1_lru: LruQueue::new(),
            l2_lru: LruQueue::new(),
            pinned_until: HashMap::new(),
            wal_ops_since_compact: 0,
            wal_unsynced_puts: 0,
            last_pin_prune: Instant::now(),
            l1_used_bytes: 0,
            l2_used_bytes: 0,
            raw_bytes_stored: 0,
            compressed_bytes_stored: 0,
            salt_used_bytes: HashMap::new(),
            lookup_hits: 0,
            lookup_misses: 0,
            evictions_total: 0,
            quota_rejections_total: 0,
            l2_durable_recovered_chunks: 0,
            l2_spills_total: 0,
            l2_reads_total: 0,
            freed_l1_since_trim: 0,
            last_trim: Instant::now(),
            encode_samples_us: Vec::new(),
            decode_samples_us: Vec::new(),
        };

        if l2_durable && let Some(dir) = &l2_dir_clone {
            arena.recover_durable_l2(dir)?;
        }

        Ok(arena)
    }

    fn recover_durable_l2(&mut self, dir: &Path) -> Result<(), ArenaError> {
        // Phase 1: purely read-only validation of snapshot + WAL before any mutation or deletion.
        // Uses monotonic sequence numbers (`O(n log n)` total) instead of `O(n^2)` queue retains.
        let snapshot_path = dir.join(SNAPSHOT_FILENAME);
        let wal_path = dir.join(WAL_FILENAME);
        let mut by_key: HashMap<ChunkKey, (u64, DiskEntryRecord)> = HashMap::new();
        let mut next_seq: u64 = 0;
        let mut had_wal = false;

        match read_bounded_nofollow(&snapshot_path, MAX_DURABLE_FILE_BYTES) {
            Ok(raw) => {
                let records = parse_snapshot(&raw)?;
                for rec in records {
                    if by_key.contains_key(&rec.key) {
                        return Err(ArenaError::CorruptManifest(format!(
                            "snapshot duplicates key {}",
                            rec.key.to_hex()
                        )));
                    }
                    by_key.insert(rec.key, (next_seq, rec));
                    next_seq += 1;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(ArenaError::Io(e)),
        }

        match read_bounded_nofollow(&wal_path, MAX_DURABLE_FILE_BYTES) {
            Ok(raw) => {
                had_wal = true;
                let ops = parse_wal(&raw)?;
                for op in ops {
                    match op {
                        WalOp::Put(rec) => {
                            by_key.insert(rec.key, (next_seq, rec));
                            next_seq += 1;
                        }
                        WalOp::Del(key) => {
                            by_key.remove(&key);
                        }
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(ArenaError::Io(e)),
        }

        let mut ordered_recs: Vec<(u64, DiskEntryRecord)> = by_key.into_values().collect();
        ordered_recs.sort_unstable_by_key(|(seq, _)| *seq);

        // Phase 2: mount validated entries whose on-disk regular `.skv` files match size,
        // enforcing configured per-salt quota, L2 byte cap, and L2 entry cap.
        let orig_len = ordered_recs.len();
        let mut kept_keys: HashSet<ChunkKey> = HashSet::with_capacity(orig_len);
        let mut dirty = had_wal;

        for (_, rec) in ordered_recs {
            let key = rec.key;
            let skv_path = dir.join(format!("{}.skv", key.to_hex()));
            let Ok(meta) = fs::symlink_metadata(&skv_path) else {
                dirty = true;
                continue;
            };
            if !meta.file_type().is_file() || meta.len() != rec.compressed_bytes {
                dirty = true;
                continue;
            }

            if let Some(quota) = self.cfg.per_salt_quota_bytes {
                if rec.compressed_bytes > quota {
                    dirty = true;
                    continue;
                }
                while self
                    .salt_used_bytes
                    .get(&rec.salt_hash)
                    .copied()
                    .unwrap_or(0)
                    + rec.compressed_bytes
                    > quota
                {
                    let Some(victim) = self.find_oldest_for_salt(rec.salt_hash) else {
                        break;
                    };
                    self.remove_entry_inner(&victim, false)?;
                    kept_keys.remove(&victim);
                    dirty = true;
                }
            }

            if let Some(l2_cap) = self.cfg.l2_max_bytes {
                if rec.compressed_bytes > l2_cap {
                    dirty = true;
                    continue;
                }
                while self.l2_used_bytes + rec.compressed_bytes > l2_cap {
                    let Some(victim) = self.l2_lru.front().copied() else {
                        break;
                    };
                    self.remove_entry_inner(&victim, false)?;
                    kept_keys.remove(&victim);
                    dirty = true;
                }
            }

            while self.l2_lru.len() >= self.max_l2_entries {
                let Some(victim) = self.l2_lru.front().copied() else {
                    break;
                };
                self.remove_entry_inner(&victim, false)?;
                kept_keys.remove(&victim);
                dirty = true;
            }

            self.l2_used_bytes += rec.compressed_bytes;
            self.raw_bytes_stored += rec.raw_bytes as u64;
            self.compressed_bytes_stored += rec.compressed_bytes;
            *self.salt_used_bytes.entry(rec.salt_hash).or_insert(0) += rec.compressed_bytes;
            self.entries.insert(
                key,
                StoredEntry {
                    salt_hash: rec.salt_hash,
                    model_digest: rec.model_digest,
                    codec: rec.codec,
                    channel: rec.channel,
                    raw_bytes: rec.raw_bytes,
                    compressed_bytes: rec.compressed_bytes,
                    payload_blake3: Some(rec.payload_blake3),
                    l1_payload: None,
                    l2_path: Some(skv_path),
                    stored_at: Instant::now(),
                },
            );
            self.l2_lru.push_back(key);
            kept_keys.insert(key);
        }
        if kept_keys.len() != orig_len {
            dirty = true;
        }

        // Sweep orphaned regular `.skv` files not referenced by recovered state.
        for entry in fs::read_dir(dir)?.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if !meta.file_type().is_file() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str())
                && let Some(hex_stem) = name.strip_suffix(".skv")
            {
                let keep = parse_hex32(hex_stem)
                    .map(|b| kept_keys.contains(&ChunkKey(b)))
                    .unwrap_or(false);
                if !keep {
                    let _ = fs::remove_file(&path);
                    dirty = true;
                }
            }
        }

        self.l2_durable_recovered_chunks = self.entries.len() as u64;
        if dirty && (!self.entries.is_empty() || snapshot_path.exists() || wal_path.exists()) {
            self.compact_snapshot()?;
        }
        Ok(())
    }

    /// Writes a fresh atomic `manifest.v2.bin` snapshot and removes any compacted WAL.
    fn compact_snapshot(&mut self) -> Result<(), ArenaError> {
        if !self.cfg.l2_durable {
            return Ok(());
        }
        let Some(dir) = self.cfg.l2_dir.clone() else {
            return Ok(());
        };
        let mut recs = Vec::with_capacity(self.l2_lru.len());
        for key in self.l2_lru.iter() {
            if let Some(e) = self.entries.get(key)
                && e.l2_path.is_some()
            {
                let Some(payload_blake3) = e.payload_blake3 else {
                    return Err(ArenaError::CorruptManifest(format!(
                        "L2 entry {} missing payload_blake3 invariant",
                        key.to_hex()
                    )));
                };
                recs.push(DiskEntryRecord {
                    key: *key,
                    salt_hash: e.salt_hash,
                    model_digest: e.model_digest,
                    payload_blake3,
                    raw_bytes: e.raw_bytes,
                    compressed_bytes: e.compressed_bytes,
                    codec: e.codec,
                    channel: e.channel,
                });
            }
        }
        let body = encode_snapshot(&recs);
        if body.len() as u64 > MAX_DURABLE_FILE_BYTES {
            return Err(ArenaError::Io(io::Error::other(format!(
                "durable L2 snapshot size {} exceeds limit {MAX_DURABLE_FILE_BYTES}",
                body.len()
            ))));
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = dir.join(format!("manifest.v2.bin.tmp.{}.{seq}", std::process::id()));
        let final_path = dir.join(SNAPSHOT_FILENAME);
        let wal_path = dir.join(WAL_FILENAME);
        let res = (|| -> io::Result<()> {
            let mut f = open_exclusive_tmp(&tmp_path)?;
            f.write_all(&body)?;
            f.sync_data()?;
            drop(f);
            fs::rename(&tmp_path, &final_path)?;
            if let Err(e) = fs::remove_file(&wal_path)
                && e.kind() != io::ErrorKind::NotFound
            {
                return Err(e);
            }
            sync_dir(&dir)?;
            Ok(())
        })();
        if let Err(e) = res {
            let _ = fs::remove_file(&tmp_path);
            return Err(ArenaError::Io(e));
        }
        self.wal_ops_since_compact = 0;
        self.wal_unsynced_puts = 0;
        Ok(())
    }

    /// O(1) append of one WAL record (`Put` or `Del`), truncating back on partial write failure
    /// so mid-file garbage is never left behind, and compacting periodically.
    fn append_wal_op(&mut self, op: &WalOp) -> Result<(), ArenaError> {
        if !self.cfg.l2_durable {
            return Ok(());
        }
        let Some(dir) = self.cfg.l2_dir.clone() else {
            return Ok(());
        };
        let wal_path = dir.join(WAL_FILENAME);
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&wal_path)?;
        let prev_len = f.metadata()?.len();
        let encoded = encode_wal_op(op);
        let should_sync = match op {
            WalOp::Del(_) => true,
            WalOp::Put(_) => self.wal_unsynced_puts + 1 >= WAL_PUT_SYNC_INTERVAL,
        };
        let write_ok = if should_sync {
            // Revocations (`Del`) always sync immediately; steady-state `Put` records group-sync
            // every WAL_PUT_SYNC_INTERVAL spills, and also sync on snapshot compaction & shutdown.
            f.write_all(&encoded).and_then(|()| f.sync_data())
        } else {
            f.write_all(&encoded)
        };
        if let Err(e) = write_ok {
            let _ = f.set_len(prev_len);
            return Err(ArenaError::Io(e));
        }
        if should_sync {
            self.wal_unsynced_puts = 0;
        } else {
            self.wal_unsynced_puts += 1;
        }
        drop(f);
        self.wal_ops_since_compact += 1;
        let compact_threshold = self.l2_lru.len().max(1024);
        if self.wal_ops_since_compact >= compact_threshold {
            self.compact_snapshot()?;
        }
        Ok(())
    }

    /// Flushes all L1-resident entries to durable L2 storage without a deadline (test helper).
    pub fn flush_l1_to_l2(&mut self) -> Result<usize, ArenaError> {
        self.flush_l1_to_l2_with_deadline(Instant::now() + Duration::from_secs(60))
    }

    /// Flushes hottest (newest) L1-resident entries first up to `deadline`, preserving oldest-to-newest
    /// LRU order in the durable snapshot and batching directory `fsync` + snapshot checkpoints every
    /// [`SHUTDOWN_CHECKPOINT_BATCH`] chunks.
    pub fn flush_l1_to_l2_with_deadline(&mut self, deadline: Instant) -> Result<usize, ArenaError> {
        if !self.cfg.l2_durable {
            return Ok(0);
        }
        let Some(dir) = self.cfg.l2_dir.clone() else {
            return Ok(0);
        };
        // Pop from back (MRU / hottest first) so hitting the deadline retains the hottest chunks.
        let mut flushed = 0usize;
        let mut batch_flushed: Vec<ChunkKey> = Vec::with_capacity(SHUTDOWN_CHECKPOINT_BATCH);
        let mut all_flushed: Vec<ChunkKey> = Vec::new();
        while let Some(key) = self.l1_lru.pop_back() {
            if Instant::now() >= deadline {
                self.l1_lru.push_back(key);
                eprintln!(
                    "shardiokv: shutdown L2 flush deadline reached after {flushed} chunks; checkpointing durable state"
                );
                break;
            }
            if self.spill_to_l2_inner(&key, false, false).is_ok() {
                flushed += 1;
                batch_flushed.push(key);
                all_flushed.push(key);
                if batch_flushed.len() >= SHUTDOWN_CHECKPOINT_BATCH {
                    self.restore_flushed_lru_order(&all_flushed);
                    sync_dir(&dir)?;
                    self.compact_snapshot()?;
                    batch_flushed.clear();
                }
            } else {
                let _ = self.remove_entry_inner(&key, false);
            }
        }
        if !batch_flushed.is_empty() || self.wal_ops_since_compact > 0 {
            self.restore_flushed_lru_order(&all_flushed);
            sync_dir(&dir)?;
            self.compact_snapshot()?;
        }
        Ok(flushed)
    }

    /// Re-orders newly flushed keys (collected newest-first) at the MRU tail of `l2_lru` in
    /// oldest-to-newest order so LRU order in the compacted snapshot matches prior L1 recency.
    fn restore_flushed_lru_order(&mut self, newest_first: &[ChunkKey]) {
        if newest_first.len() <= 1 {
            return;
        }
        for key in newest_first {
            self.l2_lru.remove(key);
        }
        for key in newest_first.iter().rev() {
            if self.entries.get(key).is_some_and(|e| e.l2_path.is_some()) {
                self.l2_lru.push_back(*key);
            }
        }
    }

    pub fn record_encode_us(&mut self, us: u64) {
        if self.encode_samples_us.len() >= 1024 {
            self.encode_samples_us.clear();
        }
        self.encode_samples_us.push(us);
    }

    pub fn record_decode_us(&mut self, us: u64) {
        if self.decode_samples_us.len() >= 1024 {
            self.decode_samples_us.clear();
        }
        self.decode_samples_us.push(us);
    }

    #[inline]
    fn is_expired(&self, entry: &StoredEntry, now: Instant) -> bool {
        self.cfg
            .max_ttl
            .is_some_and(|ttl| now.saturating_duration_since(entry.stored_at) >= ttl)
    }

    #[must_use]
    pub fn contains(&self, key: &ChunkKey) -> bool {
        let now = Instant::now();
        self.entries
            .get(key)
            .is_some_and(|e| !self.is_expired(e, now))
    }

    /// Sweeps and evicts all chunks whose age exceeds `cfg.max_ttl`.
    /// Returns `(chunks_evicted, bytes_freed)`.
    pub fn evict_expired(&mut self) -> (u64, u64) {
        let Some(ttl) = self.cfg.max_ttl else {
            return (0, 0);
        };
        let now = Instant::now();
        let expired: Vec<ChunkKey> = self
            .entries
            .iter()
            .filter(|(_, e)| now.saturating_duration_since(e.stored_at) >= ttl)
            .map(|(k, _)| *k)
            .collect();
        let mut removed = 0u64;
        let mut freed = 0u64;
        let mut freed_l1 = 0u64;
        for key in expired {
            if let Ok(Some(e)) = self.remove_entry_inner(&key, false) {
                removed += 1;
                freed += e.compressed_bytes;
                if e.l1_payload.is_some() {
                    freed_l1 += e.compressed_bytes;
                }
                self.evictions_total += 1;
            }
        }
        if freed_l1 > 0 {
            self.maybe_trim_allocator(0, Some(8 * 1024 * 1024));
        }
        (removed, freed)
    }

    /// Checks membership and, on hit, refreshes true LRU order + pins the chunk for
    /// [`EXISTS_PIN_LEASE`] so concurrent saves cannot evict it before `StartLoad`.
    pub fn contains_and_pin(&mut self, key: &ChunkKey) -> bool {
        let now = Instant::now();
        let Some((in_l1, expired)) = self
            .entries
            .get(key)
            .map(|e| (e.l1_payload.is_some(), self.is_expired(e, now)))
        else {
            return false;
        };
        if expired {
            if self.remove_entry_inner(key, false).is_ok() {
                self.evictions_total += 1;
            }
            return false;
        }
        if in_l1 {
            self.touch_l1(key);
        }
        if self.pinned_until.len() > 1024 && self.last_pin_prune.elapsed() >= Duration::from_secs(1)
        {
            self.pinned_until.retain(|_, until| *until > now);
            self.last_pin_prune = now;
        }
        self.pinned_until.insert(*key, now + EXISTS_PIN_LEASE);
        true
    }

    /// Inserts a compressed chunk under synchronous hard salt quota + global L1 capacity bounds.
    ///
    /// Durable WAL/snapshot failures during spillover never leave a half-inserted error after
    /// storing the new L1 entry: if L2 spill fails, the victim is cleanly evicted from L1 instead.
    pub fn insert(
        &mut self,
        key: ChunkKey,
        salt: &[u8],
        model_digest: [u8; 32],
        chunk: EncodedChunk,
    ) -> Result<(), ArenaError> {
        let zeroize_on_drop = self.cfg.retention == RetentionMode::MemoryOnly;
        let payload_buf = ZeroizingBytes::new(chunk.payload, zeroize_on_drop);
        if self.cfg.retention == RetentionMode::MemoryOnly && salt.is_empty() {
            return Err(ArenaError::EmptySaltForbidden);
        }
        let comp_bytes = payload_buf.len() as u64;
        if comp_bytes > self.cfg.l1_capacity_bytes {
            return Err(ArenaError::ExceedsCapacity {
                chunk_bytes: comp_bytes,
                capacity_bytes: self.cfg.l1_capacity_bytes,
            });
        }
        let salt_hash = *blake3::hash(salt).as_bytes();

        if let Some(quota) = self.cfg.per_salt_quota_bytes {
            if comp_bytes > quota {
                self.quota_rejections_total += 1;
                return Err(ArenaError::QuotaExceeded {
                    chunk_bytes: comp_bytes,
                    quota_bytes: quota,
                });
            }
            // Synchronously evict oldest entries belonging to this salt until under hard quota.
            // Propagate unlink errors immediately so persistent EACCES/EROFS/EIO cannot spin.
            while self.salt_used_bytes.get(&salt_hash).copied().unwrap_or(0) + comp_bytes > quota {
                let Some(victim) = self.find_oldest_for_salt(salt_hash) else {
                    self.quota_rejections_total += 1;
                    return Err(ArenaError::QuotaExceeded {
                        chunk_bytes: comp_bytes,
                        quota_bytes: quota,
                    });
                };
                self.remove_entry_inner(&victim, true)?;
                self.evictions_total += 1;
            }
        }

        // Overwriting an existing key must unlink its prior L2 file before replacing tracking.
        if self.entries.contains_key(&key) {
            self.remove_entry_inner(&key, true)?;
        }

        // Make room in global L1 capacity (spill to L2 NVMe if configured, else evict),
        // respecting active `BatchExists -> StartLoad` read leases where possible.
        let now = Instant::now();
        while self.l1_used_bytes + comp_bytes > self.cfg.l1_capacity_bytes {
            let Some(oldest) = self.pop_l1_eviction_victim(now) else {
                break;
            };
            if self.cfg.l2_dir.is_some() {
                // Skip per-chunk dir fsync on steady-state spills (`fsync_dir_now = false`):
                // `compact_snapshot` and `flush_l1_to_l2` sync the directory; startup recovery
                // checks `.skv` file type and length, and `execute_l2_read` verifies BLAKE3 on read.
                if self.spill_to_l2_inner(&oldest, true, false).is_err() {
                    // On disk full (`ENOSPC`) or L2 I/O failure, fall back to clean L1 eviction
                    // so we never leave a ghost entry or fail the incoming L1 store.
                    let _ = self.remove_entry_inner(&oldest, false);
                    self.evictions_total += 1;
                }
            } else {
                let _ = self.remove_entry_inner(&oldest, false);
                self.evictions_total += 1;
            }
        }

        self.l1_used_bytes += comp_bytes;
        self.raw_bytes_stored += chunk.raw_bytes as u64;
        self.compressed_bytes_stored += comp_bytes;
        *self.salt_used_bytes.entry(salt_hash).or_insert(0) += comp_bytes;

        self.entries.insert(
            key,
            StoredEntry {
                salt_hash,
                model_digest,
                codec: chunk.codec,
                channel: chunk.channel,
                raw_bytes: chunk.raw_bytes,
                compressed_bytes: comp_bytes,
                payload_blake3: None,
                l1_payload: Some(Arc::new(payload_buf)),
                l2_path: None,
                stored_at: now,
            },
        );
        self.l1_lru.push_back(key);
        Ok(())
    }

    /// Returns the stored compressed size in bytes without cloning any payload (used by budget checks).
    #[must_use]
    pub fn compressed_len(&self, key: &ChunkKey) -> Option<usize> {
        let now = Instant::now();
        self.entries
            .get(key)
            .filter(|e| !self.is_expired(e, now))
            .map(|e| e.compressed_bytes as usize)
    }

    /// Prepares a lock-free read plan for `key` (returns cloned L1 bytes or an L2 path +
    /// BLAKE3 digest so disk I/O can run outside the daemon mutex).
    pub fn plan_read(&mut self, key: &ChunkKey) -> Option<ReadPlan> {
        let now = Instant::now();
        if self
            .entries
            .get(key)
            .is_some_and(|e| self.is_expired(e, now))
        {
            if self.remove_entry_inner(key, false).is_ok() {
                self.evictions_total += 1;
            }
            return None;
        }
        let (
            codec,
            channel,
            raw_bytes,
            compressed_bytes,
            payload_blake3,
            salt_hash,
            model_digest,
            in_l1,
            l1_buf,
            l2_path,
        ) = self.entries.get(key).map(|e| {
            (
                e.codec,
                e.channel,
                e.raw_bytes,
                e.compressed_bytes,
                e.payload_blake3,
                e.salt_hash,
                e.model_digest,
                e.l1_payload.is_some(),
                e.l1_payload.clone(),
                e.l2_path.clone(),
            )
        })?;

        if in_l1 {
            self.touch_l1(key);
        }
        self.pinned_until.remove(key);
        let meta = ChunkMeta {
            salt_hash,
            model_digest,
        };
        if let Some(payload) = l1_buf {
            self.lookup_hits += 1;
            Some(ReadPlan::L1 {
                chunk: SharedEncodedChunk {
                    codec,
                    channel,
                    raw_bytes,
                    payload,
                },
                meta,
            })
        } else {
            l2_path
                .zip(payload_blake3)
                .map(|(path, payload_blake3)| ReadPlan::L2 {
                    key: *key,
                    path,
                    codec,
                    channel,
                    raw_bytes,
                    compressed_bytes,
                    payload_blake3,
                    meta,
                })
        }
    }

    /// Records the outcome of a lock-free L2 read executed from [`ReadPlan::L2`].
    ///
    /// Evicts on corruption ONLY when the entry currently stored under `key` still matches
    /// `expected_blake3` and resides on L2, preventing a stale read from evicting a newer overwrite.
    pub fn complete_l2_read(
        &mut self,
        key: &ChunkKey,
        expected_blake3: Digest32,
        ok: bool,
        evict_corrupt: bool,
    ) {
        if ok {
            self.lookup_hits += 1;
            self.l2_reads_total += 1;
        } else {
            self.lookup_misses += 1;
            if evict_corrupt
                && self.entries.get(key).is_some_and(|e| {
                    e.l2_path.is_some() && e.payload_blake3 == Some(expected_blake3)
                })
            {
                let _ = self.remove_entry_inner(key, true);
            }
        }
    }

    /// Records a lookup miss (used when `plan_read` returns `None`).
    pub fn record_miss(&mut self) {
        self.lookup_misses += 1;
    }

    /// Reads an encoded chunk from L1 DRAM or L2 NVMe (single `O_NOFOLLOW` open +
    /// `POSIX_FADV_DONTNEED`), verifying BLAKE3 integrity on L2 reads.
    pub fn get(&mut self, key: &ChunkKey) -> Result<Option<EncodedChunk>, ArenaError> {
        Ok(self.get_with_meta(key)?.map(|(chunk, _)| chunk))
    }

    /// Reads an encoded chunk together with its verified [`ChunkMeta`].
    pub fn get_with_meta(
        &mut self,
        key: &ChunkKey,
    ) -> Result<Option<(EncodedChunk, ChunkMeta)>, ArenaError> {
        let Some(plan) = self.plan_read(key) else {
            self.lookup_misses += 1;
            return Ok(None);
        };
        match plan {
            ReadPlan::L1 { chunk, meta } => Ok(Some((chunk.to_owned_chunk(), meta))),
            ReadPlan::L2 {
                key,
                path,
                codec,
                channel,
                raw_bytes,
                compressed_bytes,
                payload_blake3,
                meta,
            } => match execute_l2_read(
                &path,
                codec,
                channel,
                raw_bytes,
                compressed_bytes,
                payload_blake3,
            ) {
                Ok(Some(chunk)) => {
                    self.complete_l2_read(&key, payload_blake3, true, false);
                    Ok(Some((chunk, meta)))
                }
                Ok(None) => {
                    eprintln!(
                        "shardiokv: corrupt or missing L2 chunk {} detected on read; evicting",
                        key.to_hex()
                    );
                    self.complete_l2_read(&key, payload_blake3, false, true);
                    Ok(None)
                }
                Err(e) => {
                    self.complete_l2_read(&key, payload_blake3, false, false);
                    Err(ArenaError::Io(e))
                }
            },
        }
    }

    /// Synchronously purges all chunks matching `scope` from L1 and L2, surfacing any disk
    /// unlink or durable-manifest persistence failure so callers never see false revocation success.
    pub fn purge(&mut self, scope: &PurgeScope) -> Result<(u64, u64), ArenaError> {
        let targets: Vec<ChunkKey> = match scope {
            PurgeScope::All => self.entries.keys().copied().collect(),
            PurgeScope::Salt(salt) => {
                let sh = *blake3::hash(salt).as_bytes();
                self.entries
                    .iter()
                    .filter(|(_, e)| e.salt_hash == sh)
                    .map(|(k, _)| *k)
                    .collect()
            }
            PurgeScope::Model(md) => self
                .entries
                .iter()
                .filter(|(_, e)| e.model_digest == *md)
                .map(|(k, _)| *k)
                .collect(),
        };
        let mut freed = 0u64;
        let mut freed_l1 = 0u64;
        let mut l2_modified = false;
        let mut first_io_err: Option<io::Error> = None;
        for k in &targets {
            match self.remove_entry_inner(k, false) {
                Ok(Some(e)) => {
                    freed += e.compressed_bytes;
                    if e.l1_payload.is_some() {
                        freed_l1 += e.compressed_bytes;
                    }
                    if e.l2_path.is_some() {
                        l2_modified = true;
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    l2_modified = true;
                    if first_io_err.is_none() {
                        first_io_err = Some(e);
                    }
                }
            }
        }
        if l2_modified {
            // Compact durable snapshot on purge so revoked salt hashes are scrubbed from disk
            // (not left in an older snapshot + WAL history).
            self.compact_snapshot()?;
        }
        if freed_l1 > 0 {
            self.maybe_trim_allocator(0, Some(8 * 1024 * 1024));
        }
        if let Some(err) = first_io_err {
            return Err(ArenaError::Io(err));
        }
        Ok((targets.len() as u64, freed))
    }

    #[must_use]
    pub fn metrics(&self) -> ShardioKvMetrics {
        ShardioKvMetrics {
            l1_used_bytes: self.l1_used_bytes,
            l1_capacity_bytes: self.cfg.l1_capacity_bytes,
            l2_used_bytes: self.l2_used_bytes,
            raw_bytes_stored: self.raw_bytes_stored,
            compressed_bytes_stored: self.compressed_bytes_stored,
            lookup_hits: self.lookup_hits,
            lookup_misses: self.lookup_misses,
            evictions_total: self.evictions_total,
            quota_rejections_total: self.quota_rejections_total,
            encode_p50_us: median(&self.encode_samples_us),
            decode_p50_us: median(&self.decode_samples_us),
            l2_durable_recovered_chunks: self.l2_durable_recovered_chunks,
            peer_hits: 0,
            peer_misses: 0,
            peer_bytes_received: 0,
            peer_errors: 0,
            peers_configured: 0,
            process_rss_bytes: read_process_rss_bytes(),
            l2_spills_total: self.l2_spills_total,
            l2_reads_total: self.l2_reads_total,
        }
    }

    /// Periodically asks glibc on Linux to return freed L1 heap arenas back to the OS so
    /// `VmRSS` stays tightly bounded to `--l1-mib` during heavy L1->L2 spillover or purge churn.
    fn maybe_trim_allocator(&mut self, newly_freed_l1: u64, force_threshold: Option<u64>) {
        self.freed_l1_since_trim = self.freed_l1_since_trim.saturating_add(newly_freed_l1);
        let should_trim = if let Some(thresh) = force_threshold {
            self.freed_l1_since_trim >= thresh
        } else {
            self.freed_l1_since_trim >= 32 * 1024 * 1024
                && self.last_trim.elapsed() >= Duration::from_secs(1)
        };
        if !should_trim {
            return;
        }
        self.freed_l1_since_trim = 0;
        self.last_trim = Instant::now();
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        unsafe {
            libc::malloc_trim(0);
        }
    }

    fn touch_l1(&mut self, key: &ChunkKey) {
        self.l1_lru.touch(key);
    }

    /// Pops the oldest unpinned L1 key (falling back to oldest overall if every entry is pinned).
    fn pop_l1_eviction_victim(&mut self, now: Instant) -> Option<ChunkKey> {
        let n = self.l1_lru.len();
        if n == 0 {
            return None;
        }
        for _ in 0..n {
            let candidate = self.l1_lru.pop_front()?;
            let is_pinned = match self.pinned_until.get(&candidate) {
                Some(&deadline) if deadline > now => true,
                Some(_) => {
                    self.pinned_until.remove(&candidate);
                    false
                }
                None => false,
            };
            if !is_pinned {
                return Some(candidate);
            }
            self.l1_lru.push_back(candidate);
        }
        self.l1_lru.pop_front()
    }

    fn find_oldest_for_salt(&self, salt_hash: [u8; 32]) -> Option<ChunkKey> {
        // Evict cold L2 entries for this salt before hot L1 entries (L2 was spilled earlier).
        for k in self.l2_lru.iter() {
            if let Some(e) = self.entries.get(k)
                && e.salt_hash == salt_hash
            {
                return Some(*k);
            }
        }
        for k in self.l1_lru.iter() {
            if let Some(e) = self.entries.get(k)
                && e.salt_hash == salt_hash
            {
                return Some(*k);
            }
        }
        self.entries
            .iter()
            .find(|(_, e)| e.salt_hash == salt_hash)
            .map(|(k, _)| *k)
    }

    fn spill_to_l2_inner(
        &mut self,
        key: &ChunkKey,
        append_wal: bool,
        fsync_dir_now: bool,
    ) -> Result<(), ArenaError> {
        let Some(dir) = self.cfg.l2_dir.clone() else {
            return Ok(());
        };
        let Some((
            comp_bytes,
            payload,
            salt_hash,
            model_digest,
            cached_blake3,
            raw_bytes,
            codec,
            channel,
        )) = self.entries.get(key).and_then(|e| {
            e.l1_payload.as_ref().map(|p| {
                (
                    e.compressed_bytes,
                    p.clone(),
                    e.salt_hash,
                    e.model_digest,
                    e.payload_blake3,
                    e.raw_bytes,
                    e.codec,
                    e.channel,
                )
            })
        })
        else {
            return Ok(());
        };
        let payload_blake3 = cached_blake3.unwrap_or_else(|| *blake3::hash(&payload).as_bytes());

        // Enforce optional L2 byte cap before writing the new file.
        // Peek front before removal so a failed unlink keeps the victim tracked in `l2_lru`.
        if let Some(l2_cap) = self.cfg.l2_max_bytes {
            if comp_bytes > l2_cap {
                return Err(ArenaError::Io(io::Error::new(
                    io::ErrorKind::StorageFull,
                    "chunk exceeds l2_max_bytes",
                )));
            }
            while self.l2_used_bytes + comp_bytes > l2_cap {
                let Some(l2_victim) = self.l2_lru.front().copied() else {
                    break;
                };
                self.remove_entry_inner(&l2_victim, append_wal)?;
                self.evictions_total += 1;
            }
        }

        // Enforce durable L2 entry cap via LRU eviction so the snapshot never overflows.
        while self.l2_lru.len() >= self.max_l2_entries {
            let Some(l2_victim) = self.l2_lru.front().copied() else {
                break;
            };
            self.remove_entry_inner(&l2_victim, append_wal)?;
            self.evictions_total += 1;
        }

        // Write exclusively to a unique 0600 temp file (`O_EXCL | O_NOFOLLOW`), sync data,
        // and atomically rename into place.
        let hex = key.to_hex();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = dir.join(format!("{hex}.{}.{seq}.skv.tmp", std::process::id()));
        let final_path = dir.join(format!("{hex}.skv"));
        let write_res = (|| -> io::Result<()> {
            let mut file = open_exclusive_tmp(&tmp_path)?;
            file.write_all(&payload)?;
            if self.cfg.l2_durable {
                // Durable L2: flush payload to NVMe before rename so crash recovery always sees
                // complete `.skv` data, then drop clean pages from Linux page cache.
                file.sync_data()?;
                fadvise_dontneed(file.as_raw_fd());
            } else {
                // Ephemeral L2 overflow (deleted on restart): start non-blocking async NVMe
                // writeback without stalling on per-chunk fdatasync, and advise DONTNEED so
                // pages can be reclaimed once writeback finishes.
                kick_async_writeback(file.as_raw_fd());
                fadvise_dontneed(file.as_raw_fd());
            }
            drop(file);
            fs::rename(&tmp_path, &final_path)?;
            if fsync_dir_now && self.cfg.l2_durable {
                sync_dir(&dir)?;
            }
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(ArenaError::Io(e));
        }

        // Commit entry transition to L2 state BEFORE appending to WAL so if `append_wal_op`
        // triggers periodic snapshot compaction, this key is included in the compacted snapshot.
        let prev_payload = self.entries.get_mut(key).and_then(|e| e.l1_payload.take());
        if let Some(entry) = self.entries.get_mut(key) {
            entry.l2_path = Some(final_path.clone());
            entry.payload_blake3 = Some(payload_blake3);
        }
        self.l1_used_bytes = self.l1_used_bytes.saturating_sub(comp_bytes);
        self.l2_used_bytes += comp_bytes;
        self.l2_spills_total += 1;
        self.l2_lru.push_back(*key);

        if append_wal && self.cfg.l2_durable {
            let rec = DiskEntryRecord {
                key: *key,
                salt_hash,
                model_digest,
                payload_blake3,
                raw_bytes,
                compressed_bytes: comp_bytes,
                codec,
                channel,
            };
            if let Err(e) = self.append_wal_op(&WalOp::Put(rec)) {
                // Roll back L2 state cleanly on WAL/compaction error.
                let _ = fs::remove_file(&final_path);
                self.l2_lru.remove(key);
                self.l2_used_bytes = self.l2_used_bytes.saturating_sub(comp_bytes);
                self.l2_spills_total = self.l2_spills_total.saturating_sub(1);
                self.l1_used_bytes += comp_bytes;
                if let Some(entry) = self.entries.get_mut(key) {
                    entry.l2_path = None;
                    entry.l1_payload = prev_payload;
                }
                return Err(e);
            }
        }
        drop(prev_payload);
        self.maybe_trim_allocator(comp_bytes, None);
        Ok(())
    }

    fn remove_entry_inner(
        &mut self,
        key: &ChunkKey,
        append_wal: bool,
    ) -> Result<Option<StoredEntry>, io::Error> {
        // Attempt L2 file unlink FIRST before dropping in-memory tracking so if unlink fails,
        // the entry stays tracked for a subsequent retry instead of leaking an unreferenced `.skv`!
        let l2_path_opt = self.entries.get(key).and_then(|e| e.l2_path.clone());
        if let Some(ref path) = l2_path_opt
            && let Err(e) = fs::remove_file(path)
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(e);
        }

        let Some(entry) = self.entries.remove(key) else {
            return Ok(None);
        };
        self.l1_lru.remove(key);
        self.l2_lru.remove(key);
        self.pinned_until.remove(key);
        if entry.l1_payload.is_some() {
            self.l1_used_bytes = self.l1_used_bytes.saturating_sub(entry.compressed_bytes);
            self.maybe_trim_allocator(entry.compressed_bytes, None);
        }
        let had_l2 = entry.l2_path.is_some();
        if had_l2 {
            self.l2_used_bytes = self.l2_used_bytes.saturating_sub(entry.compressed_bytes);
        }
        self.raw_bytes_stored = self.raw_bytes_stored.saturating_sub(entry.raw_bytes as u64);
        self.compressed_bytes_stored = self
            .compressed_bytes_stored
            .saturating_sub(entry.compressed_bytes);
        if let Some(su) = self.salt_used_bytes.get_mut(&entry.salt_hash) {
            *su = su.saturating_sub(entry.compressed_bytes);
            if *su == 0 {
                self.salt_used_bytes.remove(&entry.salt_hash);
            }
        }
        if append_wal && had_l2 && self.cfg.l2_durable {
            let _ = self.append_wal_op(&WalOp::Del(*key));
        }
        Ok(Some(entry))
    }
}

/// Executes a lock-free L2 read with `O_NOFOLLOW`, bounded length check, and BLAKE3 verification.
/// Returns `Ok(None)` when the file is missing, is a symlink, or fails size/BLAKE3 verification.
pub fn execute_l2_read(
    path: &Path,
    codec: CodecId,
    channel: ChannelKind,
    raw_bytes: usize,
    compressed_bytes: u64,
    payload_blake3: Digest32,
) -> io::Result<Option<EncodedChunk>> {
    let file = match open_nofollow_read(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Ok(None),
        Err(e) => return Err(e),
    };
    let meta = file.metadata()?;
    if !meta.file_type().is_file() || meta.len() != compressed_bytes {
        return Ok(None);
    }
    let fd = file.as_raw_fd();
    let mut buf = Vec::with_capacity(compressed_bytes as usize);
    file.take(compressed_bytes + 1).read_to_end(&mut buf)?;
    fadvise_dontneed(fd);
    if buf.len() as u64 != compressed_bytes || *blake3::hash(&buf).as_bytes() != payload_blake3 {
        return Ok(None);
    }
    Ok(Some(EncodedChunk {
        codec,
        channel,
        raw_bytes,
        payload: buf,
    }))
}

#[derive(Debug, Clone, Copy)]
enum WalOp {
    Put(DiskEntryRecord),
    Del(ChunkKey),
}

fn codec_to_u8(c: CodecId) -> u8 {
    c as u8
}

fn u8_to_codec(v: u8) -> Option<CodecId> {
    match v {
        0 => Some(CodecId::Passthrough),
        1 => Some(CodecId::Fp8E4m3),
        2 => Some(CodecId::TurboQuant35),
        3 => Some(CodecId::TurboQuant25),
        4 => Some(CodecId::KvtcPerLayer),
        _ => None,
    }
}

fn channel_to_u8(c: ChannelKind) -> u8 {
    c as u8
}

fn u8_to_channel(v: u8) -> Option<ChannelKind> {
    match v {
        0 => Some(ChannelKind::AttentionKv),
        1 => Some(ChannelKind::RecurrentState),
        2 => Some(ChannelKind::SinkTailVerbatim),
        _ => None,
    }
}

fn encode_entry_bin(out: &mut Vec<u8>, rec: &DiskEntryRecord) {
    out.extend_from_slice(&rec.key.0);
    out.extend_from_slice(&rec.salt_hash);
    out.extend_from_slice(&rec.model_digest);
    out.extend_from_slice(&rec.payload_blake3);
    out.extend_from_slice(&(rec.raw_bytes as u64).to_le_bytes());
    out.extend_from_slice(&rec.compressed_bytes.to_le_bytes());
    out.push(codec_to_u8(rec.codec));
    out.push(channel_to_u8(rec.channel));
}

fn decode_entry_bin(slice: &[u8]) -> Result<DiskEntryRecord, ArenaError> {
    if slice.len() != ENTRY_BIN_LEN {
        return Err(ArenaError::CorruptManifest("truncated entry record".into()));
    }
    let key = ChunkKey(slice[0..32].try_into().unwrap());
    let salt_hash: [u8; 32] = slice[32..64].try_into().unwrap();
    let model_digest: [u8; 32] = slice[64..96].try_into().unwrap();
    let payload_blake3: [u8; 32] = slice[96..128].try_into().unwrap();
    let raw_bytes_u64 = u64::from_le_bytes(slice[128..136].try_into().unwrap());
    let raw_bytes = usize::try_from(raw_bytes_u64)
        .map_err(|_| ArenaError::CorruptManifest("raw_bytes overflows usize".into()))?;
    let compressed_bytes = u64::from_le_bytes(slice[136..144].try_into().unwrap());
    let codec = u8_to_codec(slice[144])
        .ok_or_else(|| ArenaError::CorruptManifest(format!("invalid codec id {}", slice[144])))?;
    let channel = u8_to_channel(slice[145])
        .ok_or_else(|| ArenaError::CorruptManifest(format!("invalid channel id {}", slice[145])))?;
    Ok(DiskEntryRecord {
        key,
        salt_hash,
        model_digest,
        payload_blake3,
        raw_bytes,
        compressed_bytes,
        codec,
        channel,
    })
}

fn encode_snapshot(recs: &[DiskEntryRecord]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 8 + recs.len() * ENTRY_BIN_LEN + 32);
    out.extend_from_slice(SNAPSHOT_MAGIC);
    out.extend_from_slice(&(recs.len() as u64).to_le_bytes());
    for rec in recs {
        encode_entry_bin(&mut out, rec);
    }
    let digest = blake3::hash(&out);
    out.extend_from_slice(digest.as_bytes());
    out
}

fn parse_snapshot(raw: &[u8]) -> Result<Vec<DiskEntryRecord>, ArenaError> {
    if raw.len() < 8 + 8 + 32 {
        return Err(ArenaError::CorruptManifest("snapshot too short".into()));
    }
    if &raw[0..8] != SNAPSHOT_MAGIC {
        return Err(ArenaError::CorruptManifest("invalid snapshot magic".into()));
    }
    let body_end = raw.len() - 32;
    let expected_hash = blake3::hash(&raw[..body_end]);
    if expected_hash.as_bytes() != &raw[body_end..] {
        return Err(ArenaError::CorruptManifest(
            "snapshot BLAKE3 checksum mismatch".into(),
        ));
    }
    let count = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
    let expected_len = count
        .checked_mul(ENTRY_BIN_LEN)
        .and_then(|n| n.checked_add(16 + 32))
        .ok_or_else(|| ArenaError::CorruptManifest("snapshot entry count overflow".into()))?;
    if raw.len() != expected_len {
        return Err(ArenaError::CorruptManifest(format!(
            "snapshot byte length {} != expected {expected_len}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(count);
    let mut off = 16;
    for _ in 0..count {
        out.push(decode_entry_bin(&raw[off..off + ENTRY_BIN_LEN])?);
        off += ENTRY_BIN_LEN;
    }
    Ok(out)
}

fn encode_wal_op(op: &WalOp) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 1 + ENTRY_BIN_LEN + 32);
    out.extend_from_slice(WAL_MAGIC);
    match op {
        WalOp::Put(rec) => {
            out.push(WAL_OP_PUT);
            encode_entry_bin(&mut out, rec);
        }
        WalOp::Del(key) => {
            out.push(WAL_OP_DEL);
            out.extend_from_slice(&key.0);
        }
    }
    let digest = blake3::hash(&out);
    out.extend_from_slice(digest.as_bytes());
    out
}

fn parse_wal(raw: &[u8]) -> Result<Vec<WalOp>, ArenaError> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < raw.len() {
        let rem = raw.len() - off;
        // Zero-filled tail at EOF from unsynced Put records whose file length persisted across
        // power loss without data blocks: stop replay cleanly at the valid synced prefix.
        // Any non-zero byte later in the file (which could be a synced Del) fails closed below.
        if raw[off..].iter().all(|&b| b == 0) {
            break;
        }
        if rem < 5 {
            // Partial trailing record at EOF from a mid-write crash: stop cleanly.
            break;
        }
        if &raw[off..off + 4] != WAL_MAGIC {
            return Err(ArenaError::CorruptManifest(format!(
                "corrupt WAL magic at offset {off}"
            )));
        }
        let op_byte = raw[off + 4];
        let payload_len = match op_byte {
            WAL_OP_PUT => ENTRY_BIN_LEN,
            WAL_OP_DEL => 32,
            other => {
                return Err(ArenaError::CorruptManifest(format!(
                    "invalid WAL op {other} at offset {off}"
                )));
            }
        };
        let rec_len = 4 + 1 + payload_len + 32;
        if rem < rec_len {
            // Incomplete trailing WAL record at EOF from crash: stop replay cleanly.
            break;
        }
        let body_end = off + 4 + 1 + payload_len;
        let expected_hash = blake3::hash(&raw[off..body_end]);
        if expected_hash.as_bytes() != &raw[body_end..off + rec_len] {
            // Tolerate a torn final written record at EOF (or followed solely by a zero-filled
            // unsynced tail). Fail closed if any non-zero bytes follow (never skip a synced Del).
            if raw[off + rec_len..].iter().all(|&b| b == 0) {
                break;
            }
            return Err(ArenaError::CorruptManifest(format!(
                "WAL checksum mismatch at offset {off}"
            )));
        }
        match op_byte {
            WAL_OP_PUT => {
                let rec = decode_entry_bin(&raw[off + 5..body_end])?;
                out.push(WalOp::Put(rec));
            }
            WAL_OP_DEL => {
                let key = ChunkKey(raw[off + 5..body_end].try_into().unwrap());
                out.push(WalOp::Del(key));
            }
            _ => unreachable!(),
        }
        off += rec_len;
    }
    Ok(out)
}

fn read_bounded_nofollow(path: &Path, max_bytes: u64) -> io::Result<Vec<u8>> {
    let file = open_nofollow_read(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is not a regular file", path.display()),
        ));
    }
    if meta.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} size {} exceeds limit {max_bytes}",
                path.display(),
                meta.len()
            ),
        ));
    }
    let fd = file.as_raw_fd();
    let mut raw = Vec::with_capacity(meta.len() as usize);
    file.take(max_bytes + 1).read_to_end(&mut raw)?;
    fadvise_dontneed(fd);
    if raw.len() as u64 > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} grew past limit {max_bytes} during read", path.display()),
        ));
    }
    Ok(raw)
}

fn ensure_secure_l2_dir(dir: &Path) -> io::Result<()> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "l2_dir {} must be a real directory, not a symlink",
                        dir.display()
                    ),
                ));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::create_dir_all(dir)?;
        }
        Err(e) => return Err(e),
    }
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    Ok(())
}

fn open_nofollow_read(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
}

fn open_exclusive_tmp(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY)
        .open(dir)?;
    f.sync_all()
}

fn parse_hex32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 || !hex.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (idx, pair) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let s = std::str::from_utf8(pair).ok()?;
        out[idx] = u8::from_str_radix(s, 16).ok()?;
    }
    Some(out)
}

fn fadvise_dontneed(fd: i32) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = fd;
}

fn kick_async_writeback(fd: i32) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::sync_file_range(fd, 0, 0, libc::SYNC_FILE_RANGE_WRITE);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = fd;
}

/// Reads current process resident set size (RSS) in bytes from `/proc/self/statm` on Linux.
pub fn read_process_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let Ok(raw) = fs::read_to_string("/proc/self/statm") else {
            return 0;
        };
        let Some(rss_pages) = raw
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u64>().ok())
        else {
            return 0;
        };
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_size <= 0 {
            return 0;
        }
        rss_pages.saturating_mul(page_size as u64)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

fn median(samples: &[u64]) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut s = samples.to_vec();
    s.sort_unstable();
    s[s.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_l2_dir(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "shardiokv_arena_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    fn make_chunk(seed: u8, len: usize) -> EncodedChunk {
        EncodedChunk {
            codec: CodecId::TurboQuant35,
            channel: ChannelKind::AttentionKv,
            raw_bytes: len * 4,
            payload: vec![seed; len],
        }
    }

    #[test]
    fn durable_l2_requires_l2_dir_and_respects_zero_retention() {
        let err = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 4096,
            per_salt_quota_bytes: None,
            l2_dir: None,
            l2_max_bytes: None,
            l2_durable: true,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .err()
        .expect("must fail without l2_dir");
        assert!(matches!(err, ArenaError::DurableRequiresL2Dir));

        let dir = temp_l2_dir("zero_ret");
        let err2 = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 4096,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: None,
            l2_durable: true,
            retention: RetentionMode::Zero,
            max_ttl: None,
        })
        .err()
        .expect("must fail on zero retention");
        assert!(matches!(err2, ArenaError::ZeroRetentionForbidden));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn durable_l2_fails_closed_on_corrupt_snapshot_and_rejects_symlinks() {
        let dir = temp_l2_dir("corrupt_symlink");
        fs::create_dir_all(&dir).unwrap();
        let skv = dir.join(format!("{}.skv", ChunkKey([0x44; 32]).to_hex()));
        fs::write(&skv, b"precious-data").unwrap();
        fs::write(
            dir.join(SNAPSHOT_FILENAME),
            b"NOT_A_VALID_SNAPSHOT_FILE_PAYLOAD_DATA",
        )
        .unwrap();

        // Corrupt snapshot MUST return an explicit error and NOT silently delete `.skv` files!
        let err = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 4096,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: None,
            l2_durable: true,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .err()
        .expect("corrupt snapshot must fail closed");
        assert!(matches!(err, ArenaError::CorruptManifest(_)));
        assert!(
            skv.exists(),
            "existing .skv data must not be wiped on corrupt snapshot"
        );

        // Symlink as l2_dir must be rejected.
        let link = temp_l2_dir("symlink_l2_dir");
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        let err_link = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 4096,
            per_salt_quota_bytes: None,
            l2_dir: Some(link.clone()),
            l2_max_bytes: None,
            l2_durable: true,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .err()
        .expect("symlink l2_dir must fail");
        assert!(matches!(err_link, ArenaError::Io(_)));

        let _ = fs::remove_file(&link);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn durable_l2_wal_replay_entry_cap_eviction_and_stale_corruption_guard() {
        let dir = temp_l2_dir("wal_and_cap");
        let k1 = ChunkKey([1u8; 32]);
        let k2 = ChunkKey([2u8; 32]);
        let k3 = ChunkKey([3u8; 32]);
        let k4 = ChunkKey([4u8; 32]);
        let md = [7u8; 32];

        // Cap L2 at 2 entries: spilling 3 entries must LRU-evict k1 cleanly instead of failing!
        {
            let mut arena = KvArena::with_max_l2_entries(
                ArenaConfig {
                    l1_capacity_bytes: 1024,
                    per_salt_quota_bytes: None,
                    l2_dir: Some(dir.clone()),
                    l2_max_bytes: None,
                    l2_durable: true,
                    retention: RetentionMode::Standard,
                    max_ttl: None,
                },
                2,
            )
            .unwrap();
            arena.insert(k1, b"s", md, make_chunk(0x11, 1024)).unwrap();
            arena.insert(k2, b"s", md, make_chunk(0x22, 1024)).unwrap(); // spills k1 -> WAL
            arena.insert(k3, b"s", md, make_chunk(0x33, 1024)).unwrap(); // spills k2 -> WAL
            arena.insert(k4, b"s", md, make_chunk(0x44, 1024)).unwrap(); // spills k3, evicts k1!
            assert!(!arena.contains(&k1));
            assert!(arena.contains(&k2));
            assert!(arena.contains(&k3));
            assert!(arena.contains(&k4));
            // Drop WITHOUT graceful flush: WAL alone must recover k2 & k3 on crash!
        }

        // Append a truncated/torn trailing WAL record at EOF to simulate crash mid-append.
        let wal_path = dir.join(WAL_FILENAME);
        assert!(wal_path.is_file());
        {
            let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
            f.write_all(b"SKVW\x01partial").unwrap();
        }

        let mut recovered = KvArena::with_max_l2_entries(
            ArenaConfig {
                l1_capacity_bytes: 2048,
                per_salt_quota_bytes: None,
                l2_dir: Some(dir.clone()),
                l2_max_bytes: None,
                l2_durable: true,
                retention: RetentionMode::Standard,
                max_ttl: None,
            },
            4,
        )
        .unwrap();
        assert_eq!(recovered.metrics().l2_durable_recovered_chunks, 2);
        assert!(!recovered.contains(&k1));
        assert!(recovered.contains(&k2));
        assert!(recovered.contains(&k3));

        // Stale corruption verdict guard: overwrite k2 with fresh L1 chunk, then deliver a stale
        // L2 corruption callback with the old blake3 -> new valid k2 MUST NOT be evicted!
        let old_hash = *blake3::hash(&vec![0x22u8; 1024]).as_bytes();
        recovered
            .insert(k2, b"s", md, make_chunk(0x99, 1024))
            .unwrap();
        recovered.complete_l2_read(&k2, old_hash, false, true);
        assert!(recovered.contains(&k2));
        assert_eq!(
            recovered.get(&k2).unwrap().unwrap().payload,
            vec![0x99; 1024]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn durable_l2_survives_restart_with_integrity_and_orphan_sweep() {
        let dir = temp_l2_dir("durable_restart");
        let k1 = ChunkKey([1u8; 32]);
        let k2 = ChunkKey([2u8; 32]);
        let k3 = ChunkKey([3u8; 32]);
        let md = [7u8; 32];

        {
            let mut arena = KvArena::new(ArenaConfig {
                l1_capacity_bytes: 2048,
                per_salt_quota_bytes: None,
                l2_dir: Some(dir.clone()),
                l2_max_bytes: Some(8192),
                l2_durable: true,
                retention: RetentionMode::Standard,
                max_ttl: None,
            })
            .unwrap();
            arena
                .insert(k1, b"tenant-a", md, make_chunk(0x11, 1024))
                .unwrap();
            arena
                .insert(k2, b"tenant-a", md, make_chunk(0x22, 1024))
                .unwrap();
            arena
                .insert(k3, b"tenant-b", md, make_chunk(0x33, 1024))
                .unwrap();
            let flushed = arena.flush_l1_to_l2().unwrap();
            assert_eq!(flushed, 2);
        }

        let orphan = dir.join(format!("{}.skv", ChunkKey([0x99u8; 32]).to_hex()));
        let tmp_file = dir.join("aborted.skv.tmp");
        fs::write(&orphan, b"orphan").unwrap();
        fs::write(&tmp_file, b"partial").unwrap();

        let mut arena2 = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 2048,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: Some(8192),
            l2_durable: true,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .unwrap();
        assert!(!orphan.exists());
        assert!(!tmp_file.exists());
        assert_eq!(arena2.metrics().l2_durable_recovered_chunks, 3);
        assert!(arena2.contains(&k1));
        assert!(arena2.contains(&k2));
        assert!(arena2.contains(&k3));
        assert_eq!(arena2.get(&k1).unwrap().unwrap().payload, vec![0x11; 1024]);
        assert_eq!(arena2.get(&k3).unwrap().unwrap().payload, vec![0x33; 1024]);

        // Corrupt k2 on disk (bit flip, same file size): read detects BLAKE3 mismatch and evicts.
        let k2_path = dir.join(format!("{}.skv", k2.to_hex()));
        let mut corrupted = vec![0x22u8; 1024];
        corrupted[512] ^= 0xff;
        fs::write(&k2_path, &corrupted).unwrap();
        assert!(arena2.get(&k2).unwrap().is_none());
        assert!(!arena2.contains(&k2));
        assert!(!k2_path.exists());

        // Purge tenant-a (k1) and restart: only k3 (tenant-b) survives.
        let (removed, _) = arena2
            .purge(&PurgeScope::Salt(b"tenant-a".to_vec()))
            .unwrap();
        assert_eq!(removed, 1);
        drop(arena2);

        let arena3 = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 2048,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: Some(8192),
            l2_durable: true,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .unwrap();
        assert_eq!(arena3.metrics().l2_durable_recovered_chunks, 1);
        assert!(!arena3.contains(&k1));
        assert!(!arena3.contains(&k2));
        assert!(arena3.contains(&k3));

        // Non-durable restart sweeps all L2 files, snapshot, and WAL.
        drop(arena3);
        let arena4 = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 2048,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: Some(8192),
            l2_durable: false,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .unwrap();
        assert_eq!(arena4.metrics().l2_durable_recovered_chunks, 0);
        assert!(!arena4.contains(&k3));
        assert!(!dir.join(SNAPSHOT_FILENAME).exists());
        assert!(!dir.join(WAL_FILENAME).exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn persistent_unlink_error_terminates_cleanly_and_preserves_tracking() {
        // Running as root ignores chmod 0500; skip only if running as uid 0.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let dir = temp_l2_dir("unlink_err");
        let k1 = ChunkKey([0x10; 32]);
        let k2 = ChunkKey([0x20; 32]);
        let k3 = ChunkKey([0x30; 32]);
        let md = [5u8; 32];

        let mut arena = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 1024,
            per_salt_quota_bytes: Some(2048),
            l2_dir: Some(dir.clone()),
            l2_max_bytes: None,
            l2_durable: false,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .unwrap();
        // k1 spills to L2 when k2 enters L1 (salt_used = 2048 == quota).
        arena.insert(k1, b"s1", md, make_chunk(0x11, 1024)).unwrap();
        arena.insert(k2, b"s1", md, make_chunk(0x22, 1024)).unwrap();

        // Make l2_dir read-only so unlinking k1.skv fails persistently with EACCES.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o500)).unwrap();

        // Quota eviction of k1 MUST return Err immediately (no infinite loop!) and keep k1 tracked.
        let err_quota = arena.insert(k3, b"s1", md, make_chunk(0x33, 1024));
        assert!(matches!(err_quota, Err(ArenaError::Io(_))));
        assert!(arena.contains(&k1));

        // Overwrite of k1 MUST also return Err immediately and keep k1 tracked without double-counting.
        let err_overwrite = arena.insert(k1, b"s1", md, make_chunk(0x44, 1024));
        assert!(matches!(err_overwrite, Err(ArenaError::Io(_))));
        assert!(arena.contains(&k1));
        assert_eq!(arena.metrics().l2_used_bytes, 1024);

        // Restore write permission -> retry purge succeeds and removes k1 from disk & memory!
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        let (removed, _) = arena.purge(&PurgeScope::Salt(b"s1".to_vec())).unwrap();
        assert_eq!(removed, 2);
        assert!(!arena.contains(&k1));
        assert!(!dir.join(format!("{}.skv", k1.to_hex())).exists());

        // Also verify durable recovery terminates cleanly (no infinite loop) when per-salt quota
        // eviction hits a persistent unlink error on a read-only L2 directory.
        let dir2 = temp_l2_dir("unlink_err_recover");
        {
            let mut dur = KvArena::new(ArenaConfig {
                l1_capacity_bytes: 1024,
                per_salt_quota_bytes: Some(4096),
                l2_dir: Some(dir2.clone()),
                l2_max_bytes: None,
                l2_durable: true,
                retention: RetentionMode::Standard,
                max_ttl: None,
            })
            .unwrap();
            dur.insert(k1, b"s1", md, make_chunk(0x11, 1024)).unwrap();
            dur.insert(k2, b"s1", md, make_chunk(0x22, 1024)).unwrap();
            dur.flush_l1_to_l2().unwrap();
        }
        let mut rec_arena = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 1024,
            per_salt_quota_bytes: Some(1024),
            l2_dir: None,
            l2_max_bytes: None,
            l2_durable: false,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .unwrap();
        rec_arena.cfg.l2_dir = Some(dir2.clone());
        rec_arena.cfg.l2_durable = true;
        fs::set_permissions(&dir2, fs::Permissions::from_mode(0o500)).unwrap();
        let err_recover = rec_arena.recover_durable_l2(&dir2);
        assert!(matches!(err_recover, Err(ArenaError::Io(_))));
        fs::set_permissions(&dir2, fs::Permissions::from_mode(0o700)).unwrap();

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir2);
    }

    #[test]
    fn nvme_spill_counters_rss_metric_and_pinned_lease_pruning() {
        let dir = temp_l2_dir("nvme_counters_rss");
        let md = [7u8; 32];
        let mut arena = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 1024,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: Some(8192),
            l2_durable: false,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .unwrap();

        // Insert 4 chunks into a 1 KiB L1 -> 3 spill to ephemeral L2 NVMe without fsync storms.
        let keys: Vec<ChunkKey> = (0u8..4).map(|i| ChunkKey([i + 1; 32])).collect();
        for (i, &k) in keys.iter().enumerate() {
            arena
                .insert(k, b"tenant-nvme", md, make_chunk(0x40 + i as u8, 1024))
                .unwrap();
        }
        let m1 = arena.metrics();
        assert_eq!(m1.l1_used_bytes, 1024);
        assert_eq!(m1.l2_used_bytes, 3072);
        assert_eq!(m1.l2_spills_total, 3);
        assert_eq!(m1.l2_reads_total, 0);
        #[cfg(target_os = "linux")]
        assert!(m1.process_rss_bytes > 0);

        // Read all 3 spilled chunks back from L2 -> increments l2_reads_total to 3.
        for &k in &keys[0..3] {
            let got = arena.get(&k).unwrap().expect("spilled chunk readable");
            assert_eq!(got.payload.len(), 1024);
        }
        let m2 = arena.metrics();
        assert_eq!(m2.l2_reads_total, 3);
        assert_eq!(m2.lookup_hits, 3);

        // Verify expired pinned_until leases are pruned once map exceeds 1024 entries
        // and the throttle window has elapsed.
        let past = Instant::now() - Duration::from_secs(60);
        arena.last_pin_prune = past;
        for i in 0u32..1100 {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            arena.pinned_until.insert(ChunkKey(raw), past);
        }
        assert!(arena.pinned_until.len() > 1024);
        assert!(arena.contains_and_pin(&keys[3]));
        assert_eq!(arena.pinned_until.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_recovers_valid_prefix_before_zero_tail_but_rejects_mid_wal_corruption() {
        let dir = temp_l2_dir("wal_zero_tail");
        let md = [9u8; 32];
        let keys: Vec<ChunkKey> = (0u8..5).map(|i| ChunkKey([0x70 + i; 32])).collect();
        {
            let mut arena = KvArena::new(ArenaConfig {
                l1_capacity_bytes: 1024,
                per_salt_quota_bytes: None,
                l2_dir: Some(dir.clone()),
                l2_max_bytes: None,
                l2_durable: true,
                retention: RetentionMode::Standard,
                max_ttl: None,
            })
            .unwrap();
            // 5 inserts with 1 KiB L1 -> 4 WAL Put records written on disk (keys[0..4]).
            for (i, &k) in keys.iter().enumerate() {
                arena
                    .insert(k, b"tenant-wal", md, make_chunk(0x10 + i as u8, 1024))
                    .unwrap();
            }
            // Drop without flush_l1_to_l2 to simulate sudden crash with WAL present.
        }

        let wal_path = dir.join(WAL_FILENAME);
        let orig_wal = fs::read(&wal_path).unwrap();
        let put_rec_len = 4 + 1 + ENTRY_BIN_LEN + 32;
        assert_eq!(orig_wal.len(), 4 * put_rec_len);

        // 1. Simulate power loss zero-filling the last 2 unsynced Put records -> recovers prefix (keys[0..2]).
        let mut zeroed_tail = orig_wal.clone();
        for b in &mut zeroed_tail[2 * put_rec_len..] {
            *b = 0;
        }
        fs::write(&wal_path, &zeroed_tail).unwrap();
        let rec = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 1024,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: None,
            l2_durable: true,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .unwrap();
        assert!(rec.contains(&keys[0]));
        assert!(rec.contains(&keys[1]));
        assert!(!rec.contains(&keys[2]));
        assert!(!rec.contains(&keys[3]));

        // 2. Simulate corruption in record 1 BEFORE a trailing valid record (e.g. a synced Del) ->
        // MUST fail closed with CorruptManifest, never silently skipping past a Del!
        let mut mid_corrupt = orig_wal.clone();
        let del_bytes = encode_wal_op(&WalOp::Del(keys[0]));
        mid_corrupt.extend_from_slice(&del_bytes);
        mid_corrupt[put_rec_len + 10] ^= 0xFF;
        assert!(matches!(
            parse_wal(&mid_corrupt),
            Err(ArenaError::CorruptManifest(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lru_queue_operations_and_lazy_blake3_on_spill() {
        let mut q = LruQueue::new();
        let k1 = ChunkKey([1u8; 32]);
        let k2 = ChunkKey([2u8; 32]);
        let k3 = ChunkKey([3u8; 32]);
        let k4 = ChunkKey([4u8; 32]);
        q.push_back(k1);
        q.push_back(k2);
        q.push_back(k3);
        // Touch head -> moves to tail
        q.touch(&k1);
        assert_eq!(q.iter().copied().collect::<Vec<_>>(), vec![k2, k3, k1]);
        // Remove middle -> preserves order & reuses freed slot
        assert!(q.remove(&k3));
        assert!(!q.remove(&k3));
        q.push_back(k4);
        assert_eq!(q.iter().copied().collect::<Vec<_>>(), vec![k2, k1, k4]);
        assert_eq!(q.pop_front(), Some(k2));
        assert_eq!(q.pop_back(), Some(k4));
        assert_eq!(q.pop_front(), Some(k1));
        assert_eq!(q.pop_front(), None);
        assert_eq!(q.len(), 0);

        // Verify L1 insert defers BLAKE3 until L2 spill, then populates exact digest.
        let dir = temp_l2_dir("lazy_blake3");
        let mut arena = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 1024,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: None,
            l2_durable: false,
            retention: RetentionMode::Standard,
            max_ttl: None,
        })
        .unwrap();
        let c1 = make_chunk(0x41, 1024);
        let expected_h = *blake3::hash(&c1.payload).as_bytes();
        arena.insert(k1, b"s", [0u8; 32], c1).unwrap();
        assert_eq!(arena.entries.get(&k1).unwrap().payload_blake3, None);
        // Inserting k2 spills k1 to L2 and computes k1's BLAKE3 digest.
        arena
            .insert(k2, b"s", [0u8; 32], make_chunk(0x42, 1024))
            .unwrap();
        assert_eq!(
            arena.entries.get(&k1).unwrap().payload_blake3,
            Some(expected_h)
        );
        assert_eq!(arena.get(&k1).unwrap().unwrap().payload, vec![0x41; 1024]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn memory_only_arena_forbids_l2_empty_salt_and_enforces_ttl() {
        // L2 dir / durable / max_bytes all forbidden under MemoryOnly.
        let dir = temp_l2_dir("memonly_refused");
        assert!(matches!(
            KvArena::new(ArenaConfig {
                l1_capacity_bytes: 4096,
                per_salt_quota_bytes: None,
                l2_dir: Some(dir.clone()),
                l2_max_bytes: None,
                l2_durable: false,
                retention: RetentionMode::MemoryOnly,
                max_ttl: Some(Duration::from_secs(60)),
            }),
            Err(ArenaError::MemoryOnlyForbidsL2)
        ));
        assert!(matches!(
            KvArena::new(ArenaConfig {
                l1_capacity_bytes: 4096,
                per_salt_quota_bytes: None,
                l2_dir: None,
                l2_max_bytes: Some(1024),
                l2_durable: false,
                retention: RetentionMode::MemoryOnly,
                max_ttl: Some(Duration::from_secs(60)),
            }),
            Err(ArenaError::MemoryOnlyForbidsL2)
        ));
        assert!(matches!(
            KvArena::new(ArenaConfig {
                l1_capacity_bytes: 4096,
                per_salt_quota_bytes: None,
                l2_dir: None,
                l2_max_bytes: None,
                l2_durable: true,
                retention: RetentionMode::MemoryOnly,
                max_ttl: Some(Duration::from_secs(60)),
            }),
            Err(ArenaError::MemoryOnlyForbidsL2)
        ));
        let _ = fs::remove_dir_all(&dir);

        // Zero TTL is invalid.
        assert!(matches!(
            KvArena::new(ArenaConfig {
                l1_capacity_bytes: 4096,
                per_salt_quota_bytes: None,
                l2_dir: None,
                l2_max_bytes: None,
                l2_durable: false,
                retention: RetentionMode::MemoryOnly,
                max_ttl: Some(Duration::ZERO),
            }),
            Err(ArenaError::InvalidMaxTtl)
        ));

        // Short TTL enforces non-empty salt and expires automatically.
        let mut arena = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 4096,
            per_salt_quota_bytes: None,
            l2_dir: None,
            l2_max_bytes: None,
            l2_durable: false,
            retention: RetentionMode::MemoryOnly,
            max_ttl: Some(Duration::from_millis(40)),
        })
        .unwrap();

        let k_empty = ChunkKey([1u8; 32]);
        assert!(matches!(
            arena.insert(k_empty, b"", [0u8; 32], make_chunk(0x11, 256)),
            Err(ArenaError::EmptySaltForbidden)
        ));

        let k_a = ChunkKey([2u8; 32]);
        arena
            .insert(k_a, b"tenant-a", [0u8; 32], make_chunk(0x22, 256))
            .unwrap();
        assert!(arena.contains_and_pin(&k_a));
        assert_eq!(arena.get(&k_a).unwrap().unwrap().payload, vec![0x22; 256]);

        std::thread::sleep(Duration::from_millis(60));
        assert!(!arena.contains(&k_a));
        assert!(!arena.contains_and_pin(&k_a));
        assert!(arena.get(&k_a).unwrap().is_none());
        assert_eq!(arena.metrics().l1_used_bytes, 0);

        // Explicit sweep also evicts expired entries.
        let k_b = ChunkKey([3u8; 32]);
        arena
            .insert(k_b, b"tenant-b", [0u8; 32], make_chunk(0x33, 256))
            .unwrap();
        std::thread::sleep(Duration::from_millis(60));
        let (removed, freed) = arena.evict_expired();
        assert_eq!(removed, 1);
        assert_eq!(freed, 256);
        assert_eq!(arena.metrics().l1_used_bytes, 0);
    }

    #[test]
    fn zeroize_slice_scrubs_every_byte() {
        let mut buf = vec![0xABu8; 4096];
        zeroize_slice(&mut buf);
        assert!(buf.iter().all(|&b| b == 0));
    }
}
