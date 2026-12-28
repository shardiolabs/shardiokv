//! L1 compressed DRAM arena + optional L2 NVMe Direct-I/O store with synchronous hard
//! per-salt quotas, true LRU eviction, short read-lease pinning between `BatchExists`
//! and `StartLoad`, atomic temp-file + `rename` L2 spills, optional durable L2 manifest
//! persistence (`--l2-durable`), and `retention: zero` enforcement.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use shardiokv_core::{
    ChannelKind, ChunkKey, CodecId, Digest32, EncodedChunk, PurgeScope, RetentionMode,
    ShardioKvMetrics,
};
use thiserror::Error;

/// Short lease preventing an L1 chunk matched by `BatchExists` from being evicted before the
/// matching `StartLoad` arrives from the GPU worker.
const EXISTS_PIN_LEASE: Duration = Duration::from_secs(5);
const MANIFEST_FILENAME: &str = "manifest.v1.json";
const MANIFEST_SCHEMA_VERSION: u32 = 1;
/// Hard upper bound on durable L2 manifest file size (32 MiB).
const MAX_MANIFEST_BYTES: u64 = 32 * 1024 * 1024;
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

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
    /// When true, L2 `.skv` files + an atomic `0600` `manifest.v1.json` survive daemon restarts
    /// and hot L1 chunks are flushed to L2 on graceful shutdown. Requires `l2_dir.is_some()`.
    pub l2_durable: bool,
    pub retention: RetentionMode,
}

#[derive(Debug, Error)]
pub enum ArenaError {
    #[error("retention: zero prohibits starting an external KV arena")]
    ZeroRetentionForbidden,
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

/// Lock-free L2 read descriptor returned by [`KvArena::plan_read`] so callers can read disk
/// files without holding the global daemon mutex.
#[derive(Debug, Clone)]
pub enum ReadPlan {
    L1 {
        chunk: EncodedChunk,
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
    payload_blake3: [u8; 32],
    /// `Some(bytes)` when resident in L1 DRAM; `None` when spilled to L2 NVMe.
    l1_payload: Option<Vec<u8>>,
    l2_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct L2Manifest {
    schema_version: u32,
    entries: Vec<L2ManifestEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct L2ManifestEntry {
    key_hex: String,
    salt_hash_hex: String,
    model_digest_hex: String,
    codec: CodecId,
    channel: ChannelKind,
    raw_bytes: usize,
    compressed_bytes: u64,
    payload_blake3_hex: String,
}

/// Thread-unsafe core arena (wrapped in a `Mutex` by the daemon server).
pub struct KvArena {
    cfg: ArenaConfig,
    entries: HashMap<ChunkKey, StoredEntry>,
    /// True LRU order of L1-resident keys (front = oldest, back = most recently used).
    l1_lru: VecDeque<ChunkKey>,
    /// FIFO/LRU order of L2-resident keys for bounded `--l2-max-mib` eviction.
    l2_lru: VecDeque<ChunkKey>,
    /// Short read-lease deadlines protecting recently probed chunks from eviction races.
    pinned_until: HashMap<ChunkKey, Instant>,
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
    encode_samples_us: Vec<u64>,
    decode_samples_us: Vec<u64>,
}

impl KvArena {
    pub fn new(cfg: ArenaConfig) -> Result<Self, ArenaError> {
        if cfg.retention == RetentionMode::Zero {
            return Err(ArenaError::ZeroRetentionForbidden);
        }
        if cfg.l2_durable && cfg.l2_dir.is_none() {
            return Err(ArenaError::DurableRequiresL2Dir);
        }
        let l2_dir_clone = cfg.l2_dir.clone();
        let l2_durable = cfg.l2_durable;

        if let Some(dir) = &l2_dir_clone {
            ensure_secure_l2_dir(dir)?;
            // Always sweep partial temp files left by an interrupted write.
            // Without `--l2-durable`, also sweep prior `.skv` and manifest files.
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
                        || name.starts_with("manifest.v1.json.tmp")
                        || (!l2_durable && (name.ends_with(".skv") || name == MANIFEST_FILENAME)))
                {
                    let _ = fs::remove_file(&path);
                }
            }
        }

        let mut arena = Self {
            cfg,
            entries: HashMap::new(),
            l1_lru: VecDeque::new(),
            l2_lru: VecDeque::new(),
            pinned_until: HashMap::new(),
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
            encode_samples_us: Vec::new(),
            decode_samples_us: Vec::new(),
        };

        if l2_durable && let Some(dir) = &l2_dir_clone {
            arena.recover_durable_l2(dir)?;
        }

        Ok(arena)
    }

    fn recover_durable_l2(&mut self, dir: &Path) -> Result<(), ArenaError> {
        let manifest_path = dir.join(MANIFEST_FILENAME);
        let parsed_manifest: Option<L2Manifest> = match open_nofollow_read(&manifest_path) {
            Ok(file) => {
                let meta = file.metadata()?;
                if !meta.file_type().is_file() {
                    return Err(ArenaError::CorruptManifest(
                        "manifest.v1.json is not a regular file".into(),
                    ));
                }
                if meta.len() > MAX_MANIFEST_BYTES {
                    return Err(ArenaError::CorruptManifest(format!(
                        "manifest.v1.json size {} exceeds limit {MAX_MANIFEST_BYTES}",
                        meta.len()
                    )));
                }
                let mut raw = Vec::with_capacity(meta.len() as usize);
                file.take(MAX_MANIFEST_BYTES + 1).read_to_end(&mut raw)?;
                if raw.len() as u64 > MAX_MANIFEST_BYTES {
                    return Err(ArenaError::CorruptManifest(
                        "manifest.v1.json grew past size limit during read".into(),
                    ));
                }
                let m: L2Manifest = serde_json::from_slice(&raw)
                    .map_err(|e| ArenaError::CorruptManifest(e.to_string()))?;
                if m.schema_version != MANIFEST_SCHEMA_VERSION {
                    return Err(ArenaError::CorruptManifest(format!(
                        "unsupported schema_version={} (expected {MANIFEST_SCHEMA_VERSION})",
                        m.schema_version
                    )));
                }
                Some(m)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(ArenaError::Io(e)),
        };

        let mut kept_keys: HashSet<ChunkKey> = HashSet::new();
        let mut dirty = false;

        if let Some(manifest) = parsed_manifest {
            // Phase 1: strictly validate the entire manifest (hex fields + global duplicate keys)
            // BEFORE performing any state mutation, quota eviction, or file deletion.
            let orig_len = manifest.entries.len();
            let mut seen_keys: HashSet<ChunkKey> = HashSet::with_capacity(orig_len);
            let mut validated = Vec::with_capacity(orig_len);
            for (idx, item) in manifest.entries.into_iter().enumerate() {
                let key_bytes = parse_hex32(&item.key_hex).ok_or_else(|| {
                    ArenaError::CorruptManifest(format!("entry {idx} has malformed key_hex"))
                })?;
                let salt_hash = parse_hex32(&item.salt_hash_hex).ok_or_else(|| {
                    ArenaError::CorruptManifest(format!("entry {idx} has malformed salt_hash_hex"))
                })?;
                let model_digest = parse_hex32(&item.model_digest_hex).ok_or_else(|| {
                    ArenaError::CorruptManifest(format!(
                        "entry {idx} has malformed model_digest_hex"
                    ))
                })?;
                let payload_blake3 = parse_hex32(&item.payload_blake3_hex).ok_or_else(|| {
                    ArenaError::CorruptManifest(format!(
                        "entry {idx} has malformed payload_blake3_hex"
                    ))
                })?;
                let key = ChunkKey(key_bytes);
                if !seen_keys.insert(key) {
                    return Err(ArenaError::CorruptManifest(format!(
                        "entry {idx} duplicates key {}",
                        key.to_hex()
                    )));
                }
                validated.push((key, salt_hash, model_digest, payload_blake3, item));
            }

            // Phase 2: mount validated entries whose on-disk regular `.skv` files match,
            // enforcing configured per-salt and L2 caps.
            for (key, salt_hash, model_digest, payload_blake3, item) in validated {
                // Only accept regular non-symlink `.skv` files whose size matches the manifest.
                let skv_path = dir.join(format!("{}.skv", key.to_hex()));
                let Ok(meta) = fs::symlink_metadata(&skv_path) else {
                    dirty = true;
                    continue;
                };
                if !meta.file_type().is_file() || meta.len() != item.compressed_bytes {
                    dirty = true;
                    continue;
                }

                // Enforce per-salt quota if tightened across restarts.
                if let Some(quota) = self.cfg.per_salt_quota_bytes {
                    if item.compressed_bytes > quota {
                        dirty = true;
                        continue;
                    }
                    while self.salt_used_bytes.get(&salt_hash).copied().unwrap_or(0)
                        + item.compressed_bytes
                        > quota
                    {
                        let Some(victim) = self.find_oldest_for_salt(salt_hash) else {
                            break;
                        };
                        self.remove_entry_inner(&victim, false);
                        kept_keys.remove(&victim);
                        dirty = true;
                    }
                }

                // Enforce L2 max cap if tightened across restarts.
                if let Some(l2_cap) = self.cfg.l2_max_bytes {
                    if item.compressed_bytes > l2_cap {
                        dirty = true;
                        continue;
                    }
                    while self.l2_used_bytes + item.compressed_bytes > l2_cap {
                        let Some(victim) = self.l2_lru.pop_front() else {
                            break;
                        };
                        self.remove_entry_inner(&victim, false);
                        kept_keys.remove(&victim);
                        dirty = true;
                    }
                }

                self.l2_used_bytes += item.compressed_bytes;
                self.raw_bytes_stored += item.raw_bytes as u64;
                self.compressed_bytes_stored += item.compressed_bytes;
                *self.salt_used_bytes.entry(salt_hash).or_insert(0) += item.compressed_bytes;
                self.entries.insert(
                    key,
                    StoredEntry {
                        salt_hash,
                        model_digest,
                        codec: item.codec,
                        channel: item.channel,
                        raw_bytes: item.raw_bytes,
                        compressed_bytes: item.compressed_bytes,
                        payload_blake3,
                        l1_payload: None,
                        l2_path: Some(skv_path),
                    },
                );
                self.l2_lru.push_back(key);
                kept_keys.insert(key);
            }
            if kept_keys.len() != orig_len {
                dirty = true;
            }
        }

        // Sweep any orphaned regular `.skv` files not referenced by the recovered manifest.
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
        if dirty && (!self.entries.is_empty() || manifest_path.exists()) {
            self.persist_manifest()?;
        }
        Ok(())
    }

    fn persist_manifest(&self) -> Result<(), ArenaError> {
        if !self.cfg.l2_durable {
            return Ok(());
        }
        let Some(dir) = &self.cfg.l2_dir else {
            return Ok(());
        };
        let mut entries = Vec::with_capacity(self.l2_lru.len());
        for key in &self.l2_lru {
            if let Some(e) = self.entries.get(key)
                && e.l2_path.is_some()
            {
                entries.push(L2ManifestEntry {
                    key_hex: key.to_hex(),
                    salt_hash_hex: bytes32_to_hex(&e.salt_hash),
                    model_digest_hex: bytes32_to_hex(&e.model_digest),
                    codec: e.codec,
                    channel: e.channel,
                    raw_bytes: e.raw_bytes,
                    compressed_bytes: e.compressed_bytes,
                    payload_blake3_hex: bytes32_to_hex(&e.payload_blake3),
                });
            }
        }
        let manifest = L2Manifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            entries,
        };
        let body = serde_json::to_vec(&manifest).map_err(io::Error::other)?;
        if body.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(ArenaError::Io(io::Error::other(format!(
                "durable L2 manifest size {} exceeds limit {MAX_MANIFEST_BYTES}",
                body.len()
            ))));
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = dir.join(format!("manifest.v1.json.tmp.{}.{seq}", std::process::id()));
        let final_path = dir.join(MANIFEST_FILENAME);
        let res = (|| -> io::Result<()> {
            let mut f = open_exclusive_tmp(&tmp_path)?;
            f.write_all(&body)?;
            f.sync_data()?;
            drop(f);
            fs::rename(&tmp_path, &final_path)?;
            sync_dir(dir)?;
            Ok(())
        })();
        if let Err(e) = res {
            let _ = fs::remove_file(&tmp_path);
            return Err(ArenaError::Io(e));
        }
        Ok(())
    }

    /// Flushes all L1-resident entries to durable L2 storage and writes the manifest atomically.
    /// Called on graceful daemon shutdown when `--l2-durable` is enabled.
    pub fn flush_l1_to_l2(&mut self) -> Result<usize, ArenaError> {
        if !self.cfg.l2_durable || self.cfg.l2_dir.is_none() {
            return Ok(0);
        }
        let l1_keys: Vec<ChunkKey> = self.l1_lru.drain(..).collect();
        let mut flushed = 0usize;
        for key in l1_keys {
            if self.spill_to_l2_inner(&key, false).is_ok() {
                flushed += 1;
            } else {
                self.remove_entry_inner(&key, false);
            }
        }
        self.persist_manifest()?;
        Ok(flushed)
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

    #[must_use]
    pub fn contains(&self, key: &ChunkKey) -> bool {
        self.entries.contains_key(key)
    }

    /// Checks membership and, on hit, refreshes true LRU order + pins the chunk for
    /// [`EXISTS_PIN_LEASE`] so concurrent saves cannot evict it before `StartLoad`.
    pub fn contains_and_pin(&mut self, key: &ChunkKey) -> bool {
        let Some(entry) = self.entries.get(key) else {
            return false;
        };
        let in_l1 = entry.l1_payload.is_some();
        if in_l1 {
            self.touch_l1(key);
        }
        self.pinned_until
            .insert(*key, Instant::now() + EXISTS_PIN_LEASE);
        true
    }

    /// Inserts a compressed chunk under synchronous hard salt quota + global L1 capacity bounds.
    pub fn insert(
        &mut self,
        key: ChunkKey,
        salt: &[u8],
        model_digest: [u8; 32],
        chunk: EncodedChunk,
    ) -> Result<(), ArenaError> {
        let comp_bytes = chunk.payload.len() as u64;
        if comp_bytes > self.cfg.l1_capacity_bytes {
            return Err(ArenaError::ExceedsCapacity {
                chunk_bytes: comp_bytes,
                capacity_bytes: self.cfg.l1_capacity_bytes,
            });
        }
        let salt_hash = *blake3::hash(salt).as_bytes();
        let payload_blake3 = *blake3::hash(&chunk.payload).as_bytes();
        let mut l2_modified = false;

        if let Some(quota) = self.cfg.per_salt_quota_bytes {
            if comp_bytes > quota {
                self.quota_rejections_total += 1;
                return Err(ArenaError::QuotaExceeded {
                    chunk_bytes: comp_bytes,
                    quota_bytes: quota,
                });
            }
            // Synchronously evict oldest entries belonging to this salt until under hard quota
            while self.salt_used_bytes.get(&salt_hash).copied().unwrap_or(0) + comp_bytes > quota {
                let Some(victim) = self.find_oldest_for_salt(salt_hash) else {
                    self.quota_rejections_total += 1;
                    return Err(ArenaError::QuotaExceeded {
                        chunk_bytes: comp_bytes,
                        quota_bytes: quota,
                    });
                };
                if let Some(removed) = self.remove_entry_inner(&victim, false)
                    && removed.l2_path.is_some()
                {
                    l2_modified = true;
                }
                self.evictions_total += 1;
            }
        }

        // Overwriting an existing key replaces it cleanly
        if self.entries.contains_key(&key)
            && let Some(removed) = self.remove_entry_inner(&key, false)
            && removed.l2_path.is_some()
        {
            l2_modified = true;
        }

        // Make room in global L1 capacity (spill to L2 NVMe if configured, else evict),
        // respecting active `BatchExists -> StartLoad` read leases where possible.
        let now = Instant::now();
        while self.l1_used_bytes + comp_bytes > self.cfg.l1_capacity_bytes {
            let Some(oldest) = self.pop_l1_eviction_victim(now) else {
                break;
            };
            if self.cfg.l2_dir.is_some() {
                if let Err(e) = self.spill_to_l2_inner(&oldest, false) {
                    // On disk full (`ENOSPC`) or L2 I/O failure, fall back to clean L1 eviction
                    // so we never leave a ghost entry without a payload.
                    let _ = e;
                    self.remove_entry_inner(&oldest, false);
                    self.evictions_total += 1;
                } else {
                    l2_modified = true;
                }
            } else {
                self.remove_entry_inner(&oldest, false);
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
                payload_blake3,
                l1_payload: Some(chunk.payload),
                l2_path: None,
            },
        );
        self.l1_lru.push_back(key);
        if l2_modified {
            self.persist_manifest()?;
        }
        Ok(())
    }

    /// Prepares a lock-free read plan for `key` (returns cloned L1 bytes or an L2 path +
    /// BLAKE3 digest so disk I/O can run outside the daemon mutex).
    pub fn plan_read(&mut self, key: &ChunkKey) -> Option<ReadPlan> {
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
                chunk: EncodedChunk {
                    codec,
                    channel,
                    raw_bytes,
                    payload,
                },
                meta,
            })
        } else {
            l2_path.map(|path| ReadPlan::L2 {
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
    pub fn complete_l2_read(&mut self, key: &ChunkKey, ok: bool, evict_corrupt: bool) {
        if ok {
            self.lookup_hits += 1;
        } else {
            self.lookup_misses += 1;
            if evict_corrupt {
                self.remove_entry_inner(key, true);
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
            ReadPlan::L1 { chunk, meta } => Ok(Some((chunk, meta))),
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
                    self.complete_l2_read(&key, true, false);
                    Ok(Some((chunk, meta)))
                }
                Ok(None) => {
                    eprintln!(
                        "shardiokv: corrupt or missing L2 chunk {} detected on read; evicting",
                        key.to_hex()
                    );
                    self.complete_l2_read(&key, false, true);
                    Ok(None)
                }
                Err(e) => {
                    self.complete_l2_read(&key, false, false);
                    Err(ArenaError::Io(e))
                }
            },
        }
    }

    /// Synchronously purges all chunks matching `scope` from L1 and L2.
    pub fn purge(&mut self, scope: &PurgeScope) -> (u64, u64) {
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
        let mut l2_modified = false;
        for k in &targets {
            if let Some(e) = self.remove_entry_inner(k, false) {
                freed += e.compressed_bytes;
                if e.l2_path.is_some() {
                    l2_modified = true;
                }
            }
        }
        if l2_modified && let Err(e) = self.persist_manifest() {
            eprintln!("shardiokv: failed to persist durable L2 manifest after purge: {e}");
        }
        (targets.len() as u64, freed)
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
        }
    }

    fn touch_l1(&mut self, key: &ChunkKey) {
        if let Some(pos) = self.l1_lru.iter().position(|k| k == key) {
            self.l1_lru.remove(pos);
            self.l1_lru.push_back(*key);
        }
    }

    /// Pops the oldest unpinned L1 key (falling back to oldest overall if every entry is pinned).
    fn pop_l1_eviction_victim(&mut self, now: Instant) -> Option<ChunkKey> {
        let n = self.l1_lru.len();
        if n == 0 {
            return None;
        }
        // Clean expired pins lazily as we scan from front (oldest).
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
        // Every resident chunk is currently pinned; evict the oldest to preserve hard L1 cap.
        self.l1_lru.pop_front()
    }

    fn find_oldest_for_salt(&self, salt_hash: [u8; 32]) -> Option<ChunkKey> {
        for k in &self.l1_lru {
            if let Some(e) = self.entries.get(k)
                && e.salt_hash == salt_hash
            {
                return Some(*k);
            }
        }
        for k in &self.l2_lru {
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

    fn spill_to_l2_inner(&mut self, key: &ChunkKey, persist: bool) -> Result<(), ArenaError> {
        let Some(dir) = self.cfg.l2_dir.clone() else {
            return Ok(());
        };
        let Some((comp_bytes, payload)) = self.entries.get(key).and_then(|e| {
            e.l1_payload
                .as_ref()
                .map(|p| (e.compressed_bytes, p.clone()))
        }) else {
            return Ok(());
        };

        // Enforce optional L2 disk cap before writing the new file.
        if let Some(l2_cap) = self.cfg.l2_max_bytes {
            if comp_bytes > l2_cap {
                return Err(ArenaError::Io(io::Error::new(
                    io::ErrorKind::StorageFull,
                    "chunk exceeds l2_max_bytes",
                )));
            }
            while self.l2_used_bytes + comp_bytes > l2_cap {
                let Some(l2_victim) = self.l2_lru.pop_front() else {
                    break;
                };
                self.remove_entry_inner(&l2_victim, false);
                self.evictions_total += 1;
            }
        }

        // Write exclusively to a unique 0600 temp file (`O_EXCL | O_NOFOLLOW`), sync data,
        // atomically rename into place, and sync the parent directory.
        let hex = key.to_hex();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = dir.join(format!("{hex}.{}.{seq}.skv.tmp", std::process::id()));
        let final_path = dir.join(format!("{hex}.skv"));
        let write_res = (|| -> io::Result<()> {
            let mut file = open_exclusive_tmp(&tmp_path)?;
            file.write_all(&payload)?;
            file.sync_data()?;
            fadvise_dontneed(file.as_raw_fd());
            drop(file);
            fs::rename(&tmp_path, &final_path)?;
            if self.cfg.l2_durable {
                sync_dir(&dir)?;
            }
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(ArenaError::Io(e));
        }

        if let Some(entry) = self.entries.get_mut(key) {
            entry.l1_payload = None;
            entry.l2_path = Some(final_path);
        }
        self.l1_used_bytes = self.l1_used_bytes.saturating_sub(comp_bytes);
        self.l2_used_bytes += comp_bytes;
        self.l2_lru.push_back(*key);
        if persist {
            self.persist_manifest()?;
        }
        Ok(())
    }

    fn remove_entry_inner(&mut self, key: &ChunkKey, persist: bool) -> Option<StoredEntry> {
        let entry = self.entries.remove(key)?;
        self.l1_lru.retain(|k| k != key);
        self.l2_lru.retain(|k| k != key);
        self.pinned_until.remove(key);
        if entry.l1_payload.is_some() {
            self.l1_used_bytes = self.l1_used_bytes.saturating_sub(entry.compressed_bytes);
        }
        let had_l2 = entry.l2_path.is_some();
        if let Some(path) = &entry.l2_path {
            let _ = fs::remove_file(path);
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
        if persist
            && had_l2
            && let Err(e) = self.persist_manifest()
        {
            eprintln!("shardiokv: failed to persist durable L2 manifest after removal: {e}");
        }
        Some(entry)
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

fn bytes32_to_hex(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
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
        })
        .err()
        .expect("must fail on zero retention");
        assert!(matches!(err2, ArenaError::ZeroRetentionForbidden));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn durable_l2_fails_closed_on_corrupt_manifest_and_rejects_symlinks() {
        let dir = temp_l2_dir("corrupt_symlink");
        fs::create_dir_all(&dir).unwrap();
        let skv = dir.join(format!("{}.skv", ChunkKey([0x44; 32]).to_hex()));
        fs::write(&skv, b"precious-data").unwrap();
        fs::write(dir.join(MANIFEST_FILENAME), b"{not valid json").unwrap();

        // Corrupt manifest MUST return an explicit error and NOT silently delete `.skv` files!
        let err = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 4096,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: None,
            l2_durable: true,
            retention: RetentionMode::Standard,
        })
        .err()
        .expect("corrupt manifest must fail closed");
        assert!(matches!(err, ArenaError::CorruptManifest(_)));
        assert!(
            skv.exists(),
            "existing .skv data must not be wiped on corrupt manifest"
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
        })
        .err()
        .expect("symlink l2_dir must fail");
        assert!(matches!(err_link, ArenaError::Io(_)));

        let _ = fs::remove_file(&link);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn durable_l2_survives_restart_with_integrity_and_orphan_sweep() {
        let dir = temp_l2_dir("durable_restart");
        let k1 = ChunkKey([1u8; 32]);
        let k2 = ChunkKey([2u8; 32]);
        let k3 = ChunkKey([3u8; 32]);
        let md = [7u8; 32];

        // 1. Insert 3 chunks where L1 holds only 2 -> k1 spills to L2, k2 & k3 sit in L1.
        {
            let mut arena = KvArena::new(ArenaConfig {
                l1_capacity_bytes: 2048,
                per_salt_quota_bytes: None,
                l2_dir: Some(dir.clone()),
                l2_max_bytes: Some(8192),
                l2_durable: true,
                retention: RetentionMode::Standard,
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
            // Graceful shutdown flushes remaining L1 chunks (k2, k3) to L2 as well.
            let flushed = arena.flush_l1_to_l2().unwrap();
            assert_eq!(flushed, 2);
        }

        // Plant an orphan .skv file and a stale .skv.tmp file to verify startup cleanup.
        let orphan = dir.join(format!("{}.skv", ChunkKey([0x99u8; 32]).to_hex()));
        let tmp_file = dir.join("aborted.skv.tmp");
        fs::write(&orphan, b"orphan").unwrap();
        fs::write(&tmp_file, b"partial").unwrap();

        // 2. Restart durable arena: all 3 chunks recover, orphan & tmp swept.
        let mut arena2 = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 2048,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: Some(8192),
            l2_durable: true,
            retention: RetentionMode::Standard,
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

        // 3. Corrupt k2 on disk (bit flip, same file size): read detects BLAKE3 mismatch and evicts cleanly.
        let k2_path = dir.join(format!("{}.skv", k2.to_hex()));
        let mut corrupted = vec![0x22u8; 1024];
        corrupted[512] ^= 0xff;
        fs::write(&k2_path, &corrupted).unwrap();
        assert!(arena2.get(&k2).unwrap().is_none());
        assert!(!arena2.contains(&k2));
        assert!(!k2_path.exists());

        // 4. Purge tenant-a (k1) and restart: only k3 (tenant-b) survives.
        let (removed, _) = arena2.purge(&PurgeScope::Salt(b"tenant-a".to_vec()));
        assert_eq!(removed, 1);
        drop(arena2);

        let arena3 = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 2048,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: Some(8192),
            l2_durable: true,
            retention: RetentionMode::Standard,
        })
        .unwrap();
        assert_eq!(arena3.metrics().l2_durable_recovered_chunks, 1);
        assert!(!arena3.contains(&k1));
        assert!(!arena3.contains(&k2));
        assert!(arena3.contains(&k3));

        // 5. Non-durable restart sweeps all L2 files and manifest.
        drop(arena3);
        let arena4 = KvArena::new(ArenaConfig {
            l1_capacity_bytes: 2048,
            per_salt_quota_bytes: None,
            l2_dir: Some(dir.clone()),
            l2_max_bytes: Some(8192),
            l2_durable: false,
            retention: RetentionMode::Standard,
        })
        .unwrap();
        assert_eq!(arena4.metrics().l2_durable_recovered_chunks, 0);
        assert!(!arena4.contains(&k3));
        assert!(!dir.join(MANIFEST_FILENAME).exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
