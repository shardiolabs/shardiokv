//! L1 compressed DRAM arena + optional L2 NVMe Direct-I/O store with synchronous hard
//! per-salt quotas, true LRU eviction, short read-lease pinning between `BatchExists`
//! and `StartLoad`, atomic temp-file + `rename` L2 spills, and `retention: zero` enforcement.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use shardiokv_core::{
    ChannelKind, ChunkKey, CodecId, EncodedChunk, PurgeScope, RetentionMode, ShardioKvMetrics,
};
use thiserror::Error;

/// Short lease preventing an L1 chunk matched by `BatchExists` from being evicted before the
/// matching `StartLoad` arrives from the GPU worker.
const EXISTS_PIN_LEASE: Duration = Duration::from_secs(5);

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
    pub retention: RetentionMode,
}

#[derive(Debug, Error)]
pub enum ArenaError {
    #[error("retention: zero prohibits starting an external KV arena")]
    ZeroRetentionForbidden,
    #[error("chunk size {chunk_bytes} exceeds salt quota {quota_bytes}")]
    QuotaExceeded { chunk_bytes: u64, quota_bytes: u64 },
    #[error("chunk size {chunk_bytes} exceeds total L1 capacity {capacity_bytes}")]
    ExceedsCapacity {
        chunk_bytes: u64,
        capacity_bytes: u64,
    },
    #[error("L2 I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone)]
struct StoredEntry {
    salt_hash: [u8; 32],
    model_digest: [u8; 32],
    codec: CodecId,
    channel: ChannelKind,
    raw_bytes: usize,
    compressed_bytes: u64,
    /// `Some(bytes)` when resident in L1 DRAM; `None` when spilled to L2 NVMe.
    l1_payload: Option<Vec<u8>>,
    l2_path: Option<PathBuf>,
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
    encode_samples_us: Vec<u64>,
    decode_samples_us: Vec<u64>,
}

impl KvArena {
    pub fn new(cfg: ArenaConfig) -> Result<Self, ArenaError> {
        if cfg.retention == RetentionMode::Zero {
            return Err(ArenaError::ZeroRetentionForbidden);
        }
        if let Some(dir) = &cfg.l2_dir {
            fs::create_dir_all(dir)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
            }
            // Sweep orphaned `.skv` and `.skv.tmp` files left behind by a prior unclean shutdown.
            if let Ok(rd) = fs::read_dir(dir) {
                for entry in rd.flatten() {
                    let path = entry.path();
                    if path.is_file()
                        && let Some(name) = path.file_name().and_then(|n| n.to_str())
                        && (name.ends_with(".skv") || name.ends_with(".skv.tmp"))
                    {
                        let _ = fs::remove_file(&path);
                    }
                }
            }
        }
        Ok(Self {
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
            encode_samples_us: Vec::new(),
            decode_samples_us: Vec::new(),
        })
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
                self.remove_entry(&victim);
                self.evictions_total += 1;
            }
        }

        // Overwriting an existing key replaces it cleanly
        if self.entries.contains_key(&key) {
            self.remove_entry(&key);
        }

        // Make room in global L1 capacity (spill to L2 NVMe if configured, else evict),
        // respecting active `BatchExists -> StartLoad` read leases where possible.
        let now = Instant::now();
        while self.l1_used_bytes + comp_bytes > self.cfg.l1_capacity_bytes {
            let Some(oldest) = self.pop_l1_eviction_victim(now) else {
                break;
            };
            if self.cfg.l2_dir.is_some() {
                if let Err(e) = self.spill_to_l2(&oldest) {
                    // On disk full (`ENOSPC`) or L2 I/O failure, fall back to clean L1 eviction
                    // so we never leave a ghost entry without a payload.
                    let _ = e;
                    self.remove_entry(&oldest);
                    self.evictions_total += 1;
                }
            } else {
                self.remove_entry(&oldest);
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
                l1_payload: Some(chunk.payload),
                l2_path: None,
            },
        );
        self.l1_lru.push_back(key);
        Ok(())
    }

    /// Reads an encoded chunk from L1 DRAM or L2 NVMe (single `open` + `POSIX_FADV_DONTNEED`),
    /// promoting L1 hits to the MRU position in `l1_lru`.
    pub fn get(&mut self, key: &ChunkKey) -> Result<Option<EncodedChunk>, ArenaError> {
        let Some((codec, channel, raw_bytes, in_l1, l1_buf, l2_path)) =
            self.entries.get(key).map(|e| {
                (
                    e.codec,
                    e.channel,
                    e.raw_bytes,
                    e.l1_payload.is_some(),
                    e.l1_payload.clone(),
                    e.l2_path.clone(),
                )
            })
        else {
            self.lookup_misses += 1;
            return Ok(None);
        };

        self.lookup_hits += 1;
        if in_l1 {
            self.touch_l1(key);
        }
        self.pinned_until.remove(key);

        let payload = if let Some(buf) = l1_buf {
            buf
        } else if let Some(path) = l2_path {
            let mut file = OpenOptions::new().read(true).open(&path)?;
            let mut buf = Vec::new();
            file.read_to_end(&mut buf)?;
            fadvise_dontneed(file.as_raw_fd());
            buf
        } else {
            return Ok(None);
        };

        Ok(Some(EncodedChunk {
            codec,
            channel,
            raw_bytes,
            payload,
        }))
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
        for k in &targets {
            if let Some(e) = self.remove_entry(k) {
                freed += e.compressed_bytes;
            }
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

    fn spill_to_l2(&mut self, key: &ChunkKey) -> Result<(), ArenaError> {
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
                return Err(ArenaError::Io(std::io::Error::new(
                    std::io::ErrorKind::StorageFull,
                    "chunk exceeds l2_max_bytes",
                )));
            }
            while self.l2_used_bytes + comp_bytes > l2_cap {
                let Some(l2_victim) = self.l2_lru.pop_front() else {
                    break;
                };
                self.remove_entry(&l2_victim);
                self.evictions_total += 1;
            }
        }

        // Write atomically to a 0600 temp file and `rename` into place so partial writes
        // (e.g. ENOSPC or SIGKILL) never leave corrupt `.skv` files or ghost entries.
        let hex = key.to_hex();
        let tmp_path = dir.join(format!("{hex}.skv.tmp"));
        let final_path = dir.join(format!("{hex}.skv"));
        let write_res = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp_path)?;
            file.write_all(&payload)?;
            let _ = file.sync_data();
            fadvise_dontneed(file.as_raw_fd());
            fs::rename(&tmp_path, &final_path)?;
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
        Ok(())
    }

    fn remove_entry(&mut self, key: &ChunkKey) -> Option<StoredEntry> {
        let entry = self.entries.remove(key)?;
        self.l1_lru.retain(|k| k != key);
        self.l2_lru.retain(|k| k != key);
        self.pinned_until.remove(key);
        if entry.l1_payload.is_some() {
            self.l1_used_bytes = self.l1_used_bytes.saturating_sub(entry.compressed_bytes);
        }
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
        Some(entry)
    }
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
