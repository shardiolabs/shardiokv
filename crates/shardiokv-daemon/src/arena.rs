//! L1 compressed DRAM arena + optional L2 NVMe Direct-I/O store with synchronous hard
//! per-salt quotas, LRU eviction, and `retention: zero` enforcement.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;

use shardiokv_core::{
    ChannelKind, ChunkKey, CodecId, EncodedChunk, PurgeScope, RetentionMode, ShardioKvMetrics,
};
use thiserror::Error;

/// Configuration for [`KvArena`].
#[derive(Debug, Clone)]
pub struct ArenaConfig {
    pub l1_capacity_bytes: u64,
    /// Optional synchronous hard cap per `cache_salt` group.
    pub per_salt_quota_bytes: Option<u64>,
    /// Optional L2 NVMe spillover directory (0700 dir, 0600 files, `POSIX_FADV_DONTNEED`).
    pub l2_dir: Option<PathBuf>,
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
    /// LRU order of L1-resident keys (front = oldest, back = newest).
    l1_lru: VecDeque<ChunkKey>,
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
        }
        Ok(Self {
            cfg,
            entries: HashMap::new(),
            l1_lru: VecDeque::new(),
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

        // Make room in global L1 capacity (spill to L2 NVMe if configured, else evict)
        while self.l1_used_bytes + comp_bytes > self.cfg.l1_capacity_bytes {
            let Some(oldest) = self.l1_lru.pop_front() else {
                break;
            };
            if self.cfg.l2_dir.is_some() {
                self.spill_to_l2(&oldest)?;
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

    /// Reads an encoded chunk from L1 DRAM or L2 NVMe (dropping Linux page cache on L2 reads).
    pub fn get(&mut self, key: &ChunkKey) -> Result<Option<EncodedChunk>, ArenaError> {
        let Some(entry) = self.entries.get(key) else {
            self.lookup_misses += 1;
            return Ok(None);
        };
        self.lookup_hits += 1;
        let payload = if let Some(buf) = &entry.l1_payload {
            buf.clone()
        } else if let Some(path) = &entry.l2_path {
            let file = OpenOptions::new().read(true).open(path)?;
            let buf = fs::read(path)?;
            fadvise_dontneed(file.as_raw_fd());
            buf
        } else {
            return Ok(None);
        };

        Ok(Some(EncodedChunk {
            codec: entry.codec,
            channel: entry.channel,
            raw_bytes: entry.raw_bytes,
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

    fn find_oldest_for_salt(&self, salt_hash: [u8; 32]) -> Option<ChunkKey> {
        for k in &self.l1_lru {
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
        let Some(dir) = &self.cfg.l2_dir else {
            return Ok(());
        };
        let Some(entry) = self.entries.get_mut(key) else {
            return Ok(());
        };
        let Some(payload) = entry.l1_payload.take() else {
            return Ok(());
        };
        let path = dir.join(format!("{}.skv", key.to_hex()));
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&path)?;
        file.write_all(&payload)?;
        let _ = file.sync_data();
        fadvise_dontneed(file.as_raw_fd());

        self.l1_used_bytes = self.l1_used_bytes.saturating_sub(entry.compressed_bytes);
        self.l2_used_bytes += entry.compressed_bytes;
        entry.l2_path = Some(path);
        Ok(())
    }

    fn remove_entry(&mut self, key: &ChunkKey) -> Option<StoredEntry> {
        let entry = self.entries.remove(key)?;
        self.l1_lru.retain(|k| k != key);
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
