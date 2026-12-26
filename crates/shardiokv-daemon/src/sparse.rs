//! Phase 2 Sparse Cold-KV Store: 2-level `Super-Box (B=64)` + `DC-Box (B=16)` paired with
//! compressed L1/L2 NVMe block storage, Rayon-parallel NVMe decode, O(log N) span mapping,
//! BLAKE3-hashed disk filenames (no path traversal), atomic temp-file writes, hard memory/quota
//! caps, and strict `cache_salt` isolation.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;

use rayon::prelude::*;
use shardiokv_core::{
    ChannelKind, CodecError, CodecId, DcBoxIndex, Digest32, EncodedChunk, expand_token_spans,
};

use crate::codecs::{decode_with_codec, encode_with_codec};
use crate::kvtc::KvtcPerLayerRustCodec;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SparseLayerKey {
    session_id: String,
    salt_hash: [u8; 32],
    layer_id: u16,
}

struct StoredSparseBlock {
    token_offset: u32,
    token_count: u16,
    codec: CodecId,
    raw_bytes: usize,
    comp_bytes: u64,
    payload: Option<Vec<u8>>,
    disk_path: Option<PathBuf>,
}

struct SparseLayerState {
    head_dim: usize,
    n_kv_heads: usize,
    model_digest: Digest32,
    index: DcBoxIndex,
    blocks: Vec<StoredSparseBlock>,
    total_tokens: u32,
    ram_bytes: u64,
    disk_bytes: u64,
}

/// Self-contained decode job that executes lock-free on Rayon worker threads (parallel NVMe
/// `pread` + `POSIX_FADV_DONTNEED` + parallel `TurboQuant35` / `KVTC` decode).
pub struct SparseDecodeJob {
    token_offset: u32,
    codec: CodecId,
    raw_bytes: usize,
    payload: Option<Vec<u8>>,
    disk_path: Option<PathBuf>,
}

/// Planned sparse query returned under `&self` before lock-free parallel NVMe decode.
pub struct SparseQueryPlan {
    pub total_blocks: u32,
    pub selected_blocks: Vec<u32>,
    pub token_spans: Vec<(u32, u32)>,
    pub jobs: Vec<SparseDecodeJob>,
    pub head_dim: usize,
    pub n_kv_heads: usize,
}

/// Result returned by [`SparseSessionStore::query_blocks`].
pub struct SparseQueryOutput {
    pub total_blocks: u32,
    pub selected_blocks: Vec<u32>,
    pub token_spans: Vec<(u32, u32)>,
    pub decoded_blocks: Vec<Vec<u8>>,
}

/// Executes planned NVMe reads + codec decodes in parallel across Rayon worker threads
/// without holding any daemon lock.
pub fn execute_sparse_decode_plan(
    plan: SparseQueryPlan,
    kvtc: Option<&KvtcPerLayerRustCodec>,
) -> Result<SparseQueryOutput, CodecError> {
    let head_dim = plan.head_dim;
    let n_kv_heads = plan.n_kv_heads;
    let decoded_blocks: Result<Vec<Vec<u8>>, CodecError> = plan
        .jobs
        .into_par_iter()
        .map(|job| {
            let payload = if let Some(buf) = job.payload {
                buf
            } else if let Some(path) = &job.disk_path {
                let mut f = OpenOptions::new()
                    .read(true)
                    .open(path)
                    .map_err(|e| CodecError::Backend(e.to_string()))?;
                let mut bytes = Vec::new();
                std::io::Read::read_to_end(&mut f, &mut bytes)
                    .map_err(|e| CodecError::Backend(e.to_string()))?;
                fadvise_dontneed(f.as_raw_fd());
                bytes
            } else {
                return Err(CodecError::Backend("missing sparse block storage".into()));
            };

            let enc = EncodedChunk {
                codec: job.codec,
                channel: ChannelKind::AttentionKv,
                raw_bytes: job.raw_bytes,
                payload,
            };
            if job.codec == CodecId::KvtcPerLayer {
                let k = kvtc.ok_or_else(|| CodecError::Backend("missing KVTC calib".into()))?;
                k.decode_layer(&enc, Some(job.token_offset))
            } else {
                decode_with_codec(&enc, head_dim, n_kv_heads)
            }
        })
        .collect();

    Ok(SparseQueryOutput {
        total_blocks: plan.total_blocks,
        selected_blocks: plan.selected_blocks,
        token_spans: plan.token_spans,
        decoded_blocks: decoded_blocks?,
    })
}

/// Manages 2-level `Super-Box` + `DC-Box` indexed compressed cold KV blocks per
/// `(session_id, cache_salt, layer_id)` with bounded RAM/disk usage and per-salt quotas.
pub struct SparseSessionStore {
    default_head_dim: usize,
    default_n_kv_heads: usize,
    l2_dir: Option<PathBuf>,
    max_ram_bytes: u64,
    max_disk_bytes: Option<u64>,
    per_salt_quota_bytes: Option<u64>,
    used_ram_bytes: u64,
    used_disk_bytes: u64,
    salt_used_bytes: HashMap<[u8; 32], u64>,
    lru_order: VecDeque<SparseLayerKey>,
    layers: HashMap<SparseLayerKey, SparseLayerState>,
}

impl SparseSessionStore {
    pub fn new(
        head_dim: usize,
        n_kv_heads: usize,
        l2_dir: Option<PathBuf>,
        max_ram_bytes: u64,
        max_disk_bytes: Option<u64>,
        per_salt_quota_bytes: Option<u64>,
    ) -> Self {
        // Sweep orphaned `sparse_*` subdirectories left by a previous daemon run.
        if let Some(dir) = &l2_dir
            && let Ok(rd) = fs::read_dir(dir)
        {
            for entry in rd.flatten() {
                let path = entry.path();
                if path.is_dir()
                    && let Some(name) = path.file_name().and_then(|n| n.to_str())
                    && name.starts_with("sparse_")
                {
                    let _ = fs::remove_dir_all(&path);
                }
            }
        }
        Self {
            default_head_dim: head_dim,
            default_n_kv_heads: n_kv_heads,
            l2_dir,
            max_ram_bytes: max_ram_bytes.max(1024 * 1024),
            max_disk_bytes,
            per_salt_quota_bytes,
            used_ram_bytes: 0,
            used_disk_bytes: 0,
            salt_used_bytes: HashMap::new(),
            lru_order: VecDeque::new(),
            layers: HashMap::new(),
        }
    }

    /// Appends one or more cold KV blocks (`[2, H, T_blk, D]` BF16 each), indexes Keys via
    /// 2-level `Super-Box` + `DC-Box`, compresses full K+V blocks in parallel via Rayon, and
    /// spills atomically to `0600` L2 NVMe (`POSIX_FADV_DONTNEED`) when `l2_dir` is enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn append_blocks(
        &mut self,
        session_id: &str,
        cache_salt: &[u8],
        model_digest: Digest32,
        layer_id: u16,
        head_dim: usize,
        n_kv_heads: usize,
        blocks_raw: &[Vec<u8>],
        base_token_offset: u32,
        tokens_per_block: u16,
        codec_id: CodecId,
        kvtc: Option<&KvtcPerLayerRustCodec>,
    ) -> Result<(u32, u64, u64), CodecError> {
        let salt_hash = *blake3::hash(cache_salt).as_bytes();
        let skey = SparseLayerKey {
            session_id: session_id.to_string(),
            salt_hash,
            layer_id,
        };
        let t_blk = usize::from(tokens_per_block.max(1));
        let eff_head_dim = if head_dim > 0 {
            head_dim
        } else {
            self.default_head_dim
        };
        let eff_n_kv_heads = if n_kv_heads > 0 {
            n_kv_heads
        } else {
            self.default_n_kv_heads
        };
        let dim = eff_head_dim * eff_n_kv_heads;

        // Parallelize Key extraction + codec compression across all blocks in the batch.
        let prepared: Result<Vec<(u32, Vec<f32>, EncodedChunk)>, CodecError> = blocks_raw
            .par_iter()
            .enumerate()
            .map(|(bi, raw)| {
                let tok_off = base_token_offset + (bi as u32) * u32::from(tokens_per_block);
                let keys_f32 = extract_keys_f32(raw, eff_n_kv_heads, t_blk, eff_head_dim)?;
                let encoded = if codec_id == CodecId::KvtcPerLayer {
                    let k = kvtc.ok_or_else(|| CodecError::Backend("missing KVTC calib".into()))?;
                    k.encode_layer(
                        ChannelKind::AttentionKv,
                        usize::from(layer_id),
                        tok_off,
                        raw,
                    )?
                } else {
                    encode_with_codec(
                        codec_id,
                        ChannelKind::AttentionKv,
                        raw,
                        eff_head_dim,
                        eff_n_kv_heads,
                    )?
                };
                Ok((tok_off, keys_f32, encoded))
            })
            .collect();
        let prepared = prepared?;

        let batch_comp_bytes: u64 = prepared
            .iter()
            .map(|(_, _, e)| e.payload.len() as u64)
            .sum();
        let index_overhead_bytes: u64 = (prepared.len() as u64) * ((2 * dim + 32) as u64);
        let batch_ram_bytes = if self.l2_dir.is_some() {
            index_overhead_bytes
        } else {
            batch_comp_bytes + index_overhead_bytes
        };
        let batch_disk_bytes = if self.l2_dir.is_some() {
            batch_comp_bytes
        } else {
            0
        };

        // Enforce per-salt quota and global RAM/disk budgets by evicting oldest other layers.
        if let Some(quota) = self.per_salt_quota_bytes {
            if batch_comp_bytes > quota {
                return Err(CodecError::Backend(format!(
                    "sparse batch {batch_comp_bytes} exceeds per-salt quota {quota}"
                )));
            }
            while self.salt_used_bytes.get(&salt_hash).copied().unwrap_or(0) + batch_comp_bytes
                > quota
            {
                let Some(victim) = self.find_oldest_for_salt(salt_hash, &skey) else {
                    return Err(CodecError::Backend(format!(
                        "sparse session exceeds per-salt quota {quota}"
                    )));
                };
                self.remove_layer(&victim);
            }
        }
        while self.used_ram_bytes + batch_ram_bytes > self.max_ram_bytes {
            let Some(victim) = self.find_oldest_other(&skey) else {
                break;
            };
            self.remove_layer(&victim);
        }
        if let Some(max_disk) = self.max_disk_bytes {
            if batch_disk_bytes > max_disk {
                return Err(CodecError::Backend(format!(
                    "sparse batch {batch_disk_bytes} exceeds l2_max_bytes {max_disk}"
                )));
            }
            while self.used_disk_bytes + batch_disk_bytes > max_disk {
                let Some(victim) = self.find_oldest_other(&skey) else {
                    break;
                };
                self.remove_layer(&victim);
            }
        }

        // Hash `session_id` with BLAKE3 so untrusted session IDs can never traverse paths.
        let sess_digest = blake3::hash(session_id.as_bytes()).to_hex();
        let sess_prefix = &sess_digest[..16];

        let is_new = !self.layers.contains_key(&skey);
        let state = self
            .layers
            .entry(skey.clone())
            .or_insert_with(|| SparseLayerState {
                head_dim: eff_head_dim,
                n_kv_heads: eff_n_kv_heads,
                model_digest,
                index: DcBoxIndex::new(dim, t_blk).expect("non-zero dim/block"),
                blocks: Vec::new(),
                total_tokens: 0,
                ram_bytes: 0,
                disk_bytes: 0,
            });
        if is_new {
            self.lru_order.push_back(skey.clone());
        } else {
            self.lru_order.retain(|k| k != &skey);
            self.lru_order.push_back(skey.clone());
        }

        let mut total_raw = 0u64;
        let mut total_comp = 0u64;
        let mut indexed = 0u32;

        for (tok_off, keys_f32, encoded) in prepared {
            state
                .index
                .push_f32_block(&keys_f32, tok_off)
                .map_err(|e| CodecError::Backend(e.to_string()))?;

            let comp_len = encoded.payload.len() as u64;
            total_raw += encoded.raw_bytes as u64;
            total_comp += comp_len;

            let block_idx = state.blocks.len();
            let (payload, disk_path) = if let Some(dir) = &self.l2_dir {
                let sdir = dir.join(format!("sparse_{:02x}{:02x}", salt_hash[0], salt_hash[1]));
                fs::create_dir_all(&sdir).map_err(|e| CodecError::Backend(e.to_string()))?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(&sdir, fs::Permissions::from_mode(0o700));
                }
                let final_p = sdir.join(format!("{sess_prefix}_l{layer_id}_b{block_idx}.sblk"));
                let tmp_p = sdir.join(format!("{sess_prefix}_l{layer_id}_b{block_idx}.sblk.tmp"));
                let write_res = (|| -> std::io::Result<()> {
                    let mut f = OpenOptions::new()
                        .create(true)
                        .write(true)
                        .truncate(true)
                        .mode(0o600)
                        .open(&tmp_p)?;
                    f.write_all(&encoded.payload)?;
                    let _ = f.sync_data();
                    fadvise_dontneed(f.as_raw_fd());
                    fs::rename(&tmp_p, &final_p)?;
                    Ok(())
                })();
                if let Err(e) = write_res {
                    let _ = fs::remove_file(&tmp_p);
                    return Err(CodecError::Backend(e.to_string()));
                }
                (None, Some(final_p))
            } else {
                (Some(encoded.payload), None)
            };

            let blk_ram = (2 * dim + 32) as u64 + if payload.is_some() { comp_len } else { 0 };
            let blk_disk = if disk_path.is_some() { comp_len } else { 0 };
            state.ram_bytes += blk_ram;
            state.disk_bytes += blk_disk;
            self.used_ram_bytes += blk_ram;
            self.used_disk_bytes += blk_disk;
            *self.salt_used_bytes.entry(salt_hash).or_insert(0) += comp_len;

            state.blocks.push(StoredSparseBlock {
                token_offset: tok_off,
                token_count: tokens_per_block,
                codec: encoded.codec,
                raw_bytes: encoded.raw_bytes,
                comp_bytes: comp_len,
                payload,
                disk_path,
            });
            state.total_tokens = state
                .total_tokens
                .max(tok_off + u32::from(tokens_per_block));
            indexed += 1;
        }

        Ok((indexed, total_raw, total_comp))
    }

    /// Runs the 2-level `Super-Box (B=64)` + `DC-Box (B=16)` scan + O(log N) cross-block span
    /// expansion and returns a lock-free [`SparseQueryPlan`] ready for parallel NVMe decode.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_query(
        &self,
        session_id: &str,
        cache_salt: &[u8],
        layer_id: u16,
        query: &[f32],
        top_ub: usize,
        top_mid: usize,
        expand_lo: i32,
        expand_hi: i32,
        max_blocks: usize,
    ) -> Result<SparseQueryPlan, CodecError> {
        let salt_hash = *blake3::hash(cache_salt).as_bytes();
        let skey = SparseLayerKey {
            session_id: session_id.to_string(),
            salt_hash,
            layer_id,
        };
        let Some(state) = self.layers.get(&skey) else {
            return Ok(SparseQueryPlan {
                total_blocks: 0,
                selected_blocks: Vec::new(),
                token_spans: Vec::new(),
                jobs: Vec::new(),
                head_dim: self.default_head_dim,
                n_kv_heads: self.default_n_kv_heads,
            });
        };

        let total_blocks = state.blocks.len() as u32;
        let cands = state
            .index
            .select_candidates(query, top_ub, top_mid)
            .map_err(|e| CodecError::Backend(e.to_string()))?;

        let mut hit_tokens = Vec::with_capacity(cands.len() * 2);
        for &bidx in &cands {
            let blk = &state.blocks[bidx];
            hit_tokens.push(blk.token_offset);
            hit_tokens.push(blk.token_offset + u32::from(blk.token_count).saturating_sub(1));
        }
        let spans = expand_token_spans(&hit_tokens, state.total_tokens, expand_lo, expand_hi);

        let mut selected = Vec::with_capacity(max_blocks.min(cands.len() * 2 + 4));
        let mut seen = std::collections::HashSet::with_capacity(max_blocks.min(64));
        for &bidx in &cands {
            if selected.len() >= max_blocks {
                break;
            }
            if seen.insert(bidx) {
                selected.push(bidx as u32);
            }
        }
        // O(log N) binary-search span-to-block mapping (scales cleanly to 65,536+ blocks at 1M tokens)
        for &(lo, hi) in &spans {
            if selected.len() >= max_blocks {
                break;
            }
            let start_idx = state
                .blocks
                .partition_point(|b| b.token_offset + u32::from(b.token_count) <= lo);
            for (bidx, blk) in state.blocks.iter().enumerate().skip(start_idx) {
                if selected.len() >= max_blocks || blk.token_offset >= hi {
                    break;
                }
                if seen.insert(bidx) {
                    selected.push(bidx as u32);
                }
            }
        }

        let jobs = selected
            .iter()
            .map(|&bidx| {
                let blk = &state.blocks[bidx as usize];
                SparseDecodeJob {
                    token_offset: blk.token_offset,
                    codec: blk.codec,
                    raw_bytes: blk.raw_bytes,
                    payload: blk.payload.clone(),
                    disk_path: blk.disk_path.clone(),
                }
            })
            .collect();

        Ok(SparseQueryPlan {
            total_blocks,
            selected_blocks: selected,
            token_spans: spans,
            jobs,
            head_dim: state.head_dim,
            n_kv_heads: state.n_kv_heads,
        })
    }

    /// Synchronous query helper (uses 2-level Super-Box plan + parallel Rayon decode).
    #[allow(clippy::too_many_arguments)]
    pub fn query_blocks(
        &self,
        session_id: &str,
        cache_salt: &[u8],
        layer_id: u16,
        query: &[f32],
        top_ub: usize,
        top_mid: usize,
        expand_lo: i32,
        expand_hi: i32,
        max_blocks: usize,
        kvtc: Option<&KvtcPerLayerRustCodec>,
    ) -> Result<SparseQueryOutput, CodecError> {
        let plan = self.plan_query(
            session_id, cache_salt, layer_id, query, top_ub, top_mid, expand_lo, expand_hi,
            max_blocks,
        )?;
        execute_sparse_decode_plan(plan, kvtc)
    }

    pub fn purge_salt(&mut self, cache_salt: &[u8]) -> u64 {
        let salt_hash = *blake3::hash(cache_salt).as_bytes();
        let keys: Vec<SparseLayerKey> = self
            .layers
            .keys()
            .filter(|k| k.salt_hash == salt_hash)
            .cloned()
            .collect();
        keys.iter().map(|k| self.remove_layer(k)).sum()
    }

    pub fn purge_model(&mut self, model_digest: Digest32) -> u64 {
        let keys: Vec<SparseLayerKey> = self
            .layers
            .iter()
            .filter(|(_, st)| st.model_digest == model_digest)
            .map(|(k, _)| k.clone())
            .collect();
        keys.iter().map(|k| self.remove_layer(k)).sum()
    }

    pub fn purge_all(&mut self) -> u64 {
        let keys: Vec<SparseLayerKey> = self.layers.keys().cloned().collect();
        keys.iter().map(|k| self.remove_layer(k)).sum()
    }

    fn find_oldest_for_salt(
        &self,
        salt_hash: [u8; 32],
        exclude: &SparseLayerKey,
    ) -> Option<SparseLayerKey> {
        self.lru_order
            .iter()
            .find(|k| k.salt_hash == salt_hash && *k != exclude)
            .cloned()
    }

    fn find_oldest_other(&self, exclude: &SparseLayerKey) -> Option<SparseLayerKey> {
        self.lru_order.iter().find(|k| *k != exclude).cloned()
    }

    fn remove_layer(&mut self, key: &SparseLayerKey) -> u64 {
        let Some(st) = self.layers.remove(key) else {
            return 0;
        };
        self.lru_order.retain(|k| k != key);
        self.used_ram_bytes = self.used_ram_bytes.saturating_sub(st.ram_bytes);
        self.used_disk_bytes = self.used_disk_bytes.saturating_sub(st.disk_bytes);
        let mut comp_freed = 0u64;
        let mut removed = 0u64;
        for blk in st.blocks {
            if let Some(p) = blk.disk_path {
                let _ = fs::remove_file(p);
            }
            comp_freed += blk.comp_bytes;
            removed += 1;
        }
        if let Some(su) = self.salt_used_bytes.get_mut(&key.salt_hash) {
            *su = su.saturating_sub(comp_freed);
            if *su == 0 {
                self.salt_used_bytes.remove(&key.salt_hash);
            }
        }
        removed
    }
}

fn extract_keys_f32(
    raw: &[u8],
    n_kv_heads: usize,
    tokens_per_block: usize,
    head_dim: usize,
) -> Result<Vec<f32>, CodecError> {
    let expected = 2 * n_kv_heads * tokens_per_block * head_dim * 2;
    if raw.len() != expected {
        return Err(CodecError::Backend(format!(
            "sparse block length {} != expected {}",
            raw.len(),
            expected
        )));
    }
    let dim = n_kv_heads * head_dim;
    let mut keys = vec![0.0f32; tokens_per_block * dim];
    for h in 0..n_kv_heads {
        for t in 0..tokens_per_block {
            for d in 0..head_dim {
                let elem_idx = (h * tokens_per_block + t) * head_dim + d;
                let b0 = raw[elem_idx * 2];
                let b1 = raw[elem_idx * 2 + 1];
                let val = f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
                keys[t * dim + h * head_dim + d] = val;
            }
        }
    }
    Ok(keys)
}

fn fadvise_dontneed(fd: i32) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = fd;
}
