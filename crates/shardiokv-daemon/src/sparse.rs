//! Phase 2 Sparse Cold-KV Store: per-KV-head 2-level `Super-Box (B=64)` + outward-rounded
//! `DC-Box (B=16)` paired with packed per-layer `0600` NVMe segment files (`pread` +
//! `POSIX_FADV_DONTNEED`), Rayon-parallel compression/decompression, O(log N) span mapping,
//! BLAKE3-hashed disk filenames (no path traversal), hard memory/quota caps, and strict
//! `cache_salt` isolation.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::sync::Arc;

use rayon::prelude::*;
use shardiokv_core::{
    ChannelKind, CodecError, CodecId, DcBoxIndex, Digest32, EncodedChunk, expand_token_spans,
};

use crate::codecs::{decode_with_codec, encode_with_codec};
use crate::kvtc::KvtcPerLayerRustCodec;

struct PreparedSparseBlock {
    tok_off: u32,
    per_head_keys: Vec<Vec<f32>>,
    encoded: EncodedChunk,
}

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
    disk_offset: u64,
    disk_len: usize,
}

struct SparseLayerState {
    head_dim: usize,
    n_kv_heads: usize,
    model_digest: Digest32,
    /// Independent `Super-Box + DC-Box` index per KV head so retrieval heads are never
    /// diluted by non-retrieval heads and each head gets its own tight `bscale`.
    head_indices: Vec<DcBoxIndex>,
    blocks: Vec<StoredSparseBlock>,
    total_tokens: u32,
    ram_bytes: u64,
    disk_bytes: u64,
    segment_path: Option<PathBuf>,
    segment_file: Option<Arc<File>>,
    segment_write_pos: u64,
}

/// Self-contained decode job that executes lock-free on Rayon worker threads (parallel NVMe
/// `pread` + `POSIX_FADV_DONTNEED` + parallel `Fp8E4m3` / `TurboQuant35` / `KVTC` decode).
pub struct SparseDecodeJob {
    token_offset: u32,
    codec: CodecId,
    raw_bytes: usize,
    payload: Option<Vec<u8>>,
    segment_file: Option<Arc<File>>,
    disk_offset: u64,
    disk_len: usize,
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

/// Executes planned NVMe `pread`s + codec decodes in parallel across Rayon worker threads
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
            } else if let Some(file) = &job.segment_file {
                let mut bytes = vec![0u8; job.disk_len];
                file.read_exact_at(&mut bytes, job.disk_offset)
                    .map_err(|e| CodecError::Backend(e.to_string()))?;
                fadvise_dontneed_range(file.as_raw_fd(), job.disk_offset, job.disk_len as u64);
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

/// Manages per-head 2-level `Super-Box` + `DC-Box` indexed compressed cold KV blocks per
/// `(session_id, cache_salt, layer_id)` with packed NVMe segment files and per-salt quotas.
pub struct SparseSessionStore {
    default_head_dim: usize,
    default_n_kv_heads: usize,
    l2_dir: Option<PathBuf>,
    max_ram_bytes: u64,
    /// Optional L1-RAM-first budget for compressed sparse cold blocks: when `> 0`, cold blocks
    /// stay in host RAM while `used_ram_bytes + batch_bytes <= ram_tier_bytes` and only spill to
    /// `.sseg` NVMe once this RAM tier is full. `0` preserves direct NVMe spillover when `l2_dir` is set.
    ram_tier_bytes: u64,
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
            ram_tier_bytes: 0,
            max_disk_bytes,
            per_salt_quota_bytes,
            used_ram_bytes: 0,
            used_disk_bytes: 0,
            salt_used_bytes: HashMap::new(),
            lru_order: VecDeque::new(),
            layers: HashMap::new(),
        }
    }

    /// Enable an L1-RAM-first compressed cold tier of `ram_tier_bytes` before spilling to NVMe `.sseg`.
    pub fn with_ram_tier_bytes(mut self, ram_tier_bytes: u64) -> Self {
        self.ram_tier_bytes = ram_tier_bytes;
        if ram_tier_bytes > self.max_ram_bytes {
            self.max_ram_bytes = ram_tier_bytes;
        }
        self
    }

    /// Appends one or more cold KV blocks (`[2, H, T_blk, D]` BF16 each), indexes Keys per KV head
    /// via 2-level `Super-Box` + `DC-Box`, compresses full K+V blocks in parallel via Rayon, and
    /// appends into a single packed `0600` NVMe segment file (`POSIX_FADV_DONTNEED`) when `l2_dir`
    /// is enabled.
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

        // Parallelize per-head Key extraction + codec compression across all blocks in the batch.
        let prepared: Result<Vec<PreparedSparseBlock>, CodecError> = blocks_raw
            .par_iter()
            .enumerate()
            .map(|(bi, raw)| {
                let tok_off = base_token_offset + (bi as u32) * u32::from(tokens_per_block);
                let per_head_keys =
                    extract_per_head_keys_f32(raw, eff_n_kv_heads, t_blk, eff_head_dim)?;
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
                Ok(PreparedSparseBlock {
                    tok_off,
                    per_head_keys,
                    encoded,
                })
            })
            .collect();
        let prepared = prepared?;

        let batch_comp_bytes: u64 = prepared
            .iter()
            .map(|p| p.encoded.payload.len() as u64)
            .sum();
        let index_overhead_bytes: u64 =
            (prepared.len() as u64) * ((2 * dim + 32 * eff_n_kv_heads) as u64);
        // Keep compressed blocks in L1 host RAM when no L2 disk dir is configured OR when an
        // explicit L1-RAM-first sparse tier (`ram_tier_bytes > 0`) still has headroom.
        let keep_in_ram = self.l2_dir.is_none()
            || (self.ram_tier_bytes > 0
                && self.used_ram_bytes + index_overhead_bytes + batch_comp_bytes
                    <= self.ram_tier_bytes);
        let batch_ram_bytes = if keep_in_ram {
            batch_comp_bytes + index_overhead_bytes
        } else {
            index_overhead_bytes
        };
        let batch_disk_bytes = if keep_in_ram { 0 } else { batch_comp_bytes };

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
        if is_new {
            let (segment_path, segment_file) = if !keep_in_ram && let Some(dir) = &self.l2_dir {
                let sdir = dir.join(format!("sparse_{:02x}{:02x}", salt_hash[0], salt_hash[1]));
                fs::create_dir_all(&sdir).map_err(|e| CodecError::Backend(e.to_string()))?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(&sdir, fs::Permissions::from_mode(0o700));
                }
                let seg_p = sdir.join(format!("{sess_prefix}_l{layer_id}.sseg"));
                let f = OpenOptions::new()
                    .create(true)
                    .read(true)
                    .write(true)
                    .truncate(true)
                    .mode(0o600)
                    .open(&seg_p)
                    .map_err(|e| CodecError::Backend(e.to_string()))?;
                (Some(seg_p), Some(Arc::new(f)))
            } else {
                (None, None)
            };

            let head_indices = (0..eff_n_kv_heads)
                .map(|_| DcBoxIndex::new(eff_head_dim, t_blk).expect("non-zero head_dim/block"))
                .collect();

            self.layers.insert(
                skey.clone(),
                SparseLayerState {
                    head_dim: eff_head_dim,
                    n_kv_heads: eff_n_kv_heads,
                    model_digest,
                    head_indices,
                    blocks: Vec::new(),
                    total_tokens: 0,
                    ram_bytes: 0,
                    disk_bytes: 0,
                    segment_path,
                    segment_file,
                    segment_write_pos: 0,
                },
            );
            self.lru_order.push_back(skey.clone());
        } else {
            self.lru_order.retain(|k| k != &skey);
            self.lru_order.push_back(skey.clone());
        }

        let state = self.layers.get_mut(&skey).expect("just inserted");
        // Lazily open the `.sseg` spillover segment when an L1-RAM-first layer first overflows into NVMe.
        if !keep_in_ram
            && state.segment_file.is_none()
            && let Some(dir) = &self.l2_dir
        {
            let sdir = dir.join(format!("sparse_{:02x}{:02x}", salt_hash[0], salt_hash[1]));
            fs::create_dir_all(&sdir).map_err(|e| CodecError::Backend(e.to_string()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&sdir, fs::Permissions::from_mode(0o700));
            }
            let seg_p = sdir.join(format!("{sess_prefix}_l{layer_id}.sseg"));
            let f = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(true)
                .mode(0o600)
                .open(&seg_p)
                .map_err(|e| CodecError::Backend(e.to_string()))?;
            state.segment_path = Some(seg_p);
            state.segment_file = Some(Arc::new(f));
        }
        let mut total_raw = 0u64;
        let mut total_comp = 0u64;
        let mut indexed = 0u32;

        // If spilling to L2 NVMe, pack the entire batch into ONE contiguous write to the layer's
        // segment file and immediately advise the kernel `POSIX_FADV_DONTNEED` (0 permanent page cache).
        let use_disk = !keep_in_ram && state.segment_file.is_some();
        let batch_start_offset = state.segment_write_pos;
        let mut packed_write = if use_disk {
            Vec::with_capacity(batch_comp_bytes as usize)
        } else {
            Vec::new()
        };

        for PreparedSparseBlock {
            tok_off,
            per_head_keys,
            encoded,
        } in prepared
        {
            for (h_idx, hk) in per_head_keys.iter().enumerate() {
                state.head_indices[h_idx]
                    .push_f32_block(hk, tok_off)
                    .map_err(|e| CodecError::Backend(e.to_string()))?;
            }

            let comp_len = encoded.payload.len() as u64;
            total_raw += encoded.raw_bytes as u64;
            total_comp += comp_len;

            let (payload, disk_offset, disk_len) = if use_disk {
                let off = batch_start_offset + packed_write.len() as u64;
                let len = encoded.payload.len();
                packed_write.extend_from_slice(&encoded.payload);
                (None, off, len)
            } else {
                (Some(encoded.payload), 0, 0)
            };

            let blk_ram = (2 * dim + 32 * eff_n_kv_heads) as u64
                + if payload.is_some() { comp_len } else { 0 };
            let blk_disk = if use_disk { comp_len } else { 0 };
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
                disk_offset,
                disk_len,
            });
            state.total_tokens = state
                .total_tokens
                .max(tok_off + u32::from(tokens_per_block));
            indexed += 1;
        }

        if let Some(ref seg_file) = state.segment_file
            && !packed_write.is_empty()
        {
            let write_len = packed_write.len() as u64;
            let mut f_ref = seg_file.as_ref();
            f_ref
                .write_all(&packed_write)
                .map_err(|e| CodecError::Backend(e.to_string()))?;
            fadvise_dontneed_range(seg_file.as_raw_fd(), batch_start_offset, write_len);
            state.segment_write_pos += write_len;
        }

        Ok((indexed, total_raw, total_comp))
    }

    /// Runs per-KV-head 2-level `Super-Box (B=64)` + `DC-Box (B=16)` scan + O(log N) cross-block
    /// span expansion (plus optional cross-layer `hint_blocks`) and returns a lock-free
    /// [`SparseQueryPlan`] ready for parallel decode.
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
        self.plan_query_with_hints(
            session_id,
            cache_salt,
            layer_id,
            query,
            top_ub,
            top_mid,
            expand_lo,
            expand_hi,
            max_blocks,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn plan_query_with_hints(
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
        hint_blocks: &[u32],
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

        let expected_q = state.n_kv_heads * state.head_dim;
        if query.len() != expected_q {
            return Err(CodecError::Backend(format!(
                "query length {} != expected {}",
                query.len(),
                expected_q
            )));
        }

        let total_blocks = state.blocks.len() as u32;
        // Query each KV head independently and rank by each head's excess margin above its own
        // candidate floor (`UB_h(b) - floor_h`). Retrieval heads exhibit sharp positive spikes
        // above their background, whereas flat non-retrieval heads have near-zero excess margin.
        let per_head_ub = top_ub.max(4);
        let per_head_mid = top_mid.max(2);
        let mut cand_scores: HashMap<usize, f32> = HashMap::new();
        for (h_idx, idx) in state.head_indices.iter().enumerate() {
            let q_h = &query[h_idx * state.head_dim..(h_idx + 1) * state.head_dim];
            let head_cands = idx
                .select_candidates(q_h, per_head_ub, per_head_mid)
                .map_err(|e| CodecError::Backend(e.to_string()))?;
            if head_cands.is_empty() {
                continue;
            }
            let scored: Vec<(usize, f32)> = head_cands
                .into_iter()
                .map(|bidx| (bidx, idx.entries[bidx].upper_bound(q_h)))
                .collect();
            let floor = scored.iter().map(|&(_, s)| s).fold(f32::INFINITY, f32::min);
            for (bidx, s) in scored {
                let excess = (s - floor).max(0.0);
                cand_scores
                    .entry(bidx)
                    .and_modify(|best| {
                        if excess > *best {
                            *best = excess;
                        }
                    })
                    .or_insert(excess);
            }
        }
        let mut ranked: Vec<(usize, f32)> = cand_scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let keep_cands = (top_ub + top_mid).max(1);
        let cands: Vec<usize> = ranked
            .into_iter()
            .take(keep_cands)
            .map(|(bidx, _)| bidx)
            .collect();

        let mut hit_tokens = Vec::with_capacity(cands.len() * 2);
        for &bidx in &cands {
            let blk = &state.blocks[bidx];
            hit_tokens.push(blk.token_offset);
            hit_tokens.push(blk.token_offset + u32::from(blk.token_count).saturating_sub(1));
        }
        let spans = expand_token_spans(&hit_tokens, state.total_tokens, expand_lo, expand_hi);

        let mut selected = Vec::with_capacity(max_blocks.min(cands.len() * 2 + 4));
        let mut seen = HashSet::with_capacity(max_blocks.min(64));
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
        // Union any valid cross-layer scout block-ID hints within remaining capacity.
        for &hb in hint_blocks {
            if selected.len() >= max_blocks {
                break;
            }
            let bidx = hb as usize;
            if bidx < state.blocks.len() && seen.insert(bidx) {
                selected.push(hb);
            }
        }
        // Preserve chronological token order so downstream attention sees monotonic RoPE positions.
        selected.sort_unstable();

        let jobs = selected
            .iter()
            .map(|&bidx| {
                let blk = &state.blocks[bidx as usize];
                SparseDecodeJob {
                    token_offset: blk.token_offset,
                    codec: blk.codec,
                    raw_bytes: blk.raw_bytes,
                    payload: blk.payload.clone(),
                    segment_file: state.segment_file.clone(),
                    disk_offset: blk.disk_offset,
                    disk_len: blk.disk_len,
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

    /// Synchronous query helper (uses per-head 2-level Super-Box plan + parallel Rayon decode).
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
        let removed = st.blocks.len() as u64;
        let comp_freed: u64 = st.blocks.iter().map(|b| b.comp_bytes).sum();
        drop(st.segment_file);
        if let Some(p) = st.segment_path {
            let _ = fs::remove_file(p);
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

fn extract_per_head_keys_f32(
    raw: &[u8],
    n_kv_heads: usize,
    tokens_per_block: usize,
    head_dim: usize,
) -> Result<Vec<Vec<f32>>, CodecError> {
    let expected = 2 * n_kv_heads * tokens_per_block * head_dim * 2;
    if raw.len() != expected {
        return Err(CodecError::Backend(format!(
            "sparse block length {} != expected {}",
            raw.len(),
            expected
        )));
    }
    let mut per_head = Vec::with_capacity(n_kv_heads);
    for h in 0..n_kv_heads {
        let mut keys = vec![0.0f32; tokens_per_block * head_dim];
        for t in 0..tokens_per_block {
            for d in 0..head_dim {
                let elem_idx = (h * tokens_per_block + t) * head_dim + d;
                let b0 = raw[elem_idx * 2];
                let b1 = raw[elem_idx * 2 + 1];
                let val = f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
                keys[t * head_dim + d] = val;
            }
        }
        per_head.push(keys);
    }
    Ok(per_head)
}

fn fadvise_dontneed_range(fd: i32, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(
            fd,
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (fd, offset, len);
}
