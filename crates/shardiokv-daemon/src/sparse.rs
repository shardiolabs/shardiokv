//! Phase 2 Sparse Cold-KV Store: per-KV-head 2-level `Super-Box (B=64)` + outward-rounded
//! `DC-Box (B=16)` paired with packed per-layer `0600` NVMe segment files (`pread` +
//! `POSIX_FADV_DONTNEED`), Rayon-parallel compression/decompression, O(log N) span mapping,
//! BLAKE3-hashed disk filenames (no path traversal), hard memory/quota caps, and strict
//! `cache_salt` isolation.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use shardiokv_core::{
    ChannelKind, CodecError, CodecId, DcBoxIndex, Digest32, EncodedChunk, expand_token_spans,
};

use crate::codecs::{decode_with_codec, encode_with_codec};
use crate::kvtc::KvtcPerLayerRustCodec;

const MAX_SPARSE_CANDIDATES_PER_QUERY: usize = 512;

#[inline]
fn vec_cap_for_len(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        len.next_power_of_two().max(4)
    }
}

fn sparse_batch_index_ram_bytes(
    head_dim: usize,
    n_kv_heads: usize,
    current_blocks: usize,
    add_blocks: usize,
) -> Result<u64, CodecError> {
    let per_head = DcBoxIndex::block_ram_delta(head_dim, current_blocks, add_blocks)
        .ok_or_else(|| CodecError::Backend("sparse index RAM size overflow".into()))?;
    let heads_total = per_head
        .checked_mul(n_kv_heads as u64)
        .ok_or_else(|| CodecError::Backend("sparse index head RAM overflow".into()))?;
    let new_blocks = current_blocks
        .checked_add(add_blocks)
        .ok_or_else(|| CodecError::Backend("sparse block count overflow".into()))?;
    let before_cap = vec_cap_for_len(current_blocks);
    let after_cap = vec_cap_for_len(new_blocks);
    let delta_cap = after_cap.saturating_sub(before_cap);
    let block_meta = (std::mem::size_of::<StoredSparseBlock>() as u64)
        .checked_mul(delta_cap as u64)
        .and_then(|b| {
            if before_cap == 0 && after_cap > 0 {
                b.checked_add(16)
            } else {
                Some(b)
            }
        })
        .ok_or_else(|| CodecError::Backend("sparse block metadata RAM overflow".into()))?;
    heads_total
        .checked_add(block_meta)
        .ok_or_else(|| CodecError::Backend("sparse index RAM total overflow".into()))
}

fn sparse_new_layer_ram_bytes(session_id_len: usize, n_kv_heads: usize) -> Result<u64, CodecError> {
    // Charge persistent per-layer allocations: HashMap/VecDeque key copies (2x SparseLayerKey +
    // 2x session_id heap bytes), SparseLayerState struct, per-head DcBoxIndex structs, and
    // conservative PathBuf/allocator overhead.
    let key_bytes = std::mem::size_of::<SparseLayerKey>()
        .checked_add(session_id_len)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| CodecError::Backend("sparse layer key RAM overflow".into()))?;
    let heads_bytes = std::mem::size_of::<DcBoxIndex>()
        .checked_add(32)
        .and_then(|v| v.checked_mul(n_kv_heads))
        .ok_or_else(|| CodecError::Backend("sparse layer heads RAM overflow".into()))?;
    let total = key_bytes
        .checked_add(std::mem::size_of::<SparseLayerState>())
        .and_then(|v| v.checked_add(heads_bytes))
        .and_then(|v| v.checked_add(256))
        .ok_or_else(|| CodecError::Backend("sparse layer base RAM overflow".into()))?;
    u64::try_from(total).map_err(|_| CodecError::Backend("sparse layer RAM overflow".into()))
}

/// Pre-compressed sparse block batch produced lock-free on Rayon before daemon state commit.
pub struct PreparedSparseBlock {
    tok_off: u32,
    per_head_keys: Vec<Vec<f32>>,
    encoded: EncodedChunk,
}

/// Runs per-head Key extraction and codec compression in parallel on Rayon WITHOUT holding
/// any daemon state mutex (preventing Rayon/mutex lock-inversion deadlocks with async prefetch).
#[allow(clippy::too_many_arguments)]
pub fn prepare_sparse_blocks(
    blocks_raw: &[Vec<u8>],
    layer_id: u16,
    head_dim: usize,
    n_kv_heads: usize,
    base_token_offset: u32,
    tokens_per_block: u16,
    codec_id: CodecId,
    kvtc: Option<&KvtcPerLayerRustCodec>,
) -> Result<Vec<PreparedSparseBlock>, CodecError> {
    if blocks_raw.is_empty() {
        return Err(CodecError::Backend(
            "sparse append requires at least one block".into(),
        ));
    }
    if tokens_per_block == 0 {
        return Err(CodecError::Backend(
            "sparse append requires tokens_per_block > 0".into(),
        ));
    }
    let t_blk = usize::from(tokens_per_block);
    blocks_raw
        .par_iter()
        .enumerate()
        .map(|(bi, raw)| {
            let bi_u32 = u32::try_from(bi)
                .map_err(|_| CodecError::Backend("sparse block index overflow".into()))?;
            let tok_off = bi_u32
                .checked_mul(u32::from(tokens_per_block))
                .and_then(|d| base_token_offset.checked_add(d))
                .ok_or_else(|| CodecError::Backend("sparse token_offset overflow".into()))?;
            tok_off
                .checked_add(u32::from(tokens_per_block))
                .ok_or_else(|| CodecError::Backend("sparse token_offset end overflow".into()))?;
            let per_head_keys = extract_per_head_keys_f32(raw, n_kv_heads, t_blk, head_dim)?;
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
                    head_dim,
                    n_kv_heads,
                )?
            };
            Ok(PreparedSparseBlock {
                tok_off,
                per_head_keys,
                encoded,
            })
        })
        .collect()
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
    payload: Option<Arc<[u8]>>,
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
    payload: Option<Arc<[u8]>>,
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
    pub planned_decoded_bytes: usize,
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
                buf.to_vec()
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
    next_segment_gen: u64,
    #[cfg(test)]
    fail_next_segment_write: bool,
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
            max_ram_bytes,
            ram_tier_bytes: 0,
            max_disk_bytes,
            per_salt_quota_bytes,
            used_ram_bytes: 0,
            used_disk_bytes: 0,
            salt_used_bytes: HashMap::new(),
            lru_order: VecDeque::new(),
            layers: HashMap::new(),
            next_segment_gen: 0,
            #[cfg(test)]
            fail_next_segment_write: false,
        }
    }

    /// Enable an L1-RAM-first compressed cold tier of up to `ram_tier_bytes` before spilling to
    /// NVMe `.sseg`. Always clamped to the configured hard `max_ram_bytes` ceiling.
    pub fn with_ram_tier_bytes(mut self, ram_tier_bytes: u64) -> Self {
        self.ram_tier_bytes = ram_tier_bytes.min(self.max_ram_bytes);
        self
    }

    pub fn default_dims(&self) -> (usize, usize) {
        (self.default_head_dim, self.default_n_kv_heads)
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
        let prepared = prepare_sparse_blocks(
            blocks_raw,
            layer_id,
            eff_head_dim,
            eff_n_kv_heads,
            base_token_offset,
            tokens_per_block,
            codec_id,
            kvtc,
        )?;
        self.commit_prepared_blocks(
            session_id,
            cache_salt,
            model_digest,
            layer_id,
            eff_head_dim,
            eff_n_kv_heads,
            tokens_per_block,
            prepared,
        )
    }

    /// Commits a pre-compressed batch produced by [`prepare_sparse_blocks`] under `&mut self`
    /// with zero Rayon invocations, enforcing per-salt, RAM, and disk hard limits atomically.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_prepared_blocks(
        &mut self,
        session_id: &str,
        cache_salt: &[u8],
        model_digest: Digest32,
        layer_id: u16,
        head_dim: usize,
        n_kv_heads: usize,
        tokens_per_block: u16,
        prepared: Vec<PreparedSparseBlock>,
    ) -> Result<(u32, u64, u64), CodecError> {
        if prepared.is_empty() {
            return Err(CodecError::Backend(
                "sparse append requires at least one block".into(),
            ));
        }
        if tokens_per_block == 0 {
            return Err(CodecError::Backend(
                "sparse append requires tokens_per_block > 0".into(),
            ));
        }
        let salt_hash = *blake3::hash(cache_salt).as_bytes();
        let skey = SparseLayerKey {
            session_id: session_id.to_string(),
            salt_hash,
            layer_id,
        };
        let t_blk = usize::from(tokens_per_block);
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

        // Validate intra-batch chronological ordering and overflow safety before any mutation.
        let mut prev_end: Option<u32> = None;
        for p in &prepared {
            if let Some(min_off) = prev_end
                && p.tok_off < min_off
            {
                return Err(CodecError::Backend(format!(
                    "non-monotonic sparse batch token_offset {} < expected >= {}",
                    p.tok_off, min_off
                )));
            }
            prev_end = Some(
                p.tok_off
                    .checked_add(u32::from(tokens_per_block))
                    .ok_or_else(|| {
                        CodecError::Backend("sparse token_offset end overflow".into())
                    })?,
            );
        }

        let batch_comp_bytes: u64 = prepared
            .iter()
            .try_fold(0u64, |acc, p| {
                acc.checked_add(p.encoded.payload.len() as u64)
            })
            .ok_or_else(|| CodecError::Backend("sparse batch size overflow".into()))?;
        let existing_layer = self.layers.get(&skey);
        if let Some(existing) = existing_layer {
            // Enforce single-model ownership per (session, salt, layer) so model-scoped
            // `PurgeScope::Model` always removes 100% of blocks belonging to that model.
            if existing.model_digest != model_digest {
                return Err(CodecError::Backend(
                    "sparse layer model_digest mismatch for existing session/salt/layer".into(),
                ));
            }
            if existing.head_dim != eff_head_dim || existing.n_kv_heads != eff_n_kv_heads {
                return Err(CodecError::Backend(
                    "sparse layer dimensions mismatch for existing session/salt/layer".into(),
                ));
            }
            // Enforce strict chronological block order so `plan_query`'s `partition_point`
            // binary search over `state.blocks` is always sound.
            if let Some(last) = existing.blocks.last() {
                let min_next = last
                    .token_offset
                    .checked_add(u32::from(last.token_count))
                    .ok_or_else(|| {
                        CodecError::Backend("sparse layer token_offset overflow".into())
                    })?;
                if prepared[0].tok_off < min_next {
                    return Err(CodecError::Backend(format!(
                        "non-monotonic sparse token_offset {} < expected >= {}",
                        prepared[0].tok_off, min_next
                    )));
                }
            }
        }
        let existing_blocks = existing_layer.map_or(0, |st| st.blocks.len());
        let layer_base_overhead = if existing_layer.is_none() {
            sparse_new_layer_ram_bytes(session_id.len(), eff_n_kv_heads)?
        } else {
            0
        };
        let index_overhead_bytes = sparse_batch_index_ram_bytes(
            eff_head_dim,
            eff_n_kv_heads,
            existing_blocks,
            prepared.len(),
        )?
        .checked_add(layer_base_overhead)
        .ok_or_else(|| CodecError::Backend("sparse total index RAM overflow".into()))?;

        // Plan tier placement + any required victim evictions READ-ONLY before mutating any
        // store state so rejected admissions and failed disk writes never destroy unrelated sessions.
        let (keep_in_ram, planned_victims) = self.plan_admission_evictions(
            &skey,
            salt_hash,
            index_overhead_bytes,
            batch_comp_bytes,
        )?;

        // Stage the segment file creation and disk write BEFORE evicting victims or committing
        // metadata, index entries, or accounting counters so write failures leave state untouched.
        let use_disk = !keep_in_ram && self.l2_dir.is_some();
        let existing_seg_file = self
            .layers
            .get(&skey)
            .and_then(|st| st.segment_file.clone());
        let batch_start_offset = self.layers.get(&skey).map_or(0, |st| st.segment_write_pos);

        let mut newly_created_seg: Option<(PathBuf, Arc<File>)> = None;
        let active_seg_file = if use_disk {
            if let Some(f) = existing_seg_file {
                Some(f)
            } else {
                let dir = self.l2_dir.as_ref().expect("l2_dir checked");
                let seg_gen = self.next_segment_gen;
                self.next_segment_gen = self.next_segment_gen.wrapping_add(1);
                let (seg_p, seg_f) =
                    create_sparse_segment(dir, salt_hash, session_id, layer_id, seg_gen)?;
                let arc_f = Arc::new(seg_f);
                newly_created_seg = Some((seg_p, Arc::clone(&arc_f)));
                Some(arc_f)
            }
        } else {
            None
        };

        let mut packed_write = if use_disk {
            Vec::with_capacity(batch_comp_bytes as usize)
        } else {
            Vec::new()
        };
        let mut staged_offsets: Vec<(u64, usize)> = Vec::with_capacity(prepared.len());
        if use_disk {
            for p in &prepared {
                let off = batch_start_offset
                    .checked_add(packed_write.len() as u64)
                    .ok_or_else(|| CodecError::Backend("sparse segment offset overflow".into()))?;
                let len = p.encoded.payload.len();
                packed_write.extend_from_slice(&p.encoded.payload);
                staged_offsets.push((off, len));
            }
            if let Some(ref seg_file) = active_seg_file
                && !packed_write.is_empty()
            {
                let write_res: std::io::Result<()> = {
                    #[cfg(test)]
                    if self.fail_next_segment_write {
                        self.fail_next_segment_write = false;
                        Err(std::io::Error::other(
                            "injected sparse segment write failure",
                        ))
                    } else {
                        seg_file.write_all_at(&packed_write, batch_start_offset)
                    }
                    #[cfg(not(test))]
                    {
                        seg_file.write_all_at(&packed_write, batch_start_offset)
                    }
                };
                if let Err(e) = write_res {
                    let _ = seg_file.set_len(batch_start_offset);
                    if let Some((seg_p, seg_arc)) = newly_created_seg.take() {
                        drop(seg_arc);
                        let _ = fs::remove_file(seg_p);
                    }
                    return Err(CodecError::Backend(e.to_string()));
                }
                fadvise_dontneed_range(
                    seg_file.as_raw_fd(),
                    batch_start_offset,
                    packed_write.len() as u64,
                );
            }
        }

        // Write succeeded (or RAM-only): now apply planned evictions and commit layer state.
        for victim in &planned_victims {
            self.remove_layer(victim);
        }

        if !self.layers.contains_key(&skey) {
            let head_indices = (0..eff_n_kv_heads)
                .map(|_| DcBoxIndex::new(eff_head_dim, t_blk).expect("non-zero head_dim/block"))
                .collect();
            let (segment_path, segment_file) = match newly_created_seg.take() {
                Some((p, f)) => (Some(p), Some(f)),
                None => (None, None),
            };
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
        if let Some((seg_p, seg_f)) = newly_created_seg.take() {
            state.segment_path = Some(seg_p);
            state.segment_file = Some(seg_f);
        }
        if use_disk {
            state.segment_write_pos = batch_start_offset + packed_write.len() as u64;
        }

        let mut total_raw = 0u64;
        let mut total_comp = 0u64;
        let mut indexed = 0u32;

        // Account exact index RAM delta for the whole batch on the layer and store.
        state.ram_bytes += index_overhead_bytes;
        self.used_ram_bytes += index_overhead_bytes;

        for (
            idx_in_batch,
            PreparedSparseBlock {
                tok_off,
                per_head_keys,
                encoded,
            },
        ) in prepared.into_iter().enumerate()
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
                let (off, len) = staged_offsets[idx_in_batch];
                (None, off, len)
            } else {
                (Some(Arc::<[u8]>::from(encoded.payload)), 0, 0)
            };

            let blk_payload_ram = if payload.is_some() { comp_len } else { 0 };
            let blk_disk = if use_disk { comp_len } else { 0 };
            state.ram_bytes += blk_payload_ram;
            state.disk_bytes += blk_disk;
            self.used_ram_bytes += blk_payload_ram;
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

        Ok((indexed, total_raw, total_comp))
    }

    /// Purely read-only admission planner: simulates per-salt quota, RAM, and disk victim
    /// evictions without mutating `self`, returning `(keep_in_ram, victims_to_evict)` only when
    /// all hard limits can be satisfied.
    fn plan_admission_evictions(
        &self,
        skey: &SparseLayerKey,
        salt_hash: [u8; 32],
        index_overhead_bytes: u64,
        batch_comp_bytes: u64,
    ) -> Result<(bool, Vec<SparseLayerKey>), CodecError> {
        let full_ram_need = index_overhead_bytes
            .checked_add(batch_comp_bytes)
            .ok_or_else(|| CodecError::Backend("sparse RAM accounting overflow".into()))?;

        let mut sim_ram = self.used_ram_bytes;
        let mut sim_disk = self.used_disk_bytes;
        let mut sim_salt = self.salt_used_bytes.get(&salt_hash).copied().unwrap_or(0);
        let mut victims: Vec<SparseLayerKey> = Vec::new();
        let mut evicted: HashSet<SparseLayerKey> = HashSet::new();

        let sim_evict = |k: SparseLayerKey,
                         sim_ram: &mut u64,
                         sim_disk: &mut u64,
                         sim_salt: &mut u64,
                         victims: &mut Vec<SparseLayerKey>,
                         evicted: &mut HashSet<SparseLayerKey>| {
            if let Some(st) = self.layers.get(&k) {
                *sim_ram = sim_ram.saturating_sub(st.ram_bytes);
                *sim_disk = sim_disk.saturating_sub(st.disk_bytes);
                if k.salt_hash == salt_hash {
                    let comp_freed: u64 = st.blocks.iter().map(|b| b.comp_bytes).sum();
                    *sim_salt = sim_salt.saturating_sub(comp_freed);
                }
            }
            evicted.insert(k.clone());
            victims.push(k);
        };

        // 1. Per-salt quota check.
        if let Some(quota) = self.per_salt_quota_bytes {
            if batch_comp_bytes > quota {
                return Err(CodecError::Backend(format!(
                    "sparse batch {batch_comp_bytes} exceeds per-salt quota {quota}"
                )));
            }
            while sim_salt.saturating_add(batch_comp_bytes) > quota {
                let Some(v) = self
                    .lru_order
                    .iter()
                    .find(|k| k.salt_hash == salt_hash && *k != skey && !evicted.contains(*k))
                    .cloned()
                else {
                    return Err(CodecError::Backend(format!(
                        "sparse session exceeds per-salt quota {quota}"
                    )));
                };
                sim_evict(
                    v,
                    &mut sim_ram,
                    &mut sim_disk,
                    &mut sim_salt,
                    &mut victims,
                    &mut evicted,
                );
            }
        }

        // 2. RAM-only mode (no L2 directory configured).
        if self.l2_dir.is_none() {
            if full_ram_need > self.max_ram_bytes {
                return Err(CodecError::Backend(format!(
                    "sparse batch RAM {full_ram_need} exceeds max_ram_bytes {}",
                    self.max_ram_bytes
                )));
            }
            while sim_ram.saturating_add(full_ram_need) > self.max_ram_bytes {
                let Some(v) = self
                    .lru_order
                    .iter()
                    .find(|k| {
                        *k != skey
                            && !evicted.contains(*k)
                            && self.layers.get(*k).is_some_and(|st| st.ram_bytes > 0)
                    })
                    .cloned()
                else {
                    return Err(CodecError::Backend(format!(
                        "sparse store exceeds max_ram_bytes {}",
                        self.max_ram_bytes
                    )));
                };
                sim_evict(
                    v,
                    &mut sim_ram,
                    &mut sim_disk,
                    &mut sim_salt,
                    &mut victims,
                    &mut evicted,
                );
            }
            return Ok((true, victims));
        }

        let ram_cap = self.ram_tier_bytes.min(self.max_ram_bytes);

        // 3. Fast path: L1-RAM-first tier is enabled and already has headroom.
        if ram_cap > 0 && sim_ram.saturating_add(full_ram_need) <= ram_cap {
            return Ok((true, victims));
        }

        // 4. Attempt L2 disk placement; first ensure index metadata fits in RAM.
        if index_overhead_bytes > self.max_ram_bytes {
            return Err(CodecError::Backend(format!(
                "sparse index overhead {index_overhead_bytes} exceeds max_ram_bytes {}",
                self.max_ram_bytes
            )));
        }
        while sim_ram.saturating_add(index_overhead_bytes) > self.max_ram_bytes {
            let Some(v) = self
                .lru_order
                .iter()
                .find(|k| {
                    *k != skey
                        && !evicted.contains(*k)
                        && self.layers.get(*k).is_some_and(|st| st.ram_bytes > 0)
                })
                .cloned()
            else {
                return Err(CodecError::Backend(format!(
                    "sparse store exceeds max_ram_bytes {}",
                    self.max_ram_bytes
                )));
            };
            sim_evict(
                v,
                &mut sim_ram,
                &mut sim_disk,
                &mut sim_salt,
                &mut victims,
                &mut evicted,
            );
        }

        // Recompute whether RAM placement became possible after RAM eviction.
        if ram_cap > 0 && sim_ram.saturating_add(full_ram_need) <= ram_cap {
            return Ok((true, victims));
        }

        if let Some(max_disk) = self.max_disk_bytes {
            let can_fit_ram_tier = ram_cap > 0 && full_ram_need <= ram_cap;
            if batch_comp_bytes > max_disk && !can_fit_ram_tier {
                return Err(CodecError::Backend(format!(
                    "sparse batch {batch_comp_bytes} exceeds l2_max_bytes {max_disk}"
                )));
            }
            if batch_comp_bytes <= max_disk {
                while sim_disk.saturating_add(batch_comp_bytes) > max_disk {
                    let Some(v) = self
                        .lru_order
                        .iter()
                        .find(|k| {
                            *k != skey
                                && !evicted.contains(*k)
                                && self.layers.get(*k).is_some_and(|st| st.disk_bytes > 0)
                        })
                        .cloned()
                    else {
                        break;
                    };
                    sim_evict(
                        v,
                        &mut sim_ram,
                        &mut sim_disk,
                        &mut sim_salt,
                        &mut victims,
                        &mut evicted,
                    );
                    if ram_cap > 0 && sim_ram.saturating_add(full_ram_need) <= ram_cap {
                        return Ok((true, victims));
                    }
                }
            }
            if sim_disk.saturating_add(batch_comp_bytes) > max_disk {
                if can_fit_ram_tier {
                    while sim_ram.saturating_add(full_ram_need) > ram_cap {
                        let Some(v) = self
                            .lru_order
                            .iter()
                            .find(|k| {
                                *k != skey
                                    && !evicted.contains(*k)
                                    && self.layers.get(*k).is_some_and(|st| st.ram_bytes > 0)
                            })
                            .cloned()
                        else {
                            break;
                        };
                        sim_evict(
                            v,
                            &mut sim_ram,
                            &mut sim_disk,
                            &mut sim_salt,
                            &mut victims,
                            &mut evicted,
                        );
                    }
                    if sim_ram.saturating_add(full_ram_need) <= ram_cap {
                        return Ok((true, victims));
                    }
                }
                return Err(CodecError::Backend(format!(
                    "sparse batch {batch_comp_bytes} exceeds l2_max_bytes {max_disk}"
                )));
            }
        }

        Ok((false, victims))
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

    /// Plans a sparse cold-block query with optional cross-layer `hint_blocks`.
    ///
    /// `hint_blocks` are best-effort: primary per-head DC-Box candidates and their expanded
    /// token spans are admitted first, and any valid in-bounds `hint_blocks` not already
    /// selected are appended up to the remaining `max_blocks` capacity.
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
                planned_decoded_bytes: 0,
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

        let n_blocks = state.blocks.len();
        let total_blocks = n_blocks as u32;
        let eff_max_blocks = max_blocks.min(n_blocks);
        if n_blocks == 0 || eff_max_blocks == 0 {
            return Ok(SparseQueryPlan {
                total_blocks,
                selected_blocks: Vec::new(),
                token_spans: Vec::new(),
                jobs: Vec::new(),
                planned_decoded_bytes: 0,
                head_dim: state.head_dim,
                n_kv_heads: state.n_kv_heads,
            });
        }

        // Bound candidate budgets both by the layer's actual block count and by a hard
        // per-query work cap proportional to `eff_max_blocks` so batched RPCs cannot trigger
        // full-index candidate sorting while holding the shared daemon state mutex.
        let cand_cap = eff_max_blocks
            .saturating_mul(4)
            .clamp(16, MAX_SPARSE_CANDIDATES_PER_QUERY)
            .min(n_blocks);
        let eff_top_ub = top_ub.min(cand_cap);
        let eff_top_mid = top_mid.min(cand_cap);
        let per_head_ub = if eff_top_ub == 0 {
            0
        } else {
            eff_top_ub.max(4).min(cand_cap)
        };
        let per_head_mid = if eff_top_mid == 0 {
            0
        } else {
            eff_top_mid.max(2).min(cand_cap)
        };
        let keep_cands = eff_top_ub.saturating_add(eff_top_mid).min(cand_cap);

        // Query each KV head independently and rank by each head's excess margin above its own
        // candidate floor (`UB_h(b) - floor_h`). Retrieval heads exhibit sharp positive spikes
        // above their background, whereas flat non-retrieval heads have near-zero excess margin.
        let cands: Vec<usize> = if keep_cands > 0 {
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
            ranked
                .into_iter()
                .take(keep_cands)
                .map(|(bidx, _)| bidx)
                .collect()
        } else {
            Vec::new()
        };

        let mut hit_tokens = Vec::with_capacity(cands.len().saturating_mul(2));
        for &bidx in &cands {
            let blk = &state.blocks[bidx];
            hit_tokens.push(blk.token_offset);
            hit_tokens.push(blk.token_offset + u32::from(blk.token_count).saturating_sub(1));
        }
        let spans = expand_token_spans(&hit_tokens, state.total_tokens, expand_lo, expand_hi);

        let mut selected =
            Vec::with_capacity(eff_max_blocks.min(cands.len().saturating_mul(2).saturating_add(4)));
        let mut seen = HashSet::with_capacity(eff_max_blocks.min(64));
        for &bidx in &cands {
            if selected.len() >= eff_max_blocks {
                break;
            }
            if seen.insert(bidx) {
                selected.push(bidx as u32);
            }
        }
        // O(log N) binary-search span-to-block mapping (scales cleanly to 65,536+ blocks at 1M tokens)
        for &(lo, hi) in &spans {
            if selected.len() >= eff_max_blocks {
                break;
            }
            let start_idx = state
                .blocks
                .partition_point(|b| b.token_offset + u32::from(b.token_count) <= lo);
            for (bidx, blk) in state.blocks.iter().enumerate().skip(start_idx) {
                if selected.len() >= eff_max_blocks || blk.token_offset >= hi {
                    break;
                }
                if seen.insert(bidx) {
                    selected.push(bidx as u32);
                }
            }
        }
        // Best-effort union of any valid cross-layer scout block-ID hints within remaining capacity.
        for &hb in hint_blocks {
            if selected.len() >= eff_max_blocks {
                break;
            }
            let bidx = hb as usize;
            if bidx < n_blocks && seen.insert(bidx) {
                selected.push(hb);
            }
        }
        // Preserve chronological token order so downstream attention sees monotonic RoPE positions.
        selected.sort_unstable();

        let mut planned_decoded_bytes = 0usize;
        let mut jobs = Vec::with_capacity(selected.len());
        for &bidx in &selected {
            let blk = &state.blocks[bidx as usize];
            planned_decoded_bytes = planned_decoded_bytes
                .checked_add(blk.raw_bytes)
                .ok_or_else(|| CodecError::Backend("sparse decode byte size overflow".into()))?;
            jobs.push(SparseDecodeJob {
                token_offset: blk.token_offset,
                codec: blk.codec,
                raw_bytes: blk.raw_bytes,
                payload: blk.payload.as_ref().map(Arc::clone),
                segment_file: state.segment_file.clone(),
                disk_offset: blk.disk_offset,
                disk_len: blk.disk_len,
            });
        }

        Ok(SparseQueryPlan {
            total_blocks,
            selected_blocks: selected,
            token_spans: spans,
            jobs,
            planned_decoded_bytes,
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

fn create_sparse_segment(
    dir: &Path,
    salt_hash: [u8; 32],
    session_id: &str,
    layer_id: u16,
    generation: u64,
) -> Result<(PathBuf, File), CodecError> {
    let sdir = dir.join(format!("sparse_{:02x}{:02x}", salt_hash[0], salt_hash[1]));
    fs::create_dir_all(&sdir).map_err(|e| CodecError::Backend(e.to_string()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&sdir, fs::Permissions::from_mode(0o700));
    }
    let salt_hex = blake3::Hash::from(salt_hash).to_hex();
    let sess_hex = blake3::hash(session_id.as_bytes()).to_hex();
    let seg_p = sdir.join(format!(
        "{salt_hex}_{sess_hex}_l{layer_id}_g{generation}.sseg"
    ));
    let f = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(&seg_p)
        .map_err(|e| CodecError::Backend(e.to_string()))?;
    Ok((seg_p, f))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "shardiokv_sparse_test_{tag}_{}_{ns}",
            std::process::id()
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn make_block(n_kv_heads: usize, t_blk: usize, head_dim: usize, val: f32) -> Vec<u8> {
        let bf = (val.to_bits() >> 16) as u16;
        let elems = 2 * n_kv_heads * t_blk * head_dim;
        let mut out = Vec::with_capacity(elems * 2);
        for _ in 0..elems {
            out.extend_from_slice(&bf.to_le_bytes());
        }
        out
    }

    #[test]
    fn salt_prefix_collision_is_isolated_on_spill_retrieve_and_purge() {
        // Find two distinct salts whose BLAKE3 hashes share the exact same 16-bit prefix.
        let mut seen: HashMap<[u8; 2], Vec<u8>> = HashMap::new();
        let mut pair: Option<(Vec<u8>, Vec<u8>)> = None;
        for i in 0u64..1_000_000 {
            let cand = format!("salt-probe-{i}").into_bytes();
            let h = *blake3::hash(&cand).as_bytes();
            let pfx = [h[0], h[1]];
            if let Some(prev) = seen.insert(pfx, cand.clone()) {
                pair = Some((prev, cand));
                break;
            }
        }
        let (salt_a, salt_b) = pair.expect("birthday collision on 16-bit prefix");
        assert_ne!(salt_a, salt_b);

        let dir = temp_dir("salt_coll");
        let mut store =
            SparseSessionStore::new(16, 2, Some(dir.clone()), 64 * 1024 * 1024, None, None);
        let blk_a = make_block(2, 4, 16, 1.5);
        let blk_b = make_block(2, 4, 16, -2.5);

        store
            .append_blocks(
                "same-session",
                &salt_a,
                [0xAA; 32],
                0,
                16,
                2,
                std::slice::from_ref(&blk_a),
                0,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();
        store
            .append_blocks(
                "same-session",
                &salt_b,
                [0xAA; 32],
                0,
                16,
                2,
                std::slice::from_ref(&blk_b),
                0,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();

        let q = vec![1.0f32; 32];
        let qa = store
            .query_blocks("same-session", &salt_a, 0, &q, 4, 2, 0, 0, 4, None)
            .unwrap();
        let qb = store
            .query_blocks("same-session", &salt_b, 0, &q, 4, 2, 0, 0, 4, None)
            .unwrap();
        assert_eq!(qa.decoded_blocks, vec![blk_a]);
        assert_eq!(qb.decoded_blocks, vec![blk_b.clone()]);

        // Purging salt A must NOT unlink or corrupt salt B's segment file.
        assert_eq!(store.purge_salt(&salt_a), 1);
        let qa_after = store
            .query_blocks("same-session", &salt_a, 0, &q, 4, 2, 0, 0, 4, None)
            .unwrap();
        assert!(qa_after.decoded_blocks.is_empty());
        let qb_after = store
            .query_blocks("same-session", &salt_b, 0, &q, 4, 2, 0, 0, 4, None)
            .unwrap();
        assert_eq!(qb_after.decoded_blocks, vec![blk_b]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_segment_write_rolls_back_first_spill_and_subsequent_append() {
        let dir = temp_dir("rollback");
        let mut store =
            SparseSessionStore::new(16, 2, Some(dir.clone()), 64 * 1024 * 1024, None, None);
        let blk0 = make_block(2, 4, 16, 1.0);
        let blk1 = make_block(2, 4, 16, 2.0);
        let blk2 = make_block(2, 4, 16, 3.0);

        // 1. Fail on first spill (brand-new layer).
        store.fail_next_segment_write = true;
        let err = store.append_blocks(
            "s-rb",
            b"salt-rb",
            [0x11; 32],
            0,
            16,
            2,
            std::slice::from_ref(&blk0),
            0,
            4,
            CodecId::Passthrough,
            None,
        );
        assert!(err.is_err());
        assert_eq!(store.used_ram_bytes, 0);
        assert_eq!(store.used_disk_bytes, 0);
        assert!(store.layers.is_empty());

        // 2. Now succeed on first spill.
        store
            .append_blocks(
                "s-rb",
                b"salt-rb",
                [0x11; 32],
                0,
                16,
                2,
                std::slice::from_ref(&blk0),
                0,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();
        let ram_after_1 = store.used_ram_bytes;
        let disk_after_1 = store.used_disk_bytes;

        // 3. Fail on second append to the same layer -> counters, metadata, and file offset stay exact.
        store.fail_next_segment_write = true;
        let err2 = store.append_blocks(
            "s-rb",
            b"salt-rb",
            [0x11; 32],
            0,
            16,
            2,
            std::slice::from_ref(&blk1),
            4,
            4,
            CodecId::Passthrough,
            None,
        );
        assert!(err2.is_err());
        assert_eq!(store.used_ram_bytes, ram_after_1);
        assert_eq!(store.used_disk_bytes, disk_after_1);

        // 4. Subsequent append writes cleanly at the rolled-back offset and both blocks read back.
        store
            .append_blocks(
                "s-rb",
                b"salt-rb",
                [0x11; 32],
                0,
                16,
                2,
                std::slice::from_ref(&blk2),
                4,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();
        let q = vec![1.0f32; 32];
        let out = store
            .query_blocks("s-rb", b"salt-rb", 0, &q, 4, 2, 0, 0, 4, None)
            .unwrap();
        assert_eq!(out.total_blocks, 2);
        assert_eq!(out.decoded_blocks, vec![blk0, blk2]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ram_and_disk_hard_limits_enforced_and_victims_targeted() {
        let dir = temp_dir("limits");
        let blk = make_block(2, 4, 16, 1.0); // 512 bytes raw
        let blk_len = blk.len() as u64;

        // Hard disk cap fits exactly 1 block (512B), RAM tier fits 1 block + layer & index/superbox RAM.
        let one_blk_idx_ram = sparse_batch_index_ram_bytes(16, 2, 0, 1).unwrap()
            + sparse_new_layer_ram_bytes("s-ram".len(), 2).unwrap();
        let mut store =
            SparseSessionStore::new(16, 2, Some(dir.clone()), 1024 * 1024, Some(blk_len), None)
                .with_ram_tier_bytes(blk_len + one_blk_idx_ram + 64);

        // `with_ram_tier_bytes` must NEVER raise the configured hard `max_ram_bytes` ceiling.
        let clamped =
            SparseSessionStore::new(16, 2, Some(dir.clone()), 2 * 1024 * 1024, None, None)
                .with_ram_tier_bytes(64 * 1024 * 1024);
        assert_eq!(clamped.max_ram_bytes, 2 * 1024 * 1024);
        assert_eq!(clamped.ram_tier_bytes, 2 * 1024 * 1024);

        // Zero-byte RAM ceiling must be preserved verbatim (never silently raised to 1 MiB).
        let zero_cap = SparseSessionStore::new(16, 2, Some(dir.clone()), 0, None, None);
        assert_eq!(zero_cap.max_ram_bytes, 0);
        let mut zero_cap = zero_cap;
        assert!(
            zero_cap
                .append_blocks(
                    "zero-s",
                    b"t",
                    [1; 32],
                    0,
                    16,
                    2,
                    std::slice::from_ref(&blk),
                    0,
                    4,
                    CodecId::Passthrough,
                    None,
                )
                .is_err()
        );

        // Actual resident index heap allocations across many disk-backed D=128 H=8 layers must
        // stay strictly <= accounted `used_ram_bytes` <= configured 1 MiB ceiling.
        let big_blk = make_block(8, 4, 128, 1.0);
        let ram_limit = 1024 * 1024u64;
        let mut many = SparseSessionStore::new(128, 8, Some(dir.clone()), ram_limit, None, None);
        for i in 0..80u32 {
            many.append_blocks(
                &format!("layer-sess-{i}"),
                b"t",
                [2; 32],
                0,
                128,
                8,
                std::slice::from_ref(&big_blk),
                0,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();
        }
        let actual_index_heap: u64 = many
            .layers
            .values()
            .map(|st| {
                let idx_h: usize = st
                    .head_indices
                    .iter()
                    .map(|ix| ix.actual_heap_bytes())
                    .sum();
                let blk_v = st.blocks.capacity() * std::mem::size_of::<StoredSparseBlock>();
                (idx_h + blk_v) as u64
            })
            .sum();
        assert!(
            actual_index_heap <= many.used_ram_bytes,
            "actual heap {actual_index_heap} exceeded accounted used_ram_bytes {}",
            many.used_ram_bytes
        );
        assert!(
            many.used_ram_bytes <= ram_limit,
            "used_ram_bytes {} exceeded hard limit {ram_limit}",
            many.used_ram_bytes
        );

        // Empty append must be rejected without creating persistent layer state.
        let empty_res = store.append_blocks(
            "empty-sess",
            b"t",
            [1; 32],
            0,
            16,
            2,
            &[],
            0,
            4,
            CodecId::Passthrough,
            None,
        );
        assert!(empty_res.is_err());
        assert!(store.layers.is_empty());
        assert_eq!(store.used_ram_bytes, 0);

        // Layer 0 lands in RAM tier and accounts for both leaf DC-Box and FP32 Super-Box buffers.
        store
            .append_blocks(
                "s-ram",
                b"t",
                [1; 32],
                0,
                16,
                2,
                std::slice::from_ref(&blk),
                0,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();
        assert_eq!(store.used_disk_bytes, 0);
        assert!(
            store.used_ram_bytes >= blk_len + one_blk_idx_ram,
            "RAM accounting must include leaf + FP32 super-box + block metadata overhead"
        );

        // Layer 1 spills to disk (uses all of `max_disk_bytes`).
        store
            .append_blocks(
                "s-disk-1",
                b"t",
                [1; 32],
                0,
                16,
                2,
                std::slice::from_ref(&blk),
                0,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();
        assert_eq!(store.used_disk_bytes, blk_len);

        // Layer 2 needs disk -> MUST evict `s-disk-1` (disk-bearing), NOT `s-ram` (pure RAM)!
        store
            .append_blocks(
                "s-disk-2",
                b"t",
                [1; 32],
                0,
                16,
                2,
                std::slice::from_ref(&blk),
                0,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();
        let q = vec![1.0f32; 32];
        assert_eq!(
            store
                .query_blocks("s-ram", b"t", 0, &q, 2, 1, 0, 0, 2, None)
                .unwrap()
                .total_blocks,
            1,
            "pure-RAM layer should not be evicted to free disk space"
        );
        assert_eq!(
            store
                .query_blocks("s-disk-1", b"t", 0, &q, 2, 1, 0, 0, 2, None)
                .unwrap()
                .total_blocks,
            0
        );

        // Growing a single remaining layer beyond hard `max_disk_bytes` (with RAM tier also full)
        // when no victim can make room must be rejected rather than silently exceeding limits.
        let mut tight =
            SparseSessionStore::new(16, 2, Some(dir.clone()), 1024 * 1024, Some(blk_len), None);
        tight
            .append_blocks(
                "only",
                b"t",
                [1; 32],
                0,
                16,
                2,
                std::slice::from_ref(&blk),
                0,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();
        let over = tight.append_blocks(
            "only",
            b"t",
            [1; 32],
            0,
            16,
            2,
            std::slice::from_ref(&blk),
            4,
            4,
            CodecId::Passthrough,
            None,
        );
        assert!(
            over.is_err(),
            "growing single layer past max_disk_bytes must fail"
        );
        assert!(tight.used_disk_bytes <= blk_len);

        // Rejected admission (oversized batch) must NEVER evict an unrelated existing session!
        let mut iso =
            SparseSessionStore::new(16, 2, Some(dir.clone()), 1024 * 1024, Some(blk_len), None);
        iso.append_blocks(
            "sess-a",
            b"t",
            [1; 32],
            0,
            16,
            2,
            std::slice::from_ref(&blk),
            0,
            4,
            CodecId::Passthrough,
            None,
        )
        .unwrap();
        let rej_b = iso.append_blocks(
            "sess-b",
            b"t",
            [1; 32],
            0,
            16,
            2,
            &[blk.clone(), blk.clone()],
            0,
            4,
            CodecId::Passthrough,
            None,
        );
        assert!(rej_b.is_err());
        assert_eq!(
            iso.query_blocks("sess-a", b"t", 0, &q, 2, 1, 0, 0, 2, None)
                .unwrap()
                .total_blocks,
            1,
            "rejected admission for sess-b must not evict sess-a"
        );

        // Failed segment write must ALSO preserve planned victims (sess-a stays intact)!
        iso.fail_next_segment_write = true;
        let fail_w = iso.append_blocks(
            "sess-c",
            b"t",
            [1; 32],
            0,
            16,
            2,
            std::slice::from_ref(&blk),
            0,
            4,
            CodecId::Passthrough,
            None,
        );
        assert!(fail_w.is_err());
        assert_eq!(
            iso.query_blocks("sess-a", b"t", 0, &q, 2, 1, 0, 0, 2, None)
                .unwrap()
                .total_blocks,
            1,
            "failed segment write for sess-c must not evict sess-a"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_query_handles_extreme_candidates_and_saturated_hints() {
        let mut store = SparseSessionStore::new(16, 2, None, 64 * 1024 * 1024, None, None);
        let blocks: Vec<Vec<u8>> = (0..6)
            .map(|i| make_block(2, 4, 16, (i + 1) as f32))
            .collect();
        store
            .append_blocks(
                "s",
                b"k",
                [0; 32],
                0,
                16,
                2,
                &blocks,
                0,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();

        let q = vec![1.0f32; 32];
        // Extreme top_ub/top_mid must clamp cleanly without panic or OOM.
        let plan = store
            .plan_query_with_hints("s", b"k", 0, &q, usize::MAX, usize::MAX, 0, 0, 3, &[5, 99])
            .unwrap();
        assert_eq!(plan.selected_blocks.len(), 3);
        assert_eq!(plan.planned_decoded_bytes, 3 * blocks[0].len());

        // Hints-only query (top_ub=0, top_mid=0) selects valid hints within max_blocks.
        let hint_only = store
            .plan_query_with_hints("s", b"k", 0, &q, 0, 0, 0, 0, 2, &[4, 1, 999, 4])
            .unwrap();
        assert_eq!(hint_only.selected_blocks, vec![1, 4]);
    }

    #[test]
    fn rejects_mismatched_model_digest_and_non_monotonic_token_offsets() {
        let mut store = SparseSessionStore::new(16, 2, None, 64 * 1024 * 1024, None, None);
        let blk_a = make_block(2, 4, 16, 1.0);
        let blk_b = make_block(2, 4, 16, 2.0);
        let model_a = [0x11; 32];
        let model_b = [0x22; 32];

        // 0 tokens_per_block must be rejected.
        assert!(
            store
                .append_blocks(
                    "sess",
                    b"salt",
                    model_a,
                    0,
                    16,
                    2,
                    std::slice::from_ref(&blk_a),
                    0,
                    0,
                    CodecId::Passthrough,
                    None,
                )
                .is_err()
        );

        // Initial append under model_a at offset 16 succeeds.
        store
            .append_blocks(
                "sess",
                b"salt",
                model_a,
                0,
                16,
                2,
                std::slice::from_ref(&blk_a),
                16,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();

        // Appending under a DIFFERENT model_digest to the same (sess, salt, layer) MUST fail!
        let mismatch = store.append_blocks(
            "sess",
            b"salt",
            model_b,
            0,
            16,
            2,
            std::slice::from_ref(&blk_b),
            20,
            4,
            CodecId::Passthrough,
            None,
        );
        assert!(mismatch.is_err(), "model_digest mismatch must be rejected");

        // Appending an out-of-order or overlapping token_offset (< 20) MUST fail!
        assert!(
            store
                .append_blocks(
                    "sess",
                    b"salt",
                    model_a,
                    0,
                    16,
                    2,
                    std::slice::from_ref(&blk_b),
                    0,
                    4,
                    CodecId::Passthrough,
                    None,
                )
                .is_err(),
            "earlier token_offset must be rejected"
        );
        assert!(
            store
                .append_blocks(
                    "sess",
                    b"salt",
                    model_a,
                    0,
                    16,
                    2,
                    std::slice::from_ref(&blk_b),
                    18,
                    4,
                    CodecId::Passthrough,
                    None,
                )
                .is_err(),
            "overlapping token_offset must be rejected"
        );

        // Chronological append under matching model_a succeeds, and purge_model(model_a) clears all.
        store
            .append_blocks(
                "sess",
                b"salt",
                model_a,
                0,
                16,
                2,
                std::slice::from_ref(&blk_b),
                20,
                4,
                CodecId::Passthrough,
                None,
            )
            .unwrap();
        assert_eq!(store.purge_model(model_b), 0);
        assert_eq!(store.purge_model(model_a), 2);
    }
}
