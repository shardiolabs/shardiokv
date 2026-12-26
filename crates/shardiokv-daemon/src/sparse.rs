//! Phase 2 Sparse Cold-KV Store: `DC-Box` (`B=16` `[bmin, bmax, bscale]` + midpoint)
//! paired with compressed L1/L2 NVMe block storage and strict `cache_salt` isolation.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;

use shardiokv_core::{
    ChannelKind, CodecError, CodecId, DcBoxIndex, EncodedChunk, expand_token_spans,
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
    payload: Option<Vec<u8>>,
    disk_path: Option<PathBuf>,
}

struct SparseLayerState {
    index: DcBoxIndex,
    blocks: Vec<StoredSparseBlock>,
    total_tokens: u32,
}

/// Result returned by [`SparseSessionStore::query_blocks`].
pub struct SparseQueryOutput {
    pub total_blocks: u32,
    pub selected_blocks: Vec<u32>,
    pub token_spans: Vec<(u32, u32)>,
    pub decoded_blocks: Vec<Vec<u8>>,
}

/// Manages `DC-Box`-indexed compressed cold KV blocks per `(session_id, cache_salt, layer_id)`.
pub struct SparseSessionStore {
    dim: usize,
    n_kv_heads: usize,
    head_dim: usize,
    l2_dir: Option<PathBuf>,
    layers: HashMap<SparseLayerKey, SparseLayerState>,
}

impl SparseSessionStore {
    pub fn new(head_dim: usize, n_kv_heads: usize, l2_dir: Option<PathBuf>) -> Self {
        Self {
            dim: head_dim * n_kv_heads,
            n_kv_heads,
            head_dim,
            l2_dir,
            layers: HashMap::new(),
        }
    }

    /// Appends one or more cold KV blocks (`[2, H, T_blk, D]` BF16 each), indexes Keys via
    /// exact `DC-Box`, compresses the full K+V block with the active codec, and spills to
    /// `0600` L2 NVMe (`POSIX_FADV_DONTNEED`) when `l2_dir` is enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn append_blocks(
        &mut self,
        session_id: &str,
        cache_salt: &[u8],
        layer_id: u16,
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
        let dim = self.dim;
        let state = self.layers.entry(skey).or_insert_with(|| SparseLayerState {
            index: DcBoxIndex::new(dim, t_blk).expect("non-zero dim/block"),
            blocks: Vec::new(),
            total_tokens: 0,
        });

        let mut total_raw = 0u64;
        let mut total_comp = 0u64;
        let mut indexed = 0u32;

        for (bi, raw) in blocks_raw.iter().enumerate() {
            let tok_off = base_token_offset + (bi as u32) * u32::from(tokens_per_block);
            // Extract Key vectors [t_blk, H*D] f32 from the K-half of `[2, H, t_blk, D]` BF16
            let keys_f32 = extract_keys_f32(raw, self.n_kv_heads, t_blk, self.head_dim)?;
            state
                .index
                .push_f32_block(&keys_f32, tok_off)
                .map_err(|e| CodecError::Backend(e.to_string()))?;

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
                    self.head_dim,
                    self.n_kv_heads,
                )?
            };

            total_raw += encoded.raw_bytes as u64;
            total_comp += encoded.payload.len() as u64;

            let block_idx = state.blocks.len();
            let (payload, disk_path) = if let Some(dir) = &self.l2_dir {
                let sdir = dir.join(format!("sparse_{:02x}{:02x}", salt_hash[0], salt_hash[1]));
                fs::create_dir_all(&sdir).map_err(|e| CodecError::Backend(e.to_string()))?;
                let p = sdir.join(format!("{session_id}_l{layer_id}_b{block_idx}.sblk"));
                let mut f = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .mode(0o600)
                    .open(&p)
                    .map_err(|e| CodecError::Backend(e.to_string()))?;
                f.write_all(&encoded.payload)
                    .map_err(|e| CodecError::Backend(e.to_string()))?;
                let _ = f.sync_data();
                fadvise_dontneed(f.as_raw_fd());
                (None, Some(p))
            } else {
                (Some(encoded.payload), None)
            };

            state.blocks.push(StoredSparseBlock {
                token_offset: tok_off,
                token_count: tokens_per_block,
                codec: encoded.codec,
                raw_bytes: encoded.raw_bytes,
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

    /// Queries the `DC-Box` index (`UB U Midpoint`), expands cross-block spans `[expand_lo, expand_hi]`,
    /// decodes ONLY surviving compressed blocks from L1/L2 NVMe, and returns decoded blocks.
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
        let salt_hash = *blake3::hash(cache_salt).as_bytes();
        let skey = SparseLayerKey {
            session_id: session_id.to_string(),
            salt_hash,
            layer_id,
        };
        let Some(state) = self.layers.get(&skey) else {
            return Ok(SparseQueryOutput {
                total_blocks: 0,
                selected_blocks: Vec::new(),
                token_spans: Vec::new(),
                decoded_blocks: Vec::new(),
            });
        };

        let total_blocks = state.blocks.len() as u32;
        let cands = state
            .index
            .select_candidates(query, top_ub, top_mid)
            .map_err(|e| CodecError::Backend(e.to_string()))?;

        // Build representative token hits at block boundaries so cross-block spans include neighbor blocks
        let mut hit_tokens = Vec::with_capacity(cands.len() * 2);
        for &bidx in &cands {
            let blk = &state.blocks[bidx];
            hit_tokens.push(blk.token_offset);
            hit_tokens.push(blk.token_offset + u32::from(blk.token_count).saturating_sub(1));
        }
        let spans = expand_token_spans(&hit_tokens, state.total_tokens, expand_lo, expand_hi);

        // Expand candidate block set with any block intersecting coalesced spans, capped by max_blocks
        let mut selected = Vec::new();
        let mut seen = vec![false; state.blocks.len()];
        for &bidx in &cands {
            if selected.len() >= max_blocks {
                break;
            }
            if !seen[bidx] {
                seen[bidx] = true;
                selected.push(bidx as u32);
            }
        }
        for &(lo, hi) in &spans {
            for (bidx, blk) in state.blocks.iter().enumerate() {
                if selected.len() >= max_blocks {
                    break;
                }
                let b_lo = blk.token_offset;
                let b_hi = b_lo + u32::from(blk.token_count);
                if b_lo < hi && b_hi > lo && !seen[bidx] {
                    seen[bidx] = true;
                    selected.push(bidx as u32);
                }
            }
        }

        let mut decoded_blocks = Vec::with_capacity(selected.len());
        for &bidx in &selected {
            let blk = &state.blocks[bidx as usize];
            let payload = if let Some(buf) = &blk.payload {
                buf.clone()
            } else if let Some(path) = &blk.disk_path {
                let f = OpenOptions::new()
                    .read(true)
                    .open(path)
                    .map_err(|e| CodecError::Backend(e.to_string()))?;
                let bytes = fs::read(path).map_err(|e| CodecError::Backend(e.to_string()))?;
                fadvise_dontneed(f.as_raw_fd());
                bytes
            } else {
                return Err(CodecError::Backend("missing sparse block storage".into()));
            };

            let enc = EncodedChunk {
                codec: blk.codec,
                channel: ChannelKind::AttentionKv,
                raw_bytes: blk.raw_bytes,
                payload,
            };
            let decoded = if blk.codec == CodecId::KvtcPerLayer {
                let k = kvtc.ok_or_else(|| CodecError::Backend("missing KVTC calib".into()))?;
                k.decode_layer(&enc, Some(blk.token_offset))?
            } else {
                decode_with_codec(&enc, self.head_dim, self.n_kv_heads)?
            };
            decoded_blocks.push(decoded);
        }

        Ok(SparseQueryOutput {
            total_blocks,
            selected_blocks: selected,
            token_spans: spans,
            decoded_blocks,
        })
    }

    pub fn purge_salt(&mut self, cache_salt: &[u8]) -> u64 {
        let salt_hash = *blake3::hash(cache_salt).as_bytes();
        let keys: Vec<SparseLayerKey> = self
            .layers
            .keys()
            .filter(|k| k.salt_hash == salt_hash)
            .cloned()
            .collect();
        let mut removed = 0u64;
        for k in keys {
            if let Some(st) = self.layers.remove(&k) {
                for blk in st.blocks {
                    if let Some(p) = blk.disk_path {
                        let _ = fs::remove_file(p);
                    }
                    removed += 1;
                }
            }
        }
        removed
    }
}

fn extract_keys_f32(
    raw: &[u8],
    n_kv_heads: usize,
    t_blk: usize,
    head_dim: usize,
) -> Result<Vec<f32>, CodecError> {
    let d_cat = n_kv_heads * head_dim;
    let expected = 2 * t_blk * d_cat * 2;
    if raw.len() != expected {
        return Err(CodecError::Backend(format!(
            "sparse block len {} != expected {expected} (2 * {t_blk} * {n_kv_heads} * {head_dim} * 2)",
            raw.len()
        )));
    }
    let mut out = vec![0.0f32; t_blk * d_cat];
    // Input is [2, H, T, D] BF16 -> take K half (first half) and transpose to [T, H*D] f32
    for h in 0..n_kv_heads {
        for t in 0..t_blk {
            for d in 0..head_dim {
                let src = ((h * t_blk + t) * head_dim + d) * 2;
                let dst = (t * n_kv_heads + h) * head_dim + d;
                let bits = u16::from_le_bytes([raw[src], raw[src + 1]]);
                out[dst] = f32::from_bits(u32::from(bits) << 16);
            }
        }
    }
    Ok(out)
}

fn fadvise_dontneed(fd: i32) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = fd;
}
