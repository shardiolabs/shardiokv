//! Dual-Channel Exact Box-Bound (`DC-Box`) block index for sparse cold-KV retrieval.
//!
//! Each `B`-token block (default `B = 16`) stores a compact per-dimension `[bmin, bmax]`
//! int8 bounding box plus a single FP32/FP16 scale (`bscale`):
//!
//! - **Channel A (Exact Upper Bound):**
//!   `UB(q, b) = bscale * sum_d (max(q_d, 0) * bmax[d] + min(q_d, 0) * bmin[d])`
//!   Guarantees `UB(q, b) >= max_{t in b} dot(q, k_hat_t)` with zero underestimation,
//!   ensuring isolated single-token needles are never averaged out.
//! - **Channel B (Midpoint Centroid, zero extra bytes):**
//!   `Mid(q, b) = 0.5 * bscale * sum_d (q_d * (bmin[d] + bmax[d]))`
//!   Filters high-variance noise blocks for multi-token semantic passages.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default tokens per `DC-Box` bounding block.
pub const DEFAULT_BOX_BLOCK_SIZE: usize = 16;

/// Errors raised while constructing or deserializing a [`DcBoxIndex`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum DcBoxError {
    #[error("dimension must be > 0")]
    ZeroDim,
    #[error("key buffer length {len} is not a non-zero multiple of dim {dim}")]
    InvalidKeyBuffer { len: usize, dim: usize },
    #[error("query length {got} does not match index dim {expected}")]
    QueryDimMismatch { expected: usize, got: usize },
    #[error("corrupt .box binary payload: {0}")]
    CorruptBinary(&'static str),
}

/// One packed `B`-token bounding box (`[bmin, bmax]` in `i8` + `bscale`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DcBoxEntry {
    pub token_offset: u32,
    pub token_count: u16,
    pub bscale: f32,
    pub bmin: Vec<i8>,
    pub bmax: Vec<i8>,
}

impl DcBoxEntry {
    /// Builds an exact bounding box from `n_tokens` contiguous key vectors (`keys.len() == n_tokens * dim`).
    ///
    /// Also returns the quantized `i8` keys (`n_tokens * dim`) so callers can verify exact
    /// inner products or store them directly.
    pub fn from_f32_block(
        keys: &[f32],
        dim: usize,
        token_offset: u32,
    ) -> Result<(Self, Vec<i8>), DcBoxError> {
        if dim == 0 {
            return Err(DcBoxError::ZeroDim);
        }
        if keys.is_empty() || !keys.len().is_multiple_of(dim) {
            return Err(DcBoxError::InvalidKeyBuffer {
                len: keys.len(),
                dim,
            });
        }
        let n_tokens = keys.len() / dim;
        let absmax = keys.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let bscale = if absmax > 1e-12 { absmax / 127.0 } else { 1.0 };
        let inv_scale = 1.0 / bscale;

        let mut qkeys = Vec::with_capacity(keys.len());
        let mut bmin = vec![i8::MAX; dim];
        let mut bmax = vec![i8::MIN; dim];

        for t in 0..n_tokens {
            let row = &keys[t * dim..(t + 1) * dim];
            for d in 0..dim {
                let q = (row[d] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                qkeys.push(q);
                if q < bmin[d] {
                    bmin[d] = q;
                }
                if q > bmax[d] {
                    bmax[d] = q;
                }
            }
        }

        let token_count = u16::try_from(n_tokens).unwrap_or(u16::MAX);
        Ok((
            Self {
                token_offset,
                token_count,
                bscale,
                bmin,
                bmax,
            },
            qkeys,
        ))
    }

    /// Channel A: mathematically rigorous upper bound on `max_{t in b} dot(q, k_hat_t)`.
    #[must_use]
    pub fn upper_bound(&self, query: &[f32]) -> f32 {
        let mut acc = 0.0f32;
        for ((&q, &lo), &hi) in query.iter().zip(&self.bmin).zip(&self.bmax) {
            if q >= 0.0 {
                acc += q * f32::from(hi);
            } else {
                acc += q * f32::from(lo);
            }
        }
        acc * self.bscale
    }

    /// Channel B: box midpoint centroid score (zero extra storage bytes).
    #[must_use]
    pub fn midpoint_score(&self, query: &[f32]) -> f32 {
        let mut acc = 0.0f32;
        for ((&q, &lo), &hi) in query.iter().zip(&self.bmin).zip(&self.bmax) {
            acc += q * (f32::from(lo) + f32::from(hi));
        }
        acc * (0.5 * self.bscale)
    }

    /// Serialized byte footprint of one box entry on disk.
    #[must_use]
    pub fn disk_bytes(&self) -> usize {
        // token_offset(4) + token_count(2) + pad(2) + bscale(4) + bmin(D) + bmax(D)
        12 + self.bmin.len() + self.bmax.len()
    }
}

/// Compact sidecar `.box` index for one KV layer/head group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DcBoxIndex {
    pub dim: usize,
    pub block_size: usize,
    pub entries: Vec<DcBoxEntry>,
}

impl DcBoxIndex {
    pub fn new(dim: usize, block_size: usize) -> Result<Self, DcBoxError> {
        if dim == 0 || block_size == 0 {
            return Err(DcBoxError::ZeroDim);
        }
        Ok(Self {
            dim,
            block_size,
            entries: Vec::new(),
        })
    }

    /// Appends a new block of keys (`<= block_size` tokens) and returns its quantized `i8` keys.
    pub fn push_f32_block(
        &mut self,
        keys: &[f32],
        token_offset: u32,
    ) -> Result<Vec<i8>, DcBoxError> {
        let (entry, qkeys) = DcBoxEntry::from_f32_block(keys, self.dim, token_offset)?;
        self.entries.push(entry);
        Ok(qkeys)
    }

    /// Dual-Channel `UB ∪ Midpoint` candidate block selector.
    ///
    /// Returns deduplicated block indices sorted by descending UB score.
    pub fn select_candidates(
        &self,
        query: &[f32],
        top_ub: usize,
        top_mid: usize,
    ) -> Result<Vec<usize>, DcBoxError> {
        if query.len() != self.dim {
            return Err(DcBoxError::QueryDimMismatch {
                expected: self.dim,
                got: query.len(),
            });
        }
        if self.entries.is_empty() || (top_ub == 0 && top_mid == 0) {
            return Ok(Vec::new());
        }

        let mut ub_scores: Vec<(usize, f32)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.upper_bound(query)))
            .collect();
        let mut mid_scores: Vec<(usize, f32)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.midpoint_score(query)))
            .collect();

        ub_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        mid_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let mut selected = Vec::with_capacity(top_ub + top_mid);
        let mut seen = vec![false; self.entries.len()];
        for &(idx, _) in ub_scores.iter().take(top_ub) {
            if !seen[idx] {
                seen[idx] = true;
                selected.push(idx);
            }
        }
        for &(idx, _) in mid_scores.iter().take(top_mid) {
            if !seen[idx] {
                seen[idx] = true;
                selected.push(idx);
            }
        }
        Ok(selected)
    }

    /// Serializes the index into a compact binary `.box` sidecar buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let cap = 16 + self.entries.len() * (12 + 2 * self.dim);
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(b"SKVB"); // magic
        out.extend_from_slice(&1u32.to_le_bytes()); // version
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.block_size as u32).to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for e in &self.entries {
            out.extend_from_slice(&e.token_offset.to_le_bytes());
            out.extend_from_slice(&e.token_count.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&e.bscale.to_le_bytes());
            for &b in &e.bmin {
                out.push(b as u8);
            }
            for &b in &e.bmax {
                out.push(b as u8);
            }
        }
        out
    }

    /// Deserializes a `.box` sidecar buffer produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DcBoxError> {
        if bytes.len() < 20 || &bytes[0..4] != b"SKVB" {
            return Err(DcBoxError::CorruptBinary(
                "invalid magic or truncated header",
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != 1 {
            return Err(DcBoxError::CorruptBinary("unsupported version"));
        }
        let dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let block_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        if dim == 0 || block_size == 0 {
            return Err(DcBoxError::ZeroDim);
        }
        let stride = 12 + 2 * dim;
        if bytes.len() != 20 + count * stride {
            return Err(DcBoxError::CorruptBinary("unexpected payload length"));
        }
        let mut entries = Vec::with_capacity(count);
        let mut pos = 20;
        for _ in 0..count {
            let token_offset = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            let token_count = u16::from_le_bytes(bytes[pos + 4..pos + 6].try_into().unwrap());
            let bscale = f32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
            pos += 12;
            let bmin: Vec<i8> = bytes[pos..pos + dim].iter().map(|&b| b as i8).collect();
            pos += dim;
            let bmax: Vec<i8> = bytes[pos..pos + dim].iter().map(|&b| b as i8).collect();
            pos += dim;
            entries.push(DcBoxEntry {
                token_offset,
                token_count,
                bscale,
                bmin,
                bmax,
            });
        }
        Ok(Self {
            dim,
            block_size,
            entries,
        })
    }
}

/// Expands hit token indices by `[expand_lo, expand_hi]` (e.g. `[-1, +4]`) and coalesces
/// overlapping ranges into sorted half-open intervals `[start, end)`.
#[must_use]
pub fn expand_token_spans(
    hit_tokens: &[u32],
    total_tokens: u32,
    expand_lo: i32,
    expand_hi: i32,
) -> Vec<(u32, u32)> {
    if hit_tokens.is_empty() || total_tokens == 0 {
        return Vec::new();
    }
    let mut intervals: Vec<(u32, u32)> = hit_tokens
        .iter()
        .map(|&t| {
            let lo = (i64::from(t) + i64::from(expand_lo)).clamp(0, i64::from(total_tokens) - 1);
            let hi =
                (i64::from(t) + i64::from(expand_hi) + 1).clamp(lo + 1, i64::from(total_tokens));
            (lo as u32, hi as u32)
        })
        .collect();
    intervals.sort_unstable();

    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
            continue;
        }
        merged.push((s, e));
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
        (bits - 0.5) * 4.0
    }

    #[test]
    fn zero_underestimation_theorem_holds_across_64k_pairs() {
        let dim = 64;
        let block_size = 16;
        let n_blocks = 64;
        let n_queries = 1000;
        let mut rng = 0xDEADBEEF_CAFEBABEu64;

        let mut index = DcBoxIndex::new(dim, block_size).unwrap();
        let mut all_qkeys = Vec::new();

        for b in 0..n_blocks {
            let keys: Vec<f32> = (0..block_size * dim).map(|_| lcg_f32(&mut rng)).collect();
            let qk = index
                .push_f32_block(&keys, (b * block_size) as u32)
                .unwrap();
            all_qkeys.push(qk);
        }

        let mut violations = 0usize;
        for _ in 0..n_queries {
            let q: Vec<f32> = (0..dim).map(|_| lcg_f32(&mut rng)).collect();
            for (b, entry) in index.entries.iter().enumerate() {
                let ub = entry.upper_bound(&q);
                let qk = &all_qkeys[b];
                let mut exact_max = f32::NEG_INFINITY;
                for t in 0..block_size {
                    let dot: f32 = q
                        .iter()
                        .zip(&qk[t * dim..(t + 1) * dim])
                        .map(|(&qv, &kv)| qv * f32::from(kv) * entry.bscale)
                        .sum();
                    if dot > exact_max {
                        exact_max = dot;
                    }
                }
                if ub + 1e-4 < exact_max {
                    violations += 1;
                }
            }
        }
        assert_eq!(violations, 0);
    }

    #[test]
    fn planted_needle_ranked_top_with_95pct_pruning() {
        let dim = 64;
        let block_size = 16;
        let n_blocks = 64;
        let mut rng = 42u64;
        let mut index = DcBoxIndex::new(dim, block_size).unwrap();

        let needle: Vec<f32> = (0..dim)
            .map(|d| if d % 2 == 0 { 3.5 } else { -3.5 })
            .collect();
        let needle_block = 37;

        for b in 0..n_blocks {
            let mut keys: Vec<f32> = (0..block_size * dim)
                .map(|_| lcg_f32(&mut rng) * 0.25)
                .collect();
            if b == needle_block {
                // Plant single sharp needle at slot 15 (block boundary)
                keys[15 * dim..16 * dim].copy_from_slice(&needle);
            }
            index
                .push_f32_block(&keys, (b * block_size) as u32)
                .unwrap();
        }

        let cands = index.select_candidates(&needle, 2, 1).unwrap();
        assert_eq!(cands[0], needle_block);
        assert!(cands.len() <= 3);
    }

    #[test]
    fn cross_block_span_expansion_coalesces_cleanly() {
        // Hit at token 15 (last slot of B=16 block 0) -> [-1..+4] spans [14, 20)
        // Hit at token 18 -> [17, 23) -> merges into [14, 23)
        let spans = expand_token_spans(&[15, 18, 100], 102, -1, 4);
        assert_eq!(spans, vec![(14, 23), (99, 102)]);
    }

    #[test]
    fn binary_sidecar_roundtrip_is_exact() {
        let mut idx = DcBoxIndex::new(32, 16).unwrap();
        let keys = vec![0.5f32; 16 * 32];
        idx.push_f32_block(&keys, 0).unwrap();
        let raw = idx.to_bytes();
        let parsed = DcBoxIndex::from_bytes(&raw).unwrap();
        assert_eq!(parsed, idx);
    }
}
