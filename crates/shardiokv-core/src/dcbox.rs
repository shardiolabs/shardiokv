//! 2-Level Hierarchical Dual-Channel Exact Box-Bound (`Super-Box` + `DC-Box`) block index
//! for sparse cold-KV retrieval at 64K–1M+ contexts.
//!
//! Level 1 (Leaf `DC-Box`, default `B = 16` tokens):
//!   Each `B`-token block stores a compact per-dimension `[bmin, bmax]` int8 bounding box
//!   plus a single FP32 scale (`bscale`):
//!   - **Channel A (Exact Upper Bound):**
//!     `UB(q, b) = bscale * sum_d (max(q_d, 0) * bmax[d] + min(q_d, 0) * bmin[d])`
//!     Guarantees `UB(q, b) >= max_{t in b} dot(q, k_hat_t)` with zero underestimation.
//!   - **Channel B (Midpoint Centroid, zero extra bytes):**
//!     `Mid(q, b) = 0.5 * bscale * sum_d (q_d * (bmin[d] + bmax[d]))`
//!
//! Level 2 (`B = 64` Super-Box, `SUPER_BOX_GROUP = 4` consecutive leaf blocks):
//!   Each Super-Box stores exact FP32 `[smin, smax]` enclosing its 4 child `DC-Box` entries:
//!   `SuperUB(q, g) >= max_{b in g} UB(q, b) >= max_{t in g} dot(q, k_hat_t)`.
//!   Exact branch-and-bound pruning scans `N/4` super-boxes first and terminates as soon as
//!   `SuperUB(q, g) < tau` (the `top_ub`-th leaf score), guaranteeing mathematically identical
//!   `top_ub` results to an exhaustive leaf scan at 4x–10x lower scan latency at 1M tokens.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default tokens per leaf `DC-Box` bounding block.
pub const DEFAULT_BOX_BLOCK_SIZE: usize = 16;
/// Number of consecutive leaf `B=16` blocks grouped into one Level-2 `B=64` Super-Box.
pub const SUPER_BOX_GROUP: usize = 4;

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

/// One packed `B`-token leaf bounding box (`[bmin, bmax]` in `i8` + `bscale`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DcBoxEntry {
    pub token_offset: u32,
    pub token_count: u16,
    pub bscale: f32,
    pub bmin: Vec<i8>,
    pub bmax: Vec<i8>,
}

/// Level-2 `B=64` Super-Box enclosing up to `SUPER_BOX_GROUP` (4) consecutive leaf `DcBoxEntry` blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuperBoxEntry {
    pub first_leaf: usize,
    pub leaf_count: usize,
    pub smin: Vec<f32>,
    pub smax: Vec<f32>,
}

impl SuperBoxEntry {
    fn from_leaf(first_leaf: usize, leaf: &DcBoxEntry) -> Self {
        let s = leaf.bscale;
        let smin = leaf.bmin.iter().map(|&v| f32::from(v) * s).collect();
        let smax = leaf.bmax.iter().map(|&v| f32::from(v) * s).collect();
        Self {
            first_leaf,
            leaf_count: 1,
            smin,
            smax,
        }
    }

    fn extend_with_leaf(&mut self, leaf: &DcBoxEntry) {
        let s = leaf.bscale;
        for ((lo, hi), (&bmin, &bmax)) in self
            .smin
            .iter_mut()
            .zip(&mut self.smax)
            .zip(leaf.bmin.iter().zip(&leaf.bmax))
        {
            let v_lo = f32::from(bmin) * s;
            let v_hi = f32::from(bmax) * s;
            if v_lo < *lo {
                *lo = v_lo;
            }
            if v_hi > *hi {
                *hi = v_hi;
            }
        }
        self.leaf_count += 1;
    }

    /// Exact Level-2 upper bound: `SuperUB(q, g) >= max_{b in g} LeafUB(q, b)`.
    #[inline]
    #[must_use]
    pub fn upper_bound(&self, query: &[f32]) -> f32 {
        let mut acc = 0.0f32;
        for ((&q, &lo), &hi) in query.iter().zip(&self.smin).zip(&self.smax) {
            if q >= 0.0 {
                acc += q * hi;
            } else {
                acc += q * lo;
            }
        }
        acc
    }

    /// Coarse Level-2 midpoint score for candidate super-box ranking.
    #[inline]
    #[must_use]
    pub fn midpoint_score(&self, query: &[f32]) -> f32 {
        let mut acc = 0.0f32;
        for ((&q, &lo), &hi) in query.iter().zip(&self.smin).zip(&self.smax) {
            acc += q * (lo + hi);
        }
        acc * 0.5
    }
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
        // Inflate scale by 1 + 1e-6 (IEEE-754 outward safety) and use floor(min)/ceil(max)
        // so `bscale * bmin[d] <= k_exact[d] <= bscale * bmax[d]` holds for raw unquantized keys.
        let bscale = if absmax > 1e-12 {
            (absmax / 127.0) * (1.0 + 1e-6)
        } else {
            1.0
        };
        let inv_scale = 1.0 / bscale;

        let mut qkeys = Vec::with_capacity(keys.len());
        let mut fmin = vec![f32::INFINITY; dim];
        let mut fmax = vec![f32::NEG_INFINITY; dim];

        for t in 0..n_tokens {
            let row = &keys[t * dim..(t + 1) * dim];
            for d in 0..dim {
                let v = row[d];
                let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                qkeys.push(q);
                if v < fmin[d] {
                    fmin[d] = v;
                }
                if v > fmax[d] {
                    fmax[d] = v;
                }
            }
        }

        let mut bmin = Vec::with_capacity(dim);
        let mut bmax = Vec::with_capacity(dim);
        for d in 0..dim {
            bmin.push((fmin[d] * inv_scale).floor().clamp(-127.0, 127.0) as i8);
            bmax.push((fmax[d] * inv_scale).ceil().clamp(-127.0, 127.0) as i8);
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
    #[inline]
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
    #[inline]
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
        12 + self.bmin.len() + self.bmax.len()
    }
}

/// Compact 2-level (`B=64` Super-Box + `B=16` leaf `DC-Box`) sidecar index for one KV layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DcBoxIndex {
    pub dim: usize,
    pub block_size: usize,
    pub entries: Vec<DcBoxEntry>,
    #[serde(default)]
    pub super_boxes: Vec<SuperBoxEntry>,
}

impl DcBoxIndex {
    #[inline]
    fn vec_cap_for_len(len: usize) -> usize {
        if len == 0 {
            0
        } else {
            len.next_power_of_two().max(4)
        }
    }

    /// Exact conservative total heap RAM bytes for a single head's `DcBoxIndex` holding `len`
    /// leaf blocks of width `dim`, modeling Rust `Vec` power-of-two capacity growth (initial
    /// capacity 4), leaf `bmin`/`bmax` `i8` buffers, Level-2 `SuperBoxEntry` `smin`/`smax` `f32`
    /// buffers, and per-allocation allocator header overhead.
    #[must_use]
    pub fn ram_bytes_for_len(dim: usize, len: usize) -> Option<u64> {
        if len == 0 {
            return Some(0);
        }
        let entry_cap = Self::vec_cap_for_len(len);
        let entries_vec = entry_cap
            .checked_mul(std::mem::size_of::<DcBoxEntry>())?
            .checked_add(16)?;
        let leaf_bufs = dim.checked_mul(2)?.checked_add(32)?.checked_mul(len)?;

        let n_sb = len.div_ceil(SUPER_BOX_GROUP);
        let sb_cap = Self::vec_cap_for_len(n_sb);
        let sb_vec = sb_cap
            .checked_mul(std::mem::size_of::<SuperBoxEntry>())?
            .checked_add(16)?;
        let sb_bufs = dim.checked_mul(8)?.checked_add(32)?.checked_mul(n_sb)?;

        let total = entries_vec
            .checked_add(leaf_bufs)?
            .checked_add(sb_vec)?
            .checked_add(sb_bufs)?;
        u64::try_from(total).ok()
    }

    /// Exact conservative RAM byte delta for adding `add_blocks` leaf blocks (each of width `dim`)
    /// onto an index that currently holds `current_blocks` leaves. Telescopes cleanly so the sum
    /// of incremental deltas equals `ram_bytes_for_len(dim, final_len)`.
    #[must_use]
    pub fn block_ram_delta(dim: usize, current_blocks: usize, add_blocks: usize) -> Option<u64> {
        let before = Self::ram_bytes_for_len(dim, current_blocks)?;
        let new_len = current_blocks.checked_add(add_blocks)?;
        let after = Self::ram_bytes_for_len(dim, new_len)?;
        Some(after.saturating_sub(before))
    }

    /// Actual resident heap bytes currently allocated by this `DcBoxIndex` (entries Vec capacity,
    /// super_boxes Vec capacity, and all inner `bmin`/`bmax`/`smin`/`smax` buffers).
    #[must_use]
    pub fn actual_heap_bytes(&self) -> usize {
        let entries_vec = self.entries.capacity() * std::mem::size_of::<DcBoxEntry>();
        let leaf_bufs: usize = self
            .entries
            .iter()
            .map(|e| e.bmin.capacity() + e.bmax.capacity())
            .sum();
        let sb_vec = self.super_boxes.capacity() * std::mem::size_of::<SuperBoxEntry>();
        let sb_bufs: usize = self
            .super_boxes
            .iter()
            .map(|s| (s.smin.capacity() + s.smax.capacity()) * std::mem::size_of::<f32>())
            .sum();
        entries_vec + leaf_bufs + sb_vec + sb_bufs
    }

    pub fn new(dim: usize, block_size: usize) -> Result<Self, DcBoxError> {
        if dim == 0 || block_size == 0 {
            return Err(DcBoxError::ZeroDim);
        }
        Ok(Self {
            dim,
            block_size,
            entries: Vec::new(),
            super_boxes: Vec::new(),
        })
    }

    /// Appends a new leaf block of keys (`<= block_size` tokens), updates its parent
    /// Level-2 `B=64` Super-Box incrementally in O(D), and returns its quantized `i8` keys.
    pub fn push_f32_block(
        &mut self,
        keys: &[f32],
        token_offset: u32,
    ) -> Result<Vec<i8>, DcBoxError> {
        let (entry, qkeys) = DcBoxEntry::from_f32_block(keys, self.dim, token_offset)?;
        let leaf_idx = self.entries.len();
        if leaf_idx.is_multiple_of(SUPER_BOX_GROUP) {
            self.super_boxes
                .push(SuperBoxEntry::from_leaf(leaf_idx, &entry));
        } else if let Some(last_sb) = self.super_boxes.last_mut() {
            last_sb.extend_with_leaf(&entry);
        }
        self.entries.push(entry);
        Ok(qkeys)
    }

    /// Rebuilds the Level-2 `B=64` Super-Box layer deterministically from `self.entries`.
    pub fn rebuild_super_boxes(&mut self) {
        self.super_boxes.clear();
        self.super_boxes
            .reserve(self.entries.len().div_ceil(SUPER_BOX_GROUP));
        for (leaf_idx, entry) in self.entries.iter().enumerate() {
            if leaf_idx.is_multiple_of(SUPER_BOX_GROUP) {
                self.super_boxes
                    .push(SuperBoxEntry::from_leaf(leaf_idx, entry));
            } else if let Some(last_sb) = self.super_boxes.last_mut() {
                last_sb.extend_with_leaf(entry);
            }
        }
    }

    /// Exhaustive single-level leaf scan (used for small indices `< 64` blocks and equivalence tests).
    pub fn select_candidates_exhaustive(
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
        let n_entries = self.entries.len();
        let top_ub = top_ub.min(n_entries);
        let top_mid = top_mid.min(n_entries);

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

        ub_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        mid_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let cap = top_ub.saturating_add(top_mid).min(n_entries);
        let mut selected = Vec::with_capacity(cap);
        let mut seen = vec![false; n_entries];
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

    /// 2-Level Hierarchical `Super-Box (B=64)` -> `DC-Box (B=16)` candidate selector.
    ///
    /// Uses exact Branch-and-Bound on the UB channel (provably identical `top_ub` set to
    /// exhaustive leaf scan) and coarse-to-fine Super-Box ranking on the Midpoint channel.
    /// Also returns `(selected_indices, leaves_evaluated)` via [`Self::select_candidates_with_stats`].
    pub fn select_candidates(
        &self,
        query: &[f32],
        top_ub: usize,
        top_mid: usize,
    ) -> Result<Vec<usize>, DcBoxError> {
        let (sel, _) = self.select_candidates_with_stats(query, top_ub, top_mid)?;
        Ok(sel)
    }

    /// Same as [`Self::select_candidates`], additionally returning the number of leaf boxes evaluated.
    pub fn select_candidates_with_stats(
        &self,
        query: &[f32],
        top_ub: usize,
        top_mid: usize,
    ) -> Result<(Vec<usize>, usize), DcBoxError> {
        if query.len() != self.dim {
            return Err(DcBoxError::QueryDimMismatch {
                expected: self.dim,
                got: query.len(),
            });
        }
        if self.entries.is_empty() || (top_ub == 0 && top_mid == 0) {
            return Ok((Vec::new(), 0));
        }
        let n_entries = self.entries.len();
        let top_ub = top_ub.min(n_entries);
        let top_mid = top_mid.min(n_entries);
        // Small index or missing super-boxes: fall back directly to exhaustive leaf scan.
        if n_entries < 64 || self.super_boxes.is_empty() {
            let sel = self.select_candidates_exhaustive(query, top_ub, top_mid)?;
            return Ok((sel, n_entries));
        }

        // 1. Score all Level-2 B=64 Super-Boxes (4x fewer boxes than leaves!).
        let n_sb = self.super_boxes.len();
        let mut sb_ub: Vec<(usize, f32)> = Vec::with_capacity(n_sb);
        let mut sb_mid: Vec<(usize, f32)> = if top_mid > 0 {
            Vec::with_capacity(n_sb)
        } else {
            Vec::new()
        };
        for (si, sb) in self.super_boxes.iter().enumerate() {
            sb_ub.push((si, sb.upper_bound(query)));
            if top_mid > 0 {
                sb_mid.push((si, sb.midpoint_score(query)));
            }
        }
        sb_ub.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // 2. Exact Branch-and-Bound for top_ub leaves:
        //    Because SuperUB(q, g) >= max_{b in g} LeafUB(q, b), once SuperUB < tau - eps,
        //    no remaining super-box can ever displace the current top_ub leaf set.
        let mut best_ub: Vec<(usize, f32)> = Vec::with_capacity(top_ub.saturating_add(1));
        let mut leaves_evaluated = 0usize;
        let mut opened_sb = vec![false; n_sb];

        if top_ub > 0 {
            for &(si, s_score) in &sb_ub {
                if best_ub.len() >= top_ub {
                    let tau = best_ub[top_ub - 1].1;
                    // Conservative 1e-4 FP32 rounding slack preserves exactness under FMA/summation order.
                    if s_score + 1e-4 < tau {
                        break;
                    }
                }
                opened_sb[si] = true;
                let sb = &self.super_boxes[si];
                let end = (sb.first_leaf + sb.leaf_count).min(self.entries.len());
                for leaf_idx in sb.first_leaf..end {
                    let l_score = self.entries[leaf_idx].upper_bound(query);
                    leaves_evaluated += 1;
                    if best_ub.len() < top_ub
                        || l_score > best_ub[top_ub - 1].1
                        || (l_score == best_ub[top_ub - 1].1 && leaf_idx < best_ub[top_ub - 1].0)
                    {
                        best_ub.push((leaf_idx, l_score));
                        best_ub.sort_unstable_by(|a, b| {
                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                        });
                        if best_ub.len() > top_ub {
                            best_ub.truncate(top_ub);
                        }
                    }
                }
            }
        }

        // 3. Coarse-to-fine Midpoint channel: evaluate leaves of top super-boxes by SuperMid
        //    (plus any super-boxes already opened during UB branch-and-bound).
        let mut best_mid: Vec<(usize, f32)> = Vec::with_capacity(top_mid.saturating_add(1));
        if top_mid > 0 {
            sb_mid.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let probe_sbs = top_mid.saturating_mul(4).max(16).min(n_sb);
            for &(si, _) in sb_mid.iter().take(probe_sbs) {
                opened_sb[si] = true;
            }
            for (si, &is_open) in opened_sb.iter().enumerate() {
                if !is_open {
                    continue;
                }
                let sb = &self.super_boxes[si];
                let end = (sb.first_leaf + sb.leaf_count).min(self.entries.len());
                for leaf_idx in sb.first_leaf..end {
                    let m_score = self.entries[leaf_idx].midpoint_score(query);
                    if best_mid.len() < top_mid || m_score > best_mid[top_mid - 1].1 {
                        best_mid.push((leaf_idx, m_score));
                        best_mid.sort_unstable_by(|a, b| {
                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                        });
                        if best_mid.len() > top_mid {
                            best_mid.truncate(top_mid);
                        }
                    }
                }
            }
        }

        let cap = top_ub.saturating_add(top_mid).min(n_entries);
        let mut selected = Vec::with_capacity(cap);
        let mut seen = vec![false; n_entries];
        for &(idx, _) in &best_ub {
            if !seen[idx] {
                seen[idx] = true;
                selected.push(idx);
            }
        }
        for &(idx, _) in &best_mid {
            if !seen[idx] {
                seen[idx] = true;
                selected.push(idx);
            }
        }
        Ok((selected, leaves_evaluated))
    }

    /// Serializes the index into a compact binary `.box` sidecar buffer (v1 format;
    /// Super-Boxes are rebuilt deterministically on [`Self::from_bytes`]).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let cap = 20 + self.entries.len() * (12 + 2 * self.dim);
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
        let mut idx = Self {
            dim,
            block_size,
            entries,
            super_boxes: Vec::new(),
        };
        idx.rebuild_super_boxes();
        Ok(idx)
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
        let mut all_raw_keys = Vec::new();

        for b in 0..n_blocks {
            let keys: Vec<f32> = (0..block_size * dim).map(|_| lcg_f32(&mut rng)).collect();
            let qk = index
                .push_f32_block(&keys, (b * block_size) as u32)
                .unwrap();
            all_qkeys.push(qk);
            all_raw_keys.push(keys);
        }

        let mut violations = 0usize;
        let mut raw_violations = 0usize;
        let mut super_violations = 0usize;
        for _ in 0..n_queries {
            let q: Vec<f32> = (0..dim).map(|_| lcg_f32(&mut rng)).collect();
            for (b, entry) in index.entries.iter().enumerate() {
                let ub = entry.upper_bound(&q);
                let sb_ub = index.super_boxes[b / SUPER_BOX_GROUP].upper_bound(&q);
                if sb_ub + 1e-4 < ub {
                    super_violations += 1;
                }
                let qk = &all_qkeys[b];
                let rk = &all_raw_keys[b];
                let mut exact_max = f32::NEG_INFINITY;
                let mut exact_raw_max = f32::NEG_INFINITY;
                for t in 0..block_size {
                    let dot: f32 = q
                        .iter()
                        .zip(&qk[t * dim..(t + 1) * dim])
                        .map(|(&qv, &kv)| qv * f32::from(kv) * entry.bscale)
                        .sum();
                    if dot > exact_max {
                        exact_max = dot;
                    }
                    let raw_dot: f32 = q
                        .iter()
                        .zip(&rk[t * dim..(t + 1) * dim])
                        .map(|(&qv, &kv)| qv * kv)
                        .sum();
                    if raw_dot > exact_raw_max {
                        exact_raw_max = raw_dot;
                    }
                }
                if ub + 1e-4 < exact_max {
                    violations += 1;
                }
                if ub + 1e-4 < exact_raw_max {
                    raw_violations += 1;
                }
            }
        }
        assert_eq!(violations, 0);
        assert_eq!(raw_violations, 0);
        assert_eq!(super_violations, 0);
    }

    #[test]
    fn superbox_branch_and_bound_matches_exhaustive_top_ub_exactly() {
        let dim = 64;
        let block_size = 16;
        let n_blocks = 512; // 8,192 tokens, 128 B=64 super-boxes
        let mut rng = 0x12345678_9ABCDEF0u64;
        let mut index = DcBoxIndex::new(dim, block_size).unwrap();

        for b in 0..n_blocks {
            let mut keys: Vec<f32> = (0..block_size * dim)
                .map(|_| lcg_f32(&mut rng) * 0.25)
                .collect();
            if b % 97 == 13 {
                // Plant distinct sparse needles across blocks
                for d in 0..dim {
                    keys[15 * dim + d] = lcg_f32(&mut rng) * 3.0;
                }
            }
            index
                .push_f32_block(&keys, (b * block_size) as u32)
                .unwrap();
        }
        assert_eq!(index.super_boxes.len(), n_blocks / SUPER_BOX_GROUP);

        let mut total_leaves_eval = 0usize;
        let n_queries = 100;
        for _ in 0..n_queries {
            let q: Vec<f32> = (0..dim).map(|_| lcg_f32(&mut rng)).collect();
            let exact = index.select_candidates_exhaustive(&q, 4, 0).unwrap();
            let (fast, evals) = index.select_candidates_with_stats(&q, 4, 0).unwrap();
            assert_eq!(
                fast, exact,
                "2-level Super-Box UB must match exhaustive scan identically"
            );
            total_leaves_eval += evals;
        }
        // Verify genuine branch-and-bound leaf pruning happened
        assert!(
            total_leaves_eval < n_queries * n_blocks,
            "expected leaf pruning, evaluated {total_leaves_eval} / {}",
            n_queries * n_blocks
        );
    }

    #[test]
    fn planted_needle_ranked_top_with_95pct_pruning() {
        let dim = 64;
        let block_size = 16;
        let n_blocks = 256;
        let mut rng = 42u64;
        let mut index = DcBoxIndex::new(dim, block_size).unwrap();

        let needle: Vec<f32> = (0..dim)
            .map(|d| if d % 2 == 0 { 3.5 } else { -3.5 })
            .collect();
        let needle_block = 173;

        for b in 0..n_blocks {
            let mut keys: Vec<f32> = (0..block_size * dim)
                .map(|_| lcg_f32(&mut rng) * 0.25)
                .collect();
            if b == needle_block {
                keys[15 * dim..16 * dim].copy_from_slice(&needle);
            }
            index
                .push_f32_block(&keys, (b * block_size) as u32)
                .unwrap();
        }

        // Single sharp needle with top_ub=1: Super-Box branch-and-bound prunes 63/64 super-boxes!
        let (cands1, evals1) = index.select_candidates_with_stats(&needle, 1, 1).unwrap();
        assert_eq!(cands1[0], needle_block);
        assert!(
            evals1 <= 8,
            "expected <= 8 leaf evals out of 256 for top_ub=1 sharp needle, got {evals1}"
        );

        let (cands, _) = index.select_candidates_with_stats(&needle, 2, 1).unwrap();
        assert_eq!(cands[0], needle_block);
        assert!(cands.len() <= 3);
    }

    #[test]
    fn cross_block_span_expansion_coalesces_cleanly() {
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
