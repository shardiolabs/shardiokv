//! Native Rust KV codecs (zero Python/PyTorch dependency):
//! - `Passthrough` (lossless; mandatory for hybrid GDN/SSM states and sink/tail windows)
//! - `TurboQuant35RustCodec` (data-oblivious chunk-centered FWHT + 3-bit Lloyd-Max + 1-bit QJL)
//! - `KvtcPerLayerRustCodec` lives in `crate::kvtc` (`un-RoPE` + per-layer PCA + DP + DEFLATE)

use std::sync::LazyLock;

use shardiokv_core::{ChannelKind, CodecError, CodecId, EncodedChunk, KvCodec, PassthroughCodec};

/// Exact 3-bit Lloyd-Max centroids for N(0, 1).
const LLOYD_MAX_3B: [f32; 8] = [
    -2.151_945_6,
    -1.343_909_3,
    -0.756_005_2,
    -0.245_094_2,
    0.245_094_2,
    0.756_005_2,
    1.343_909_3,
    2.151_945_6,
];

const LLOYD_THRESH_3B: [f32; 7] = [
    -1.747_927_4,
    -1.049_957_3,
    -0.500_549_7,
    0.0,
    0.500_549_7,
    1.049_957_3,
    1.747_927_4,
];

/// Fast BF16 (u16) <-> f32 helpers.
#[inline(always)]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline(always)]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    // Round-to-nearest-even for BF16
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

/// Deterministic Rademacher ±1 sign vector of length `dim`.
fn rademacher_signs(dim: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(dim);
    for _ in 0..dim {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push(if (s >> 63) == 0 { 1.0 } else { -1.0 });
    }
    out
}

/// In-place unscaled Fast Walsh-Hadamard Transform (`dim` must be a power of 2).
/// Multiply result by `1 / sqrt(dim)` for the orthonormal transform; two consecutive
/// unscaled passes multiply by `dim`, allowing callers to fuse scaling into a single pass.
#[inline]
fn fwht_unscaled(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    // Stage 1 (step = 1)
    for pair in x.as_chunks_mut::<2>().0 {
        let a = pair[0];
        let b = pair[1];
        pair[0] = a + b;
        pair[1] = a - b;
    }
    if n <= 2 {
        return;
    }
    // Stage 2 (step = 2)
    for quad in x.as_chunks_mut::<4>().0 {
        let (a0, a1, b0, b1) = (quad[0], quad[1], quad[2], quad[3]);
        quad[0] = a0 + b0;
        quad[1] = a1 + b1;
        quad[2] = a0 - b0;
        quad[3] = a1 - b1;
    }
    if n <= 4 {
        return;
    }
    // Stage 3 (step = 4)
    for oct in x.as_chunks_mut::<8>().0 {
        let (lo, hi) = oct.split_at_mut(4);
        for j in 0..4 {
            let a = lo[j];
            let b = hi[j];
            lo[j] = a + b;
            hi[j] = a - b;
        }
    }
    let mut step = 8usize;
    while step < n {
        let stride = step * 2;
        for block in x.chunks_exact_mut(stride) {
            let (lo, hi) = block.split_at_mut(step);
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let va = *a;
                let vb = *b;
                *a = va + vb;
                *b = va - vb;
            }
        }
        step = stride;
    }
}

#[inline(always)]
fn quantize_3b(val: f32) -> u8 {
    u8::from(val >= LLOYD_THRESH_3B[0])
        + u8::from(val >= LLOYD_THRESH_3B[1])
        + u8::from(val >= LLOYD_THRESH_3B[2])
        + u8::from(val >= LLOYD_THRESH_3B[3])
        + u8::from(val >= LLOYD_THRESH_3B[4])
        + u8::from(val >= LLOYD_THRESH_3B[5])
        + u8::from(val >= LLOYD_THRESH_3B[6])
}

/// Packs 3-bit indices (8 indices -> 3 bytes).
#[inline]
fn pack_3bit(indices: &[u8], out: &mut Vec<u8>) {
    let (chunks, rem) = indices.as_chunks::<8>();
    for chunk in chunks {
        let acc = u32::from(chunk[0] & 0x07)
            | (u32::from(chunk[1] & 0x07) << 3)
            | (u32::from(chunk[2] & 0x07) << 6)
            | (u32::from(chunk[3] & 0x07) << 9)
            | (u32::from(chunk[4] & 0x07) << 12)
            | (u32::from(chunk[5] & 0x07) << 15)
            | (u32::from(chunk[6] & 0x07) << 18)
            | (u32::from(chunk[7] & 0x07) << 21);
        out.extend_from_slice(&[
            (acc & 0xFF) as u8,
            ((acc >> 8) & 0xFF) as u8,
            ((acc >> 16) & 0xFF) as u8,
        ]);
    }
    if !rem.is_empty() {
        let mut acc = 0u32;
        for (i, &val) in rem.iter().enumerate() {
            acc |= u32::from(val & 0x07) << (3 * i);
        }
        out.extend_from_slice(&[
            (acc & 0xFF) as u8,
            ((acc >> 8) & 0xFF) as u8,
            ((acc >> 16) & 0xFF) as u8,
        ]);
    }
}

#[inline]
fn unpack_3bit(bytes: &[u8], count: usize, out: &mut [u8]) {
    let full_groups = (count / 8).min(bytes.len() / 3);
    for g in 0..full_groups {
        let bi = g * 3;
        let acc = u32::from(bytes[bi])
            | (u32::from(bytes[bi + 1]) << 8)
            | (u32::from(bytes[bi + 2]) << 16);
        let dst = &mut out[g * 8..g * 8 + 8];
        dst[0] = (acc & 0x07) as u8;
        dst[1] = ((acc >> 3) & 0x07) as u8;
        dst[2] = ((acc >> 6) & 0x07) as u8;
        dst[3] = ((acc >> 9) & 0x07) as u8;
        dst[4] = ((acc >> 12) & 0x07) as u8;
        dst[5] = ((acc >> 15) & 0x07) as u8;
        dst[6] = ((acc >> 18) & 0x07) as u8;
        dst[7] = ((acc >> 21) & 0x07) as u8;
    }
    let mut pos = full_groups * 8;
    let bi = full_groups * 3;
    if pos < count && bi + 2 < bytes.len() {
        let acc = u32::from(bytes[bi])
            | (u32::from(bytes[bi + 1]) << 8)
            | (u32::from(bytes[bi + 2]) << 16);
        let mut i = 0;
        while pos < count && i < 8 {
            out[pos] = ((acc >> (3 * i)) & 0x07) as u8;
            pos += 1;
            i += 1;
        }
    }
}

/// Data-oblivious chunk-centered 2-pass Hadamard + 3-bit Lloyd-Max + 1-bit QJL codec for BF16 KV.
///
/// Treats raw bytes as BF16 vectors of dimension `head_dim` (default 128; power-of-2),
/// subtracts the chunk's per-coordinate mean (preventing QK-Norm / Qwen3 DC-bias collapse),
/// rotates via 2-pass randomized FWHT, and packs 3-bit Lloyd-Max indices + 1-bit QJL residual
/// signs (~3.5-4.2x compressed in pure Rust with zero external calibration).
#[derive(Debug, Clone)]
pub struct TurboQuant35RustCodec {
    pub head_dim: usize,
    pub n_kv_heads: usize,
    pub enable_qjl: bool,
    s1: Vec<f32>,
    s2: Vec<f32>,
    sqjl: Vec<f32>,
}

impl TurboQuant35RustCodec {
    pub fn new(head_dim: usize, n_kv_heads: usize, enable_qjl: bool) -> Result<Self, CodecError> {
        if head_dim == 0 || !head_dim.is_power_of_two() {
            return Err(CodecError::Backend(format!(
                "head_dim must be a power of two, got {head_dim}"
            )));
        }
        Ok(Self {
            head_dim,
            n_kv_heads: n_kv_heads.max(1),
            enable_qjl,
            s1: rademacher_signs(head_dim, 0x51A0_0001),
            s2: rademacher_signs(head_dim, 0x51A0_0002),
            sqjl: rademacher_signs(head_dim, 0x51A0_0003),
        })
    }
}

impl KvCodec for TurboQuant35RustCodec {
    fn id(&self) -> CodecId {
        CodecId::TurboQuant35
    }

    fn encode(&self, channel: ChannelKind, raw: &[u8]) -> Result<EncodedChunk, CodecError> {
        if !self.supports_channel(channel) {
            return Err(CodecError::UnsupportedChannel {
                codec: self.id(),
                channel,
            });
        }
        let d = self.head_dim;
        let vec_bytes = d * 2;
        if raw.is_empty() || !raw.len().is_multiple_of(vec_bytes) {
            return Err(CodecError::Backend(format!(
                "raw len {} not a multiple of BF16 vector size {}",
                raw.len(),
                vec_bytes
            )));
        }
        let n_vecs = raw.len() / vec_bytes;
        let sqrt_d = (d as f32).sqrt();
        // Expect layout [2, H, T, D] (all K grouped by head, then all V grouped by head).
        // Per-head mean centering is mandatory for QK-Norm / Qwen3 Keys (proven in M0).
        let k_vecs = if n_vecs >= 2 && n_vecs.is_multiple_of(2) {
            n_vecs / 2
        } else {
            n_vecs
        };
        let n_groups = if n_vecs.is_multiple_of(2 * self.n_kv_heads) {
            2 * self.n_kv_heads
        } else if n_vecs.is_multiple_of(2) {
            2
        } else {
            1
        };
        let vecs_per_group = n_vecs / n_groups;

        // 1. Compute one mean vector per (K/V, head) group directly from BF16 without
        //    materializing a 2 MiB+ intermediate f32 copy of the whole chunk.
        let mut means = vec![0.0f32; n_groups * d];
        for g in 0..n_groups {
            let mean = &mut means[g * d..(g + 1) * d];
            let g_start = g * vecs_per_group;
            for v in g_start..g_start + vecs_per_group {
                let row_raw = &raw[v * vec_bytes..(v + 1) * vec_bytes];
                for (m_slot, bf) in mean.iter_mut().zip(row_raw.as_chunks::<2>().0) {
                    *m_slot += bf16_to_f32(u16::from_le_bytes(*bf));
                }
            }
            let inv_g = 1.0 / (vecs_per_group as f32);
            for m in mean.iter_mut() {
                *m *= inv_g;
            }
        }

        // Header: magic(4) + n_vecs(4) + k_vecs(4) + dim(2) + n_groups(2) + flags(2) + means(n_groups*d*2)
        let mut payload = Vec::with_capacity(18 + n_groups * d * 2 + n_vecs * (d / 2 + 4));
        payload.extend_from_slice(b"TQ37");
        payload.extend_from_slice(&(n_vecs as u32).to_le_bytes());
        payload.extend_from_slice(&(k_vecs as u32).to_le_bytes());
        payload.extend_from_slice(&(d as u16).to_le_bytes());
        payload.extend_from_slice(&(n_groups as u16).to_le_bytes());
        payload.extend_from_slice(&(u16::from(self.enable_qjl)).to_le_bytes());
        for &m in &means {
            payload.extend_from_slice(&f32_to_bf16(m).to_le_bytes());
        }

        let inv_sqrt_d = 1.0 / sqrt_d;
        let mut buf = vec![0.0f32; d];
        let mut res = vec![0.0f32; d];
        let mut idx3 = vec![0u8; d];

        for v in 0..n_vecs {
            let is_k = v < k_vecs;
            let g = v / vecs_per_group;
            let mean = &means[g * d..(g + 1) * d];
            let row_raw = &raw[v * vec_bytes..(v + 1) * vec_bytes];
            let mut norm_sq = 0.0f32;
            for ((slot, &m), bf) in buf
                .iter_mut()
                .zip(mean.iter())
                .zip(row_raw.as_chunks::<2>().0)
            {
                let c = bf16_to_f32(u16::from_le_bytes(*bf)) - m;
                *slot = c;
                norm_sq += c * c;
            }
            let norm = norm_sq.sqrt().max(1e-7);
            // Fuse inv_norm, orthonormal 1/d from two unscaled FWHTs, and *sqrt_d for quantization:
            // inv_norm * (1 / d) * sqrt_d = inv_norm / sqrt_d.
            let fused_scale = inv_sqrt_d / norm;
            for (x, &s1) in buf.iter_mut().zip(&self.s1) {
                *x *= fused_scale * s1;
            }
            fwht_unscaled(&mut buf);
            for (x, &s2) in buf.iter_mut().zip(&self.s2) {
                *x *= s2;
            }
            fwht_unscaled(&mut buf);

            for (slot, &val) in idx3.iter_mut().zip(buf.iter()) {
                *slot = quantize_3b(val);
            }
            payload.extend_from_slice(&f32_to_bf16(norm).to_le_bytes());
            pack_3bit(&idx3, &mut payload);

            if self.enable_qjl && is_k {
                // `buf` is scaled by `sqrt_d`, so `r_scaled = buf - LLOYD_MAX_3B[idx]` is
                // `sqrt_d` times the unit-sphere residual; dividing `r_sq.sqrt()` by `sqrt_d`
                // recovers exact `r_norm`, and unscaled FWHT preserves all sign bits.
                let mut r_sq = 0.0f32;
                for (((r_slot, &b), &idx), &sq) in res
                    .iter_mut()
                    .zip(buf.iter())
                    .zip(idx3.iter())
                    .zip(self.sqjl.iter())
                {
                    let r = b - LLOYD_MAX_3B[usize::from(idx)];
                    r_sq += r * r;
                    *r_slot = r * sq;
                }
                let r_norm = r_sq.sqrt() * inv_sqrt_d;
                fwht_unscaled(&mut res);
                payload.extend_from_slice(&f32_to_bf16(r_norm).to_le_bytes());
                for chunk in res.chunks(8) {
                    let mut byte = 0u8;
                    for (bit, &val) in chunk.iter().enumerate() {
                        if val >= 0.0 {
                            byte |= 1u8 << bit;
                        }
                    }
                    payload.push(byte);
                }
            }
        }

        Ok(EncodedChunk {
            codec: CodecId::TurboQuant35,
            channel,
            raw_bytes: raw.len(),
            payload,
        })
    }

    fn decode(&self, encoded: &EncodedChunk) -> Result<Vec<u8>, CodecError> {
        let mut out = vec![0u8; encoded.raw_bytes];
        self.decode_slice_into(&encoded.payload, encoded.raw_bytes, &mut out)?;
        Ok(out)
    }
}

impl TurboQuant35RustCodec {
    /// Decodes a `TQ37` payload directly into caller-provided `dst` (`len == raw_bytes`) with
    /// zero output `Vec<u8>` allocation.
    pub fn decode_slice_into(
        &self,
        p: &[u8],
        raw_bytes: usize,
        out: &mut [u8],
    ) -> Result<(), CodecError> {
        if p.len() < 18 || &p[0..4] != b"TQ37" {
            return Err(CodecError::Backend("corrupt TQ37 header".into()));
        }
        let n_vecs = u32::from_le_bytes(p[4..8].try_into().unwrap()) as usize;
        let k_vecs = u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize;
        let d = u16::from_le_bytes(p[12..14].try_into().unwrap()) as usize;
        let n_groups = u16::from_le_bytes(p[14..16].try_into().unwrap()) as usize;
        let has_qjl = u16::from_le_bytes(p[16..18].try_into().unwrap()) != 0;
        if d != self.head_dim || n_groups == 0 || !n_vecs.is_multiple_of(n_groups) {
            return Err(CodecError::Backend(format!(
                "invalid TQ37 geometry: dim={d}, n_vecs={n_vecs}, n_groups={n_groups}"
            )));
        }
        let vec_bytes = d * 2;
        let expected_out = n_vecs.saturating_mul(vec_bytes);
        if expected_out != raw_bytes || out.len() != raw_bytes {
            return Err(CodecError::LengthMismatch {
                expected: raw_bytes,
                actual: out.len().min(expected_out),
            });
        }
        let vecs_per_group = n_vecs / n_groups;
        let mut pos = 18usize;
        if p.len() < pos + n_groups * d * 2 {
            return Err(CodecError::Backend("truncated TQ37 means".into()));
        }
        let mut means = vec![0.0f32; n_groups * d];
        for m in &mut means {
            *m = bf16_to_f32(u16::from_le_bytes([p[pos], p[pos + 1]]));
            pos += 2;
        }

        let packed3_len = d.div_ceil(8) * 3;
        let qjl_sign_len = d.div_ceil(8);
        let sqrt_d = (d as f32).sqrt();
        let qjl_factor_base = (std::f32::consts::FRAC_PI_2).sqrt() / sqrt_d;
        let inv_d_sqrt_d = 1.0 / ((d as f32) * sqrt_d);

        let mut idx3 = vec![0u8; d];
        let mut buf = vec![0.0f32; d];
        let mut qjl_buf = vec![0.0f32; d];

        for v in 0..n_vecs {
            let is_k = v < k_vecs;
            let g = v / vecs_per_group;
            let mean = &means[g * d..(g + 1) * d];
            if pos + 2 + packed3_len > p.len() {
                return Err(CodecError::Backend("truncated TQ37 vector".into()));
            }
            let norm = bf16_to_f32(u16::from_le_bytes([p[pos], p[pos + 1]]));
            pos += 2;
            unpack_3bit(&p[pos..pos + packed3_len], d, &mut idx3);
            pos += packed3_len;

            for (slot, &idx) in buf.iter_mut().zip(idx3.iter()) {
                *slot = LLOYD_MAX_3B[usize::from(idx)];
            }

            if has_qjl && is_k {
                if pos + 2 + qjl_sign_len > p.len() {
                    return Err(CodecError::Backend("truncated TQ37 QJL".into()));
                }
                let r_norm = bf16_to_f32(u16::from_le_bytes([p[pos], p[pos + 1]]));
                pos += 2;
                for (ci, &byte) in p[pos..pos + qjl_sign_len].iter().enumerate() {
                    let base = ci * 8;
                    let lim = (d - base).min(8);
                    for bit in 0..lim {
                        qjl_buf[base + bit] = if (byte >> bit) & 1 != 0 { 1.0 } else { -1.0 };
                    }
                }
                pos += qjl_sign_len;
                fwht_unscaled(&mut qjl_buf);
                let qjl_scale = qjl_factor_base * r_norm;
                for ((b, &q), &sq) in buf.iter_mut().zip(qjl_buf.iter()).zip(self.sqjl.iter()) {
                    *b += q * sq * qjl_scale;
                }
            }

            fwht_unscaled(&mut buf);
            for (x, &s2) in buf.iter_mut().zip(&self.s2) {
                *x *= s2;
            }
            fwht_unscaled(&mut buf);

            let out_scale = norm * inv_d_sqrt_d;
            let out_row = &mut out[v * vec_bytes..(v + 1) * vec_bytes];
            for (((dst, &b), &s1), &m) in out_row
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(buf.iter())
                .zip(self.s1.iter())
                .zip(mean.iter())
            {
                *dst = f32_to_bf16(b * s1 * out_scale + m).to_le_bytes();
            }
        }
        Ok(())
    }
}

/// Exact 2-bit Lloyd-Max centroids for N(0, 1).
const LLOYD_MAX_2B: [f32; 4] = [-1.510_417_6, -0.452_780_04, 0.452_780_04, 1.510_417_6];
const LLOYD_THRESH_2B: [f32; 3] = [-0.981_598_8, 0.0, 0.981_598_8];

fn pack_2bit(indices: &[u8], out: &mut Vec<u8>) {
    for chunk in indices.chunks(4) {
        let mut b = 0u8;
        for (i, &idx) in chunk.iter().enumerate() {
            b |= (idx & 0x03) << (2 * i);
        }
        out.push(b);
    }
}

fn unpack_2bit(bytes: &[u8], out: &mut [u8]) {
    let mut pos = 0usize;
    for &b in bytes {
        for i in 0..4 {
            if pos >= out.len() {
                break;
            }
            out[pos] = (b >> (2 * i)) & 0x03;
            pos += 1;
        }
    }
}

/// Fast IEEE-like FP8 E4M3FN conversion (`[-448.0, 448.0]`, bias=7, no Inf, 0x7F/0xFF = NaN).
#[inline(always)]
fn f32_to_fp8_e4m3(x: f32) -> u8 {
    if !x.is_finite() {
        return 0;
    }
    let sign = u8::from(x.is_sign_negative()) << 7;
    let ax = x.abs().min(448.0);
    if ax == 0.0 {
        return sign;
    }
    let bits = ax.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    let e4 = exp + 7;
    if e4 <= 0 {
        // Subnormal: value = m * 2^-9
        let m = (ax * 512.0).round() as u32;
        if m == 0 {
            return sign;
        }
        if m >= 8 {
            return sign | 0x08;
        }
        return sign | (m as u8);
    }
    if e4 > 15 {
        // Max finite E4M3FN is exp=15, mant=6 (448.0) -> 0x7E
        return sign | 0x7E;
    }
    // Round 23-bit mantissa to 3 bits
    let m3 = (mant + (1 << 19)) >> 20;
    if m3 >= 8 {
        let next_e = e4 + 1;
        if next_e > 15 {
            return sign | 0x7E;
        }
        sign | ((next_e as u8) << 3)
    } else if e4 == 15 && m3 >= 7 {
        sign | 0x7E
    } else {
        sign | ((e4 as u8) << 3) | (m3 as u8)
    }
}

static FP8_E4M3_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut lut = [0.0f32; 256];
    for b in 0..256u16 {
        let byte = b as u8;
        let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((byte >> 3) & 0x0F) as i32;
        let mant = (byte & 0x07) as f32;
        lut[b as usize] = if exp == 0 {
            sign * (mant / 512.0)
        } else if exp == 15 && mant >= 7.0 {
            0.0
        } else {
            sign * (1.0 + mant / 8.0) * (2.0f32).powi(exp - 7)
        };
    }
    lut
});

/// Zero-calibration ~2.0x per-vector absmax FP8 E4M3FN codec for BF16 KV caches.
#[derive(Debug, Clone)]
pub struct Fp8E4m3RustCodec {
    pub head_dim: usize,
}

impl Fp8E4m3RustCodec {
    pub fn new(head_dim: usize) -> Result<Self, CodecError> {
        if head_dim == 0 {
            return Err(CodecError::Backend("head_dim must be > 0".into()));
        }
        Ok(Self { head_dim })
    }
}

impl KvCodec for Fp8E4m3RustCodec {
    fn id(&self) -> CodecId {
        CodecId::Fp8E4m3
    }

    fn encode(&self, channel: ChannelKind, raw: &[u8]) -> Result<EncodedChunk, CodecError> {
        if !self.supports_channel(channel) {
            return Err(CodecError::UnsupportedChannel {
                codec: self.id(),
                channel,
            });
        }
        let d = self.head_dim;
        let vec_bytes = d * 2;
        if raw.is_empty() || !raw.len().is_multiple_of(vec_bytes) {
            return Err(CodecError::Backend(format!(
                "raw len {} not a multiple of BF16 vector size {vec_bytes}",
                raw.len()
            )));
        }
        let n_vecs = raw.len() / vec_bytes;
        // Header: magic(4) + n_vecs(4) + dim(2) + per-vector [scale_bf16(2) + fp8(d)]
        let stride = 2 + d;
        let mut payload = vec![0u8; 10 + n_vecs * stride];
        payload[0..4].copy_from_slice(b"FP8M");
        payload[4..8].copy_from_slice(&(n_vecs as u32).to_le_bytes());
        payload[8..10].copy_from_slice(&(d as u16).to_le_bytes());

        let mut row = vec![0.0f32; d];
        let body = &mut payload[10..];
        for (raw_vec, dst_vec) in raw
            .chunks_exact(vec_bytes)
            .zip(body.chunks_exact_mut(stride))
        {
            let mut amax = 0.0f32;
            for (slot, bf) in row.iter_mut().zip(raw_vec.as_chunks::<2>().0) {
                let val = bf16_to_f32(u16::from_le_bytes(*bf));
                *slot = val;
                let a = val.abs();
                if a > amax {
                    amax = a;
                }
            }
            let scale = (amax / 448.0).max(1e-6);
            let scale_bf = f32_to_bf16(scale);
            let scale_eff = bf16_to_f32(scale_bf).max(1e-6);
            dst_vec[0..2].copy_from_slice(&scale_bf.to_le_bytes());
            let inv = 1.0 / scale_eff;
            for (dst_b, &val) in dst_vec[2..].iter_mut().zip(row.iter()) {
                *dst_b = f32_to_fp8_e4m3(val * inv);
            }
        }
        Ok(EncodedChunk {
            codec: self.id(),
            channel,
            raw_bytes: raw.len(),
            payload,
        })
    }

    fn decode(&self, encoded: &EncodedChunk) -> Result<Vec<u8>, CodecError> {
        let mut out = vec![0u8; encoded.raw_bytes];
        self.decode_slice_into(&encoded.payload, encoded.raw_bytes, &mut out)?;
        Ok(out)
    }
}

impl Fp8E4m3RustCodec {
    /// Validates a compact `FP8M` payload header and exact length against `raw_bytes`
    /// without allocating or decoding.
    pub fn validate_payload(p: &[u8], raw_bytes: usize) -> Result<(), CodecError> {
        Self::validate_payload_with_dim(p, raw_bytes, None)
    }

    /// Validates a compact `FP8M` payload header, exact length against `raw_bytes`, and
    /// optionally exact vector dimension `expected_dim` (required by GPU compact `FP8M` loads
    /// so client stride calculations cannot diverge from stored vector geometry).
    pub fn validate_payload_with_dim(
        p: &[u8],
        raw_bytes: usize,
        expected_dim: Option<usize>,
    ) -> Result<(), CodecError> {
        if p.len() < 10 || &p[0..4] != b"FP8M" {
            return Err(CodecError::Backend("corrupt FP8M header".into()));
        }
        let n_vecs = u32::from_le_bytes(p[4..8].try_into().unwrap()) as usize;
        let d = u16::from_le_bytes(p[8..10].try_into().unwrap()) as usize;
        if d == 0 || n_vecs == 0 {
            return Err(CodecError::Backend("empty FP8M payload".into()));
        }
        if let Some(exp_d) = expected_dim
            && d != exp_d
        {
            return Err(CodecError::Backend(format!(
                "FP8M head_dim {d} != negotiated head_dim {exp_d}"
            )));
        }
        let expected_p = n_vecs
            .checked_mul(2usize.saturating_add(d))
            .and_then(|n| n.checked_add(10))
            .ok_or_else(|| CodecError::Backend("FP8M payload length overflow".into()))?;
        if p.len() != expected_p {
            return Err(CodecError::Backend("truncated FP8M payload".into()));
        }
        let expected_raw = n_vecs
            .checked_mul(d)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| CodecError::Backend("FP8M raw length overflow".into()))?;
        if expected_raw != raw_bytes {
            return Err(CodecError::LengthMismatch {
                expected: raw_bytes,
                actual: expected_raw,
            });
        }
        Ok(())
    }

    /// Decodes an `FP8M` payload directly into `out` (`len == raw_bytes`) using the 256-entry LUT.
    /// Processes 8 elements per inner iteration so LLVM auto-vectorizes multiply + BF16 rounding.
    pub fn decode_slice_into(
        &self,
        p: &[u8],
        raw_bytes: usize,
        out: &mut [u8],
    ) -> Result<(), CodecError> {
        Self::validate_payload(p, raw_bytes)?;
        if out.len() != raw_bytes {
            return Err(CodecError::LengthMismatch {
                expected: raw_bytes,
                actual: out.len(),
            });
        }
        let n_vecs = u32::from_le_bytes(p[4..8].try_into().unwrap()) as usize;
        let d = u16::from_le_bytes(p[8..10].try_into().unwrap()) as usize;
        let vec_bytes = d * 2;
        let lut = &*FP8_E4M3_LUT;
        let mut pos = 10usize;
        for v in 0..n_vecs {
            let scale = bf16_to_f32(u16::from_le_bytes([p[pos], p[pos + 1]]));
            pos += 2;
            let src_row = &p[pos..pos + d];
            let row_out = &mut out[v * vec_bytes..(v + 1) * vec_bytes];
            let (dst_octs, dst_rem) = row_out.as_chunks_mut::<16>();
            let (src_octs, src_rem) = src_row.as_chunks::<8>();
            for (dst16, src8) in dst_octs.iter_mut().zip(src_octs.iter()) {
                let mut vals = [0.0f32; 8];
                for i in 0..8 {
                    vals[i] = lut[usize::from(src8[i])] * scale;
                }
                for i in 0..8 {
                    let b = f32_to_bf16(vals[i]).to_le_bytes();
                    dst16[2 * i] = b[0];
                    dst16[2 * i + 1] = b[1];
                }
            }
            for (dst2, &q) in dst_rem.as_chunks_mut::<2>().0.iter_mut().zip(src_rem) {
                *dst2 = f32_to_bf16(lut[usize::from(q)] * scale).to_le_bytes();
            }
            pos += d;
        }
        Ok(())
    }
}

/// High-density data-oblivious chunk-centered 2-pass FWHT + 2-bit Lloyd-Max + 1-bit K-side QJL
/// codec (~5.3x-5.8x compression, 2.5 bits/scalar avg, zero external calibration).
#[derive(Debug, Clone)]
pub struct TurboQuant25RustCodec {
    pub head_dim: usize,
    pub n_kv_heads: usize,
    pub enable_qjl: bool,
    s1: Vec<f32>,
    s2: Vec<f32>,
    sqjl: Vec<f32>,
}

impl TurboQuant25RustCodec {
    pub fn new(head_dim: usize, n_kv_heads: usize, enable_qjl: bool) -> Result<Self, CodecError> {
        if head_dim == 0 || !head_dim.is_power_of_two() {
            return Err(CodecError::Backend(format!(
                "head_dim must be a power of two, got {head_dim}"
            )));
        }
        Ok(Self {
            head_dim,
            n_kv_heads: n_kv_heads.max(1),
            enable_qjl,
            s1: rademacher_signs(head_dim, 0x51A0_0001),
            s2: rademacher_signs(head_dim, 0x51A0_0002),
            sqjl: rademacher_signs(head_dim, 0x51A0_0003),
        })
    }
}

impl KvCodec for TurboQuant25RustCodec {
    fn id(&self) -> CodecId {
        CodecId::TurboQuant25
    }

    fn encode(&self, channel: ChannelKind, raw: &[u8]) -> Result<EncodedChunk, CodecError> {
        if !self.supports_channel(channel) {
            return Err(CodecError::UnsupportedChannel {
                codec: self.id(),
                channel,
            });
        }
        let d = self.head_dim;
        let vec_bytes = d * 2;
        if raw.is_empty() || !raw.len().is_multiple_of(vec_bytes) {
            return Err(CodecError::Backend(format!(
                "raw len {} not a multiple of BF16 vector size {vec_bytes}",
                raw.len()
            )));
        }
        let n_vecs = raw.len() / vec_bytes;
        let sqrt_d = (d as f32).sqrt();
        let k_vecs = if n_vecs >= 2 && n_vecs.is_multiple_of(2) {
            n_vecs / 2
        } else {
            n_vecs
        };
        let n_groups = if n_vecs.is_multiple_of(2 * self.n_kv_heads) {
            2 * self.n_kv_heads
        } else if n_vecs.is_multiple_of(2) {
            2
        } else {
            1
        };
        let vecs_per_group = n_vecs / n_groups;

        let mut means = vec![0.0f32; n_groups * d];
        for g in 0..n_groups {
            let mean = &mut means[g * d..(g + 1) * d];
            let g_start = g * vecs_per_group;
            for v in g_start..g_start + vecs_per_group {
                let row_raw = &raw[v * vec_bytes..(v + 1) * vec_bytes];
                for (m_slot, bf) in mean.iter_mut().zip(row_raw.as_chunks::<2>().0) {
                    *m_slot += bf16_to_f32(u16::from_le_bytes(*bf));
                }
            }
            let inv_g = 1.0 / (vecs_per_group as f32);
            for m in mean.iter_mut() {
                *m *= inv_g;
            }
        }

        let mut payload = Vec::with_capacity(18 + n_groups * d * 2 + n_vecs * (d / 4 + 4));
        payload.extend_from_slice(b"TQ25");
        payload.extend_from_slice(&(n_vecs as u32).to_le_bytes());
        payload.extend_from_slice(&(k_vecs as u32).to_le_bytes());
        payload.extend_from_slice(&(d as u16).to_le_bytes());
        payload.extend_from_slice(&(n_groups as u16).to_le_bytes());
        payload.extend_from_slice(&(u16::from(self.enable_qjl)).to_le_bytes());
        for &m in &means {
            payload.extend_from_slice(&f32_to_bf16(m).to_le_bytes());
        }

        let inv_sqrt_d = 1.0 / sqrt_d;
        let mut buf = vec![0.0f32; d];
        let mut res = vec![0.0f32; d];
        let mut idx2 = vec![0u8; d];

        for v in 0..n_vecs {
            let is_k = v < k_vecs;
            let g = v / vecs_per_group;
            let mean = &means[g * d..(g + 1) * d];
            let row_raw = &raw[v * vec_bytes..(v + 1) * vec_bytes];
            let mut norm_sq = 0.0f32;
            for ((slot, &m), bf) in buf
                .iter_mut()
                .zip(mean.iter())
                .zip(row_raw.as_chunks::<2>().0)
            {
                let c = bf16_to_f32(u16::from_le_bytes(*bf)) - m;
                *slot = c;
                norm_sq += c * c;
            }
            let norm = norm_sq.sqrt().max(1e-6);
            let fused_scale = inv_sqrt_d / norm;
            for (b, &s) in buf.iter_mut().zip(self.s1.iter()) {
                *b *= fused_scale * s;
            }
            fwht_unscaled(&mut buf);
            for (b, &s) in buf.iter_mut().zip(self.s2.iter()) {
                *b *= s;
            }
            fwht_unscaled(&mut buf);

            for (idx_slot, &y) in idx2.iter_mut().zip(buf.iter()) {
                *idx_slot = u8::from(y > LLOYD_THRESH_2B[0])
                    + u8::from(y > LLOYD_THRESH_2B[1])
                    + u8::from(y > LLOYD_THRESH_2B[2]);
            }

            payload.extend_from_slice(&f32_to_bf16(norm).to_le_bytes());
            pack_2bit(&idx2, &mut payload);

            if self.enable_qjl && is_k {
                let mut rn_sq = 0.0f32;
                for (((r_slot, &b), &idx), &s) in res
                    .iter_mut()
                    .zip(buf.iter())
                    .zip(idx2.iter())
                    .zip(self.sqjl.iter())
                {
                    let r = b - LLOYD_MAX_2B[usize::from(idx)];
                    rn_sq += r * r;
                    *r_slot = r * s;
                }
                let r_norm = rn_sq.sqrt() * inv_sqrt_d;
                fwht_unscaled(&mut res);
                payload.extend_from_slice(&f32_to_bf16(r_norm).to_le_bytes());
                for chunk in res.chunks(8) {
                    let mut byte = 0u8;
                    for (bit, &val) in chunk.iter().enumerate() {
                        if val >= 0.0 {
                            byte |= 1 << bit;
                        }
                    }
                    payload.push(byte);
                }
            }
        }

        Ok(EncodedChunk {
            codec: self.id(),
            channel,
            raw_bytes: raw.len(),
            payload,
        })
    }

    fn decode(&self, encoded: &EncodedChunk) -> Result<Vec<u8>, CodecError> {
        let mut out = vec![0u8; encoded.raw_bytes];
        self.decode_slice_into(&encoded.payload, encoded.raw_bytes, &mut out)?;
        Ok(out)
    }
}

impl TurboQuant25RustCodec {
    /// Decodes a `TQ25` payload directly into `out` (`len == raw_bytes`) with zero output alloc.
    pub fn decode_slice_into(
        &self,
        p: &[u8],
        raw_bytes: usize,
        out: &mut [u8],
    ) -> Result<(), CodecError> {
        if p.len() < 18 || &p[0..4] != b"TQ25" {
            return Err(CodecError::Backend("corrupt TQ25 header".into()));
        }
        let n_vecs = u32::from_le_bytes(p[4..8].try_into().unwrap()) as usize;
        let k_vecs = u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize;
        let d = u16::from_le_bytes(p[12..14].try_into().unwrap()) as usize;
        let n_groups = u16::from_le_bytes(p[14..16].try_into().unwrap()) as usize;
        let has_qjl = u16::from_le_bytes(p[16..18].try_into().unwrap()) != 0;
        if d != self.head_dim || n_groups == 0 || !n_vecs.is_multiple_of(n_groups) {
            return Err(CodecError::Backend(format!(
                "invalid TQ25 geometry: dim={d}, n_vecs={n_vecs}, n_groups={n_groups}"
            )));
        }
        let vec_bytes = d * 2;
        if n_vecs.saturating_mul(vec_bytes) != raw_bytes || out.len() != raw_bytes {
            return Err(CodecError::LengthMismatch {
                expected: raw_bytes,
                actual: out.len(),
            });
        }
        let sqrt_d = (d as f32).sqrt();
        let vecs_per_group = n_vecs / n_groups.max(1);

        let mut pos = 18usize;
        let mean_bytes = n_groups * d * 2;
        if pos + mean_bytes > p.len() {
            return Err(CodecError::Backend("truncated TQ25 means".into()));
        }
        let mut means = vec![0.0f32; n_groups * d];
        for m in &mut means {
            *m = bf16_to_f32(u16::from_le_bytes([p[pos], p[pos + 1]]));
            pos += 2;
        }

        let packed_2b_len = d.div_ceil(4);
        let qjl_bytes = d.div_ceil(8);
        let qjl_factor_base = (std::f32::consts::FRAC_PI_2).sqrt() / (d as f32);
        let inv_d_sqrt_d = 1.0 / ((d as f32) * sqrt_d);

        let mut idx2 = vec![0u8; d];
        let mut buf = vec![0.0f32; d];
        let mut qbuf = vec![0.0f32; d];

        for v in 0..n_vecs {
            let is_k = v < k_vecs;
            let g = v / vecs_per_group;
            let mean = &means[g * d..(g + 1) * d];
            if pos + 2 + packed_2b_len > p.len() {
                return Err(CodecError::Backend("truncated TQ25 vector".into()));
            }
            let norm = bf16_to_f32(u16::from_le_bytes([p[pos], p[pos + 1]]));
            pos += 2;
            unpack_2bit(&p[pos..pos + packed_2b_len], &mut idx2);
            pos += packed_2b_len;

            for (slot, &idx) in buf.iter_mut().zip(idx2.iter()) {
                *slot = LLOYD_MAX_2B[usize::from(idx)];
            }

            if has_qjl && is_k {
                if pos + 2 + qjl_bytes > p.len() {
                    return Err(CodecError::Backend("truncated TQ25 QJL".into()));
                }
                let r_norm = bf16_to_f32(u16::from_le_bytes([p[pos], p[pos + 1]]));
                pos += 2;
                for (ci, &byte) in p[pos..pos + qjl_bytes].iter().enumerate() {
                    let base = ci * 8;
                    let lim = (d - base).min(8);
                    for bit in 0..lim {
                        qbuf[base + bit] = if (byte >> bit) & 1 != 0 { 1.0 } else { -1.0 };
                    }
                }
                pos += qjl_bytes;
                fwht_unscaled(&mut qbuf);
                let factor = r_norm * qjl_factor_base * sqrt_d;
                for ((b, &q), &sq) in buf.iter_mut().zip(qbuf.iter()).zip(self.sqjl.iter()) {
                    *b += factor * q * sq;
                }
            }

            fwht_unscaled(&mut buf);
            for (b, &s) in buf.iter_mut().zip(self.s2.iter()) {
                *b *= s;
            }
            fwht_unscaled(&mut buf);
            let out_scale = norm * inv_d_sqrt_d;
            let out_row = &mut out[v * vec_bytes..(v + 1) * vec_bytes];
            for (((dst, &b), &s1), &m) in out_row
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(buf.iter())
                .zip(self.s1.iter())
                .zip(mean.iter())
            {
                *dst = f32_to_bf16(b * s1 * out_scale + m).to_le_bytes();
            }
        }
        Ok(())
    }
}

/// Dispatches encoding across supported codecs, enforcing lossless passthrough on
/// `RecurrentState` and `SinkTailVerbatim` channels.
pub fn encode_with_codec(
    codec_id: CodecId,
    channel: ChannelKind,
    raw: &[u8],
    head_dim: usize,
    n_kv_heads: usize,
) -> Result<EncodedChunk, CodecError> {
    let effective = if matches!(
        channel,
        ChannelKind::RecurrentState | ChannelKind::SinkTailVerbatim
    ) {
        CodecId::Passthrough
    } else {
        codec_id
    };

    match effective {
        CodecId::Passthrough => PassthroughCodec.encode(channel, raw),
        CodecId::Fp8E4m3 => Fp8E4m3RustCodec::new(head_dim)?.encode(channel, raw),
        CodecId::TurboQuant35 => {
            let c = TurboQuant35RustCodec::new(head_dim, n_kv_heads, true)?;
            c.encode(channel, raw)
        }
        CodecId::TurboQuant25 => {
            let c = TurboQuant25RustCodec::new(head_dim, n_kv_heads, true)?;
            c.encode(channel, raw)
        }
        other => Err(CodecError::Backend(format!(
            "codec {other:?} requires external calibration via KvtcPerLayerRustCodec"
        ))),
    }
}

/// Dispatches encoding across supported codecs, moving `raw` directly without cloning
/// when `Passthrough` (or a mandatory lossless channel) applies.
pub fn encode_with_codec_owned(
    codec_id: CodecId,
    channel: ChannelKind,
    raw: Vec<u8>,
    head_dim: usize,
    n_kv_heads: usize,
) -> Result<EncodedChunk, CodecError> {
    let effective = if matches!(
        channel,
        ChannelKind::RecurrentState | ChannelKind::SinkTailVerbatim
    ) {
        CodecId::Passthrough
    } else {
        codec_id
    };
    if effective == CodecId::Passthrough {
        let raw_bytes = raw.len();
        return Ok(EncodedChunk {
            codec: CodecId::Passthrough,
            channel,
            raw_bytes,
            payload: raw,
        });
    }
    encode_with_codec(effective, channel, &raw, head_dim, n_kv_heads)
}

/// Decodes an encoded payload slice directly into caller-owned `dst` (`len == raw_bytes`)
/// with zero intermediate output allocation (eliminating per-chunk `mmap`/`munmap` churn).
pub fn decode_slice_into(
    codec: CodecId,
    payload: &[u8],
    raw_bytes: usize,
    head_dim: usize,
    n_kv_heads: usize,
    dst: &mut [u8],
) -> Result<(), CodecError> {
    if dst.len() != raw_bytes {
        return Err(CodecError::LengthMismatch {
            expected: raw_bytes,
            actual: dst.len(),
        });
    }
    match codec {
        CodecId::Passthrough => {
            if payload.len() != raw_bytes {
                return Err(CodecError::LengthMismatch {
                    expected: raw_bytes,
                    actual: payload.len(),
                });
            }
            dst.copy_from_slice(payload);
            Ok(())
        }
        CodecId::Fp8E4m3 => {
            Fp8E4m3RustCodec::new(head_dim)?.decode_slice_into(payload, raw_bytes, dst)
        }
        CodecId::TurboQuant35 => TurboQuant35RustCodec::new(head_dim, n_kv_heads, true)?
            .decode_slice_into(payload, raw_bytes, dst),
        CodecId::TurboQuant25 => TurboQuant25RustCodec::new(head_dim, n_kv_heads, true)?
            .decode_slice_into(payload, raw_bytes, dst),
        other => Err(CodecError::Backend(format!(
            "codec {other:?} decoder requires KvtcPerLayerRustCodec"
        ))),
    }
}

/// Dispatches decoding according to `encoded.codec`.
pub fn decode_with_codec(
    encoded: &EncodedChunk,
    head_dim: usize,
    n_kv_heads: usize,
) -> Result<Vec<u8>, CodecError> {
    match encoded.codec {
        CodecId::Passthrough => PassthroughCodec.decode(encoded),
        CodecId::Fp8E4m3 => Fp8E4m3RustCodec::new(head_dim)?.decode(encoded),
        CodecId::TurboQuant35 => {
            let c = TurboQuant35RustCodec::new(head_dim, n_kv_heads, true)?;
            c.decode(encoded)
        }
        CodecId::TurboQuant25 => {
            let c = TurboQuant25RustCodec::new(head_dim, n_kv_heads, true)?;
            c.decode(encoded)
        }
        other => Err(CodecError::Backend(format!(
            "codec {other:?} decoder requires KvtcPerLayerRustCodec"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turboquant35_rust_roundtrips_bf16_with_high_cosine_and_compression() {
        let d = 128;
        let n_vecs = 1024; // 64 tokens x 8 KV heads x (K, V) = 256 KiB BF16 chunk
        let mut raw = Vec::with_capacity(n_vecs * d * 2);
        let mut s = 123456789u64;
        let mut ref_f32 = Vec::with_capacity(n_vecs * d);
        for v in 0..n_vecs {
            for i in 0..d {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5;
                // Add realistic QK-Norm per-channel DC bias
                let bias = if i % 7 == 0 { 2.5 } else { -0.4 };
                let val = bias + u * 1.2 + ((v % 13) as f32) * 0.02;
                let bf = f32_to_bf16(val);
                raw.extend_from_slice(&bf.to_le_bytes());
                ref_f32.push(bf16_to_f32(bf));
            }
        }

        let codec = TurboQuant35RustCodec::new(d, 8, true).unwrap();
        let enc = codec.encode(ChannelKind::AttentionKv, &raw).unwrap();
        assert!(
            enc.compression_ratio() > 3.5,
            "ratio={}",
            enc.compression_ratio()
        );
        let dec = codec.decode(&enc).unwrap();
        assert_eq!(dec.len(), raw.len());

        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        for i in 0..ref_f32.len() {
            let a = f64::from(ref_f32[i]);
            let b = f64::from(bf16_to_f32(u16::from_le_bytes([
                dec[2 * i],
                dec[2 * i + 1],
            ])));
            dot += a * b;
            n1 += a * a;
            n2 += b * b;
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(cos > 0.985, "cosine similarity too low: {cos}");
    }

    #[test]
    fn fp8_e4m3_and_turboquant25_roundtrip_bf16() {
        let d = 128;
        let n_vecs = 512;
        let mut raw = Vec::with_capacity(n_vecs * d * 2);
        let mut ref_f32 = Vec::with_capacity(n_vecs * d);
        let mut s = 987654321u64;
        for v in 0..n_vecs {
            for i in 0..d {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5;
                let bias = if i % 5 == 0 { 1.8 } else { -0.3 };
                let val = bias + u * 1.1 + ((v % 7) as f32) * 0.03;
                let bf = f32_to_bf16(val);
                raw.extend_from_slice(&bf.to_le_bytes());
                ref_f32.push(bf16_to_f32(bf));
            }
        }

        let cosine = |dec: &[u8]| -> f64 {
            let (mut dot, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..ref_f32.len() {
                let a = f64::from(ref_f32[i]);
                let b = f64::from(bf16_to_f32(u16::from_le_bytes([
                    dec[2 * i],
                    dec[2 * i + 1],
                ])));
                dot += a * b;
                n1 += a * a;
                n2 += b * b;
            }
            dot / (n1.sqrt() * n2.sqrt())
        };

        // 1. FP8 E4M3FN (~1.97x, cos > 0.999)
        let enc_fp8 =
            encode_with_codec(CodecId::Fp8E4m3, ChannelKind::AttentionKv, &raw, d, 8).unwrap();
        assert!(
            enc_fp8.compression_ratio() > 1.90,
            "fp8 ratio={}",
            enc_fp8.compression_ratio()
        );
        let dec_fp8 = decode_with_codec(&enc_fp8, d, 8).unwrap();
        assert_eq!(dec_fp8.len(), raw.len());
        assert!(cosine(&dec_fp8) > 0.999, "fp8 cos={}", cosine(&dec_fp8));

        // 2. TurboQuant25 (~5.0x+, cos > 0.93)
        let enc_25 =
            encode_with_codec(CodecId::TurboQuant25, ChannelKind::AttentionKv, &raw, d, 8).unwrap();
        assert!(
            enc_25.compression_ratio() > 4.8,
            "tq25 ratio={}",
            enc_25.compression_ratio()
        );
        let dec_25 = decode_with_codec(&enc_25, d, 8).unwrap();
        assert_eq!(dec_25.len(), raw.len());
        assert!(cosine(&dec_25) > 0.93, "tq25 cos={}", cosine(&dec_25));

        // 3. Direct zero-alloc `decode_slice_into` matches `decode_with_codec` bit-for-bit
        //    across Passthrough, Fp8E4m3, TurboQuant35, and TurboQuant25.
        let enc_pt = encode_with_codec_owned(
            CodecId::Passthrough,
            ChannelKind::AttentionKv,
            raw.clone(),
            d,
            8,
        )
        .unwrap();
        let enc_35 = encode_with_codec_owned(
            CodecId::TurboQuant35,
            ChannelKind::AttentionKv,
            raw.clone(),
            d,
            8,
        )
        .unwrap();
        for enc in [&enc_pt, &enc_fp8, &enc_35, &enc_25] {
            let expected = decode_with_codec(enc, d, 8).unwrap();
            let mut direct = vec![0xAAu8; enc.raw_bytes];
            decode_slice_into(enc.codec, &enc.payload, enc.raw_bytes, d, 8, &mut direct).unwrap();
            assert_eq!(
                direct, expected,
                "direct decode mismatch for {:?}",
                enc.codec
            );
        }
    }

    #[test]
    fn fp8_e4m3_decode_slice_into_bit_exact_all_256_codes_and_validate_payload() {
        let lut = &*FP8_E4M3_LUT;
        // Exercise both exact multiple of 8 (128) and non-multiple tail (13) with all 256 codes.
        for d in [13usize, 128usize] {
            let n_vecs = (256usize).div_ceil(d);
            let raw_bytes = n_vecs * d * 2;
            let mut payload = Vec::with_capacity(10 + n_vecs * (2 + d));
            payload.extend_from_slice(b"FP8M");
            payload.extend_from_slice(&(n_vecs as u32).to_le_bytes());
            payload.extend_from_slice(&(d as u16).to_le_bytes());
            let mut expected = Vec::with_capacity(raw_bytes);
            for v in 0..n_vecs {
                let scale_bf = f32_to_bf16(0.375 * ((v + 1) as f32));
                let scale = bf16_to_f32(scale_bf);
                payload.extend_from_slice(&scale_bf.to_le_bytes());
                for j in 0..d {
                    let q = ((v * d + j) & 0xFF) as u8;
                    payload.push(q);
                    expected
                        .extend_from_slice(&f32_to_bf16(lut[usize::from(q)] * scale).to_le_bytes());
                }
            }

            Fp8E4m3RustCodec::validate_payload(&payload, raw_bytes).unwrap();
            let mut actual = vec![0x55u8; raw_bytes];
            Fp8E4m3RustCodec::new(d)
                .unwrap()
                .decode_slice_into(&payload, raw_bytes, &mut actual)
                .unwrap();
            assert_eq!(actual, expected, "bit-exact mismatch for d={d}");

            // Negative validation checks.
            assert!(Fp8E4m3RustCodec::validate_payload(&payload[..9], raw_bytes).is_err());
            assert!(
                Fp8E4m3RustCodec::validate_payload(&payload[..payload.len() - 1], raw_bytes)
                    .is_err()
            );
            assert!(Fp8E4m3RustCodec::validate_payload(&payload, raw_bytes + 2).is_err());
            let mut bad_magic = payload.clone();
            bad_magic[0] = b'X';
            assert!(Fp8E4m3RustCodec::validate_payload(&bad_magic, raw_bytes).is_err());
        }
    }
}
