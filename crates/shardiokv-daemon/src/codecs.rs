//! Native Rust KV codecs (zero Python/PyTorch dependency):
//! - `Passthrough` (lossless; mandatory for hybrid GDN/SSM states and sink/tail windows)
//! - `TurboQuant35RustCodec` (data-oblivious chunk-centered FWHT + 3-bit Lloyd-Max + 1-bit QJL)
//! - `KvtcPerLayerRustCodec` lives in `crate::kvtc` (`un-RoPE` + per-layer PCA + DP + DEFLATE)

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
#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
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

/// In-place orthonormal Fast Walsh-Hadamard Transform (`dim` must be a power of 2).
fn fwht_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut step = 1;
    while step < n {
        let stride = step * 2;
        for base in (0..n).step_by(stride) {
            for j in 0..step {
                let a = x[base + j];
                let b = x[base + j + step];
                x[base + j] = a + b;
                x[base + j + step] = a - b;
            }
        }
        step = stride;
    }
    let scale = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// Applies 2-pass randomized Hadamard orthogonal rotation (smooths outlier channels into N(0,1)).
fn rotate_forward(v: &mut [f32], s1: &[f32], s2: &[f32]) {
    for (x, &s) in v.iter_mut().zip(s1) {
        *x *= s;
    }
    fwht_inplace(v);
    for (x, &s) in v.iter_mut().zip(s2) {
        *x *= s;
    }
    fwht_inplace(v);
}

/// Exact inverse of [`rotate_forward`].
fn rotate_inverse(v: &mut [f32], s1: &[f32], s2: &[f32]) {
    fwht_inplace(v);
    for (x, &s) in v.iter_mut().zip(s2) {
        *x *= s;
    }
    fwht_inplace(v);
    for (x, &s) in v.iter_mut().zip(s1) {
        *x *= s;
    }
}

#[inline]
fn quantize_3b(val: f32) -> u8 {
    let mut idx = 0u8;
    for &t in &LLOYD_THRESH_3B {
        if val >= t {
            idx += 1;
        } else {
            break;
        }
    }
    idx
}

/// Packs 3-bit indices (8 indices -> 3 bytes).
fn pack_3bit(indices: &[u8], out: &mut Vec<u8>) {
    for chunk in indices.chunks(8) {
        let mut acc: u32 = 0;
        for (i, &val) in chunk.iter().enumerate() {
            acc |= u32::from(val & 0x07) << (3 * i);
        }
        out.push((acc & 0xFF) as u8);
        out.push(((acc >> 8) & 0xFF) as u8);
        out.push(((acc >> 16) & 0xFF) as u8);
    }
}

fn unpack_3bit(bytes: &[u8], count: usize, out: &mut [u8]) {
    let mut pos = 0usize;
    let mut bi = 0usize;
    while pos < count && bi + 2 < bytes.len() {
        let acc = u32::from(bytes[bi])
            | (u32::from(bytes[bi + 1]) << 8)
            | (u32::from(bytes[bi + 2]) << 16);
        bi += 3;
        for i in 0..8 {
            if pos >= count {
                break;
            }
            out[pos] = ((acc >> (3 * i)) & 0x07) as u8;
            pos += 1;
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

        // 1. Convert BF16 -> f32 and compute one mean vector per (K/V, head) group
        let mut means = vec![0.0f32; n_groups * d];
        let mut floats = vec![0.0f32; n_vecs * d];
        for v in 0..n_vecs {
            let g = v / vecs_per_group;
            let m_off = g * d;
            for i in 0..d {
                let off = (v * d + i) * 2;
                let val = bf16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                floats[v * d + i] = val;
                means[m_off + i] += val;
            }
        }
        let inv_g = 1.0 / (vecs_per_group as f32);
        for m in &mut means {
            *m *= inv_g;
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

        let mut buf = vec![0.0f32; d];
        let mut res = vec![0.0f32; d];
        let mut idx3 = vec![0u8; d];

        for v in 0..n_vecs {
            let is_k = v < k_vecs;
            let g = v / vecs_per_group;
            let mean = &means[g * d..(g + 1) * d];
            let row = &floats[v * d..(v + 1) * d];
            let mut norm_sq = 0.0f32;
            for i in 0..d {
                let c = row[i] - mean[i];
                buf[i] = c;
                norm_sq += c * c;
            }
            let norm = norm_sq.sqrt().max(1e-7);
            let inv_norm = 1.0 / norm;
            for x in &mut buf {
                *x *= inv_norm;
            }
            rotate_forward(&mut buf, &self.s1, &self.s2);

            for i in 0..d {
                idx3[i] = quantize_3b(buf[i] * sqrt_d);
            }
            payload.extend_from_slice(&f32_to_bf16(norm).to_le_bytes());
            pack_3bit(&idx3, &mut payload);

            if self.enable_qjl && is_k {
                let mut r_sq = 0.0f32;
                for i in 0..d {
                    let r = buf[i] - (LLOYD_MAX_3B[usize::from(idx3[i])] / sqrt_d);
                    res[i] = r;
                    r_sq += r * r;
                }
                let r_norm = r_sq.sqrt();
                for (x, &s) in res.iter_mut().zip(&self.sqjl) {
                    *x *= s;
                }
                fwht_inplace(&mut res);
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
        if encoded.codec != CodecId::TurboQuant35 {
            return Err(CodecError::CodecMismatch {
                expected: CodecId::TurboQuant35,
                actual: encoded.codec,
            });
        }
        let p = &encoded.payload;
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
        let qjl_factor = (std::f32::consts::FRAC_PI_2).sqrt() / sqrt_d;

        let mut out = Vec::with_capacity(n_vecs * d * 2);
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

            for i in 0..d {
                buf[i] = LLOYD_MAX_3B[usize::from(idx3[i])] / sqrt_d;
            }

            if has_qjl && is_k {
                if pos + 2 + qjl_sign_len > p.len() {
                    return Err(CodecError::Backend("truncated TQ37 QJL".into()));
                }
                let r_norm = bf16_to_f32(u16::from_le_bytes([p[pos], p[pos + 1]]));
                pos += 2;
                for (ci, &byte) in p[pos..pos + qjl_sign_len].iter().enumerate() {
                    for bit in 0..8 {
                        let idx = ci * 8 + bit;
                        if idx < d {
                            qjl_buf[idx] = if (byte >> bit) & 1 != 0 { 1.0 } else { -1.0 };
                        }
                    }
                }
                pos += qjl_sign_len;
                fwht_inplace(&mut qjl_buf);
                for i in 0..d {
                    buf[i] += qjl_buf[i] * self.sqjl[i] * qjl_factor * r_norm;
                }
            }

            rotate_inverse(&mut buf, &self.s1, &self.s2);
            for i in 0..d {
                let val = buf[i] * norm + mean[i];
                out.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
            }
        }

        if out.len() != encoded.raw_bytes {
            return Err(CodecError::LengthMismatch {
                expected: encoded.raw_bytes,
                actual: out.len(),
            });
        }
        Ok(out)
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
#[inline]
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

#[inline]
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 512.0)
    } else if exp == 15 && mant >= 7.0 {
        0.0
    } else {
        sign * (1.0 + mant / 8.0) * (2.0f32).powi(exp - 7)
    }
}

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
        let mut payload = Vec::with_capacity(10 + n_vecs * (2 + d));
        payload.extend_from_slice(b"FP8M");
        payload.extend_from_slice(&(n_vecs as u32).to_le_bytes());
        payload.extend_from_slice(&(d as u16).to_le_bytes());

        let mut row = vec![0.0f32; d];
        for v in 0..n_vecs {
            let mut amax = 0.0f32;
            for (i, slot) in row.iter_mut().enumerate() {
                let off = (v * d + i) * 2;
                let val = bf16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                *slot = val;
                amax = amax.max(val.abs());
            }
            let scale = (amax / 448.0).max(1e-6);
            let scale_bf = f32_to_bf16(scale);
            let scale_eff = bf16_to_f32(scale_bf).max(1e-6);
            payload.extend_from_slice(&scale_bf.to_le_bytes());
            let inv = 1.0 / scale_eff;
            for &val in &row {
                payload.push(f32_to_fp8_e4m3(val * inv));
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
        let p = &encoded.payload;
        if p.len() < 10 || &p[0..4] != b"FP8M" {
            return Err(CodecError::Backend("corrupt FP8M header".into()));
        }
        let n_vecs = u32::from_le_bytes(p[4..8].try_into().unwrap()) as usize;
        let d = u16::from_le_bytes(p[8..10].try_into().unwrap()) as usize;
        let expected_p = 10 + n_vecs * (2 + d);
        if p.len() != expected_p {
            return Err(CodecError::Backend("truncated FP8M payload".into()));
        }
        let mut out = Vec::with_capacity(n_vecs * d * 2);
        let mut pos = 10usize;
        for _ in 0..n_vecs {
            let scale = bf16_to_f32(u16::from_le_bytes([p[pos], p[pos + 1]]));
            pos += 2;
            for &q in &p[pos..pos + d] {
                let val = fp8_e4m3_to_f32(q) * scale;
                out.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
            }
            pos += d;
        }
        if out.len() != encoded.raw_bytes {
            return Err(CodecError::LengthMismatch {
                expected: encoded.raw_bytes,
                actual: out.len(),
            });
        }
        Ok(out)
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
        let mut floats = vec![0.0f32; n_vecs * d];
        for v in 0..n_vecs {
            let g = v / vecs_per_group;
            let m_off = g * d;
            for i in 0..d {
                let off = (v * d + i) * 2;
                let val = bf16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                floats[v * d + i] = val;
                means[m_off + i] += val;
            }
        }
        let inv_g = 1.0 / (vecs_per_group as f32);
        for m in &mut means {
            *m *= inv_g;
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

        let mut buf = vec![0.0f32; d];
        let mut res = vec![0.0f32; d];
        let mut idx2 = vec![0u8; d];

        for v in 0..n_vecs {
            let is_k = v < k_vecs;
            let g = v / vecs_per_group;
            let mean = &means[g * d..(g + 1) * d];
            let row = &floats[v * d..(v + 1) * d];
            let mut norm_sq = 0.0f32;
            for i in 0..d {
                let c = row[i] - mean[i];
                buf[i] = c;
                norm_sq += c * c;
            }
            let norm = norm_sq.sqrt().max(1e-6);
            let inv_norm = 1.0 / norm;
            for x in &mut buf {
                *x *= inv_norm;
            }
            // 2-pass randomized FWHT
            for (b, &s) in buf.iter_mut().zip(self.s1.iter()) {
                *b *= s;
            }
            fwht_inplace(&mut buf);
            for (b, &s) in buf.iter_mut().zip(self.s2.iter()) {
                *b *= s;
            }
            fwht_inplace(&mut buf);

            for i in 0..d {
                let y = buf[i] * sqrt_d;
                let mut idx = 0u8;
                for &th in &LLOYD_THRESH_2B {
                    if y > th {
                        idx += 1;
                    }
                }
                idx2[i] = idx;
                res[i] = buf[i] - LLOYD_MAX_2B[idx as usize] / sqrt_d;
            }

            payload.extend_from_slice(&f32_to_bf16(norm).to_le_bytes());
            pack_2bit(&idx2, &mut payload);

            if self.enable_qjl && is_k {
                let mut rn_sq = 0.0f32;
                for (r_slot, &s) in res.iter_mut().zip(self.sqjl.iter()) {
                    let r = *r_slot;
                    rn_sq += r * r;
                    *r_slot = r * s;
                }
                let r_norm = rn_sq.sqrt();
                fwht_inplace(&mut res);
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
        let p = &encoded.payload;
        if p.len() < 18 || &p[0..4] != b"TQ25" {
            return Err(CodecError::Backend("corrupt TQ25 header".into()));
        }
        let n_vecs = u32::from_le_bytes(p[4..8].try_into().unwrap()) as usize;
        let k_vecs = u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize;
        let d = u16::from_le_bytes(p[12..14].try_into().unwrap()) as usize;
        let n_groups = u16::from_le_bytes(p[14..16].try_into().unwrap()) as usize;
        let has_qjl = u16::from_le_bytes(p[16..18].try_into().unwrap()) != 0;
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
        let qjl_scale = ((std::f32::consts::PI / 2.0).sqrt()) / (d as f32);

        let mut out = Vec::with_capacity(n_vecs * d * 2);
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

            for i in 0..d {
                buf[i] = LLOYD_MAX_2B[idx2[i] as usize] / sqrt_d;
            }

            if has_qjl && is_k {
                if pos + 2 + qjl_bytes > p.len() {
                    return Err(CodecError::Backend("truncated TQ25 QJL".into()));
                }
                let r_norm = bf16_to_f32(u16::from_le_bytes([p[pos], p[pos + 1]]));
                pos += 2;
                for i in 0..d {
                    let bit = (p[pos + i / 8] >> (i % 8)) & 1;
                    qbuf[i] = if bit != 0 { 1.0 } else { -1.0 };
                }
                pos += qjl_bytes;
                fwht_inplace(&mut qbuf);
                let factor = r_norm * qjl_scale * sqrt_d;
                for i in 0..d {
                    buf[i] += factor * qbuf[i] * self.sqjl[i];
                }
            }

            fwht_inplace(&mut buf);
            for (b, &s) in buf.iter_mut().zip(self.s2.iter()) {
                *b *= s;
            }
            fwht_inplace(&mut buf);
            for i in 0..d {
                let val = buf[i] * self.s1[i] * norm + mean[i];
                out.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
            }
        }

        if out.len() != encoded.raw_bytes {
            return Err(CodecError::LengthMismatch {
                expected: encoded.raw_bytes,
                actual: out.len(),
            });
        }
        Ok(out)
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
    }
}
