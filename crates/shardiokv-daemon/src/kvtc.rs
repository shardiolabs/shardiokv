//! Native Rust KVTC (`KV Cache Transform Coding`, arXiv:2511.01815) codec.
//!
//! Loads a binary `.skvcalib` calibration artifact produced once per model by
//! `python/shardiokv_calibrate.py` and performs:
//!   1. Exact inverse RoPE on Keys (using `rope_theta` and `TransferSpec.rope_offset`)
//!   2. Per-layer PCA projection `(X - mean) @ basis / stds`
//!   3. Greedy rate-distortion allocated variable-bitwidth Lloyd-Max quantization (1/2/3/4/6/8 bits per PC)
//!   4. Tight bit-packing + fast DEFLATE entropy coding (`flate2`)

use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Mutex;

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use rayon::prelude::*;
use shardiokv_core::{ChannelKind, CodecError, CodecId, Digest32, EncodedChunk};

use crate::cuda_blas::{CudaBlas, GpuBuf};

/// Optimal N(0, 1) Lloyd-Max centroids for 1..=4 bits.
const LM1: [f32; 2] = [-0.797_884_6, 0.797_884_6];
const LM2: [f32; 4] = [-1.510_417_6, -0.452_780_04, 0.452_780_04, 1.510_417_6];
const LM3: [f32; 8] = [
    -2.151_945_6,
    -1.343_909_3,
    -0.756_005_2,
    -0.245_094_2,
    0.245_094_2,
    0.756_005_2,
    1.343_909_3,
    2.151_945_6,
];
const LM4: [f32; 16] = [
    -2.732_593,
    -2.069_019_8,
    -1.618_049_1,
    -1.256_157_3,
    -0.942_343_9,
    -0.656_758_1,
    -0.388_049_2,
    -0.128_397_84,
    0.128_397_84,
    0.388_049_2,
    0.656_758_1,
    0.942_343_9,
    1.256_157_3,
    1.618_049_1,
    2.069_019_8,
    2.732_593,
];

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn centroids_for_bits(bits: u8) -> Vec<f32> {
    match bits {
        1 => LM1.to_vec(),
        2 => LM2.to_vec(),
        3 => LM3.to_vec(),
        4 => LM4.to_vec(),
        6 => (0..64).map(|i| -3.5 + 7.0 * (i as f32) / 63.0).collect(),
        8 => (0..256).map(|i| -3.5 + 7.0 * (i as f32) / 255.0).collect(),
        _ => vec![0.0],
    }
}

#[inline]
fn quantize_scalar(val: f32, centroids: &[f32]) -> u8 {
    // Binary search on sorted centroids
    let mut lo = 0usize;
    let mut hi = centroids.len() - 1;
    while lo < hi {
        let mid = (lo + hi) / 2;
        let thresh = 0.5 * (centroids[mid] + centroids[mid + 1]);
        if val >= thresh {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo as u8
}

/// Bit-level writer for arbitrary 1..=8 bit streams.
struct BitWriter {
    bytes: Vec<u8>,
    acc: u32,
    bits_in_acc: u8,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            acc: 0,
            bits_in_acc: 0,
        }
    }

    #[inline]
    fn write(&mut self, val: u8, bits: u8) {
        self.acc |= u32::from(val) << self.bits_in_acc;
        self.bits_in_acc += bits;
        while self.bits_in_acc >= 8 {
            self.bytes.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits_in_acc -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits_in_acc > 0 {
            self.bytes.push((self.acc & 0xFF) as u8);
        }
        self.bytes
    }
}

/// Bit-level reader matching [`BitWriter`].
struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    acc: u32,
    bits_in_acc: u8,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            acc: 0,
            bits_in_acc: 0,
        }
    }

    #[inline]
    fn read(&mut self, bits: u8) -> Result<u8, CodecError> {
        while self.bits_in_acc < bits {
            if self.pos >= self.bytes.len() {
                return Err(CodecError::Backend("truncated KVTC bitstream".into()));
            }
            self.acc |= u32::from(self.bytes[self.pos]) << self.bits_in_acc;
            self.pos += 1;
            self.bits_in_acc += 8;
        }
        let mask = (1u32 << bits) - 1;
        let val = (self.acc & mask) as u8;
        self.acc >>= bits;
        self.bits_in_acc -= bits;
        Ok(val)
    }
}

/// One layer's PCA calibration (either K or V).
#[derive(Debug, Clone)]
pub struct LayerPca {
    pub d_cat: usize,
    pub rank: usize,
    pub mean: Vec<f32>,
    pub stds: Vec<f32>,
    pub bit_alloc: Vec<u8>,
    /// Row-major `[d_cat, rank]` orthonormal PCA basis.
    pub basis: Vec<f32>,
    /// Transposed `[rank, d_cat]` basis for contiguous SIMD CPU encode dot products.
    pub basis_t: Vec<f32>,
}

/// Complete per-model KVTC calibration loaded from `.skvcalib`.
#[derive(Debug, Clone)]
pub struct KvtcCalibration {
    pub digest: Digest32,
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub use_unrope: bool,
    pub target_ratio: f32,
    pub layers_k: Vec<LayerPca>,
    pub layers_v: Vec<LayerPca>,
}

impl KvtcCalibration {
    /// Loads and verifies a `.skvcalib` binary calibration file.
    pub fn load_file(path: &Path) -> Result<Self, CodecError> {
        let bytes = fs::read(path)
            .map_err(|e| CodecError::Backend(format!("failed to read {}: {e}", path.display())))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CodecError> {
        if bytes.len() < 32 || &bytes[0..4] != b"SKVC" {
            return Err(CodecError::Backend("invalid .skvcalib magic".into()));
        }
        let digest = *blake3::hash(bytes).as_bytes();
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != 1 && version != 2 {
            return Err(CodecError::Backend(format!(
                "unsupported .skvcalib version {version}"
            )));
        }
        let n_layers = u16::from_le_bytes(bytes[8..10].try_into().unwrap()) as usize;
        let n_kv_heads = u16::from_le_bytes(bytes[10..12].try_into().unwrap()) as usize;
        let head_dim = u16::from_le_bytes(bytes[12..14].try_into().unwrap()) as usize;
        let use_unrope = bytes[14] != 0;
        let group_size = if version == 2 {
            let g = usize::from(bytes[15]);
            if g == 0 {
                return Err(CodecError::Backend(
                    "invalid .skvcalib v2 group_size 0".into(),
                ));
            }
            g
        } else {
            1
        };
        let rope_theta = f64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let target_ratio = f32::from_le_bytes(bytes[24..28].try_into().unwrap());
        if n_layers == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Err(CodecError::Backend(format!(
                "invalid .skvcalib dimensions: n_layers={n_layers}, n_kv_heads={n_kv_heads}, head_dim={head_dim}"
            )));
        }
        if use_unrope
            && (!head_dim.is_multiple_of(2) || !rope_theta.is_finite() || rope_theta <= 0.0)
        {
            return Err(CodecError::Backend(format!(
                "invalid .skvcalib RoPE parameters: head_dim={head_dim}, rope_theta={rope_theta}"
            )));
        }
        if !target_ratio.is_finite() || target_ratio <= 0.0 {
            return Err(CodecError::Backend(format!(
                "invalid .skvcalib target_ratio {target_ratio}"
            )));
        }
        let d_cat = n_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| CodecError::Backend("overflow computing d_cat".into()))?;

        let validate_bits = |bit_alloc: &[u8]| -> Result<usize, CodecError> {
            let mut active = 0usize;
            for &b in bit_alloc {
                match b {
                    0 => {}
                    1 | 2 | 3 | 4 | 6 | 8 => active += 1,
                    other => {
                        return Err(CodecError::Backend(format!(
                            "unsupported .skvcalib bit width {other}"
                        )));
                    }
                }
            }
            if active == 0 {
                return Err(CodecError::Backend(
                    "invalid .skvcalib layer with zero active bit allocations".into(),
                ));
            }
            Ok(active)
        };

        let mut pos = 28usize;
        let mut layers_k = Vec::with_capacity(n_layers);
        let mut layers_v = Vec::with_capacity(n_layers);

        if version == 1 {
            for _layer in 0..n_layers {
                for is_v in 0..2 {
                    if pos.checked_add(2).is_none_or(|end| end > bytes.len()) {
                        return Err(CodecError::Backend("truncated layer header".into()));
                    }
                    let rank = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap()) as usize;
                    pos += 2;
                    if rank == 0 || rank > d_cat {
                        return Err(CodecError::Backend(format!(
                            "invalid .skvcalib rank {rank} for d_cat={d_cat}"
                        )));
                    }

                    let need = d_cat
                        .checked_mul(4)
                        .and_then(|v| rank.checked_mul(4).and_then(|r4| v.checked_add(r4)))
                        .and_then(|v| v.checked_add(rank))
                        .and_then(|v| {
                            d_cat
                                .checked_mul(rank)
                                .and_then(|dr| dr.checked_mul(2))
                                .and_then(|b| v.checked_add(b))
                        })
                        .ok_or_else(|| {
                            CodecError::Backend("overflow computing v1 layer size".into())
                        })?;
                    if pos.checked_add(need).is_none_or(|end| end > bytes.len()) {
                        return Err(CodecError::Backend("truncated layer calibration".into()));
                    }

                    let mut mean = Vec::with_capacity(d_cat);
                    for _ in 0..d_cat {
                        let m = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                        if !m.is_finite() {
                            return Err(CodecError::Backend("non-finite .skvcalib mean".into()));
                        }
                        mean.push(m);
                        pos += 4;
                    }
                    let mut stds = Vec::with_capacity(rank);
                    for _ in 0..rank {
                        let s = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                        if !s.is_finite() || s < 0.0 {
                            return Err(CodecError::Backend("invalid .skvcalib std".into()));
                        }
                        stds.push(s);
                        pos += 4;
                    }
                    let bit_alloc = bytes[pos..pos + rank].to_vec();
                    pos += rank;
                    validate_bits(&bit_alloc)?;

                    let basis_elems = d_cat * rank;
                    let mut basis = Vec::with_capacity(basis_elems);
                    for _ in 0..basis_elems {
                        let bf = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
                        let bv = bf16_to_f32(bf);
                        if !bv.is_finite() {
                            return Err(CodecError::Backend("non-finite .skvcalib basis".into()));
                        }
                        basis.push(bv);
                        pos += 2;
                    }
                    let mut basis_t = vec![0.0f32; rank * d_cat];
                    for j in 0..d_cat {
                        for c in 0..rank {
                            basis_t[c * d_cat + j] = basis[j * rank + c];
                        }
                    }

                    let lp = LayerPca {
                        d_cat,
                        rank,
                        mean,
                        stds,
                        bit_alloc,
                        basis,
                        basis_t,
                    };
                    if is_v == 0 {
                        layers_k.push(lp);
                    } else {
                        layers_v.push(lp);
                    }
                }
            }
        } else {
            // Version 2: grouped shared PCA basis per `group_size` adjacent layers,
            // paired with per-layer `(mean, stds, bit_alloc)`.
            let mut g_start = 0usize;
            while g_start < n_layers {
                let g_end = (g_start + group_size).min(n_layers);
                let g_len = g_end - g_start;
                for is_v in 0..2 {
                    if pos.checked_add(2).is_none_or(|end| end > bytes.len()) {
                        return Err(CodecError::Backend("truncated v2 group header".into()));
                    }
                    let rank = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap()) as usize;
                    pos += 2;
                    if rank == 0 || rank > d_cat {
                        return Err(CodecError::Backend(format!(
                            "invalid .skvcalib v2 rank {rank} for d_cat={d_cat}"
                        )));
                    }

                    let basis_bytes = d_cat
                        .checked_mul(rank)
                        .and_then(|v| v.checked_mul(2))
                        .ok_or_else(|| {
                            CodecError::Backend("overflow computing v2 basis size".into())
                        })?;
                    let per_layer_bytes = d_cat
                        .checked_mul(4)
                        .and_then(|v| rank.checked_mul(4).and_then(|r4| v.checked_add(r4)))
                        .and_then(|v| v.checked_add(rank))
                        .ok_or_else(|| {
                            CodecError::Backend("overflow computing v2 per-layer size".into())
                        })?;
                    let need = g_len
                        .checked_mul(per_layer_bytes)
                        .and_then(|v| basis_bytes.checked_add(v))
                        .ok_or_else(|| {
                            CodecError::Backend("overflow computing v2 group size".into())
                        })?;
                    if pos.checked_add(need).is_none_or(|end| end > bytes.len()) {
                        return Err(CodecError::Backend("truncated v2 group calibration".into()));
                    }

                    let mut shared_basis = Vec::with_capacity(d_cat * rank);
                    for _ in 0..(d_cat * rank) {
                        let bf = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
                        let bv = bf16_to_f32(bf);
                        if !bv.is_finite() {
                            return Err(CodecError::Backend(
                                "non-finite .skvcalib v2 basis".into(),
                            ));
                        }
                        shared_basis.push(bv);
                        pos += 2;
                    }
                    let mut shared_basis_t = vec![0.0f32; rank * d_cat];
                    for j in 0..d_cat {
                        for c in 0..rank {
                            shared_basis_t[c * d_cat + j] = shared_basis[j * rank + c];
                        }
                    }

                    for _ in 0..g_len {
                        let mut mean = Vec::with_capacity(d_cat);
                        for _ in 0..d_cat {
                            let m = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                            if !m.is_finite() {
                                return Err(CodecError::Backend(
                                    "non-finite .skvcalib v2 mean".into(),
                                ));
                            }
                            mean.push(m);
                            pos += 4;
                        }
                        let mut stds = Vec::with_capacity(rank);
                        for _ in 0..rank {
                            let s = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                            if !s.is_finite() || s < 0.0 {
                                return Err(CodecError::Backend("invalid .skvcalib v2 std".into()));
                            }
                            stds.push(s);
                            pos += 4;
                        }
                        let bit_alloc = bytes[pos..pos + rank].to_vec();
                        pos += rank;
                        validate_bits(&bit_alloc)?;

                        // Prune zero-bit components per layer so per-layer encode/decode only
                        // touches active components with zero wasted FLOPs.
                        let active_cols: Vec<usize> = bit_alloc
                            .iter()
                            .enumerate()
                            .filter_map(|(c, &b)| if b > 0 { Some(c) } else { None })
                            .collect();
                        let eff_rank = active_cols.len();
                        let mut eff_stds = Vec::with_capacity(eff_rank);
                        let mut eff_bits = Vec::with_capacity(eff_rank);
                        let mut eff_basis = Vec::with_capacity(d_cat * eff_rank);
                        let mut eff_basis_t = Vec::with_capacity(eff_rank * d_cat);
                        for &c in &active_cols {
                            eff_stds.push(stds[c]);
                            eff_bits.push(bit_alloc[c]);
                            eff_basis_t
                                .extend_from_slice(&shared_basis_t[c * d_cat..(c + 1) * d_cat]);
                        }
                        for j in 0..d_cat {
                            for &c in &active_cols {
                                eff_basis.push(shared_basis[j * rank + c]);
                            }
                        }

                        let lp = LayerPca {
                            d_cat,
                            rank: eff_rank,
                            mean,
                            stds: eff_stds,
                            bit_alloc: eff_bits,
                            basis: eff_basis,
                            basis_t: eff_basis_t,
                        };
                        if is_v == 0 {
                            layers_k.push(lp);
                        } else {
                            layers_v.push(lp);
                        }
                    }
                }
                g_start = g_end;
            }
        }

        if pos != bytes.len() {
            return Err(CodecError::Backend(format!(
                "trailing bytes in .skvcalib: parsed {pos}, total {}",
                bytes.len()
            )));
        }

        Ok(Self {
            digest,
            n_layers,
            n_kv_heads,
            head_dim,
            rope_theta,
            use_unrope,
            target_ratio,
            layers_k,
            layers_v,
        })
    }
}

/// Applies RoPE (`sign = +1.0`) or exact inverse RoPE (`sign = -1.0`) in-place on `k`
/// of shape `[T, H, D]` (rotate_half convention matching HuggingFace / vLLM).
fn apply_rope_inplace(
    k: &mut [f32],
    t_len: usize,
    n_heads: usize,
    head_dim: usize,
    rope_offset: u32,
    rope_theta: f64,
    sign: f32,
) {
    let half = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f64 / (head_dim as f64);
        inv_freq.push(1.0 / rope_theta.powf(exp));
    }

    let mut cos_buf = vec![0.0f32; half];
    let mut sin_buf = vec![0.0f32; half];

    for t in 0..t_len {
        let pos = f64::from(rope_offset) + (t as f64);
        for i in 0..half {
            let angle = pos * inv_freq[i];
            cos_buf[i] = angle.cos() as f32;
            sin_buf[i] = (angle.sin() as f32) * sign;
        }
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half {
                let x1 = k[base + i];
                let x2 = k[base + half + i];
                let c = cos_buf[i];
                let s = sin_buf[i];
                // rotate_half([x1, x2]) = [-x2, x1]
                k[base + i] = x1 * c - x2 * s;
                k[base + half + i] = x2 * c + x1 * s;
            }
        }
    }
}

struct GpuKvtcState {
    blas: CudaBlas,
    bases_k: Vec<GpuBuf>,
    bases_v: Vec<GpuBuf>,
    scratch_a: GpuBuf,
    scratch_c: GpuBuf,
}

/// Native Rust KVTC codec bound to a loaded [`KvtcCalibration`] with optional cuBLAS GPU offload
/// and `rayon`-parallel CPU fallback.
pub struct KvtcPerLayerRustCodec {
    calib: KvtcCalibration,
    lut: [Vec<f32>; 9],
    gpu: Option<Mutex<GpuKvtcState>>,
}

impl KvtcPerLayerRustCodec {
    #[must_use]
    pub fn new(calib: KvtcCalibration) -> Self {
        Self::with_gpu(calib, true)
    }

    #[must_use]
    pub fn with_gpu(calib: KvtcCalibration, enable_gpu: bool) -> Self {
        let lut = [
            vec![],
            centroids_for_bits(1),
            centroids_for_bits(2),
            centroids_for_bits(3),
            centroids_for_bits(4),
            vec![],
            centroids_for_bits(6),
            vec![],
            centroids_for_bits(8),
        ];

        let gpu = if enable_gpu {
            Self::init_gpu(&calib).map(Mutex::new)
        } else {
            None
        };

        Self { calib, lut, gpu }
    }

    fn init_gpu(calib: &KvtcCalibration) -> Option<GpuKvtcState> {
        let blas = CudaBlas::try_load()?;
        let mut bases_k = Vec::with_capacity(calib.n_layers);
        let mut bases_v = Vec::with_capacity(calib.n_layers);
        for l in 0..calib.n_layers {
            bases_k.push(blas.upload_f32(&calib.layers_k[l].basis)?);
            bases_v.push(blas.upload_f32(&calib.layers_v[l].basis)?);
        }
        let d_cat = calib.n_kv_heads * calib.head_dim;
        // Reusable scratch for up to 1024 tokens per chunk (~4 MiB)
        let scratch_elems = 1024 * d_cat;
        let scratch_a = blas.alloc_f32(scratch_elems)?;
        let scratch_c = blas.alloc_f32(scratch_elems)?;
        Some(GpuKvtcState {
            blas,
            bases_k,
            bases_v,
            scratch_a,
            scratch_c,
        })
    }

    #[must_use]
    pub fn gpu_enabled(&self) -> bool {
        self.gpu.is_some()
    }

    #[must_use]
    pub fn calib_digest(&self) -> Digest32 {
        self.calib.digest
    }

    /// Computes `proj [t_len, rank] = centered [t_len, d_cat] @ basis [d_cat, rank]` on GPU cuBLAS
    /// or `rayon`-parallel CPU fallback.
    fn project_forward(
        &self,
        layer_id: usize,
        is_v: bool,
        t_len: usize,
        centered: &[f32],
        lp: &LayerPca,
    ) -> Vec<f32> {
        let r = lp.rank;
        let d_cat = lp.d_cat;
        if let Some(gpu_mu) = &self.gpu
            && let Ok(mut g) = gpu_mu.lock()
            && centered.len() <= g.scratch_a.len()
            && t_len * r <= g.scratch_c.len()
        {
            let GpuKvtcState {
                blas,
                bases_k,
                bases_v,
                scratch_a,
                scratch_c,
            } = &mut *g;
            let basis_gpu = if is_v {
                &bases_v[layer_id]
            } else {
                &bases_k[layer_id]
            };
            if blas.copy_h2d(centered, scratch_a).is_some()
                && blas.sgemm_rm(t_len, r, d_cat, scratch_a, basis_gpu, scratch_c)
            {
                let mut proj = vec![0.0f32; t_len * r];
                if blas.copy_d2h(scratch_c, &mut proj).is_some() {
                    return proj;
                }
            }
        }

        // Rayon-parallel cache-contiguous CPU fallback using transposed `basis_t [r, d_cat]`
        let mut proj = vec![0.0f32; t_len * r];
        proj.par_chunks_mut(r).enumerate().for_each(|(t, out_row)| {
            let row = &centered[t * d_cat..(t + 1) * d_cat];
            for (c, out_c) in out_row.iter_mut().enumerate() {
                let b_col = &lp.basis_t[c * d_cat..(c + 1) * d_cat];
                let mut acc = 0.0f32;
                for (&x, &b) in row.iter().zip(b_col) {
                    acc += x * b;
                }
                *out_c = acc;
            }
        });
        proj
    }

    /// Computes `out [t_len, d_cat] = coeff [t_len, rank] @ basis^T [rank, d_cat] + mean` on GPU
    /// cuBLAS or `rayon`-parallel CPU fallback.
    fn project_inverse(
        &self,
        layer_id: usize,
        is_v: bool,
        t_len: usize,
        coeff: &[f32],
        lp: &LayerPca,
        out_mat: &mut [f32],
    ) {
        let r = lp.rank;
        let d_cat = lp.d_cat;
        if let Some(gpu_mu) = &self.gpu
            && let Ok(mut g) = gpu_mu.lock()
            && coeff.len() <= g.scratch_a.len()
            && out_mat.len() <= g.scratch_c.len()
        {
            let GpuKvtcState {
                blas,
                bases_k,
                bases_v,
                scratch_a,
                scratch_c,
            } = &mut *g;
            let basis_gpu = if is_v {
                &bases_v[layer_id]
            } else {
                &bases_k[layer_id]
            };
            if blas.copy_h2d(coeff, scratch_a).is_some()
                && blas.sgemm_rm_bt(t_len, d_cat, r, scratch_a, basis_gpu, scratch_c)
                && blas.copy_d2h(scratch_c, out_mat).is_some()
            {
                for row in out_mat.chunks_exact_mut(d_cat) {
                    for (v, &m) in row.iter_mut().zip(&lp.mean) {
                        *v += m;
                    }
                }
                return;
            }
        }

        // Rayon-parallel CPU fallback
        out_mat
            .par_chunks_mut(d_cat)
            .enumerate()
            .for_each(|(t, out_row)| {
                let c_row = &coeff[t * r..(t + 1) * r];
                for (j, out_val) in out_row.iter_mut().enumerate() {
                    let mut acc = lp.mean[j];
                    let b_row = &lp.basis[j * r..(j + 1) * r];
                    for (&cv, &bv) in c_row.iter().zip(b_row) {
                        acc += cv * bv;
                    }
                    *out_val = acc;
                }
            });
    }

    /// Encodes a `[2, H, T, D]` BF16 layer chunk at `layer_id` and `rope_offset`.
    pub fn encode_layer(
        &self,
        channel: ChannelKind,
        layer_id: usize,
        rope_offset: u32,
        raw: &[u8],
    ) -> Result<EncodedChunk, CodecError> {
        if channel != ChannelKind::AttentionKv {
            return Err(CodecError::UnsupportedChannel {
                codec: CodecId::KvtcPerLayer,
                channel,
            });
        }
        if layer_id >= self.calib.n_layers {
            return Err(CodecError::Backend(format!(
                "layer_id {layer_id} out of range (n_layers={})",
                self.calib.n_layers
            )));
        }
        let h = self.calib.n_kv_heads;
        let d = self.calib.head_dim;
        let d_cat = h * d;
        let tok_bytes = 2 * d_cat * 2; // K + V in BF16
        if raw.is_empty() || !raw.len().is_multiple_of(tok_bytes) {
            return Err(CodecError::Backend(format!(
                "raw len {} not a multiple of token KV bytes {tok_bytes}",
                raw.len()
            )));
        }
        let t_len = raw.len() / tok_bytes;
        let half_bytes = raw.len() / 2;

        // Input layout is [2, H, T, D] BF16 -> unpack K and V to [T, H*D] f32
        let mut k_mat = vec![0.0f32; t_len * d_cat];
        let mut v_mat = vec![0.0f32; t_len * d_cat];
        for head in 0..h {
            for t in 0..t_len {
                for di in 0..d {
                    let src_idx = ((head * t_len + t) * d + di) * 2;
                    let dst_idx = (t * h + head) * d + di;
                    k_mat[dst_idx] =
                        bf16_to_f32(u16::from_le_bytes([raw[src_idx], raw[src_idx + 1]]));
                    v_mat[dst_idx] = bf16_to_f32(u16::from_le_bytes([
                        raw[half_bytes + src_idx],
                        raw[half_bytes + src_idx + 1],
                    ]));
                }
            }
        }

        if self.calib.use_unrope {
            apply_rope_inplace(
                &mut k_mat,
                t_len,
                h,
                d,
                rope_offset,
                self.calib.rope_theta,
                -1.0,
            );
        }

        let mut bw = BitWriter::with_capacity(raw.len() / 12);
        let mut centered = vec![0.0f32; t_len * d_cat];
        for (is_v, mat, lp) in [
            (false, &k_mat, &self.calib.layers_k[layer_id]),
            (true, &v_mat, &self.calib.layers_v[layer_id]),
        ] {
            let r = lp.rank;
            for t in 0..t_len {
                let src = &mat[t * d_cat..(t + 1) * d_cat];
                let dst = &mut centered[t * d_cat..(t + 1) * d_cat];
                for j in 0..d_cat {
                    dst[j] = src[j] - lp.mean[j];
                }
            }
            let proj = self.project_forward(layer_id, is_v, t_len, &centered, lp);
            for t in 0..t_len {
                let p_row = &proj[t * r..(t + 1) * r];
                for (c, &pv) in p_row.iter().enumerate() {
                    let b = lp.bit_alloc[c];
                    if b == 0 {
                        continue;
                    }
                    let z = pv / lp.stds[c].max(1e-7);
                    let q = quantize_scalar(z, &self.lut[usize::from(b)]);
                    bw.write(q, b);
                }
            }
        }

        let packed = bw.finish();
        // Fast DEFLATE entropy coding (mirrors nvCOMP DEFLATE)
        let mut enc = ZlibEncoder::new(Vec::with_capacity(packed.len()), Compression::fast());
        enc.write_all(&packed)
            .map_err(|e| CodecError::Backend(format!("deflate encode error: {e}")))?;
        let deflated = enc
            .finish()
            .map_err(|e| CodecError::Backend(format!("deflate finish error: {e}")))?;

        // Header: magic(4) + layer_id(2) + t_len(4) + rope_offset(4) + deflated_bytes
        let mut payload = Vec::with_capacity(14 + deflated.len());
        payload.extend_from_slice(b"KVTC");
        payload.extend_from_slice(&(layer_id as u16).to_le_bytes());
        payload.extend_from_slice(&(t_len as u32).to_le_bytes());
        payload.extend_from_slice(&rope_offset.to_le_bytes());
        payload.extend_from_slice(&deflated);

        Ok(EncodedChunk {
            codec: CodecId::KvtcPerLayer,
            channel,
            raw_bytes: raw.len(),
            payload,
        })
    }

    /// Decodes a `KVTC` payload back into `[2, H, T, D]` BF16 bytes (re-applying RoPE at `rope_offset`).
    pub fn decode_layer(
        &self,
        encoded: &EncodedChunk,
        override_rope_offset: Option<u32>,
    ) -> Result<Vec<u8>, CodecError> {
        if encoded.codec != CodecId::KvtcPerLayer {
            return Err(CodecError::CodecMismatch {
                expected: CodecId::KvtcPerLayer,
                actual: encoded.codec,
            });
        }
        let p = &encoded.payload;
        if p.len() < 14 || &p[0..4] != b"KVTC" {
            return Err(CodecError::Backend("corrupt KVTC header".into()));
        }
        let layer_id = u16::from_le_bytes(p[4..6].try_into().unwrap()) as usize;
        let t_len = u32::from_le_bytes(p[6..10].try_into().unwrap()) as usize;
        let stored_offset = u32::from_le_bytes(p[10..14].try_into().unwrap());
        let rope_offset = override_rope_offset.unwrap_or(stored_offset);

        let mut dec = ZlibDecoder::new(&p[14..]);
        let mut packed = Vec::new();
        dec.read_to_end(&mut packed)
            .map_err(|e| CodecError::Backend(format!("deflate decode error: {e}")))?;

        let h = self.calib.n_kv_heads;
        let d = self.calib.head_dim;
        let d_cat = h * d;
        let mut br = BitReader::new(&packed);

        let mut k_mat = vec![0.0f32; t_len * d_cat];
        let mut v_mat = vec![0.0f32; t_len * d_cat];

        for (is_v, mat, lp) in [
            (false, &mut k_mat, &self.calib.layers_k[layer_id]),
            (true, &mut v_mat, &self.calib.layers_v[layer_id]),
        ] {
            let r = lp.rank;
            let mut coeff = vec![0.0f32; t_len * r];
            for t in 0..t_len {
                let c_row = &mut coeff[t * r..(t + 1) * r];
                for (c, slot) in c_row.iter_mut().enumerate() {
                    let b = lp.bit_alloc[c];
                    if b == 0 {
                        *slot = 0.0;
                    } else {
                        let idx = usize::from(br.read(b)?);
                        *slot = self.lut[usize::from(b)][idx] * lp.stds[c];
                    }
                }
            }
            self.project_inverse(layer_id, is_v, t_len, &coeff, lp, mat);
        }

        if self.calib.use_unrope {
            apply_rope_inplace(
                &mut k_mat,
                t_len,
                h,
                d,
                rope_offset,
                self.calib.rope_theta,
                1.0,
            );
        }

        // Repack [T, H*D] -> [2, H, T, D] BF16
        let half_bytes = t_len * d_cat * 2;
        let mut out = vec![0u8; half_bytes * 2];
        for head in 0..h {
            for t in 0..t_len {
                for di in 0..d {
                    let dst_idx = ((head * t_len + t) * d + di) * 2;
                    let src_idx = (t * h + head) * d + di;
                    out[dst_idx..dst_idx + 2]
                        .copy_from_slice(&f32_to_bf16(k_mat[src_idx]).to_le_bytes());
                    out[half_bytes + dst_idx..half_bytes + dst_idx + 2]
                        .copy_from_slice(&f32_to_bf16(v_mat[src_idx]).to_le_bytes());
                }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn build_calib(
        version: u32,
        n_layers: u16,
        n_kv_heads: u16,
        head_dim: u16,
        group_size: u8,
        rank: u16,
        bit_alloc: &[u8],
        mean_val: f32,
        std_val: f32,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"SKVC");
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&n_layers.to_le_bytes());
        buf.extend_from_slice(&n_kv_heads.to_le_bytes());
        buf.extend_from_slice(&head_dim.to_le_bytes());
        buf.push(0); // use_unrope = false
        buf.push(group_size);
        buf.extend_from_slice(&1_000_000.0f64.to_le_bytes());
        buf.extend_from_slice(&8.0f32.to_le_bytes());
        let d_cat = usize::from(n_kv_heads) * usize::from(head_dim);
        let r = usize::from(rank);
        if version == 1 {
            for _ in 0..n_layers {
                for _ in 0..2 {
                    buf.extend_from_slice(&rank.to_le_bytes());
                    for _ in 0..d_cat {
                        buf.extend_from_slice(&mean_val.to_le_bytes());
                    }
                    for _ in 0..r {
                        buf.extend_from_slice(&std_val.to_le_bytes());
                    }
                    buf.extend_from_slice(bit_alloc);
                    for _ in 0..(d_cat * r) {
                        buf.extend_from_slice(&f32_to_bf16(0.5).to_le_bytes());
                    }
                }
            }
        } else {
            let gs = usize::from(group_size.max(1));
            let mut g_start = 0usize;
            while g_start < usize::from(n_layers) {
                let g_end = (g_start + gs).min(usize::from(n_layers));
                let g_len = g_end - g_start;
                for _ in 0..2 {
                    buf.extend_from_slice(&rank.to_le_bytes());
                    for _ in 0..(d_cat * r) {
                        buf.extend_from_slice(&f32_to_bf16(0.5).to_le_bytes());
                    }
                    for _ in 0..g_len {
                        for _ in 0..d_cat {
                            buf.extend_from_slice(&mean_val.to_le_bytes());
                        }
                        for _ in 0..r {
                            buf.extend_from_slice(&std_val.to_le_bytes());
                        }
                        buf.extend_from_slice(bit_alloc);
                    }
                }
                g_start = g_end;
            }
        }
        buf
    }

    #[test]
    fn rejects_malformed_v1_and_v2_calibrations() {
        // Valid baselines parse cleanly.
        assert!(
            KvtcCalibration::from_bytes(&build_calib(1, 2, 1, 4, 0, 2, &[4, 2], 0.0, 1.0)).is_ok()
        );
        assert!(
            KvtcCalibration::from_bytes(&build_calib(2, 2, 1, 4, 2, 2, &[4, 0], 0.0, 1.0)).is_ok()
        );

        // v2 group_size == 0 must be rejected (never silently clamped to 1).
        assert!(
            KvtcCalibration::from_bytes(&build_calib(2, 2, 1, 4, 0, 2, &[4, 2], 0.0, 1.0)).is_err()
        );

        // All-zero bit_alloc must be rejected in both v1 and v2 (prevents eff_rank == 0 panic).
        assert!(
            KvtcCalibration::from_bytes(&build_calib(1, 1, 1, 4, 0, 2, &[0, 0], 0.0, 1.0)).is_err()
        );
        assert!(
            KvtcCalibration::from_bytes(&build_calib(2, 2, 1, 4, 2, 2, &[0, 0], 0.0, 1.0)).is_err()
        );

        // Unsupported bit widths (5, 7, 9) must be rejected.
        for bad_b in [5u8, 7u8, 9u8, 255u8] {
            assert!(
                KvtcCalibration::from_bytes(&build_calib(1, 1, 1, 4, 0, 2, &[bad_b, 2], 0.0, 1.0))
                    .is_err()
            );
            assert!(
                KvtcCalibration::from_bytes(&build_calib(2, 2, 1, 4, 2, 2, &[bad_b, 2], 0.0, 1.0))
                    .is_err()
            );
        }

        // rank == 0 or rank > d_cat must be rejected.
        assert!(
            KvtcCalibration::from_bytes(&build_calib(1, 1, 1, 4, 0, 0, &[], 0.0, 1.0)).is_err()
        );
        assert!(
            KvtcCalibration::from_bytes(&build_calib(2, 2, 1, 4, 2, 5, &[2; 5], 0.0, 1.0)).is_err()
        );

        // Zero dimensions must be rejected.
        assert!(
            KvtcCalibration::from_bytes(&build_calib(1, 0, 1, 4, 0, 2, &[4, 2], 0.0, 1.0)).is_err()
        );
        assert!(
            KvtcCalibration::from_bytes(&build_calib(2, 2, 0, 4, 2, 2, &[4, 2], 0.0, 1.0)).is_err()
        );
        assert!(
            KvtcCalibration::from_bytes(&build_calib(2, 2, 1, 0, 2, 2, &[4, 2], 0.0, 1.0)).is_err()
        );

        // Non-finite mean/std and negative std must be rejected.
        assert!(
            KvtcCalibration::from_bytes(&build_calib(2, 2, 1, 4, 2, 2, &[4, 2], f32::NAN, 1.0))
                .is_err()
        );
        assert!(
            KvtcCalibration::from_bytes(&build_calib(2, 2, 1, 4, 2, 2, &[4, 2], 0.0, -1.0))
                .is_err()
        );
        assert!(
            KvtcCalibration::from_bytes(&build_calib(
                1,
                1,
                1,
                4,
                0,
                2,
                &[4, 2],
                0.0,
                f32::INFINITY
            ))
            .is_err()
        );

        // Trailing garbage bytes must be rejected.
        let mut with_tail = build_calib(2, 2, 1, 4, 2, 2, &[4, 2], 0.0, 1.0);
        with_tail.push(0xFF);
        assert!(KvtcCalibration::from_bytes(&with_tail).is_err());
    }
}
