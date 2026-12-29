//! Canonical BLAKE3 chunk addressing, salt scoping, and hybrid-model safety invariants.

use blake3::Hasher;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Current canonical `ChunkKey` hashing schema version.
pub const SCHEMA_VERSION: u16 = 1;

/// Maximum `cache_salt` length accepted by Shardio KV (matches Keystone SPEC §10).
pub const MAX_CACHE_SALT_BYTES: usize = 1024;

/// A 32-byte digest (SHA-256 or BLAKE3).
pub type Digest32 = [u8; 32];

/// Channel type of a stored state block.
///
/// Hybrid architectures (such as Qwen4-35B-A3B with 30 Gated DeltaNet layers and
/// 10 Qwen Sparse Attention layers) must keep recurrent states on a lossless channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ChannelKind {
    /// Standard attention K/V cache blocks (eligible for TurboQuant / KVTC).
    AttentionKv = 0,
    /// Recurrent SSM / Gated DeltaNet / conv1d state (must stay lossless).
    RecurrentState = 1,
    /// Attention sink tokens and recent tail window (must stay lossless).
    SinkTailVerbatim = 2,
}

/// Codec identifier stored inside the canonical chunk key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CodecId {
    /// Uncompressed raw tensor bytes (lossless).
    Passthrough = 0,
    /// Standard 8-bit FP8 E4M3 quantization (~2x).
    Fp8E4m3 = 1,
    /// Data-oblivious PolarQuant/FWHT + 3.5-bit Lloyd-Max + QJL (~4.5x-7x).
    TurboQuant35 = 2,
    /// Data-oblivious PolarQuant/FWHT + 2.5-bit Lloyd-Max + QJL (~6.4x-9x).
    TurboQuant25 = 3,
    /// Calibrated per-layer PCA + DP adaptive quant + entropy coding (~16x-40x).
    KvtcPerLayer = 4,
}

impl CodecId {
    /// Returns true if the codec is bit-exact lossless.
    #[must_use]
    pub const fn is_lossless(self) -> bool {
        matches!(self, Self::Passthrough)
    }

    /// Returns true if the codec requires a non-zero per-model calibration digest.
    #[must_use]
    pub const fn requires_calibration(self) -> bool {
        matches!(self, Self::KvtcPerLayer)
    }
}

/// Data retention policy aligned with Keystone ADR 0033 / ADR 0058 / ADR 0059 A3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetentionMode {
    #[default]
    Standard,
    /// Temporary, account-salted, RAM-only caching with bounded TTL, no L2 disk,
    /// no peer network, core-dump suppression, and swap protection.
    MemoryOnly,
    /// External KV caching and disk persistence are prohibited.
    Zero,
}

/// Engine KV layout identity included in every chunk key so incompatible layouts
/// can never alias.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvLayoutFingerprint {
    pub engine_kind: String,
    pub dtype: String,
    pub layout_tag: String,
    pub tp_size: u16,
    pub kv_rank: u16,
    pub head_dim: u16,
    pub n_kv_heads: u16,
}

impl KvLayoutFingerprint {
    /// Computes a deterministic length-prefixed BLAKE3 digest of the layout.
    #[must_use]
    pub fn digest(&self) -> Digest32 {
        let mut h = Hasher::new();
        h.update(b"shardiokv:layout:v1");
        update_len_prefixed(&mut h, self.engine_kind.as_bytes());
        update_len_prefixed(&mut h, self.dtype.as_bytes());
        update_len_prefixed(&mut h, self.layout_tag.as_bytes());
        h.update(&self.tp_size.to_le_bytes());
        h.update(&self.kv_rank.to_le_bytes());
        h.update(&self.head_dim.to_le_bytes());
        h.update(&self.n_kv_heads.to_le_bytes());
        *h.finalize().as_bytes()
    }
}

/// Errors returned while validating or deriving a canonical [`ChunkKey`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum KeyError {
    #[error("cache_salt length {len} exceeds maximum {MAX_CACHE_SALT_BYTES} bytes")]
    SaltTooLong { len: usize },
    #[error("lossy codec {codec:?} is prohibited on lossless-only channel {channel:?}")]
    LossyCodecOnLosslessChannel {
        codec: CodecId,
        channel: ChannelKind,
    },
    #[error("calibrated codec {codec:?} requires a non-zero calib_digest")]
    MissingCalibrationDigest { codec: CodecId },
    #[error("retention: zero forbids external KV cache addressing")]
    ZeroRetentionForbidden,
    #[error("retention: memory-only requires a non-empty cache_salt")]
    EmptySaltForbidden,
}

/// All canonical fields hashed into a [`ChunkKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkKeyInput<'a> {
    pub model_digest: Digest32,
    pub layout_digest: Digest32,
    pub channel_kind: ChannelKind,
    pub codec_id: CodecId,
    pub calib_digest: Digest32,
    pub layer_group_id: u16,
    pub prefix_token_hash: Digest32,
    pub chunk_token_offset: u32,
    pub cache_salt: &'a [u8],
}

/// Deterministic 32-byte chunk key scoped by model, layout, codec, channel, and salt.
///
/// Serializes as a 32-byte array for wire-v1 backwards compatibility and deserializes from
/// either a 64-char hex string or a 32-element byte array `[u8; 32]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct ChunkKey(pub Digest32);

impl<'de> Deserialize<'de> for ChunkKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserialize_digest32_compat(deserializer).map(Self)
    }
}

/// Deserializes a 32-byte digest from either a 64-char hex string or a 32-element byte array.
pub fn deserialize_digest32_compat<'de, D>(deserializer: D) -> Result<Digest32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Digest32Visitor;

    impl<'de> serde::de::Visitor<'de> for Digest32Visitor {
        type Value = Digest32;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a 64-character hex string or a 32-element byte array")
        }

        fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            let bytes = v.as_bytes();
            if bytes.len() != 64 {
                return Err(E::custom(format!(
                    "expected 64 hex characters for 32-byte digest, got {}",
                    bytes.len()
                )));
            }
            let mut out = [0u8; 32];
            for i in 0..32 {
                let hi = hex_nibble(bytes[i * 2])
                    .ok_or_else(|| E::custom("invalid hex character in 32-byte digest"))?;
                let lo = hex_nibble(bytes[i * 2 + 1])
                    .ok_or_else(|| E::custom("invalid hex character in 32-byte digest"))?;
                out[i] = (hi << 4) | lo;
            }
            Ok(out)
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut out = [0u8; 32];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
            }
            if seq.next_element::<u8>()?.is_some() {
                return Err(serde::de::Error::invalid_length(33, &self));
            }
            Ok(out)
        }
    }

    deserializer.deserialize_any(Digest32Visitor)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl ChunkKey {
    /// Validates invariants and derives a canonical BLAKE3 [`ChunkKey`].
    pub fn derive(input: &ChunkKeyInput<'_>, retention: RetentionMode) -> Result<Self, KeyError> {
        if retention == RetentionMode::Zero {
            return Err(KeyError::ZeroRetentionForbidden);
        }
        if retention == RetentionMode::MemoryOnly && input.cache_salt.is_empty() {
            return Err(KeyError::EmptySaltForbidden);
        }
        if input.cache_salt.len() > MAX_CACHE_SALT_BYTES {
            return Err(KeyError::SaltTooLong {
                len: input.cache_salt.len(),
            });
        }
        if matches!(
            input.channel_kind,
            ChannelKind::RecurrentState | ChannelKind::SinkTailVerbatim
        ) && !input.codec_id.is_lossless()
        {
            return Err(KeyError::LossyCodecOnLosslessChannel {
                codec: input.codec_id,
                channel: input.channel_kind,
            });
        }
        if input.codec_id.requires_calibration() && input.calib_digest == [0u8; 32] {
            return Err(KeyError::MissingCalibrationDigest {
                codec: input.codec_id,
            });
        }

        let mut h = Hasher::new();
        h.update(b"shardiokv:chunk:v1");
        h.update(&SCHEMA_VERSION.to_le_bytes());
        h.update(&input.model_digest);
        h.update(&input.layout_digest);
        h.update(&[input.channel_kind as u8]);
        h.update(&[input.codec_id as u8]);
        h.update(&input.calib_digest);
        h.update(&input.layer_group_id.to_le_bytes());
        h.update(&input.prefix_token_hash);
        h.update(&input.chunk_token_offset.to_le_bytes());
        update_len_prefixed(&mut h, input.cache_salt);

        Ok(Self(*h.finalize().as_bytes()))
    }

    /// Lowercase hex encoding for logs and debugging (never contains prompt text).
    #[must_use]
    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for b in self.0 {
            use std::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }
}

/// Computes a chained prefix token hash for a chunk of token IDs.
#[must_use]
pub fn chain_prefix_hash(parent: Option<Digest32>, tokens: &[u32]) -> Digest32 {
    let mut h = Hasher::new();
    h.update(b"shardiokv:prefix:v1");
    match parent {
        Some(p) => {
            h.update(&[1u8]);
            h.update(&p);
        }
        None => {
            h.update(&[0u8]);
        }
    }
    let len = u64::try_from(tokens.len()).unwrap_or(u64::MAX);
    h.update(&len.to_le_bytes());
    for &tok in tokens {
        h.update(&tok.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

fn update_len_prefixed(h: &mut Hasher, bytes: &[u8]) {
    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    h.update(&len.to_le_bytes());
    h.update(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_layout() -> Digest32 {
        KvLayoutFingerprint {
            engine_kind: "vllm".into(),
            dtype: "bf16".into(),
            layout_tag: "NHD".into(),
            tp_size: 1,
            kv_rank: 0,
            head_dim: 128,
            n_kv_heads: 8,
        }
        .digest()
    }

    fn base_input<'a>(salt: &'a [u8]) -> ChunkKeyInput<'a> {
        ChunkKeyInput {
            model_digest: [0x11; 32],
            layout_digest: sample_layout(),
            channel_kind: ChannelKind::AttentionKv,
            codec_id: CodecId::TurboQuant35,
            calib_digest: [0u8; 32],
            layer_group_id: 0,
            prefix_token_hash: chain_prefix_hash(None, &[1, 2, 3, 4]),
            chunk_token_offset: 0,
            cache_salt: salt,
        }
    }

    #[test]
    fn different_salts_never_collide() {
        let k1 = ChunkKey::derive(&base_input(b"tenant-a"), RetentionMode::Standard).unwrap();
        let k2 = ChunkKey::derive(&base_input(b"tenant-b"), RetentionMode::Standard).unwrap();
        let k3 = ChunkKey::derive(&base_input(b""), RetentionMode::Standard).unwrap();
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k2, k3);
    }

    #[test]
    fn salt_allows_arbitrary_bytes_up_to_1024() {
        let salt = vec![0x00, b'@', b'/', b'\\', 0xFF];
        assert!(ChunkKey::derive(&base_input(&salt), RetentionMode::Standard).is_ok());

        let too_long = vec![b'a'; MAX_CACHE_SALT_BYTES + 1];
        assert_eq!(
            ChunkKey::derive(&base_input(&too_long), RetentionMode::Standard),
            Err(KeyError::SaltTooLong {
                len: MAX_CACHE_SALT_BYTES + 1
            })
        );
    }

    #[test]
    fn recurrent_and_sink_channels_forbid_lossy_codecs() {
        for channel in [ChannelKind::RecurrentState, ChannelKind::SinkTailVerbatim] {
            let mut input = base_input(b"salt");
            input.channel_kind = channel;
            input.codec_id = CodecId::TurboQuant35;
            assert_eq!(
                ChunkKey::derive(&input, RetentionMode::Standard),
                Err(KeyError::LossyCodecOnLosslessChannel {
                    codec: CodecId::TurboQuant35,
                    channel,
                })
            );

            input.codec_id = CodecId::Passthrough;
            assert!(ChunkKey::derive(&input, RetentionMode::Standard).is_ok());
        }
    }

    #[test]
    fn kvtc_requires_non_zero_calibration_digest() {
        let mut input = base_input(b"salt");
        input.codec_id = CodecId::KvtcPerLayer;
        assert_eq!(
            ChunkKey::derive(&input, RetentionMode::Standard),
            Err(KeyError::MissingCalibrationDigest {
                codec: CodecId::KvtcPerLayer
            })
        );

        input.calib_digest = [0xAB; 32];
        assert!(ChunkKey::derive(&input, RetentionMode::Standard).is_ok());
    }

    #[test]
    fn zero_retention_forbids_chunk_key() {
        assert_eq!(
            ChunkKey::derive(&base_input(b"salt"), RetentionMode::Zero),
            Err(KeyError::ZeroRetentionForbidden)
        );
    }

    #[test]
    fn memory_only_retention_requires_non_empty_salt() {
        assert_eq!(
            ChunkKey::derive(&base_input(b""), RetentionMode::MemoryOnly),
            Err(KeyError::EmptySaltForbidden)
        );
        let k_a = ChunkKey::derive(&base_input(b"tenant-a"), RetentionMode::MemoryOnly).unwrap();
        let k_b = ChunkKey::derive(&base_input(b"tenant-b"), RetentionMode::MemoryOnly).unwrap();
        assert_ne!(k_a, k_b);
    }

    #[test]
    fn prefix_chain_is_order_sensitive() {
        let p1 = chain_prefix_hash(None, &[10, 20]);
        let p2 = chain_prefix_hash(Some(p1), &[30, 40]);
        let flat = chain_prefix_hash(None, &[10, 20, 30, 40]);
        assert_ne!(p2, flat);
    }
}
