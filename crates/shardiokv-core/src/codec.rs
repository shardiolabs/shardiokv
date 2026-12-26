//! Pluggable KV-cache codec interface.

use crate::key::{ChannelKind, CodecId};
use thiserror::Error;

/// Errors raised during KV chunk encoding or decoding.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CodecError {
    #[error("codec {codec:?} does not support channel {channel:?}")]
    UnsupportedChannel {
        codec: CodecId,
        channel: ChannelKind,
    },
    #[error("encoded payload codec {actual:?} does not match decoder {expected:?}")]
    CodecMismatch { expected: CodecId, actual: CodecId },
    #[error("decoded byte length mismatch: expected {expected}, got {actual}")]
    LengthMismatch { expected: usize, actual: usize },
    #[error("codec failed: {0}")]
    Backend(String),
}

/// Self-describing compressed chunk payload stored in L1 DRAM or L2 NVMe arenas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedChunk {
    pub codec: CodecId,
    pub channel: ChannelKind,
    pub raw_bytes: usize,
    pub payload: Vec<u8>,
}

impl EncodedChunk {
    /// Effective compression ratio (`raw_bytes / payload.len()`).
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        if self.payload.is_empty() {
            return 0.0;
        }
        self.raw_bytes as f64 / self.payload.len() as f64
    }
}

/// Trait implemented by every Shardio KV codec (`Passthrough`, `TurboQuant`, `KVTC`).
pub trait KvCodec: Send + Sync {
    fn id(&self) -> CodecId;

    fn supports_channel(&self, channel: ChannelKind) -> bool {
        self.id().is_lossless() || channel == ChannelKind::AttentionKv
    }

    fn encode(&self, channel: ChannelKind, raw: &[u8]) -> Result<EncodedChunk, CodecError>;

    fn decode(&self, encoded: &EncodedChunk) -> Result<Vec<u8>, CodecError>;
}

/// Lossless passthrough codec for GDN/SSM recurrent states and sink/tail protection windows.
#[derive(Debug, Default, Clone, Copy)]
pub struct PassthroughCodec;

impl KvCodec for PassthroughCodec {
    fn id(&self) -> CodecId {
        CodecId::Passthrough
    }

    fn encode(&self, channel: ChannelKind, raw: &[u8]) -> Result<EncodedChunk, CodecError> {
        Ok(EncodedChunk {
            codec: CodecId::Passthrough,
            channel,
            raw_bytes: raw.len(),
            payload: raw.to_vec(),
        })
    }

    fn decode(&self, encoded: &EncodedChunk) -> Result<Vec<u8>, CodecError> {
        if encoded.codec != CodecId::Passthrough {
            return Err(CodecError::CodecMismatch {
                expected: CodecId::Passthrough,
                actual: encoded.codec,
            });
        }
        if encoded.payload.len() != encoded.raw_bytes {
            return Err(CodecError::LengthMismatch {
                expected: encoded.raw_bytes,
                actual: encoded.payload.len(),
            });
        }
        Ok(encoded.payload.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_roundtrips_recurrent_state() {
        let codec = PassthroughCodec;
        let state = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let enc = codec.encode(ChannelKind::RecurrentState, &state).unwrap();
        assert!((enc.compression_ratio() - 1.0).abs() < f64::EPSILON);
        let dec = codec.decode(&enc).unwrap();
        assert_eq!(dec, state);
    }
}
