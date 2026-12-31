//! Core addressing, isolation, codec traits, and wire-protocol types for
//! Shardio KV (`shardiokv`).

pub mod codec;
pub mod dcbox;
pub mod key;
pub mod wire;

pub use codec::{CodecError, EncodedChunk, KvCodec, PassthroughCodec};
pub use dcbox::{DEFAULT_BOX_BLOCK_SIZE, DcBoxEntry, DcBoxError, DcBoxIndex, expand_token_spans};
pub use key::{
    ChannelKind, ChunkKey, ChunkKeyInput, CodecId, Digest32, KeyError, KvLayoutFingerprint,
    MAX_CACHE_SALT_BYTES, RetentionMode, SCHEMA_VERSION, chain_prefix_hash,
};
pub use wire::{
    NodePrefixMatch, PROTOCOL_VERSION, PoolKind, PurgeScope, ShardioKvMetrics,
    SparseBatchQueryItem, SparseBatchQueryResult, TransferSpec, WireRequest, WireResponse,
};
