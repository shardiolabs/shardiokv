//! Control-plane wire protocol v1 messages for `shardiokv` over UDS.

use crate::key::{ChannelKind, ChunkKey, CodecId, Digest32, KvLayoutFingerprint};
use serde::{Deserialize, Serialize};

/// Wire protocol version negotiated on `HELLO`.
pub const PROTOCOL_VERSION: u32 = 1;

/// Data-plane memory sharing mechanism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolKind {
    /// Discrete GPU zero-copy pool shared via `cudaIpcMemHandle_t`.
    CudaIpc,
    /// Host / unified-memory (GB10) zero-copy pool shared via `memfd` (`SCM_RIGHTS`).
    Memfd,
}

/// Scope for synchronous cache purging (key revocation, deployment stop, admin flush).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PurgeScope {
    Salt(Vec<u8>),
    Model(Digest32),
    All,
}

/// One chunk transfer descriptor inside `StartLoad` or `StartSave`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferSpec {
    pub key: ChunkKey,
    pub channel: ChannelKind,
    pub pool_id: u32,
    pub slot_ids: Vec<u32>,
    pub layer_group_id: u16,
    pub rope_offset: u32,
    /// Optional salt scope for hard per-salt quotas and synchronous `PurgeScope::Salt`.
    #[serde(default)]
    pub cache_salt: Vec<u8>,
    /// Optional model digest for synchronous `PurgeScope::Model`.
    #[serde(default)]
    pub model_digest: Digest32,
}

/// Control-plane requests sent over the authenticated UDS control socket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WireRequest {
    Hello {
        protocol_version: u32,
        launch_token_hex: String,
        engine_id: String,
        layout: KvLayoutFingerprint,
        preferred_codec: CodecId,
        calib_digest: Digest32,
    },
    RegisterPool {
        pool_id: u32,
        kind: PoolKind,
        byte_len: u64,
        /// For `CudaIpc`, the 64-byte raw `cudaIpcMemHandle_t`. Empty for `Memfd` (passed via `SCM_RIGHTS`).
        ipc_handle: Vec<u8>,
    },
    /// Must be invoked before engine sleep (`torch-memory-saver`) so IPC handles are released cleanly.
    UnregisterPool {
        pool_id: u32,
    },
    BatchExists {
        keys: Vec<ChunkKey>,
    },
    StartLoad {
        op_id: u64,
        request_id: String,
        transfers: Vec<TransferSpec>,
    },
    WaitLayer {
        op_id: u64,
        layer_group_id: u16,
        timeout_ms: u32,
    },
    StartSave {
        op_id: u64,
        transfers: Vec<TransferSpec>,
    },
    WaitSave {
        op_id: u64,
        timeout_ms: u32,
    },
    Purge {
        scope: PurgeScope,
    },
    Metrics,
}

/// Content-free daemon metrics exported to Keystone and operators.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ShardioKvMetrics {
    pub l1_used_bytes: u64,
    pub l1_capacity_bytes: u64,
    pub l2_used_bytes: u64,
    pub raw_bytes_stored: u64,
    pub compressed_bytes_stored: u64,
    pub lookup_hits: u64,
    pub lookup_misses: u64,
    pub evictions_total: u64,
    pub quota_rejections_total: u64,
    pub encode_p50_us: u64,
    pub decode_p50_us: u64,
}

/// Control-plane responses returned by `shardiokv`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WireResponse {
    HelloAck {
        protocol_version: u32,
        active_codec: CodecId,
        l1_capacity_bytes: u64,
        l2_enabled: bool,
    },
    Ok,
    ExistsResult {
        present: Vec<bool>,
    },
    SaveComplete {
        raw_bytes: u64,
        compressed_bytes: u64,
    },
    Purged {
        chunks_removed: u64,
        bytes_freed: u64,
    },
    Metrics(ShardioKvMetrics),
    Error {
        code: String,
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_request_roundtrips_json() {
        let req = WireRequest::UnregisterPool { pool_id: 7 };
        let s = serde_json::to_string(&req).unwrap();
        let back: WireRequest = serde_json::from_str(&s).unwrap();
        assert_eq!(back, req);
    }
}
