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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
        /// Optional per-pool slot stride in bytes; defaults to daemon `--slot-bytes` when omitted.
        #[serde(default)]
        slot_bytes: Option<u32>,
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
    /// Phase 2 sparse offload: index cold blocks with `DC-Box` (`B=16`) and store compressed.
    SparseAppendBlocks {
        session_id: String,
        layer_id: u16,
        pool_id: u32,
        slot_ids: Vec<u32>,
        token_offset: u32,
        tokens_per_block: u16,
        #[serde(default)]
        cache_salt: Vec<u8>,
        #[serde(default)]
        model_digest: Digest32,
    },
    /// Phase 2 sparse offload: prune cold blocks via 2-level `Super-Box (B=64)` + `DC-Box (B=16)`,
    /// decode surviving compressed blocks in parallel into `dst_slot_ids`, and return coalesced spans.
    SparseQueryBlocks {
        session_id: String,
        layer_id: u16,
        query: Vec<f32>,
        top_ub: usize,
        top_mid: usize,
        expand_lo: i32,
        expand_hi: i32,
        pool_id: u32,
        dst_slot_ids: Vec<u32>,
        #[serde(default)]
        cache_salt: Vec<u8>,
    },
    /// Phase 2 async double-buffered NVMe prefetch: returns `Ok` immediately while a background
    /// Rayon worker runs 2-level Super-Box scan + parallel NVMe pread + parallel codec decode
    /// into `dst_slot_ids` (e.g., buffer B while GPU decodes from buffer A).
    SparsePrefetchStart {
        prefetch_id: u64,
        session_id: String,
        layer_id: u16,
        query: Vec<f32>,
        top_ub: usize,
        top_mid: usize,
        expand_lo: i32,
        expand_hi: i32,
        pool_id: u32,
        dst_slot_ids: Vec<u32>,
        #[serde(default)]
        cache_salt: Vec<u8>,
    },
    /// Waits for a previously issued `SparsePrefetchStart` and returns `SparseQueryResult`.
    SparsePrefetchWait {
        prefetch_id: u64,
        timeout_ms: u32,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        calib_digest: Option<Digest32>,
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
    SparseAppendAck {
        blocks_indexed: u32,
        raw_bytes: u64,
        compressed_bytes: u64,
    },
    SparseQueryResult {
        total_blocks: u32,
        selected_blocks: Vec<u32>,
        token_spans: Vec<(u32, u32)>,
        prune_ratio: f32,
        bytes_loaded: u64,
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
