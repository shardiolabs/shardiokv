//! Control-plane wire protocol v1 messages for `shardiokv` over UDS.

use crate::key::{ChannelKind, ChunkKey, CodecId, Digest32, KvLayoutFingerprint, RetentionMode};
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
    #[serde(default, deserialize_with = "crate::key::deserialize_digest32_compat")]
    pub model_digest: Digest32,
    /// Optional byte offset inside `pool_id` (`Memfd` only) for direct compact `FP8M` copy-out
    /// on `StartLoad` (skipping CPU FP8->BF16 decode so GPU clients can dequantize with ~2x less
    /// PCIe bandwidth). Requires `CodecId::Fp8E4m3`; rejected on `StartSave` or non-FP8 chunks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_fp8_dst_offset: Option<u64>,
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
        /// When true and multi-node peers are configured, propagate purge to all peers synchronously.
        #[serde(default)]
        propagate: bool,
    },
    /// Query KV-cache prefix locality across the local daemon and all configured peer daemons.
    /// Used by routers / Keystone to route requests to the node with the longest warm prefix.
    Locate {
        keys: Vec<ChunkKey>,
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
        /// Optional cross-layer scout block-ID hints unioned into this layer's retrieved blocks.
        #[serde(default)]
        hint_blocks: Vec<u32>,
    },
    /// Batched multi-request sparse query: plans all queries under one lock and executes Rayon
    /// parallel decode across the entire batch in a single UDS round-trip.
    SparseQueryBlocksBatch {
        queries: Vec<SparseBatchQueryItem>,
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
        /// Optional cross-layer scout block-ID hints unioned into this layer's retrieved blocks.
        #[serde(default)]
        hint_blocks: Vec<u32>,
    },
    /// Waits for a previously issued `SparsePrefetchStart` and returns `SparseQueryResult`.
    SparsePrefetchWait {
        prefetch_id: u64,
        timeout_ms: u32,
    },
    Metrics,
}

/// Single query item inside [`WireRequest::SparseQueryBlocksBatch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseBatchQueryItem {
    pub session_id: String,
    pub layer_id: u16,
    pub query: Vec<f32>,
    pub top_ub: usize,
    pub top_mid: usize,
    pub expand_lo: i32,
    pub expand_hi: i32,
    pub pool_id: u32,
    pub dst_slot_ids: Vec<u32>,
    #[serde(default)]
    pub cache_salt: Vec<u8>,
    #[serde(default)]
    pub hint_blocks: Vec<u32>,
}

/// Per-query result inside [`WireResponse::SparseQueryBlocksBatchAck`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseBatchQueryResult {
    pub total_blocks: u32,
    pub selected_blocks: Vec<u32>,
    pub token_spans: Vec<(u32, u32)>,
    pub prune_ratio: f32,
    pub bytes_loaded: u64,
}

/// Per-node prefix match summary returned by `WireRequest::Locate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodePrefixMatch {
    /// `"local"` for this daemon, or the configured peer address (e.g. `"10.0.0.2:7755"`).
    pub node_id: String,
    /// Length of the longest contiguous matching prefix starting at `keys[0]`.
    pub matched_prefix_chunks: u32,
    /// Total number of requested keys present on this node (contiguous or non-contiguous).
    pub total_present_chunks: u32,
    /// Whether this node answered cleanly within the peer timeout (`true` for local).
    #[serde(default = "default_true")]
    pub reachable: bool,
}

fn default_true() -> bool {
    true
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
    #[serde(default)]
    pub l2_durable_recovered_chunks: u64,
    #[serde(default)]
    pub peer_hits: u64,
    #[serde(default)]
    pub peer_misses: u64,
    #[serde(default)]
    pub peer_bytes_received: u64,
    #[serde(default)]
    pub peer_errors: u64,
    #[serde(default)]
    pub peers_configured: u32,
    #[serde(default)]
    pub process_rss_bytes: u64,
    #[serde(default)]
    pub l2_spills_total: u64,
    #[serde(default)]
    pub l2_reads_total: u64,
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
        #[serde(default)]
        l2_durable: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        calib_digest: Option<Digest32>,
        /// True when this daemon accepts 64-char hex strings for `ChunkKey` and `model_digest`.
        #[serde(default)]
        hex_keys: bool,
        /// True when this daemon supports `TransferSpec::raw_fp8_dst_offset` compact `FP8M` loads.
        #[serde(default)]
        raw_fp8_load: bool,
        /// Active retention mode when non-default (e.g. `memory_only`). Omitted under `standard`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        retention: Option<RetentionMode>,
        /// Optional bounded TTL in seconds for cached chunks (always set under `memory_only`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_ttl_secs: Option<u64>,
    },
    Ok,
    ExistsResult {
        present: Vec<bool>,
    },
    LocateResult {
        nodes: Vec<NodePrefixMatch>,
    },
    SaveComplete {
        raw_bytes: u64,
        compressed_bytes: u64,
    },
    Purged {
        chunks_removed: u64,
        bytes_freed: u64,
        /// Peers that failed to confirm a propagated purge (empty when local-only or all peers succeeded).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        failed_peers: Vec<String>,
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
    SparseQueryBlocksBatchAck {
        results: Vec<SparseBatchQueryResult>,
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

    #[test]
    fn chunk_key_and_model_digest_accept_hex_and_array_forms() {
        let key = ChunkKey([0xAB; 32]);
        let md = [0xCD; 32];
        let hex_json = format!(
            r#"{{"op":"start_save","op_id":1,"transfers":[{{"key":"{}","channel":"AttentionKv","pool_id":1,"slot_ids":[0],"layer_group_id":0,"rope_offset":0,"model_digest":"{}"}}]}}"#,
            "ab".repeat(32),
            "cd".repeat(32),
        );
        let parsed_hex: WireRequest = serde_json::from_str(&hex_json).unwrap();
        let arr_req = WireRequest::StartSave {
            op_id: 1,
            transfers: vec![TransferSpec {
                key,
                channel: ChannelKind::AttentionKv,
                pool_id: 1,
                slot_ids: vec![0],
                layer_group_id: 0,
                rope_offset: 0,
                cache_salt: Vec::new(),
                model_digest: md,
                raw_fp8_dst_offset: None,
            }],
        };
        let arr_json = serde_json::to_string(&arr_req).unwrap();
        let parsed_arr: WireRequest = serde_json::from_str(&arr_json).unwrap();
        assert_eq!(parsed_hex, arr_req);
        assert_eq!(parsed_arr, arr_req);

        // Invalid hex length must be rejected.
        let bad_hex = r#"{"op":"batch_exists","keys":["abcd"]}"#;
        assert!(serde_json::from_str::<WireRequest>(bad_hex).is_err());
    }
}
