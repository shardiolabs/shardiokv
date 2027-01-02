//! `shardiokv proxy` — zero-dependency HTTP/1.1 streaming reverse proxy for OpenAI-compatible
//! inference engines with:
//!
//! 1. Automatic per-tenant `cache_salt` derivation from `Authorization: Bearer <token>` or
//!    `X-Shardio-Cache-Salt` (`--salt-from-bearer`) without leaking raw API keys.
//! 2. Transparent `llama.cpp` (`--engine llamacpp`) KV slot persistence into `shardiokv` over
//!    UDS + `memfd` (`SCM_RIGHTS`) so long prefixes survive slot evictions and full `llama-server`
//!    cold restarts with zero client-side `/slots/{id}` orchestration.

use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};
use shardiokv_core::{
    ChannelKind, ChunkKey, CodecId, KvLayoutFingerprint, PROTOCOL_VERSION, PoolKind, RetentionMode,
    TransferSpec, WireRequest, WireResponse,
};
use shardiokv_ipc::{MappedPool, recv_frame_with_fd, send_frame_with_fd};

use crate::{
    SHUTDOWN, connect_authenticated, default_socket_path, default_token_path,
    install_signal_handlers, rpc_roundtrip,
};

const BLOB_SLOT_BYTES: usize = 1024 * 1024; // 1 MiB per memfd slot
const BLOB_POOL_SLOTS: usize = 32; // 32 MiB slab
const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProxyEngine {
    Generic,
    Vllm,
    Sglang,
    LlamaCpp,
}

impl ProxyEngine {
    fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "generic" => Some(Self::Generic),
            "vllm" => Some(Self::Vllm),
            "sglang" => Some(Self::Sglang),
            "llamacpp" | "llama.cpp" | "llama-server" => Some(Self::LlamaCpp),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
            Self::LlamaCpp => "llamacpp",
        }
    }
}

pub(crate) fn proxy_usage() -> &'static str {
    "Usage: shardiokv proxy [OPTIONS]\n\
     \n\
     Streaming HTTP/1.1 reverse proxy in front of any OpenAI-compatible inference engine.\n\
     Injects per-tenant `cache_salt` from Bearer tokens (--salt-from-bearer) and, for\n\
     --engine llamacpp, transparently persists/restores llama-server KV slots via shardiokv.\n\
     \n\
     Examples:\n\
       shardiokv proxy --listen 127.0.0.1:8080 --upstream http://127.0.0.1:8000 --salt-from-bearer\n\
       shardiokv proxy --listen 127.0.0.1:8080 --upstream http://127.0.0.1:8081 \\\n\
         --engine llamacpp --slot-save-path /tmp/llama-slots --salt-from-bearer\n\
     \n\
     Options:\n\
       --listen <host:port>          Local address to bind (default: 127.0.0.1:8080)\n\
       --upstream <http://host:port> Upstream engine URL (required)\n\
       --engine <kind>               generic | vllm | sglang | llamacpp (default: generic)\n\
       --salt-from-bearer            Derive keyed BLAKE3 cache_salt from Authorization Bearer token\n\
       --slot-save-path <dir>        llama-server --slot-save-path directory (required for --engine llamacpp)\n\
       --slots <N>                   Number of llama-server slots to manage via LRU pool (default: 1)\n\
       --slot-id <N>                 Starting llama-server slot ID (default: 0)\n\
       --metrics-path <path>         Prometheus metrics endpoint path on proxy (default: /shardiokv/metrics)\n\
       --prefix-chars <N>            Single-prompt prefix key window in chars (default: 2048)\n\
       --min-prefix-chars <N>        Minimum prompt/prefix chars before caching slot (default: 128)\n\
       --model-id <name>             Logical model identifier for slot cache key scoping (default: default)\n\
       --socket <path>               Daemon Unix domain socket (for --engine llamacpp)\n\
       --token-file <path>           0600 launch token file (for --engine llamacpp)\n\
       -h, --help                    Print this help message and exit\n\
     \n\
     Note: For --engine llamacpp with multi-tenant isolation, start llama-server with\n\
     --cache-ram 0 so its unsalted internal RAM prompt cache does not bypass per-salt\n\
     slot isolation (shardiokv run injects --cache-ram 0 automatically)."
}

/// Derive a non-reversible 32-hex-char BLAKE3 tenant salt from a raw Bearer token.
pub(crate) fn derive_bearer_salt(raw_bearer: &str) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"shardiokv:proxy:bearer-salt:v1:");
    h.update(raw_bearer.as_bytes());
    let digest = h.finalize();
    let bytes = digest.as_bytes();
    let mut out = String::with_capacity(32);
    for b in &bytes[..16] {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Extract salt from `X-Shardio-Cache-Salt` (explicit) or `Authorization: Bearer <tok>` (hashed).
pub(crate) fn resolve_request_salt(
    headers: &[(String, String)],
    salt_from_bearer: bool,
) -> Option<String> {
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("x-shardio-cache-salt") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    if salt_from_bearer {
        for (k, v) in headers {
            if k.eq_ignore_ascii_case("authorization") {
                let trimmed = v.trim();
                if let Some(rest) = trimmed
                    .strip_prefix("Bearer ")
                    .or_else(|| trimmed.strip_prefix("bearer "))
                {
                    let tok = rest.trim();
                    if !tok.is_empty() {
                        return Some(derive_bearer_salt(tok));
                    }
                }
            }
        }
    }
    None
}

fn find_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn normalized_route_path(path: &str) -> &str {
    let clean = path.split('?').next().unwrap_or(path);
    let trimmed = clean.trim_end_matches('/');
    if trimmed.is_empty() { "/" } else { trimmed }
}

fn is_completion_endpoint(path: &str) -> bool {
    matches!(
        normalized_route_path(path),
        "/v1/chat/completions"
            | "/v1/completions"
            | "/completion"
            | "/completions"
            | "/chat/completions"
    )
}

/// Every `llama-server` route that consumes or mutates a KV slot.
fn is_llama_slot_route(path: &str) -> bool {
    is_completion_endpoint(path)
        || matches!(
            normalized_route_path(path),
            "/responses" | "/v1/responses" | "/v1/messages" | "/messages" | "/infill"
        )
}

/// Client-facing `llama-server` slot management routes (`/slots` and `/slots/{id}`).
fn is_llama_slots_control_route(path: &str) -> bool {
    let clean = normalized_route_path(path);
    clean == "/slots" || clean.starts_with("/slots/")
}

fn parse_json_body(body: &[u8]) -> Option<Value> {
    // Upstream `llama-server` (nlohmann::json) accepts UTF-8 BOMs; strip BOM before parsing
    // so BOM-prefixed payloads cannot bypass JSON rewriting and cache isolation.
    let stripped = body.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(body);
    serde_json::from_slice::<Value>(stripped).ok()
}

fn send_json_error(stream: &mut TcpStream, status_line: &str, message: &str) {
    let payload = json!({ "error": { "message": message } }).to_string();
    let resp = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

/// Extract a stable prefix string from an OpenAI chat/completion JSON payload.
pub(crate) fn extract_cacheable_prefix(
    body: &Value,
    headers: &[(String, String)],
    prefix_chars: usize,
    min_prefix_chars: usize,
) -> Option<Vec<u8>> {
    if let Some(explicit) = find_header(headers, "x-shardio-prefix-key")
        && !explicit.trim().is_empty()
    {
        return Some(format!("hdr:{}", explicit.trim()).into_bytes());
    }

    if let Some(msgs) = body.get("messages").and_then(Value::as_array)
        && !msgs.is_empty()
    {
        if msgs.len() >= 2 {
            // Multi-turn or system+user: hash all prior messages as the shared prefix.
            let prefix_slice = &msgs[..msgs.len() - 1];
            let serialized = serde_json::to_vec(prefix_slice).ok()?;
            if serialized.len() >= min_prefix_chars {
                return Some(serialized);
            }
            // Fall through if system prompt alone was tiny and last user turn is long.
        }
        // Single-turn (or tiny system + long user turn): hash the leading `prefix_chars` window
        // so repeated prompts sharing a long document prefix hit the exact same slot!
        let mut combined = String::new();
        for m in msgs {
            if let Some(role) = m.get("role").and_then(Value::as_str) {
                combined.push_str(role);
                combined.push(':');
            }
            if let Some(c) = m.get("content").and_then(Value::as_str) {
                combined.push_str(c);
            }
            combined.push('\n');
            if combined.len() >= prefix_chars {
                break;
            }
        }
        if combined.len() >= min_prefix_chars {
            let boundary = combined
                .char_indices()
                .take_while(|(idx, _)| *idx < prefix_chars)
                .last()
                .map(|(idx, ch)| idx + ch.len_utf8())
                .unwrap_or(combined.len().min(prefix_chars));
            return Some(combined.as_bytes()[..boundary].to_vec());
        }
    }

    if let Some(prompt) = body.get("prompt").and_then(Value::as_str)
        && prompt.len() >= min_prefix_chars
    {
        let boundary = prompt
            .char_indices()
            .take_while(|(idx, _)| *idx < prefix_chars)
            .last()
            .map(|(idx, ch)| idx + ch.len_utf8())
            .unwrap_or(prompt.len().min(prefix_chars));
        return Some(prompt.as_bytes()[..boundary].to_vec());
    }

    None
}

fn derive_slot_blob_key(model_id: &str, salt: &[u8], prefix: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"shardiokv:proxy:llamacpp:v1");
    h.update(&(model_id.len() as u32).to_le_bytes());
    h.update(model_id.as_bytes());
    h.update(&(salt.len() as u32).to_le_bytes());
    h.update(salt);
    h.update(&(prefix.len() as u64).to_le_bytes());
    h.update(prefix);
    *h.finalize().as_bytes()
}

fn subchunk_key(base_key: &[u8; 32], chunk_idx: u32) -> ChunkKey {
    let mut h = blake3::Hasher::new();
    h.update(b"shardiokv:blob:v1");
    h.update(base_key);
    h.update(&chunk_idx.to_le_bytes());
    ChunkKey(*h.finalize().as_bytes())
}

struct DaemonBlobClient {
    stream: UnixStream,
    pool: MappedPool,
    pool_id: u32,
    next_op_id: u64,
    model_digest: [u8; 32],
}

impl DaemonBlobClient {
    fn connect(socket_path: &Path, token_file: &Path, model_id: &str) -> Result<Self, String> {
        let token_hex = fs::read_to_string(token_file)
            .map_err(|e| format!("read token {}: {e}", token_file.display()))?
            .trim()
            .to_owned();
        let stream = UnixStream::connect(socket_path)
            .map_err(|e| format!("connect {}: {e}", socket_path.display()))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

        let layout = KvLayoutFingerprint {
            engine_kind: "llamacpp".to_owned(),
            dtype: "raw".to_owned(),
            layout_tag: "LLAMACPP_SLOT_STATE".to_owned(),
            tp_size: 1,
            kv_rank: 0,
            head_dim: 128,
            n_kv_heads: 8,
        };
        let hello = WireRequest::Hello {
            protocol_version: PROTOCOL_VERSION,
            launch_token_hex: token_hex,
            engine_id: format!("shardiokv-proxy:{model_id}"),
            layout,
            preferred_codec: CodecId::Passthrough,
            calib_digest: [0u8; 32],
        };
        let hello_ack = Self::rpc(&stream, &hello, None)?;
        if matches!(
            hello_ack,
            WireResponse::HelloAck {
                retention: Some(RetentionMode::MemoryOnly),
                ..
            }
        ) {
            return Err(
                "shardiokv proxy --engine llamacpp writes slot blobs to disk and is refused when daemon runs with --retention memory-only"
                    .to_owned(),
            );
        }

        let total_bytes = BLOB_SLOT_BYTES * BLOB_POOL_SLOTS;
        let name = b"shardiokv_proxy_slab\0";
        let raw_fd = unsafe { libc::memfd_create(name.as_ptr().cast(), libc::MFD_CLOEXEC) };
        if raw_fd < 0 {
            return Err(format!(
                "memfd_create failed: {}",
                io::Error::last_os_error()
            ));
        }
        let memfd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let rc = unsafe { libc::ftruncate(memfd.as_raw_fd(), total_bytes as libc::off_t) };
        if rc != 0 {
            return Err(format!("ftruncate failed: {}", io::Error::last_os_error()));
        }
        let dup_fd = unsafe { libc::dup(memfd.as_raw_fd()) };
        if dup_fd < 0 {
            return Err(format!("dup failed: {}", io::Error::last_os_error()));
        }
        let dup_owned = unsafe { OwnedFd::from_raw_fd(dup_fd) };
        let pool =
            MappedPool::from_fd(dup_owned, total_bytes).map_err(|e| format!("mmap pool: {e}"))?;

        let pool_id = 4001u32;
        let reg = WireRequest::RegisterPool {
            pool_id,
            kind: PoolKind::Memfd,
            byte_len: total_bytes as u64,
            ipc_handle: Vec::new(),
            slot_bytes: Some(BLOB_SLOT_BYTES as u32),
        };
        Self::rpc(&stream, &reg, Some(memfd.as_raw_fd()))?;

        let model_digest = *blake3::hash(model_id.as_bytes()).as_bytes();
        Ok(Self {
            stream,
            pool,
            pool_id,
            next_op_id: 1,
            model_digest,
        })
    }

    fn rpc(
        stream: &UnixStream,
        req: &WireRequest,
        fd: Option<i32>,
    ) -> Result<WireResponse, String> {
        let payload = serde_json::to_vec(req).map_err(|e| format!("serialize: {e}"))?;
        send_frame_with_fd(stream, &payload, fd).map_err(|e| format!("send frame: {e}"))?;
        let (resp_bytes, _) = recv_frame_with_fd(stream, MAX_FRAME_BYTES)
            .map_err(|e| format!("recv frame: {e}"))?
            .ok_or_else(|| "daemon closed socket".to_owned())?;
        let resp: WireResponse =
            serde_json::from_slice(&resp_bytes).map_err(|e| format!("decode resp: {e}"))?;
        if let WireResponse::Error { code, message } = resp {
            return Err(format!("daemon error [{code}]: {message}"));
        }
        Ok(resp)
    }

    fn exists(&self, base_key: &[u8; 32]) -> Result<bool, String> {
        let req = WireRequest::BatchExists {
            keys: vec![subchunk_key(base_key, 0)],
        };
        match Self::rpc(&self.stream, &req, None)? {
            WireResponse::ExistsResult { present } => Ok(*present.first().unwrap_or(&false)),
            other => Err(format!("unexpected exists response: {other:?}")),
        }
    }

    fn save_blob(
        &mut self,
        base_key: &[u8; 32],
        salt: &[u8],
        payload: &[u8],
    ) -> Result<(), String> {
        let framed_len = 8 + payload.len();
        let total_chunks = framed_len.div_ceil(BLOB_SLOT_BYTES).max(1);
        let mut framed = Vec::with_capacity(total_chunks * BLOB_SLOT_BYTES);
        framed.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        framed.extend_from_slice(payload);
        framed.resize(total_chunks * BLOB_SLOT_BYTES, 0);

        for wave_start in (0..total_chunks).step_by(BLOB_POOL_SLOTS) {
            let wave_end = (wave_start + BLOB_POOL_SLOTS).min(total_chunks);
            let mut transfers = Vec::with_capacity(wave_end - wave_start);
            for (slot_i, ci) in (wave_start..wave_end).enumerate() {
                let src = &framed[ci * BLOB_SLOT_BYTES..(ci + 1) * BLOB_SLOT_BYTES];
                self.pool
                    .scatter_slots(&[slot_i as u32], BLOB_SLOT_BYTES, src)
                    .map_err(|e| format!("scatter: {e}"))?;
                transfers.push(TransferSpec {
                    key: subchunk_key(base_key, ci as u32),
                    channel: ChannelKind::RecurrentState,
                    pool_id: self.pool_id,
                    slot_ids: vec![slot_i as u32],
                    layer_group_id: 0,
                    rope_offset: (ci as u32) * 1024,
                    cache_salt: salt.to_vec(),
                    model_digest: self.model_digest,
                    raw_fp8_dst_offset: None,
                });
            }
            let op_id = self.next_op_id;
            self.next_op_id += 1;
            Self::rpc(
                &self.stream,
                &WireRequest::StartSave { op_id, transfers },
                None,
            )?;
            Self::rpc(
                &self.stream,
                &WireRequest::WaitSave {
                    op_id,
                    timeout_ms: 30_000,
                },
                None,
            )?;
        }
        Ok(())
    }

    fn load_blob(&mut self, base_key: &[u8; 32], salt: &[u8]) -> Result<Option<Vec<u8>>, String> {
        if !self.exists(base_key)? {
            return Ok(None);
        }
        let op0 = self.next_op_id;
        self.next_op_id += 1;
        let load0 = WireRequest::StartLoad {
            op_id: op0,
            request_id: format!("proxy-load-{op0}"),
            transfers: vec![TransferSpec {
                key: subchunk_key(base_key, 0),
                channel: ChannelKind::RecurrentState,
                pool_id: self.pool_id,
                slot_ids: vec![0],
                layer_group_id: 0,
                rope_offset: 0,
                cache_salt: salt.to_vec(),
                model_digest: self.model_digest,
                raw_fp8_dst_offset: None,
            }],
        };
        Self::rpc(&self.stream, &load0, None)?;
        Self::rpc(
            &self.stream,
            &WireRequest::WaitLayer {
                op_id: op0,
                layer_group_id: 0,
                timeout_ms: 30_000,
            },
            None,
        )?;
        let chunk0 = self
            .pool
            .gather_slots(&[0], BLOB_SLOT_BYTES)
            .map_err(|e| format!("gather chunk 0: {e}"))?;
        let payload_len = u64::from_le_bytes(chunk0[..8].try_into().unwrap()) as usize;
        if payload_len > 2048 * 1024 * 1024 {
            return Err(format!("unreasonable blob length {payload_len}"));
        }
        let framed_len = 8 + payload_len;
        let total_chunks = framed_len.div_ceil(BLOB_SLOT_BYTES).max(1);
        let mut framed = Vec::with_capacity(total_chunks * BLOB_SLOT_BYTES);
        framed.extend_from_slice(&chunk0);

        for wave_start in (1..total_chunks).step_by(BLOB_POOL_SLOTS) {
            let wave_end = (wave_start + BLOB_POOL_SLOTS).min(total_chunks);
            let count = wave_end - wave_start;
            let mut transfers = Vec::with_capacity(count);
            for (slot_i, ci) in (wave_start..wave_end).enumerate() {
                transfers.push(TransferSpec {
                    key: subchunk_key(base_key, ci as u32),
                    channel: ChannelKind::RecurrentState,
                    pool_id: self.pool_id,
                    slot_ids: vec![slot_i as u32],
                    layer_group_id: 0,
                    rope_offset: (ci as u32) * 1024,
                    cache_salt: salt.to_vec(),
                    model_digest: self.model_digest,
                    raw_fp8_dst_offset: None,
                });
            }
            let op_id = self.next_op_id;
            self.next_op_id += 1;
            Self::rpc(
                &self.stream,
                &WireRequest::StartLoad {
                    op_id,
                    request_id: format!("proxy-load-{op_id}"),
                    transfers,
                },
                None,
            )?;
            Self::rpc(
                &self.stream,
                &WireRequest::WaitLayer {
                    op_id,
                    layer_group_id: 0,
                    timeout_ms: 30_000,
                },
                None,
            )?;
            let slot_ids: Vec<u32> = (0..count as u32).collect();
            let wave_bytes = self
                .pool
                .gather_slots(&slot_ids, BLOB_SLOT_BYTES)
                .map_err(|e| format!("gather wave: {e}"))?;
            framed.extend_from_slice(&wave_bytes);
        }

        Ok(Some(framed[8..8 + payload_len].to_vec()))
    }
}

struct LlamaSlotState {
    client: DaemonBlobClient,
    slot_save_path: PathBuf,
    /// Ordered LRU queue of managed `llama-server` slot IDs (`slot_id .. slot_id + num_slots`).
    slot_lru: VecDeque<u32>,
    /// Last known key stored in each managed slot ID.
    slot_keys: HashMap<u32, [u8; 32]>,
}

impl LlamaSlotState {
    fn new(
        client: DaemonBlobClient,
        slot_save_path: PathBuf,
        base_slot: u32,
        num_slots: u32,
    ) -> Self {
        let count = num_slots.max(1);
        let mut slot_lru = VecDeque::with_capacity(count as usize);
        for s in base_slot..base_slot + count {
            slot_lru.push_back(s);
        }
        Self {
            client,
            slot_save_path,
            slot_lru,
            slot_keys: HashMap::new(),
        }
    }

    /// Select the slot already holding `key` (resident hit) or the least-recently-used slot.
    fn select_slot_for_key(&mut self, key: &[u8; 32]) -> (u32, bool) {
        if let Some((&slot_id, _)) = self.slot_keys.iter().find(|(_, k)| *k == key) {
            self.touch_slot(slot_id);
            return (slot_id, true);
        }
        let victim = self.slot_lru.pop_front().unwrap_or(0);
        self.slot_lru.push_back(victim);
        (victim, false)
    }

    fn touch_slot(&mut self, slot_id: u32) {
        self.slot_lru.retain(|&s| s != slot_id);
        self.slot_lru.push_back(slot_id);
    }

    fn record_slot_key(&mut self, slot_id: u32, key: [u8; 32]) {
        self.slot_keys.insert(slot_id, key);
        self.touch_slot(slot_id);
    }

    fn clear_slot_key(&mut self, slot_id: u32) {
        self.slot_keys.remove(&slot_id);
    }

    fn clear_all_slot_keys(&mut self) {
        self.slot_keys.clear();
    }

    fn managed_slots(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.slot_lru.iter().copied().collect();
        out.sort_unstable();
        out
    }
}

struct ProxyMetrics {
    requests_total: AtomicU64,
    cache_hits_total: AtomicU64,
    cache_misses_total: AtomicU64,
    salt_injected_total: AtomicU64,
}

impl ProxyMetrics {
    fn new() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            cache_hits_total: AtomicU64::new(0),
            cache_misses_total: AtomicU64::new(0),
            salt_injected_total: AtomicU64::new(0),
        }
    }
}

struct ProxyConfig {
    upstream_addr: String,
    upstream_host_header: String,
    engine: ProxyEngine,
    salt_from_bearer: bool,
    prefix_chars: usize,
    min_prefix_chars: usize,
    model_id: String,
    metrics_path: String,
    daemon_socket: Option<PathBuf>,
    daemon_token: Option<PathBuf>,
    metrics: ProxyMetrics,
    llama_state: Option<Mutex<LlamaSlotState>>,
}

struct HttpRequest {
    method: String,
    target: String,
    version: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> io::Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }
    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing HTTP method"))?
        .to_owned();
    let target = parts
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing HTTP target"))?
        .to_owned();
    let version = parts.next().unwrap_or("HTTP/1.1").to_owned();

    let mut headers = Vec::new();
    let mut content_length: usize = 0;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        let m = reader.read_line(&mut line)?;
        if m == 0 {
            break;
        }
        let t = line.trim_end_matches(['\r', '\n']);
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = val.parse().unwrap_or(0);
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
            headers.push((key, val));
        }
    }

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut size_line = String::new();
            if reader.read_line(&mut size_line)? == 0 {
                break;
            }
            let size_hex = size_line.trim().split(';').next().unwrap_or("0").trim();
            let chunk_size = usize::from_str_radix(size_hex, 16)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad chunk size"))?;
            if chunk_size == 0 {
                // Consume trailing CRLF/headers
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            if body.len().saturating_add(chunk_size) > MAX_HTTP_BODY_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "request body exceeds limit",
                ));
            }
            let start = body.len();
            body.resize(start + chunk_size, 0);
            reader.read_exact(&mut body[start..])?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if content_length > 0 {
        if content_length > MAX_HTTP_BODY_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "request body exceeds limit",
            ));
        }
        body.resize(content_length, 0);
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest {
        method,
        target,
        version,
        headers,
        body,
    }))
}

/// Simple synchronous HTTP JSON helper for calling `llama-server` `/slots` endpoints.
fn http_json_call(
    addr: &str,
    host_hdr: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Result<(u16, Value), String> {
    let mut sock = TcpStream::connect(addr).map_err(|e| format!("connect upstream {addr}: {e}"))?;
    let _ = sock.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));

    let body_bytes = body
        .map(|v| serde_json::to_vec(v).unwrap_or_default())
        .unwrap_or_default();
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_hdr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body_bytes.len()
    )
    .into_bytes();
    req.extend_from_slice(&body_bytes);
    sock.write_all(&req).map_err(|e| format!("write: {e}"))?;
    sock.flush().map_err(|e| format!("flush: {e}"))?;

    let mut raw = Vec::new();
    sock.read_to_end(&mut raw)
        .map_err(|e| format!("read response: {e}"))?;
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed upstream HTTP response".to_owned())?;
    let header_str = String::from_utf8_lossy(&raw[..sep]);
    let status = header_str
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    let resp_body = &raw[sep + 4..];
    let parsed = serde_json::from_slice(resp_body).unwrap_or(Value::Null);
    Ok((status, parsed))
}

fn erase_llama_slot(addr: &str, host_hdr: &str, slot_id: u32) -> Result<(), String> {
    let erase_path = format!("/slots/{slot_id}?action=erase");
    match http_json_call(addr, host_hdr, "POST", &erase_path, Some(&json!({}))) {
        Ok((200, _)) => Ok(()),
        Ok((code, resp)) => Err(format!("llama-server erase returned {code}: {resp}")),
        Err(e) => Err(format!("llama-server erase error: {e}")),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotOccupancy {
    Empty,
    Occupied,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SlotInventory {
    /// Upstream `/slots` returned a valid inventory containing all managed slots.
    Valid(HashMap<u32, SlotOccupancy>),
    /// Upstream `/slots` returned a valid inventory, but at least one managed slot ID is absent
    /// (llama-server wraps out-of-range `id_slot` modulo `n_slots`, aliasing logical slots).
    OutOfRange {
        missing: Vec<u32>,
        available: Vec<u32>,
    },
    /// Upstream `/slots` was unreachable or returned an unrecognized format.
    Unknown,
}

fn classify_slot_entry_occupancy(slot: &Value) -> SlotOccupancy {
    if slot.get("is_processing").and_then(Value::as_bool) == Some(true) {
        return SlotOccupancy::Occupied;
    }

    let mut saw_counter = false;
    let n_prompt_tokens = slot.get("n_prompt_tokens").and_then(Value::as_u64);
    let n_past = slot.get("n_past").and_then(Value::as_u64);
    let next_n_past = slot
        .get("next_token")
        .and_then(|nt| nt.get(0))
        .and_then(|t| t.get("n_past"))
        .and_then(Value::as_u64);
    for counter in [n_prompt_tokens, n_past, next_n_past].into_iter().flatten() {
        saw_counter = true;
        if counter > 0 {
            return SlotOccupancy::Occupied;
        }
    }

    if let Some(tokens) = slot.get("cache_tokens").and_then(Value::as_array) {
        saw_counter = true;
        if !tokens.is_empty() {
            return SlotOccupancy::Occupied;
        }
    }

    if saw_counter {
        SlotOccupancy::Empty
    } else {
        SlotOccupancy::Unknown
    }
}

fn parse_llama_slot_inventory(body: &Value, managed_slots: &[u32]) -> SlotInventory {
    let Value::Array(slots) = body else {
        return SlotInventory::Unknown;
    };
    let mut map = HashMap::with_capacity(slots.len());
    for s in slots {
        if let Some(id) = s.get("id").and_then(Value::as_u64)
            && let Ok(id_u32) = u32::try_from(id)
        {
            map.insert(id_u32, classify_slot_entry_occupancy(s));
        }
    }
    if !slots.is_empty() && map.is_empty() {
        return SlotInventory::Unknown;
    }
    let missing: Vec<u32> = managed_slots
        .iter()
        .copied()
        .filter(|id| !map.contains_key(id))
        .collect();
    if !missing.is_empty() {
        let mut available: Vec<u32> = map.keys().copied().collect();
        available.sort_unstable();
        return SlotInventory::OutOfRange { missing, available };
    }
    SlotInventory::Valid(map)
}

fn query_llama_slot_inventory(addr: &str, host_hdr: &str, managed_slots: &[u32]) -> SlotInventory {
    let Ok((200, body)) = http_json_call(addr, host_hdr, "GET", "/slots", None) else {
        return SlotInventory::Unknown;
    };
    parse_llama_slot_inventory(&body, managed_slots)
}

fn render_prometheus_metrics(cfg: &ProxyConfig) -> String {
    let mut out = String::new();
    out.push_str(
        "# HELP shardiokv_proxy_requests_total Total HTTP requests handled by shardiokv proxy.\n",
    );
    out.push_str("# TYPE shardiokv_proxy_requests_total counter\n");
    out.push_str(&format!(
        "shardiokv_proxy_requests_total {}\n",
        cfg.metrics.requests_total.load(Ordering::Relaxed)
    ));
    out.push_str("# HELP shardiokv_proxy_cache_hits_total Transparent slot cache hits (daemon restore or resident).\n");
    out.push_str("# TYPE shardiokv_proxy_cache_hits_total counter\n");
    out.push_str(&format!(
        "shardiokv_proxy_cache_hits_total {}\n",
        cfg.metrics.cache_hits_total.load(Ordering::Relaxed)
    ));
    out.push_str("# HELP shardiokv_proxy_cache_misses_total Transparent slot cache misses.\n");
    out.push_str("# TYPE shardiokv_proxy_cache_misses_total counter\n");
    out.push_str(&format!(
        "shardiokv_proxy_cache_misses_total {}\n",
        cfg.metrics.cache_misses_total.load(Ordering::Relaxed)
    ));
    out.push_str(
        "# HELP shardiokv_proxy_salt_injected_total Requests with cache_salt derived or applied.\n",
    );
    out.push_str("# TYPE shardiokv_proxy_salt_injected_total counter\n");
    out.push_str(&format!(
        "shardiokv_proxy_salt_injected_total {}\n",
        cfg.metrics.salt_injected_total.load(Ordering::Relaxed)
    ));

    if let (Some(sock), Some(tok)) = (&cfg.daemon_socket, &cfg.daemon_token)
        && sock.exists()
        && tok.exists()
        && let Ok((mut stream, _ack)) = connect_authenticated(sock, tok)
        && let Ok(m) = rpc_roundtrip(&mut stream, &json!({ "op": "metrics" }))
    {
        let gauges = [
            ("l1_used_bytes", "shardiokv_l1_used_bytes", "gauge"),
            ("l1_capacity_bytes", "shardiokv_l1_capacity_bytes", "gauge"),
            ("l2_used_bytes", "shardiokv_l2_used_bytes", "gauge"),
            ("raw_bytes_stored", "shardiokv_raw_bytes_stored", "gauge"),
            (
                "compressed_bytes_stored",
                "shardiokv_compressed_bytes_stored",
                "gauge",
            ),
            ("lookup_hits", "shardiokv_lookup_hits_total", "counter"),
            ("lookup_misses", "shardiokv_lookup_misses_total", "counter"),
            ("evictions_total", "shardiokv_evictions_total", "counter"),
            (
                "quota_rejections_total",
                "shardiokv_quota_rejections_total",
                "counter",
            ),
            ("encode_p50_us", "shardiokv_encode_p50_us", "gauge"),
            ("decode_p50_us", "shardiokv_decode_p50_us", "gauge"),
        ];
        for (json_key, prom_name, kind) in gauges {
            if let Some(v) = m.get(json_key).and_then(Value::as_u64) {
                out.push_str(&format!("# TYPE {prom_name} {kind}\n{prom_name} {v}\n"));
            }
        }
    }
    out
}

fn handle_client(mut client_stream: TcpStream, cfg: Arc<ProxyConfig>) {
    let _ = client_stream.set_read_timeout(Some(Duration::from_secs(300)));
    let _ = client_stream.set_write_timeout(Some(Duration::from_secs(300)));

    let req = match read_http_request(&mut client_stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            let msg = format!(
                "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{e}",
                e.to_string().len()
            );
            let _ = client_stream.write_all(msg.as_bytes());
            return;
        }
    };

    // Built-in Prometheus scrape endpoint (does not collide with upstream OpenAI routes).
    let clean_target = req.target.split('?').next().unwrap_or(&req.target);
    if req.method.eq_ignore_ascii_case("GET") && clean_target == cfg.metrics_path {
        let body = render_prometheus_metrics(&cfg);
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let _ = client_stream.write_all(resp.as_bytes());
        let _ = client_stream.flush();
        return;
    }

    // Block client-initiated `/slots` mutations while shardiokv proxy manages llama-server slot
    // isolation so external callers cannot save, restore, or erase slots behind ownership tracking.
    if cfg.engine == ProxyEngine::LlamaCpp
        && is_llama_slots_control_route(&req.target)
        && !req.method.eq_ignore_ascii_case("GET")
        && !req.method.eq_ignore_ascii_case("HEAD")
    {
        send_json_error(
            &mut client_stream,
            "403 Forbidden",
            "direct /slots mutations are disabled while shardiokv proxy manages llama-server slot isolation",
        );
        return;
    }

    cfg.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let mut body = req.body;
    let is_post = req.method.eq_ignore_ascii_case("POST");
    let is_comp = is_post && is_completion_endpoint(&req.target);
    let is_llama_slot =
        cfg.engine == ProxyEngine::LlamaCpp && is_post && is_llama_slot_route(&req.target);
    let resolved_salt = resolve_request_salt(&req.headers, cfg.salt_from_bearer);
    let mut salt_applied = false;
    let mut cache_status = "BYPASS";

    // Optional llama.cpp slot restore/save metadata for this request.
    let mut llama_key_salt: Option<([u8; 32], Vec<u8>)> = None;
    let mut parsed_json: Option<Value> = if is_comp || is_llama_slot {
        parse_json_body(&body)
    } else {
        None
    };

    // Fail closed on unparseable or non-object bodies for slot-consuming llama-server routes
    // (and salted completion routes) so malformed, multipart, or non-object payloads cannot
    // bypass cache_salt / cache_prompt enforcement.
    if is_llama_slot && !matches!(parsed_json, Some(Value::Object(_))) {
        send_json_error(
            &mut client_stream,
            "400 Bad Request",
            "shardiokv proxy requires a JSON object body for llama-server slot routes to enforce cache isolation",
        );
        return;
    }
    if is_comp
        && resolved_salt.is_some()
        && cfg.engine != ProxyEngine::LlamaCpp
        && !matches!(parsed_json, Some(Value::Object(_)))
    {
        send_json_error(
            &mut client_stream,
            "400 Bad Request",
            "shardiokv proxy requires a JSON object body for salted completion requests",
        );
        return;
    }

    if let Some(ref mut json_body) = parsed_json {
        if let Some(ref salt) = resolved_salt
            && matches!(
                cfg.engine,
                ProxyEngine::Generic | ProxyEngine::Vllm | ProxyEngine::Sglang
            )
            && let Some(obj) = json_body.as_object_mut()
            && !obj.contains_key("cache_salt")
        {
            obj.insert("cache_salt".to_owned(), Value::String(salt.clone()));
            salt_applied = true;
        }

        if cfg.engine == ProxyEngine::LlamaCpp && is_llama_slot {
            let salt_bytes = resolved_salt
                .as_deref()
                .map(str::as_bytes)
                .unwrap_or(&[])
                .to_vec();
            if resolved_salt.is_some() {
                salt_applied = true;
            }
            if is_comp
                && let Some(prefix) = extract_cacheable_prefix(
                    json_body,
                    &req.headers,
                    cfg.prefix_chars,
                    cfg.min_prefix_chars,
                )
            {
                let key = derive_slot_blob_key(&cfg.model_id, &salt_bytes, &prefix);
                llama_key_salt = Some((key, salt_bytes));
            }
        }
    }

    if salt_applied {
        cfg.metrics
            .salt_injected_total
            .fetch_add(1, Ordering::Relaxed);
    }

    // For llama.cpp slot-consuming requests, acquire the slot pool lock so cached slot
    // restore/save and uncached slot routes cannot race or reuse another tenant's live slot KV.
    let mut llama_guard = if is_llama_slot {
        cfg.llama_state.as_ref().and_then(|m| m.lock().ok())
    } else {
        None
    };

    let mut active_slot_id: u32 = 0;
    let mut llama_cache_prompt = true;
    let mut llama_erase_failed = false;
    if let Some(st) = llama_guard.as_deref_mut() {
        let managed_slots = st.managed_slots();
        let inventory = query_llama_slot_inventory(
            &cfg.upstream_addr,
            &cfg.upstream_host_header,
            &managed_slots,
        );
        if let SlotInventory::OutOfRange { missing, available } = inventory {
            st.clear_all_slot_keys();
            let msg = format!(
                "configured shardiokv proxy slot IDs {missing:?} exceed upstream llama-server slots {available:?}; refusing to alias physical slots"
            );
            eprintln!("shardiokv proxy: {msg}");
            send_json_error(&mut client_stream, "503 Service Unavailable", &msg);
            return;
        }

        if let Some((key, salt)) = llama_key_salt.as_ref() {
            let (chosen_slot, was_resident_key) = st.select_slot_for_key(key);
            active_slot_id = chosen_slot;
            let occupancy = match &inventory {
                SlotInventory::Valid(map) => map
                    .get(&active_slot_id)
                    .copied()
                    .unwrap_or(SlotOccupancy::Unknown),
                SlotInventory::Unknown => SlotOccupancy::Unknown,
                SlotInventory::OutOfRange { .. } => unreachable!(),
            };
            let need_restore = occupancy != SlotOccupancy::Occupied || !was_resident_key;
            if need_restore {
                match st.client.load_blob(key, salt) {
                    Ok(Some(blob)) => {
                        let filename = format!("skv_slot_{active_slot_id}.bin");
                        let full_path = st.slot_save_path.join(&filename);
                        match fs::write(&full_path, &blob) {
                            Ok(()) => {
                                let restore_path =
                                    format!("/slots/{active_slot_id}?action=restore");
                                match http_json_call(
                                    &cfg.upstream_addr,
                                    &cfg.upstream_host_header,
                                    "POST",
                                    &restore_path,
                                    Some(&json!({ "filename": filename })),
                                ) {
                                    Ok((200, _)) => {
                                        st.record_slot_key(active_slot_id, *key);
                                        cache_status = "HIT";
                                        cfg.metrics
                                            .cache_hits_total
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                    Ok((code, resp)) => {
                                        eprintln!(
                                            "shardiokv proxy: llama-server restore returned {code}: {resp}"
                                        );
                                        cache_status = "MISS";
                                        cfg.metrics
                                            .cache_misses_total
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                    Err(e) => {
                                        eprintln!(
                                            "shardiokv proxy: llama-server restore error: {e}"
                                        );
                                        cache_status = "MISS";
                                        cfg.metrics
                                            .cache_misses_total
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                let _ = fs::remove_file(&full_path);
                            }
                            Err(e) => {
                                let _ = fs::remove_file(&full_path);
                                eprintln!(
                                    "shardiokv proxy: failed writing slot blob {}: {e}",
                                    full_path.display()
                                );
                                cache_status = "MISS";
                                cfg.metrics
                                    .cache_misses_total
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    Ok(None) => {
                        cache_status = "MISS";
                        cfg.metrics
                            .cache_misses_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) => {
                        eprintln!("shardiokv proxy: daemon load_blob error: {e}");
                        cache_status = "MISS";
                        cfg.metrics
                            .cache_misses_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }

                if cache_status == "MISS" {
                    st.clear_slot_key(active_slot_id);
                    if (occupancy != SlotOccupancy::Empty || !was_resident_key)
                        && let Err(e) = erase_llama_slot(
                            &cfg.upstream_addr,
                            &cfg.upstream_host_header,
                            active_slot_id,
                        )
                    {
                        eprintln!(
                            "shardiokv proxy: {e}; disabling cache_prompt on slot {active_slot_id} to prevent cross-tenant reuse"
                        );
                        llama_cache_prompt = false;
                        llama_erase_failed = true;
                    }
                }
            } else {
                cache_status = "HIT-RESIDENT";
                cfg.metrics.cache_hits_total.fetch_add(1, Ordering::Relaxed);
            }

            if let Some(ref mut json_body) = parsed_json
                && let Some(obj) = json_body.as_object_mut()
            {
                if llama_cache_prompt {
                    obj.entry("cache_prompt".to_owned())
                        .or_insert(Value::Bool(true));
                } else {
                    obj.insert("cache_prompt".to_owned(), Value::Bool(false));
                }
                obj.insert("id_slot".to_owned(), Value::Number(active_slot_id.into()));
            }
        } else {
            // Short completion or non-OpenAI slot-consuming route (`/responses`, `/v1/messages`,
            // `/infill`, etc.) bypassing slot caching: disable `cache_prompt`, clear all tracked
            // ownership, and erase any slot that is not confirmed empty so another tenant's live
            // KV cannot be reused even on routes that ignore `cache_prompt`.
            st.clear_all_slot_keys();
            let slots_to_erase: Vec<u32> = match &inventory {
                SlotInventory::Valid(map) => {
                    let mut ids: Vec<u32> = map
                        .iter()
                        .filter(|(_, occ)| **occ != SlotOccupancy::Empty)
                        .map(|(&id, _)| id)
                        .collect();
                    ids.sort_unstable();
                    ids
                }
                SlotInventory::Unknown => {
                    if !is_comp {
                        send_json_error(
                            &mut client_stream,
                            "503 Service Unavailable",
                            "cannot verify upstream llama-server slot inventory before uncached slot route",
                        );
                        return;
                    }
                    managed_slots.clone()
                }
                SlotInventory::OutOfRange { .. } => unreachable!(),
            };
            for sid in slots_to_erase {
                if let Err(e) = erase_llama_slot(&cfg.upstream_addr, &cfg.upstream_host_header, sid)
                {
                    eprintln!(
                        "shardiokv proxy: failed erasing slot {sid} before uncached slot route: {e}"
                    );
                    if !is_comp {
                        send_json_error(
                            &mut client_stream,
                            "503 Service Unavailable",
                            "failed to erase resident llama-server slot before uncached slot route",
                        );
                        return;
                    }
                }
            }
            if let Some(ref mut json_body) = parsed_json
                && let Some(obj) = json_body.as_object_mut()
            {
                obj.insert("cache_prompt".to_owned(), Value::Bool(false));
            }
        }
    }

    if let Some(ref json_body) = parsed_json
        && let Ok(re_encoded) = serde_json::to_vec(json_body)
    {
        body = re_encoded;
    }

    // Forward HTTP/1.1 request to upstream.
    let mut upstream = match TcpStream::connect(&cfg.upstream_addr) {
        Ok(s) => s,
        Err(e) => {
            let body_msg = format!("upstream unavailable ({}): {e}", cfg.upstream_addr);
            let resp = format!(
                "HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body_msg}",
                body_msg.len()
            );
            let _ = client_stream.write_all(resp.as_bytes());
            return;
        }
    };
    let _ = upstream.set_read_timeout(Some(Duration::from_secs(600)));
    let _ = upstream.set_write_timeout(Some(Duration::from_secs(60)));

    let mut wire_req = format!("{} {} {}\r\n", req.method, req.target, req.version).into_bytes();
    for (k, v) in &req.headers {
        if k.eq_ignore_ascii_case("host")
            || k.eq_ignore_ascii_case("content-length")
            || k.eq_ignore_ascii_case("transfer-encoding")
            || k.eq_ignore_ascii_case("connection")
        {
            continue;
        }
        wire_req.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    wire_req.extend_from_slice(format!("Host: {}\r\n", cfg.upstream_host_header).as_bytes());
    wire_req.extend_from_slice(b"Connection: close\r\n");
    if !body.is_empty()
        || req.method.eq_ignore_ascii_case("POST")
        || req.method.eq_ignore_ascii_case("PUT")
    {
        wire_req.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    }
    wire_req.extend_from_slice(b"\r\n");
    wire_req.extend_from_slice(&body);

    if upstream.write_all(&wire_req).is_err() || upstream.flush().is_err() {
        let _ = client_stream.write_all(
            b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
        );
        return;
    }

    // Stream upstream response headers + body back to client immediately (preserves SSE streaming).
    let mut up_reader = BufReader::new(upstream);
    let mut status_line = String::new();
    if up_reader.read_line(&mut status_line).unwrap_or(0) == 0 {
        let _ = client_stream.write_all(
            b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
        );
        return;
    }
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);

    let mut resp_head = status_line.into_bytes();
    let mut is_event_stream = false;
    loop {
        let mut hline = String::new();
        if up_reader.read_line(&mut hline).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = hline.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("connection:") {
            continue;
        }
        if lower.starts_with("content-type:") && lower.contains("text/event-stream") {
            is_event_stream = true;
        }
        resp_head.extend_from_slice(hline.as_bytes());
    }
    resp_head.extend_from_slice(b"Connection: close\r\n");
    resp_head.extend_from_slice(format!("X-Shardio-Cache-Status: {cache_status}\r\n").as_bytes());
    if salt_applied {
        resp_head.extend_from_slice(b"X-Shardio-Salt-Applied: 1\r\n");
    }

    let need_llama_save = status_code == 200
        && cache_status == "MISS"
        && !llama_erase_failed
        && llama_guard.is_some()
        && llama_key_salt.is_some();

    let save_llama_slot = |guard: &mut Option<std::sync::MutexGuard<'_, LlamaSlotState>>,
                           key_salt: Option<&([u8; 32], Vec<u8>)>,
                           slot_id_used: u32|
     -> bool {
        if let (Some(st), Some((key, salt))) = (guard.as_deref_mut(), key_salt) {
            let filename = format!("skv_slot_{slot_id_used}.bin");
            let full_path = st.slot_save_path.join(&filename);
            let save_path = format!("/slots/{slot_id_used}?action=save");
            match http_json_call(
                &cfg.upstream_addr,
                &cfg.upstream_host_header,
                "POST",
                &save_path,
                Some(&json!({ "filename": filename })),
            ) {
                Ok((200, _)) => {
                    let mut saved = false;
                    if let Ok(blob) = fs::read(&full_path) {
                        if let Err(e) = st.client.save_blob(key, salt, &blob) {
                            eprintln!("shardiokv proxy: daemon save_blob error: {e}");
                        } else {
                            st.record_slot_key(slot_id_used, *key);
                            saved = true;
                        }
                    }
                    let _ = fs::remove_file(&full_path);
                    return saved;
                }
                Ok((code, resp)) => {
                    eprintln!("shardiokv proxy: llama-server save returned {code}: {resp}");
                }
                Err(e) => {
                    eprintln!("shardiokv proxy: llama-server save error: {e}");
                }
            }
        }
        false
    };

    if need_llama_save && !is_event_stream {
        // Non-streaming llama.cpp MISS: read the small completion body first, commit the KV slot
        // into shardiokv synchronously, then reply so callers have zero race with server restarts.
        let mut buffered_body = Vec::new();
        let _ = up_reader.read_to_end(&mut buffered_body);
        drop(up_reader);
        if save_llama_slot(&mut llama_guard, llama_key_salt.as_ref(), active_slot_id) {
            resp_head.extend_from_slice(b"X-Shardio-Cache-Saved: 1\r\n");
        }
        resp_head.extend_from_slice(b"\r\n");
        let _ = client_stream.write_all(&resp_head);
        let _ = client_stream.write_all(&buffered_body);
        let _ = client_stream.flush();
        return;
    }

    resp_head.extend_from_slice(b"\r\n");
    if client_stream.write_all(&resp_head).is_err() {
        return;
    }
    let _ = client_stream.flush();

    let mut buf = [0u8; 8192];
    loop {
        match up_reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if client_stream.write_all(&buf[..n]).is_err() {
                    return;
                }
                let _ = client_stream.flush();
            }
            Err(_) => break,
        }
    }

    if need_llama_save {
        let _ = save_llama_slot(&mut llama_guard, llama_key_salt.as_ref(), active_slot_id);
    }
}

fn parse_upstream_url(raw: &str) -> Result<(String, String), String> {
    let stripped = raw
        .strip_prefix("http://")
        .ok_or_else(|| format!("--upstream must start with http:// (got {raw:?})"))?;
    let host_port = stripped.split('/').next().unwrap_or(stripped).trim();
    if host_port.is_empty() {
        return Err("empty upstream host".to_owned());
    }
    let addr = if host_port.contains(':') {
        host_port.to_owned()
    } else {
        format!("{host_port}:80")
    };
    Ok((addr, host_port.to_owned()))
}

pub(crate) fn run_proxy(args: &[String]) {
    let mut listen = "127.0.0.1:8080".to_owned();
    let mut upstream: Option<String> = None;
    let mut engine = ProxyEngine::Generic;
    let mut salt_from_bearer = false;
    let mut slot_save_path: Option<PathBuf> = None;
    let mut slot_id: u32 = 0;
    let mut num_slots: u32 = 1;
    let mut metrics_path = "/shardiokv/metrics".to_owned();
    let mut prefix_chars: usize = 2048;
    let mut min_prefix_chars: usize = 128;
    let mut model_id = "default".to_owned();
    let mut socket_path: Option<PathBuf> = None;
    let mut token_file: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--listen" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    listen = v.clone();
                }
            }
            "--upstream" => {
                i += 1;
                upstream = args.get(i).cloned();
            }
            "--engine" => {
                i += 1;
                match args.get(i).and_then(|s| ProxyEngine::parse(s)) {
                    Some(e) => engine = e,
                    None => {
                        eprintln!("unsupported --engine (expected generic|vllm|sglang|llamacpp)");
                        std::process::exit(2);
                    }
                }
            }
            "--salt-from-bearer" => salt_from_bearer = true,
            "--slot-save-path" => {
                i += 1;
                slot_save_path = args.get(i).map(PathBuf::from);
            }
            "--slot-id" => {
                i += 1;
                slot_id = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "--slots" => {
                i += 1;
                num_slots = args
                    .get(i)
                    .and_then(|s| s.parse::<u32>().ok())
                    .filter(|&v| v > 0)
                    .unwrap_or(1);
            }
            "--metrics-path" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    metrics_path = v.clone();
                }
            }
            "--prefix-chars" => {
                i += 1;
                prefix_chars = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(2048);
            }
            "--min-prefix-chars" => {
                i += 1;
                min_prefix_chars = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(128);
            }
            "--model-id" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    model_id = v.clone();
                }
            }
            "--socket" => {
                i += 1;
                socket_path = args.get(i).map(PathBuf::from);
            }
            "--token-file" => {
                i += 1;
                token_file = args.get(i).map(PathBuf::from);
            }
            "-h" | "--help" => {
                println!("{}", proxy_usage());
                return;
            }
            other => {
                eprintln!("unknown argument: {other}\n\n{}", proxy_usage());
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let Some(upstream_raw) = upstream else {
        eprintln!(
            "--upstream <http://host:port> is required\n\n{}",
            proxy_usage()
        );
        std::process::exit(2);
    };
    let (upstream_addr, upstream_host_header) =
        parse_upstream_url(&upstream_raw).unwrap_or_else(|e| {
            eprintln!("invalid --upstream: {e}");
            std::process::exit(2);
        });

    let resolved_socket = socket_path
        .or_else(|| env::var("SHARDIOKV_SOCKET").ok().map(PathBuf::from))
        .or_else(default_socket_path);
    let resolved_token = token_file
        .or_else(|| env::var("SHARDIOKV_TOKEN_FILE").ok().map(PathBuf::from))
        .or_else(default_token_path);

    let llama_state = if engine == ProxyEngine::LlamaCpp {
        let dir = slot_save_path
            .or_else(|| {
                env::var("SHARDIOKV_LLAMACPP_SLOT_DIR")
                    .ok()
                    .map(PathBuf::from)
            })
            .unwrap_or_else(|| {
                eprintln!("--slot-save-path <dir> is required for --engine llamacpp");
                std::process::exit(2);
            });
        let sock = resolved_socket.clone().unwrap_or_else(|| {
            eprintln!("--socket is required for --engine llamacpp");
            std::process::exit(2);
        });
        let tok = resolved_token.clone().unwrap_or_else(|| {
            eprintln!("--token-file is required for --engine llamacpp");
            std::process::exit(2);
        });
        let client = DaemonBlobClient::connect(&sock, &tok, &model_id).unwrap_or_else(|e| {
            eprintln!("shardiokv proxy: failed to connect to shardiokv daemon: {e}");
            std::process::exit(1);
        });
        let state = LlamaSlotState::new(client, dir, slot_id, num_slots);
        if let SlotInventory::OutOfRange { missing, available } = query_llama_slot_inventory(
            &upstream_addr,
            &upstream_host_header,
            &state.managed_slots(),
        ) {
            eprintln!(
                "shardiokv proxy: configured slot IDs {missing:?} exceed upstream llama-server slots {available:?}; refusing to start with aliased slots"
            );
            std::process::exit(2);
        }
        Some(Mutex::new(state))
    } else {
        None
    };

    let listener = TcpListener::bind(&listen).unwrap_or_else(|e| {
        eprintln!("shardiokv proxy: failed to bind {listen}: {e}");
        std::process::exit(1);
    });
    listener
        .set_nonblocking(true)
        .expect("set_nonblocking on proxy listener");

    let cfg = Arc::new(ProxyConfig {
        upstream_addr: upstream_addr.clone(),
        upstream_host_header,
        engine,
        salt_from_bearer,
        prefix_chars,
        min_prefix_chars,
        model_id,
        metrics_path,
        daemon_socket: resolved_socket,
        daemon_token: resolved_token,
        metrics: ProxyMetrics::new(),
        llama_state,
    });

    install_signal_handlers();
    eprintln!(
        "shardiokv proxy listening on http://{listen} -> http://{upstream_addr} (engine={}, salt_from_bearer={salt_from_bearer})",
        engine.as_str()
    );
    if engine == ProxyEngine::LlamaCpp && salt_from_bearer {
        eprintln!(
            "shardiokv proxy: note: ensure llama-server is started with --cache-ram 0 so its unsalted internal RAM prompt cache does not bypass per-tenant slot isolation"
        );
    }

    while !SHUTDOWN.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let cfg_clone = Arc::clone(&cfg);
                thread::spawn(move || handle_client(stream, cfg_clone));
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                eprintln!("shardiokv proxy accept error: {e}");
                thread::sleep(Duration::from_millis(100));
            }
        }
    }
    eprintln!("shardiokv proxy shutting down cleanly");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bearer_salt_is_deterministic_and_non_reversible() {
        let s1 = derive_bearer_salt("sk-tenant-alpha-secret");
        let s2 = derive_bearer_salt("sk-tenant-alpha-secret");
        let s3 = derive_bearer_salt("sk-tenant-beta-secret");
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);
        assert_eq!(s1.len(), 32);
        assert!(!s1.contains("alpha"));
    }

    #[test]
    fn resolve_salt_prefers_explicit_header_then_bearer() {
        let hdrs = vec![
            ("Authorization".into(), "Bearer sk-abc".into()),
            ("X-Shardio-Cache-Salt".into(), "tenant-explicit".into()),
        ];
        assert_eq!(
            resolve_request_salt(&hdrs, true).as_deref(),
            Some("tenant-explicit")
        );

        let hdrs2 = vec![("Authorization".into(), "Bearer sk-abc".into())];
        assert_eq!(resolve_request_salt(&hdrs2, false), None);
        assert_eq!(
            resolve_request_salt(&hdrs2, true),
            Some(derive_bearer_salt("sk-abc"))
        );
    }

    #[test]
    fn extracts_multiturn_and_long_single_turn_prefixes() {
        let doc = "A".repeat(3000);
        let req1 = json!({
            "messages": [
                {"role": "system", "content": doc},
                {"role": "user", "content": "Question 1?"}
            ]
        });
        let req2 = json!({
            "messages": [
                {"role": "system", "content": doc},
                {"role": "user", "content": "Question 2?"}
            ]
        });
        let p1 = extract_cacheable_prefix(&req1, &[], 2048, 128).unwrap();
        let p2 = extract_cacheable_prefix(&req2, &[], 2048, 128).unwrap();
        assert_eq!(p1, p2);

        // Single-turn sharing first 2048 chars with different question at end
        let s1 = json!({
            "messages": [{"role": "user", "content": format!("{doc} Question 1?")}]
        });
        let s2 = json!({
            "messages": [{"role": "user", "content": format!("{doc} Question 2?")}]
        });
        let sp1 = extract_cacheable_prefix(&s1, &[], 2048, 128).unwrap();
        let sp2 = extract_cacheable_prefix(&s2, &[], 2048, 128).unwrap();
        assert_eq!(sp1, sp2);
    }

    #[test]
    fn erase_llama_slot_posts_expected_path_and_reports_errors() {
        let spawn_one_shot = |status_line: &'static str, body: &'static str| {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
            let addr = listener.local_addr().unwrap().to_string();
            let (tx, rx) = std::sync::mpsc::channel::<String>();
            let handle = thread::spawn(move || {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).unwrap_or(0);
                let _ = tx.send(String::from_utf8_lossy(&buf[..n]).into_owned());
                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            });
            (addr, rx, handle)
        };

        let (ok_addr, ok_rx, ok_h) = spawn_one_shot("200 OK", r#"{"id_slot":2,"n_erased":512}"#);
        assert!(erase_llama_slot(&ok_addr, &ok_addr, 2).is_ok());
        let ok_req = ok_rx.recv().unwrap();
        assert!(
            ok_req.starts_with("POST /slots/2?action=erase HTTP/1.1\r\n"),
            "unexpected erase request: {ok_req:?}"
        );
        ok_h.join().unwrap();

        let (err_addr, err_rx, err_h) =
            spawn_one_shot("500 Internal Server Error", r#"{"error":"busy"}"#);
        let err = erase_llama_slot(&err_addr, &err_addr, 0).unwrap_err();
        assert!(err.contains("500"), "unexpected error message: {err}");
        let err_req = err_rx.recv().unwrap();
        assert!(err_req.starts_with("POST /slots/0?action=erase HTTP/1.1\r\n"));
        err_h.join().unwrap();
    }

    #[test]
    fn route_matching_and_bom_json_parsing_cover_llama_aliases() {
        for route in [
            "/v1/chat/completions",
            "/v1/chat/completions/",
            "/v1/completions",
            "/completions",
            "/completion",
            "/chat/completions",
        ] {
            assert!(
                is_completion_endpoint(route),
                "expected completion: {route}"
            );
            assert!(
                is_llama_slot_route(route),
                "expected llama slot route: {route}"
            );
        }
        for route in [
            "/responses",
            "/v1/responses",
            "/v1/responses/",
            "/v1/messages",
            "/messages",
            "/infill",
        ] {
            assert!(!is_completion_endpoint(route));
            assert!(
                is_llama_slot_route(route),
                "expected llama slot route: {route}"
            );
        }
        assert!(is_llama_slots_control_route("/slots"));
        assert!(is_llama_slots_control_route("/slots/0?action=erase"));
        assert!(!is_llama_slots_control_route("/slots-info"));

        let mut bom_json = vec![0xEF, 0xBB, 0xBF];
        bom_json.extend_from_slice(br#"{"prompt":"hello"}"#);
        let parsed = parse_json_body(&bom_json).expect("BOM JSON must parse");
        assert_eq!(parsed["prompt"], "hello");
        assert!(parse_json_body(b"").is_none());
        assert!(parse_json_body(b"--boundary\r\nContent-Disposition: form-data").is_none());
    }

    #[test]
    fn slot_inventory_parses_v120_n_prompt_tokens_unknown_and_out_of_range() {
        // llama-server v1.2.0 reports `n_prompt_tokens`.
        let v120_occupied = json!([{ "id": 0, "n_prompt_tokens": 512, "is_processing": false }]);
        assert_eq!(
            parse_llama_slot_inventory(&v120_occupied, &[0]),
            SlotInventory::Valid(HashMap::from([(0, SlotOccupancy::Occupied)]))
        );

        let v120_empty = json!([{ "id": 0, "n_prompt_tokens": 0, "is_processing": false }]);
        assert_eq!(
            parse_llama_slot_inventory(&v120_empty, &[0]),
            SlotInventory::Valid(HashMap::from([(0, SlotOccupancy::Empty)]))
        );

        // Legacy n_past / next_token[0].n_past remain supported.
        let legacy = json!([{ "id": 0, "next_token": [{ "n_past": 128 }] }]);
        assert_eq!(
            parse_llama_slot_inventory(&legacy, &[0]),
            SlotInventory::Valid(HashMap::from([(0, SlotOccupancy::Occupied)]))
        );

        // Unrecognized slot schema must classify as Unknown, never Empty.
        let unknown_schema = json!([{ "id": 0, "state": "idle" }]);
        assert_eq!(
            parse_llama_slot_inventory(&unknown_schema, &[0]),
            SlotInventory::Valid(HashMap::from([(0, SlotOccupancy::Unknown)]))
        );

        // Empty `/slots` array means every configured slot is absent -> OutOfRange, never Unknown.
        assert_eq!(
            parse_llama_slot_inventory(&json!([]), &[0]),
            SlotInventory::OutOfRange {
                missing: vec![0],
                available: vec![],
            }
        );

        // Non-empty `/slots` array with unrecognized objects -> Unknown.
        assert_eq!(
            parse_llama_slot_inventory(&json!([{ "foo": "bar" }]), &[0]),
            SlotInventory::Unknown
        );

        // Managed slot 1 missing from 1-slot upstream must report OutOfRange.
        assert_eq!(
            parse_llama_slot_inventory(&v120_empty, &[0, 1]),
            SlotInventory::OutOfRange {
                missing: vec![1],
                available: vec![0],
            }
        );
    }
}
