//! Unified `shardiokv` CLI: `run`, `proxy`, `serve`, `status`, `purge`, `doctor`,
//! `calibrate`, and `version`.
//!
//! Invoking `shardiokv` directly with daemon flags (e.g. `--socket ...`) or via
//! the `shardiokv-daemon` compatibility wrapper automatically dispatches to `serve`.

mod cli_doctor;
mod cli_proxy;
mod cli_run;

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};
use shardiokv_core::{CodecId, PROTOCOL_VERSION, RetentionMode};
use shardiokv_daemon::arena::{
    DEFAULT_MEMORY_ONLY_MAX_TTL_SECS, MAX_MAX_TTL_SECS, MIN_MAX_TTL_SECS,
};
use shardiokv_daemon::{DaemonConfig, PeerTlsConfig, ShardioKvServer};

pub(crate) static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_shutdown_signal(_sig: libc::c_int) {
    SHUTDOWN.store(true, Ordering::Release);
}

pub(crate) fn install_signal_handlers() {
    #[cfg(unix)]
    unsafe {
        let handler = handle_shutdown_signal as *const () as libc::sighandler_t;
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
}

fn top_usage() -> &'static str {
    "Shardio KV — engine-independent external KV-cache daemon and CLI\n\
     \n\
     Usage: shardiokv <COMMAND> [OPTIONS]\n\
     \n\
     Commands:\n\
       run          Launch an engine with a managed daemon and auto-injected KV flags\n\
       proxy        Streaming reverse proxy with Bearer cache_salt & transparent llama.cpp slots\n\
       serve        Start the KV-cache daemon over a local Unix domain socket\n\
       status       Query live memory, compression, and hit metrics from a running daemon\n\
       purge        Synchronously evict cached KV chunks (--all, --salt, or --model-digest)\n\
       doctor       Check daemon health, CUDA runtime (dlopen), engines, and Python connectors\n\
       calibrate    Run KVTC per-layer calibration (delegates to shardiokv_calibrate)\n\
       version      Print version and exit\n\
       help         Print help message\n\
     \n\
     Run `shardiokv <COMMAND> --help` for command-specific options."
}

fn serve_usage() -> &'static str {
    "Usage: shardiokv serve [OPTIONS]\n\
     \n\
     Options:\n\
       --socket <path>               Unix domain socket path (default: $XDG_RUNTIME_DIR/shardiokv/shardiokv.sock)\n\
       --token-file <path>           0600 file containing launch auth token (default: ~/.local/state/shardiokv/launch.token)\n\
       --l1-mib <N>                  L1 DRAM capacity in MiB (default: 1024)\n\
       --per-salt-mib <N>            Synchronous per-salt quota cap in MiB\n\
       --l2-dir <path>               Optional L2 NVMe spillover directory (0700/0600)\n\
       --l2-max-mib <N>              Optional cap on L2 NVMe directory usage in MiB\n\
       --l2-durable                  Persist L2 .skv files and atomic manifest across daemon restarts\n\
       --peer-listen <ip:port>       Optional TCP address to serve compressed chunks to peer daemons\n\
       --peer <host:port>            Peer daemon TCP address (repeatable)\n\
       --peer-token-file <path>      Optional 0600 cluster token file for peer TCP auth (defaults to --token-file)\n\
       --peer-timeout-ms <N>         Per-RPC peer TCP timeout in milliseconds (default: 2000)\n\
       --no-peer-promote             Do not copy remote peer hits into local L1/L2\n\
       --peer-tls-cert <path>        PEM certificate chain for peer TLS/mTLS\n\
       --peer-tls-key <path>         PEM private key for peer TLS/mTLS (0600/0400, not symlink)\n\
       --peer-tls-ca <path>          PEM CA bundle verifying peer certs (enables mTLS on --peer-listen)\n\
       --peer-tls-server-name <name> Optional TLS SNI / server name override for outbound --peer\n\
       --codec <name>                passthrough | fp8 | turboquant35 | turboquant25 | kvtc (default: turboquant35)\n\
       --kvtc-calib <path>           Path to .skvcalib file (required for --codec kvtc)\n\
       --kvtc-device <mode>          auto | cpu | cuda (default: auto)\n\
       --head-dim <N>                Default KV head dimension (default: 128)\n\
       --n-kv-heads <N>              Default KV head count (default: 8)\n\
       --slot-bytes <N>              Default pool slot stride in bytes (default: 16384)\n\
       --retention <mode>            standard | memory-only | zero (default: standard)\n\
       --max-ttl-secs <N>            Maximum chunk lifetime in seconds (60..=3600; default 1800 under memory-only)\n\
       --allow-swap                  Allow memory-only mode when host swap is active and mlockall fails (dev/test only)\n\
       -h, --help                    Print this help message and exit"
}

fn status_usage() -> &'static str {
    "Usage: shardiokv status [OPTIONS]\n\
     \n\
     Options:\n\
       --socket <path>               Daemon Unix domain socket (default: $XDG_RUNTIME_DIR/shardiokv/shardiokv.sock)\n\
       --token-file <path>           0600 launch token file (default: ~/.local/state/shardiokv/launch.token)\n\
       --json                        Output raw JSON metrics\n\
       -h, --help                    Print this help message and exit"
}

fn purge_usage() -> &'static str {
    "Usage: shardiokv purge (--all | --salt <text> | --model-digest <hex>) [OPTIONS]\n\
     \n\
     Options:\n\
       --all                         Purge all cached KV chunks\n\
       --salt <text>                 Purge all chunks belonging to UTF-8 cache_salt <text>\n\
       --model-digest <hex>          Purge all chunks matching 64-hex-char model digest\n\
       --propagate                   Also propagate purge synchronously to all configured peer daemons\n\
       --socket <path>               Daemon Unix domain socket (default: $XDG_RUNTIME_DIR/shardiokv/shardiokv.sock)\n\
       --token-file <path>           0600 launch token file (default: ~/.local/state/shardiokv/launch.token)\n\
       --json                        Output raw JSON response\n\
       -h, --help                    Print this help message and exit"
}

pub(crate) fn default_socket_path() -> Option<PathBuf> {
    if let Ok(rt) = env::var("XDG_RUNTIME_DIR")
        && !rt.is_empty()
    {
        return Some(PathBuf::from(rt).join("shardiokv").join("shardiokv.sock"));
    }
    #[cfg(unix)]
    {
        let uid = unsafe { libc::geteuid() };
        Some(PathBuf::from(format!(
            "/tmp/shardiokv-{uid}/shardiokv.sock"
        )))
    }
    #[cfg(not(unix))]
    None
}

pub(crate) fn default_token_path() -> Option<PathBuf> {
    if let Ok(state) = env::var("XDG_STATE_HOME")
        && !state.is_empty()
    {
        return Some(PathBuf::from(state).join("shardiokv").join("launch.token"));
    }
    env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".local/state/shardiokv/launch.token"))
}

pub(crate) fn ensure_owner_dir(dir: &Path) -> Result<(), String> {
    if !dir.exists() {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    }
    Ok(())
}

pub(crate) fn read_strict_token_file(
    path: &Path,
    require_peer_entropy: bool,
) -> Result<String, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("failed to stat token file {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(format!(
            "token file {} must be a regular file (not a symlink)",
            path.display()
        ));
    }
    let mode = meta.permissions().mode() & 0o777;
    if (mode & 0o077) != 0 {
        return Err(format!(
            "token file {} has unsafe permissions {:04o}; expected owner-only (0600 or 0400)",
            path.display(),
            mode
        ));
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read token file {}: {e}", path.display()))?;
    let tok = raw.trim().to_string();
    if tok.is_empty() {
        return Err(format!("token file {} is empty", path.display()));
    }
    if require_peer_entropy {
        shardiokv_daemon::peer::validate_peer_token(&tok)?;
    }
    Ok(tok)
}

pub(crate) fn generate_default_token(path: &Path) -> Result<String, String> {
    if let Some(parent) = path.parent() {
        ensure_owner_dir(parent)?;
    }
    let mut raw = [0u8; 32];
    let mut urandom =
        fs::File::open("/dev/urandom").map_err(|e| format!("open /dev/urandom: {e}"))?;
    urandom
        .read_exact(&mut raw)
        .map_err(|e| format!("read /dev/urandom: {e}"))?;
    let mut hex = String::with_capacity(64);
    for b in raw {
        hex.push_str(&format!("{b:02x}"));
    }
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| format!("create token file {}: {e}", path.display()))?;
    file.write_all(format!("{hex}\n").as_bytes())
        .map_err(|e| format!("write token file {}: {e}", path.display()))?;
    file.sync_all()
        .map_err(|e| format!("sync token file {}: {e}", path.display()))?;
    Ok(hex)
}

pub(crate) fn rpc_roundtrip(stream: &mut UnixStream, req: &Value) -> Result<Value, String> {
    let payload = serde_json::to_vec(req).map_err(|e| format!("serialize request: {e}"))?;
    let len = u32::try_from(payload.len()).map_err(|_| "request exceeds u32 frame".to_string())?;
    stream
        .write_all(&len.to_le_bytes())
        .and_then(|()| stream.write_all(&payload))
        .and_then(|()| stream.flush())
        .map_err(|e| format!("write UDS frame: {e}"))?;

    let mut hdr = [0u8; 4];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("read UDS response header: {e}"))?;
    let resp_len = u32::from_le_bytes(hdr) as usize;
    if resp_len == 0 || resp_len > 4 * 1024 * 1024 {
        return Err(format!("invalid response frame size: {resp_len}"));
    }
    let mut buf = vec![0u8; resp_len];
    stream
        .read_exact(&mut buf)
        .map_err(|e| format!("read UDS response body: {e}"))?;
    let resp: Value =
        serde_json::from_slice(&buf).map_err(|e| format!("decode JSON response: {e}"))?;
    if resp.get("status").and_then(Value::as_str) == Some("error") {
        let code = resp
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let msg = resp
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("daemon error");
        return Err(format!("daemon error [{code}]: {msg}"));
    }
    Ok(resp)
}

pub(crate) fn connect_authenticated(
    socket_path: &Path,
    token_file: &Path,
) -> Result<(UnixStream, Value), String> {
    let token_hex = fs::read_to_string(token_file)
        .map_err(|e| format!("failed to read token file {}: {e}", token_file.display()))?
        .trim()
        .to_string();
    let mut stream = UnixStream::connect(socket_path)
        .map_err(|e| format!("failed to connect to {}: {e}", socket_path.display()))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let zero_digest = [0u8; 32];
    let hello = json!({
        "op": "hello",
        "protocol_version": PROTOCOL_VERSION,
        "launch_token_hex": token_hex,
        "engine_id": "shardiokv-cli",
        "layout": {
            "engine_kind": "cli",
            "dtype": "bf16",
            "layout_tag": "CLI",
            "tp_size": 1,
            "kv_rank": 0,
            "head_dim": 128,
            "n_kv_heads": 8,
        },
        "preferred_codec": "Passthrough",
        "calib_digest": zero_digest,
    });
    let ack = rpc_roundtrip(&mut stream, &hello)?;
    Ok((stream, ack))
}

fn fmt_mib(bytes: u64) -> String {
    format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

fn run_status(args: &[String]) {
    let mut socket_path: Option<PathBuf> = None;
    let mut token_file: Option<PathBuf> = None;
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--socket" => {
                i += 1;
                socket_path = args.get(i).map(PathBuf::from);
            }
            "--token-file" => {
                i += 1;
                token_file = args.get(i).map(PathBuf::from);
            }
            "--json" => as_json = true,
            "-h" | "--help" => {
                println!("{}", status_usage());
                return;
            }
            other => {
                eprintln!("unknown argument: {other}\n{}", status_usage());
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let socket_path = socket_path.or_else(default_socket_path).unwrap_or_else(|| {
        eprintln!("--socket is required");
        std::process::exit(2);
    });
    let token_file = token_file.or_else(default_token_path).unwrap_or_else(|| {
        eprintln!("--token-file is required");
        std::process::exit(2);
    });

    let (mut stream, ack) = connect_authenticated(&socket_path, &token_file).unwrap_or_else(|e| {
        eprintln!("shardiokv status: {e}");
        std::process::exit(1);
    });
    let metrics = rpc_roundtrip(&mut stream, &json!({ "op": "metrics" })).unwrap_or_else(|e| {
        eprintln!("shardiokv status: {e}");
        std::process::exit(1);
    });

    if as_json {
        let out = json!({
            "socket": socket_path.display().to_string(),
            "active_codec": ack.get("active_codec").cloned().unwrap_or(Value::Null),
            "l2_enabled": ack.get("l2_enabled").cloned().unwrap_or(Value::Null),
            "l2_durable": ack.get("l2_durable").cloned().unwrap_or(Value::Bool(false)),
            "metrics": metrics,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
        return;
    }

    let codec = ack
        .get("active_codec")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let l2_durable = ack
        .get("l2_durable")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let l1_used = metrics
        .get("l1_used_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let l1_cap = metrics
        .get("l1_capacity_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let l2_used = metrics
        .get("l2_used_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let l2_recovered = metrics
        .get("l2_durable_recovered_chunks")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let peer_count = metrics
        .get("peers_configured")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let peer_hits = metrics
        .get("peer_hits")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let peer_misses = metrics
        .get("peer_misses")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let peer_rx = metrics
        .get("peer_bytes_received")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let peer_errs = metrics
        .get("peer_errors")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let raw = metrics
        .get("raw_bytes_stored")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let comp = metrics
        .get("compressed_bytes_stored")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let ratio = if comp > 0 {
        format!("{:.2}x", raw as f64 / comp as f64)
    } else {
        "-".into()
    };
    let hits = metrics
        .get("lookup_hits")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let misses = metrics
        .get("lookup_misses")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let evictions = metrics
        .get("evictions_total")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let rejects = metrics
        .get("quota_rejections_total")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let enc_us = metrics
        .get("encode_p50_us")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let dec_us = metrics
        .get("decode_p50_us")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let rss_bytes = metrics
        .get("process_rss_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let l2_spills = metrics
        .get("l2_spills_total")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let l2_reads = metrics
        .get("l2_reads_total")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    println!("Shardio KV ({})", socket_path.display());
    println!("  Codec        {codec}");
    println!("  L1 DRAM      {} / {}", fmt_mib(l1_used), fmt_mib(l1_cap));
    if rss_bytes > 0 {
        println!("  Process RSS  {}", fmt_mib(rss_bytes));
    }
    if l2_durable {
        println!(
            "  L2 Disk      {} (durable, recovered {l2_recovered} chunks, {l2_spills} spills / {l2_reads} reads)",
            fmt_mib(l2_used)
        );
    } else {
        println!(
            "  L2 Disk      {} ({l2_spills} spills / {l2_reads} reads)",
            fmt_mib(l2_used)
        );
    }
    println!(
        "  Stored       {} raw -> {} compressed ({ratio})",
        fmt_mib(raw),
        fmt_mib(comp)
    );
    println!("  Lookups      {hits} hits / {misses} misses");
    if peer_count > 0 {
        println!(
            "  Peer Pool    {peer_count} peers ({peer_hits} hits / {peer_misses} misses, {} rx, {peer_errs} errors)",
            fmt_mib(peer_rx)
        );
    }
    println!("  Evictions    {evictions} (quota rejections: {rejects})");
    println!(
        "  Latency p50  encode {:.2} ms, decode {:.2} ms",
        enc_us as f64 / 1000.0,
        dec_us as f64 / 1000.0
    );
}

fn parse_digest32_hex(hex: &str) -> Result<[u8; 32], String> {
    if hex.len() != 64 {
        return Err(format!(
            "expected 64 hex chars for model digest, got {}",
            hex.len()
        ));
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let s = std::str::from_utf8(chunk).map_err(|_| "non-UTF-8 hex".to_string())?;
        out[idx] = u8::from_str_radix(s, 16).map_err(|_| format!("invalid hex byte: {s}"))?;
    }
    Ok(out)
}

fn run_purge(args: &[String]) {
    let mut socket_path: Option<PathBuf> = None;
    let mut token_file: Option<PathBuf> = None;
    let mut scope: Option<Value> = None;
    let mut propagate = false;
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--socket" => {
                i += 1;
                socket_path = args.get(i).map(PathBuf::from);
            }
            "--token-file" => {
                i += 1;
                token_file = args.get(i).map(PathBuf::from);
            }
            "--all" => scope = Some(Value::String("all".into())),
            "--salt" => {
                i += 1;
                let Some(salt) = args.get(i) else {
                    eprintln!("--salt requires a value");
                    std::process::exit(2);
                };
                scope = Some(json!({ "salt": salt.as_bytes() }));
            }
            "--model-digest" => {
                i += 1;
                let Some(hex) = args.get(i) else {
                    eprintln!("--model-digest requires a 64-hex digest");
                    std::process::exit(2);
                };
                let digest = parse_digest32_hex(hex).unwrap_or_else(|e| {
                    eprintln!("invalid --model-digest: {e}");
                    std::process::exit(2);
                });
                scope = Some(json!({ "model": digest }));
            }
            "--propagate" => propagate = true,
            "--json" => as_json = true,
            "-h" | "--help" => {
                println!("{}", purge_usage());
                return;
            }
            other => {
                eprintln!("unknown argument: {other}\n{}", purge_usage());
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let Some(scope) = scope else {
        eprintln!(
            "one of --all, --salt, or --model-digest is required\n{}",
            purge_usage()
        );
        std::process::exit(2);
    };
    let socket_path = socket_path.or_else(default_socket_path).unwrap_or_else(|| {
        eprintln!("--socket is required");
        std::process::exit(2);
    });
    let token_file = token_file.or_else(default_token_path).unwrap_or_else(|| {
        eprintln!("--token-file is required");
        std::process::exit(2);
    });

    let (mut stream, _ack) = connect_authenticated(&socket_path, &token_file).unwrap_or_else(|e| {
        eprintln!("shardiokv purge: {e}");
        std::process::exit(1);
    });
    let resp = rpc_roundtrip(
        &mut stream,
        &json!({ "op": "purge", "scope": scope, "propagate": propagate }),
    )
    .unwrap_or_else(|e| {
        eprintln!("shardiokv purge: {e}");
        std::process::exit(1);
    });

    let failed_peers: Vec<&str> = resp
        .get("failed_peers")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if as_json {
        println!("{}", serde_json::to_string_pretty(&resp).unwrap());
        if !failed_peers.is_empty() {
            std::process::exit(1);
        }
        return;
    }
    let chunks = resp
        .get("chunks_removed")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let freed = resp.get("bytes_freed").and_then(Value::as_u64).unwrap_or(0);
    println!("Purged {chunks} chunks ({} freed)", fmt_mib(freed));
    if !failed_peers.is_empty() {
        eprintln!(
            "shardiokv purge: warning: purge propagation failed on {} peer(s): {}",
            failed_peers.len(),
            failed_peers.join(", ")
        );
        std::process::exit(1);
    }
}

fn run_calibrate(args: &[String]) {
    // 1. Prefer an explicit SHARDIOKV_PYTHON interpreter if set.
    if let Ok(py) = env::var("SHARDIOKV_PYTHON")
        && !py.is_empty()
    {
        let status = Command::new(&py)
            .args(["-m", "shardiokv_calibrate"])
            .args(args)
            .status();
        match status {
            Ok(st) => std::process::exit(st.code().unwrap_or(1)),
            Err(e) => {
                eprintln!("failed to run {py} -m shardiokv_calibrate: {e}");
                std::process::exit(1);
            }
        }
    }

    // 2. Try `shardiokv-calibrate` on PATH (installed by the Python wheel).
    if let Ok(st) = Command::new("shardiokv-calibrate").args(args).status() {
        std::process::exit(st.code().unwrap_or(1));
    }

    // 3. Fall back to `python3 -m shardiokv_calibrate`.
    if let Ok(st) = Command::new("python3")
        .args(["-m", "shardiokv_calibrate"])
        .args(args)
        .status()
        && (st.success() || st.code() == Some(2))
    {
        std::process::exit(st.code().unwrap_or(0));
    }

    eprintln!(
        "shardiokv calibrate requires the Python calibrator package.\n\
         Install it into your Python environment:\n\
         \n  pip install \"shardiokv[calibrate]\"\n\
         \nOr set SHARDIOKV_PYTHON=/path/to/venv/bin/python."
    );
    std::process::exit(1);
}

fn run_serve(args: &[String]) {
    let mut socket_path: Option<PathBuf> = None;
    let mut token_file: Option<PathBuf> = None;
    let mut l1_mib: u64 = 1024;
    let mut per_salt_mib: Option<u64> = None;
    let mut l2_dir: Option<PathBuf> = None;
    let mut l2_max_mib: Option<u64> = None;
    let mut l2_durable = false;
    let mut peer_listen: Option<String> = None;
    let mut peers: Vec<String> = Vec::new();
    let mut peer_token_file: Option<PathBuf> = None;
    let mut peer_timeout_ms: u64 = 2000;
    let mut peer_promote = true;
    let mut peer_tls = PeerTlsConfig::default();
    let mut kvtc_calib_path: Option<PathBuf> = None;
    let mut kvtc_use_gpu = true;
    let mut codec = CodecId::TurboQuant35;
    let mut head_dim: usize = 128;
    let mut n_kv_heads: usize = 8;
    let mut slot_bytes: usize = 16 * 1024;
    let mut retention = RetentionMode::Standard;
    let mut sparse_ram_mib: u64 = 0;
    let mut max_ttl_secs: Option<u64> = None;
    let mut allow_swap = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--socket" => {
                i += 1;
                socket_path = args.get(i).map(PathBuf::from);
            }
            "--token-file" => {
                i += 1;
                token_file = args.get(i).map(PathBuf::from);
            }
            "--l1-mib" => {
                i += 1;
                l1_mib = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1024);
            }
            "--per-salt-mib" => {
                i += 1;
                per_salt_mib = args.get(i).and_then(|s| s.parse().ok());
            }
            "--l2-dir" => {
                i += 1;
                l2_dir = args.get(i).map(PathBuf::from);
            }
            "--l2-max-mib" => {
                i += 1;
                l2_max_mib = args.get(i).and_then(|s| s.parse().ok());
            }
            "--l2-durable" => l2_durable = true,
            "--sparse-ram-mib" => {
                i += 1;
                let Some(raw) = args.get(i) else {
                    eprintln!("--sparse-ram-mib requires a non-negative integer MiB value");
                    std::process::exit(2);
                };
                let parsed: u64 = raw.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --sparse-ram-mib value {raw:?}");
                    std::process::exit(2);
                });
                if parsed.checked_mul(1024 * 1024).is_none() {
                    eprintln!("--sparse-ram-mib value {parsed} overflows bytes");
                    std::process::exit(2);
                }
                sparse_ram_mib = parsed;
            }
            "--peer-listen" => {
                i += 1;
                peer_listen = args.get(i).cloned();
            }
            "--peer" => {
                i += 1;
                if let Some(addr) = args.get(i) {
                    peers.push(addr.clone());
                }
            }
            "--peer-token-file" => {
                i += 1;
                peer_token_file = args.get(i).map(PathBuf::from);
            }
            "--peer-timeout-ms" => {
                i += 1;
                peer_timeout_ms = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(2000);
            }
            "--no-peer-promote" => peer_promote = false,
            "--peer-tls-cert" => {
                i += 1;
                peer_tls.cert_path = Some(PathBuf::from(args.get(i).unwrap_or_else(|| {
                    eprintln!("--peer-tls-cert requires a path");
                    std::process::exit(2);
                })));
            }
            "--peer-tls-key" => {
                i += 1;
                peer_tls.key_path = Some(PathBuf::from(args.get(i).unwrap_or_else(|| {
                    eprintln!("--peer-tls-key requires a path");
                    std::process::exit(2);
                })));
            }
            "--peer-tls-ca" => {
                i += 1;
                peer_tls.ca_path = Some(PathBuf::from(args.get(i).unwrap_or_else(|| {
                    eprintln!("--peer-tls-ca requires a path");
                    std::process::exit(2);
                })));
            }
            "--peer-tls-server-name" => {
                i += 1;
                peer_tls.server_name = Some(
                    args.get(i)
                        .unwrap_or_else(|| {
                            eprintln!("--peer-tls-server-name requires a value");
                            std::process::exit(2);
                        })
                        .clone(),
                );
            }
            "--kvtc-calib" => {
                i += 1;
                kvtc_calib_path = args.get(i).map(PathBuf::from);
            }
            "--kvtc-device" => {
                i += 1;
                kvtc_use_gpu = match args.get(i).map(String::as_str) {
                    Some("cpu") => false,
                    Some("auto" | "cuda") => true,
                    other => {
                        eprintln!("unsupported --kvtc-device: {other:?} (expected auto|cpu|cuda)");
                        std::process::exit(2);
                    }
                };
            }
            "--codec" => {
                i += 1;
                codec = match args.get(i).map(String::as_str) {
                    Some("passthrough") => CodecId::Passthrough,
                    Some("fp8" | "fp8_e4m3" | "fp8e4m3") => CodecId::Fp8E4m3,
                    Some("turboquant35") => CodecId::TurboQuant35,
                    Some("turboquant25") => CodecId::TurboQuant25,
                    Some("kvtc") => CodecId::KvtcPerLayer,
                    other => {
                        eprintln!("unsupported --codec: {other:?}");
                        std::process::exit(2);
                    }
                };
            }
            "--head-dim" => {
                i += 1;
                head_dim = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(128);
            }
            "--n-kv-heads" => {
                i += 1;
                n_kv_heads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(8);
            }
            "--slot-bytes" => {
                i += 1;
                slot_bytes = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(16384);
            }
            "--retention" => {
                i += 1;
                retention = match args.get(i).map(String::as_str) {
                    Some("standard") => RetentionMode::Standard,
                    Some("memory-only" | "memory_only") => RetentionMode::MemoryOnly,
                    Some("zero") => RetentionMode::Zero,
                    other => {
                        eprintln!(
                            "unsupported --retention: {other:?} (expected standard|memory-only|zero)"
                        );
                        std::process::exit(2);
                    }
                };
            }
            "--max-ttl-secs" => {
                i += 1;
                let parsed: u64 = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| {
                        eprintln!(
                            "--max-ttl-secs requires an integer in {MIN_MAX_TTL_SECS}..={MAX_MAX_TTL_SECS}"
                        );
                        std::process::exit(2);
                    });
                if !(MIN_MAX_TTL_SECS..=MAX_MAX_TTL_SECS).contains(&parsed) {
                    eprintln!(
                        "--max-ttl-secs {parsed} out of range (expected {MIN_MAX_TTL_SECS}..={MAX_MAX_TTL_SECS})"
                    );
                    std::process::exit(2);
                }
                max_ttl_secs = Some(parsed);
            }
            "--allow-swap" => allow_swap = true,
            "-V" | "--version" => {
                println!("shardiokv {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "-h" | "--help" => {
                println!("{}", serve_usage());
                return;
            }
            other => {
                eprintln!("unknown argument: {other}\n{}", serve_usage());
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let socket_path = socket_path.or_else(default_socket_path).unwrap_or_else(|| {
        eprintln!("--socket is required\n{}", serve_usage());
        std::process::exit(2);
    });
    if let Some(parent) = socket_path.parent()
        && let Err(e) = ensure_owner_dir(parent)
    {
        eprintln!("{e}");
        std::process::exit(1);
    }

    let (token_path, auto_create_token) = match token_file {
        Some(explicit) => (explicit, false),
        None => match default_token_path() {
            Some(def) => (def, true),
            None => {
                eprintln!("--token-file is required\n{}", serve_usage());
                std::process::exit(2);
            }
        },
    };
    let peer_enabled = peer_listen.is_some() || !peers.is_empty();
    let launch_token_hex = if auto_create_token && !token_path.exists() {
        generate_default_token(&token_path).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    } else if peer_enabled && peer_token_file.is_none() {
        read_strict_token_file(&token_path, true).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    } else {
        fs::read_to_string(&token_path)
            .unwrap_or_else(|e| {
                eprintln!("failed to read token file {}: {e}", token_path.display());
                std::process::exit(1);
            })
            .trim()
            .to_string()
    };

    let peer_token_hex = peer_token_file.map(|p| {
        read_strict_token_file(&p, true).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    });

    if allow_swap && retention != RetentionMode::MemoryOnly {
        eprintln!("--allow-swap is only valid with --retention memory-only");
        std::process::exit(2);
    }
    let effective_max_ttl = match (retention, max_ttl_secs) {
        (RetentionMode::MemoryOnly, None) => {
            Some(Duration::from_secs(DEFAULT_MEMORY_ONLY_MAX_TTL_SECS))
        }
        (_, Some(s)) => Some(Duration::from_secs(s)),
        (_, None) => None,
    };

    let cfg = DaemonConfig {
        socket_path: socket_path.clone(),
        launch_token_hex,
        l1_capacity_bytes: l1_mib * 1024 * 1024,
        per_salt_quota_bytes: per_salt_mib.map(|m| m * 1024 * 1024),
        l2_dir,
        l2_max_bytes: l2_max_mib.map(|m| m * 1024 * 1024),
        l2_durable,
        sparse_ram_tier_bytes: sparse_ram_mib.checked_mul(1024 * 1024).unwrap_or_else(|| {
            eprintln!("--sparse-ram-mib value {sparse_ram_mib} overflows bytes");
            std::process::exit(2);
        }),
        retention,
        max_ttl: effective_max_ttl,
        allow_swap,
        codec,
        head_dim,
        n_kv_heads,
        slot_bytes,
        kvtc_calib_path,
        kvtc_use_gpu,
        peer_listen,
        peers,
        peer_token_hex,
        peer_timeout_ms,
        peer_promote,
        peer_tls: if peer_tls.is_empty() {
            None
        } else {
            Some(peer_tls.clone())
        },
    };

    install_signal_handlers();

    let mut server = ShardioKvServer::start(cfg).unwrap_or_else(|e| {
        eprintln!("failed to start shardiokv: {e}");
        std::process::exit(1);
    });
    if let Some(paddr) = server.peer_addr() {
        let peer_transport = if peer_tls.cert_path.is_some() && peer_tls.ca_path.is_some() {
            "peer mTLS"
        } else if peer_tls.cert_path.is_some() {
            "peer TLS"
        } else {
            "peer TCP"
        };
        eprintln!(
            "shardiokv {} listening on {} ({peer_transport}: {paddr}, token: {})",
            env!("CARGO_PKG_VERSION"),
            socket_path.display(),
            token_path.display()
        );
    } else {
        eprintln!(
            "shardiokv {} listening on {} (token: {})",
            env!("CARGO_PKG_VERSION"),
            socket_path.display(),
            token_path.display()
        );
    }

    while !SHUTDOWN.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(100));
    }
    eprintln!("shardiokv shutting down cleanly");
    server.stop();
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(first) = args.first().map(String::as_str) else {
        println!("{}", top_usage());
        return;
    };

    match first {
        "-V" | "--version" | "version" => {
            println!("shardiokv {}", env!("CARGO_PKG_VERSION"));
        }
        "-h" | "--help" | "help" => {
            println!("{}", top_usage());
        }
        "run" => cli_run::run_wrapper(&args[1..]),
        "proxy" => cli_proxy::run_proxy(&args[1..]),
        "serve" => run_serve(&args[1..]),
        "status" => run_status(&args[1..]),
        "purge" => run_purge(&args[1..]),
        "doctor" => cli_doctor::run_doctor(&args[1..]),
        "calibrate" => run_calibrate(&args[1..]),
        // Backwards compatibility: flags like `--socket ...` dispatch to `serve`.
        flag if flag.starts_with('-') => run_serve(&args),
        other => {
            eprintln!("unknown command: {other}\n\n{}", top_usage());
            std::process::exit(2);
        }
    }
}
