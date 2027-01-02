//! `shardiokv run [OPTIONS] -- <engine command...>` — zero-boilerplate engine launcher.
//!
//! Starts an ephemeral in-process `ShardioKvServer` (or attaches to an existing daemon via
//! `--attach`), auto-detects the target inference engine (`vllm`, `sglang`, `llama-server`,
//! `tensorfold-native`, or generic/TRT-LLM/MLX), injects the exact KV-cache flags, runs a
//! fail-fast connector import preflight, exports `SHARDIOKV_*` environment variables, and
//! cleanly tears down both child and daemon on exit or `SIGTERM`/`SIGINT`.

use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;
use shardiokv_core::{CodecId, RetentionMode};
use shardiokv_daemon::arena::{
    DEFAULT_MEMORY_ONLY_MAX_TTL_SECS, MAX_MAX_TTL_SECS, MIN_MAX_TTL_SECS,
};
use shardiokv_daemon::{DaemonConfig, PeerTlsConfig, ShardioKvServer};

use crate::{
    SHUTDOWN, connect_authenticated, default_socket_path, default_token_path, ensure_owner_dir,
    generate_default_token, install_signal_handlers, read_strict_token_file,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EngineKind {
    Vllm,
    Sglang,
    LlamaCpp,
    TensorFold,
    Generic,
}

impl EngineKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
            Self::LlamaCpp => "llamacpp",
            Self::TensorFold => "tensorfold",
            Self::Generic => "generic",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "vllm" => Some(Self::Vllm),
            "sglang" => Some(Self::Sglang),
            "llamacpp" | "llama.cpp" | "llama-server" => Some(Self::LlamaCpp),
            "tensorfold" | "tensorfold-native" => Some(Self::TensorFold),
            "generic" | "trtllm" | "mlx" => Some(Self::Generic),
            _ => None,
        }
    }
}

pub(crate) fn codec_wire_name(codec: CodecId) -> &'static str {
    match codec {
        CodecId::Passthrough => "Passthrough",
        CodecId::Fp8E4m3 => "Fp8E4m3",
        CodecId::TurboQuant35 => "TurboQuant35",
        CodecId::TurboQuant25 => "TurboQuant25",
        CodecId::KvtcPerLayer => "KvtcPerLayer",
    }
}

pub(crate) fn codec_cli_name(codec: CodecId) -> &'static str {
    match codec {
        CodecId::Passthrough => "passthrough",
        CodecId::Fp8E4m3 => "fp8",
        CodecId::TurboQuant35 => "turboquant35",
        CodecId::TurboQuant25 => "turboquant25",
        CodecId::KvtcPerLayer => "kvtc",
    }
}

pub(crate) fn run_usage() -> &'static str {
    "Usage: shardiokv run [OPTIONS] -- <ENGINE COMMAND...>\n\
     \n\
     Start a managed Shardio KV daemon (or --attach to an existing one), auto-inject the\n\
     engine's KV-cache flags, export SHARDIOKV_* env vars, and run the engine command.\n\
     \n\
     Examples:\n\
       shardiokv run -- vllm serve Qwen/Qwen3-8B\n\
       shardiokv run --sparse -- vllm serve Qwen/Qwen3-8B --max-model-len 131072\n\
       shardiokv run --inline-kv turboquant35 -- vllm serve Qwen/Qwen3-8B --max-model-len 131072\n\
       shardiokv run --codec fp8 --l1-mib 4096 -- python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B\n\
       shardiokv run --attach -- vllm serve Qwen/Qwen3-8B\n\
       shardiokv run --dry-run -- vllm serve Qwen/Qwen3-8B\n\
     \n\
     Options:\n\
       --sparse                      Enable constant-VRAM sparse offload for long contexts (vLLM)\n\
       --sparse-sink <N>             Initial sink tokens kept on GPU in --sparse mode (default: 64)\n\
       --sparse-recent <N>           Recent sliding-window tokens kept on GPU in --sparse mode (default: 512)\n\
       --sparse-max-blocks <N>       Max retrieved cold blocks per layer in --sparse mode (default: 48)\n\
       --sparse-refresh <N>          Async NVMe refresh cadence in decode steps (default: 8)\n\
       --sparse-allow-nope           Override the fail-closed NoPE guard in --sparse mode (experimental)\n\
       --sparse-cross-layer-hints    Reuse adjacent scout-layer sparse block hits across layers in --sparse mode\n\
       --sparse-ram-mib <N>          Keep up to N MiB of compressed --sparse cold blocks in L1 host RAM before spilling to NVMe (default: 0)\n\
       --inline-kv <mode>            Enable inline in-HBM TurboQuant paged attention (turboquant35 | turboquant25, vLLM)\n\
       --kv-cache-mib <N>            vLLM --kv-cache-memory-bytes pool size in --sparse mode (default: 512)\n\
       --codec <name>                passthrough | fp8 | turboquant35 | turboquant25 | kvtc (default: turboquant35; fp8 with --sparse)\n\
       --l1-mib <N>                  L1 DRAM capacity in MiB (default: 1024)\n\
       --per-salt-mib <N>            Synchronous per-salt quota cap in MiB\n\
       --l2-dir <path>               Optional L2 NVMe spillover directory\n\
       --l2-max-mib <N>              Optional cap on L2 NVMe directory usage in MiB\n\
       --l2-durable                  Persist L2 .skv files and atomic manifest across restarts\n\
       --peer-listen <ip:port>       Optional TCP address to serve compressed chunks to peer daemons\n\
       --peer <host:port>            Peer daemon TCP address (repeatable)\n\
       --peer-token-file <path>      Optional 0600 cluster token file for peer TCP auth\n\
       --peer-timeout-ms <N>         Per-RPC peer TCP timeout in milliseconds (default: 2000)\n\
       --no-peer-promote             Do not copy remote peer hits into local L1/L2\n\
       --peer-tls-cert <path>        PEM certificate chain for peer TLS/mTLS\n\
       --peer-tls-key <path>         PEM private key for peer TLS/mTLS (0600/0400, not symlink)\n\
       --peer-tls-ca <path>          PEM CA bundle verifying peer certs (enables mTLS on --peer-listen)\n\
       --peer-tls-server-name <name> Optional TLS SNI / server name override for outbound --peer\n\
       --kvtc-calib <path>           Path to .skvcalib file (required for --codec kvtc)\n\
       --kvtc-device <mode>          auto | cpu | cuda (default: auto)\n\
       --head-dim <N>                Default KV head dimension (default: 128)\n\
       --n-kv-heads <N>              Default KV head count (default: 8)\n\
       --slot-bytes <N>              Default pool slot stride in bytes (default: 16384)\n\
       --retention <mode>            standard | memory-only | zero (default: standard)\n\
       --max-ttl-secs <N>            Maximum chunk lifetime in seconds (60..=3600; default 1800 under memory-only)\n\
       --allow-swap                  Allow memory-only mode when host swap is active and mlockall fails (dev/test only)\n\
       --chunk-blocks <N>            vLLM chunk_blocks granularity (default: 4)\n\
       --slot-save-path <dir>        Override llama-server --slot-save-path or TensorFold --prompt-cache-disk\n\
       --engine <kind>               auto | vllm | sglang | llamacpp | tensorfold | generic (default: auto)\n\
       --attach                      Attach to an existing daemon instead of starting a managed one\n\
       --socket <path>               Daemon Unix domain socket path\n\
       --token-file <path>           0600 launch token file path\n\
       --no-preflight                Skip Python connector import preflight check\n\
       --dry-run                     Print resolved command and environment without launching\n\
       -h, --help                    Print this help message and exit"
}

pub(crate) fn detect_engine(cmd: &[String]) -> EngineKind {
    let Some(first) = cmd.first() else {
        return EngineKind::Generic;
    };
    let bin = Path::new(first)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(first.as_str())
        .to_ascii_lowercase();

    if bin == "vllm" || bin.starts_with("vllm-") {
        return EngineKind::Vllm;
    }
    if bin == "sglang" {
        return EngineKind::Sglang;
    }
    if bin == "llama-server" || bin == "llama-cli" {
        return EngineKind::LlamaCpp;
    }
    if bin == "tensorfold-native" || bin == "tensorfold" {
        return EngineKind::TensorFold;
    }

    // Check `python -m <module>` invocations.
    if bin == "python" || bin == "python3" || bin.starts_with("python3.") {
        for idx in 1..cmd.len().saturating_sub(1) {
            if cmd[idx] == "-m" {
                let m = cmd[idx + 1].to_ascii_lowercase();
                if m.starts_with("vllm") {
                    return EngineKind::Vllm;
                }
                if m.starts_with("sglang") {
                    return EngineKind::Sglang;
                }
            }
        }
    }

    EngineKind::Generic
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter()
        .any(|a| a == flag || a.starts_with(&format!("{flag}=")))
}

#[derive(Debug, Clone)]
pub(crate) struct InjectionPlan {
    pub(crate) engine: EngineKind,
    pub(crate) argv: Vec<String>,
    pub(crate) extra_env: Vec<(String, String)>,
    pub(crate) notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InlineKvMode {
    TurboQuant35,
    TurboQuant25,
}

impl InlineKvMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::TurboQuant35 => "turboquant35",
            Self::TurboQuant25 => "turboquant25",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "turboquant35" | "tq35" | "3.5" | "35" => Some(Self::TurboQuant35),
            "turboquant25" | "tq25" | "2.5" | "25" => Some(Self::TurboQuant25),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SparseRunOpts {
    pub(crate) enabled: bool,
    pub(crate) sink_tokens: usize,
    pub(crate) recent_window: usize,
    pub(crate) max_cold_blocks: usize,
    pub(crate) refresh_interval: usize,
    pub(crate) kv_cache_mib: u64,
    pub(crate) allow_nope: bool,
    pub(crate) cross_layer_hints: bool,
    pub(crate) ram_mib: u64,
    pub(crate) inline_kv: Option<InlineKvMode>,
}

impl Default for SparseRunOpts {
    fn default() -> Self {
        Self {
            enabled: false,
            sink_tokens: 64,
            recent_window: 512,
            max_cold_blocks: 48,
            refresh_interval: 8,
            kv_cache_mib: 512,
            allow_nope: false,
            cross_layer_hints: false,
            ram_mib: 0,
            inline_kv: None,
        }
    }
}

fn validate_inline_kv_backend(argv: &[String]) -> Result<(), String> {
    let prefix = "--attention-backend=";
    let mut idx = 0usize;
    while idx < argv.len() {
        let arg = &argv[idx];
        if arg == "--attention-backend" {
            let Some(val) = argv.get(idx + 1).map(String::as_str) else {
                return Err("--attention-backend requires a value (CUSTOM for --inline-kv)".into());
            };
            if !val.eq_ignore_ascii_case("CUSTOM") {
                return Err(format!(
                    "--inline-kv requires --attention-backend CUSTOM, but command specifies --attention-backend {val}"
                ));
            }
            idx += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix(prefix)
            && !val.eq_ignore_ascii_case("CUSTOM")
        {
            return Err(format!(
                "--inline-kv requires --attention-backend CUSTOM, but command specifies --attention-backend {val}"
            ));
        }
        idx += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_injection_plan(
    engine: EngineKind,
    cmd: &[String],
    socket_path: &Path,
    token_file: &Path,
    codec: CodecId,
    chunk_blocks: usize,
    slot_dir: Option<&Path>,
    sparse: SparseRunOpts,
) -> InjectionPlan {
    let mut argv = cmd.to_vec();
    let mut extra_env: Vec<(String, String)> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let wire_codec = codec_wire_name(codec);

    match engine {
        EngineKind::Vllm if sparse.enabled => {
            if has_flag(&argv, "--attention-backend") {
                notes.push("keeping existing --attention-backend from command line".to_owned());
            } else {
                argv.push("--attention-backend".to_owned());
                argv.push("CUSTOM".to_owned());
            }
            if !has_flag(&argv, "--no-enable-prefix-caching")
                && !has_flag(&argv, "--enable-prefix-caching")
            {
                argv.push("--no-enable-prefix-caching".to_owned());
            }
            if has_flag(&argv, "--kv-cache-memory-bytes") {
                notes.push("keeping existing --kv-cache-memory-bytes from command line".to_owned());
            } else {
                argv.push("--kv-cache-memory-bytes".to_owned());
                argv.push((sparse.kv_cache_mib * 1024 * 1024).to_string());
            }
            extra_env.push(("SHARDIOKV_SPARSE".to_owned(), "1".to_owned()));
            extra_env.push((
                "SHARDIOKV_SPARSE_SINK".to_owned(),
                sparse.sink_tokens.to_string(),
            ));
            extra_env.push((
                "SHARDIOKV_SPARSE_RECENT".to_owned(),
                sparse.recent_window.to_string(),
            ));
            extra_env.push((
                "SHARDIOKV_SPARSE_MAX_BLOCKS".to_owned(),
                sparse.max_cold_blocks.to_string(),
            ));
            extra_env.push((
                "SHARDIOKV_SPARSE_REFRESH".to_owned(),
                sparse.refresh_interval.to_string(),
            ));
            if sparse.allow_nope {
                extra_env.push(("SHARDIOKV_SPARSE_ALLOW_NOPE".to_owned(), "1".to_owned()));
            }
            if sparse.cross_layer_hints {
                extra_env.push((
                    "SHARDIOKV_SPARSE_CROSS_LAYER_HINTS".to_owned(),
                    "1".to_owned(),
                ));
            }
        }
        EngineKind::Vllm => {
            if let Some(inline_mode) = sparse.inline_kv {
                if has_flag(&argv, "--attention-backend") {
                    notes.push("keeping existing --attention-backend from command line".to_owned());
                } else {
                    argv.push("--attention-backend".to_owned());
                    argv.push("CUSTOM".to_owned());
                }
                extra_env.push((
                    "SHARDIOKV_INLINE_KV".to_owned(),
                    inline_mode.as_str().to_owned(),
                ));
            }
            if has_flag(&argv, "--kv-transfer-config") {
                notes.push("keeping existing --kv-transfer-config from command line".to_owned());
            } else {
                let cfg = json!({
                    "kv_connector": "ShardioKVConnector",
                    "kv_connector_module_path": "shardiokv_vllm.connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "socket_path": socket_path.display().to_string(),
                        "token_file": token_file.display().to_string(),
                        "codec": wire_codec,
                        "chunk_blocks": chunk_blocks,
                    }
                });
                argv.push("--kv-transfer-config".to_owned());
                argv.push(cfg.to_string());
            }
        }
        EngineKind::Sglang => {
            if !has_flag(&argv, "--enable-hierarchical-cache") {
                argv.push("--enable-hierarchical-cache".to_owned());
            }
            if !has_flag(&argv, "--hicache-storage-backend") {
                argv.push("--hicache-storage-backend".to_owned());
                argv.push("dynamic".to_owned());
            }
            if has_flag(&argv, "--hicache-storage-backend-extra-config") {
                notes.push(
                    "keeping existing --hicache-storage-backend-extra-config from command line"
                        .to_owned(),
                );
            } else {
                let cfg = json!({
                    "backend_name": "shardiokv",
                    "module_path": "shardiokv_sglang.hicache",
                    "class_name": "ShardioHiCacheStorage",
                    "socket_path": socket_path.display().to_string(),
                    "token_file": token_file.display().to_string(),
                    "codec": wire_codec,
                });
                argv.push("--hicache-storage-backend-extra-config".to_owned());
                argv.push(cfg.to_string());
            }
        }
        EngineKind::LlamaCpp => {
            if !has_flag(&argv, "--slots") {
                argv.push("--slots".to_owned());
            }
            if !has_flag(&argv, "--cache-ram")
                && !has_flag(&argv, "--cache_ram")
                && !has_flag(&argv, "-cram")
            {
                argv.push("--cache-ram".to_owned());
                argv.push("0".to_owned());
            } else {
                notes.push(
                    "keeping explicit --cache-ram from command line (note: non-zero --cache-ram is unsalted across tenants)"
                        .to_owned(),
                );
            }
            if !has_flag(&argv, "--slot-save-path")
                && let Some(dir) = slot_dir
            {
                argv.push("--slot-save-path".to_owned());
                argv.push(dir.display().to_string());
                extra_env.push((
                    "SHARDIOKV_LLAMACPP_SLOT_DIR".to_owned(),
                    dir.display().to_string(),
                ));
            }
        }
        EngineKind::TensorFold => {
            if !has_flag(&argv, "--prompt-cache-disk")
                && let Some(dir) = slot_dir
            {
                argv.push("--prompt-cache-disk".to_owned());
                argv.push(dir.display().to_string());
                extra_env.push((
                    "SHARDIOKV_TENSORFOLD_CACHE_DIR".to_owned(),
                    dir.display().to_string(),
                ));
            }
            if !has_flag(&argv, "--cache-salt-per-key") {
                argv.push("--cache-salt-per-key".to_owned());
            }
        }
        EngineKind::Generic => {
            notes.push(
                "generic command: exporting SHARDIOKV_* env vars without mutating flags".to_owned(),
            );
        }
    }

    InjectionPlan {
        engine,
        argv,
        extra_env,
        notes,
    }
}

/// Resolve the Python interpreter that will execute a Python engine command (`vllm` / `sglang`).
fn resolve_engine_python(cmd0: &str) -> Option<PathBuf> {
    let p = PathBuf::from(cmd0);
    let bin_name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(cmd0)
        .to_ascii_lowercase();
    if bin_name == "python" || bin_name == "python3" || bin_name.starts_with("python3.") {
        return Some(p);
    }

    // Locate the actual executable path (either direct or via PATH).
    let resolved = if p.is_file() {
        Some(p)
    } else {
        env::var_os("PATH").and_then(|path_var| {
            env::split_paths(&path_var)
                .map(|d| d.join(cmd0))
                .find(|c| c.is_file())
        })
    }?;

    // Check shebang line `#!<python>` of wrapper scripts like `<venv>/bin/vllm`.
    if let Ok(file) = fs::File::open(&resolved) {
        let mut line = String::new();
        let mut reader = BufReader::new(file);
        if reader.read_line(&mut line).is_ok()
            && let Some(shebang) = line.strip_prefix("#!")
        {
            let trimmed = shebang.trim();
            if let Some(first_tok) = trimmed.split_whitespace().next() {
                if first_tok.ends_with("/env") {
                    if let Some(second) = trimmed.split_whitespace().nth(1) {
                        return Some(PathBuf::from(second));
                    }
                } else if Path::new(first_tok).is_file() {
                    return Some(PathBuf::from(first_tok));
                }
            }
        }
    }

    // Fallback: sibling `python3` in the same bin directory.
    if let Some(parent) = resolved.parent() {
        for cand in ["python3", "python"] {
            let py = parent.join(cand);
            if py.is_file() {
                return Some(py);
            }
        }
    }

    None
}

fn run_python_preflight(
    engine: EngineKind,
    cmd0: &str,
    sparse_enabled: bool,
    inline_kv_enabled: bool,
) -> Result<(), String> {
    let module = match engine {
        EngineKind::Vllm if sparse_enabled => {
            "shardiokv_vllm.plugin, shardiokv_vllm.sparse_backend"
        }
        EngineKind::Vllm if inline_kv_enabled => {
            "shardiokv_vllm.plugin, shardiokv_vllm.turboquant_backend, shardiokv_vllm.connector"
        }
        EngineKind::Vllm => "shardiokv_vllm.connector",
        EngineKind::Sglang => "shardiokv_sglang.hicache",
        _ => return Ok(()),
    };
    let Some(python) = resolve_engine_python(cmd0) else {
        return Ok(());
    };
    let out = Command::new(&python)
        .args(["-c", &format!("import {module}")])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to run preflight with {}: {e}", python.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        return Err(format!(
            "Python preflight failed: `{}` cannot import `{module}`.\n\
             Install the Shardio KV Python connectors into that environment:\n\
             \n  {} -m pip install shardiokv\n\
             \n(Pass --no-preflight to skip this check. Details: {stderr})",
            python.display(),
            python.display(),
        ));
    }
    Ok(())
}

fn ephemeral_run_dir() -> PathBuf {
    let pid = std::process::id();
    if let Ok(rt) = env::var("XDG_RUNTIME_DIR")
        && !rt.is_empty()
    {
        let cand = PathBuf::from(&rt).join(format!("skv-{pid}"));
        // Keep sun_path well under Linux's 108-byte limit.
        if cand.join("s.sock").to_string_lossy().len() < 96 {
            return cand;
        }
    }
    #[cfg(unix)]
    let uid = unsafe { libc::geteuid() };
    #[cfg(not(unix))]
    let uid = 0u32;
    PathBuf::from(format!("/tmp/skv-{uid}-{pid}"))
}

pub(crate) fn run_wrapper(args: &[String]) {
    let mut codec_explicit = false;
    let mut codec = CodecId::TurboQuant35;
    let mut sparse = SparseRunOpts::default();
    let mut sparse_ram_mib_explicit = false;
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
    let mut head_dim: usize = 128;
    let mut n_kv_heads: usize = 8;
    let mut slot_bytes: usize = 16 * 1024;
    let mut retention = RetentionMode::Standard;
    let mut max_ttl_secs: Option<u64> = None;
    let mut allow_swap = false;
    let mut chunk_blocks: usize = 4;
    let mut slot_save_path: Option<PathBuf> = None;
    let mut engine_override: Option<EngineKind> = None;
    let mut attach = false;
    let mut socket_override: Option<PathBuf> = None;
    let mut token_override: Option<PathBuf> = None;
    let mut no_preflight = false;
    let mut dry_run = false;

    let mut cmd_start: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--" => {
                cmd_start = Some(i + 1);
                break;
            }
            "--sparse" => sparse.enabled = true,
            "--sparse-sink" => {
                i += 1;
                sparse.sink_tokens = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .filter(|&v| v >= 16)
                    .unwrap_or(64);
            }
            "--sparse-recent" => {
                i += 1;
                sparse.recent_window = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .filter(|&v| v >= 32)
                    .unwrap_or(512);
            }
            "--sparse-max-blocks" => {
                i += 1;
                sparse.max_cold_blocks = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .filter(|&v| v >= 1)
                    .unwrap_or(48);
            }
            "--sparse-refresh" => {
                i += 1;
                sparse.refresh_interval = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .filter(|&v| v >= 1)
                    .unwrap_or(8);
            }
            "--sparse-allow-nope" => sparse.allow_nope = true,
            "--sparse-cross-layer-hints" => sparse.cross_layer_hints = true,
            "--sparse-ram-mib" => {
                i += 1;
                let Some(raw) = args.get(i) else {
                    eprintln!(
                        "shardiokv run: --sparse-ram-mib requires a non-negative integer MiB value"
                    );
                    std::process::exit(2);
                };
                let parsed: u64 = raw.parse().unwrap_or_else(|_| {
                    eprintln!("shardiokv run: invalid --sparse-ram-mib value {raw:?}");
                    std::process::exit(2);
                });
                if parsed.checked_mul(1024 * 1024).is_none() {
                    eprintln!("shardiokv run: --sparse-ram-mib value {parsed} overflows bytes");
                    std::process::exit(2);
                }
                sparse.ram_mib = parsed;
                sparse_ram_mib_explicit = true;
            }
            "--inline-kv" => {
                i += 1;
                let Some(raw) = args.get(i).map(String::as_str) else {
                    eprintln!("--inline-kv requires a mode (turboquant35 | turboquant25)");
                    std::process::exit(2);
                };
                sparse.inline_kv = match InlineKvMode::parse(raw) {
                    Some(mode) => Some(mode),
                    None => {
                        eprintln!(
                            "unsupported --inline-kv mode {raw:?}; expected turboquant35 or turboquant25"
                        );
                        std::process::exit(2);
                    }
                };
            }
            "--kv-cache-mib" => {
                i += 1;
                sparse.kv_cache_mib = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .filter(|&v| v >= 16)
                    .unwrap_or(512);
            }
            "--codec" => {
                i += 1;
                codec_explicit = true;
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
                        eprintln!("unsupported --kvtc-device: {other:?}");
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
            "--chunk-blocks" => {
                i += 1;
                chunk_blocks = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&v| v > 0)
                    .unwrap_or(4);
            }
            "--slot-save-path" => {
                i += 1;
                slot_save_path = args.get(i).map(PathBuf::from);
            }
            "--engine" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("auto") => engine_override = None,
                    Some(other) => {
                        let Some(parsed) = EngineKind::parse(other) else {
                            eprintln!("unsupported --engine: {other:?}");
                            std::process::exit(2);
                        };
                        engine_override = Some(parsed);
                    }
                    None => {
                        eprintln!("--engine requires a value");
                        std::process::exit(2);
                    }
                }
            }
            "--attach" => attach = true,
            "--socket" => {
                i += 1;
                socket_override = args.get(i).map(PathBuf::from);
            }
            "--token-file" => {
                i += 1;
                token_override = args.get(i).map(PathBuf::from);
            }
            "--no-preflight" => no_preflight = true,
            "--dry-run" => dry_run = true,
            "-h" | "--help" => {
                println!("{}", run_usage());
                return;
            }
            flag if flag.starts_with('-') => {
                eprintln!("unknown option: {flag}\n\n{}", run_usage());
                std::process::exit(2);
            }
            _ => {
                cmd_start = Some(i);
                break;
            }
        }
        i += 1;
    }

    let Some(start) = cmd_start else {
        eprintln!("missing engine command\n\n{}", run_usage());
        std::process::exit(2);
    };
    let child_cmd = &args[start..];
    if child_cmd.is_empty() {
        eprintln!("missing engine command after `--`\n\n{}", run_usage());
        std::process::exit(2);
    }

    let engine = engine_override.unwrap_or_else(|| detect_engine(child_cmd));
    if attach && !peer_tls.is_empty() {
        eprintln!(
            "shardiokv run: --peer-tls-* cannot be used with --attach; configure peer TLS on the running daemon instead"
        );
        std::process::exit(2);
    }
    if attach && (retention != RetentionMode::Standard || max_ttl_secs.is_some() || allow_swap) {
        eprintln!(
            "shardiokv run: --retention / --max-ttl-secs / --allow-swap cannot be used with --attach; configure retention on the running daemon instead"
        );
        std::process::exit(2);
    }
    if allow_swap && retention != RetentionMode::MemoryOnly {
        eprintln!("shardiokv run: --allow-swap is only valid with --retention memory-only");
        std::process::exit(2);
    }
    if retention == RetentionMode::MemoryOnly {
        if sparse.enabled {
            eprintln!("shardiokv run: --retention memory-only cannot be combined with --sparse");
            std::process::exit(2);
        }
        if matches!(engine, EngineKind::LlamaCpp | EngineKind::TensorFold) {
            eprintln!(
                "shardiokv run: --retention memory-only refuses file-backed KV engines (detected engine: {})",
                engine.as_str()
            );
            std::process::exit(2);
        }
        if slot_save_path.is_some() {
            eprintln!(
                "shardiokv run: --retention memory-only forbids --slot-save-path (disk-backed slot cache)"
            );
            std::process::exit(2);
        }
        if child_cmd.iter().any(|arg| {
            arg == "--slot-save-path"
                || arg.starts_with("--slot-save-path=")
                || arg == "--prompt-cache-disk"
                || arg.starts_with("--prompt-cache-disk=")
        }) {
            eprintln!(
                "shardiokv run: --retention memory-only forbids --slot-save-path / --prompt-cache-disk in child command"
            );
            std::process::exit(2);
        }
        if l2_dir.is_some() || l2_durable || l2_max_mib.is_some() {
            eprintln!(
                "shardiokv run: --retention memory-only forbids L2 disk storage (--l2-dir / --l2-durable / --l2-max-mib)"
            );
            std::process::exit(2);
        }
        if peer_listen.is_some() || !peers.is_empty() || !peer_tls.is_empty() {
            eprintln!(
                "shardiokv run: --retention memory-only forbids peer networking (--peer-listen / --peer / --peer-tls-*)"
            );
            std::process::exit(2);
        }
    }
    if sparse.allow_nope && !sparse.enabled {
        eprintln!("shardiokv run: --sparse-allow-nope requires --sparse");
        std::process::exit(2);
    }
    if sparse.cross_layer_hints && !sparse.enabled {
        eprintln!("shardiokv run: --sparse-cross-layer-hints requires --sparse");
        std::process::exit(2);
    }
    if sparse_ram_mib_explicit && !sparse.enabled {
        eprintln!("shardiokv run: --sparse-ram-mib requires --sparse");
        std::process::exit(2);
    }
    if sparse_ram_mib_explicit && attach {
        eprintln!(
            "shardiokv run: --sparse-ram-mib configures the managed daemon and cannot be used with --attach"
        );
        std::process::exit(2);
    }
    if sparse.enabled && sparse.inline_kv.is_some() {
        eprintln!("shardiokv run: --sparse and --inline-kv are mutually exclusive");
        std::process::exit(2);
    }
    if sparse.inline_kv.is_some() {
        if engine != EngineKind::Vllm {
            eprintln!(
                "shardiokv run: --inline-kv is currently supported for vLLM (detected engine: {})",
                engine.as_str()
            );
            std::process::exit(2);
        }
        if let Err(e) = validate_inline_kv_backend(child_cmd) {
            eprintln!("shardiokv run: {e}");
            std::process::exit(2);
        }
    }
    if sparse.enabled && engine != EngineKind::Vllm {
        eprintln!(
            "shardiokv run: --sparse is currently supported for vLLM (detected engine: {})",
            engine.as_str()
        );
        std::process::exit(2);
    }
    if sparse.enabled && !codec_explicit {
        codec = CodecId::Fp8E4m3;
    }

    // Resolve paths.
    let mut created_ephemeral_dir: Option<PathBuf> = None;
    let (socket_path, token_file, slot_dir) = if attach {
        let sock = socket_override
            .or_else(|| env::var("SHARDIOKV_SOCKET").ok().map(PathBuf::from))
            .or_else(default_socket_path)
            .unwrap_or_else(|| {
                eprintln!("--socket is required with --attach");
                std::process::exit(2);
            });
        let tok = token_override
            .or_else(|| env::var("SHARDIOKV_TOKEN_FILE").ok().map(PathBuf::from))
            .or_else(default_token_path)
            .unwrap_or_else(|| {
                eprintln!("--token-file is required with --attach");
                std::process::exit(2);
            });
        let slots = slot_save_path.or_else(|| {
            if matches!(engine, EngineKind::LlamaCpp | EngineKind::TensorFold) {
                Some(ephemeral_run_dir().join("slots"))
            } else {
                None
            }
        });
        (sock, tok, slots)
    } else {
        let run_dir = ephemeral_run_dir();
        let sock = socket_override.unwrap_or_else(|| run_dir.join("s.sock"));
        let tok = token_override.unwrap_or_else(|| run_dir.join("launch.token"));
        let slots = slot_save_path.or_else(|| {
            if matches!(engine, EngineKind::LlamaCpp | EngineKind::TensorFold) {
                Some(run_dir.join("slots"))
            } else {
                None
            }
        });
        if sparse.enabled && l2_dir.is_none() {
            l2_dir = Some(run_dir.join("l2"));
        }
        created_ephemeral_dir = Some(run_dir);
        (sock, tok, slots)
    };

    let plan = build_injection_plan(
        engine,
        child_cmd,
        &socket_path,
        &token_file,
        codec,
        chunk_blocks,
        slot_dir.as_deref(),
        sparse,
    );

    if dry_run {
        let effective_max_ttl_secs = match (retention, max_ttl_secs) {
            (RetentionMode::MemoryOnly, None) => Some(DEFAULT_MEMORY_ONLY_MAX_TTL_SECS),
            (_, opt) => opt,
        };
        let retention_str = match retention {
            RetentionMode::Standard => "standard",
            RetentionMode::MemoryOnly => "memory-only",
            RetentionMode::Zero => "zero",
        };
        let out = json!({
            "mode": if attach { "attach" } else { "managed" },
            "engine": plan.engine.as_str(),
            "codec": codec_wire_name(codec),
            "retention": retention_str,
            "max_ttl_secs": effective_max_ttl_secs,
            "allow_swap": allow_swap,
            "socket_path": socket_path.display().to_string(),
            "token_file": token_file.display().to_string(),
            "env": {
                "SHARDIOKV_SOCKET": socket_path.display().to_string(),
                "SHARDIOKV_TOKEN_FILE": token_file.display().to_string(),
                "SHARDIOKV_CODEC": codec_cli_name(codec),
                "SHARDIOKV_WIRE_CODEC": codec_wire_name(codec),
                "SHARDIOKV_L1_MIB": l1_mib.to_string(),
                "SHARDIOKV_ENGINE": plan.engine.as_str(),
            },
            "extra_env": plan.extra_env,
            "argv": plan.argv,
            "notes": plan.notes,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
        return;
    }

    if !no_preflight
        && let Err(e) = run_python_preflight(
            engine,
            &child_cmd[0],
            sparse.enabled,
            sparse.inline_kv.is_some(),
        )
    {
        eprintln!("shardiokv run: {e}");
        std::process::exit(1);
    }

    // Create directories and either verify attached daemon or start managed in-process daemon.
    if let Some(ref dir) = slot_dir
        && let Err(e) = ensure_owner_dir(dir)
    {
        eprintln!("shardiokv run: {e}");
        std::process::exit(1);
    }

    let mut managed_server: Option<ShardioKvServer> = if attach {
        if let Err(e) = connect_authenticated(&socket_path, &token_file) {
            eprintln!("shardiokv run --attach: cannot connect to daemon: {e}");
            std::process::exit(1);
        }
        None
    } else {
        if let Some(ref dir) = created_ephemeral_dir
            && let Err(e) = ensure_owner_dir(dir)
        {
            eprintln!("shardiokv run: {e}");
            std::process::exit(1);
        }
        if let Some(parent) = socket_path.parent()
            && let Err(e) = ensure_owner_dir(parent)
        {
            eprintln!("shardiokv run: {e}");
            std::process::exit(1);
        }
        let peer_enabled = peer_listen.is_some() || !peers.is_empty();
        let launch_token_hex = if token_file.exists() {
            if peer_enabled && peer_token_file.is_none() {
                read_strict_token_file(&token_file, true).unwrap_or_else(|e| {
                    eprintln!("shardiokv run: {e}");
                    std::process::exit(1);
                })
            } else {
                fs::read_to_string(&token_file)
                    .unwrap_or_else(|e| {
                        eprintln!("failed to read {}: {e}", token_file.display());
                        std::process::exit(1);
                    })
                    .trim()
                    .to_owned()
            }
        } else {
            generate_default_token(&token_file).unwrap_or_else(|e| {
                eprintln!("shardiokv run: {e}");
                std::process::exit(1);
            })
        };

        let peer_token_hex = peer_token_file.map(|p| {
            read_strict_token_file(&p, true).unwrap_or_else(|e| {
                eprintln!("shardiokv run: {e}");
                std::process::exit(1);
            })
        });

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
            sparse_ram_tier_bytes: sparse.ram_mib.checked_mul(1024 * 1024).unwrap_or_else(|| {
                eprintln!(
                    "shardiokv run: --sparse-ram-mib value {} overflows bytes",
                    sparse.ram_mib
                );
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
                Some(peer_tls)
            },
        };
        let srv = ShardioKvServer::start(cfg).unwrap_or_else(|e| {
            eprintln!("shardiokv run: failed to start managed daemon: {e}");
            std::process::exit(1);
        });
        Some(srv)
    };

    for note in &plan.notes {
        eprintln!("shardiokv run: note: {note}");
    }
    eprintln!(
        "shardiokv run: engine={} codec={} socket={} ({})",
        plan.engine.as_str(),
        codec_wire_name(codec),
        socket_path.display(),
        if attach { "attached" } else { "managed daemon" }
    );

    install_signal_handlers();

    let mut cmd = Command::new(&plan.argv[0]);
    cmd.args(&plan.argv[1..])
        .env("SHARDIOKV_SOCKET", &socket_path)
        .env("SHARDIOKV_TOKEN_FILE", &token_file)
        .env("SHARDIOKV_CODEC", codec_cli_name(codec))
        .env("SHARDIOKV_WIRE_CODEC", codec_wire_name(codec))
        .env("SHARDIOKV_L1_MIB", l1_mib.to_string())
        .env("SHARDIOKV_ENGINE", plan.engine.as_str());
    for (k, v) in &plan.extra_env {
        cmd.env(k, v);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("shardiokv run: failed to spawn `{}`: {e}", plan.argv[0]);
            if let Some(mut srv) = managed_server.take() {
                srv.stop();
            }
            if let Some(ref dir) = created_ephemeral_dir {
                let _ = fs::remove_dir_all(dir);
            }
            std::process::exit(127);
        }
    };

    let mut forwarded_term = false;
    let mut term_sent_at: Option<Instant> = None;

    let exit_code = loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                #[cfg(unix)]
                {
                    use std::os::unix::process::ExitStatusExt;
                    break status
                        .code()
                        .unwrap_or_else(|| status.signal().map(|s| 128 + s).unwrap_or(1));
                }
                #[cfg(not(unix))]
                {
                    break status.code().unwrap_or(1);
                }
            }
            Ok(None) => {
                if SHUTDOWN.load(Ordering::Acquire) {
                    let pid = child.id() as libc::pid_t;
                    if !forwarded_term && pid > 1 {
                        eprintln!("shardiokv run: forwarding SIGTERM to child pid {pid}");
                        // SAFETY: pid belongs to our spawned child and is > 1.
                        unsafe {
                            libc::kill(pid, libc::SIGTERM);
                        }
                        forwarded_term = true;
                        term_sent_at = Some(Instant::now());
                    } else if let Some(since) = term_sent_at
                        && since.elapsed() > Duration::from_secs(10)
                        && pid > 1
                    {
                        eprintln!(
                            "shardiokv run: child pid {pid} did not exit after 10s, sending SIGKILL"
                        );
                        unsafe {
                            libc::kill(pid, libc::SIGKILL);
                        }
                        let _ = child.wait();
                        break 137;
                    }
                }
                thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                eprintln!("shardiokv run: wait error: {e}");
                break 1;
            }
        }
    };

    if let Some(mut srv) = managed_server.take() {
        srv.stop();
    }
    if let Some(ref dir) = created_ephemeral_dir {
        let _ = fs::remove_dir_all(dir);
    }
    std::process::exit(exit_code);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_engines_accurately() {
        assert_eq!(
            detect_engine(&["vllm".into(), "serve".into(), "Qwen/Qwen3-8B".into()]),
            EngineKind::Vllm
        );
        assert_eq!(
            detect_engine(&[
                "/opt/venv/bin/python3".into(),
                "-m".into(),
                "sglang.launch_server".into()
            ]),
            EngineKind::Sglang
        );
        assert_eq!(
            detect_engine(&[
                "/usr/local/bin/llama-server".into(),
                "-m".into(),
                "m.gguf".into()
            ]),
            EngineKind::LlamaCpp
        );
        assert_eq!(
            detect_engine(&["tensorfold-native".into(), "--model".into(), "x".into()]),
            EngineKind::TensorFold
        );
        assert_eq!(
            detect_engine(&["trtllm-serve".into(), "serve".into()]),
            EngineKind::Generic
        );
    }

    #[test]
    fn injects_vllm_and_sglang_flags_without_duplicating() {
        let sock = Path::new("/tmp/skv/s.sock");
        let tok = Path::new("/tmp/skv/launch.token");
        let plan = build_injection_plan(
            EngineKind::Vllm,
            &["vllm".into(), "serve".into(), "Qwen/Qwen3-0.6B".into()],
            sock,
            tok,
            CodecId::TurboQuant35,
            4,
            None,
            SparseRunOpts::default(),
        );
        assert!(plan.argv.iter().any(|a| a == "--kv-transfer-config"));
        let cfg_str = plan.argv.last().unwrap();
        let cfg: serde_json::Value = serde_json::from_str(cfg_str).unwrap();
        assert_eq!(cfg["kv_connector"], "ShardioKVConnector");
        assert_eq!(cfg["kv_connector_extra_config"]["codec"], "TurboQuant35");
        assert_eq!(cfg["kv_connector_extra_config"]["chunk_blocks"], 4);

        // Already present -> does not duplicate.
        let plan2 = build_injection_plan(
            EngineKind::Vllm,
            &[
                "vllm".into(),
                "serve".into(),
                "--kv-transfer-config".into(),
                "{}".into(),
            ],
            sock,
            tok,
            CodecId::Fp8E4m3,
            4,
            None,
            SparseRunOpts::default(),
        );
        assert_eq!(
            plan2
                .argv
                .iter()
                .filter(|a| *a == "--kv-transfer-config")
                .count(),
            1
        );

        let sg = build_injection_plan(
            EngineKind::Sglang,
            &["python3".into(), "-m".into(), "sglang.launch_server".into()],
            sock,
            tok,
            CodecId::Fp8E4m3,
            4,
            None,
            SparseRunOpts::default(),
        );
        assert!(sg.argv.iter().any(|a| a == "--enable-hierarchical-cache"));
        assert!(sg.argv.iter().any(|a| a == "--hicache-storage-backend"));
        assert!(
            sg.argv
                .iter()
                .any(|a| a == "--hicache-storage-backend-extra-config")
        );

        let sp = build_injection_plan(
            EngineKind::Vllm,
            &["vllm".into(), "serve".into(), "Qwen/Qwen3-0.6B".into()],
            sock,
            tok,
            CodecId::Fp8E4m3,
            4,
            None,
            SparseRunOpts {
                enabled: true,
                ..SparseRunOpts::default()
            },
        );
        assert!(!sp.argv.iter().any(|a| a == "--kv-transfer-config"));
        assert!(
            sp.argv
                .windows(2)
                .any(|w| w == ["--attention-backend", "CUSTOM"])
        );
        assert!(sp.argv.iter().any(|a| a == "--no-enable-prefix-caching"));
        assert!(
            sp.argv
                .windows(2)
                .any(|w| w == ["--kv-cache-memory-bytes", "536870912"])
        );
        assert!(
            sp.extra_env
                .iter()
                .any(|(k, v)| k == "SHARDIOKV_SPARSE" && v == "1")
        );

        let tq = build_injection_plan(
            EngineKind::Vllm,
            &["vllm".into(), "serve".into(), "Qwen/Qwen3-0.6B".into()],
            sock,
            tok,
            CodecId::Passthrough,
            4,
            None,
            SparseRunOpts {
                inline_kv: Some(InlineKvMode::TurboQuant35),
                ..SparseRunOpts::default()
            },
        );
        assert!(
            tq.argv
                .windows(2)
                .any(|w| w == ["--attention-backend", "CUSTOM"])
        );
        assert!(tq.argv.iter().any(|a| a == "--kv-transfer-config"));
        assert!(
            tq.extra_env
                .iter()
                .any(|(k, v)| k == "SHARDIOKV_INLINE_KV" && v == "turboquant35")
        );

        // Conflicting --attention-backend with --inline-kv is rejected; CUSTOM is accepted.
        assert!(validate_inline_kv_backend(&["vllm".into(), "serve".into(), "m".into()]).is_ok());
        assert!(
            validate_inline_kv_backend(&[
                "vllm".into(),
                "serve".into(),
                "--attention-backend".into(),
                "CUSTOM".into(),
            ])
            .is_ok()
        );
        assert!(
            validate_inline_kv_backend(&[
                "vllm".into(),
                "serve".into(),
                "--attention-backend".into(),
                "FLASH_ATTN".into(),
            ])
            .is_err()
        );
        assert!(
            validate_inline_kv_backend(&[
                "vllm".into(),
                "serve".into(),
                "--attention-backend=TRITON_ATTN".into(),
            ])
            .is_err()
        );
        // Conflicting repeated --attention-backend after CUSTOM must also be rejected!
        assert!(
            validate_inline_kv_backend(&[
                "vllm".into(),
                "serve".into(),
                "--attention-backend".into(),
                "CUSTOM".into(),
                "--attention-backend=FLASH_ATTN".into(),
            ])
            .is_err()
        );
        assert!(
            validate_inline_kv_backend(&[
                "vllm".into(),
                "serve".into(),
                "--attention-backend".into(),
            ])
            .is_err()
        );
    }

    #[test]
    fn injects_llamacpp_cache_ram_zero_unless_explicitly_set() {
        let sock = Path::new("/tmp/skv/s.sock");
        let tok = Path::new("/tmp/skv/launch.token");
        let slot_dir = Path::new("/tmp/skv/slots");

        let plan = build_injection_plan(
            EngineKind::LlamaCpp,
            &["llama-server".into(), "-m".into(), "model.gguf".into()],
            sock,
            tok,
            CodecId::Passthrough,
            4,
            Some(slot_dir),
            SparseRunOpts::default(),
        );
        assert!(plan.argv.iter().any(|a| a == "--slots"));
        assert!(plan.argv.windows(2).any(|w| w == ["--cache-ram", "0"]));
        assert!(
            plan.argv
                .windows(2)
                .any(|w| w == ["--slot-save-path", "/tmp/skv/slots"])
        );

        let plan_explicit = build_injection_plan(
            EngineKind::LlamaCpp,
            &[
                "llama-server".into(),
                "-m".into(),
                "model.gguf".into(),
                "--cache-ram".into(),
                "4096".into(),
            ],
            sock,
            tok,
            CodecId::Passthrough,
            4,
            Some(slot_dir),
            SparseRunOpts::default(),
        );
        assert_eq!(
            plan_explicit
                .argv
                .iter()
                .filter(|a| *a == "--cache-ram")
                .count(),
            1
        );
        assert!(
            plan_explicit
                .argv
                .windows(2)
                .any(|w| w == ["--cache-ram", "4096"])
        );
        assert!(
            plan_explicit
                .notes
                .iter()
                .any(|n| n.contains("--cache-ram"))
        );

        let plan_eq = build_injection_plan(
            EngineKind::LlamaCpp,
            &[
                "llama-server".into(),
                "-m".into(),
                "model.gguf".into(),
                "--cache-ram=2048".into(),
            ],
            sock,
            tok,
            CodecId::Passthrough,
            4,
            Some(slot_dir),
            SparseRunOpts::default(),
        );
        assert!(
            !plan_eq.argv.windows(2).any(|w| w == ["--cache-ram", "0"]),
            "must not inject --cache-ram 0 when --cache-ram=<val> is already provided"
        );

        for alias in ["--cache_ram", "-cram"] {
            let plan_alias = build_injection_plan(
                EngineKind::LlamaCpp,
                &[
                    "llama-server".into(),
                    "-m".into(),
                    "model.gguf".into(),
                    alias.into(),
                    "4096".into(),
                ],
                sock,
                tok,
                CodecId::Passthrough,
                4,
                Some(slot_dir),
                SparseRunOpts::default(),
            );
            assert!(
                !plan_alias
                    .argv
                    .windows(2)
                    .any(|w| w == ["--cache-ram", "0"]),
                "must not inject --cache-ram 0 when {alias} is already provided"
            );
            assert!(
                plan_alias.notes.iter().any(|n| n.contains("--cache-ram")),
                "expected note when {alias} is provided"
            );
        }
    }
}
