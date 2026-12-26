//! `shardiokv-daemon` CLI entrypoint.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use shardiokv_core::{CodecId, RetentionMode};
use shardiokv_daemon::{DaemonConfig, ShardioKvServer};

fn usage() -> &'static str {
    "Usage: shardiokv-daemon --socket <path> --token-file <path> [--l1-mib <N>] [--per-salt-mib <N>] [--l2-dir <path>] [--codec passthrough|turboquant35] [--head-dim 128] [--slot-bytes 16384] [--retention standard|zero]"
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut socket_path: Option<PathBuf> = None;
    let mut token_file: Option<PathBuf> = None;
    let mut l1_mib: u64 = 1024;
    let mut per_salt_mib: Option<u64> = None;
    let mut l2_dir: Option<PathBuf> = None;
    let mut kvtc_calib_path: Option<PathBuf> = None;
    let mut codec = CodecId::TurboQuant35;
    let mut head_dim: usize = 128;
    let mut n_kv_heads: usize = 8;
    let mut slot_bytes: usize = 16 * 1024;
    let mut retention = RetentionMode::Standard;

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
            "--kvtc-calib" => {
                i += 1;
                kvtc_calib_path = args.get(i).map(PathBuf::from);
            }
            "--codec" => {
                i += 1;
                codec = match args.get(i).map(String::as_str) {
                    Some("passthrough") => CodecId::Passthrough,
                    Some("turboquant35") => CodecId::TurboQuant35,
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
                    Some("zero") => RetentionMode::Zero,
                    other => {
                        eprintln!("unsupported --retention: {other:?}");
                        std::process::exit(2);
                    }
                };
            }
            "-h" | "--help" => {
                println!("{}", usage());
                return;
            }
            other => {
                eprintln!("unknown argument: {other}\n{}", usage());
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let Some(socket_path) = socket_path else {
        eprintln!("--socket is required\n{}", usage());
        std::process::exit(2);
    };
    let Some(token_file) = token_file else {
        eprintln!("--token-file is required\n{}", usage());
        std::process::exit(2);
    };
    let launch_token_hex = fs::read_to_string(&token_file)
        .unwrap_or_else(|e| {
            eprintln!("failed to read token file {}: {e}", token_file.display());
            std::process::exit(1);
        })
        .trim()
        .to_string();

    let cfg = DaemonConfig {
        socket_path: socket_path.clone(),
        launch_token_hex,
        l1_capacity_bytes: l1_mib * 1024 * 1024,
        per_salt_quota_bytes: per_salt_mib.map(|m| m * 1024 * 1024),
        l2_dir,
        retention,
        codec,
        head_dim,
        n_kv_heads,
        slot_bytes,
        kvtc_calib_path,
    };

    let mut server = ShardioKvServer::start(cfg).unwrap_or_else(|e| {
        eprintln!("failed to start shardiokv-daemon: {e}");
        std::process::exit(1);
    });
    eprintln!("shardiokv-daemon listening on {}", socket_path.display());

    let running = Arc::new(AtomicBool::new(true));
    while running.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(200));
    }
    server.stop();
}
