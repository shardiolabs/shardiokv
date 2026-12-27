//! `shardiokv-daemon` CLI entrypoint with graceful `SIGTERM`/`SIGINT` shutdown.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use shardiokv_core::{CodecId, RetentionMode};
use shardiokv_daemon::{DaemonConfig, ShardioKvServer};

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_shutdown_signal(_sig: libc::c_int) {
    SHUTDOWN.store(true, Ordering::Release);
}

fn install_signal_handlers() {
    #[cfg(unix)]
    unsafe {
        let handler = handle_shutdown_signal as *const () as libc::sighandler_t;
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
}

fn usage() -> &'static str {
    "Usage: shardiokv-daemon --socket <path> --token-file <path> [OPTIONS]\n\
     \n\
     Options:\n\
       --socket <path>               Unix domain socket path (required)\n\
       --token-file <path>           0600 file containing launch auth token (required)\n\
       --l1-mib <N>                  L1 DRAM capacity in MiB (default: 1024)\n\
       --per-salt-mib <N>            Synchronous per-salt quota cap in MiB\n\
       --l2-dir <path>               Optional L2 NVMe spillover directory (0700/0600)\n\
       --l2-max-mib <N>              Optional cap on L2 NVMe directory usage in MiB\n\
       --codec <name>                passthrough | fp8 | turboquant35 | turboquant25 | kvtc (default: turboquant35)\n\
       --kvtc-calib <path>           Path to .skvcalib file (required for --codec kvtc)\n\
       --kvtc-device <mode>          auto | cpu | cuda (default: auto)\n\
       --head-dim <N>                Default KV head dimension (default: 128)\n\
       --n-kv-heads <N>              Default KV head count (default: 8)\n\
       --slot-bytes <N>              Default pool slot stride in bytes (default: 16384)\n\
       --retention <mode>            standard | zero (default: standard)\n\
       -V, --version                 Print version and exit\n\
       -h, --help                    Print this help message and exit"
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut socket_path: Option<PathBuf> = None;
    let mut token_file: Option<PathBuf> = None;
    let mut l1_mib: u64 = 1024;
    let mut per_salt_mib: Option<u64> = None;
    let mut l2_dir: Option<PathBuf> = None;
    let mut l2_max_mib: Option<u64> = None;
    let mut kvtc_calib_path: Option<PathBuf> = None;
    let mut kvtc_use_gpu = true;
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
            "--l2-max-mib" => {
                i += 1;
                l2_max_mib = args.get(i).and_then(|s| s.parse().ok());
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
                    Some("fp8" | "fp8_e4m3") => CodecId::Fp8E4m3,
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
                    Some("zero") => RetentionMode::Zero,
                    other => {
                        eprintln!("unsupported --retention: {other:?}");
                        std::process::exit(2);
                    }
                };
            }
            "-V" | "--version" => {
                println!("shardiokv-daemon {}", env!("CARGO_PKG_VERSION"));
                return;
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
        l2_max_bytes: l2_max_mib.map(|m| m * 1024 * 1024),
        retention,
        codec,
        head_dim,
        n_kv_heads,
        slot_bytes,
        kvtc_calib_path,
        kvtc_use_gpu,
    };

    install_signal_handlers();

    let mut server = ShardioKvServer::start(cfg).unwrap_or_else(|e| {
        eprintln!("failed to start shardiokv-daemon: {e}");
        std::process::exit(1);
    });
    eprintln!(
        "shardiokv-daemon {} listening on {}",
        env!("CARGO_PKG_VERSION"),
        socket_path.display()
    );

    while !SHUTDOWN.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(100));
    }
    eprintln!("shardiokv-daemon shutting down cleanly");
    server.stop();
}
