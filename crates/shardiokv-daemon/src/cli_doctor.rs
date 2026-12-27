//! `shardiokv doctor` — environment, CUDA runtime, daemon, engine, and Python connector diagnostics.

use std::env;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};

use crate::{connect_authenticated, default_socket_path, default_token_path, rpc_roundtrip};

pub(crate) fn doctor_usage() -> &'static str {
    "Usage: shardiokv doctor [OPTIONS]\n\
     \n\
     Check daemon health, CUDA runtime libraries (dlopen), installed engines, and Python connectors.\n\
     \n\
     Options:\n\
       --socket <path>               Daemon Unix domain socket\n\
       --token-file <path>           0600 launch token file\n\
       --python <path>               Python interpreter to probe for shardiokv_* packages\n\
       --json                        Output machine-readable JSON diagnostics\n\
       -h, --help                    Print this help message and exit"
}

fn probe_dlopen(candidates: &[&str]) -> Option<String> {
    for &name in candidates {
        if let Ok(c) = CString::new(name) {
            // SAFETY: valid NUL-terminated library name; immediately closed if opened.
            let handle = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                unsafe {
                    libc::dlclose(handle);
                }
                return Some(name.to_owned());
            }
        }
    }
    None
}

fn find_on_path(bin: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn probe_python_modules(python_bin: &str, modules: &[&str]) -> (bool, Vec<(String, bool)>) {
    let script = format!(
        "import importlib.util, json; mods = {:?}; print(json.dumps({{m: importlib.util.find_spec(m) is not None for m in mods}}))",
        modules
    );
    let Ok(out) = Command::new(python_bin).args(["-c", &script]).output() else {
        return (
            false,
            modules.iter().map(|m| ((*m).to_owned(), false)).collect(),
        );
    };
    if !out.status.success() {
        return (
            false,
            modules.iter().map(|m| ((*m).to_owned(), false)).collect(),
        );
    }
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
    let results = modules
        .iter()
        .map(|m| {
            let ok = parsed.get(*m).and_then(Value::as_bool).unwrap_or(false);
            ((*m).to_owned(), ok)
        })
        .collect();
    (true, results)
}

pub(crate) fn run_doctor(args: &[String]) {
    let mut socket_path: Option<PathBuf> = None;
    let mut token_file: Option<PathBuf> = None;
    let mut python_override: Option<String> = None;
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
            "--python" => {
                i += 1;
                python_override = args.get(i).cloned();
            }
            "--json" => as_json = true,
            "-h" | "--help" => {
                println!("{}", doctor_usage());
                return;
            }
            other => {
                eprintln!("unknown argument: {other}\n{}", doctor_usage());
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let socket = socket_path
        .or_else(|| env::var("SHARDIOKV_SOCKET").ok().map(PathBuf::from))
        .or_else(default_socket_path);
    let token = token_file
        .or_else(|| env::var("SHARDIOKV_TOKEN_FILE").ok().map(PathBuf::from))
        .or_else(default_token_path);

    // 1. Probe daemon
    let (daemon_ok, daemon_info) = match (&socket, &token) {
        (Some(sock), Some(tok)) if sock.exists() && tok.exists() => {
            match connect_authenticated(sock, tok) {
                Ok((mut stream, ack)) => {
                    let metrics = rpc_roundtrip(&mut stream, &json!({ "op": "metrics" })).ok();
                    let codec = ack
                        .get("active_codec")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_owned();
                    let l1_cap = metrics
                        .as_ref()
                        .and_then(|m| m.get("l1_capacity_bytes"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let l1_used = metrics
                        .as_ref()
                        .and_then(|m| m.get("l1_used_bytes"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    (
                        true,
                        json!({
                            "running": true,
                            "socket": sock.display().to_string(),
                            "active_codec": codec,
                            "l1_used_bytes": l1_used,
                            "l1_capacity_bytes": l1_cap,
                        }),
                    )
                }
                Err(e) => (
                    false,
                    json!({
                        "running": false,
                        "socket": sock.display().to_string(),
                        "error": e,
                    }),
                ),
            }
        }
        _ => (
            false,
            json!({
                "running": false,
                "socket": socket.as_ref().map(|p| p.display().to_string()),
                "error": "socket or token file not present",
            }),
        ),
    };

    // 2. Probe CUDA runtime libraries via dlopen (zero compile-time SDK dependency)
    let libcuda = probe_dlopen(&["libcuda.so.1", "libcuda.so"]);
    let libcudart = probe_dlopen(&[
        "/usr/local/cuda/lib64/libcudart.so.13",
        "/usr/local/cuda/lib64/libcudart.so.12",
        "/usr/local/cuda/lib64/libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
    ]);
    let libcublas = probe_dlopen(&[
        "/usr/local/cuda/lib64/libcublas.so.13",
        "/usr/local/cuda/lib64/libcublas.so.12",
        "/usr/local/cuda/lib64/libcublas.so",
        "libcublas.so.13",
        "libcublas.so.12",
        "libcublas.so",
    ]);

    // 3. Probe installed engine binaries on PATH
    let engine_bins = [
        "vllm",
        "sglang",
        "llama-server",
        "tensorfold-native",
        "trtllm-serve",
        "mlx_lm.server",
    ];
    let mut engines_found = serde_json::Map::new();
    for bin in engine_bins {
        let found = find_on_path(bin).map(|p| p.display().to_string());
        engines_found.insert(bin.to_owned(), json!(found));
    }

    // 4. Probe Python connectors
    let python_bin = python_override
        .or_else(|| env::var("SHARDIOKV_PYTHON").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| "python3".to_owned());
    let py_modules = [
        "shardiokv_vllm",
        "shardiokv_sglang",
        "shardiokv_trtllm",
        "shardiokv_llamacpp",
        "shardiokv_tensorfold",
        "shardiokv_mlx",
        "shardiokv_calibrate",
    ];
    let (py_ok, py_results) = probe_python_modules(&python_bin, &py_modules);
    let mut py_map = serde_json::Map::new();
    for (m, present) in &py_results {
        py_map.insert(m.clone(), json!(present));
    }

    let report = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "arch": env::consts::ARCH,
        "os": env::consts::OS,
        "daemon": daemon_info,
        "cuda": {
            "driver": libcuda,
            "cudart_ipc": libcudart,
            "cublas_kvtc": libcublas,
        },
        "engines_on_path": engines_found,
        "python": {
            "interpreter": python_bin,
            "available": py_ok,
            "modules": py_map,
        }
    });

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
        return;
    }

    println!(
        "Shardio KV Doctor (v{}, {}/{})",
        env!("CARGO_PKG_VERSION"),
        env::consts::OS,
        env::consts::ARCH
    );
    println!();

    // Daemon
    if daemon_ok {
        let codec = daemon_info
            .get("active_codec")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let cap_mib = daemon_info
            .get("l1_capacity_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0) as f64
            / (1024.0 * 1024.0);
        let sock_str = daemon_info
            .get("socket")
            .and_then(Value::as_str)
            .unwrap_or("-");
        println!(
            "  [ok]   Daemon         running at {sock_str} (codec={codec}, L1={cap_mib:.0} MiB)"
        );
    } else {
        let sock_str = socket
            .as_deref()
            .map(Path::display)
            .map(|d| d.to_string())
            .unwrap_or_else(|| "(unset)".to_owned());
        println!(
            "  [info] Daemon         not running at {sock_str} (use `shardiokv serve` or `shardiokv run -- ...`)"
        );
    }

    // CUDA
    let fmt_lib = |opt: &Option<String>| -> (&str, String) {
        match opt {
            Some(p) => ("[ok]  ", p.clone()),
            None => ("[info]", "not found (CPU fallback active)".to_owned()),
        }
    };
    let (st_drv, msg_drv) = fmt_lib(&libcuda);
    let (st_rt, msg_rt) = fmt_lib(&libcudart);
    let (st_bl, msg_bl) = fmt_lib(&libcublas);
    println!("  {st_drv} CUDA driver    {msg_drv}");
    println!("  {st_rt} CUDA IPC       {msg_rt}");
    println!("  {st_bl} cuBLAS KVTC    {msg_bl}");

    // Engines
    let found_list: Vec<String> = engine_bins
        .iter()
        .filter_map(|b| find_on_path(b).map(|p| format!("{b} ({})", p.display())))
        .collect();
    if found_list.is_empty() {
        println!(
            "  [info] Engines        none on PATH (pass full path to `shardiokv run -- /path/to/engine ...`)"
        );
    } else {
        println!("  [ok]   Engines        {}", found_list.join(", "));
    }

    // Python connectors
    let installed_mods: Vec<&str> = py_results
        .iter()
        .filter(|(_, ok)| *ok)
        .map(|(m, _)| m.as_str())
        .collect();
    if !py_ok {
        println!("  [warn] Python         interpreter `{python_bin}` not executable");
    } else if installed_mods.is_empty() {
        println!(
            "  [info] Python ({python_bin})  no shardiokv_* modules installed (`pip install shardiokv` in your engine venv)"
        );
    } else {
        println!(
            "  [ok]   Python ({python_bin})  {}",
            installed_mods.join(", ")
        );
    }
}
