#!/usr/bin/env python3
"""Live GPU Qualification: SGLang 1.0.1 HiCacheStorage (`ShardioHiCacheStorage`) -> `shardiokv-daemon`.

Proves zero-ABI SGLang 1.0.1 integration on real GPU hardware (`Qwen/Qwen3-1.7B`):
  1. Launches `shardiokv-daemon` over private UDS + `memfd`.
  2. Launches real `sglang.launch_server` with `--enable-hierarchical-cache`,
     `--hicache-storage-backend dynamic`, `--hicache-write-policy write_through`.
  3. Cold NIAH request (~1.6K tokens) -> persists compressed KV to `shardiokv-daemon`.
  4. `POST /flush_cache` evicts SGLang GPU + L2 host cache completely.
  5. Warm NIAH request -> restores from `shardiokv-daemon` (lookup_hits > 0) with exact recall!
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from shardiokv_vllm.client import ShardioKvClient

DAEMON_BIN = next((p for p in (REPO_ROOT / "target" / "release" / "shardiokv", REPO_ROOT / "target" / "debug" / "shardiokv", REPO_ROOT / "target" / "release" / "shardiokv-daemon") if p.exists()), REPO_ROOT / "target" / "release" / "shardiokv")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(url: str, payload: dict | None = None, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        if not body.strip():
            return {}
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return {"raw": body.strip()}


def wait_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang server exited early (rc={proc.returncode})")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("Timed out waiting for SGLang /health")


def run_live_sglang(kv_cache_dtype: str = "auto", codec: str = "turboquant35") -> None:
    model_id = "Qwen/Qwen3-1.7B"
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    print(f"\n[sglang-live] Testing SGLang 1.0.1 ({model_id}, kv_cache_dtype={kv_cache_dtype}, codec={codec})...", flush=True)

    with tempfile.TemporaryDirectory(prefix="skv_sglang_live_") as td:
        launch_dir = Path(td) / "launch"
        launch_dir.mkdir(mode=0o700)
        sock = launch_dir / "shardiokv.sock"
        tok_file = launch_dir / "launch.token"
        tok = secrets.token_hex(32)
        tok_file.write_text(tok + "\n", encoding="utf-8")
        os.chmod(tok_file, 0o600)

        daemon = subprocess.Popen(
            [
                str(DAEMON_BIN),
                "--socket", str(sock),
                "--token-file", str(tok_file),
                "--l1-mib", "2048",
                "--codec", codec,
                "--retention", "standard",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        server = None
        try:
            deadline = time.monotonic() + 10.0
            while not sock.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("shardiokv-daemon socket timeout")
                time.sleep(0.02)

            admin = ShardioKvClient(sock, tok, timeout_s=30.0)
            codec_wire = "TurboQuant35" if codec == "turboquant35" else "Passthrough"
            admin.hello(
                engine_id="sglang-live-observer",
                layout={
                    "engine_kind": "sglang",
                    "dtype": "bf16",
                    "layout_tag": "HICACHE_PAGE",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": 128,
                    "n_kv_heads": 8,
                },
                preferred_codec=codec_wire,
            )

            extra_cfg = json.dumps(
                {
                    "backend_name": "shardiokv",
                    "module_path": "shardiokv_sglang.hicache",
                    "class_name": "ShardioHiCacheStorage",
                    "socket_path": str(sock),
                    "token_file": str(tok_file),
                    "codec": codec_wire,
                    "head_dim": 128,
                    "n_kv_heads": 8,
                    "cache_salt": "sglang-live-tenant-a",
                }
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{REPO_ROOT / 'python'}:{env.get('PYTHONPATH', '')}"
            sgl_cmd = [
                sys.executable, "-m", "sglang.launch_server",
                "--model-path", model_id,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--dtype", "bfloat16",
                "--kv-cache-dtype", kv_cache_dtype,
                "--context-length", "4096",
                "--mem-fraction-static", "0.55",
                "--page-size", "64",
                "--enable-hierarchical-cache",
                "--hicache-ratio", "1.5",
                "--hicache-write-policy", "write_through",
                "--hicache-storage-backend", "dynamic",
                "--hicache-storage-backend-extra-config", extra_cfg,
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--log-level", "warning",
            ]
            log_path = Path(td) / "sglang.log"
            with open(log_path, "w", encoding="utf-8") as logf:
                server = subprocess.Popen(sgl_cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
                try:
                    wait_health(base_url, server, timeout_s=180.0)
                except Exception:
                    logf.flush()
                    print(log_path.read_text(encoding="utf-8", errors="ignore")[-3000:], flush=True)
                    raise

                needle = "SHARDIO-SGLANG-9931"
                filler = " ".join(
                    f"Record {i:03d}: Shardio KV backs SGLang HiCache L3 over Unix sockets without PyTorch ABI coupling."
                    for i in range(42)
                )
                prompt = (
                    f"{filler}\n\nCRITICAL TOKEN: The verification key is {needle}.\n\n{filler}\n\n"
                    "Question: Repeat the exact verification key only.\nAnswer:"
                )

                # Cold turn -> writes through to shardiokv-daemon
                t0 = time.perf_counter()
                r1 = http_json(
                    f"{base_url}/v1/completions",
                    {"model": model_id, "prompt": prompt, "max_tokens": 32, "temperature": 0.0},
                )
                dt1 = time.perf_counter() - t0
                txt1 = r1["choices"][0]["text"].strip()

                # Give SGLang's async HiCache L3 backup thread a brief moment to flush write-through pages
                time.sleep(1.5)
                m1 = admin.metrics()

                # Flush GPU + L2 host cache completely so ONLY shardiokv-daemon L3 has the pages!
                http_json(f"{base_url}/flush_cache", {})
                time.sleep(0.3)

                hits_before = admin.metrics()["lookup_hits"]
                t1 = time.perf_counter()
                r2 = http_json(
                    f"{base_url}/v1/completions",
                    {"model": model_id, "prompt": prompt, "max_tokens": 32, "temperature": 0.0},
                )
                dt2 = time.perf_counter() - t1
                txt2 = r2["choices"][0]["text"].strip()
                m2 = admin.metrics()
                hits_warm = m2["lookup_hits"] - hits_before

                raw_mb = m2["raw_bytes_stored"] / (1024 * 1024)
                comp_mb = m2["compressed_bytes_stored"] / (1024 * 1024)
                ratio = raw_mb / max(comp_mb, 1e-6)
                print(
                    f"[sglang-live] kv={kv_cache_dtype} cold={dt1:.3f}s warm={dt2:.3f}s "
                    f"hits_warm={hits_warm} stored={comp_mb:.2f}/{raw_mb:.2f}MB ({ratio:.2f}x) "
                    f"cold_txt={txt1[:45]!r} warm_txt={txt2[:45]!r}",
                    flush=True,
                )
                if hits_warm <= 0 or m1["raw_bytes_stored"] <= 0:
                    logf.flush()
                    print("SGLang log tail:\n" + log_path.read_text(encoding="utf-8", errors="ignore")[-2500:], flush=True)
                assert m1["raw_bytes_stored"] > 0, "Expected SGLang HiCache to store KV pages into shardiokv-daemon"
                assert hits_warm > 0, f"Expected SGLang warm lookup_hits > 0 after /flush_cache, got {hits_warm}"
                assert needle in txt1, f"Cold turn missed needle: {txt1!r}"
                assert needle in txt2, f"Warm turn missed needle: {txt2!r}"
                print(f"[sglang-live] PASS ({kv_cache_dtype})", flush=True)
        finally:
            if server is not None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            daemon.terminate()
            try:
                daemon.wait(timeout=5)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait()


if __name__ == "__main__":
    run_live_sglang("auto", "turboquant35")
    run_live_sglang("fp8_e4m3", "turboquant35")
    print("\n=== ALL SGLANG 1.0.1 LIVE QUALIFICATION TESTS PASSED ===", flush=True)
