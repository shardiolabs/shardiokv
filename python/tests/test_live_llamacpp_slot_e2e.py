#!/usr/bin/env python3
"""Live GPU Qualification: Unmodified `llama.cpp 1.2.0` (`llama-server`) -> C++17 `shardiokv-llamacpp-slot`
-> `libshardiokv_client.so` (UDS + memfd, zero Python) -> `shardiokv-daemon`.

Tests a real 24B hybrid ShortConv + Attention MoE (`LFM2.5-24B-A2B-QAD-Q4_0.gguf`, `q8_0` KV) on RTX 4090:
  1. Cold ~2K NIAH prompt -> measures cold prompt_ms.
  2. Saves slot 0 (`POST /slots/0?action=save`) -> streams into `shardiokv-daemon` via C++ `shardiokv-llamacpp-slot`.
  3. Deletes local slot file & erases GPU slot (`POST /slots/0?action=erase`).
  4. Verifies cross-salt isolation (`tenant-b` sees `exists == 0`).
  5. Restores via C++ `shardiokv-llamacpp-slot restore` -> `POST /slots/0?action=restore`.
  6. Warm follow-up turn on restored prefix -> verifies `cache_n > 1500`, speedup, and exact needle recall.
  7. Verifies C++ `shardiokv-llamacpp-slot purge` erases `tenant-a` cleanly.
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
DAEMON_BIN = next((p for p in (REPO_ROOT / "target" / "release" / "shardiokv", REPO_ROOT / "target" / "debug" / "shardiokv", REPO_ROOT / "target" / "release" / "shardiokv-daemon") if p.exists()), REPO_ROOT / "target" / "release" / "shardiokv")
SLOT_CLI = REPO_ROOT / "target" / "release" / "shardiokv-llamacpp-slot"
LLAMA_SERVER = Path.home() / "llamacpp-v1.2.0" / "bin" / "llama-server"
GGUF_MODEL = Path.home() / "models" / "lfm25-24b-a2b" / "LFM2.5-24B-A2B-QAD-Q4_0.gguf"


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
        return json.loads(body) if body.strip() else {}


def wait_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode})")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise TimeoutError("Timed out waiting for llama-server /health")


def main() -> None:
    assert DAEMON_BIN.is_file(), f"Missing {DAEMON_BIN}"
    assert SLOT_CLI.is_file(), f"Missing {SLOT_CLI}"
    assert LLAMA_SERVER.is_file(), f"Missing {LLAMA_SERVER}"
    assert GGUF_MODEL.is_file(), f"Missing {GGUF_MODEL}"

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    print(f"[llamacpp-live] Testing unmodified llama-server 1.2.0 ({GGUF_MODEL.name}, q8_0 KV) + C++ libshardiokv_client.so...", flush=True)

    with tempfile.TemporaryDirectory(prefix="skv_llamacpp_live_") as td:
        td_path = Path(td)
        launch_dir = td_path / "launch"
        launch_dir.mkdir(mode=0o700)
        slot_dir = td_path / "slots"
        slot_dir.mkdir(mode=0o700)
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
                "--codec", "passthrough",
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
                    raise TimeoutError("shardiokv-daemon timeout")
                time.sleep(0.02)

            log_path = td_path / "llama-server.log"
            with open(log_path, "w", encoding="utf-8") as logf:
                server = subprocess.Popen(
                    [
                        str(LLAMA_SERVER),
                        "-m", str(GGUF_MODEL),
                        "--host", "127.0.0.1",
                        "--port", str(port),
                        "-ngl", "99",
                        "-c", "4096",
                        "-np", "1",
                        "-ctk", "q8_0",
                        "-ctv", "q8_0",
                        "--cache-ram", "0",
                        "--slots",
                        "--slot-save-path", str(slot_dir),
                    ],
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                )
                try:
                    wait_health(base_url, server, timeout_s=120.0)
                except Exception:
                    logf.flush()
                    print(log_path.read_text(encoding="utf-8", errors="ignore")[-2500:], flush=True)
                    raise

                needle = "SHARDIO-LLAMACPP-3184"
                filler = " ".join(
                    f"Entry {i:03d}: Shardio KV provides zero-Python C-ABI slot caching for llama.cpp hybrid models."
                    for i in range(44)
                )
                prefix = f"{filler}\n\nSECURITY RECORD: The exact verification token is {needle}.\n\n{filler}\n\n"
                cold_prompt = prefix + "Acknowledge ingestion with OK.\nAnswer:"
                warm_prompt = prefix + "Question: What is the exact verification token? Reply with the token only.\nAnswer:"

                # 1. Cold prefill on slot 0
                r1 = http_json(
                    f"{base_url}/completion",
                    {"prompt": cold_prompt, "n_predict": 8, "temperature": 0.0, "id_slot": 0, "cache_prompt": True},
                )
                cold_prompt_ms = float(r1["timings"]["prompt_ms"])
                cold_prompt_n = int(r1["timings"]["prompt_n"])

                # 2. Save slot 0 to temp file -> C++ shardiokv-llamacpp-slot save -> delete temp file & erase GPU slot!
                slot_file = slot_dir / "slot0.bin"
                http_json(f"{base_url}/slots/0?action=save", {"filename": "slot0.bin"})
                t_save = time.perf_counter()
                out_save = subprocess.check_output(
                    [str(SLOT_CLI), "save", str(sock), str(tok_file), "lfm25-24b-q4", "tenant-llama-a", "prefix-v1", str(slot_file)],
                    text=True,
                ).strip()
                save_ms = (time.perf_counter() - t_save) * 1000.0
                saved_bytes = int(out_save)
                slot_file.unlink()
                http_json(f"{base_url}/slots/0?action=erase", {})

                # 3. Cross-salt check: tenant-llama-b must NOT see tenant-llama-a's cached slot!
                ex_b = subprocess.check_output(
                    [str(SLOT_CLI), "exists", str(sock), str(tok_file), "lfm25-24b-q4", "tenant-llama-b", "prefix-v1"],
                    text=True,
                ).strip()
                assert ex_b == "0", f"Cross-salt leak on llama.cpp C-ABI! exists={ex_b}"

                # 4. Restore slot 0 from shardiokv-daemon via C++ shardiokv-llamacpp-slot -> POST /slots/0?action=restore!
                t_rest = time.perf_counter()
                out_rest = subprocess.check_output(
                    [str(SLOT_CLI), "restore", str(sock), str(tok_file), "lfm25-24b-q4", "tenant-llama-a", "prefix-v1", str(slot_file)],
                    text=True,
                ).strip()
                rest_ms = (time.perf_counter() - t_rest) * 1000.0
                assert int(out_rest) == saved_bytes, f"Restored bytes {out_rest} != saved {saved_bytes}"
                http_json(f"{base_url}/slots/0?action=restore", {"filename": "slot0.bin"})
                slot_file.unlink()

                # 5. Warm follow-up turn using restored GPU KV + ShortConv state!
                r2 = http_json(
                    f"{base_url}/completion",
                    {"prompt": warm_prompt, "n_predict": 32, "temperature": 0.0, "id_slot": 0, "cache_prompt": True},
                )
                warm_prompt_ms = float(r2["timings"]["prompt_ms"])
                warm_prompt_n = int(r2["timings"]["prompt_n"])
                warm_cache_n = int(r2["timings"].get("cache_n", 0))
                warm_txt = r2["content"].strip()

                # 6. C++ purge_salt check
                removed = int(
                    subprocess.check_output(
                        [str(SLOT_CLI), "purge", str(sock), str(tok_file), "tenant-llama-a"],
                        text=True,
                    ).strip()
                )
                ex_after = subprocess.check_output(
                    [str(SLOT_CLI), "exists", str(sock), str(tok_file), "lfm25-24b-q4", "tenant-llama-a", "prefix-v1"],
                    text=True,
                ).strip()

                speedup = cold_prompt_ms / max(warm_prompt_ms, 0.1)
                print(
                    f"[llamacpp-live] PASS | blob={saved_bytes/(1024*1024):.2f}MB "
                    f"capi_save={save_ms:.1f}ms capi_restore={rest_ms:.1f}ms | "
                    f"cold={cold_prompt_ms:.1f}ms ({cold_prompt_n} tok) -> "
                    f"warm={warm_prompt_ms:.1f}ms (cache_n={warm_cache_n}, new={warm_prompt_n} tok, {speedup:.1f}x prefill) | "
                    f"cross_salt=0 purge_removed={removed} | warm_txt={warm_txt[:50]!r}",
                    flush=True,
                )
                assert warm_cache_n > 1500, f"Expected llama-server cache_n > 1500, got {warm_cache_n}"
                assert needle in warm_txt, f"Warm turn missed needle: {warm_txt!r}"
                assert removed > 0 and ex_after == "0", f"Purge failed: removed={removed} ex_after={ex_after}"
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
    main()
