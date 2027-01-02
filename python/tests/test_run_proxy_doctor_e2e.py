"""End-to-end tests for `shardiokv run`, `shardiokv proxy`, `shardiokv doctor`, and `from_env()`."""

from __future__ import annotations

import http.server
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _find_shardiokv_bin() -> Path:
    env_bin = os.environ.get("SHARDIOKV_DAEMON_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for cand in (
        REPO_ROOT / "target" / "release" / "shardiokv",
        REPO_ROOT / "target-ci" / "release" / "shardiokv",
        REPO_ROOT / "target" / "debug" / "shardiokv",
        REPO_ROOT / "target-ci" / "debug" / "shardiokv",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise unittest.SkipTest("shardiokv binary not built yet")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_tcp(port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"port {port} did not become ready within {timeout}s")


class TestRunProxyDoctorE2E(unittest.TestCase):
    def test_run_dry_run_all_engines(self) -> None:
        skv = _find_shardiokv_bin()

        # 1. vLLM
        out = subprocess.check_output(
            [
                str(skv),
                "run",
                "--codec",
                "turboquant35",
                "--chunk-blocks",
                "8",
                "--dry-run",
                "--",
                "vllm",
                "serve",
                "Qwen/Qwen3-8B",
            ],
            text=True,
        )
        plan = json.loads(out)
        self.assertEqual(plan["engine"], "vllm")
        self.assertEqual(plan["codec"], "TurboQuant35")
        self.assertIn("--kv-transfer-config", plan["argv"])
        cfg = json.loads(plan["argv"][plan["argv"].index("--kv-transfer-config") + 1])
        self.assertEqual(cfg["kv_connector"], "ShardioKVConnector")
        self.assertEqual(cfg["kv_connector_extra_config"]["codec"], "TurboQuant35")
        self.assertEqual(cfg["kv_connector_extra_config"]["chunk_blocks"], 8)

        # 2. SGLang
        out = subprocess.check_output(
            [
                str(skv),
                "run",
                "--codec",
                "fp8",
                "--dry-run",
                "--",
                "python3",
                "-m",
                "sglang.launch_server",
                "--model-path",
                "Qwen/Qwen3-8B",
            ],
            text=True,
        )
        plan = json.loads(out)
        self.assertEqual(plan["engine"], "sglang")
        self.assertIn("--enable-hierarchical-cache", plan["argv"])
        self.assertIn("--hicache-storage-backend", plan["argv"])
        cfg = json.loads(
            plan["argv"][plan["argv"].index("--hicache-storage-backend-extra-config") + 1]
        )
        self.assertEqual(cfg["class_name"], "ShardioHiCacheStorage")
        self.assertEqual(cfg["codec"], "Fp8E4m3")

        # 3. llama-server
        out = subprocess.check_output(
            [str(skv), "run", "--dry-run", "--", "llama-server", "-m", "model.gguf"],
            text=True,
        )
        plan = json.loads(out)
        self.assertEqual(plan["engine"], "llamacpp")
        self.assertIn("--slots", plan["argv"])
        self.assertIn("--slot-save-path", plan["argv"])
        idx = plan["argv"].index("--cache-ram")
        self.assertEqual(plan["argv"][idx + 1], "0")

        out_explicit = subprocess.check_output(
            [
                str(skv),
                "run",
                "--dry-run",
                "--",
                "llama-server",
                "-m",
                "model.gguf",
                "--cache-ram",
                "2048",
            ],
            text=True,
        )
        plan_explicit = json.loads(out_explicit)
        self.assertEqual(plan_explicit["argv"].count("--cache-ram"), 1)
        idx_exp = plan_explicit["argv"].index("--cache-ram")
        self.assertEqual(plan_explicit["argv"][idx_exp + 1], "2048")

        # 4. tensorfold-native
        out = subprocess.check_output(
            [str(skv), "run", "--dry-run", "--", "tensorfold-native", "serve", "--model", "m"],
            text=True,
        )
        plan = json.loads(out)
        self.assertEqual(plan["engine"], "tensorfold")
        self.assertIn("--prompt-cache-disk", plan["argv"])
        self.assertIn("--cache-salt-per-key", plan["argv"])

    def test_run_managed_daemon_and_from_env_roundtrip(self) -> None:
        skv = _find_shardiokv_bin()
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "python")

        child_code = """
import json, os, pathlib
from shardiokv_mlx import ShardioMlxCache
from shardiokv_trtllm import ShardioTrtLlmConfig
from shardiokv_llamacpp import ShardioLlamaCppBridge
from shardiokv_tensorfold import ShardioTensorFoldBridge

sock = os.environ["SHARDIOKV_SOCKET"]
tok = os.environ["SHARDIOKV_TOKEN_FILE"]
assert pathlib.Path(sock).exists()
assert pathlib.Path(tok).exists()

trt_cfg = ShardioTrtLlmConfig.from_env(model_id="demo-trt")
assert trt_cfg.socket_path == sock
assert trt_cfg.codec == "Fp8E4m3"

llama_b = ShardioLlamaCppBridge.from_env(slot_save_path="/tmp/dummy-slots")
assert llama_b.socket_path == sock

tf_b = ShardioTensorFoldBridge.from_env(prompt_cache_dir="/tmp/dummy-tf")
assert tf_b.socket_path == sock

cache = ShardioMlxCache.from_env(model_id="demo-mlx")
payload = bytes(range(256)) * 64
raw_b, comp_b = cache.save_layers(token_ids=[1, 2, 3, 4], layers=[(0, "RecurrentState", payload)], cache_salt=b"u1")
restored = cache.load_layers(token_ids=[1, 2, 3, 4], layer_specs=[(0, "RecurrentState", len(payload))], cache_salt=b"u1")
assert restored[0] == payload
print(json.dumps({"socket": sock, "raw": raw_b, "comp": comp_b, "ok": True}))
"""
        out = subprocess.check_output(
            [
                str(skv),
                "run",
                "--codec",
                "fp8",
                "--l1-mib",
                "64",
                "--",
                sys.executable,
                "-c",
                child_code,
            ],
            env=env,
            text=True,
        )
        res = json.loads(out.strip().splitlines()[-1])
        self.assertTrue(res["ok"])
        self.assertFalse(Path(res["socket"]).exists())

    def test_doctor_json(self) -> None:
        skv = _find_shardiokv_bin()
        out = subprocess.check_output(
            [str(skv), "doctor", "--python", sys.executable, "--json"],
            text=True,
        )
        report = json.loads(out)
        self.assertIn("version", report)
        self.assertIn("cuda", report)
        self.assertIn("python", report)
        self.assertTrue(report["python"]["available"])

    def test_proxy_salt_from_bearer_and_sse_streaming(self) -> None:
        skv = _find_shardiokv_bin()
        received: List[Dict[str, Any]] = []

        class MockUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append(body)
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for tok in ("hello", " world"):
                        chunk = f'data: {{"choices":[{{"delta":{{"content":"{tok}"}}}}]}}\n\n'.encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    resp = json.dumps({"echo_salt": body.get("cache_salt")}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)

        upstream_port = _free_port()
        proxy_port = _free_port()
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", upstream_port), MockUpstream)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()

        proxy = subprocess.Popen(
            [
                str(skv),
                "proxy",
                "--listen",
                f"127.0.0.1:{proxy_port}",
                "--upstream",
                f"http://127.0.0.1:{upstream_port}",
                "--engine",
                "vllm",
                "--salt-from-bearer",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_tcp(proxy_port)

            def post_chat(
                headers: Dict[str, str], payload: Dict[str, Any]
            ) -> Tuple[Dict[str, str], bytes]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", **headers},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return dict(resp.headers.items()), resp.read()

            hdrs_a1, body_a1 = post_chat(
                {"Authorization": "Bearer secret-key-alpha"},
                {"messages": [{"role": "user", "content": "hi"}]},
            )
            _, body_a2 = post_chat(
                {"Authorization": "Bearer secret-key-alpha"},
                {"messages": [{"role": "user", "content": "hi"}]},
            )
            _, body_b = post_chat(
                {"Authorization": "Bearer secret-key-beta"},
                {"messages": [{"role": "user", "content": "hi"}]},
            )
            _, body_explicit = post_chat(
                {"Authorization": "Bearer secret-key-alpha", "X-Shardio-Cache-Salt": "org-42"},
                {"messages": [{"role": "user", "content": "hi"}]},
            )

            salt_a1 = json.loads(body_a1)["echo_salt"]
            salt_a2 = json.loads(body_a2)["echo_salt"]
            salt_b = json.loads(body_b)["echo_salt"]
            salt_exp = json.loads(body_explicit)["echo_salt"]

            self.assertEqual(salt_a1, salt_a2)
            self.assertNotEqual(salt_a1, salt_b)
            self.assertNotIn("alpha", salt_a1)
            self.assertEqual(len(salt_a1), 32)
            self.assertEqual(salt_exp, "org-42")
            self.assertEqual(hdrs_a1.get("X-Shardio-Salt-Applied"), "1")

            _, sse_raw = post_chat(
                {"Authorization": "Bearer secret-key-alpha"},
                {"messages": [{"role": "user", "content": "stream"}], "stream": True},
            )
            sse_text = sse_raw.decode("utf-8")
            self.assertIn('"hello"', sse_text)
            self.assertIn('" world"', sse_text)
            self.assertIn("[DONE]", sse_text)
        finally:
            proxy.terminate()
            proxy.wait(timeout=5)
            httpd.shutdown()
            httpd.server_close()

    def test_proxy_llamacpp_transparent_slot_persistence_across_restart(self) -> None:
        skv = _find_shardiokv_bin()
        with tempfile.TemporaryDirectory(prefix="skv_proxy_llama_") as tmpdir:
            tmp = Path(tmpdir)
            sock = tmp / "s.sock"
            tok = tmp / "launch.token"
            tok.write_text("a" * 64 + "\n", encoding="utf-8")
            os.chmod(tok, 0o600)
            slot_dir = tmp / "slots"
            slot_dir.mkdir(mode=0o700)

            daemon = subprocess.Popen(
                [
                    str(skv),
                    "serve",
                    "--socket",
                    str(sock),
                    "--token-file",
                    str(tok),
                    "--l1-mib",
                    "64",
                    "--codec",
                    "passthrough",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            for _ in range(100):
                if sock.exists():
                    break
                time.sleep(0.05)
            self.assertTrue(sock.exists())

            slot_state: Dict[str, Any] = {
                "n_past": 0,
                "blob": b"",
                "erase_calls": 0,
                "seen_cache_prompt": [],
            }

            class MockLlamaServer(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    return

                def do_GET(self) -> None:
                    if self.path == "/slots":
                        resp = json.dumps([{"id": 0, "n_past": slot_state["n_past"]}]).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(resp)))
                        self.end_headers()
                        self.wfile.write(resp)
                    else:
                        self.send_response(404)
                        self.end_headers()

                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if self.path.startswith("/slots/0?action=save"):
                        fpath = slot_dir / body["filename"]
                        fpath.write_bytes(slot_state["blob"])
                        resp = json.dumps({"n_saved": slot_state["n_past"]}).encode("utf-8")
                    elif self.path.startswith("/slots/0?action=restore"):
                        fpath = slot_dir / body["filename"]
                        slot_state["blob"] = fpath.read_bytes()
                        slot_state["n_past"] = 1024
                        resp = json.dumps({"n_restored": 1024}).encode("utf-8")
                    elif self.path.startswith("/slots/0?action=erase"):
                        slot_state["erase_calls"] += 1
                        slot_state["n_past"] = 0
                        slot_state["blob"] = b""
                        resp = json.dumps({"id_slot": 0, "n_erased": 1024}).encode("utf-8")
                    elif self.path == "/v1/chat/completions":
                        slot_state["seen_cache_prompt"].append(body.get("cache_prompt"))
                        if body.get("cache_prompt") is False:
                            cache_n = 0
                            slot_state["n_past"] = 16
                            slot_state["blob"] = b"SHORT"
                        else:
                            assert body.get("cache_prompt") is True
                            assert body.get("id_slot") == 0
                            cache_n = slot_state["n_past"]
                            slot_state["n_past"] = 1024
                            slot_state["blob"] = (
                                b"LLAMA_SLOT_KV_STATE_BYTES:"
                                + body["messages"][0]["content"][:64].encode("utf-8") * 128
                            )
                        resp = json.dumps({"timings": {"cache_n": cache_n}}).encode("utf-8")
                    else:
                        self.send_response(404)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)

            upstream_port = _free_port()
            proxy_port = _free_port()
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", upstream_port), MockLlamaServer)
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()

            proxy = subprocess.Popen(
                [
                    str(skv),
                    "proxy",
                    "--listen",
                    f"127.0.0.1:{proxy_port}",
                    "--upstream",
                    f"http://127.0.0.1:{upstream_port}",
                    "--engine",
                    "llamacpp",
                    "--slot-save-path",
                    str(slot_dir),
                    "--model-id",
                    "mock-gguf",
                    "--salt-from-bearer",
                    "--socket",
                    str(sock),
                    "--token-file",
                    str(tok),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                _wait_tcp(proxy_port)
                long_doc = "Shared system context document block. " * 100

                def call(bearer: str, question: str) -> Tuple[str, int]:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                        data=json.dumps(
                            {
                                "messages": [
                                    {"role": "system", "content": long_doc},
                                    {"role": "user", "content": question},
                                ]
                            }
                        ).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {bearer}",
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        status_hdr = resp.headers.get("X-Shardio-Cache-Status", "")
                        data = json.loads(resp.read().decode("utf-8"))
                        return status_hdr, int(data["timings"]["cache_n"])

                # 1. Cold request (tenant A) -> MISS, saved into shardiokv
                st1, cn1 = call("tenant-a", "Question 1?")
                self.assertEqual(st1, "MISS")
                self.assertEqual(cn1, 0)

                # 2. Simulate full cold llama-server restart (VRAM wiped!)
                slot_state["n_past"] = 0
                slot_state["blob"] = b""

                # 3. Warm request (tenant A) -> proxy detects empty slot, restores from shardiokv -> HIT!
                st2, cn2 = call("tenant-a", "Question 2?")
                self.assertEqual(st2, "HIT")
                self.assertEqual(cn2, 1024)

                # 4. Cross-tenant isolation (tenant B, same doc) WITHOUT wiping slot 0:
                #    tenant A's KV is STILL LIVE (n_past=1024), so the proxy MUST erase slot 0
                #    before forwarding tenant B -> MISS with cache_n == 0!
                self.assertEqual(slot_state["n_past"], 1024)
                st3, cn3 = call("tenant-b", "Question 2?")
                self.assertEqual(st3, "MISS")
                self.assertEqual(cn3, 0)
                self.assertGreaterEqual(slot_state["erase_calls"], 1)

                # 5. Short salted prompt (< min_prefix_chars) while tenant B is live in slot 0:
                #    proxy MUST disable cache_prompt and invalidate slot tracking so tenant A
                #    cannot hit tenant B's live slot and tenant B won't get a stale HIT-RESIDENT.
                short_req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "messages": [{"role": "user", "content": "hi"}],
                            "cache_prompt": True,
                        }
                    ).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": "Bearer tenant-a",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(short_req, timeout=15) as sresp:
                    self.assertEqual(sresp.headers.get("X-Shardio-Cache-Status"), "BYPASS")
                    sdata = json.loads(sresp.read().decode("utf-8"))
                    self.assertEqual(int(sdata["timings"]["cache_n"]), 0)
                self.assertIs(slot_state["seen_cache_prompt"][-1], False)

                # 6. Prometheus /shardiokv/metrics endpoint reports proxy + live daemon counters
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{proxy_port}/shardiokv/metrics", timeout=10
                ) as mresp:
                    mtext = mresp.read().decode("utf-8")
                    self.assertIn("shardiokv_proxy_requests_total 4", mtext)
                    self.assertIn("shardiokv_proxy_cache_hits_total 1", mtext)
                    self.assertIn("shardiokv_proxy_cache_misses_total 2", mtext)
                    self.assertIn("shardiokv_proxy_salt_injected_total 4", mtext)
                    self.assertIn("shardiokv_l1_capacity_bytes", mtext)
            finally:
                proxy.terminate()
                proxy.wait(timeout=5)
                httpd.shutdown()
                httpd.server_close()
                daemon.terminate()
                daemon.wait(timeout=5)

    def test_proxy_llamacpp_erase_failure_fails_closed_on_cache_prompt(self) -> None:
        """If POST /slots/{id}?action=erase fails on a cross-tenant MISS, proxy MUST force
        cache_prompt=false (overriding client cache_prompt=true) and skip saving the slot."""
        skv = _find_shardiokv_bin()
        with tempfile.TemporaryDirectory(prefix="skv_proxy_erase_fail_") as tmpdir:
            tmp = Path(tmpdir)
            sock = tmp / "s.sock"
            tok = tmp / "launch.token"
            tok.write_text("b" * 64 + "\n", encoding="utf-8")
            os.chmod(tok, 0o600)
            slot_dir = tmp / "slots"
            slot_dir.mkdir(mode=0o700)

            daemon = subprocess.Popen(
                [
                    str(skv),
                    "serve",
                    "--socket",
                    str(sock),
                    "--token-file",
                    str(tok),
                    "--l1-mib",
                    "64",
                    "--codec",
                    "passthrough",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            for _ in range(100):
                if sock.exists():
                    break
                time.sleep(0.05)
            self.assertTrue(sock.exists())

            obs: Dict[str, Any] = {"cache_prompt": None, "save_calls": 0, "erase_calls": 0}

            class MockBrokenEraseLlamaServer(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    return

                def do_GET(self) -> None:
                    if self.path == "/slots":
                        resp = json.dumps([{"id": 0, "n_past": 512}]).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(resp)))
                        self.end_headers()
                        self.wfile.write(resp)
                    else:
                        self.send_response(404)
                        self.end_headers()

                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if self.path.startswith("/slots/0?action=erase"):
                        obs["erase_calls"] += 1
                        resp = json.dumps({"error": "erase unsupported"}).encode("utf-8")
                        self.send_response(500)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(resp)))
                        self.end_headers()
                        self.wfile.write(resp)
                        return
                    if self.path.startswith("/slots/0?action=save"):
                        obs["save_calls"] += 1
                        resp = json.dumps({"n_saved": 512}).encode("utf-8")
                    elif self.path == "/v1/chat/completions":
                        obs["cache_prompt"] = body.get("cache_prompt")
                        resp = json.dumps({"timings": {"cache_n": 0}}).encode("utf-8")
                    else:
                        self.send_response(404)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)

            upstream_port = _free_port()
            proxy_port = _free_port()
            httpd = http.server.ThreadingHTTPServer(
                ("127.0.0.1", upstream_port), MockBrokenEraseLlamaServer
            )
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()

            proxy = subprocess.Popen(
                [
                    str(skv),
                    "proxy",
                    "--listen",
                    f"127.0.0.1:{proxy_port}",
                    "--upstream",
                    f"http://127.0.0.1:{upstream_port}",
                    "--engine",
                    "llamacpp",
                    "--slot-save-path",
                    str(slot_dir),
                    "--model-id",
                    "mock-gguf",
                    "--salt-from-bearer",
                    "--socket",
                    str(sock),
                    "--token-file",
                    str(tok),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                _wait_tcp(proxy_port)
                long_doc = "Sensitive tenant context block. " * 100
                req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "messages": [
                                {"role": "system", "content": long_doc},
                                {"role": "user", "content": "Question?"},
                            ],
                            "cache_prompt": True,
                        }
                    ).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": "Bearer tenant-b",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    self.assertEqual(resp.headers.get("X-Shardio-Cache-Status"), "MISS")
                    self.assertIsNone(resp.headers.get("X-Shardio-Cache-Saved"))
                self.assertEqual(obs["erase_calls"], 1)
                self.assertIs(obs["cache_prompt"], False)
                self.assertEqual(obs["save_calls"], 0)
            finally:
                proxy.terminate()
                proxy.wait(timeout=5)
                httpd.shutdown()
                httpd.server_close()
                daemon.terminate()
                daemon.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
