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
import urllib.error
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
                "n_prompt_tokens": 0,
                "blob": b"",
                "erase_calls": 0,
                "seen_cache_prompt": [],
                "seen_paths": [],
            }

            class MockLlamaServer(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    return

                def do_GET(self) -> None:
                    if self.path == "/slots":
                        # Match llama-server v1.2.0 schema (`n_prompt_tokens`).
                        resp = json.dumps(
                            [
                                {
                                    "id": 0,
                                    "n_prompt_tokens": slot_state["n_prompt_tokens"],
                                    "is_processing": False,
                                }
                            ]
                        ).encode("utf-8")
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
                    raw_body = self.rfile.read(length)
                    body = json.loads(raw_body.decode("utf-8"))
                    if self.path.startswith("/slots/0?action=save"):
                        fpath = slot_dir / body["filename"]
                        fpath.write_bytes(slot_state["blob"])
                        resp = json.dumps({"n_saved": slot_state["n_prompt_tokens"]}).encode("utf-8")
                    elif self.path.startswith("/slots/0?action=restore"):
                        fpath = slot_dir / body["filename"]
                        slot_state["blob"] = fpath.read_bytes()
                        slot_state["n_prompt_tokens"] = 1024
                        resp = json.dumps({"n_restored": 1024}).encode("utf-8")
                    elif self.path.startswith("/slots/0?action=erase"):
                        slot_state["erase_calls"] += 1
                        slot_state["n_prompt_tokens"] = 0
                        slot_state["blob"] = b""
                        resp = json.dumps({"id_slot": 0, "n_erased": 1024}).encode("utf-8")
                    elif self.path in (
                        "/v1/chat/completions",
                        "/completions",
                        "/v1/responses",
                        "/v1/messages",
                        "/infill",
                    ):
                        slot_state["seen_paths"].append(self.path)
                        slot_state["seen_cache_prompt"].append(body.get("cache_prompt"))
                        if body.get("cache_prompt") is False:
                            cache_n = slot_state["n_prompt_tokens"]
                            slot_state["n_prompt_tokens"] = 16
                            slot_state["blob"] = b"UNCACHED"
                        else:
                            assert body.get("cache_prompt") is True
                            assert body.get("id_slot") == 0
                            cache_n = slot_state["n_prompt_tokens"]
                            slot_state["n_prompt_tokens"] = 1024
                            content = (
                                body["messages"][0]["content"]
                                if "messages" in body
                                else body.get("prompt", "")
                            )
                            slot_state["blob"] = (
                                b"LLAMA_SLOT_KV_STATE_BYTES:"
                                + content[:64].encode("utf-8") * 128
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

                # 1b. Repeat request (tenant A) while slot 0 is occupied (`n_prompt_tokens=1024`) -> HIT-RESIDENT!
                st1b, cn1b = call("tenant-a", "Question 1b?")
                self.assertEqual(st1b, "HIT-RESIDENT")
                self.assertEqual(cn1b, 1024)

                # 2. Simulate full cold llama-server restart (VRAM wiped!)
                slot_state["n_prompt_tokens"] = 0
                slot_state["blob"] = b""

                # 3. Warm request (tenant A) -> proxy detects empty slot, restores from shardiokv -> HIT!
                st2, cn2 = call("tenant-a", "Question 2?")
                self.assertEqual(st2, "HIT")
                self.assertEqual(cn2, 1024)

                # 4. Cross-tenant isolation (tenant B, same doc) WITHOUT wiping slot 0:
                #    tenant A's KV is STILL LIVE (`n_prompt_tokens=1024`), so the proxy MUST erase
                #    slot 0 before forwarding tenant B -> MISS with cache_n == 0!
                self.assertEqual(slot_state["n_prompt_tokens"], 1024)
                erase_before = slot_state["erase_calls"]
                st3, cn3 = call("tenant-b", "Question 2?")
                self.assertEqual(st3, "MISS")
                self.assertEqual(cn3, 0)
                self.assertGreater(slot_state["erase_calls"], erase_before)

                # 5. Short salted prompt (< min_prefix_chars) while tenant B is live in slot 0:
                #    proxy MUST erase slot 0, disable cache_prompt, and invalidate slot tracking.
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

                # 5b. Subsequent tenant-B request MUST restore from daemon (`HIT`), NOT stale `HIT-RESIDENT`!
                st_b_after, cn_b_after = call("tenant-b", "Question 3?")
                self.assertEqual(st_b_after, "HIT")
                self.assertEqual(cn_b_after, 1024)

                # 6. Alternate slot-consuming routes (`/v1/responses`, `/v1/messages`, `/infill`)
                #    MUST erase tenant B's live slot, set cache_prompt=false, and invalidate ownership!
                for alt_path, alt_payload in (
                    ("/v1/responses", {"input": "hello", "cache_prompt": True}),
                    ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}]}),
                    ("/infill", {"input_prefix": "def f():", "input_suffix": ""}),
                ):
                    alt_req = urllib.request.Request(
                        f"http://127.0.0.1:{proxy_port}{alt_path}",
                        data=json.dumps(alt_payload).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": "Bearer tenant-a",
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(alt_req, timeout=15) as aresp:
                        self.assertEqual(aresp.headers.get("X-Shardio-Cache-Status"), "BYPASS")
                        adata = json.loads(aresp.read().decode("utf-8"))
                        self.assertEqual(int(adata["timings"]["cache_n"]), 0)
                    self.assertIs(slot_state["seen_cache_prompt"][-1], False)

                # Subsequent tenant-B request after `/infill` MUST still restore (`HIT`), never stale `HIT-RESIDENT`!
                st_b_after_alt, cn_b_after_alt = call("tenant-b", "Question 4?")
                self.assertEqual(st_b_after_alt, "HIT")
                self.assertEqual(cn_b_after_alt, 1024)

                # 7. UTF-8 BOM JSON on `/completions` is parsed & isolated cleanly (tenant-c -> MISS, cache_n=0).
                bom_payload = b"\xef\xbb\xbf" + json.dumps({"prompt": long_doc}).encode("utf-8")
                bom_req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}/completions",
                    data=bom_payload,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": "Bearer tenant-c",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(bom_req, timeout=15) as bresp:
                    self.assertEqual(bresp.headers.get("X-Shardio-Cache-Status"), "MISS")
                    bdata = json.loads(bresp.read().decode("utf-8"))
                    self.assertEqual(int(bdata["timings"]["cache_n"]), 0)

                # 8. Unparseable / empty / non-object / multipart bodies MUST fail closed with HTTP 400.
                for bad_body in (b"", b"not-json", b"[1, 2, 3]", b"--boundary\r\nContent-Disposition: form-data"):
                    bad_req = urllib.request.Request(
                        f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                        data=bad_body,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": "Bearer tenant-a",
                        },
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(bad_req, timeout=10)
                    self.assertEqual(ctx.exception.code, 400)

                # 9. Client-facing POST /slots/0?action=erase MUST be blocked with HTTP 403.
                slot_mut_req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}/slots/0?action=erase",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(slot_mut_req, timeout=10)
                self.assertEqual(ctx.exception.code, 403)

                # 9b. Proxy started with --slots 2 against 1-slot upstream MUST refuse to start (exit 2)
                #     rather than silently aliasing logical slot 1 onto physical slot 0.
                bad_slots_proc = subprocess.run(
                    [
                        str(skv),
                        "proxy",
                        "--listen",
                        f"127.0.0.1:{_free_port()}",
                        "--upstream",
                        f"http://127.0.0.1:{upstream_port}",
                        "--engine",
                        "llamacpp",
                        "--slots",
                        "2",
                        "--slot-save-path",
                        str(slot_dir),
                        "--model-id",
                        "mock-gguf",
                        "--socket",
                        str(sock),
                        "--token-file",
                        str(tok),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(bad_slots_proc.returncode, 2)
                self.assertIn("exceed upstream llama-server slots", bad_slots_proc.stderr)

                # 10. Prometheus /shardiokv/metrics endpoint reports proxy + live daemon counters
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{proxy_port}/shardiokv/metrics", timeout=10
                ) as mresp:
                    mtext = mresp.read().decode("utf-8")
                    self.assertIn("shardiokv_proxy_cache_hits_total 4", mtext)
                    self.assertIn("shardiokv_proxy_cache_misses_total 3", mtext)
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

            obs: Dict[str, Any] = {
                "cache_prompt": None,
                "save_calls": 0,
                "erase_calls": 0,
                "erase_500": True,
                "slots_500": False,
                "responses_calls": 0,
            }

            class MockBrokenEraseLlamaServer(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    return

                def do_GET(self) -> None:
                    if self.path == "/slots":
                        if obs["slots_500"]:
                            self.send_response(500)
                            self.end_headers()
                            return
                        resp = json.dumps([{"id": 0, "n_prompt_tokens": 512}]).encode("utf-8")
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
                        if obs["erase_500"]:
                            resp = json.dumps({"error": "erase unsupported"}).encode("utf-8")
                            self.send_response(500)
                        else:
                            resp = json.dumps({"id_slot": 0, "n_erased": 512}).encode("utf-8")
                            self.send_response(200)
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
                    elif self.path == "/v1/responses":
                        obs["responses_calls"] += 1
                        resp = json.dumps({"id": "resp_1"}).encode("utf-8")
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

                # When upstream /slots inventory is unavailable (500 -> Unknown), non-completion
                # slot routes like /v1/responses MUST fail closed with 503 BEFORE any erase call,
                # even when erase itself succeeds.
                obs["erase_500"] = False
                obs["slots_500"] = True
                resp_req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}/v1/responses",
                    data=json.dumps({"input": "hello"}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": "Bearer tenant-b",
                    },
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(resp_req, timeout=10)
                self.assertEqual(ctx.exception.code, 503)
                self.assertEqual(obs["erase_calls"], 1)
                self.assertEqual(obs["responses_calls"], 0)
            finally:
                proxy.terminate()
                proxy.wait(timeout=5)
                httpd.shutdown()
                httpd.server_close()
                daemon.terminate()
                daemon.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
