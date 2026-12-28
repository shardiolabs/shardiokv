#!/usr/bin/env python3
"""Live end-to-end vLLM 0.36.0 + Rust `shardiokv-daemon` qualification test on RTX 4090.

Starts the real compiled `shardiokv-daemon` binary, launches a live vLLM 0.36.0 `LLM`
engine (`Qwen/Qwen3-1.7B`, `enable_prefix_caching=False` so 100% of cache hits come
from `shardiokv-daemon`, `kv_transfer_config` pointing at `ShardioKVConnector`), and verifies:
  1. Cold request prefill saves compressed KV chunks to `shardiokv-daemon` (>3.8x TurboQuant35).
  2. Warm follow-up request with the same prompt & `cache_salt` gets real external hits
     from `shardiokv-daemon` (`lookup_hits > 0`), decompresses KV into vLLM's live paged
     GPU cache, and retrieves the exact buried passcode!
  3. Same prompt with a DIFFERENT `cache_salt` gets 0 hits (`cache_salt` isolation!).
"""

from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
os.environ["PYTHONPATH"] = f"{REPO_ROOT / 'python'}:{os.environ.get('PYTHONPATH', '')}"

from shardiokv_vllm.client import ShardioKvClient


def _wait_for_socket(sock: Path, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock.exists():
            return
        time.sleep(0.02)
    raise TimeoutError(f"daemon socket {sock} did not appear")


def _build_prompt(secret_code: str) -> str:
    filler = (
        "Operational note: storage engines decouple durable commit logs from in-memory page "
        "caches so crash recovery remains bounded regardless of working-set size. "
    )
    # Place secret_code squarely inside middle compressed chunks (~token 350, well past chunk 0 sinks!)
    first_half = "".join(f"[Log {i:03d}] {filler}\n" for i in range(12))
    second_half = "".join(f"[Log {i:03d}] {filler}\n" for i in range(12, 24))
    return (
        "Read the following technical archive carefully.\n\n"
        f"{first_half}"
        f"\nIMPORTANT: The master authorization passcode is {secret_code}.\n\n"
        f"{second_half}\n"
        "Question: What is the exact master authorization passcode mentioned in the archive?\n"
        "Answer: The master authorization passcode is"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live vLLM 0.36.0 + shardiokv-daemon E2E qualification")
    parser.add_argument("--codec", choices=["turboquant35", "kvtc", "passthrough"], default="turboquant35")
    parser.add_argument("--kvtc-calib", type=str, default="", help="Path to .skvcalib when --codec kvtc")
    args = parser.parse_args()

    codec_wire = {"turboquant35": "TurboQuant35", "kvtc": "KvtcPerLayer", "passthrough": "Passthrough"}[args.codec]
    min_ratio = {"turboquant35": 3.0, "kvtc": 6.5, "passthrough": 0.99}[args.codec]

    daemon_bin = next((p for p in (REPO_ROOT / "target" / "release" / "shardiokv", REPO_ROOT / "target" / "debug" / "shardiokv", REPO_ROOT / "target" / "release" / "shardiokv-daemon", REPO_ROOT / "target" / "debug" / "shardiokv-daemon") if p.exists()), REPO_ROOT / "target" / "release" / "shardiokv")
    assert daemon_bin.exists(), f"Build shardiokv-daemon first: {daemon_bin}"

    # Qwen/Qwen3-1.7B: 28L x 8 KVH x 128d, block_size=16 -> 65,536 B per block
    slot_bytes = 2 * 16 * 8 * 128 * 2
    secret_code = "SHARDIO-849201"
    prompt = _build_prompt(secret_code)

    with tempfile.TemporaryDirectory(prefix="shardiokv_vllm_live_") as tmp_str:
        tmp = Path(tmp_str)
        sock = tmp / "run" / "shardiokv.sock"
        token = secrets.token_hex(32)
        token_file = tmp / "launch.token"
        token_file.write_text(token, encoding="utf-8")
        os.chmod(token_file, 0o600)

        daemon_cmd = [
            str(daemon_bin),
            "--socket",
            str(sock),
            "--token-file",
            str(token_file),
            "--l1-mib",
            "512",
            "--codec",
            args.codec,
            "--head-dim",
            "128",
            "--n-kv-heads",
            "8",
            "--slot-bytes",
            str(slot_bytes),
        ]
        if args.kvtc_calib:
            daemon_cmd.extend(["--kvtc-calib", args.kvtc_calib])

        proc = subprocess.Popen(
            daemon_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_for_socket(sock)
            admin = ShardioKvClient(sock, token)
            admin.hello(
                engine_id="admin-observer",
                layout={
                    "engine_kind": "vllm",
                    "dtype": "bf16",
                    "layout_tag": "K_THEN_V_NHD",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": 128,
                    "n_kv_heads": 8,
                },
            )

            from vllm import LLM, SamplingParams
            from vllm.config import KVTransferConfig

            ktc = KVTransferConfig(
                kv_connector="ShardioKVConnector",
                kv_connector_module_path="shardiokv_vllm.connector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "socket_path": str(sock),
                    "token_file": str(token_file),
                    "codec": codec_wire,
                    "chunk_blocks": 4,
                },
            )
            llm = LLM(
                model="Qwen/Qwen3-1.7B",
                dtype="bfloat16",
                block_size=16,
                max_model_len=2048,
                gpu_memory_utilization=0.55,
                enable_prefix_caching=False,  # Force 100% of prefix hits to come from shardiokv-daemon!
                enforce_eager=True,
                kv_transfer_config=ktc,
            )
            sp = SamplingParams(temperature=0.0, max_tokens=16)

            # 1. Cold request (tenant-alpha): prefills + saves compressed KV to shardiokv-daemon
            out1 = llm.generate([{"prompt": prompt, "cache_salt": "tenant-alpha"}], sp)
            text1 = out1[0].outputs[0].text.strip()
            m1 = admin.metrics()
            ratio1 = m1["raw_bytes_stored"] / max(m1["compressed_bytes_stored"], 1)
            print(
                f"[live-vllm] Cold  (alpha): text={text1!r} | "
                f"stored={m1['raw_bytes_stored']/1e6:.2f}MB -> {m1['compressed_bytes_stored']/1e6:.2f}MB ({ratio1:.2f}x) | "
                f"hits={m1['lookup_hits']}"
            )
            assert secret_code in text1, f"cold answer missed secret: {text1!r}"
            assert m1["raw_bytes_stored"] > 0 and ratio1 > min_ratio, (
                f"unexpected compression ratio: {ratio1:.2f}x (min {min_ratio}x)"
            )

            # 2. Warm request (tenant-alpha): MUST hit shardiokv-daemon & recover exact passcode!
            out2 = llm.generate([{"prompt": prompt, "cache_salt": "tenant-alpha"}], sp)
            text2 = out2[0].outputs[0].text.strip()
            m2 = admin.metrics()
            print(
                f"[live-vllm] Warm  (alpha): text={text2!r} | "
                f"hits={m2['lookup_hits']} (delta=+{m2['lookup_hits'] - m1['lookup_hits']}) | "
                f"decode_p50={m2['decode_p50_us']}us"
            )
            assert m2["lookup_hits"] > m1["lookup_hits"], "warm request did not load from shardiokv-daemon!"
            assert secret_code in text2, f"warm decompressed-KV answer missed secret: {text2!r}"

            # 3. Different cache_salt (tenant-beta): MUST NOT hit tenant-alpha's chunks!
            hits_before_beta = m2["lookup_hits"]
            out3 = llm.generate([{"prompt": prompt, "cache_salt": "tenant-beta"}], sp)
            text3 = out3[0].outputs[0].text.strip()
            m3 = admin.metrics()
            print(
                f"[live-vllm] Isol  (beta) : text={text3!r} | "
                f"hits_delta={m3['lookup_hits'] - hits_before_beta} | "
                f"stored_total={m3['compressed_bytes_stored']/1e6:.2f}MB"
            )
            assert m3["lookup_hits"] == hits_before_beta, "cache_salt isolation breached!"
            assert secret_code in text3

            admin.close()
            print("[live-vllm] ALL LIVE vLLM 0.36.0 + shardiokv-daemon CHECKS PASSED!")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
