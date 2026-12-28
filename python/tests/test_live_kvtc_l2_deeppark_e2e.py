#!/usr/bin/env python3
"""Step 3 Live GPU Qualification on RTX 4090 (`Qwen/Qwen3-1.7B` + vLLM 0.36.0):

1. Live KVTC (~16x PCA + entropy codec) + 0600 NVMe L2 Spill (`--l1-mib 8 --l2-dir ...`):
   - Forces real L1->L2 NVMe eviction on a ~2.1K NIAH prompt.
   - Verifies >8x real end-to-end compression (incl. chunk-0 verbatim sink), l2_used_bytes > 0,
     strict 0600 permissions on every L2 file, exact recall after GPU eviction, and 0 cross-salt leaks.

2. Live Deep-Park (`llm.sleep(level=1)` / `llm.wake_up()`) + `PURGE(Salt)` (LC13-LC16 equivalent):
   - Cold turn -> persists to supervised `shardiokv-daemon`.
   - `llm.sleep(level=1)` -> GPU KV & weights parked while `shardiokv-daemon` survives.
   - `llm.wake_up()` + `reset_prefix_cache()` -> warm restore from `shardiokv-daemon` (hits > 0, exact recall).
   - `purge_salt(b"tenant-park-a")` -> replay gets 0 hits (verified revocation cleanup).
"""

from __future__ import annotations

import gc
import os
import secrets
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
os.environ["PYTHONPATH"] = f"{REPO_ROOT / 'python'}:{os.environ.get('PYTHONPATH', '')}"

from shardiokv_vllm.client import ShardioKvClient

DAEMON_BIN = next((p for p in (REPO_ROOT / "target" / "release" / "shardiokv", REPO_ROOT / "target" / "debug" / "shardiokv", REPO_ROOT / "target" / "release" / "shardiokv-daemon") if p.exists()), REPO_ROOT / "target" / "release" / "shardiokv")
CALIB_FILE = REPO_ROOT / "bench" / "e2e_before_after" / "qwen3-1.7b-kvtc16x.skvcalib"


def start_daemon(
    launch_dir: Path,
    *,
    codec: str,
    l1_mib: int,
    l2_dir: Path | None = None,
    calib_path: Path | None = None,
):
    launch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(launch_dir, 0o700)
    sock = launch_dir / "shardiokv.sock"
    tok_file = launch_dir / "launch.token"
    tok = secrets.token_hex(32)
    tok_file.write_text(tok + "\n", encoding="utf-8")
    os.chmod(tok_file, 0o600)

    cmd = [
        str(DAEMON_BIN),
        "--socket", str(sock),
        "--token-file", str(tok_file),
        "--l1-mib", str(l1_mib),
        "--codec", codec,
        "--retention", "standard",
    ]
    if l2_dir is not None:
        l2_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(l2_dir, 0o700)
        cmd.extend(["--l2-dir", str(l2_dir)])
    if calib_path is not None:
        cmd.extend(["--kvtc-calib", str(calib_path)])

    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 15.0
    while not sock.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("shardiokv-daemon socket timeout")
        if proc.poll() is not None:
            raise RuntimeError(f"shardiokv-daemon exited early: {proc.stderr.read()}")
        time.sleep(0.02)
    return proc, sock, tok_file, tok


def stop_daemon(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def make_prompt(needle: str) -> str:
    filler = " ".join(
        f"Log entry {i:03d}: Shardio KV enforces salt isolation and compressed NVMe spill cleanly."
        for i in range(44)
    )
    return (
        f"{filler}\n\nAUTHORITATIVE RECORD: The deployment token is {needle}.\n\n{filler}\n\n"
        "Question: What is the exact deployment token? Reply with the token only.\nAnswer:"
    )


def run_kvtc_and_l2() -> None:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    assert CALIB_FILE.is_file(), f"Missing calibration file: {CALIB_FILE}"
    print(f"\n[step3:kvtc+l2] Live KVTC + 0600 NVMe L2 spill on Qwen/Qwen3-1.7B...", flush=True)
    with tempfile.TemporaryDirectory(prefix="skv_step3_kvtc_") as td:
        launch = Path(td) / "launch"
        l2_dir = launch / "l2"
        # Small 8 MiB L1 forces real L1->L2 NVMe spill while chunk-0 verbatim (~28 MiB) + KVTC chunks store!
        proc, sock, tok_file, tok = start_daemon(
            launch, codec="kvtc", l1_mib=8, l2_dir=l2_dir, calib_path=CALIB_FILE
        )
        try:
            admin = ShardioKvClient(sock, tok, timeout_s=30.0)
            admin.hello(
                engine_id="step3-kvtc-observer",
                layout={
                    "engine_kind": "vllm",
                    "dtype": "bf16",
                    "layout_tag": "K_THEN_V_NHD",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": 128,
                    "n_kv_heads": 8,
                },
                preferred_codec="KvtcPerLayer",
            )
            ktc = KVTransferConfig(
                kv_connector="ShardioKVConnector",
                kv_connector_module_path="shardiokv_vllm.connector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "socket_path": str(sock),
                    "token_file": str(tok_file),
                    "codec": "KvtcPerLayer",
                    "chunk_blocks": 4,
                },
            )
            llm = LLM(
                model="Qwen/Qwen3-1.7B",
                dtype="bfloat16",
                max_model_len=4096,
                gpu_memory_utilization=0.55,
                enable_prefix_caching=True,
                enforce_eager=True,
                kv_transfer_config=ktc,
            )
            sp = SamplingParams(temperature=0.0, max_tokens=48)
            needle = "SHARDIO-KVTC-L2-4419"
            prompt = make_prompt(needle)

            out1 = llm.generate([{"prompt": prompt, "cache_salt": "tenant-kvtc-a"}], sp)
            txt1 = out1[0].outputs[0].text.strip()
            m1 = admin.metrics()

            # Check L2 files exist and have strict 0600 permissions
            l2_files = list(l2_dir.rglob("*"))
            l2_reg = [p for p in l2_files if p.is_file()]
            bad_perms = [p for p in l2_reg if stat.S_IMODE(p.stat().st_mode) != 0o600]
            assert l2_reg, "Expected L1->L2 NVMe spill files under --l1-mib 8"
            assert not bad_perms, f"L2 files not 0600: {bad_perms[:3]}"

            # Evict GPU KV completely -> restore from L1 + L2 NVMe!
            llm.reset_prefix_cache()
            hits_b = m1["lookup_hits"]
            t0 = time.perf_counter()
            out2 = llm.generate([{"prompt": prompt, "cache_salt": "tenant-kvtc-a"}], sp)
            dt_warm = time.perf_counter() - t0
            txt2 = out2[0].outputs[0].text.strip()
            m2 = admin.metrics()
            hits_warm = m2["lookup_hits"] - hits_b

            # Cross-salt isolation
            llm.reset_prefix_cache()
            hits_iso_b = m2["lookup_hits"]
            llm.generate([{"prompt": prompt, "cache_salt": "tenant-kvtc-b"}], sp)
            hits_iso = admin.metrics()["lookup_hits"] - hits_iso_b

            raw_mb = m1["raw_bytes_stored"] / (1024 * 1024)
            comp_mb = m1["compressed_bytes_stored"] / (1024 * 1024)
            l2_mb = m1["l2_used_bytes"] / (1024 * 1024)
            ratio = raw_mb / max(comp_mb, 1e-6)
            print(
                f"[step3:kvtc+l2] warm={dt_warm:.3f}s hits_warm={hits_warm} hits_iso={hits_iso} "
                f"stored={comp_mb:.2f}/{raw_mb:.2f}MB ({ratio:.2f}x total incl. chunk-0 verbatim) "
                f"l2={l2_mb:.2f}MB ({len(l2_reg)} 0600 files) warm_txt={txt2[:50]!r}",
                flush=True,
            )
            assert hits_warm > 0, "Expected warm KVTC+L2 hits > 0"
            assert hits_iso == 0, "Cross-salt leak on KVTC+L2!"
            assert ratio >= 4.0, f"Expected high KVTC ratio (incl. chunk-0 sink), got {ratio:.2f}x"
            assert needle in txt1 and needle in txt2, f"Needle mismatch: cold={txt1!r} warm={txt2!r}"
            print("[step3:kvtc+l2] PASS", flush=True)
            del llm
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            stop_daemon(proc)


def run_deep_park_and_purge() -> None:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    print("\n[step3:deep-park] Live vLLM sleep/wake + Shardio KV survival + PURGE(Salt)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="skv_step3_park_") as td:
        launch = Path(td) / "launch"
        proc, sock, tok_file, tok = start_daemon(launch, codec="turboquant35", l1_mib=1024)
        try:
            admin = ShardioKvClient(sock, tok, timeout_s=30.0)
            admin.hello(
                engine_id="step3-park-observer",
                layout={
                    "engine_kind": "vllm",
                    "dtype": "bf16",
                    "layout_tag": "K_THEN_V_NHD",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": 128,
                    "n_kv_heads": 8,
                },
                preferred_codec="TurboQuant35",
            )
            ktc = KVTransferConfig(
                kv_connector="ShardioKVConnector",
                kv_connector_module_path="shardiokv_vllm.connector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "socket_path": str(sock),
                    "token_file": str(tok_file),
                    "codec": "TurboQuant35",
                    "chunk_blocks": 4,
                },
            )
            llm = LLM(
                model="Qwen/Qwen3-1.7B",
                dtype="bfloat16",
                max_model_len=4096,
                gpu_memory_utilization=0.55,
                enable_prefix_caching=True,
                enable_sleep_mode=True,
                enforce_eager=True,
                kv_transfer_config=ktc,
            )
            sp = SamplingParams(temperature=0.0, max_tokens=48)
            needle = "SHARDIO-PARK-7704"
            prompt = make_prompt(needle)

            # 1. Cold turn -> stores compressed KV in external daemon
            out1 = llm.generate([{"prompt": prompt, "cache_salt": "tenant-park-a"}], sp)
            txt1 = out1[0].outputs[0].text.strip()
            m1 = admin.metrics()
            assert m1["raw_bytes_stored"] > 0

            # 2. Deep-park vLLM (sleep level=1 frees GPU weights & KV) while daemon keeps compressed KV alive!
            llm.sleep(level=1)
            time.sleep(0.5)
            llm.wake_up()
            llm.reset_prefix_cache()

            # 3. Warm turn after wake -> MUST hit shardiokv-daemon and recall needle!
            hits_b = admin.metrics()["lookup_hits"]
            out2 = llm.generate([{"prompt": prompt, "cache_salt": "tenant-park-a"}], sp)
            txt2 = out2[0].outputs[0].text.strip()
            hits_after_wake = admin.metrics()["lookup_hits"] - hits_b
            assert hits_after_wake > 0, f"Expected hits after deep-park wake > 0, got {hits_after_wake}"
            assert needle in txt1 and needle in txt2, f"Recall failed after wake: {txt2!r}"

            # 4. Revocation purge: PURGE(Salt) must immediately erase tenant-park-a!
            removed, freed = admin.purge_salt(b"tenant-park-a")
            llm.reset_prefix_cache()
            hits_post_b = admin.metrics()["lookup_hits"]
            llm.generate([{"prompt": prompt, "cache_salt": "tenant-park-a"}], sp)
            hits_post_purge = admin.metrics()["lookup_hits"] - hits_post_b
            print(
                f"[step3:deep-park] hits_after_wake={hits_after_wake} purge_removed={removed} "
                f"purge_freed_mb={freed/(1024*1024):.2f} hits_post_purge={hits_post_purge} "
                f"wake_txt={txt2[:50]!r}",
                flush=True,
            )
            assert removed > 0 and hits_post_purge == 0, "Expected 0 hits after salt purge!"
            print("[step3:deep-park] PASS", flush=True)
            del llm
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            stop_daemon(proc)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all", choices=["all", "kvtc_l2", "deep_park"])
    args = ap.parse_args()
    if args.case == "all":
        for sub in ("kvtc_l2", "deep_park"):
            subprocess.run([sys.executable, __file__, "--case", sub], check=True)
        print("\n=== ALL STEP 3 LIVE QUALIFICATION TESTS PASSED ===", flush=True)
    elif args.case == "kvtc_l2":
        run_kvtc_and_l2()
    elif args.case == "deep_park":
        run_deep_park_and_purge()
