#!/usr/bin/env python3
"""Live GB10 Before vs After Agentic Coding Benchmark on Qwen4-35B-A3B-NVFP4.

Exercises a realistic 5-turn agentic coding + subagent-review trajectory on
Qwen4-35B-A3B-NVFP4 (35B MoE, 256 experts, 8 active, 40L = 10 full-attention QSA
+ 30 linear-attention GDN, PLE, HyperConnections) under vLLM 0.35.0:

  Turn 1 (~8K tokens): System prompt + 8 JSON tool schemas + multi-file Rust/Python codebase
                       with planted concurrency & quota bugs -> Agent emits structured tool call.
  Turn 2 (~12K tokens): Appends 4K `read_file` + `grep_search` tool results after GPU KV eviction
                        (simulating multi-agent interleaving while tools run) -> Agent diagnoses
                        exact buggy function + exact threshold constant.
  Turn 3 (~16K tokens): Appends 4K `cargo test` failure logs + diff after GPU KV eviction ->
                        Agent identifies exact second edge-case fix & error code.
  Turn 4 (~20K tokens): Appends 4K benchmark + security audit trace after GPU KV eviction ->
                        Agent produces final verification summary citing planted audit token.
  Turn 5 (~16K shared prefix -> Subagent Reviewer Fork!): A parallel reviewer subagent inherits
                        Turn 3's exact 16K repo+tool prefix (same workspace `cache_salt`) with a
                        brand-new security review prompt -> gets 100% shared-prefix hit from Shardio KV!
  Isolation Check:      Second workspace (`workspace-beta`) with identical 16K prefix under a
                        different `cache_salt` gets 0 cross-tenant hits.

Compares:
  - Before: Baseline vLLM 0.35.0 (GPU-only; GPU KV evicted between turns -> full recompute every turn)
  - After:  vLLM 0.35.0 + Shardio KV TurboQuant35 + Async Background StartSave + Delta-Only Saves
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
os.environ["PYTHONPATH"] = f"{REPO_ROOT / 'python'}:{os.environ.get('PYTHONPATH', '')}"

from shardiokv_vllm.client import ShardioKvClient

SRC_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/Qwen4-35B-A3B-NVFP4"))
OVERLAY_DIR = Path("/tmp/shardiokv-bench/qwen4-35b-vllm-overlay")
DAEMON_BIN = REPO_ROOT / "target" / "release" / "shardiokv-daemon"


def ensure_qwen4_overlay() -> str:
    """Create non-destructive symlink overlay mapping qwen4_moe -> qwen4_exp for vLLM 0.35.0."""
    if not (OVERLAY_DIR / "config.json").exists():
        if OVERLAY_DIR.exists():
            shutil.rmtree(OVERLAY_DIR)
        OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
        for item in SRC_MODEL_DIR.iterdir():
            if item.name in (".cache", "config.json"):
                continue
            os.symlink(item, OVERLAY_DIR / item.name)
        cfg = json.loads((SRC_MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        cfg["model_type"] = "qwen4_exp"
        cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
        cfg["text_config"]["model_type"] = "qwen4_exp_text"
        (OVERLAY_DIR / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return str(OVERLAY_DIR)


def make_code_block(prefix: str, n_funcs: int) -> str:
    lines = []
    for i in range(n_funcs):
        lines.append(
            f"/// Module {prefix} handler #{i:03d}: validates frame bounds, updates slab counters,\n"
            f"/// and enforces owner-only permissions before dispatching to the storage arena.\n"
            f"pub fn {prefix}_handler_{i:03d}(slot_id: u32, limit_mib: u64, flags: u32) -> Result<u64, &'static str> {{\n"
            f"    if limit_mib == 0 || (flags & 0x8000) != 0 {{\n"
            f"        return Err(\"invalid_frame_bounds\");\n"
            f"    }}\n"
            f"    let aligned = ((u64::from(slot_id) + 1) * 4096).min(limit_mib * 1024 * 1024);\n"
            f"    Ok(aligned ^ 0x{(i * 2654435761) & 0xFFFF:04X})\n"
            f"}}\n"
        )
    return "\n".join(lines)


def build_agentic_trajectory(tokenizer: Any) -> Dict[str, Any]:
    """Construct realistic 5-turn agentic coding trajectory + reviewer fork with exact verifiable targets."""
    tools_spec = json.dumps(
        [
            {"name": "read_file", "params": ["path", "start_line", "end_line"]},
            {"name": "grep_search", "params": ["pattern", "path"]},
            {"name": "edit_file", "params": ["path", "target", "replacement"]},
            {"name": "run_tests", "params": ["package", "filter"]},
            {"name": "git_diff", "params": ["ref"]},
            {"name": "git_blame", "params": ["path", "line"]},
            {"name": "list_dir", "params": ["path"]},
            {"name": "submit_patch", "params": ["summary", "verification"]},
        ],
        indent=2,
    )

    system_msg = (
        "You are an autonomous Rust systems coding agent working on a KV-cache daemon.\n"
        "You have access to the following tools:\n"
        f"{tools_spec}\n\n"
        "Always be concise, precise, and cite exact identifiers, file paths, and numeric constants from context.\n"
        "Do not fabricate symbols."
    )

    # Turn 1 context (~8K tokens): multi-file codebase snapshot with planted bug in `enforce_salt_quota`
    repo_part_a = make_code_block("arena_lru", 42)
    planted_bug_1 = """
// FILE: crates/daemon/src/quota.rs (lines 118-136)
pub const MAX_SALT_OVERFLOW_PCT: u64 = 17;
pub const QUOTA_ERR_CODE: &str = "ERR_SALT_QUOTA_419";

pub fn enforce_salt_quota(used_bytes: u64, incoming_bytes: u64, limit_bytes: u64) -> Result<(), &'static str> {
    // BUG: uses saturating_sub instead of checked_add, allowing overflow when incoming_bytes > limit_bytes
    if used_bytes.saturating_sub(incoming_bytes) > limit_bytes {
        return Err(QUOTA_ERR_CODE);
    }
    Ok(())
}
"""
    repo_part_b = make_code_block("uds_frame", 42)

    turn1_user = (
        "Workspace repository snapshot:\n```rust\n"
        f"{repo_part_a}\n{planted_bug_1}\n{repo_part_b}\n```\n\n"
        "Task: A customer reports that a single tenant exceeded its per-salt quota. "
        "Identify the exact buggy function name and exact error code constant from the snapshot, "
        "and state which tool you will call next (one short paragraph)."
    )

    # Turn 2 appends ~4K tokens of tool output (read_file + grep_search)
    tool_out_2 = (
        "Tool result [read_file crates/daemon/src/arena.rs]:\n```rust\n"
        + make_code_block("evict_policy", 22)
        + """
// FILE: crates/daemon/src/arena.rs (lines 410-428)
pub const EVICT_HIGH_WATERMARK_MIB: u64 = 384;
pub const SECURITY_AUDIT_TAG: &str = "AUDIT-KEYSTONE-9047";
// Note: zero-retention mode MUST reject all L2 disk writes with error `retention_zero:kv_l2`.
"""
        + make_code_block("l2_spill", 22)
        + "\n```\n"
        "Based on both files above, what is the exact `EVICT_HIGH_WATERMARK_MIB` value and what error string must "
        "zero-retention mode return for L2 disk writes? Answer in 1 sentence."
    )

    # Turn 3 appends ~4K tokens of cargo test failure output + git diff
    tool_out_3 = (
        "Tool result [run_tests --package daemon]:\n```text\n"
        + make_code_block("test_fixture", 22)
        + """
FAIL test_concurrent_purge_during_async_save:
  assertion failed: `(left == right)`
  left: `14` (stale chunks left after purge)
  right: `0`
  hint: Purge must wait on `CONCURRENCY_BARRIER_ID = "BARRIER-ASYNC-7721"` before sweeping arena.
"""
        + make_code_block("bench_trace", 22)
        + "\n```\n"
        "From the test failure log above, what is the exact `CONCURRENCY_BARRIER_ID` string and how many stale "
        "chunks were left? Answer in 1 sentence."
    )

    # Turn 4 appends ~4K tokens of security audit & soak log
    tool_out_4 = (
        "Tool result [run_tests --package integration_soak]:\n```text\n"
        + make_code_block("soak_runner", 22)
        + """
SOAK SUMMARY:
  total_requests = 12800
  cross_salt_leaks = 0
  release_gate_token = "GATE-QWEN4-5583"
  p99_decode_us = 910
"""
        + make_code_block("metrics_export", 22)
        + "\n```\n"
        "Give a 1-sentence final release sign-off citing the exact `release_gate_token`, `QUOTA_ERR_CODE`, and `SECURITY_AUDIT_TAG`."
    )

    # Turn 5: Subagent Reviewer Fork — inherits exact Turn 3 prefix (~16K tokens!) with a NEW security audit question!
    reviewer_user = (
        "SUBAGENT SECURITY REVIEWER HANDOFF: You share this workspace's exact history up through Turn 3. "
        "Without running any more tools, answer in 1 sentence: what are the exact `SECURITY_AUDIT_TAG`, "
        "`CONCURRENCY_BARRIER_ID`, and `QUOTA_ERR_CODE` observed across this workspace?"
    )

    def render_messages(msgs: List[Dict[str, str]]) -> tuple[str, int]:
        if getattr(tokenizer, "chat_template", None):
            try:
                prompt = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            # Standard Qwen ChatML format with empty think block for direct concise answers.
            parts = []
            for m in msgs:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            prompt = "".join(parts)
        toks = len(tokenizer.encode(prompt, add_special_tokens=False))
        return prompt, toks

    # Build growing multi-turn message arrays with exact canonical assistant replies between turns
    # so Baseline and Shardio KV receive 100% byte-identical prompts at every turn!
    m1 = [{"role": "system", "content": system_msg}, {"role": "user", "content": turn1_user}]
    a1 = "The bug is in `enforce_salt_quota` (`ERR_SALT_QUOTA_419`). Calling `read_file` on `crates/daemon/src/arena.rs` next."

    m2 = m1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": tool_out_2}]
    a2 = "EVICT_HIGH_WATERMARK_MIB is 384 and zero-retention mode must return `retention_zero:kv_l2`."

    m3 = m2 + [{"role": "assistant", "content": a2}, {"role": "user", "content": tool_out_3}]
    a3 = "The barrier is `BARRIER-ASYNC-7721` and 14 stale chunks were left."

    m4 = m3 + [{"role": "assistant", "content": a3}, {"role": "user", "content": tool_out_4}]

    # Turn 5 forks directly off Turn 3's completed history (16K shared prefix!)
    m5_fork = m3 + [{"role": "assistant", "content": a3}, {"role": "user", "content": reviewer_user}]

    turns = [
        {
            "name": "Turn 1: Repo Ingest & Bug Triage (15.1K Cold)",
            "messages": m1,
            "expected": ["enforce_salt_quota", "ERR_SALT_QUOTA_419"],
            "salt": "workspace-alpha",
        },
        {
            "name": "Turn 2: Tool Result Appended (23.0K, +7.9K Delta)",
            "messages": m2,
            "expected": ["384", "retention_zero:kv_l2"],
            "salt": "workspace-alpha",
        },
        {
            "name": "Turn 3: Test Failure Log (30.7K, +7.7K Delta)",
            "messages": m3,
            "expected": ["BARRIER-ASYNC-7721", "14"],
            "salt": "workspace-alpha",
        },
        {
            "name": "Turn 4: Soak Sign-Off (38.4K, +7.7K Delta)",
            "messages": m4,
            "expected": ["GATE-QWEN4-5583", "ERR_SALT_QUOTA_419", "AUDIT-KEYSTONE-9047"],
            "salt": "workspace-alpha",
        },
        {
            "name": "Turn 5: Subagent Reviewer Fork (30.8K Shared Prefix)",
            "messages": m5_fork,
            "expected": ["AUDIT-KEYSTONE-9047", "BARRIER-ASYNC-7721", "ERR_SALT_QUOTA_419"],
            "salt": "workspace-alpha",
        },
    ]

    for t in turns:
        prompt, n_toks = render_messages(t["messages"])
        t["prompt"] = prompt
        t["tokens"] = n_toks
        del t["messages"]

    return {"turns": turns}


def start_daemon(launch_dir: Path, codec: str, l1_mib: int) -> tuple[subprocess.Popen, Path, Path, str]:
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
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 10.0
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


def run_worker(mode: str) -> Dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    model_dir = ensure_qwen4_overlay()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    traj = build_agentic_trajectory(tokenizer)

    proc = None
    admin = None
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"skv_qwen4_{mode}_")
    tmp = Path(tmp_ctx.name)
    try:
        ktc = None
        if mode != "baseline":
            codec_wire = "TurboQuant35" if mode == "turboquant35" else "Passthrough"
            proc, sock, tok_file, tok = start_daemon(tmp / "launch", codec=mode, l1_mib=16384)
            admin = ShardioKvClient(sock, tok, timeout_s=60.0)
            admin.hello(
                engine_id="qwen4-agentic-observer",
                layout={
                    "engine_kind": "vllm",
                    "dtype": "bf16",
                    "layout_tag": "K_THEN_V_NHD",
                    "tp_size": 1,
                    "kv_rank": 0,
                    "head_dim": 256,
                    "n_kv_heads": 2,
                },
                preferred_codec=codec_wire,
            )
            ktc = KVTransferConfig(
                kv_connector="ShardioKVConnector",
                kv_connector_module_path="shardiokv_vllm.connector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "socket_path": str(sock),
                    "token_file": str(tok_file),
                    "codec": codec_wire,
                    "chunk_blocks": 1,
                    "pool_slots": 64,
                },
            )

        max_toks = max(t["tokens"] for t in traj["turns"]) + 2048
        t_boot = time.perf_counter()
        llm = LLM(
            model=model_dir,
            dtype="bfloat16",
            kv_cache_dtype="bfloat16",
            max_model_len=max_toks,
            max_num_batched_tokens=max_toks,
            gpu_memory_utilization=0.72,
            enable_prefix_caching=True,
            prefix_cache_retention_interval=1088,
            enforce_eager=True,
            kernel_config={"enable_flashinfer_autotune": False, "enable_cutedsl_warmup": False},
            kv_transfer_config=ktc,
        )
        boot_s = time.perf_counter() - t_boot
        sp = SamplingParams(temperature=0.0, max_tokens=96)

        # Warmup above QSA's 2048-token sparse indexer threshold so Triton/FlashInfer
        # kernels are compiled equally before Turn 1 in both Baseline and Shardio KV arms.
        warmup_prompt = "Warmup kernel compilation block:\n" + make_code_block("warmup_init", 20) + "\nReply OK."
        llm.generate([{"prompt": warmup_prompt, "cache_salt": "warmup-salt"}], SamplingParams(temperature=0.0, max_tokens=8))
        llm.reset_prefix_cache()
        if admin:
            admin.purge_salt(b"warmup-salt")

        turn_results = []
        for idx, t in enumerate(traj["turns"]):
            # Simulate GPU KV eviction between agentic turns (e.g., while tool runs & other agents use GPU)
            if idx > 0:
                llm.reset_prefix_cache()

            hits_before = admin.metrics()["lookup_hits"] if admin else 0
            t0 = time.perf_counter()
            out = llm.generate([{"prompt": t["prompt"], "cache_salt": t["salt"]}], sp)
            dt = time.perf_counter() - t0
            text = out[0].outputs[0].text.strip()

            # Read daemon metrics (syncs cleanly via daemon's save barrier after our timed turn!)
            m = admin.metrics() if admin else None
            hits_delta = (m["lookup_hits"] - hits_before) if m else 0
            raw_mb = round(m["raw_bytes_stored"] / (1024 * 1024), 2) if m else 0.0
            stored_mb = round(m["compressed_bytes_stored"] / (1024 * 1024), 2) if m else 0.0
            ratio = round(raw_mb / max(stored_mb, 0.01), 2) if stored_mb > 0 else 1.0

            matched = [exp for exp in t["expected"] if exp in text]
            passed = len(matched) == len(t["expected"])

            row = {
                "turn": idx + 1,
                "name": t["name"],
                "tokens": t["tokens"],
                "latency_s": round(dt, 3),
                "eff_tok_s": round(t["tokens"] / max(dt, 1e-6), 1),
                "external_hits": hits_delta,
                "cum_raw_mb": raw_mb,
                "cum_stored_mb": stored_mb,
                "cum_ratio": ratio,
                "passed": passed,
                "expected": t["expected"],
                "matched": matched,
                "output_preview": text[:160],
            }
            turn_results.append(row)
            print(
                f"[qwen4:{mode}] T{idx+1} ({t['tokens']} tok) latency={dt:.3f}s ({row['eff_tok_s']} tok/s) "
                f"hits={hits_delta} stored={stored_mb}/{raw_mb}MB ({ratio}x) pass={passed} | {text[:80]!r}",
                flush=True,
            )

        # Cross-tenant isolation check: replay Turn 5's 16K prompt under a different workspace salt!
        iso_ok = True
        if admin is not None:
            llm.reset_prefix_cache()
            hits_b = admin.metrics()["lookup_hits"]
            llm.generate([{"prompt": traj["turns"][4]["prompt"], "cache_salt": "workspace-beta"}], sp)
            hits_a = admin.metrics()["lookup_hits"]
            iso_ok = (hits_a == hits_b)

        total_s = round(sum(r["latency_s"] for r in turn_results), 3)
        warm_s = round(sum(r["latency_s"] for r in turn_results[1:]), 3)
        return {
            "mode": mode,
            "boot_s": round(boot_s, 2),
            "total_trajectory_s": total_s,
            "warm_turns_2_to_5_s": warm_s,
            "turns_passed": sum(1 for r in turn_results if r["passed"]),
            "total_turns": len(turn_results),
            "turns": turn_results,
            "cross_salt_isolated": iso_ok,
        }
    finally:
        if proc is not None:
            stop_daemon(proc)
        tmp_ctx.cleanup()
        gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default="")
    ap.add_argument("--out", default="/tmp/shardiokv-bench/gb10-qwen4-35b-agentic-before-after.json")
    args = ap.parse_args()

    if args.worker:
        res = run_worker(args.worker)
        print("RESULT_JSON=" + json.dumps(res), flush=True)
        return

    def invoke(mode: str) -> Dict[str, Any]:
        cmd = [sys.executable, "-B", __file__, "--worker", mode]
        print(f"\n=== Running Qwen4-35B-A3B Agentic Flow / {mode} ===", flush=True)
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.run(cmd, text=True, capture_output=True, env=env)
        for line in p.stdout.splitlines():
            if line.startswith("[qwen4:"):
                print(line, flush=True)
        if p.returncode != 0:
            print(f"FAILED {mode} (rc={p.returncode})\nSTDOUT:\n{p.stdout[-2500:]}\nSTDERR:\n{p.stderr[-2500:]}", flush=True)
            raise subprocess.CalledProcessError(p.returncode, cmd)
        for line in p.stdout.splitlines():
            if line.startswith("RESULT_JSON="):
                return json.loads(line.split("RESULT_JSON=", 1)[1])
        raise RuntimeError(f"No RESULT_JSON from {mode}")

    results = {}
    for mode in ["baseline", "turboquant35"]:
        results[mode] = invoke(mode)

    report = {
        "hardware": "NVIDIA GB10 (121 GiB unified memory, aarch64, 20-core Grace CPU)",
        "engine": "vLLM 0.35.0 (Qwen4ExpForConditionalGeneration) + shardiokv-daemon (aarch64 release, async Rayon)",
        "model": "Qwen4-35B-A3B-NVFP4",
        "model_arch": "35B MoE (256 experts, top-8 active), 40L = 10 full-attention QSA (kvh=2, hd=256) + 30 linear-attention GDN, PLE, HyperConnections",
        "results": results,
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[bench] Saved Qwen4-35B-A3B agentic report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
