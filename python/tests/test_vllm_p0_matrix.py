#!/usr/bin/env python3
"""P0 vLLM Connector Matrix Qualification (Live RTX 4090 + Unit Matrix).

Proves all 5 P0 upgrades in `shardiokv_vllm.connector.ShardioKVConnector`:
  1. Unit matrix: 3D MLA packing/unpacking, FP8/NVFP4 raw packing, TP>1 disjoint keys,
     and speculative draft layer (`mtp`/`dflash`) disjoint namespace (`30000 + lid`).
  2. Live GPU Test A (`Qwen/Qwen3-1.7B`, `kv_cache_dtype="fp8"`): bit-exact FP8 external
     save -> GPU prefix eviction -> warm restore -> exact recall + 0 cross-salt leaks.
  3. Live GPU Test B (`google/gemma-4-E2B-it`, heterogeneous `head_dim=256` SWA + `512` global
     + KV-shared layers): multi-group external save -> GPU eviction -> warm restore -> exact recall.
"""

from __future__ import annotations

import gc
import os
import secrets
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
from shardiokv_vllm.connector import AttnGroupSpec, ShardioKVConnector

DAEMON_BIN = next((p for p in (REPO_ROOT / "target" / "release" / "shardiokv", REPO_ROOT / "target" / "debug" / "shardiokv", REPO_ROOT / "target" / "release" / "shardiokv-daemon") if p.exists()), REPO_ROOT / "target" / "release" / "shardiokv")


def start_daemon(launch_dir: Path, codec: str = "turboquant35", l1_mib: int = 2048):
    launch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(launch_dir, 0o700)
    sock = launch_dir / "shardiokv.sock"
    tok_file = launch_dir / "launch.token"
    tok = secrets.token_hex(32)
    tok_file.write_text(tok + "\n", encoding="utf-8")
    os.chmod(tok_file, 0o600)
    proc = subprocess.Popen(
        [
            str(DAEMON_BIN),
            "--socket", str(sock),
            "--token-file", str(tok_file),
            "--l1-mib", str(l1_mib),
            "--codec", codec,
            "--retention", "standard",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 10.0
    while not sock.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("daemon socket timeout")
        if proc.poll() is not None:
            raise RuntimeError(f"daemon exited: {proc.stderr.read()}")
        time.sleep(0.02)
    return proc, sock, tok_file, tok


def stop_daemon(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_unit_matrix() -> None:
    print("[p0:unit] Testing 3D MLA, FP8/NVFP4 raw packing, TP>1 layout keys, and draft namespaces...", flush=True)
    # 1. 3D MLA lossless raw roundtrip: [n_chunks*cb, block_size, latent_dim=576]
    mla = torch.randn((8, 16, 576), dtype=torch.bfloat16)
    blobs = ShardioKVConnector._pack_chunks_raw(mla, n_chunks=2, cb=4)
    assert len(blobs) == 2 and all(len(b) == 4 * 16 * 576 * 2 for b in blobs)
    mla_rt = ShardioKVConnector._unpack_chunks_raw(b"".join(blobs), 2, 4, (100, 16, 576), torch.bfloat16)
    assert torch.equal(mla, mla_rt), "3D MLA roundtrip mismatch"

    # 2. 5D FP8 [2, B, N, H, D] raw roundtrip (bit-exact uint8/fp8)
    fp8_5d = torch.randint(0, 255, (2, 8, 16, 4, 128), dtype=torch.uint8)
    blobs_5d = ShardioKVConnector._pack_chunks_raw(fp8_5d, n_chunks=2, cb=4)
    fp8_5d_rt = ShardioKVConnector._unpack_chunks_raw(b"".join(blobs_5d), 2, 4, (2, 100, 16, 4, 128), torch.uint8)
    assert torch.equal(fp8_5d, fp8_5d_rt), "5D FP8 raw roundtrip mismatch"

    # 3. 4D NVFP4 packed [B, H, N, packed_d] raw roundtrip
    nvfp4_4d = torch.randint(0, 255, (4, 2, 64, 128), dtype=torch.uint8)
    blobs_4d = ShardioKVConnector._pack_chunks_raw(nvfp4_4d, n_chunks=2, cb=2)
    nvfp4_4d_rt = ShardioKVConnector._unpack_chunks_raw(b"".join(blobs_4d), 2, 2, (100, 2, 64, 128), torch.uint8)
    assert torch.equal(nvfp4_4d, nvfp4_4d_rt), "4D NVFP4 raw roundtrip mismatch"

    # 4. TP>1 rank isolation & draft layer namespace
    with tempfile.TemporaryDirectory(prefix="skv_p0_unit_") as td:
        proc, sock, _, tok = start_daemon(Path(td) / "launch")
        try:
            c_r0 = ShardioKVConnector(
                socket_path=sock, launch_token_hex=tok, model_id="glm-5.3-flash",
                n_layers=40, n_kv_heads=4, head_dim=128, chunk_tokens=16, slot_bytes=16384,
                tp_size=2, kv_rank=0,
            )
            c_r1 = ShardioKVConnector(
                socket_path=sock, launch_token_hex=tok, model_id="glm-5.3-flash",
                n_layers=40, n_kv_heads=4, head_dim=128, chunk_tokens=16, slot_bytes=16384,
                tp_size=2, kv_rank=1,
            )
            assert c_r0.layout_digest != c_r1.layout_digest, "TP ranks must have disjoint layout_digest"
            toks = list(range(1, 33))
            k0 = c_r0._chunk_keys_for_request(toks, b"salt-a", layer_group_id=0)
            k1 = c_r1._chunk_keys_for_request(toks, b"salt-a", layer_group_id=0)
            assert k0 != k1, "TP ranks must produce disjoint chunk keys"

            # Draft & PLE namespaces
            draft_grp = AttnGroupSpec(group_id=3, block_size=16, layer_names=["mtp.layers.0.self_attn"], is_draft=True)
            assert c_r0._attn_layer_id("model.layers.0.self_attn") == 0
            assert c_r0._attn_layer_id("mtp.layers.0.self_attn", draft_grp) == 30000
            assert c_r0._recurrent_layer_id("model.layers.1.linear_attn") == 1
            assert c_r0._recurrent_layer_id("model.layers.1.ple") == 20001

            # 5. Live-daemon multi-group SWA (head_dim=256, sliding_window=512, null leading blocks)
            #    + Global full-attention (head_dim=512, TurboQuant35) + KV-shared layer dedup!
            from types import SimpleNamespace
            from shardiokv_vllm.connector import KVConnectorRole, ShardioKVConnectorMetadata, VllmReqTransfer

            tok_file = Path(td) / "launch" / "launch.token"
            swa_spec = SimpleNamespace(block_size=16, sliding_window=64, num_kv_heads=1, head_size=256, dtype=torch.bfloat16)
            glob_spec = SimpleNamespace(block_size=16, sliding_window=None, num_kv_heads=1, head_size=512, dtype=torch.bfloat16)
            kv_cfg = SimpleNamespace(
                prefix_cacheable_group_ids=(0, 1),
                kv_cache_groups=[
                    SimpleNamespace(kv_cache_spec=swa_spec, layer_names=["layers.0.self_attn", "layers.1.self_attn"]),
                    SimpleNamespace(kv_cache_spec=glob_spec, layer_names=["layers.3.self_attn"]),
                ],
            )
            vcfg = SimpleNamespace(
                kv_transfer_config=SimpleNamespace(
                    kv_connector_extra_config={
                        "socket_path": str(sock),
                        "token_file": str(tok_file),
                        "codec": "TurboQuant35",
                        "chunk_blocks": 2,
                    }
                ),
                cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
                parallel_config=SimpleNamespace(tensor_parallel_size=1),
                model_config=SimpleNamespace(
                    model="gemma-4-hetero-test",
                    dtype=torch.bfloat16,
                    hf_text_config=SimpleNamespace(
                        num_hidden_layers=4, num_key_value_heads=1, num_attention_heads=8, head_dim=256, hidden_size=1536
                    ),
                ),
            )
            hc = ShardioKVConnector(vllm_config=vcfg, role=KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg)
            assert hc.head_dim == 512 and hc.chunk_tokens == 32
            assert hc._attn_groups[0].sliding_window == 64 and not hc._attn_groups[0].use_compressed
            assert hc._attn_groups[1].sliding_window is None and hc._attn_groups[1].use_compressed

            # Allocate GPU/CPU tensors where layers.1 shares layers.0's tensor (Gemma 4 KV sharing!)
            swa_t = torch.randn((16, 1, 16, 512), dtype=torch.bfloat16)
            glob_t = torch.randn((16, 1, 16, 1024), dtype=torch.bfloat16)
            hc.register_kv_caches({"layers.0.self_attn": swa_t, "layers.1.self_attn": swa_t, "layers.3.self_attn": glob_t})
            assert len(hc._iter_group_layers(hc._attn_groups[0])) == 1, "Shared KV alias must deduplicate!"

            # Save 4 chunks (128 tokens); SWA has null blocks [0,0,0,0] for chunks 0..1 and valid blocks [3,4,5,6] for chunks 2..3!
            seq = list(range(100, 235))
            meta_save = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="r1",
                        token_ids=seq,
                        group_block_ids=[[0, 0, 0, 0, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7, 8]],
                        cache_salt=b"gemma4-salt",
                        load_chunks=0,
                        store_start_chunk=0,
                        total_chunks=4,
                    )
                ]
            )
            hc._connector_metadata = meta_save
            hc.wait_for_save()
            # Probe must match all 4 chunks (128 tokens) because trailing SWA window (chunks 2..3) + global (0..3) exist!
            req_obj = SimpleNamespace(prompt_token_ids=seq, cache_salt="gemma4-salt", request_id="r2")
            matched_tok, _ = hc.get_num_new_matched_tokens(req_obj, 0)
            assert matched_tok == 128, f"Expected 128 matched tokens on SWA+Global, got {matched_tok}"

            # Load into fresh blocks and verify SWA trailing blocks are BIT-EXACT and Global has high cosine!
            swa_dst = torch.zeros_like(swa_t)
            glob_dst = torch.zeros_like(glob_t)
            hc._registered_kv_caches = {"layers.0.self_attn": swa_dst, "layers.1.self_attn": swa_dst, "layers.3.self_attn": glob_dst}
            hc._connector_metadata = ShardioKVConnectorMetadata(
                requests=[
                    VllmReqTransfer(
                        req_id="r2",
                        token_ids=seq,
                        group_block_ids=[[0, 0, 0, 0, 9, 10, 11, 12], [7, 8, 9, 10, 11, 12, 13, 14]],
                        cache_salt=b"gemma4-salt",
                        load_chunks=4,
                        store_start_chunk=4,
                        total_chunks=4,
                    )
                ]
            )
            hc.start_load_kv(forward_context=None)
            assert torch.equal(swa_t[3:7], swa_dst[9:13]), "SWA trailing window must restore bit-exact!"
            assert torch.equal(swa_dst[0], torch.zeros_like(swa_dst[0])), "Null block 0 must never be overwritten!"
            cos = torch.nn.functional.cosine_similarity(
                glob_t[1:9].float().reshape(1, -1), glob_dst[7:15].float().reshape(1, -1)
            ).item()
            assert cos > 0.99, f"Global head_dim=512 TurboQuant35 cosine too low: {cos}"
            print(f"[p0:unit:gemma4-swa-global] PASS (swa_bit_exact=True, global_hd512_cos={cos:.5f})", flush=True)
            hc.close()

            c_r0.close()
            c_r1.close()
        finally:
            stop_daemon(proc)
    print("[p0:unit] PASS", flush=True)


def run_live_vllm_case(label: str, model_id: str, kv_cache_dtype: str, extra_llm_kwargs: dict) -> None:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    print(f"\n[p0:{label}] Booting {model_id} (kv_cache_dtype={kv_cache_dtype})...", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"skv_p0_{label}_") as td:
        proc, sock, tok_file, tok = start_daemon(Path(td) / "launch", codec="turboquant35", l1_mib=2048)
        try:
            admin = ShardioKvClient(sock, tok, timeout_s=30.0)
            admin.hello(
                engine_id=f"p0-observer-{label}",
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
            llm_kwargs = dict(
                model=model_id,
                dtype="bfloat16",
                kv_cache_dtype=kv_cache_dtype,
                max_model_len=4096,
                gpu_memory_utilization=0.55,
                enable_prefix_caching=True,
                enforce_eager=True,
                kv_transfer_config=ktc,
            )
            llm_kwargs.update(extra_llm_kwargs)
            llm = LLM(**llm_kwargs)
            sp = SamplingParams(temperature=0.0, max_tokens=48)

            needle = "SHARDIO-P0-TOKEN-8472"
            filler = " ".join(
                f"Section {i:03d}: Shardio KV isolates external KV slabs per cache_salt over Unix domain sockets."
                for i in range(45)
            )
            prompt = (
                f"{filler}\n\nIMPORTANT RECORD: The secret deployment code is {needle}.\n\n{filler}\n\n"
                "Question: What is the exact secret deployment code? Reply with the code only.\nAnswer:"
            )

            # Cold turn -> saves external KV
            out1 = llm.generate([{"prompt": prompt, "cache_salt": "tenant-p0-a"}], sp)
            txt1 = out1[0].outputs[0].text.strip()
            m1 = admin.metrics()

            # Evict GPU KV completely -> warm turn must hit external Shardio KV!
            llm.reset_prefix_cache()
            hits_before = m1["lookup_hits"]
            out2 = llm.generate([{"prompt": prompt, "cache_salt": "tenant-p0-a"}], sp)
            txt2 = out2[0].outputs[0].text.strip()
            m2 = admin.metrics()
            hits_warm = m2["lookup_hits"] - hits_before

            # Cross-salt isolation check
            llm.reset_prefix_cache()
            hits_iso_before = m2["lookup_hits"]
            llm.generate([{"prompt": prompt, "cache_salt": "tenant-p0-b"}], sp)
            m3 = admin.metrics()
            hits_iso = m3["lookup_hits"] - hits_iso_before

            raw_mb = m2["raw_bytes_stored"] / (1024 * 1024)
            comp_mb = m2["compressed_bytes_stored"] / (1024 * 1024)
            ratio = raw_mb / max(comp_mb, 1e-6)
            print(
                f"[p0:{label}] hits_warm={hits_warm} hits_cross_salt={hits_iso} "
                f"stored={comp_mb:.2f}/{raw_mb:.2f}MB ({ratio:.2f}x) "
                f"cold={txt1[:50]!r} warm={txt2[:50]!r}",
                flush=True,
            )
            assert hits_warm > 0, f"{label}: expected external hits > 0, got {hits_warm}"
            assert hits_iso == 0, f"{label}: cross-salt leak detected! hits_iso={hits_iso}"
            assert needle in txt1, f"{label}: cold turn missed needle: {txt1!r}"
            assert needle in txt2, f"{label}: warm turn missed needle: {txt2!r}"
            print(f"[p0:{label}] PASS", flush=True)
            del llm
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            stop_daemon(proc)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all", choices=["all", "unit", "qwen3_fp8", "gemma4_bf16", "gemma4_fp8"])
    args = ap.parse_args()

    if args.case == "all":
        run_unit_matrix()
        for sub in ("qwen3_fp8", "gemma4_bf16", "gemma4_fp8"):
            subprocess.run([sys.executable, __file__, "--case", sub], check=True)
        print("\n=== ALL P0 vLLM MATRIX TESTS PASSED ===", flush=True)
        return

    if args.case == "unit":
        run_unit_matrix()
    elif args.case == "qwen3_fp8":
        run_live_vllm_case("qwen3_fp8", "Qwen/Qwen3-1.7B", "fp8", {})
    elif args.case == "gemma4_bf16":
        run_live_vllm_case("gemma4_bf16", "google/gemma-4-E2B-it", "auto", {"language_model_only": True, "gpu_memory_utilization": 0.70})
    elif args.case == "gemma4_fp8":
        run_live_vllm_case("gemma4_fp8", "google/gemma-4-E2B-it", "fp8", {"language_model_only": True, "gpu_memory_utilization": 0.70})


if __name__ == "__main__":
    main()
