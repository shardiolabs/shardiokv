#!/usr/bin/env python3
"""Automated receipt verifier for Shardio KV Phase 2 live GPU benchmarks."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def verify(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "shardiokv.phase2.receipt.v1", f"unexpected schema: {data.get('schema')}"

    s32 = data["stock_32k"]
    p32_sync = data["phase2_32k_sync"]
    p32 = data["phase2_32k_async"]
    p64 = data["phase2_64k_async"]
    p128 = data["phase2_128k_async"]

    # 1. Flat O(1) GPU KV across 32K -> 64K -> 128K (< 200 MiB flat!)
    for tag, row in [("32k", p32), ("64k", p64), ("128k", p128)]:
        assert row["active_gpu_kv_mib"] < 200.0, f"{tag} GPU KV not O(1): {row['active_gpu_kv_mib']} MiB"
        assert row["avg_dcbox_prune_pct"] > 94.0, f"{tag} pruning too low: {row['avg_dcbox_prune_pct']}%"
        assert row["cold_compression_x"] > 1.85, f"{tag} compression too low: {row['cold_compression_x']}x"
    assert abs(p128["active_gpu_kv_mib"] - p32["active_gpu_kv_mib"]) < 5.0, (
        f"GPU KV grew between 32K ({p32['active_gpu_kv_mib']}) and 128K ({p128['active_gpu_kv_mib']})"
    )

    # 2. Substantial VRAM reduction at 32K, 64K, and 128K
    assert p32["gpu_kv_reduction_x"] >= 18.0
    assert p64["gpu_kv_reduction_x"] >= 38.0
    assert p128["gpu_kv_reduction_x"] >= 75.0

    # 3. Staggered double-buffered async prefetch reduces p99 latency vs synchronized refresh
    assert p32["decode_p99_ms"] < p32_sync["decode_p99_ms"], (
        f"async p99 ({p32['decode_p99_ms']}ms) not lower than sync p99 ({p32_sync['decode_p99_ms']}ms)"
    )

    # 4. Accuracy on frozen model (multi-needle + 2-fact multi-hop + absent-fact guard)
    acc = p32["accuracy"]
    assert acc["needle_hits"] >= acc["needle_total"] - 1, f"needle recall too low: {acc['needle_hits']}/{acc['needle_total']}"
    assert acc["multihop_ok"] is True, f"multi-hop failed: {acc['multihop_answer']}"
    assert acc["absent_fact_ok"] is True, f"absent-fact guard failed: {acc['absent_fact_answer']}"

    print(
        f"RECEIPT VERIFIED OK ({path.name}):\n"
        f"  GPU: {data['gpu']} | Model: {data['model']} | Codec: {data['codec']}\n"
        f"  32K Stock Full-KV:   {s32['gpu_kv_mib']:.1f} MiB KV | {s32['decode_tok_s']:.1f} tok/s (p99 {s32['decode_p99_ms']:.1f}ms) | needles {s32['needle_hits']}/{s32['needle_total']}\n"
        f"  32K Phase 2 (sync):  {p32_sync['active_gpu_kv_mib']:.1f} MiB KV | {p32_sync['decode_tok_s']:.1f} tok/s (p99 {p32_sync['decode_p99_ms']:.1f}ms)\n"
        f"  32K Phase 2 (async): {p32['active_gpu_kv_mib']:.1f} MiB KV ({p32['gpu_kv_reduction_x']:.1f}x smaller) | {p32['decode_tok_s']:.1f} tok/s (p99 {p32['decode_p99_ms']:.1f}ms) | needles {acc['needle_hits']}/{acc['needle_total']} multihop={acc['multihop_ok']} absent={acc['absent_fact_ok']}\n"
        f"  64K Phase 2 (async): {p64['active_gpu_kv_mib']:.1f} MiB KV ({p64['gpu_kv_reduction_x']:.1f}x smaller) | {p64['decode_tok_s']:.1f} tok/s (p99 {p64['decode_p99_ms']:.1f}ms) | prune {p64['avg_dcbox_prune_pct']:.2f}%\n"
        f"  128K Phase 2 (async):{p128['active_gpu_kv_mib']:.1f} MiB KV ({p128['gpu_kv_reduction_x']:.1f}x smaller) | {p128['decode_tok_s']:.1f} tok/s (p99 {p128['decode_p99_ms']:.1f}ms) | prune {p128['avg_dcbox_prune_pct']:.2f}%"
    )


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("benchmarks/receipts/phase2_live_receipt.json")
    verify(p)
