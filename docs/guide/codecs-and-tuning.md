# Codecs, CUDA IPC & Tuning

## Codec Selection Guide

All codecs are implemented natively in Rust inside `shardiokv-daemon` (with optional runtime-`dlopen` cuBLAS acceleration for `KvtcPerLayer`). Lossy codecs apply **only** to `Channel::AttentionKv`; `Channel::RecurrentState` and `Channel::SinkOrTail` are always stored losslessly (`Passthrough`).

| Codec (`--codec` / wire name) | Calibration Required? | Measured Compression (BF16) | Fidelity | Best For |
|---|---|---|---|---|
| `passthrough` (`Passthrough`) | No | `1.00×` | Bit-exact | Debugging, already-quantized FP8/NVFP4 KV caches, opaque slot blobs (`llama.cpp`, `TensorFold`) |
| `fp8e4m3` (`Fp8E4m3`) | No | `1.91×–1.97×` | `cos = 0.99966`; exact recall on GB10 Glimmer 1.5 and RTX 4090 Qwen3-0.6B | Lowest-latency ~2× compression (`37 µs` decode p50 on GB10, `444 µs` on RTX 4090 with compact `FP8M` GPU dequantization); faster than `passthrough` on RTX 4090 Turn 1 warm TTFT (`0.148 s` vs `0.153 s`; Turn 2 `0.176 s` vs `0.153 s`) while cutting stored KV bytes `1.91×` and 4×8K daemon RSS by `33.5%` (`2,473` vs `3,721 MiB`) |
| `turboquant35` (`TurboQuant35`, default) | No | `3.29×–4.33×` | Exact passkey recall on tested RoPE vLLM/SGLang workloads (`Qwen3-1.7B`, `Qwen3-4B`, `Qwen3.8-27B`, `Qwen4-35B-A3B`; see NoPE and raw-completion caveats in benchmarks) | High-density zero-calibration 3–4× compression across host RAM and durable NVMe L2 |
| `turboquant25` (`TurboQuant25`) | No | `~5.44×` | `cos = 0.98253` | High-density multi-tenant host RAM when calibration is impractical |
| `kvtc` (`KvtcPerLayer`) | Yes (`.skvcalib` v1 or grouped v2) | `7.63×` (`Qwen3-1.7B` v1) / `11.14×` (`Qwen3-0.6B` grouped v2) / `17×–19×` non-sink | Exact passkey recall (`0.85 ms` cuBLAS p50 on 1.7B; `15.35 MiB` compact v2 artifact on 0.6B) | Maximum compression for long-lived production models where storage density dominates |

---

## Calibrating `KvtcPerLayer` (`.skvcalib`)

Generate a per-model PCA + bit-allocation calibration artifact once using `shardiokv calibrate`:

```bash
pip install "shardiokv[calibrate]"
shardiokv calibrate \
  --model Qwen/Qwen3-1.7B \
  --out /var/lib/shardiokv/qwen3-1.7b.skvcalib \
  --target-ratio 16.0

# Optional compact .skvcalib v2: joint cross-layer greedy rate-distortion allocation + shared group PCA basis (~2.7x smaller artifact)
shardiokv calibrate \
  --model Qwen/Qwen3-0.6B \
  --out /var/lib/shardiokv/qwen3-0.6b-v2.skvcalib \
  --target-ratio 16.0 \
  --group-size 4 \
  --shared-basis
```

Then start the daemon with `--codec kvtc --kvtc-calib /var/lib/shardiokv/qwen3-1.7b.skvcalib`:
- `--kvtc-device auto` (default): uses `dlopen` `libcublas.so` when a GPU is available, falling back to CPU.
- `--kvtc-device cpu`: keeps `shardiokv-daemon` 100% CPU-only so it never creates a CUDA context on GPU 0 (recommended when running alongside deep-parked GPU engines such as Keystone `residency: deep`).
- `--kvtc-device cuda`: forces cuBLAS acceleration.

The daemon computes the SHA-256 digest of the `.skvcalib` file and returns it in `HelloAck`; connectors bind chunk keys to that exact `calib_digest` so swapping calibration files never serves mismatched projections.

---

## Data-Plane Transport: `memfd` vs. Zero-SDK `CUDA IPC`

| Transport | How It Works | When to Use |
|---|---|---|
| **`memfd` (`SCM_RIGHTS` + `cudaHostRegister`)** | Engine writes contiguous GPU-packed slabs into double-buffered `memfd` banks registered with CUDA via stdlib `ctypes` (`cudaHostRegister`, matching `torch.empty(..., pin_memory=True)` PCIe DMA bandwidth with zero compiled extensions); daemon decodes directly into `memfd` in parallel with zero output heap allocations (and for `Fp8E4m3`, copies compact `FP8M` payloads directly via `raw_fp8_dst_offset` for ~2× less PCIe H2D traffic and GPU-side pure-PyTorch dequantization). | Default on all Linux hosts (discrete GPUs and unified memory), CPU-only daemon (`--kvtc-device cpu`), and multi-container mounts. |
| **`CUDA IPC` (`PoolKind::CudaIpc`, `v0.2`)** | Engine exports a 64-byte `cudaIpcMemHandle_t` + allocation offset via stdlib `ctypes` (`libcudart.so` + `libcuda.so.1`); daemon opens GPU memory directly via runtime `dlopen` (zero CUDA SDK required at compile time). | Discrete GPUs where you want direct GPU-to-daemon DMA without an intermediate host `memfd` copy. Automatically falls back to `memfd` if CUDA IPC is unavailable. |

---

## Sizing L1 DRAM, Durable L2 NVMe, and Multi-Node Peer Pools

- **`--l1-mib <N>`**: Hard cap on compressed bytes held in L1 DRAM (true LRU eviction, protected by a 5-second `BatchExists → StartLoad` pin lease so an evicted chunk is never dropped mid-fetch).
- **`--per-salt-mib <N>`**: Optional hard cap per `cache_salt` so no single tenant can evict another tenant's hot prefix cache.
- **`--l2-dir <path>` + `--l2-max-mib <N>`**: Optional L2 NVMe spillover. Evicted L1 chunks spill atomically (`temp + rename`, mode `0600`) with `POSIX_FADV_DONTNEED` to avoid polluting the Linux page cache. Without `--l2-durable`, `.skv` files are swept on daemon startup.
- **`--l2-durable`**: Opt-in restart persistence for standard L2 (requires `--l2-dir`, refused under `--retention zero`). Uses an O(1) append-only WAL (`manifest.v2.wal`) compacted periodically into a BLAKE3-checksummed binary snapshot (`manifest.v2.bin`, mode `0600`, `O_NOFOLLOW` opens, exclusive temp files, parent-dir `fsync`), bounded at 250,000 L2 entries via LRU eviction. Fails closed on corrupt snapshots instead of deleting `.skv` files, quiesces active dispatches and flushes hot L1 chunks to L2 under a 20 s bounded deadline with periodic 256-chunk checkpoints on graceful `SIGTERM`/`SIGINT` shutdown (`TimeoutStopSec=60s` in shipped systemd units), verifies BLAKE3 payload integrity on every L2 read (evicting corrupt files cleanly), and sweeps orphaned regular `.skv` / `.tmp` files on startup while honoring `--l2-max-mib` and `--per-salt-mib`.
- **Multi-Node Peer KV Pool (`--peer-listen` / `--peer`)**: Opt-in peer mesh across `shardiokv` daemons (single-host daemons open zero network sockets unless `--peer-listen` is configured).
  - `--peer-listen <ip:port>`: Serve compressed `EncodedChunk`s over authenticated TCP (or built-in TLS/mTLS) to peer daemons (both local `StartLoad` and peer serving execute L2 NVMe reads lock-free in parallel outside the arena mutex). Pass `--peer-tls-cert <pem> --peer-tls-key <pem> --peer-tls-ca <pem>` (and optional `--peer-tls-server-name <name>`) for built-in mutual TLS with zero plaintext downgrade; when `--peer-tls-*` flags are omitted, peer links use plaintext TCP and should run only over loopback, a private cluster VLAN, WireGuard/Tailscale, or an external TLS tunnel.
  - `--peer <host:port>` (repeatable): Peer daemons queried in parallel on bounded I/O threads (separate from Rayon's CPU compression pool) under an absolute `--peer-timeout-ms` deadline (default `2000`), with split `Exists`/`Get` budgets, per-peer failure cooldowns, and fallback owners so one black-holed peer does not starve healthy peers. Compressed bytes travel directly over TCP, are verified against expected key/salt/model/channel/size and decoded before local promotion, and are fenced by a purge generation counter and cluster promotion-suppression window so in-flight fetches cannot resurrect revoked scopes. Pass `--no-peer-promote` to disable local promotion.
  - `--peer-token-file <path>`: Optional owner-only (`0600`/`0400`) shared cluster token file (>= 32 non-whitespace chars; defaults to `--token-file`).
  - `shardiokv purge ... --propagate`: Fans out salt, model, or full purges across all configured direct peers (configure a full mesh so every peer is reachable directly from any purging node) and explicitly reports any unreachable `failed_peers` (exiting non-zero on partial failure).
  - `Locate` RPC (`client.locate(keys)`): Non-pinning query returning per-node contiguous prefix match lengths across `"local"` and every peer for KV-aware routing without distorting LRU eviction.
