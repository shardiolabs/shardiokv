# Status: Engineering-first rewrite of README, Quickstart, and benchmark receipts — 2026-12-27 (branch `docs/technical-credibility-rewrite`)

- Rewrote `README.md` and `docs/guide/getting-started.md` in an engineering-first register following a 3-model advisory board review (systems positioning, editorial rigor, and layout IA): removed consumer-explainer prose, added dual-path architecture diagram (standard prefix caching vs. separate vLLM `--sparse` path), standard cold/warm benchmark table, inline sparse-mode misses, explicit "Use something else when" scope boundary, and codec/support matrices.
- Updated `docs/guide/benchmarks.md` to add the GB10 `Qwen3.8-27B-NVFP4` standard cold/warm comparison (`25.73 s → 4.88 s`), RTX 4090 `llama.cpp` proxy restart run (`77.9 ms → 26.6 ms`), and `Qwen3-0.6B` `TurboQuant35` run (`205.5 → 70.7 MB`), and corrected dense 120K (`missed`), hybrid 31K (`0/3` positive probes), and Glimmer sparse memory/miss rows to match the raw JSON receipts.
- Clarified historical vs. shipped `v0.5.0` behavior at the top of `docs/ARCHITECTURE.md` (CUDA IPC host transfers, synchronous standard load, SHA-256 Python connector keys vs. BLAKE3 in native Rust).
- Verification: `scripts/ci-local.sh --only docs` and `scripts/ci-local.sh --only shellcheck` (CPU/docs checks only; no new live GPU runs).

# Release note: none
