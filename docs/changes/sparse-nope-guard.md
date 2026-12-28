# Status: Fail-closed `--sparse` NoPE architecture guard & HiSparse UDS timeout hardening — 2026-12-28 (branch `feat/sparse-nope-guard`)

- **NoPE auto-guard (`python/shardiokv_vllm/sparse_guard.py`, `sparse_backend.py`, `crates/shardiokv-daemon/src/cli_run.rs`):**
  - Added pure-Python `detect_nope_reason()` and `enforce_sparse_nope_guard()` invoked at `ShardioSparseMetadataBuilder.__init__` before allocating GPU/memfd runtime resources. Refuses models declaring NoPE full-attention layers (`layer_rope_theta == 0`, Transformers v5 `rope_parameters` with `rope_type: "none"` / `rope_theta: 0` / `partial_rotary_factor: 0`, `no_rope_layer_interval`, `no_rope_layers` masks/lists, `use_rope=False`, `positional_embedding_type="none"`), directing operators to standard `shardiokv run -- ...` (`SupportsHMA`).
  - Added explicit `--sparse-allow-nope` flag to `shardiokv run` (validated to require `--sparse`, exporting `SHARDIOKV_SPARSE_ALLOW_NOPE=1`) for research overrides.
- **HiSparse UDS socket timeout (`python/shardiokv_vllm/hisparse_adapter.py`):**
  - Raised `ShardioSparseOffloadClient`'s UDS client timeout from the 10 s default to `60.0 s` (above `sparse_prefetch_wait`'s 30 s budget) so slow NVMe prefetches cannot trigger premature fail-closed socket closes.
- **Verification:**
  - CPU/synthetic tests (not live GPU qualification): `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo test --workspace --locked`, `scripts/check-release-docs.sh`, zero-dependency Python `test_multi_engine_sparse_guard.py` + full `test_multi_engine_*.py` and `test_run_proxy_doctor_e2e.py`.

# Release note: Safety & Reliability

- **Fail-closed `--sparse` NoPE guard and HiSparse timeout hardening.** `shardiokv run --sparse` now detects NoPE full-attention models (such as `Muse-Glimmer-1.5` or iRoPE/Llama-4 configs) at startup and refuses launch with an actionable message pointing to standard `shardiokv run` (`SupportsHMA`), unless explicitly overridden with `--sparse-allow-nope` (`SHARDIOKV_SPARSE_ALLOW_NOPE=1`). Raised the HiSparse UDS socket timeout to `60 s` to stay above the `30 s` async prefetch wait.
