# Shardio KV (`shardiokv`) — working agreement

Standalone, zero-Python Rust external KV-cache storage, transform-coding, and
sparse-offload daemon (`shardiokv-daemon`), lean UDS+`memfd` transport
(`shardiokv-ipc`), C-ABI client library (`libshardiokv_client.so`), and pure-Python
zero-ABI engine connectors (`shardiokv_vllm`, `shardiokv_sglang`,
`shardiokv_calibrate`).

Current phase: `0.2.0` release preparation (`CUDA IPC` pools, native `Fp8E4m3`
and `TurboQuant25` codecs, multi-engine connectors for TensorRT-LLM / llama.cpp
/ TensorFold / MLX, standalone systemd packaging, Docker/PyPI workflows, and
operator guides). `0.1.0` was the first public release. Only the owner
publishes releases.

This file is the working agreement for every contributor, human or coding agent.

## Authoritative documents

1. `docs/ARCHITECTURE.md` — wire protocol v1, codec design, isolation invariants.
2. `docs/runbooks/current-status.md` — **the single status authority.** What is
   live-GPU-qualified, what is experimental preview, what is deferred, and what
   remains. Pending PR entries live in `docs/changes/` until folded at release.
3. `docs/operations/releasing.md` — reproducible packaging, verification, and
   draft-release workflow.

## Documentation rules

- **One status document.** `docs/runbooks/current-status.md` only. Do not create
  `progress.md` or per-slice narrative files.
- **A pull request adds a change file; it does not edit the status runbook or
  release notes directly.** Add one file under `docs/changes/<short-slug>.md`
  using the format in `docs/changes/README.md`.
- **Never persist regenerable output.** Do not commit `build/`, `dist/`,
  `*.egg-info/`, `*.skvcalib`, compiled C++ binaries, or diff dumps.
- **Keep published material neutral.** Never name downstream platforms,
  customers, private hostnames, IPs, or local user paths (`/home/<user>`) in
  tracked files, fixtures, commits, or release notes.

## Verification

Run `scripts/ci-local.sh` before every push. It runs CI's exact steps under CI
limits (4 cores via `taskset`, 16 GiB via `systemd-run --user --scope` when
usable, pinned `shellcheck v0.11.0`):

- `fmt` (`cargo fmt --all --check`)
- `clippy` (`cargo clippy --workspace --all-targets --locked -- -D warnings`)
- `unit` (`cargo test --workspace --locked`)
- `capi` (`cargo build --release -p shardiokv-capi && make -C cpp/shardiokv_llamacpp clean all`)
- `python` (clean-venv wheel install + `shardiokv-calibrate --help` + imports)
- `shellcheck` (pinned `v0.11.0` over `packaging/*.sh` and `scripts/*.sh`)
- `packaging` (`scripts/verify-packaging.sh` reproducible double-build + `install.sh` roundtrip)

**CPU and synthetic unit tests are not live GPU qualification.** Passing unit
or synthetic-tensor tests never establishes that an inference engine recipe
works live. State explicitly in every status entry and release note what was
qualified live on GPU vs. unit-tested.

Land changes on `main` via pull request once the repo is public. Never publish
releases automatically; automation stops at a verified draft release. Only the
owner publishes releases.
