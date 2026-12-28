# Status: Automated release docs sync guard and Labs checklist — 2026-12-27 (branch `chore/release-docs-guard`)

- Added `scripts/check-release-docs.sh` and regression suite `python/tests/test_check_release_docs.py`, wired into `scripts/ci-local.sh` (`docs` step) and `.github/workflows/ci.yml`, to enforce exact version parity across `Cargo.toml`, `pyproject.toml`, `README.md`, `docs/guide/install.md`, `docs/guide/getting-started.md`, `CHANGELOG.md`, `docs/runbooks/current-status.md`, and `docs/operations/release-notes-<version>.md` (rejecting stale pins, version-suffix typos, commented TOML mismatches, missing public guides, and internal `Phase 1/2` phrasing or lab hostnames).
- Updated [releasing.md](../operations/releasing.md) with the version-bump policy, per-architecture local packaging note, explicit `container.yml` dispatch inputs (`--ref v<version>`, `tag=v<version>`, `push=true`), and post-release `shardioai/platform` (`apps/labs`) sync checklist.
- Updated [install.md](../guide/install.md) with the `https://labs.shardio.ai/shardiokv/install.sh` shortcut and container UID `10001` / `--token-file` bind-mount requirements.
- Corrected the `Muse-Glimmer-1.5-30B-fp8` sparse row in [benchmarks.md](../guide/benchmarks.md) to match its raw receipt (`6/6` sparse probes failed, including the absent-fact control).
- Verification: CPU/script tests only (`scripts/ci-local.sh --only docs` and `scripts/ci-local.sh --only shellcheck`); no live GPU runs.

# Release note: none
