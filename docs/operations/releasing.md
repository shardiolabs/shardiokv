# Releasing Shardio KV

Only the owner publishes a release. Contributors and automation stop at a draft.

## Release line & branches

- `main` is the release line for minor/major releases (`0.1.0`, `0.2.0`).
- Once a minor release is tagged, patch releases are cut from `release/<major>.<minor>`
  (for example `release/0.1`), created at the tagged commit.
- Never push directly to `main` or a release branch once public; land release
  preparation via pull request.

## Release steps

1. **Verify locally with `scripts/ci-local.sh`.**
   Ensure `Cargo.toml`, `pyproject.toml`, `Cargo.lock`, `CHANGELOG.md`,
   `docs/runbooks/current-status.md`, and `docs/operations/release-notes-<version>.md`
   are up to date and pass every gate in `scripts/ci-local.sh` (including
   reproducible double-build packaging and `install.sh` roundtrip).

2. **Build both Linux architectures (`x86_64` and `aarch64`) + Python wheel**
   from the exact tested commit via either:
   - Running `.github/workflows/release-build.yml` (`workflow_dispatch`) with
     the exact Rust version pinned in `rust-toolchain.toml` (`1.99.0`). The
     workflow builds `x86_64` and `aarch64` on `ubuntu-22.04` / `ubuntu-22.04-arm`,
     builds twice and byte-compares the archives, runs `scripts/verify-packaging.sh`,
     checks the `glibc <= 2.35` floor, builds the universal pure-Python wheel,
     generates `SHA256SUMS`, and uploads `release-assets` (it never publishes).
   - Or building locally via `packaging/release.sh dist`, building the wheel via
     `python3 -m pip wheel --no-deps -w dist .`, and running
     `packaging/release.sh --sums dist`.

3. **Verify packaging & privacy scan locally.**
   ```bash
   scripts/verify-packaging.sh dist/shardiokv-<version>-linux-<arch>.tar.gz
   ```
   Confirm zero hardcoded user paths, zero leaked lab hostnames/customer names,
   matching `SHA256SUMS`, and clean `install.sh` + `--uninstall` verification.

4. **Create a draft GitHub release** tagged `v<version>` on the tested commit
   with the release tarballs, `.sha256` files, pure-Python wheel, `install.sh`,
   and `SHA256SUMS`, using `docs/operations/release-notes-<version>.md` as the
   release description (`gh release create v<version> --draft --notes-file ...`).

5. **Check the draft live** on a real GPU host by installing from the draft
   directory via `SHARDIOKV_INSTALL_BASE_URL=file:///path/to/dist sh install.sh --version v<version>`,
   starting `shardiokv-daemon`, and running a real inference request.

6. **Owner publishes** the draft release when ready.
