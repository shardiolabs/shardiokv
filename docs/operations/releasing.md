# Releasing Shardio KV

Only the owner publishes a release. Contributors and automation stop at a draft.

## Release line & branches

- `main` is the release line for minor/major releases (`0.1.0`, `0.2.0`).
- Once a minor release is tagged, patch releases are cut from `release/<major>.<minor>`
  (for example `release/0.1`), created at the tagged commit.
- Never push directly to `main` or a release branch once public; land release
  preparation via pull request.

## Release steps

1. **Sync repository docs & verify locally with `scripts/ci-local.sh`.**
   Note that `scripts/check-release-docs.sh` runs on every PR, so bumping
   `[workspace.package].version` in `Cargo.toml` immediately requires updating
   `pyproject.toml`, `Cargo.lock`, `README.md`, `docs/guide/install.md`,
   `docs/guide/getting-started.md`, `docs/guide/benchmarks.md`,
   `docs/guide/engines.md`, `CHANGELOG.md`, `docs/runbooks/current-status.md`,
   and `docs/operations/release-notes-<version>.md` in the same release-prep PR.
   Run `scripts/ci-local.sh` so `scripts/check-release-docs.sh` (plus its
   regression tests), reproducible double-build packaging, and `install.sh`
   roundtrip all pass before tagging.

2. **Build both Linux architectures (`x86_64` and `aarch64`) + Python wheel**
   from the exact tested commit via either:
   - Running `.github/workflows/release-build.yml` (`workflow_dispatch`) with
     the exact Rust version pinned in `rust-toolchain.toml` (`1.99.0`). The
     workflow builds `x86_64` and `aarch64` on `ubuntu-22.04` / `ubuntu-22.04-arm`,
     builds twice and byte-compares the archives, runs `scripts/verify-packaging.sh`,
     checks the `glibc <= 2.35` floor, builds the universal pure-Python wheel,
     generates `SHA256SUMS`, and uploads `release-assets` (it never publishes).
   - Or building locally on each target architecture (`x86_64` and `aarch64`
     separately) via `packaging/release.sh dist`, combining both architecture
     tarballs with the universal wheel (`python3 -m pip wheel --no-deps -w dist .`),
     and running `packaging/release.sh --sums dist`.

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

6. **Owner publishes** the draft release when ready, and dispatches the
   multi-arch container workflow from the release tag with publishing enabled:
   ```bash
   gh workflow run container.yml \
     --repo shardiolabs/shardiokv \
     --ref v<version> \
     -f tag=v<version> \
     -f push=true
   ```
   (`push` defaults to `false` for dry-run builds.) Once green, verify that both
   `linux/amd64` and `linux/arm64` manifests are present for
   `ghcr.io/shardiolabs/shardiokv:v<version>`.

7. **Sync the Shardio Labs website (`shardioai/platform`, `apps/labs`) in the
   same release cycle.**
   Open a PR on `shardioai/platform` updating:
   - `apps/labs/src/lib/site.ts`: bump `SHARDIOKV_LATEST_RELEASE` to `<version>`
     and update the Shardio KV description/links in `llmsTxt()`.
   - `apps/labs/src/app/page.tsx`: keep the Labs entry-page Shardio KV
     showcase, version eyebrow, and facts current.
   - `apps/labs/src/app/projects/page.tsx`: keep the Shardio KV project card
     current.
   - `apps/labs/src/app/projects/shardiokv/page.tsx`: update capabilities,
     install commands, live GPU benchmark measurements, and FAQ.
   - `apps/labs/src/app/benchmarks/page.tsx`: keep Shardio KV version and
     benchmark receipt links current.
   - `apps/labs/tests/routes.mjs` & `apps/labs/tests/site.test.ts`: update
     version assertions and verify `npm run lint && npm run typecheck && npm test && npm run build && npm run test:routes`.
   - Once deployed, smoke-test `https://labs.shardio.ai/projects/shardiokv`
     (`HTTP 200`) and `curl -fsSL https://labs.shardio.ai/shardiokv/install.sh | sh -s -- --version v<version>`.
