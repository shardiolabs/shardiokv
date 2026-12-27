# Contributing to Shardio KV

Bug reports, documentation improvements, tests, and focused pull requests are
welcome. Report suspected security vulnerabilities privately via
[SECURITY.md](SECURITY.md), not in a public issue.

## Before changing code

Read [AGENTS.md](AGENTS.md) and [docs/runbooks/current-status.md](docs/runbooks/current-status.md).
Open an issue before a large architecture or wire-protocol change.

## Development setup

Use Linux with Git, Rust (pinned in `rust-toolchain.toml`), `rustfmt`, `clippy`,
a C++17 compiler (`g++`), `make`, `python3`, `curl`, and `binutils` (`readelf`,
`strip`). CPU checks do not require a GPU or an installed inference engine.

```bash
rustup component add rustfmt clippy
scripts/ci-local.sh
```

## Pull requests

- Target `main` and keep each pull request focused on one change.
- Add a change file under `docs/changes/<short-slug>.md` (see
  [docs/changes/README.md](docs/changes/README.md)).
- Include the exact `scripts/ci-local.sh` summary in the pull request body.
- **CPU and synthetic tests are not live GPU qualification.** Clearly separate
  CPU/unit verification from live GPU engine receipts.
