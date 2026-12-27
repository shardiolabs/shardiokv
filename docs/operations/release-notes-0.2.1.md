# Shardio KV 0.2.1

Unified `shardiokv` CLI UX release—one executable (`shardiokv`) for serving, inspecting, purging, and calibrating your external KV cache, with full backwards compatibility for `shardiokv-daemon` and `shardiokv-calibrate`.

## What's New

- **Unified `shardiokv` CLI**:
  - `shardiokv --version` / `shardiokv --help`
  - `shardiokv serve` — starts the KV-cache daemon (defaults to `$XDG_RUNTIME_DIR/shardiokv/shardiokv.sock` and `~/.local/state/shardiokv/launch.token`, auto-provisioning `0700`/`0600` on first start)
  - `shardiokv status [--json]` — queries live codec, L1/L2 usage, compression ratio, hits/misses, evictions, and encode/decode p50 latency
  - `shardiokv purge (--all | --salt <text> | --model-digest <hex>) [--json]` — synchronous cache eviction from the terminal
  - `shardiokv calibrate [ARGS...]` — delegates cleanly to `shardiokv_calibrate`
- **Cleaner `systemd` unit name**: `shardiokv.service` (`systemctl --user enable --now shardiokv`).
- **100% backwards-compatible**: ships `bin/shardiokv-daemon` as a thin compatibility wrapper (`exec shardiokv "$@"`) and keeps `shardiokv-calibrate` so existing scripts and Keystone integrations work without modification.

## Quick Install

```bash
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.2.1/install.sh | sh -s -- --version v0.2.1 --systemd
pip install --no-deps https://github.com/shardiolabs/shardiokv/releases/download/v0.2.1/shardiokv-0.2.1-py3-none-any.whl
```
