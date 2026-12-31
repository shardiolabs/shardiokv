# Installing Shardio KV

Install the native Shardio KV binary on Linux `x86_64` or `aarch64` (glibc `>= 2.35`). It includes the cache service (`shardiokv serve`), one-command launcher (`shardiokv run`), streaming proxy (`shardiokv proxy`), diagnostics (`shardiokv doctor`), C-ABI library (`libshardiokv_client.so` + `shardiokv.h`), and C++17 `llama.cpp` slot CLI (`shardiokv-llamacpp-slot`).

If you use **vLLM** or **SGLang**, install the pure-Python connector wheel (`shardiokv`, requires Python `3.10+`) inside the Python environment that runs your engine. **The `llama.cpp` proxy works without Python.**

The installer leaves your existing inference engines, model files, and GPU drivers untouched.

---

## 1. Quick Linux Install (`install.sh`)

`install.sh` verifies `SHA256SUMS`, checks your system's glibc version against `BUILDINFO`, executes `shardiokv-daemon --version` before placing files, and records every installed path for clean uninstallation.

### Current user (`~/.local`)

```bash
curl -fsSL https://labs.shardio.ai/shardiokv/install.sh | sh
```

*(Redirects directly to `https://github.com/shardiolabs/shardiokv/releases/latest/download/install.sh`.)*

Install the user `systemd` unit at the same time:

```bash
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/latest/download/install.sh | sh -s -- --systemd
systemctl --user enable --now shardiokv
shardiokv status
```

Keep the user service running after logout:

```bash
loginctl enable-linger "$USER"
```

### System-wide (`/usr/local` + hardened system unit)

```bash
sudo useradd --system --no-create-home --shell /usr/sbin/nologin shardiokv
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/latest/download/install.sh | sudo sh -s -- --system --systemd
sudo systemctl enable --now shardiokv
```

Customize daemon settings (pool size, codec, L2 cap) via an environment file instead of editing the unit directly:
- User service: `~/.config/shardiokv/daemon.env`
- System service: `/etc/shardiokv/daemon.env`

See [examples/systemd/daemon.env.example](../../examples/systemd/daemon.env.example).

### Pin a specific version or uninstall

```bash
# Install a pinned release
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/download/v0.9.0/install.sh | sh -s -- --version v0.9.0

# Clean uninstall (removes binaries, library, header, and unit; keeps state dirs)
curl -fsSL https://github.com/shardiolabs/shardiokv/releases/latest/download/install.sh | sh -s -- --uninstall
```

---

## 2. Python Engine Connectors (`shardiokv`)

Install into your engine's Python virtual environment (`vllm`, `sglang`, `tensorrt_llm`, `mlx-lm`, or a dedicated orchestration venv). Because `shardiokv` has **zero compiled extensions and zero required dependencies**, it never touches PyTorch, CUDA, or NumPy versions.

```bash
# Install from the pinned GitHub release wheel (Python 3.10+, inside your engine venv)
python -m pip install --no-deps \
  https://github.com/shardiolabs/shardiokv/releases/download/v0.9.0/shardiokv-0.9.0-py3-none-any.whl

# Optional: install KVTC calibration dependencies from a source checkout (numpy, torch, transformers)
python -m pip install ".[calibrate]"
```

Verify imports:

```bash
python -c "import shardiokv_vllm.connector, shardiokv_sglang.hicache, shardiokv_trtllm, shardiokv_llamacpp, shardiokv_tensorfold, shardiokv_mlx; print('OK')"
```

---

## 3. Container Image (Docker / OCI)

Build locally from the repository root:

```bash
docker build -t shardiokv:local .
docker run --rm shardiokv:local --version
```

Or pull a multi-arch (`linux/amd64`, `linux/arm64`) image from GHCR once published:

```bash
docker pull ghcr.io/shardiolabs/shardiokv:v0.9.0
```

Mount shared `0700` runtime and state directories writable by container UID `10001` so host or sidecar engine containers can reach `shardiokv.sock` and `launch.token`. When passing `--token-file` explicitly, pre-create that `0600` token file on the host (omit `--token-file` to let `shardiokv serve` auto-create a `0600` token at its default state path):

```bash
docker run --rm \
  -v /run/shardiokv:/run/shardiokv \
  -v /var/lib/shardiokv:/var/lib/shardiokv \
  ghcr.io/shardiolabs/shardiokv:v0.9.0 \
  serve \
  --socket /run/shardiokv/shardiokv.sock \
  --token-file /var/lib/shardiokv/launch.token \
  --l1-mib 4096 \
  --l2-dir /var/lib/shardiokv/l2 \
  --codec turboquant35
```

---

## 4. Building from Source

Requires Rust `1.99.0` (pinned in [rust-toolchain.toml](../../rust-toolchain.toml)) and a C++17 compiler (`g++` or `clang++`) if building `shardiokv-llamacpp-slot`.

```bash
git clone https://github.com/shardiolabs/shardiokv.git
cd shardiokv

# Build release daemon and libshardiokv_client.so
cargo build --release --locked -p shardiokv-daemon -p shardiokv-capi

# Optional: build C++17 llama-server slot CLI
make -C cpp/shardiokv_llamacpp

# Install Python wheel from local checkout
pip install --no-deps .

# Run full local CI + reproducible packaging verification
scripts/ci-local.sh
```
