#!/usr/bin/env bash
# Start shardiokv-daemon alongside SGLang 1.0.1+ dynamic HiCache L3 storage.
# Usage: MODEL=Qwen/Qwen3-1.7B ./examples/sglang/start-sglang-with-shardiokv.sh
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-1.7B}
CODEC=${SHARDIOKV_CODEC:-turboquant35}
WIRE_CODEC=${SHARDIOKV_WIRE_CODEC:-TurboQuant35}
L1_MIB=${SHARDIOKV_L1_MIB:-4096}
PORT=${SGLANG_PORT:-30000}

RUN_DIR="${XDG_RUNTIME_DIR:-/tmp}/shardiokv-sglang-$$"
mkdir -p "$RUN_DIR"
chmod 0700 "$RUN_DIR"
SOCK="$RUN_DIR/shardiokv.sock"
TOK="$RUN_DIR/launch.token"
(umask 077 && od -An -tx1 -N32 /dev/urandom | tr -d ' \n' >"$TOK")

DAEMON_PID=""
cleanup() {
  if [ -n "$DAEMON_PID" ] && kill -0 "$DAEMON_PID" 2>/dev/null; then
    kill -TERM "$DAEMON_PID" 2>/dev/null || true
    wait "$DAEMON_PID" 2>/dev/null || true
  fi
  rm -rf "$RUN_DIR"
}
trap cleanup EXIT INT TERM

shardiokv-daemon \
  --socket "$SOCK" \
  --token-file "$TOK" \
  --l1-mib "$L1_MIB" \
  --codec "$CODEC" &
DAEMON_PID=$!

for _ in $(seq 1 50); do
  [ -S "$SOCK" ] && break
  sleep 0.1
done

HICACHE_CFG=$(cat <<EOF
{
  "backend_name": "shardiokv",
  "module_path": "shardiokv_sglang.hicache",
  "class_name": "ShardioHiCacheStorage",
  "socket_path": "$SOCK",
  "token_file": "$TOK",
  "codec": "$WIRE_CODEC"
}
EOF
)

exec python3 -m sglang.launch_server \
  --model-path "$MODEL" \
  --port "$PORT" \
  --enable-hierarchical-cache \
  --hicache-storage-backend dynamic \
  --hicache-storage-backend-extra-config "$HICACHE_CFG"
