#!/usr/bin/env bash
# Start shardiokv-daemon alongside a local vLLM server with TurboQuant35 compression.
# Usage: MODEL=Qwen/Qwen3-1.7B ./examples/vllm/start-vllm-with-shardiokv.sh
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-1.7B}
CODEC=${SHARDIOKV_CODEC:-turboquant35}
WIRE_CODEC=${SHARDIOKV_WIRE_CODEC:-TurboQuant35}
L1_MIB=${SHARDIOKV_L1_MIB:-4096}
PORT=${VLLM_PORT:-8000}

RUN_DIR="${XDG_RUNTIME_DIR:-/tmp}/shardiokv-vllm-$$"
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

KV_CFG=$(cat <<EOF
{
  "kv_connector": "ShardioKVConnector",
  "kv_connector_module_path": "shardiokv_vllm.connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "socket_path": "$SOCK",
    "token_file": "$TOK",
    "codec": "$WIRE_CODEC",
    "chunk_blocks": 4
  }
}
EOF
)

exec vllm serve "$MODEL" --port "$PORT" --kv-transfer-config "$KV_CFG"
