#!/usr/bin/env bash
# Launch SGLang 1.0.1+ with a managed Shardio KV daemon (zero JSON boilerplate).
# Usage: MODEL=Qwen/Qwen3-1.7B ./examples/sglang/start-sglang-with-shardiokv.sh
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-1.7B}
CODEC=${SHARDIOKV_CODEC:-turboquant35}
L1_MIB=${SHARDIOKV_L1_MIB:-4096}
PORT=${SGLANG_PORT:-30000}

exec shardiokv run \
  --codec "$CODEC" \
  --l1-mib "$L1_MIB" \
  -- \
  python3 -m sglang.launch_server --model-path "$MODEL" --port "$PORT"
