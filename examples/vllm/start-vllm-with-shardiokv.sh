#!/usr/bin/env bash
# Launch vLLM with a managed Shardio KV daemon (zero JSON boilerplate).
# Usage: MODEL=Qwen/Qwen3-1.7B ./examples/vllm/start-vllm-with-shardiokv.sh
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-1.7B}
CODEC=${SHARDIOKV_CODEC:-turboquant35}
L1_MIB=${SHARDIOKV_L1_MIB:-4096}
PORT=${VLLM_PORT:-8000}

exec shardiokv run \
  --codec "$CODEC" \
  --l1-mib "$L1_MIB" \
  -- \
  vllm serve "$MODEL" --port "$PORT"
