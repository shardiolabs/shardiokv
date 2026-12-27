#!/usr/bin/env python3
"""Configure NVIDIA TensorRT-LLM (PyTorch backend) with `ShardioTrtLlmScheduler` & `ShardioTrtLlmWorker`."""

from __future__ import annotations

import os
from pathlib import Path
from shardiokv_trtllm import ShardioTrtLlmConfig, ShardioTrtLlmScheduler, ShardioTrtLlmWorker


def build_config() -> ShardioTrtLlmConfig:
    uid = os.getuid()
    return ShardioTrtLlmConfig(
        socket_path=os.environ.get("SHARDIOKV_SOCKET", f"/run/user/{uid}/shardiokv/shardiokv.sock"),
        token_file=os.environ.get(
            "SHARDIOKV_TOKEN_FILE", str(Path.home() / ".local/state/shardiokv/launch.token")
        ),
        model_id=os.environ.get("SHARDIOKV_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct"),
        codec=os.environ.get("SHARDIOKV_WIRE_CODEC", "TurboQuant35"),
        block_size=32,
        head_dim=128,
        n_kv_heads=8,
        use_cuda_ipc=True,
    )


if __name__ == "__main__":
    cfg = build_config()
    sched = ShardioTrtLlmScheduler(config=cfg)
    worker = ShardioTrtLlmWorker(config=cfg)
    print("Connected TensorRT-LLM connector:", cfg)
    worker.close()
    sched.close()
