#!/usr/bin/env python3
"""Sync and hydrate `tensorfold-native --prompt-cache-disk` snapshots via `shardiokv-daemon`.

Note: On CUDA in TensorFold 1.4.10+, `--prompt-cache-disk` targets stateful/hybrid
model families (Nemotron, GLM-5.3, Qwen3.5/Qwen4 hybrids, Gemma 4, Dory, Spark2.5).
"""

from __future__ import annotations

import os
from pathlib import Path
from shardiokv_tensorfold import ShardioTensorFoldBridge


def main() -> None:
    uid = os.getuid()
    bridge = ShardioTensorFoldBridge(
        prompt_cache_dir=Path(os.environ.get("TF_PROMPT_CACHE_DIR", "/tmp/tf-prompt-cache")),
        socket_path=os.environ.get("SHARDIOKV_SOCKET", f"/run/user/{uid}/shardiokv/shardiokv.sock"),
        token_file=os.environ.get(
            "SHARDIOKV_TOKEN_FILE", str(Path.home() / ".local/state/shardiokv/launch.token")
        ),
        model_id=os.environ.get("SHARDIOKV_MODEL_ID", "qwen4-35b-a3b"),
    )

    synced = bridge.sync_to_daemon(cache_salt=b"workspace-1")
    print("Synced TensorFold prompt-cache files:", synced)

    if synced["entries"]:
        hydrated = bridge.hydrate_from_daemon(synced["entries"], cache_salt=b"workspace-1")
        print("Hydrated prompt-cache files:", hydrated)


if __name__ == "__main__":
    main()
