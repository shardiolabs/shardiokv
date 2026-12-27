#!/usr/bin/env python3
"""Store and restore hybrid Apple Silicon `mlx-lm` prompt caches via `shardiokv-daemon`.

Full-attention `(K, V)` layers ride `AttentionKv` (compressed with TurboQuant35);
recurrent/SSM layers (`ArraysCache` / `MambaCache`) ride `RecurrentState` (enforced lossless).
"""

from __future__ import annotations

import os
from pathlib import Path
from shardiokv_mlx import ShardioMlxCache


def main() -> None:
    uid = os.getuid()
    cache = ShardioMlxCache(
        socket_path=os.environ.get("SHARDIOKV_SOCKET", f"/run/user/{uid}/shardiokv/shardiokv.sock"),
        token_file=os.environ.get(
            "SHARDIOKV_TOKEN_FILE", str(Path.home() / ".local/state/shardiokv/launch.token")
        ),
        model_id=os.environ.get("SHARDIOKV_MODEL_ID", "qwen3.5-27b-mlx-4bit"),
        codec="TurboQuant35",
        head_dim=128,
        n_kv_heads=8,
    )
    try:
        print("Connected ShardioMlxCache with active codec:", cache.active_codec)
    finally:
        cache.close()


if __name__ == "__main__":
    main()
