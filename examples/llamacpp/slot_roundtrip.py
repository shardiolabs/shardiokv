#!/usr/bin/env python3
"""Save and restore a `llama-server` KV slot across restarts using `shardiokv-daemon`.

Prerequisites:
  1. `shardiokv-daemon --socket /run/user/$UID/shardiokv/shardiokv.sock --token-file ~/.local/state/shardiokv/launch.token --codec passthrough`
  2. `llama-server -m model.gguf --port 8080 --slots --slot-save-path /tmp/llama-slots`
"""

from __future__ import annotations

import os
from pathlib import Path
from shardiokv_llamacpp import ShardioLlamaCppBridge


def main() -> None:
    uid = os.getuid()
    bridge = ShardioLlamaCppBridge(
        llama_url=os.environ.get("LLAMA_URL", "http://127.0.0.1:8080"),
        slot_save_path=Path(os.environ.get("LLAMA_SLOT_DIR", "/tmp/llama-slots")),
        socket_path=os.environ.get("SHARDIOKV_SOCKET", f"/run/user/{uid}/shardiokv/shardiokv.sock"),
        token_file=os.environ.get(
            "SHARDIOKV_TOKEN_FILE", str(Path.home() / ".local/state/shardiokv/launch.token")
        ),
        model_id=os.environ.get("SHARDIOKV_MODEL_ID", "qwen3-gguf"),
    )

    saved = bridge.save_slot(slot_id=0, prefix_id="system-prompt-v1", cache_salt=b"tenant-a")
    print("Saved slot 0 -> shardiokv-daemon:", saved)

    restored = bridge.restore_slot(slot_id=0, prefix_id="system-prompt-v1", cache_salt=b"tenant-a")
    print("Restored slot 0 <- shardiokv-daemon:", restored)


if __name__ == "__main__":
    main()
