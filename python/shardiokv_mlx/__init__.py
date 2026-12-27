"""Apple Silicon MLX (`mlx-lm`) and generic tensor prompt-cache adapter for Shardio KV."""

from .cache import ShardioMlxCache

__all__ = ["ShardioMlxCache"]
