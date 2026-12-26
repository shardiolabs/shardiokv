"""Pure-Python vLLM KVConnectorBase_V1 shim for Shardio KV (zero PyTorch C++ ABI build)."""

from .client import MemfdPool, ShardioKvClient, derive_chunk_key
from .connector import ShardioKVConnector, ShardioKVConnectorMetadata

__all__ = [
    "MemfdPool",
    "ShardioKvClient",
    "ShardioKVConnector",
    "ShardioKVConnectorMetadata",
    "derive_chunk_key",
]
