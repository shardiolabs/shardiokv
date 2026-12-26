"""SGLang 1.0.1 `HiCacheStorage` L3 backend shim for `shardiokv-daemon`."""

from .hicache import ShardioHiCacheStorage

__all__ = ["ShardioHiCacheStorage"]
