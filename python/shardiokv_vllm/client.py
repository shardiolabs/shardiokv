"""Zero-copy UDS + memfd (SCM_RIGHTS) Python client for `shardiokv-daemon`.

Zero PyTorch C++ ABI dependency: uses only Python stdlib (`socket`, `mmap`, `os.memfd_create`,
`struct`, `json`, `hashlib`) so engine upgrades (vLLM 0.35 -> 0.36, SGLang 0.5 -> 1.0) never
require rebuilding the KV client or daemon.
"""

from __future__ import annotations

import array
import ctypes
import hashlib
import json
import mmap
import os
import socket
import struct
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROTOCOL_VERSION = 1
_CUDART_LIB: Optional[Any] = None
_CUDART_SEARCHED: bool = False


def _load_libcudart() -> Optional[Any]:
    global _CUDART_LIB, _CUDART_SEARCHED
    if _CUDART_SEARCHED:
        return _CUDART_LIB
    _CUDART_SEARCHED = True
    for lib_name in (
        "/usr/local/cuda/lib64/libcudart.so.13",
        "/usr/local/cuda/lib64/libcudart.so.12",
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
    ):
        try:
            _CUDART_LIB = ctypes.CDLL(lib_name)
            return _CUDART_LIB
        except OSError:
            continue
    return None


def _pack_u32_le(token_ids: Sequence[int]) -> bytes:
    arr = array.array("I", (int(t) & 0xFFFFFFFF for t in token_ids))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def derive_chunk_key(
    *,
    model_digest: bytes,
    layout_digest: bytes,
    channel_kind: str,
    codec_id: str,
    layer_group_id: int,
    token_ids: Sequence[int],
    cache_salt: bytes,
    calib_digest: bytes = b"\x00" * 32,
    chunk_token_offset: int = 0,
) -> List[int]:
    """Derives a deterministic 32-byte chunk key scoped by model, layout, channel, and salt."""
    h = hashlib.sha256()
    h.update(b"shardiokv:pykey:v1")
    h.update(model_digest)
    h.update(layout_digest)
    h.update(channel_kind.encode("utf-8"))
    h.update(codec_id.encode("utf-8"))
    h.update(calib_digest)
    h.update(struct.pack("<HIQ", layer_group_id, chunk_token_offset, len(token_ids)))
    if token_ids:
        h.update(_pack_u32_le(token_ids))
    h.update(struct.pack("<Q", len(cache_salt)))
    h.update(cache_salt)
    return list(h.digest())


def compute_prefix_token_digests(
    token_ids: Sequence[int],
    chunk_tokens: int,
    max_chunks: Optional[int] = None,
) -> List[bytes]:
    """O(N) chained SHA-256 digests committing to every chunk-aligned prefix of `token_ids`.

    Each returned 32-byte digest at index `i` commits uniquely to the exact ordered
    token prefix `token_ids[:(i + 1) * chunk_tokens]`, avoiding O(L * C^2) re-hashing
    across transformer layers on long prompts.
    """
    n_full = len(token_ids) // chunk_tokens
    if max_chunks is not None:
        n_full = min(n_full, max_chunks)
    if n_full <= 0:
        return []
    total_toks = n_full * chunk_tokens
    raw_view = memoryview(_pack_u32_le(token_ids[:total_toks]))
    chunk_bytes = chunk_tokens * 4
    chain_hdr = b"shardiokv:tokchain:v2" + struct.pack("<I", chunk_tokens)
    acc = b"\x00" * 32
    digests: List[bytes] = []
    for idx in range(n_full):
        h = hashlib.sha256(chain_hdr)
        h.update(acc)
        off = idx * chunk_bytes
        h.update(raw_view[off : off + chunk_bytes])
        acc = h.digest()
        digests.append(acc)
    return digests


def derive_chunk_key_from_prefix_digest(
    *,
    model_digest: bytes,
    layout_digest: bytes,
    channel_kind: str,
    codec_id: str,
    layer_group_id: int,
    prefix_digest: bytes,
    prefix_token_len: int,
    cache_salt: bytes,
    calib_digest: bytes = b"\x00" * 32,
    chunk_token_offset: int = 0,
) -> List[int]:
    """O(1) deterministic 32-byte chunk key bound to a precomputed prefix token digest."""
    h = hashlib.sha256()
    h.update(b"shardiokv:pykey:v2")
    h.update(model_digest)
    h.update(layout_digest)
    h.update(channel_kind.encode("utf-8"))
    h.update(codec_id.encode("utf-8"))
    h.update(calib_digest)
    h.update(struct.pack("<HIQ", layer_group_id, chunk_token_offset, prefix_token_len))
    h.update(prefix_digest)
    h.update(struct.pack("<Q", len(cache_salt)))
    h.update(cache_salt)
    return list(h.digest())


_PACK_HIQ = struct.Struct("<HIQ").pack
_PACK_Q = struct.Struct("<Q").pack


def derive_chunk_key_hex_from_prefix_digest(
    *,
    model_digest: bytes,
    layout_digest: bytes,
    channel_kind: str,
    codec_id: str,
    layer_group_id: int,
    prefix_digest: bytes,
    prefix_token_len: int,
    cache_salt: bytes,
    calib_digest: bytes = b"\x00" * 32,
    chunk_token_offset: int = 0,
) -> str:
    """O(1) deterministic 64-char hex chunk key identical to `derive_chunk_key_from_prefix_digest`."""
    h = hashlib.sha256()
    h.update(b"shardiokv:pykey:v2")
    h.update(model_digest)
    h.update(layout_digest)
    h.update(channel_kind.encode("utf-8"))
    h.update(codec_id.encode("utf-8"))
    h.update(calib_digest)
    h.update(_PACK_HIQ(layer_group_id, chunk_token_offset, prefix_token_len))
    h.update(prefix_digest)
    h.update(_PACK_Q(len(cache_salt)))
    h.update(cache_salt)
    return h.hexdigest()


def derive_chunk_keys_hex_batch(
    *,
    model_digest: bytes,
    layout_digest: bytes,
    layer_group_id: int,
    prefix_digests: Sequence[bytes],
    chunk_tokens: int,
    cache_salt: bytes,
    channel_for_index: Any,
    preferred_codec: str,
    calib_digest: bytes = b"\x00" * 32,
) -> List[str]:
    """Batched O(1)-per-chunk 64-char hex key derivation reusing pre-hashed SHA-256 base states."""
    n_full = len(prefix_digests)
    if n_full <= 0:
        return []
    zero_calib = b"\x00" * 32
    salt_tail = _PACK_Q(len(cache_salt)) + cache_salt
    base_cache: Dict[Tuple[str, str, bytes], Any] = {}
    out: List[str] = []
    pack_hiq = _PACK_HIQ
    for idx in range(n_full):
        ch = channel_for_index(idx)
        codec = "Passthrough" if ch != "AttentionKv" else preferred_codec
        cd = calib_digest if (ch == "AttentionKv" and codec == "KvtcPerLayer") else zero_calib
        ckey = (ch, codec, cd)
        base = base_cache.get(ckey)
        if base is None:
            base = hashlib.sha256(
                b"shardiokv:pykey:v2"
                + model_digest
                + layout_digest
                + ch.encode("utf-8")
                + codec.encode("utf-8")
                + cd
            )
            base_cache[ckey] = base
        h = base.copy()
        h.update(pack_hiq(layer_group_id, idx * chunk_tokens, (idx + 1) * chunk_tokens))
        h.update(prefix_digests[idx])
        h.update(salt_tail)
        out.append(h.hexdigest())
    return out


class MemfdPool:
    """Zero-copy Linux `memfd` shared memory slab mapped into both Python and `shardiokv-daemon`.

    Optionally registers its `mmap` range with CUDA (`cudaHostRegister`) via stdlib `ctypes`
    so GPU<->`memfd` transfers use direct PCIe DMA without compiled PyTorch extensions.
    """

    def __init__(self, num_slots: int, slot_bytes: int, name: str = "shardiokv_slab"):
        self.num_slots = int(num_slots)
        self.slot_bytes = int(slot_bytes)
        self.byte_len = self.num_slots * self.slot_bytes
        self.fd = os.memfd_create(name, 0)
        os.ftruncate(self.fd, self.byte_len)
        self.mm = mmap.mmap(self.fd, self.byte_len, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self._torch_u8: Optional[Any] = None
        self._cuda_pinned_addr: int = 0

    def pin_cuda(self) -> bool:
        """Best-effort `cudaHostRegister` page-locking of the shared `memfd` for direct PCIe DMA."""
        if self._cuda_pinned_addr or self.mm is None or self.byte_len <= 0:
            return bool(self._cuda_pinned_addr)
        cudart = _load_libcudart()
        if cudart is None:
            return False
        try:
            # Touch one byte per page first so all anonymous memfd pages are backed before pinning.
            buf_ref = ctypes.c_char.from_buffer(self.mm)
            addr = ctypes.addressof(buf_ref)
            del buf_ref
            rc = int(cudart.cudaHostRegister(ctypes.c_void_p(addr), ctypes.c_size_t(self.byte_len), ctypes.c_uint(0)))
            if rc == 0:
                self._cuda_pinned_addr = addr
                return True
        except Exception:
            pass
        return False

    def as_torch_u8(self) -> Any:
        """Return a zero-copy writable `torch.uint8` tensor directly backed by this `memfd`."""
        if self._torch_u8 is None:
            import torch  # type: ignore[import-not-found]

            assert self.mm is not None
            self._torch_u8 = torch.frombuffer(self.mm, dtype=torch.uint8)
        return self._torch_u8

    def write_slot(self, slot_id: int, data: bytes | memoryview) -> None:
        if len(data) != self.slot_bytes:
            raise ValueError(f"slot payload {len(data)} != slot_bytes {self.slot_bytes}")
        start = slot_id * self.slot_bytes
        self.mm[start : start + self.slot_bytes] = data

    def read_slot(self, slot_id: int) -> bytes:
        start = slot_id * self.slot_bytes
        return bytes(self.mm[start : start + self.slot_bytes])

    def close(self) -> None:
        self._torch_u8 = None
        if getattr(self, "_cuda_pinned_addr", 0):
            cudart = _load_libcudart()
            if cudart is not None:
                try:
                    cudart.cudaHostUnregister(ctypes.c_void_p(self._cuda_pinned_addr))
                except Exception:
                    pass
            self._cuda_pinned_addr = 0
        if getattr(self, "mm", None) is not None:
            self.mm.close()
            self.mm = None
        if getattr(self, "fd", -1) >= 0:
            os.close(self.fd)
            self.fd = -1

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class CudaIpcPool:
    """Zero-copy GPU VRAM staging pool shared with `shardiokv-daemon` via `cudaIpcMemHandle_t`.

    Eliminates host `memfd` copies on discrete NVIDIA GPUs while exposing the same slot
    write/read interface as `MemfdPool` and releasing VRAM cleanly on `close()`.
    """

    def __init__(self, num_slots: int, slot_bytes: int, device: Any = "cuda") -> None:
        import torch  # type: ignore[import-not-found]

        self.num_slots = int(num_slots)
        self.slot_bytes = int(slot_bytes)
        self.byte_len = self.num_slots * self.slot_bytes
        self.tensor: Optional[Any] = torch.empty(
            (self.byte_len,), dtype=torch.uint8, device=device
        ).contiguous()

    def as_torch_u8(self) -> Any:
        assert self.tensor is not None
        return self.tensor

    def write_bytes(self, data: bytes | memoryview) -> None:
        import torch  # type: ignore[import-not-found]

        assert self.tensor is not None
        n = len(data)
        if n > self.byte_len:
            raise ValueError(f"payload {n} exceeds CUDA IPC pool {self.byte_len}")
        src = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        self.tensor[:n].copy_(src, non_blocking=False)
        torch.cuda.synchronize(self.tensor.device)

    def read_bytes(self, n: int) -> bytes:
        import torch  # type: ignore[import-not-found]

        assert self.tensor is not None
        torch.cuda.synchronize(self.tensor.device)
        return self.tensor[:n].cpu().numpy().tobytes()

    def write_slot(self, slot_id: int, data: bytes | memoryview) -> None:
        import torch  # type: ignore[import-not-found]

        assert self.tensor is not None
        if len(data) != self.slot_bytes:
            raise ValueError(f"slot payload {len(data)} != slot_bytes {self.slot_bytes}")
        start = slot_id * self.slot_bytes
        src = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        self.tensor[start : start + self.slot_bytes].copy_(src, non_blocking=False)
        torch.cuda.synchronize(self.tensor.device)

    def read_slot(self, slot_id: int) -> bytes:
        import torch  # type: ignore[import-not-found]

        assert self.tensor is not None
        start = slot_id * self.slot_bytes
        torch.cuda.synchronize(self.tensor.device)
        return self.tensor[start : start + self.slot_bytes].cpu().numpy().tobytes()

    def close(self) -> None:
        self.tensor = None


class ShardioKvClient:
    """Authenticated UDS + `SCM_RIGHTS` control client for `shardiokv-daemon`."""

    def __init__(self, socket_path: str | Path, launch_token_hex: str, timeout_s: float = 10.0):
        self.socket_path = str(socket_path)
        self.launch_token_hex = launch_token_hex
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout_s)
        self.sock.connect(self.socket_path)
        self._rpc_lock = threading.RLock()
        self._op_counter = 0
        self.supports_hex_keys = False
        self.supports_raw_fp8_load = False
        self.retention_mode = "standard"
        self.max_ttl_secs: Optional[int] = None

    def _next_op_id(self) -> int:
        with self._rpc_lock:
            self._op_counter += 1
            return self._op_counter

    def _rpc(self, req: Dict[str, Any], fd: Optional[int] = None) -> Dict[str, Any]:
        payload = json.dumps(req, separators=(",", ":"), allow_nan=False).encode("utf-8")
        framed = struct.pack("<I", len(payload)) + payload
        with self._rpc_lock:
            try:
                if fd is not None:
                    ancdata = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))]
                    sent = self.sock.sendmsg([framed], ancdata)
                    if sent < len(framed):
                        self.sock.sendall(framed[sent:])
                else:
                    self.sock.sendall(framed)

                hdr = self._recv_exact(4)
                (resp_len,) = struct.unpack("<I", hdr)
                body = self._recv_exact(resp_len)
            except Exception:
                # Close the stream on any framing/timeout error so a late daemon reply can never
                # be read as the response to a subsequent RPC on this connection.
                self.close()
                raise
        resp = json.loads(body.decode("utf-8"))
        if resp.get("status") == "error":
            raise RuntimeError(f"shardiokv error [{resp.get('code')}]: {resp.get('message')}")
        return resp

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        remaining = n
        while remaining > 0:
            chunk = self.sock.recv(remaining)
            if not chunk:
                raise EOFError("shardiokv daemon closed connection")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def hello(
        self,
        *,
        engine_id: str,
        layout: Dict[str, Any],
        preferred_codec: str = "TurboQuant35",
        calib_digest: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        resp = self._rpc(
            {
                "op": "hello",
                "protocol_version": PROTOCOL_VERSION,
                "launch_token_hex": self.launch_token_hex,
                "engine_id": engine_id,
                "layout": layout,
                "preferred_codec": preferred_codec,
                "calib_digest": calib_digest if calib_digest is not None else [0] * 32,
            }
        )
        self.supports_hex_keys = bool(resp.get("hex_keys", False))
        self.supports_raw_fp8_load = bool(resp.get("raw_fp8_load", False))
        self.retention_mode = str(resp.get("retention") or "standard")
        ttl = resp.get("max_ttl_secs")
        self.max_ttl_secs = int(ttl) if ttl is not None else None
        return resp

    def register_memfd_pool(self, pool_id: int, pool: MemfdPool) -> None:
        self._rpc(
            {
                "op": "register_pool",
                "pool_id": int(pool_id),
                "kind": "memfd",
                "byte_len": int(pool.byte_len),
                "ipc_handle": [],
                "slot_bytes": int(pool.slot_bytes),
            },
            fd=pool.fd,
        )

    def register_cuda_ipc_pool(
        self,
        pool_id: int,
        cuda_tensor: Any,
        *,
        slot_bytes: int,
    ) -> None:
        """Registers a contiguous CUDA tensor directly via `cudaIpcMemHandle_t` (zero memfd copy).

        Uses stdlib `ctypes` against `libcudart.so` + `libcuda.so.1` so it has zero dependency
        on private PyTorch IPC APIs and works cleanly on sub-allocated caching-allocator slices.
        """
        cudart = _load_libcudart()
        if cudart is None:
            raise RuntimeError("libcudart.so not found; CUDA IPC requires NVIDIA CUDA runtime")
        cuda_drv = ctypes.CDLL("libcuda.so.1")

        data_ptr = int(cuda_tensor.data_ptr())
        base = ctypes.c_uint64(0)
        alloc_sz = ctypes.c_size_t(0)
        rc_range = cuda_drv.cuMemGetAddressRange_v2(
            ctypes.byref(base), ctypes.byref(alloc_sz), ctypes.c_uint64(data_ptr)
        )
        if rc_range != 0:
            raise RuntimeError(f"cuMemGetAddressRange_v2 failed with error {rc_range}")
        tensor_offset = data_ptr - int(base.value)

        handle_buf = ctypes.create_string_buffer(64)
        rc_ipc = cudart.cudaIpcGetMemHandle(handle_buf, ctypes.c_void_p(data_ptr))
        if rc_ipc != 0:
            raise RuntimeError(f"cudaIpcGetMemHandle failed with CUDA error {rc_ipc}")

        handle_with_offset = handle_buf.raw + struct.pack("<Q", tensor_offset)
        self._rpc(
            {
                "op": "register_pool",
                "pool_id": int(pool_id),
                "kind": "cuda_ipc",
                "byte_len": int(cuda_tensor.nbytes),
                "ipc_handle": list(handle_with_offset),
                "slot_bytes": int(slot_bytes),
            }
        )

    def unregister_pool(self, pool_id: int) -> None:
        self._rpc({"op": "unregister_pool", "pool_id": int(pool_id)})

    def batch_exists(self, keys: Sequence[str | List[int]]) -> List[bool]:
        resp = self._rpc({"op": "batch_exists", "keys": list(keys)})
        return list(resp["present"])

    def locate(self, keys: Sequence[str | List[int]]) -> List[Dict[str, Any]]:
        """Query KV prefix locality across the local daemon and all configured peer daemons."""
        resp = self._rpc({"op": "locate", "keys": list(keys)})
        return list(resp["nodes"])

    def start_save(self, transfers: List[Dict[str, Any]]) -> int:
        op_id = self._next_op_id()
        self._rpc({"op": "start_save", "op_id": op_id, "transfers": transfers})
        return op_id

    def wait_save(self, op_id: int, timeout_ms: int = 5000) -> Tuple[int, int]:
        resp = self._rpc({"op": "wait_save", "op_id": op_id, "timeout_ms": timeout_ms})
        return int(resp["raw_bytes"]), int(resp["compressed_bytes"])

    def start_load(self, request_id: str, transfers: List[Dict[str, Any]]) -> int:
        op_id = self._next_op_id()
        self._rpc(
            {
                "op": "start_load",
                "op_id": op_id,
                "request_id": request_id,
                "transfers": transfers,
            }
        )
        return op_id

    def wait_layer(self, op_id: int, layer_group_id: int, timeout_ms: int = 5000) -> None:
        self._rpc(
            {
                "op": "wait_layer",
                "op_id": op_id,
                "layer_group_id": layer_group_id,
                "timeout_ms": timeout_ms,
            }
        )

    def purge_salt(self, cache_salt: bytes, *, propagate: bool = False) -> Tuple[int, int]:
        resp = self._rpc(
            {"op": "purge", "scope": {"salt": list(cache_salt)}, "propagate": bool(propagate)}
        )
        failed = resp.get("failed_peers") or []
        if propagate and failed:
            raise RuntimeError(f"purge_salt propagation failed on peers: {failed}")
        return int(resp["chunks_removed"]), int(resp["bytes_freed"])

    def purge_all(self, *, propagate: bool = False) -> Tuple[int, int]:
        resp = self._rpc({"op": "purge", "scope": "all", "propagate": bool(propagate)})
        failed = resp.get("failed_peers") or []
        if propagate and failed:
            raise RuntimeError(f"purge_all propagation failed on peers: {failed}")
        return int(resp["chunks_removed"]), int(resp["bytes_freed"])

    def sparse_append_blocks(
        self,
        *,
        session_id: str,
        layer_id: int,
        pool_id: int,
        slot_ids: Sequence[int],
        token_offset: int,
        tokens_per_block: int = 16,
        cache_salt: bytes = b"",
        model_digest: Optional[List[int]] = None,
    ) -> Tuple[int, int, int]:
        resp = self._rpc(
            {
                "op": "sparse_append_blocks",
                "session_id": session_id,
                "layer_id": int(layer_id),
                "pool_id": int(pool_id),
                "slot_ids": [int(s) for s in slot_ids],
                "token_offset": int(token_offset),
                "tokens_per_block": int(tokens_per_block),
                "cache_salt": list(cache_salt),
                "model_digest": model_digest if model_digest is not None else [0] * 32,
            }
        )
        return (
            int(resp["blocks_indexed"]),
            int(resp["raw_bytes"]),
            int(resp["compressed_bytes"]),
        )

    def sparse_query_blocks(
        self,
        *,
        session_id: str,
        layer_id: int,
        query: Sequence[float],
        top_ub: int,
        top_mid: int,
        expand_lo: int,
        expand_hi: int,
        pool_id: int,
        dst_slot_ids: Sequence[int],
        cache_salt: bytes = b"",
        hint_blocks: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "op": "sparse_query_blocks",
            "session_id": session_id,
            "layer_id": int(layer_id),
            "query": [float(x) for x in query],
            "top_ub": int(top_ub),
            "top_mid": int(top_mid),
            "expand_lo": int(expand_lo),
            "expand_hi": int(expand_hi),
            "pool_id": int(pool_id),
            "dst_slot_ids": [int(s) for s in dst_slot_ids],
            "cache_salt": list(cache_salt),
        }
        if hint_blocks:
            payload["hint_blocks"] = [int(b) for b in hint_blocks]
        return self._rpc(payload)

    def sparse_query_blocks_batch(
        self,
        queries: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Execute N sparse queries across concurrent requests in ONE UDS round-trip."""
        resp = self._rpc(
            {
                "op": "sparse_query_blocks_batch",
                "queries": list(queries),
            }
        )
        return list(resp.get("results", []))

    def sparse_prefetch_start(
        self,
        *,
        session_id: str,
        layer_id: int,
        query: Sequence[float],
        top_ub: int,
        top_mid: int,
        expand_lo: int,
        expand_hi: int,
        pool_id: int,
        dst_slot_ids: Sequence[int],
        cache_salt: bytes = b"",
        hint_blocks: Optional[Sequence[int]] = None,
    ) -> int:
        """Fire-and-forget async 2-level Super-Box scan + parallel NVMe decode into `dst_slot_ids`."""
        prefetch_id = self._next_op_id()
        payload: Dict[str, Any] = {
            "op": "sparse_prefetch_start",
            "prefetch_id": prefetch_id,
            "session_id": session_id,
            "layer_id": int(layer_id),
            "query": [float(x) for x in query],
            "top_ub": int(top_ub),
            "top_mid": int(top_mid),
            "expand_lo": int(expand_lo),
            "expand_hi": int(expand_hi),
            "pool_id": int(pool_id),
            "dst_slot_ids": [int(s) for s in dst_slot_ids],
            "cache_salt": list(cache_salt),
        }
        if hint_blocks:
            payload["hint_blocks"] = [int(b) for b in hint_blocks]
        self._rpc(payload)
        return prefetch_id

    def sparse_prefetch_wait(self, prefetch_id: int, timeout_ms: int = 30000) -> Dict[str, Any]:
        """Collects a previously launched async sparse prefetch."""
        return self._rpc(
            {
                "op": "sparse_prefetch_wait",
                "prefetch_id": int(prefetch_id),
                "timeout_ms": int(timeout_ms),
            }
        )

    def metrics(self) -> Dict[str, Any]:
        return self._rpc({"op": "metrics"})

    def close(self) -> None:
        with self._rpc_lock:
            try:
                self.sock.close()
            except Exception:
                pass
