"""External prompt-cache bridge between `tensorfold-native` and `shardiokv-daemon`.

TensorFold native (`tensorfold-native serve --prompt-cache-disk DIR --cache-salt-per-key`)
persists prefix KV/recurrent prompt states as opaque binary files inside `DIR`.
`ShardioTensorFoldBridge` mirrors those snapshots into `shardiokv-daemon` L1 DRAM +
L2 NVMe under `Channel::RecurrentState` (enforced lossless) with per-model and
per-`cache_salt` isolation, enabling:
  - Fast L1 DRAM retention across TensorFold restarts or model swaps
  - Synchronous per-salt purge (`purge_salt`) across both daemon and local disk cache
  - Zero modification to the `tensorfold-native` binary

Note (verified live on `tensorfold-native 1.4.10` CUDA): TensorFold's
`--prompt-cache-disk` on CUDA targets stateful/hybrid model families (Nemotron,
GLM-5.3, Qwen3.5/Qwen4 hybrids, Flash Next, Gemma 4, Dory, Spark2.5).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shardiokv_vllm.client import MemfdPool, ShardioKvClient, derive_chunk_key

_CHUNK_BYTES = 1024 * 1024  # 1 MiB


def _read_token_file(token_file: str) -> str:
    return Path(token_file).read_text(encoding="utf-8").strip()


class ShardioTensorFoldBridge:
    """Syncs and hydrates TensorFold `--prompt-cache-disk` snapshots with `shardiokv-daemon`."""

    def __init__(
        self,
        *,
        prompt_cache_dir: str | Path,
        socket_path: str | Path,
        token_file: str | Path,
        model_id: str,
        timeout_s: float = 30.0,
    ) -> None:
        self.prompt_cache_dir = Path(prompt_cache_dir)
        self.socket_path = str(socket_path)
        self.token_file = str(token_file)
        self.model_id = model_id
        self.timeout_s = float(timeout_s)
        self._model_digest = hashlib.sha256(model_id.encode("utf-8")).digest()
        self._layout_digest = hashlib.sha256(b"tensorfold:prompt_cache_disk:v1").digest()

    @classmethod
    def from_env(
        cls,
        *,
        model_id: str = "tensorfold-model",
        prompt_cache_dir: Optional[str | Path] = None,
        timeout_s: float = 30.0,
    ) -> "ShardioTensorFoldBridge":
        """Build a bridge from `SHARDIOKV_*` environment variables (exported by `shardiokv run`)."""
        sock = os.environ.get("SHARDIOKV_SOCKET")
        tok = os.environ.get("SHARDIOKV_TOKEN_FILE")
        cache_dir = prompt_cache_dir or os.environ.get("SHARDIOKV_TENSORFOLD_CACHE_DIR")
        if not sock or not tok or not cache_dir:
            raise ValueError(
                "SHARDIOKV_SOCKET, SHARDIOKV_TOKEN_FILE, and SHARDIOKV_TENSORFOLD_CACHE_DIR (or prompt_cache_dir) are required"
            )
        return cls(
            prompt_cache_dir=cache_dir,
            socket_path=sock,
            token_file=tok,
            model_id=model_id,
            timeout_s=timeout_s,
        )

    def _connect(self) -> ShardioKvClient:
        client = ShardioKvClient(
            self.socket_path,
            _read_token_file(self.token_file),
            timeout_s=self.timeout_s,
        )
        client.hello(
            engine_id=f"tensorfold:{self.model_id}",
            layout={
                "engine_kind": "tensorfold",
                "dtype": "u8",
                "layout_tag": "TF_PROMPT_CACHE_V1",
                "tp_size": 1,
                "kv_rank": 0,
                "head_dim": 128,
                "n_kv_heads": 8,
            },
            preferred_codec="Passthrough",
        )
        return client

    def _entry_key(self, rel_path: str, part_idx: int, cache_salt: bytes, *, is_manifest: bool) -> List[int]:
        toks = list(hashlib.sha256(rel_path.encode("utf-8")).digest())
        return derive_chunk_key(
            model_digest=self._model_digest,
            layout_digest=self._layout_digest,
            channel_kind="RecurrentState",
            codec_id="Passthrough",
            layer_group_id=0 if is_manifest else 1,
            token_ids=toks,
            cache_salt=cache_salt,
            chunk_token_offset=part_idx,
        )

    def _iter_cache_files(self) -> List[Path]:
        if not self.prompt_cache_dir.exists():
            return []
        files: List[Path] = []
        for p in sorted(self.prompt_cache_dir.rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp") and not p.name.startswith("."):
                files.append(p)
        return files

    def sync_to_daemon(self, cache_salt: bytes = b"") -> Dict[str, Any]:
        """Pushes all prompt-cache files in `prompt_cache_dir` into `shardiokv-daemon`."""
        files = self._iter_cache_files()
        if not files:
            return {"files_synced": 0, "bytes_synced": 0, "entries": []}

        client = self._connect()
        synced_entries: List[str] = []
        total_bytes = 0
        try:
            for fpath in files:
                rel = fpath.relative_to(self.prompt_cache_dir).as_posix()
                data = fpath.read_bytes()
                size = len(data)
                n_parts = max(1, (size + _CHUNK_BYTES - 1) // _CHUNK_BYTES)
                manifest = json.dumps(
                    {
                        "rel": rel,
                        "bytes": size,
                        "parts": n_parts,
                        "chunk_bytes": _CHUNK_BYTES,
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                ).encode("utf-8")
                padded_manifest = manifest + b"\x00" * (_CHUNK_BYTES - len(manifest))

                pool = MemfdPool(n_parts + 1, _CHUNK_BYTES, name="shardiokv_tf_save")
                try:
                    client.register_memfd_pool(1, pool)
                    pool.write_slot(0, padded_manifest)
                    transfers = [
                        {
                            "key": self._entry_key(rel, 0, cache_salt, is_manifest=True),
                            "channel": "RecurrentState",
                            "pool_id": 1,
                            "slot_ids": [0],
                            "layer_group_id": 0,
                            "rope_offset": 0,
                            "cache_salt": list(cache_salt),
                            "model_digest": list(self._model_digest),
                        }
                    ]
                    for i in range(n_parts):
                        chunk = data[i * _CHUNK_BYTES : (i + 1) * _CHUNK_BYTES]
                        if len(chunk) < _CHUNK_BYTES:
                            chunk = chunk + b"\x00" * (_CHUNK_BYTES - len(chunk))
                        pool.write_slot(i + 1, chunk)
                        transfers.append(
                            {
                                "key": self._entry_key(rel, i, cache_salt, is_manifest=False),
                                "channel": "RecurrentState",
                                "pool_id": 1,
                                "slot_ids": [i + 1],
                                "layer_group_id": 1,
                                "rope_offset": i,
                                "cache_salt": list(cache_salt),
                                "model_digest": list(self._model_digest),
                            }
                        )
                    op = client.start_save(transfers)
                    client.wait_save(op, timeout_ms=int(self.timeout_s * 1000))
                    client.unregister_pool(1)
                finally:
                    pool.close()
                synced_entries.append(rel)
                total_bytes += size
        finally:
            client.close()
        return {"files_synced": len(synced_entries), "bytes_synced": total_bytes, "entries": synced_entries}

    def hydrate_from_daemon(
        self, entries: Sequence[str], cache_salt: bytes = b""
    ) -> Dict[str, Any]:
        """Restores named relative prompt-cache entries from `shardiokv-daemon` into `prompt_cache_dir`."""
        self.prompt_cache_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.prompt_cache_dir, 0o700)

        client = self._connect()
        restored = 0
        restored_bytes = 0
        try:
            for rel in entries:
                if ".." in Path(rel).parts or Path(rel).is_absolute():
                    raise ValueError(f"unsafe relative entry path: {rel!r}")
                mkey = self._entry_key(rel, 0, cache_salt, is_manifest=True)
                if not client.batch_exists([mkey])[0]:
                    continue

                mpool = MemfdPool(1, _CHUNK_BYTES, name="shardiokv_tf_m")
                try:
                    client.register_memfd_pool(1, mpool)
                    op = client.start_load(
                        f"tf-m:{rel}",
                        [
                            {
                                "key": mkey,
                                "channel": "RecurrentState",
                                "pool_id": 1,
                                "slot_ids": [0],
                                "layer_group_id": 0,
                                "rope_offset": 0,
                                "cache_salt": list(cache_salt),
                                "model_digest": list(self._model_digest),
                            }
                        ],
                    )
                    client.wait_layer(op, 0, timeout_ms=int(self.timeout_s * 1000))
                    meta = json.loads(mpool.read_slot(0).rstrip(b"\x00").decode("utf-8"))
                    client.unregister_pool(1)
                finally:
                    mpool.close()

                size = int(meta["bytes"])
                n_parts = int(meta["parts"])
                chunk_sz = int(meta["chunk_bytes"])
                want_sha = str(meta["sha256"])
                pkeys = [self._entry_key(rel, i, cache_salt, is_manifest=False) for i in range(n_parts)]
                if not all(client.batch_exists(pkeys)):
                    continue

                ppool = MemfdPool(n_parts, chunk_sz, name="shardiokv_tf_p")
                try:
                    client.register_memfd_pool(2, ppool)
                    transfers = [
                        {
                            "key": pkeys[i],
                            "channel": "RecurrentState",
                            "pool_id": 2,
                            "slot_ids": [i],
                            "layer_group_id": 1,
                            "rope_offset": i,
                            "cache_salt": list(cache_salt),
                            "model_digest": list(self._model_digest),
                        }
                        for i in range(n_parts)
                    ]
                    op = client.start_load(f"tf-p:{rel}", transfers)
                    client.wait_layer(op, 1, timeout_ms=int(self.timeout_s * 1000))
                    buf = bytearray()
                    for i in range(n_parts):
                        buf.extend(ppool.read_slot(i))
                    client.unregister_pool(2)
                finally:
                    ppool.close()

                payload = bytes(buf[:size])
                if hashlib.sha256(payload).hexdigest() != want_sha:
                    raise RuntimeError(f"integrity mismatch restoring TensorFold prompt cache {rel}")

                dst = self.prompt_cache_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
                tmp.write_bytes(payload)
                os.chmod(tmp, 0o600)
                os.replace(tmp, dst)
                restored += 1
                restored_bytes += size
        finally:
            client.close()
        return {"files_restored": restored, "bytes_restored": restored_bytes}

    def purge_salt(self, cache_salt: bytes, *, clear_local_dir: bool = False) -> Tuple[int, int]:
        client = self._connect()
        try:
            removed = client.purge_salt(cache_salt)
        finally:
            client.close()
        if clear_local_dir and self.prompt_cache_dir.exists():
            for fpath in self._iter_cache_files():
                fpath.unlink(missing_ok=True)
        return removed
