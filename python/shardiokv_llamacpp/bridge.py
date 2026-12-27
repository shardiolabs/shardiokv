"""External KV slot-cache bridge between `llama-server` and `shardiokv-daemon`.

Coordinates `llama-server --slot-save-path <dir>` HTTP slot actions
(`POST /slots/{id}?action=save` and `POST /slots/{id}?action=restore`) with
`shardiokv-daemon` via either:
  1. The zero-Python C++17 `shardiokv-llamacpp-slot` CLI (`libshardiokv_client.so`), or
  2. Pure-stdlib UDS + `memfd` (`ShardioKvClient`) when no binary path is supplied.

All slot blobs are stored in `Channel::RecurrentState` (enforced lossless by
`shardiokv-daemon`) so GGUF quantized KV, sliding-window, and hybrid Mamba/GDN
slot formats round-trip bit-for-bit across slot eviction and server restarts.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from shardiokv_vllm.client import MemfdPool, ShardioKvClient, derive_chunk_key

_DEFAULT_CHUNK_BYTES = 1024 * 1024  # 1 MiB chunked memfd transfer


def _read_token_file(token_file: str) -> str:
    return Path(token_file).read_text(encoding="utf-8").strip()


class ShardioLlamaCppBridge:
    """Bridges `llama-server` KV slot snapshots into `shardiokv-daemon` L1+L2."""

    def __init__(
        self,
        *,
        llama_url: str,
        slot_save_path: str | Path,
        socket_path: str | Path,
        token_file: str | Path,
        model_id: str,
        slot_cli_bin: Optional[str | Path] = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.llama_url = llama_url.rstrip("/")
        self.slot_save_path = Path(slot_save_path)
        self.socket_path = str(socket_path)
        self.token_file = str(token_file)
        self.model_id = model_id
        self.slot_cli_bin = str(slot_cli_bin) if slot_cli_bin else None
        self.timeout_s = float(timeout_s)
        self._model_digest = hashlib.sha256(model_id.encode("utf-8")).digest()
        self._layout_digest = hashlib.sha256(b"llamacpp:slot:v1").digest()

    @classmethod
    def from_env(
        cls,
        *,
        llama_url: str = "http://127.0.0.1:8080",
        model_id: str = "llamacpp-model",
        slot_save_path: Optional[str | Path] = None,
        slot_cli_bin: Optional[str | Path] = None,
        timeout_s: float = 30.0,
    ) -> "ShardioLlamaCppBridge":
        """Build a bridge from `SHARDIOKV_*` environment variables (exported by `shardiokv run`)."""
        sock = os.environ.get("SHARDIOKV_SOCKET")
        tok = os.environ.get("SHARDIOKV_TOKEN_FILE")
        slots = slot_save_path or os.environ.get("SHARDIOKV_LLAMACPP_SLOT_DIR")
        if not sock or not tok or not slots:
            raise ValueError(
                "SHARDIOKV_SOCKET, SHARDIOKV_TOKEN_FILE, and SHARDIOKV_LLAMACPP_SLOT_DIR (or slot_save_path) are required"
            )
        return cls(
            llama_url=llama_url,
            slot_save_path=slots,
            socket_path=sock,
            token_file=tok,
            model_id=model_id,
            slot_cli_bin=slot_cli_bin,
            timeout_s=timeout_s,
        )

    def _http_post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.llama_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

    def _connect(self) -> ShardioKvClient:
        c = ShardioKvClient(self.socket_path, _read_token_file(self.token_file), timeout_s=self.timeout_s)
        c.hello(
            engine_id=f"llamacpp:{self.model_id}",
            layout={
                "engine_kind": "llamacpp",
                "dtype": "u8",
                "layout_tag": "LLAMACPP_SLOT_V1",
                "tp_size": 1,
                "kv_rank": 0,
                "head_dim": 128,
                "n_kv_heads": 8,
            },
            preferred_codec="Passthrough",
        )
        return c

    def _manifest_key(self, prefix_id: str, cache_salt: bytes) -> List[int]:
        pid_tokens = list(hashlib.sha256(prefix_id.encode("utf-8")).digest())
        return derive_chunk_key(
            model_digest=self._model_digest,
            layout_digest=self._layout_digest,
            channel_kind="RecurrentState",
            codec_id="Passthrough",
            layer_group_id=0,
            token_ids=pid_tokens,
            cache_salt=cache_salt,
            chunk_token_offset=0,
        )

    def _part_key(self, prefix_id: str, part_idx: int, cache_salt: bytes) -> List[int]:
        pid_tokens = list(hashlib.sha256(prefix_id.encode("utf-8")).digest())
        return derive_chunk_key(
            model_digest=self._model_digest,
            layout_digest=self._layout_digest,
            channel_kind="RecurrentState",
            codec_id="Passthrough",
            layer_group_id=1,
            token_ids=pid_tokens,
            cache_salt=cache_salt,
            chunk_token_offset=part_idx,
        )

    def save_blob_file(self, prefix_id: str, blob_path: Path, cache_salt: bytes = b"") -> int:
        """Stores a slot snapshot file into `shardiokv-daemon` and returns bytes stored."""
        if self.slot_cli_bin:
            out = subprocess.check_output(
                [
                    self.slot_cli_bin,
                    "save",
                    self.socket_path,
                    self.token_file,
                    self.model_id,
                    cache_salt.decode("utf-8", errors="surrogateescape"),
                    prefix_id,
                    str(blob_path),
                ],
                text=True,
                timeout=self.timeout_s,
            ).strip()
            return int(out)

        data = blob_path.read_bytes()
        total = len(data)
        chunk_sz = _DEFAULT_CHUNK_BYTES
        n_parts = max(1, (total + chunk_sz - 1) // chunk_sz)
        manifest = json.dumps({"bytes": total, "parts": n_parts, "chunk_bytes": chunk_sz}).encode("utf-8")
        padded_manifest = manifest + b"\x00" * (chunk_sz - len(manifest))

        client = self._connect()
        pool = MemfdPool(n_parts + 1, chunk_sz, name="shardiokv_llamacpp_save")
        try:
            client.register_memfd_pool(1, pool)
            pool.write_slot(0, padded_manifest)
            transfers = [
                {
                    "key": self._manifest_key(prefix_id, cache_salt),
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
                chunk = data[i * chunk_sz : (i + 1) * chunk_sz]
                if len(chunk) < chunk_sz:
                    chunk = chunk + b"\x00" * (chunk_sz - len(chunk))
                pool.write_slot(i + 1, chunk)
                transfers.append(
                    {
                        "key": self._part_key(prefix_id, i, cache_salt),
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
            client.close()
        return total

    def load_blob_file(self, prefix_id: str, dst_path: Path, cache_salt: bytes = b"") -> Optional[int]:
        """Restores a slot snapshot file from `shardiokv-daemon`. Returns byte count or `None` on miss."""
        if self.slot_cli_bin:
            proc = subprocess.run(
                [
                    self.slot_cli_bin,
                    "restore",
                    self.socket_path,
                    self.token_file,
                    self.model_id,
                    cache_salt.decode("utf-8", errors="surrogateescape"),
                    prefix_id,
                    str(dst_path),
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            if proc.returncode == 3:
                return None
            if proc.returncode != 0:
                raise RuntimeError(f"shardiokv-llamacpp-slot restore failed: {proc.stderr}")
            return int(proc.stdout.strip())

        client = self._connect()
        try:
            mkey = self._manifest_key(prefix_id, cache_salt)
            if not client.batch_exists([mkey])[0]:
                return None
            chunk_sz = _DEFAULT_CHUNK_BYTES
            mpool = MemfdPool(1, chunk_sz, name="shardiokv_llamacpp_m")
            try:
                client.register_memfd_pool(1, mpool)
                op = client.start_load(
                    f"llamacpp-m:{prefix_id}",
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
                raw_m = mpool.read_slot(0).rstrip(b"\x00")
                client.unregister_pool(1)
            finally:
                mpool.close()

            meta = json.loads(raw_m.decode("utf-8"))
            total = int(meta["bytes"])
            n_parts = int(meta["parts"])
            chunk_sz = int(meta["chunk_bytes"])
            pkeys = [self._part_key(prefix_id, i, cache_salt) for i in range(n_parts)]
            if not all(client.batch_exists(pkeys)):
                return None

            ppool = MemfdPool(n_parts, chunk_sz, name="shardiokv_llamacpp_p")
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
                op = client.start_load(f"llamacpp-p:{prefix_id}", transfers)
                client.wait_layer(op, 1, timeout_ms=int(self.timeout_s * 1000))
                out = bytearray()
                for i in range(n_parts):
                    out.extend(ppool.read_slot(i))
                client.unregister_pool(2)
            finally:
                ppool.close()

            tmp = dst_path.with_suffix(dst_path.suffix + f".tmp.{os.getpid()}")
            tmp.write_bytes(bytes(out[:total]))
            os.chmod(tmp, 0o600)
            os.replace(tmp, dst_path)
            return total
        finally:
            client.close()

    def save_slot(self, slot_id: int, prefix_id: str, cache_salt: bytes = b"") -> Dict[str, Any]:
        """Saves `llama-server` slot `slot_id` into `shardiokv-daemon` and deletes temp disk file."""
        fname = f"skv-save-{uuid.uuid4().hex}.bin"
        fpath = self.slot_save_path / fname
        try:
            resp = self._http_post(f"/slots/{int(slot_id)}?action=save", {"filename": fname})
            stored = self.save_blob_file(prefix_id, fpath, cache_salt=cache_salt)
            return {"llama_response": resp, "bytes_stored": stored}
        finally:
            try:
                fpath.unlink(missing_ok=True)
            except OSError:
                pass

    def restore_slot(self, slot_id: int, prefix_id: str, cache_salt: bytes = b"") -> Optional[Dict[str, Any]]:
        """Restores `prefix_id` from `shardiokv-daemon` into `llama-server` slot `slot_id`."""
        fname = f"skv-load-{uuid.uuid4().hex}.bin"
        fpath = self.slot_save_path / fname
        try:
            got = self.load_blob_file(prefix_id, fpath, cache_salt=cache_salt)
            if got is None:
                return None
            resp = self._http_post(f"/slots/{int(slot_id)}?action=restore", {"filename": fname})
            return {"llama_response": resp, "bytes_restored": got}
        finally:
            try:
                fpath.unlink(missing_ok=True)
            except OSError:
                pass

    def purge_salt(self, cache_salt: bytes) -> Tuple[int, int]:
        client = self._connect()
        try:
            return client.purge_salt(cache_salt)
        finally:
            client.close()
