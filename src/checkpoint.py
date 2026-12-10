"""Single-writer, publish-last artifacts. This is not a remote durability test."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


MANIFEST = "manifest.json"
RESERVED = {"schema", "run_id", "files"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def _member(base: Path, name: str) -> Path:
    # Only flat artifact names are supported. The manifest cannot name itself.
    if (not isinstance(name, str) or name == MANIFEST
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name)):
        raise ValueError(f"Invalid artifact name: {name!r}")
    path = base / name
    if path.is_symlink() or path.resolve().parent != base.resolve():
        raise ValueError(f"Artifact escapes its run directory: {path}")
    return path


def _publish_bytes(dst: Path, raw: bytes) -> str:
    expected = hashlib.sha256(raw).hexdigest()
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    finally:
        Path(tmp).unlink(missing_ok=True)
    if sha256_file(dst) != expected:
        raise IOError(f"Readback differs from intended bytes: {dst}")
    return expected


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def verify_manifest(path: str | Path, expected_sha256: str | None = None) -> dict:
    path = Path(path)
    if path.name != MANIFEST or path.is_symlink() or not path.is_file():
        raise ValueError(f"Invalid manifest path: {path}")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise IOError("Manifest readback differs from intended bytes")
    manifest = json.loads(raw, object_pairs_hook=_unique_object)
    if (not isinstance(manifest, dict) or manifest.get("schema") != 1
            or manifest.get("run_id") != path.parent.name):
        raise ValueError("Invalid manifest schema or run ID")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Empty or invalid manifest")
    for name, expected in files.items():
        artifact = _member(path.parent, name)
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"Invalid digest for {name}")
        if not artifact.is_file() or sha256_file(artifact) != expected:
            raise IOError(f"Missing artifact or SHA-256 mismatch: {artifact}")
    return {"ok": True, "path": str(path), "manifest_sha256": actual, "files": files}


def save_verified_artifact(root: str | Path, name: str, payload, extra_meta=None) -> dict:
    meta = {} if extra_meta is None else extra_meta
    if not isinstance(meta, dict) or RESERVED.intersection(meta):
        raise ValueError("Metadata must not override manifest keys")
    root = Path(root)
    _member(root, name)
    raw = _json_bytes(payload)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex
    manifest = {"schema": 1, "run_id": run_id, "files": {
        name: hashlib.sha256(raw).hexdigest()}, **meta}
    manifest_raw = _json_bytes(manifest)
    root.mkdir(parents=True, exist_ok=True)
    run = root / run_id
    run.mkdir(exist_ok=False)
    _publish_bytes(run / name, raw)
    path = run / MANIFEST
    expected = _publish_bytes(path, manifest_raw)
    return verify_manifest(path, expected)
