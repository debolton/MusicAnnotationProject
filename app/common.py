"""Shared hashing, timestamp and JSON helpers used across the app."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CHUNK = 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o022
    ):
        raise PermissionError(
            f"Directory must be owned by the service and not group/world writable: {path}"
        )


def find_child_directory(root: Path, name: str) -> Path:
    for child in root.iterdir():
        if child.name == name and not child.is_symlink() and child.is_dir():
            return child
    raise FileNotFoundError(name)


def _path_under_root(path: str | Path, root: Path) -> Path:
    resolved_root = root.resolve(strict=False)
    target = Path(path).resolve(strict=False)
    try:
        target.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError("Refusing to access a path outside the configured root.") from error
    return target


def sha256_file(path: str | Path, *, root: Path | None = None) -> str:
    if root is not None:
        ensure_private_directory(root)
        target = _path_under_root(path, root)
    else:
        target = Path(path)

    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, value: dict[str, Any], *, root: Path) -> None:
    ensure_private_directory(root)
    target = _path_under_root(path, root)
    target.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, default=str)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
