"""Shared hashing, timestamp and JSON helpers used across the app."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.model_evaluation.config import settings

_CHUNK = 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    root = Path(settings.work_root).resolve(strict=False)
    target = Path(path).resolve(strict=False)

    root_abs = os.path.abspath(str(root))
    target_abs = os.path.abspath(str(target))

    if os.path.commonpath([root_abs, target_abs]) != root_abs:
        raise ValueError("Refusing to hash file outside configured work root.")

    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    root = Path(settings.work_root).resolve(strict=False)
    target = Path(path).resolve(strict=False)

    try:
        target.relative_to(root)
    except ValueError as error:
        raise ValueError("Refusing to write outside configured work root.") from error

    parent = target.parent.resolve(strict=False)
    try:
        parent.relative_to(root)
    except ValueError as error:
        raise ValueError("Refusing to create directories outside configured work root.") from error

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    temporary.replace(target)
