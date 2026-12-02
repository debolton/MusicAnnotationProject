from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

# The page number is the authoritative source-group identity.
# Examples accepted: Page036, page_036, page-036, page 036.
_PAGE_TOKEN = re.compile(r"(?i)(?:^|[^a-z0-9])page[\s_-]*0*(\d+)(?=$|[^a-z0-9])")
_PAGE_OBJECT_ID = re.compile(r"^[a-f0-9]{64}$", re.IGNORECASE)


def _text(value: Any) -> str:
    return str(value or "").strip()


def canonical_page_number(value: Any) -> str | None:
    """Return the canonical PageNNN source-group value, or None."""
    text = _text(value)
    if not text:
        return None
    match = _PAGE_TOKEN.search(text)
    if not match:
        return None
    number = int(match.group(1))
    width = max(3, len(match.group(1)))
    return f"Page{number:0{width}d}"


def canonical_page_object_id(image_path: str) -> str | None:
    """Return the canonical page-object hash from page_objects/<hash>/ paths."""
    parts = PurePosixPath(image_path).parts
    try:
        index = parts.index("page_objects")
    except ValueError:
        return None

    if len(parts) <= index + 1:
        return None

    value = _text(parts[index + 1])
    if not _PAGE_OBJECT_ID.fullmatch(value):
        return None
    return value.lower()


def authoritative_page_number(*, image_path: str, manifest: dict[str, Any] | None = None,
                              item: dict[str, Any] | None = None,
                              record: dict[str, Any] | None = None) -> tuple[str, str]:
    """Resolve the authoritative source group for a training image.

    Page-number evidence takes priority. For newer ecosystem imports that only
    expose a canonical page-object path, the 64-character object hash is used
    as the stable page-level source group.
    """
    manifest = manifest or {}
    item = item or {}
    record = record or {}

    candidates: list[tuple[str, str]] = []

    def add(value: Any, origin: str) -> None:
        page = canonical_page_number(value)
        if page:
            candidates.append((page, origin))

    # Explicit page-number metadata is authoritative.
    for container, name in ((item, "item"), (record, "record"), (manifest, "manifest")):
        for key in ("page_number", "page", "page_id", "page_name", "sample_id"):
            add(container.get(key), f"{name}.{key}")

    # Nested metadata used by ingestion manifests.
    for key in ("source", "metadata", "input"):
        nested = manifest.get(key)
        if isinstance(nested, dict):
            for field in ("page_number", "page", "page_id", "page_name", "sample_id"):
                add(nested.get(field), f"manifest.{key}.{field}")

    # Existing/explicit source_group is supporting evidence only if page-shaped.
    add(item.get("source_group"), "item.source_group")
    add(record.get("source_group"), "record.source_group")
    add(manifest.get("source_group"), "manifest.source_group")

    # Inspect repository paths and filename stems for older PageXXX imports.
    add(image_path, "image_path.page_number")
    add(PurePosixPath(image_path).stem, "image_filename.page_number")

    if candidates:
        values = {value for value, _ in candidates}
        if len(values) != 1:
            evidence = ", ".join(f"{origin}={value}" for value, origin in candidates)
            raise RuntimeError(
                f"Conflicting page-number evidence for {image_path}: {evidence}"
            )

        value = candidates[0][0]
        origins = [origin for candidate, origin in candidates if candidate == value]
        return value, origins[0]

    # Fallback for the newer page-object ecosystem: one stable hash is shared
    # by every tile derived from the same page.
    page_object_id = canonical_page_object_id(image_path)
    if page_object_id:
        return page_object_id, "canonical_page_object_id"

    raise RuntimeError(
        f"Cannot derive authoritative source_group for {image_path}"
    )


def populate_new_record(*, record: dict[str, Any], image_path: str,
                        ingestion_manifest: dict[str, Any],
                        item: dict[str, Any] | None = None) -> dict[str, Any]:
    """Populate a new record with the authoritative source group."""
    value, origin = authoritative_page_number(
        image_path=image_path,
        manifest=ingestion_manifest,
        item=item,
        record=record,
    )
    result = dict(record)
    result["image_path"] = image_path
    result["source_group"] = value
    result["source_group_origin"] = origin
    result["source_group_authority"] = (
        "page_number" if canonical_page_number(value) else "page_object_id"
    )
    return result
