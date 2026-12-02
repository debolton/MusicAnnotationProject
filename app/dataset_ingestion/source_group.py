from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

# The page number is the authoritative source-group identity.
# Examples accepted: Page036, page_036, page-036, page 036.
_PAGE_TOKEN = re.compile(r"(?i)(?:^|[^a-z0-9])page[\s_-]*0*(\d+)(?=$|[^a-z0-9])")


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


def authoritative_page_number(*, image_path: str, manifest: dict[str, Any] | None = None,
                              item: dict[str, Any] | None = None,
                              record: dict[str, Any] | None = None) -> tuple[str, str]:
    """Resolve source_group from authoritative page-number evidence.

    Explicit page fields are checked before filenames/paths. Existing source_group
    values are accepted only when they themselves encode the same page number.
    The function fails closed if no page number can be recovered or if evidence
    conflicts.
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

    # Finally inspect the actual repository path and filename stem.
    add(image_path, "image_path.page_number")
    add(PurePosixPath(image_path).stem, "image_filename.page_number")

    if not candidates:
        raise RuntimeError(
            f"Cannot derive authoritative page-number source_group for {image_path}"
        )

    values = {value for value, _ in candidates}
    if len(values) != 1:
        evidence = ", ".join(f"{origin}={value}" for value, origin in candidates)
        raise RuntimeError(
            f"Conflicting page-number evidence for {image_path}: {evidence}"
        )

    value = candidates[0][0]
    origins = [origin for candidate, origin in candidates if candidate == value]
    return value, origins[0]


def populate_new_record(*, record: dict[str, Any], image_path: str,
                        ingestion_manifest: dict[str, Any],
                        item: dict[str, Any] | None = None) -> dict[str, Any]:
    """Populate a new record with the authoritative page-number source group."""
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
    result["source_group_authority"] = "page_number"
    return result
