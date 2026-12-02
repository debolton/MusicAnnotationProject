from __future__ import annotations

from pathlib import PurePosixPath


def _text(value) -> str:
    return str(value or "").strip()


def canonical_page_object_id(image_path: str) -> str | None:
    parts = PurePosixPath(image_path).parts
    try:
        i = parts.index("page_objects")
    except ValueError:
        return None
    return parts[i + 1] if len(parts) > i + 1 else None


def source_group_for_new_record(*, image_path: str, ingestion_manifest: dict, item: dict | None = None) -> tuple[str, str]:
    """Resolve source_group while creating a new Training Library record.

    Priority:
      1. tile/item explicit source_group
      2. manifest explicit source_group
      3. manifest page/sample/source identifier
      4. canonical page_objects/<sample_id>/ path

    Unknown non-canonical inputs fail closed. Never use 'unclassified' and never
    invent a different group per tile.
    """
    item = item or {}
    for value, origin in (
        (item.get("source_group"), "item.source_group"),
        (ingestion_manifest.get("source_group"), "manifest.source_group"),
    ):
        value = _text(value)
        if value:
            return value, origin

    for key in ("sample_id", "page_id", "page", "source_id"):
        value = _text(item.get(key) or ingestion_manifest.get(key))
        if value:
            return value, f"manifest_or_item.{key}"

    value = canonical_page_object_id(image_path)
    if value:
        return value, "canonical_page_object_id"

    raise RuntimeError(
        f"Cannot create Training Library record without source_group: {image_path}"
    )


def populate_new_record(*, record: dict, image_path: str, ingestion_manifest: dict, item: dict | None = None) -> dict:
    """Call immediately before inserting a new record into records.json."""
    value, origin = source_group_for_new_record(
        image_path=image_path,
        ingestion_manifest=ingestion_manifest,
        item=item,
    )
    result = dict(record)
    result["image_path"] = image_path
    result["source_group"] = value
    result["source_group_origin"] = origin
    return result
