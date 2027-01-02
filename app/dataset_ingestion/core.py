from __future__ import annotations
from datetime import datetime, timezone

import cv2
import hashlib
import json
import re

import numpy as np
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from .config import settings
from .storage import delete_keys, get_bytes, list_keys


from app.common import canonical_json as canonical, sha256_bytes as sha


def text(value) -> str:
    return str(value or "").strip()


def json_object(data: bytes) -> dict:
    try:
        value = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def object_field(value: dict, key: str) -> dict:
    field = value.get(key)
    return field if isinstance(field, dict) else {}


def resolve_source_group(meta: dict, sample_id: str) -> tuple[str, str]:
    """Resolve one stable source group for all tiles from a source object.

    Priority is deliberately conservative:
      1. explicit metadata.source_group;
      2. another stable provenance identifier in metadata;
      3. the content-addressed sample_id.

    Never derive the group from a tile name and never use a shared fallback such
    as ``unclassified``. Tiles from one page object must remain in one group.
    """
    explicit = text(meta.get("source_group"))
    if explicit:
        return explicit, "metadata.source_group"

    for key in ("score_id", "source_id", "page_id"):
        value = text(meta.get(key))
        if value:
            return value, f"metadata.{key}"

    fallback = text(sample_id)
    if fallback:
        return fallback, "sample_id"

    raise RuntimeError("Cannot ingest training evidence without a source_group.")


def image(data: bytes, gray: bool = True) -> np.ndarray:
    array = np.asarray(bytearray(data), dtype=np.uint8)
    mode = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    output = cv2.imdecode(array, mode)
    if output is None:
        raise RuntimeError("Unreadable PNG evidence.")
    return output


def positions(length: int) -> list[int]:
    tile = settings.tile_size
    stride = settings.tile_stride
    if length <= tile:
        return [0]
    values = list(range(0, length - tile + 1, stride))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


def clean_expand(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    kept = np.zeros_like(binary)

    for component in range(1, count):
        if stats[component, cv2.CC_STAT_AREA] >= settings.min_component_area:
            kept[labels == component] = 255

    dilation = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (settings.hitl_dilation_size, settings.hitl_dilation_size),
    )
    closing = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (settings.hitl_closing_size, settings.hitl_closing_size),
    )
    kept = cv2.dilate(
        kept,
        dilation,
        iterations=settings.hitl_dilation_iterations,
    )
    return cv2.morphologyEx(kept, cv2.MORPH_CLOSE, closing)


def label_bytes(mask: np.ndarray) -> bytes:
    height, width = mask.shape
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8) * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    lines: list[str] = []

    for contour in contours:
        if cv2.contourArea(contour) < settings.minimum_contour_area:
            continue
        epsilon = (
            settings.polygon_epsilon_fraction
            * cv2.arcLength(contour, True)
        )
        polygon = cv2.approxPolyDP(
            contour,
            epsilon,
            True,
        ).reshape(-1, 2)
        if len(polygon) < 3:
            continue

        coordinates: list[float] = []
        for x, y in polygon:
            coordinates.extend(
                (
                    max(0.0, min(1.0, float(x) / width)),
                    max(0.0, min(1.0, float(y) / height)),
                )
            )
        lines.append("0 " + " ".join(f"{value:.6f}" for value in coordinates))

    return (("\n".join(lines) + "\n") if lines else "").encode()


def encode_jpg(array: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(
        ".jpg",
        array,
        [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality],
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return encoded.tobytes()


def encode_png(array: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", array)
    if not ok:
        raise RuntimeError("PNG encoding failed.")
    return encoded.tobytes()


class Ingester:
    prefix = "detector_training/objects"
    paired_prefix = "paired_scan_evidence/v1/releases"

    @staticmethod
    def paired_id(lock_id: str, page: str) -> str:
        return sha(canonical({"paired_release": lock_id, "page": page}))

    def paired_rows(self, ledger: dict) -> list[dict]:
        keys = set(list_keys(self.paired_prefix))
        rows = []
        pattern = re.compile(
            rf"^{re.escape(self.paired_prefix)}/([0-9a-f]{{64}})/COMMIT\.json$"
        )
        for key in sorted(keys):
            match = pattern.fullmatch(key)
            if not match:
                continue
            lock_id = match.group(1)
            root = f"{self.paired_prefix}/{lock_id}"
            marker = json_object(get_bytes(key))
            if (marker.get("schema") != "paired-scans-v1"
                    or marker.get("lock_id") != lock_id
                    or type(marker.get("pages")) is not int
                    or marker["pages"] < 1
                    or marker.get("intended_use") != "model_training"):
                continue
            metadata_pattern = re.compile(
                rf"^{re.escape(root)}/pages/([^/]+)/metadata\.json$"
            )
            for meta_key in sorted(keys):
                page_match = metadata_pattern.fullmatch(meta_key)
                if not page_match:
                    continue
                page = page_match.group(1)
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,100}", page) or page in (".", ".."):
                    continue
                object_id = self.paired_id(lock_id, page)
                page_root = f"{root}/pages/{page}"
                meta = json_object(get_bytes(meta_key))
                if (meta.get("intended_use") != "model_training"
                        or object_field(meta, "review").get("approved") is not True
                        or object_field(meta, "registration_review").get("accepted") is not True):
                    continue
                complete = all(f"{page_root}/{name}" in keys for name in (
                    "returned_aligned.png", "authoritative_mask.png", "homography.json",
                ))
                rows.append({
                    "sample_id": object_id,
                    "state": "already_ingested" if object_id in ledger else
                             "new" if complete else "incomplete",
                    "committed": True,
                    "complete": complete,
                    "source_type": "paired_scan",
                    "source_prefix": page_root,
                    "release_id": lock_id,
                    "page": page,
                })
        return rows

    def __init__(self):
        if not settings.hf_token:
            raise RuntimeError("HF_TOKEN is not configured.")
        self.api = HfApi(token=settings.hf_token)

    def ledger(self) -> dict:
        try:
            path = hf_hub_download(
                settings.dataset_repo,
                settings.ledger_path,
                repo_type="dataset",
                revision=settings.dataset_revision,
                token=settings.hf_token,
            )
            with open(path, encoding="utf-8") as file:
                value = json.load(file)
            if not isinstance(value, dict) or not isinstance(value.get("objects"), dict):
                raise RuntimeError("Invalid ingestion ledger schema.")
            return value
        except Exception:
            return {"schema_version": 1, "objects": {}}

    def scan(self) -> dict:
        keys = list_keys(self.prefix)
        object_ids = sorted(
            {
                key.split("/")[2]
                for key in keys
                if len(key.split("/")) >= 4
                and key.startswith(self.prefix + "/")
            }
        )
        ledger = self.ledger()["objects"]
        rows = []

        for object_id in object_ids:
            root = f"{self.prefix}/{object_id}"
            names = {
                key.rsplit("/", 1)[-1]
                for key in keys
                if key.startswith(root + "/")
            }
            committed = "COMMIT.json" in names
            complete = {
                "annotated.png",
                "authoritative_mask.png",
                "metadata.json",
                "COMMIT.json",
            } <= names
            state = (
                "already_ingested"
                if object_id in ledger
                else "new"
                if committed and complete
                else "incomplete"
            )
            rows.append(
                {
                    "sample_id": object_id,
                    "state": state,
                    "committed": committed,
                    "complete": complete,
                }
            )

        rows.extend(self.paired_rows(ledger))
        return {
            "bucket": settings.bucket,
            "prefix": f"{settings.prefix}/{self.prefix}",
            "counts": {
                state: sum(row["state"] == state for row in rows)
                for state in ("new", "already_ingested", "incomplete")
            },
            "objects": rows,
        }

    def verify(self, object_id: str):
        paired = next((row for row in self.paired_rows({}) if row["sample_id"] == object_id), None)
        if paired:
            return self.verify_paired(paired)
        root = f"{self.prefix}/{object_id}"
        raw = {
            name: get_bytes(f"{root}/{name}")
            for name in (
                "annotated.png",
                "authoritative_mask.png",
                "metadata.json",
                "COMMIT.json",
            )
        }
        meta = json.loads(raw["metadata.json"])
        commit = json.loads(raw["COMMIT.json"])
        expected = {
            "annotated.png": raw["annotated.png"],
            "authoritative_mask.png": raw["authoritative_mask.png"],
            "metadata.json": raw["metadata.json"],
        }
        commit_files = {
            item["name"]: item
            for item in commit.get("files", [])
            if isinstance(item, dict) and item.get("name")
        }
        failures: list[str] = []

        for name, data in expected.items():
            record = commit_files.get(name)
            if (
                not record
                or record.get("sha256") != sha(data)
                or int(record.get("bytes", -1)) != len(data)
            ):
                failures.append(f"COMMIT mismatch: {name}")

        if meta.get("schema_version") != 3:
            failures.append("schema_version is not 3")
        if meta.get("evidence_role") != "DETECTOR_TRAINING_CANDIDATE":
            failures.append("wrong evidence_role")
        if meta.get("mask_status") != "approved":
            failures.append("mask is not approved")

        eligibility = meta.get("training_eligibility", {})
        if (
            eligibility.get("detector_training") is not True
            or eligibility.get("independent_holdout") is not False
        ):
            failures.append("training eligibility failed")

        if meta.get("authoritative_mask", {}).get("dilation") != 0:
            failures.append("source mask is not undilated")
        if (
            meta.get("raw_yolo_prediction_is_truth") is not False
            or meta.get("prepared_dilation2_mask_is_training_label") is not False
        ):
            failures.append("truth semantics failed")

        annotated_meta = meta.get("annotated_image", {})
        mask_meta = meta.get("authoritative_mask", {})
        if (
            annotated_meta.get("sha256") != sha(raw["annotated.png"])
            or int(annotated_meta.get("bytes", -1))
            != len(raw["annotated.png"])
        ):
            failures.append("annotated metadata mismatch")
        if (
            mask_meta.get("sha256") != sha(raw["authoritative_mask.png"])
            or int(mask_meta.get("bytes", -1))
            != len(raw["authoritative_mask.png"])
        ):
            failures.append("mask metadata mismatch")

        calculated_id = hashlib.sha256(
            raw["annotated.png"] + raw["authoritative_mask.png"]
        ).hexdigest()
        if calculated_id != object_id or meta.get("sample_id") != object_id:
            failures.append("sample_id mismatch")

        page = image(raw["annotated.png"])
        mask = image(raw["authoritative_mask.png"])
        if page.shape != mask.shape:
            failures.append(f"shape mismatch {page.shape} vs {mask.shape}")

        # Resolve provenance during verification so preflight fails before any
        # tiles are written if a stable source group cannot be established.
        try:
            resolve_source_group(meta, object_id)
        except Exception as error:
            failures.append(str(error))

        if failures:
            raise RuntimeError("; ".join(failures))
        return raw, meta, page, mask

    def verify_paired(self, row: dict):
        root = row["source_prefix"]
        raw = {
            "annotated.png": get_bytes(f"{root}/returned_aligned.png"),
            "authoritative_mask.png": get_bytes(f"{root}/authoritative_mask.png"),
            "metadata.json": get_bytes(f"{root}/metadata.json"),
            "COMMIT.json": get_bytes(f"{self.paired_prefix}/{row['release_id']}/COMMIT.json"),
            "homography.json": get_bytes(f"{root}/homography.json"),
        }
        meta = json.loads(raw["metadata.json"])
        marker = json.loads(raw["COMMIT.json"])
        files = object_field(meta, "files")
        review = object_field(meta, "review")
        registration = object_field(meta, "registration_review")
        # Published paired evidence is pending a dataset-builder audit; the
        # checks below perform that audit without changing the source release.
        if (marker.get("schema") != "paired-scans-v1"
                or marker.get("lock_id") != row["release_id"]
                or type(marker.get("pages")) is not int
                or marker["pages"] < 1
                or marker.get("intended_use") != "model_training"
                or meta.get("page") != row["page"]
                or meta.get("intended_use") != "model_training"
                or meta.get("role") != "paired_scan_evidence"
                or meta.get("training_eligibility") != "PENDING_DATASET_BUILDER_AUDIT"
                or not text(meta.get("source_group"))
                or review.get("approved") is not True
                or registration.get("accepted") is not True
                or not registration.get("homography_sha256")
                or files.get("returned_aligned.png") != sha(raw["annotated.png"])
                or registration.get("aligned_sha256") != files.get("returned_aligned.png")
                or registration.get("homography_sha256") != files.get("homography.json")
                or files.get("homography.json") != sha(raw["homography.json"])
                or files.get("authoritative_mask.png") != sha(raw["authoritative_mask.png"])
                or review.get("mask_sha256") != files.get("authoritative_mask.png")):
            raise RuntimeError("Paired-scan release evidence failed verification.")
        page = image(raw["annotated.png"])
        mask = image(raw["authoritative_mask.png"])
        if page.shape != mask.shape:
            raise RuntimeError(f"shape mismatch {page.shape} vs {mask.shape}")
        if not np.isin(mask, [0, 255]).all():
            raise RuntimeError("Paired-scan authoritative mask is not binary.")
        return raw, meta, page, mask

    def delete_duplicate(self, object_id: str) -> dict:
        normalised = str(object_id or "").strip().lower()
        if (
            len(normalised) != 64
            or any(character not in "0123456789abcdef" for character in normalised)
        ):
            raise ValueError("Invalid source object ID.")

        scan = self.scan()
        row = next(
            (item for item in scan["objects"] if item["sample_id"] == normalised),
            None,
        )
        if row is None:
            raise RuntimeError("Source object is not present in the current scan.")
        if row.get("source_type") == "paired_scan":
            raise RuntimeError("Paired-scan release evidence cannot be deleted here.")
        if row["state"] != "new":
            raise RuntimeError(
                "Only a complete, un-ingested NEW source object may be deleted."
            )

        root = f"{self.prefix}/{normalised}"
        expected = {
            f"{root}/annotated.png",
            f"{root}/authoritative_mask.png",
            f"{root}/metadata.json",
            f"{root}/COMMIT.json",
        }
        actual = set(list_keys(root))
        unexpected = sorted(actual - expected)
        missing = sorted(expected - actual)
        if unexpected:
            raise RuntimeError(
                "Deletion refused because the source object contains unexpected files: "
                + ", ".join(unexpected)
            )
        if missing:
            raise RuntimeError(
                "Deletion refused because the source object is incomplete: "
                + ", ".join(missing)
            )

        result = delete_keys(sorted(expected))
        remaining = set(list_keys(root))
        if remaining:
            raise RuntimeError(
                "Deletion was not complete. Remaining keys: "
                + ", ".join(sorted(remaining))
            )
        return {
            "ok": True,
            "sample_id": normalised,
            "reason": "confirmed_duplicate",
            "deleted_count": result["count"],
            "deleted_objects": result["deleted"],
        }

    def create_lock(self, ids: list[str]) -> dict:
        ids = sorted(set(ids))
        if not ids:
            raise RuntimeError("Select at least one new object before creating a lock.")
        scan_state = {row["sample_id"]: row for row in self.scan()["objects"]}
        invalid = [object_id for object_id in ids if scan_state.get(object_id, {}).get("state") != "new"]
        if invalid:
            raise RuntimeError(f"Only complete new objects may be locked: {invalid}")
        objects = []
        for object_id in ids:
            raw, meta, page, mask = self.verify(object_id)
            objects.append({
                "sample_id": object_id,
                "source_group": resolve_source_group(meta, object_id)[0],
                "shape": list(page.shape),
                "files": {name: {"sha256": sha(data), "bytes": len(data)} for name, data in raw.items()},
            })
        payload = {
            "schema_version": 1,
            "purpose": "dataset_ingestion_source_lock",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_repo": settings.dataset_repo,
            "dataset_revision": settings.dataset_revision,
            "objects": objects,
        }
        lock_id = hashlib.sha256(canonical(payload)).hexdigest()
        path = f"{settings.output_prefix}/_locks/{lock_id}.json"
        self.api.create_commit(
            repo_id=settings.dataset_repo, repo_type="dataset", revision=settings.dataset_revision,
            operations=[CommitOperationAdd(path_in_repo=path, path_or_fileobj=json.dumps(payload, indent=2, sort_keys=True).encode())],
            commit_message=f"lock {len(objects)} detector-training source object(s)",
        )
        return {"ok": True, "lock_id": lock_id, "lock_path": path, "objects": objects}

    def load_lock(self, lock_id: str) -> dict:
        if not lock_id or len(lock_id) != 64:
            raise RuntimeError("A valid source lock ID is required.")
        path = f"{settings.output_prefix}/_locks/{lock_id}.json"
        local = hf_hub_download(settings.dataset_repo, path, repo_type="dataset", revision=settings.dataset_revision, token=settings.hf_token)
        with open(local, encoding="utf-8") as file:
            payload = json.load(file)
        if hashlib.sha256(canonical(payload)).hexdigest() != lock_id:
            raise RuntimeError("Source lock content does not match its lock ID.")
        return payload

    def verify_lock(self, ids: list[str], lock_id: str) -> dict:
        lock = self.load_lock(lock_id)
        requested = sorted(set(ids))
        locked = sorted(item["sample_id"] for item in lock.get("objects", []))
        if requested != locked:
            raise RuntimeError("Current selection does not exactly match the locked source roster.")
        by_id = {item["sample_id"]: item for item in lock["objects"]}
        for object_id in requested:
            raw, _, _, _ = self.verify(object_id)
            expected = by_id[object_id]["files"]
            actual = {name: {"sha256": sha(data), "bytes": len(data)} for name, data in raw.items()}
            if actual != expected:
                raise RuntimeError(f"Locked source object changed after lock creation: {object_id}")
        return lock

    def preflight(self, ids: list[str], lock_id: str) -> dict:
        self.verify_lock(ids, lock_id)
        rows = []
        for object_id in ids:
            try:
                _, meta, page, mask = self.verify(object_id)
                group, group_origin = resolve_source_group(meta, object_id)
                training_mask = clean_expand(mask)
                total = 0
                positive = 0
                for y in positions(page.shape[0]):
                    for x in positions(page.shape[1]):
                        total += 1
                        positive += bool(
                            np.any(
                                training_mask[
                                    y : y + settings.tile_size,
                                    x : x + settings.tile_size,
                                ]
                            )
                        )
                rows.append(
                    {
                        "sample_id": object_id,
                        "ok": True,
                        "source_group": group,
                        "source_group_origin": group_origin,
                        "shape": list(page.shape),
                        "tiles": total,
                        "positive": positive,
                        "negative": total - positive,
                    }
                )
            except Exception as error:
                rows.append(
                    {
                        "sample_id": object_id,
                        "ok": False,
                        "error": str(error),
                    }
                )

        return {
            "lock_id": lock_id,
            "contract": {
                "tile_size": settings.tile_size,
                "tile_stride": settings.tile_stride,
                "component_min_area": settings.min_component_area,
                "hitl_expansion": [
                    settings.hitl_dilation_size,
                    settings.hitl_dilation_iterations,
                    settings.hitl_closing_size,
                ],
                "minimum_contour_area": settings.minimum_contour_area,
                "polygon_epsilon_fraction": settings.polygon_epsilon_fraction,
                "all_negative_tiles_retained": True,
                "source_group_required": True,
                "source_group_fallback": "sample_id",
                "paired_scan_audit": "model_training_reviewed_registered_binary_mask",
            },
            "objects": rows,
            "ready": bool(rows) and all(row["ok"] for row in rows),
        }

    def ingest(self, ids: list[str], lock_id: str) -> dict:
        preflight = self.preflight(ids, lock_id)
        if not preflight["ready"]:
            raise RuntimeError("Locked preflight failed; ingestion is blocked.")
        ledger = self.ledger()
        operations = []
        results = []

        for object_id in ids:
            if object_id in ledger["objects"]:
                continue

            raw, meta, page, source_mask = self.verify(object_id)
            group, group_origin = resolve_source_group(meta, object_id)
            paired = next((row for row in self.paired_rows({}) if row["sample_id"] == object_id), None)
            training_mask = clean_expand(source_mask)
            items = []
            root = f"{settings.output_prefix}/{object_id}"

            for y in positions(page.shape[0]):
                for x in positions(page.shape[1]):
                    name = f"{object_id}_y{y:04d}_x{x:04d}"
                    tile_image = page[
                        y : y + settings.tile_size,
                        x : x + settings.tile_size,
                    ]
                    tile_mask = training_mask[
                        y : y + settings.tile_size,
                        x : x + settings.tile_size,
                    ]
                    image_bytes = encode_jpg(tile_image)
                    mask_bytes = encode_png(tile_mask)
                    label = label_bytes(tile_mask)
                    positive = bool(np.any(tile_mask))
                    base = f"{root}/dataset"
                    paths = {
                        "image": f"{base}/images/candidates/{name}.jpg",
                        "mask": f"{base}/masks/candidates/{name}.png",
                        "label": f"{base}/labels/candidates/{name}.txt",
                    }
                    operations.extend(
                        [
                            CommitOperationAdd(
                                path_in_repo=paths["image"],
                                path_or_fileobj=image_bytes,
                            ),
                            CommitOperationAdd(
                                path_in_repo=paths["mask"],
                                path_or_fileobj=mask_bytes,
                            ),
                            CommitOperationAdd(
                                path_in_repo=paths["label"],
                                path_or_fileobj=label,
                            ),
                        ]
                    )
                    items.append(
                        {
                            "item_id": name,
                            "sample_id": object_id,
                            "source_group": group,
                            "source_group_origin": group_origin,
                            "x": x,
                            "y": y,
                            "width": tile_image.shape[1],
                            "height": tile_image.shape[0],
                            "positive": positive,
                            # Flat canonical fields remove ambiguity for the
                            # Training Library catalogue builder. Keep paths for
                            # backward compatibility.
                            "image_path": paths["image"],
                            "mask_path": paths["mask"],
                            "label_path": paths["label"],
                            "paths": paths,
                            "sha256": {
                                "image": sha(image_bytes),
                                "mask": sha(mask_bytes),
                                "label": sha(label),
                            },
                        }
                    )

            manifest = {
                "schema_version": 2,
                "sample_id": object_id,
                "source_group": group,
                "source_group_origin": group_origin,
                "source": {
                    "bucket": settings.bucket,
                    "prefix": (
                        f"{settings.prefix}/{paired['source_prefix']}" if paired else
                        f"{settings.prefix}/{self.prefix}/{object_id}"
                    ),
                    "source_group": group,
                    "source_group_origin": group_origin,
                    "annotated_sha256": sha(raw["annotated.png"]),
                    "authoritative_mask_sha256": sha(
                        raw["authoritative_mask.png"]
                    ),
                    "metadata_sha256": sha(raw["metadata.json"]),
                    "commit_sha256": sha(raw["COMMIT.json"]),
                },
                "source_lock_id": lock_id,
                "contract": preflight["contract"],
                "status": "candidate_tiles_require_tile_level_qa",
                "items": items,
            }
            manifest_path = f"{root}/ingestion_manifest.json"
            operations.append(
                CommitOperationAdd(
                    path_in_repo=manifest_path,
                    path_or_fileobj=json.dumps(
                        manifest,
                        indent=2,
                        sort_keys=True,
                    ).encode(),
                )
            )

            ledger["objects"][object_id] = {
                "manifest_path": manifest_path,
                "source_lock_id": lock_id,
                "tiles": len(items),
                "positive": sum(item["positive"] for item in items),
                "source_group": group,
                "source_group_origin": group_origin,
                "ingestion_manifest_schema_version": manifest["schema_version"],
            }
            results.append(
                ledger["objects"][object_id]
                | {"sample_id": object_id}
            )

        if not results:
            return {
                "ok": True,
                "message": "No new objects selected.",
                "objects": [],
            }

        operations.append(
            CommitOperationAdd(
                path_in_repo=settings.ledger_path,
                path_or_fileobj=json.dumps(
                    ledger,
                    indent=2,
                    sort_keys=True,
                ).encode(),
            )
        )
        commit = self.api.create_commit(
            repo_id=settings.dataset_repo,
            repo_type="dataset",
            revision=settings.dataset_revision,
            operations=operations,
            commit_message=(
                f"ingest {len(results)} detector-training object(s)"
            ),
        )
        return {
            "ok": True,
            "commit_oid": commit.oid,
            "objects": results,
            "operations": len(operations),
        }
