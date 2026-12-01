from __future__ import annotations

import base64
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from PIL import Image

from .config import settings


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
MASK_HINTS = ("mask", "masks", "label", "labels", "corrected")
ALLOWED_LIMITS = {50, 100, 250}
MAX_BATCH_ITEMS = 500
MAX_CORRECTED_MASKS = 100


def _normalise_limit(value: Any) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = 50

    if limit not in ALLOWED_LIMITS:
        raise ValueError("limit must be 50, 100 or 250")
    return limit


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def item_id(path: str) -> str:
    return hashlib.sha256(path.encode("utf-8")).hexdigest()[:24]


class AtomicBatchConflict(RuntimeError):
    """The repository changed after the review page was loaded."""


class AtomicBatchValidation(RuntimeError):
    """The proposed batch is invalid and must not be committed."""


class HFTrainingStore:
    def __init__(self) -> None:
        if not settings.repo_id:
            raise RuntimeError("YOLO_DATASET_REPO is not configured.")
        if not settings.hf_token:
            raise RuntimeError("HF_TOKEN is not configured.")

        self.api = HfApi(token=settings.hf_token)

    # ------------------------------------------------------------------
    # Repository reads
    # ------------------------------------------------------------------

    @property
    def records_path(self) -> str:
        return f"{settings.records_prefix}/records.json"

    def files(self, revision: Optional[str] = None) -> list[str]:
        """Return the full repository file list.

        This is retained for administrative/debug uses. The training-library
        page uses _limited_image_paths() instead, so its 50/100/250 selector
        limits the lazy Hugging Face tree traversal.
        """
        return self.api.list_repo_files(
            settings.repo_id,
            repo_type=settings.repo_type,
            revision=revision or settings.working_revision,
        )

    def revision(self) -> Optional[str]:
        info = self.api.repo_info(
            settings.repo_id,
            repo_type=settings.repo_type,
            revision=settings.working_revision,
        )
        return getattr(info, "sha", None)

    def _download_bytes(
        self,
        path: str,
        revision: Optional[str] = None,
    ) -> bytes:
        local = hf_hub_download(
            repo_id=settings.repo_id,
            filename=path,
            repo_type=settings.repo_type,
            revision=revision or settings.working_revision,
            token=settings.hf_token,
        )
        return Path(local).read_bytes()

    def file_bytes(self, path: str) -> bytes:
        return self._download_bytes(path)

    def records(self) -> dict[str, Any]:
        try:
            value = json.loads(self._download_bytes(self.records_path).decode("utf-8"))
            if not isinstance(value, dict):
                raise ValueError("records.json root must be a JSON object")
            value.setdefault("version", 1)
            value.setdefault("updated_utc", None)
            value.setdefault("items", {})
            if not isinstance(value["items"], dict):
                raise ValueError("records.json items must be a JSON object")
            return value
        except Exception:
            # A missing records file is valid for a new repository. Malformed or
            # unreadable records are deliberately indistinguishable here; if you
            # want malformed records to fail closed, catch only EntryNotFoundError.
            return {"version": 1, "updated_utc": None, "items": {}}

    def _limited_image_paths(self, limit: int) -> list[str]:
        """Consume only enough paginated HF entries to find `limit` images."""
        if limit < 1 or limit > 1000:
            raise ValueError("internal image scan limit must be between 1 and 1000")

        tree = self.api.list_repo_tree(
            repo_id=settings.repo_id,
            repo_type=settings.repo_type,
            revision=settings.working_revision,
            recursive=True,
            expand=False,
        )

        found: list[str] = []
        for entry in tree:
            path = getattr(entry, "path", "")
            lower = path.lower()
            if not path or Path(path).suffix.lower() not in IMAGE_EXTS:
                continue
            if any(hint in lower for hint in MASK_HINTS):
                continue

            found.append(path)
            if len(found) >= limit:
                break

        return found

    def index(
        self,
        limit: int = 50,
        status_filter: str = "all",
        query: str = "",
    ) -> dict[str, Any]:
        limit = _normalise_limit(limit)
        records = self.records().get("items", {})
        query = (query or "").strip().lower()

        valid_statuses = {
            "all",
            "approved",
            "needs_review",
            "quarantined",
            "protected",
        }
        if status_filter not in valid_statuses:
            raise ValueError(f"invalid status filter: {status_filter}")

        # Filtering may require looking beyond the requested display count, but
        # the scan remains bounded and never silently becomes a full traversal.
        overscan = min(limit * 4, 1000) if status_filter != "all" or query else limit
        paths = self._limited_image_paths(overscan)

        output: list[dict[str, Any]] = []
        for image_path in paths:
            iid = item_id(image_path)
            record = records.get(iid, {})
            role = record.get("role", "train")
            protected = role in {"regression", "independent"}
            status = record.get("status", "protected" if protected else "needs_review")

            if status_filter != "all" and status != status_filter:
                continue

            searchable = " ".join(
                [
                    image_path,
                    str(record.get("source_group", "")),
                    str(record.get("reason", "")),
                    str(role),
                    str(status),
                ]
            ).lower()
            if query and query not in searchable:
                continue

            output.append(
                {
                    "id": iid,
                    "image_path": image_path,
                    "mask_path": record.get("mask_path"),
                    "status": status,
                    "role": role,
                    "source_group": record.get("source_group", "unclassified"),
                    "issue": record.get("reason", "Unreviewed"),
                    "updated_utc": record.get("updated_utc"),
                    "protected": protected,
                }
            )
            if len(output) >= limit:
                break

        return {
            "revision": self.revision(),
            "items": output,
            "limit": limit,
            "returned": len(output),
            "overscan_cap": overscan,
            "server_limited": True,
        }

    # ------------------------------------------------------------------
    # Atomic writes: one Save equals exactly one HF create_commit call
    # ------------------------------------------------------------------

    @staticmethod
    def _records_bytes(records: dict[str, Any]) -> bytes:
        records["updated_utc"] = utcnow()
        return json.dumps(records, indent=2, sort_keys=True).encode("utf-8")

    def _validate_expected_revision(
        self,
        expected_revision: Optional[str],
    ) -> str:
        current = self.revision()
        if not current:
            raise AtomicBatchConflict("Unable to resolve the current repository revision.")
        if expected_revision and current != expected_revision:
            raise AtomicBatchConflict(
                "Repository changed since this review batch was loaded. "
                "Refresh and restage before saving."
            )
        return current

    @staticmethod
    def _validate_mask_png(data_url_or_base64: str) -> bytes:
        try:
            payload = data_url_or_base64.split(",", 1)[-1]
            raw = base64.b64decode(payload, validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                image.verify()
                image_format = image.format
            if image_format != "PNG":
                raise AtomicBatchValidation("Corrected masks must be PNG files.")
            return raw
        except AtomicBatchValidation:
            raise
        except Exception as error:
            raise AtomicBatchValidation(f"Invalid corrected mask: {error}") from error

    @staticmethod
    def _validate_mask_path(path: str) -> str:
        clean = str(path).strip().lstrip("/")
        if not clean or clean.endswith("/") or ".." in Path(clean).parts:
            raise AtomicBatchValidation(f"Invalid mask path: {path!r}")
        if Path(clean).suffix.lower() != ".png":
            raise AtomicBatchValidation("Corrected mask repository paths must end in .png")
        return clean

    def save_review_batch_atomic(
        self,
        *,
        approve_ids: list[str],
        quarantine_ids: list[str],
        corrected_masks: list[dict[str, Any]],
        expected_revision: Optional[str],
        note: str,
        request_id: str,
    ) -> dict[str, Any]:
        """Commit dispositions, corrected PNGs and records.json atomically.

        This method makes exactly one HfApi.create_commit() call. Corrected mask
        operations and the final records.json operation share that commit.
        """
        parent_commit = self._validate_expected_revision(expected_revision)

        approve = set(approve_ids)
        quarantine = set(quarantine_ids)
        corrected_ids = {str(entry.get("item_id", "")) for entry in corrected_masks}
        unique_ids = approve | quarantine | corrected_ids

        if "" in corrected_ids:
            raise AtomicBatchValidation("Every corrected mask requires an item_id.")
        if approve & quarantine:
            raise AtomicBatchValidation("An item cannot be both approved and quarantined.")
        if corrected_ids & quarantine:
            raise AtomicBatchValidation(
                "A corrected mask cannot be quarantined in the same Save."
            )
        if not unique_ids:
            raise AtomicBatchValidation("No staged decisions or corrected masks supplied.")
        if len(unique_ids) > MAX_BATCH_ITEMS:
            raise AtomicBatchValidation(
                f"A Save may contain at most {MAX_BATCH_ITEMS} unique items."
            )
        if len(corrected_masks) > MAX_CORRECTED_MASKS:
            raise AtomicBatchValidation(
                f"A Save may contain at most {MAX_CORRECTED_MASKS} corrected masks."
            )
        if not request_id or len(request_id) < 8:
            raise AtomicBatchValidation("A stable request_id is required.")

        records = self.records()
        items = records.setdefault("items", {})
        now = utcnow()
        operations: list[CommitOperationAdd] = []
        mask_results: list[dict[str, str]] = []

        # Validate all protected roles before mutating the in-memory record.
        # Roles are authoritative metadata in records.json. Unrecorded items
        # default to the normal train role.
        for iid in unique_ids:
            role = items.get(iid, {}).get("role", "train")
            if role in {"regression", "independent"}:
                raise AtomicBatchValidation(
                    f"{iid} is protected {role} evidence and cannot be changed "
                    "by batch review."
                )

        for iid in sorted(approve):
            items.setdefault(iid, {}).update(
                status="approved",
                reason="Quick approve batch",
                note=note,
                updated_utc=now,
                last_request_id=request_id,
            )

        for iid in sorted(quarantine):
            items.setdefault(iid, {}).update(
                status="quarantined",
                reason="Rejected during quick review",
                note=note,
                updated_utc=now,
                last_request_id=request_id,
            )

        seen_mask_paths: set[str] = set()
        for correction in corrected_masks:
            iid = str(correction["item_id"])
            raw = self._validate_mask_png(str(correction["mask_png_base64"]))
            current = items.setdefault(iid, {})
            proposed_path = (
                correction.get("mask_path")
                or current.get("mask_path")
                or f"{settings.records_prefix}/corrected_masks/{iid}.png"
            )
            mask_path = self._validate_mask_path(str(proposed_path))
            if mask_path in seen_mask_paths:
                raise AtomicBatchValidation(
                    f"Two corrections target the same mask path: {mask_path}"
                )
            seen_mask_paths.add(mask_path)

            operations.append(
                CommitOperationAdd(
                    path_in_repo=mask_path,
                    path_or_fileobj=raw,
                )
            )

            digest = sha256_bytes(raw)
            current.update(
                mask_path=mask_path,
                status="approved",
                reason=correction.get("reason") or "Mask corrected",
                note=correction.get("note") or note,
                mask_sha256=digest,
                updated_utc=now,
                last_request_id=request_id,
            )
            mask_results.append(
                {"item_id": iid, "mask_path": mask_path, "sha256": digest}
            )

        # This is deliberately the final operation. All PNGs and the matching
        # audit/status record are part of the same Hugging Face commit.
        operations.append(
            CommitOperationAdd(
                path_in_repo=self.records_path,
                path_or_fileobj=self._records_bytes(records),
            )
        )

        commit_message = (
            f"training-library: save {len(approve)} approved, "
            f"{len(quarantine)} quarantined, "
            f"{len(corrected_masks)} corrected masks [{request_id}]"
        )
        commit_description = json.dumps(
            {
                "request_id": request_id,
                "expected_parent": parent_commit,
                "approved": len(approve),
                "quarantined": len(quarantine),
                "corrected_masks": len(corrected_masks),
            },
            sort_keys=True,
        )

        # Exactly one repository commit is created here.
        commit = self.api.create_commit(
            repo_id=settings.repo_id,
            repo_type=settings.repo_type,
            revision=settings.working_revision,
            operations=operations,
            commit_message=commit_message,
            commit_description=commit_description,
            parent_commit=parent_commit,
        )

        return {
            "ok": True,
            "commit_oid": commit.oid,
            "commit_url": getattr(commit, "commit_url", None),
            "request_id": request_id,
            "approved": len(approve),
            "quarantined": len(quarantine),
            "corrected_masks": len(corrected_masks),
            "mask_results": mask_results,
            "operations": len(operations),
            "one_commit": True,
        }

    # ------------------------------------------------------------------
    # Read-only duplicate audit
    # ------------------------------------------------------------------

    def duplicate_scan(self, limit: int = 250) -> dict[str, Any]:
        limit = _normalise_limit(limit)
        indexed = self.index(limit=limit)["items"]
        groups: dict[str, list[dict[str, Any]]] = {}
        failures: list[dict[str, str]] = []

        for item in indexed:
            try:
                digest = sha256_bytes(self._download_bytes(item["image_path"]))
                groups.setdefault(digest, []).append(item)
            except Exception as error:
                failures.append(
                    {"image_path": item["image_path"], "error": str(error)}
                )

        exact = [
            {"sha256": digest, "items": duplicate_items}
            for digest, duplicate_items in groups.items()
            if len(duplicate_items) > 1
        ]
        return {
            "exact_groups": exact,
            "near_groups": [],
            "scanned": len(indexed),
            "failures": failures,
            "note": (
                "Exact SHA-256 scan implemented. Add pHash/dHash only after "
                "the image normalisation rule is frozen."
            ),
        }
