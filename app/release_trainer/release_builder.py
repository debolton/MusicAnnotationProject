from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from .config import settings


IMAGE_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def iid(path: str) -> str:
    return hashlib.sha256(path.encode("utf-8")).hexdigest()[:24]


class ReleaseBuilder:
    def __init__(self):
        if not settings.hf_token:
            raise RuntimeError("HF_TOKEN is not configured.")

        self.api = HfApi(token=settings.hf_token)

    def _download(
        self,
        path: str,
        revision: str | None = None,
    ) -> bytes:
        local = hf_hub_download(
            repo_id=settings.dataset_repo,
            filename=path,
            repo_type="dataset",
            revision=revision or settings.dataset_revision,
            token=settings.hf_token,
        )
        return Path(local).read_bytes()

    def _records(self) -> dict:
        try:
            return json.loads(
                self._download(
                    f"{settings.records_prefix}/records.json"
                )
            )
        except Exception:
            return {"items": {}}

    def _tree(self) -> tuple[str, list[str]]:
        revision = self.api.repo_info(
            settings.dataset_repo,
            repo_type="dataset",
            revision=settings.dataset_revision,
        ).sha

        paths = [
            getattr(item, "path", "")
            for item in self.api.list_repo_tree(
                settings.dataset_repo,
                repo_type="dataset",
                revision=settings.dataset_revision,
                recursive=True,
                expand=False,
            )
        ]

        return revision, [path for path in paths if path]

    @staticmethod
    def _label_candidate(image_path: str) -> str | None:
        path = PurePosixPath(image_path)
        parts = list(path.parts)

        if "images" not in parts:
            return None

        parts[parts.index("images")] = "labels"
        return str(PurePosixPath(*parts).with_suffix(".txt"))

    @staticmethod
    def _valid_image(path: str) -> bool:
        lower = path.lower()
        prefix = str(settings.releases_prefix or "").strip("/")
        clean_path = path.strip("/")
        is_release_output = bool(prefix) and (
            clean_path == prefix
            or clean_path.startswith(prefix + "/")
        )

        return (
            not is_release_output
            and Path(path).suffix.lower() in IMAGE_EXTS
            and "/images/" in f"/{lower}"
            and "mask" not in lower
            and "corrected" not in lower
        )

    def _resolve_canonical_label(
        self,
        row: dict,
        pathset: set[str],
    ) -> tuple[bytes, str]:
        label_path = row.get("label_path")

        if not label_path or label_path not in pathset:
            raise RuntimeError(
                f"Approved item {row.get('id')} lacks its canonical ingestion label."
            )

        return (
            self._download(label_path),
            "canonical_ingestion_yolo_segmentation_label",
        )

    def preflight(
        self,
        validation_percent: int = 20,
    ) -> dict:
        revision, paths = self._tree()
        pathset = set(paths)
        records = self._records().get("items", {})

        rows: list[dict] = []
        excluded = {
            "not_approved": 0,
            "protected": 0,
            "missing_canonical_label": 0,
            "missing_source_group": 0,
        }

        for image_path in sorted(
            path for path in paths if self._valid_image(path)
        ):
            item_id = iid(image_path)
            record = records.get(item_id, {})

            role = record.get("role", "train")
            status = record.get("status", "needs_review")

            if role in {"regression", "independent"}:
                excluded["protected"] += 1
                continue

            if status != "approved":
                excluded["not_approved"] += 1
                continue

            source_group = str(
                record.get("source_group", "")
            ).strip()

            if not source_group:
                excluded["missing_source_group"] += 1
                continue

            mask_path = record.get("mask_path")
            if mask_path not in pathset:
                mask_path = None

            label_path = (
                record.get("label_path")
                or self._label_candidate(image_path)
            )

            if not label_path or label_path not in pathset:
                excluded["missing_canonical_label"] += 1
                continue

            rows.append(
                {
                    "id": item_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "label_path": label_path,
                    "source_group": source_group,
                }
            )

        source_groups = sorted(
            {row["source_group"] for row in rows}
        )

        estimated_validation_groups = (
            max(
                1,
                round(
                    len(source_groups)
                    * validation_percent
                    / 100
                ),
            )
            if source_groups
            else 0
        )

        if source_groups:
            estimated_validation_groups = min(
                estimated_validation_groups,
                max(len(source_groups) - 1, 0),
            )

        return {
            "dataset_revision": revision,
            "eligible": len(rows),
            "eligible_source_groups": len(source_groups),
            "validation_percent": validation_percent,
            "estimated_validation_source_groups": (
                estimated_validation_groups
            ),
            "excluded": excluded,
            "ready": (
                len(rows) >= 2
                and len(source_groups) >= 2
            ),
            "rows": rows,
        }

    def list_releases(self) -> list[dict]:
        _, paths = self._tree()
        prefix = settings.releases_prefix.rstrip("/") + "/"

        release_ids = sorted(
            {
                path[len(prefix):].split("/")[0]
                for path in paths
                if path.startswith(prefix)
                and "/" in path[len(prefix):]
            },
            reverse=True,
        )

        return [
            {"release_id": release_id}
            for release_id in release_ids
        ]

    @staticmethod
    def _assign_group_splits(
        rows: list[dict],
        validation_percent: int,
        seed: int,
    ) -> tuple[dict[str, str], set[str]]:
        groups = sorted(
            {row["source_group"] for row in rows}
        )

        if len(groups) < 2:
            raise RuntimeError(
                "At least two source groups are required "
                "for a leakage-safe train/validation release."
            )

        rng = random.Random(seed)
        rng.shuffle(groups)

        validation_group_count = max(
            1,
            round(
                len(groups)
                * validation_percent
                / 100
            ),
        )

        # Never allocate every source group to validation.
        validation_group_count = min(
            validation_group_count,
            len(groups) - 1,
        )

        validation_groups = set(
            groups[:validation_group_count]
        )

        assignments = {
            row["id"]: (
                "val"
                if row["source_group"] in validation_groups
                else "train"
            )
            for row in rows
        }

        return assignments, validation_groups

    def build(
        self,
        release_id: str,
        validation_percent: int,
        seed: int,
        note: str = "",
    ) -> dict:
        prefix = f"{settings.releases_prefix}/{release_id}"

        existing = self.api.list_repo_files(
            settings.dataset_repo,
            repo_type="dataset",
            revision=settings.dataset_revision,
        )

        if any(
            path == prefix or path.startswith(prefix + "/")
            for path in existing
        ):
            raise RuntimeError(
                "Release already exists and is immutable."
            )

        preflight = self.preflight(validation_percent)
        rows = preflight.pop("rows")

        if not preflight["ready"]:
            raise RuntimeError(
                "Release preflight is not ready. At least two "
                "approved items across at least two source groups, "
                "each with a canonical label, are required."
            )

        _, paths = self._tree()
        pathset = set(paths)

        split_by_id, validation_groups = (
            self._assign_group_splits(
                rows=rows,
                validation_percent=validation_percent,
                seed=seed,
            )
        )

        operations: list[CommitOperationAdd] = []
        manifest_rows: list[dict] = []
        train_count = 0
        val_count = 0

        for row in rows:
            split = split_by_id[row["id"]]

            if split == "train":
                train_count += 1
            else:
                val_count += 1

            image_bytes = self._download(
                row["image_path"]
            )

            label_bytes, annotation_source = (
                self._resolve_canonical_label(
                    row,
                    pathset,
                )
            )

            extension = Path(
                row["image_path"]
            ).suffix.lower()
            base = row["id"]

            image_destination = (
                f"{prefix}/images/{split}/"
                f"{base}{extension}"
            )
            label_destination = (
                f"{prefix}/labels/{split}/"
                f"{base}.txt"
            )

            operations.extend(
                [
                    CommitOperationAdd(
                        path_in_repo=image_destination,
                        path_or_fileobj=image_bytes,
                    ),
                    CommitOperationAdd(
                        path_in_repo=label_destination,
                        path_or_fileobj=label_bytes,
                    ),
                ]
            )

            manifest_rows.append(
                {
                    "item_id": row["id"],
                    "split": split,
                    "source_group": row["source_group"],
                    "source_image": row["image_path"],
                    "source_mask": row["mask_path"],
                    "source_label": row["label_path"],
                    "annotation_source": annotation_source,
                    "image_sha256": sha(image_bytes),
                    "label_sha256": sha(label_bytes),
                    "label_copied_without_regeneration": True,
                }
            )

        if not train_count or not val_count:
            raise RuntimeError(
                "Source-group split produced an empty training "
                "or validation partition."
            )

        train_groups = {
            row["source_group"]
            for row in manifest_rows
            if row["split"] == "train"
        }
        val_groups = {
            row["source_group"]
            for row in manifest_rows
            if row["split"] == "val"
        }

        overlap = train_groups & val_groups
        if overlap:
            raise RuntimeError(
                "Source-group leakage detected: "
                f"{sorted(overlap)}"
            )

        dataset_yaml = (
            "path: .\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            "  0: annotation\n"
        ).encode("utf-8")

        manifest = {
            "release_id": release_id,
            "created_utc": utc(),
            "dataset_repo": settings.dataset_repo,
            "source_revision": preflight[
                "dataset_revision"
            ],
            "validation_percent": validation_percent,
            "seed": seed,
            "note": note,
            "split_unit": "source_group",
            "canonical_label_policy": (
                "copy_ingestion_label_without_regeneration"
            ),
            "validation_source_groups": sorted(
                validation_groups
            ),
            "train_source_groups": sorted(train_groups),
            "source_group_overlap": [],
            "counts": {
                "total": len(rows),
                "train": train_count,
                "val": val_count,
                "source_groups": len(
                    train_groups | val_groups
                ),
                "train_source_groups": len(train_groups),
                "val_source_groups": len(val_groups),
            },
            "excluded": preflight["excluded"],
            "items": manifest_rows,
        }

        operations.extend(
            [
                CommitOperationAdd(
                    path_in_repo=(
                        f"{prefix}/dataset.yaml"
                    ),
                    path_or_fileobj=dataset_yaml,
                ),
                CommitOperationAdd(
                    path_in_repo=(
                        f"{prefix}/dataset_manifest.json"
                    ),
                    path_or_fileobj=json.dumps(
                        manifest,
                        indent=2,
                        sort_keys=True,
                    ).encode("utf-8"),
                ),
            ]
        )

        commit = self.api.create_commit(
            repo_id=settings.dataset_repo,
            repo_type="dataset",
            revision=settings.dataset_revision,
            operations=operations,
            commit_message=(
                f"dataset release: {release_id}"
            ),
        )

        return {
            "ok": True,
            "release_id": release_id,
            "commit_oid": commit.oid,
            "counts": manifest["counts"],
            "operation_count": len(operations),
        }
