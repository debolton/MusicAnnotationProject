from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from . import store
from .correction_pipeline import (
    A1_POLICY_ID,
    A5_N88_APPLY_TO_OPERATIONAL_OUTPUT,
    A5_N88_CHANNEL_ORDER,
    A5_N88_POLICY_ID,
    APP_VERSION,
    CORRECTION_CONTRACT,
    V78_POLICY_ID,
    write_png,
)
from .final_evidence_upload import commit_final_approval_evidence


FINAL_PACKAGE_FILES = (
    "annotated_page.png",
    "reviewed_authoritative_seed_mask.png",
    "a1_corrected.png",
    "a5_n88_corrected.png",
    "operational_corrected.png",
    "a5_n88_decision_overlay.png",
    "a5_n88_live_pixel_diagnostics.csv",
    "a5_n88_final_clean_diagnostics.csv",
    "a5_n88_diagnostic_export_manifest.json",
    "operational_correction_audit.json",
    "whole_page_review.json",
    "training_evidence_upload.json",
    "package_manifest.json",
)


def evidence_zip_path(sid: str) -> Path:
    return store.folder(sid) / "hf_04_5_training_and_audit.zip"


def create_packaging_router(
    queue_store,
    *,
    get_a1_operator,
    get_a5_n88_config,
    a5_n88_bundle_dir: Path,
):
    router = APIRouter()

    @router.post(
        "/api/session/{sid}/finish",
        name="finish_session",
    )
    def finish(sid: str, request: Request):
        page = queue_store.get_page(sid)
        if page["correction_review_status"] != "APPROVED":
            raise HTTPException(409, "Correction review is not approved")

        directory = store.folder(sid)
        session = store.load(sid)
        review_path = directory / "whole_page_review.json"
        if not review_path.is_file():
            raise HTTPException(409, "Whole-page review is missing")
        try:
            review = json.loads(review_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HTTPException(
                500,
                f"Whole-page review record is unreadable: {exc}",
            ) from exc

        required_approvals = {
            "status": "approved",
            "mask_status": "approved",
            "a1_status": "approved",
            "a5_n88_status": "approved",
        }
        failures = {
            key: review.get(key)
            for key, expected in required_approvals.items()
            if review.get(key) != expected
        }
        if failures:
            raise HTTPException(
                409,
                {"message": "Required approvals are incomplete", "failures": failures},
            )

        frozen_mask = directory / "reviewed_authoritative_seed_mask.png"
        if not frozen_mask.is_file():
            raise HTTPException(409, "Frozen authoritative mask is missing")
        # Do not overwrite the frozen mask from the mutable working mask.

        diagnostic_path = directory / "a5_n88_diagnostic_export_manifest.json"
        try:
            diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
            eligible_rows = int(diagnostic["eligible_rows"])
            final_clean_rows = int(diagnostic["final_clean_rows"])
        except Exception as exc:
            raise HTTPException(
                409,
                f"A5-N88 diagnostic export is unavailable: {exc}",
            ) from exc

        required_before_upload = [
            name
            for name in FINAL_PACKAGE_FILES
            if name not in {
                "training_evidence_upload.json",
                "package_manifest.json",
            }
        ]
        missing = [
            name
            for name in required_before_upload
            if not (directory / name).is_file()
        ]
        if missing:
            raise HTTPException(
                409,
                {"message": "Correction package is incomplete", "missing": missing},
            )

        a1_operator = get_a1_operator()
        a5_config = get_a5_n88_config()
        operational_stage = (
            "A5_N88"
            if A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
            else "NOTEBOOK87_A1"
        )
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "version": APP_VERSION,
            "correction_contract": CORRECTION_CONTRACT,
            "training_pair": [
                "annotated_page.png",
                "reviewed_authoritative_seed_mask.png",
            ],
            "raw_yolo_is_training_truth": False,
            "v78_policy_id": V78_POLICY_ID,
            "a1_policy_id": A1_POLICY_ID,
            "v89_operator_sha256": getattr(
                a1_operator,
                "v89_operator_sha256",
                None,
            ),
            "operational_output_policy_id": (
                A5_N88_POLICY_ID
                if A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
                else A1_POLICY_ID
            ),
            "operational_output_file": "operational_corrected.png",
            "operational_output_stage": operational_stage,
            "a5_n88_mode": True,
            "a5_n88_applied_to_operational_output": bool(
                A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
            ),
            "a5_n88_policy_id": getattr(
                a5_config,
                "a5_n88_policy_id",
                A5_N88_POLICY_ID,
            ),
            "a5_n88_bundle_id": (
                getattr(a5_config, "bundle_id", None)
                or a5_n88_bundle_dir.name
            ),
            "a5_n88_channel_order": A5_N88_CHANNEL_ORDER,
            "outside_authoritative_mask": "IMMUTABLE_OBSERVED",
            "clean_image_used_at_runtime": False,
            "files": [],
        }

        evidence_review = {
            "mask_status": review["mask_status"],
            "correction_status": review.get("a5_n88_status"),
            "a1_status": review.get("a1_status"),
            "a5_n88_status": review.get("a5_n88_status"),
            "failure_stage": review.get("a5_n88_failure_stage"),
            "failure_type": review.get("a5_n88_failure_type"),
            "notes": review.get("note", ""),
            "operational_output_stage": operational_stage,
            "a5_n88_applied_to_operational_output": bool(
                A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
            ),
        }
        training_evidence = commit_final_approval_evidence(
            directory=directory,
            sid=sid,
            review=evidence_review,
            package_manifest=manifest,
        )

        receipt = directory / "training_evidence_upload.json"
        if not receipt.is_file():
            raise HTTPException(
                500,
                "Evidence upload did not create training_evidence_upload.json",
            )
        manifest["training_evidence"] = training_evidence
        manifest["files"] = []
        for filename in FINAL_PACKAGE_FILES:
            if filename == "package_manifest.json":
                continue
            path = directory / filename
            if path.is_file():
                manifest["files"].append(
                    {"name": path.name, "bytes": path.stat().st_size}
                )

        manifest_path = directory / "package_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        missing_final = [
            name
            for name in FINAL_PACKAGE_FILES
            if not (directory / name).is_file()
        ]
        if missing_final:
            raise HTTPException(
                409,
                {"message": "Curated package is incomplete", "missing": missing_final},
            )

        output = evidence_zip_path(sid)
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for filename in FINAL_PACKAGE_FILES:
                archive.write(directory / filename, filename)

        if not output.is_file() or output.stat().st_size == 0:
            raise HTTPException(500, "Evidence ZIP was not created correctly")

        return {
            "ok": True,
            "package_created": True,
            "package_filename": output.name,
            "package_bytes": output.stat().st_size,
            "operational_output_stage": operational_stage,
            "training_evidence": training_evidence,
            "a5_n88_eligible_diagnostic_rows": eligible_rows,
            "a5_n88_final_clean_diagnostic_rows": final_clean_rows,
            "download_url": str(
                request.url_for("download_evidence_zip", sid=sid)
            ),
        }

    @router.get(
        "/api/session/{sid}/download.zip",
        name="download_evidence_zip",
    )
    def download_evidence_zip(sid: str):
        path = evidence_zip_path(sid)
        if not path.is_file():
            raise HTTPException(404, "Finish package has not been created")
        if path.stat().st_size == 0:
            raise HTTPException(500, "Evidence ZIP exists but is empty")
        return FileResponse(
            path=str(path),
            media_type="application/zip",
            filename=path.name,
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/api/session/{sid}/download")
    def download_evidence_zip_compatibility(sid: str):
        return download_evidence_zip(sid)

    return router
