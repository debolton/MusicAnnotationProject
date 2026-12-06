from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from . import store
from .clean_pdf import build_clean_pdf, clean_pdf_filename
from .correction_pipeline import (
    A1_POLICY_ID,
    A5_N88_APPLY_TO_OPERATIONAL_OUTPUT,
    A5_N88_CHANNEL_ORDER,
    A5_N88_POLICY_ID,
    APP_VERSION,
    CORRECTION_CONTRACT,
    V78_POLICY_ID,
)
from .final_evidence_upload import commit_final_approval_evidence


_OUTPUT_CONFIG = {}


REQUIRED_APPROVAL_EVIDENCE = (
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
)


def _operational_stage() -> str:
    return "A5_N88" if A5_N88_APPLY_TO_OPERATIONAL_OUTPUT else "NOTEBOOK87_A1"


def _batch_output_path(queue_store, batch_id: str) -> Path:
    batch = queue_store.get_batch(batch_id)
    pages = batch.get("pages") or []
    if not pages:
        raise RuntimeError(f"Batch has no pages: {batch_id}")
    return store.folder(pages[0]["page_id"]) / clean_pdf_filename(batch["source_filename"])


def _approval_manifest(*, get_a1_operator, get_a5_n88_config, a5_n88_bundle_dir: Path) -> dict:
    a1_operator = get_a1_operator()
    a5_config = get_a5_n88_config()
    operational_stage = _operational_stage()
    return {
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
        "v89_operator_sha256": getattr(a1_operator, "v89_operator_sha256", None),
        "operational_output_policy_id": (
            A5_N88_POLICY_ID if A5_N88_APPLY_TO_OPERATIONAL_OUTPUT else A1_POLICY_ID
        ),
        "operational_output_file": "operational_corrected.png",
        "operational_output_stage": operational_stage,
        "a5_n88_mode": True,
        "a5_n88_applied_to_operational_output": bool(A5_N88_APPLY_TO_OPERATIONAL_OUTPUT),
        "a5_n88_policy_id": getattr(a5_config, "a5_n88_policy_id", A5_N88_POLICY_ID),
        "a5_n88_bundle_id": getattr(a5_config, "bundle_id", None) or Path(a5_n88_bundle_dir).name,
        "a5_n88_channel_order": A5_N88_CHANNEL_ORDER,
        "outside_authoritative_mask": "IMMUTABLE_OBSERVED",
        "clean_image_used_at_runtime": False,
    }


def finalise_approved_page(
    *,
    queue_store,
    sid: str,
    get_a1_operator,
    get_a5_n88_config,
    a5_n88_bundle_dir: Path | None = None,
) -> dict:
    """Commit approved evidence and create a PDF only when the batch is complete."""
    get_a1_operator = get_a1_operator or _OUTPUT_CONFIG.get("get_a1_operator")
    get_a5_n88_config = get_a5_n88_config or _OUTPUT_CONFIG.get("get_a5_n88_config")
    a5_n88_bundle_dir = a5_n88_bundle_dir or _OUTPUT_CONFIG.get("a5_n88_bundle_dir")
    if get_a1_operator is None or get_a5_n88_config is None or a5_n88_bundle_dir is None:
        raise RuntimeError("Approval output dependencies have not been configured.")
    page = queue_store.get_page(sid)
    if page["correction_review_status"] != "APPROVED":
        raise RuntimeError("Correction review is not approved.")
    directory = store.folder(sid)
    missing = [name for name in REQUIRED_APPROVAL_EVIDENCE if not (directory / name).is_file()]
    if missing:
        raise RuntimeError(f"Approved correction evidence is incomplete: {missing}")
    review = json.loads((directory / "whole_page_review.json").read_text(encoding="utf-8"))
    manifest = _approval_manifest(
        get_a1_operator=get_a1_operator,
        get_a5_n88_config=get_a5_n88_config,
        a5_n88_bundle_dir=a5_n88_bundle_dir,
    )
    evidence_review = {
        "mask_status": review["mask_status"],
        "correction_status": review.get("a5_n88_status"),
        "a1_status": review.get("a1_status"),
        "a5_n88_status": review.get("a5_n88_status"),
        "failure_stage": review.get("a5_n88_failure_stage"),
        "failure_type": review.get("a5_n88_failure_type"),
        "notes": review.get("note", ""),
        "operational_output_stage": _operational_stage(),
        "a5_n88_applied_to_operational_output": bool(A5_N88_APPLY_TO_OPERATIONAL_OUTPUT),
    }
    receipt = commit_final_approval_evidence(
        directory=directory,
        sid=sid,
        review=evidence_review,
        approval_manifest=manifest,
    )
    manifest["training_evidence"] = receipt
    manifest["files"] = [
        {"name": path.name, "bytes": path.stat().st_size}
        for path in sorted(directory.iterdir()) if path.is_file()
    ]
    (directory / "approval_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    batch = queue_store.get_batch(page["batch_id"])
    pages = batch.get("pages") or []
    approved = [p for p in pages if p["correction_review_status"] == "APPROVED"]
    remaining = [p for p in pages if p["correction_review_status"] != "APPROVED"]
    next_page = next((p for p in pages if p["page_index"] > page["page_index"]), None)
    result = {
        "evidence_committed": bool(receipt.get("stored")),
        "training_evidence": receipt,
        "batch_id": page["batch_id"],
        "page_index": page["page_index"],
        "page_count": len(pages),
        "approved_page_count": len(approved),
        "batch_complete": not remaining,
        "next_page": next_page,
        "next_page_url": (
            f"/api/batch/{page['batch_id']}/next-mask?after_index={page['page_index']}"
            if remaining else None
        ),
        "pdf_url": None,
        "pdf_filename": None,
    }
    if not remaining:
        image_paths = [
            store.folder(p["page_id"]) / "operational_corrected.png"
            for p in sorted(pages, key=lambda item: item["page_index"])
        ]
        output = _batch_output_path(queue_store, page["batch_id"])
        build_clean_pdf(image_paths, output)
        queue_store.update_batch(page["batch_id"], status="COMPLETE")
        result.update({
            "pdf_url": f"/api/batch/{page['batch_id']}/clean.pdf",
            "pdf_filename": output.name,
            "pdf_bytes": output.stat().st_size,
        })
    return result


def create_packaging_router(
    queue_store,
    *,
    get_a1_operator,
    get_a5_n88_config,
    a5_n88_bundle_dir: Path,
):
    """Compatibility-named router. ZIP packaging has been removed."""
    _OUTPUT_CONFIG.update({
        "get_a1_operator": get_a1_operator,
        "get_a5_n88_config": get_a5_n88_config,
        "a5_n88_bundle_dir": a5_n88_bundle_dir,
    })
    router = APIRouter()

    @router.get("/api/batch/{batch_id}/clean.pdf", name="download_clean_pdf")
    def download_clean_pdf(batch_id: str):
        try:
            path = _batch_output_path(queue_store, batch_id)
        except KeyError as exc:
            raise HTTPException(404, f"Unknown batch: {batch_id}") from exc
        if not path.is_file():
            raise HTTPException(404, "The batch CLEAN PDF is not ready.")
        return FileResponse(
            path=str(path),
            media_type="application/pdf",
            filename=path.name,
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/api/session/{sid}/finish", name="finish_session")
    def finish_compatibility(sid: str):
        """Compatibility endpoint: finalisation now occurs during approval."""
        try:
            page = queue_store.get_page(sid)
            batch_id = page["batch_id"]
            path = _batch_output_path(queue_store, batch_id)
        except KeyError as exc:
            raise HTTPException(404, f"Unknown session: {sid}") from exc
        if not path.is_file():
            raise HTTPException(409, "Approve every page before downloading the CLEAN PDF.")
        return {
            "ok": True,
            "batch_complete": True,
            "pdf_filename": path.name,
            "pdf_bytes": path.stat().st_size,
            "pdf_url": f"/api/batch/{batch_id}/clean.pdf",
        }

    @router.get("/api/batches/recent-clean")
    def recent_clean_files(limit: int = 10):
        limit = max(1, min(limit, 50))
        files = []

        for summary in queue_store.list_batches(active_only=False):
            if summary.get("status") != "COMPLETE":
                continue

            batch_id = summary["batch_id"]

            try:
                batch = queue_store.get_batch(batch_id)
                path = _batch_output_path(queue_store, batch_id)
            except (KeyError, RuntimeError):
                continue

            if not path.is_file():
                continue

            files.append({
                "batch_id": batch_id,
                "filename": path.name,
                "source_filename": batch.get("source_filename"),
                "created_utc": batch.get("created_utc"),
                "page_count": batch.get("page_count", 0),
                "download_url": f"/api/batch/{batch_id}/clean.pdf",
            })

            if len(files) >= limit:
                break

        return {"files": files}

    return router
