from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from .correction_pipeline import (
    A1_POLICY_ID,
    A5_N88_APPLY_TO_OPERATIONAL_OUTPUT,
    A5_N88_POLICY_ID,
    APP_VERSION,
    CORRECTION_CONTRACT,
    V78_POLICY_ID,
)


def create_health_router(
    *,
    get_device,
    get_a1_operator,
    get_a5_n88_config,
    a5_n88_bundle_dir: Path,
    startup_evidence_dir: Path,
):
    router = APIRouter()

    @router.get("/health")
    def health():
        a1_operator = get_a1_operator()
        a5_config = get_a5_n88_config()
        return {
            "ok": True,
            "version": APP_VERSION,
            "correction_contract": CORRECTION_CONTRACT,
            "device": get_device(),
            "v78_policy_id": V78_POLICY_ID,
            "telea_operational": True,
            "telea_role": (
                "Frozen V7.8 AMBIGUOUS route before Notebook 87 A1 restoration"
            ),
            "a1_policy_id": getattr(
                a1_operator,
                "a1_policy_id",
                A1_POLICY_ID,
            ),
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
            "operational_output_stage": (
                "A5_N88"
                if A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
                else "NOTEBOOK87_A1"
            ),
            "a5_n88_mode": True,
            "a5_n88_applied_to_operational_output": bool(
                A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
            ),
            "a5_n88_policy_id": getattr(
                a5_config,
                "a5_n88_policy_id",
                A5_N88_POLICY_ID,
            ),
            "bundle_id": (
                getattr(a5_config, "bundle_id", None)
                or a5_n88_bundle_dir.name
            ),
            "a5_n88_clean_action": "REPLACE_WITH_LOCAL_PAPER_ESTIMATE",
            "a5_n88_non_clean_fallback": "Notebook87 A1",
        }

    @router.get("/startup-evidence")
    def download_startup_evidence():
        root = startup_evidence_dir
        required = [
            root / "startup_verdict.json",
            root / "ardross_a5_replay" / "replay_result.json",
            root / "v78_routing_equivalence" / "replay_result.json",
            root / "v78_routing_equivalence" / "summary.json",
            root / "v78_routing_equivalence" / "channel_comparison.csv",
            root / "runtime_software_identities.json",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise HTTPException(
                status_code=503,
                detail={
                    "message": "Startup commissioning evidence incomplete",
                    "missing": missing,
                },
            )
        try:
            verdict = json.loads(required[0].read_text(encoding="utf-8"))
        except Exception as exc:
            raise HTTPException(
                503,
                f"Startup commissioning verdict is unreadable: {exc}",
            ) from exc
        if verdict.get("passed") is not True:
            raise HTTPException(
                503,
                "Startup commissioning verdict is not PASS",
            )

        temp_dir = Path(tempfile.mkdtemp(prefix="music_startup_evidence_"))
        zip_base = temp_dir / "hf_04_5_startup_evidence"
        zip_path = Path(
            shutil.make_archive(str(zip_base), "zip", root_dir=root)
        )
        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename="hf_04_5_startup_evidence.zip",
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/startup-evidence-status")
    def startup_evidence_status():
        root = startup_evidence_dir
        return {
            "root": str(root.resolve()),
            "root_exists": root.exists(),
            "files": (
                sorted(
                    str(path.relative_to(root))
                    for path in root.rglob("*")
                    if path.is_file()
                )
                if root.exists()
                else []
            ),
        }

    return router
