"""Dispatch and monitor the independent Space hardware controller."""

import hmac
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/system", tags=["system"])
_attempt_lock = threading.Lock()
_failed_attempts = []
_API = "https://api.github.com/repos/debolton/MusicAnnotationProject"
_WORKFLOW = "space-hardware.yml"


class HardwareRequest(BaseModel):
    hardware: Literal["cpu-basic", "t4-small"]
    password: str = Field(min_length=1, max_length=1024)


def _authorize(password: str) -> None:
    expected = os.getenv("HF_HARDWARE_OPERATOR_PASSWORD", "")
    if len(expected) < 24:
        raise HTTPException(503, "Hardware switching is not configured.")
    now = time.monotonic()
    with _attempt_lock:
        _failed_attempts[:] = [attempt for attempt in _failed_attempts if now - attempt < 300]
        if len(_failed_attempts) >= 5:
            raise HTTPException(429, "Too many failed attempts. Try again later.")
        if not hmac.compare_digest(password.encode("utf-8"), expected.encode("utf-8")):
            _failed_attempts.append(now)
            raise HTTPException(403, "Invalid operator password.")
        _failed_attempts.clear()


def _github(path: str, data: dict | None = None) -> dict:
    token = os.getenv("HF_HARDWARE_GITHUB_TOKEN", "").strip()
    if not token:
        raise HTTPException(503, "Hardware controller is not configured.")
    request = urllib.request.Request(
        _API + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2026-03-10",
            "User-Agent": "MART-hardware-controller",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        log.warning("Hardware controller API failed: %s", type(exc).__name__)
        raise HTTPException(502, "Controller request failed or its outcome is unknown. Check GitHub Actions.") from exc


@router.post("/space-hardware")
def request_space_hardware(body: HardwareRequest):
    _authorize(body.password)
    space_id = os.getenv("HF_SPACE_ID", "").strip()
    if len(space_id.split("/")) != 2 or not all(space_id.split("/")):
        raise HTTPException(503, "HF_SPACE_ID must be configured.")
    result = _github(
        f"/actions/workflows/{_WORKFLOW}/dispatches",
        {"ref": "main", "inputs": {"hardware": body.hardware, "space_id": space_id}, "return_run_details": True},
    )
    run_id = result.get("workflow_run_id")
    if not isinstance(run_id, int) or run_id < 1:
        raise HTTPException(502, "Controller dispatched but its run could not be tracked. Check GitHub Actions.")
    return {"run_id": run_id}


@router.get("/space-hardware/{run_id}")
def hardware_request_status(run_id: int):
    if run_id < 1:
        raise HTTPException(404, "Controller run not found.")
    run = _github(f"/actions/runs/{run_id}")
    if run.get("path", "").split("@", 1)[0] != f".github/workflows/{_WORKFLOW}":
        raise HTTPException(404, "Controller run not found.")
    rollback_verified = False
    if run.get("status") == "completed" and run.get("conclusion") != "success":
        jobs = _github(f"/actions/runs/{run_id}/jobs")
        rollback_verified = any(
            step.get("name") == "CPU rollback verified" and step.get("conclusion") == "success"
            for job in jobs.get("jobs", [])
            for step in job.get("steps", [])
        )
    return {
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "rollback_verified": rollback_verified,
        "url": f"https://github.com/debolton/MusicAnnotationProject/actions/runs/{run_id}",
    }
