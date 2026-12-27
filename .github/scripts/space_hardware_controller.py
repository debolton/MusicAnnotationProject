"""Run outside the Space so a restart cannot interrupt verification."""

import json
import os
import sys
import time
import urllib.request
from urllib.parse import quote


class ControllerFailure(Exception):
    def __init__(self, rollback_verified=False):
        self.rollback_verified = rollback_verified


def request(url, token, data=None):
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json", "User-Agent": "MART-controller"},
    )
    with urllib.request.urlopen(req, timeout=15) as response:
        return json.load(response)


def change_and_verify(base, token, target, timeout):
    payload = {"flavor": target}
    if target == "t4-small":
        payload["sleepTimeSeconds"] = 900
    request(base + "/hardware", token, payload)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            runtime = request(base + "/runtime", token)
        except (OSError, ValueError):
            time.sleep(10)
            continue
        hardware = runtime.get("hardware") or {}
        if (runtime.get("stage") == "RUNNING" and hardware.get("current") == target
                and hardware.get("requested") == target
                and (target != "t4-small" or runtime.get("gcTimeout") == 900)):
            print("Verified", target, "running" + (" with 900-second sleep." if target == "t4-small" else "."))
            return
        time.sleep(10)
    raise RuntimeError("Timed out waiting for the requested hardware and sleep setting.")


def run(space_id, token, target, timeout=480):
    base = "https://huggingface.co/api/spaces/" + quote(space_id, safe="/")
    try:
        change_and_verify(base, token, target, timeout)
    except Exception as exc:
        rollback_verified = False
        if target == "t4-small":
            print("GPU change could not be verified; requesting CPU Basic rollback.", file=sys.stderr)
            try:
                change_and_verify(base, token, "cpu-basic", 180)
                print("CPU rollback verified.", file=sys.stderr)
                rollback_verified = True
            except Exception:
                print("CPU rollback failed or its outcome is unknown; check HF Space settings immediately.", file=sys.stderr)
        raise ControllerFailure(rollback_verified) from exc


if __name__ == "__main__":
    space_id = os.environ.get("HF_SPACE_ID", "").strip()
    token = os.environ.get("HF_TOKEN", "").strip()
    target = os.environ.get("REQUESTED_HARDWARE", "")
    if (not token or len(space_id.split("/")) != 2 or not all(space_id.split("/"))
            or space_id != os.environ.get("REQUESTED_SPACE_ID")
            or target not in ("cpu-basic", "t4-small")):
        sys.exit("Controller configuration or request is invalid.")
    try:
        run(space_id, token, target)
    except ControllerFailure as exc:
        output = os.environ.get("GITHUB_OUTPUT")
        if output and exc.rollback_verified:
            with open(output, "a", encoding="utf-8") as file:
                file.write("rollback_verified=true\n")
        sys.exit("Hardware change failed. Check HF Space settings.")
