import asyncio
import io
import json
import urllib.error
import urllib.request

import pytest

from app import main


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_space_status_reports_application_device(monkeypatch, device):
    monkeypatch.setattr(main, "get_device", lambda: device)
    monkeypatch.setenv("HF_SPACE_ID", "owner/space")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(json.dumps({"stage": "RUNNING"}).encode()),
    )

    result = asyncio.run(main.mart_space_status())

    assert result["stage"] == "RUNNING"
    assert result["device"] == device


def test_space_status_preserves_device_when_hf_is_unavailable(monkeypatch):
    monkeypatch.setattr(main, "get_device", lambda: "cuda")
    monkeypatch.setenv("HF_SPACE_ID", "owner/space")

    def fail(*args, **kwargs):
        raise urllib.error.HTTPError("url", 429, "rate limited", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    result = asyncio.run(main.mart_space_status())

    assert result["stage"] == "UNKNOWN"
    assert result["device"] == "cuda"
    assert result["http_status"] == 429
