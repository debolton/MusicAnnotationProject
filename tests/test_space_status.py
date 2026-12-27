import asyncio
import io
import json
import urllib.error
import urllib.request

import pytest

from app import main


def test_lifespan_starts_and_stops_ingestion_worker(monkeypatch):
    calls = []

    class Worker:
        is_running = True

        def __init__(self, name):
            self.name = name

        def start(self):
            calls.append((self.name, 'start'))

        def stop(self, **kwargs):
            calls.append((self.name, 'stop'))

    for name in ('heavy_worker', 'service_executor', 'ingestion_worker'):
        monkeypatch.setattr(main, name, Worker(name))

    async def run():
        async with main.lifespan(main.app):
            assert ('ingestion_worker', 'start') in calls
            assert ('ingestion_worker', 'stop') not in calls

    asyncio.run(run())
    assert ('ingestion_worker', 'stop') in calls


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
