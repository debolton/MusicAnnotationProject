import pytest
from fastapi import HTTPException

from app import space_hardware


@pytest.fixture(autouse=True)
def clear_attempts(monkeypatch):
    space_hardware._failed_attempts.clear()
    monkeypatch.setenv("HF_HARDWARE_OPERATOR_PASSWORD", "a" * 24)
    monkeypatch.setenv("HF_SPACE_ID", "owner/space")


def test_dispatch_requires_password_and_tracks_run(monkeypatch):
    calls = []
    monkeypatch.setattr(space_hardware, "_github", lambda path, data=None: calls.append((path, data)) or {"workflow_run_id": 123})
    with pytest.raises(HTTPException) as error:
        space_hardware.request_space_hardware(space_hardware.HardwareRequest(hardware="t4-small", password="wrong"))
    assert error.value.status_code == 403
    assert not calls
    result = space_hardware.request_space_hardware(space_hardware.HardwareRequest(hardware="t4-small", password="a" * 24))
    assert result == {"run_id": 123}
    assert calls[0][1]["inputs"] == {"hardware": "t4-small", "space_id": "owner/space"}


def test_failure_limit_and_unconfigured_password(monkeypatch):
    for _ in range(5):
        with pytest.raises(HTTPException) as error:
            space_hardware._authorize("wrong")
        assert error.value.status_code == 403
    with pytest.raises(HTTPException) as error:
        space_hardware._authorize("a" * 24)
    assert error.value.status_code == 429
    monkeypatch.delenv("HF_HARDWARE_OPERATOR_PASSWORD")
    with pytest.raises(HTTPException) as error:
        space_hardware._authorize("anything")
    assert error.value.status_code == 503


def test_only_controller_runs_are_reported(monkeypatch):
    monkeypatch.setattr(space_hardware, "_github", lambda path: {"path": ".github/workflows/other.yml", "status": "completed"})
    with pytest.raises(HTTPException) as error:
        space_hardware.hardware_request_status(123)
    assert error.value.status_code == 404
