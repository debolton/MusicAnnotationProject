import asyncio
import threading

import numpy as np

from app import mask_review_api
from app.workers import ServiceExecutor


def test_mask_stroke_rasterization_and_persistence_use_service_executor(
    monkeypatch,
    tmp_path,
):
    page = {"mask_review_status": "READY"}
    audit = {
        "revision": 0,
        "operation_sequence": 0,
        "events": [],
    }
    session = {
        "gray": np.zeros((8, 8), dtype=np.uint8),
        "working": np.zeros((8, 8), dtype=np.uint8),
    }
    service_threads = []

    class QueueStore:
        def get_page(self, sid):
            return page

        def obsolete_correction_jobs(self, sid, keep_revision):
            pass

        def update_page(self, sid, **updates):
            page.update(updates)

    monkeypatch.setattr(
        mask_review_api.store,
        "load",
        lambda sid: {
            "gray": session["gray"],
            "working": session["working"].copy(),
        },
    )
    monkeypatch.setattr(
        mask_review_api.store,
        "folder",
        lambda sid: tmp_path,
    )
    monkeypatch.setattr(
        mask_review_api.store,
        "audit",
        lambda sid: audit,
    )
    monkeypatch.setattr(
        mask_review_api.store,
        "put_audit",
        lambda sid, value: audit.update(value),
    )

    def save(sid, value):
        service_threads.append(threading.current_thread().name)
        session["working"] = value["working"].copy()

    monkeypatch.setattr(mask_review_api.store, "save", save)

    apply_stroke = mask_review_api._apply_stroke

    def track_apply_stroke(working, stroke_data):
        service_threads.append(threading.current_thread().name)
        return apply_stroke(working, stroke_data)

    monkeypatch.setattr(
        mask_review_api,
        "_apply_stroke",
        track_apply_stroke,
    )

    (tmp_path / "mask_revision_002.png").write_bytes(b"obsolete")
    service_executor = ServiceExecutor()
    service_executor.start()

    try:
        router = mask_review_api.create_mask_review_router(
            QueueStore(),
            service_executor=service_executor,
        )
        stroke = next(
            route.endpoint
            for route in router.routes
            if route.path == "/api/session/{sid}/stroke"
        )
        result = asyncio.run(
            stroke(
                "session",
                mask_review_api.Stroke(
                    mode="add",
                    brush=2,
                    points=[(1, 1), (6, 1)],
                    view_width=8,
                    view_height=8,
                ),
            )
        )
    finally:
        service_executor.stop()

    assert result["revision"] == 1
    assert session["working"][1].any()
    assert (tmp_path / "mask_revision_001.png").is_file()
    assert not (tmp_path / "mask_revision_002.png").exists()
    assert audit["revision"] == 1
    assert page["mask_review_status"] == "IN_PROGRESS"
    assert len(service_threads) == 2
    assert all(name.startswith("service-executor") for name in service_threads)
