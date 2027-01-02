import base64
import io

import pytest
from PIL import Image
from pydantic import ValidationError

from app.yolo_library import router as yolo_router
from app.yolo_library.models import AtomicReviewBatch


def png(image):
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def encoded_png(image):
    return base64.b64encode(png(image)).decode("ascii")


@pytest.mark.parametrize("view", ["image", "mask"])
def test_whole_page_preview_returns_requested_composed_raster(view, monkeypatch):
    image_a = Image.new("RGB", (3, 2), "black")
    image_b = Image.new("RGB", (3, 2), "blue")
    mask_a = Image.new("L", (3, 2), 0)
    mask_b = Image.new("L", (3, 2), 0)
    mask_a.putpixel((2, 0), 255)
    mask_b.putpixel((1, 0), 255)
    files = {
        "images/a.png": png(image_a),
        "images/b.png": png(image_b),
        "masks/a.png": png(mask_a),
        "masks/b.png": png(mask_b),
    }
    page = {
        "preview_ready": True,
        "items": [
            {
                "image_path": "images/a.png",
                "mask_path": "masks/a.png",
                "tile": {"x": 0, "y": 0, "width": 3, "height": 2},
            },
            {
                "image_path": "images/b.png",
                "mask_path": "masks/b.png",
                "tile": {"x": 2, "y": 0, "width": 3, "height": 2},
            },
        ],
    }

    class Store:
        def source_page(self, page_id):
            assert page_id == "page-123"
            return page

        def file_bytes(self, path):
            return files[path]

    monkeypatch.setattr(yolo_router, "store", lambda: Store())

    response = yolo_router.source_page_preview("page-123", view=view)

    with Image.open(io.BytesIO(response.body)) as composed:
        assert composed.size == (5, 2)
        if view == "image":
            assert composed.getpixel((0, 0)) == (0, 0, 0)
            assert composed.getpixel((4, 0)) == (0, 0, 255)
            assert "X-Mask-Source" not in response.headers
        else:
            assert composed.getpixel((2, 0)) == 255
            assert composed.getpixel((3, 0)) == 255
            assert composed.getpixel((4, 0)) == 0
            assert response.headers["X-Mask-Source"] == "page_mask"


def corrected_page(page_id="page-123"):
    return {
        "page_id": page_id,
        "mask_png_base64": "a" * 20,
        "reason": "Corrected whole-page boundary",
        "note": "Reviewed against source",
    }


def batch_payload(**overrides):
    payload = {"request_id": "request-123"}
    payload.update(overrides)
    return payload


def test_atomic_review_batch_accepts_corrected_pages():
    batch = AtomicReviewBatch(
        **batch_payload(corrected_pages=[corrected_page()])
    )

    assert batch.corrected_pages[0].page_id == "page-123"


@pytest.mark.parametrize(
    "overrides, message",
    [
        (
            {"corrected_pages": [corrected_page(), corrected_page()]},
            "corrected once",
        ),
        (
            {
                "corrected_pages": [corrected_page()],
                "approve_pages": ["page-123"],
            },
            "also be approved",
        ),
        (
            {
                "corrected_pages": [corrected_page()],
                "quarantine_pages": ["page-123"],
            },
            "also be approved or quarantined",
        ),
    ],
)
def test_atomic_review_batch_rejects_corrected_page_conflicts(overrides, message):
    with pytest.raises(ValidationError, match=message):
        AtomicReviewBatch(**batch_payload(**overrides))


def test_atomic_review_batch_counts_corrected_pages_toward_limit():
    corrected = [corrected_page(f"page-{index}") for index in range(100)]
    tile_ids = [f"tile-id-{index:04d}" for index in range(401)]

    with pytest.raises(ValidationError, match="at most 500"):
        AtomicReviewBatch(
            **batch_payload(approve_ids=tile_ids, corrected_pages=corrected)
        )


def test_save_forwards_corrected_pages_only_when_present(monkeypatch):
    calls = []

    class Store:
        def save_review_batch_atomic(self, **kwargs):
            calls.append(kwargs)
            return {"one_commit": True, "commit_oid": "commit-123"}

    monkeypatch.setattr(yolo_router, "store", lambda: Store())
    page = corrected_page()

    result = yolo_router.save_atomic_batch(
        AtomicReviewBatch(**batch_payload(corrected_pages=[page]))
    )
    yolo_router.save_atomic_batch(
        AtomicReviewBatch(**batch_payload(approve_ids=["tile-id-123"]))
    )

    assert result["one_commit"] is True
    assert calls[0]["corrected_pages"] == [page]
    assert "corrected_pages" not in calls[1]
