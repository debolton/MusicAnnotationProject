import copy
import io
import json

import pytest
from PIL import Image

from app.yolo_library import router as yolo_router
from app.yolo_library.storage import AtomicBatchValidation, HFTrainingStore, item_id


def png(image):
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class MemoryTrainingStore(HFTrainingStore):
    def __init__(self, image_paths, pairs, records):
        self.inventory_data = {
            "revision": "revision-123",
            "images": image_paths,
            "pairs": pairs,
        }
        self.records_data = records
        self.operations = None
        self.api = self

    @property
    def records_path(self):
        return "records.json"

    def inventory(self, force=False):
        return self.inventory_data

    def records(self):
        return copy.deepcopy(self.records_data)

    def _validate_expected_revision(self, expected_revision):
        assert expected_revision == "revision-123"
        return "revision-123"

    def create_commit(self, **kwargs):
        self.operations = kwargs["operations"]

        class Commit:
            oid = "commit-123"
            commit_url = "https://example.invalid/commit-123"

        return Commit()


def page_store(records=None, protected=False):
    paths = ["dataset/images/candidates/tile-a.jpg", "dataset/images/candidates/tile-b.jpg"]
    sample_id = "page-123"
    pairs = {
        paths[0]: {
            "sample_id": sample_id,
            "source_group": "score-1",
            "manifest_path": "page-123/ingestion_manifest.json",
            "tile": {"x": 0, "y": 0, "width": 3, "height": 2},
        },
        paths[1]: {
            "sample_id": sample_id,
            "source_group": "score-1",
            "manifest_path": "page-123/ingestion_manifest.json",
            "tile": {"x": 2, "y": 0, "width": 3, "height": 2},
        },
    }
    if records is None:
        records = {"items": {}, "pages": {}}
    if protected:
        records = copy.deepcopy(records)
        records["items"] = {
            item_id(paths[0]): {"role": "independent", "status": "protected"},
        }
    return MemoryTrainingStore(paths, pairs, records), sample_id, paths


def test_page_listing_combines_tiles_and_requires_whole_page_review():
    store, sample_id, paths = page_store()
    store.records_data = {
        "items": {
            item_id(paths[0]): {"status": "approved"},
            item_id(paths[1]): {"status": "quarantined"},
        },
        "pages": {},
    }

    result = store.source_pages(limit=50, status_filter="all")

    assert result["total_pages"] == 1
    page = result["pages"][0]
    assert page["id"] == sample_id
    assert page["tile_count"] == 2
    assert page["preview_ready"] is True
    assert page["status"] == "needs_review"
    assert [tile["tile"]["x"] for tile in page["items"]] == [0, 2]


def test_whole_page_preview_composes_tile_images_and_masks(monkeypatch):
    store, sample_id, paths = page_store()
    image_a = Image.new("RGB", (3, 2), "black")
    image_b = Image.new("RGB", (3, 2), "black")
    mask_a = Image.new("L", (3, 2), 0)
    mask_b = Image.new("L", (3, 2), 0)
    mask_a.putpixel((0, 0), 255)
    mask_b.putpixel((0, 0), 255)
    files = {
        paths[0]: png(image_a),
        paths[1]: png(image_b),
        "mask-a.png": png(mask_a),
        "mask-b.png": png(mask_b),
    }
    page = store.source_page(sample_id)
    page["items"][0]["mask_path"] = "mask-a.png"
    page["items"][1]["mask_path"] = "mask-b.png"
    store.source_page = lambda page_id: page
    store.file_bytes = lambda path: files[path]
    monkeypatch.setattr(yolo_router, "store", lambda: store)

    response = yolo_router.source_page_preview(sample_id)

    with Image.open(io.BytesIO(response.body)) as preview:
        assert preview.size == (5, 2)
        assert preview.getpixel((0, 0))[0] > preview.getpixel((0, 0))[1]
        assert preview.getpixel((2, 0))[0] > preview.getpixel((2, 0))[1]
        assert preview.getpixel((1, 0)) == (0, 0, 0)
    assert response.headers["X-Page-Tiles"] == "2"


def test_incomplete_manifest_tile_set_cannot_be_reviewed():
    store, _, _ = page_store()
    store.inventory_data["expected_page_tiles"] = {"page-123": 3}

    page = store.source_pages(limit=50, status_filter="all")["pages"][0]

    assert page["tile_count"] == 2
    assert page["expected_tile_count"] == 3
    assert page["preview_ready"] is False

    with pytest.raises(AtomicBatchValidation, match="incomplete"):
        store.save_review_batch_atomic(
            approve_ids=[],
            quarantine_ids=[],
            approve_pages=["page-123"],
            quarantine_pages=[],
            corrected_masks=[],
            expected_revision="revision-123",
            note="Incomplete page",
            request_id="request-321",
        )


def test_tile_under_manifest_layout_without_page_provenance_is_not_reviewable():
    store = MemoryTrainingStore(
        ["page_objects/page-123/dataset/images/candidates/tile.jpg"],
        {},
        {"items": {}, "pages": {}},
    )

    page = store.source_pages(limit=50, status_filter="all")["pages"][0]

    assert page["provenance_missing"] is True
    assert page["preview_ready"] is False


def test_page_approval_reapproves_all_child_tiles_in_one_commit():
    store, sample_id, paths = page_store()
    store.records_data = {
        "items": {
            item_id(paths[0]): {"status": "quarantined"},
            item_id(paths[1]): {"status": "approved"},
        },
        "pages": {},
    }

    result = store.save_review_batch_atomic(
        approve_ids=[],
        quarantine_ids=[],
        approve_pages=[sample_id],
        quarantine_pages=[],
        corrected_masks=[],
        expected_revision="revision-123",
        note="Whole page reviewed",
        request_id="request-123",
    )

    saved = next(
        json.loads(operation.path_or_fileobj)
        for operation in store.operations
        if operation.path_in_repo == "records.json"
    )
    assert result["one_commit"] is True
    assert result["approved_pages"] == 1
    assert saved["pages"][sample_id]["status"] == "approved"
    assert all(saved["items"][item_id(path)]["status"] == "approved" for path in paths)


def test_page_review_refuses_protected_holdouts():
    store, sample_id, _ = page_store(protected=True)

    with pytest.raises(AtomicBatchValidation, match="Protected"):
        store.save_review_batch_atomic(
            approve_ids=[],
            quarantine_ids=[],
            approve_pages=[sample_id],
            quarantine_pages=[],
            corrected_masks=[],
            expected_revision="revision-123",
            note="Whole page reviewed",
            request_id="request-123",
        )


def test_tile_batch_api_cannot_change_protected_holdouts():
    store, _, paths = page_store(protected=True)

    with pytest.raises(AtomicBatchValidation, match="Protected"):
        store.save_review_batch_atomic(
            approve_ids=[item_id(paths[0])],
            quarantine_ids=[],
            approve_pages=[],
            quarantine_pages=[],
            corrected_masks=[],
            expected_revision="revision-123",
            note="Protected tile",
            request_id="request-789",
        )


def test_later_tile_decision_invalidates_the_page_review():
    store, sample_id, paths = page_store()
    store.records_data = {
        "items": {
            item_id(paths[0]): {"status": "approved"},
            item_id(paths[1]): {"status": "approved"},
        },
        "pages": {sample_id: {"status": "approved"}},
    }

    store.save_review_batch_atomic(
        approve_ids=[item_id(paths[0])],
        quarantine_ids=[],
        approve_pages=[],
        quarantine_pages=[],
        corrected_masks=[],
        expected_revision="revision-123",
        note="Tile was changed",
        request_id="request-456",
    )

    saved = next(
        json.loads(operation.path_or_fileobj)
        for operation in store.operations
        if operation.path_in_repo == "records.json"
    )
    assert saved["pages"][sample_id]["status"] == "needs_review"
