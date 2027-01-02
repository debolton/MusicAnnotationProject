import base64
import copy
import io
import json
from types import SimpleNamespace

import pytest
import cv2
import numpy as np
from PIL import Image

from app.yolo_library import router as yolo_router
from app.yolo_library.storage import AtomicBatchValidation, HFTrainingStore, item_id
from app.dataset_ingestion.config import settings as ingestion_settings
from app.release_trainer.release_builder import ReleaseBuilder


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


def test_whole_page_approval_generates_tiles_from_the_reviewed_mask():
    sample_id = "a" * 64
    image_path = f"page_objects/{sample_id}/dataset/images/whole_pages/candidates/{sample_id}.jpg"
    mask_path = f"page_objects/{sample_id}/dataset/masks/whole_pages/candidates/{sample_id}_mask.png"
    page_image = Image.new("RGB", (800, 700), "white")
    page_mask = Image.new("L", page_image.size, 0)
    for x in range(100, 120):
        for y in range(100, 120):
            page_mask.putpixel((x, y), 255)
    files = {image_path: png(page_image), mask_path: png(page_mask)}

    class WholePageStore(HFTrainingStore):
        def __init__(self):
            self.inventory_data = {
                "revision": "revision-123",
                "images": [image_path],
                "pairs": {
                    image_path: {
                        "sample_id": sample_id,
                        "source_group": "score-1",
                        "manifest_path": f"page_objects/{sample_id}/ingestion_manifest.json",
                        "mask_path": mask_path,
                        "tile": {"x": 0, "y": 0, "width": 800, "height": 700},
                    },
                },
            }
            self.records_data = {"items": {}, "pages": {}}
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

        def file_bytes(self, path):
            return files[path]

        def create_commit(self, **kwargs):
            self.operations = kwargs["operations"]

            class Commit:
                oid = "commit-tiles"
                commit_url = "https://example.invalid/commit-tiles"

            return Commit()

    store = WholePageStore()
    result = store.save_review_batch_atomic(
        approve_ids=[],
        quarantine_ids=[],
        approve_pages=[sample_id],
        quarantine_pages=[],
        corrected_masks=[],
        expected_revision="revision-123",
        note="Whole page approved",
        request_id="request-whole-page",
    )

    saved = json.loads(next(
        operation.path_or_fileobj
        for operation in store.operations
        if operation.path_in_repo == "records.json"
    ))
    image_tiles = [
        operation.path_in_repo for operation in store.operations
        if "/images/tiles/candidates/" in operation.path_in_repo
    ]
    label_tiles = [
        operation.path_in_repo for operation in store.operations
        if "/labels/tiles/candidates/" in operation.path_in_repo
    ]
    assert result["tiled_pages"] == 1
    assert result["training_tiles"] == 4
    assert len(image_tiles) == len(label_tiles) == 4
    assert all(saved["items"][item_id(path)]["status"] == "approved" for path in image_tiles)
    assert all(saved["items"][item_id(path)]["source_group"] == "score-1" for path in image_tiles)
    assert saved["pages"][sample_id]["training_tile_count"] == 4
    assert HFTrainingStore._is_training_image(image_path)
    assert not HFTrainingStore._is_training_image(image_tiles[0])


def test_release_builder_uses_approved_tiles_not_whole_page_source_images():
    whole_page = "page_objects/page-1/dataset/images/whole_pages/candidates/page.jpg"
    approved_tile = "page_objects/page-1/dataset/images/tiles/candidates/page_y0000_x0000.jpg"

    assert not ReleaseBuilder._valid_image(whole_page)
    assert ReleaseBuilder._valid_image(approved_tile)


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


@pytest.mark.parametrize("manifest,count,ready", [
    (None, 1, True),
    (None, 2, False),
    (None, None, False),
    ({"items": [{"paths": {"image": "IMAGE"}}]}, None, True),
    ({"items": [{"paths": {"image": "IMAGE"}, "tile": {"x": 0, "y": 12}}]}, None, True),
])
def test_inventory_recovers_content_addressed_tile_provenance(manifest, count, ready):
    sample_id = "a" * 64
    image_path = f"page_objects/{sample_id}/dataset/images/candidates/{sample_id}_y0012_x0000.jpg"
    manifest_path = f"page_objects/{sample_id}/ingestion_manifest.json"
    store = MemoryTrainingStore([], {}, {"items": {}, "pages": {}})
    paths = [image_path]
    if manifest is not None:
        paths.append(manifest_path)
        manifest = json.loads(json.dumps(manifest).replace("IMAGE", image_path))
    if count is not None:
        paths.append(ingestion_settings.ledger_path)
    store._download_bytes = lambda path, revision: json.dumps(
        {"objects": {sample_id: {"tiles": count, "source_group": "score-1"}}}
        if path == ingestion_settings.ledger_path else manifest
    ).encode()
    store.list_repo_tree = lambda **kwargs: [SimpleNamespace(path=path) for path in paths]

    store.inventory_data = store._build_inventory("revision-123")
    page = store.source_pages(limit=50)["pages"][0]

    assert page["id"] == sample_id
    assert page["preview_ready"] is ready
    assert page["items"][0]["tile"] == {"x": 0, "y": 12}
    if count is not None:
        assert page["source_group"] == "score-1"


def test_filename_recovery_does_not_guess_arbitrary_tile_names():
    assert HFTrainingStore._filename_provenance("dataset/images/candidates/score_y0000_x0000.jpg") == {}
    sample_id = "a" * 64
    assert HFTrainingStore._filename_provenance(
        f"page_objects/{'b' * 64}/dataset/images/candidates/{sample_id}_y0000_x0000.jpg"
    ) == {}


def test_manifest_coordinates_take_precedence_over_filename_recovery():
    sample_id = "a" * 64
    path = f"page_objects/{sample_id}/dataset/images/candidates/{sample_id}_y0000_x0000.jpg"
    store = MemoryTrainingStore([], {}, {})
    store._download_bytes = lambda *args: json.dumps({
        "sample_id": sample_id, "items": [{"image_path": path, "x": 7, "y": 8}],
    }).encode()
    provenance, failures = store._manifest_provenance(["manifest"], "revision-123")
    assert not failures
    assert provenance[path]["tile"] == {"x": 7, "y": 8}


def test_single_tile_with_sample_id_but_no_coordinates_is_not_reviewable():
    store, _, paths = page_store()
    store.inventory_data["images"] = paths[:1]
    store.inventory_data["pairs"][paths[0]]["tile"] = {}
    assert store.source_pages(limit=50)["pages"][0]["preview_ready"] is False


def correct_page(store, sample_id, mask):
    return store.save_review_batch_atomic(
        approve_ids=[], quarantine_ids=[], approve_pages=[], quarantine_pages=[],
        corrected_masks=[], corrected_pages=[{
            "page_id": sample_id,
            "mask_png_base64": base64.b64encode(png(mask)).decode(),
            "reason": "Page mask corrected", "note": "Brush correction",
        }],
        expected_revision="revision-123", note="Page correction", request_id="request-987",
    )


def test_page_correction_crops_overlaps_and_approves_all_tiles_in_one_commit():
    store, sample_id, paths = page_store()
    store.file_bytes = lambda path: png(Image.new("RGB", (3, 2), "white"))
    mask = Image.new("L", (5, 2), 0)
    mask.putpixel((2, 0), 255)

    result = correct_page(store, sample_id, mask)

    saved = next(json.loads(op.path_or_fileobj) for op in store.operations
                 if op.path_in_repo == "records.json")
    masks = [op for op in store.operations if op.path_in_repo.endswith(".png")]
    assert result["one_commit"] is True
    assert result["corrected_pages"] == 1
    assert saved["pages"][sample_id]["status"] == "approved"
    assert len(masks) == 2
    for op, x in zip(masks, (2, 0)):
        with Image.open(io.BytesIO(op.path_or_fileobj)) as tile_mask:
            assert tile_mask.size == (3, 2)
            assert tile_mask.getpixel((x, 0)) == 255
            assert tile_mask.histogram()[255] == 1
    assert all(saved["items"][item_id(path)]["status"] == "approved" for path in paths)


@pytest.mark.parametrize("failure", ["protected", "incomplete", "dimensions", "conflict"])
def test_invalid_page_correction_does_not_commit(failure):
    store, sample_id, paths = page_store(protected=failure == "protected")
    store.file_bytes = lambda path: png(Image.new("RGB", (3, 2), "white"))
    if failure == "incomplete":
        store.inventory_data["expected_page_tiles"] = {sample_id: 3}
    if failure == "conflict":
        store.inventory_data["pairs"][paths[0]]["tile"]["width"] = 4
    mask = Image.new("L", (4 if failure == "dimensions" else 5, 2), 0)

    with pytest.raises(AtomicBatchValidation):
        correct_page(store, sample_id, mask)
    assert store.operations is None


def test_page_correction_conflicts_with_a_child_tile_decision():
    store, sample_id, paths = page_store()
    with pytest.raises(AtomicBatchValidation, match="conflicts"):
        store.save_review_batch_atomic(
            approve_ids=[item_id(paths[0])], quarantine_ids=[],
            approve_pages=[], quarantine_pages=[], corrected_masks=[],
            corrected_pages=[{"page_id": sample_id, "mask_png_base64": "unused"}],
            expected_revision="revision-123", note="", request_id="request-789",
        )
    assert store.operations is None


@pytest.mark.parametrize("erase", [False, True])
def test_page_correction_updates_labels_consumed_by_training_releases(erase):
    store, sample_id, paths = page_store()
    for x, path in zip((0, 4), paths):
        store.inventory_data["pairs"][path]["tile"] = {
            "x": x, "y": 0, "width": 8, "height": 8,
        }
    store.file_bytes = lambda path: png(Image.new("RGB", (8, 8), "white"))
    mask = Image.new("L", (12, 8), 0)
    if not erase:
        mask.paste(255, (4, 1, 8, 7))

    correct_page(store, sample_id, mask)

    saved = next(json.loads(op.path_or_fileobj) for op in store.operations
                 if op.path_in_repo == "records.json")
    files = {op.path_in_repo: op.path_or_fileobj for op in store.operations}
    builder = ReleaseBuilder.__new__(ReleaseBuilder)
    builder._download = lambda path: files[path]
    for path in paths:
        record = saved["items"][item_id(path)]
        assert "/corrected_labels/" in record["label_path"]
        label, _ = builder._resolve_canonical_label(record, set(files))
        assert bool(label) is not erase
        if label:
            assert label.startswith(b"0 ")


def test_later_tile_mask_correction_regenerates_its_training_label():
    store, sample_id, paths = page_store()
    store.records_data["items"] = {
        item_id(paths[0]): {"label_path": "dataset/corrected_labels/candidates/tile-a.txt"},
    }
    result = store.save_review_batch_atomic(
        approve_ids=[], quarantine_ids=[], approve_pages=[], quarantine_pages=[],
        corrected_masks=[{
            "item_id": item_id(paths[0]),
            "mask_png_base64": base64.b64encode(png(Image.new("L", (3, 2), 0))).decode(),
        }],
        expected_revision="revision-123", note="Erase child tile", request_id="request-789",
    )
    labels = [op for op in store.operations if op.path_in_repo.endswith(".txt")]
    assert result["one_commit"] is True
    assert len(labels) == 1
    assert labels[0].path_or_fileobj == b""


def rasterize_training_label(label, size):
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    for line in label.decode().splitlines():
        points = np.asarray([float(value) for value in line.split()[1:]]).reshape(-1, 2)
        points *= (width, height)
        cv2.fillPoly(mask, [points.astype(np.int32)], 255)
    return mask


@pytest.mark.parametrize("holes", [
    [(2, 2, 3, 3)],
    [(4, 2, 7, 6)],
    [(1, 1, 3, 3), (5, 4, 7, 6)],
])
def test_page_correction_preserves_erased_holes_in_training_labels(holes):
    store, sample_id, paths = page_store()
    for x, path in zip((0, 4), paths):
        store.inventory_data["pairs"][path]["tile"] = {
            "x": x, "y": 0, "width": 8, "height": 8,
        }
    store.file_bytes = lambda path: png(Image.new("RGB", (8, 8), "white"))
    mask = Image.new("L", (12, 8), 255)
    for hole in holes:
        mask.paste(0, hole)

    result = correct_page(store, sample_id, mask)

    saved = next(json.loads(op.path_or_fileobj) for op in store.operations
                 if op.path_in_repo == "records.json")
    files = {op.path_in_repo: op.path_or_fileobj for op in store.operations}
    for x, path in zip((0, 4), paths):
        record = saved["items"][item_id(path)]
        label = files[record["label_path"]]
        expected = np.asarray(mask.crop((x, 0, x + 8, 8)))
        np.testing.assert_array_equal(rasterize_training_label(label, (8, 8)), expected)
        preview_bytes = yolo_router._yolo_label_mask(store.file_bytes(path), label)
        with Image.open(io.BytesIO(preview_bytes)) as preview:
            np.testing.assert_array_equal(np.asarray(preview), expected)
    assert result["one_commit"] is True
    assert saved["pages"][sample_id]["status"] == "approved"


@pytest.mark.parametrize("size", [(9, 9), (127, 91), (1024, 768)])
def test_hole_polygons_preserve_thin_borders_and_foreground_islands(size):
    width, height = size
    mask = Image.new("L", size, 255)
    mask.paste(0, (1, 1, width - 1, height - 1))
    mask.paste(255, (width // 2 - 2, height // 2 - 2, width // 2 + 2, height // 2 + 2))
    binary = np.asarray(mask) > 0

    label = HFTrainingStore._corrected_label_bytes(binary)

    np.testing.assert_array_equal(rasterize_training_label(label, size), np.asarray(mask))
    assert len(label.decode().splitlines()) == 2
    for line in label.decode().splitlines():
        points = np.asarray([float(value) for value in line.split()[1:]]).reshape(-1, 2)
        assert np.all((points >= 0) & (points <= 1))
        assert np.ptp(points[:, 0]) > 0
        assert np.ptp(points[:, 1]) > 0


def test_bridged_holes_remain_one_instance_after_segment_resampling_and_mask_downsampling():
    mask = Image.new("L", (128, 96), 0)
    mask.paste(255, (4, 4, 124, 92))
    # Concave boundary plus disjoint holes exercise bridges between interior rings.
    mask.paste(0, (4, 40, 24, 56))
    for hole in ((32, 24, 48, 40), (64, 20, 80, 36), (56, 56, 96, 76)):
        mask.paste(0, hole)
    label = HFTrainingStore._corrected_label_bytes(np.asarray(mask) > 0)
    assert len(label.decode().splitlines()) == 1
    points = np.asarray([float(value) for value in label.decode().split()[1:]]).reshape(-1, 2)
    np.testing.assert_array_equal(rasterize_training_label(label, (128, 96)), np.asarray(mask))
    closed = np.vstack((points, points[:1]))
    vertices = np.arange(len(closed))
    samples = np.sort(np.concatenate((vertices, np.linspace(0, len(closed) - 1, 1000))))
    resampled = np.column_stack([
        np.interp(samples, vertices, closed[:, axis]) for axis in (0, 1)
    ]).astype(np.float32)
    raster = np.zeros((96, 128), dtype=np.uint8)
    cv2.fillPoly(raster, [(resampled * (128, 96)).astype(np.int32)], 255)
    # Interpolation can change boundary pixels; it must not fill hole interiors.
    boundary = cv2.morphologyEx(np.asarray(mask), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    np.testing.assert_array_equal(raster[boundary == 0], np.asarray(mask)[boundary == 0])
    downsampled = cv2.resize(raster, (32, 24))
    for x, y in ((40, 32), (72, 28), (76, 64)):
        assert raster[y, x] == 0
        assert downsampled[y // 4, x // 4] == 0


def test_detailed_annotation_with_many_holes_encodes_without_pairwise_distance_limits():
    mask = Image.new("L", (1024, 1024), 255)
    for y in range(64, 960, 112):
        for x in range(64, 960, 112):
            mask.paste(0, (x, y, x + 24, y + 24))

    label = HFTrainingStore._corrected_label_bytes(np.asarray(mask) > 0)

    assert len(label.decode().splitlines()) == 1
    np.testing.assert_array_equal(rasterize_training_label(label, mask.size), np.asarray(mask))
