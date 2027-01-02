import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.dataset_ingestion import core, router


def png(array):
    ok, encoded = cv2.imencode(".png", array)
    assert ok
    return encoded.tobytes()


@pytest.fixture
def sources(monkeypatch):
    objects = {}
    ingester = core.Ingester.__new__(core.Ingester)
    ingester.ledger = lambda: {"objects": {}}
    commits = []
    ingester.api = SimpleNamespace(create_commit=lambda **kwargs: (
        commits.append(kwargs) or SimpleNamespace(oid="commit")
    ))
    monkeypatch.setattr(core, "list_keys", lambda prefix: [
        key for key in objects if key.startswith(prefix + "/")
    ])
    monkeypatch.setattr(core, "get_bytes", lambda key: objects[key])

    def add_paired(lock_id, *, purpose="model_training", approved=True, committed=True):
        root = f"{ingester.paired_prefix}/{lock_id}"
        page_root = root + "/pages/page-1"
        image = png(np.full((32, 32), 128, np.uint8))
        mask_array = np.zeros((32, 32), np.uint8)
        mask_array[4:16, 4:16] = 255
        mask = png(mask_array)
        files = {"returned_aligned.png": core.sha(image),
                 "authoritative_mask.png": core.sha(mask),
                 "homography.json": core.sha(b"homography")}
        metadata = {
            "page": "page-1", "source_group": "score-1", "intended_use": purpose,
            "role": "paired_scan_evidence", "training_eligibility": "PENDING_DATASET_BUILDER_AUDIT",
            "files": files, "review": {"approved": approved, "mask_sha256": core.sha(mask)},
            "registration_review": {"accepted": True, "aligned_sha256": core.sha(image),
                                    "homography_sha256": files["homography.json"]},
        }
        objects[page_root + "/metadata.json"] = json.dumps(metadata).encode()
        objects[page_root + "/returned_aligned.png"] = image
        objects[page_root + "/authoritative_mask.png"] = mask
        objects[page_root + "/homography.json"] = b"homography"
        if committed:
            objects[root + "/COMMIT.json"] = json.dumps({
                "schema": "paired-scans-v1", "lock_id": lock_id, "pages": 1,
                "intended_use": purpose,
            }).encode()
        return ingester.paired_id(lock_id, "page-1"), page_root

    return ingester, objects, commits, add_paired


def test_scan_only_includes_committed_approved_training_pages(sources):
    ingester, _, _, add = sources
    sample_id, _ = add("a" * 64)
    add("b" * 64, purpose="pprint_comparison")
    add("c" * 64, approved=False)
    add("d" * 64, committed=False)
    result = ingester.scan()
    assert [row["sample_id"] for row in result["objects"]] == [sample_id]
    assert result["objects"][0]["source_type"] == "paired_scan"
    ingester.ledger = lambda: {"objects": {sample_id: {}}}
    assert ingester.scan()["objects"][0]["state"] == "already_ingested"
    with pytest.raises(RuntimeError, match="cannot be deleted"):
        ingester.delete_duplicate(sample_id)


def test_paired_lock_preflight_ingest_and_preview(sources, monkeypatch):
    ingester, objects, commits, add = sources
    sample_id, root = add("a" * 64)
    monkeypatch.setattr(router, "service", lambda: ingester)
    response = router.thumbnail(sample_id)
    assert response.media_type == "image/jpeg"
    lock = ingester.create_lock([sample_id])
    payload = json.loads(commits[-1]["operations"][0].path_or_fileobj)
    ingester.load_lock = lambda lock_id: payload
    assert ingester.preflight([sample_id], lock["lock_id"])["ready"]
    result = ingester.ingest([sample_id], lock["lock_id"])
    assert result["objects"][0]["source_group"] == "score-1"
    operations = commits[-1]["operations"]
    manifest = json.loads(next(op.path_or_fileobj for op in operations
                               if op.path_in_repo.endswith("ingestion_manifest.json")))
    assert manifest["source"]["prefix"].endswith(root)
    assert manifest["source"]["annotated_sha256"] == core.sha(objects[root + "/returned_aligned.png"])
    assert manifest["items"][0]["positive"]
    assert manifest["status"] == "whole_page_candidate_requires_whole_page_qa_before_tiling"
    assert len(manifest["items"]) == 1
    assert "/images/whole_pages/candidates/" in manifest["items"][0]["image_path"]
    assert not any("/images/tiles/" in op.path_in_repo for op in operations)
    objects[root + "/authoritative_mask.png"] = png(np.zeros((32, 32), np.uint8))
    with pytest.raises(RuntimeError, match="failed verification"):
        ingester.preflight([sample_id], lock["lock_id"])


def test_paired_shape_and_review_hash_are_verified(sources):
    ingester, objects, _, add = sources
    sample_id, root = add("a" * 64)
    meta = json.loads(objects[root + "/metadata.json"])
    meta["review"]["mask_sha256"] = "wrong"
    objects[root + "/metadata.json"] = json.dumps(meta).encode()
    with pytest.raises(RuntimeError, match="failed verification"):
        ingester.verify(sample_id)
    mask = png(np.zeros((10, 10), np.uint8))
    objects[root + "/authoritative_mask.png"] = mask
    meta["files"]["authoritative_mask.png"] = core.sha(mask)
    meta["review"]["mask_sha256"] = core.sha(mask)
    objects[root + "/metadata.json"] = json.dumps(meta).encode()
    with pytest.raises(RuntimeError, match="shape mismatch"):
        ingester.verify(sample_id)


def test_corrupt_release_does_not_hide_other_sources(sources):
    ingester, objects, _, add = sources
    sample_id, _ = add("a" * 64)
    _, root = add("b" * 64)
    objects[root + "/metadata.json"] = b"not json"
    objects[f"{ingester.paired_prefix}/{'c' * 64}/COMMIT.json"] = b"[]"
    assert [row["sample_id"] for row in ingester.scan()["objects"]] == [sample_id]


def test_changed_registration_evidence_is_rejected(sources):
    ingester, objects, _, add = sources
    sample_id, root = add("a" * 64)
    objects[root + "/homography.json"] = b"changed"
    with pytest.raises(RuntimeError, match="failed verification"):
        ingester.verify(sample_id)


def test_existing_detector_object_can_be_ingested_with_paired_page(sources):
    ingester, objects, commits, add = sources
    paired_id, _ = add("a" * 64)
    annotated = png(np.full((32, 32), 200, np.uint8))
    mask = png(np.zeros((32, 32), np.uint8))
    sample_id = core.sha(annotated + mask)
    metadata = {
        "schema_version": 3, "evidence_role": "DETECTOR_TRAINING_CANDIDATE",
        "sample_id": sample_id, "mask_status": "approved",
        "training_eligibility": {"detector_training": True, "independent_holdout": False},
        "annotated_image": {"sha256": core.sha(annotated), "bytes": len(annotated)},
        "authoritative_mask": {"sha256": core.sha(mask), "bytes": len(mask), "dilation": 0},
        "raw_yolo_prediction_is_truth": False,
        "prepared_dilation2_mask_is_training_label": False,
    }
    files = {"annotated.png": annotated, "authoritative_mask.png": mask,
             "metadata.json": json.dumps(metadata).encode()}
    files["COMMIT.json"] = json.dumps({"files": [
        {"name": name, "sha256": core.sha(data), "bytes": len(data)}
        for name, data in files.items()
    ]}).encode()
    objects.update({f"{ingester.prefix}/{sample_id}/{name}": data for name, data in files.items()})
    lock = ingester.create_lock([sample_id, paired_id])
    ingester.load_lock = lambda _: json.loads(commits[-1]["operations"][0].path_or_fileobj)
    assert ingester.preflight([sample_id, paired_id], lock["lock_id"])["ready"]
    result = ingester.ingest([sample_id, paired_id], lock["lock_id"])
    assert {row["sample_id"] for row in result["objects"]} == {sample_id, paired_id}
