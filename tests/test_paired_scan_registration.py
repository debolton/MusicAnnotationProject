import copy
import json
import threading

import cv2
import numpy as np
import pytest
from fastapi import HTTPException

from app.dataset_ingestion import paired_scan_ingestion as paired
from app.dataset_ingestion import paired_scan_worker as worker


def test_registration_decision_notes_are_optional():
    assert paired.RegistrationDecision(accepted=True).notes == ''
    assert paired.RegistrationDecision(accepted=False, notes='').notes == ''


def synthetic_page(seed=42):
    rng = np.random.default_rng(seed)
    page = np.full((1000, 800), 255, dtype=np.uint8)
    for _ in range(500):
        x, y = int(rng.integers(30, 770)), int(rng.integers(30, 970))
        cv2.circle(page, (x, y), int(rng.integers(2, 8)), int(rng.integers(0, 100)), -1)
        cv2.line(page, (x, y), (min(799, x + int(rng.integers(3, 25))),
                               min(999, y + int(rng.integers(3, 25)))), 0, 2)
    return page


def test_tiled_alignment_returns_replayable_global_transform():
    clean = synthetic_page()
    transform = np.float32([[1, 0, 9], [0, 1, -7]])
    returned = cv2.warpAffine(clean, transform, (800, 1000), borderValue=255)
    matrix, aligned, diagnostics = paired.tiled_alignment(clean, returned)
    assert diagnostics['inlier_percentage'] >= paired.REG['minimum_inlier_percentage']
    assert diagnostics['inlier_quadrants'] >= 3
    assert diagnostics['agreement']['ink_overlap_within_2px'] > .95
    assert np.array_equal(aligned, cv2.warpPerspective(
        returned, matrix, (800, 1000), flags=cv2.INTER_CUBIC, borderValue=255))


def test_tiled_alignment_rejects_pages_without_features():
    with pytest.raises(ValueError):
        paired.tiled_alignment(np.full((300, 300), 255, np.uint8),
                               np.full((300, 300), 255, np.uint8))


def test_tiled_alignment_rejects_unrelated_pages():
    with pytest.raises(ValueError):
        paired.tiled_alignment(synthetic_page(1), synthetic_page(2))


@pytest.fixture
def batch(monkeypatch):
    batch_id, page = 'a' * 32, 'page-1'
    source = paired.png(synthetic_page())
    objects = {
        paired.page_path(batch_id, page, f'{role}_original.bin'): source
        for role in ('clean', 'returned')
    }
    state = {'batch_id': batch_id, 'state': 'DRAFT', 'processing_state': 'RUNNING',
             'pages': {page: {'status': 'UPLOADED', 'files': {
                 role: {'sha256': paired.digest(source)} for role in ('clean', 'returned')
             }}}}

    def load(_):
        return copy.deepcopy(state), 'etag'

    def save(_, manifest, etag):
        state.clear()
        state.update(copy.deepcopy(manifest))

    def read(path):
        if path not in objects:
            raise HTTPException(404, 'Not found')
        return objects[path]

    def write(path, data, **kwargs):
        if kwargs.get('if_none') and path in objects:
            raise HTTPException(409, 'Already exists')
        objects[path] = data

    monkeypatch.setattr(paired, 'load_manifest', load)
    monkeypatch.setattr(paired, 'save_manifest', save)
    monkeypatch.setattr(paired, 'read_obj', read)
    monkeypatch.setattr(paired, 'write_verified', write)
    monkeypatch.setattr(paired, '_recover_registration', lambda *args: None)
    monkeypatch.setattr(paired, '_resume_candidate', lambda *args: 'candidate-version')
    monkeypatch.setattr(paired, 'aligned_pair', lambda *args: (_ for _ in ()).throw(ValueError('Initial failed')))
    monkeypatch.setattr(paired, 'tiled_alignment', lambda clean, returned: (
        np.eye(3), returned.copy(), {'method': 'tiled', 'overlap_fraction': 1.0, 'gate': 'HUMAN_REVIEW_ONLY'}))
    instance = worker.IngestionWorker()
    monkeypatch.setattr(instance, 'check', lambda *args: None)
    return batch_id, page, state, objects, instance


def test_worker_prepares_tiled_proposal_and_acceptance_is_explicit(batch):
    batch_id, page, state, objects, instance = batch
    instance.page(batch_id, page, 'lease')
    record = state['pages'][page]
    proposal_id = record['pending_tiled_proposal']
    assert record['status'] == 'RESCUE_REQUIRED'
    assert not record.get('registration_review')
    assert paired.page_path(batch_id, page, 'returned_aligned.png') not in objects
    evidence = json.loads(objects[paired.page_path(batch_id, page, f'rescue/{proposal_id}/proposal.json')])
    assert evidence['method'] == 'tiled'
    assert record['failure']['original_failure']['reason'] == 'Initial failed'

    state['processing_state'] = 'COMPLETED_WITH_RESCUE_REQUIRED'
    result = paired.rescue_decision(batch_id, page, paired.RescueDecision(
        proposal_id=proposal_id, decision='ACCEPT', notes='Inspected'))
    assert result['status'] == 'NEEDS_REVIEW'
    record = state['pages'][page]
    assert record['registration_path'] == 'REGISTERED_TILED_RESCUE'
    assert record['registration_review']['accepted'] is True
    assert record['registration_review']['automatic'] is False
    assert record['pending_tiled_proposal'] is None
    assert objects[paired.page_path(batch_id, page, 'returned_aligned.png')] == objects[
        paired.page_path(batch_id, page, f'rescue/{proposal_id}/preview.png')]


def test_original_success_does_not_run_tiled_fallback(batch, monkeypatch):
    batch_id, page, state, _, instance = batch
    monkeypatch.setattr(paired, 'aligned_pair', lambda clean, returned: (
        returned.copy(), np.eye(3), {'automatic_gate': 'REVIEW'}))
    monkeypatch.setattr(paired, 'tiled_alignment', lambda *args: pytest.fail('Fallback was not needed'))
    instance.page(batch_id, page, 'lease')
    record = state['pages'][page]
    assert record['status'] == 'REGISTRATION_REVIEW'
    assert record['registration_review']['automatic'] is True
    assert not record.get('pending_tiled_proposal')


def test_rejected_tiled_proposal_keeps_manual_rescue_available(batch):
    batch_id, page, state, objects, instance = batch
    instance.page(batch_id, page, 'lease')
    proposal_id = state['pages'][page]['pending_tiled_proposal']
    state['processing_state'] = 'COMPLETED_WITH_RESCUE_REQUIRED'
    paired.rescue_decision(batch_id, page, paired.RescueDecision(
        proposal_id=proposal_id, decision='REJECT', notes='Misaligned'))
    assert state['pages'][page]['status'] == 'RESCUE_REQUIRED'
    assert state['pages'][page]['pending_tiled_proposal'] is None
    assert paired.page_path(batch_id, page, 'returned_aligned.png') not in objects


def test_existing_failure_can_be_queued_once_for_tiled_attempt(batch, monkeypatch):
    batch_id, page, state, _, instance = batch
    state['pages'][page].update(status='RESCUE_REQUIRED', failure={'reason': 'Historical failure'})
    state['processing_state'] = 'COMPLETED_WITH_RESCUE_REQUIRED'
    paired.retry_alignment(batch_id, page)
    assert state['pages'][page]['status'] == 'TILED_PENDING'
    assert state['processing_state'] == 'QUEUED'
    monkeypatch.setattr(paired, 'aligned_pair', lambda *args: pytest.fail('Must not rerun original method'))
    instance.page(batch_id, page, 'lease')
    assert state['pages'][page]['pending_tiled_proposal']
    assert state['pages'][page]['failure']['original_failure']['reason'] == 'Historical failure'
    state['processing_state'] = 'COMPLETED_WITH_RESCUE_REQUIRED'
    with pytest.raises(HTTPException) as exc:
        paired.retry_alignment(batch_id, page)
    assert exc.value.status_code == 409


def test_failed_tiled_attempt_remains_in_manual_rescue(batch, monkeypatch):
    batch_id, page, state, _, instance = batch
    monkeypatch.setattr(paired, 'tiled_alignment', lambda *args: (_ for _ in ()).throw(ValueError('Tiled failed')))
    instance.page(batch_id, page, 'lease')
    record = state['pages'][page]
    assert record['status'] == 'RESCUE_REQUIRED'
    assert record['failure']['original_failure']['reason'] == 'Initial failed'
    assert record['failure']['tiled_failure'] == 'Tiled failed'
    assert not record.get('pending_tiled_proposal')


def test_storage_failure_does_not_trigger_tiled_rescue(batch, monkeypatch):
    batch_id, page, state, _, instance = batch
    monkeypatch.setattr(paired, 'read_obj', lambda path: (_ for _ in ()).throw(HTTPException(503, 'Storage unavailable')))
    monkeypatch.setattr(paired, 'tiled_alignment', lambda *args: pytest.fail('Must not retry storage failures'))
    instance.page(batch_id, page, 'lease')
    assert state['pages'][page]['status'] == 'FAILED_OTHER'


def test_queued_batch_is_processed_by_background_worker(batch, monkeypatch):
    batch_id, page, state, _, instance = batch
    state['processing_state'] = 'PAUSED'
    finished = threading.Event()
    save = paired.save_manifest

    def save_and_signal(*args):
        save(*args)
        if state['processing_state'] == 'COMPLETED':
            finished.set()

    def process_page(batch_id, page, token):
        worker.mutate(batch_id, lambda m: m['pages'][page].update(status='NEEDS_REVIEW'))

    monkeypatch.setattr(paired, 'save_manifest', save_and_signal)
    monkeypatch.setattr(worker.store, 'list_keys', lambda prefix: [
        f'{paired.PREFIX}/batches/{batch_id}/manifest.json'
    ])
    monkeypatch.setattr(instance, 'claim', lambda batch: 'lease')
    monkeypatch.setattr(instance, 'page', process_page)
    instance.poll = 0.01
    assert paired.resume_batch(batch_id)['processing_state'] == 'QUEUED'
    instance.start()
    try:
        assert finished.wait(2), 'Worker did not complete queued batch'
    finally:
        instance.stop()
    assert state['pages'][page]['status'] == 'NEEDS_REVIEW'
    assert state['processing_state'] == 'COMPLETED'
