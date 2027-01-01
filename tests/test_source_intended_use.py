import pytest
from fastapi import HTTPException

from app.a5_dataset_release import a5_native_pipeline as native
from app.dataset_ingestion import paired_scan_ingestion as paired
from app.pprint_training import pprint_cohorts


@pytest.mark.parametrize('purpose', sorted(paired.INTENDED_USES))
def test_ingestion_accepts_supported_intended_uses(purpose):
    assert paired.validate_intended_use(purpose) == purpose


@pytest.mark.parametrize('purpose', ['', 'Final CNN', 'unknown'])
def test_ingestion_rejects_unstructured_or_unknown_intended_use(purpose):
    with pytest.raises(HTTPException) as error:
        paired.validate_intended_use(purpose)
    assert error.value.status_code == 422


@pytest.mark.parametrize('purpose', [
    'pprint_calibration', 'pprint_threshold', 'pprint_comparison',
])
def test_reserved_pprint_sources_cannot_be_used_for_model_training(purpose):
    with pytest.raises(HTTPException) as error:
        native.require_intended_use({'intended_use': purpose}, {'model_training'})
    assert error.value.status_code == 409
    with pytest.raises(ValueError, match='reserved'):
        pprint_cohorts.assert_training_purposes({
            'source_group_intended_uses': {'source': purpose},
        })


def test_general_and_final_cnn_sources_are_trainable_in_pprint():
    for purpose in ('model_training', 'pprint_final_cnn'):
        pprint_cohorts.assert_training_purposes({
            'source_group_intended_uses': {'source': purpose},
        })
