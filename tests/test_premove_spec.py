import pytest

from app.premove_training import premove_spec as spec


def test_lock_id_is_deterministic_and_sensitive_to_changes():
    document = spec.specification()
    assert spec.spec_lock_id(document) == spec.spec_lock_id(spec.specification())
    document["predictors"] = document["predictors"][:-1]
    assert spec.spec_lock_id(document) != spec.spec_lock_id()


def test_allowlist_and_forbidden_sets_are_disjoint():
    assert not set(spec.PREDICTOR_ALLOWLIST) & set(spec.FORBIDDEN_PREDICTORS)


@pytest.mark.parametrize("column", ["clean_truth", "p_remove", "x", "page", "unknown_column"])
def test_validate_predictors_rejects_non_allowlisted(column):
    with pytest.raises(ValueError):
        spec.validate_predictors(["p_print", column])


def test_validate_predictors_accepts_allowlist():
    assert spec.validate_predictors(spec.PREDICTOR_ALLOWLIST) == spec.PREDICTOR_ALLOWLIST
