"""P1: versioned V8.9-derived p_remove residual-population specification.

The specification is locked (content-hashed) before any clean truth is read.
Predictors are an explicit allowlist; truth-derived fields are forbidden.
"""
import hashlib
import json

SPEC_VERSION = "premove-p1-v1"

# Mirrors EXPECTED_PREDICTORS in frozen/v8_9/v8_9_2_operator.py, minus fields
# that identify a location or a connected component rather than describe it.
PREDICTOR_ALLOWLIST = [
    "observed_value",
    "normalised_value",
    "paper_value",
    "mask_depth",
    "boundary_distance",
    "distance_to_protected",
    "edge",
    "local_edge_fraction",
    "local_dark_fraction",
    "local_preserve_fraction",
    "local_remove_fraction",
    "local_ambiguous_fraction",
    "local_horizontal_fraction",
    "local_vertical_fraction",
    "local_compact_fraction",
    "p_print",
]

FORBIDDEN_PREDICTORS = [
    "clean_truth",
    "oracle_label",
    "m4_oracle_outcome",
    "truth_subregion_id",
    "page",
    "page_name",
    "source_group",
    "y",
    "x",
    "component_id",
    "raw_remove_score",
    "p_remove",
    "safe_remove",
]

LABELS = ["REMOVE", "PROTECT", "RECONSTRUCT", "UNCERTAIN"]


def specification():
    return {
        "spec_version": SPEC_VERSION,
        "lineage": "NEW_V8_9_RESIDUAL_POPULATION",
        "historical_m3_equivalent": False,
        "operator": {
            "name": "frozen V8.9.2 operator",
            "path": "frozen/v8_9/v8_9_2_operator.py",
            "hashes_recorded_at_lock": True,
        },
        "candidate_definition": {
            "unit": "pixel inside the operator residual mask (m3)",
            "inputs": "observable page evidence only",
            "restricted_to_incumbent_positive_removals": False,
            "incumbent_decision_audit_required": True,
            "exclusions": ["registration-boundary pixels"],
            "fallback": "exact frozen V8.9 behaviour for UNCERTAIN or unsupported candidates",
        },
        "predictors": PREDICTOR_ALLOWLIST,
        "forbidden_predictors": FORBIDDEN_PREDICTORS,
        "labels": LABELS,
        "label_source": "registered clean references, read only after the candidate lock",
        "label_rule": {
            "REMOVE": "clean paper",
            "PROTECT": "clean ink and observed pixel still dark",
            "RECONSTRUCT": "clean ink but observed pixel already light",
            "UNCERTAIN": "ink boundary",
        },
        "design": {
            "basis": "V8.7 Notebook 50 amendment and V8.7 final decision (REMOVE-only M5 challenger)",
            "primary_target": "SAFE_REMOVE",
            "protect": "parked: not a training target, label retained as diagnostic only",
            "reconstruct": "diagnostic only; expected to be empty inside M3",
            "decision_unit": "page-global 8-connected subregion, built without truth at inference",
            "arms": {
                "B0": "frozen incumbent p_remove policy (threshold 0.995)",
                "B1": "scalar baseline: regularised logistic regression or calibrated gradient boosting",
                "T1": "optional compact spatial CNN, fixed patch, no architecture search",
            },
            "policy": "asymmetric fail-closed: subtract from M3 only when region confidence and coherence pass; otherwise exact M3",
            "gates": [
                "zero catastrophic false-REMOVE regions, pooled and per source group",
                "outside-mask drift zero",
                "source stability",
                "usable coverage",
            ],
            "proposed_numeric_gates": {
                "status": "PROPOSED_NOT_FROZEN",
                "note": "Adapted from the p_print commissioning reference framework in the project_documents "
                        "branch; the handover says these are not automatic REMOVE thresholds. The incumbent "
                        "REMOVE numeric limits are not recorded in the repository. The operator will review "
                        "other records before these are frozen.",
                "pooled_false_remove_rate_max": 0.005,
                "pooled_false_remove_rate_wilson95_upper_max": 0.01,
                "false_to_true_ratio_pooled_max": 0.10,
                "false_to_true_ratio_per_group_max": 0.25,
                "per_group_min_eligible_pages": 3,
                "catastrophic_regions": 0,
                "sparse_hard_negative_false_rate_max": 0.0025,
                "minimum_coverage": "to be set before definitive evaluation",
            },
            "thresholds": "frozen before definitive evaluation; not set from OOF results",
        },
        "validation": {
            "grouping": "source group",
            "calibration": "cross-fitted",
            "records": ["removal benefit", "risk to genuine printed notation"],
        },
    }


def validate_predictors(columns):
    columns = list(columns)
    forbidden = sorted(set(columns) & set(FORBIDDEN_PREDICTORS))
    unknown = sorted(set(columns) - set(PREDICTOR_ALLOWLIST) - set(FORBIDDEN_PREDICTORS))
    if forbidden or unknown:
        raise ValueError(f"forbidden={forbidden} not_allowlisted={unknown}")
    return columns


def spec_lock_id(spec=None):
    data = json.dumps(spec or specification(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()
