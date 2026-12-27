# MART p_print: route to a defensible challenger assessment

**Status:** Decision record and scoped implementation plan, 24 December 2026. No production policy change authorised.

## Development policy update

New development OOF runs reserve one source group outside each held-out fold for
calibration. The CNN is trained without either group; its calibrator uses the
reserved group's eligible binary-labelled pixels. If a disjoint group with both
classes cannot be reserved, training is blocked. Existing runs are not rewritten.

The challenger threshold is selected from all eligible OOF pixels to maximise
binary PRINT recall subject to at least 99.5% empirical precision and 30
binary-labelled selected pixels. Selection applies the page-local, 8-connected
minimum-two-pixel rule. Label 2 participates in connectivity but not precision
or support. The committed `threshold/pooled_oof_selection.json` records the
threshold, counts and limitations. If no threshold qualifies, all decisions
are UNCERTAIN. Threshold selection and development scoring share OOF data, so
the reported precision is selection-biased, not independent validation.

The frozen incumbent keeps its existing policy. A final challenger is not yet
produced by this trainer: its calibration cohort must be separate from both
the development cohort used for final-model training and the independent
validation cohort. Resume and one-fold jobs remain disabled until their fold
evidence handling is implemented. Whole-page overlay results are not a full
challenger replacement-policy replay.

## Objective
Determine whether a new p_print challenger improves printed-notation preservation over the frozen incumbent without unacceptable annotation retention or musical-component damage. Keep the trainer and assessment useful for future challengers, not just C.2.

## Established evidence
- C.2 completed ten source-group-held-out folds and produced 465,426 OOF prediction rows.
- The assessment returned zero PRINT decisions and 465,426 UNCERTAIN decisions.
- All ten saved calibrators have output ceilings below the current 0.995 PRINT threshold (fold 1: 0.994898; folds 2–10: approximately 0.558–0.626). Therefore that threshold cannot produce a PRINT decision with these calibrators.
- Doyen's raw AUC was approximately 0.3708, while several other groups were substantially stronger. This is a generalisation/truth-quality warning, not proof of its cause.
- `label=2` is uncertain **ground truth**, distinct from `decision=UNCERTAIN`, which is a model/policy outcome. The 100-sample targeted Doyen audit deliberately selected binary labels; its absence there does not mean label 2 is absent from C.2.
- The sampled Doyen crops include print/annotation boundaries and neighbouring pixels; they are diagnostic, not 100 independent examples.

## Release 1: diagnostic validity (CPU only)
1. Verify run, fold and prediction provenance, schema, coordinates, label definitions and row counts. Fail closed on missing/contradictory evidence.
2. Report label 0/1/2 counts by fold, source group and page. Verify label 2 is excluded from binary fitting and AUC/AP but retained in uncertainty counts and operational-risk reporting. Never silently recode it.
3. Compute raw ROC AUC/AP on 0/1 labels, per fold/source group; report class prevalence, sample counts and page-clustered uncertainty. Undefined metrics must be marked undefined.
4. Audit calibration separately: per-fold observed min/max, fitted curve ceiling, Brier score/reliability where valid, and calibration population provenance. Test the actual policy threshold against achievable calibrated outputs.
5. Distinguish `MODEL_DISCRIMINATION_CONCERN`, `CALIBRATION_CONCERN`, `POLICY_UNREACHABLE`, `TRUTH_OR_PROVENANCE_INVALID`, and `INSUFFICIENT_EVIDENCE`. These are diagnostics, **not promotion verdicts**.
6. Return a read-only, reproducible report from existing C.2 S3 evidence; no new training, no threshold change, no overwriting commits, no promotion authorisation.

**Acceptance:** Reproduce C.2 counts and maxima; label-2 exclusions are explicit; unreachable 0.995 is reported as a policy/calibration incompatibility; all current scientific gates remain intact and unchanged.

## Release 2: paired incumbent comparison
- Evaluate frozen incumbent and challenger on identical eligible pixels/pages, with each model's actual fixed operating policy.
- Compare incremental printed pixels recovered, annotation wrongly retained, component-level damage and uncertain truth.
- Report source-group and page-aware confidence intervals, and existing pre-registered D1–D10 gates. Do not convert diagnostic threshold sweeps into authorised policy changes.
- Verdicts: BETTER, NOT BETTER, INCONCLUSIVE or INVALID ASSESSMENT, only when their required evidence is present.

## Release 3: promotion-ready trainer
- Keep source-group-held-out OOF training, leakage checks, calibration provenance and deterministic evidence hashes.
- Check calibration-policy compatibility before assessment. Train the final all-development `.pt` only after development evidence supports a candidate; validate independently before promotion.
- Freeze the model, calibrator, policy, software identity and replay evidence. Do not alter the incumbent.

## Out of scope now
No GPU retraining, Doyen-specific exceptions, automatic relabelling, arbitrary reduction of 0.995, redesign of A5 N88, or changes to the frozen V8.9 operator.

## Immediate implementation inputs
To prepare **complete drop-in Release 1 files** against the deployed application, inspect the latest versions of:
- `app/pprint_training/pprint_training_service.py`
- `app/pprint_training/pprint_assessment_adaptors.py`
- `app/pprint_training/pprint_assessment_loaders.py`
- `app/pprint_training/pprint_assessment_image_index.py`
- `app/pprint_training/pprint_gate_evidence_v2.py`
- `app/pprint_training/pprint_promotion_gates.py`
- `app/pprint_training/pprint_promotion_bridge.py`
- `app/pprint_training/pprint_training_routes.py`
- `app/pprint_training/pprint_cohorts.py`
- `app/main.py`

Some may be unchanged after inspection. Ask for additional modules only if the imports reveal a necessary dependency. Include full replacement files, tests and deployment instructions. Live S3 execution remains a separate validation step.

## Decision checkpoint
First make the C.2 assessment explain *why* it is blocked. Then compare the challenger to the incumbent. Do not spend further GPU time until those checks are meaningful.
