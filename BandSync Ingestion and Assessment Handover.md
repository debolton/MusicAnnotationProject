# BandSync P_PRINT: Ingestion Investigation and Assessment Handover

**Handover date:** 17 December 2026  
**Purpose:** Resume the engineering investigation in a new Microsoft Copilot chat without losing the current assessment baseline, safety constraints, or outstanding questions.

## 1. Executive decision

**Pause further promotion-gateway enhancements and investigate the stuck ingestion/evidence pipeline next.** The current challenger has completed its paired assessment and is **not eligible for promotion**. However, there is **no demonstrated causal link** yet between the stuck ingestion process and the classifier's poor decisions. Investigate the ingestion issue as a possible evidence-integrity or feature-delivery fault, not as an established explanation.

The current assessment should be preserved as an immutable diagnostic baseline. Do not relax thresholds, silently substitute evidence, change the frozen V8.2f incumbent, or promote the challenger.

## 2. Important conceptual distinction

The intended challenger may reuse the incumbent's reconstruction, masks, routing and other permissible observed evidence, then add a learned PRINT decision. That **does not imply** the classifier has received, or can effectively use, every piece of incumbent evidence.

Distinguish:

1. **Ingestion evidence:** committed observed pages, authoritative masks, prepared arrays and feature channels.
2. **Classifier evidence:** the actual tensors/features and calibrated probabilities used to produce PRINT / ANNOTATION / UNCERTAIN decisions.
3. **Assessment evidence:** paired decisions, truth scoring, whole-page equivalence, gate statistics, provenance and independent validation.

A functioning assessment can correctly reject a model whose input data are incomplete, whose decision mapping is faulty, or whose learned probabilities are genuinely poor.

## 3. Preserved assessment baseline

- **Run ID:** `42296f5afc32ad3311b8543b859bc479043d45b89e7fc6c3a750a83679ff62c8`
- **Cohort:** 37 pages, 340,073 eligible pixels, across multiple source groups.
- **Decision:** `FAIL_SAFETY`; promotion not authorised.
- **Development gates:** 6 FAIL (D4, D5, D6, D7, D8, D10); 4 PENDING (D1, D9, D11, D12); 2 PASS (D2, D3).
- **Independent gates:** I1–I12 remain untested/pending; no locked independent cohort evidence.
- **Incumbent:** 0 additional PRINT selections in this paired comparison.
- **Challenger:** 87 additional PRINT selections, of which 45 are true PRINT, 12 are false annotation, and 30 are truth-uncertain.
- **Utility:** 45 − 5 × 12 = **−15**; zero catastrophic components established for this run because the entire assessed false-pixel count is only 12 (<20).
- **Final classifier decisions:** PRINT 87, ANNOTATION **0**, UNCERTAIN 339,986, or approximately **99.9744% UNCERTAIN**.
- **Doyen source group:** 10 pages, 45 true PRINT and 12 false annotation, false/true ratio **0.2667** versus the D8 maximum **0.25**.

### D4–D7 statistical results

| Check | Achieved | Permitted | Status |
|---|---:|---:|---|
| D4 false/true ratio | 0.2667 | ≤ 0.10 | FAIL |
| D4 page-bootstrap 95% upper | 0.5539 | ≤ 0.20 | FAIL |
| D5 false-preservation rate | 13.79% | ≤ 0.50% | FAIL |
| D5 Wilson 95% upper | 22.58% | ≤ 1.00% | FAIL |
| D5 supplementary page-bootstrap upper | 21.62% | Diagnostic, not the registered Wilson gate | FAIL relative to 1.00% comparison |
| D6 net safety utility | −15 | > 0 | FAIL |
| D6 page-bootstrap 95% lower | −85 | > 0 | FAIL |
| D7 additional true PRINT | 45 | ≥ 500 | FAIL |

The bootstrap used **10,000 whole-page resamples**, seed **42**. The corrected D5 bootstrap denominator is **all challenger-added preserved pixels, including truth-uncertain selections**, not only true + false scored selections. The D5 Wilson bound remains the registered gate. All numerical findings are diagnostic until the cohort's development/OOF provenance is authenticated.

### Passed checks and their limits

- **D2 PASS:** 37 reconstructed whole pages audited; zero outside-mask drift and zero non-PRINT differences in the assessed reconstruction. Frozen-incumbent replay was exact. **This is not proof of challenger model replay** or of every possible independent rendering implementation.
- **D3 PASS:** Zero catastrophic components follows mathematically from **12 total false annotation pixels**, below the 20-pixel minimum for the registered catastrophic rule. This is a global-count bound, **not a completed spatial component-by-component audit**.
- **D1 PENDING:** Schema validity and finite inputs checked, but authenticated **no-leakage** and **exact challenger replay** remain outstanding.

## 4. Why investigate ingestion now?

The suspicious outcome is not simply that the challenger failed its safety gates. It emitted **zero ANNOTATION predictions** and almost every eligible pixel as UNCERTAIN. This might be legitimate under the stringent registered decision thresholds, but it could also result from an upstream or mapping fault.

**Unproven hypotheses, in investigation order:**

1. Stalled or incomplete ingestion commit means expected features/channels are absent, stale, zero-filled or mismatched.
2. Ingestion outputs are complete, but the challenger consumes the wrong schema, source release, channel order, normalisation or mask geometry.
3. Raw or calibrated probabilities are being converted incorrectly to the three final classes.
4. The model and calibration genuinely produce almost exclusively UNCERTAIN under the stringent thresholds.
5. Source-group training/calibration coverage is inadequate, including possible provenance or fold-separation issues.

Do **not** conclude ingestion caused the failures until a measurable discrepancy is identified.

## 5. Next investigation: practical work order

### A. Preserve and identify

- Save the completed assessment JSON, 37-page roster, run ID, relevant S3 commit manifests and model/calibrator identities.
- Record the exact ingestor job/run ID, dataset release(s), S3 keys, last backend stage, last committed item, timestamps and any error/retry log.
- Establish whether “stuck” means a process is still running, a progress status is stale, a background worker failed, or the S3 evidence commit is incomplete.

### B. Trace ingestion, without modifying the model

For each assessed page, especially **Doyen parts A4_Page_07**:

1. Resolve authoritative observed image and removal-mask identities.
2. Compare S3 manifest and object SHA-256 hashes to loaded arrays and committed release metadata.
3. Verify expected input channels, shapes, dtype, finite values, channel ordering, normalisation, and mask alignment.
4. Check whether any feature channels were silently defaulted, zero-filled, omitted, truncated or sourced from an old release.
5. Compare the same page's actual incumbent inputs with the challenger's permitted observable inputs; note where the contracts intentionally differ.
6. Check whether all 37 pages were ingested and committed, not merely available to the assessment's separate loaders.

**Useful code areas/files to inspect:** ingestion worker/job orchestration, S3 dataset commit and manifest code, `pprint_assessment_loaders.py`, `pprint_assessment_image_index.py`, `pprint_assessment_adaptors.py`, `pprint_v82f_assessment.py`, `pprint_training_service.py`, and the challenger feature builder/inference decision mapper. These are investigation leads, not evidence that a particular file contains the fault.

### C. Inspect probabilities and decisions

Use a few coordinates from **Doyen Page 07**, including known true PRINT, false annotation and truth-uncertain selections, plus a sample of pixels emitted UNCERTAIN. Record:

- Raw model scores / logits.
- Calibrated PRINT and ANNOTATION probabilities.
- Threshold and class margin checks.
- Ensemble disagreement and OOD checks, if active.
- Singleton/connected-run demotions.
- Final PRINT / ANNOTATION / UNCERTAIN decision and explicit reason code.

Compare this with the frozen registered decision policy. The specification uses very conservative **0.995** PRINT/ANNOTATION probability thresholds and a **0.990** PRINT margin. Do not relax these thresholds as a post-hoc workaround.

### D. Decide based on evidence

| Finding | Action |
|---|---|
| Ingestion incomplete or wrong | Fix ingestor, commit a new verified dataset identity, rerun affected feature preparation/inference and assessment. |
| Ingestion correct, decision mapping wrong | Fix adapter/mapping with regression tests, then recompute final decisions and assessment under a new versioned result. |
| Ingestion and mapping correct, classifier truly uncertain | Treat as a model/calibration research problem; plan a new development challenger without weakening registered safety thresholds. |
| Provenance or challenger replay missing | Keep D1 PENDING; authenticate fold rosters and exact challenger replay before promotion claims. |

## 6. Engineering constraints to preserve

- Frozen V8.2f incumbent is unchanged.
- Genuine asynchronous backend progress is required: actual stages and pages completed, **no simulated progress**.
- Preserve existing compact Step 6 UI, JSON download, D1–D12 and I1–I12 reporting.
- Preserve numerical thresholds, 10,000 page-clustered bootstrap methodology, and fail-closed semantics.
- Never infer a missing gate as PASS or infer independent validation from development evidence.
- Never allow automatic promotion.
- If ingestion repairs alter evidence/model inputs, create new content-addressed release/run identities and reassess. Do not silently rewrite the completed baseline.

## 7. Known limitations and confidence

- **Confirmed:** The assessment ran to completion, the corrected D5 reporting is reflected in the latest result, and D2/D3 evidence descriptions now distinguish their proof methods.
- **Confirmed:** The current challenger fails multiple safety and benefit gates.
- **Not confirmed:** The stuck ingestor caused those failures.
- **Not confirmed:** Whether zero ANNOTATION decisions are genuine classifier behaviour or a mapping defect.
- **Not confirmed:** D1 training/source-group leakage exclusion and exact challenger replay.

**Confidence:** approximately **95%** that ingestion/evidence tracing is the right next engineering priority; approximately **60%** that ingestion is the cause of the observed classifier behaviour.

## 8. Suggested opening prompt for the next Copilot chat

> We are resuming the BandSync P_PRINT ingestion investigation. Read the attached `BandSync_Ingestion_Assessment_Handover.md` before proposing changes. The Step 6 paired assessment for run `42296f5afc32ad3311b8543b859bc479043d45b89e7fc6c3a750a83679ff62c8` is complete and rejected: 6 failed, 4 pending, 2 passed. It showed 87 PRINT, zero ANNOTATION and 339,986 UNCERTAIN decisions across 340,073 eligible pixels. We suspect, but have **not established**, a link to stuck ingestion evidence. First identify the actual stalled ingestion stage and trace the committed S3 evidence and feature channels into the classifier. Preserve frozen V8.2f, genuine asynchronous progress, existing assessment gates and fail-closed behaviour. Ask me for the specific current ingestion worker/route/manifest files you need; do not modify the classifier or thresholds until the ingestion-to-decision evidence chain is verified.

---

**Source basis:** User-provided completed Step 6 screenshots and decision JSON (17 December 2026), earlier BandSync code and integration discussions, and `Observed_Print_Classifier_PreRegistered_Commissioning_Specification_v1.1.docx`. This is an engineering handover, not an authenticated model-development approval or independent validation record.
