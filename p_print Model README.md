---
language:
- en
pipeline_tag: image-classification
license: other
---

# p_print: V8.2-style observed-print TopologyCNN

## Intended use

A compact **two-class CNN** predicting whether the **central observed-dark pixel** of a 33 × 33 local patch represents genuine printed music (`PRINT`) or annotation (`ANNOTATION`). It operates **only within an already authorised removal mask** and does not replace YOLO, the reviewed mask, or the frozen V8.9 correction operator.

**This card documents the model interface, not a released production checkpoint.** The current Hugging Face training pipeline is a separately versioned development challenger. Do not interpret a smoke-test checkpoint or a completed OOF run as production approval.

## Input tensor

**Shape:** `[batch, 11, 33, 33]` (`float32`)

**Exact ordered channels:**

```python
CHANNELS = (
    'obs', 'norm', 'mask', 'depth',
    'horizontal', 'vertical', 'compact',
    'preserve', 'remove', 'ambiguous', 'edge'
)
```

| Index | Input | Normalisation |
|---:|---|---|
| 0 | `obs`: observed greyscale | divide by 255 |
| 1 | `norm`: paper-normalised observed greyscale | divide by 255 |
| 2 | `mask`: prepared removal mask | native 0/1 float32 |
| 3 | `depth`: mask distance transform | native float32 |
| 4 | `horizontal`: horizontal support | native 0/1 float32 |
| 5 | `vertical`: vertical support | native 0/1 float32 |
| 6 | `compact`: compact support | native 0/1 float32 |
| 7 | `preserve`: V7.8 preserve route | native 0/1 float32 |
| 8 | `remove`: V7.8 remove route | native 0/1 float32 |
| 9 | `ambiguous`: V7.8 ambiguous route | native 0/1 float32 |
| 10 | `edge`: observed edge map | native 0/1 float32 |

Padding: **reflect**. The input is centred on an eligible pixel; the output class refers to that central pixel, not the entire patch. No clean-reference or truth-derived channels are permitted.

## Architecture and training baseline

The original V8.2 development experiment used `TopologyCNN` with convolutional channel widths **24, 48, 64**, a two-class output head, class-weighted cross-entropy, AdamW (`lr=0.001`, `weight_decay=0.0001`), batch size **512**, **12 epochs** and seed **42**. Grouped out-of-fold development and cross-fitted isotonic probability calibration are required for meaningful evaluation.

**Output convention:** class index **0 = ANNOTATION**, **1 = PRINT**. The network returns logits; apply softmax and the appropriate **frozen, compatible** calibrator before policy decisions. UNCERTAIN is an inference-policy outcome, **not** a third CNN logit.

## Registered decision policy

- Provisional PRINT: calibrated `p_print >= 0.995` and `p_print - p_annotation >= 0.990`.
- ANNOTATION: calibrated `p_annotation >= 0.995`, unless PRINT conditions supersede it.
- Otherwise: UNCERTAIN.
- Demote isolated single-pixel PRINT / connected runs shorter than two pixels to UNCERTAIN **after assembling page-global decisions**.
- Valid PRINT: copy the exact observed central pixel; otherwise retain frozen V7.8 correction behaviour.
- Pixels outside the authoritative removal mask must remain unchanged.

These are the **original V8.2 registered development settings**. Later V8.2a/b threshold sweeps were diagnostic and must not silently replace a frozen policy.

## Model artefacts required for a deployable challenger

A model repository must include, and hash in its release manifest:

- Checkpoint (`.pt`) with exact architecture/configuration.
- Ordered channel schema, dtype, padding and normalisation.
- Frozen preprocessing implementation/version and semantic replay vectors.
- Calibration object(s) and training/calibration roster identity.
- Source-group split and dataset release identities.
- Decision policy, thresholds, singleton filter and fallback rules.
- Full-pixel OOF and independent safety evaluation reports.
- Software versions, SHA-256 inventory and an explicit release decision.

## Safety, limitations and evaluation

The classifier can confuse handwritten strokes with printed staff lines, stems and noteheads. High training accuracy alone is not evidence of safe correction. Report extra true print preserved, false annotation preserved, catastrophic components, page/source-group stability, sparse-print/hard-negative behaviour and outside-mask immutability. Preserve frozen V8.9 as the incumbent unless an independently evaluated challenger is explicitly approved.

**Current status:** Development-only; no independently validated production checkpoint is represented by this README. A Doyen-only smoke test is not a scientific validation cohort.

## Sources

- `28_V8_2_Development_Whole_Page_Experiment.txt`: architecture, tensor contract, calibration and decisions.
- `Observed_Print_Classifier_PreRegistered_Commissioning_Specification_v1.1.docx`: safety and evaluation gates.
- `V8_2_Development_Whole_Page_Experiment_Decision_Record.docx`: development-first/freeze-second discipline.
- `Production_Retraining_Policy_YOLO_and_Structural_Safety.docx`: frozen incumbent and no automatic promotion.

**Repository metadata:** Replace the placeholder `license: other` with the actual authorised license and complete the checkpoint/dataset identity fields before publication.
