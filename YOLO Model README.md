---
language:
- en
pipeline_tag: image-segmentation
license: other
---

# YOLO annotation detection: model card

## Model purpose
A **YOLO segmentation detector** for identifying likely handwritten/player annotations on scanned printed music. It produces proposed annotation masks and confidence evidence to support human review and downstream controlled correction.

**The detector is not a printed-ink preservation model or a correction-safety classifier.** High confidence that a mark is annotation does not imply that it can safely be removed without damaging staff lines, stems, noteheads or other printed notation.

## Inputs and outputs
**Input:** annotated music page or derived inference tiles. A clean reference page is not required at inference.

**Outputs:** segmentation instances/masks, detection confidence and, where supported by the frozen inference implementation, a continuous pixel-confidence map and binary draft mask. Keep these distinct from the authoritative human-reviewed mask and from correction routing maps.

The precise model variant, image/tile size, stride/overlap, class indices, confidence threshold, NMS/merging policy and preprocessing must be loaded from the **actual checkpoint and frozen inference configuration**. These are not confirmed by the project design records available for this card.

## Training lineage
The historical project workflow uses:

1. `notebooks/02_Incremental_Build_Dataset.ipynb` to create tiles, YOLO segmentation labels, `dataset_v3.yaml` and `dataset_manifest_v3.json`.
2. `notebooks/03_GPU_Train_Evaluate_GST.ipynb` to stage data locally, train the segmentation model and produce model weights, validation predictions and GST diagnostics.
3. `notebooks/08_Model_Evaluation_Suite.ipynb` for read-only comparison of checkpoints, threshold sweeps and hard-negative analysis.
4. `notebooks/06_HITL_GPU_Confidence_Generator.ipynb` and `notebooks/07_HITL_CPU_Reviewer.ipynb` for draft predictions, confidence maps, human mask corrections and feedback evidence.

The project refers to the trained best checkpoint as `best.pt`. **This card does not identify or certify a particular `best.pt` binary.**

## Model release contents
A reproducible model repository should contain or reference:

```text
README.md
best.pt
model_manifest.json
inference_config.json
evaluation_summary.json
```

The above is a **recommended packaging contract**, not a verified inventory of the current repository. The manifest should include:

- Exact model architecture/Ultralytics version, training parameters, input size and class mapping.
- Checkpoint SHA-256 and associated immutable dataset release ID.
- Training/validation and source-group split hashes.
- Frozen confidence/NMS/tiling and mask-merging configuration.
- GST, hard-negative and source-specific metrics, visual contact sheets and known failures.
- Calibration, if used, with its own frozen identity.
- Release decision and incumbent/challenger relationship.

## Evaluation and safety
Evaluate segmentation quality on validation, gold-standard and hard-negative pages. Report mask precision/recall, false positives, missed annotations, page/source-group behaviour and threshold sensitivity using the actual evaluation suite. Do not invent metrics or claim an independently validated performance level without a linked run report.

The model's proposed mask must pass through a separate **mask-authority/review** stage. Downstream correction uses its own frozen safety gates and must leave pixels outside the authorised removal mask unchanged.

## Retraining and promotion
- Collect reviewed masks and audit evidence continuously.
- Retrain a separately versioned challenger when material new handwriting, scanning, edition or hard-negative evidence justifies it.
- Do not retrain merely because a calendar period has elapsed.
- Compare challenger and incumbent on the same frozen regression/validation material.
- Preserve independent holdouts and hard-negative roles.
- Never promote automatically. Retain the incumbent and document the decision.

## Limitations
- Printed music and annotations may overlap; segmentation confidence alone cannot establish removal safety.
- Scanner/edition differences, faint pencil, unusual handwriting and dense notation may shift detector performance.
- Unreviewed detector predictions are not training truth.
- This README does not certify any current model weights, numerical accuracy or production readiness.

## Sources
- `notebooks.txt`: build/train/evaluate/HITL workflow and named notebook outputs.
- `V7_5_Design_Record_Annotation_Confidence_and_Correction_Safety.docx`: two-axis detector versus correction-safety architecture.
- `Production_Retraining_Policy_YOLO_and_Structural_Safety.docx`: immutable releases, challenger evaluation, hard negatives and no automatic promotion.
- `Pathway_From_Pilot_Notebook_09_to_Annotated_Only_Production_Correction.docx`: annotated-only detector role and independent mask-authority requirement.

**Before publication:** Confirm checkpoint identity, architecture, metrics, licence and access permissions. Replace `license: other` only with a verified authorised licence.
