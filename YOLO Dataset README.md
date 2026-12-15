---
language:
- en
task_categories:
- image-segmentation
pretty_name: Music Annotation Project YOLO Annotation Segmentation Dataset
license: other
---

# YOLO annotation detection: dataset card

## Purpose
This dataset supports **segmentation of handwritten/player annotations on scanned printed music**. The detector proposes annotation regions for human review; it does **not** decide whether removing those regions is safe for printed notation. That decision belongs to the separately versioned correction-safety system.

**Status:** Documentation of the project dataset contract. This README does not establish that a particular Hugging Face dataset release has been independently audited or authorised for training.

## Data and labels
- Inputs: scanned music pages or tiles derived from annotated scans, with source-page provenance.
- Target: annotation-region segmentation masks/polygons, exported as YOLO segmentation labels.
- Authoritative training labels: human-reviewed corrected annotation masks (or another explicitly approved authoritative source). Unreviewed YOLO predictions are **not** ground truth.
- Clean/annotated scan pairs, where available, support registration and label preparation. Clean pages are **not required at detector inference**.
- Draft binary masks, continuous pixel confidence maps, human corrections and review audit records are distinct artefacts; do not collapse them into one label file.

## Historical incremental dataset builder
The project launcher identifies `notebooks/02_Incremental_Build_Dataset.ipynb` as the incremental dataset builder. Its recorded outputs are:

- Training and validation image tiles
- YOLO segmentation labels
- `dataset_v3.yaml`
- `dataset_manifest_v3.json`
- Persistent human-in-the-loop split assignments

`notebooks/01_Incremental_Align_and_AutoMasks.ipynb` prepares aligned pages and automatic masks; `notebooks/06_HITL_GPU_Confidence_Generator.ipynb` generates draft masks and confidence maps; `notebooks/07_HITL_CPU_Reviewer.ipynb` saves corrected masks and audit records.

**Important:** The exact tile size, overlap, class-index mapping, polygon conversion settings and currently deployed S3 object layout must be read from the actual release's YAML, manifest and builder code. They are not established by this README and must not be guessed.

## Recommended repository layout
This is an **illustrative** layout, not a claim about existing S3/Hugging Face paths:

```text
README.md
dataset_v3.yaml
dataset_manifest_v3.json
images/
  train/
  val/
labels/
  train/
  val/
provenance/
  source_groups.csv
  review_audit_manifest.json
```

Every image tile must have a matching segmentation-label file (including a valid empty label for an annotation-free tile where the dataset format permits it). The `dataset_v3.yaml` file is authoritative for class names and paths.

## Splits and leakage controls
- Preserve stable split assignments across incremental builds.
- Keep tiles from the same source page, score or closely related source group together; audit source-group leakage explicitly.
- Preserve hard-negative pages and gold-standard test (GST) material as separately declared evaluation roles.
- Never use frozen independent evaluation pages to select thresholds or retrain a challenger if they are intended to remain untouched.
- Track duplicate image content by hashes, not filename alone.

## Dataset integrity and release metadata
A usable release should record:

1. Dataset release ID, build timestamp and source commit/configuration identity.
2. Exact class mapping, YOLO segmentation-label format and tile geometry.
3. Source image and reviewed-mask hashes, registration/review provenance.
4. Train/validation/source-group roster and excluded pages.
5. Per-file SHA-256 inventory, label/image pairing checks and empty-label counts.
6. Dataset quality audit, annotation coverage and hard-negative distribution.
7. Explicit licence/access conditions and whether scanned music is legally distributable.

## Intended and prohibited uses
**Intended:** training and evaluation of a YOLO model that detects likely annotations in sheet-music scans.

**Not established:** automatic mask acceptance, safe removal, reconstruction quality, or independent generalisation. The correction engine must continue to respect reviewed masks and outside-mask immutability. Model confidence must not override a human-approved corrected mask.

## Sources and project lineage
- `notebooks.txt`, workflow stages 01, 02A, 02B and 03: preparation, HITL review and incremental YOLO dataset builder.
- `V7_5_Design_Record_Annotation_Confidence_and_Correction_Safety.docx`: detector-confidence and correction-safety separation.
- `Production_Retraining_Policy_YOLO_and_Structural_Safety.docx`: reviewed evidence, immutable releases, holdout roles and event-driven retraining.

**Before publication:** Replace `license: other` with the authorised licence; verify that the dataset repository actually contains the declared release files and that distribution of scanned scores and annotations is permitted.
