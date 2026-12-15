---
language:
- en
task_categories:
- image-classification
pretty_name: Music Annotation Project p_print 11-channel patch dataset
license: other
---

# p_print: 11-channel observed-print dataset

## Purpose

Development evidence for a local classifier distinguishing **PRINT** from **ANNOTATION** at the centre of an observed-dark pixel patch inside an authoritative annotation-removal mask. **UNCERTAIN** truth cases are retained for audit but excluded from the ordinary two-class supervised loss.

This is **not** a YOLO annotation-detection dataset, a clean-page reconstruction dataset, or an independently validated production dataset.

## Exact ordered input channels

Each example is an **11 × 33 × 33** `float32` tensor, with channels in this immutable order:

| Index (0-based) | Saved channel key | Meaning |
|---:|---|---|
| 0 | `obs` | Observed/aligned annotated-page greyscale |
| 1 | `norm` | Background/paper-normalised observed greyscale |
| 2 | `mask` | Prepared authoritative removal mask, dilation 2 |
| 3 | `depth` | Distance transform inside prepared mask |
| 4 | `horizontal` | Frozen V7.8 horizontal support |
| 5 | `vertical` | Frozen V7.8 vertical support |
| 6 | `compact` | Frozen V7.8 compact-symbol support |
| 7 | `preserve` | Frozen V7.8 PRESERVE routing indicator |
| 8 | `remove` | Frozen V7.8 REMOVE routing indicator |
| 9 | `ambiguous` | Frozen V7.8 AMBIGUOUS routing indicator |
| 10 | `edge` | Edge map derived from observed image |

**Normalisation:** `obs` and `norm` are divided by 255 at tensor extraction; other channels are converted to `float32` without additional scaling. Spatial padding is `reflect`, with 16 pixels on each side to permit 33 × 33 centred patches at image boundaries. Channel order must never be inferred alphabetically.

**Implementation note:** The original V8.2 Notebook 28 defines `depth` as `cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)` and `edge` as `cv2.Canny(obs, 70, 170) > 0`. Exact array semantics must be checked against the committed channel schema and frozen preprocessing implementation.

## Candidate population and labels

Eligible centres satisfy all three conditions:

1. Inside the authoritative **dilation-2** removal mask.
2. Observed greyscale value **< 200**.
3. Not already on the frozen V7.8 PRESERVE route.

Truth labels are constructed from the registered clean reference **after observable evidence is locked**:

| Numeric label | Class | Treatment |
|---:|---|---|
| 0 | ANNOTATION | Supervised class |
| 1 | PRINT | Supervised class |
| 2 | UNCERTAIN | Audit / exclusion from ordinary supervised loss |

The original V8.2 truth map uses adaptive Gaussian thresholding on the clean reference (`blockSize=41`, `C=15`), a 3 × 3 near-print dilation and boundary ambiguity. Clean-reference pixels, truth maps, page identity, raw coordinates and source-group identity are **not CNN input channels**.

## Sampling and splits

- Seed: **42**.
- Stable supervised sample: at most **25,000 centres per page per class** for labels 0 and 1.
- Preserve the full eligible-pixel manifest for held-out whole-page scoring.
- Cross-validation is separated by **source group**, never random pixel patches across related pages.
- A single-source dataset such as the four Doyen pages is suitable for a technical smoke test only, **not** a generalisation claim.

## Storage contract for the current S3 builder

The Hugging Face Space's S3-backed dataset builder stores compact page arrays rather than permanently materialising every patch. Expected files include:

```text
COMMIT.json
dataset_manifest.json
observable_lock.json
stable_training_sample.parquet
eligible_pixel_manifest.parquet
observable_channel_cache/<page>/observable_channels.npz
observable_channel_cache/<page>/eligible_centres.npz
```

Object hashes in `COMMIT.json` and semantic array hashes in `observable_lock.json` should be verified before training. `observable_channels.npz` must be read with `allow_pickle=False`.

## Dataset status and limitations

The initial Doyen dataset has ID:

`0ba41c9cd34951609fb7b8b671bccfcf85a7be5eb7288a8bb48a4226a7d26ff7`

The recorded integrity audit passed on four pages. A Page 01 implementation-replay audit reported matching channels, coordinates and labels, but this is **not** an independent validation against every historical frozen V8.2F training artefact. Training readiness and model promotion remain blocked until the relevant development and independent safety gates are met.

## Source basis

- `28_V8_2_Development_Whole_Page_Experiment.txt`: ordered channels, 33 × 33 tensors, sampling, label rules and training contract.
- `V8_2_Development_Whole_Page_Experiment_Decision_Record.docx`: source-group OOF and separation of development from model freezing.
- `Observed_Print_Classifier_PreRegistered_Commissioning_Specification_v1.1.docx`: candidate/label and safety constraints.
- `17_V7_8_Rebuilt_Independent_Data_Builder_Cached_Registration.txt`: canonical mask and geometry semantics.

**Governance:** Development-only evidence; no clean-truth inference input and no automatic production promotion. Repository owner must supply the actual dataset license and access conditions before public distribution.
