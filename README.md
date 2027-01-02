---
title: Music Annotation HF-07.0
emoji: 🎼
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
license: mit
---

## Names in the application

The interface calls the YOLO annotation detector **annotation detection**,
`p_print` **print detection**, `p_remove` **residual removal**, and A5_N88
**contextual cleanup**. Existing API routes, dataset identifiers, and model
artifacts retain their technical names.

## Annotation detection: whole-page QA

Do not delete S3 tiles to restart QA. The Training Library reconstructs pages
from ingestion manifests, including nested tile geometry, and can recover missing
page IDs and offsets from the ingestion layout
`<sample_id>/dataset/images/candidates/<sample_id>_y<offset>_x<offset>.jpg`.
The sample ID must be a 64-character lowercase hexadecimal content ID.
The ingestion ledger verifies tile counts when a manifest is missing.
Unknown filenames, unverified coverage, and incomplete tile sets remain blocked; restore
their missing tiles or provenance rather than deleting source data.

New YOLO ingestion stores one complete page and its authoritative mask as a
whole-page candidate. Review and correct the composed page mask in the Training
Library; approving the page creates the overlapping 640-pixel training tiles
and their segmentation labels in the same dataset commit. Whole-page source
images are excluded from training releases, so only approved generated tiles
are eligible. The new ingestion ledger is separate from the legacy tile
ingestion ledger; ingest legacy source pages again to create whole-page records
rather than migrating old tile datasets.

Use **Review whole page → Correct page mask** to paint or erase annotations.
The correction is staged locally; **Save** crops it into every child tile and
regenerates its training labels,
including overlaps, and approves the page in one commit. Protected holdouts
cannot be corrected. Save or discard conflicting tile/page decisions first.
Enclosed erasures are preserved in training labels by bridging interior contours
into the annotation's polygon, keeping each connected annotation as one instance.
Training's normal polygon resampling and mask downsampling may reduce very small
holes; the saved corrected PNG remains the exact annotation.

The print detection trainer resumes from verified completed folds through
**Saved runs → Resume**. An interrupted final model starts again after the
completed OOF run; partial epochs are not saved. Like residual removal, its
worker lock is process-local: operate only one trainer replica against a run
at a time, including during deployment or restart.

The residual removal T1 trainer prepares the next batch of CPU patches while
the current batch trains on CUDA. Patch extraction uses sliding-window views
of padded pages rather than a full materialized patch cache. Its epoch timing
records report `patch_cpu_seconds` as total preparation time and `batch_wait_seconds` as
consumer time waiting for batches; preparation can overlap transfer and GPU
compute, so these durations must not be added together. The bounded prefetch
holds at most one prepared batch ahead. During training, the status shows
completed batches out of the epoch total for both OOF folds and the whole
model. Held-out scoring remains serial.
T1 offers opt-in CUDA FP16 mixed precision with gradient scaling via its
training checkbox or the `mixed_precision` API field. It creates a separate
run identity and remains enabled when resuming; compare validation outcomes
as well as wall time. Held-out scoring remains FP32.

All three trainers use the shared GPU lock and show live loss while an epoch
is running. Their CPU prefetch workers pin training inputs and labels for
non-blocking CUDA transfers; the existing bounded prefetch and GPU lock remain
in place. CPU-only training does not pin memory. They keep detached batch
losses on the GPU and read their weighted
mean only for live updates and at epoch end. p_print holds the shared GPU lock
for an entire training epoch and synchronizes before releasing it; other
cooperating GPU workloads must wait until the epoch ends. N88 holds the lock for each model's
training and held-out scoring. Status snapshots are uploaded by a background
worker, with pending updates coalesced and final status written last. Upload
failures are logged and exposed in the local job's `status_upload_error` until
a later status upload succeeds. Epoch timing records are still uploaded
synchronously.

CUDA timing records include progress callback and other
serial wall time, plus stream intervals sampled on the first batch and every
64 batches thereafter. The `cuda_profile_*_stream_seconds` fields are totals
for those sampled batches, not the whole epoch; stream intervals may include
idle time. Samples are read after the epoch loss readback rather than
synchronizing each sampled batch.

`cuda_compute_host_seconds` measures host time submitting compute work and
replaces the old synchronized `gpu_compute_seconds`. The
`cuda_host_forward_seconds`, `cuda_host_backward_seconds`, and
`cuda_host_optimizer_seconds` fields measure host time in those calls and are
components of `cuda_compute_host_seconds`. These values can include implicit
waits, not just CPU execution. `cuda_loss_readback_seconds` is part of `loss_reporting_seconds` and includes
waiting for pending GPU work. For T1 it measures the final epoch readback;
live-loss reporting has been removed so progress updates do not read CUDA
losses during batches. `cuda_loss_readback_seconds` includes only the final
epoch readback. T1 reports `progress_status_callback_seconds` as part of
`progress_callback_seconds`; status uploads run in the background. p_print
also reports
`cuda_host_guard_sync_wait_seconds` for the synchronization needed to release
its GPU lock. Transfers may also wait for earlier GPU work, so neither the
host compute nor transfer timings are directly comparable with older records.

The print detection trainer also gathers patches from sliding-window views.
Its epoch timing records report `page_cache_hits`, `page_cache_misses`,
`page_cache_evictions`, `page_load_seconds` (including archive access,
decompression, and padding), and `patch_extract_seconds`. These preparation
times overlap training and are included in `collate_cpu_seconds`, not added
to wall time. The padded-page cache defaults to 10 pages and 1024 MiB; set
`PPRINT_MAX_RESIDENT_PAGES` and `PPRINT_PAGE_MEMORY_LIMIT_MB` before starting
the application to adjust both limits. Increase them only if misses and
evictions indicate pressure and sufficient RAM is available.
Evicted pages can be reopened from a local read-only memory-mapped cache of
padded channels, avoiding repeated archive decompression and padding without
materializing all training patches. This provider-local cache is deleted when
the provider closes. `PPRINT_PADDED_DISK_LIMIT_MB` bounds its retained files
(4096 MiB by default); least-recently-used pages are removed when necessary.
Allow additional disk space for compressed archives and one page being built.
`padded_disk_hits`, `padded_disk_builds`, and `padded_disk_evictions` in epoch
timings show whether this cache is effective. Memory mapping does not eliminate
OS page-cache usage or the RAM needed to prepare the first copy of a page.
The contextual cleanup trainer uses views for interior patches and retains
reflected extraction at page edges; its memory-mapped page cache remains bounded.

# MART incumbent and challenger pack review

The menu's **6. Incumbent vs challenger pack review** opens the CPU diagnostic
runner and displays whole-page outputs with a before/after slider, zoom and
proxy metrics. It requires `MART_B05_DIAGNOSTICS_ENABLED=1`, the frozen runtime
assets and a published paired-scan lock, page and source group. Job state is
process-local and is lost on restart. The page replays three lineages: B0, the
original frozen pack pinned by `frozen/mart_b0_original_pack.json`; current
production, from the application's configured models; and, when selected, a
challenger pack trained from one matching p_print run through p_remove and
N88. C0 is an exact copy of current production, and challenger deltas are
measured against C0. B4 and B5 use truth at inference and cannot be deployed.

Quick pack review requires all three challenger runs and strict p_print and
p_remove lineage matches. Legacy runs without recorded p_print identity are
available only for advanced component diagnostics; advanced mode retains
individual B1–B5 and C1–C3 comparisons. An optional separately trained N88
without p_remove provides advanced comparisons, but those differences also
include retraining effects. Challenger models use provisional labels, and
review sources may overlap training; the page does not verify independence or
authorize promotion.

The N88 trainer can add p_remove OOF probability and availability channels.
Source locks, page identities and folds are verified; N88 development-fold
metrics are exploratory because upstream training is not nested inside those
folds and OOF calibration can indirectly use held-out group information.
The page does not verify review-source independence or authorize
promotion. Use separately reserved sources for independent final review.

For an already committed N87 release, `POST /api/a5-native/build-n88-provisional-labels`
with JSON `{"release_id":"..."}`
replays the paired registration and saves provisional post-lock labels. Its
manifest identifies the clean-coordinate adaptation, observed coverage, and
whether registration-review evidence was recorded in the original batch lock.
Legacy N87 releases without a selected-page field use their committed manifest
roster, verified against the paired source lock. Affine rescues are replayed
with their original linear-interpolation method; registration must still match
the committed aligned image exactly.
Pages without supervised candidates are skipped and reported. If every page is
skipped, no label release is created and the result reports `NO_SUPERVISED_PAGES`.
New N87 runs read only the observed image and reviewed mask before their
evidence is committed; older runs do not record that stronger guarantee.
These labels are not a
training-ready dataset: registration, label quality and source-group eligibility
still require audit. This endpoint does not train a model.

Page **4D · Contextual cleanup trainer** provides the UI for that label build,
source-group cohort creation and the Notebook 88 12-channel CNN trainer. It
requires at least three verified source groups, compatible frozen N87 model
fingerprints and CUDA. PRINT/ANNOTATION samples are capped per page and class;
UNCERTAIN pixels are excluded from loss. Fold checkpoints and calibrators plus
an in-sample whole-development model are committed to S3. Results and threshold
counts are development-only and describe the sampled, heuristic-labelled
population; they are not promotion evidence. Page 6 can stage these committed
models for visualization, but replay remains CPU-bound and development-only.

# Music Annotation Removal Tool - HF-07.0

Add in paired scan page ingestion - A5_N88 trainer will require annotated/clean scan pairs to train.  These are not otherwise available through the 'normal' ingestion route as the MART starts from the position that it needs to clean the annotated music, and no clean version exists.

Paired scan ingestion and review are separate pages. Select clean and returned
images or PDFs, preview their pages, and match each clean page to one returned
page by dragging thumbnails or using the dropdowns. Unique matching filename
stems are suggested; PDF page suggestions also require matching PDF names and
page numbers. Every page must be paired before import. Uploads are limited to
35 MB per file and 100 pages per set. Processing runs in the background; the
review page retains registration rescue and mask approval. Its batch summary
shows processing status and refreshes while work is queued or running; use
Resume Processing to queue unfinished draft pages. The ingestion worker starts
with the application and requires the configured Hugging Face S3 storage.
The review page also shows publication readiness and provides Finish & Publish.
Registration first tries full-page matching, then a tiled matching proposal.
Tiled proposals require explicit visual acceptance; if unsuccessful or rejected,
manual registration rescue remains available. Existing failed draft pages can
be queued for the tiled attempt from the review page.

When creating a batch, select its intended use rather than encoding it in the
batch name. General model training sources can feed the other training paths;
P-print sources can be marked for Final CNN training, calibration, threshold
selection, or incumbent comparison. Calibration, threshold, and comparison
sources are recorded in the immutable release and blocked from training
cohorts; P-print final assessments require comparison-designated sources.
For historical P-print datasets with unspecified purposes, open the P-print
trainer dataset list, select an intended use for each source group, and save
the designation. Review the selections carefully: they are permanent, tied to
the dataset's committed observable lock, and do not alter the original release.
The same source group must have the same purpose across selected datasets.

# Music Annotation Removal Tool - HF-06.1 Alpha

Bug fixes. 
Preparing to deploy to BETA

The application menu shows Hugging Face Space status and the application's
processing device (CPU or GPU). Status is checked when the menu opens and
every 15 seconds while it remains open; the device describes the application
server, which may differ from the configured Space when running locally.

### Hardware switching

The menu can request CPU Basic or paid T4 Small hardware. A switch restarts
the Space and can interrupt jobs; the operator must confirm this and enter
the operator password. GPU requests include a 900-second inactivity sleep.
The independent GitHub Actions controller verifies the running hardware and
sleep setting and, if GPU verification fails, requests and verifies CPU
rollback. The menu shows the controller result when reopened in the same
browser tab. If the controller is cancelled, cannot start, or cannot complete
rollback, check Hugging Face settings immediately; rollback is not guaranteed.
Closing the menu avoids status polls that may prevent inactivity sleep.

After merging the controller workflow to `main`, configure:

- In GitHub Actions secrets: `HF_HARDWARE_TOKEN`, a Hugging Face token allowed
  to manage the Space, and `HF_HARDWARE_SPACE_ID` in `owner/name` form.
- In the Space secrets: `HF_HARDWARE_OPERATOR_PASSWORD`, a unique random
  password of at least 24 characters, and `HF_HARDWARE_GITHUB_TOKEN`, a
  fine-grained GitHub token restricted to this repository with Actions
  read/write permission. Set `HF_SPACE_ID` to the same Space ID.

The password is required for every request. Failed attempts are limited per
application process; use a strong password and HTTPS. Protect the GitHub token:
Actions write access can dispatch other workflows in this repository. Changes
to the controller workflow on `main` can use its Hugging Face secret, so
restrict who can modify that branch. GitHub Actions availability, billing and
minutes limits apply independently of Hugging Face.

# Music Annotation Removal Tool - HF-06.0

Model evaluator now working.  Redesigned UI for model trainer, model evaluator.  
Redesigned UI for dataset_ingestor including adding thumbnails.

# Music Annotation Removal Tool - HF-05.6 

UI updates and bug fixes

# Music Annotation Removal Tool - HF-05.5 

Re-written back end to accelerate annotated image cleaning.  Cached A5 models through A5N88Runner class.  Avoided a1 creating routes and telea images where these were already created by v8_9_operator.

# Music Annotation Removal Tool - HF-05.4 

Added in hamburger navigation menu and removed existing clumsy/inconsistent navigation buttons.
Completed adding in YOLO trainer functionality

# Music Annotation Removal Tool - HF-05.3

Starting to add in YOLO trainer funcionality

# Music Annotation Removal Tool - HF-05.2

Updates to YOLO review tool.  Accept functionality amended and 'quarantine for later review' functionality added.  Adds an 'amend mask' functionality.

Testing suite not yet up and running.

# Music Annotation Removal Tool - HF-05.1 

Add testing and YOLO review

# Music Annotation Removal Tool - HF-05.0 

Re-engineer the workers to split between service_executive and heavy_worker.  Should make UX more friendly.

# Music Annotation Removal Tool - HF-04.13 

Add
- Delete batches
- Restyled buttons so they animate when pressed
- Skip back to step 1 when you get bored of the batch you are running


# Music Annotation Removal Tool — HF-04.12 

Add in 'resume batches' functionality from the start page, as well as uploading a new file.  This allows a user to come back to previously started batches rather than 'wasting' them.  Batches clear when the HF Space is restarted.

# Music Annotation Removal Tool — HF-04.11 

Changes to UI
- Mask image is fit to width not fit to page, plus centered in the review box rather than left aligned
- Click on final annotated/clean images to bring up full size versions.
- Fixed earlier issues with multi-page document review flow.  Now review all masks and then review all clean pages. This accelerates review speed as YOLO can run next page(s) whilst current mask being reviewed.

# Music Annotation Removal Tool — HF-04.10 

Output clean files as pdfs.  Output batch inputs as single batch outputs (rather than individual files).

# Music Annotation Removal Tool — HF-04.9 

Add in multi-page document consumption

# Music Annotation Removal Tool — HF-04.8 Beta

HF-04.8 Alpha is an experimental Hugging Face deployment, building on HF-04.7 Alpha to add in pdf uploads/downloads, change the UI styling to match more closely to https://library.bandsync.co.uk.

Currently pdf upload only 'sees' page 1 of the pdf file - multi-page pdf to follow in a later release.

# Music Annotation Removal Tool — HF-04.7 Beta

HF-04.7 Alpha is an experimental Hugging Face deployment for testing the **Notebook 88 A5 contextual safe-cleanup lineage** against the existing Notebook 87 A1 correction path.

This Alpha is deliberately separate from the frozen colleague-facing Beta Space. It is a development/test environment, not a production release.

## Current correction pipeline

The application retains the Docker/FastAPI mobile mask-review workflow and uses the following correction sequence:

1. Run the frozen YOLO annotation detector to create a draft mask and confidence map.
2. Allow the user to review and edit the undilated annotation seed mask.
3. Run the frozen V7.8/V8.9-derived correction machinery through **Notebook 87 A1**.
4. Treat the authoritative V7.8 `AMBIGUOUS` population as the candidate population for A5-N88.
5. Run the original Notebook 88 CNN/checkpoint and isotonic-calibrator artefacts through the Alpha `a5_n88_operator.py` adapter.
6. For A5-N88 `CLEAN` decisions, replace the A1 pixel with the local paper estimate.
7. For every non-CLEAN pixel, retain the exact Notebook 87 A1 byte.
8. Assert that pixels outside the authoritative removal mask remain identical to the observed input page.

Conceptually:

```text
Annotated page
     │
     ▼
YOLO draft mask
     │
     ▼
Human-reviewed authoritative seed mask
     │
     ▼
Notebook 87 A1
     │
     ▼
A5-N88 contextual safe cleanup
     │
     ├── CLEAN     → local paper estimate
     │
     └── otherwise → exact A1 byte
     │
     ▼
A5-N88 corrected Alpha output
```

## A5-N88 identity

The previous HF application used an A5-v1 lineage derived from the later observed-print/restoration work. HF-04.8 Alpha intentionally removes that production-path nomenclature and tests the earlier Notebook 88 cleanup model instead.

The Notebook 88 artefacts are kept under:

```text
frozen/a5_notebook88/
├── models/
├── calibrators/
├── channel_schema.json
├── experiment_identity.json
├── fold_map.csv
├── model_inventory.csv
├── calibrator_inventory.csv
└── notebook88_verdict.json
```

The original `.pt` model checkpoints and `.joblib` isotonic calibrators are copied unchanged from the Notebook 88 run. They are loaded directly at runtime. They are not retrained, refitted, recalibrated or re-saved by the HF application.

## Alpha inference adaptation

Notebook 88 persisted source-group out-of-fold models rather than a single all-development deployment model. A genuinely new Hugging Face upload has no historical held-out fold assignment.

For this Alpha experiment, `a5_n88_operator.py` therefore applies the available Notebook 88 fold models and their matching calibrators and combines the calibrated probabilities using the configured Alpha ensemble rule.

This is an **HF Alpha inference adaptation**. It should not be interpreted as evidence that Notebook 88 itself froze or approved this deployment rule.

Current Alpha configuration:

```text
CLEAN threshold:       0.995
Minimum CLEAN run:     2 pixels
Ensemble reducer:      mean
Operational output:    A5-N88
Fallback:              exact Notebook 87 A1
Outside-mask changes:  prohibited
```

## Notebook 88 channel contract

The frozen Notebook 88 `channel_schema.json` remains authoritative. The HF adapter maps the schema names onto the corresponding runtime arrays rather than modifying the frozen schema.

The Notebook 88 input families include:

```text
observed image
local-normalised image
reviewed/authoritative mask
mask depth
AMBIGUOUS route
annotation probability
print-probability value
print-probability availability
observed edge
horizontal support
vertical support
compact support
```

Clean reference imagery is not used at runtime.

## Output and diagnostics

For each authorised page the application writes:

```text
annotated_page.png
reviewed_authoritative_seed_mask.png
a1_corrected.png
a5_n88_corrected.png
operational_corrected.png
a5_n88_decision_overlay.png
a5_n88_live_pixel_diagnostics.csv
a5_n88_final_clean_diagnostics.csv
a5_n88_diagnostic_export_manifest.json
operational_correction_audit.json
whole_page_review.json
training_evidence_upload.json
package_manifest.json
```

The A5-N88 decision overlay uses:

- **Green** — final A5-N88 CLEAN pixels.
- **Yellow** — eligible pixels retained as Notebook 87 A1.

The whole-page review screen displays the operational A5-N88 corrected Alpha result. Diagnostic links separately expose Notebook 87 A1, A5-N88, the operational output and the A5-N88 decision overlay.

## Review and evidence packaging

A completed Alpha page requires explicit whole-page approval before packaging. The review record separately records approval of:

- the authoritative mask;
- the Notebook 87 A1 result; and
- the A5-N88 operational result.

Evidence is staged in a request-unique temporary directory, uploaded to the configured Hugging Face S3-compatible storage bucket, verified, and committed using `COMMIT.json` as the completion marker. Temporary staging directories are deleted after the upload attempt.

Required S3 configuration is supplied through Hugging Face Space secrets/variables, including the access key and secret access key used by `final_evidence_upload.py`.


## Installation

### Prerequisites

For local development, install:

- Git;
- Docker Desktop or Docker Engine with the Compose plugin;
- sufficient disk space for the frozen YOLO and A5-N88 artefacts;
- an NVIDIA GPU and NVIDIA Container Toolkit only if local CUDA inference is required.

CPU execution is supported by the application, but A5-N88 and YOLO inference will be slower than CUDA execution.

### Required repository content

Before building, verify that the repository contains at least:

```text
app/
├── main.py
├── store.py
├── yolo.py
├── a1_operator.py
├── a5_n88_operator.py
├── final_evidence_upload.py
├── static/
│   ├── app.js
│   └── style.css
└── templates/
    └── index.html

frozen/
├── yolo_detector/
│   └── best.pt
├── v8_9/
│   └── v8_9_operator.py
└── a5_notebook88/
    ├── models/
    ├── calibrators/
    ├── channel_schema.json
    ├── experiment_identity.json
    ├── fold_map.csv
    ├── model_inventory.csv
    ├── calibrator_inventory.csv
    └── notebook88_verdict.json
```

The exact internal contents of `frozen/a5_notebook88/` must agree with the loader and inventory checks in `a5_n88_operator.py`. Do not substitute placeholder checkpoints or regenerate calibrators during installation.

### Local Docker installation

Clone the repository and enter its root directory:

```bash
git clone https://github.com/debolton/MusicAnnotationProject.git
cd MusicAnnotationProject
```

Build the image:

```bash
docker build -t music-annotation-hf070 .
```

Create a local environment file for secrets. Do not commit it:

```bash
cat > .env <<'EOF'
HF_S3_NAMESPACE=debolton
HF_EVIDENCE_BUCKET=MusicAnnotationProject-storage
HF_S3_PREFIX=music_annotation_evidence
HF_S3_REGION=us-east-1
HF_S3_ENDPOINT_URL=https://debolton.s3.hf.co
HF_S3_ACCESS_KEY_ID=replace_with_hf_s3_access_key
HF_S3_SECRET_ACCESS_KEY=replace_with_hf_s3_secret_key
EOF
```

Run the container:

```bash
docker run --rm \
  --env-file .env \
  -p 7860:7860 \
  music-annotation-hf070
```

For an NVIDIA-enabled local container, add the GPU flag only after the NVIDIA Container Toolkit is installed:

```bash
docker run --rm \
  --gpus all \
  --env-file .env \
  -p 7860:7860 \
  music-annotation-hf070
```

Open:

```text
http://localhost:7860/
```

### Local Python installation

Docker is the supported deployment path. A direct Python environment is useful for debugging but may differ from the deployed container.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the application from the repository root:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

If the repository uses a different import package or entry point, use the module path declared in the `Dockerfile` rather than inventing a second launch contract.

## Configuration

### Required Hugging Face Storage variables

Evidence packaging requires valid write-enabled Hugging Face S3-compatible storage credentials:

| Variable | Required | Purpose |
|---|---:|---|
| `HF_S3_NAMESPACE` | Yes | Hugging Face user or organisation owning the bucket |
| `HF_EVIDENCE_BUCKET` | Yes | Bare bucket name, without namespace or `s3://` |
| `HF_S3_ACCESS_KEY_ID` | Yes | Write-enabled Hugging Face S3 access key, normally beginning `HFAK` |
| `HF_S3_SECRET_ACCESS_KEY` | Yes | Matching Hugging Face S3 secret |
| `HF_S3_ENDPOINT_URL` | No | Defaults to `https://<namespace>.s3.hf.co` when blank |
| `HF_S3_REGION` | No | Defaults to `us-east-1` |
| `HF_S3_PREFIX` | No | Remote object prefix; defaults to `music_annotation_evidence` |

`HF_EVIDENCE_BUCKET` must be the bare bucket name. Do not set it to `namespace/bucket`, an endpoint URL or an `s3://` URI.

### Application constants

The Alpha behaviour is controlled in `app/main.py` and the A5-N88 configuration loader. The principal values are:

```python
A5_N88_APPLY_TO_OPERATIONAL_OUTPUT = True
clean_threshold = 0.995
minimum_clean_run = 2
ensemble_reducer = "mean"
```

Changing any of these values creates a different experimental policy. Update the application version, policy identity, tests and README rather than silently changing a deployed Alpha.

## Deployment to Hugging Face Spaces

### Space configuration

Create or use a Docker Hugging Face Space with:

```yaml
sdk: docker
app_port: 7860
```

The README front matter already supplies those values.

For Spaces DEV mode, the image includes the required development tools and
places the writable application source in `/app` as UID 1000. `/code` remains
an alias for existing model paths. Startup still requires the configured S3
storage credentials.

### Repository deployment

Commit the application code, Docker files and required frozen artefacts to the Space repository:

```bash
git add app frozen Dockerfile requirements.txt README.md
git commit -m "Deploy HF-07.0"
git push
```

Large checkpoint files must comply with the repository's Git LFS and Hugging Face size rules. Track model artefacts with Git LFS where necessary:

```bash
git lfs install
git lfs track "*.pt"
git lfs track "*.joblib"
git add .gitattributes frozen/
git commit -m "Track frozen model artefacts with Git LFS"
git push
```

Do not commit S3 credentials, copied `.env` files, access tokens or secret URLs.

### Space secrets and variables

In the Space settings, add the following as secrets:

```text
HF_S3_ACCESS_KEY_ID
HF_S3_SECRET_ACCESS_KEY
```

Add these as variables or secrets according to your deployment policy:

```text
HF_S3_NAMESPACE
HF_EVIDENCE_BUCKET
HF_S3_ENDPOINT_URL
HF_S3_REGION
HF_S3_PREFIX
```

After deployment, inspect the build logs for missing Python packages, unavailable frozen artefacts, checkpoint/schema mismatches or startup-evidence failures.

### Deployment verification

Check these endpoints after every build:

```text
GET /
GET /health
GET /startup-evidence-status
GET /startup-evidence
```

`/health` should report, at minimum:

```text
ok: true
version: HF-07.0
operational_output_stage: A5_N88
a5_n88_applied_to_operational_output: true
```

`/startup-evidence` is expected to fail closed with HTTP 503 when mandatory commissioning evidence is absent or the startup verdict is not PASS.

## Testing

Testing is divided into static checks, API smoke tests, correction-contract tests and a manual end-to-end review.

### 1. Static checks

Compile the Python sources:

```bash
python -m compileall app
```

Check JavaScript syntax with Node.js when available:

```bash
node --check app/static/app.js
```

Build the Docker image from a clean state:

```bash
docker build --no-cache -t music-annotation-hf070-test .
```

### 2. Health smoke test

With the application running locally:

```bash
curl --fail --silent http://localhost:7860/health | python -m json.tool
```

Confirm:

- `ok` is `true`;
- the application version is HF-07.0;
- the operational stage is `A5_N88`;
- A5-N88 is applied to operational output;
- the bundle and policy identities are non-null;
- the device is the expected `cpu` or `cuda` value.

### 3. UI smoke test

Open the root page and verify:

1. The page identifies the result as **A5-N88 corrected (Alpha)**, not V8.9 or A5-v1.
2. Uploading an image shows the detector loader.
3. The red mask overlay appears and remains aligned with the source image.
4. ADD, ERASE, UNDO, FIT and zoom controls work.
5. Authorisation produces the original and operational corrected pages.
6. Diagnostic links open A1, A5-N88, operational and decision-overlay images.
7. Approval records `mask_status`, `a1_status` and `a5_n88_status` as `approved`.
8. Packaging exposes a download link only after successful remote evidence commitment.

### 4. API end-to-end smoke test

Use a small representative annotated test page. Replace the filename below with an actual test fixture:

```bash
curl --fail \
  -F "file=@tests/fixtures/annotated_test_page.png" \
  http://localhost:7860/api/session
```

Capture the returned `session_id` and `batch_id`, then run:

```bash
curl --fail -X POST \
  "http://localhost:7860/api/session/${SESSION_ID}/authorise-mask"
```

Approve all three reviewed stages explicitly:

```bash
curl --fail -X POST \
  -H "Content-Type: application/json" \
  -d '{
    "status": "approved",
    "note": "README end-to-end smoke test",
    "mask_status": "approved",
    "a1_status": "approved",
    "a5_n88_status": "approved"
  }' \
  "http://localhost:7860/api/session/${SESSION_ID}/approval"
```

Approval commits evidence immediately. When all pages in the batch are approved,
the final approval response includes `pdf_url`; completed PDFs are also listed by
`/api/batches/recent-clean`. Download the PDF using the `batch_id` returned by
the upload:

```bash
curl --fail \
  "http://localhost:7860/api/batch/${BATCH_ID}/clean.pdf" \
  --output cleaned.pdf
```

### 5. Correction-contract assertions

For every authorised test page, verify the audit reports zero for:

```text
a5_n88_outside_mask_drift
a5_n88_non_clean_a1_regression
a5_n88_clean_not_equal_paper
```

The corresponding array-level requirements are:

```text
eligible_a5_n88 == authoritative_mask AND V7.8_AMBIGUOUS
clean_mask is a subset of eligible_a5_n88
A5-N88 CLEAN bytes equal the paper estimate
A5-N88 non-CLEAN bytes equal Notebook 87 A1
A5-N88 outside-mask bytes equal the observed page
operational output equals A5-N88 when the Alpha switch is enabled
```

A failure in any of these conditions invalidates the page output. Do not downgrade it to a warning.

### 6. Approval evidence and batch output

For each approved page, verify the response reports a stored evidence receipt and
that `approval_manifest.json` records the approved review and model bundle.
After every page is approved, verify the final approval response reports
`batch_complete: true` and a non-null `pdf_url`. The completed PDF is available
from `/api/batch/{batch_id}/clean.pdf` and listed by `/api/batches/recent-clean`.

### 7. Manual A1 versus A5-N88 acceptance test

For representative annotated pages, compare:

```text
/api/session/<sid>/diagnostic/a1
/api/session/<sid>/diagnostic/a5_n88
/api/session/<sid>/diagnostic/decisions
```

Review at identical scale and record:

- whether A5-N88 removes residual annotation left by A1;
- whether A5-N88 damages staff lines, stems, noteheads, text or other printed notation;
- whether changes are materially visible at whole-page scale;
- whether yellow fallback regions correctly retain A1;
- whether green CLEAN regions are plausible paper replacement rather than print removal.

This is an Alpha evaluation. A visually promising page does not by itself authorise production promotion.

### 8. Regression test expectations

A release candidate should fail closed when any of the following occurs:

- required model, calibrator or schema artefact is missing;
- channel order or page shape does not match the frozen contract;
- probabilities are non-finite on eligible pixels;
- output changes outside the authoritative mask;
- non-CLEAN output differs from A1;
- CLEAN output differs from the paper estimate;
- approval is incomplete;
- evidence upload cannot be verified;
- the completed batch PDF cannot be generated;
- startup commissioning evidence is incomplete or reports FAIL.

## Operational troubleshooting

| Symptom | Likely cause | Check |
|---|---|---|
| Result screen still says V8.9 | Stale `index.html` or cached frontend asset | Confirm the heading says `A5-N88 CORRECTED (ALPHA)` and hard-refresh |
| Loader markup appears as text | `status()` is using `textContent` without explicit HTML mode | Use `status(message, { html: true })` only for trusted markup |
| Packaging says A5-N88 is `not_reviewed` | Frontend did not submit `a5_n88_status: approved` | Inspect `whole_page_review.json` and the approval request body |
| Approval reports incomplete output | A page is not approved or evidence could not be committed | Inspect the approval response and per-page `approval_manifest.json` |
| S3 client rejects endpoint | HTML or malformed text stored in `HF_S3_ENDPOINT_URL` | Use a plain URL or leave it blank for namespace-derived default |
| Bundle ID is null | Configuration has no bundle ID or manifest fallback | Use `config.bundle_id or A5_N88_BUNDLE_DIR.name` |
| Diagnostic links return 404 | Frontend still uses obsolete A5-v1 diagnostic keys | Use `a1`, `a5_n88`, `operational`, and `decisions` |


## Historical HF stages

### HF-04.2

Introduced the Docker/FastAPI application while retaining the HF-04.0 mobile mask editor. The historical backend was tied to the later Notebook 91/A5-v1 lineage.

### HF-04.3

Added mandatory startup replay/equivalence evidence and diagnostic comparison of HF-generated structural channels against historical reference arrays.

### HF-04.4

Added the `/startup-evidence` endpoint for downloading the startup commissioning evidence package. The route fails closed when required evidence is unavailable.

### HF-04.8 Alpha (historical)

HF-04.8 Alpha introduced the deliberate lineage change:

```text
A5-v1 / Notebook 91 observed-print-restoration semantics
                         ↓
                    removed from Alpha

Notebook 88 contextual safe-cleanup artefacts
                         ↓
                 integrated as A5-N88
                         ↓
          tested after Notebook 87 A1
```

The objective was to determine empirically whether Notebook 88 improves on A1 for production-like annotated pages without damaging printed notation.

## Status and limitations

HF-07.0 adds development training and whole-page challenger visualization, but
does not promote a model or establish independent validation.

The available evidence does **not** establish that Notebook 88 passed its
original development safety gates, nor does it constitute a production
promotion decision. The project history requires challengers to remain
separately versioned, preserve the incumbent, and avoid automatic promotion.

Trainer outputs and C0–C4 replays remain development-only; they should be
reviewed against whole-page outputs and retained with their diagnostic
evidence.

## Software License — MIT

Copyright 2026 David Bolton

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
