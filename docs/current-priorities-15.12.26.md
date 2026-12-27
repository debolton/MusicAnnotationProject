# Music Annotation Project
## Development handover: 15 December 2026
**For resuming work on 16 December 2026**

**GPT-6 reasoning**

Today's outstanding work falls into two main areas:

1. **Fix the V8.9 `p_print` CNN trainer**, which appears stalled during its first training fold.
2. **Complete the paired-scan ingestion redesign**, so alignment runs in the background and individual registration failures enter a rescue queue.

The decisions are largely settled. The outstanding work is implementation, integration and testing.

**Important:** Several code packages were generated earlier, but the final changes discussed today have **not been successfully implemented or deployed**. Do not assume that an earlier ZIP contains the agreed fixes.

---

# 1. Priority 1: Fix the p_print CNN trainer

## 1.1 Current problem

The p_print trainer successfully passed its initial Doyen smoke test.

However, a subsequent full out-of-fold training run appears to have stalled.

**Affected job**

| Field | Value |
|---|---|
| Job ID | `4c2a3821fb1448cc9ebf8c9caff571e364867d86b7be43cea6806cdb129865b4` |
| Cohort ID | `6de8be19b757405c88b36f2833d6b0ce3257f9ad3bad74446a84a9f1de474c7a` |
| Source-group folds | 12 |
| Epochs per fold | 12 |
| Last reported fold | 1 |
| Last reported epoch | 0 |
| Progress | 0% |
| Last status update | 15 December 2026, 14:09:58 UTC |
| CPU utilisation | Approximately 25% |
| GPU utilisation | 0% |

The run had not advanced after approximately half an hour.

### Working diagnosis

**The leading hypothesis is inefficient S3 data loading and repeated full-page decompression.**

The existing trainer loads compressed page arrays from S3 through a provider with a very small in-memory cache.

During training, the PyTorch dataset requests individual patches. As different pages are encountered, previously loaded arrays may be evicted and subsequently downloaded again.

This could explain why the GPU remains idle.

However, the diagnosis has not been confirmed through detailed timing or S3 request logs.

**Confidence: 85% that the data-loading design requires improvement; 70% that it explains this particular stall.**

## 1.2 Agreed code changes

### A. Stage the dataset locally once

Modify `pprint_training_service.py` to:

1. Identify every page required by the selected cohort.
2. Download each `observable_channels.npz` archive from S3 once.
3. Verify its SHA-256 against the committed dataset inventory.
4. Save it to temporary local storage.
5. Use the local copies throughout all training folds.
6. Remove temporary files after completion or cancellation.

**Do not duplicate the datasets permanently in S3.**

The original V8.2 notebook already used preloaded page arrays during training, rather than repeated remote retrieval.

### B. Improve patch extraction

Modify `pprint_trainer.py` to:

- Read staged local arrays.
- Avoid repeatedly decompressing complete pages.
- Cache prepared/padded arrays within a defined memory budget.
- Extract 33 × 33 patches in bounded batches.
- Keep the existing 11-channel order and numerical precision.
- Preserve deterministic sampling and training behaviour.

The original V8.2 training contract specifies:

| Parameter | Value |
|---|---|
| Architecture | `TopologyCNN` |
| Channels | 11 |
| Patch | 33 × 33 |
| Batch size | 512 |
| Epochs | 12 |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Seed | 42 |
| Calibration | Cross-fitted isotonic |

These settings should remain unchanged during the performance fix.

### C. Add granular progress reporting

Modify `pprint_jobs.py` and the trainer callbacks.

The job status should distinguish:

| Stage | Required reporting |
|---|---|
| `STAGING_DATA` | Pages staged, total pages, bytes transferred |
| `PREPARING_CHANNELS` | Pages prepared, cache size |
| `TRAINING` | Fold, epoch, batch and total batches |
| `SCORING_OOF` | Pages and eligible pixels scored |
| `CALIBRATING` | Calibration fold progress |
| `PUBLISHING` | Artefacts saved and verified |
| `COMPLETED` | Committed run identity |

Add:

- `last_batch_utc`
- `last_progress_utc`
- `batch_duration_seconds`
- `gpu_memory_allocated_mb`
- `gpu_memory_reserved_mb`
- `s3_download_seconds`
- `decompression_seconds`

**A heartbeat must distinguish an active worker from actual training progress.**

### D. Improve cancellation

Cancellation must remain cooperative.

Check for cancellation:

- During data staging.
- Between training batches.
- Between epochs.
- Before OOF scoring.
- Before calibration.
- Before final S3 publication.

A cancelled run must not receive a successful `COMMIT.json`.

### E. Update the training interface

Modify `pprint_training.js` to display:

- Current processing stage.
- Page download progress.
- Fold and epoch.
- Current batch and total batches.
- Time since last actual progress.
- GPU memory.
- Cancellation status.
- A warning when progress has stopped.

Keep the existing separate training page at:

`/pprint-training`

## 1.3 Files supplied today

The latest five relevant files were provided individually:

1. `pprint_training.js`
2. `pprint_training_routes.py`
3. `pprint_jobs.py`
4. `pprint_trainer.py`
5. `pprint_training_service.py`

These should be treated as the **current deployed baseline**, rather than reconstructing the application from an older generated ZIP.

## 1.4 Required tests

Before another full OOF run:

- Verify that each required S3 archive is downloaded only once per job.
- Confirm all downloaded hashes.
- Test patch equality between the old and new loaders.
- Run a bounded training test and confirm GPU activity.
- Confirm progress updates during the first epoch.
- Test cancellation during staging and training.
- Test failure before final commit.
- Confirm that source-group separation remains unchanged.

**Acceptance criterion:** The trainer completes its first epoch with regular batch-level progress and without repeated S3 downloads of the same page arrays.

---

# 2. Priority 2: Complete paired-scan background ingestion

**Update, 27 December 2026:** The no-automatic-rescue policy below is superseded.
After a full-page registration failure, the worker now attempts tiled matching
and presents any resulting proposal for explicit visual acceptance. Manual
rescue remains available, and existing failed draft pages can be explicitly
queued for the tiled attempt. The original full-page thresholds are unchanged.

## 2.1 Current problem

The existing paired-scan ingestion application processes alignment synchronously inside HTTP requests.

It often processes approximately one page before the request times out.

The operator must repeatedly press **Resume Processing**.

A second problem is that difficult pages can cause the batch to fail rather than allowing subsequent pages to continue.

### Representative failure

**Page028**

The recorded registration failure was:

`RANSAC support insufficient: 758 / 1769`

The current registration acceptance requirement includes a 55% inlier-agreement threshold.

The decision was **not to weaken this threshold**.

Page028 is an example of a wider group of registration failures that should be measured before introducing alternative registration methods.

## 2.2 Agreed processing behaviour

### Background processing

The revised ingestion application must:

1. Accept and store the batch.
2. Return immediately with a batch/job ID.
3. Start background processing.
4. Process all remaining pages without further browser intervention.
5. Persist each completed page's result to S3.
6. Continue after individual page failures.
7. Support progress monitoring, pause, resume and cancellation.
8. Recover safely after an HF restart.

The existing S3 storage configuration must be reused.

### Registration rescue policy

**The decision is to collect failures first, not automatically rescue them.**

| Registration outcome | Required action |
|---|---|
| PASS | Continue to candidate-mask generation |
| FAIL | Enter `RESCUE_REQUIRED` |
| Other processing error | Record `FAILED_OTHER` |
| Already completed | Skip on resume |
| Awaiting rescue | Do not retry automatically |
| Human-approved rescue | Re-enter normal processing through a controlled future workflow |

This deliberately preserves the original registration standard.

## 2.3 Rescue queue

The existing ingestion HTML should display a rescue queue containing:

- Batch ID
- Page name
- Registration failure reason
- RANSAC match/inlier statistics
- Original clean/annotated image hashes
- Registration configuration identity
- Failure timestamp
- Current review status

The summary should show:

- Total pages
- Successfully registered
- Awaiting review
- Awaiting rescue
- Other failures
- Completed
- Remaining

A batch with unresolved registrations should finish as:

`COMPLETED_WITH_RESCUE_REQUIRED`

rather than failing outright.

### Critical safeguard

A rescue-queued page must **not** be included in a published training dataset.

Successful pages can remain available for review, but any partial publication must be explicitly identified and independently validated.

## 2.4 Restart recovery

The worker must persist progress after every page.

Required safeguards:

- No repeated processing of successfully completed pages.
- No automatic retry of registration failures.
- No duplicate processing by competing workers.
- Preserve existing S3 object identities and hashes.
- Reconcile interrupted page states before resuming.
- Preserve existing human review and mask-editing records.

A Python daemon thread alone is insufficient for reliable restart recovery.

**The final implementation must explicitly address worker ownership and recovery**, rather than assuming that storing JSON progress records in S3 makes the worker durable.

The historical V7.8 builder already demonstrates content-addressed registration caching and reuse of unchanged results.

## 2.5 Files requiring integration

The existing deployed ingestion application files include:

- `paired_scan_ingestion.py`
- `main.py`
- `storage.py`
- `workers.py`
- `config.py`
- Paired-scan ingestion HTML
- Paired-scan ingestion JavaScript
- Paired-scan ingestion CSS

The authoritative current versions were supplied during today's discussion.

### Required deliverable

One complete replacement ZIP containing all changed files, with their correct repository paths.

**Not another adapter-only package.**

It must preserve:

- Existing ingestion endpoints.
- Upload functionality.
- Registration settings.
- YOLO candidate generation.
- Mask editor.
- Review approvals.
- S3 publication.
- Downstream A5 compatibility.

## 2.6 Required tests

Use a small representative batch containing:

- One normally registering page.
- One registration failure such as Page028.
- One subsequent normally registering page.

Verify that:

1. Processing starts once.
2. The first page completes.
3. Page028 enters the rescue queue.
4. The next page continues automatically.
5. Progress remains visible.
6. Pause and resume work.
7. A simulated restart does not repeat completed pages.
8. The failed page is not automatically retried.
9. Existing review functionality remains operational.

**Acceptance criterion:** One difficult page no longer stops the batch or requires manual Resume operations for subsequent pages.

---

# 3. What must not change

These are established project constraints, not optional optimisations.

| Area | Requirement |
|---|---|
| Frozen V8.9 | Do not modify or replace the incumbent |
| YOLO | Keep annotation detection separate from correction safety |
| Reviewed masks | Remain authoritative |
| Clean reference | Labels and evaluation only, never inference |
| S3 | Preserve existing immutable releases |
| Registration | Do not relax the current acceptance threshold |
| Training | Preserve source-group separation |
| Model promotion | Never automatic |
| Validation | Fail closed on integrity or equivalence errors |

The project's production retraining policy explicitly requires frozen incumbents, independently assessed challengers and documented promotion decisions.

---

# 4. Implementation priorities for 16 December

| Priority | Task | Current status |
|---|---|---|
| **P0** | Cancel or establish final status of stalled p_print job | Unconfirmed |
| **P1** | Stage p_print arrays locally once per job | Not implemented |
| **P1** | Remove repeated S3 retrieval during training | Not implemented |
| **P1** | Add batch-level progress and heartbeat | Not implemented |
| **P1** | Test the improved trainer on a bounded workload | Not tested |
| **P2** | Integrate background worker into ingestion endpoints | Incomplete |
| **P2** | Isolate registration failures per page | Incomplete |
| **P2** | Add rescue queue to existing ingestion UI | Incomplete |
| **P2** | Implement and test restart recovery | Incomplete |
| **P2** | Produce complete ingestion replacement ZIP | Not delivered |

---

# 5. Existing work that should be retained

Do not rebuild the following unnecessarily.

### p_print datasets

The Doyen p_print dataset has already:

- Been generated and committed to S3.
- Passed the integrity/schema audit.
- Passed the Page 01 implementation numerical-equivalence replay.
- Supported a successful CNN smoke test.

Its dataset ID is:

`0ba41c9cd34951609fb7b8b671bccfcf85a7be5eb7288a8bb48a4226a7d26ff7`

### Existing trainer infrastructure

The following are already implemented and should be preserved:

- Separate `/pprint-training` page.
- S3 dataset discovery.
- Dataset inspection.
- Technical smoke test.
- Multi-release cohort selection.
- Source-group OOF training framework.
- S3 job status records.
- Cancellation endpoint.
- Progress polling.

The immediate requirement is to **repair the data-loading and monitoring implementation**, not rewrite the entire trainer.

---

# 6. Ready-to-use continuation instructions

The following can be pasted into a fresh Copilot conversation.

### Task A: p_print trainer

> We are continuing the Music Annotation Project from 15 December 2026.
>
> The Hugging Face p_print OOF trainer stalled at fold 1, epoch 0, with low CPU and zero GPU utilisation.
>
> I have supplied the current deployed versions of `pprint_training.js`, `pprint_training_routes.py`, `pprint_jobs.py`, `pprint_trainer.py` and `pprint_training_service.py`.
>
> Modify the complete files to:
>
> 1. Stage each required S3 `observable_channels.npz` archive locally once per training job.
> 2. Verify its SHA-256.
> 3. Eliminate repeated S3 downloads during patch extraction.
> 4. Use bounded local page caching.
> 5. Report progress for every training batch.
> 6. Add download, decompression, training and GPU-memory diagnostics.
> 7. Improve cancellation and failure handling.
> 8. Preserve the original 11-channel V8.2 CNN, source-group folds, calibration and model identities.
>
> Run appropriate tests and return one complete replacement ZIP containing all modified files.
>
> Do not provide patches or an incomplete integration package. Do not modify the frozen V8.9 operator.

### Task B: paired-scan ingestion

> We are continuing the Music Annotation Project from 15 December 2026.
>
> The current paired-scan ingestion application processes alignment synchronously, frequently timing out after one page.
>
> The current deployed Python, HTML, JavaScript and CSS files were supplied previously.
>
> Build a complete replacement that:
>
> 1. Runs alignment in the background.
> 2. Processes all pages without repeated Resume clicks.
> 3. Records progress in S3 after every page.
> 4. Continues after individual registration failures.
> 5. Places failed registrations in `RESCUE_REQUIRED`.
> 6. Does not automatically retry or rescue failed registrations.
> 7. Preserves the original registration thresholds.
> 8. Adds a rescue queue and batch statistics to the existing ingestion page.
> 9. Supports pause, resume, cancellation and safe restart recovery.
> 10. Preserves the existing mask editor, YOLO processing, review approvals and S3 release contracts.
>
> Return one complete deployable ZIP with all updated files and tests.
>
> Do not supply an adapter-only package or change the scientific registration criteria.

---

## Final position

**We have two implementation tasks, not two unresolved design discussions.**

The p_print trainer should be tackled first because the existing 12-fold training run is blocked.

The ingestion changes should follow, with the rescue queue deliberately collecting real-world failure evidence before any alternative alignment methods are introduced.

**Confidence: 99%** that this captures today's agreed requirements and reported failures. The exact deployed file versions and the current state of the stalled training job still require verification before replacement.

**Next question:** Can we establish a reproducible local-staging and batch-progress test for the p_print trainer before committing another full 12-fold GPU run?

---

# 7. Priority 3: Bring A5_N88 CNN training into operation and reengineer p_remove

## 7.1 Key dependency decision

**A fresh `p_remove` is a gate for evaluating a newly combined V8.9 correction challenger, not automatically a gate for fitting the A5_N88 CNN.** The three development streams should be separately versioned:

1. **A5_N88 CNN:** validate its own data contract and train a development challenger.
2. **`p_remove`:** define and construct a new residual-pixel training population from frozen V8.9 observable evidence, then train a separately versioned calibrated challenger.
3. **Combined evaluation:** run the frozen challengers together, demonstrate compatibility and assess whole-page safety against the frozen V8.9 incumbent.

The exact role of `p_remove` in A5_N88 feature generation and routing must be audited in the current N87/N88 code before claiming independence. If N88's labels or inference features depend on `p_remove`, freeze and record the incumbent provider identity and prevent challenger-output leakage into its own training data.

## 7.2 Current position as of 15 December 2026

- The S3-backed paired-scan ingestion and reviewed-mask evidence is the common source of truth.
- The A5_N87/N88 dataset-building branch has been under development in the existing A5 Native page; its actual latest committed dataset and readiness state must be verified rather than assumed.
- The `p_print` dataset branch has produced the Doyen dataset, passed integrity checks and a Page 01 implementation replay, and passed a technical CNN smoke test. Full source-group OOF training is currently stalled and must be repaired first.
- Historical `p_remove` lineage is known from Notebooks 45, 49R3, 49R4, 50 and 52F, but those historical M3 candidates depend on V8.2 strict OOF and V8.4 selected-group OOF decisions that the current HF ingestion does not reproduce.
- No new V8.9-derived `p_remove` training population, oracle-label dataset, validated challenger or combined A5_N88 + `p_remove` evaluation has been established.

## 7.3 Priority order and gates

| Priority | Task | Output / acceptance criterion | Dependency |
|---|---|---|---|
| **P0** | Fix the stalled `p_print` OOF trainer's S3 I/O, local staging and batch-level progress | First epoch advances; no repeated archive downloads; source-group isolation preserved | Existing five trainer files |
| **P1** | Audit the latest N87/N88 S3 releases and current A5_N88 CNN input/target contract | Machine-readable schema, label rules, sample counts, cohort roles and source-group split audit | Current N87/N88 code and committed S3 manifests |
| **P1** | Establish A5_N88 training eligibility independently of the p_print dataset | Verified masks/registration, source-group coverage, no holdout leakage, deterministic data loader and exact replay | Approved S3 evidence |
| **P1** | Implement a separate A5_N88 trainer service and technical smoke test | Checkpoint reload, finite losses, deterministic patch replay, explicit `SMOKE_TEST_ONLY` status | Validated N88 dataset contract |
| **P1** | Define the V8.9-derived `p_remove` residual population | Versioned observable candidate specification, fallback behaviour, exclusion rules and immutable candidate lock | Frozen V8.9 operator and current S3 evidence |
| **P2** | Build new `p_remove` observable predictors and truth labels | Observable predictor lock before clean truth; REMOVE/PROTECT/RECONSTRUCT/UNCERTAIN labels; source-group audit | Candidate population and registered clean pairs |
| **P2** | Train and calibrate `p_remove` challenger | Grouped OOF scores, calibration, model/schema/policy hashes, replay and safety report | Labelled development cohort |
| **P2** | Run A5_N88 CNN development OOF | Persisted fold models, predictions, calibration if required by its contract, source-group metrics and failures | Multiple independent source groups |
| **P3** | Run combined V8.9 challenger evaluation | Whole corrected pages, frozen-incumbent comparison, zero outside-mask drift, component catastrophes, source-group safety and visual review | Compatible frozen N88 and `p_remove` challengers |
| **P3** | Freeze candidate bundles for untouched independent evaluation | Versioned bundle, ordered schema, calibrators, policy, software identity, replay pack and written gate decision | All development gates passed |

**Do not equate a successful model fit, low training loss or valid checkpoint with a safe correction model.** The original observed-print commissioning record requires full-pixel, source-group-separated safety assessment, catastrophic-component analysis and independent validation before promotion.

## 7.4 Reengineering p_remove: avoid historical artefact archaeology

The original chain was:

`V8.2 strict PRINT OOF -> V8.4 selected-group OOF -> Notebook 45 M3 -> Notebook 49 truth unlock -> Notebook 49R4 subregions -> Notebook 50 REMOVE training -> Notebook 52F freeze`

For future training, **do not label a V8.9-derived residual population as historical M3**. Instead:

1. Run the **frozen V8.9 operator** against approved paired-scan evidence using only observable inputs.
2. Define a new, explicitly versioned residual candidate population from its frozen routing/PRINT protection evidence. Audit whether using the incumbent `p_remove` decision to define candidates would exclude its existing errors; do not silently restrict candidates to incumbent-positive removals.
3. Save page/source identities, eligibility coordinates, operator/model hashes and candidate statistics; lock them **before** accessing clean truth.
4. Generate oracle labels from registered clean references after the lock: REMOVE, PROTECT, RECONSTRUCT and UNCERTAIN, retaining registration-boundary exclusions.
5. Derive observable engineered predictors and connected-subregion diagnostic evidence. Do not use clean truth, M4 oracle outcomes, truth-derived subregion identity, page name or raw coordinates as inference predictors.
6. Fit a REMOVE challenger using grouped OOF validation and cross-fitted calibration. Record both removal benefit and risk to genuine printed notation.
7. Preserve exact V8.9 fallback for uncertain/unsupported candidates. Keep all new models separate from the frozen V8.9 provider.

**Acceptance criterion:** A fully reproducible `p_remove` challenger training release with a new candidate-population identity, clean-truth firewall, predictor allowlist, grouped OOF predictions, calibration, source-group safety and a frozen replay pack.

## 7.5 A5_N88 CNN training requirements

Before implementing the final trainer, verify the **actual N88 tensor contract** in the deployed code and committed manifests. It must not be assumed to be the 11-channel, 33x33 `p_print` contract: N88 has a distinct ambiguous-pixel purpose and has previously been described as a 12-channel branch.

Required checks:

- Ordered channels, patch dimensions, normalisation, padding, dtype and tensor hash.
- Candidate population and truth/target definition, including uncertainty exclusions.
- Whether `p_print` and/or `p_remove` scores are frozen observable features, labels, gates or neither.
- Page/source-group identity, duplicate source detection, development versus independent roles.
- Registration quality, reviewed-mask authority and clean-truth firewall.
- Class balance, sampling policy, loss function and expected model output semantics.
- Exact replay of a fixed sample from the saved N88 dataset.

**Build the N88 trainer as its own service/page**, consistent with the separate p_print and YOLO trainer pages. Reuse the existing HF Space, S3 bucket, committed evidence and common job-status conventions. Stage each compressed channel archive locally once per job; do not repeat the p_print I/O failure.

Start with a bounded smoke test, then source-group OOF training. A one-source Doyen-only run may verify execution but cannot establish generalisation.

## 7.6 Combined safety evaluation: the real gating item

The combined system must be tested against the **frozen V8.9 incumbent**, not just by reporting individual classifier accuracy. Its evaluation must include:

- The exact same authoritative intervention masks and observable-only inference inputs.
- Explicit compatibility identities for A5_N88, `p_print`, `p_remove` and routing/policy versions.
- Full-page corrected outputs and difference maps.
- **Zero** changed pixels outside the authoritative removal mask.
- Exact incumbent fallback at coordinates where no validated challenger decision authorises a change.
- True printed ink preserved, false annotation retained, reconstruction/uncertainty cases and catastrophic connected components.
- Pooled, page-level, source-group, sparse-print and hard-negative metrics.
- Page-clustered confidence intervals and visual inspection of the most beneficial, most false-heavy and most uncertain cases.
- No automatic model promotion; a fresh untouched independent cohort is required for a promotion decision.

The established observed-print commissioning specification uses asymmetric utility `true_print - 5*false_annotation - 500*catastrophic_components` and conjunctive safety gates. Those figures are a **reference safety framework**, not automatic approval thresholds for a differently defined N88 or REMOVE model. Any new target-specific gates must be predeclared before inspecting the new combined results.

## 7.7 Efficiency and storage objectives

The shared architecture should retain only immutable source evidence and compact, necessary model-specific records:

- **Keep:** original clean/annotated scans, approved masks, registration/source-group provenance, candidate locks, labels, predictor schemas, model/calibrator bundles, hashes, evaluation and review records.
- **Reference, do not duplicate:** common S3 paired-scan releases across N88, p_print and p_remove.
- **Generate on demand:** CNN patches and temporary training batches.
- **Stage locally once per job:** verified compressed channel arrays; clean up temporary files on completion/cancellation.
- **Measure:** S3 bytes transferred, archive decompression time, peak local storage, peak RAM/GPU, epoch throughput and end-to-end build time.

Reduced storage and processing are plausible benefits, **not yet demonstrated**. Benchmark them before claiming an improvement.

## 7.8 Ready-to-paste continuation task C

> We are continuing the Music Annotation Project from 15 December 2026. In addition to the p_print trainer and paired-scan background-ingestion workstreams, bring the A5_N88 CNN training branch into operation and develop a new V8.9-derived p_remove challenger.
>
> First inspect the current deployed N87/N88 code and committed S3 dataset manifests. Establish the exact N88 tensor, labels, candidate population, source-group split and any dependence on frozen p_print or p_remove outputs. Do not assume the p_print 11-channel training contract applies to N88.
>
> Build a separate A5_N88 training service/page in the existing Hugging Face Space using the existing S3 bucket. Stage verified compressed arrays locally once per job, use bounded patch batches, provide granular job progress/cancellation, preserve immutable dataset identities and start with a technical smoke test before source-group OOF.
>
> In parallel, define a **new, versioned V8.9-derived p_remove residual population** from frozen observable routing evidence, without pretending it reproduces Notebook 45's historical M3 OOF population. Lock candidates/predictors before clean truth, derive REMOVE/PROTECT/RECONSTRUCT/UNCERTAIN labels, perform grouped OOF and cross-fitted calibration, and retain frozen V8.9 fallback for uncertain cases.
>
> Finally evaluate the separately frozen A5_N88 and p_remove challengers together against the unchanged V8.9 incumbent on whole pages, with source-group safety, catastrophic-component, immutability, uncertainty and independent-holdout controls. No automatic promotion. Produce complete code files and reproducible tests, not isolated patches.

## 7.9 Priority conclusion

**Recommended sequencing:** repair p_print I/O and progress first; audit and enable N88 training infrastructure next; commission the new V8.9-derived `p_remove` dataset builder in parallel; only then attempt combined whole-page evaluation and a frozen challenger release.

**Confidence: 95%** that `p_remove` is a key *combined-evaluation* gate, based on the historical Notebook 45/49/50/52F lineage discussed in this project. **Confidence: 75%** that N88 can be trained independently of a fresh p_remove, because the exact latest N88 input/label dependencies have not been re-audited here.

**Next question:** Does the current A5_N88 training target or feature schema depend on incumbent p_remove outputs, and if so can that dependency be frozen without making a newly trained p_remove a prerequisite for N88 CNN fitting?
