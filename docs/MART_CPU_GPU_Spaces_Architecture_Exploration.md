# MART: CPU and GPU Hugging Face Spaces separation

**Status:** Idea parked for later exploration, not approved for implementation  
**Recorded:** 21 December 2026  
**Scope:** Music Annotation Project (MART), particularly p_print CNN training

## Why this came up

The current p_print OOF training runs on a paid Hugging Face T4 Small Space. The memory-safe page-aware trainer now processes training batches successfully, but the observed hardware utilisation was approximately CPU 11%, system RAM 4/16 GB, GPU 10%, and GPU VRAM 1/16 GB. This suggests a significant amount of paid runtime may be spent on CPU-side archive handling and patch preparation rather than GPU computation. These utilisation snapshots do not, by themselves, quantify the savings available.

The current training design uses 11-channel inputs and 33 x 33 centre-pixel patches, with 20 source-group held-out folds and 12 epochs per fold. A previous full-tensor allocation estimate was about 22.3 GB, exceeding the 16 GB server memory; bounded streaming and page-aware batching were introduced to avoid that failure.

## Proposed architecture

```text
FREE CPU SPACE (existing MART interface / preparation)
  - Ingest and verify source evidence
  - Build immutable eligible-pixel rosters and labels
  - Optionally extract reusable 33 x 33 patch shards
  - Publish SHA-256 hashes and preparation manifest
                 |
                 v
SHARED HUGGING FACE S3 BUCKET
  - Authoritative source archives and manifests
  - Immutable prepared shards and readiness markers
  - Training job requests, status, checkpoints, results
                 |
                 v
PAID GPU SPACE (on demand)
  - Start only when a verified cohort is ready
  - Read and verify exact committed inputs
  - Run CNN folds and held-out prediction generation
  - Commit checkpoints and outputs to S3
  - Report terminal success/failure
  - Pause after evidence is safely committed
```

The Spaces do not share a local filesystem. They can coordinate through authenticated HTTP APIs and/or durable S3 job records. S3 is the authoritative handoff, not a temporary cache.

## Hugging Face controls confirmed in official documentation

The Hugging Face Hub Python client (`HfApi`) supports:

- `pause_space(repo_id=...)`: pause an upgraded-hardware Space to avoid further running charges.
- `restart_space(repo_id=...)`: explicitly restart a paused Space.
- `set_space_sleep_time(repo_id=..., sleep_time=3600)`: configure sleep after inactivity where supported.
- `get_space_runtime(repo_id=...)`: inspect runtime stage and hardware.
- `request_space_hardware(repo_id=..., hardware=...)`: change hardware.
- `fetch_space_logs(repo_id=...)`: retrieve runtime/build logs.

**Pause is different from sleep:** a paused Space remains inactive until its owner restarts it via UI/API; a sleeping Space can wake on a visit. For unattended cost control, explicit pause after safe completion is the more predictable target. Verify current billing, access permissions and API semantics again before implementation.

Official reference: https://huggingface.co/docs/huggingface_hub/main/guides/manage-spaces.md

## Suggested job lifecycle

1. CPU Space prepares and validates the cohort, then writes an immutable READY manifest containing cohort ID, source archive keys, SHA-256 hashes, roster identity, channel order, patch definition and training configuration.
2. Operator requests GPU training from the existing MART interface. CPU Space writes an idempotent job request with a unique job ID to S3.
3. An authorised controller uses `HfApi.restart_space()` to wake the GPU Space if paused. Secrets remain server-side, never in browser JavaScript.
4. GPU worker claims the job using a lease/lock, validates committed inputs, stages only necessary data, and trains using bounded memory. It persists heartbeats, fold checkpoints, held-out predictions and progress.
5. GPU worker writes a terminal manifest (`COMPLETED`, `FAILED`, or `CANCELLED`) only after all required artefacts have been uploaded and verified.
6. An independent controller verifies the terminal manifest and no active jobs remain, then calls `pause_space()`. Do **not** rely on a worker pausing itself before all writes complete.
7. CPU Space continues to display job status from S3 even when the GPU Space is paused, and can run eligible CPU-only calibration/reporting stages if their evidence contracts permit it.

## Design safeguards

- **Scientific identity:** consume the exact committed V3 channel archives and SHA-256 values from CPU preparation; do not reconstruct archive paths or substitute original archives without equivalence proof.
- **Validation:** preserve the 11-channel CNN, 33 x 33 centre-pixel labels, source-group exclusions, class weighting, 20-fold OOF protocol and cross-fitted isotonic calibration. Any changed sampling or batch-size policy must be versioned.
- **Memory:** do not recreate the ~22.3 GB in-RAM tensor array. If precomputing patches, use immutable, page-sized S3 shards with bounded local staging and a storage-cost estimate.
- **Resilience:** heartbeat and lease expiry, idempotent starts, restartable checkpoints, cancellation, interrupted-worker detection and explicit terminal outcomes.
- **Billing:** guard against a stuck RUNNING job preventing pause indefinitely; use an external watchdog and maximum runtime policy with operator override.
- **Security:** separate least-privilege S3 credentials and a restricted Hugging Face token for Space management; never expose tokens through the frontend.
- **Efficiency:** precomputed patches are only worthwhile if extraction/decompression savings exceed S3 transfer, shard loading, storage and orchestration overhead.

## Alternatives to compare

| Option | Advantages | Drawbacks |
|---|---|---|
| Keep one T4 Space, optimise streaming | Lowest complexity; already running | Pay for CPU-side work during GPU rental |
| Two Spaces, GPU still streams verified archives | Simple separation and pause control | CPU patch extraction still happens on GPU Space |
| Two Spaces with CPU-prepared patch shards in S3 | Reuse patches across epochs, folds and runs | More S3 storage/I/O, new evidence format and handoff |
| Upgrade to L4/T4 Medium | More CPU/RAM available | Does not automatically fix data-pipeline bottlenecks |

## Evidence to collect before deciding

1. Let the current T4 run complete at least a fold and establish stable batches/sec, total fold duration and successful checkpoint publication.
2. Profile archive decompression, patch extraction, DataLoader wait, GPU forward/backward, transfer and validation separately.
3. Audit the training roster for genuinely uninformative/duplicate patches without altering the running cohort.
4. Benchmark a representative CPU-prepared S3 shard against page-aware streaming on identical samples, including download and storage overhead.
5. Compare **total cost per completed validated fold**, not GPU utilisation alone; check CPU Space resource/time limits and current HF rates.
6. Prototype pause/restart with a disposable Space before connecting production training.

## Decision and next step

**Decision:** Defer implementation. Do not interrupt or restructure the current p_print training run. Revisit once fold transitions, OOF evidence persistence and calibration are verified and timing profiles demonstrate an economic case.

**Question for the next design session:** Can the existing free MART CPU interface launch, monitor and safely pause a separate GPU worker using S3-backed immutable job contracts, while preserving scientific reproducibility and saving meaningful paid GPU hours?

## Source

Hugging Face official documentation, *Manage your Space*: https://huggingface.co/docs/huggingface_hub/main/guides/manage-spaces.md (accessed in discussion 21 December 2026). The architecture, lifecycle and safeguards above are proposals, not deployed or end-to-end tested.
