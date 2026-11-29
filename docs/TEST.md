# HF-04.9 Alpha 
## Run focused tests for:

- Single-image upload.
- Multipage PDF upload.
- ZIP upload.
- Page 1 immediately reaches mask_review_status="READY".
- Pages 2 onward are queued.
- Stroke and undo work before authorisation.
- Authorisation freezes the reviewed mask and locks amendments.
- Correction worker reads the frozen mask.
- Return-to-mask unlocks review and invalidates old correction artefacts.
- Approval then packaging produces a non-empty ZIP.
- A correction exception remains recorded as CORRECTION, not INGESTION.
- No outside-mask pixels are changed.