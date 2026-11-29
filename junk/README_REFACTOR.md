# Staged queue refactor

This package contains the queue-oriented refactor of the orchestration layer.
It deliberately does not invent replacements for project modules that were not
provided (`store.py`, `yolo.py`, `pdf_upload.py`, A1/A5 operators, evidence
upload and the HTML/JavaScript UI).

## Files

- `queue_models.py`: explicit stage/review states.
- `queue_store.py`: durable SQLite batch, page and job state.
- `upload_expand.py`: image, multipage image, PDF and ZIP expansion.
- `pipelines.py`: extracted YOLO and correction stage functions.
- `workers.py`: one GPU-safe priority worker with restart recovery.
- `batch_api.py`: batch upload/status/next-ready endpoints.
- `main_refactored.py`: integration example and compatibility authorise route.
- `image_helpers.py`: image validation, PNG and overlay helpers.

## Integration

1. Copy the new modules into the existing `app/` package.
2. Rename the existing `main.py` to `main_legacy.py` temporarily.
3. Copy `main_refactored.py` to `main.py`.
4. Move the existing stroke/undo/mask, approval/finish/download, startup
   evidence and HF-04.8 batch routes from `main_legacy.py` into the new
   `main.py` unchanged, or split them into `review_api.py`, `packaging_api.py`
   and `health_api.py` routers.
5. Replace the browser upload call with `POST /api/batch`. The response retains
   `session_id`, `image_url` and `overlay_url` for first-page compatibility.
6. Poll `/api/batch/{batch_id}` or `/api/session/{sid}/status`.
7. After mask review, call `/api/session/{sid}/authorise-mask`. Move the UI to
   `next_mask_review` immediately instead of waiting for correction.

## Store compatibility assumption

The supplied `store.create(page, confidence, draft, filename)` requires
confidence and mask arrays at creation time. Pending pages are therefore
created using same-shape zero arrays; the YOLO stage atomically replaces them.
If `store.py` can be changed, add `create_pending_page()` and omit the zero
placeholder arrays.

## Priority policy

- `20`: correction after mask authorisation.
- `30+`: later-page YOLO prefetch.

The first page is processed synchronously so the upload response can open the
review UI immediately. A single worker prevents YOLO and A5-N88 from competing
for one GPU. If separate devices are later available, split the worker by stage.

## Important unresolved repository-specific item

`pdf_page_to_image()` must raise a distinguishable end-of-document exception
for multipage enumeration. If it currently raises the same exception for an
invalid/corrupt PDF and for a page beyond the end, extend `pdf_upload.py` with a
`pdf_page_count(raw)` function and use an explicit range instead.
