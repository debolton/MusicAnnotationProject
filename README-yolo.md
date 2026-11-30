# YOLO Training Library Dockerspace integration pack

This is an additive pack for the current Hugging Face Docker Space. It is not a replacement for the existing restoration application.

## Install
1. Copy `app/yolo_library/` into the existing Python application package. (tick)
2. Copy `templates/training_library.html` into `templates/`. (tick)
3. Copy `static/yolo-library/` into `static/yolo-library/`. (tick)
4. Merge `integration_snippet.py` into the module that creates the existing FastAPI `app`. (tick)
5. Add the packages in `requirements-addon.txt` to the production requirements. (tick)
6. Add the `PATCH_CURRENT_INDEX.html` navigation to the existing page. (tick)
7. Configure the values in `environment.example` as Hugging Face Space variables/secrets.

## Implemented
- HF repository browsing through a server-side token.
- Status filtering and audit records.
- Quarantine instead of destructive delete.
- Protection for `regression` and `independent` roles.
- Corrected mask upload with a new HF commit.
- Exact duplicate detection by image SHA-256.
- Challenger training launcher using the existing Docker process entry point.
- Optimistic concurrency check using the HF repository revision.

## Deliberately not guessed
- Dataset release construction. `/api/training-library/releases` returns HTTP 501 until connected to the existing immutable dataset builder.
- The exact trainer command. Set `YOLO_TRAINER_COMMAND` to the current training entry point.
- Near-duplicate thresholds. Exact duplicates are implemented; pHash/dHash should be added only after the image normalisation and review rule is frozen.
- Destructive deletion. Quarantine is the default and the pack does not remove historical files.

## Expected repository records
The pack writes `training-library/records.json` on the working revision. Each item may contain:
- `status`: approved, needs_review, quarantined or protected
- `role`: train, validation, hard_negative, regression or independent
- `source_group`
- `mask_path`
- `reason`, `note`, `updated_utc`
- `mask_sha256`

## Training safety
The launcher passes `RELEASE_ID`, `YOLO_EPOCHS`, `YOLO_IMGSZ`, `YOLO_BATCH`, `YOLO_DEVICE` and `YOLO_RUN_ID` to the configured command. The command must train a challenger and must not overwrite or promote the incumbent.
