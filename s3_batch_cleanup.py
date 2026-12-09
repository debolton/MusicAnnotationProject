"""
One-off cleanup of a paired-scan ingestion batch.

Uses the existing Control Centre S3 configuration.

Safety:
- Dry run by default.
- Requires exact batch ID.
- Refuses prepared or published batches.
- Refuses batches containing review records.
- Never deletes dataset releases.
- Requires explicit confirmation for deletion.

Run as a Python module from the application root.
"""

from __future__ import annotations

import argparse
import json
import re

from app.dataset_ingestion import storage as store


PAIRED_PREFIX = "paired_scan_evidence/v1/batches"


def validate_batch_id(value: str) -> str:

    if not re.fullmatch(
        r"[0-9a-f]{32}",
        value
    ):
        raise ValueError(
            "Invalid batch ID. Expected 32 lowercase hex characters."
        )

    return value


def main():

    parser = argparse.ArgumentParser(
        description="Clean up one paired-scan ingestion batch"
    )

    parser.add_argument(
        "--batch-id",
        required=True
    )

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    parser.add_argument(
        "--confirm-batch-id",
        default=""
    )

    args = parser.parse_args()

    batch_id = validate_batch_id(
        args.batch_id
    )

    # Use the application's existing bucket and key mapping.

    bucket = store.settings.bucket

    logical_prefix = (
        f"{PAIRED_PREFIX}/{batch_id}/"
    )

    manifest_key = store.key(
        logical_prefix + "manifest.json"
    )

    s3 = store.client()

    # --------------------------------------------------
    # Load and verify the exact batch manifest
    # --------------------------------------------------

    response = s3.get_object(
        Bucket=bucket,
        Key=manifest_key
    )

    manifest = json.loads(
        response["Body"].read()
    )

    if manifest.get("batch_id") != batch_id:
        raise RuntimeError(
            "Batch identity mismatch."
        )

    if manifest.get("state") != "DRAFT":
        raise RuntimeError(
            "Only DRAFT batches may be deleted."
        )

    pages = manifest.get("pages", {})

    if not isinstance(pages, dict):
        raise RuntimeError(
            "Invalid batch manifest."
        )

    for page_name, record in pages.items():

        if record.get("review") is not None:
            raise RuntimeError(
                f"Page {page_name} contains review evidence."
            )

        if record.get("status") == "REVIEWED":
            raise RuntimeError(
                f"Page {page_name} is reviewed."
            )

    # --------------------------------------------------
    # List objects belonging to this batch
    # --------------------------------------------------

    physical_prefix = store.key(
        logical_prefix
    )

    keys = []

    paginator = s3.get_paginator(
        "list_objects_v2"
    )

    for result in paginator.paginate(
        Bucket=bucket,
        Prefix=physical_prefix
    ):

        for item in result.get("Contents", []):

            object_key = item["Key"]

            if not object_key.startswith(
                physical_prefix
            ):
                raise RuntimeError(
                    "Object outside batch prefix."
                )

            keys.append(object_key)

    if manifest_key not in keys:
        raise RuntimeError(
            "Batch manifest missing from object listing."
        )

    # --------------------------------------------------
    # Display proposed deletion
    # --------------------------------------------------

    print(
        json.dumps(
            {
                "bucket": bucket,
                "batch_id": batch_id,
                "state": manifest["state"],
                "pages": len(pages),
                "objects": len(keys),
                "prefix": physical_prefix,
                "keys": keys,
            },
            indent=2
        )
    )

    if not args.execute:

        print(
            "\nDRY RUN ONLY. Nothing deleted."
        )

        return

    # --------------------------------------------------
    # Explicit deletion confirmation
    # --------------------------------------------------

    if args.confirm_batch_id != batch_id:

        raise RuntimeError(
            "Exact batch ID confirmation required."
        )

    # Recheck the manifest immediately before deletion.

    latest = json.loads(
        s3.get_object(
            Bucket=bucket,
            Key=manifest_key
        )["Body"].read()
    )

    if latest != manifest:

        raise RuntimeError(
            "Batch manifest changed during cleanup."
        )

    # --------------------------------------------------
    # Delete objects
    # --------------------------------------------------

    # Delete the manifest last so an interrupted cleanup
    # does not remove the batch's identity prematurely.

    keys.remove(manifest_key)

    for start in range(0, len(keys), 1000):

        chunk = keys[start:start + 1000]

        result = s3.delete_objects(
            Bucket=bucket,
            Delete={
                "Objects": [
                    {"Key": key}
                    for key in chunk
                ],
                "Quiet": False
            }
        )

        if result.get("Errors"):

            raise RuntimeError(
                result["Errors"]
            )

    # Remove the manifest only after other objects.

    s3.delete_object(
        Bucket=bucket,
        Key=manifest_key
    )

    print(
        "\nBatch cleanup completed."
    )


if __name__ == "__main__":
    main()
