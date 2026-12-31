from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import sqlite3
import uuid

from .queue_models import JobStage


BATCH_STATUSES = {
    "INGESTING",
    "INGESTED",
    "PROCESSING",
    "COMPLETE",
    "FAILED",
    "CANCELLING",
}

JOB_STATUSES = {
    "PENDING",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
    "CANCELLED",
    "OBSOLETE",
}

YOLO_STATUSES = {
    "PENDING",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
}

MASK_REVIEW_STATUSES = {
    "NOT_READY",
    "READY",
    "IN_PROGRESS",
    "AUTHORISED",
}

CORRECTION_STATUSES = {
    "PENDING",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
}

CORRECTION_REVIEW_STATUSES = {
    "NOT_READY",
    "READY",
    "APPROVED",
    "REJECTED",
}


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


class QueueConflict(RuntimeError):
    pass


class QueueStore:
    """
    SQLite-backed batch, page and job state.

    State is durable across FastAPI restarts.

    Jobs left RUNNING after an interrupted application process are
    returned to PENDING by recover_interrupted().
    """

    def __init__(
        self,
        path: Path,
    ):
        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._enable_wal()
        self._init_schema()
        self._migrate_schema()

    def _enable_wal(self):
        # WAL is persisted in the database file, so it only needs setting once.
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA journal_mode=WAL")
        finally:
            db.close()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(
            self.path,
            timeout=30,
            isolation_level=None,
        )

        db.row_factory = sqlite3.Row

        db.execute(
            "PRAGMA foreign_keys=ON"
        )
        db.execute(
            "PRAGMA busy_timeout=30000"
        )

        try:
            yield db
        finally:
            db.close()

    @staticmethod
    def _row_to_dict(
        row: sqlite3.Row | None,
    ) -> dict[str, Any] | None:
        if row is None:
            return None

        return dict(row)

    @staticmethod
    def _validate_status(
        value: str,
        allowed: set[str],
        field_name: str,
    ) -> None:
        if value not in allowed:
            raise ValueError(
                f"Invalid {field_name}: {value}. "
                f"Allowed values: {sorted(allowed)}"
            )

    def _init_schema(self) -> None:
        with self.connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS batches (
                    batch_id TEXT PRIMARY KEY,
                    source_filename TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    updated_utc TEXT NOT NULL,
                    completed_utc TEXT,
                    last_error_stage TEXT,
                    last_error_type TEXT,
                    last_error_message TEXT,
                    auto_authorise_masks INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS pages (
                    page_id TEXT PRIMARY KEY,

                    batch_id TEXT NOT NULL
                        REFERENCES batches(batch_id)
                        ON DELETE CASCADE,

                    page_index INTEGER NOT NULL,
                    source_member TEXT,
                    source_page_number INTEGER,

                    yolo_status TEXT NOT NULL,
                    mask_review_status TEXT NOT NULL,
                    correction_status TEXT NOT NULL,
                    correction_review_status TEXT NOT NULL,

                    authoritative_revision INTEGER,

                    created_utc TEXT NOT NULL,
                    updated_utc TEXT NOT NULL,

                    last_error_stage TEXT,
                    last_error_type TEXT,
                    last_error_message TEXT,

                    UNIQUE(batch_id, page_index)
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,

                    batch_id TEXT NOT NULL
                        REFERENCES batches(batch_id)
                        ON DELETE CASCADE,

                    page_id TEXT NOT NULL
                        REFERENCES pages(page_id)
                        ON DELETE CASCADE,

                    stage TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    status TEXT NOT NULL,

                    attempt INTEGER NOT NULL DEFAULT 0,

                    created_utc TEXT NOT NULL,
                    started_utc TEXT,
                    completed_utc TEXT,

                    error_json TEXT,
                    authoritative_revision INTEGER,
                    worker_id TEXT
                );

                CREATE INDEX IF NOT EXISTS jobs_claim_idx
                ON jobs(
                    status,
                    priority,
                    created_utc
                );

                CREATE INDEX IF NOT EXISTS jobs_page_stage_idx
                ON jobs(
                    page_id,
                    stage,
                    created_utc
                );

                CREATE INDEX IF NOT EXISTS pages_batch_index_idx
                ON pages(
                    batch_id,
                    page_index
                );

                CREATE UNIQUE INDEX IF NOT EXISTS
                    jobs_one_active_stage_idx
                ON jobs(
                    page_id,
                    stage
                )
                WHERE status IN (
                    'PENDING',
                    'RUNNING'
                );
                """
            )

    def _table_columns(
        self,
        db: sqlite3.Connection,
        table: str,
    ) -> set[str]:
        rows = db.execute(
            f"PRAGMA table_info({table})"
        ).fetchall()

        return {
            str(row["name"])
            for row in rows
        }

    def _add_column_if_missing(
        self,
        db: sqlite3.Connection,
        table: str,
        column: str,
        declaration: str,
    ) -> None:
        columns = self._table_columns(
            db,
            table,
        )

        if column in columns:
            return

        db.execute(
            f"ALTER TABLE {table} "
            f"ADD COLUMN {column} {declaration}"
        )

    def _migrate_schema(self) -> None:
        """
        Add columns needed by the staged queue to an existing database.

        SQLite CREATE TABLE IF NOT EXISTS does not add newly declared
        columns to an existing table, so migrations must be explicit.
        """
        now = utc_now()

        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")

            try:
                self._add_column_if_missing(
                    db,
                    "batches",
                    "updated_utc",
                    "TEXT",
                )
                self._add_column_if_missing(
                    db,
                    "batches",
                    "completed_utc",
                    "TEXT",
                )
                self._add_column_if_missing(
                    db,
                    "batches",
                    "last_error_stage",
                    "TEXT",
                )
                self._add_column_if_missing(
                    db,
                    "batches",
                    "last_error_type",
                    "TEXT",
                )
                self._add_column_if_missing(
                    db,
                    "batches",
                    "last_error_message",
                    "TEXT",
                )

                self._add_column_if_missing(
                    db,
                    "pages",
                    "created_utc",
                    "TEXT",
                )
                self._add_column_if_missing(
                    db,
                    "pages",
                    "updated_utc",
                    "TEXT",
                )
                self._add_column_if_missing(
                    db,
                    "batches",
                    "auto_authorise_masks",
                    "INTEGER NOT NULL DEFAULT 0",
                )
                self._add_column_if_missing(db, "jobs", "authoritative_revision", "INTEGER")
                self._add_column_if_missing(db, "jobs", "worker_id", "TEXT")

                db.execute(
                    """
                    UPDATE batches
                    SET updated_utc = COALESCE(
                        updated_utc,
                        created_utc,
                        ?
                    )
                    """,
                    (now,),
                )

                db.execute(
                    """
                    UPDATE pages
                    SET
                        created_utc = COALESCE(
                            created_utc,
                            ?
                        ),
                        updated_utc = COALESCE(
                            updated_utc,
                            created_utc,
                            ?
                        )
                    """,
                    (
                        now,
                        now,
                    ),
                )

                # Older versions created batches as ACTIVE.
                # Treat those as PROCESSING because ingestion had
                # already started under the old implementation.
                db.execute(
                    """
                    UPDATE batches
                    SET status = 'PROCESSING'
                    WHERE status = 'ACTIVE'
                    """
                )

                db.execute("COMMIT")

            except Exception:
                db.execute("ROLLBACK")
                raise

    def create_batch(
        self,
        source_filename: str,
        source_type: str,
        auto_authorise_masks: bool = False,
    ) -> str:
        batch_id = f"batch_{uuid.uuid4().hex}"
        now = utc_now()

        with self.connect() as db:
            db.execute(
                """
                INSERT INTO batches (
                    batch_id,
                    source_filename,
                    source_type,
                    status,
                    created_utc,
                    updated_utc,
                    auto_authorise_masks
                )
                VALUES (?, ?, ?, 'INGESTING', ?, ?, ?)
                """,
                (
                    batch_id,
                    source_filename,
                    source_type,
                    now,
                    now,
                    int(auto_authorise_masks),
                ),
            )

        return batch_id

    def update_batch(
        self,
        batch_id: str,
        *,
        status: str | None = None,
        last_error_stage: str | None = None,
        last_error_type: str | None = None,
        last_error_message: str | None = None,
    ) -> None:
        fields: dict[str, Any] = {
            "updated_utc": utc_now(),
        }

        if status is not None:
            self._validate_status(
                status,
                BATCH_STATUSES,
                "batch status",
            )

            fields["status"] = status

            if status == "COMPLETE":
                fields["completed_utc"] = (
                    utc_now()
                )

            elif status != "FAILED":
                fields["completed_utc"] = None

        if last_error_stage is not None:
            fields[
                "last_error_stage"
            ] = last_error_stage

        if last_error_type is not None:
            fields[
                "last_error_type"
            ] = last_error_type

        if last_error_message is not None:
            fields[
                "last_error_message"
            ] = last_error_message

        assignments = ", ".join(
            f"{name} = ?"
            for name in fields
        )

        values = list(
            fields.values()
        )

        with self.connect() as db:
            changed = db.execute(
                f"""
                UPDATE batches
                SET {assignments}
                WHERE batch_id = ?
                """,
                (
                    *values,
                    batch_id,
                ),
            ).rowcount

        if changed != 1:
            raise KeyError(batch_id)

    def fail_batch(
        self,
        batch_id: str,
        *,
        stage: str,
        exc: Exception,
    ) -> None:
        self.update_batch(
            batch_id,
            status="FAILED",
            last_error_stage=stage,
            last_error_type=(
                type(exc).__name__
            ),
            last_error_message=str(exc),
        )

    def add_page(
        self,
        batch_id: str,
        page_id: str,
        page_index: int,
        source_member: str | None,
        source_page_number: int | None,
    ) -> None:
        if page_index < 0:
            raise ValueError(
                "page_index must be zero or greater"
            )

        now = utc_now()

        with self.connect() as db:
            try:
                db.execute(
                    """
                    INSERT INTO pages (
                        page_id,
                        batch_id,
                        page_index,
                        source_member,
                        source_page_number,
                        yolo_status,
                        mask_review_status,
                        correction_status,
                        correction_review_status,
                        created_utc,
                        updated_utc
                    )
                    VALUES (
                        ?,
                        ?,
                        ?,
                        ?,
                        ?,
                        'PENDING',
                        'NOT_READY',
                        'PENDING',
                        'NOT_READY',
                        ?,
                        ?
                    )
                    """,
                    (
                        page_id,
                        batch_id,
                        page_index,
                        source_member,
                        source_page_number,
                        now,
                        now,
                    ),
                )

            except sqlite3.IntegrityError as exc:
                raise QueueConflict(
                    "Could not add page "
                    f"{page_id} to batch "
                    f"{batch_id}: {exc}"
                ) from exc

    def enqueue(
        self,
        batch_id: str,
        page_id: str,
        stage: JobStage,
        priority: int,
    ) -> str:
        if priority < 0:
            raise ValueError(
                "Job priority must be zero or greater"
            )

        stage_value = (
            stage.value
            if isinstance(stage, JobStage)
            else str(stage)
        )

        if stage_value not in {
            JobStage.YOLO.value,
            JobStage.CORRECTION.value,
        }:
            raise ValueError(
                f"Unsupported job stage: "
                f"{stage_value}"
            )

        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")

            try:
                page = db.execute(
                    """
                    SELECT
                        p.batch_id,
                        p.authoritative_revision,
                        b.status AS batch_status
                    FROM pages p
                    JOIN batches b
                        ON b.batch_id = p.batch_id
                    WHERE p.page_id = ?
                    """,
                    (page_id,),
                ).fetchone()

                if page is None:
                    raise KeyError(page_id)

                if page["batch_id"] != batch_id:
                    raise QueueConflict(
                        f"Page {page_id} belongs to "
                        f"batch {page['batch_id']}, "
                        f"not {batch_id}"
                    )
                
                if page["batch_status"] in {
                    "COMPLETE",
                    "FAILED",
                    "CANCELLING",
                }:
                    raise QueueConflict(
                        f"Batch {batch_id} cannot accept "
                        f"new jobs while its status is "
                        f"{page['batch_status']}."
                    )

                existing = db.execute(
                    """
                    SELECT job_id
                    FROM jobs
                    WHERE
                        page_id = ?
                        AND stage = ?
                        AND status IN (
                            'PENDING',
                            'RUNNING'
                        )
                    ORDER BY created_utc DESC
                    LIMIT 1
                    """,
                    (
                        page_id,
                        stage_value,
                    ),
                ).fetchone()

                if existing is not None:
                    db.execute("COMMIT")
                    return str(
                        existing["job_id"]
                    )

                job_id = (
                    f"job_{uuid.uuid4().hex}"
                )

                db.execute(
                    """
                    INSERT INTO jobs (
                        job_id,
                        batch_id,
                        page_id,
                        stage,
                        priority,
                        status,
                        attempt,
                        created_utc,
                        authoritative_revision
                    )
                    VALUES (
                        ?,
                        ?,
                        ?,
                        ?,
                        ?,
                        'PENDING',
                        0,
                        ?,
                        ?
                    )
                    """,
                    (
                        job_id,
                        batch_id,
                        page_id,
                        stage_value,
                        priority,
                        utc_now(),
                        (page["authoritative_revision"] if stage_value == JobStage.CORRECTION.value else None),
                    ),
                )

                db.execute("COMMIT")
                return job_id

            except Exception:
                db.execute("ROLLBACK")
                raise

    def claim_next(
        self,
        worker_id: str | None = None,
    ) -> dict[str, Any] | None:
        """
        Atomically claim the highest-priority pending job.

        Lower numeric priority values execute first.
        """
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")

            try:
                row = db.execute(
                    """
                    SELECT j.*
                    FROM jobs j
                    JOIN batches b ON b.batch_id = j.batch_id
                    WHERE j.status = 'PENDING'
                      AND b.status != 'CANCELLING'
                    ORDER BY
                        priority ASC,
                        created_utc ASC,
                        job_id ASC
                    LIMIT 1
                    """
                ).fetchone()

                if row is None:
                    db.execute("COMMIT")
                    return None

                started = utc_now()

                changed = db.execute(
                    """
                    UPDATE jobs
                    SET
                        status = 'RUNNING',
                        started_utc = ?,
                        completed_utc = NULL,
                        error_json = NULL,
                        attempt = attempt + 1,
                        worker_id = ?
                    WHERE
                        job_id = ?
                        AND status = 'PENDING'
                    """,
                    (
                        started,
                        worker_id,
                        row["job_id"],
                    ),
                ).rowcount

                if changed != 1:
                    db.execute("ROLLBACK")
                    return None

                claimed = db.execute(
                    """
                    SELECT *
                    FROM jobs
                    WHERE job_id = ?
                    """,
                    (row["job_id"],),
                ).fetchone()

                db.execute("COMMIT")

                return self._row_to_dict(
                    claimed
                )

            except Exception:
                db.execute("ROLLBACK")
                raise

    def correction_job_is_current(self, job_id: str) -> bool:
        with self.connect() as db:
            row = db.execute(
                """SELECT j.status, j.stage, j.authoritative_revision AS job_revision,
                          p.authoritative_revision AS page_revision,
                          p.mask_review_status, p.correction_status,
                          b.status AS batch_status
                   FROM jobs j JOIN pages p ON p.page_id=j.page_id
                   JOIN batches b ON b.batch_id=j.batch_id WHERE j.job_id=?""",
                (job_id,),
            ).fetchone()
        return bool(row and row["stage"] == JobStage.CORRECTION.value
                    and row["status"] == "RUNNING"
                    and row["batch_status"] != "CANCELLING"
                    and row["mask_review_status"] == "AUTHORISED"
                    and row["correction_status"] == "RUNNING"
                    and row["job_revision"] is not None
                    and row["job_revision"] == row["page_revision"])

    def obsolete_correction_jobs(self, page_id: str, keep_revision: int | None = None) -> int:
        with self.connect() as db:
            changed = db.execute(
                """UPDATE jobs SET status='OBSOLETE', completed_utc=?
                   WHERE page_id=? AND stage=? AND status IN ('PENDING','RUNNING')
                     AND (? IS NULL OR authoritative_revision IS NULL OR authoritative_revision != ?)""",
                (utc_now(), page_id, JobStage.CORRECTION.value, keep_revision, keep_revision),
            ).rowcount
        return int(changed)

    def finish_job(
        self,
        job_id: str,
    ) -> None:
        with self.connect() as db:
            changed = db.execute(
                """
                UPDATE jobs
                SET
                    status = 'SUCCEEDED',
                    completed_utc = ?,
                    error_json = NULL
                WHERE
                    job_id = ?
                    AND status = 'RUNNING'
                """,
                (
                    utc_now(),
                    job_id,
                ),
            ).rowcount

        if changed != 1:
            raise QueueConflict(
                "Could not finish job "
                f"{job_id}; it is not RUNNING"
            )

    def fail_job(
        self,
        job_id: str,
        exc: Exception,
    ) -> None:
        payload = json.dumps(
            {
                "type": type(exc).__name__,
                "message": str(exc),
            },
            sort_keys=True,
        )

        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")

            try:
                job = db.execute(
                    """
                    SELECT *
                    FROM jobs
                    WHERE job_id = ?
                    """,
                    (job_id,),
                ).fetchone()

                if job is None:
                    raise KeyError(job_id)

                db.execute(
                    """
                    UPDATE jobs
                    SET
                        status = 'FAILED',
                        completed_utc = ?,
                        error_json = ?
                    WHERE job_id = ?
                    """,
                    (
                        utc_now(),
                        payload,
                        job_id,
                    ),
                )

                db.execute(
                    """
                    UPDATE pages
                    SET
                        updated_utc = ?,
                        last_error_stage = ?,
                        last_error_type = ?,
                        last_error_message = ?
                    WHERE page_id = ?
                    """,
                    (
                        utc_now(),
                        job["stage"],
                        type(exc).__name__,
                        str(exc),
                        job["page_id"],
                    ),
                )

                db.execute("COMMIT")

            except Exception:
                db.execute("ROLLBACK")
                raise

    def update_page(
        self,
        page_id: str,
        **fields: Any,
    ) -> None:
        allowed = {
            "yolo_status",
            "mask_review_status",
            "correction_status",
            "correction_review_status",
            "authoritative_revision",
            "last_error_stage",
            "last_error_type",
            "last_error_message",
        }

        unknown = set(fields) - allowed

        if unknown:
            raise ValueError(
                "Unsupported page fields: "
                f"{sorted(unknown)}"
            )

        if not fields:
            return

        if "yolo_status" in fields:
            self._validate_status(
                fields["yolo_status"],
                YOLO_STATUSES,
                "YOLO status",
            )

        if "mask_review_status" in fields:
            self._validate_status(
                fields["mask_review_status"],
                MASK_REVIEW_STATUSES,
                "mask review status",
            )

        if "correction_status" in fields:
            self._validate_status(
                fields["correction_status"],
                CORRECTION_STATUSES,
                "correction status",
            )

        if "correction_review_status" in fields:
            self._validate_status(
                fields[
                    "correction_review_status"
                ],
                CORRECTION_REVIEW_STATUSES,
                "correction review status",
            )

        if (
            "authoritative_revision" in fields
            and fields["authoritative_revision"]
            is not None
            and fields["authoritative_revision"] < 0
        ):
            raise ValueError(
                "authoritative_revision must be "
                "zero or greater"
            )

        fields["updated_utc"] = utc_now()

        assignments = ", ".join(
            f"{key} = ?"
            for key in fields
        )

        values = list(
            fields.values()
        )

        with self.connect() as db:
            changed = db.execute(
                f"""
                UPDATE pages
                SET {assignments}
                WHERE page_id = ?
                """,
                (
                    *values,
                    page_id,
                ),
            ).rowcount

        if changed != 1:
            raise KeyError(page_id)

    def get_page(
        self,
        page_id: str,
    ) -> dict[str, Any]:
        with self.connect() as db:
            row = db.execute(
                """
                SELECT *
                FROM pages
                WHERE page_id = ?
                """,
                (page_id,),
            ).fetchone()

        if row is None:
            raise KeyError(page_id)

        return dict(row)

    def get_job(
        self,
        job_id: str,
    ) -> dict[str, Any]:
        with self.connect() as db:
            row = db.execute(
                """
                SELECT *
                FROM jobs
                WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()

        if row is None:
            raise KeyError(job_id)

        value = dict(row)

        if value.get("error_json"):
            try:
                value["error"] = json.loads(
                    value["error_json"]
                )
            except Exception:
                value["error"] = {
                    "message": value[
                        "error_json"
                    ],
                }
        else:
            value["error"] = None

        return value

    def get_batch(
        self,
        batch_id: str,
    ) -> dict[str, Any]:
        with self.connect() as db:
            batch = db.execute(
                """
                SELECT *
                FROM batches
                WHERE batch_id = ?
                """,
                (batch_id,),
            ).fetchone()

            if batch is None:
                raise KeyError(batch_id)

            pages = db.execute(
                """
                SELECT *
                FROM pages
                WHERE batch_id = ?
                ORDER BY page_index ASC
                """,
                (batch_id,),
            ).fetchall()

            jobs = db.execute(
                """
                SELECT *
                FROM jobs
                WHERE batch_id = ?
                ORDER BY
                    priority ASC,
                    created_utc ASC
                """,
                (batch_id,),
            ).fetchall()

        value = dict(batch)
        value["pages"] = [
            dict(row)
            for row in pages
        ]
        value["jobs"] = [
            dict(row)
            for row in jobs
        ]

        value["page_count"] = len(
            value["pages"]
        )
        
        value["queue_summary"] = {
            "yolo_complete": sum(
                page["yolo_status"]
                == "SUCCEEDED"
                for page in value["pages"]
            ),
            "mask_ready": sum(
                page["mask_review_status"]
                == "READY"
                for page in value["pages"]
            ),
            "mask_authorised": sum(
                page["mask_review_status"]
                == "AUTHORISED"
                for page in value["pages"]
            ),
            "correction_complete": sum(
                page["correction_status"]
                == "SUCCEEDED"
                for page in value["pages"]
            ),
            "correction_ready": sum(
                page["correction_review_status"]
                == "READY"
                for page in value["pages"]
            ),
            "approved": sum(
                page["correction_review_status"]
                == "APPROVED"
                for page in value["pages"]
            ),
            "failed_pages": sum(
                page["yolo_status"]
                == "FAILED"
                or page["correction_status"]
                == "FAILED"
                for page in value["pages"]
            ),
            "pending_jobs": sum(
                job["status"]
                == "PENDING"
                for job in value["jobs"]
            ),
            "running_jobs": sum(
                job["status"]
                == "RUNNING"
                for job in value["jobs"]
            ),
            "failed_jobs": sum(
                job["status"]
                == "FAILED"
                for job in value["jobs"]
            ),
            "cancelled_jobs": sum(
                job["status"]
                == "CANCELLED"
                for job in value["jobs"]
            ),
        }

        return value

    def next_ready(
        self,
        batch_id: str,
        queue_name: str,
        after_index: int = -1,
    ) -> dict[str, Any] | None:
        if queue_name == "mask":
            clause = (
                "mask_review_status = 'READY'"
            )

        elif queue_name == "correction":
            clause = (
                "correction_review_status = "
                "'READY'"
            )

        else:
            raise ValueError(
                "queue_name must be "
                "'mask' or 'correction'"
            )

        with self.connect() as db:
            batch = db.execute(
                """
                SELECT batch_id
                FROM batches
                WHERE batch_id = ?
                """,
                (batch_id,),
            ).fetchone()

            if batch is None:
                raise KeyError(batch_id)

            row = db.execute(
                f"""
                SELECT *
                FROM pages
                WHERE
                    batch_id = ?
                    AND page_index > ?
                    AND {clause}
                ORDER BY page_index ASC
                LIMIT 1
                """,
                (
                    batch_id,
                    after_index,
                ),
            ).fetchone()

        return self._row_to_dict(row)

    def retry_failed_stage(
        self,
        page_id: str,
        stage: JobStage,
        priority: int,
    ) -> str:
        page = self.get_page(
            page_id
        )

        stage_value = (
            stage.value
            if isinstance(stage, JobStage)
            else str(stage)
        )

        if stage_value == JobStage.YOLO.value:
            if page["yolo_status"] != "FAILED":
                raise QueueConflict(
                    f"Page {page_id} YOLO stage "
                    "is not FAILED"
                )

            self.update_page(
                page_id,
                yolo_status="PENDING",
                mask_review_status="NOT_READY",
                last_error_stage=None,
                last_error_type=None,
                last_error_message=None,
            )

        elif (
            stage_value
            == JobStage.CORRECTION.value
        ):
            if (
                page["correction_status"]
                != "FAILED"
            ):
                raise QueueConflict(
                    f"Page {page_id} correction "
                    "stage is not FAILED"
                )

            self.update_page(
                page_id,
                correction_status="PENDING",
                correction_review_status=(
                    "NOT_READY"
                ),
                last_error_stage=None,
                last_error_type=None,
                last_error_message=None,
            )

        else:
            raise ValueError(
                f"Unsupported retry stage: "
                f"{stage_value}"
            )

        return self.enqueue(
            batch_id=page["batch_id"],
            page_id=page_id,
            stage=stage,
            priority=priority,
        )

    def recover_interrupted(
        self,
    ) -> int:
        """
        Recover jobs left RUNNING after an interrupted application process.

        Jobs belonging to an ordinary active batch return to PENDING.

        Jobs belonging to a CANCELLING batch become CANCELLED. Once no
        running job remains, the cancelling batch is removed from the
        queue database.

        Runtime-session directory cleanup remains the caller's
        responsibility because QueueStore owns only durable queue state.
        """
        recovered = 0
        cancelling_batch_ids: set[str] = set()

        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")

            try:
                interrupted = db.execute(
                    """
                    SELECT
                        j.job_id,
                        j.batch_id,
                        j.page_id,
                        j.stage,
                        b.status AS batch_status
                    FROM jobs j
                    JOIN batches b
                        ON b.batch_id = j.batch_id
                    WHERE j.status = 'RUNNING'
                    """
                ).fetchall()

                now = utc_now()

                for job in interrupted:
                    if (
                        job["batch_status"]
                        == "CANCELLING"
                    ):
                        db.execute(
                            """
                            UPDATE jobs
                            SET
                                status = 'CANCELLED',
                                completed_utc = ?,
                                error_json = NULL
                            WHERE
                                job_id = ?
                                AND status = 'RUNNING'
                            """,
                            (
                                now,
                                job["job_id"],
                            ),
                        )

                        cancelling_batch_ids.add(
                            str(job["batch_id"])
                        )

                        recovered += 1
                        continue

                    db.execute(
                        """
                        UPDATE jobs
                        SET
                            status = 'PENDING',
                            started_utc = NULL,
                            completed_utc = NULL,
                            error_json = NULL
                        WHERE
                            job_id = ?
                            AND status = 'RUNNING'
                        """,
                        (
                            job["job_id"],
                        ),
                    )

                    if (
                        job["stage"]
                        == JobStage.YOLO.value
                    ):
                        db.execute(
                            """
                            UPDATE pages
                            SET
                                yolo_status = 'PENDING',
                                mask_review_status =
                                    'NOT_READY',
                                updated_utc = ?
                            WHERE page_id = ?
                            """,
                            (
                                now,
                                job["page_id"],
                            ),
                        )

                    elif (
                        job["stage"]
                        == JobStage.CORRECTION.value
                    ):
                        db.execute(
                            """
                            UPDATE pages
                            SET
                                correction_status =
                                    'PENDING',
                                correction_review_status =
                                    'NOT_READY',
                                updated_utc = ?
                            WHERE page_id = ?
                            """,
                            (
                                now,
                                job["page_id"],
                            ),
                        )

                    recovered += 1

                db.execute("COMMIT")

            except Exception:
                db.execute("ROLLBACK")
                raise

        for batch_id in cancelling_batch_ids:
            self.finalize_cancelled_batch(
                batch_id
            )

        return recovered

    def list_batches(
        self,
        *,
        active_only: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Return batches newest first with page/job progress summaries.

        active_only=True excludes completed and failed batches.
        """

        where = ""

        if active_only:
            where = """
                WHERE b.status NOT IN (
                    'COMPLETE',
                    'FAILED',
                    'CANCELLING'
                )
            """

        with self.connect() as db:
            rows = db.execute(
                f"""
                SELECT
                    b.batch_id,
                    b.source_filename,
                    b.source_type,
                    b.status,
                    b.created_utc,
                    b.updated_utc,
                    b.completed_utc,
                    b.last_error_stage,
                    b.last_error_type,
                    b.last_error_message,
                    b.auto_authorise_masks,

                    COUNT(p.page_id)
                        AS page_count,

                    SUM(
                        CASE
                            WHEN p.yolo_status = 'SUCCEEDED'
                            THEN 1
                            ELSE 0
                        END
                    ) AS yolo_complete,

                    SUM(
                        CASE
                            WHEN p.mask_review_status = 'READY'
                            THEN 1
                            ELSE 0
                        END
                    ) AS mask_ready,

                    SUM(
                        CASE
                            WHEN p.mask_review_status = 'IN_PROGRESS'
                            THEN 1
                            ELSE 0
                        END
                    ) AS mask_in_progress,

                    SUM(
                        CASE
                            WHEN p.mask_review_status = 'AUTHORISED'
                            THEN 1
                            ELSE 0
                        END
                    ) AS mask_authorised,

                    SUM(
                        CASE
                            WHEN p.correction_status = 'PENDING'
                            THEN 1
                            ELSE 0
                        END
                    ) AS correction_pending,

                    SUM(
                        CASE
                            WHEN p.correction_status = 'RUNNING'
                            THEN 1
                            ELSE 0
                        END
                    ) AS correction_running,

                    SUM(
                        CASE
                            WHEN p.correction_status = 'SUCCEEDED'
                            THEN 1
                            ELSE 0
                        END
                    ) AS correction_complete,

                    SUM(
                        CASE
                            WHEN p.correction_review_status = 'READY'
                            THEN 1
                            ELSE 0
                        END
                    ) AS correction_ready,

                    SUM(
                        CASE
                            WHEN p.correction_review_status = 'APPROVED'
                            THEN 1
                            ELSE 0
                        END
                    ) AS approved,

                    SUM(
                        CASE
                            WHEN
                                p.yolo_status = 'FAILED'
                                OR p.correction_status = 'FAILED'
                             THEN 1
                            ELSE 0
                        END
                    ) AS failed_pages

                FROM batches b

                LEFT JOIN pages p
                    ON p.batch_id = b.batch_id

                {where}

                GROUP BY
                    b.batch_id,
                    b.source_filename,
                    b.source_type,
                    b.status,
                    b.created_utc,
                    b.updated_utc,
                    b.completed_utc,
                    b.last_error_stage,
                    b.last_error_type,
                    b.last_error_message,
                    b.auto_authorise_masks

                ORDER BY
                    b.created_utc DESC
                """
            ).fetchall()

        batches = []

        integer_fields = {
            "page_count",
            "yolo_complete",
            "mask_ready",
            "mask_in_progress",
            "mask_authorised",
            "correction_pending",
            "correction_running",
            "correction_complete",
            "correction_ready",
            "approved",
            "failed_pages",
        }

        for row in rows:
            item = dict(row)

            for field in integer_fields:
                item[field] = int(
                    item.get(field) or 0
                )

            page_count = item["page_count"]

            if item["failed_pages"] > 0:
                progress_state = "ATTENTION_REQUIRED"

            elif (
                page_count > 0
                and item["approved"] == page_count
            ):
                progress_state = "APPROVED"

            elif item["correction_ready"] > 0:
                progress_state = (
                    "CORRECTION_REVIEW_READY"
                )

            elif item["correction_running"] > 0:
                progress_state = (
                    "CORRECTION_RUNNING"
                )

            elif item["mask_ready"] > 0:
                progress_state = (
                    "MASK_REVIEW_READY"
                )

            elif (
                item["status"]
                == "INGESTING"
            ):
                progress_state = "INGESTING"

            elif (
                item["yolo_complete"]
                < page_count
            ):
                progress_state = (
                    "PREPARING_MASKS"
                )

            else:
                progress_state = item["status"]

            item[
                "progress_state"
            ] = progress_state

            batches.append(item)

        return batches
    
    def is_batch_cancelling(self, batch_id: str) -> bool:
        """Return True when deletion has been requested for the batch."""
        with self.connect() as db:
            row = db.execute(
                "SELECT status FROM batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
        if row is None:
            return True
        return row["status"] == "CANCELLING"

    def cancel_job(self, job_id: str) -> None:
        """Mark a claimed job cancelled after its result has been discarded."""
        with self.connect() as db:
            changed = db.execute(
                """
                UPDATE jobs
                SET status = 'CANCELLED', completed_utc = ?, error_json = NULL
                WHERE job_id = ? AND status = 'RUNNING'
                """,
                (utc_now(), job_id),
            ).rowcount
        if changed != 1:
            raise QueueConflict(
                f"Could not cancel job {job_id}; it is not RUNNING"
            )

    def request_batch_deletion(
        self,
        batch_id: str,
        *,
        allow_completed: bool = False,
    ) -> dict[str, Any]:
        """
        Request cancellation and deletion of a batch.

        PENDING jobs are cancelled immediately. A RUNNING job is allowed to
        return from the underlying model call, but its result is discarded by
        the worker. The batch stays CANCELLING until the last running job has
        relinquished it, then the worker removes the database rows and runtime
        sessions. If no job is running, deletion is finalised immediately.
        """
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                batch = db.execute(
                    "SELECT * FROM batches WHERE batch_id = ?",
                    (batch_id,),
                ).fetchone()
                if batch is None:
                    raise KeyError(batch_id)
                if batch["status"] == "COMPLETE" and not allow_completed:
                    raise QueueConflict(
                        "Completed batches cannot be deleted through the "
                        "incomplete-batch interface."
                    )
                pages = db.execute(
                    """
                    SELECT page_id, page_index, source_member, source_page_number
                    FROM pages WHERE batch_id = ? ORDER BY page_index ASC
                    """,
                    (batch_id,),
                ).fetchall()
                now = utc_now()
                cancelled_pending = db.execute(
                    """
                    UPDATE jobs
                    SET status = 'CANCELLED', completed_utc = ?, error_json = NULL
                    WHERE batch_id = ? AND status = 'PENDING'
                    """,
                    (now, batch_id),
                ).rowcount
                db.execute(
                    """
                    UPDATE batches
                    SET status = 'CANCELLING', updated_utc = ?,
                        completed_utc = NULL, last_error_stage = NULL,
                        last_error_type = NULL, last_error_message = NULL
                    WHERE batch_id = ?
                    """,
                    (now, batch_id),
                )
                running = db.execute(
                    "SELECT COUNT(*) AS n FROM jobs "
                    "WHERE batch_id = ? AND status = 'RUNNING'",
                    (batch_id,),
                ).fetchone()["n"]
                db.execute("COMMIT")
            except Exception:
                db.execute("ROLLBACK")
                raise
        page_records = [dict(row) for row in pages]
        result = {
            "batch": dict(batch),
            "pages": page_records,
            "page_ids": [row["page_id"] for row in page_records],
            "cancelled_pending_jobs": int(cancelled_pending),
            "running_jobs": int(running),
            "deletion_pending": bool(running),
        }
        if not running:
            final = self.finalize_cancelled_batch(batch_id)
            result.update(final)
            result["deletion_pending"] = False
        return result

    def finalize_cancelled_batch(self, batch_id: str) -> dict[str, Any]:
        """Delete a CANCELLING batch once no RUNNING job remains."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                batch = db.execute(
                    "SELECT * FROM batches WHERE batch_id = ?",
                    (batch_id,),
                ).fetchone()
                if batch is None:
                    db.execute("COMMIT")
                    return {"already_deleted": True, "page_ids": []}
                if batch["status"] != "CANCELLING":
                    raise QueueConflict(
                        f"Batch {batch_id} is not CANCELLING"
                    )
                running = db.execute(
                    "SELECT COUNT(*) AS n FROM jobs "
                    "WHERE batch_id = ? AND status = 'RUNNING'",
                    (batch_id,),
                ).fetchone()["n"]
                if running:
                    db.execute("COMMIT")
                    return {
                        "already_deleted": False,
                        "deletion_pending": True,
                        "running_jobs": int(running),
                        "page_ids": [],
                    }
                pages = db.execute(
                    "SELECT page_id FROM pages WHERE batch_id = ? "
                    "ORDER BY page_index ASC",
                    (batch_id,),
                ).fetchall()
                page_ids = [row["page_id"] for row in pages]
                changed = db.execute(
                    "DELETE FROM batches WHERE batch_id = ?",
                    (batch_id,),
                ).rowcount
                if changed != 1:
                    raise QueueConflict(
                        f"Batch deletion affected {changed} rows instead of 1."
                    )
                db.execute("COMMIT")
                return {
                    "already_deleted": False,
                    "deletion_pending": False,
                    "running_jobs": 0,
                    "page_ids": page_ids,
                }
            except Exception:
                db.execute("ROLLBACK")
                raise

    def delete_batch(
        self,
        batch_id: str,
        *,
        allow_completed: bool = False,
    ) -> dict[str, Any]:
        """Compatibility alias for cancellation-aware batch deletion."""
        return self.request_batch_deletion(
            batch_id, allow_completed=allow_completed
        )
