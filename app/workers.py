from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

from . import store
from .image_helpers import binary_u8, require_image, write_png
from .queue_models import JobStage


log = logging.getLogger(__name__)

T = TypeVar("T")


class HeavyWorker:
    """Single durable worker for expensive queued model stages.

    The heavy lane owns YOLO preparation and correction only. QueueStore remains
    responsible for atomically claiming jobs in priority order.

    The default and recommended configuration is one worker thread. Correction
    remains serialised because the A1/A5 runtime objects may be shared and have
    not been demonstrated to be safe for concurrent calls.

    Lightweight request work, including page rendering, image encoding and
    other short blocking tasks, belongs in ServiceExecutor instead. SQLite
    listing and status queries should normally run directly in the API request
    path and should not be submitted to either executor.
    """

    def __init__(
        self,
        queue_store,
        run_yolo,
        run_correction,
        poll_seconds: float = 0.25,
        worker_count: int = 1,
        serialise_correction: bool = True,
        shutdown_timeout: float = 10.0,
    ):
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be greater than zero")

        if worker_count != 1:
            raise ValueError(
                "HeavyWorker must use worker_count=1. Use ServiceExecutor for "
                "short rendering and encoding work instead of adding another "
                "heavy queue worker."
            )

        if shutdown_timeout <= 0:
            raise ValueError("shutdown_timeout must be greater than zero")

        self.queue_store = queue_store
        self.run_yolo = run_yolo
        self.run_correction = run_correction
        self.poll_seconds = poll_seconds
        self.worker_count = 1
        self.serialise_correction = serialise_correction
        self.shutdown_timeout = shutdown_timeout

        self.worker_id = (
            f"heavy-worker-{uuid.uuid4().hex[:12]}"
        )

        self.stop_event = threading.Event()
        self.correction_lock = threading.Lock()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        """Recover interrupted jobs and start the heavy processing lane."""
        if self.thread is not None and self.thread.is_alive():
            return

        self.stop_event.clear()
        recovered = self.queue_store.recover_interrupted()

        if recovered:
            log.warning("Recovered %s interrupted queue job(s).", recovered)

        self.thread = threading.Thread(
            target=self._loop,
            name="heavy-worker",
            daemon=True,
        )
        self.thread.start()

        log.info(
            "Started heavy worker; correction serialisation=%s.",
            self.serialise_correction,
        )

    def stop(self) -> None:
        """Request shutdown and wait briefly for the heavy worker."""
        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(timeout=self.shutdown_timeout)

        if self.thread is not None and self.thread.is_alive():
            log.warning(
                "Heavy worker did not stop within the shutdown timeout."
            )
        elif self.thread is not None:
            log.info("Heavy worker stopped.")

        self.thread = None

    @property
    def is_running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def _loop(self) -> None:
        """Claim and execute heavy jobs until shutdown is requested."""
        while not self.stop_event.is_set():
            try:
                job = self.queue_store.claim_next(worker_id=self.worker_id)
            except Exception:
                log.exception("Heavy worker could not claim the next queue job.")
                self.stop_event.wait(self.poll_seconds)
                continue

            if job is None:
                self.stop_event.wait(self.poll_seconds)
                continue

            self._execute_job(job)

    def _execute_job(self, job: dict) -> None:
        """Execute a claimed job, discarding output after cancellation."""
        job_id = str(job["job_id"])
        batch_id = str(job["batch_id"])
        page_id = str(job["page_id"])
        stage = str(job["stage"])

        log.info(
            "Heavy worker starting job %s: stage=%s page=%s attempt=%s",
            job_id,
            stage,
            page_id,
            job.get("attempt"),
        )

        try:
            if self.queue_store.is_batch_cancelling(batch_id):
                self._cancel_claimed_job(job)
                return

            # Shared GPU ownership. P_PRINT must acquire this same lock before
            # transferring tensors to CUDA; CPU preparation may run outside it.
            from .pprint_training.pprint_gpu_lane import gpu_lane
            with gpu_lane(cancelled=lambda: self.stop_event.is_set() or
                          self.queue_store.is_batch_cancelling(batch_id)):
                if stage == JobStage.YOLO.value:
                    self._run_yolo_stage(page_id, batch_id)
                elif stage == JobStage.CORRECTION.value:
                    self._run_correction_stage(page_id, batch_id, job)
                else:
                    raise RuntimeError(f"Unknown queue stage: {stage}")

            if self.queue_store.is_batch_cancelling(batch_id):
                self._cancel_claimed_job(job)
                return

            self.queue_store.finish_job(job_id)
            log.info(
                "Heavy worker completed job %s: stage=%s page=%s",
                job_id,
                stage,
                page_id,
            )

        except Exception as exc:
            if self.queue_store.is_batch_cancelling(batch_id):
                log.info(
                    "Discarding exception from cancelled job %s: %s",
                    job_id,
                    exc,
                )
                self._cancel_claimed_job(job)
                return

            log.exception(
                "Heavy background stage failed: job=%s stage=%s page=%s",
                job_id,
                stage,
                page_id,
            )
            self._record_failure(job=job, exc=exc)

    def _cancel_claimed_job(self, job: dict) -> None:
        """Relinquish a cancelled job and complete deferred batch deletion."""
        job_id = str(job["job_id"])
        batch_id = str(job["batch_id"])

        self.queue_store.cancel_job(job_id)
        final = self.queue_store.finalize_cancelled_batch(batch_id)
        page_ids = final.get("page_ids") or []

        if page_ids:
            cleanup = store.delete_many(page_ids)
            if cleanup["failures"]:
                log.error(
                    "Batch %s deleted but session cleanup had failures: %s",
                    batch_id,
                    cleanup["failures"],
                )

        log.info(
            "Cancelled job %s and processed deletion for batch %s.",
            job_id,
            batch_id,
        )

    def _auto_authorise_mask(
        self,
        page_id: str,
        batch_id: str,
    ) -> None:
        """Freeze the generated mask and queue correction without review."""
        page = self.queue_store.get_page(page_id)
        session = store.load(page_id)

        observed = require_image(
            session.get("gray"),
            "observed session page",
        )
        mask = require_image(
            session.get("working"),
            "generated draft mask",
            observed.shape,
        )
        authoritative_mask = binary_u8(mask > 0)
        session["working"] = authoritative_mask

        directory = store.folder(page_id)
        write_png(
            directory / "reviewed_authoritative_seed_mask.png",
            authoritative_mask,
        )
        store.save(page_id, session)

        audit = store.audit(page_id)
        revision = int(audit.get("revision", 0))
        operation_sequence = int(
            audit.get("operation_sequence", 0)
        ) + 1

        audit["operation_sequence"] = operation_sequence
        audit["authoritative_revision"] = revision
        audit.setdefault("events", []).append(
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "revision": revision,
                "operation_sequence": operation_sequence,
                "operation": "auto_authorise_mask",
            }
        )
        store.put_audit(page_id, audit)

        self.queue_store.obsolete_correction_jobs(
            page_id,
            keep_revision=revision,
        )
        self.queue_store.update_page(
            page_id,
            yolo_status="SUCCEEDED",
            mask_review_status="AUTHORISED",
            authoritative_revision=revision,
            correction_status="PENDING",
            correction_review_status="NOT_READY",
            last_error_stage=None,
            last_error_type=None,
            last_error_message=None,
        )

        try:
            self.queue_store.enqueue(
                batch_id=batch_id,
                page_id=page_id,
                stage=JobStage.CORRECTION,
                priority=30 + int(page["page_index"]),
            )
        except Exception:
            audit["authoritative_revision"] = None
            audit["operation_sequence"] = operation_sequence + 1
            audit.setdefault("events", []).append(
                {
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "revision": revision,
                    "operation_sequence": operation_sequence + 1,
                    "operation": "auto_authorise_rollback",
                }
            )
            store.put_audit(page_id, audit)

            self.queue_store.update_page(
                page_id,
                mask_review_status="NOT_READY",
                authoritative_revision=None,
                correction_status="FAILED",
                correction_review_status="NOT_READY",
                last_error_stage="QUEUE_SETUP",
            )
            raise

    def _run_yolo_stage(self, page_id: str, batch_id: str) -> None:
        """Run YOLO preparation in the heavy lane."""
        self.queue_store.update_page(
            page_id,
            yolo_status="RUNNING",
            mask_review_status="NOT_READY",
            last_error_stage=None,
            last_error_type=None,
            last_error_message=None,
        )

        if self.queue_store.is_batch_cancelling(batch_id):
            return

        self.run_yolo(page_id)

        if self.queue_store.is_batch_cancelling(batch_id):
            return

        batch = self.queue_store.get_batch(batch_id)

        if batch.get("auto_authorise_masks"):
            self._auto_authorise_mask(page_id, batch_id)
        else:
            self.queue_store.update_page(
                page_id,
                yolo_status="SUCCEEDED",
                mask_review_status="READY",
                last_error_stage=None,
                last_error_type=None,
                last_error_message=None,
            )

    def _run_correction_stage(
        self,
        page_id: str,
        batch_id: str,
        job: dict,
    ) -> None:
        """Run correction from the frozen authoritative reviewed mask."""
        page = self.queue_store.get_page(page_id)

        if page["mask_review_status"] != "AUTHORISED":
            raise RuntimeError(
                "Correction cannot run before the reviewed mask is authorised: "
                f"page={page_id}, "
                f"mask_review_status={page['mask_review_status']}"
            )

        if page["authoritative_revision"] is None:
            raise RuntimeError(
                "Correction cannot run without an authoritative mask revision: "
                f"page={page_id}"
            )

        self.queue_store.update_page(
            page_id,
            correction_status="RUNNING",
            correction_review_status="NOT_READY",
            last_error_stage=None,
            last_error_type=None,
            last_error_message=None,
        )

        if self.serialise_correction:
            with self.correction_lock:
                if self.queue_store.is_batch_cancelling(batch_id):
                    return
                if not self.queue_store.correction_job_is_current(
                    str(job["job_id"])
                ):
                    raise RuntimeError(
                        "Correction job became obsolete before model execution"
                    )
                self.run_correction(
                    page_id,
                    authoritative_revision=int(
                        job["authoritative_revision"]
                    ),
                    job_id=str(job["job_id"]),
                    worker_id=self.worker_id,
                    validate_current=lambda: (
                        self.queue_store.correction_job_is_current(
                            str(job["job_id"])
                        )
                    ),
                )
        else:
            if self.queue_store.is_batch_cancelling(batch_id):
                return
            if not self.queue_store.correction_job_is_current(
                str(job["job_id"])
            ):
                raise RuntimeError(
                    "Correction job became obsolete before model execution"
                )
            self.run_correction(
                page_id,
                authoritative_revision=int(
                    job["authoritative_revision"]
                ),
                job_id=str(job["job_id"]),
                worker_id=self.worker_id,
                validate_current=lambda: (
                    self.queue_store.correction_job_is_current(
                        str(job["job_id"])
                    )
                ),
            )

        if self.queue_store.is_batch_cancelling(batch_id):
            return

        self.queue_store.update_page(
            page_id,
            correction_status="SUCCEEDED",
            correction_review_status="READY",
            last_error_stage=None,
            last_error_type=None,
            last_error_message=None,
        )

    def _record_failure(
        self,
        *,
        job: dict,
        exc: Exception,
    ) -> None:
        """Persist a job/page failure without terminating the heavy lane."""
        job_id = str(job["job_id"])
        page_id = str(job["page_id"])
        stage = str(job["stage"])

        try:
            self.queue_store.fail_job(job_id, exc)
        except Exception:
            log.exception("Could not record failure for job %s.", job_id)

        try:
            if stage == JobStage.YOLO.value:
                self.queue_store.update_page(
                    page_id,
                    yolo_status="FAILED",
                    mask_review_status="NOT_READY",
                    last_error_stage=stage,
                    last_error_type=type(exc).__name__,
                    last_error_message=str(exc),
                )
            elif stage == JobStage.CORRECTION.value:
                self.queue_store.update_page(
                    page_id,
                    correction_status="FAILED",
                    correction_review_status="NOT_READY",
                    last_error_stage=stage,
                    last_error_type=type(exc).__name__,
                    last_error_message=str(exc),
                )
            else:
                log.error(
                    "Job %s failed with unknown stage %s; no page-stage status "
                    "was changed.",
                    job_id,
                    stage,
                )
        except Exception:
            log.exception(
                "Could not update page failure state: job=%s page=%s stage=%s",
                job_id,
                page_id,
                stage,
            )


class ServiceExecutor:
    """Bounded executor for short, non-model blocking tasks.

    Appropriate work:
      * render an already stored page;
      * compose a mask overlay;
      * encode a PNG/JPEG;
      * render one PDF page;
      * create a thumbnail;
      * perform another short file transformation.

    Inappropriate work:
      * YOLO inference;
      * correction/reconstruction model calls;
      * large multi-page ingestion;
      * any function that shares non-thread-safe model runtime objects.

    SQLite batch listings and status reads should normally remain direct request
    calls. They are deliberately not routed through this executor.
    """

    def __init__(
        self,
        max_workers: int = 2,
        max_pending_tasks: int = 8,
        shutdown_timeout: float = 10.0,
    ):
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        if max_pending_tasks < max_workers:
            raise ValueError(
                "max_pending_tasks must be at least max_workers"
            )
        if shutdown_timeout <= 0:
            raise ValueError("shutdown_timeout must be greater than zero")

        self.max_workers = max_workers
        self.max_pending_tasks = max_pending_tasks
        self.shutdown_timeout = shutdown_timeout
        self._slots = threading.BoundedSemaphore(max_pending_tasks)
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._accepting = False

    def start(self) -> None:
        """Start accepting lightweight service tasks."""
        with self._lock:
            if self._executor is not None:
                return
            self._executor = ThreadPoolExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="service-executor",
            )
            self._accepting = True

        log.info(
            "Started service executor with %s worker(s) and %s total slots.",
            self.max_workers,
            self.max_pending_tasks,
        )

    def submit(
        self,
        function: Callable[..., T],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Future[T]:
        """Submit one short task, failing fast when the service lane is full."""
        with self._lock:
            executor = self._executor
            accepting = self._accepting

        if executor is None or not accepting:
            raise RuntimeError("ServiceExecutor is not running")

        if not self._slots.acquire(blocking=False):
            raise RuntimeError(
                "ServiceExecutor is busy; the lightweight task limit has "
                "been reached"
            )

        try:
            future: Future[T] = executor.submit(
                function,
                *args,
                **kwargs,
            )
        except Exception:
            self._slots.release()
            raise

        future.add_done_callback(lambda _: self._slots.release())
        return future

    def stop(self, wait: bool = True) -> None:
        """Stop accepting tasks and shut down the service executor."""
        with self._lock:
            executor = self._executor
            if executor is None:
                return
            self._accepting = False
            self._executor = None

        executor.shutdown(wait=wait, cancel_futures=True)
        log.info("Service executor stopped.")

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._executor is not None and self._accepting


# Compatibility name for existing application imports. New startup code should
# prefer HeavyWorker so the lane's purpose is explicit.
StageWorker = HeavyWorker