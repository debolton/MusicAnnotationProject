from __future__ import annotations

import logging
import threading

from .queue_models import JobStage
from . import store


log = logging.getLogger(__name__)


class StageWorker:
    """Durable background stage-worker pool.

    QueueStore remains responsible for atomically claiming jobs in priority
    order. Multiple worker threads may prepare different pages concurrently.

    Correction is serialised by default because the A1/A5 runtime objects may
    be shared and have not yet been demonstrated to be safe for concurrent
    calls. YOLO jobs are not serialised.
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
            raise ValueError(
                "poll_seconds must be greater than zero"
            )

        if worker_count < 1:
            raise ValueError(
                "worker_count must be at least 1"
            )

        if shutdown_timeout <= 0:
            raise ValueError(
                "shutdown_timeout must be greater than zero"
            )

        self.queue_store = queue_store
        self.run_yolo = run_yolo
        self.run_correction = run_correction
        self.poll_seconds = poll_seconds
        self.worker_count = worker_count
        self.serialise_correction = serialise_correction
        self.shutdown_timeout = shutdown_timeout

        self.stop_event = threading.Event()
        self.correction_lock = threading.Lock()
        self.threads: list[threading.Thread] = []

    def start(self) -> None:
        """Recover interrupted jobs and start the configured worker pool."""
        if any(
            thread.is_alive()
            for thread in self.threads
        ):
            return

        self.stop_event.clear()

        recovered = (
            self.queue_store.recover_interrupted()
        )

        if recovered:
            log.warning(
                "Recovered %s interrupted queue job(s).",
                recovered,
            )

        self.threads = []

        for number in range(
            1,
            self.worker_count + 1,
        ):
            thread = threading.Thread(
                target=self._loop,
                name=f"stage-worker-{number}",
                daemon=True,
            )

            thread.start()
            self.threads.append(thread)

        log.info(
            "Started %s stage worker(s); "
            "correction serialisation=%s.",
            self.worker_count,
            self.serialise_correction,
        )

    def stop(self) -> None:
        """Request shutdown and wait briefly for all worker threads."""
        self.stop_event.set()

        for thread in self.threads:
            thread.join(
                timeout=self.shutdown_timeout
            )

        alive = [
            thread.name
            for thread in self.threads
            if thread.is_alive()
        ]

        if alive:
            log.warning(
                "Stage workers did not stop within the shutdown "
                "timeout: %s",
                alive,
            )
        elif self.threads:
            log.info(
                "All stage workers stopped."
            )

        self.threads = []

    def _loop(self) -> None:
        """Claim and execute jobs until shutdown is requested."""
        worker_name = (
            threading.current_thread().name
        )

        while not self.stop_event.is_set():
            try:
                job = (
                    self.queue_store.claim_next()
                )

            except Exception:
                log.exception(
                    "%s could not claim the next queue job.",
                    worker_name,
                )

                self.stop_event.wait(
                    self.poll_seconds
                )

                continue

            if job is None:
                self.stop_event.wait(
                    self.poll_seconds
                )

                continue

            self._execute_job(job)

    def _execute_job(
        self,
        job: dict,
    ) -> None:
        """Execute a claimed job, discarding output when deletion is requested."""
        job_id = str(job["job_id"])
        batch_id = str(job["batch_id"])
        page_id = str(job["page_id"])
        stage = str(job["stage"])
        worker_name = threading.current_thread().name
        log.info(
            "%s starting job %s: stage=%s page=%s attempt=%s",
            worker_name, job_id, stage, page_id, job.get("attempt"),
        )
        try:
            if self.queue_store.is_batch_cancelling(batch_id):
                self._cancel_claimed_job(job)
                return
            if stage == JobStage.YOLO.value:
                self._run_yolo_stage(page_id)
            elif stage == JobStage.CORRECTION.value:
                self._run_correction_stage(page_id, batch_id)
            else:
                raise RuntimeError(f"Unknown queue stage: {stage}")
            if self.queue_store.is_batch_cancelling(batch_id):
                self._cancel_claimed_job(job)
                return
            self.queue_store.finish_job(job_id)
            log.info(
                "%s completed job %s: stage=%s page=%s",
                worker_name, job_id, stage, page_id,
            )
        except Exception as exc:
            if self.queue_store.is_batch_cancelling(batch_id):
                log.info(
                    "Discarding exception from cancelled job %s: %s",
                    job_id, exc,
                )
                self._cancel_claimed_job(job)
                return
            log.exception(
                "%s background stage failed: job=%s stage=%s page=%s",
                worker_name, job_id, stage, page_id,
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
                    batch_id, cleanup["failures"],
                )
        log.info(
            "Cancelled job %s and processed deletion for batch %s.",
            job_id, batch_id,
        )

    def _run_yolo_stage(
        self,
        page_id: str,
    ) -> None:
        """Run YOLO preparation for one page without a global model lock."""
        self.queue_store.update_page(
            page_id,
            yolo_status="RUNNING",
            mask_review_status="NOT_READY",
            last_error_stage=None,
            last_error_type=None,
            last_error_message=None,
        )

        self.run_yolo(
            page_id
        )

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
    ) -> None:
        """Run correction from the frozen authoritative reviewed mask."""
        page = self.queue_store.get_page(
            page_id
        )

        if (
            page["mask_review_status"]
            != "AUTHORISED"
        ):
            raise RuntimeError(
                "Correction cannot run before the "
                "reviewed mask is authorised: "
                f"page={page_id}, "
                "mask_review_status="
                f"{page['mask_review_status']}"
            )

        if (
            page["authoritative_revision"]
            is None
        ):
            raise RuntimeError(
                "Correction cannot run without an "
                "authoritative mask revision: "
                f"page={page_id}"
            )

        self.queue_store.update_page(
            page_id,
            correction_status="RUNNING",
            correction_review_status=(
                "NOT_READY"
            ),
            last_error_stage=None,
            last_error_type=None,
            last_error_message=None,
        )

        if self.serialise_correction:
            with self.correction_lock:
                if self.queue_store.is_batch_cancelling(batch_id):
                    return
                self.run_correction(
                    page_id
                )
        else:
            self.run_correction(
                page_id
            )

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
        """Persist a job/page failure without terminating the worker pool."""
        job_id = str(
            job["job_id"]
        )

        page_id = str(
            job["page_id"]
        )

        stage = str(
            job["stage"]
        )

        try:
            self.queue_store.fail_job(
                job_id,
                exc,
            )

        except Exception:
            log.exception(
                "Could not record failure for job %s.",
                job_id,
            )

        try:
            if stage == JobStage.YOLO.value:
                self.queue_store.update_page(
                    page_id,
                    yolo_status="FAILED",
                    mask_review_status=(
                        "NOT_READY"
                    ),
                    last_error_stage=stage,
                    last_error_type=(
                        type(exc).__name__
                    ),
                    last_error_message=str(exc),
                )

            elif (
                stage
                == JobStage.CORRECTION.value
            ):
                self.queue_store.update_page(
                    page_id,
                    correction_status="FAILED",
                    correction_review_status=(
                        "NOT_READY"
                    ),
                    last_error_stage=stage,
                    last_error_type=(
                        type(exc).__name__
                    ),
                    last_error_message=str(exc),
                )

            else:
                log.error(
                    "Job %s failed with unknown stage %s; "
                    "no page-stage status was changed.",
                    job_id,
                    stage,
                )

        except Exception:
            log.exception(
                "Could not update page failure state: "
                "job=%s page=%s stage=%s",
                job_id,
                page_id,
                stage,
            )
