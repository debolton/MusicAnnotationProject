from __future__ import annotations

import logging
import threading

from .queue_models import JobStage


log = logging.getLogger(__name__)


class StageWorker:
    """
    Single durable background stage worker.

    A single worker prevents YOLO and correction from attempting to
    use the same GPU simultaneously.

    Jobs are selected by QueueStore priority. A failure affects only
    the claimed job and page; the worker continues processing later
    jobs.
    """

    def __init__(
        self,
        queue_store,
        run_yolo,
        run_correction,
        poll_seconds: float = 0.25,
    ):
        if poll_seconds <= 0:
            raise ValueError(
                "poll_seconds must be greater than zero"
            )

        self.queue_store = queue_store
        self.run_yolo = run_yolo
        self.run_correction = run_correction
        self.poll_seconds = poll_seconds

        self.stop_event = threading.Event()

        self.thread: threading.Thread | None = None

    def start(self) -> None:
        """
        Recover interrupted jobs and start the worker thread.

        Calling start() while the worker is already running has no
        effect.
        """
        if (
            self.thread is not None
            and self.thread.is_alive()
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

        self.thread = threading.Thread(
            target=self._loop,
            name="stage-worker",
            daemon=True,
        )

        self.thread.start()

        log.info(
            "Stage worker started."
        )

    def stop(self) -> None:
        """
        Request shutdown and wait briefly for the worker thread.

        A currently running model call cannot be interrupted safely.
        The thread exits after that call finishes or fails.
        """
        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(
                timeout=10
            )

            if self.thread.is_alive():
                log.warning(
                    "Stage worker did not stop within "
                    "the shutdown timeout."
                )
            else:
                log.info(
                    "Stage worker stopped."
                )

        self.thread = None

    def _loop(self) -> None:
        """
        Claim and execute jobs until shutdown is requested.

        Queue claim failures are logged and retried after the polling
        delay rather than terminating the worker thread.
        """
        while not self.stop_event.is_set():
            try:
                job = (
                    self.queue_store.claim_next()
                )

            except Exception:
                log.exception(
                    "Could not claim the next queue job."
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
        """
        Execute one already-claimed queue job.

        The job must have been changed to RUNNING atomically by
        QueueStore.claim_next().
        """
        job_id = str(
            job["job_id"]
        )

        page_id = str(
            job["page_id"]
        )

        stage = str(
            job["stage"]
        )

        log.info(
            "Starting job %s: stage=%s page=%s attempt=%s",
            job_id,
            stage,
            page_id,
            job.get("attempt"),
        )

        try:
            if stage == JobStage.YOLO.value:
                self._run_yolo_stage(
                    page_id
                )

            elif (
                stage
                == JobStage.CORRECTION.value
            ):
                self._run_correction_stage(
                    page_id
                )

            else:
                raise RuntimeError(
                    f"Unknown queue stage: {stage}"
                )

            self.queue_store.finish_job(
                job_id
            )

            log.info(
                "Completed job %s: stage=%s page=%s",
                job_id,
                stage,
                page_id,
            )

        except Exception as exc:
            log.exception(
                "Background stage failed: "
                "job=%s stage=%s page=%s",
                job_id,
                stage,
                page_id,
            )

            self._record_failure(
                job=job,
                exc=exc,
            )

    def _run_yolo_stage(
        self,
        page_id: str,
    ) -> None:
        """
        Run the YOLO preparation stage for one page.
        """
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
    ) -> None:
        """
        Run correction from the frozen authoritative reviewed mask.

        run_correction() is responsible for reading the frozen mask
        artefact rather than the mutable working mask.
        """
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
        """
        Persist the job and page failure without allowing a secondary
        persistence error to terminate the worker thread.
        """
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