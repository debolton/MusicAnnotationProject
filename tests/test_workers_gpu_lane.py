import fcntl
from unittest.mock import Mock

import pytest

from app.queue_models import JobStage
from app.workers import HeavyWorker


@pytest.mark.parametrize("stage", [JobStage.YOLO, JobStage.CORRECTION])
def test_heavy_worker_runs_stages_in_shared_gpu_lane(monkeypatch, tmp_path, stage):
    lock_path = tmp_path / "gpu.lock"
    monkeypatch.setenv("MUSIC_GPU_LOCK_PATH", str(lock_path))
    queue = Mock()
    queue.is_batch_cancelling.return_value = False
    queue.get_batch.return_value = {"auto_authorise_masks": False}
    queue.get_page.return_value = {
        "mask_review_status": "AUTHORISED",
        "authoritative_revision": 1,
    }
    queue.correction_job_is_current.return_value = True

    def run_stage(*args, **kwargs):
        with lock_path.open("a+b") as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    run_yolo = Mock(side_effect=run_stage)
    run_correction = Mock(side_effect=run_stage)
    worker = HeavyWorker(queue, run_yolo, run_correction)
    worker._execute_job({
        "job_id": "job",
        "batch_id": "batch",
        "page_id": "page",
        "stage": stage.value,
        "authoritative_revision": 1,
    })

    queue.finish_job.assert_called_once_with("job")
    queue.fail_job.assert_not_called()
    if stage == JobStage.YOLO:
        run_yolo.assert_called_once_with("page")
        run_correction.assert_not_called()
        assert queue.update_page.call_args.kwargs["mask_review_status"] == "READY"
    else:
        run_correction.assert_called_once()
        run_yolo.assert_not_called()
        assert queue.update_page.call_args.kwargs["correction_status"] == "SUCCEEDED"
