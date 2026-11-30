# HF-05 pytest suite

Place the `tests/` directory, `pytest.ini`, and `requirements-test.txt` at the repository root, alongside the `app/` package.

## Install and run

```bash
python -m pip install -r requirements.txt -r requirements-test.txt
pytest
```

## First regression to run

```bash
pytest tests/test_heavy_worker.py -q
```

That test explicitly catches the Hugging Face crash-loop regression where `HeavyWorker._loop()` references `self.worker_id` but `HeavyWorker.__init__()` never creates it.

## Scope

The suite includes executable contract tests for:

- HeavyWorker identity creation and queue polling identity
- QueueStore worker/revision methods
- no worker threads during construction/import
- correction image validation
- YOLO input validation
- ZIP/upload limits
- outside-authoritative-mask immutability
- application import smoke testing

Tests skip only when an optional module or adapter is genuinely absent. The import smoke test intentionally fails rather than skips, because a production application that cannot import should block deployment.

## Recommended CI command

```bash
pytest -ra --maxfail=1
```
