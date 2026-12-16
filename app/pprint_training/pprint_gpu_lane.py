"""Cross-process advisory GPU ownership for one shared Hugging Face host.

All GPU users MUST cooperate; this does not serialize across separate hosts.
The path must reside on the same filesystem for both workers.
"""
import contextlib
import fcntl
import os
import time
from pathlib import Path

LOCK_PATH = os.environ.get('MUSIC_GPU_LOCK_PATH', '/tmp/music_annotation_gpu.lock')

@contextlib.contextmanager
def gpu_lane(cancelled=None, poll=0.25):
    path=Path(LOCK_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        while True:
            if cancelled is not None and cancelled():
                raise RuntimeError('GPU ownership cancelled while waiting')
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(poll)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
