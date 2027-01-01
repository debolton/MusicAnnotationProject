"""Coalesced, ordered background uploads of training status snapshots."""
import copy
import logging
import threading


logger = logging.getLogger(__name__)


class StatusUploader:
    def __init__(self, write, on_error, error_message='Failed to upload training status'):
        self.write = write
        self.on_error = on_error
        self.error_message = error_message
        self.condition = threading.Condition()
        self.pending = None
        self.closing = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, state, *, final=False):
        snapshot = copy.deepcopy(state)
        snapshot.pop('status_upload_error', None)
        with self.condition:
            if self.closing:
                raise RuntimeError('Status uploader is closed')
            self.pending = snapshot
            self.closing = final
            self.condition.notify()

    def close(self, state):
        self.submit(state, final=True)
        self.thread.join()

    def _run(self):
        while True:
            with self.condition:
                while self.pending is None:
                    self.condition.wait()
                state = self.pending
                self.pending = None
                final = self.closing
            try:
                self.write(state)
            except Exception as exc:
                logger.exception(self.error_message)
                self.on_error(exc)
            else:
                self.on_error(None)
            if final:
                return
