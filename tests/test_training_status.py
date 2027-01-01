import threading

from app.training_status import StatusUploader


def test_status_snapshots_copy_nested_state_and_preserve_final_order():
    entered, release = threading.Event(), threading.Event()
    writes, errors = [], []
    def write(state):
        if not writes:
            entered.set()
            assert release.wait(5)
        writes.append(state)
    uploader = StatusUploader(write, errors.append)
    state = {'stage': 'training', 'log': [{'message': 'first'}]}
    closer = None
    try:
        uploader.submit(state)
        assert entered.wait(5)
        state['log'][0]['message'] = 'updated'
        uploader.submit(state)
        closer = threading.Thread(target=lambda: uploader.close({'stage': 'completed'}))
        closer.start()
    finally:
        release.set()
        if closer:
            closer.join(5)
        else:
            uploader.close({'stage': 'failed'})
    assert not closer.is_alive()
    assert writes[0]['log'][0]['message'] == 'first'
    assert writes[-1] == {'stage': 'completed'}
    assert errors == [None] * len(writes)
