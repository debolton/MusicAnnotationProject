from pathlib import Path
import json,uuid,numpy as np
import logging
import shutil

ROOT=Path(__file__).resolve().parents[1]/'runtime_sessions'
ROOT.mkdir(exist_ok=True)
logger=logging.getLogger(__name__)

def create(gray,confidence,draft,name):
    sid=uuid.uuid4().hex
    d=ROOT/sid
    d.mkdir()
    np.savez_compressed(d/'state.npz',gray=gray,confidence=confidence.astype(np.float16),draft=draft,working=draft)
    (d/'audit.json').write_text(json.dumps({'session_id':sid,'source_name':name,'revision':0,'operation_sequence':0,'events':[]},indent=2))
    
    return sid


def folder(sid):
    d=ROOT/sid
    if not d.exists():
        raise FileNotFoundError('Session not found or expired')
    return d

def load(sid):
    with np.load(folder(sid)/'state.npz',allow_pickle=False) as z:return {k:z[k] for k in z.files}

def save(sid,z):
    np.savez_compressed(folder(sid)/'state.npz',**z)

def audit(sid):
    return json.loads((folder(sid)/'audit.json').read_text())

def put_audit(sid,a):
    (folder(sid)/'audit.json').write_text(json.dumps(a,indent=2,default=str))

def delete(
    sid: str,
) -> bool:
    """
    Delete one runtime-session directory.

    Returns True when a directory was deleted and False when it
    was already absent.
    """
    sid = str(sid)

    if not sid:
        raise ValueError(
            "Session ID is required."
        )

    candidate = (
        ROOT / sid
    ).resolve()

    root = ROOT.resolve()

    if candidate.parent != root:
        raise ValueError(
            "Invalid session ID."
        )

    if not candidate.exists():
        return False

    if not candidate.is_dir():
        raise RuntimeError(
            f"Session path is not a directory: "
            f"{candidate}"
        )

    shutil.rmtree(
        candidate
    )

    return True

def delete_many(session_ids: list[str]) -> dict:
    """Best-effort removal of several runtime sessions."""
    deleted = []
    missing = []
    failures = []
    for sid in session_ids:
        try:
            if delete(sid):
                deleted.append(sid)
            else:
                missing.append(sid)
        except Exception:
            logger.exception("Runtime session cleanup failed")
            failures.append({
                "page_id": sid,
                "error_message": "Session cleanup failed.",
            })
    return {
        "deleted": deleted,
        "missing": missing,
        "failures": failures,
        "complete": not failures,
    }
