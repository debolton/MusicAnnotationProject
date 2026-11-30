from pathlib import Path
from datetime import datetime, timezone
import json, os, shlex, subprocess, threading, uuid
from .config import settings

RUNS=Path(os.getenv('YOLO_TRAINING_RUNS_DIR','/tmp/yolo-training-runs')); RUNS.mkdir(parents=True,exist_ok=True)

def _write(run, value): (RUNS/f'{run}.json').write_text(json.dumps(value,indent=2))
def status(run):
    p=RUNS/f'{run}.json'
    if not p.exists(): raise FileNotFoundError(run)
    return json.loads(p.read_text())

def launch(release_id,epochs,imgsz,batch,device):
    if settings.trainer_mode!='command' or not settings.trainer_command:
        raise RuntimeError('YOLO_TRAINER_COMMAND is not configured. It must train a challenger from RELEASE_ID and must not overwrite the incumbent.')
    run=uuid.uuid4().hex[:16]; log=RUNS/f'{run}.log'
    env={**os.environ,'RELEASE_ID':release_id,'YOLO_EPOCHS':str(epochs),'YOLO_IMGSZ':str(imgsz),'YOLO_BATCH':str(batch),'YOLO_DEVICE':device,'YOLO_RUN_ID':run}
    state={'run_id':run,'release_id':release_id,'status':'QUEUED','created_utc':datetime.now(timezone.utc).isoformat(),'log':str(log)}; _write(run,state)
    def worker():
        state['status']='RUNNING'; _write(run,state)
        with log.open('wb') as fh:
            proc=subprocess.run(settings.trainer_command,shell=True,stdout=fh,stderr=subprocess.STDOUT,env=env)
        state['status']='SUCCEEDED' if proc.returncode==0 else 'FAILED'; state['returncode']=proc.returncode; state['finished_utc']=datetime.now(timezone.utc).isoformat(); _write(run,state)
    threading.Thread(target=worker,daemon=True).start(); return state
