import contextlib,fcntl,os,time
from pathlib import Path
@contextlib.contextmanager
def gpu_lane(cancelled=None,poll=0.25):
 path=Path(os.getenv('MUSIC_GPU_LOCK_PATH','/tmp/music_annotation_gpu.lock'));path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a+b') as f:
  while True:
   if cancelled and cancelled():raise RuntimeError('GPU ownership cancelled')
   try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:time.sleep(poll)
  try:yield
  finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)
