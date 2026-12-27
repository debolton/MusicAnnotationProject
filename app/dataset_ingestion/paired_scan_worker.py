"""S3-backed, fenced single-page ingestion worker."""
import json, re, threading, uuid, time, logging
from datetime import datetime, timezone, timedelta
from fastapi import HTTPException
from botocore.exceptions import ClientError
from . import storage as store
log=logging.getLogger(__name__)
TERMINAL={'REGISTRATION_REVIEW','NEEDS_REVIEW','REVIEWED','RESCUE_REQUIRED','REGISTRATION_FAILED','FAILED_OTHER'}
def mod():
    from . import paired_scan_ingestion as p
    return p
def now(): return datetime.now(timezone.utc)
def iso(): return now().isoformat()
def statistics(m):
    statuses=[p['status'] for p in m['pages'].values()]
    done=sum(x in TERMINAL for x in statuses)
    return dict(total=len(statuses),registered=sum(x in ('REGISTRATION_REVIEW','NEEDS_REVIEW','REVIEWED') for x in statuses),awaiting_review=sum(x in ('REGISTRATION_REVIEW','NEEDS_REVIEW') for x in statuses),rescue_required=sum(x in ('RESCUE_REQUIRED','REGISTRATION_FAILED') for x in statuses),failed_other=statuses.count('FAILED_OTHER'),completed=done,remaining=len(statuses)-done)
batch_statistics=statistics
def rescue_entry(batch_id,page,r):
    return dict(batch_id=batch_id,page=page,status=r['status'],failure=r.get('failure'),files=r.get('files'),
                pending_tiled_proposal=r.get('pending_tiled_proposal'))
def mutate(batch_id, fn):
    p=mod()
    for _ in range(8):
        m,etag=p.load_manifest(batch_id)
        result=fn(m)
        try:
            p.save_manifest(batch_id,m,etag)
            return result
        except HTTPException as exc:
            if exc.status_code!=409: raise
    raise HTTPException(409,'Concurrent manifest update; try again')
def request_processing(batch_id):
    def update(m):
        if m['state']!='DRAFT': raise HTTPException(409,'Only draft batches can run')
        if m.get('processing_state') in ('RUNNING','QUEUED'): return None
        m['processing_state']='QUEUED'
        m['processing_updated_utc']=iso()
    mutate(batch_id,update)
    return {'batch_id':batch_id,'processing_state':'QUEUED'}
def control_processing(batch_id,state):
    def update(m):
        if m['state']!='DRAFT': raise HTTPException(409,'Only draft batches can be controlled')
        if state=='PAUSED' and m.get('processing_state') not in ('RUNNING','QUEUED'): raise HTTPException(409,'Batch is not running')
        m['processing_state']=state;m['processing_updated_utc']=iso()
    mutate(batch_id,update)
    return {'batch_id':batch_id,'processing_state':state}
def lease_key(batch): return mod().object_path(batch,'worker_lease.json')
def lease_read(batch):
    key=store.key(lease_key(batch))
    try:
        r=store.client().get_object(Bucket=store.settings.bucket,Key=key)
        return json.loads(r['Body'].read()),r['ETag']
    except ClientError as exc:
        if exc.response.get('Error',{}).get('Code') in ('NoSuchKey','404','NotFound'): return None,None
        raise
def lease_write(batch,record,etag):
    args=dict(Bucket=store.settings.bucket,Key=store.key(lease_key(batch)),Body=json.dumps(record,sort_keys=True).encode())
    if etag is None: args['IfNoneMatch']='*'
    else: args['IfMatch']=etag
    try: store.client().put_object(**args);return True
    except ClientError as exc:
        if exc.response.get('ResponseMetadata',{}).get('HTTPStatusCode') in (409,412): return False
        raise
class LostLease(Exception): pass
class IngestionWorker:
    def __init__(self,poll=3,lease_seconds=180):
        self.poll=poll;self.lease_seconds=lease_seconds;self.owner=uuid.uuid4().hex
        self.stop_event=threading.Event();self.thread=None
    def start(self):
        if self.thread and self.thread.is_alive():return
        self.stop_event.clear();self.thread=threading.Thread(target=self.loop,name='paired-ingestion',daemon=True);self.thread.start()
    def stop(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=5)
    def claim(self,batch):
        old,etag=lease_read(batch)
        if old and datetime.fromisoformat(old['expires_utc'])>now() and old['owner']!=self.owner:return None
        token=uuid.uuid4().hex
        rec=dict(owner=self.owner,token=token,expires_utc=(now()+timedelta(seconds=self.lease_seconds)).isoformat())
        return token if lease_write(batch,rec,etag) else None
    def check(self,batch,token):
        r,_=lease_read(batch)
        if not r or r['token']!=token or datetime.fromisoformat(r['expires_utc'])<=now():raise LostLease()
    def renew(self,batch,token):
        r,etag=lease_read(batch)
        if not r or r['token']!=token:raise LostLease()
        r['expires_utc']=(now()+timedelta(seconds=self.lease_seconds)).isoformat()
        if not lease_write(batch,r,etag):raise LostLease()
    def loop(self):
        scan_failed=False
        while not self.stop_event.is_set():
            try:
                p=mod()
                for key in store.list_keys(f'{p.PREFIX}/batches'):
                    match=re.fullmatch(re.escape(p.PREFIX)+r'/batches/([a-f0-9]{32})/manifest.json',key)
                    if not match:continue
                    batch=match.group(1);m,_=p.load_manifest(batch)
                    if m.get('processing_state') not in ('QUEUED','RUNNING'):continue
                    token=self.claim(batch)
                    if token:self.process(batch,token)
                if scan_failed:log.info('Ingestion worker scan recovered')
                scan_failed=False
            except Exception:
                if not scan_failed:log.exception('Ingestion worker scan failed; will retry')
                scan_failed=True
            self.stop_event.wait(self.poll)
    def process(self,batch,token):
        p=mod()
        try:
            mutate(batch,lambda m:m.update(processing_state='RUNNING') if m.get('processing_state')=='QUEUED' else None)
            heartbeat_stop=threading.Event()
            heartbeat_error=[]
            def heartbeat():
                while not heartbeat_stop.wait(30):
                    try:self.renew(batch,token)
                    except Exception as exc:heartbeat_error.append(exc);return
            heartbeat_thread=threading.Thread(target=heartbeat,daemon=True)
            heartbeat_thread.start()
            m,_=p.load_manifest(batch)
            for page in sorted(m['pages']):
                self.check(batch,token)
                m,_=p.load_manifest(batch)
                if self.stop_event.is_set() or m.get('processing_state')!='RUNNING':return
                if m['pages'][page]['status'] in TERMINAL:continue
                if heartbeat_error:raise LostLease()
                self.page(batch,page,token)
                if heartbeat_error:raise LostLease()
            def finish(m):
                if m.get('processing_state')=='RUNNING':
                    stats=statistics(m)
                    m['processing_state']='COMPLETED_WITH_RESCUE_REQUIRED' if stats['rescue_required'] else ('COMPLETED_WITH_ERRORS' if stats['failed_other'] else 'COMPLETED')
                    m['processing_updated_utc']=iso()
            mutate(batch,finish)
        except LostLease:log.warning('Lost ingestion lease for %s',batch)
        except Exception:
            log.exception('Ingestion batch %s worker failed',batch)
            try:mutate(batch,lambda m:m.update(processing_state='FAILED_WORKER'))
            except Exception:log.exception('Could not persist worker failure')
        finally:
            if 'heartbeat_stop' in locals():heartbeat_stop.set()
    def page(self,batch,page,token):
        p=mod();m,_=p.load_manifest(batch);r=m['pages'][page]
        if r['status'] in TERMINAL:return
        stage='registration'
        first_failure=None
        tiled_attempted=False
        try:
            originals={}
            for role in ('clean','returned'):
                data=p.read_obj(p.page_path(batch,page,f'{role}_original.bin'))
                if p.digest(data)!=r['files'][role]['sha256']:raise RuntimeError(f'{role} original hash mismatch')
                originals[role]=data
            clean,returned=p.grayscale(originals['clean']),p.grayscale(originals['returned'])
            recovered=p._recover_registration(batch,page,clean,returned)
            if recovered:
                aligned,objects,diag=recovered
            else:
                if r['status']=='TILED_PENDING':
                    first_failure=r.get('failure') or {'reason':'Previous registration failed'}
                else:
                    try:
                        aligned,H,diag=p.aligned_pair(clean,returned)
                    except (ValueError,p.cv2.error) as exc:
                        first_failure={'reason':str(exc), 'registration_settings':dict(p.REG)}
                if first_failure is not None:
                    tiled_attempted=True
                    proposal,diagnostics=p.create_tiled_proposal(batch,page,clean,returned,originals)
                    self.check(batch,token)
                    def tiled_ready(m):
                        x=m['pages'][page]
                        if x['status'] in TERMINAL:return
                        x.update(status='RESCUE_REQUIRED', pending_tiled_proposal=proposal,
                                 registration={'automatic_gate':'FAIL','error':first_failure.get('reason')},
                                 failure={'reason':first_failure.get('reason'), 'stage':'registration',
                                          'original_failure':first_failure, 'tiled_attempted':True,
                                          'tiled_diagnostics':diagnostics, 'timestamp':iso()})
                        m['processing_updated_utc']=iso()
                    mutate(batch,tiled_ready)
                    return
                objects={'clean.png':p.png(clean),'returned_aligned.png':p.png(aligned),'homography.json':p.canonical(H.tolist())}
                for name,data in objects.items():p._immutable_page_object(batch,page,name,data)
            stage='candidate'
            version=p._resume_candidate(batch,page,clean,aligned,r)
            self.check(batch,token)
            def success(m):
                x=m['pages'][page]
                if x['status'] in TERMINAL:return
                x.update(status='REGISTRATION_REVIEW',registration=diag,candidate_version=version,
                         candidate_algorithm=p.MASK_VERSION,candidate_settings=dict(p.AM),review=None,
                         registration_review=dict(accepted=True,automatic=True,notes='Registration completed; human mask review required',reviewed_utc=iso(),aligned_sha256=p.digest(objects['returned_aligned.png']),homography_sha256=p.digest(objects['homography.json'])))
                m['processing_updated_utc']=iso()
            mutate(batch,success)
        except LostLease:raise
        except Exception as exc:
            self.check(batch,token)
            reason=str(exc)
            # Only scientific registration rejection is rescue-eligible; storage/integrity errors fail closed.
            scientific=stage=='registration' and isinstance(exc,(ValueError,p.cv2.error))
            matches=inliers=None
            match=re.search(r'RANSAC support insufficient:\s*(\d+)\s*/\s*(\d+)',reason)
            if match:inliers,matches=map(int,match.groups())
            failure=dict(reason=reason,stage=stage,matches=matches,inliers=inliers,timestamp=iso(),registration_config_sha256=p.digest(p.canonical(p.REG)),registration_settings=p.REG)
            if tiled_attempted:
                failure.update(tiled_attempted=True, original_failure=first_failure, tiled_failure=reason)
            def fail(m):
                x=m['pages'][page]
                if x['status'] in TERMINAL:return
                x['status']='RESCUE_REQUIRED' if scientific else 'FAILED_OTHER'
                x['registration']={'automatic_gate':'FAIL','error':reason} if scientific else None
                x['failure']=failure;m['processing_updated_utc']=iso()
            mutate(batch,fail)
