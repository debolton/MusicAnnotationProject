"""CPU-only preparation and durable cohort-specific readiness marker."""
import hashlib,io,json,os,threading,uuid
from datetime import datetime,timezone
from functools import lru_cache
import numpy as np
from . import pprint_cohorts as cohort
from .pprint_trainer import CHANNELS,padded
from .pprint_channel_cache import load_page,identity,REPO,VERSION
PREFIX='music_annotation_evidence/v89_p_print/preparations/'
ACTIVE={};LOCK=threading.Lock()
def key(cid,name):return PREFIX+cid+'/'+name
def get(s3,bucket,cid):
 try:return json.loads(cohort.get(s3,bucket,key(cid,'status.json')))
 except Exception as e:
  if getattr(e,'response',{}).get('Error',{}).get('Code') in ('NoSuchKey','404'):return {'cohort_id':cid,'state':'NOT_PREPARED'}
  raise
def prepare(s3,bucket,cid,report):
 definition,releases,stable,eligible=cohort.load(s3,bucket,cid)
 lookup={r['dataset_id']:r for r in releases}
 pages=sorted(set((str(ds),str(pg)) for frame in (stable,eligible) for ds,pg in zip(frame.dataset_id,frame.page)))
 if not pages:raise ValueError('Empty cohort')
 records=[]
 for i,(ds,page) in enumerate(pages,1):
  checkpoint=key(cid,'pages/'+hashlib.sha256((ds+'\0'+page).encode()).hexdigest()+'.json')
  try:
   prior=json.loads(cohort.get(s3,bucket,checkpoint))
   remote='music_annotation_evidence/v89_p_print/page_channels/v3/'+prior['identity'][:2]+'/'+prior['identity']+'.npz'
   meta=json.loads(cohort.get(s3,bucket,remote+'.json'))
   raw_cached=cohort.get(s3,bucket,remote,meta['sha256'])
   if (prior['dataset_id'],prior['page'])==(ds,page) and meta['identity']==prior['identity'] and len(raw_cached)==meta['bytes']:
    records.append(prior)
    report(stage='preparing_pages',pages_completed=i,pages_total=len(pages),progress_percent=int(95*i/len(pages)))
    continue
  except Exception as e:
   if 'mismatch' in str(e).lower() or 'conflict' in str(e).lower():raise
  name=f'observable_channel_cache/{page}/observable_channels.npz';rel=lookup[ds]
  raw=cohort.get(s3,bucket,cohort.DATASETS+ds+'/'+name,rel['files'][name])
  with np.load(io.BytesIO(raw),allow_pickle=False) as z:
   if set(z.files)!=set(CHANNELS):raise ValueError('Channel schema mismatch')
   arrays=padded({k:z[k] for k in CHANNELS})
  ident=identity(arrays)
  _,status,size=load_page(arrays,upload=True,s3=s3,bucket=bucket)
  checkpoint=key(cid,'pages/'+hashlib.sha256((ds+'\0'+page).encode()).hexdigest()+'.json')
  entry={'dataset_id':ds,'page':page,'identity':ident,'bytes':size,'cache_status':status}
  s3.put_object(Bucket=bucket,Key=checkpoint,Body=json.dumps(entry,sort_keys=True).encode(),ContentType='application/json')
  records.append(entry)
  report(stage='preparing_pages',pages_completed=i,pages_total=len(pages),progress_percent=int(95*i/len(pages)))
 marker={'schema':'pprint-cpu-ready-v1','cohort_id':cid,'repo':'S3','version':VERSION,'pages':records,'pages_total':len(pages),'created_utc':datetime.now(timezone.utc).isoformat()}
 blob=json.dumps(marker,sort_keys=True).encode();s3.put_object(Bucket=bucket,Key=key(cid,'READY.json'),Body=blob,ContentType='application/json')
 return hashlib.sha256(blob).hexdigest()
def ready(s3,bucket,cid):
 status=get(s3,bucket,cid)
 try:marker=json.loads(cohort.get(s3,bucket,key(cid,'READY.json')))
 except Exception as e:
  if getattr(e,'response',{}).get('Error',{}).get('Code') in ('NoSuchKey','404'):return {**status,'ready':False}
  raise
 definition,releases,stable,eligible=cohort.load(s3,bucket,cid)
 pages=set((str(ds),str(pg)) for frame in (stable,eligible) for ds,pg in zip(frame.dataset_id,frame.page))
 actual={(x['dataset_id'],x['page']) for x in marker['pages']}
 for item in marker['pages']:
  remote='music_annotation_evidence/v89_p_print/page_channels/v3/'+item['identity'][:2]+'/'+item['identity']+'.npz'
  try:
   meta=json.loads(cohort.get(s3,bucket,remote+'.json'))
   if meta['identity']!=item['identity'] or meta['bytes']!=item['bytes']:return {**status,'ready':False,'error':'Archive identity/size mismatch'}
   cohort.get(s3,bucket,remote,meta['sha256'])
  except Exception:return {**status,'ready':False,'error':'Prepared archive unavailable or corrupt'}
 return {**status,'ready':status.get('state')=='COMPLETED' and marker['cohort_id']==cid and marker['repo']=='S3' and marker['version']==VERSION and pages==actual,'pages_total':len(actual)}
def start(s3,bucket,cid):
 cohort.load(s3,bucket,cid)
 with LOCK:
  if cid in ACTIVE and ACTIVE[cid].is_alive():raise RuntimeError('Preparation already running in this process')
  state={'cohort_id':cid,'state':'QUEUED','stage':'queued','progress_percent':0,'pages_completed':0,'error':None,'job_id':uuid.uuid4().hex}
  def save():s3.put_object(Bucket=bucket,Key=key(cid,'status.json'),Body=json.dumps(state).encode())
  save()
  def worker():
   try:
    state.update(state='RUNNING',stage='preparing_pages');save()
    def report(**fields):state.update(fields);save()
    checksum=prepare(s3,bucket,cid,report)
    state.update(state='COMPLETED',stage='ready',progress_percent=100,manifest_sha256=checksum);save()
   except Exception as e:state.update(state='FAILED',stage='failed',error=f'{type(e).__name__}: {e}');save()
   finally:
    with LOCK:ACTIVE.pop(cid,None)
  t=threading.Thread(target=worker,daemon=True,name='pprint-cpu-'+cid[:8]);ACTIVE[cid]=t;t.start()
  return state
