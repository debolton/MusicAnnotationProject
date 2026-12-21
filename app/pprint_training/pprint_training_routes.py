"""p_print trainer API with asynchronous OOF jobs and S3-backed status."""
import re
from fastapi import APIRouter,HTTPException
from pydantic import BaseModel
from app.dataset_ingestion import storage as store
from . import pprint_training_service as service
from . import pprint_jobs as jobs
from . import pprint_prepare as preparation
router=APIRouter(prefix='/api/pprint-training',tags=['p_print training'])
HEX=re.compile('^[a-f0-9]{64}$')
class Dataset(BaseModel):dataset_id:str
class Cohort(BaseModel):dataset_ids:list[str]
class CohortRun(BaseModel):cohort_id:str

def connection():return store.client(),store.settings.bucket
def check(value):
    if not HEX.fullmatch(value):raise HTTPException(422,'Invalid ID')
def invoke(fn,*args):
    try:return fn(*connection(),*args)
    except HTTPException:raise
    except Exception as exc:raise HTTPException(422,f'{type(exc).__name__}: {exc}') from exc
@router.get('/datasets')
def datasets():
    s3,bucket=connection();ids=[];token=None
    while True:
        kw={'Bucket':bucket,'Prefix':service.DATASETS,'MaxKeys':1000}
        if token:kw['ContinuationToken']=token
        r=s3.list_objects_v2(**kw)
        for obj in r.get('Contents',[]):
            key=obj['Key']
            if key.endswith('/COMMIT.json'):
                id=key[len(service.DATASETS):-len('/COMMIT.json')]
                if HEX.fullmatch(id):ids.append(id)
        if not r.get('IsTruncated'):break
        token=r.get('NextContinuationToken')
        if not token:raise HTTPException(502,'Incomplete S3 listing')
    from . import pprint_cohorts as cohorts
    eligible=[];excluded=0
    for dataset_id in sorted(set(ids)):
        try:
            if cohorts.discoverable(s3,bucket,dataset_id):eligible.append(dataset_id)
            else:excluded+=1
        except Exception as exc:
            # A corrupt or unreadable committed dataset must not silently enter training.
            raise HTTPException(502,f'Dataset discovery verification failed for {dataset_id}: {exc}') from exc
    return {'datasets':eligible,'excluded':excluded}
@router.get('/inspect')
def inspect(dataset_id:str):check(dataset_id);return invoke(service.inspect,dataset_id)
@router.post('/smoke-test')
def smoke_test(req:Dataset):check(req.dataset_id);return invoke(service.smoke_run,req.dataset_id)
@router.get('/runs')
def runs():return {'runs':invoke(service.runs)}
@router.post('/cohorts')
def create_cohort(req:Cohort):
    if len(req.dataset_ids)<2 or len(set(req.dataset_ids))!=len(req.dataset_ids):
        raise HTTPException(422,'Select at least two distinct datasets')
    for id in req.dataset_ids:check(id)
    return invoke(service.create_cohort,req.dataset_ids)
@router.get('/cohorts/{cohort_id}')
def inspect_cohort(cohort_id:str):check(cohort_id);return invoke(service.inspect_cohort,cohort_id)
@router.post('/train-oof',status_code=202)
def train_oof(req:CohortRun):
    check(req.cohort_id)
    try:
        s3,bucket=connection()
        return jobs.start(s3,bucket,req.cohort_id,service.train_oof)
    except Exception as exc:raise HTTPException(409,f'Training launch blocked: {type(exc).__name__}: {exc}') from exc
@router.get('/jobs')
def list_jobs():return {'jobs':invoke(jobs.list_jobs)}
@router.get('/jobs/{job_id}')
def status(job_id:str):check(job_id);return invoke(jobs.monitored,job_id)
@router.post('/jobs/{job_id}/cancel')
def cancel(job_id:str):check(job_id);return invoke(jobs.request_cancel,job_id)

@router.post('/prepare',status_code=202)
def prepare(req:CohortRun):
    check(req.cohort_id)
    return invoke(preparation.start,req.cohort_id)
@router.get('/prepare/{cohort_id}')
def preparation_status(cohort_id:str):
    check(cohort_id)
    return invoke(preparation.ready,cohort_id)
