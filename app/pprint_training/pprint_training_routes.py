"""Separate p_print trainer API; shares the existing dataset-ingestion S3 connector."""
import re
from fastapi import APIRouter,HTTPException
from pydantic import BaseModel
from app.dataset_ingestion import storage as store
from . import pprint_training_service as service
router=APIRouter(prefix='/api/pprint-training',tags=['p_print training'])
HEX=re.compile(r'^[0-9a-f]{64}$')
class Dataset(BaseModel):
    dataset_id:str

def connection():return store.client(),store.settings.bucket

def check(value):
    if not HEX.fullmatch(value):raise HTTPException(422,'Invalid dataset ID')

@router.get('/datasets')
def datasets():
    s3,bucket=connection();prefix=service.DATASETS
    names=[];token=None
    while True:
        kw={'Bucket':bucket,'Prefix':prefix,'MaxKeys':1000}
        if token:kw['ContinuationToken']=token
        response=s3.list_objects_v2(**kw)
        for item in response.get('Contents',[]):
            key=item['Key']
            if key.endswith('/COMMIT.json'):
                identity=key[len(prefix):-len('/COMMIT.json')]
                if HEX.fullmatch(identity):names.append(identity)
        if not response.get('IsTruncated'):break
        token=response.get('NextContinuationToken')
        if not token:raise HTTPException(502,'Incomplete S3 listing')
    return {'datasets':sorted(set(names))}

@router.get('/inspect')
def inspect(dataset_id:str):
    check(dataset_id)
    try:return service.inspect(*connection(),dataset_id)
    except Exception as exc:raise HTTPException(422,f'Dataset inspection blocked: {exc}') from exc

@router.post('/smoke-test')
def smoke_test(req:Dataset):
    check(req.dataset_id)
    try:return service.smoke_run(*connection(),req.dataset_id)
    except Exception as exc:raise HTTPException(422,f'Smoke test blocked: {type(exc).__name__}: {exc}') from exc

@router.get('/runs')
def runs():
    try:return {'runs':service.runs(*connection())}
    except Exception as exc:raise HTTPException(502,f'Run listing failed: {exc}') from exc

@router.post('/train-oof')
def train_oof(req:Dataset):
    check(req.dataset_id)
    raise HTTPException(409,'OOF challenger training is not yet implemented or authorised. No model was trained.')
