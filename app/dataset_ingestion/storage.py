from pathlib import PurePosixPath
import boto3
from botocore.config import Config
from .config import settings
_client=None

def client():
    global _client
    if not settings.access_key or not settings.secret_key: raise RuntimeError('HF S3 credentials are not configured.')
    if not settings.access_key.startswith('HFAK'): raise RuntimeError('HF_S3_ACCESS_KEY_ID does not look like a Hugging Face S3 access key.')
    if _client is None:
        _client=boto3.client('s3',endpoint_url=settings.endpoint or f'https://{settings.namespace}.s3.hf.co',aws_access_key_id=settings.access_key,aws_secret_access_key=settings.secret_key,config=Config(region_name=settings.region,s3={'addressing_style':'path'},retries={'max_attempts':8,'mode':'standard'}))
    return _client

def key(relative):
    raw=str(relative).strip().strip('/')
    if not raw or '\\' in raw or '..' in PurePosixPath(raw).parts: raise ValueError('Invalid bucket key.')
    return f'{settings.prefix}/{raw}' if settings.prefix else raw

def get_bytes(relative): return client().get_object(Bucket=settings.bucket,Key=key(relative))['Body'].read()
def list_keys(relative_prefix):
    paginator=client().get_paginator('list_objects_v2'); out=[]
    for page in paginator.paginate(Bucket=settings.bucket,Prefix=key(relative_prefix).rstrip('/')+'/'):
        out.extend(x['Key'] for x in page.get('Contents',[]))
    base=(settings.prefix+'/' if settings.prefix else '')
    return [x[len(base):] if x.startswith(base) else x for x in out]
