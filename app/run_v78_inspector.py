"""Run inside existing HF Space with its boto3 S3 client credentials."""
import json,os,boto3
from v78_evidence_inspector import inspect,DEFAULT_PREFIX
bucket=os.environ.get('V78_INSPECT_BUCKET','MusicAnnotationProject-storage')
prefix=os.environ.get('V78_INSPECT_PREFIX',DEFAULT_PREFIX)
# Configure the S3 endpoint exactly as your existing application does.
endpoint=os.environ.get('S3_ENDPOINT_URL')
s3=boto3.client('s3',endpoint_url=endpoint) if endpoint else boto3.client('s3')
print(json.dumps(inspect(s3,bucket,prefix),indent=2))
