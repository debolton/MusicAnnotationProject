"""Explicit, guarded cleanup of ONE draft paired-scan batch. DRY RUN by default.
Requires configured boto3 credentials, bucket and optional S3 key prefix.
Usage: python s3_batch_cleanup.py --bucket NAME --batch-id 32_HEX --prefix OPTIONAL
Deletion: add --execute --confirm-batch-id SAME_32_HEX
Never touches releases. Refuses PREPARED/PUBLISHED and reviewed pages.
"""
import argparse, boto3, json, re, os

namespace: str = os.getenv('HF_S3_NAMESPACE','debolton').strip()
bucket: str = (os.getenv('HF_EVIDENCE_BUCKET') or os.getenv('HF_S3_BUCKET') or 'MusicAnnotationProject-storage').strip()
access_key: str = (os.getenv('HF_S3_ACCESS_KEY_ID') or os.getenv('AWS_ACCESS_KEY_ID') or '').strip()
secret_key: str = (os.getenv('HF_S3_SECRET_ACCESS_KEY') or os.getenv('AWS_SECRET_ACCESS_KEY') or '').strip()
endpoint: str = os.getenv('HF_S3_ENDPOINT_URL','').strip()
region: str = os.getenv('HF_S3_REGION','us-east-1').strip() or 'us-east-1'
prefix: str = os.getenv('HF_S3_PREFIX','music_annotation_evidence').strip().strip('/')


p=argparse.ArgumentParser();p.add_argument('--bucket',required=True);p.add_argument('--batch-id',required=True)
p.add_argument('--prefix',default='');p.add_argument('--execute',action='store_true');p.add_argument('--confirm-batch-id',default='')
a=p.parse_args()
if not re.fullmatch('[0-9a-f]{32}',a.batch_id):p.error('Invalid batch ID')
root='/'.join(x for x in [a.prefix.strip('/'),'paired_scan_evidence/v1/batches',a.batch_id] if x)
s3=boto3.client('s3');manifest_key=root+'/manifest.json'
m=json.loads(s3.get_object(Bucket=a.bucket,Key=manifest_key)['Body'].read())
if m.get('batch_id')!=a.batch_id or m.get('state')!='DRAFT':p.error('Not the specified DRAFT batch')
if any(r.get('review') or r.get('status')=='REVIEWED' for r in m['pages'].values()):p.error('Reviewed evidence exists: refuse deletion')
keys=[]
for page in s3.get_paginator('list_objects_v2').paginate(Bucket=a.bucket,Prefix=root+'/'):
 keys.extend(x['Key'] for x in page.get('Contents',[]))
if manifest_key not in keys:p.error('Manifest missing from listing')
print(json.dumps({'bucket':a.bucket,'batch_id':a.batch_id,'state':m['state'],'objects':len(keys),'keys':keys},indent=2))
if not a.execute:print('DRY RUN: no objects deleted');raise SystemExit(0)
if a.confirm_batch_id!=a.batch_id:p.error('Exact --confirm-batch-id required')
for i in range(0,len(keys),1000):
 response=s3.delete_objects(Bucket=a.bucket,Delete={'Objects':[{'Key':k} for k in keys[i:i+1000]],'Quiet':False})
 if response.get('Errors'):raise RuntimeError(response['Errors'])
print('Deleted listed objects for this DRAFT batch only.')
