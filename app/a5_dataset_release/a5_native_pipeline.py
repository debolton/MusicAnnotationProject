"""Native paired-scans-v1 reader and A5_N88 preparation gate.
Read-only S3; verified evidence ZIP; optional externally produced A1/YOLO artefacts
must be separately verified before declaring the full dataset ready.
"""
import hashlib,io,json,re,zipfile,csv,os,tempfile,shutil
from pathlib import Path
from pathlib import PurePosixPath
import cv2,numpy as np
from fastapi import APIRouter,HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

router=APIRouter(prefix='/api/a5-native',tags=['A5 native release'])
PREFIX='music_annotation_evidence/paired_scan_evidence/v1/releases/'
HEX=re.compile(r'^[a-f0-9]{64}$')
REQUIRED=('clean.png','returned_aligned.png','authoritative_mask.png','homography.json')
MAX_BYTES=40000000

def connection():
 from app.dataset_ingestion import storage as store
 return store.client(),store.settings.bucket

def read(s3,bucket,key):
 try:
  obj=s3.get_object(Bucket=bucket,Key=key)
  if obj.get('ContentLength',0)>MAX_BYTES:raise HTTPException(422,'Object too large')
  b=obj['Body'].read(MAX_BYTES+1)
  if len(b)>MAX_BYTES:raise HTTPException(422,'Object too large')
  return b
 except HTTPException:raise
 except Exception as e:raise HTTPException(502,f'S3 read failed: {type(e).__name__}: {e}')

def json_at(s3,bucket,key):
 try:return json.loads(read(s3,bucket,key))
 except (ValueError,UnicodeError):raise HTTPException(422,f'Invalid JSON: {key}')

def release_prefix(lock):
 if not isinstance(lock,str) or not HEX.fullmatch(lock):raise HTTPException(422,'Invalid lock ID')
 return PREFIX+lock+'/'

def committed(s3,bucket,lock):
 doc=json_at(s3,bucket,release_prefix(lock)+'COMMIT.json')
 if doc.get('schema')!='paired-scans-v1' or doc.get('lock_id')!=lock or type(doc.get('pages')) is not int or doc['pages']<1:raise HTTPException(422,'Invalid paired-scans-v1 COMMIT')
 return doc

def list_pages(s3,bucket,lock):
 base=release_prefix(lock)+'pages/';items=[];token=None
 while True:
  kw={'Bucket':bucket,'Prefix':base,'MaxKeys':1000}
  if token:kw['ContinuationToken']=token
  res=s3.list_objects_v2(**kw)
  for o in res.get('Contents',[]):
   key=o['Key']
   if key.endswith('/metadata.json') and key.startswith(base):
    page=key[len(base):-len('/metadata.json')]
    if page and '/' not in page and page not in items:items.append(page)
  if not res.get('IsTruncated'):break
  token=res.get('NextContinuationToken')
  if not token:raise HTTPException(502,'Incomplete S3 listing')
 return sorted(items)

def metadata(s3,bucket,lock,page):
 if not isinstance(page,str) or not page or '/' in page or page in ('.','..'):raise HTTPException(422,'Invalid page')
 key=release_prefix(lock)+'pages/'+page+'/metadata.json';m=json_at(s3,bucket,key)
 if m.get('page')!=page or not isinstance(m.get('files'),dict):raise HTTPException(422,f'{page}: invalid metadata')
 return m

def page_gate(m):
 errors=[]
 if m.get('review',{}).get('approved') is not True:errors.append('not human approved')
 if m.get('review',{}).get('mask_sha256')!=m.get('files',{}).get('authoritative_mask.png'):errors.append('review mask hash differs from file hash')
 if m.get('training_eligibility')!='ELIGIBLE':errors.append('training eligibility not authorised')
 if m.get('registration',{}).get('automatic_gate')!='PASS':errors.append('registration automatic gate is not PASS')
 return errors

def image(b,name):
 a=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_UNCHANGED)
 if a is None or a.ndim!=2 or a.dtype!=np.uint8:raise HTTPException(422,f'{name}: expected grayscale 8-bit PNG')
 return a

@router.get('/releases')
def releases():
 s3,bucket=connection();items=[];token=None
 while True:
  kw={'Bucket':bucket,'Prefix':PREFIX,'MaxKeys':1000}
  if token:kw['ContinuationToken']=token
  r=s3.list_objects_v2(**kw)
  for obj in r.get('Contents',[]):
   key=obj['Key'];suffix=key[len(PREFIX):]
   if suffix.endswith('/COMMIT.json') and HEX.fullmatch(suffix[:-len('/COMMIT.json')]):items.append({'lock_id':suffix[:-len('/COMMIT.json')]})
  if not r.get('IsTruncated'):break
  token=r.get('NextContinuationToken')
  if not token:raise HTTPException(502,'Incomplete S3 listing')
 return {'releases':items}

@router.get('/inspect')
def inspect(lock_id:str):
 s3,bucket=connection();commit=committed(s3,bucket,lock_id);pages=list_pages(s3,bucket,lock_id)
 if len(pages)!=commit['pages']:raise HTTPException(409,'COMMIT page count differs from page metadata count')
 records=[]
 for page in pages:
  m=metadata(s3,bucket,lock_id,page);records.append({'page':page,'edition':m.get('edition'),'source_group':m.get('source_group'),'approved':m.get('review',{}).get('approved'),'registration_gate':m.get('registration',{}).get('automatic_gate'),'eligibility':m.get('training_eligibility'),'warnings':page_gate(m)})
 return {'lock_id':lock_id,'commit':commit,'pages':records,'status':'PAIRED_EVIDENCE_NOT_A5_TRAIN_READY'}

class Build(BaseModel):
 lock_id:str
 pages:list[str]

@router.post('/prepare')
def prepare(req:Build):
 s3,bucket=connection();commit=committed(s3,bucket,req.lock_id);available=list_pages(s3,bucket,req.lock_id)
 if len(available)!=commit['pages']:raise HTTPException(409,'Incomplete release')
 if not req.pages or len(req.pages)!=len(set(req.pages)) or not set(req.pages).issubset(available):raise HTTPException(422,'Invalid page selection')
 entries=[];records=[]
 for page in sorted(req.pages):
  m=metadata(s3,bucket,req.lock_id,page)
  if m.get('review',{}).get('approved') is not True:raise HTTPException(409,f'{page}: unapproved mask')
  if m.get('review',{}).get('mask_sha256')!=m['files'].get('authoritative_mask.png'):raise HTTPException(409,f'{page}: review hash mismatch')
  if not m.get('source_group'):raise HTTPException(422,f'{page}: missing source group')
  base=release_prefix(req.lock_id)+'pages/'+page+'/';arrays={};inventory={}
  for filename in REQUIRED:
   expected=m['files'].get(filename)
   if not isinstance(expected,str) or not HEX.fullmatch(expected):raise HTTPException(422,f'{page}: missing SHA256 {filename}')
   data=read(s3,bucket,base+filename);actual=hashlib.sha256(data).hexdigest()
   if actual!=expected:raise HTTPException(409,f'{page}: tampered {filename}')
   if filename.endswith('.png'):arrays[filename]=image(data,filename)
   elif filename.endswith('.json'):
    try:json.loads(data)
    except Exception:raise HTTPException(422,f'{page}: invalid homography JSON')
   entries.append((f'pages/{page}/{filename}',data));inventory[filename]=actual
  if len({v.shape for v in arrays.values()})!=1:raise HTTPException(409,f'{page}: image shape mismatch')
  mask=arrays['authoritative_mask.png']
  if not np.isin(mask,[0,255]).all():raise HTTPException(409,f'{page}: nonbinary mask')
  # Preserve REVIEW registration and pending eligibility, do not override it.
  entries.append((f'pages/{page}/metadata.json',json.dumps(m,indent=2).encode()))
  records.append({'page':page,'source_group':m['source_group'],'edition':m.get('edition'),'review_approved':True,'registration_gate':m.get('registration',{}).get('automatic_gate'),'training_eligibility':m.get('training_eligibility'),'sha256':inventory,'status':'VERIFIED_PAIRED_EVIDENCE'})
 release={'schema':'a5-n88-native-ingestor-preparation-v1','lock_id':req.lock_id,'source_commit':commit,'pages':records,'status':'VERIFIED_PAIRED_EVIDENCE_NOT_A5_TRAIN_READY','a1_route_status':'NOT_GENERATED','yolo_probability_status':'NOT_GENERATED','n87_label_status':'NOT_GENERATED','training_authorised':False,'source_role':'paired_scan_evidence','no_s3_writes':True}
 b=io.BytesIO()
 with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
  for path,data in entries:z.writestr(path,data)
  z.writestr('preparation_manifest.json',json.dumps(release,indent=2))
  z.writestr('COMMIT.json',json.dumps(commit,indent=2))
  z.writestr('README.txt','Verified paired-scan evidence. A1 route, frozen YOLO probabilities and Notebook 87 label construction must be supplied separately and checked against A5_N88 before training.\n')
 return Response(b.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="a5_verified_ingestor_evidence.zip"','Cache-Control':'no-store'})


# N87 evidence generation is a separate, explicitly authorised development stage.
# The existing /prepare endpoint is unchanged. Never promote from this endpoint.
class N87Build(BaseModel):
 lock_id:str
 pages:list[str]

@router.get('/n87-config')
def n87_config():
 names=['A5_N87_YOLO_CHECKPOINT','A5_N87_V89_OPERATOR','A5_N87_PRINT_BUNDLE',
        'A5_N87_REMOVE_BUNDLE','A5_N87_CONTRACT_JSON','A5_N87_DEVELOPMENT_ROSTER_JSON']
 return {'configured':{name:bool(os.getenv(name)) for name in names},
         'status':'N87_GENERATOR_ONLY_NOT_TRAINING_READY'}

@router.post('/prepare-n87')
def prepare_n87(req:N87Build):
 from .a5_n87_replacement import generate,sha256_file
 names=['A5_N87_YOLO_CHECKPOINT','A5_N87_V89_OPERATOR','A5_N87_PRINT_BUNDLE',
        'A5_N87_REMOVE_BUNDLE','A5_N87_CONTRACT_JSON','A5_N87_DEVELOPMENT_ROSTER_JSON']
 env={k:os.getenv(k,'') for k in names}
 if any(not v for v in env.values()):
  raise HTTPException(503,'Frozen N87 assets and explicit development roster must be configured on the HF server')
 # Authoritative development roles must be supplied separately. The ingestor's
 # paired_scan_evidence role is NOT a development/training assignment.
 roster=json.loads(Path(env['A5_N87_DEVELOPMENT_ROSTER_JSON']).read_text())
 if not isinstance(roster,list):raise HTTPException(422,'Development roster must be a list')
 allowed={}
 for item in roster:
  if item.get('page') in allowed:raise HTTPException(422,'Duplicate development roster page')
  allowed[item['page']]=item
 if not req.pages or len(set(req.pages))!=len(req.pages):raise HTTPException(422,'Empty/duplicate page selection')
 s3,bucket=connection();commit=committed(s3,bucket,req.lock_id)
 available=list_pages(s3,bucket,req.lock_id)
 if len(available)!=commit['pages'] or not set(req.pages).issubset(available):raise HTTPException(409,'Release/selection incomplete')
 if any(page not in allowed for page in req.pages):raise HTTPException(409,'Pages not explicitly assigned to development roster')
 with tempfile.TemporaryDirectory(prefix='a5_n87_') as tmp:
  root=Path(tmp);local=[]
  for page in sorted(req.pages):
   m=metadata(s3,bucket,req.lock_id,page);assignment=allowed[page]
   if assignment.get('role')!='PAIRED_HITL_DEVELOPMENT' or assignment.get('review_approved') is not True:
    raise HTTPException(409,f'{page}: not approved for development')
   if assignment.get('source_group')!=m.get('source_group'):
    raise HTTPException(409,f'{page}: source group mismatch')
   # REVIEW is not equivalent to PASS; require an explicit independent review
   # attestation that names this exact release and page.
   if (assignment.get('lock_id')!=req.lock_id or
       assignment.get('registration_status')!='REVIEWED' or
       assignment.get('registration_review_approved') is not True):
    raise HTTPException(409,f'{page}: no release-bound registration review attestation')
   if m.get('review',{}).get('approved') is not True or m.get('review',{}).get('mask_sha256')!=m.get('files',{}).get('authoritative_mask.png'):
    raise HTTPException(409,f'{page}: human mask approval invalid')
   base=release_prefix(req.lock_id)+'pages/'+page+'/'
   paths={}
   for filename in REQUIRED:
    expected=m['files'].get(filename)
    if not isinstance(expected,str) or not HEX.fullmatch(expected):raise HTTPException(409,f'{page}: missing pinned {filename}')
    raw=read(s3,bucket,base+filename)
    if hashlib.sha256(raw).hexdigest()!=expected:raise HTTPException(409,f'{page}: SHA256 mismatch {filename}')
    dest=root/(page+'_'+filename);dest.write_bytes(raw);paths[filename]=dest
   obs=image(paths['returned_aligned.png'].read_bytes(),'returned_aligned.png')
   mask=image(paths['authoritative_mask.png'].read_bytes(),'authoritative_mask.png')
   clean=image(paths['clean.png'].read_bytes(),'clean.png')
   if obs.shape!=mask.shape or obs.shape!=clean.shape or not np.isin(mask,[0,255]).all():
    raise HTTPException(409,f'{page}: shape/mask integrity failure')
   # Clean reference deliberately not supplied to the inference generator.
   local.append({'page':page,'observed':str(paths['returned_aligned.png']),
                 'reviewed_mask':str(paths['authoritative_mask.png']),
                 'reviewed_mask_sha256':m['files']['authoritative_mask.png'],
                 'source_group':m['source_group'],'role':'PAIRED_HITL_DEVELOPMENT',
                 'review_approved':True})
  roster_path=root/'verified_development_roster.json';roster_path.write_text(json.dumps(local,indent=2))
  out=root/'generated'
  try:
   result=generate(roster_path,env['A5_N87_YOLO_CHECKPOINT'],env['A5_N87_V89_OPERATOR'],
                   env['A5_N87_PRINT_BUNDLE'],env['A5_N87_REMOVE_BUNDLE'],
                   env['A5_N87_CONTRACT_JSON'],out,device=os.getenv('A5_N87_DEVICE','cpu'))
  except Exception as e:
   raise HTTPException(422,f'N87 evidence generation blocked: {type(e).__name__}: {e}')
  if result.get('dataset_release') is not False or result.get('model_training') is not False:
   raise HTTPException(500,'Generator violated non-release contract')
  archive=io.BytesIO()
  with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
   for f in sorted(out.rglob('*')):
    if f.is_file():z.write(f,'n87_evidence/'+str(f.relative_to(out)))
   z.writestr('source_identity.json',json.dumps({'lock_id':req.lock_id,'source_commit':commit,
        'status':'N87_GENERATOR_EVIDENCE_ONLY_NOT_TRAINING_READY','training_authorised':False},indent=2))
  return Response(archive.getvalue(),media_type='application/zip',headers={
       'Content-Disposition':'attachment; filename="a5_n87_generated_evidence.zip"','Cache-Control':'no-store'})
