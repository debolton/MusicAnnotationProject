"""Immutable, reference-only multi-release cohort manifests."""
import hashlib,io,json,re
import pandas as pd
from .pprint_trainer import CHANNELS
DATASETS='music_annotation_evidence/v89_p_print/datasets/'
COHORTS='music_annotation_evidence/v89_p_print/cohorts/'
RUNS='music_annotation_evidence/v89_p_print/training_runs/'
HEX=re.compile(r'^[a-f0-9]{64}$')
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def get(s3,bucket,key,expected=None):
 obj=s3.get_object(Bucket=bucket,Key=key)
 if obj.get('ContentLength',0)>250_000_000:raise ValueError('Oversized S3 object')
 b=obj['Body'].read(250_000_001)
 if len(b)>250_000_000 or expected and sha(b)!=expected:raise ValueError('S3 object integrity failure '+key)
 return b
def committed(s3,bucket,dataset_id):
 if not HEX.fullmatch(dataset_id):raise ValueError('Invalid dataset ID')
 prefix=DATASETS+dataset_id+'/';raw=get(s3,bucket,prefix+'COMMIT.json');commit=json.loads(raw)
 files=commit.get('files')
 if not isinstance(files,dict):raise ValueError('Missing file hash inventory')
 for name in ('dataset_manifest.json','observable_lock.json','stable_training_sample.parquet','eligible_pixel_manifest.parquet'):
  if name not in files or not HEX.fullmatch(files[name]):raise ValueError('Uncommitted file '+name)
 def read(name):return get(s3,bucket,prefix+name,files[name])
 manifest=json.loads(read('dataset_manifest.json'));lock=json.loads(read('observable_lock.json'))
 if tuple(lock.get('channels',()))!=CHANNELS or lock.get('patch')!=33:raise ValueError('Channel lock incompatible')
 if manifest.get('development_only') is not True:raise ValueError('Only explicit development releases may train')
 stable=pd.read_parquet(io.BytesIO(read('stable_training_sample.parquet')))
 eligible=pd.read_parquet(io.BytesIO(read('eligible_pixel_manifest.parquet')))
 def normalize(df,stable_mode):
  df=df.copy()
  if 'truth' in df and 'label' not in df:df=df.rename(columns={'truth':'label'})
  required={'page','source_group','y','x','label'}
  if not required.issubset(df):raise ValueError('Missing columns '+str(required-set(df)))
  if df[list(required)].isna().any().any():raise ValueError('Null source or pixel identity')
  if df.duplicated(['page','y','x']).any():raise ValueError('Duplicate coordinates')
  if not df.label.isin([0,1] if stable_mode else [0,1,2]).all():raise ValueError('Invalid labels')
  if df.source_group.astype(str).str.strip().eq('').any():raise ValueError('Empty source group')
  return df
 stable=normalize(stable,True);eligible=normalize(eligible,False)
 if not set(zip(stable.page,stable.y,stable.x)).issubset(set(zip(eligible.page,eligible.y,eligible.x))):raise ValueError('Stable centres not eligible')
 if len(stable)==0 or len(eligible)==0:raise ValueError('Empty dataset')
 # Every page has one source group and a single release identity.
 both=pd.concat([stable[['page','source_group']],eligible[['page','source_group']]])
 if (both.groupby('page').source_group.nunique()!=1).any():raise ValueError('Inconsistent page source group')
 for name in files:
  if name.startswith('observable_channel_cache/') and name.endswith('/observable_channels.npz'):
   if not HEX.fullmatch(files[name]):raise ValueError('Invalid channel archive hash')
 for page in eligible.page.unique():
  if f'observable_channel_cache/{page}/observable_channels.npz' not in files:raise ValueError('Missing committed page channels '+str(page))
 return {'dataset_id':dataset_id,'commit_sha256':sha(raw),'lock_sha256':files['observable_lock.json'],'manifest':manifest,'files':files,'stable':stable,'eligible':eligible}

def assemble(s3,bucket,ids):
 if not isinstance(ids,list) or not 1<=len(ids)<=100 or len(ids)!=len(set(ids)):raise ValueError('Choose 1-100 distinct datasets')
 releases=[committed(s3,bucket,x) for x in sorted(ids)]
 if len({r['lock_sha256'] for r in releases})!=1:raise ValueError('Observable lock mismatch across releases')
 stable=[];eligible=[];pages={};roles={};sources={}
 for r in releases:
  ds=r['dataset_id']
  for name,df,collector in [('stable',r['stable'],stable),('eligible',r['eligible'],eligible)]:
   q=df.copy();q['dataset_id']=ds;collector.append(q)
  for page,g in r['eligible'].groupby('page'):
   if page in pages:raise ValueError('Duplicate page across releases: '+str(page))
   pages[page]=ds;group=str(g.source_group.iloc[0]);sources.setdefault(group,set()).add(ds)
  # Explicit exclusion roles, never infer permission from filename.
  for key in ('excluded_from_development','independent_holdout','frozen_independent'):
   if r['manifest'].get(key) is True:raise ValueError('Release has protected holdout role')
 s=pd.concat(stable,ignore_index=True);e=pd.concat(eligible,ignore_index=True)
 if s.groupby('source_group').label.nunique().min()<2:raise ValueError('Each source group needs both classes')
 if len(s.source_group.unique())<3:raise ValueError('At least 3 independent source groups required')
 # A source group may span releases, but must stay together in the same held-out fold.
 definition={'schema':'pprint-cohort-v1','datasets':[{'dataset_id':r['dataset_id'],'commit_sha256':r['commit_sha256'],'observable_lock_sha256':r['lock_sha256']} for r in releases],
  'pages':len(pages),'source_groups':int(s.source_group.nunique()),'stable_samples':len(s),'eligible_pixels':len(e),'role':'DEVELOPMENT_ONLY','no_array_copy':True}
 identity=sha(canonical(definition));return identity,definition,releases,s,e

def create(s3,bucket,ids):
 cid,definition,_,_,_=assemble(s3,bucket,ids);base=COHORTS+cid+'/'
 payload=canonical(definition)
 try:
  existing=get(s3,bucket,base+'cohort.json')
  if existing!=payload:raise ValueError('Existing cohort mismatch')
 except Exception as exc:
  if getattr(exc,'response',{}).get('Error',{}).get('Code') not in ('NoSuchKey','404'):raise
  s3.put_object(Bucket=bucket,Key=base+'cohort.json',Body=payload,IfNoneMatch='*')
 return {'cohort_id':cid,**definition}

def load(s3,bucket,cid):
 if not HEX.fullmatch(cid):raise ValueError('Invalid cohort ID')
 definition=json.loads(get(s3,bucket,COHORTS+cid+'/cohort.json'))
 ids=[d['dataset_id'] for d in definition['datasets']]
 got,rebuilt,releases,s,e=assemble(s3,bucket,ids)
 if got!=cid or rebuilt!=definition:raise ValueError('Cohort changed or corrupted')
 return definition,releases,s,e
