"""Reference-only S3 cohorts, no duplication of page arrays."""
import io,json,re
import pandas as pd
DATASETS='music_annotation_evidence/v89_p_print/datasets/'
RUNS='music_annotation_evidence/v89_p_print/training_runs/'
COHORTS='music_annotation_evidence/v89_p_print/cohorts/'
DESIGNATIONS='music_annotation_evidence/v89_p_print/source_designations/v1/'
HEX=re.compile('^[a-f0-9]{64}$')
INTENDED_USES={'model_training','pprint_final_cnn','pprint_calibration',
               'pprint_threshold','pprint_comparison'}
TRAINING_USES={'model_training','pprint_final_cnn'}
from app.common import canonical_json as canonical, sha256_bytes as sha
def get(s3,bucket,key,expected=None):
    obj=s3.get_object(Bucket=bucket,Key=key)
    if obj.get('ContentLength',0)>250_000_000:raise ValueError('Oversized S3 object')
    raw=obj['Body'].read(250_000_001)
    if len(raw)>250_000_000 or expected and sha(raw)!=expected:raise ValueError('SHA mismatch '+key)
    return raw

def missing_purposes(lock):
    pages=lock.get('pages')
    if not isinstance(pages,list) or not pages:
        raise ValueError('Source-purpose provenance missing')
    missing=set()
    existing={}
    seen=set()
    for row in pages:
        if not isinstance(row,dict):
            raise ValueError('Invalid source-purpose provenance')
        page,group,purpose=row.get('page'),row.get('source_group'),row.get('intended_use')
        if not isinstance(page,str) or not page or page in seen or not isinstance(group,str) or not group:
            raise ValueError('Invalid source-purpose provenance')
        seen.add(page)
        if not isinstance(purpose,str) or purpose not in INTENDED_USES:
            missing.add(group)
        else:
            previous=existing.setdefault(group,purpose)
            if previous!=purpose:
                raise ValueError('Source group has conflicting intended uses')
    return missing,existing

def designation_lock(s3,bucket,id):
    if not HEX.fullmatch(id):raise ValueError('Invalid dataset ID')
    base=DATASETS+id+'/'
    commit=json.loads(get(s3,bucket,base+'COMMIT.json'))
    digest=commit.get('files',{}).get('observable_lock.json')
    if commit.get('schema')!='a5-build-only-v1' or not isinstance(digest,str) or not HEX.fullmatch(digest):
        raise ValueError('Invalid committed observable lock')
    return digest,json.loads(get(s3,bucket,base+'observable_lock.json',digest))

def designate(s3,bucket,id,uses):
    digest,lock=designation_lock(s3,bucket,id)
    missing,existing=missing_purposes(lock)
    if (not missing or not isinstance(uses,dict) or set(uses)!=missing
            or any(not isinstance(value,str) or value not in INTENDED_USES for value in uses.values())
            or any(group in existing and existing[group]!=value for group,value in uses.items())):
        raise ValueError('Select a valid, consistent intended use for each undesignated source group')
    payload={'schema':'pprint-source-designation-v1','dataset_id':id,
             'observable_lock_sha256':digest,'source_group_intended_uses':uses}
    raw=canonical(payload)
    key=DESIGNATIONS+id+'.json'
    try:
        s3.put_object(Bucket=bucket,Key=key,Body=raw,IfNoneMatch='*')
    except Exception as exc:
        if getattr(exc,'response',{}).get('Error',{}).get('Code') not in ('PreconditionFailed','412','ConditionalRequestConflict','409'):
            raise
        if get(s3,bucket,key)!=raw:
            raise ValueError('A different designation already exists') from exc
    return payload

def resolve_purposes(s3,bucket,id,lock,digest):
    missing,existing=missing_purposes(lock)
    if not missing:return {},None
    try:
        raw=get(s3,bucket,DESIGNATIONS+id+'.json')
    except Exception as exc:
        if getattr(exc,'response',{}).get('Error',{}).get('Code') in ('NoSuchKey','404'):
            return {},None
        raise
    payload=json.loads(raw)
    uses=payload.get('source_group_intended_uses')
    if (payload.get('schema')!='pprint-source-designation-v1' or payload.get('dataset_id')!=id
            or payload.get('observable_lock_sha256')!=digest or not isinstance(uses,dict)
            or set(uses)!=missing
            or any(not isinstance(value,str) or value not in INTENDED_USES for value in uses.values())
            or any(group in existing and existing[group]!=value for group,value in uses.items())):
        raise ValueError('Invalid source designation')
    return uses,sha(raw)

def committed(s3,bucket,id):
    if not HEX.fullmatch(id):raise ValueError('Invalid dataset ID')
    base=DATASETS+id+'/';raw=get(s3,bucket,base+'COMMIT.json');c=json.loads(raw)
    if c.get('schema')!='a5-build-only-v1':raise ValueError('Invalid COMMIT')
    files=c.get('files',{})
    names=['dataset_manifest.json','observable_lock.json','stable_training_sample.parquet','eligible_pixel_manifest.parquet']
    if any(n not in files for n in names):raise ValueError('Missing committed inputs')
    manifest=json.loads(get(s3,bucket,base+names[0],files[names[0]]))
    if manifest.get('status')!='BUILD_COMPLETE_TRAINING_BLOCKED':raise ValueError('Dataset is not a trainable p_print build')
    if manifest.get('eligible',0)<=0:raise ValueError('Dataset has no eligible print pixels')
    lock=json.loads(get(s3,bucket,base+names[1],files[names[1]]))
    if manifest.get('development_only') is not True or lock.get('patch')!=33:raise ValueError('Ineligible schema')
    from .pprint_trainer import CHANNELS
    if tuple(lock.get('channels',[]))!=CHANNELS:raise ValueError('Channel mismatch')
    frames=[]
    for name in names[2:]:
        df=pd.read_parquet(io.BytesIO(get(s3,bucket,base+name,files[name])))
        needed={'page','source_group','y','x','label'}
        if not needed.issubset(df.columns) or df[list(needed)].isna().any().any():raise ValueError('Missing fields')
        if df.duplicated(['page','y','x']).any():raise ValueError('Duplicate coordinates')
        if not df.label.isin([0,1] if name.startswith('stable') else [0,1,2]).all():raise ValueError('Invalid label')
        frames.append(df)
    stable,eligible=frames
    source_group_purposes={}
    lock_pages=lock.get('pages')
    if not isinstance(lock_pages,list) or not lock_pages:
        raise ValueError(f'{id}: source-purpose provenance missing')
    designated,designation_sha=resolve_purposes(s3,bucket,id,lock,files['observable_lock.json'])
    pages_by_name={}
    for record in lock_pages:
        if not isinstance(record,dict):
            raise ValueError(f'{id}: invalid source-purpose provenance')
        page=record.get('page')
        group=record.get('source_group')
        purpose=record.get('intended_use')
        if not isinstance(purpose,str) or purpose not in INTENDED_USES:
            purpose=designated.get(group)
        if (not isinstance(page,str) or not page or page in pages_by_name
                or not isinstance(group,str) or not group
                or not isinstance(purpose,str) or purpose not in INTENDED_USES):
            raise ValueError(f'{id}: invalid source-purpose provenance')
        pages_by_name[page]=(group,purpose)
        previous=source_group_purposes.setdefault(group,purpose)
        if previous!=purpose:
            raise ValueError(f'{id}: source group has conflicting intended uses')
    for page,group in eligible[['page','source_group']].drop_duplicates().itertuples(index=False,name=None):
        if pages_by_name.get(str(page), (None,None))[0]!=str(group):
            raise ValueError(f'{id}/{page}: source-purpose identity mismatch')
    if not set(zip(stable.page,stable.y,stable.x)).issubset(set(zip(eligible.page,eligible.y,eligible.x))):raise ValueError('Stable not eligible')
    columns=['page','y','x','source_group','label']
    matched=stable[columns].merge(eligible[columns],on=['page','y','x'],how='left',
                                  validate='one_to_one',suffixes=('_stable','_eligible'))
    if not matched.source_group_stable.eq(matched.source_group_eligible).all() or not matched.label_stable.eq(matched.label_eligible).all():
        raise ValueError('Stable truth or source group differs from eligible manifest')
    if eligible.groupby('page').source_group.nunique().gt(1).any():
        raise ValueError('Page belongs to multiple source groups')
    for page in eligible.page.unique():
        if f'observable_channel_cache/{page}/observable_channels.npz' not in files:raise ValueError('Missing page archive')
    return {'dataset_id':id,'commit_sha256':sha(raw),'lock_sha256':files['observable_lock.json'],'manifest':manifest,'files':files,'stable':stable,'eligible':eligible,'observable_lock':lock,'source_group_purposes':source_group_purposes,'designation_sha256':designation_sha}
def discoverable(s3,bucket,id):
    return discoverable_details(s3,bucket,id) is not None

def discoverable_details(s3,bucket,id):
    if not HEX.fullmatch(id):return None
    base=DATASETS+id+'/'
    raw=get(s3,bucket,base+'COMMIT.json')
    commit=json.loads(raw)
    if commit.get('schema')!='a5-build-only-v1':return None
    files=commit.get('files',{})
    required=('dataset_manifest.json','observable_lock.json','stable_training_sample.parquet','eligible_pixel_manifest.parquet')
    if not all(name in files for name in required):return None
    manifest=json.loads(get(s3,bucket,base+'dataset_manifest.json',files['dataset_manifest.json']))
    if manifest.get('status')!='BUILD_COMPLETE_TRAINING_BLOCKED':return None
    if manifest.get('eligible',0)<=0 or manifest.get('development_only') is not True:return None
    lock=json.loads(get(s3,bucket,base+'observable_lock.json',files['observable_lock.json']))
    from .pprint_trainer import CHANNELS
    if lock.get('patch')!=33 or tuple(lock.get('channels',[]))!=CHANNELS:return None
    pages=lock.get('pages')
    page_names=[]
    source_group_purposes={}
    if isinstance(pages,list):
        try:
            missing,_=missing_purposes(lock)
        except ValueError:
            missing=set()
            designated={}
        else:
            designated,_=resolve_purposes(s3,bucket,id,lock,files['observable_lock.json'])
        page_names=[page['page'] for page in pages
                    if isinstance(page,dict) and isinstance(page.get('page'),str)]
        for page in pages:
            if not isinstance(page,dict) or not isinstance(page.get('source_group'),str):
                continue
            group,purpose=page['source_group'],page.get('intended_use')
            if not isinstance(purpose,str) or purpose not in INTENDED_USES:
                purpose=designated.get(group)
            if purpose in INTENDED_USES:
                source_group_purposes[group]=purpose
        missing-=set(designated)
    else:missing=set()
    result={'pages':page_names,'source_group_intended_uses':source_group_purposes}
    if missing:result['undesignated_source_groups']=sorted(missing)
    return result

def observed_page_hashes(dataset_id, eligible, lock):
    pages=lock.get('pages') if isinstance(lock,dict) else None
    if not isinstance(pages,list):
        raise ValueError(f'{dataset_id}: observable page provenance missing')
    indexed={}
    for record in pages:
        page=record.get('page') if isinstance(record,dict) else None
        if not isinstance(page,str) or page in indexed:
            raise ValueError(f'{dataset_id}: duplicate or invalid observable page')
        indexed[page]=record
    for page,group in eligible[['page','source_group']].drop_duplicates().itertuples(index=False,name=None):
        record=indexed.get(str(page))
        if not record or record.get('source_group')!=group:
            raise ValueError(f'{dataset_id}/{page}: observable source identity mismatch')
        hashes=record.get('observable_semantic_hashes')
        digest=hashes.get('obs') if isinstance(hashes,dict) else None
        if not isinstance(digest,str) or not HEX.fullmatch(digest):
            raise ValueError(f'{dataset_id}/{page}: observed image identity missing')
        yield str(page),str(group),digest

def assemble(s3,bucket,ids,*,check_duplicate_content=True):
    if not isinstance(ids,list) or not 1<=len(ids)<=100 or len(ids)!=len(set(ids)):raise ValueError('Distinct releases required')
    releases=[committed(s3,bucket,id) for id in sorted(ids)]
    # Lock hashes identify different releases; compare schema above instead.
    stable=[];eligible=[];pages=set();observations={};source_group_purposes={}
    for r in releases:
        for group,purpose in r['source_group_purposes'].items():
            previous=source_group_purposes.setdefault(group,purpose)
            if previous!=purpose:
                raise ValueError(f'Conflicting intended uses for source group {group}')
        for name,target in [('stable',stable),('eligible',eligible)]:
            df=r[name].copy();df['dataset_id']=r['dataset_id'];target.append(df)
        for page in r['eligible'].page.unique():
            pages.add((r['dataset_id'],page))
        if check_duplicate_content:
            for page,_,digest in observed_page_hashes(r['dataset_id'],r['eligible'],r['observable_lock']):
                if digest in observations:
                    previous_dataset,previous_page=observations[digest]
                    raise ValueError(f'Duplicate observed page content: {previous_dataset}/{previous_page} and {r["dataset_id"]}/{page}')
                observations[digest]=(r['dataset_id'],page)
    s=pd.concat(stable,ignore_index=True);e=pd.concat(eligible,ignore_index=True)
    groups=s.source_group.nunique()
    if groups<3:raise ValueError(f'At least 3 distinct source groups with stable training samples are required; selected datasets contain {groups}. Different datasets can share a source group. Inspect each dataset and add releases from independent source groups.')
    if set(s.label.unique())!={0,1}:raise ValueError('Both classes required')
    definition={'schema':'pprint-cohort-v1','datasets':[{'dataset_id':r['dataset_id'],'commit_sha256':r['commit_sha256'],'observable_lock_sha256':r['lock_sha256']} for r in releases], 'pages':len(pages),'source_groups':int(s.source_group.nunique()),'source_group_intended_uses':dict(sorted(source_group_purposes.items())),'stable_samples':len(s),'eligible_pixels':len(e),'role':'DEVELOPMENT_ONLY','no_array_copy':True}
    for entry,release in zip(definition['datasets'],releases):
        if release.get('designation_sha256'):
            entry['source_designation_sha256']=release['designation_sha256']
    return sha(canonical(definition)),definition,releases,s,e
def create(s3,bucket,ids):
    cid,definition,*_=assemble(s3,bucket,ids);key=COHORTS+cid+'/cohort.json';raw=canonical(definition)
    try:
        existing=get(s3,bucket,key)
        if existing!=raw:raise ValueError('Cohort mismatch')
    except Exception as exc:
        if getattr(exc,'response',{}).get('Error',{}).get('Code') not in ('NoSuchKey','404'):raise
        s3.put_object(Bucket=bucket,Key=key,Body=raw,IfNoneMatch='*')
    return {'cohort_id':cid,**definition}
def load(s3,bucket,cid):
    if not HEX.fullmatch(cid):raise ValueError('Invalid cohort')
    d=json.loads(get(s3,bucket,COHORTS+cid+'/cohort.json'))
    # Existing cohorts predate content-based duplicate checks.
    got,rebuilt,releases,s,e=assemble(s3,bucket,[x['dataset_id'] for x in d['datasets']],check_duplicate_content=False)
    if got!=cid or rebuilt!=d:raise ValueError('Cohort changed')
    return d,releases,s,e

def assert_training_purposes(definition):
    uses=definition.get('source_group_intended_uses',{})
    if (not isinstance(uses,dict) or not uses
            or any(not isinstance(purpose,str) or purpose not in TRAINING_USES
                   for purpose in uses.values())):
        raise ValueError('Training cohort contains sources reserved for calibration, threshold selection, or comparison')
