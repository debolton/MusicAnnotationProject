"""Read-only CPU challenger assessment. No model training or production promotion."""
import hashlib,io,json,re
import numpy as np
import pandas as pd
from fastapi import APIRouter,HTTPException
from fastapi.responses import HTMLResponse
from pathlib import Path
from . import pprint_cohorts as cohort

router=APIRouter(prefix='/pprint-assessment',tags=['P_PRINT assessment'])
RUN_ID_RE=re.compile(r'^[0-9a-f]{64}$')

def read_run(s3,bucket,run_id):
 if not RUN_ID_RE.fullmatch(run_id):raise ValueError('Invalid run ID')
 base=cohort.RUNS+run_id+'/'
 commit=json.loads(cohort.get(s3,bucket,base+'COMMIT.json'))
 files=commit.get('files',{})
 name='tables/oof_predictions.parquet'
 if name not in files:raise ValueError('No committed OOF table')
 raw=cohort.get(s3,bucket,base+name,files[name]);df=pd.read_parquet(io.BytesIO(raw))
 needed={'dataset_id','page','source_group','y','x','p_print','decision'}
 if needed-set(df):raise ValueError('Missing columns: '+str(sorted(needed-set(df))))
 if df.duplicated(['dataset_id','page','y','x']).any():raise ValueError('Duplicate OOF coordinates')
 if not np.isfinite(pd.to_numeric(df.p_print,errors='coerce')).all():raise ValueError('Nonfinite probabilities')
 if not df.decision.isin(['PRINT_CANDIDATE','UNCERTAIN','ANNOTATION']).all():raise ValueError('Unknown decision')
 return df

def assess(s3,bucket,run_id):
 df=read_run(s3,bucket,run_id)
 # A verified frozen V7.8 mapping and authoritative three-class truth are required
 # for any safety or benefit verdict. Never reinterpret training labels as truth.
 keys=['dataset_id','page','source_group']
 pages=df.groupby(keys,dropna=False).agg(eligible=('p_print','size'),print_candidates=('decision',lambda x:int((x=='PRINT_CANDIDATE').sum())),uncertain=('decision',lambda x:int((x=='UNCERTAIN').sum()))).reset_index()
 result={'schema':'pprint-challenger-assessment-v1','run_id':run_id,'development_only':True,'promotion_authorised':False,'status':'INCOMPLETE_EVIDENCE','eligible_pixels':int(len(df)),'pages':int(len(pages)),'source_groups':int(df.source_group.nunique()),'print_candidates':int((df.decision=='PRINT_CANDIDATE').sum()),'uncertain':int((df.decision=='UNCERTAIN').sum()),'page_summary':pages.to_dict(orient='records'),'gates':{f'D{i}':{'status':'NOT_VERIFIED'} for i in range(1,13)},'missing_evidence':['Verified V7.8 baseline and routing arrays aligned to every page/coordinate','Authoritative PRINT/ANNOTATION/UNCERTAIN truth with provenance','Exact corrected-page reconstruction and immutability audit','Page-clustered confidence bounds, catastrophic components and visual sign-off','Best registered non-learned baseline']}
 return result

def make_router(s3_factory,bucket):
 local=APIRouter(prefix='/pprint-assessment',tags=['P_PRINT assessment'])
 @local.get('/run/{run_id}')
 def assessment(run_id:str):
  try:return assess(s3_factory(),bucket,run_id)
  except (ValueError,KeyError) as e:raise HTTPException(422,str(e))
 @local.get('/',response_class=HTMLResponse)
 def page():return HTMLResponse((Path(__file__).with_name('pprint_assessment.html')).read_text())
 return local
