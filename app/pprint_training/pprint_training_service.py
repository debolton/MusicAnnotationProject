"""S3-backed, source-group OOF trainer; no independent cohort promotion."""
import io,json,uuid,platform,sys,hashlib
from functools import lru_cache
import boto3,cv2,joblib,numpy as np,pandas as pd,torch
from sklearn.model_selection import LeaveOneGroupOut,GroupKFold
from sklearn.isotonic import IsotonicRegression
from . import pprint_cohorts as cohort
from .pprint_trainer import CHANNELS,padded,train_fold,predict,save_model

DATASETS = cohort.DATASETS
RUNS = cohort.RUNS

def write(s3,bucket,prefix,name,data):
 if not isinstance(data,bytes):data=cohort.canonical(data)
 s3.put_object(Bucket=bucket,Key=prefix+name,Body=data,IfNoneMatch='*')
 return cohort.sha(data)
def csv_bytes(df):return df.to_csv(index=False).encode()
def parquet_bytes(df):
 b=io.BytesIO();df.to_parquet(b,index=False);return b.getvalue()
def run(bucket,cohort_id,epochs=12,batch=512,s3=None,run_id=None):
 s3=s3 or boto3.client('s3');definition,releases,stable,eligible=cohort.load(s3,bucket,cohort_id)
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for full trainer')
 if not 1<=epochs<=100 or not 8<=batch<=2048:raise ValueError('Invalid training controls')
 run_id=run_id or uuid.uuid4().hex;prefix=cohort.RUNS+run_id+'/'
 write(s3,bucket,prefix,'run_started.json',{'cohort_id':cohort_id,'status':'DEVELOPMENT_RUNNING','epochs':epochs,'batch':batch})
 release_by_id={r['dataset_id']:r for r in releases}
 @lru_cache(maxsize=2)
 def provider(dataset,page):
  r=release_by_id[dataset];name=f'observable_channel_cache/{page}/observable_channels.npz'
  raw=cohort.get(s3,bucket,cohort.DATASETS+dataset+'/'+name,r['files'][name]);z=np.load(io.BytesIO(raw),allow_pickle=False)
  if set(z.files)!=set(CHANNELS):raise ValueError('Exact channel schema mismatch '+page)
  arrays={k:z[k] for k in CHANNELS};shapes={v.shape for v in arrays.values()}
  if len(shapes)!=1 or len(next(iter(shapes)))!=2:raise ValueError('Channel shapes mismatch')
  return padded(arrays)
 stable=stable.sort_values(['source_group','dataset_id','page','y','x']).reset_index(drop=True)
 eligible=eligible.sort_values(['source_group','dataset_id','page','y','x']).reset_index(drop=True)
 groups=stable.source_group.astype(str);n=groups.nunique();splitter=LeaveOneGroupOut() if n<=10 else GroupKFold(n_splits=10)
 stable['fold']=0;eligible['fold']=0;folds=[]
 for f,(tr,te) in enumerate(splitter.split(stable,stable.label,groups),1):
  test=set(groups.iloc[te]);train=set(groups.iloc[tr]);assert not test&train
  stable.loc[te,'fold']=f;eligible.loc[eligible.source_group.isin(test),'fold']=f
  folds.append({'fold':f,'train_groups':sorted(train),'test_groups':sorted(test),'train_samples':len(tr),'test_samples':len(te)})
 if (eligible.fold==0).any():raise RuntimeError('Incomplete OOF fold map')
 write(s3,bucket,prefix,'fold_map.csv',csv_bytes(stable[['dataset_id','page','source_group','fold']].drop_duplicates()))
 raw_stable=np.full(len(stable),np.nan);raw_all=np.full(len(eligible),np.nan);model_inventory=[]
 for f in sorted(stable.fold.unique()):
  tr=stable[stable.fold!=f].copy();te=stable[stable.fold==f].copy();ae=eligible[eligible.fold==f].copy()
  model,history=train_fold(tr,provider,'cuda',epochs,batch)
  raw_stable[te.index]=predict(model,te,provider,'cuda',batch)
  raw_all[ae.index]=predict(model,ae,provider,'cuda',batch)
  data=save_model(model);model_hash=write(s3,bucket,prefix,f'models/fold{f}.pt',data)
  write(s3,bucket,prefix,f'tables/fold{f}_history.csv',csv_bytes(pd.DataFrame(history)))
  model_inventory.append({'fold':int(f),'model_sha256':model_hash,'train_groups':folds[f-1]['train_groups'],'test_groups':folds[f-1]['test_groups']})
  del model;torch.cuda.empty_cache()
 if not np.isfinite(raw_stable).all() or not np.isfinite(raw_all).all():raise RuntimeError('OOF raw scores incomplete')
 # Cross-fitting calibrators uses only raw OOF predictions of other source-group folds.
 p_all=np.full(len(eligible),np.nan);cal_inventory=[]
 for f in sorted(stable.fold.unique()):
  tr=stable.fold!=f;te=eligible.fold==f
  if stable.loc[tr,'label'].nunique()<2:raise ValueError('Calibration training fold lacks a class')
  iso=IsotonicRegression(out_of_bounds='clip').fit(raw_stable[tr],stable.loc[tr,'label'])
  p_all[te]=iso.predict(raw_all[te]);buf=io.BytesIO();joblib.dump(iso,buf)
  h=write(s3,bucket,prefix,f'calibrators/fold{f}.joblib',buf.getvalue());cal_inventory.append({'fold':int(f),'sha256':h})
 if not np.isfinite(p_all).all():raise RuntimeError('OOF calibration incomplete')
 eligible['raw_print']=raw_all;eligible['p_print']=p_all
 p=p_all;q=1-p;dec=np.full(len(p),'UNCERTAIN',object);dec[q>=.995]='ANNOTATION';dec[(p>=.995)&((p-q)>=.990)]='PRINT'
 eligible['decision_pre_run_rule']=dec;eligible['decision']=dec.copy()
 for (ds,page),g in eligible.groupby(['dataset_id','page']):
  arr=provider(ds,page);shape=(arr['obs'].shape[0]-32,arr['obs'].shape[1]-32)
  pm=np.zeros(shape,np.uint8);idx=g.index[g.decision=='PRINT'];pm[eligible.loc[idx,'y'].to_numpy(int),eligible.loc[idx,'x'].to_numpy(int)]=1
  _,lab,stats,_=cv2.connectedComponentsWithStats(pm,8);ys=eligible.loc[idx,'y'].to_numpy(int);xs=eligible.loc[idx,'x'].to_numpy(int)
  drop=stats[lab[ys,xs],cv2.CC_STAT_AREA]<2
  eligible.loc[idx[drop],'decision']='UNCERTAIN'
 write(s3,bucket,prefix,'tables/stable_sample_manifest.parquet',parquet_bytes(stable))
 pred_hash=write(s3,bucket,prefix,'tables/all_eligible_oof_predictions.parquet',parquet_bytes(eligible))
 page=eligible.groupby(['dataset_id','page','source_group'],as_index=False).agg(eligible=('label','size'),selected=('decision',lambda v:int((v=='PRINT').sum())),true_print=('label',lambda v:0))
 page=page.drop(columns='true_print')
 rows=[]
 for (ds,pag,sg),g in eligible.groupby(['dataset_id','page','source_group']):
  selected=g.decision=='PRINT';tp=int((selected&(g.label==1)).sum());fp=int((selected&(g.label==0)).sum());unknown=int((selected&(g.label==2)).sum())
  rows.append({'dataset_id':ds,'page':pag,'source_group':sg,'eligible':len(g),'selected':int(selected.sum()),'true_print':tp,'false_annotation':fp,'truth_uncertain_print':unknown,'utility_before_catastrophe':tp-5*fp})
 page=pd.DataFrame(rows);group=page.groupby('source_group',as_index=False)[['eligible','selected','true_print','false_annotation','truth_uncertain_print','utility_before_catastrophe']].sum()
 write(s3,bucket,prefix,'tables/results_by_page.csv',csv_bytes(page));write(s3,bucket,prefix,'tables/results_by_source_group.csv',csv_bytes(group))
 summary={'status':'DEVELOPMENT_ONLY_NOT_PROMOTED','cohort_id':cohort_id,'run_id':run_id,'folds':folds,'models':model_inventory,'calibrators':cal_inventory,'predictions_sha256':pred_hash,'eligible':len(eligible),'selected':int((eligible.decision=='PRINT').sum()),'true_print':int(page.true_print.sum()),'false_annotation':int(page.false_annotation.sum()),'truth_uncertain_print':int(page.truth_uncertain_print.sum()),'utility_before_catastrophe':int(page.utility_before_catastrophe.sum()),'catastrophic_gate':'NOT_ASSESSED','independent_validation':'NOT_RUN','promotion_authorised':False,'software':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'opencv':cv2.__version__},'dataset_ids':[r['dataset_id'] for r in releases]}
 write(s3,bucket,prefix,'development_summary.json',summary)
 return summary
