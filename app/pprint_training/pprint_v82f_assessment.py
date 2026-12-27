"""Read-only paired V8.2f-vs-challenger assessment, CPU-only.
The frozen provider must supply actual decisions for the SAME coordinates.
"""
import hashlib,io,json,re
import numpy as np
import pandas as pd
from . import pprint_cohorts as cohort

KEYS=['dataset_id','page','y','x']
def load_oof(s3,bucket,run_id):
 if not re.fullmatch('[0-9a-f]{64}',run_id):raise ValueError('Invalid run ID')
 prefix=cohort.RUNS+run_id+'/'
 commit=json.loads(cohort.get(s3,bucket,prefix+'COMMIT.json'))
 if commit.get('schema')!='pprint-development-run-v1':raise ValueError('Not a committed development run')
 name='tables/oof_predictions.parquet'
 if name not in commit.get('files',{}):raise ValueError('Missing committed OOF table')
 frame=pd.read_parquet(io.BytesIO(cohort.get(s3,bucket,prefix+name,commit['files'][name])))
 return verify_oof_frame(s3,bucket,run_id,commit,frame)

def verify_oof_frame(s3,bucket,run_id,commit,frame):
 prefix=cohort.RUNS+run_id+'/'
 required=set(KEYS+['source_group','fold','label','decision','p_print'])
 if required-set(frame):raise ValueError('Missing OOF columns: '+str(sorted(required-set(frame))))
 if frame.duplicated(KEYS).any():raise ValueError('Duplicate OOF coordinates')
 scores=pd.to_numeric(frame.p_print,errors='coerce')
 if not np.isfinite(scores).all() or not scores.between(0,1).all():raise ValueError('Invalid probabilities')
 if not frame.decision.isin(['PRINT_CANDIDATE','UNCERTAIN','ANNOTATION']).all():raise ValueError('Unknown challenger decision')
 if not frame.label.isin([0,1,2]).all():raise ValueError('Invalid OOF labels')
 for col in ('y','x'):
  values=pd.to_numeric(frame[col],errors='raise').to_numpy(dtype=float)
  if not np.isfinite(values).all() or (values<0).any() or (values!=np.floor(values)).any():raise ValueError('Invalid coordinates')
 files=commit['files']
 for name in ('development_summary.json','fold_plan.json'):
  if name not in files:raise ValueError('Missing committed run provenance: '+name)
 summary=json.loads(cohort.get(s3,bucket,prefix+'development_summary.json',files['development_summary.json']))
 plan=json.loads(cohort.get(s3,bucket,prefix+'fold_plan.json',files['fold_plan.json']))
 if summary.get('run_id')!=run_id or summary.get('status')!='DEVELOPMENT_OOF_SCORED':raise ValueError('Run summary identity mismatch')
 if summary.get('eligible')!=len(frame):raise ValueError('Run summary row count mismatch')
 plan_body={k:v for k,v in plan.items() if k!='sha256'}
 digest=hashlib.sha256(json.dumps(plan_body,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 if plan.get('sha256')!=digest:raise ValueError('Fold plan identity mismatch')
 _,_,_,eligible=cohort.load(s3,bucket,summary['cohort_id'])
 columns=KEYS+['source_group','label']
 expected=eligible[columns]
 joined=frame[columns+['fold']].merge(expected,on=KEYS,how='outer',validate='one_to_one',indicator=True,suffixes=('_run','_truth'))
 if len(joined)!=len(frame) or not joined['_merge'].eq('both').all():raise ValueError('OOF eligible roster mismatch')
 if not joined.source_group_run.eq(joined.source_group_truth).all() or not joined.label_run.eq(joined.label_truth).all():
  raise ValueError('OOF source group or truth differs from committed cohort')
 mapping=plan.get('groups',{})
 if not joined.source_group_run.map(mapping).eq(joined.fold).all():raise ValueError('OOF fold plan mismatch')
 policy_name='threshold/pooled_oof_selection.json'
 if policy_name in files:
  policy=json.loads(cohort.get(s3,bucket,prefix+policy_name,files[policy_name]))
  if policy.get('schema')=='pprint-page-oof-threshold-v1':
   if policy.get('run_id')!=run_id or policy.get('cohort_id')!=summary['cohort_id']:raise ValueError('Policy identity mismatch')
   from .pprint_threshold import apply_page_policy
   decisions=apply_page_policy(frame,policy.get('threshold'))
   if not np.array_equal(decisions,frame.decision.eq('PRINT_CANDIDATE').to_numpy()):
    raise ValueError('Challenger policy replay mismatch')
 return frame

def paired(challenger,incumbent,truth=None,progress=None):
 """incumbent: verified V8.2f output with KEYS and incumbent_print boolean.
 truth: authoritative KEYS plus truth in {0,1,2}; never inferred from challenger.
 """
 if set(KEYS+['incumbent_print'])-set(incumbent):raise ValueError('Incumbent mapping incomplete')
 if incumbent.duplicated(KEYS).any():raise ValueError('Duplicate incumbent coordinates')
 a=challenger.merge(incumbent[KEYS+['incumbent_print']],on=KEYS,how='left',validate='one_to_one',indicator=True)
 if (a['_merge']!='both').any() or a.incumbent_print.isna().any():raise ValueError('Incumbent coverage incomplete')
 if not a.incumbent_print.isin([True,False,0,1]).all():raise ValueError('Invalid incumbent decisions')
 a['challenger_print']=a.decision.eq('PRINT_CANDIDATE')
 a['incumbent_print']=a.incumbent_print.astype(bool)
 a['challenger_only']=a.challenger_print & ~a.incumbent_print
 a['incumbent_only']=a.incumbent_print & ~a.challenger_print
 a['both']=a.challenger_print & a.incumbent_print
 out={'status':'PAIRED_DECISIONS_ONLY','incumbent':'frozen V8.2f','eligible_pixels':int(len(a)),'challenger_print':int(a.challenger_print.sum()),'incumbent_print':int(a.incumbent_print.sum()),'challenger_only':int(a.challenger_only.sum()),'incumbent_only':int(a.incumbent_only.sum()),'both':int(a.both.sum()),'promotion_authorised':False}
   # Release 2: paired decision diagnostics are descriptive, never a promotion gate.
 out['release2_diagnostics'] = {
    'schema':'mart-pprint-release2-paired-diagnostic-v1',
    'promotion_authorised':False,
    'paired_coordinates_verified':True,
    'policy_comparison': 'recorded challenger policy versus frozen incumbent actual decisions',
    'challenger_all_uncertain':bool(a.decision.eq('UNCERTAIN').all()),
    'incumbent_only_count':int(a.incumbent_only.sum()),
    'challenger_only_count':int(a.challenger_only.sum()),
    'limitations':['No threshold tuning or raw-score substitution',
                   'No promotion verdict without registered gates and independent evidence']}
 if truth is None:
  out["missing_evidence"]=["Authoritative truth joined to the same coordinates","Whole-page safety/immutability and catastrophic-component audit"]
  return out
 if set(KEYS+['truth'])-set(truth) or truth.duplicated(KEYS).any():raise ValueError('Invalid truth mapping')
 a=a.merge(truth[KEYS+['truth']],on=KEYS,how='left',validate='one_to_one')
 if a.truth.isna().any() or not a.truth.isin([0,1,2]).all():raise ValueError('Truth coverage incomplete')
 def score(col):
  sel=a[col];tp=int((sel&(a.truth==1)).sum());fp=int((sel&(a.truth==0)).sum());u=int((sel&(a.truth==2)).sum())
  return {'true_print':tp,'false_annotation':fp,'truth_uncertain':u,'utility_without_component_penalty':tp-5*fp}
 out.update(status='PAIRED_TRUTH_SCORED_COMPONENT_AUDIT_PENDING',challenger=score('challenger_print'),incumbent=score('incumbent_print'),challenger_only_truth=score('challenger_only'),incumbent_only_truth=score('incumbent_only'))
   # Truth 2 is accounted for but never interpreted as binary PRINT/non-PRINT.
 out['release2_diagnostics']['truth_counts']={str(i):int((a.truth==i).sum()) for i in (0,1,2)}
 out['release2_diagnostics']['incremental_true_print']=int(out['challenger_only_truth']['true_print']-out['incumbent_only_truth']['true_print'])
 out['release2_diagnostics']['incremental_false_annotation']=int(out['challenger_only_truth']['false_annotation']-out['incumbent_only_truth']['false_annotation'])
 out['release2_diagnostics']['verdict']='INCONCLUSIVE'
 out['page_results']=[]
 groups=a.groupby(['dataset_id','page','source_group'],sort=True)
 total=groups.ngroups
 for completed,((ds,page,group),g) in enumerate(groups,1):
  out['page_results'].append({'dataset_id':str(ds),'page':str(page),'source_group':str(group),
   'challenger_only':int(g.challenger_only.sum()),'incumbent_only':int(g.incumbent_only.sum()),'both':int(g.both.sum()),
   'challenger_only_true':int((g.challenger_only&(g.truth==1)).sum()),'challenger_only_false':int((g.challenger_only&(g.truth==0)).sum()),'challenger_only_uncertain':int((g.challenger_only&(g.truth==2)).sum()),
   'incumbent_only_true':int((g.incumbent_only&(g.truth==1)).sum()),'incumbent_only_false':int((g.incumbent_only&(g.truth==0)).sum()),'incumbent_only_uncertain':int((g.incumbent_only&(g.truth==2)).sum()),
   'both_true':int((g.both&(g.truth==1)).sum()),'both_false':int((g.both&(g.truth==0)).sum()),'both_uncertain':int((g.both&(g.truth==2)).sum())})
  if progress:progress('SCORING_PAGES',completed,total,str(page))
 out['missing_evidence']=['Spatial catastrophic-component audit','Whole-page outside-mask/non-PRINT equivalence','Registered confidence intervals and independent validation']
 return out

def assess(s3,bucket,run_id,incumbent_adapter,truth_adapter=None,progress=None):
 if progress:progress('LOADING_EVIDENCE',0,None,None)
 challenger=load_oof(s3,bucket,run_id)
 if progress:progress('EVIDENCE_LOADED',0,None,None)
 # Caller must invoke the ACTUAL frozen V8.2f provider, not V7.8 or a substitute.
 if progress:progress('INCUMBENT_ADAPTER',0,None,None)
 incumbent=incumbent_adapter(challenger)
 if progress:progress('TRUTH_ADAPTER',0,None,None)
 truth=truth_adapter(challenger) if truth_adapter else None
 result={'run_id':run_id,**paired(challenger,incumbent,truth,progress)}
 if truth is None:
  return result
 from .pprint_page_evidence import audit_pages, audit_components
 result['whole_page_audit']=audit_pages(challenger,progress)
 result['development_audit']=audit_components(challenger,incumbent,truth)
 if progress:progress('PROMOTION_GATES',0,None,None)
 from .pprint_promotion_bridge import attach_gateway
 result=attach_gateway(result,challenger)
 from .pprint_gate_evidence_v2 import enrich_assessment, enrich_confidence_bounds, paired_confidence_bounds
 counts=[]
 for (ds,page),g in challenger.groupby(['dataset_id','page'],sort=True):
  counts.append({'dataset_id':str(ds),'page':str(page),'eligible':int(len(g)),
    'PRINT':int(g.decision.eq('PRINT_CANDIDATE').sum()),
    'ANNOTATION':int(g.decision.eq('ANNOTATION').sum()),
    'UNCERTAIN':int(g.decision.eq('UNCERTAIN').sum())})
 result=enrich_assessment(result,decision_counts=counts)
 result=paired_confidence_bounds(result)
 result=enrich_confidence_bounds(result)
 return result
