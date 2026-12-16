"""Read-only S3 V7.8 evidence diagnostic. No GPU, no mutation."""
import hashlib,io,json,re
import numpy as np
from PIL import Image

DEFAULT_PREFIX=('music_annotation_evidence/a5_n87/releases/'
 '52a8bbeab2b10b4836d782cdf61114c1b9f0a316ab85e3c63649555e68402a19/'
 'Doyen parts A4_Page_05/')
REQUIRED=('mask','telea','geometry_t80')
ROUTES=tuple('g80_'+x for x in ('preserve','remove','ambiguous','horizontal','vertical','compact'))
def sha(data):return hashlib.sha256(data).hexdigest()
def inspect(s3,bucket,prefix=DEFAULT_PREFIX):
 if not prefix.startswith('music_annotation_evidence/') or '..' in prefix or not prefix.endswith('/'):
  raise ValueError('Invalid evidence prefix')
 result={'bucket':bucket,'prefix':prefix,'read_only':True,'files':{},'arrays':{},'checks':{},'warnings':[]}
 def read(name):
  raw=s3.get_object(Bucket=bucket,Key=prefix+name)['Body'].read()
  result['files'][name]={'bytes':len(raw),'sha256':sha(raw)}
  return raw
 raw=read('arrays.npz')
 with np.load(io.BytesIO(raw),allow_pickle=False) as z:
  arrays={k:z[k] for k in z.files}
 for k,a in arrays.items():
  result['arrays'][k]={'shape':list(a.shape),'dtype':str(a.dtype),'sha256_semantic':sha(np.ascontiguousarray(a).tobytes()+str(a.shape).encode()+str(a.dtype).encode())}
 missing=[k for k in REQUIRED+ROUTES if k not in arrays]
 result['checks']['required_arrays_present']=not missing
 result['missing_arrays']=missing
 try:
  baseline=np.asarray(Image.open(io.BytesIO(read('A1_BASELINE.png'))).convert('L'))
  result['checks']['baseline_image_readable']=True
  if 'geometry_t80' in arrays:
   g=arrays['geometry_t80'];result['checks']['baseline_shape_matches_geometry']=bool(baseline.shape==g.shape)
   if baseline.shape==g.shape:
    result['checks']['baseline_equals_geometry_exactly']=bool(np.array_equal(baseline,g))
    result['checks']['baseline_different_pixels']=int(np.count_nonzero(baseline!=g))
 except Exception as e:result['warnings'].append('Baseline image unavailable/unreadable: '+type(e).__name__+': '+str(e))
 try:
  obs=np.asarray(Image.open(io.BytesIO(read('observed.png'))).convert('L'))
  if 'mask' in arrays and 'geometry_t80' in arrays:
   m=arrays['mask']>0;g=arrays['geometry_t80']
   result['checks']['observed_mask_geometry_shapes_match']=bool(obs.shape==m.shape==g.shape)
   if obs.shape==m.shape==g.shape:
    result['checks']['outside_mask_immutable']=bool(np.array_equal(obs[~m],g[~m]))
    result['checks']['outside_mask_different_pixels']=int(np.count_nonzero(obs[~m]!=g[~m]))
  if all(k in arrays for k in ROUTES) and 'mask' in arrays:
   m=arrays['mask']>0;routes=[arrays[k]>0 for k in ROUTES[:3]]
   result['checks']['routes_within_mask']=bool(all(not np.any(a&~m) for a in routes))
   result['checks']['routes_partition_mask']=bool(np.array_equal(sum(a.astype(np.uint8) for a in routes),m.astype(np.uint8)))
 except Exception as e:result['warnings'].append('Observed image unavailable/unreadable: '+type(e).__name__+': '+str(e))
 result['verdict']='EVIDENCE_PRESENT' if not missing and result['checks'].get('outside_mask_immutable') and result['checks'].get('routes_partition_mask') else 'INCOMPLETE_OR_MISMATCHED'
 result['note']='Evidence presence/integrity only. Not proof of V7.8 implementation equivalence or clean-truth availability.'
 return result
