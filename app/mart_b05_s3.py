"""Verified S3 staging for MART B0-B5. No inferred S3 keys or truth fabrication."""
from __future__ import annotations
import hashlib, json, re, io
import numpy as np
from PIL import Image
from pathlib import Path
from app.a5_dataset_release import a5_native_pipeline as native
HEX = re.compile(r"^[0-9a-f]{64}$")

def verified_read(s3, bucket, record):
    if not isinstance(record, dict) or not isinstance(record.get('key'),str) or not HEX.fullmatch(str(record.get('sha256',''))):
        raise ValueError('Explicit S3 key and 64-character SHA-256 required')
    key=record['key']
    if not key.startswith('music_annotation_evidence/') or '..' in key.split('/'):
        raise ValueError('S3 key outside approved evidence namespace')
    data=s3.get_object(Bucket=bucket,Key=key)['Body'].read()
    if hashlib.sha256(data).hexdigest()!=record['sha256']:
        raise ValueError('S3 evidence hash mismatch: '+key)
    return data


def _image_array(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert('L'), dtype=np.uint8)

def _array_hash(arr):
    a=np.ascontiguousarray(arr)
    h=hashlib.sha256()
    h.update(str(a.dtype).encode('utf-8'))
    h.update(str(tuple(a.shape)).encode('utf-8'))
    h.update(a.tobytes())
    return h.hexdigest()

def discover_operational(s3, bucket, paired_files):
    """Fail-closed search of committed successful corrections; never rerun YOLO."""
    observed=paired_files.get('returned_aligned.png')
    seed=paired_files.get('authoritative_mask.png')
    if observed is None or seed is None:
        raise ValueError('MISSING_PAIRED_EVIDENCE: observed/seed roles unavailable')
    observed_array=_array_hash(_image_array(observed))
    seed_file=hashlib.sha256(seed).hexdigest()
    prefix='music_annotation_evidence/correction_success/objects/'
    matches=[]
    pager=s3.get_paginator('list_objects_v2')
    for batch in pager.paginate(Bucket=bucket,Prefix=prefix):
        for entry in batch.get('Contents',[]):
            key=entry['Key']
            if not key.endswith('/COMMIT.json'): continue
            commit=json.loads(s3.get_object(Bucket=bucket,Key=key)['Body'].read())
            base=key.rsplit('/',1)[0]+'/'
            inventory=commit.get('files',[])
            if isinstance(inventory,dict): inventory=list(inventory.values())
            records={}
            for rec in inventory:
                if not isinstance(rec,dict): continue
                name=rec.get('name') or rec.get('filename') or str((rec.get('remote_key') or rec.get('key') or '')).rsplit('/',1)[-1]
                if name: records[name]=rec
            required=('operational_correction_audit.json','operational_corrected.png','p_annotation.npy')
            if 'operational_correction_audit.json' not in records: continue
            def load(name):
                rec=records[name]
                r={'key':rec.get('remote_key') or rec.get('key') or base+name,'sha256':rec.get('sha256')}
                return verified_read(s3,bucket,r),r
            audit_bytes,_=load('operational_correction_audit.json')
            audit=json.loads(audit_bytes)
            if audit.get('observed_array_sha256')!=observed_array or audit.get('authoritative_seed_file_sha256')!=seed_file: continue
            if 'p_annotation.npy' not in records:
                raise ValueError('MISSING_CONFIDENCE_EVIDENCE: matching historical correction lacks p_annotation.npy')
            if 'operational_corrected.png' not in records:
                raise ValueError('MISSING_OPERATIONAL_B0: matching correction lacks operational_corrected.png')
            conf,conf_ref=load('p_annotation.npy')
            arr=np.load(io.BytesIO(conf),allow_pickle=False)
            if arr.dtype!=np.float32 or _array_hash(arr)!=audit.get('confidence_array_sha256'):
                raise ValueError('CONFIDENCE_IDENTITY_MISMATCH: '+key)
            baseline,base_ref=load('operational_corrected.png')
            if _array_hash(_image_array(baseline))!=audit.get('operational_array_sha256'):
                raise ValueError('B0_IDENTITY_MISMATCH: '+key)
            matches.append({'p_annotation':conf_ref,'operational_b0':base_ref})
    if not matches:
        raise ValueError('MISSING_OPERATIONAL_EVIDENCE: no committed correction with matching observed/seed and original confidence')
    if len(matches)!=1:
        raise ValueError('AMBIGUOUS_OPERATIONAL_EVIDENCE: multiple committed corrections match the paired page')
    return matches[0]

def stage(s3, bucket, requests, root):
    """Stage verified paired truth and separately indexed operational inputs.

    supplemental records must be from an approved evidence manifest, never guessed.
    """
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    pages=[]
    for i, item in enumerate(requests):
        lock=item['lock_id']; page=item['page']; source=item['source']
        if not HEX.fullmatch(lock) or not native.valid_page(page):
            raise ValueError('Invalid lock/page identity')
        native.committed(s3,bucket,lock)
        meta=native.metadata(s3,bucket,lock,page)
        native.approved(meta,page)
        files=native.verified_files(s3,bucket,lock,page,meta)
        supplement=item.get('supplement')
        if not supplement:
            supplement=discover_operational(s3,bucket,files)
        if not isinstance(supplement,dict) or set(supplement)!={'p_annotation','operational_b0'}:
            raise ValueError('Incomplete operational evidence index')
        folder=root / ('page_%03d'%i); folder.mkdir()
        roles={'observed':('observed.png',files['returned_aligned.png']),
               'clean':('clean.png',files['clean.png']),
               'seed':('seed.png',files['authoritative_mask.png'])}
        for role,(name,data) in roles.items():
            expected=meta['files'][{'observed':'returned_aligned.png','clean':'clean.png','seed':'authoritative_mask.png'}[role]]
            if hashlib.sha256(data).hexdigest()!=expected: raise ValueError('Paired-scan hash mismatch')
        roles['p_annotation']=('confidence.npy',verified_read(s3,bucket,supplement['p_annotation']))
        roles['operational_b0']=('operational.png',verified_read(s3,bucket,supplement['operational_b0']))
        row={'source':source,'page':page,'artifact_id':'page_%03d'%i}
        for role,(name,data) in roles.items():
            target=folder/name;target.write_bytes(data)
            row[role]={'path':str(target.relative_to(root)),'sha256':hashlib.sha256(data).hexdigest()}
        pages.append(row)
    manifest={'schema':'mart-b05-local-evidence-v1','verified_paired_scan_truth':True,'pages':pages}
    path=root/'manifest.json';path.write_text(json.dumps(manifest,indent=2))
    return path
