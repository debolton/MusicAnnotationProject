"""Verified S3 staging for MART B0-B5. No inferred S3 keys or truth fabrication."""
from __future__ import annotations
import hashlib, json, re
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
            raise ValueError('MISSING_OPERATIONAL_EVIDENCE: p_annotation and operational_b0 must be indexed with hashes')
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
