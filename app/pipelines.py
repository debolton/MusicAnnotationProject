from __future__ import annotations

from datetime import datetime, timezone
import csv
import json
import numpy as np

from . import store, yolo
from .image_helpers import (
    binary_u8, require_bool_mask, require_image, write_png,
)


def run_yolo_stage(sid: str, model) -> None:
    session = store.load(sid)
    page = require_image(session['gray'], 'observed page')
    confidence = yolo.confidence_map(page, model)
    if confidence.shape != page.shape:
        raise RuntimeError('YOLO confidence map shape mismatch')
    draft = binary_u8(confidence >= yolo.CONF)
    session['confidence'] = np.asarray(confidence, dtype=np.float32)
    session['working'] = draft
    store.save(sid, session)
    directory = store.folder(sid)
    write_png(directory/'annotated_page.png', page)
    write_png(directory/'mask_revision_000.png', draft)


def a5_n88_decision_overlay(observed, clean_mask, eligible_mask, alpha=.55, display_radius=1):
    import cv2
    clean_mask = require_bool_mask(clean_mask, 'A5-N88 CLEAN mask', observed.shape)
    eligible_mask = require_bool_mask(eligible_mask, 'A5-N88 eligibility', observed.shape)
    keep_mask = eligible_mask & ~clean_mask
    if display_radius:
        kernel = np.ones((2*display_radius+1, 2*display_radius+1), np.uint8)
        clean_display = cv2.dilate(clean_mask.astype(np.uint8), kernel) > 0
        keep_display = cv2.dilate(keep_mask.astype(np.uint8), kernel) > 0
    else:
        clean_display, keep_display = clean_mask, keep_mask
    base = cv2.cvtColor(observed, cv2.COLOR_GRAY2BGR)
    colour = base.copy(); colour[clean_display]=(0,255,0); colour[keep_display]=(0,255,255)
    active = clean_display | keep_display
    output = base.copy(); blended = cv2.addWeighted(base,1-alpha,colour,alpha,0)
    output[active] = blended[active]
    return output


def validate_operational_result(observed, result, apply_a5=True):
    required={'mask','telea','paper','routes','geometry_t80','v8_9_corrected','a1','a5_n88','eligible_a5_n88','cleanup_probability','clean_mask'}
    missing=sorted(required-set(result))
    if missing: raise RuntimeError(f'Operational result omitted required fields: {missing}')
    shape=observed.shape
    mask=require_bool_mask(result['mask'],'authoritative mask',shape)
    paper=require_image(result['paper'],'paper estimate',shape)
    a1=require_image(result['a1'],'Notebook 87 A1',shape)
    a5=require_image(result['a5_n88'],'A5-N88 corrected page',shape)
    eligible=require_bool_mask(result['eligible_a5_n88'],'A5-N88 eligibility',shape)
    clean=require_bool_mask(result['clean_mask'],'A5-N88 CLEAN mask',shape)
    ambiguous=require_bool_mask(result['routes']['ambiguous'],'V7.8 AMBIGUOUS',shape)
    if not np.array_equal(eligible,mask&ambiguous): raise RuntimeError('A5-N88 eligibility mismatch')
    if np.any(clean&~eligible): raise RuntimeError('A5-N88 CLEAN outside eligibility')
    if np.any(a5[clean]!=paper[clean]): raise RuntimeError('A5-N88 CLEAN does not equal paper')
    if np.any(a5[~clean]!=a1[~clean]): raise RuntimeError('A5-N88 fallback differs from A1')
    if np.any(a5[~mask]!=observed[~mask]): raise RuntimeError('A5-N88 changed pixels outside authority')
    probability=np.asarray(result['cleanup_probability'],dtype=np.float32)
    if probability.shape!=shape: raise RuntimeError('A5-N88 probability shape mismatch')
    operational=a5.copy() if apply_a5 else a1.copy()
    result.update(mask=mask,paper=paper,a1=a1,a5_n88=a5,eligible_a5_n88=eligible,
                  clean_mask=clean,cleanup_probability=probability,operational=operational,
                  operational_stage='A5_N88' if apply_a5 else 'NOTEBOOK87_A1')
    return result


def run_correction_stage(*, sid, a1_operator, a5_config, run_a5_n88,
                         app_version, contract, a1_policy_id, a5_policy_id,
                         apply_a5=True):
    """Extracted from the former /authorise endpoint.

    It intentionally reads the frozen reviewed mask file, never session['working'].
    """
    directory=store.folder(sid)
    session=store.load(sid)
    observed=require_image(session['gray'],'observed session page')
    frozen_path=directory/'reviewed_authoritative_seed_mask.png'
    import cv2
    reviewed_seed=cv2.imread(str(frozen_path),cv2.IMREAD_GRAYSCALE)
    reviewed_seed=require_image(reviewed_seed,'frozen reviewed authoritative seed',observed.shape)
    a1_result=a1_operator.run(observed=observed,reviewed_seed=reviewed_seed,page=sid)
    mask=require_bool_mask(a1_result['mask'],'authoritative mask',observed.shape)
    routes=a1_result['routes']; ambiguous=require_bool_mask(routes['ambiguous'],'V7.8 AMBIGUOUS',observed.shape)
    paper=require_image(a1_result['paper'],'paper estimate',observed.shape)
    a1=require_image(a1_result['a1'],'Notebook 87 A1',observed.shape)
    p_annotation=np.asarray(session['confidence'],dtype=np.float32)
    n88=run_a5_n88(observed=observed,a1_output=a1,authoritative_mask=mask,
        ambiguous_mask=ambiguous,paper_estimate=paper,
        horizontal_support=require_bool_mask(routes['horizontal'],'horizontal support',observed.shape),
        vertical_support=require_bool_mask(routes['vertical'],'vertical support',observed.shape),
        compact_support=require_bool_mask(routes['compact'],'compact support',observed.shape),
        p_annotation=p_annotation,p_print_value=np.zeros(observed.shape,np.float32),
        p_print_available=np.zeros(observed.shape,np.float32),eligible_mask=mask&ambiguous,
        config=a5_config)
    result=dict(a1_result); result.update(a5_n88=n88.output,eligible_a5_n88=n88.eligible_mask,
        cleanup_probability=n88.cleanup_probability,clean_mask=n88.clean_mask,
        a5_n88_diagnostics=n88.diagnostics,a5_n88_fold_files=n88.fold_files)
    result=validate_operational_result(observed,result,apply_a5)
    write_png(directory/'a1_corrected.png',result['a1'])
    write_png(directory/'a5_n88_corrected.png',result['a5_n88'])
    write_png(directory/'operational_corrected.png',result['operational'])
    write_png(directory/'a5_n88_decision_overlay.png',a5_n88_decision_overlay(observed,result['clean_mask'],result['eligible_a5_n88']))
    audit={'created_utc':datetime.now(timezone.utc).isoformat(),'session_id':sid,
           'app_version':app_version,'correction_contract':contract,
           'a1_policy_id':a1_policy_id,'a5_n88_policy_id':a5_policy_id,
           'operational_output_stage':result['operational_stage'],
           'prepared_mask_pixels':int(mask.sum()),'ambiguous_pixels':int(ambiguous.sum()),
           'a5_n88_eligible_pixels':int(result['eligible_a5_n88'].sum()),
           'a5_n88_final_clean_pixels':int(result['clean_mask'].sum()),
           'a5_n88_outside_mask_drift':int(np.sum(result['a5_n88'][~mask]!=observed[~mask])),
           'a5_n88_non_clean_a1_regression':int(np.sum(result['a5_n88'][~result['clean_mask']]!=a1[~result['clean_mask']])),
           'a5_n88_clean_not_equal_paper':int(np.sum(result['a5_n88'][result['clean_mask']]!=paper[result['clean_mask']]))}
    (directory/'operational_correction_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return audit
