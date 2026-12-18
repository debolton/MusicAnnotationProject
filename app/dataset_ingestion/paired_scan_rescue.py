"""Operator-initiated registration proposals. No automatic worker retry or promotion."""
import cv2
import numpy as np

METHODS = ('translation','euclidean','affine','staff_euclidean','staff_affine','manual','refine')

def staff_mask(gray):
    # Long horizontal dark lines; only used to weight ECC, never modify source pixels.
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(max(20,gray.shape[1]//12),1))
    lines = cv2.morphologyEx(ink,cv2.MORPH_OPEN,kernel)
    lines = cv2.dilate(lines,np.ones((31,7),np.uint8))
    margin=np.zeros_like(lines); h,w=lines.shape
    margin[int(.04*h):int(.96*h),int(.04*w):int(.96*w)]=255
    return cv2.bitwise_and(lines,margin)

def manual_matrix(dx,dy,rotation,scale,shape):
    if not all(np.isfinite(v) for v in (dx,dy,rotation,scale)) or not 0.1<=scale<=3.0 or abs(rotation)>15 or abs(dx)>shape[1] or abs(dy)>shape[0]:
        raise ValueError('Manual adjustment outside allowed bounds')
    h,w=shape
    m=cv2.getRotationMatrix2D((w/2,h/2),rotation,scale)
    m[0,2]+=dx; m[1,2]+=dy
    return m.astype(np.float32)

def propose(clean,returned,method,dx=0,dy=0,rotation=0,scale=1,base_matrix=None):
    if method not in METHODS:raise ValueError('Unknown rescue method')
    if clean.ndim!=2 or returned.ndim!=2:raise ValueError('Grayscale images required')
    h,w=clean.shape
    if method=='refine':
        if base_matrix is None: raise ValueError('ECC base proposal required')
        base=np.asarray(base_matrix,dtype=np.float64)
        if base.shape!=(2,3) or not np.isfinite(base).all(): raise ValueError('Invalid ECC base matrix')
        adjustment=manual_matrix(dx,dy,rotation,scale,clean.shape)
        matrix=(np.vstack((adjustment,[0,0,1])) @ np.vstack((base,[0,0,1])))[:2,:]
        score=None
    elif method=='manual':
        matrix=manual_matrix(dx,dy,rotation,scale,clean.shape)
        score=None
    else:
        mode={'translation':cv2.MOTION_TRANSLATION,'euclidean':cv2.MOTION_EUCLIDEAN,'affine':cv2.MOTION_AFFINE,'staff_euclidean':cv2.MOTION_EUCLIDEAN,'staff_affine':cv2.MOTION_AFFINE}[method]
        # ECC returns an inverse-map warp from template (clean) to input (returned).
        # Resize returned to clean dimensions only for estimation, then account for resize in final matrix.
        rh,rw=returned.shape
        reduced=cv2.resize(returned,(w,h),interpolation=cv2.INTER_AREA)
        cap=1400; factor=min(1.,cap/max(w,h)); size=(max(32,round(w*factor)),max(32,round(h*factor)))
        a=cv2.resize(clean,size); b=cv2.resize(reduced,size)
        mask=staff_mask(a) if method.startswith('staff_') else None
        if mask is not None and cv2.countNonZero(mask)<500:raise ValueError('Insufficient staff regions')
        warp=np.eye(2,3,dtype=np.float32)
        score,warp=cv2.findTransformECC(a,b,warp,mode,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,300,1e-6),mask,5)
        # Scale translation back to full clean pixel coordinates.
        warp[:,2]/=factor
        # Warp maps clean output coordinates to resized-returned input coordinates.
        # Convert to original returned pixel coordinates, then invert to returned->clean.
        warp[0,:]*=rw/w;warp[1,:]*=rh/h
        matrix=cv2.invertAffineTransform(warp)
    aligned=cv2.warpAffine(returned,matrix,(w,h),flags=cv2.INTER_LINEAR,borderValue=255)
    valid=cv2.warpAffine(np.ones(returned.shape,np.uint8)*255,matrix,(w,h),flags=cv2.INTER_NEAREST,borderValue=0)>0
    overlap=float(valid.mean())
    if not np.isfinite(matrix).all():raise ValueError('Invalid transformation')
    if overlap<.5:raise ValueError(f'Only {overlap:.1%} page overlap; at least 50% required to save a proposal')
    return matrix,aligned,{'ecc_correlation':None if score is None else float(score),'overlap_fraction':overlap,'method':method,'gate':'HUMAN_REVIEW_ONLY'}
