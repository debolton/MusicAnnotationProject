"""Drop-in registration replacement for paired_scan_ingestion.py.
Import: from .paired_scan_registration_fix import aligned_pair
No S3 writes. Requires cv2, numpy.
"""
import cv2
import numpy as np

REG = {'max_feature_dimension': 1800, 'sift_features': 6000,
       'ratio_test': .75, 'ransac_threshold': 3.0,
       'minimum_matches': 20, 'minimum_inliers': 18,
       'minimum_inlier_percentage': 55.0}


def _ink(im):
    return cv2.adaptiveThreshold(im, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 41, 15) > 0


def _agreement(clean, aligned, valid):
    # Symmetric distance of printed-ink-like pixels; annotations are outliers.
    a = _ink(clean) & valid
    b = _ink(aligned) & valid
    if min(a.sum(), b.sum()) < 1000:
        raise ValueError('Too little overlapping printed content')
    da = cv2.distanceTransform((~a).astype('uint8'), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~b).astype('uint8'), cv2.DIST_L2, 5)
    # Exclude a 30 px outer frame, which is susceptible to crop boundaries.
    interior = valid.copy()
    interior[:30] = False; interior[-30:] = False
    interior[:, :30] = False; interior[:, -30:] = False
    aa = a & interior; bb = b & interior
    return {'median_ink_distance_px': float(np.median(np.r_[da[bb], db[aa]])),
            'p90_ink_distance_px': float(np.percentile(np.r_[da[bb], db[aa]], 90)),
            'ink_overlap_within_2px': float(((da[bb] <= 2).sum() + (db[aa] <= 2).sum()) /
                                           max(int(bb.sum()+aa.sum()), 1))}


def aligned_pair(clean, returned):
    if clean.ndim != 2 or returned.ndim != 2:
        raise ValueError('Grayscale images required')
    cs = min(1.0, REG['max_feature_dimension'] / max(clean.shape))
    rs = min(1.0, REG['max_feature_dimension'] / max(returned.shape))
    c = cv2.resize(clean, None, fx=cs, fy=cs, interpolation=cv2.INTER_AREA)
    r = cv2.resize(returned, None, fx=rs, fy=rs, interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(2.0, (8,8))
    sift = cv2.SIFT_create(nfeatures=REG['sift_features'], contrastThreshold=.015, edgeThreshold=15)
    rk, rd = sift.detectAndCompute(clahe.apply(r), None)
    ck, cd = sift.detectAndCompute(clahe.apply(c), None)
    if rd is None or cd is None: raise ValueError('Missing SIFT descriptors')
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=120))
    good = [m for pair in matcher.knnMatch(rd, cd, k=2) if len(pair)==2
            for m,n in [pair] if m.distance < REG['ratio_test']*n.distance]
    if len(good) < REG['minimum_matches']: raise ValueError('Insufficient feature matches')
    src = np.float32([rk[m.queryIdx].pt for m in good]) / rs
    dst = np.float32([ck[m.trainIdx].pt for m in good]) / cs
    H, inlier = cv2.findHomography(src,dst,cv2.RANSAC,REG['ransac_threshold'],maxIters=15000,confidence=.999)
    if H is None or inlier is None or not np.isfinite(H).all(): raise ValueError('Homography failed')
    count = int(inlier.sum()); pct = 100*count/len(good)
    if count < REG['minimum_inliers'] or pct < REG['minimum_inlier_percentage']:
        raise ValueError(f'RANSAC support insufficient: {count} / {len(good)}')
    # Check spatial coverage: feature consensus in multiple page quadrants.
    xy = dst[inlier.ravel()>0]
    quadrants = set(zip((xy[:,0] >= clean.shape[1]/2).astype(int),
                        (xy[:,1] >= clean.shape[0]/2).astype(int)))
    if len(quadrants) < 3: raise ValueError('Inliers concentrated in too few page quadrants')
    # Reject flipped, degenerate, and extreme transformations; do not constrain legitimate scan DPI scale.
    corners = np.float32([[[0,0]],[[returned.shape[1]-1,0]],
                          [[returned.shape[1]-1,returned.shape[0]-1]],[[0,returned.shape[0]-1]]])
    mapped = cv2.perspectiveTransform(corners,H).reshape(-1,2)
    if not np.isfinite(mapped).all() or cv2.contourArea(mapped.astype(np.float32),oriented=True) <= 0:
        raise ValueError('Degenerate or flipped transform')
    aligned = cv2.warpPerspective(returned,H,(clean.shape[1],clean.shape[0]),
                                  flags=cv2.INTER_CUBIC,borderValue=255)
    valid = cv2.warpPerspective(np.full(returned.shape,255,np.uint8),H,
                                (clean.shape[1],clean.shape[0]),flags=cv2.INTER_NEAREST)>0
    if aligned.shape != clean.shape: raise AssertionError('Warp output shape mismatch')
    # Explicitly diagnostic, not a calibrated production safety gate.
    agreement = _agreement(clean,aligned,valid)
    diag = {'matches':len(good),'inliers':count,'inlier_percentage':round(pct,2),
            'inlier_quadrants':len(quadrants),'valid_coverage':float(valid.mean()),
            'agreement':agreement,'registration_settings':REG,
            'automatic_gate':'REVIEW',
            'reason':'Residual agreement thresholds not independently calibrated; manual review required'}
    return aligned,H,diag
