"""Research-only SIFT/RANSAC registration. All outputs require visual review."""
import cv2
import numpy as np

def aligned_pair(clean,returned):
    cs=min(1.,1800/max(clean.shape));rs=min(1.,1800/max(returned.shape))
    c=cv2.resize(clean,None,fx=cs,fy=cs,interpolation=cv2.INTER_AREA)
    r=cv2.resize(returned,None,fx=rs,fy=rs,interpolation=cv2.INTER_AREA)
    clahe=cv2.createCLAHE(2.0,(8,8));sift=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.015,edgeThreshold=15)
    rk,rd=sift.detectAndCompute(clahe.apply(r),None)
    ck,cd=sift.detectAndCompute(clahe.apply(c),None)
    if rd is None or cd is None:raise ValueError('Insufficient descriptors')
    matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=120))
    good=[m for pair in matcher.knnMatch(rd,cd,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance]
    if len(good)<20:raise ValueError('Insufficient matches')
    src=np.float32([rk[m.queryIdx].pt for m in good])/rs
    dst=np.float32([ck[m.trainIdx].pt for m in good])/cs
    H,inliers=cv2.findHomography(src,dst,cv2.RANSAC,3.0,maxIters=15000,confidence=.999)
    if H is None or inliers is None or not np.isfinite(H).all():raise ValueError('Homography failed')
    n=int(inliers.sum());pct=100*n/len(good)
    if n<18 or pct<55:raise ValueError('RANSAC support below minimum')
    xy=dst[inliers.ravel()>0]
    quadrants=set(zip((xy[:,0]>=clean.shape[1]/2).astype(int),(xy[:,1]>=clean.shape[0]/2).astype(int)))
    if len(quadrants)<3:raise ValueError('Insufficient spatial coverage')
    aligned=cv2.warpPerspective(returned,H,(clean.shape[1],clean.shape[0]),flags=cv2.INTER_CUBIC,borderValue=255)
    return aligned,H,{'matches':len(good),'inliers':n,'inlier_percentage':round(pct,2),'inlier_quadrants':len(quadrants),'automatic_gate':'REVIEW','reason':'Manual alignment inspection required'}
