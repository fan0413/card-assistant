"""Cache scene geometry while still checking template pixels on every frame."""
import cv2
import numpy as np

match_cache = {}


def find_template(gray,template,key,threshold,cached_only=False):
    height,width = gray.shape
    best = None

    def search(scale,region=None):
        nonlocal best
        patch = cv2.resize(template,None,fx=float(scale),fy=float(scale))
        h,w = patch.shape
        x1,y1,x2,y2 = region or (0,0,width,height)
        if h > y2-y1 or w > x2-x1:
            return
        _,score,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(gray[y1:y2,x1:x2],patch,cv2.TM_CCOEFF_NORMED))
        if best is None or score > best[0]:
            best = (float(score),float(scale),(x+x1,y+y1,x+x1+w,y+y1+h))

    cached = match_cache.get(key)
    if cached and cached[0] == gray.shape:
        _,scale,(x1,y1,x2,y2) = cached
        pad = max(12,round(18*scale))
        region = (max(0,x1-pad),max(0,y1-pad),min(width,x2+pad),min(height,y2+pad))
        for s in (scale,scale*.99,scale*1.01):
            search(s,region)
        if best is not None and best[0] >= threshold:
            match_cache[key] = (gray.shape,best[1],best[2])
            return best
        if cached_only:
            raise ValueError('Cached scene is not visible')
    elif cached_only:
        raise ValueError('Scene geometry has not been established')
    search(1.)
    if best is None or best[0] < .98:
        for scale in np.arange(.5,1.801,.05):
            search(scale)
        if best is not None:
            scale = best[1]
            for s in np.arange(max(.5,scale-.05),min(1.8,scale+.05)+.001,.01):
                search(s)
    if best is None or best[0] < threshold:
        raise ValueError('Scene template not recognized')
    match_cache[key] = (gray.shape,best[1],best[2])
    return best
