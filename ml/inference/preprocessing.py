"""RGB-only proposals and calibration coordinates in normalized full-frame space."""
import cv2
import numpy as np
import torch

def preprocess_image(rgb,evidence=None,resolution=256,crop_resolution=None):
    rgb=np.asarray(rgb,dtype=np.uint8)
    h,w=rgb.shape[:2]
    evidence=evidence or {"scenario":"uncalibrated"}
    mode=evidence["scenario"]
    vector=np.zeros(12,np.float32)
    vector[("uncalibrated","manual","a4").index(mode)]=1
    points=evidence.get("corners_px",evidence.get("endpoints_px",[]))
    if len(points):
        coords=np.asarray(points,np.float32)/[max(1,w-1),max(1,h-1)]
        vector[3:3+coords.size]=coords.flatten()
        vector[-1]=1
    f=rgb.astype(np.float32)
    if mode=="a4" and len(points)==4:
        poly=np.rint(points).astype(np.int32)
        region=cv2.fillConvexPoly(np.zeros((h,w),np.uint8),poly,1)
        region=cv2.erode(region,np.ones((7,7),np.uint8))
        allowed=region.astype(bool)
        ref=np.median(f[allowed],axis=0) if allowed.any() else f[0,0]
        mask=(np.linalg.norm(f-ref,axis=2)>32)&allowed
    else:
        borders = np.concatenate([f[:4, :].reshape(-1, 3), f[-4:, :].reshape(-1, 3), f[:, :4].reshape(-1, 3), f[:, -4:].reshape(-1, 3)], axis=0)
        border_std = float(np.std(borders, axis=0).mean())
        if border_std <= 12.0:
            ref = np.median(np.concatenate([f[:, :2], f[:, -2:]], axis=1), axis=1, keepdims=True)
            mask = np.linalg.norm(f - ref, axis=2) > 26
        else:
            # Patterned/cluttered background: use downsampled center-prior GrabCut + gradient energy fallback
            gw, gh = min(w, 192), min(h, 192)
            small = cv2.resize(rgb, (gw, gh), interpolation=cv2.INTER_AREA)
            gc_mask = np.zeros((gh, gw), np.uint8)
            bg_model = np.zeros((1, 65), np.float64)
            fg_model = np.zeros((1, 65), np.float64)
            rect = (max(1, gw // 8), max(1, gh // 8), max(4, (3 * gw) // 4), max(4, (3 * gh) // 4))
            try:
                cv2.grabCut(small, gc_mask, rect, bg_model, fg_model, 3, cv2.GC_INIT_WITH_RECT)
                fg_small = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
            except cv2.error:
                fg_small = np.zeros((gh, gw), np.uint8)
            frac = float(fg_small.mean())
            if frac < 0.01 or frac > 0.85:
                gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
                edges = cv2.Canny(gray, 50, 150)
                fg_small = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            mask = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    num,_,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if num>1:
        x,y,bw,bh,_=stats[1+stats[1:,4].argmax()]
        side=max(bw,bh)*1.25
        x0=max(0,int(x+bw/2-side/2));x1=min(w,int(np.ceil(x+bw/2+side/2)))
        y0=max(0,int(y+bh/2-side/2));y1=min(h,int(np.ceil(y+bh/2+side/2)))
    else:x0,y0,x1,y1=0,0,w,h
    def tensor(a,size):
        a=cv2.resize(a,(size,size),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255.
        a=(a-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        return torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1)))
    return dict(full=tensor(rgb,resolution),crop=tensor(rgb[y0:y1,x0:x1],crop_resolution or resolution),evidence=torch.from_numpy(vector),
                bbox=torch.tensor([x0/w,y0/h,x1/w,y1/h],dtype=torch.float32))

