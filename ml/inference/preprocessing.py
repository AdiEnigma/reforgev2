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
        ref=np.median(np.concatenate([f[:,:2],f[:,-2:]],axis=1),axis=1,keepdims=True)
        mask=np.linalg.norm(f-ref,axis=2)>26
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

