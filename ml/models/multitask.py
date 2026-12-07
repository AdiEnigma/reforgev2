"""EfficientNet crop encoder and full-frame spatial pyramid for mechanical inference."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_b0
from ml.datasets.loader import CLASSES, SEMANTICS
from ml.models.parameter_registry import RATIO_NAMES, DISCRETE_NAMES, COUNT_RANGES, SUBTYPES

ROOT=Path(__file__).resolve().parents[2]

def block(cin,cout,stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.BatchNorm2d(cout),nn.SiLU(inplace=True))

class MultiTaskModel(nn.Module):
    def __init__(self,config=None,pretrained=False):
        super().__init__()
        self.config=dict(config or {})
        net=efficientnet_b0(weights=None)
        if pretrained:
            path=ROOT/self.config.get("pretrained_path","ml/pretrained/efficientnet_b0_rwightman-7f5810bc.pth")
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        self.encoder=net.features
        self.shallow=block(3,16,2)
        self.middle=nn.Sequential(block(16,24,2),block(24,24))
        self.deep=nn.Sequential(block(24,48,2),block(48,64,2),block(64,64))
        self.pyramid=block(16+24+64,32)
        self.dense=nn.Conv2d(32,1+len(SEMANTICS),1)
        self.neck=nn.Sequential(nn.Linear(1280+64+12,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.15))
        self.category=nn.Linear(256,len(CLASSES))
        self.subtype_size=max(map(len,SUBTYPES.values()))
        self.num_counts=max(hi for lo,hi in COUNT_RANGES.values())+1
        self.num_ratios=len(RATIO_NAMES)
        self.num_discrete=len(DISCRETE_NAMES)
        self.row_width=self.subtype_size+self.num_ratios+self.num_counts*self.num_discrete
        # A distinct output matrix for each engineering category. All heads run
        # at inference so category fusion can re-route views without recomputation.
        self.experts=nn.ModuleList(nn.Linear(256,self.row_width) for cat in CLASSES)
        self.observation=nn.Linear(256,4*len(SEMANTICS))
        self.crop_size=self.config.get("crop_resolution",192)
        subtype_mask=torch.zeros(len(CLASSES),self.subtype_size,dtype=torch.bool)
        count_mask=torch.zeros(self.num_discrete,self.num_counts,dtype=torch.bool)
        for i,cat in enumerate(CLASSES): subtype_mask[i,:len(SUBTYPES[cat])]=True
        for i,name in enumerate(DISCRETE_NAMES):
            lo,hi=COUNT_RANGES[name]
            count_mask[i,lo:hi+1]=True
        self.register_buffer("subtype_mask",subtype_mask)
        self.register_buffer("count_mask",count_mask)

    def forward(self,full,crop,evidence):
        if crop.shape[-1]!=self.crop_size:
            crop=F.interpolate(crop,size=(self.crop_size,self.crop_size),mode="bilinear",align_corners=False)
        encoding=self.encoder(crop).mean((2,3))
        hi=self.shallow(full)
        mid=self.middle(hi)
        low=self.deep(mid)
        def up(x): return F.interpolate(x,size=hi.shape[-2:],mode="bilinear",align_corners=False)
        maps=self.dense(self.pyramid(torch.cat((hi,up(mid),up(low)),1)))
        h=self.neck(torch.cat((encoding,low.mean((2,3)),evidence),1))
        expert=torch.stack([layer(h) for layer in self.experts],dim=1)
        sub,ratios,counts=torch.split(expert,[self.subtype_size,self.num_ratios,self.num_discrete*self.num_counts],dim=2)
        counts=counts.reshape(len(h),len(CLASSES),self.num_discrete,self.num_counts)
        obs=self.observation(h).reshape(len(h),len(SEMANTICS),4)
        return dict(category=self.category(h),subtype=sub.masked_fill(~self.subtype_mask,-1e4),ratios=ratios,
                    counts=counts.masked_fill(~self.count_mask,-1e4),object=maps[:,:1],semantic=maps[:,1:],
                    presence=obs[:,:,0],visibility=obs[:,:,1],keypoints=obs[:,:,2:].sigmoid())

