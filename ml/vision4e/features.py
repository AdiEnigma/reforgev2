"""Original-pixel observations. No metric scale or hidden dimensions."""
import cv2
import numpy as np
from ml.inference.analytical import ellipse, radial, teeth, keyed_bore
from ml.datasets.loader import SEMANTICS

COMMON=("outer_boundary","bore","hub","visible_width_cue")
FIELDS={"spur_gear":("tooth_count","root_diameter","keyway","web_holes"),
        "flange":("hole_count","bolt_holes","pitch_circle_diameter","hole_diameter","raised_face"),
        "bearing":("outer_ring","inner_ring","visible_ball_count","rolling_elements","cage","shield")}


def relative(depth,mask):
    if depth is None or not mask.any() or not np.isfinite(depth[mask]).all():
        return None,["missing_depth"]
    lo,hi=np.percentile(depth[mask],[3,97])
    if hi-lo<1e-5: return None,["flat_depth"]
    z=np.clip((depth-lo)/(hi-lo),0,1)
    return z.astype(np.float32),[]


def analyze(rgb,mask,category,depth=None,semantic=None,source="SAM2.1",improved=False):
    features={}
    result=dict(features=features,counts={},ratios={},details={},pixels=None,anchor=None,flags=[])
    if category not in FIELDS: return result
    def put(name,value=None,xy=None,ratio=None,confidence=0,method="OpenCV",evidence=None,status="estimated"):
        features[name]=dict(name=name,value=value,xy=xy,ratio=ratio,confidence=confidence,
                            visibility="visible" if value is not None else "unconfirmed",method=method,
                            evidence=evidence or [],status=status if value is not None else "unavailable")
    for k in COMMON+FIELDS[category]: put(k)
    binary=mask.astype("uint8")
    contours,hierarchy=cv2.findContours(binary,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    if not contours: return result
    outer=max(contours,key=cv2.contourArea)
    fit=ellipse(outer)
    if fit is None: return result
    center,matrix,d,aspect,error=fit
    if d<24 or aspect<.38 or error>.20 or d>2*max(mask.shape):
        result["flags"].append("unreliable_outer_fit")
        return result
    if aspect<.78: result["flags"].append("oblique_projection")
    profile=radial((outer[:,0]-center)@matrix)
    if category=="spur_gear": d=float(2*np.percentile(profile,98))
    if d<24: return result
    pos=center.tolist()
    result.update(pixels=float(d),anchor="outer_diameter")
    put("outer_boundary",float(d),pos,1.,float(1-error),source+" + ellipse",
        ["major axis in pixels","affine face approximation"],"observed")
    result["details"]["outer_contour"]=cv2.approxPolyDP(outer,.65,True)[:,0].tolist()
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if gray[mask].std()<55: gray=cv2.createCLAHE(2,(8,8)).apply(gray)
    gray=cv2.bilateralFilter(gray,5,28,4)
    edge=cv2.Canny(gray,45,130)
    adaptive=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,21,5)
    z,flags=relative(depth,mask)
    if depth is not None: result["flags"].extend(flags)
    if z is not None:
        if (gray[mask]>248).mean()>.12:
            result["flags"].append("possible_glare_depth_disabled")
            z=None
        else:
            grad=cv2.magnitude(cv2.Sobel(z,cv2.CV_32F,1,0),cv2.Sobel(z,cv2.CV_32F,0,1))
            support=(grad>max(.08,np.percentile(grad[mask],90))) & (cv2.erode(binary,np.ones((5,5),np.uint8))>0)
            n,labels,stats,_=cv2.connectedComponentsWithStats(support.astype("uint8"))
            ids=np.where(stats[:,4]>max(8,d*.1))[0]
            ids=ids[ids!=0]
            if len(ids):
                points=np.argwhere(np.isin(labels,ids))[:,::-1]
                put("visible_width_cue","relative transitions",points[::max(1,len(points)//80)].tolist(),
                    confidence=.35,method="Depth Anything V2",evidence=["masked gradient","no thickness estimate"],status="ambiguous")
            else:
                result["flags"].append("weak_depth")
                z=None
    holes=[c for i,c in enumerate(contours) if hierarchy[0,i,3]>=0]
    rings=[]
    candidates=[]
    for channel in [holes,*[cv2.findContours(a*binary,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)[0] for a in (edge,adaptive)]]:
        for c in sorted(channel,key=cv2.contourArea,reverse=True)[:100]:
            if len(c)<12 or cv2.contourArea(c)<14: continue
            local=(c[:,0]-center)@matrix
            e=ellipse(local.astype(np.float32)[:,None])
            if e is None: continue
            offset,_,diam,roundness,res=e
            radius=np.linalg.norm(offset)/d
            ratio=float(diam/d)
            if roundness<.73 or res>.075 or not .025<ratio<.97: continue
            if abs(cv2.contourArea(local.astype(np.float32))/(np.pi*(diam/2)**2)-1)>.37: continue
            pixel=(offset@np.linalg.inv(matrix)+center).tolist()
            if radius<.055 and ratio>.065:
                if any(abs(ratio-t[0])<.025 for t in rings): continue
                contrast=0.
                if z is not None:
                    p=c[:,0]
                    contrast=float(np.median(grad[p[:,1],p[:,0]]))
                rings.append((ratio,pixel,local,channel is holes,contrast))
            elif .18<radius<.47 and ratio<.22 and not any(np.linalg.norm(offset-t[0])<.5*diam for t in candidates):
                candidates.append((offset,pixel,ratio,radius,channel is holes))
    rings.sort(key=lambda t:t[0])
    result["details"]["concentric_ratios"]=[t[0] for t in rings]
    bore=next((t for t in rings if t[3]),None)
    if bore is not None:
        ratio,p,pts,_,_=bore
        put("bore",ratio*d,p,ratio,.84,"mask hierarchy + ellipse",["enclosed central opening"],"observed")
        result["ratios"]["inner_diameter" if category=="bearing" else "bore_diameter"]=ratio
        if category=="spur_gear":
            key=keyed_bore(pts,d)
            if key:
                put("keyway",key,p,confidence=.7,method="arc and notch fit")
                result["ratios"].update(key)
    elif rings:
        put("bore",rings[0][0]*d,rings[0][1],rings[0][0],.35,"concentric edge",status="ambiguous")
    extra=[t for t in rings if not t[3] and (bore is None or t[0]>bore[0]+.03)]
    if category=="bearing":
        put("outer_ring",d,pos,1.,.65,"outer ellipse")
    for name,t in zip(("inner_ring",) if category=="bearing" else ("hub","raised_face"),extra):
        r,p,_,_,contrast=t
        strong=contrast>.08
        put(name,r*d,p,r,.72 if strong else .42,"ellipse + relative depth" if strong else "ellipse",
            [dict(median_depth_gradient=contrast)] if z is not None else [],"estimated" if strong else "ambiguous")
    if category=="spur_gear":
        count=teeth(profile)
        if count and np.ptp(profile)>.012*d and aspect>.55:
            result["counts"]["tooth_count"]=int(count)
            put("tooth_count",int(count),pos,confidence=.78,method="radial FFT + periodic peaks",
                evidence=["spur hypothesis only","helix angle unverified"])
            root=float(2*np.percentile(profile,4)/d)
            put("root_diameter",root*d,pos,root,.64,"radial percentile")
        else: result["flags"].append("unconfirmed_tooth_pattern")
    if category=="bearing":
        if semantic is None: return result
        shield=(semantic==SEMANTICS.index("shield"))&mask
        geometric_balls=[]
        if improved:
            for candidate in candidates:
                group=[c for c in candidates if abs(c[3]-candidate[3])<.035 and abs(c[2]-candidate[2])<.035]
                angles=np.sort([np.arctan2(*c[0][::-1]) for c in group])
                gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
                if len(group)>=3 and gaps.std()/gaps.mean()<.25 and len(group)>len(geometric_balls):
                    geometric_balls=group
        if shield.sum()>.09*mask.sum() and not geometric_balls:
            put("shield","shield or seal",pos,confidence=.58,method="neural semantics")
            if improved:
                y,x=np.indices(mask.shape)
                angles=np.mod(np.arctan2(y-center[1],x-center[0]),2*np.pi)
                sectors=np.floor(angles*12/(2*np.pi)).astype(int)
                covered=all(shield[(sectors==i)&mask].mean()>.5 if ((sectors==i)&mask).any() else False for i in range(12))
                complete=not any(a.any() for a in (mask[0],mask[-1],mask[:,0],mask[:,-1]))
                ball_semantics=((semantic==SEMANTICS.index("ball"))&mask).sum()/mask.sum()
                if covered and complete and aspect>.78 and ball_semantics<.01:
                    put("visible_ball_count",0,pos,confidence=.75,method="complete shield coverage in 12 sectors",
                        evidence=["unclipped face","shield support in every sector","no ball evidence"])
                    result["counts"]["visible_ball_count"]=0
                result["details"]["ball_count_reason"]="verified shield coverage" if covered and complete and aspect>.78 and ball_semantics<.01 else "shield evidence insufficient for verified zero"
            return result
        balls=[]
        for _,p,_,_,_ in candidates:
            x,y=np.rint(p).astype(int)
            if 0<=y<mask.shape[0] and 0<=x<mask.shape[1] and semantic[y,x]==SEMANTICS.index("ball"):
                balls.append(p)
        if len(balls)>=3:
            put("visible_ball_count",len(balls),balls,confidence=.62,method="semantic + circular edge")
            put("rolling_elements",balls,balls,confidence=.62,method="semantic + circular edge")
            put("cage","possible separator",pos,confidence=.25,method="visible elements",status="ambiguous")
        elif improved and geometric_balls:
            points=[c[1] for c in geometric_balls]
            put("visible_ball_count",len(points),points,confidence=.72,method="consistent circular edges on complete annulus",
                evidence=["matched diameters","matched pitch radii","angular repetition"])
            result["counts"]["visible_ball_count"]=len(points)
        if improved and geometric_balls and shield.sum()>.09*mask.sum():
            put("shield",None,method="conflicting shield and repeated ball evidence")
            result["flags"].append("shield_ball_conflict")
        return result
    # Require a repeatable bolt circle. Never complete an occluded pattern.
    holes=[c for c in candidates if c[4]]
    if len(holes)>=3:
        group=max(([c for c in holes if abs(c[3]-h[3])<.035 and abs(c[2]-h[2])<.035] for h in holes),key=len)
        angles=np.sort([np.arctan2(*c[0][::-1]) for c in group])
        gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
        points=[c[1] for c in group]
        if len(group)>=3 and gaps.std()/gaps.mean()<.19:
            result["counts"]["hole_count"]=len(group)
            put("hole_count",len(group),points,confidence=.82,method="mask hole symmetry")
            put("bolt_holes" if category=="flange" else "web_holes",points,points,confidence=.82,method="hierarchy + affine circle")
            for name,r in [("pitch_circle_diameter",2*np.median([c[3] for c in group])),("hole_diameter",np.median([c[2] for c in group]))]:
                put(name,float(r*d),points,float(r),.75,"median ellipse")
                result["ratios"]["web_pitch_circle_diameter" if name.startswith("pitch") and category=="spur_gear" else name]=float(r)
    if improved and category=="spur_gear" and "hole_count" not in result["counts"]:
        complete=not any(a.any() for a in (mask[0],mask[-1],mask[:,0],mask[:,-1]))
        if complete and bore is not None and len(holes)==0 and len([c for i,c in enumerate(contours) if hierarchy[0,i,3]>=0])==1 and result["counts"].get("tooth_count"):
            put("hole_count",0,pos,confidence=.82,method="complete toothed silhouette with sole central opening",
                evidence=["complete boundary","single central opening","no off-axis circular candidates"])
            result["counts"]["hole_count"]=0
    return result
