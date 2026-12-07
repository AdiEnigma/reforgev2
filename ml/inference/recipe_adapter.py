"""Construct Phase 1 generator inputs from predicted dimensions in one common scale."""
import math
import re

import numpy as np


class InsufficientEvidence(ValueError):
    pass


def structured(values):
    """Collect ordered registry slots. Preserve missing positions as null."""
    result={}
    for name,value in values.items():
        match=re.fullmatch(r"(\w+)\[(\d+)\](?:\.(x|y))?",name)
        if not match:
            result[name]=value
            continue
        key,i,axis=match.groups()
        index=int(i)
        arr=result.setdefault(key,[])
        while len(arr)<=index: arr.append([None,None] if axis else None)
        if axis: arr[index][axis=="y"]=value
        else: arr[index]=value
    return result


def recipe_from_parameters(category,subtype,dimensions,counts,angles=None):
    """Return (recipe, assumptions). Raise InsufficientEvidence on missing/inconsistent geometry."""
    raw={**structured(dimensions),**counts,**(angles or {})}
    p={}
    assumptions=[]
    def length(name):
        v=raw.get(name)
        if not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<v<=1e5:
            raise InsufficientEvidence("Unavailable or invalid "+name)
        p[name]=float(v)
        return v
    def lengths(*names):
        for name in names: length(name)
    def count(name,lo,hi):
        n=raw.get(name)
        if n is None or not lo<=n<=hi or n!=int(n): raise InsufficientEvidence("Unavailable or invalid "+name)
        p[name]=int(n)
        return int(n)
    def require(ok,message):
        if not ok: raise InsufficientEvidence(message)
    def holes(n,centers):
        d=length("hole_diameter")
        if not isinstance(centers,(list,tuple)) or len(centers)<n: raise InsufficientEvidence("Missing hole centers")
        try: xy=np.array(centers[:n],float)
        except (TypeError,ValueError): raise InsufficientEvidence("Invalid hole positions") from None
        require(xy.shape==(n,2) and np.isfinite(xy).all(),"Incomplete hole positions")
        for i,pt in enumerate(xy):
            if i: require(np.all(np.linalg.norm(xy[:i]-pt,axis=1)>d),"Predicted holes intersect")
        p["hole_centers"]=xy.tolist()
        p["hole_count"]=n
        return xy,d/2
    if category=="spur_gear":
        require(subtype in ("standard","hubbed","webbed","keyway"),"Unknown gear subtype")
        n=count("tooth_count",12,100)
        outer=length("outer_diameter")
        angle=length("pressure_angle")
        require(10<=angle<=35,"Outside supported involute pressure angles")
        m=outer/(n+2)
        p.update(module=m,pitch_diameter=n*m,base_diameter=n*m*math.cos(math.radians(angle)),root_diameter=(n-2.5)*m)
        lengths("bore_diameter","face_width")
        require(p["bore_diameter"]<p["root_diameter"],"Bore consumes gear root")
        assumptions.append("Standard unshifted full-depth external spur geometry")
        p["hub_length"]=0.
        if subtype=="hubbed":
            lengths("hub_length","hub_diameter")
            require(p["bore_diameter"]<p["hub_diameter"]<p["root_diameter"],"Incompatible hub or bore")
        if subtype=="keyway":
            lengths("keyway_width","keyway_depth")
            require(p["bore_diameter"]+2*p["keyway_depth"]<p["root_diameter"] and p["keyway_width"]<p["bore_diameter"],"Keyway exceeds radial clearance")
        if subtype=="webbed":
            n=count("hole_count",2,24)
            radius=length("web_pitch_circle_diameter")/2
            xy,r=holes(n,[[radius*math.cos(i*math.tau/n),radius*math.sin(i*math.tau/n)] for i in range(n)])
            distances=np.linalg.norm(xy,axis=1)
            require(np.all(distances-r>p["bore_diameter"]/2) and np.all(distances+r<p["root_diameter"]/2),"Web hole clearance violated")
    elif category=="flange":
        require(subtype in ("plain","raised_face","hubbed"),"Unknown flange subtype")
        n=count("hole_count",3,32)
        lengths("outer_diameter","bore_diameter","thickness","pitch_circle_diameter")
        rad=p["pitch_circle_diameter"]/2
        centers=[[rad*math.cos(i*math.tau/n),rad*math.sin(i*math.tau/n)] for i in range(n)]
        _,r=holes(n,centers)
        require(rad-r>p["bore_diameter"]/2 and rad+r<p["outer_diameter"]/2,"Bolt pattern violates bore or rim clearance")
        assumptions.append("Regular bolt circle with angular origin at +X")
        p.update(hub_height=0.,raised_face_height=0.)
        if subtype in ("raised_face","hubbed"):
            prefix="hub" if subtype=="hubbed" else "raised_face"
            lengths(prefix+"_height",prefix+"_diameter")
            require(p["bore_diameter"]<p[prefix+"_diameter"]<2*(rad-r),"Face or hub intersects a bolt hole")
    elif category=="stepped_shaft":
        require(subtype in ("two_stage","three_stage","multi_stage","grooved","keyway"),"Unknown shaft subtype")
        n=count("stage_count",2,8)
        if subtype in ("two_stage","three_stage"):
            require(n=={"two_stage":2,"three_stage":3}[subtype],"Stage count conflicts with shaft subtype")
        if subtype=="multi_stage": require(n>=4,"Multi-stage subtype requires four or more stages")
        for key in ("stage_lengths","stage_diameters"):
            seq=raw.get(key,[])
            require(len(seq)>=n and all(isinstance(x,(int,float)) and 0<x<=1e5 and math.isfinite(x) for x in seq[:n]),"Missing or invalid "+key)
            p[key]=list(seq[:n])
        total=length("total_length")
        require(abs(sum(p["stage_lengths"])/total-1)<.20,"Total and stage lengths disagree")
        p["stage_lengths"]=[v*total/sum(p["stage_lengths"]) for v in p["stage_lengths"]]
        assumptions.append("Ordered stage lengths constrained to sum to the predicted total")
        if subtype=="grooved":
            lengths("groove_z","groove_width","groove_depth")
            require(p["groove_z"]+p["groove_width"]<p["stage_lengths"][0] and 2*p["groove_depth"]<p["stage_diameters"][0],"Groove exceeds first stage")
        if subtype=="keyway":
            lengths("keyway_z","keyway_width","keyway_length","keyway_depth")
            require(p["keyway_z"]+p["keyway_length"]<p["stage_lengths"][0] and 2*p["keyway_depth"]<p["stage_diameters"][0] and p["keyway_width"]<p["stage_diameters"][0],"Keyway exceeds first stage")
    elif category in ("bracket","plate_with_holes"):
        allowed=("L","U","gusseted","slotted") if category=="bracket" else ("rectangular","circular","rounded","irregular","slotted")
        require(subtype in allowed,"Unknown profile subtype")
        lengths("length","width","thickness")
        l,w,t=p["length"],p["width"],p["thickness"]
        n=count("hole_count",1,32)
        xy,r=holes(n,raw.get("hole_centers"))
        if subtype=="circular":
            require(np.all(np.linalg.norm(xy,axis=1)+r<l/2),"Hole crosses circular outline")
            p.update(width=l,outer_diameter=l)
        else:
            require(np.all(abs(xy)+r<[l/2,w/2]),"Hole crosses rectangular outline")
        if category=="bracket":
            h=length("height")
            require(t<min(l,w,h) and np.all(xy[:,0]-r>-l/2+t),"Hole interferes with bracket leg or invalid thickness")
            if subtype=="U": require(np.all(xy[:,0]+r<l/2-t),"Hole interferes with second bracket leg")
        if subtype=="gusseted":
            lengths("rib_length","rib_height","rib_width")
            require(p["rib_length"]<l-t and p["rib_height"]<p["height"]-t and p["rib_width"]<w,"Gusset exceeds bracket")
            require(np.all((xy[:,0]-r>-l/2+t+p["rib_length"]) | (abs(xy[:,1])-r>p["rib_width"]/2)),"Gusset interferes with hole")
        if subtype=="rounded":
            cr=length("corner_radius")
            require(2*cr<min(l,w),"Corner radius exceeds plate outline")
            q=np.maximum(abs(xy)-np.array([l/2-cr,w/2-cr]),0)
            require(np.all(np.linalg.norm(q,axis=1)+r<cr) if cr>r else np.all((q==0).all(axis=1)),"Hole crosses rounded corner")
        if subtype=="slotted":
            lengths("slot_length","slot_width")
            sl,sw=p["slot_length"],p["slot_width"]
            require(0<sw<=sl<l and sw<w,"Invalid slot extent")
            dx=np.maximum(abs(xy[:,0])-(sl-sw)/2,0)
            require(np.all(np.hypot(dx,xy[:,1])>sw/2+r),"Hole intersects slot")
    elif category=="bearing":
        require(subtype=="open","Shielded bearing internal assembly requires independent internal evidence")
        lengths("inner_diameter","inner_ring_od","outer_ring_id","outer_diameter","width","rolling_element_diameter","pitch_diameter")
        count("rolling_element_count",3,32)
        bore,inner,outer,od=[p[k] for k in ("inner_diameter","inner_ring_od","outer_ring_id","outer_diameter")]
        pitch,ball=p["pitch_diameter"],p["rolling_element_diameter"]
        require(bore<inner<pitch<outer<od and ball<p["width"] and bore<pitch-ball and pitch+ball<od,"Invalid ring or race geometry")
        require(ball<pitch*math.sin(math.pi/p["rolling_element_count"]),"Rolling elements intersect")
        p["shield_present"]=False
    else: raise InsufficientEvidence("Unsupported component category")
    return {"version":"1","category":category,"subtype":subtype,"parameters":p},assumptions

