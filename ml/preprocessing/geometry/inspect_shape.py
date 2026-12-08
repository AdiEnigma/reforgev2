"""Extract analytic surfaces from the round-tripped STEP model in millimetres."""
import math
from collections import Counter
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface

def cylinder(face):
    if face.geomType() != "CYLINDER": return None
    surf=BRepAdaptor_Surface(face.wrapped).Cylinder()
    xyz=surf.Location().Coord()
    if abs(surf.Axis().Direction().Z()) < .99999: return None
    return (*xyz[:2],2*surf.Radius())

def close(a,b): return abs(a-b)<2e-4

def inspect(shape, recipe):
    cat,sub,p=[recipe[k] for k in ("category","subtype","parameters")]
    solids=shape.Solids()
    expected=2+p["rolling_element_count"]+2*int(p["shield_present"]) if cat=="bearing" else 1
    if not shape.isValid() or len(solids)!=expected or any(s.Volume()<=0 for s in solids):
        raise ValueError("Invalid solid or assembly structure")
    faces=shape.Faces()
    bounds=shape.BoundingBox()
    dims=[bounds.xlen,bounds.ylen,bounds.zlen]
    measured=dict(bounding_dimensions=dims)
    tubes=[(f,c) for f in faces if (c:=cylinder(f))]
    axial=[(f,d) for f,(x,y,d) in tubes if math.hypot(x,y)<.0002]
    def check(k,v):
        if not np.allclose(p[k],v,rtol=2e-6,atol=.0003):
            raise ValueError(f"{cat} {k}: nominal {p[k]}, measured {v}")
        measured[k]=v
    for k in ("outer_diameter","bore_diameter","inner_diameter","inner_ring_od","outer_ring_id","root_diameter"):
        if k in p: check(k,min((d for _,d in axial),key=lambda d:abs(d-p[k])))
    if p.get("hole_centers"):
        centers=[]
        for x,y in p["hole_centers"]:
            _,(cx,cy,d)=min(tubes,key=lambda t: math.hypot(t[1][0]-x,t[1][1]-y))
            check("hole_diameter",d)
            centers.append([cx,cy])
        check("hole_centers",centers)
        if "hole_count" in p:
            check("hole_count",len({(round(x,4),round(y,4)) for _,(x,y,d) in tubes if close(d,p["hole_diameter"])}))
        if "pitch_circle_diameter" in p: check("pitch_circle_diameter",2*math.hypot(*centers[0]))
    if cat=="spur_gear":
        tips=[f for f,d in axial if close(d,p["outer_diameter"])]
        check("tooth_count",len(tips))
        check("face_width",tips[0].BoundingBox().zlen)
        module=measured["outer_diameter"]/(len(tips)+2)
        check("module",module)
        check("pitch_diameter",module*len(tips))
        flank=next(e for e in shape.Edges() if e.geomType()=="BSPLINE" and e.BoundingBox().zlen<.001)
        # The normals of an involute are tangent to its base circle.
        diameters=[2*abs(flank.positionAt(u).dot(flank.tangentAt(u))) for u in (.32,.43,.54,.65,.76)]
        base=float(np.median(diameters))
        angle=math.degrees(math.acos(base/measured["pitch_diameter"]))
        if max(abs(d-p["base_diameter"]) for d in diameters)>.025 or abs(angle-p["pressure_angle"])>.08:
            raise ValueError("Involute flank fit outside CAD interpolation tolerance")
        measured.update(base_diameter=base,pressure_angle=angle)
        if sub=="hubbed":
            hub,d=min(axial,key=lambda t:abs(t[1]-p["hub_diameter"]))
            check("hub_diameter",d)
            check("hub_length",hub.BoundingBox().zlen)
    if cat=="flange":
        side=next(f for f,d in axial if close(d,p["outer_diameter"]))
        check("thickness",side.BoundingBox().zlen)
        for name in ("hub","raised_face"):
            if p[name+"_height"]:
                f,d=min(axial,key=lambda t:abs(t[1]-p[name+"_diameter"]))
                check(name+"_diameter",d)
                check(name+"_height",f.BoundingBox().zlen)
    if cat=="stepped_shaft":
        check("total_length",dims[2])
        levels=[]
        for f,d in sorted(axial,key=lambda t:t[0].BoundingBox().zmin):
            b=f.BoundingBox()
            if sub=="grooved" and close(d,p["stage_diameters"][0]-2*p["groove_depth"]):
                check("groove_depth",(p["stage_diameters"][0]-d)/2)
                check("groove_width",b.zlen)
                check("groove_z",b.zmin)
                continue
            if levels and close(d,levels[-1][0]): levels[-1][2]=max(levels[-1][2],b.zmax)
            else: levels.append([d,b.zmin,b.zmax])
        check("stage_count",len(levels))
        check("stage_diameters",[l[0] for l in levels])
        check("stage_lengths",[l[2]-l[1] for l in levels])
    if cat in ("plate_with_holes","bracket"):
        for k,v in zip(("length","width","height" if cat=="bracket" else "thickness"),dims): check(k,v)
        if cat=="bracket":
            check("thickness",min(f.BoundingBox().zlen for f,c in tubes if close(c[2],p["hole_diameter"])))
    if cat=="bearing":
        check("width",dims[2])
        balls=[f for f in faces if f.geomType()=="SPHERE"]
        check("rolling_element_count",len(balls))
        sphere=BRepAdaptor_Surface(balls[0].wrapped).Sphere()
        check("rolling_element_diameter",sphere.Radius()*2)
        check("pitch_diameter",2*math.hypot(*sphere.Location().Coord()[:2]))
        check("shield_present",len(solids)==len(balls)+4)
    if sub=="keyway":
        walls=[f.BoundingBox() for f in faces if feature(f,recipe)=="keyway"]
        floor=next(b for b in walls if b.ylen<.0005 and b.xlen>.001 and b.zlen>.001)
        check("keyway_width",floor.xlen)
        if cat=="spur_gear": check("keyway_depth",floor.ymax-measured["bore_diameter"]/2)
        else:
            check("keyway_depth",measured["stage_diameters"][0]/2-floor.ymin)
            check("keyway_length",floor.zlen)
            check("keyway_z",floor.zmin)
    if sub=="slotted":
        ends=[data for _,data in tubes if abs(data[1])<.0002 and abs(data[0])<p["slot_length"]/2 and close(data[2],p["slot_width"])]
        if len(ends)!=2: raise ValueError("Incomplete slot")
        check("slot_width",ends[0][2])
        check("slot_length",abs(ends[0][0]-ends[1][0])+ends[0][2])
    if sub=="rounded":
        check("corner_radius",max(d for _,(x,y,d) in tubes if abs(x)>p["length"]*.3 and abs(y)>p["width"]*.25)/2)
    if sub=="gusseted":
        slopes=[f for f in faces if f.geomType()=="PLANE" and .01<abs(f.normalAt().z)<.99]
        rib=slopes[0].BoundingBox()
        for k,v in zip(("rib_length","rib_width","rib_height"),(rib.xlen,rib.ylen,rib.zlen)): check(k,v)
    return measured,dict(solids=len(solids),surface_area_mm2=shape.Area(),volume_mm3=shape.Volume(),valid=True)

def feature(face, recipe):
    p=recipe["parameters"]
    cat=recipe["category"]
    sub=recipe["subtype"]
    b=face.BoundingBox()
    cx,cy,z=face.Center().toTuple()
    cut=recipe.get("damage_cut")
    if cut and face.geomType()=="PLANE" and b.xmin>=cut["x"]-.001 and b.zmin>=cut["z"]-.001:
        if (b.xlen<.001 and close(cx,cut["x"]) or b.zlen<.001 and close(z,cut["z"]) or
            b.ylen<.001 and close(abs(cy),cut["half_width"])): return "damage"
    tube=cylinder(face)
    if tube:
        x,y,d=tube
        for i,(hx,hy) in enumerate(p.get("hole_centers",[])):
            if math.hypot(x-hx,y-hy)<.001 and close(d,p["hole_diameter"]): return f"hole/{i}"
        if math.hypot(x,y)<.001 and close(d,p.get("bore_diameter",-1)): return "bore"
    if cat=="spur_gear":
        if b.zmax>p["face_width"]+.001 and sub=="hubbed": return "hub"
        if b.zlen>.01:
            if math.hypot(cx,cy)<p["bore_diameter"]*.75 and sub=="keyway": return "keyway"
            return "teeth"
        return "gear_face"
    if cat=="flange":
        if b.zmax>p["thickness"]+.001: return "hub" if sub=="hubbed" else "raised_face"
        return "flange_face" if b.zlen<.001 else "rim"
    if cat=="stepped_shaft":
        if sub=="grooved" and p["groove_z"]-.001<=z<=p["groove_z"]+p["groove_width"]+.001: return "groove"
        if sub=="keyway" and face.geomType()=="PLANE" and b.zmin>0 and b.zmax<p["stage_lengths"][0]-.001: return "keyway"
        idx=int(np.searchsorted(np.cumsum(p["stage_lengths"]),z-.001))
        return f"stage/{min(idx,p['stage_count']-1)}"
    if cat=="bearing":
        if face.geomType()=="SPHERE":
            center=BRepAdaptor_Surface(face.wrapped).Sphere().Location()
            angle=math.atan2(center.Y(),center.X())
            return f"ball/{round(angle*p['rolling_element_count']/(2*math.pi))%p['rolling_element_count']}"
        if sub=="shielded" and b.zlen<p["width"]*.04 and (0.02*p["width"]<z<.07*p["width"] or .93*p["width"]<z<.98*p["width"]): return "shield"
        return "inner_ring" if b.xlen < p["pitch_diameter"] else "outer_ring"
    if sub=="slotted" and b.zlen>.001 and abs(cx)<p["slot_length"]*.51 and abs(cy)<p["slot_width"]*.55: return "slot"
    if cat=="bracket":
        if sub=="gusseted" and b.zlen>.001 and b.ylen<=p["rib_width"]+.001 and abs(cy)<=p["rib_width"]*.51: return "gusset"
        return "upright" if b.zmax>p["thickness"]+.001 or abs(cx)>(p["length"]-p["thickness"])/2-.001 and b.zmin>p["thickness"] else "base"
    return "plate_surface" if cat=="plate_with_holes" else "body"

def triangulate(shape,recipe,face_names=None):
    vertices,triangles,ids=[],[],[]
    names=[]
    for i,face in enumerate(shape.Faces()):
        name=feature(face,recipe) if face_names is None else face_names[i]
        if name not in names: names.append(name)
        vs,ts=face.tessellate(.045,.16)
        offset=len(vertices)
        vertices.extend(v.toTuple() for v in vs)
        triangles.extend(tuple(offset+j for j in tri) for tri in ts)
        ids.extend([names.index(name)+1]*len(ts))
    return np.asarray(vertices),np.asarray(triangles,dtype=np.int64),np.asarray(ids,dtype=np.uint16),names

