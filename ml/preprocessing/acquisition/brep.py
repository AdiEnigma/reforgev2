"""CAD evidence for imported solids. Face names follow the tessellation order."""
import math
import re
from collections import Counter
import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.STEPControl import STEPControl_Reader
from OCP.TColStd import TColStd_SequenceOfAsciiString
from ml.preprocessing.acquisition.screen import canonical, classify, recognize_shaft
from ml.preprocessing.geometry.inspect_shape import feature, cylinder


def read_step(path):
    reader = STEPControl_Reader()
    from OCP.IFSelect import IFSelect_RetDone
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError("STEP extraction failure")
    names = TColStd_SequenceOfAsciiString()
    reader.FileUnits(names, TColStd_SequenceOfAsciiString(), TColStd_SequenceOfAsciiString())
    units = sorted({names.Value(i).ToCString().lower() for i in range(1,names.Length()+1)})
    # Demand explicit assigned length contexts, including on multi-root inputs.
    raw = re.sub(rb'\s+', b'', path.read_bytes().upper())
    entities = dict(re.findall(rb'(#[0-9]+)=([^;]+);', raw))
    contexts = re.findall(rb'GLOBAL_UNIT_ASSIGNED_CONTEXT\(\(([^)]*)\)\)',raw)
    explicit = bool(contexts) and all(any(b'LENGTH_UNIT(' in entities.get(ref,b'')
                                    for ref in refs.split(b',')) for refs in contexts)
    known = {"metre","meter","millimetre","millimeter","mm","inch","centimetre","centimeter"}
    return cq.Shape.cast(reader.Shape(1)), units, explicit and len(units)==1 and units[0] in known


def describe(shape):
    faces=shape.Faces()
    bounds=shape.BoundingBox()
    dims=[bounds.xlen,bounds.ylen,bounds.zlen]
    solids=shape.Solids()
    if not solids or not shape.isValid() or any(s.Volume()<=0 for s in solids) or min(dims)<=0:
        raise ValueError("invalid geometry")
    if len(faces)>500:
        raise ValueError("face budget")
    groups={}
    circles=[]
    cones=[]
    holes=[]
    for i,f in enumerate(faces):
        surf=BRepAdaptor_Surface(f.wrapped)
        if f.geomType()=="CONE":
            cone=surf.Cone()
            cones.append(dict(face=i,angle_rad=cone.SemiAngle(),axis=cone.Axis().Direction().Coord()))
        if f.geomType()!="CYLINDER": continue
        cyl=surf.Cylinder()
        d=np.asarray(cyl.Axis().Direction().Coord())
        d*=1 if d[np.argmax(abs(d))]>0 else -1
        pt=np.asarray(cyl.Location().Coord())
        foot=pt-d*(pt@d)
        key=tuple(np.round(np.r_[d,foot],5))
        group=groups.setdefault(key,dict(direction=d.tolist(),origin=foot.tolist(),faces=[]))
        group["faces"].append(dict(index=i,radius=cyl.Radius()))
        rings=[e for e in f.Edges() if e.geomType()=="CIRCLE" and e.IsClosed()]
        if len(rings)!=2: continue
        adjacent=[]
        for edge in rings:
            owners=[p for p in edge.ancestors(shape,"Face").Faces() if p.geomType()=="PLANE"
                    and abs(np.dot(p.normalAt().toTuple(),d))>.99999]
            if len(owners)!=1: break
            p=owners[0]
            outer=any(e.isSame(edge) for e in p.outerWire().Edges())
            adjacent.append("floor" if outer and len(p.Wires())==1 else "opening" if not outer else "other")
        # An inner cylindrical wall points toward its axis.
        normal,point=f.normalAt(.5*(surf.FirstUParameter()+surf.LastUParameter()),.5*(surf.FirstVParameter()+surf.LastVParameter()))
        if normal.dot(point-cq.Vector(*pt))>=0: continue
        kind={("opening","opening"):"through",("floor","opening"):"blind"}.get(tuple(sorted(adjacent)))
        if kind:
            centers=[BRepAdaptor_Curve(e.wrapped).Circle().Location().Coord() for e in rings]
            holes.append(dict(face=i,kind=kind,diameter=2*cyl.Radius(),end_centers=centers,
                              depth=math.dist(*centers)))
    for edge in shape.Edges():
        if edge.geomType()=="CIRCLE":
            circle=BRepAdaptor_Curve(edge.wrapped).Circle()
            circles.append(dict(radius=circle.Radius(),axis=circle.Axis().Direction().Coord(),center=circle.Location().Coord()))
    return dict(bounds=dims,solids=len(solids),faces=len(faces),edges=len(shape.Edges()),vertices=len(shape.Vertices()),
                volume=shape.Volume(),area=shape.Area(),surfaces=Counter(f.geomType() for f in faces),
                cylinders=list(groups.values()),circles=circles,cones=cones,holes=holes)


def shaft_features(q,model):
    p=model["parameters"]
    ds=p["stage_diameters"]
    ls=p["stage_lengths"]
    # A narrower segment between two equal lands is geometrically an annular groove.
    grooves=[i for i in range(1,len(ds)-1) if abs(ds[i-1]-ds[i+1])<.0002 and ds[i]<ds[i-1] and ls[i]<min(ls[i-1],ls[i+1])]
    if grooves==[len(ds)-2] and len(ds)>=4:
        # The generator convention places the grooved stage first along +Z.
        q=canonical(q,(0,0,-1))
        ds=list(reversed(ds))
        ls=list(reversed(ls))
        grooves=[1]
    if grooves==[1] and len(ds)>=4:
        p=dict(p,groove_depth=(ds[0]-ds[1])/2,groove_width=ls[1],groove_z=ls[0],
               stage_count=len(ds)-2,stage_diameters=[ds[0],*ds[3:]],stage_lengths=[sum(ls[:3]),*ls[3:]])
        model=dict(model,subtype="grooved",parameters=p)
    return q,"stepped_shaft",model["subtype"],model["parameters"],[feature(f,model) for f in q.Faces()]


def keyed_shaft(shape):
    from cad.generators.components import build
    cyl=next((f for f in shape.Faces() if f.geomType()=="CYLINDER"),None)
    if cyl is None: return
    axis=np.asarray(BRepAdaptor_Surface(cyl.wrapped).Cylinder().Axis().Direction().Coord())
    for floor in shape.Faces():
        if floor.geomType()!="PLANE" or abs(np.dot(floor.normalAt().toTuple(),axis))>.00001: continue
        for sign in (1,-1):
            d=axis*sign
            q=canonical(shape,tuple(d),tuple(np.cross(floor.normalAt().toTuple(),d)))
            stages=sorted((f.BoundingBox().zmin,f.BoundingBox().zmax,c[2]) for f in q.Faces()
                          if (c:=cylinder(f)) and math.hypot(*c[:2])<.001)
            if not 2<=len(stages)<=8 or any(abs(a[1]-b[0])>.001 for a,b in zip(stages,stages[1:])): continue
            for f in q.Faces():
                b=f.BoundingBox()
                if f.geomType()!="PLANE" or b.ylen>.001 or not .001<b.zmin<b.zmax<stages[0][1] or b.ymin<=0: continue
                ds=[s[2] for s in stages]
                ls=[s[1]-s[0] for s in stages]
                p=dict(stage_count=len(ds),stage_diameters=ds,stage_lengths=ls,total_length=sum(ls),
                       keyway_z=b.zmin,keyway_length=b.zlen,keyway_width=b.xlen,keyway_depth=ds[0]/2-b.ymin)
                if min(p["keyway_width"],p["keyway_depth"])<=0: continue
                model=dict(category="stepped_shaft",subtype="keyway",parameters=p)
                rebuilt=build(model)
                if abs(rebuilt.Volume()-q.Volume())<q.Volume()*1e-6 and q.cut(rebuilt).Volume()<q.Volume()*1e-6:
                    return shaft_features(q,model)


def cap_slots(cap):
    slots=[]
    for wire in cap.innerWires():
        edges=wire.Edges()
        arcs=[BRepAdaptor_Curve(e.wrapped).Circle() for e in edges if e.geomType()=="CIRCLE"]
        sides=[e for e in edges if e.geomType()=="LINE"]
        if len(edges)!=4 or len(arcs)!=2 or len(sides)!=2: continue
        r=arcs[0].Radius()
        centers=[a.Location().Coord() for a in arcs]
        gap=math.dist(*centers)
        if (abs(r-arcs[1].Radius())<.001 and all(abs(e.Length()-math.pi*r)<.001 for e in edges if e.geomType()=="CIRCLE")
                and all(abs(e.Length()-gap)<.001 for e in sides) and abs(sides[0].tangentAt().dot(sides[1].tangentAt()))>.99999):
            slots.append(dict(width=2*r,length=gap+2*r,center=np.mean(centers,axis=0).tolist(),wire=wire))
    return slots


def recognize(shape, title):
    # Established cap/shaft proof requires analytic volume agreement.
    try:
        q,model=classify(shape)
        if model["category"]=="stepped_shaft": return shaft_features(q,model)
        return q,model["category"],model["subtype"],model["parameters"],[feature(f,model) for f in q.Faces()]
    except ValueError:
        pass
    faces=shape.Faces()
    if len(shape.Solids())==1 and re.search(r"\bshaft\b",title,re.I) and {f.geomType() for f in faces}=={"PLANE","CYLINDER"}:
        try:
            q,model=recognize_shaft(shape,faces,named_shaft=True)
            return shaft_features(q,model)
        except ValueError:
            keyed=keyed_shaft(shape)
            if keyed: return keyed
    planes=[f for f in faces if f.geomType()=="PLANE"]
    caps=sorted(planes,key=lambda f:f.Area(),reverse=True)
    if caps and len(shape.Solids())==1:
        cap=caps[0]
        boundary=cap.outerWire().Edges()
        rect=len(boundary)==4 and all(e.geomType()=="LINE" for e in boundary)
        circ=len(boundary)==1 and boundary[0].geomType()=="CIRCLE" and boundary[0].IsClosed()
        if rect:
            rect=all(abs(a.tangentAt().dot(b.tangentAt()))<1e-5 or abs(a.tangentAt().dot(b.tangentAt()))>.99999 for a in boundary for b in boundary)
        xdir=max(boundary,key=lambda e:e.Length()).tangentAt() if rect else None
        q=canonical(shape,cap.normalAt(),xdir)
        b=q.BoundingBox()
        if (rect or circ) and len(cap.Wires())>1 and min(b.xlen,b.ylen)>3*b.zlen and np.isclose(
                cap.Area()*b.zlen,q.Volume(),rtol=1e-7):
            info=describe(q)
            holes=[h for h in info["holes"] if h["kind"]=="through" and abs(h["depth"]-b.zlen)<.001]
            top=max((f for f in q.Faces() if f.geomType()=="PLANE"),key=lambda f:f.Area())
            slots=cap_slots(top)
            if holes and len(holes)+len(slots)==len(cap.Wires())-1 and (rect or not any(math.hypot(*h["end_centers"][0][:2])<.001 for h in holes)):
                centers=[h["end_centers"][0][:2] for h in holes]
                p=dict(length=b.xlen,width=b.ylen,thickness=b.zlen,hole_count=len(holes),hole_centers=centers)
                if np.ptp([h["diameter"] for h in holes])<.001: p["hole_diameter"]=holes[0]["diameter"]
                if circ: p["outer_diameter"]=b.xlen
                ids={h["face"]:f"hole/{j}" for j,h in enumerate(holes)}
                subtype="rectangular" if rect else "circular"
                if slots:
                    if len(slots)!=1: return shape,None,None,{},["body"]*len(faces)
                    slot=slots[0]
                    for edge in slot["wire"].Edges():
                        for adjacent in edge.ancestors(q,"Face").Faces():
                            if adjacent.BoundingBox().zlen>b.zlen-.001:
                                ids[next(i for i,f in enumerate(q.Faces()) if f.isSame(adjacent))]="slot"
                    if sum(v=="slot" for v in ids.values())!=4: return shape,None,None,{},["body"]*len(faces)
                    p.update(slot_width=slot["width"],slot_length=slot["length"])
                    subtype="slotted"
                return q,"plate_with_holes",subtype,p,[ids.get(i,"plate_surface") for i in range(len(faces))]
        if circ and re.search(r"\bflange\b",title,re.I):
            axial=[(i,c,f) for i,f in enumerate(q.Faces()) if (c:=cylinder(f)) and math.hypot(*c[:2])<.001]
            hs=describe(q)["holes"]
            bore=[h for h in hs if h["kind"]=="through" and math.hypot(*h["end_centers"][0][:2])<.001]
            bolts=[h for h in hs if h not in bore and h["kind"]=="through"]
            if len(axial)==3 and len(bore)==1 and len(bolts)>=3:
                centers=[h["end_centers"][0][:2] for h in bolts]
                angles=sorted(math.atan2(y,x) for x,y in centers)
                radii=[math.hypot(x,y) for x,y in centers]
                ordered=sorted(axial,key=lambda a:a[1][2])
                od=ordered[-1][1][2]
                t=ordered[-1][2].BoundingBox().zlen
                boss=ordered[1][2].BoundingBox().zlen
                if (abs(t+boss-b.zlen)<.001 and np.ptp(radii)<.001 and np.ptp(np.diff(angles+[angles[0]+2*math.pi]))<.001
                        and all(abs(h["depth"]-t)<.001 for h in bolts)):
                    params=dict(outer_diameter=od,bore_diameter=bore[0]["diameter"],thickness=t,hole_count=len(bolts),
                                pitch_circle_diameter=2*radii[0],hole_centers=centers)
                    if np.ptp([h["diameter"] for h in bolts])<.001: params["hole_diameter"]=bolts[0]["diameter"]
                    names=["body"]*len(faces)
                    names[bore[0]["face"]]="bore"
                    names[ordered[-1][0]]="rim"
                    for j,h in enumerate(bolts): names[h["face"]]=f"hole/{j}"
                    sub=None
                    role="raised_face" if "raised face" in title.lower() else "hub" if "hub" in title.lower() else None
                    if role:
                        params[role+"_diameter"]=ordered[1][1][2]
                        params[role+"_height"]=boss
                        names[ordered[1][0]]=role
                        sub="raised_face" if role=="raised_face" else "hubbed"
                    return q,"flange",sub,params,names
        if re.search(r'\b(spur gear|spur_gear)\b',title,re.I):
            axes=Counter(tuple(round(x,6) for x in c[:2]) for c in map(cylinder,q.Faces()) if c)
            if axes:
                (cx,cy),_=axes.most_common(1)[0]
                q=q.translate((-cx,-cy,0))
            tubes=[(i,c) for i,f in enumerate(q.Faces()) if (c:=cylinder(f)) and math.hypot(*c[:2])<.001]
            if tubes:
                od=max(c[2] for _,c in tubes)
                tips=[i for i,c in tubes if abs(c[2]-od)<.001]
                angles=sorted(math.atan2(q.Faces()[i].Center().y,q.Faces()[i].Center().x) for i in tips)
                if len(tips)>=8 and np.ptp(np.diff(angles+[angles[0]+2*math.pi]))<1e-4 and np.ptp([q.Faces()[i].BoundingBox().zlen for i in tips])<.001:
                    h=q.Faces()[tips[0]].BoundingBox().zlen
                    params=dict(outer_diameter=od,tooth_count=len(tips),face_width=h)
                    names=["teeth" if i in tips else "body" for i in range(len(faces))]
                    for hole in describe(q)["holes"]:
                        if hole["kind"]=="through" and math.hypot(*hole["end_centers"][0][:2])<.001:
                            params["bore_diameter"]=hole["diameter"]
                            names[hole["face"]]="bore"
                    for i,c in tubes:
                        f=q.Faces()[i]
                        if b.zlen-h>.001 and abs(f.BoundingBox().zlen-(b.zlen-h))<.001 and c[2]<od and c[2]>params.get("bore_diameter",od):
                            params.update(hub_length=f.BoundingBox().zlen,hub_diameter=c[2])
                            names[i]="hub"
                    # A keyed bore has one surviving concentric arc and three flat walls
                    # on its inner end wire. Measure the wall opposite the shaft axis.
                    for end in q.Faces():
                        if end.geomType()!="PLANE" or abs(end.normalAt().z)<.99999: continue
                        for wire in end.innerWires():
                            edges=wire.Edges()
                            arcs=[BRepAdaptor_Curve(e.wrapped).Circle() for e in edges if e.geomType()=="CIRCLE"]
                            lines=[e for e in edges if e.geomType()=="LINE"]
                            if len(arcs)!=1 or len(lines)!=3 or math.hypot(*arcs[0].Location().Coord()[:2])>.001: continue
                            radius=arcs[0].Radius()
                            floor=max(lines,key=lambda e:math.hypot(e.Center().x,e.Center().y))
                            radial=np.array(floor.Center().toTuple()[:2])
                            if np.linalg.norm(radial)<=radius or abs(radial@np.array(floor.tangentAt().toTuple()[:2]))>.001: continue
                            ids={i for edge in lines for wall in edge.ancestors(q,"Face").Faces()
                                 for i,f in enumerate(q.Faces()) if f.isSame(wall) and f.geomType()=="PLANE" and f.BoundingBox().zlen>=h-.001}
                            if len(ids)!=3: continue
                            params.update(bore_diameter=2*radius,keyway_width=floor.Length(),keyway_depth=float(np.linalg.norm(radial)-radius))
                            for i in ids: names[i]="keyway"
                            for i,c in tubes:
                                if abs(c[2]-2*radius)<.001: names[i]="bore"
                    return q,"spur_gear",None,params,names
        if re.search(r'\bbracket\b',title,re.I) and rect:
            from cad.generators.components import build
            for upright in caps[1:]:
                if abs(cap.normalAt().dot(upright.normalAt()))>1e-5: continue
                for sign in (1,-1):
                    q=canonical(shape,-cap.normalAt(),upright.normalAt()*sign)
                    b=q.BoundingBox()
                    hs=describe(q)["holes"]
                    if not hs or any(h["kind"]!="through" or abs(h["end_centers"][0][2]-h["end_centers"][1][2])<h["depth"]-.001 for h in hs): continue
                    t=hs[0]["depth"]
                    if not 0<t<min(b.xlen,b.zlen)/3 or np.ptp([h["diameter"] for h in hs])>.001: continue
                    p=dict(length=b.xlen,width=b.ylen,height=b.zlen,thickness=t,hole_count=len(hs),
                           hole_diameter=hs[0]["diameter"],hole_centers=[h["end_centers"][0][:2] for h in hs])
                    slopes=[f.BoundingBox() for f in q.Faces() if f.geomType()=="PLANE" and .01<abs(f.normalAt().z)<.99]
                    if len(slopes)==1:
                        rib=slopes[0]
                        p.update(rib_length=rib.xlen,rib_width=rib.ylen,rib_height=rib.zlen)
                    for sub in (("gusseted",) if slopes else ("L","U")):
                        model=dict(category="bracket",subtype=sub,parameters=p)
                        rebuilt=build(model)
                        if abs(rebuilt.Volume()-q.Volume())<q.Volume()*1e-6 and q.cut(rebuilt).Volume()<q.Volume()*1e-6:
                            return q,"bracket",sub,p,[feature(f,model) for f in q.Faces()]
    if len(shape.Solids())>=5 and re.search(r'\bbearing\b',title,re.I):
        balls=[s for s in shape.Solids() if all(f.geomType()=="SPHERE" for f in s.Faces())]
        cyl=next((f for f in faces if f.geomType()=="CYLINDER"),None)
        if cyl and len(balls)>=3 and len(shape.Solids())-len(balls)==2:
            q=canonical(shape,BRepAdaptor_Surface(cyl.wrapped).Cylinder().Axis().Direction().Coord())
            tubes=[cylinder(f) for f in q.Faces() if f.geomType()=="CYLINDER"]
            if tubes and all(c and math.hypot(*c[:2])<.001 for c in tubes):
                ds=sorted({round(c[2],6) for c in tubes})
                if len(ds)==4 and np.ptp([s.Volume() for s in balls])<1e-5:
                    spheres=[BRepAdaptor_Surface(f.wrapped).Sphere() for f in q.Faces() if f.geomType()=="SPHERE"]
                    centers=[sphere.Location().Coord() for sphere in spheres]
                    pitch=[2*math.hypot(x,y) for x,y,z in centers]
                    if len(spheres)==len(balls) and np.ptp(pitch)<.001 and np.ptp([p[2] for p in centers])<.001 and ds[1]<pitch[0]<ds[2]:
                        p=dict(inner_diameter=ds[0],inner_ring_od=ds[1],outer_ring_id=ds[2],outer_diameter=ds[3],
                               width=q.BoundingBox().zlen,rolling_element_count=len(balls),rolling_element_diameter=2*spheres[0].Radius(),
                               pitch_diameter=pitch[0],shield_present=False)
                        model=dict(category="bearing",subtype="open",parameters=p)
                        rings=[s for s in q.Solids() if any(f.geomType()=="CYLINDER" for f in s.Faces())]
                        if len(rings)==2:
                            inner=min(rings,key=lambda s:s.BoundingBox().xlen)
                            names=[feature(f,model) if f.geomType()=="SPHERE" else "inner_ring" if any(f.isSame(g) for g in inner.Faces()) else "outer_ring" for f in q.Faces()]
                            if len(set(n for n in names if n.startswith("ball/")))==len(balls):
                                return q,"bearing","open",p,names
    return shape,None,None,{},["body"]*len(faces)


