"""Millimetre recipes. Z is the axial direction. All lengths are full lengths."""
import math
import random

import cadquery as cq

CATEGORIES = ("spur_gear", "flange", "stepped_shaft", "bracket", "bearing", "plate_with_holes")
TAU = 2 * math.pi

def pattern(n, radius):
    return [[radius*math.cos(TAU*i/n), radius*math.sin(TAU*i/n)] for i in range(n)]

def sample(category, index, seed, feature_focus=False):
    r = random.Random(f"{seed}/{category}/{index}")
    length = lambda a,b: round(r.uniform(a,b), 2)
    # Keep every subtype while showing optional features more often.
    if feature_focus and category == "spur_gear":
        index = (0, 1, 2, 3, 2, 3)[index % 6]
    elif feature_focus and category == "stepped_shaft":
        index = (0, 1, 2, 3, 4, 3, 4)[index % 7]
    elif feature_focus and category == "bracket":
        index = (0, 1, 2, 3, 2, 3)[index % 6]
    if category == "spur_gear":
        z, m, a = r.randint(20,38), r.choice([1.25,1.5,2,2.5]), 20
        pitch = z*m
        sub = ["standard","hubbed","keyway","webbed"][index%4]
        p = dict(tooth_count=z,module=m,pressure_angle=a,pitch_diameter=pitch,
                 base_diameter=pitch*math.cos(math.radians(a)),root_diameter=pitch-2.5*m,
                 outer_diameter=pitch+2*m,bore_diameter=length(.18,.27)*pitch,
                 face_width=length(5,12),hub_diameter=.47*pitch,hub_length=length(3,7) if sub=="hubbed" else 0)
        if sub=="keyway": p.update(keyway_width=.18*p["bore_diameter"],keyway_depth=.09*p["bore_diameter"])
        if sub=="webbed": p.update(hole_centers=pattern(5,.32*pitch),hole_diameter=.1*pitch)
    elif category=="flange":
        d=length(45,100)
        sub=["plain","raised_face","hubbed"][index%3]
        n=r.choice([3,4,5,6,8])
        p=dict(outer_diameter=d,bore_diameter=length(.2,.36)*d,thickness=length(5,12),
               pitch_circle_diameter=.73*d,hole_count=n,hole_diameter=length(.07,.12)*d,
               hole_centers=pattern(n,.365*d),hub_diameter=.49*d,hub_height=length(5,12) if sub=="hubbed" else 0,
               raised_face_diameter=.55*d,raised_face_height=length(1,3) if sub=="raised_face" else 0)
    elif category=="stepped_shaft":
        sub=["two_stage","three_stage","multi_stage","grooved","keyway"][index%5]
        n=[2,3,4,3,3][index%5]
        ds=[length(14,23)+(i%2)*12 for i in range(n)]
        ls=[length(9,26) for i in range(n)]
        p=dict(stage_count=n,stage_diameters=ds,stage_lengths=ls,total_length=sum(ls))
        if sub=="grooved": p.update(groove_z=ls[0]*.4,groove_width=ls[0]*.18,groove_depth=ds[0]*.08)
        if sub=="keyway": p.update(keyway_z=ls[0]*.15,keyway_length=ls[0]*.7,keyway_depth=ds[0]*.09,keyway_width=ds[0]*.2)
    elif category=="bracket":
        sub=["L","U","gusseted","slotted"][index%4]
        l,w,h,t=length(40,75),length(25,42),length(24,39),length(3,5)
        p=dict(length=l,width=w,height=h,thickness=t,hole_count=2,hole_diameter=.15*w,
               hole_centers=[[0,-.26*w],[0,.26*w]])
        if sub=="slotted": p.update(slot_length=l*.25,slot_width=w*.12)
        if sub=="gusseted": p.update(rib_length=l*.27,rib_height=h*.66,rib_width=t)
    elif category=="bearing":
        sub=["open","shielded"][index%2]
        d=length(38,90)
        bore=d*length(.42,.55)
        gap=(d-bore)/2
        ball=.52*gap
        p=dict(outer_diameter=d,inner_diameter=bore,width=length(.21,.3)*d,
               inner_ring_od=bore+.55*gap,outer_ring_id=d-.55*gap,
               rolling_element_diameter=ball,rolling_element_count=r.randint(7,12),
               pitch_diameter=(d+bore)/2,shield_present=sub=="shielded")
    elif category=="plate_with_holes":
        sub=["rectangular","circular","rounded","irregular","slotted"][index%5]
        l,w,t=length(46,85),length(32,45),length(3,9)
        if sub=="circular": w=l
        centers=[[x*l,y*w] for x,y in [(-.28,-.22),(.26,-.22),(-.28,.22),(.26,.22)]]
        if feature_focus and sub=="circular":
            # Vary the normalized hole spacing, which survives scale-free deduplication.
            x,y=length(.17,.30)*l,length(.15,.28)*w
            centers=[[-x,-y],[x,-y],[-x,y],[x,y]]
        if sub=="irregular": centers=[[x+length(-.04,.04)*l,y+length(-.04,.04)*w] for x,y in centers]
        p=dict(length=l,width=w,thickness=t,hole_count=4,hole_centers=centers,hole_diameter=length(3,6),
               corner_radius=length(3,7) if sub=="rounded" else 0)
        if sub=="circular": p["outer_diameter"]=l
        if sub=="slotted": p.update(slot_length=.32*l,slot_width=.16*w)
    else:
        sub=(["hex_nut","cup","knob"][index%3] if index<6 else
             ["hex_nut","cup","knob","bolt","pulley","spring","housing"][index%7])
        p=dict(diameter=length(18,45),height=length(10,26))
        if index>=6:
            p.update(ratio=length(.36,.64),wall_ratio=length(.07,.16),turns=r.randint(3,6))
    return {"version":"1","category":category,"subtype":sub,"parameters":p}

def disk(d,h,z=0):
    return cq.Workplane("XY",origin=(0,0,z)).circle(d/2).extrude(h)

def box(l,w,h,x=0,y=0,z=0):
    return cq.Workplane("XY",origin=(x,y,z)).box(l,w,h,centered=(True,True,False))

def holes(body,p,h):
    for x,y in p.get("hole_centers",[]):
        body=body.cut(disk(p["hole_diameter"],h+2,-1).translate((x,y,0)))
    return body

def spur_gear(p, sub):
    # Involute polar angle from the base circle. Root transition is radial
    # where the dedendum lies below the base circle (no hob trochoid).
    n=p["tooth_count"]
    base,root,tip=[p[k]/2 for k in ("base_diameter","root_diameter","outer_diameter")]
    a=math.radians(p["pressure_angle"])
    half=math.pi/(2*n)+math.tan(a)-a
    def polar(r,t): return cq.Vector(r*math.cos(t),r*math.sin(t),0)
    def flank(r):
        u=math.sqrt(max(0,(r/base)**2-1))
        return half-u+math.atan(u)
    edges=[]
    low=max(root,base)
    for i in range(n):
        mid=TAU*i/n
        for sign in (-1,1):
            radii=[low+(tip-low)*(j/8)**1.5 for j in range(9)]
            pts=[polar(r,mid+sign*flank(r)) for r in radii]
            if sign==-1:
                if root<base: edges.append(cq.Edge.makeLine(polar(root,mid-half),pts[0]))
                edges.append(cq.Edge.makeSpline(pts))
                edges.append(cq.Edge.makeThreePointArc(pts[-1],polar(tip,mid),polar(tip,mid+flank(tip))))
            else:
                edges.append(cq.Edge.makeSpline(pts[::-1]))
                if root<base: edges.append(cq.Edge.makeLine(pts[0],polar(root,mid+half)))
        edges.append(cq.Edge.makeThreePointArc(polar(root,mid+flank(low)),polar(root,mid+math.pi/n),polar(root,mid+TAU/n-flank(low))))
    wire=cq.Wire.assembleEdges(edges)
    h=p["face_width"]
    body=cq.Workplane("XY").add(wire).toPending().extrude(h)
    if sub=="hubbed": body=body.union(disk(p["hub_diameter"],p["hub_length"],h))
    body=body.cut(disk(p["bore_diameter"],h+p["hub_length"]+2,-1))
    if sub=="keyway": body=body.cut(box(p["keyway_width"],p["bore_diameter"]/2+p["keyway_depth"],h+2,0,(p["bore_diameter"]/2+p["keyway_depth"])/2,-1))
    return holes(body,p,h)

def flange(p,sub):
    h=p["thickness"]
    body=disk(p["outer_diameter"],h)
    for d,height in [("hub_diameter","hub_height"),("raised_face_diameter","raised_face_height")]:
        if p[height]: body=body.union(disk(p[d],p[height],h))
    return holes(body.cut(disk(p["bore_diameter"],h+p["hub_height"]+p["raised_face_height"]+2,-1)),p,h)

def stepped_shaft(p,sub):
    z=0
    body=cq.Workplane("XY")
    for d,h in zip(p["stage_diameters"],p["stage_lengths"]):
        body=body.union(disk(d,h,z))
        z+=h
    d=p["stage_diameters"][0]
    if sub=="grooved":
        cutter=disk(d+2,p["groove_width"],p["groove_z"]).cut(disk(d-2*p["groove_depth"],p["groove_width"]+2,p["groove_z"]-1))
        body=body.cut(cutter)
    if sub=="keyway":
        body=body.cut(box(p["keyway_width"],d,p["keyway_length"],0,d-p["keyway_depth"],p["keyway_z"]))
    return body

def bracket(p,sub):
    l,w,h,t=[p[k] for k in ("length","width","height","thickness")]
    body=box(l,w,t).union(box(t,w,h,(-l+t)/2))
    if sub=="U": body=body.union(box(t,w,h,(l-t)/2))
    if sub=="gusseted":
        x=-l/2+t
        rib=cq.Workplane("XZ",origin=(0,t/2,0)).polyline([(x,t),(x+p["rib_length"],t),(x,t+p["rib_height"])]).close().extrude(t)
        body=body.union(rib)
    if sub=="slotted": body=body.cut(cq.Workplane("XY").slot2D(p["slot_length"],p["slot_width"]).extrude(t))
    return holes(body,p,h)

def bearing(p,sub):
    h=p["width"]
    if sub=="exterior_only":
        return cq.Workplane("XY").circle(p["outer_diameter"]/2).circle(p["inner_diameter"]/2).extrude(h)
    def ring(outer,inner,height,z):
        return cq.Workplane("XY",origin=(0,0,z)).circle(outer/2).circle(inner/2).extrude(height)
    inner=ring(p["inner_ring_od"],p["inner_diameter"],h,0)
    outer=ring(p["outer_diameter"],p["outer_ring_id"],h,0)
    race=cq.Solid.makeTorus(p["pitch_diameter"]/2,p["rolling_element_diameter"]*.51).translate((0,0,h/2))
    solids=[q.cut(race).val() for q in (inner,outer)]
    for x,y in pattern(p["rolling_element_count"],p["pitch_diameter"]/2):
        solids.append(cq.Workplane("XY").sphere(p["rolling_element_diameter"]/2).translate((x,y,h/2)).val())
    if sub=="shielded":
        for z in (.025*h,.94*h):
            solids.append(ring(p["outer_ring_id"]-.05,p["inner_ring_od"]+.05,.035*h,z).val())
    return cq.Workplane("XY").add(cq.Compound.makeCompound(solids))

def plate_with_holes(p,sub):
    h=p["thickness"]
    body=disk(p["length"],h) if sub=="circular" else box(p["length"],p["width"],h)
    if sub=="rounded": body=body.edges("|Z").fillet(p["corner_radius"])
    if sub=="slotted": body=body.cut(cq.Workplane("XY").slot2D(p["slot_length"],p["slot_width"]).extrude(h))
    return holes(body,p,h)

def unknown(p,sub):
    d,h=p["diameter"],p["height"]
    ratio=p.get("ratio",.46)
    wall=p.get("wall_ratio",.07)
    if sub=="hex_nut": return cq.Workplane("XY").polygon(6,d).extrude(h*.5).cut(disk(ratio*d,h))
    if sub=="cup": return disk(d,h).cut(disk((1-2*wall)*d,h,.12*h))
    if sub=="knob": return cq.Workplane("XY").sphere(d/2).union(disk(p.get("ratio",.5)*d,h,-d/2-h*.6))
    if sub=="bolt": return cq.Workplane("XY").polygon(6,d).extrude(h*.4).union(disk(ratio*d,2*h,.4*h))
    if sub=="pulley":
        profile=[(d*.13,0),(d*.5,0),(d*.5,h*.17),(d*ratio*.62,h*.42),
                 (d*ratio*.62,h*.58),(d*.5,h*.83),(d*.5,h),(d*.13,h)]
        return cq.Workplane("XZ").polyline(profile).close().revolve(360,(0,0),(0,1))
    if sub=="spring":
        pitch=h*2/p["turns"]
        helix=cq.Wire.makeHelix(pitch,h*2,d*.4)
        section=cq.Workplane(cq.Plane(origin=(d*.4,0,0),normal=(0,d*.4*TAU,pitch))).circle(min(pitch*.22,d*wall*.5))
        return section.sweep(helix,isFrenet=True)
    shell=box(d,d*.82,h).cut(box(d*(1-2*wall),d*(.82-2*wall),h,h*.04,0,h*wall))
    return shell.union(box(d*ratio,d*.25,h*.42,d*.46,0))

BUILDERS={f.__name__:f for f in (spur_gear,flange,stepped_shaft,bracket,bearing,plate_with_holes,unknown)}

def build(recipe):
    return BUILDERS[recipe["category"]](recipe["parameters"],recipe["subtype"]).val()

