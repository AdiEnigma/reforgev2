"""Matched VTK and CPU pinhole/parallel cameras. Pixel centers have integer coordinates."""
import math
import os
import numpy as np
import cv2
from numba import njit
from PIL import Image

DIRECTIONS=[(0,0,1),(0,0,-1),(0,-1,0),(1,0,0),(-1,0,0),(1,-1,.95),(-.6,-1,.75),None]
A4=np.array([[-105,-148.5,0],[105,-148.5,0],[105,148.5,0],[-105,148.5,0]],float)

def unit(v): return v/np.linalg.norm(v)

def camera(vertices,i,n,rng,a4,phase2b=False):
    center=(vertices.max(0)+vertices.min(0))/2
    corners=A4.copy()
    corners[:,2]=vertices[:,2].min()-.4
    points=np.vstack([vertices,corners]) if a4 else vertices
    target=np.array([0.,0.,corners[0,2]]) if a4 else center
    direction=np.array(DIRECTIONS[i%8] or [rng.uniform(-1,1),rng.uniform(-1,1),rng.uniform(.35,1.)],float)
    if i%8 in (5,6): direction+=rng.uniform(-.13,.13,3)
    if phase2b:
        direction += rng.uniform(-.08,.08,3) if i%8 in (0,1) else rng.uniform(-.20,.20,3)
        if i%8 in (2,3,4): direction[2] += rng.uniform(.12,.35)
    forward=-unit(direction)
    up=np.array([0.,1.,0.]) if abs(forward[2])>.94 else np.array([0.,0.,1.])
    right=unit(np.cross(forward,up))
    down=np.cross(forward,right)
    roll=rng.uniform(-.30,.30) if phase2b else rng.uniform(-.16,.16)
    right,down=right*math.cos(roll)+down*math.sin(roll),down*math.cos(roll)-right*math.sin(roll)
    rot=np.stack([right,down,forward])
    coords=(points-target)@rot.T
    extent=np.max(abs(coords[:,:2]))
    perspective=i%8>=6
    fov=rng.uniform(20,42) if phase2b else rng.uniform(23,33)
    focal=n/(2*math.tan(math.radians(fov)/2))
    margin=rng.uniform(1.12,1.40) if phase2b else rng.uniform(1.1,1.22)
    dist=extent*margin*focal/(n/2)-coords[:,2].min()+1
    eye=target-forward*dist
    depths=(points-eye)@forward
    near,far=depths.min()*.85,depths.max()*1.15
    scale=extent*margin
    mat=np.eye(4)
    mat[:3,:3]=rot
    mat[:3,3]=-rot@eye
    return dict(projection="perspective" if perspective else "orthographic",world_to_camera=mat.tolist(),
                eye=eye.tolist(),target=target.tolist(),up=(-down).tolist(),clipping=[near,far],
                parallel_half_height=scale,fov_deg=fov,intrinsics=[[focal,0,(n-1)/2],[0,focal,(n-1)/2],[0,0,1]] if perspective else None,
                size=[n,n]),corners

def project(points,cam):
    mat=np.asarray(cam["world_to_camera"])
    xyz=points@mat[:3,:3].T+mat[:3,3]
    n=cam["size"][0]
    xy=xyz[:,:2].copy()
    if cam["intrinsics"]: xy*=cam["intrinsics"][0][0]/xyz[:,2,None]
    else: xy*=n/(2*cam["parallel_half_height"])
    return np.column_stack([xy+(n-1)/2,xyz[:,2]])

@njit(cache=True)
def raster(xyz,tri,labels,n,count,perspective):
    depth=np.full((n,n),np.inf)
    index=np.full((n,n),-1)
    coverage=np.zeros((count+2,n,n),np.uint8)
    for i in range(len(tri)):
        a,b,c=xyz[tri[i,0]],xyz[tri[i,1]],xyz[tri[i,2]]
        det=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(det)<1e-10: continue
        for y in range(max(0,int(math.ceil(min(a[1],b[1],c[1])))),min(n,int(math.floor(max(a[1],b[1],c[1])))+1)):
            for x in range(max(0,int(math.ceil(min(a[0],b[0],c[0])))),min(n,int(math.floor(max(a[0],b[0],c[0])))+1)):
                u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/det
                v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/det
                w=1-u-v
                if min(u,v,w)<-1e-8: continue
                coverage[labels[i],y,x]=1
                z=1/(u/a[2]+v/b[2]+w/c[2]) if perspective else u*a[2]+v*b[2]+w*c[2]
                if z<depth[y,x]:
                    depth[y,x]=z
                    index[y,x]=i
    return depth,index,coverage

class VtkRenderer:
    def __init__(self):
        import vtk
        self.vtk=vtk
        self.renderer=vtk.vtkRenderer()
        self.window=vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetMultiSamples(0)
        self.window.AddRenderer(self.renderer)

    def actor(self,v,t,color):
        from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
        vtk=self.vtk
        pts=vtk.vtkPoints()
        pts.SetData(numpy_to_vtk(np.ascontiguousarray(v),deep=True))
        cells=vtk.vtkCellArray()
        cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,t.size+1,3,dtype=np.int64),deep=True),
                      numpy_to_vtkIdTypeArray(np.ascontiguousarray(t.ravel(),dtype=np.int64),deep=True))
        poly=vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetPolys(cells)
        mapper=vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor=vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        self.renderer.AddActor(actor)
        return actor

    def render(self,v,t,cam,corners,a4,color,rng):
        from vtk.util.numpy_support import vtk_to_numpy
        rr=self.renderer
        rr.RemoveAllViewProps()
        obj=self.actor(v,t,color)
        prop=obj.GetProperty()
        prop.SetAmbient(.25)
        prop.SetDiffuse(.64)
        prop.SetSpecular(rng.uniform(.08,.19))
        prop.SetSpecularPower(rng.uniform(10,40))
        if a4:
            sheet=self.actor(corners,np.array([[0,1,2],[0,2,3]]),(.91,.90,.87))
            sheet.GetProperty().LightingOff()
        c=rr.GetActiveCamera()
        c.SetPosition(*cam["eye"])
        c.SetFocalPoint(*cam["target"])
        c.SetViewUp(*cam["up"])
        c.SetClippingRange(*cam["clipping"])
        c.SetParallelProjection(cam["projection"]=="orthographic")
        c.SetParallelScale(cam["parallel_half_height"])
        c.SetViewAngle(cam["fov_deg"])
        rr.RemoveAllLights()
        light=self.vtk.vtkLight()
        light.SetPosition(*(np.asarray(cam["eye"])+rng.uniform(-.5,.5,3)*np.linalg.norm(cam["eye"])))
        light.SetFocalPoint(*cam["target"])
        light.SetIntensity(rng.uniform(.85,1.1))
        rr.AddLight(light)
        self.window.SetSize(*cam["size"])
        self.window.Render()
        capture=self.vtk.vtkWindowToImageFilter()
        capture.SetInput(self.window)
        capture.ReadFrontBufferOff()
        capture.Update()
        n=cam["size"][0]
        rgb=np.flipud(vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).reshape(n,n,3)).copy()
        capture.SetInputBufferTypeToZBuffer()
        capture.Modified()
        capture.Update()
        z=np.flipud(vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).reshape(n,n)).copy()
        return rgb, metric_depth(z,cam)

def metric_depth(z,cam):
    near,far=cam["clipping"]
    z=z.astype(np.float64)
    metric=(near*far/(far-z*(far-near)) if cam["projection"]=="perspective" else near+z*(far-near))
    return np.where(z<1,metric,0)

_renderer=None

def render(mesh,recipe,seed,i,n,backend="vtk",phase2b=False,uncalibrated=False):
    global _renderer
    v,t,ids,names=mesh
    rng=np.random.default_rng(seed)
    scenario=["a4","uncalibrated","manual","uncalibrated","manual","a4","manual","uncalibrated"][i%8]
    if recipe["category"]=="unknown" and scenario=="manual": scenario="uncalibrated"
    if uncalibrated: scenario="uncalibrated"
    a4=scenario=="a4"
    cam,corners=camera(v,i,n,rng,a4,phase2b)
    all_v=np.vstack([v,corners]) if a4 else v
    all_t=np.vstack([t,[[len(v),len(v)+1,len(v)+2],[len(v),len(v)+2,len(v)+3]]]) if a4 else t
    all_ids=np.r_[ids,[len(names)+1]*2] if a4 else ids
    d,idx,coverage=raster(project(all_v,cam),all_t,all_ids,n,len(names),cam["projection"]=="perspective")
    labels=np.where(idx>=0,all_ids[idx],0)
    paper=labels==len(names)+1
    labels[paper]=0
    obj=labels>0
    color=np.clip(rng.uniform(.58,.84)+rng.uniform(-.07,.07,3),0,1)
    if phase2b:
        material = rng.choice([[.72,.75,.78],[.78,.74,.68],[.48,.52,.56],[.71,.62,.49]])
        color = material * rng.uniform(.87,1.05)
    alignment=None
    if backend=="vtk":
        try:
            if _renderer is None: _renderer=VtkRenderer()
            rgb,vtk_depth=_renderer.render(v,t,cam,corners,a4,color,rng)
            drawn=vtk_depth>0
            expected=obj|paper
            common=drawn&expected
            alignment=float(common.sum()/(drawn|expected).sum())
            if alignment<.97 or np.median(abs(vtk_depth[common]-d[common]))>.15:
                raise RuntimeError("VTK framebuffer and camera-space scan conversion disagree")
            d[common]=vtk_depth[common]
        except (ValueError,RuntimeError) as exc:
            backend="cpu"
            alignment=str(exc)
    if backend=="cpu":
        normals=np.cross(all_v[all_t[:,1]]-all_v[all_t[:,0]],all_v[all_t[:,2]]-all_v[all_t[:,0]])
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
        lighting=.3+.65*abs(normals@unit(np.array(cam["eye"])+rng.uniform(-12,12,3)))
        if phase2b:
            view = unit(np.asarray(cam["eye"])-cam["target"])
            key = unit(view+rng.uniform(-.7,.7,3))
            fill = unit(view+rng.uniform(-.8,.8,3))
            lighting = (.25 + rng.uniform(.38,.70)*abs(normals@key)
                        + rng.uniform(.08,.23)*abs(normals@fill))
            highlight = rng.uniform(.01,.10)*abs(normals@unit(view+key))**rng.uniform(8,32)
            rgb = np.uint8(255*np.clip(color*lighting[idx,None]+highlight[idx,None],0,1))
        else:
            rgb=np.uint8(255*color*lighting[idx,None])
        rgb[paper]=[232,231,226]
    bg=rng.uniform(43,148)+rng.uniform(-18,18,3)+np.linspace(-9,9,n)[:,None,None]
    if phase2b:
        texture = cv2.resize(rng.normal(0,2,(12,12)), (n,n), interpolation=cv2.INTER_LINEAR)
        bg = (rng.uniform(37,164) + rng.uniform(-14,14,3)
              + np.linspace(-12,12,n)[:,None,None] + np.linspace(-5,5,n)[None,:,None]
              + texture[:,:,None])
    rgb=np.where((obj|paper)[:,:,None],rgb,bg)
    if i%2: rgb=cv2.GaussianBlur(rgb,(3,3),.39)+rng.normal(0,1.5,(n,n,1))
    rgb=np.clip(rgb,0,255).astype(np.uint8)
    if not obj.any() or np.any(obj[[0,-1],:]) or np.any(obj[:,[0,-1]]): raise ValueError("Object empty or clipped")
    evidence=dict(scenario=scenario)
    if a4:
        uv=project(corners,cam)[:,:2]
        if uv.min()<0 or uv.max()>=n: raise ValueError("A4 corners clipped")
        for x,y in np.rint(uv).astype(int):
            if not paper[max(0,y-2):y+3,max(0,x-2):x+3].any(): raise ValueError("A4 corner occluded")
        evidence.update(dimensions_mm=[210,297],corners_px=uv.tolist(),corners_world_mm=corners.tolist(),valid=True,
                        plane_z_mm=corners[0,2],object_bottom_above_plane_mm=.4)
    if scenario=="manual":
        # Pick two distinguishable, visible surface landmarks. Both ends of the
        # measured 3D chord are provided to the user as image coordinates.
        uvz=project(v,cam)
        ix,iy=np.rint(uvz[:,:2]).astype(int).T
        best=np.full(len(v),np.inf)
        owners=np.zeros(len(v),dtype=labels.dtype)
        for dx,dy in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]:
            px=np.clip(ix+dx,0,n-1)
            py=np.clip(iy+dy,0,n-1)
            distance=np.where(obj[py,px],abs(d[py,px]-uvz[:,2]),np.inf)
            closer=distance<best
            best[closer]=distance[closer]
            owners[closer]=labels[py[closer],px[closer]]
        candidates=np.flatnonzero(best<max(.15,np.ptp(v,axis=0).max()/n*1.5))
        if len(candidates)>=2 and np.ptp(uvz[candidates,0])>4:
            xy=uvz[candidates,:2]
            a=candidates[np.argmin(xy[:,0])]
            b=candidates[np.argmax(np.linalg.norm(xy-uvz[a,:2],axis=1))]
            chord=v[[a,b]]
            pixels=uvz[[a,b],:2]
            names_at=[names[owners[j]-1] for j in (a,b)]
        else:
            # Curved silhouettes can fall between mesh vertices. Intersect two
            # visible extremal pixel rays using the camera-space depth buffer.
            ys,xs=np.nonzero(obj)
            a=xs.argmin()
            b=np.argmax((xs-xs[a])**2+(ys-ys[a])**2)
            xx,yy=xs[[a,b]],ys[[a,b]]
            pixels=np.column_stack([xx,yy])
            z=d[yy,xx]
            factor=z/cam["intrinsics"][0][0] if cam["intrinsics"] else np.full(2,2*cam["parallel_half_height"]/n)
            xyz=np.column_stack([(pixels-(n-1)/2)*factor[:,None],z])
            mat=np.asarray(cam["world_to_camera"])
            chord=(xyz-mat[:3,3])@mat[:3,:3]
            names_at=[names[fid-1] for fid in labels[yy,xx]]
        evidence.update(feature_id="surface_chord",endpoint_feature_ids=names_at,
                        endpoints_px=pixels.tolist(),endpoints_world_mm=chord.tolist(),
                        value=float(np.linalg.norm(chord[1]-chord[0])),units="mm")
    obs=[]
    for fid,name in enumerate(names,1):
        visible=labels==fid
        denom=int(coverage[fid].sum())
        # A deterministic point on a tessellated face, stable across views.
        point=v[t[np.flatnonzero(ids==fid)[0]]].mean(axis=0)
        u,y,z=project(point[None,:],cam)[0]
        xpix,ypix=int(round(u)),int(round(y))
        seen=0<=xpix<n and 0<=ypix<n and visible[ypix,xpix] and abs(d[ypix,xpix]-z)<1.
        obs.append(dict(feature_id=name,index=fid,visible_pixels=int(visible.sum()),projected_pixels=denom,
                        visibility_fraction=float(visible.sum()/denom) if denom else None,keypoint_world_mm=point.tolist(),
                        keypoint_px=[u,y],keypoint_visible=bool(seen)))
    depth=np.where(np.isfinite(d),d,0)
    if depth.max()>6553.5: raise ValueError("Depth overflows PNG encoding")
    meta=dict(camera=cam,object_pose=np.eye(4).tolist(),calibration=evidence,features=obs,
              visible_feature_ids=[f["feature_id"] for f in obs if f["visible_pixels"]],
              occluded_feature_ids=[f["feature_id"] for f in obs if not f["visible_pixels"]],
              quality=dict(object_fraction=float(obj.mean()),renderer=backend,framebuffer_alignment=alignment,mild_noise=bool(i%2)),rendering_seed=seed)
    return rgb,obj.astype(np.uint8)*255,labels.astype(np.uint8),np.rint(depth*10).astype(np.uint16),paper.astype(np.uint8)*255,meta

