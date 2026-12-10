"""Original-resolution silhouette and edge measurements in a local face frame."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
from ml.inference.calibration import homography


def outline(rgb, mask, paper):
    """Choose a foreground component by agreement with the full-frame neural mask."""
    image = rgb.astype(np.float32)
    if paper is None:
        background = np.median(np.concatenate((image[:, :2], image[:, -2:]), axis=1), axis=1, keepdims=True)
        allowed = np.ones(mask.shape, bool)
    else:
        region = cv2.fillConvexPoly(np.zeros(mask.shape, np.uint8), np.int32(np.round(paper)), 1)
        allowed = cv2.erode(region, np.ones((5, 5), np.uint8)).astype(bool)
        if not allowed.any():
            return None
        background = np.median(image[allowed], axis=0)
    delta = np.linalg.norm(image-background, axis=2)
    best=.45
    binary=None
    for threshold in (28,16,8,42):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8((delta>threshold)&allowed))
        if n<2: continue
        overlap = np.bincount(labels[mask], minlength=n)[1:]
        iou = overlap / np.maximum(1, stats[1:, 4]+mask.sum()-overlap)
        label = iou.argmax()+1
        if iou.max()>best:
            best=iou.max()
            binary=np.uint8(labels==label)
    if binary is None and paper is None and mask.any():
        # Neural-mask-guided GrabCut refinement for cluttered/patterned backgrounds
        h_m, w_m = mask.shape
        gw, gh = min(w_m, 256), min(h_m, 256)
        small_rgb = cv2.resize(rgb, (gw, gh), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(mask.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST)
        gc_mask = np.full((gh, gw), cv2.GC_PR_BGD, np.uint8)
        gc_mask[small_mask > 0] = cv2.GC_PR_FGD
        fg_core = cv2.erode(small_mask, np.ones((5, 5), np.uint8))
        bg_core = cv2.dilate(small_mask, np.ones((15, 15), np.uint8)) == 0
        gc_mask[fg_core > 0] = cv2.GC_FGD
        gc_mask[bg_core] = cv2.GC_BGD
        if np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) and np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)):
            try:
                bg_m = np.zeros((1, 65), np.float64)
                fg_m = np.zeros((1, 65), np.float64)
                cv2.grabCut(small_rgb, gc_mask, None, bg_m, fg_m, 2, cv2.GC_INIT_WITH_MASK)
                fg_small = np.uint8((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
                fg_full = cv2.resize(fg_small, (w_m, h_m), interpolation=cv2.INTER_NEAREST) > 0
                inter = int((fg_full & mask).sum())
                union = int((fg_full | mask).sum())
                if union > 0 and (inter / union) > 0.45:
                    binary = np.uint8(fg_full)
            except cv2.error:
                pass
    if binary is None:
        return None
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
    boundary = contours[outer]
    x,y,w,h = cv2.boundingRect(boundary)
    if min(w,h)<12 or x*y==0 or x+w>=mask.shape[1] or y+h>=mask.shape[0]:
        return None
    return boundary, [c for i,c in enumerate(contours) if hierarchy[0,i,3]==outer and cv2.contourArea(c)>=8]


def ellipse(contour):
    if len(contour)<5:
        return None
    (x,y),(a,b),angle = cv2.fitEllipse(contour)
    if min(a,b)<2:
        return None
    theta = np.deg2rad(angle)
    axes = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    center = np.array([x,y])
    matrix = axes @ np.diag([max(a,b)/a,max(a,b)/b])
    xy = (contour[:,0]-center) @ matrix
    error = np.median(abs(np.linalg.norm(xy,axis=1)/(max(a,b)/2)-1))
    return center, matrix, max(a,b), min(a,b)/max(a,b), error


def radial(xy):
    angles = np.mod(np.arctan2(xy[:,1],xy[:,0]),2*np.pi)
    order = angles.argsort()
    return np.interp(np.arange(1440)*2*np.pi/1440, angles[order], np.linalg.norm(xy,axis=1)[order], period=2*np.pi)


def teeth(profile):
    signal = gaussian_filter1d(profile,2,mode="wrap")-gaussian_filter1d(profile,38,mode="wrap")
    spectrum = abs(np.fft.rfft(signal))**2
    count = 12+int(np.argmax(spectrum[12:101]))
    period = len(signal)/count
    peaks,_ = find_peaks(np.tile(signal,3),distance=.65*period,prominence=max(.9,np.ptp(signal)*.18))
    peaks = peaks[(peaks>=len(signal)) & (peaks<2*len(signal))]
    agreement = np.corrcoef(signal,np.roll(signal,round(period)))[0,1] if signal.std()>.4 else 0.
    if len(peaks)==count and agreement>.62 and spectrum[count]>.28*sum(spectrum[12:101]):
        return count


def keyed_bore(points, outer_diameter):
    """Fit the circular arc, then the back wall and opposing edges of a notch."""
    arc=points
    for _ in range(5):
        x,y=arc.T
        cx,cy,_=np.linalg.lstsq(np.column_stack((2*x,2*y,np.ones(len(x)))),x*x+y*y,rcond=None)[0]
        center=np.array([cx,cy])
        local=points-center
        radii=np.linalg.norm(local,axis=1)
        radius=np.median(radii)
        arc=points[abs(radii-radius)<max(1.5,.045*radius)]
        if len(arc)<.40*len(points):
            return None
    if len(arc)<.60*len(points) or radius<8 or np.linalg.norm(center)>.045*outer_diameter:
        return None
    excess=local[radii>radius+max(1.4,.045*radius)]
    if len(excess)<5:
        return None
    axis=excess.mean(axis=0)
    axis/=max(np.linalg.norm(axis),1e-9)
    if np.min(excess@axis)<.82*radius:
        return None
    far=excess[excess@axis>np.max(excess@axis)-max(2.,.065*radius)]
    if len(far)<4:
        return None
    tangent=cv2.fitLine(far.astype(np.float32),cv2.DIST_HUBER,0,.01,.01).ravel()[:2]
    if abs(tangent@axis)>.32:
        return None
    normal=tangent[::-1]*[-1,1]
    normal*=np.sign(normal@axis)
    depth=np.median(far@normal)-radius
    crown=excess[(excess@normal)>radius+.45*depth]@tangent
    if len(crown)<4:
        return None
    left,right=np.percentile(crown,[5,95])
    width=right-left
    if depth<1.3 or width<3 or width>.9*radius or abs(left+right)>.45*width:
        return None
    return dict(bore_diameter=float(2*radius/outer_diameter),
                keyway_depth=float(depth/outer_diameter),keyway_width=float(width/outer_diameter))


def extract(rgb, mask, category, subtype, evidence, semantic=None):
    if category in ("plate_with_holes","bracket") and evidence.get("face_on_paper_plane"):
        density=min(4.,max(rgb.shape[:2])/297)
        transform=np.diag([density,density,1.])@homography(evidence["corners_px"])
        size=(int(210*density)+1,int(297*density)+1)
        face=cv2.warpPerspective(rgb,transform,size)
        region=cv2.warpPerspective(mask.astype(np.uint8),transform,size,flags=cv2.INTER_NEAREST)
        result=extract(face,region.astype(bool),category,subtype,{})
        if result["anchor"] and result["ratios"].get("hole_diameter"):
            result["details"]["planar_length_mm"]=result["pixels"]/density
        return result
    found = outline(rgb, mask, evidence.get("corners_px"))
    result = dict(anchor=None, pixels=None, ratios={}, counts={}, details={})
    if found is None:
        return result
    outer, holes = found
    rect = cv2.minAreaRect(outer)
    length,width = sorted(rect[1], reverse=True)
    if width<2: return result
    xy = outer[:,0].astype(float)
    if category=="bracket" and subtype=="gusseted" and semantic is not None:
        from ml.datasets.loader import SEMANTICS
        gussets=cv2.findContours(np.uint8(semantic==SEMANTICS.index("gusset")),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        edges=cv2.dilate(cv2.Canny(gray,30,80),np.ones((5,5),np.uint8))
        for c in sorted(gussets,key=cv2.contourArea,reverse=True)[:1]:
            tri=cv2.approxPolyDP(c,.05*cv2.arcLength(c,True),True)[:,0]
            if len(tri)!=3 or cv2.contourArea(c)<40: continue
            border=cv2.polylines(np.zeros(mask.shape,np.uint8),[tri],True,1,1)
            if np.mean(edges[border>0]>0)<.7: continue
            sides=np.roll(tri,-1,axis=0)-tri
            sizes=np.linalg.norm(sides,axis=1)
            if abs(sum(sorted(sizes)[:2][i]**2 for i in range(2))/max(sizes)**2-1)<.10:
                result["details"]["rib_triangle_px"]=tri.tolist()
                result["details"]["rib_legs_to_span"]=(np.sort(sizes)[:2]/length).tolist()
    if category=="stepped_shaft":
        if length<1.25*width:
            return result
        box = cv2.boxPoints(rect)
        sides = np.diff(box,axis=0)
        axis = sides[np.argmax(np.linalg.norm(sides,axis=1))]/length
        coords = (xy-xy.mean(0)) @ np.stack((axis,axis[::-1]*[-1,1])).T
        bins = np.int32(np.rint(coords[:,0]-coords[:,0].min()))
        high = np.full(bins.max()+1,-np.inf)
        low = -high.copy()
        np.maximum.at(high,bins,coords[:,1])
        np.minimum.at(low,bins,coords[:,1])
        ok = np.isfinite(high-low)
        axial=np.arange(len(high))
        if ok.mean()<.85:
            return result
        high,low=(median_filter(np.interp(axial,axial[ok],side[ok]),5) for side in (high,low))
        profile=high-low
        jumps,_ = find_peaks(abs(np.gradient(profile)),distance=max(5,int(length*.055)),prominence=max(1,width*.055))
        jumps=[i for i in jumps if .03*length<i<.97*length]
        notch=None
        for left,right in zip(jumps,jumps[1:]):
            if right-left<3 or right-left>.16*length or left<5 or right+5>=len(profile): continue
            shoulders=np.median(profile[left-5:left-1]),np.median(profile[right+2:right+6])
            depth=np.mean(shoulders)-np.median(profile[left+1:right])
            if abs(shoulders[0]-shoulders[1])<.045*width and depth>.055*width and subtype in ("grooved","keyway"):
                notch=(left,right,depth)
                jumps=[i for i in jumps if i not in (left,right)]
                profile[left:right+1]=np.mean(shoulders)
                break
        bounds = [0,*jumps,len(profile)]
        interiors=[slice(a+max(1,(b-a)//8),b-max(1,(b-a)//8)) for a,b in zip(bounds,bounds[1:])]
        stages=[profile[s] for s in interiors]
        if 2<=len(stages)<=8 and all(len(s)>3 and np.std(s)<width*.045 for s in stages):
            midline=(high+low)/2
            if notch:
                left,right,_=notch
                midline[left:right+1]=np.median(np.r_[midline[left-4:left],midline[right+1:right+5]])
            x=np.concatenate([axial[s] for s in interiors])
            y=np.concatenate([midline[s] for s in interiors])
            vx,vy,x0,y0=cv2.fitLine(np.float32(np.c_[x,y]),cv2.DIST_HUBER,0,.01,.01).ravel()
            if abs(vx)<.99:
                return result
            offset=midline-(y0+(axial-x0)*vy/vx)
            if max(abs(np.median(offset[s])) for s in interiors)>max(1.2,.033*width):
                return result
            spans=np.diff(bounds).astype(float)
            if len(spans)>1:
                spans[[0,-1]]-=.5
            projection=np.hypot(1,vy/vx)
            result.update(anchor="total_length",pixels=length*projection)
            result["counts"]["stage_count"]=len(stages)
            result["details"]["stage_profile"]=[[float(span/spans.sum()),float(np.median(s)/(length*projection**2))]
                                                 for span,s in zip(spans,stages)]
            if notch and (notch[1]<bounds[1] or notch[0]>bounds[-2]):
                left,right,depth=notch
                if left>bounds[-2]:
                    left,right=len(profile)-right,len(profile)-left
                    result["details"]["stage_profile"].reverse()
                result["details"]["first_stage_identified"]=True
                if subtype=="grooved":
                    result["ratios"].update(groove_z=left/length,groove_width=(right-left)/length,groove_depth=depth/(2*length))
                else:
                    result["ratios"].update(keyway_z=left/length,keyway_length=(right-left)/length,keyway_depth=depth/length)
        return result
    if category in ("bracket","plate_with_holes") and subtype!="circular":
        fill=cv2.contourArea(outer)/(length*width)
        polygon=bracket_side(subtype,outer,fill) if category=="bracket" else None
        if polygon is not None:
            sides=np.linalg.norm(polygon-np.roll(polygon,-1,axis=0),axis=1)
            short=np.sort(sides)[:2]
            if short[1]<.32*width and short[1]<1.25*short[0]:
                spans=np.sort(sides)[-2:]
                result["details"]["side_spans_px"]=spans.tolist()
                result["details"]["wall_caps_px"]=short.tolist()
                return result
        if fill<.89:
            return result
        result.update(anchor="length",pixels=length)
        if category=="plate_with_holes" and not holes and width/length<.22 and fill>.96:
            result["details"]["edge_thickness_to_span"]=width/length
        circles=[e for c in holes if (e:=ellipse(c)) and e[3]>.89 and e[4]<.08]
        if circles:
            result["ratios"].update(width=width/length,hole_diameter=float(np.median([e[2] for e in circles]))/length)
            result["counts"]["hole_count"]=len(circles)
            # Preserve canonical handedness: centres need an independently identified CAD orientation.
            result["details"]["hole_centers_px"]=[e[0].tolist() for e in circles]
            sides=np.diff(cv2.boxPoints(rect),axis=0)
            axis=sides[np.argmax(np.linalg.norm(sides,axis=1))]/length
            uv=(np.array([e[0] for e in circles])-rect[0])@np.stack([axis,axis[::-1]*[-1,1]]).T/length
            result["details"]["face_hole_centers"]=uv.tolist()
        for c in holes:
            _,(a,b),_=cv2.minAreaRect(c)
            sl,sw=sorted((a,b),reverse=True)
            if sw>3 and sl>1.7*sw and abs(cv2.contourArea(c)/(sw*(sl-sw)+np.pi*(sw/2)**2)-1)<.09:
                result["ratios"].update(slot_length=sl/length,slot_width=sw/length)
        return result
    if category in ("flange","spur_gear") and subtype in ("hubbed","raised_face") and width/length<.6:
        sides=np.diff(cv2.boxPoints(rect),axis=0)
        axis=sides[np.argmax(np.linalg.norm(sides,axis=1))]/length
        z_axis=axis[::-1]*[-1,1]
        z=xy@z_axis
        bins=np.int32(np.rint(z-z.min()))
        spans=np.array([np.ptp(xy[bins==i]@axis) if np.sum(bins==i)>=2 else 0 for i in range(bins.max()+1)])
        wide=spans>.92*length
        narrow=(spans>.15*length)&(spans<.87*length)
        if min(wide.sum(),narrow.sum())>=3 and (wide|narrow).mean()>.85 and np.std(spans[narrow])<.035*length:
            idx=np.flatnonzero(wide)
            if idx[-1]-idx[0]<=wide.sum()+2 and (idx[0]<=2 or idx[-1]>=len(spans)-3):
                result.update(anchor="outer_diameter",pixels=length)
                prefix="hub" if subtype=="hubbed" else "raised_face"
                axial="thickness" if category=="flange" else "face_width"
                extra=prefix+("_length" if category=="spur_gear" else "_height")
                result["ratios"].update({axial:float(wide.sum()/length),extra:float(narrow.sum()/length),
                                         prefix+"_diameter":float(np.median(spans[narrow])/length)})
                return result
    if category in ("bearing","flange","spur_gear") and subtype not in ("hubbed","raised_face"):
        if cv2.contourArea(outer)>.95*width*length and .035<width/length<.52:
            result.update(anchor="outer_diameter",pixels=length)
            axial={"bearing":"width","flange":"thickness","spur_gear":"face_width"}[category]
            result["ratios"][axial]=width/length
            return result
    fit=ellipse(outer)
    if fit is None or fit[3]<.55 or fit[4]>.12:
        return result
    center,matrix,diameter,aspect,_=fit
    profile=radial((xy-center)@matrix)
    if category=="spur_gear":
        diameter=2*np.percentile(profile,97)
        count=teeth(profile)
        if count:
            result["counts"]["tooth_count"]=count
            result["details"]["root_to_outer"]=float(2*np.percentile(profile,4)/diameter)
    elif fit[4]>.045:
        return result
    result.update(anchor="length" if category=="plate_with_holes" else "outer_diameter",pixels=float(diameter))
    bolt=[]
    for contour in holes:
        points=(contour[:,0]-center)@matrix
        if category=="spur_gear" and aspect>.84 and np.linalg.norm(points.mean(0))<.06*diameter:
            notch=keyed_bore(points,diameter)
            if notch:
                result["ratios"].update(notch)
                result["details"]["keyway_observed"]=True
                continue
        inner=ellipse(points.astype(np.float32)[:,None,:])
        if inner is None or inner[3]<.76 or inner[4]>.09:
            continue
        offset,size=inner[0],inner[2]/diameter
        radius=np.linalg.norm(offset)/diameter
        if radius<.055 and category!="plate_with_holes":
            name="inner_diameter" if category=="bearing" else "bore_diameter"
            result["ratios"][name]=size
        elif radius>.12 and size<.28:
            bolt.append((offset,size))
    if len(bolt)>=2:
        centers=np.array([p for p,_ in bolt])
        radii=np.linalg.norm(centers,axis=1)
        angles=np.sort(np.arctan2(centers[:,1],centers[:,0]))
        gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
        regular=np.std(gaps)<.15*np.mean(gaps) and np.std(radii)<.08*np.mean(radii)
        if category=="flange" and len(bolt)>=3 and aspect>.92 and not regular:
            result["details"]["irregular_bolt_pattern"]=True
        if regular and category in ("flange","spur_gear") or category=="plate_with_holes":
            result["counts"]["hole_count"]=len(bolt)
            result["ratios"]["hole_diameter"]=float(np.median([s for _,s in bolt]))
            if regular and category!="plate_with_holes":
                key="pitch_circle_diameter" if category=="flange" else "web_pitch_circle_diameter"
                result["ratios"][key]=float(2*np.mean(radii)/diameter)
                result["details"]["angular_spacing_degrees"]=np.rad2deg(gaps).tolist()
    # Internal circular edges may be material boundaries rather than holes.
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    x,y,w,h=cv2.boundingRect(outer)
    edges=cv2.Canny(gray[y:y+h,x:x+w],35,85)
    rings=[]
    balls=[]
    for c in cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]:
        if len(c)<12: continue
        p=(c[:,0]+[x,y]-center)@matrix
        e=ellipse(p.astype(np.float32)[:,None,:])
        if not e or e[3]<.87 or e[4]>.045 or cv2.contourArea(c)<.78*np.pi*(e[2]/2)**2: continue
        d=e[2]/diameter
        off=np.linalg.norm(e[0])/diameter
        if off<.035 and .12<d<.94 and all(abs(d-v)>.025 for v in rings): rings.append(d)
        if category=="bearing" and .23<off<.46 and .045<d<.20 and all(np.linalg.norm(e[0]-v[0])>e[2]*.5 for v in balls):
            balls.append((e[0],d))
    bore=result["ratios"].get("bore_diameter",result["ratios"].get("inner_diameter",0))
    rings=sorted(d for d in rings if d>bore+.04)
    if bore and len(rings)==1 and subtype in ("hubbed","raised_face"):
        result["ratios"]["hub_diameter" if subtype=="hubbed" else "raised_face_diameter"]=rings[0]
    if bore and category=="bearing" and len(rings)==2:
        result["ratios"].update(inner_ring_od=rings[0],outer_ring_id=rings[1])
    if subtype=="open" and len(balls)>=3:
        pos=np.array([v[0] for v in balls])
        angles=np.sort(np.arctan2(pos[:,1],pos[:,0]))
        gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
        if np.std(gaps)<.12*np.mean(gaps) and np.std(np.linalg.norm(pos,axis=1))<.02*diameter:
            result["counts"]["rolling_element_count"]=len(balls)
            result["ratios"].update(rolling_element_diameter=float(np.median([d for _,d in balls])),
                pitch_diameter=float(2*np.mean(np.linalg.norm(pos,axis=1))/diameter))
    if category=="bearing" and subtype=="open" and semantic is not None and aspect>.86 and "rolling_element_count" not in result["counts"]:
        from ml.datasets.loader import SEMANTICS
        ball_mask=np.uint8(semantic==SEMANTICS.index("ball"))
        islands=cv2.findContours(ball_mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        visible=[]
        for c in islands:
            e=ellipse(c)
            if not e or e[3]<.58 or not .04<e[2]/diameter<.24: continue
            pts=c[:,0]-[x,y]
            inside=(pts>=0).all(1)&(pts<[w,h]).all(1)
            pts=pts[inside]
            if len(pts)<6: continue
            region=cv2.boundingRect(c)
            bx,by,bw,bh=region
            if np.ptp(gray[by:by+bh,bx:bx+bw])<24: continue
            visible.append((e[0]-center)@matrix)
        if len(visible)>=3:
            pos=np.array(visible)
            radii=np.linalg.norm(pos,axis=1)
            a=np.sort(np.arctan2(pos[:,1],pos[:,0]))
            gaps=np.diff(np.r_[a,a[0]+2*np.pi])
            if np.std(gaps)<.12*np.mean(gaps) and .22<np.mean(radii)/diameter<.46 and np.std(radii)<.025*diameter:
                result["counts"]["rolling_element_count"]=len(pos)
                result["ratios"]["pitch_diameter"]=float(2*np.mean(radii)/diameter)
    result["details"]["face_aspect"]=float(aspect)
    result["details"]["major_axis"]=matrix[:,np.argmin(np.linalg.norm(matrix,axis=0))].tolist()
    result["details"]["transverse_extent_px"]=float(np.ptp(xy@result["details"]["major_axis"]))
    return result


def bracket_side(subtype, contour, fill):
    if subtype!="L" or fill>.65: return None
    corners=cv2.approxPolyDP(contour,.012*cv2.arcLength(contour,True),True)[:,0].astype(float)
    if len(corners)!=6: return None
    xy=contour[:,0]
    starts=np.argmin(np.linalg.norm(xy[:,None,:]-corners[None,:,:],axis=2),axis=0)
    lines=[]
    for start,end in zip(starts,np.roll(starts,-1)):
        segment=xy[start:end] if end>start else np.concatenate((xy[start:],xy[:end]))
        trim=len(segment)//6
        segment=segment[trim:len(segment)-trim]
        if len(segment)<3: return None
        vx,vy,x,y=cv2.fitLine(segment.astype(np.float32),cv2.DIST_HUBER,0,.01,.01).ravel()
        normal=np.array([-vy,vx])
        if np.median(abs((segment-[x,y])@normal))>1.: return None
        lines.append((normal,normal@[x,y]))
    fitted=[]
    for (a,x),(b,y) in zip(lines[-1:]+lines[:-1],lines):
        pair=np.array([a,b])
        # Check whether the view supports the existing L recipe.
        if abs(a@b)>.18: return None
        fitted.append(np.linalg.solve(pair,[x,y]))
    return np.asarray(fitted)
