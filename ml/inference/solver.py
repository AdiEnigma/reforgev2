"""Bounded fusion in the Phase 2 parameter vocabulary."""
from collections import defaultdict
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from ml.inference.analytical import extract
from ml.inference.calibration import affine_diameter, scale_evidence
from ml.inference.recipe_adapter import recipe_estimates, recipe_from_parameters, InsufficientEvidence
from ml.models.parameter_registry import CLASSES, RATIO_NAMES, DEPENDENCY
from ml.datasets.loader import SEMANTICS


def consensus(samples):
    values=np.asarray([x for x,_ in samples])
    center=np.median(values)
    tolerance=max(.015,.08*abs(center),3*1.4826*np.median(abs(values-center)))
    return [(v,w) for v,w in samples if abs(v-center)<=tolerance]


def fuse_scale(scales):
    priority={"manual_named_dimension":0,"a4_pose_elevated":0,"a4_coplanar_endpoints":0,
              "a4_confirmed_face":0,"manual_surface_chord":1,"a4_oblique_affine":2}
    available=[s for s in scales if s["scale_mm"] is not None]
    if not available:
        return None,None
    rank=min(priority[s["method"]] for s in available)
    candidates=[s for s in available if priority[s["method"]]==rank]
    center=float(np.median([s["scale_mm"] for s in candidates]))
    kept=[s for s in candidates if abs(s["scale_mm"]/center-1)<=.15]
    if len(kept)<=len(candidates)/2 or max(s["scale_mm"] for s in kept)>1.25*min(s["scale_mm"] for s in kept):
        for s in available: s["used_for_scale"]=False
        return None,"Conflicting scale references; physical dimensions withheld."
    for s in available:
        s["used_for_scale"]=s in kept
    return float(np.median([s["scale_mm"] for s in kept])),None


def optimize(prior, observations, anchor, counts, category, scores):
    keys=list(prior)
    idx={k:i for i,k in enumerate(keys)}
    lower=np.array([-1. if k.startswith("hole_centers") else 1e-6 for k in keys])
    initial=np.clip([prior[k] for k in keys],lower,1.75)
    sigma=np.array([max(.025,abs(v)*.12)/max(.25,scores.get(k,.5))**.5 for k,v in zip(keys,initial)])
    def residual(x):
        values=list((x-initial)/sigma)
        # The registry divides dimensions by max(X,Y,Z). Independent face
        # ratios cannot resolve that normalization and otherwise drift together.
        if category=="bearing" and {"outer_diameter","width"}<=idx.keys():
            values.append((max(x[idx["outer_diameter"]],x[idx["width"]])-1)/.006)
        if category in ("bracket","plate_with_holes"):
            extents=("length","width","height" if category=="bracket" else "thickness")
            if all(k in idx for k in extents):
                values.append((max(x[idx[k]] for k in extents)-1)/.006)
        if category=="stepped_shaft" and "total_length" in idx and any(k.startswith("stage_diameters[") for k in idx):
            span=max(x[i] for k,i in idx.items() if k=="total_length" or k.startswith("stage_diameters["))
            values.append((span-1)/.008)
        for k,samples in observations.items():
            for ratio,weight in samples:
                values.append((x[idx[k]]-ratio*x[idx[anchor]])*weight**.5/max(.008,.035*ratio))
        def clearance(inner,outer):
            if inner in idx and outer in idx:
                values.append(max(0.,x[idx[inner]]+.001-x[idx[outer]])/.008)
        if category=="bearing":
            for a,b in zip(("inner_diameter","inner_ring_od","pitch_diameter","outer_ring_id"),
                           ("inner_ring_od","pitch_diameter","outer_ring_id","outer_diameter")): clearance(a,b)
        if category in ("flange","spur_gear"):
            clearance("bore_diameter","outer_diameter")
        if category=="flange" and all(k in idx for k in ("bore_diameter","pitch_circle_diameter","hole_diameter","outer_diameter")):
            bore,pitch,hole,od=(x[idx[k]] for k in ("bore_diameter","pitch_circle_diameter","hole_diameter","outer_diameter"))
            values.extend([max(0.,bore+hole-pitch+.002)/.01,max(0.,pitch+hole-od+.002)/.01])
        if category=="stepped_shaft":
            stages=[idx.get(f"stage_lengths[{i}]") for i in range(counts.get("stage_count",0))]
            if stages and None not in stages and "total_length" in idx:
                values.append((sum(x[stages])-x[idx["total_length"]])/.01)
        return values
    fit=least_squares(residual,initial,bounds=(lower,1.75),loss="soft_l1",max_nfev=45)
    if not fit.success: raise ValueError("Bounded solver did not converge")
    return dict(zip(keys,map(float,fit.x)))


def check_refinement(before, after, observations, anchor, category, subtype, counts, gear_angle, strict):
    for name,samples in observations.items():
        reliable=[ratio for ratio,weight in samples if weight>=.65]
        if not reliable:
            continue
        target=float(np.median(reliable))
        old=before[name]/before[anchor]
        new=after[name]/after[anchor]
        # Subpixel contour noise and cross-view spread set the tolerance.
        tolerance=max(.003,1.4826*float(np.median(np.abs(np.asarray(reliable)-target))))
        if abs(new-target)>abs(old-target)+tolerance:
            raise ValueError(f"Refinement rejected: worsens reliable {name} observation")
    if category=="bearing" and subtype=="shielded":
        subtype="exterior_only"
    try:
        recipe_from_parameters(category,subtype,{k:v*100 for k,v in after.items()},counts,
                               {"pressure_angle":gear_angle},approximate_gear=not strict)
    except InsufficientEvidence as exc:
        raise ValueError(f"Refinement rejected: {exc}") from exc


def refine(base, views, mode, gear_angle=None, strict=False):
    cat=base["predicted_category"]
    if base["unknown_rejected"]:
        return dict(base,solver_mode=mode,unresolved_features=["component category"],
                    reconstruction_diagnostics=["Component category was rejected by the classifier."])
    sub=base["predicted_subtype"]
    ci=CLASSES.index(cat)
    ratios=dict(base["ratio_parameters"])
    counts=dict(base["discrete_parameters"])
    scores={e["parameter"]:e["confidence"] for e in base["estimates"] if e["units"]=="1"}
    measurements=defaultdict(list)
    votes=defaultdict(lambda:defaultdict(float))
    observations=[]
    scales=[]
    anchor=None
    for i,v in enumerate(views):
        if v["category"].argmax()!=ci and not (ci in (1,5) and {1,5}==set(np.argsort(v["category"])[-2:]) and abs(v["category"][1]-v["category"][5])<.22): continue
        cache=v.setdefault("analytical_cache",{})
        if (cat,sub) not in cache:
            cache[cat,sub]=extract(v["rgb"],v["object_mask"],cat,sub,v["evidence"],v.get("semantic_mask"))
        obs=cache[cat,sub]
        if obs["details"].get("side_spans_px") and {"height","length"}<=ratios.keys():
            a,b=obs["details"]["side_spans_px"]
            target=ratios["height"]/ratios["length"]
            candidates=np.array([a/b,b/a])
            errors=abs(candidates-target)
            if min(errors)<.20 and max(errors)>min(errors)+.10:
                height,length=(a,b) if errors[0]<errors[1] else (b,a)
                obs=dict(obs,anchor="length",pixels=length,
                         ratios=dict(height=height/length,thickness=float(np.mean(obs["details"]["wall_caps_px"]))/length))
        observations.append(dict(view=i,**obs))
        weight=float(v["category"][ci])
        if obs["anchor"] in ratios:
            anchor=obs["anchor"]
            local=dict(obs["ratios"])
            edge=obs["details"].get("edge_thickness_to_span")
            if edge and "thickness" in ratios and "width" in ratios:
                candidates=np.sort([edge,edge*ratios["width"]/ratios[anchor]])
                target=ratios["thickness"]/ratios[anchor]
                errors=abs(candidates-target)
                if min(errors)<.025 and max(errors)>2*min(errors)+.01:
                    local["thickness"]=float(candidates[errors.argmin()])
            legs=obs["details"].get("rib_legs_to_span")
            if legs and obs.get("anchor")=="length" and "rib_height" in ratios and "rib_length" in ratios:
                target=np.array([ratios["rib_length"],ratios["rib_height"]])/ratios[anchor]
                order=min((legs,legs[::-1]),key=lambda v:np.linalg.norm(v-target))
                if np.linalg.norm(order-target)<.10:
                    local.update(rib_length=order[0],rib_height=order[1])
            centers=obs["details"].get("face_hole_centers",[])
            known=[[ratios.get(f"hole_centers[{j}].{a}") for a in "xy"] for j in range(len(centers))]
            if centers and len(centers)==counts.get("hole_count") and all(None not in pair for pair in known):
                best=np.inf
                for signs in ((1,1),(1,-1),(-1,1),(-1,-1)):
                    points=np.array(centers)*signs
                    distances=np.linalg.norm(np.asarray(known)[:,None,:]-points[None,:,:]*ratios[anchor],axis=2)
                    row,col=linear_sum_assignment(distances)
                    cost=distances[row,col].max()
                    if cost<min(best,.085):
                        best=cost
                        for j,pt in enumerate(points[col]):
                            local.update({f"hole_centers[{j}].{a}":float(n) for a,n in zip("xy",pt)})
            stages=obs["details"].get("stage_profile",[])
            if stages:
                def error(seq):
                    return sum((ratios.get(f"stage_diameters[{j}]",0)-d*ratios[anchor])**2 for j,(_,d) in enumerate(seq))
                reverse=stages[::-1]
                first=obs["details"].get("first_stage_identified")
                expected={"two_stage":2,"three_stage":3}.get(sub,counts.get("stage_count"))
                if len(stages)==expected and (first or abs(error(stages)-error(reverse))>.005):
                    for j,(length,d) in enumerate(stages if first else min((stages,reverse),key=error)):
                        local.update({f"stage_lengths[{j}]":length,f"stage_diameters[{j}]":d})
            for k,val in local.items():
                dep=DEPENDENCY.get(k)
                visibility=float(v["visibility"][SEMANTICS.index(dep)]) if dep else 1.
                measurements[k].append((float(val),weight*(.6+.4*visibility)))
            for k,n in obs["counts"].items():
                votes[k][n]+=weight
    accepted_votes=set()
    for k,candidates in votes.items():
        if k=="hole_count" and cat in ("bracket","plate_with_holes","spur_gear") and max(candidates)<counts.get(k,0) and max(candidates.values())<=1:
            continue
        if k in counts: candidates[counts[k]]+=.4*scores.get(k,.5)
        ranked=sorted(candidates,key=candidates.get,reverse=True)
        if len(ranked)==1 or candidates[ranked[0]]>1.2*candidates[ranked[1]]:
            counts[k]=ranked[0]
            if any(o["counts"].get(k)==counts[k] for o in observations):
                accepted_votes.add(k)
            scores[k]=min(.98,candidates[ranked[0]]/max(1.,sum(candidates.values())))
    measurements={k:consensus(vals) for k,vals in measurements.items()}
    analytic_keyway=any(o["details"].get("keyway_observed") for o in observations)
    if cat=="spur_gear" and analytic_keyway and sub=="standard":
        sub="keyway"
    if cat=="spur_gear" and votes.get("hole_count") and sub=="standard":
        sub="webbed"
    warnings=[s for s in base["warnings"] if s.startswith("View categories")]
    if anchor:
        for k,vals in measurements.items(): ratios[k]=ratios[anchor]*float(np.median([v for v,_ in vals]))
    for k in list(ratios):
        if "[" in k and int(k.split("[")[1].split("]")[0])>=counts.get("hole_count" if k.startswith("hole_centers") else "stage_count",0):
            del ratios[k]
            measurements.pop(k,None)
    if cat=="stepped_shaft":
        stages=[f"stage_lengths[{i}]" for i in range(counts.get("stage_count",0))]
        if stages and "total_length" in ratios and all(k in ratios for k in stages):
            stage_sum=sum(ratios[k] for k in stages)
            if abs(stage_sum/ratios["total_length"]-1)<.20:
                for k in stages:
                    ratios[k]*=ratios["total_length"]/stage_sum
        diameters=[f"stage_diameters[{i}]" for i in range(counts.get("stage_count",0))]
        if anchor=="total_length" and diameters and all(k in measurements for k in diameters):
            extent=max(ratios[k] for k in [anchor,*diameters])
            ratios={k:v/extent for k,v in ratios.items()}
    analytical_ratios=dict(ratios)
    if mode=="optimized" and anchor and measurements:
        try:
            candidate=optimize(ratios,measurements,anchor,counts,cat,scores)
            check_refinement(ratios,candidate,measurements,anchor,cat,sub,counts,gear_angle,strict)
        except ValueError as exc:
            warnings.append(str(exc))
        else:
            ratios=candidate
    for obs in observations:
        v=views[obs["view"]]
        local=dict(ratios,reference_chord_ratio=float(v["ratios"][ci,RATIO_NAMES.index("reference_chord_ratio")]))
        scale=scale_evidence(v["evidence"],local)
        planar=obs["details"].get("planar_length_mm")
        if planar and ratios.get(obs["anchor"]) and scale["scale_mm"] is None:
            scale.update(scale_mm=planar/ratios[obs["anchor"]],feature=obs["anchor"],value_mm=planar,
                         reference_origin="Confirmed face on A4 plane",method="a4_confirmed_face")
            scale.pop("reason",None)
        thickness=ratios.get({"bearing":"width","flange":"thickness","spur_gear":"face_width"}.get(cat))
        diameter=affine_diameter(v["evidence"],obs,(thickness or 0)/max(ratios.get("outer_diameter",1),.001))
        if scale["scale_mm"] is None and diameter and ratios.get("outer_diameter",0)>0:
            scale.update(scale_mm=diameter/ratios["outer_diameter"],feature="outer_diameter",value_mm=diameter,
                         reference_origin="weak-perspective circular diameter parallel to oblique A4 sheet",method="a4_oblique_affine")
            scale.pop("reason",None)
        scales.append(dict(view=obs["view"],**scale))
    scale,scale_warning=fuse_scale(scales)
    if scale_warning: warnings.append(scale_warning)
    physical={k:scale*v for k,v in ratios.items()} if scale else {}
    unresolved=[]
    recipe=None
    assumptions=[]
    diagnostics=[]
    status="approximate"
    axial_key={"bearing":"width","flange":"thickness","spur_gear":"face_width"}.get(cat)
    axial_prior_frac={"bearing":0.25,"flange":0.12,"spur_gear":0.15}.get(cat)
    estimated_priors=set()
    if not strict and axial_key and "outer_diameter" in ratios and axial_key not in measurements:
        od_val=ratios["outer_diameter"]
        cur_ax=ratios.get(axial_key)
        if cur_ax is None or cur_ax<=0 or cur_ax>0.75*od_val:
            ratios[axial_key]=od_val*axial_prior_frac
            estimated_priors.add(axial_key)
            assumptions.append(f"Estimated {axial_key} from single-view engineering prior ({axial_prior_frac:.0%} of outer_diameter)")
        if cat=="flange" and sub in ("hubbed","raised_face"):
            h_key="hub_height" if sub=="hubbed" else "raised_face_height"
            if ratios.get(h_key,0)<=0:
                ratios[h_key]=ratios[axial_key]*(0.60 if sub=="hubbed" else 0.15)
                estimated_priors.add(h_key)
                assumptions.append(f"Estimated {h_key} from single-view flange prior")
        if cat=="spur_gear" and sub=="hubbed" and ratios.get("hub_length",0)<=0:
            ratios["hub_length"]=ratios[axial_key]*0.80
            estimated_priors.add("hub_length")
            assumptions.append("Estimated hub_length from single-view gear prior")

    if strict and axial_key and len(views)==1 and axial_key not in measurements:
        unresolved.append(f"Single axial view cannot verify {axial_key}; supply an oblique or side view or disable strict mode")
    elif cat=="flange" and any(o["details"].get("irregular_bolt_pattern") for o in observations) and not votes.get("hole_count"):
        unresolved.append("Bolt layout conflicts with regular flange recipe")
    elif cat=="spur_gear" and (analytic_keyway and sub!="keyway" or
                             sub!="webbed" and votes.get("hole_count")):
        unresolved.append("Observed gear features conflict with the selected CAD subtype (keyway or web holes)")
    elif cat=="spur_gear" and strict and sub=="keyway" and not {"keyway_width","keyway_depth"}<=measurements.keys():
        unresolved.append("Strict gear reconstruction requires measured keyway width and depth. Supply a clear bore-face view.")
    elif cat=="bearing" and (sub!="open" or not votes.get("rolling_element_count")):
        dims=physical or {k:v*100 for k,v in ratios.items()}
        try:
            recipe,_=recipe_from_parameters(cat,"exterior_only",dims,{})
            status="exterior_only"
        except InsufficientEvidence as exc:
            diagnostics.append(f"Bearing exterior: {exc}")
        unresolved.append("Internal bearing assembly")
        ratios={k:v for k,v in ratios.items() if k in ("inner_diameter","outer_diameter","width")}
        physical={k:v for k,v in physical.items() if k in ratios}
        counts={}
    else:
        candidates=[("Image-fused",ratios,counts)]
        if cat=="spur_gear":
            # Try neural estimates only for slots without accepted image evidence.
            hybrid=dict(base["ratio_parameters"],**{k:v for k,v in ratios.items() if k in measurements or k==anchor})
            hybrid_counts=dict(base["discrete_parameters"],**{k:counts[k] for k in accepted_votes})
            if not strict and sub=="keyway":
                for k in ("keyway_width","keyway_depth"):
                    if k not in measurements:
                        hybrid.pop(k,None)
            if (hybrid,hybrid_counts)!=(ratios,counts):
                candidates.append(("Measurement-preserving neural fallback",hybrid,hybrid_counts))
        else:
            candidates.append(("Neural fallback",base["ratio_parameters"],base["discrete_parameters"]))
        for label,candidate,discrete in candidates:
            try:
                recipe,recipe_assump=recipe_from_parameters(cat,sub,{k:v*(scale or 100) for k,v in candidate.items()},discrete,
                                                     {"pressure_angle":gear_angle},approximate_gear=not strict)
                assumptions.extend(recipe_assump)
                if cat=="spur_gear" and sub in ("keyway","webbed"):
                    assumptions.append("Angular indexing of the bore keyway or web holes against the teeth assumed by the CAD convention")
                if cat=="flange" and "hole_count" not in accepted_votes:
                    assumptions.append("Regular bolt circle assumed from the neural recipe parameters")
                if candidate is not ratios:
                    warnings.append(f"{label} selected after recipe validation failed.")
                    ratios,counts=dict(candidate),dict(discrete)
                    physical={k:v*scale for k,v in ratios.items()} if scale else {}
                    if cat!="spur_gear":
                        measurements={}
                break
            except InsufficientEvidence as exc:
                diagnostics.append(f"{label} recipe: {exc}")
    if cat=="bearing" and recipe is None and sub=="open" and votes.get("rolling_element_count"):
        try:
            recipe,_=recipe_from_parameters(cat,"exterior_only",physical or {k:v*100 for k,v in ratios.items()},{})
        except InsufficientEvidence as exc:
            diagnostics.append(f"Bearing exterior: {exc}")
        else:
            status="exterior_only"
            unresolved.append("Observed bearing internals could not form a valid assembly")
    if recipe and not scale: assumptions.append("Relative STEP uses a nominal 100 mm bounding dimension.")
    estimates=[]
    for group,units in ((ratios,"1"),(counts,"1"),(physical,"mm")):
        for k,value in group.items():
            vals=measurements.get(k,[])
            origin="model_predicted"
            provenance="Phase 2B fused prediction"
            if k in estimated_priors:
                origin="estimated"
                provenance="Single-view engineering prior (non-strict mode)"
            elif vals or k in accepted_votes:
                origin="geometrically_derived"
                provenance="Image observations and neural prior" if mode=="optimized" else "Image observations"
            if units=="mm":
                provenance+=" scaled by reference"
                origin="geometrically_derived"
            spread=float(np.std([v for v,_ in vals])*ratios[anchor]) if len(vals)>1 else None
            reference=next((s for s in scales if s.get("used_for_scale") and s.get("feature")==k and s.get("value_mm") is not None and
                            np.isclose(value,s["value_mm"],rtol=1e-7) and units=="mm"),None)
            if reference:
                provenance=reference["reference_origin"]
                origin="user_provided" if provenance=="user_provided" else "geometrically_derived"
            confidence=scores.get(k,.7)
            if vals:
                agreement=1/(1+np.std([v for v,_ in vals])/max(.01,abs(np.median([v for v,_ in vals]))))
                confidence=max(confidence,min(.98,np.mean([w for _,w in vals])*agreement))
            estimates.append(dict(version="1",parameter=k,value=value,units=units,origin=origin,provenance=provenance,
                confidence=float(confidence),uncertainty=spread if units=="1" else None))
    unresolved.extend(k for k in ratios if k!=anchor and k not in measurements)
    unresolved.extend(k for k in counts if not any(o["counts"].get(k)==counts[k] for o in observations))
    complete_eligible=bool(recipe and status!="exterior_only" and not unresolved and not assumptions and scale and anchor)
    if recipe:
        estimates.extend(recipe_estimates(recipe,assumptions,gear_angle))
        unresolved.extend(e["parameter"] for e in estimates if e["origin"]=="assumed")
    fallback=None
    if recipe and mode=="optimized" and ratios!=analytical_ratios and status!="exterior_only":
        try:
            fallback,fallback_assumptions=recipe_from_parameters(cat,sub,{k:v*(scale or 100) for k,v in analytical_ratios.items()},
                counts,{"pressure_angle":gear_angle},approximate_gear=not strict)
            if any(s not in assumptions for s in fallback_assumptions):
                fallback=None
        except InsufficientEvidence: pass
    if not recipe:
        diagnostics.extend(unresolved)
    return dict(base,solver_mode=mode,predicted_subtype=sub,recipe=recipe,fallback_recipe=fallback if fallback!=recipe else None,
        reconstruction_status=status if recipe else "insufficient_evidence",complete_eligible=complete_eligible,
        parameter_confidence_semantics="Heuristic neural confidence and accepted image agreement; repeated ratio observations report inter-view standard deviation. User-specified gear angle is taken as supplied.",
        ratio_parameters=ratios,physical_parameters=physical,discrete_parameters=counts,estimates=estimates,
        observations=observations,scale_mm=scale,scale_status="calibrated" if scale else "relative",
        scale_observations=scales,unresolved_features=unresolved,recipe_assumptions=assumptions,
        reconstruction_diagnostics=list(dict.fromkeys(diagnostics)),warnings=warnings+assumptions)
