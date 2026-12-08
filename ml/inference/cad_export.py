"""Write a verified STEP atomically, preserving the bearing assembly solids."""
from pathlib import Path
import math
import os
import sys
from tempfile import TemporaryDirectory


def export_verified(recipe, destination):
    import cadquery as cq
    root=Path(__file__).resolve().parents[2]/"python-engine"
    if str(root) not in sys.path: sys.path.insert(0,str(root))
    from cad.generators.components import build
    try:
        shape=build(recipe)
    except Exception as exc:
        raise ValueError(f"{recipe['category']}/{recipe['subtype']} CAD build: {type(exc).__name__}: {exc or 'generator rejected the recipe'}") from exc
    expected=1
    if recipe["category"]=="bearing" and recipe["subtype"]!="exterior_only":
        expected=2+recipe["parameters"]["rolling_element_count"]+2*bool(recipe["parameters"].get("shield_present"))
    def validate(solid, stage):
        parts=solid.Solids()
        if len(parts)!=expected:
            raise ValueError(f"{stage}: expected {expected} solids, found {len(parts)}")
        if not solid.isValid() or any(not math.isfinite(s.Volume()) or s.Volume()<=0 for s in parts):
            raise ValueError(f"{stage}: invalid B-rep or nonpositive solid volume")
        p=recipe["parameters"]
        height=p.get("face_width",p.get("thickness",p.get("width",1.)))
        probes=[(x,y,height/2) for x,y in p.get("hole_centers",[])]
        if p.get("bore_diameter") or recipe["category"]=="bearing":
            probes.append((0.,0.,height/2))
        if p.get("slot_length"):
            probes.append((0.,0.,height/2))
        if recipe["category"]=="spur_gear" and recipe["subtype"]=="keyway":
            probes.append((0.,(p["bore_diameter"]+p["keyway_depth"])/2,height/2))
        if recipe["category"]=="spur_gear":
            radius=(p["outer_diameter"]+p["root_diameter"])/4
            period=math.tau/p["tooth_count"]
            for index in (0,p["tooth_count"]//3,2*p["tooth_count"]//3):
                tooth=index*period
                tip=cq.Vector(radius*math.cos(tooth),radius*math.sin(tooth),height/2)
                if not parts[0].isInside(tip):
                    raise ValueError(f"{stage}: expected material at tooth {index+1}")
                gap=tooth+period/2
                probes.append((radius*math.cos(gap),radius*math.sin(gap),height/2))
        if recipe["category"]=="stepped_shaft":
            z=0.
            for length in p["stage_lengths"]:
                if not any(s.isInside(cq.Vector(0,0,z+length/2)) for s in parts):
                    raise ValueError(f"{stage}: shaft stage is disconnected at Z={z+length/2:.3f} mm")
                z+=length
        for probe in probes:
            if any(s.isInside(cq.Vector(*probe)) for s in parts):
                raise ValueError(f"{stage}: expected opening at {probe} contains material")
    validate(shape,"CAD build")
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as folder:
        path=Path(folder)/"candidate.step"
        cq.exporters.export(shape,str(path))
        loaded=cq.importers.importStep(str(path)).val()
        validate(loaded,"STEP re-import")
        if not math.isclose(loaded.Volume(),shape.Volume(),rel_tol=1e-5):
            raise ValueError("STEP volume changed on re-import")
        os.replace(path,destination)
    return loaded


def export_prediction(result, destination):
    diagnostics=result.setdefault("reconstruction_diagnostics",[])
    if not result.get("recipe"):
        if not diagnostics:
            diagnostics.append("No usable CAD recipe. Supply views or a reference covering the unresolved features.")
        raise ValueError(" | ".join(diagnostics))
    recipe=result["recipe"]
    try:
        shape=export_verified(recipe,destination)
    except Exception as exc:
        diagnostics.append(f"Primary STEP export: {type(exc).__name__}: {str(exc) or 'no exception detail'}")
        fallback=result.get("fallback_recipe")
        if not fallback:
            result["reconstruction_status"]="insufficient_evidence"
            raise ValueError(diagnostics[-1]) from exc
        try:
            shape=export_verified(fallback,destination)
        except Exception as fallback_exc:
            diagnostics.append(f"Analytical fallback STEP export: {type(fallback_exc).__name__}: {str(fallback_exc) or 'no exception detail'}")
            result["reconstruction_status"]="insufficient_evidence"
            raise ValueError(" | ".join(diagnostics)) from fallback_exc
        result.setdefault("warnings",[]).append("Exported analytical fallback after primary STEP validation failed.")
        recipe=fallback
        result["reconstruction_status"]="approximate"
    if (result.get("complete_eligible") and recipe is result["recipe"] or
            result["reconstruction_status"]=="complete_candidate") and not result.get("recipe_assumptions"):
        result["reconstruction_status"]="complete"
        result["status"]="valid"
    result["exported_recipe"]=recipe
    result["export_metadata"]=dict(reconstruction_status=result["reconstruction_status"],
        assumptions=result.get("recipe_assumptions",[]),scale_status=result.get("scale_status"),solid_count=len(shape.Solids()))
    return shape
