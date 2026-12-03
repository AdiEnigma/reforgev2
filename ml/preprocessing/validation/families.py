"""Scale-free geometry comparison, including source-independent plate and flange descriptors."""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree

def signature(c):
    pars=c["verified_parameters"]
    if c["category"]=="unknown":
        desc=c["descriptor"][2]
        return (c["category"],c["subtype"],tuple(sorted(desc))),np.array([desc[k] for k in sorted(desc)],float)
    dims=np.array(pars["bounding_dimensions"])
    scale=max(dims)
    discrete=[]
    vals=[]
    for k in sorted(pars):
        v=pars[k]
        if k.endswith("count") or k=="shield_present":
            discrete.append((k,v))
        elif k=="hole_centers":
            # Pairwise distances and radii are invariant to rotation, reflection
            # and the arbitrary starting hole on an imported cap face.
            centers=np.array(v)
            distances=np.linalg.norm(centers[:,None]-centers,axis=-1)
            vals.extend(sorted(distances[np.triu_indices(len(v),1)]/scale))
            vals.extend(sorted(np.linalg.norm(centers,axis=1)/scale))
        elif k=="pressure_angle": vals.append(v/90.)
        elif k=="bounding_dimensions": vals.extend([*sorted(dims[:2]/scale),dims[2]/scale])
        else: vals.extend((np.asarray(v).ravel()/scale).tolist())
    # Surface and volume help distinguish nominally similar cross-sections.
    vals.extend([np.sqrt(c["geometry"]["surface_area_mm2"])/scale,np.cbrt(c["geometry"]["volume_mm3"])/scale])
    return (c["category"],tuple(sorted(pars)),tuple(discrete),len(vals)),np.asarray(vals)

def cluster(components,tolerance=.015):
    groups=defaultdict(list)
    by_id={c["component_id"]:c for c in components}
    parent={k:k for k in by_id}
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    for cid,c in by_id.items():
        key,vec=signature(c)
        groups[key].append((cid,vec))
    pairs=[]
    for group in groups.values():
        tree=cKDTree(np.stack([v for _,v in group]))
        for i,j in sorted(tree.query_pairs(tolerance,p=np.inf)):
            a,b=group[i][0],group[j][0]
            pairs.append((a,b))
            a,b=root(a),root(b)
            parent[max(a,b)]=min(a,b)
    assignments={}
    for cid in by_id:
        representative=root(cid)
        assignments[cid]=(by_id[representative]["split"],by_id[representative]["family"])
    return assignments,pairs

