"""Read the paper figure's scientific layers from one completed run, without redetection.

Array order is (m1, m2), in physical mass coordinates. Densities displayed by
this module are per natural logarithm. Spatial quadrature and posterior-draw
weights serve different purposes. Never estimate J or C from a rendered line.
"""
from pathlib import Path
import csv

import h5py
import numpy as np

from . import engine

_AXES = ("m1", "m2")
_COMPARE = ("one_two_dimensional_feature_comparison.csv",
            "one_two_dimensional_m2_feature_comparison.csv")


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def _number(value):
    try:
        x = float(value)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _rows(paths, accepts):
    found = [Path(path) for path in paths if accepts(Path(path).name)]
    if len(found) > 1:
        raise ValueError(f"Multiple copies of {found[0].name}; select one result run.")
    if not found:
        return []
    with found[0].open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _groups(h):
    return {f"{root}/{identifier}": group
            for root in ("features", "events", "shoulders")
            for identifier, group in h.get(root, {}).items() if isinstance(group, h5py.Group)}


def _kind(group):
    return _text(group.attrs.get("type", group.parent.name.strip("/").rstrip("s")))


def _projection(group, axis):
    kind = _kind(group)
    if kind == "shoulder":
        needed = {"curves_geometry", "present", "curve_available", "region_valid", "region_probability"}
        return "scaled front location" if needed.issubset(group.keys()) else None
    flag = "measurement_valid" if group.parent.name == "/features" else "region_valid"
    if f"projection_{axis}" not in group or flag not in group or "present" not in group:
        return None
    return _text(group.attrs.get("projection_weight", "deficit" if kind in ("pit", "valley") else "density"))


def _inventory(h, supplemental_paths):
    paths = tuple(supplemental_paths)
    groups = _groups(h)
    by_id = {}
    for key in groups:
        by_id.setdefault(key.split("/", 1)[1], []).append(key)
    inventory = dict(marginals={}, pairs={}, projections={}, notes=[])
    for key, group in groups.items():
        inventory["projections"][key] = {a:kind for a in _AXES if (kind := _projection(group,a))}
    n = len(h["posterior/weights"])
    for axis, compare in zip(_AXES, _COMPARE):
        comparisons = _rows(paths, lambda name: name == compare)
        families = _rows(paths, lambda name: name.endswith(f"_p{axis}_feature_posterior_summary.csv"))
        prepared = []
        seen = set()
        for r in families:
            ident = r["feature"]
            if not ident or ident in seen:
                raise ValueError(f"Invalid or repeated independent {axis} feature ID.")
            seen.add(ident)
            if r.get("number_draws") and _number(r["number_draws"]) != n:
                raise ValueError(f"The {axis} catalogue has a different posterior draw count.")
            kinds = {v.get("one_d_type") for v in comparisons if v.get("one_d_ID") == ident and v.get("one_d_type")}
            if len(kinds) == 1:
                family_type = kinds.pop()
            else:
                probs = {kind: _number(r.get("probability_"+kind+"_given_location",
                                            r.get("probability_"+kind+"_given_present")))
                         for kind in ("peak", "dip", "shoulder")}
                probs = {k:v for k,v in probs.items() if v is not None and v>0}
                family_type = max(probs,key=probs.get) if probs else "feature"
            prepared.append(dict(id=ident, kind=family_type, center=_number(r.get("center_q50")),
                                 low=_number(r.get("center_q05")), high=_number(r.get("center_q95")),
                                 left=_number(r.get("left_q50")), right=_number(r.get("right_q50"))))
        inventory["marginals"][axis] = prepared
        pairs = []
        pair_ids = set()
        for r in comparisons:
            two, one = r["two_d_ID"], r["one_d_ID"]
            parent = r.get("two_d_parent_ID") or two
            keys = by_id.get(parent, [])
            if len(keys) != 1:
                inventory["notes"].append(f"{axis}: comparison target {parent} is absent or ambiguous in this catalogue.")
                continue
            if families and one not in seen:
                raise ValueError(f"The {axis} comparison names {one}, absent from its supplied independent catalogue.")
            common = _number(r.get("number_common_draws"))
            if common is not None and not (0 <= common <= n and common.is_integer()):
                raise ValueError(f"The {axis} pair {one}/{two} has an invalid draw count.")
            identifier = f"{axis}:{one}:{two}"
            if identifier in pair_ids:
                raise ValueError(f"The {axis} comparison repeats pair {one}/{two}.")
            pair_ids.add(identifier)
            configuration = two[len(parent)+1:] if two.startswith(parent+"-") else two if two != parent else ""
            left,right = (_number(r.get(f"two_d_projected_{edge}_median")) for edge in ("left","right"))
            def metric(col,stat):
                return None if common == 0 else _number(r.get(f"{col}_{stat}"))
            pairs.append(dict(id=identifier, one_id=one,two_id=two,feature_key=keys[0],configuration=configuration,
                              primary=r.get("primary_match","").lower() in ("1","true"),
                              J=metric("draw_jaccard","median"),C=metric("projection_capture","median"),
                              J90=[metric("draw_jaccard",k) for k in ("q05","q95")],
                              C90=[metric("projection_capture",k) for k in ("q05","q95")],
                              extent=([left,right] if None not in (left,right) and 0<left<=right else None),
                              common_draws=int(common) if common is not None else None))
        inventory["pairs"][axis] = pairs
        if comparisons and not {"draw_jaccard_median","projection_capture_median"} <= comparisons[0].keys():
            inventory["notes"].append(f"{axis}: one or both posterior comparison metrics were not exported.")
    inventory["notes"] = list(dict.fromkeys(inventory["notes"]))
    return inventory


def inventory(results_path, supplemental_paths=()):
    """Small JSON-serializable menu; do not load any posterior density draws."""
    with h5py.File(results_path, "r") as h:
        return _inventory(h, supplemental_paths)


def _grid(h):
    coords = h["coordinates"]
    masses = [np.asarray(coords[a], float) for a in _AXES]
    width = [np.asarray(coords["quadrature_"+a],float) for a in _AXES]
    if any(x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() or np.any(x<=0) or np.any(np.diff(x)<=0)
           for x in masses):
        raise ValueError("Paper figure requires finite, increasing positive mass coordinates.")
    if any(w.shape!=m.shape or not np.isfinite(w).all() or np.any(w<=0) for w,m in zip(width,masses)):
        raise ValueError("Missing or invalid saved quadrature for the paper figure.")
    logbase = float(h.attrs["log_base"])
    if not np.isfinite(logbase) or logbase <= 1:
        raise ValueError("Unsupported logarithm base for paper display.")
    measure = _text(h.attrs["feature_measure"])
    placement = _text(h.attrs.get("grid_location","nodes"))
    if placement in ("nodes","nodal"):
        # Raster edges are display-only, bounded by the measured endpoints.
        edges = [np.r_[m[0],np.exp((np.log(m[1:])+np.log(m[:-1]))*.5),m[-1]] for m in masses]
        jac = [m.copy() if measure=="linear" else np.full(m.shape,1/np.log(logbase)) for m in masses]
    else:
        # A cell average needs a width ratio, not a centre-point Jacobian.
        edges = []
        for a,m in zip(_AXES,masses):
            ek = next((k for k in (a+"_edges","edges_"+a) if k in coords),None)
            if not ek:
                raise ValueError("Cell-centred paper rendering requires physical cell edges in results.h5.")
            edge=np.asarray(coords[ek],float)
            if (edge.shape!=(len(m)+1,) or not np.isfinite(edge).all() or np.any(edge<=0)
                or np.any(np.diff(edge)<=0) or np.any(m<edge[:-1]) or np.any(m>edge[1:])):
                raise ValueError("The saved physical cell edges are inconsistent with the coordinates.")
            edges.append(edge)
        jac = [w/np.diff(np.log(edge)) for w,edge in zip(width,edges)]
    if measure not in ("log","linear"):
        raise ValueError(f"Unsupported paper density measure {measure!r}.")
    mask=np.asarray(coords["mask"], bool)
    seq=tuple(map(len,masses))
    raw=np.asarray(h["maps/reference_density"],float)
    if raw.shape!=seq or mask.shape!=seq or not np.isfinite(raw[mask]).all() or np.any(raw[mask]<0):
        raise ValueError("Invalid saved joint density on its mask.")
    area=np.outer(*width)
    if placement not in ("nodes","nodal"):
        # Require the declared quadrature to agree with the saved physical support.
        # Older cell-centred files may contain clipped diagonal areas that are
        # already incorporated in the density. Do not double-count those nodes.
        integral=float(np.sum(raw[mask]*area[mask]))
        if not np.isclose(integral,1,rtol=1e-4,atol=1e-7):
            raise ValueError("Cannot establish cell-centred joint normalization with the saved quadrature.")
    cell_mass=np.where(mask,raw,0)*area
    norm=cell_mass.sum()
    if not np.isfinite(norm) or norm<=0:
        raise ValueError("The joint density has zero or invalid integrated mass.")
    density=np.where(mask,raw*np.outer(*jac)/norm,0.)
    cell_mass/=norm
    positive=mask & (cell_mass>0)
    values=density[positive]
    order=np.argsort(-values)
    cumulative=np.cumsum(cell_mass[positive][order])
    level=float(h.attrs["credible_mass"])
    if not 0 < level <= 1:
        raise ValueError("Invalid saved outer credible probability.")
    def threshold(p):
        return float(values[order[min(np.searchsorted(cumulative,p),len(order)-1)]])
    floor=max(threshold(.995),float(values.max())*1e-7,np.finfo(float).tiny)
    if floor>=values.max(): floor=max(np.finfo(float).tiny,float(values.max())*.99)
    return dict(m1=masses[0],m2=masses[1],edges1=edges[0],edges2=edges[1],
                density=density,mask=mask,hpd={p:threshold(p) for p in (.5,level)},
                color_floor=floor,outer_level=level),width,jac


def _references(h):
    """Use saved topology, including actual named extrema and shared saddle IDs.
    CSV x1,x2 can differ from the true reference extremum on a boundary.
    """
    base=float(h.attrs["log_base"])
    geometry=_text(h.attrs["analysis_geometry"])
    def mass(points):
        x=np.asarray(points,float)
        return np.power(base,x) if geometry=="log" else x
    groups=_groups(h);refs={key:{} for key in groups}
    # A result may explicitly store the coordinate for an unconnected extremum.
    # Never substitute a posterior location median for a reference location.
    for key,group in groups.items():
        if _kind(group) not in ("peak","pit"):
            continue
        if "reference_location_geometry" in group:
            center = mass(group["reference_location_geometry"])
            if center.shape == (2,) and np.all(np.isfinite(center)) and np.all(center>0):
                refs[key]["center"] = center
    for key,group in groups.items():
        if "reference_curve_geometry" not in group:
            continue
        curve=mass(group["reference_curve_geometry"])
        if curve.ndim!=2 or curve.shape[1]!=2 or len(curve)<2 or not np.isfinite(curve).all():
            continue
        record=refs[key]
        record["curve"]=curve
        if group.parent.name=="/features":
            start=_text(group.attrs.get("start_feature",""))
            if start:
                record.update(saddle=curve[0],saddle_id=start)
            end="features/"+_text(group.attrs.get("end_feature",""))
            if end in groups and _kind(groups[end]) in ("peak","pit"):
                prior=refs[end].get("center")
                if prior is not None and not np.allclose(prior,curve[-1],atol=1e-10,rtol=1e-10):
                    raise ValueError("Named reference branches disagree on their extremum location.")
                refs[end]["center"]=curve[-1]
        if group.parent.name=="/events" and "reference_topology_geometry" in group:
            topo=mass(group["reference_topology_geometry"]).reshape(-1,2)
            if len(topo) and np.isfinite(topo[0]).all():
                record["saddle"]=topo[0]
                arms=_text(group.attrs.get("arms","")).split("+")
                ids={_text(groups["features/"+a].attrs.get("start_feature","")) for a in arms if "features/"+a in groups}
                if len(ids)==1 and "" not in ids:record["saddle_id"]=ids.pop()
    for key,group in groups.items():
        if _kind(group) in ("peak","pit") and "center" not in refs[key]:
            refs[key]["note"] = (f"{key}: no reference extremum coordinate or named branch endpoint "
                                 "was saved; its reference marker is omitted.")
    return refs


def _conditioned_profile(group,axis,weights,width):
    # Same selection and empirical inverse-CDF quantiles as the plotting notebook.
    flag="measurement_valid" if group.parent.name=="/features" else "region_valid"
    ds=group["projection_"+axis]
    if ds.shape!=(weights.size,width.size):
        raise ValueError(f"{group.name}: projection does not align with its grid and draws.")
    present=np.asarray(group["present"],bool)&np.asarray(group[flag],bool)&(weights>0)
    if not np.any(present):return None
    # Integral and quantiles in blocks: never load all feature/draw projections at once.
    totals=np.zeros(weights.size)
    block=max(1,min(128,2_000_000//max(weights.size,1)))
    for start in range(0,width.size,block):
        sl=slice(start,start+block)
        totals+=np.einsum("ij,j->i",np.asarray(ds[:,sl],float),width[sl])
    valid=present & np.isfinite(totals) & (totals>0.)
    if not np.any(valid):return None
    # Match the producer's weight normalization as well as its order statistic
    # at an empirical-CDF jump (including ties with equal posterior weights).
    selected_weights = weights[valid]
    selected_weights = selected_weights / selected_weights.sum()
    result=np.empty((3,width.size))
    for start in range(0,width.size,block):
        sl=slice(start,start+block)
        selected=np.asarray(ds[:,sl],float)[valid]
        result[:,sl]=engine.weighted_quantile_axis0(selected,[.05,.5,.95],selected_weights)
    return result


def _front_profiles(h,group,weights,grid,width,jac,axes):
    geometry=_text(h.attrs["analysis_geometry"]);base=float(h.attrs["log_base"])
    # All draw-level points use the same median(t),median(r) convention as the viewer.
    ds=group["curves_geometry"];points=np.full((weights.size,2),np.nan)
    if ds.ndim!=3 or ds.shape[0]!=weights.size or ds.shape[2]!=2:return {}
    usable=np.asarray(group["present"],bool) & np.asarray(group["curve_available"],bool) & (weights>0)
    for i in range(0,len(usable),256):
        s=slice(i,i+256)
        c=np.asarray(ds[s],float)
        valid=usable[s]&np.isfinite(c).all(axis=(1,2))
        if geometry!="log":valid &= (c>0).all(axis=(1,2))
        if not valid.any():continue
        lc=c[valid]*np.log(base) if geometry=="log" else np.log(c[valid])
        t=np.median((lc[...,0]+lc[...,1])/2,axis=1)
        r=np.median((lc[...,0]-lc[...,1])/2,axis=1)
        lp=np.column_stack((t+r,t-r))
        points[s][valid]=lp/np.log(base) if geometry=="log" else np.exp(lp)
    valid=np.isfinite(points).all(axis=1)
    region=np.asarray(group["region_probability"],float)
    good=valid&np.asarray(group["region_valid"],bool)&np.isfinite(region)&(region>0)
    if not good.any():return {}
    scale=float(engine.weighted_quantile(region[good],.5,weights[good]))
    coords=tuple(np.log(grid[a])/np.log(base) if geometry=="log" else grid[a] for a in _AXES)
    p=engine.front_location_probability(points,valid,coords,grid["mask"],weights)
    out={}
    for j,axis in enumerate(_AXES):
        if axis not in axes:continue
        curve=p.sum(axis=1-j)*scale/width[j]*jac[j]
        no_interval=np.full_like(curve,np.nan)
        out[axis]=np.stack((no_interval,curve,no_interval))
    return out


def read_plot_data(results_path, supplemental_paths=(), projection_keys=(),axes=_AXES):
    """Median field and marginal summaries in d ln(m); no per-feature normalization.

    The base paper template retains the amplitudes of the stored marginal
    quantiles. Use their same units for every projected density or deficit.
    A front-location guide alone is scaled by median valid region probability.
    """
    axes=tuple(axes); projection_keys=tuple(dict.fromkeys(projection_keys))
    if not set(axes)<=set(_AXES):raise ValueError("Unknown marginal axis.")
    with h5py.File(results_path,"r") as h:
        out=_inventory(h,supplemental_paths)
        grid,width,jac=_grid(h)
        out.update(grid,reference=_references(h),profiles={},marginal_q={})
        posterior=h["posterior"]
        probs=np.asarray(posterior.attrs.get("quantile_probabilities",[.05,.5,.95]),float)
        if probs.shape!=(3,) or not np.isclose(probs[1],.5) or not (0<=probs[0]<.5<probs[2]<=1):
            raise ValueError("Cannot identify the saved marginal median and interval.")
        out["marginal_probabilities"]=probs.tolist()
        for j,axis in enumerate(_AXES):
            key=f"marginal{j+1}_quantiles"
            if axis in axes and key in posterior:
                vals=np.asarray(posterior[key],float)
                if vals.shape!=(3,len(out[axis])):raise ValueError(f"Invalid saved {axis} marginal dimensions.")
                out["marginal_q"][axis]=vals*jac[j]
        w=np.asarray(posterior["weights"],float)
        if not np.isfinite(w).all() or np.any(w<0) or not (w.sum()>0):
            raise ValueError("The result has invalid posterior weights.")
        w/=w.sum()
        for key in projection_keys:
            if key not in out["projections"]:raise ValueError(f"Unknown projected feature {key}.")
            g=h[key]
            available=[a for a in axes if a in out["projections"][key]]
            if not available:continue
            if _kind(g)=="shoulder":
                values=_front_profiles(h,g,w,out,width,jac,available)
            else:
                values={}
                for a in available:
                    j=_AXES.index(a)
                    values_a=_conditioned_profile(g,a,w,width[j])
                    if values_a is not None:values[a]=values_a*jac[j]
            out["profiles"][key]=values
            if len(values)<len(available):
                out["notes"].append(f"{key}: insufficient valid draws to display the requested projection.")
    return out
