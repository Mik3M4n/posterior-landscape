"""Posterior catalogue and table exports; no feature detection or new inference."""
import csv
import json
from pathlib import Path
import numpy as np
import h5py

DEFINITIONS = {
    "P_morph":"Unconditional posterior probability that the feature is recovered and matched.",
    "P_loc":"Unconditional support for the saved location or curve. For point features the package equates it to morphological recovery; curve features additionally require curve availability.",
    "P_reg":"Unconditional support for a valid finite measurement region, where the package supplies this definition. Not the probability mass contained in that region.",
    "P_geometry":"Unconditional support for the package's geometry-valid flag; kept separate from P_reg.",
    "strength":"Median and central 68.3% interval conditional on the feature being recovered and its strength measurement being valid. Compare strengths only within a morphology class.",
    "position":"The same median location as the plotted marker; curve endpoints use the same quantile convention as the displayed trajectory. Central 90% marginal intervals condition on available finite geometry.",
    "movie":"Probabilities, position intervals and strengths summarize the full posterior, not the selected movie pool. Position and strength summaries condition on available geometry and valid measurements, respectively, and stay fixed when a label is visible. Interpolated frames are illustrative transitions, not extra posterior draws.",
    "shoulder":"Viewer convention: front point from the per-draw medians of t=(ln m1+ln m2)/2 and r=(ln m1-ln m2)/2. This is not the package's shoulder centroid.",
    "one_dimensional":"Independent marginal catalogue and saved matching results. Classification fractions condition on location recovery. Uploaded 1D CSVs must come from the same run; the CSV format does not contain a source fingerprint."}


def finite_number(value):
    try:
        x = float(value)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def summarize(engine, paths):
    rows = []
    weights = engine.posterior_weights
    with h5py.File(engine.SURFACE_RESULTS_H5, "r") as result:
        for key, feature in engine.features.items():
            group = result[key]
            present = np.asarray(group["present"], bool)
            def support(attribute, flag=None):
                if attribute in group.attrs:
                    return float(group.attrs[attribute])
                if flag is not None and flag in group:
                    return float(weights[present & np.asarray(group[flag], bool)].sum())
                return None
            pm = support("morphology_support")
            if pm is None:
                pm = float(weights[present].sum())
            pl = support("location_support", "curve_available")
            if pl is None and "location_geometry" in group:
                valid = present & np.all(np.isfinite(group["location_geometry"][:]), axis=1)
                pl = float(weights[valid].sum())
            pr = support("region_support", "region_valid")
            if pr is None and "measurement_valid" in group:
                pr = support("region_support", "measurement_valid")
            row = dict(key=key, ID=feature["ID"], label=engine.paper_display_names.get(key, feature["ID"]),
                       latex_label=engine.paper_names.get(key, feature["ID"]), type=feature["kind"],
                       P_morph=pm, P_loc=pl, P_reg=pr,
                       P_geometry=support("geometry_support", "geometry_valid"),
                       N_total=len(weights), N_recovered=int(present.sum()),
                       position_definition=feature["position"], uncertainty=feature["uncertainty"],
                       geometry=None, geometry_90=None, strength=None, strength_symbol=None,
                       N_strength_valid=None, P_strength_valid=None,
                       reference_only=feature["reference_only"], status=feature["status"])
            # Use exactly the samples and quantiles underlying the current viewer.
            values = None
            quantile = engine.weighted_quantile
            if feature["kind"] == "shoulder" and feature["group"] != "events":
                curves = np.asarray(group["curves_geometry"], float)
                valid = present & np.asarray(group["curve_available"], bool) & np.isfinite(curves).all(axis=(1,2))
                values = np.exp(engine.front_log_points(curves[valid]))
            elif feature["curve"] is not None and feature["group"] != "events":
                curves = np.asarray(group["curves_geometry"], float)
                ends = np.asarray(group["topology_endpoints_geometry"], float).reshape(-1,2,2)
                valid = present & np.asarray(group["curve_available"], bool) & np.isfinite(curves).all(axis=(1,2)) & np.isfinite(ends).all(axis=(1,2))
                values = engine.to_mass(ends[valid])
                quantile = engine.weighted_quantile_axis0
            elif "location_geometry" in group:
                points = engine.to_mass(np.asarray(group["location_geometry"],float))
                valid = present & np.isfinite(points).all(axis=1)
                values = points[valid]
            if values is not None and len(values):
                q = quantile(values,[.05,.5,.95],weights[valid])
                row["geometry_90"] = q.tolist()
                row["geometry"] = (feature["center"].tolist() if feature["center"] is not None
                                   else feature["curve"][[0,-1]].tolist())
            elif feature["curve"] is not None:
                row["geometry"] = feature["curve"][[0,-1]].tolist()
            spec = {"peak":("relative_prominence","measurement_valid","A_P"),
                    "pit":("relative_prominence","measurement_valid","A_P"),
                    "valley":("log_contrast","geometry_valid","A_V"),
                    "shoulder":("slope_contrast","region_valid","Delta_alpha")}.get(feature["kind"])
            if spec and spec[0] in group and spec[1] in group:
                values = np.asarray(group[spec[0]],float)
                valid = present & np.asarray(group[spec[1]],bool) & np.isfinite(values)
                if valid.any():
                    values = -np.expm1(-values) if spec[2] == "A_V" else values
                    row["strength"] = engine.weighted_quantile(values[valid],[.1585,.5,.8415],weights[valid]).tolist()
                    row["strength_symbol"] = spec[2]
                    row["N_strength_valid"] = int(valid.sum())
                    row["P_strength_valid"] = float(weights[valid].sum())
            feature.update({name:row[name] for name in
                            ("P_morph","P_loc","P_reg","strength","strength_symbol",
                             "geometry","geometry_90")})
            row["color"] = engine.FEATURE_COLORS.get(feature["kind"],"#ece1af")
            row["offset"] = engine.LABEL_OFFSETS.get(key,(15,18))
            row["default_selected"] = feature["group"] != "events"
            rows.append(row)
    one_d = read_one_dimensional(paths, len(weights))
    for row in rows:
        for coordinate in ("m1","m2"):
            row[coordinate+"_manifestations"] = one_d[coordinate]["matches"].get(row["ID"], [])
            row[coordinate+"_available"] = one_d[coordinate]["available"]
    return rows


def read_one_dimensional(paths, number_draws):
    answer = {}
    for coordinate, token in (("m1","pm1"),("m2","pm2")):
        summaries = [Path(p) for p in paths if token in Path(p).name and Path(p).name.endswith("feature_posterior_summary.csv")]
        matchname = "one_two_dimensional_feature_comparison.csv" if coordinate=="m1" else "one_two_dimensional_m2_feature_comparison.csv"
        comparisons = [Path(p) for p in paths if Path(p).name==matchname]
        item = {"available":bool(summaries and comparisons),"matches":{}}
        answer[coordinate] = item
        if not item["available"]:
            continue
        if len(summaries)!=1 or len(comparisons)!=1:
            raise ValueError(f"Multiple {coordinate} catalogue or comparison files found. Upload one analysis run.")
        with summaries[0].open(newline="") as stream:
            catalogue = {r["feature"]:r for r in csv.DictReader(stream)}
        for row in catalogue.values():
            if row.get("number_draws") and int(float(row["number_draws"])) != number_draws:
                raise ValueError(f"The {coordinate} catalogue has a different posterior draw count.")
        with comparisons[0].open(newline="") as stream:
            for match in csv.DictReader(stream):
                if match.get("primary_match","").lower() not in ("true","1"):
                    continue
                source = catalogue.get(match.get("one_d_ID"))
                if source is None:
                    continue
                record = dict(ID=match["one_d_ID"], relationship=match.get("relationship","saved primary match"),
                              mass=[finite_number(source.get("center_"+q)) for q in ("q05","q50","q95")],
                              recovery=finite_number(source.get("probability_location")),
                              classification={})
                for cls in ("peak","dip","shoulder"):
                    record["classification"]["slope change" if cls=="shoulder" else cls] = finite_number(
                        source.get(f"probability_{cls}_given_location",source.get(f"probability_{cls}_given_present")))
                item["matches"].setdefault(match["two_d_ID"],[]).append(record)
    return answer


def percentage(value):
    return "—" if value is None else f"{100*value:.1f}%"


def interval(q, tex=False):
    if q is None or any(v is None for v in q):
        return "—"
    lo,med,hi = q
    if tex:
        return f"{med:.3g}^{{+{hi-med:.3g}}}_{{-{med-lo:.3g}}}"
    return f"{med:.3g} (+{hi-med:.3g}/−{med-lo:.3g})"


def geometry(row, intervals=False, tex=False):
    g = row["geometry"]
    if g is None:
        return "—"
    array = np.asarray(g)
    q = np.asarray(row["geometry_90"]) if row["geometry_90"] is not None else None
    points = array[None] if array.ndim==1 else array
    parts=[]
    for i,point in enumerate(points):
        vals=[]
        for j,value in enumerate(point):
            v = (q[:,j] if array.ndim==1 else q[:,i,j]) if q is not None else None
            vals.append(interval(v,tex) if intervals and v is not None else f"{value:.3g}")
        parts.append("("+", ".join(vals)+")")
    return (r"\rightarrow" if tex else " → ").join(parts)


def manifestation(row, coordinate, tex=False):
    if not row[coordinate+"_available"]:
        return "1D products not supplied"
    matches=row[coordinate+"_manifestations"]
    if not matches:
        return "No saved primary match"
    texts=[]
    for m in matches:
        text=f'{m["ID"]}: '+interval(m["mass"],tex)+f' ({percentage(m["recovery"])})'
        mix=[f'{percentage(v)} {k}' for k,v in m["classification"].items() if v is not None and v>0]
        if mix: text += "; "+", ".join(mix)
        if m["relationship"] not in ("direct",""): text += "; "+m["relationship"]
        texts.append(text)
    return "; ".join(texts)


def export_table(rows, request, output, metadata):
    from .labels import display_name, display_label, latex_label
    selected=set(request["view"]["selected"])
    rows=[r for r in rows if request["table_all"] or r["key"] in selected]
    records=[]
    for row in rows:
        options=request["view"]["features"].get(row["key"],{})
        name=display_name(options,row["label"])
        rec=dict(feature=name,display_label=display_label(options,row["label"],row["latex_label"]),package_ID=row["ID"],type=row["type"],
                 reference_geometry=geometry(row,request["table_intervals"]),
                 P_morph=row["P_morph"],strength_definition=row["strength_symbol"],
                 strength_lower=row["strength"][0] if row["strength"] else None,
                 strength_median=row["strength"][1] if row["strength"] else None,
                 strength_upper=row["strength"][2] if row["strength"] else None,
                 N_strength_valid=row["N_strength_valid"],P_strength_valid=row["P_strength_valid"],
                 position_definition=row["position_definition"],location_interval_mass=.90,strength_interval_mass=.683)
        if request["table_probabilities"]:
            rec.update(P_loc=row["P_loc"],P_reg=row["P_reg"])
        if row["geometry"] is not None:
            points=np.asarray(row["geometry"]).reshape(-1,2)
            q=np.asarray(row["geometry_90"]).reshape(3,-1,2) if row["geometry_90"] is not None else None
            for i,pair in enumerate(points):
                prefix=("start_" if i==0 else "end_") if len(points)>1 else ""
                for j,coord in enumerate(("m1","m2")):
                    rec[prefix+coord+"_median"]=float(pair[j])
                    if q is not None:
                        rec[prefix+coord+"_lower90"]=float(q[0,i,j]);rec[prefix+coord+"_upper90"]=float(q[2,i,j])
        if request["table_1d"]:
            rec.update(m1_manifestation=manifestation(row,"m1"),m2_manifestation=manifestation(row,"m2"))
        records.append(rec)
    columns=list(dict.fromkeys(k for row in records for k in row)) or ["feature","package_ID","P_morph"]
    with (output/"feature_census.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(records)
    def escape(s):
        substitutions={"\\":r"\textbackslash{}","&":r"\&","%":r"\%","_":r"\_","#":r"\#","$":r"\$",
                       "{":r"\{","}":r"\}","^":r"\textasciicircum{}","~":r"\textasciitilde{}",
                       "—":r"\textemdash{}","−":r"\ensuremath{-}"}
        return "".join(substitutions.get(c,c) for c in str(s))
    def marginal_tex(row,coordinate):
        if not row[coordinate+"_available"]: return "1D products not supplied"
        matches=row[coordinate+"_manifestations"]
        if not matches: return "No saved primary match"
        pieces=[]
        for match in matches:
            location=interval(match["mass"],True)
            location=("$"+location+"$") if location!="—" else escape(location)
            value=escape(match["ID"])+" at "+location+" ("+escape(percentage(match["recovery"]))+")"
            classes=[escape(percentage(v))+" "+escape(k) for k,v in match["classification"].items() if v is not None and v>0]
            if classes: value += "; "+", ".join(classes)
            if match["relationship"] not in ("direct",""): value += "; "+escape(match["relationship"])
            pieces.append(value)
        return "; ".join(pieces)
    labels=["Feature","Type","Reference geometry",r"$P_{\rm morph}$","Strength"]
    if request["table_probabilities"]: labels += [r"$P_{\rm loc}$",r"$P_{\rm reg}$"]
    if request["table_1d"]: labels += [r"$m_1$ manifestation",r"$m_2$ manifestation"]
    caption=("Structures in the joint mass plane. Positions in solar masses use the same definitions and posterior medians as the viewer. "
             "Location intervals, when displayed, are central 90 percent intervals conditional on finite available geometry. "
             "Morphology and location/region supports are unconditional posterior probabilities. "
             "Strengths are medians with central 68.3 percent intervals conditional on valid measurements; compare only within each class. "
             "For concentrations A_P is relative prominence, for valleys A_V is relative depth, and for shoulders Delta alpha is log-slope contrast. "
             "Shoulders use the viewer front-point convention. ")
    if request["table_1d"]:
        caption += ("Marginal counterparts use saved primary matches to independent 1D catalogues; their location intervals are central 90 percent and classification fractions condition on location recovery. ")
    column_spec="@{}llccc"+("cc" if request["table_probabilities"] else "")
    if request["table_1d"]: column_spec += r"p{0.21\textwidth}p{0.21\textwidth}"
    column_spec += "@{}"
    lines=[r"% Requires \usepackage{graphicx}; exported by posterior-landscape viewer.",r"\begin{table*}[t]",r"\centering\small",r"\renewcommand{\arraystretch}{1.20}",r"\caption{"+caption+"}",r"\label{tab:viewer_feature_census}",r"\resizebox{\textwidth}{!}{%",r"\begin{tabular}{"+column_spec+"}",r"\hline"," & ".join(labels)+r" \\",r"\hline"]
    for row,record in zip(rows,records):
        strength=escape("—")
        if row["strength"]:
            symbol={"A_P":r"A_{\rm P}","A_V":r"A_{\rm V}","Delta_alpha":r"\Delta\alpha"}[row["strength_symbol"]]
            strength="$"+symbol+"="+interval(row["strength"],True)+"$"
        geometry_tex=geometry(row,request["table_intervals"],True)
        name=latex_label(record["display_label"])
        vals=[name,escape({"peak":"concentration","shoulder":"slope change"}.get(row["type"],row["type"])),
              ("$"+geometry_tex+"$") if geometry_tex!="—" else escape(geometry_tex),escape(percentage(row["P_morph"])),strength]
        if request["table_probabilities"]: vals += [escape(percentage(row["P_loc"])),escape(percentage(row["P_reg"]))]
        if request["table_1d"]: vals += [marginal_tex(row,c) for c in ("m1","m2")]
        lines.append(" & ".join(vals)+r" \\")
    lines += [r"\hline",r"\end{tabular}}",r"\end{table*}"]
    (output/"feature_census.tex").write_text("\n".join(lines)+"\n")
    (output/"column_definitions.json").write_text(json.dumps(dict(definitions=DEFINITIONS,source=metadata,request=request),indent=2)+"\n")
