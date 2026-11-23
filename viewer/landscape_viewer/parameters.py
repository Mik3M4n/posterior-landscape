"""Full-posterior parameter panels; moving markers retain original draw indices."""
import h5py
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from .labels import display_label


def text_attr(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def parameter_record(ds, name, source):
    name = text_attr(ds.attrs.get("name", ds.attrs.get("parameter_name", name)))
    label = text_attr(ds.attrs.get("label", ds.attrs.get("parameter_label", name)))
    return dict(name=name, label=label, values=np.asarray(ds, float), source=source,
                dataset=text_attr(ds.attrs.get("source_dataset", "")))


def result_parameters(result):
    """Legacy h0 is a storage alias, not a declaration of the parameter's physics."""
    count = len(result["posterior/weights"])
    records = {}
    for name in ("h0", "external_parameter"):
        path = "posterior/" + name
        if path in result:
            ds = result[path]
            if ds.shape != (count,) or ds.dtype.kind not in "fiu":
                raise ValueError(f"{path} must contain one numeric value per posterior draw.")
            record = parameter_record(ds, name, "results")
            if name == "external_parameter" and "result:h0" in records and np.array_equal(record["values"], records["result:h0"]["values"], equal_nan=True):
                # Preserve old viewer keys while accepting metadata on the neutral alias.
                if any(k in ds.attrs for k in ("name", "label", "parameter_name", "parameter_label", "source_dataset")):
                    records["result:h0"] = record
                continue
            records["result:"+name] = record
    if "posterior/external_parameters" in result:
        def visit(name, ds):
            if isinstance(ds, h5py.Dataset) and ds.shape == (count,) and ds.dtype.kind in "fiu":
                key = "result:"+name
                record = parameter_record(ds, name, "results")
                if key in records and not np.array_equal(record["values"], records[key]["values"], equal_nan=True):
                    raise ValueError(f"Conflicting saved parameter arrays for {name}.")
                records[key] = record
        result["posterior/external_parameters"].visititems(visit)
    return records


def density_parameters(source, count, names):
    excluded = {names.get(k, k) for k in ("m1", "m2", "mask", "weights", "chain", "density")}
    excluded |= {"chain_id", "input_normalization", "feature_normalization", "source_draw_indices"}
    records = {}
    def visit(name, ds):
        if (isinstance(ds, h5py.Dataset) and ds.shape == (count,) and ds.dtype.kind in "fiu"
                and name not in excluded and name.split("/")[-1] not in excluded):
            records[name] = parameter_record(ds, name, "density")
    source.visititems(visit)
    return records


def match_parameters(saved, supplied, primary=""):
    """Match saved scalars to source arrays and verify every value in draw order."""
    matches = {}
    for key, record in saved.items():
        short = key.removeprefix("result:")
        explicit = primary if short in ("h0", "external_parameter") and primary else record.get("dataset")
        candidates = [explicit] if explicit else [record["name"], short, "external_parameters/"+short]
        found = next((name for name in candidates if name in supplied), None)
        equal = lambda name: np.array_equal(record["values"], supplied[name]["values"], equal_nan=True)
        if explicit and found is None:
            raise ValueError(f"Saved association array {explicit!r} was not found in the density file.")
        if found is not None and not equal(found):
            raise ValueError(f"Parameter {found!r} values/order do not match the saved posterior.")
        if found is None:
            equivalent = [name for name in supplied if equal(name)]
            if len(equivalent) != 1:
                raise ValueError(f"Cannot uniquely match saved parameter {short!r}. Set its source_dataset attribute, or the saved association array under Density file dataset names.")
            found = equivalent[0]
        matches[key] = found
    return matches


def load_parameters(results, density=None, archive=None, names=None):
    """Only scalar, draw-aligned arrays. No resampling or order changes."""
    names = names or {}
    with h5py.File(results, "r") as f:
        count = len(f["posterior/weights"])
        fingerprint = str(f.attrs.get("results_fingerprint", f.attrs.get("fingerprint", "")))
        records = result_parameters(f)
    if density:
        # The caller also verifies grids, density signature and normalization.
        with h5py.File(density, "r") as f:
            supplied = density_parameters(f, count, names)
        matches = match_parameters(records, supplied, names.get("parameter", ""))
        for key, name in matches.items():
            record, original = records[key], supplied[name]
            if record["name"] in ("h0", "external_parameter"):
                if record["label"] == record["name"]:
                    record["label"] = original["label"]
                record["name"] = original["name"]
            record["dataset"] = name
        for name, record in supplied.items():
            if name not in matches.values():
                records["density:"+name] = record
    if archive:
        with h5py.File(archive, "r") as f:
            if f.attrs.get("results_fingerprint", "") != fingerprint or f.attrs.get("draw_count") != count:
                raise ValueError("The bundled parameter samples do not match these results.")
            for group in f["parameters"].values():
                values = np.asarray(group["values"], float)
                if values.shape != (count,):
                    raise ValueError("Bundled parameters must retain all original draw indices.")
                key=text_attr(group.attrs["key"])
                if key in records and not np.array_equal(records[key]["values"],values,equal_nan=True):
                    raise ValueError("Bundled parameter values disagree with the saved posterior.")
                records[key] = dict(name=text_attr(group.attrs.get("name", key.split(":",1)[-1])),
                                    label=text_attr(group.attrs["label"]), values=values, source="bundle",
                                    dataset=text_attr(group.attrs.get("source_dataset", "")))
    return records


def save_parameters(path, records, fingerprint, count):
    with h5py.File(path, "w") as f:
        f.attrs.update(viewer_parameters_version=1, results_fingerprint=fingerprint, draw_count=count)
        for i, (key, record) in enumerate(records.items()):
            group = f.create_group(f"parameters/{i}")
            group.attrs.update(key=key, name=record["name"], label=record["label"], source_dataset=record.get("dataset", ""))
            group.create_dataset("values", data=record["values"], compression="gzip")


def marker_values(frame, indices, values):
    """Median transitions fade a real endpoint; they invent no median draw."""
    left, right, w = frame.left, frame.right, frame.weight
    if left == right or w == 0:
        return (None, 0.) if left == -1 else (values[indices[left]], 1.)
    if w == 1:
        return (None, 0.) if right == -1 else (values[indices[right]], 1.)
    if left == -1:
        return values[indices[right]], w
    if right == -1:
        return values[indices[left]], 1-w
    return (1-w)*values[indices[left]] + w*values[indices[right]], 1.


class ParameterPanel:
    def __init__(self, fig, records, selected, weights, options=None):
        if not 1 <= len(selected) <= 4 or any(key not in records for key in selected) or len(set(selected)) != len(selected):
            raise ValueError("Select one to four available external parameters.")
        self.values = np.column_stack([records[k]["values"] for k in selected])
        options = options or {}
        self.labels = [display_label(options.get(k, {}), records[k]["name"], records[k]["label"]) for k in selected]
        valid = np.isfinite(self.values).all(axis=1) & np.isfinite(weights) & (weights > 0)
        if valid.sum() < 2:
            raise ValueError("The selected parameters have fewer than two joint finite draws.")
        values, weights = self.values[valid], np.asarray(weights)[valid]
        weights = weights / weights.sum()
        n = len(selected); scale = .68 if n == 1 else .60
        surface = next(ax for ax in fig.axes if ax.name == "3d")
        p = surface.get_position(original=True)
        surface.set_position([p.x0*scale, p.y0*scale+.12, p.width*scale, p.height*scale])
        for text in fig.texts:
            x, y = text.get_position()
            text.set_position((x*scale, y))
        for legend in fig.legends:
            legend.set_bbox_to_anchor((scale-.01, .016))
        left, width = scale+.03, .95-scale-.03
        bottom, height = (.33, .38) if n == 1 else (.22, width*16/9)
        fig.text(left, bottom+height+.055, " · ".join(self.labels), fontsize=11, color="#ddd7ea")
        fig.text(left, bottom+height+.03, f"Full posterior · {valid.sum():,}/{len(valid):,} joint finite draws", fontsize=7, color="#9991ab")
        self.caption = fig.text(left, bottom-.10, "", fontsize=8, color="#60dfce", va="top")
        self.markers = []
        bins = []
        for j in range(n):
            edges = np.histogram_bin_edges(values[:, j], bins="fd")
            bins.append(np.linspace(edges[0], edges[-1], int(np.clip(len(edges)-1, 12, 64))+1))
        cmap = LinearSegmentedColormap.from_list("posterior_teal", ["#111525", "#255659", "#60dfce"])
        for i in range(n):
            for j in range(i+1):
                gap=.008
                ax = fig.add_axes([left+j*width/n, bottom+(n-1-i)*height/n, width/n-gap, height/n-gap], zorder=3)
                ax.set_facecolor("#101423")
                for spine in ax.spines.values(): spine.set_color("#403c50")
                ax.tick_params(colors="#a69fb7", labelsize=7, length=2)
                ax.xaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_locator(MaxNLocator(3))
                if i == j:
                    hist, edges = np.histogram(values[:, j], bins=bins[j], weights=weights, density=True)
                    ax.stairs(hist, edges, fill=True, color="#60dfce", alpha=.28)
                    ax.stairs(hist, edges, color="#60dfce", lw=1.2)
                    ax.set_ylim(0, max(hist)*1.15); ax.set_yticks([])
                    marker = ax.axvline(0, color="#ffd19a", lw=1.7, visible=False)
                else:
                    hist, xe, ye = np.histogram2d(values[:, j], values[:, i], bins=[bins[j], bins[i]], weights=weights)
                    ax.pcolormesh(xe, ye, hist.T, cmap=cmap, shading="flat", rasterized=True)
                    marker, = ax.plot([], [], "o", ms=5, color="#ffd19a", mec="#fff5e5", visible=False)
                    ax.set_ylim(bins[i][0], bins[i][-1])
                ax.set_xlim(bins[j][0], bins[j][-1])
                if i == n-1: ax.set_xlabel(self.labels[j], fontsize=9, color="#ddd7ea")
                else: ax.tick_params(labelbottom=False)
                if j == 0 and i > 0: ax.set_ylabel(self.labels[i], fontsize=9, color="#ddd7ea")
                else: ax.tick_params(labelleft=False)
                self.markers.append((i, j, marker))

    def update(self, frame, indices):
        value, alpha = marker_values(frame, indices, self.values)
        visible = value is not None and np.isfinite(value).all() and alpha > 0
        for i, j, marker in self.markers:
            marker.set_visible(visible)
            if visible:
                marker.set_alpha(alpha)
                if i == j: marker.set_xdata([value[j], value[j]])
                else: marker.set_data([value[j]], [value[i]])
        if not visible:
            self.caption.set_text("No current-draw marker" if value is None else "Parameter unavailable for this draw")
            self.caption.set_alpha(1)
        else:
            transition = frame.left != frame.right and 0 < frame.weight < 1
            heading = "Visual transition" if transition else "Current posterior draw"
            separator="\n" if len(self.labels)>2 else " · "
            self.caption.set_text(heading+"\n"+separator.join(f"{label} = {v:.4g}" for label,v in zip(self.labels,value)))
            self.caption.set_alpha(alpha)
