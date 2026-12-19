"""Frozen v2/v3 numerical recipes, adapted for one isolated render process per job.
No notebook or posterior-landscape source is modified. A job never shares this
module's scene state with another job. See SCIENCE.md for definitions.
"""
from __future__ import annotations
from pathlib import Path
import json, hashlib
from datetime import datetime, timezone
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, to_rgb
from PIL import Image
from tqdm import tqdm
from .labels import display_label
from .catalogue import geometry as format_geometry
SURFACE_ELEVATION = 32             # Camera elevation, in degrees.
SURFACE_AZIMUTH = -62              # Rotate the camera around the landscape.
SURFACE_HEIGHT = 0.62              # Visual height relative to the m2 span.
SURFACE_ZOOM = 1.30                # Increase to fill more of the image.
SURFACE_DENSITY_FLOOR = 1.0e-4    # Values below this lie on the display floor.
SURFACE_LIGHT_AZIMUTH = 135
SURFACE_LIGHT_ALTITUDE = 55
SURFACE_BACKGROUND = "#080b16"
SURFACE_CMAP = "magma"
SURFACE_SHOW_LABELS = True
SURFACE_SHOW_CAPTION = True
SURFACE_WIDTH_PX = 3840           # 16:9 PNG; smaller WebP is also saved.
SURFACE_WEB_WIDTH_PX = 2400



SURFACE_TITLE="POSTERIOR MASS LANDSCAPE"
SHOW_GEOMETRY=True
SHOW_LEVEL50=True
SHOW_LEVELOUTER=True
FEATURE_OPTIONS={}
CLASS_LABEL_OPTIONS={}
MOVIE_INFORMATION_CALLBACK=None
LABEL_PROBABILITIES=[]
LABEL_STRENGTH="off"
LABEL_POSITION="off"
LABEL_SHOW_NAME=True
CONTOUR_COLOR=""  # Empty preserves each feature's colour.
SHOW_FEATURE_LABELS = True
SHOW_UNCERTAINTY = True
SHOW_VALLEY_SHADING = True
SHADE_OTHER_REGIONS = False
SHOW_FEATURE_KEY = True
FEATURE_LINE_WIDTH = 1.25
FEATURE_LABEL_SIZE = 13

FEATURE_COLORS = {
    "peak": "#ffb460", "pit": "#aebcff", "valley": "#72b9ff",
    "ridge": "#ece1af", "shoulder": "#60dfce", "plateau": "#dfb5ff",
}
LABEL_OVERRIDES = {}  # Add/edit any catalogue key here.
# A new view starts with the same screen offset for every source ID.
LABEL_OFFSETS = {}

INTRO_SECONDS = 4.0
OSCILLATION_SECONDS = 22.0
OUTRO_SECONDS = 4.0
PLAYBACK_SPEED = 1.0       # 2 = twice as fast; 0.5 = twice as slow (all sections).
N_DRAWS = 20
RANDOM_SEED = 1729
DRAW_INDICES = None       # Optional explicit ordered list of ORIGINAL draw indices.

# 0: actual draws only, with hard changes; no intermediate densities or fades.
# 1: continuous motion. Between 0 and 1: shorter morphs with holds between them.
SMOOTHNESS = 1.0
INTERPOLATION_CURVE = "cosine"   # "cosine" (gentle starts/stops) or "linear".

# ---- Export. Resolution/frame rate do not change the native density grid. ----
MOVIE_WIDTH = 1920        # 16:9; 1920 for 1080p, 3840 for 4K; divisible by 32.
MOVIE_FPS = 30
VIDEO_CRF = 20            # H.264 quality: lower is higher quality / larger files.
VIDEO_PRESET = "medium"
SHOW_MOVIE_STATUS = True
EXTRA_WEB_WIDTH = None    # Optional smaller MP4 from the same movie, e.g. 1280.
DENSITY_CEILING = None    # None: ONE fixed maximum from median + selected draws.

# Camera/lighting controls above retain the v2 names. Choose elevation,
# azimuth and zoom before the preview; the view remains fixed during the movie.

from collections.abc import Iterable

# These three functions are unchanged from the v0.8.6 package /
# production plotting notebook; they preserve its quantile conventions.

def weighted_quantile(
    values: np.ndarray,
    probabilities: float | Iterable[float],
    weights: np.ndarray,
) -> np.ndarray:
    """Weighted quantiles along axis zero, with bounded temporary memory."""

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    requested = np.atleast_1d(np.asarray(probabilities, dtype=float))
    if values.shape[0] != weights.size:
        raise ValueError("weights must correspond to axis zero of values.")
    if np.any((requested < 0.0) | (requested > 1.0)):
        raise ValueError("Quantile probabilities must lie between zero and one.")
    valid_weight = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
    if valid_weight.sum() <= 0.0:
        raise ValueError("No positive posterior weight is available.")

    # NumPy's implementation is substantially faster for equal weights.
    positive = valid_weight[valid_weight > 0.0]
    if positive.size == weights.size and np.allclose(positive, positive[0]):
        result = np.quantile(values, requested, axis=0)
        return result[0] if np.ndim(probabilities) == 0 else result

    trailing_shape = values.shape[1:]
    flattened = values.reshape(values.shape[0], -1)
    output = np.empty((requested.size, flattened.shape[1]), dtype=float)
    # Sorting 8,000 draws over a modest block avoids a second full-size array.
    for start in range(0, flattened.shape[1], 512):
        stop = min(start + 512, flattened.shape[1])
        block = flattened[:, start:stop]
        finite = np.isfinite(block)
        order = np.argsort(np.where(finite, block, np.inf), axis=0)
        sorted_values = np.take_along_axis(block, order, axis=0)
        sorted_weights = valid_weight[order] * np.take_along_axis(finite, order, axis=0)
        cumulative = np.cumsum(sorted_weights, axis=0)
        totals = cumulative[-1]
        if np.any(totals <= 0.0):
            raise ValueError("A requested quantile column contains no finite values.")
        cumulative /= totals
        for q_index, probability in enumerate(requested):
            locations = np.argmax(cumulative >= probability, axis=0)
            output[q_index, start:stop] = np.take_along_axis(
                sorted_values, locations[None, :], axis=0
            )[0]
    output = output.reshape((requested.size,) + trailing_shape)
    return output[0] if np.ndim(probabilities) == 0 else output


def weighted_quantile_axis0(values, probabilities, weights):
    """Weighted quantiles over axis 0, retaining all remaining dimensions."""

    values = np.asarray(values, dtype=float)
    probabilities = np.atleast_1d(np.asarray(probabilities, dtype=float))
    weights = np.asarray(weights, dtype=float).reshape(-1)
    if values.shape[0] != weights.size:
        raise ValueError("The leading values dimension must match weights.")

    flat = values.reshape(values.shape[0], -1)
    output = np.full((probabilities.size, flat.shape[1]), np.nan, dtype=float)
    for column in range(flat.shape[1]):
        vector = flat[:, column]
        usable = np.isfinite(vector) & np.isfinite(weights) & (weights >= 0.0)
        if not np.any(usable):
            continue
        order = np.argsort(vector[usable])
        sorted_values = vector[usable][order]
        sorted_weights = weights[usable][order]
        cumulative = np.cumsum(sorted_weights)
        if cumulative[-1] <= 0.0:
            continue
        indices = np.searchsorted(
            cumulative,
            probabilities * cumulative[-1],
            side="left",
        )
        output[:, column] = sorted_values[
            np.minimum(indices, sorted_values.size - 1)
        ]
    return output.reshape((probabilities.size,) + values.shape[1:])


def curve_normals(curve):
    tangent = np.gradient(curve, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    valid = length > 1.0e-12
    if not np.all(valid):
        valid_indices = np.flatnonzero(valid)
        if valid_indices.size == 0:
            tangent[:] = (1.0, 0.0)
            length[:] = 1.0
        else:
            missing = np.flatnonzero(~valid)
            nearest = valid_indices[
                np.argmin(
                    np.abs(missing[:, None] - valid_indices[None, :]),
                    axis=1,
                )
            ]
            tangent[missing] = tangent[nearest]
            length[missing] = length[nearest]
    tangent = tangent / length[:, None]
    return np.column_stack([-tangent[:, 1], tangent[:, 0]])
import pandas as pd
from scipy.ndimage import gaussian_filter


def as_text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def to_mass(points):
    return np.power(feature_log_base, points) if feature_geometry == "log" else points


def front_log_points(curves):
    """Single shoulder-position convention for images, movies and table summaries."""
    logs = curves * np.log(feature_log_base) if feature_geometry == "log" else np.log(curves)
    t = np.median(0.5 * (logs[..., 0] + logs[..., 1]), axis=1)
    r = np.median(0.5 * (logs[..., 0] - logs[..., 1]), axis=1)
    return np.column_stack([t + r, t - r])


def front_location_probability(points_geometry, valid, coordinates, mask, weights):
    """Shared native-grid front-position probability for contours and projections."""
    probability = np.zeros(mask.shape, dtype=float)
    selected_weights = weights[valid]
    if not selected_weights.size or selected_weights.sum() <= 0:
        return probability
    indices = []
    for axis, nodes in enumerate(coordinates):
        values = points_geometry[valid, axis]
        right = np.clip(np.searchsorted(nodes, values), 1, len(nodes) - 1)
        left = right - 1
        indices.append(np.where(abs(values - nodes[left]) <= abs(values - nodes[right]), left, right))
    np.add.at(probability, tuple(indices), selected_weights / selected_weights.sum())
    probability = gaussian_filter(probability, sigma=0.75, mode="constant")
    probability = np.where(mask, probability, 0.0)
    total = probability.sum()
    return probability / total if total > 0 else probability


def front_location_maps(points_geometry, valid):
    """Rank the shared front-location probability by density per physical area."""
    probability = front_location_probability(points_geometry, valid, feature_coordinates,
                                             feature_mask, posterior_weights)
    if not probability.any():
        return {}
    widths = surface_physical_widths
    density = probability / np.maximum(np.outer(*widths), np.finfo(float).tiny)
    finite = feature_mask & np.isfinite(density) & (probability > 0)
    flat = np.flatnonzero(finite)
    order = flat[np.argsort(density.ravel()[flat])[::-1]]
    cumulative = np.cumsum(probability.ravel()[order])
    regions = {}
    for level in (0.50, feature_credible_mass):
        region = np.zeros_like(feature_mask)
        stop = min(np.searchsorted(cumulative, level, side="left"), len(order) - 1)
        region.ravel()[order[:stop + 1]] = True
        regions[level] = region
    return regions


def curve_summary(curves, weights):
    """Exactly the pointwise transverse corridor used by the landscape notebook."""
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    median = weighted_quantile_axis0(curves, [0.5], weights)[0]
    normals = curve_normals(median)
    displacement = np.einsum("dpc,pc->dp", curves - median[None], normals)
    tail = (1 - feature_credible_mass) / 2
    outer_lo, inner_lo, inner_hi, outer_hi = weighted_quantile_axis0(
        displacement, [tail, 0.25, 0.75, 1 - tail], weights
    )
    bands = {}
    for level, lo, hi in ((0.50, inner_lo, inner_hi),
                          (feature_credible_mass, outer_lo, outer_hi)):
        lower = to_mass(median + np.minimum(lo, 0)[:, None] * normals)
        upper = to_mass(median + np.maximum(hi, 0)[:, None] * normals)
        bands[level] = np.vstack([lower, upper[::-1], lower[:1]])
    return to_mass(median), bands



import contourpy
from scipy.spatial import Delaunay
from matplotlib.text import Annotation
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def load_surface():
    global surface_physical_widths
    global surface_M1, surface_M2, surface_X, surface_Y, surface_density, surface_file, surface_fingerprint, surface_height_fraction, surface_lm1, surface_lm2, surface_log_range, surface_m1, surface_m2, surface_measure, surface_peak, surface_physical, surface_x, surface_y
    # ---- Read the same field used in the paper's joint landscape panel. ----
    with h5py.File(SURFACE_RESULTS_H5, "r") as surface_file:
        surface_m1 = np.asarray(surface_file["coordinates/m1"], dtype=float)
        surface_m2 = np.asarray(surface_file["coordinates/m2"], dtype=float)
        surface_density = np.asarray(
            surface_file["maps/reference_density"], dtype=float
        )
        surface_fingerprint = str(surface_file.attrs.get("fingerprint", ""))
        surface_measure = str(surface_file.attrs.get("density_measure", ""))
        surface_physical_widths = []
        for axis, grid in enumerate((surface_m1, surface_m2), start=1):
            key = f"coordinates/linear_quadrature_m{axis}"
            if key in surface_file:
                width = np.asarray(surface_file[key], dtype=float)
            else:  # Legacy nodal results may omit physical-mass quadrature.
                width = np.r_[0.5 * np.diff(grid)[0], 0.5 * (grid[2:] - grid[:-2]),
                              0.5 * np.diff(grid)[-1]]
            if width.shape != grid.shape or not np.all(np.isfinite(width) & (width > 0)):
                raise ValueError(f"Invalid physical-mass widths for coordinate {axis}.")
            surface_physical_widths.append(width)

    if surface_density.shape != (surface_m1.size, surface_m2.size):
        raise ValueError("The density shape does not match the mass coordinates.")
    if (np.any(surface_m1 <= 0) or np.any(surface_m2 <= 0)
            or np.any(np.diff(surface_m1) <= 0) or np.any(np.diff(surface_m2) <= 0)):
        raise ValueError("Mass coordinates must be positive and increasing.")

    surface_M1, surface_M2 = np.meshgrid(surface_m1, surface_m2, indexing="ij")
    # Equal-mass nodes belong to the package's ordered domain. Include their
    # saved heights in both the drawn surface and the annotation mesh.
    surface_physical = (
        (surface_M2 <= surface_M1)
        & np.isfinite(surface_density)
        & (surface_density > 0)
    )
    surface_peak = float(np.max(surface_density[surface_physical]))
    if not 0 < SURFACE_DENSITY_FLOOR < surface_peak:
        raise ValueError("Choose a positive density floor below the maximum density.")

    # Logarithms are display coordinates only. No density smoothing, rebinning,
    # segmentation, or posterior recalculation is performed.
    surface_lm1 = np.log10(surface_m1)
    surface_lm2 = np.log10(surface_m2)
    surface_x = 1.45 * (surface_lm1 - surface_lm1[0]) / np.ptp(surface_lm1)
    surface_y = (surface_lm2 - surface_lm2[0]) / np.ptp(surface_lm2)
    surface_X, surface_Y = np.meshgrid(surface_x, surface_y, indexing="ij")
    surface_log_range = np.log10(surface_peak / SURFACE_DENSITY_FLOOR)
    surface_height_fraction = np.zeros_like(surface_density)
    surface_height_fraction[surface_physical] = (
        np.log10(
            np.maximum(surface_density[surface_physical], SURFACE_DENSITY_FLOOR)
            / SURFACE_DENSITY_FLOOR
        ) / surface_log_range
    )



def draw_mass_surface(*, elevation=SURFACE_ELEVATION, azimuth=SURFACE_AZIMUTH,
                      height=SURFACE_HEIGHT, zoom=SURFACE_ZOOM,
                      labels=SURFACE_SHOW_LABELS,
                      caption=SURFACE_SHOW_CAPTION):
    """Render the native density grid; camera and lighting are visual settings."""
    with plt.rc_context({
        "text.usetex": False,
        "font.family": "DejaVu Sans",
        "figure.facecolor": SURFACE_BACKGROUND,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "savefig.facecolor": SURFACE_BACKGROUND,
        "savefig.bbox": None,
        "savefig.transparent": False,
    }):
        fig = plt.figure(figsize=(16, 9), dpi=120)

        # A faint background glow gives separation from a dark website page.
        background = fig.add_axes([0, 0, 1, 1], zorder=0)
        bx, by = np.meshgrid(np.linspace(0, 1, 640), np.linspace(0, 1, 360))
        glow = np.exp(-(((bx - 0.54) / 0.49)**2 + ((by - 0.53) / 0.48)**2))
        dark = np.asarray(to_rgb(SURFACE_BACKGROUND))
        lit = np.asarray(to_rgb("#19162d"))
        background.imshow(dark + glow[..., None] * (lit - dark),
                          extent=(0, 1, 0, 1), origin="lower", aspect="auto")
        background.set_axis_off()

        ax = fig.add_axes([-0.035, 0.115, 1.07, 0.96], projection="3d", zorder=1)
        ax.patch.set_alpha(0)
        ax.set_proj_type("persp", focal_length=1.8)
        ax.view_init(elev=elevation, azim=azimuth)
        ax.set_xlim(0, 1.45)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, height)
        ax.set_box_aspect((1.45, 1, height), zoom=zoom)
        ax.set_axis_off()

        z = np.where(surface_physical, height * surface_height_fraction, np.nan)
        colors = plt.get_cmap(SURFACE_CMAP)(0.055 + 0.93 * surface_height_fraction)
        # Transpose the ij grid so the lighting normals point upward.
        ax.plot_surface(
            surface_X.T, surface_Y.T, z.T,
            rstride=1, cstride=1,  # Matplotlib otherwise downsamples the grid.
            facecolors=colors.transpose(1, 0, 2), shade=True,
            lightsource=LightSource(azdeg=SURFACE_LIGHT_AZIMUTH,
                                    altdeg=SURFACE_LIGHT_ALTITUDE),
            linewidth=0, edgecolor="none", antialiased=False, clip_on=False,
        )

        # Delicate floor axes, without a box or grid obscuring the surface.
        if labels:
            axis_color, label_color = "#696276", "#bbb3c8"
            ax.plot([0, 1.45], [-0.025, -0.025], [-0.012, -0.012],
                    color=axis_color, lw=0.65, alpha=0.65, clip_on=False)
            ax.plot([1.48, 1.48], [0, 1], [-0.012, -0.012],
                    color=axis_color, lw=0.65, alpha=0.65, clip_on=False)
            for mass in (1, 3, 10, 30, 100):
                if surface_m1[0] <= mass <= surface_m1[-1]:
                    x = 1.45 * (np.log10(mass) - surface_lm1[0]) / np.ptp(surface_lm1)
                    ax.text(x, -0.060, -0.012, str(mass), color=label_color,
                            fontsize=9, ha="center", va="top")
                if surface_m2[0] <= mass <= surface_m2[-1]:
                    y = (np.log10(mass) - surface_lm2[0]) / np.ptp(surface_lm2)
                    ax.text(1.53, y, -0.012, str(mass), color=label_color,
                            fontsize=9, ha="left", va="center")
            ax.text(0.70, -0.155, -0.010, r"$m_1\ [M_\odot]$",
                    color="#e2dce9", fontsize=13, ha="center")
            ax.text(1.66, 0.48, -0.010, r"$m_2\ [M_\odot]$",
                    color="#e2dce9", fontsize=13, ha="center")

        if caption:
            fig.text(0.055, 0.045,
                     SURFACE_TITLE,
                     color="#cbc3d6", fontsize=10, weight="medium")
            fig.text(0.055, 0.023,
                     "Logarithmic mass coordinates and density height",
                     color="#827c94", fontsize=8)
    return fig



def load_catalogue():
    global catalogue, curves, endpoints, f, feature, feature_coordinates, feature_credible_mass, feature_geometry, feature_log_base, feature_mask, feature_package_version, features, group, identifier, key, kind, log_curves, log_points, mass, paper_display_names, paper_names, points, points_geometry, posterior_weights, present, r, result, root, selected, t, valid
    # Read every catalogue entry, one at a time; retain summaries rather than all
    # 8,000-draw arrays. Nothing is filtered by recovery probability or paper ID.
    features = {}
    with h5py.File(SURFACE_RESULTS_H5, "r") as result:
        feature_geometry = as_text(result.attrs["analysis_geometry"])
        feature_log_base = float(result.attrs["log_base"])
        feature_credible_mass = float(result.attrs["credible_mass"])
        feature_package_version = as_text(result.attrs.get("package_version", ""))
        posterior_weights = np.asarray(result["posterior/weights"], dtype=float)
        posterior_weights /= posterior_weights.sum()
        feature_mask = np.asarray(result["coordinates/mask"], dtype=bool)
        feature_coordinates = tuple(
            np.log(mass) / np.log(feature_log_base) if feature_geometry == "log" else mass
            for mass in (surface_m1, surface_m2)
        )
        for root in ("features", "shoulders", "events"):
            if root not in result:
                continue
            for identifier, group in result[root].items():
                if not isinstance(group, h5py.Group):
                    continue
                key = f"{root}/{identifier}"
                kind = as_text(group.attrs.get("type", root.rstrip("s")))
                present = np.asarray(group["present"], dtype=bool)
                feature = dict(key=key, ID=identifier, kind=kind, group=root,
                               support=float(posterior_weights[present].sum()),
                               center=None, curve=None, regions={}, bands={},
                               reference_region=None, reference_only=False,
                               position="unavailable", uncertainty="not saved",
                               status=as_text(group.attrs.get("status", "")))

                if root == "events":
                    # The event group does not store its draw-level curves. Do not
                    # invent an event HPD by joining differently selected arm draws.
                    if "reference_curve_geometry" in group:
                        feature["curve"] = to_mass(np.asarray(
                            group["reference_curve_geometry"], dtype=float))
                        feature["reference_only"] = True
                        feature["position"] = "reference connector"
                        feature["uncertainty"] = "not saved; select member arms for their corridors"
                    feature["status"] = "composite of " + as_text(group.attrs.get("arms", ""))

                elif kind == "shoulder":
                    if feature_package_version not in ("0.8.6", "0.8.8", "0.9.0", "1.0.0"):
                        raise ValueError("Verify the front-location recipe for this package version.")
                    curves = np.asarray(group["curves_geometry"], dtype=float)
                    valid = (present & np.asarray(group["curve_available"], dtype=bool)
                             & np.all(np.isfinite(curves), axis=(1, 2)))
                    if np.any(valid):
                        log_points = front_log_points(curves[valid])
                        points_geometry = np.full((len(posterior_weights), 2), np.nan)
                        points_geometry[valid] = (log_points / np.log(feature_log_base)
                                                  if feature_geometry == "log" else np.exp(log_points))
                        feature["center"] = weighted_quantile(
                            np.exp(log_points), 0.5, posterior_weights[valid])
                        feature["regions"] = front_location_maps(points_geometry, valid)
                        feature["position"] = "front point: per-draw median t and r"
                        feature["uncertainty"] = "front-position HPD"

                elif kind in ("ridge", "valley") and "curves_geometry" in group:
                    curves = np.asarray(group["curves_geometry"], dtype=float)
                    endpoints = np.asarray(group["topology_endpoints_geometry"], dtype=float).reshape(-1, 2, 2)
                    valid = (present & np.asarray(group["curve_available"], dtype=bool)
                             & np.all(np.isfinite(curves), axis=(1, 2))
                             & np.all(np.isfinite(endpoints), axis=(1, 2)))
                    if np.any(valid):
                        selected = curves[valid].copy()
                        selected[:, 0] = endpoints[valid, 0]
                        selected[:, -1] = endpoints[valid, 1]
                        feature["curve"], feature["bands"] = curve_summary(
                            selected, posterior_weights[valid])
                        feature["position"] = "median trajectory; topological endpoints"
                        feature["uncertainty"] = "pointwise transverse corridor (not joint HPD)"

                elif "location_geometry" in group:
                    points = to_mass(np.asarray(group["location_geometry"], dtype=float))
                    valid = present & np.all(np.isfinite(points), axis=1)
                    if np.any(valid):
                        feature["center"] = weighted_quantile(points[valid], 0.5,
                                                              posterior_weights[valid])
                        feature["position"] = {"peak": "local maximum", "pit": "local minimum",
                                               "plateau": "plateau location"}.get(kind, "saved location")
                    if "location_hpd_50" in group and "location_hpd_credible" in group:
                        feature["regions"] = {
                            0.50: np.asarray(group["location_hpd_50"], dtype=bool),
                            feature_credible_mass: np.asarray(group["location_hpd_credible"], dtype=bool)}
                        feature["uncertainty"] = "saved location HPD"
                    elif "reference_region_mask" in group:
                        feature["reference_region"] = np.asarray(group["reference_region_mask"], dtype=bool)
                        feature["uncertainty"] = "reference boundary only; no location HPD saved"
                features[key] = feature

    # Stable catalogue IDs identify features in every product. Display names
    # come from the user's view; opening a particular dataset adds no aliases.
    paper_names = {}
    paper_display_names = {}

    catalogue = pd.DataFrame([
        {"key": key, "label": paper_display_names.get(key, f["ID"]),
         "type": f["kind"], "group": f["group"],
         "recovery_%": round(100 * f["support"], 2), "position": f["position"],
         "uncertainty": f["uncertainty"], "status": f["status"]}
        for key, f in features.items()
    ])


def level_enabled(level, opts):
    return ((SHOW_LEVEL50 and opts.get("level50", True)) if level == .5
            else (SHOW_LEVELOUTER and opts.get("levelouter", True)))

def shown_levels(selection):
    levels=[]
    if not SHOW_UNCERTAINTY:
        return levels
    for level,style in ((.5,"-"),(feature_credible_mass,"--")):
        if any(FEATURE_OPTIONS.get(k,{}).get("uncertainty",True)
               and level_enabled(level,FEATURE_OPTIONS.get(k,{}))
               and (level in features[k]["regions"] or level in features[k]["bands"])
               for k in selection):
            levels.append((level,style))
    return levels


def label_settings(feature, opts):
    """Individual choices override class choices, which override global defaults."""
    settings = dict(labels=True, show_name=LABEL_SHOW_NAME, position=LABEL_POSITION,
                    probabilities=LABEL_PROBABILITIES, strength=LABEL_STRENGTH)
    settings.update(CLASS_LABEL_OPTIONS.get(feature["kind"], {}))
    for field in ("show_name", "position", "probabilities", "strength"):
        if opts.get(field) is not None:
            settings[field] = opts[field]
    visibility = opts.get("labels", "inherit")
    if visibility in ("show", "hide"):
        settings["labels"] = visibility == "show"
    elif visibility is False:  # Also accept legacy in-memory options.
        settings["labels"] = False
    return settings


def feature_label(key, feature, opts):
    settings = label_settings(feature, opts)
    if not settings["labels"]:
        return ""
    label = (display_label(opts, feature["ID"], LABEL_OVERRIDES.get(key, feature["ID"]))
             if settings["show_name"] else "")
    position_mode = settings["position"]
    if position_mode != "off" and feature.get("geometry") is not None:
        position = format_geometry(feature, intervals=position_mode == "interval", tex=True)
        # Endpoint intervals are long: keep the first endpoint beside the name
        # and the arrow/second endpoint on the next line.
        if position_mode == "interval" and feature.get("geometry_90") is not None:
            position = position.replace(r"\rightarrow", "$\n$" + r"\rightarrow\,")
        label += (": " if label else "") + "$" + position + r"\,M_\odot$"
    rows = [label] if label else []
    for field in settings["probabilities"]:
        value = feature.get(field)
        if value is not None:
            symbol = field.removeprefix("P_")
            rows.append(r"$P_{\mathrm{" + symbol + r"}}=" + f"{100*value:.1f}" + r"\%$")
    strength_mode = settings["strength"]
    strength = feature.get("strength")
    if strength_mode != "off" and strength is not None:
        symbol = {"A_P":r"A_{\rm P}", "A_V":r"A_{\rm V}",
                  "Delta_alpha":r"\Delta\alpha"}[feature["strength_symbol"]]
        lo, median, hi = strength
        value = f"{median:.3g}"
        if strength_mode == "interval":
            value += f"^{{+{hi-median:.3g}}}_{{-{median-lo:.3g}}}"
        rows.append("$" + symbol + "=" + value + "$")
    return "\n".join(rows)

def initialize(path, settings, *, mesh=True):
    global SURFACE_RESULTS_H5, surface_triangles, surface_vertex_heights, LABEL_OVERRIDES
    SURFACE_RESULTS_H5 = Path(path)
    # Validated settings only; the server never accepts executable Python.
    globals().update(settings)
    load_surface()
    load_catalogue()
    LABEL_OVERRIDES = dict(paper_names)
    surface_triangles = (Delaunay(np.column_stack([surface_X[surface_physical], surface_Y[surface_physical]]))
                         if mesh else None)
    surface_vertex_heights = surface_height_fraction[surface_physical] if mesh else None

def surface_xyz(masses):
    """Lift a mass-plane line onto v1's height field; no density re-estimation."""
    masses = np.asarray(masses, dtype=float)
    logs = np.log10(np.maximum(masses, np.finfo(float).tiny))
    x = 1.45 * (logs[:, 0] - surface_lm1[0]) / np.ptp(surface_lm1)
    y = (logs[:, 1] - surface_lm2[0]) / np.ptp(surface_lm2)
    xy = np.column_stack([x, y])
    z = np.full(len(xy), np.nan)
    finite = np.all(np.isfinite(xy), axis=1)
    simplex = np.full(len(xy), -1, dtype=int)
    # Numerical tolerance retains vertices lying exactly on the mesh boundary.
    simplex[finite] = surface_triangles.find_simplex(xy[finite], tol=1e-10)
    inside = simplex >= 0
    transform = surface_triangles.transform[simplex[inside]]
    bary = np.einsum("nij,nj->ni", transform[:, :2], xy[inside] - transform[:, 2])
    bary = np.column_stack([bary, 1 - bary.sum(axis=1)])
    values = surface_vertex_heights[surface_triangles.simplices[simplex[inside]]]
    z[inside] = SURFACE_HEIGHT * np.sum(bary * values, axis=1)
    z += 0.001 * SURFACE_HEIGHT  # Rendering offset only, to avoid z-fighting.
    visible = (np.all(np.isfinite(masses), axis=1) & (masses[:, 1] <= masses[:, 0])
               & (masses[:, 0] >= surface_m1[0]) & (masses[:, 0] <= surface_m1[-1])
               & (masses[:, 1] >= surface_m2[0]) & (masses[:, 1] <= surface_m2[-1]))
    xyz = np.column_stack([x, y, z])
    xyz[~visible] = np.nan
    return xyz


def surface_line(ax, masses, color, style="-", width=1.25, alpha=1.0):
    """Subdivide line segments only so the drawn line follows surface curvature."""
    masses = np.asarray(masses, dtype=float)
    if len(masses) < 2:
        return
    logs = np.log10(masses)
    step = 0.5 * min(np.min(np.diff(surface_lm1)), np.min(np.diff(surface_lm2)))
    pieces = []
    for a, b in zip(logs[:-1], logs[1:]):
        if np.all(np.isfinite([a, b])):
            count = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
            pieces.append(np.linspace(a, b, count, endpoint=False))
        else:
            pieces.append(np.full((1, 2), np.nan))
    dense = np.vstack(pieces + [logs[-1:]])
    xyz = surface_xyz(10 ** dense)
    ax.plot(*xyz.T, color=color, ls=style, lw=width, alpha=alpha,
            zorder=15, clip_on=False, solid_capstyle="round")


def mask_lines(region):
    """March the saved native-grid mask at 0.5; retain every contour component."""
    return [10 ** line for line in contourpy.contour_generator(
        x=surface_lm1, y=surface_lm2, z=region.astype(float).T).lines(0.5)]


def shade_surface_cells(ax, cells, color, alpha):
    """Tint native surface faces; no change to the grid, density or statistics."""
    native = (surface_physical[:-1, :-1] & surface_physical[1:, :-1]
              & surface_physical[1:, 1:] & surface_physical[:-1, 1:])
    ii, jj = np.where(cells & native)
    if not len(ii):
        return
    nodes = np.stack([surface_X, surface_Y,
                      SURFACE_HEIGHT * (surface_height_fraction + 0.0007)], axis=-1)
    faces = np.stack([nodes[ii, jj], nodes[ii+1, jj],
                      nodes[ii+1, jj+1], nodes[ii, jj+1]], axis=1)
    ax.add_collection3d(Poly3DCollection(faces, facecolors=color, alpha=alpha,
                                        linewidth=0, edgecolors="none",
                                        zorder=10, clip_on=False))


class SurfaceLabel(Annotation):
    """A screen-offset label whose anchor follows the 3D camera at every draw."""
    def __init__(self, text, xyz, ax, **kwargs):
        self.xyz = xyz
        self.surface_axes = ax
        super().__init__(text, xy=(0, 0), xycoords="data", **kwargs)

    def draw(self, renderer):
        x, y, _ = proj3d.proj_transform(*self.xyz, self.surface_axes.get_proj())
        self.xy = (x, y)
        super().draw(renderer)


def add_feature_overlays(fig, selection):
    """Add overlays to the existing v1 figure. An empty selection is a no-op."""
    if not selection:
        return []
    ax = next(a for a in fig.axes if a.name == "3d")
    # Keep annotation lines and translucent tints readable on the existing mesh.
    ax.computed_zorder = False
    summaries = []
    log_centres = np.stack(np.meshgrid(
        0.5 * (surface_lm1[:-1] + surface_lm1[1:]),
        0.5 * (surface_lm2[:-1] + surface_lm2[1:]), indexing="ij"), axis=-1)

    for key in selection:
        f = features[key]
        opts = FEATURE_OPTIONS.get(key, {})
        color = opts.get("color") or FEATURE_COLORS.get(f["kind"], "#f2ecff")
        contour_color = opts.get("contour_color", CONTOUR_COLOR) or color
        curve, center = f["curve"], f["center"]
        if SHOW_UNCERTAINTY and opts.get("uncertainty", True):
            for level, region in sorted(f["regions"].items(), reverse=True):
                if not level_enabled(level, opts):
                    continue
                for line in mask_lines(region):
                    surface_line(ax, line, contour_color, "-" if level == .5 else "--",
                                 FEATURE_LINE_WIDTH, .98 if level == .5 else .78)
                if SHADE_OTHER_REGIONS and opts.get("shade", True):
                    cells = (region[:-1, :-1].astype(int) + region[1:, :-1]
                             + region[1:, 1:] + region[:-1, 1:]) >= 2
                    shade_surface_cells(ax, cells, color, .08 if level == .5 else .04)
            for level, polygon in sorted(f["bands"].items(), reverse=True):
                if not level_enabled(level, opts):
                    continue
                surface_line(ax, polygon, contour_color, "-" if level == .5 else "--",
                             FEATURE_LINE_WIDTH * .8, .8 if level == .5 else .55)
                if (opts.get("shade", True) and ((f["kind"] == "valley" and SHOW_VALLEY_SHADING)
                        or (f["kind"] != "valley" and SHADE_OTHER_REGIONS))):
                    cells = MplPath(np.log10(polygon)).contains_points(
                        log_centres.reshape(-1, 2)).reshape(log_centres.shape[:2])
                    shade_surface_cells(ax, cells, color, .16 if level == .5 else .07)
            if f["reference_region"] is not None:
                for line in mask_lines(f["reference_region"]):
                    surface_line(ax, line, contour_color, ":", FEATURE_LINE_WIDTH)

        if curve is not None:
            if SHOW_GEOMETRY and opts.get("geometry", True):
                surface_line(ax, curve, color, ":" if f["reference_only"] else "--",
                             FEATURE_LINE_WIDTH * 1.6)
            # This is only a label anchor on the trajectory, never a valley centroid.
            xyz_curve = surface_xyz(curve)
            finite = np.flatnonzero(np.all(np.isfinite(xyz_curve), axis=1))
            anchor = xyz_curve[finite[len(finite)//2]] if len(finite) else None
        elif center is not None:
            xyz = surface_xyz(np.asarray(center)[None])[0]
            anchor = xyz if np.all(np.isfinite(xyz)) else None
            if anchor is not None and SHOW_GEOMETRY and opts.get("geometry", True):
                marker = {"peak": "^", "pit": "v", "shoulder": "s",
                          "plateau": "D"}.get(f["kind"], "o")
                ax.plot(*anchor, marker=marker, markersize=6.5, linestyle="none",
                        markerfacecolor=SURFACE_BACKGROUND, markeredgecolor=color,
                        markeredgewidth=1.3, zorder=18, clip_on=False)
        else:
            anchor = None

        label_text = feature_label(key, f, opts) if SHOW_FEATURE_LABELS and anchor is not None else ""
        if label_text:
            offset = opts.get("offset", LABEL_OFFSETS.get(key, (15, 18)))
            label = SurfaceLabel(
                label_text, anchor, ax,
                xytext=offset, textcoords="offset points", color=color,
                fontsize=FEATURE_LABEL_SIZE, va="center",
                ha="left" if offset[0] >= 0 else "right",
                bbox=dict(boxstyle="round,pad=0.18", fc=SURFACE_BACKGROUND,
                          ec="none", alpha=.65),
                arrowprops=dict(arrowstyle="-", color=color, lw=.65, alpha=.8),
                annotation_clip=False, clip_on=False, zorder=25)
            ax.add_artist(label)
        summaries.append({"key": key, "visible_anchor": anchor is not None,
                          "position": f["position"], "uncertainty": f["uncertainty"]})

    if SHOW_FEATURE_KEY and SHOW_UNCERTAINTY:
        handles = [Line2D([], [], color="#c9c1d6", lw=1.3, ls=style,
                          label=f"{100*level:g}%")
                   for level, style in shown_levels(selection)]
        if any(FEATURE_OPTIONS.get(k,{}).get("uncertainty",True) and (features[k]["reference_only"] or features[k]["reference_region"] is not None)
               for k in selection):
            handles.append(Line2D([], [], color="#c9c1d6", lw=1.3, ls=":", label="Reference"))
        fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(.955, .016),
                   frameon=False, labelcolor="#c9c1d6", fontsize=9,
                   ncols=max(1,len(handles)), handlelength=2)
    return summaries

import hashlib
from tqdm.auto import tqdm


def read_movie_data(selection):
    """Load only the chosen densities and their aligned feature records."""
    if not DENSITY_H5.is_file():
        raise FileNotFoundError(
            f"Set DENSITY_H5 to the original density-draw file: {DENSITY_H5}. "
            "results.h5 does not contain the individual density surfaces.")
    with h5py.File(SURFACE_RESULTS_H5, "r") as result, h5py.File(DENSITY_H5, "r") as source:
        p = source[DENSITY_DATASET]
        number = posterior_weights.size
        if p.shape != (number, surface_m1.size, surface_m2.size):
            raise ValueError("Input density shape/draw count differs from results.h5.")
        for name, expected in ((INPUT_M1_DATASET, surface_m1), (INPUT_M2_DATASET, surface_m2)):
            if not np.array_equal(source[name][:], expected):
                raise ValueError(f"Input grid {name!r} differs from results.h5.")
        input_mask = (np.asarray(source[INPUT_MASK_DATASET], dtype=bool)
                      if INPUT_MASK_DATASET in source else surface_M2 <= surface_M1)
        if not np.array_equal(input_mask, feature_mask):
            raise ValueError("The input mask differs from the mask used in the feature analysis.")
        weights = (np.asarray(source[INPUT_WEIGHTS_DATASET], dtype=float)
                   if INPUT_WEIGHTS_DATASET in source else np.full(number, 1 / number))
        if (weights.shape != (number,) or not np.all(np.isfinite(weights))
                or np.any(weights < 0) or weights.sum() <= 0):
            raise ValueError("Invalid input posterior weights.")
        weights /= weights.sum()
        if not np.allclose(weights, posterior_weights, rtol=1e-12, atol=1e-15):
            raise ValueError("Input posterior weights differ from results.h5.")

        metadata = {}
        for saved, original, label in (("chain_id", INPUT_CHAIN_DATASET, "chain_id"),):
            if f"posterior/{saved}" in result:
                if original not in source:
                    raise ValueError(f"Set the input {label} dataset name: {original!r} was not found.")
                values = np.asarray(source[original])
                expected = np.asarray(result[f"posterior/{saved}"])
                if values.shape != (number,) or not np.array_equal(values, expected, equal_nan=True):
                    raise ValueError(f"The input {label} values/order do not match the feature records.")
                metadata[label] = values

        from .parameters import result_parameters, density_parameters, match_parameters
        saved_parameters = result_parameters(result)
        supplied_parameters = density_parameters(source, number, dict(
            m1=INPUT_M1_DATASET, m2=INPUT_M2_DATASET, mask=INPUT_MASK_DATASET,
            weights=INPUT_WEIGHTS_DATASET, chain=INPUT_CHAIN_DATASET, density=DENSITY_DATASET))
        match_parameters(saved_parameters, supplied_parameters, INPUT_PARAMETER_DATASET)
        metadata.update({key: record["values"] for key, record in saved_parameters.items()})

        # Reproduce the package's saved 16-draw source signature, where available.
        signature = as_text(result.attrs.get("topology_sample_signature", ""))
        if signature:
            digest = hashlib.sha256(b"posterior-landscape-topology-sample-v1")
            def update_hash(values, dtype):
                array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
                digest.update(str(array.shape).encode("ascii"))
                digest.update(array.tobytes())
            digest.update(str(tuple(p.shape)).encode("ascii"))
            update_hash(surface_m1, "<f8"); update_hash(surface_m2, "<f8")
            update_hash(input_mask, np.uint8); update_hash(weights, "<f8")
            check_indices = np.unique(np.linspace(0, number - 1, min(16, number)).astype(int))
            update_hash(check_indices, "<i8")
            for index in check_indices:
                update_hash(p[int(index)], "<f8")
            if digest.hexdigest() != signature:
                raise ValueError("This density file does not match the source signature in results.h5.")

        if DRAW_INDICES is None:
            if int(N_DRAWS) != N_DRAWS or not 1 <= N_DRAWS <= np.count_nonzero(weights):
                raise ValueError("N_DRAWS must be an integer within the positive-weight draw count.")
            indices = np.random.default_rng(RANDOM_SEED).choice(
                number, size=int(N_DRAWS), replace=False, p=weights)
        else:
            values = np.asarray(DRAW_INDICES)
            if (values.ndim != 1 or not values.size or not np.all(np.isfinite(values))
                    or not np.all(values == np.floor(values))):
                raise ValueError("DRAW_INDICES must be a nonempty list of integer draw indices.")
            indices = values.astype(int)
            if np.any(indices < 0) or np.any(indices >= number) or np.any(weights[indices] <= 0):
                raise ValueError("DRAW_INDICES includes an invalid or zero-weight draw.")

        input_measure = as_text(result.attrs["input_density_measure"])
        output_measure = as_text(result.attrs["feature_measure"])
        jacobian = np.outer(surface_m1, surface_m2) * np.log(feature_log_base)**2
        factor = (np.ones_like(jacobian) if input_measure == output_measure else
                  jacobian if input_measure == "linear" else 1 / jacobian)
        input_norm = np.asarray(result["posterior/input_normalization"], dtype=float)
        feature_norm = np.asarray(result["posterior/feature_normalization"], dtype=float)
        quadrature = np.outer(result["coordinates/quadrature_m1"][:],
                              result["coordinates/quadrature_m2"][:])
        fields = np.empty((len(indices), *surface_density.shape), dtype=float)
        for k, index in enumerate(tqdm(indices, desc="Loading posterior surfaces")):
            raw = np.asarray(p[int(index)], dtype=float)
            if not np.all(np.isfinite(raw[input_mask])) or np.any(raw[input_mask] < 0):
                raise ValueError(f"Invalid density values in draw {index}.")
            scale = input_norm[index] * feature_norm[index]
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid saved normalization for draw {index}.")
            field = np.where(input_mask, raw * factor / scale, 0.0)
            if not np.isclose(np.sum(field * quadrature), 1.0, rtol=1e-7, atol=1e-9):
                raise ValueError(f"Saved normalization does not match input draw {index}.")
            fields[k] = field

        # h5py requires increasing indices; restore the chosen movie order after reading.
        sorted_indices, inverse = np.unique(indices, return_inverse=True)
        def selected(dataset):
            return np.asarray(dataset[sorted_indices])[inverse]
        tracks = {}
        for key in selection:
            group = result[key]
            f = features[key]
            present = selected(group["present"]).astype(bool)
            valid = present.copy()
            points = curves = None
            if f["group"] == "events":
                # Only reference curves are saved for these composite groups.
                valid[:] = False
            elif f["kind"] == "shoulder":
                front = selected(group["curves_geometry"]).astype(float)
                valid &= (selected(group["curve_available"]).astype(bool)
                          & np.all(np.isfinite(front), axis=(1, 2)))
                points = np.exp(front_log_points(front))
            elif f["kind"] in ("valley", "ridge") and "curves_geometry" in group:
                curves_geometry = selected(group["curves_geometry"]).astype(float)
                endpoints = selected(group["topology_endpoints_geometry"]).reshape(-1, 2, 2)
                valid &= (selected(group["curve_available"]).astype(bool)
                          & np.all(np.isfinite(curves_geometry), axis=(1, 2))
                          & np.all(np.isfinite(endpoints), axis=(1, 2)))
                curves_geometry[:, 0] = endpoints[:, 0]
                curves_geometry[:, -1] = endpoints[:, 1]
                curves = to_mass(curves_geometry)
            elif "location_geometry" in group:
                points = to_mass(selected(group["location_geometry"]).astype(float))
                valid &= np.all(np.isfinite(points), axis=1)
            else:
                valid[:] = False
            if points is not None:
                valid &= (np.all(np.isfinite(points), axis=1)
                          & (points[:, 1] <= points[:, 0]) & (points[:, 1] > 0))
            tracks[key] = dict(present=present, valid=valid, points=points, curves=curves)

    rows = {"movie_draw": np.arange(1, len(indices)+1), "source_draw_index": indices,
            "posterior_weight": weights[indices]}
    rows.update({name: values[indices] for name, values in metadata.items()})
    draw_table = pd.DataFrame(rows)
    presence = pd.DataFrame([
        dict(movie_draw=k+1, source_draw_index=int(index), feature=key,
             present=bool(track["present"][k]), geometry_available=bool(track["valid"][k]))
        for k, index in enumerate(indices) for key, track in tracks.items()])
    ceiling = float(max(np.max(surface_density), np.max(fields))) if DENSITY_CEILING is None else float(DENSITY_CEILING)
    if not np.isfinite(ceiling) or ceiling < max(np.max(surface_density), np.max(fields)):
        raise ValueError("DENSITY_CEILING must cover the median and every selected draw; no clipping is applied.")
    if ceiling <= SURFACE_DENSITY_FLOOR:
        raise ValueError("Density ceiling must exceed the display floor.")
    domain = (surface_M2 <= surface_M1) & feature_mask & (
        (surface_density > 0) | np.any(fields > 0, axis=0))
    return dict(indices=indices, fields=fields, tracks=tracks, draws=draw_table,
                presence=presence, ceiling=ceiling, domain=domain, source_signature=signature)

from dataclasses import dataclass


@dataclass(frozen=True)
class MovieFrame:
    phase: str
    left: int           # -1 is the posterior median; other values index chosen draws.
    right: int
    weight: float


def movie_timeline(number_draws):
    """Frame-exact timing, including every chosen draw and both median endpoints."""
    if not 0 <= SMOOTHNESS <= 1:
        raise ValueError("SMOOTHNESS must be between 0 and 1.")
    if INTERPOLATION_CURVE not in ("cosine", "linear"):
        raise ValueError("INTERPOLATION_CURVE must be 'cosine' or 'linear'.")
    durations = np.asarray([INTRO_SECONDS, OSCILLATION_SECONDS, OUTRO_SECONDS], dtype=float)
    if (not np.all(np.isfinite(durations)) or np.any(durations < 0)
            or OSCILLATION_SECONDS <= 0 or not np.isfinite(PLAYBACK_SPEED) or PLAYBACK_SPEED <= 0):
        raise ValueError("Use nonnegative durations, a positive oscillation duration and speed.")
    if int(MOVIE_FPS) != MOVIE_FPS or MOVIE_FPS < 1:
        raise ValueError("MOVIE_FPS must be a positive integer.")
    opening, moving, closing = np.rint(durations / PLAYBACK_SPEED * MOVIE_FPS).astype(int)
    minimum = number_draws if SMOOTHNESS == 0 else number_draws + 2
    if moving < minimum:
        raise ValueError("Too few moving frames for all draws. Increase OSCILLATION_SECONDS/FPS, "
                         "reduce PLAYBACK_SPEED, or choose fewer draws.")
    frames = [MovieFrame("opening", -1, -1, 0.0)] * opening
    if SMOOTHNESS == 0:
        # All frames in the middle section are actual normalized posterior draws.
        for j in range(moving):
            k = min(j * number_draws // moving, number_draws - 1)
            frames.append(MovieFrame("draws", k, k, 0.0))
    else:
        anchors = np.r_[-1, np.arange(number_draws), -1]
        knots = np.rint(np.linspace(0, moving - 1, len(anchors))).astype(int)
        for j in range(moving):
            s = min(np.searchsorted(knots, j, side="right") - 1, len(anchors)-2)
            u = (j-knots[s]) / (knots[s+1]-knots[s])
            # The middle SMOOTHNESS fraction morphs; remaining time holds endpoints.
            v = np.clip((u - (1-SMOOTHNESS)/2) / SMOOTHNESS, 0.0, 1.0)
            weight = float(v if INTERPOLATION_CURVE == "linear" else (1-np.cos(np.pi*v))/2)
            frames.append(MovieFrame("draws", int(anchors[s]), int(anchors[s+1]), weight))
    frames += [MovieFrame("closing", -1, -1, 0.0)] * closing
    return frames


def frame_density(frame, data):
    """Convex density interpolation on the unchanged grid, before log height."""
    left = surface_density if frame.left == -1 else data["fields"][frame.left]
    if frame.left == frame.right or frame.weight == 0:
        return left
    right = surface_density if frame.right == -1 else data["fields"][frame.right]
    if frame.weight == 1:
        return right
    return (1-frame.weight) * left + frame.weight * right


def frame_feature(key, frame, data):
    """Measured positions at anchors; visual position interpolation between them."""
    f = features[key]
    track = data["tracks"][key]
    def at(k):
        if k == -1:
            geometry = f["curve"] if f["curve"] is not None else f["center"]
            return geometry, geometry is not None
        if not track["valid"][k]:
            return None, False
        return (track["curves"][k] if track["curves"] is not None else track["points"][k]), True
    left, left_valid = at(frame.left)
    right, right_valid = at(frame.right)
    w = frame.weight
    if not left_valid and not right_valid:
        return None, 0.0
    if left_valid and right_valid:
        geometry = left if w == 0 else right if w == 1 else np.exp(
            (1-w)*np.log(left) + w*np.log(right))
        alpha = 1.0
    elif left_valid:
        geometry, alpha = left, 1-w
    else:
        geometry, alpha = right, w
    item = dict(f, center=None, curve=None, regions={}, bands={}, reference_region=None)
    item["curve" if np.ndim(geometry) == 2 else "center"] = geometry
    return item, float(alpha)


class LandscapeMovie:
    """Reuse v2's figure and overlays; update only the native mesh and annotations."""
    def __init__(self, data, selection, width=MOVIE_WIDTH):
        global surface_physical, surface_height_fraction, surface_log_range
        global surface_triangles, surface_vertex_heights
        self.data, self.selection = data, selection
        self.original_field_state = (surface_physical, surface_height_fraction, surface_log_range,
                                     surface_triangles, surface_vertex_heights)
        surface_physical = data["domain"]
        surface_log_range = np.log10(data["ceiling"] / SURFACE_DENSITY_FLOOR)
        surface_height_fraction = np.where(surface_physical,
            np.log10(np.maximum(surface_density, SURFACE_DENSITY_FLOOR) /
                     SURFACE_DENSITY_FLOOR) / surface_log_range, 0.0)
        surface_triangles = Delaunay(np.column_stack([
            surface_X[surface_physical], surface_Y[surface_physical]]))
        surface_vertex_heights = surface_height_fraction[surface_physical]
        self.fig = draw_mass_surface(
            elevation=SURFACE_ELEVATION, azimuth=SURFACE_AZIMUTH, height=SURFACE_HEIGHT,
            zoom=SURFACE_ZOOM, labels=SURFACE_SHOW_LABELS, caption=SURFACE_SHOW_CAPTION)
        self.fig.set_dpi(width / 16)
        self.ax = self.fig.axes[-1]
        self.ax.computed_zorder = False
        self.mesh = self.ax.collections[0]
        self.dynamic_artists = []
        self.status = self.fig.text(.945, .066, "", ha="right", fontsize=8,
                                    color="#aaa3b9", visible=SHOW_MOVIE_STATUS)
        self.last_key = None
        self.last_pixels = None
        self.light = LightSource(azdeg=SURFACE_LIGHT_AZIMUTH, altdeg=SURFACE_LIGHT_ALTITUDE)
        self.legend = None
        if SHOW_FEATURE_KEY and SHOW_UNCERTAINTY and selection:
            handles = [Line2D([], [], color="#c9c1d6", lw=1.3, ls=style,
                              label=f"{100*level:g}%")
                       for level, style in shown_levels(selection)]
            if any(FEATURE_OPTIONS.get(k,{}).get("uncertainty",True) and (features[k]["reference_only"] or features[k]["reference_region"] is not None)
                   for k in selection):
                handles.append(Line2D([], [], color="#c9c1d6", ls=":", label="Reference"))
            self.legend = self.fig.legend(handles=handles, loc="lower right",
                bbox_to_anchor=(.955,.016), frameon=False, labelcolor="#c9c1d6",
                fontsize=9, ncols=max(1,len(handles)), handlelength=2)

    def _overlay(self, key, item, alpha):
        global features, SHOW_FEATURE_KEY
        if item is None or alpha <= 0:
            return
        original_features, original_key = features, SHOW_FEATURE_KEY
        before = set(self.ax.get_children())
        try:
            features, SHOW_FEATURE_KEY = {key:item}, False
            add_feature_overlays(self.fig, [key])
        finally:
            features, SHOW_FEATURE_KEY = original_features, original_key
        added = set(self.ax.get_children()) - before
        for artist in added:
            base_alpha = artist.get_alpha()
            artist.set_alpha(alpha * (1 if base_alpha is None else base_alpha))
            if isinstance(artist, Annotation):
                if artist.arrow_patch is not None:
                    artist.arrow_patch.set_alpha(.8 * alpha)
                if artist.get_bbox_patch() is not None:
                    artist.get_bbox_patch().set_alpha(.65 * alpha)
        self.dynamic_artists.extend(added)

    def render(self, frame):
        global surface_height_fraction, surface_vertex_heights
        # Cache repeated holds; the density/geometry is not recomputed per held frame.
        if frame.left == frame.right or frame.weight == 0:
            key = (frame.phase, frame.left)
        elif frame.weight == 1:
            key = (frame.phase, frame.right)
        else:
            key = (frame.phase, frame.left, frame.right, frame.weight)
        if key == self.last_key:
            return self.last_pixels
        density = frame_density(frame, self.data)
        surface_height_fraction = np.where(surface_physical,
            np.log10(np.maximum(density, SURFACE_DENSITY_FLOOR) /
                     SURFACE_DENSITY_FLOOR) / surface_log_range, 0.0)
        surface_vertex_heights = surface_height_fraction[surface_physical]
        self.mesh.remove()
        z = np.where(surface_physical, SURFACE_HEIGHT * surface_height_fraction, np.nan)
        colors = plt.get_cmap(SURFACE_CMAP)(.055 + .93*surface_height_fraction)
        self.mesh = self.ax.plot_surface(surface_X.T, surface_Y.T, z.T,
            rstride=1, cstride=1, facecolors=colors.transpose(1,0,2),
            shade=True, lightsource=self.light, linewidth=0, edgecolor="none",
            antialiased=False, clip_on=False, zorder=1)
        for artist in self.dynamic_artists:
            artist.remove()
        self.dynamic_artists.clear()
        median_alpha = ((1-frame.weight) * (frame.left == -1)
                        + frame.weight * (frame.right == -1))
        for feature_key in self.selection:
            original = features[feature_key]
            if SHOW_UNCERTAINTY and median_alpha > 0:
                self._overlay(feature_key, dict(original, center=None, curve=None), median_alpha)
            item, alpha = frame_feature(feature_key, frame, self.data)
            self._overlay(feature_key, item, alpha)
        if self.legend is not None:
            self.legend.set_visible(median_alpha > 0)
            self.legend.set_alpha(median_alpha)
        if frame.phase != "draws":
            self.status.set_text("Posterior median")
        elif SMOOTHNESS == 0:
            self.status.set_text(f"Posterior realization {frame.left+1}/{len(self.data['indices'])}")
        else:
            self.status.set_text("Posterior realizations · interpolated transitions")
        if MOVIE_INFORMATION_CALLBACK is not None:
            MOVIE_INFORMATION_CALLBACK(self, frame)
        self.fig.canvas.draw()
        self.last_pixels = np.asarray(self.fig.canvas.buffer_rgba()).tobytes()
        self.last_key = key
        return self.last_pixels

    def close(self):
        global surface_physical, surface_height_fraction, surface_log_range
        global surface_triangles, surface_vertex_heights
        plt.close(self.fig)
        (surface_physical, surface_height_fraction, surface_log_range,
         surface_triangles, surface_vertex_heights) = self.original_field_state
