"""Fixed-ratio fronts with a locally defined onset and relative contrast."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from tempfile import TemporaryFile

import numpy as np
from scipy import ndimage
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator
from scipy.signal import find_peaks

from . import topology
from .ensemble import EnsembleSummary, weighted_quantile
from .io import DensityStore, Grid, input_to_feature_factor


@dataclass
class LocalShoulder(topology.ShoulderFeature):
    """The front position and the F-weighted region centroid are distinct."""

    contrast: float = math.nan
    front_mass: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    track_index: int = -1
    minimum_slices: int = 0
    n_sections: int = 0
    n_natural: int = 0
    n_symmetric: int = 0
    n_missing: int = 0
    n_bounded: int = 0
    n_used: int = 0
    section_indices: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2), dtype=int), repr=False
    )
    sections: tuple[dict, ...] = field(default=(), repr=False)


@dataclass
class _Sampling:
    axes: tuple[np.ndarray, np.ndarray]
    t_grid: np.ndarray
    r_grid: np.ndarray
    t: np.ndarray
    r: np.ndarray
    physical: np.ndarray
    valid: np.ndarray
    density: np.ndarray
    nearest: tuple[np.ndarray, np.ndarray]
    uv: np.ndarray

    def interpolate(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Extend by nearest valid values solely for computing the spline."""
        filled = np.array(values, dtype=float, copy=True)
        filled[~mask] = filled[self.nearest]
        np.maximum(filled, np.finfo(float).tiny, out=filled)
        np.log(filled, out=filled)
        spline = RectBivariateSpline(*self.axes, filled)
        return spline.ev(*self.uv.T)


def _sampling(field: np.ndarray, grid: Grid, threshold: float) -> _Sampling | None:
    """Locate physical samples on t = ln sqrt(m1 m2) at fixed r = -ln(q)/2."""
    if min(grid.shape) < 4:
        raise ValueError("Local shoulders require four or more points on each axis.")
    if min(grid.m1[0], grid.m2[0]) <= 0:
        raise ValueError("Local shoulders require positive coordinates.")
    supported = grid.mask & np.isfinite(field) & (field >= threshold)
    if np.count_nonzero(supported) < 64:
        return None

    x, y = np.log(grid.m1), np.log(grid.m2)
    t_grid = (x[:, None] + y[None, :]) / 2
    r_grid = (x[:, None] - y[None, :]) / 2
    nr = min(80, max(24, min(grid.shape) // 3))
    nt = min(240, max(96, max(grid.shape)))
    t = np.linspace(t_grid[supported].min(), t_grid[supported].max(), nt)
    r = np.linspace(r_grid[supported].min(), r_grid[supported].max(), nr + 2)[1:-1]
    if t[-1] <= t[0] or r[-1] <= r[0]:
        return None

    # Extend beyond the reporting support for derivatives and the right endpoint.
    # No symmetric interval extends by more than the entire reporting span.
    step = np.median(np.diff(t))
    left = min(nt + 8, max(8, int((t[0] - (x[0] + y[0]) / 2) / step) + 1))
    right = min(nt + 8, max(8, int(((x[-1] + y[-1]) / 2 - t[-1]) / step) + 1))
    t = np.r_[
        t[0] + step * np.arange(-left, 0), t, t[-1] + step * np.arange(1, right + 1)
    ]
    uv = np.stack((t[None, :] + r[:, None], t[None, :] - r[:, None]), axis=-1)
    physical = (
        RegularGridInterpolator(
            (x, y),
            grid.mask.astype(float),
            method="nearest",
            bounds_error=False,
            fill_value=0.0,
        )(uv)
        > 0.5
    )
    density = RegularGridInterpolator(
        (x, y),
        np.where(grid.mask, field, 0.0),
        bounds_error=False,
        fill_value=0.0,
    )(uv)
    valid = physical & (density >= threshold)
    valid[:, :left] = valid[:, -right:] = False
    if not valid.any():
        return None
    nearest = ndimage.distance_transform_edt(
        ~grid.mask, return_distances=False, return_indices=True
    )
    return _Sampling(
        (x, y),
        t_grid,
        r_grid,
        t,
        r,
        physical,
        valid,
        density,
        tuple(nearest[:, ~grid.mask]),
        uv[physical],
    )


def reference_profiles(
    field: np.ndarray,
    grid: Grid,
    support_threshold: float,
    *,
    store: DensityStore,
    summary: EnsembleSummary,
    batch_size: int,
) -> np.ndarray | None:
    """Evaluate the unsmoothed reference profiles by interpolating each draw first.

    The median is taken in density, including the arithmetic mean of the two
    middle densities for equally weighted, even samples. Reuse the normalization
    of the 2D reference. Files backing the temporary profile matrix are removed
    when this call returns. Only one batch of 2D surfaces is read at a time.
    """
    s = _sampling(field, grid, support_threshold)
    if s is None:
        return None
    shape = (store.number_draws, len(s.uv))
    factor = input_to_feature_factor(grid)
    result = np.full(s.physical.shape, np.nan)
    with TemporaryFile() as temp:
        if math.prod(shape) * 8 > 64 * 1024**2:
            samples = np.memmap(temp, mode="w+", dtype=float, shape=shape)
        else:
            samples = np.empty(shape)
        for start, batch in store.iter_batches(batch_size):
            for i, raw in enumerate(batch, start):
                values = raw / summary.normalization[i]
                values *= factor
                values /= summary.feature_normalization[i]
                samples[i] = s.interpolate(values, grid.mask)

        # The weighted order statistic commutes with log. For an even unweighted
        # sample, take the arithmetic mean in density via logaddexp to avoid overflow.
        w = store.weights
        even = len(w) % 2 == 0 and np.all(w > 0) and np.allclose(w, w[0])
        half = len(w) // 2
        median = np.empty(shape[1])
        for start in range(0, shape[1], 512):
            block = samples[:, start : start + 512]
            if even:
                ordered = np.partition(block, (half - 1, half), axis=0)
                middle = np.logaddexp(ordered[half - 1], ordered[half]) - np.log(2)
            else:
                middle = weighted_quantile(block, 0.5, w)
            median[start : start + 512] = middle
        result[s.physical] = median - np.log(summary.reference_normalization)
    return result


def _derivatives(
    t: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = ndimage.gaussian_filter1d(y, sigma=0.8, mode="nearest")
    slope = np.gradient(v, t, edge_order=2)
    return v, slope, np.gradient(slope, t, edge_order=2)


def _landmarks(t, y, start, stop, lo, hi, alpha_threshold):
    """Find the last resolved slope maximum before each steepening."""
    # Estimate noise on the reporting interval only. For the derivatives
    # themselves, use up to six additional physical samples on each side.
    _, slope, curvature = _derivatives(t[start:stop], y[start:stop])
    prominence = max(5 * topology._robust_noise(np.diff(slope, n=2)), 1.0e-3)
    floor = max(3 * topology._robust_noise(np.diff(curvature)), 1.0e-3)
    a, b = max(start - 6, lo), min(stop + 6, hi)
    _, slope, curvature = _derivatives(t[a:b], y[a:b])
    peaks = (
        start
        + find_peaks(
            slope[start - a : stop - a],
            prominence=prominence,
            distance=max(3, round(0.02 * (stop - start))),
        )[0]
    )
    minima = find_peaks(-curvature)[0]
    minima = minima[-curvature[minima] > floor] + a
    minima = minima[(minima >= start) & (minima < stop)]
    for index, center in enumerate(minima):
        previous = np.searchsorted(peaks, center) - 1
        if previous < 0:
            continue
        onset = peaks[previous]
        alpha = slope[onset - a]
        if onset < start + 3 or onset >= stop - 4 or alpha >= alpha_threshold:
            continue
        if index and minima[index - 1] > onset:
            continue  # do not count two minima with the same onset
        yield int(onset), int(center), float(alpha)


def _section(t, y, kappa, support, onset, center, alpha, j, hi):
    # The first return to positive curvature is capped at the reflection
    # of the onset about the front. Do not truncate at a mask boundary.
    end = 2 * center - onset
    positive = np.flatnonzero(kappa[center + 1 : hi] > 0)
    natural = hi
    if positive.size:
        natural = center + 1 + int(positive[0])
        while natural > center + 1 and kappa[natural - 1] == 0:
            natural -= 1
    endpoint = "symmetric"
    if natural < hi and natural <= end:
        endpoint, end = "natural", natural
    bounded = end < hi and np.all(support[onset : end + 1])
    before = after = contrast = math.nan
    if bounded:
        before = (y[center] - y[onset]) / (t[center] - t[onset])
        after = (y[end] - y[center]) / (t[end] - t[center])
        weight = (t[center] - t[onset]) / (t[end] - t[onset])
        baseline = (1 - weight) * y[onset] + weight * y[end]
        contrast = -np.expm1(baseline - y[center])
    return {
        "slice": j,
        "on": onset,
        "center": center,
        "end": end if bounded else -1,
        "t_on": t[onset],
        "t_left": t[onset],
        "t_center": t[center],
        "t_end": t[end] if bounded else math.nan,
        "alpha_max": alpha,
        "slope_pre": before,
        "slope_post": after,
        "contrast": before - after,
        "bounded": bool(bounded),
        "endpoint": endpoint if bounded else "missing",
        "cs": contrast,
    }


def _sections(t, y, valid, physical, support, j, alpha_threshold):
    """Treat disjoint parts of the physical domain separately."""
    found = []
    for lo, hi in topology._contiguous_true_runs(physical):
        if hi - lo < 15:
            continue
        for start, stop in topology._contiguous_true_runs(valid[lo:hi]):
            if stop - start < 15:
                continue
            marks = list(
                _landmarks(t, y, start + lo, stop + lo, lo, hi, alpha_threshold)
            )
            if marks:
                v = np.full_like(t, np.nan)
                k = v.copy()
                v[lo:hi], _, k[lo:hi] = _derivatives(t[lo:hi], y[lo:hi])
                for onset, center, alpha in marks:
                    found.append(
                        _section(t, v, k, support, onset, center, alpha, j, hi)
                    )
    return found


def front_position(curve: np.ndarray, grid: Grid) -> np.ndarray:
    """Position at median t and median r on the recovered front, in mass units."""
    xy = np.asarray(curve, dtype=float)
    u, v = (xy * math.log(grid.log_base) if grid.geometry == "log" else np.log(xy)).T
    t = np.median((u + v) / 2)
    r = np.median((u - v) / 2)
    return np.exp([t + r, t - r])


def local_shoulders(
    field: np.ndarray,
    grid: Grid,
    support_threshold: float,
    *,
    alpha_threshold: float = 2.0,
    curve_points: int = 160,
    curve_smoothing_cells: float = 2.0,
    strength_mass: float = 0.999,
    profiles: np.ndarray | None = None,
    store_sections: bool = True,
) -> list[LocalShoulder]:
    """Recover fronts on the discovery support and measure local contrasts."""
    if not np.isfinite(alpha_threshold):
        raise ValueError("shoulder_alpha_threshold must be finite.")
    if not 0 < strength_mass <= 1:
        raise ValueError("The shoulder contrast support must lie in (0, 1].")
    s = _sampling(field, grid, support_threshold)
    if s is None:
        return []
    if profiles is None:
        profiles = np.full(s.physical.shape, np.nan)
        profiles[s.physical] = s.interpolate(field, grid.mask)
    elif (
        profiles.shape != s.physical.shape
        or not np.isfinite(profiles[s.physical]).all()
    ):
        raise ValueError("Reference profiles do not agree with the shoulder sampling.")
    cutoff = topology.hpd_threshold(field, strength_mass, grid)
    support = s.physical & (s.density >= cutoff)
    candidates = []
    for j in range(len(s.r)):
        candidates.extend(
            _sections(
                s.t,
                profiles[j],
                s.valid[j],
                s.physical[j],
                support[j],
                j,
                alpha_threshold,
            )
        )
    if not candidates:
        return []

    runs = topology._shoulder_fronts(
        field,
        grid,
        s.t_grid,
        s.r_grid,
        s.t,
        s.r,
        grid.mask & (field >= cutoff),
        candidates,
        alpha_threshold,
        curve_points,
        curve_smoothing_cells,
    )
    return _catalogue_fronts(runs, grid, legacy=False, store_sections=store_sections)


def legacy_shoulders(
    field: np.ndarray,
    grid: Grid,
    support_threshold: float,
    *,
    alpha_threshold: float = 2.0,
    curve_points: int = 160,
    curve_smoothing_cells: float = 2.0,
    store_sections: bool = True,
) -> list[LocalShoulder]:
    """Retain the original landmark definition and omit the local contrast."""
    runs = topology._legacy_shoulder_runs(
        field,
        grid,
        support_threshold,
        alpha_threshold=alpha_threshold,
        curve_points=curve_points,
        curve_smoothing_cells=curve_smoothing_cells,
    )
    return _catalogue_fronts(runs, grid, legacy=True, store_sections=store_sections)


def _catalogue_fronts(
    runs: Iterable[topology._ShoulderRun],
    grid: Grid,
    *,
    legacy: bool,
    store_sections: bool,
) -> list[LocalShoulder]:
    """Use every measured section for overlap, including unbounded sections."""
    axes = np.log(grid.m1), np.log(grid.m2)
    edges = [(x[:-1] + x[1:]) / 2 for x in axes]
    result = []
    for feature, track, located, bounded, minimum, r_values in runs:
        used = bounded if not legacy and len(bounded) >= minimum else []
        indices = []
        for z in located:
            if legacy:
                z["cs"] = math.nan
                z["endpoint"] = "natural" if z["bounded"] else "missing"
                if not z["bounded"]:
                    z["t_end"] = math.nan
            r = r_values[z["slice"]]
            t = z["t_center"]
            i = int(np.searchsorted(edges[0], t + r))
            j = int(np.searchsorted(edges[1], t - r))
            z.update(i=i, j=j, q=np.exp(-2 * r), used_for_CS=z in used)
            indices.append((i, j))
        result.append(
            LocalShoulder(
                **vars(feature),
                contrast=float(np.median([z["cs"] for z in used]))
                if used
                else math.nan,
                front_mass=front_position(feature.center_curve_geometry, grid),
                track_index=track,
                minimum_slices=minimum,
                n_sections=len(located),
                n_natural=sum(z["endpoint"] == "natural" for z in located),
                n_symmetric=sum(z["endpoint"] == "symmetric" for z in located),
                n_missing=sum(z["endpoint"] == "missing" for z in located),
                n_bounded=len(bounded),
                n_used=len(used),
                section_indices=np.asarray(indices),
                sections=tuple(located) if store_sections else (),
            )
        )
    return sorted(result, key=lambda x: float(np.nanmedian(x.topology_geometry[:, 0])))


def group_shoulders(
    levels: list[list[LocalShoulder]],
    grid: Grid,
) -> list[tuple[LocalShoulder, dict[int, LocalShoulder]]]:
    """Preserve all groups in order of representative front position."""
    groups = list(topology._shoulder_groups(levels, grid))
    for rep, members in groups:
        rep.scale_count, rep.scale_total = len(members), len(levels)
    return sorted(groups, key=lambda item: tuple(item[0].front_mass))
