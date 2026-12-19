"""Measure and group extrema before applying a catalogue selection."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from . import topology as tp
from .ensemble import _assignment, _domain_length, _point_geometry
from .io import Grid


@dataclass
class PointCandidate:
    """One extremum, identified by its C-order grid index within a scale.

    The native strength is used for selection. The finite measurement of a
    global maximum may use a lower neighbouring saddle. For the other extrema
    the two features coincide. Region indices store peak masks sparsely for
    the subsequent shoulder-overlap test.
    """

    key: int
    scale_index: int
    global_extremum: bool
    rule: str
    discovered: bool
    legacy_pass: bool
    relative: bool
    feature: tp.PointFeature
    raw_feature: tp.PointFeature
    region_indices: np.ndarray
    raw_region_indices: np.ndarray
    measurement_saddle: int | None = None

    @property
    def kind(self) -> str:
        return self.feature.kind

    @property
    def strength(self) -> float:
        return self.raw_feature.relative_prominence

    @property
    def passes(self) -> bool:
        return self.relative if self.rule == "relative" else self.legacy_pass


@dataclass
class PointGroup:
    """An extremum at the first scale and its counterparts, or a later singleton."""

    id: str
    members: dict[int, PointCandidate]
    n_pass: int
    status: str

    @property
    def anchor(self) -> PointCandidate:
        return self.members[min(self.members)]

    @property
    def selected(self) -> bool:
        return self.status == "selected"

    def selection_status(self, allow_weak: bool) -> str:
        """Optionally admit every discovered first-scale point in a draw."""

        if (
            allow_weak
            and self.status != "corner"
            and 0 in self.members
            and _in_pool(self.anchor)
        ):
            return "selected"
        return self.status


def _measure(
    tree: tp._TreeResult,
    key: int,
    kind: str,
    field: np.ndarray,
    grid: Grid,
    boundary: np.ndarray,
) -> tuple[tp.PointFeature, np.ndarray]:
    """Use the native half-prominence geometry without retaining dense arrays."""

    info = tree.extrema[key]
    index = tp._index(key, grid.shape)
    saddle = info["saddle"]
    feature = tp.PointFeature(
        kind=kind,
        index=index,
        value=float(field[index]),
        persistence=float(info["persistence"] or 0.0),
        boundary=bool(boundary[index]),
        boundary_type=tp._boundary_type(index, grid, boundary),
        saddle_index=tp._index(int(saddle), grid.shape) if saddle is not None else None,
    )
    tp._point_feature_geometry(feature, key, tree, field, grid)
    mask = feature.feature_region_mask
    indices = (
        np.flatnonzero(mask)
        if kind == "peak" and mask is not None
        else np.empty(0, dtype=np.intp)
    )
    feature.feature_region_mask = None
    feature.projection_m1 = feature.projection_m2 = np.empty(0, dtype=np.float32)
    return feature, indices


def _global_merges(
    tree: tp._TreeResult, peaks: dict[int, PointCandidate]
) -> Iterator[tuple[dict, list[PointCandidate]]]:
    """Visit merges involving the global maximum in descending level order."""

    for event in tree.events:
        branches = {int(b["extremum"]) for b in event["branches"]}
        if tree.global_extremum in branches:
            branches.remove(tree.global_extremum)
            neighbours = [peaks[key] for key in branches if key in peaks]
            if neighbours:
                yield event, neighbours


def _window(
    tree: tp._TreeResult,
    event: dict | None,
    primary: PointCandidate,
    field: np.ndarray,
    grid: Grid,
    boundary: np.ndarray,
) -> tuple[tp.PointFeature, np.ndarray]:
    """Measure a global peak at a given merge, or from zero if isolated."""

    saddle = None if event is None else int(event["saddle"])
    if (
        primary.feature is not primary.raw_feature
        and primary.measurement_saddle == saddle
    ):
        return primary.feature, primary.region_indices

    # Restrict the search for the adjacent saddle, leaving the global
    # extremum unpaired in the persistence tree.
    feature, region = _measure(
        replace(tree, events=[] if event is None else [event]),
        primary.key,
        "peak",
        field,
        grid,
        boundary,
    )
    if event is not None:
        feature.width_reference = "qualifying_saddle"
    return feature, np.union1d(primary.raw_region_indices, region)


def _global_geometry(
    candidates: list[PointCandidate],
    tree: tp._TreeResult,
    field: np.ndarray,
    grid: Grid,
    boundary: np.ndarray,
) -> None:
    """Ignore tiny fluctuations merging immediately below the global summit."""

    peaks = {p.key: p for p in candidates if p.kind == "peak"}
    primary = peaks[tree.global_extremum]
    event = next(
        (
            e
            for e, others in _global_merges(tree, peaks)
            if any(p.passes for p in others)
        ),
        None,
    )
    primary.feature, primary.region_indices = _window(
        tree, event, primary, field, grid, boundary
    )
    primary.measurement_saddle = None if event is None else int(event["saddle"])


def global_windows(
    join_tree: tp._TreeResult,
    field: np.ndarray,
    grid: Grid,
    candidates: list[PointCandidate],
) -> list[tuple[float, tp.PointFeature, np.ndarray]]:
    """Tabulate all distinct global-peak windows under relative reselection.

    Use the first entry whose upper limit is at least the requested cut.
    An event can become the first qualifying merge only if its strongest
    neighbour exceeds every earlier one. The final interval extends through
    one, using a zero baseline if no other peak qualifies. Each index array
    combines the native and remeasured masks for front overlap.
    """

    peaks = {p.key: p for p in candidates if p.kind == "peak"}
    primary = peaks[join_tree.global_extremum]
    boundary = tp.boundary_mask(grid.mask)
    windows = []
    limit = -1.0
    for event, others in _global_merges(join_tree, peaks):
        strength = max(
            (p.strength for p in others if p.discovered and np.isfinite(p.strength)),
            default=-1.0,
        )
        if strength <= limit:
            continue
        limit = strength
        measurement = _window(join_tree, event, primary, field, grid, boundary)
        windows.append((limit, *measurement))
        if limit >= 1.0:
            return windows
    isolated = _window(join_tree, None, primary, field, grid, boundary)
    windows.append((1.0, *isolated))
    return windows


def legacy_window(
    join_tree: tp._TreeResult,
    field: np.ndarray,
    grid: Grid,
    candidates: list[PointCandidate],
) -> tuple[tp.PointFeature, np.ndarray]:
    """Global-peak measurement using the frozen legacy persistence selection."""

    peaks = {p.key: p for p in candidates if p.kind == "peak"}
    primary = peaks[join_tree.global_extremum]
    event = next(
        (
            e
            for e, others in _global_merges(join_tree, peaks)
            if any(p.legacy_pass for p in others)
        ),
        None,
    )
    return _window(join_tree, event, primary, field, grid, tp.boundary_mask(grid.mask))


def discover_points(
    field: np.ndarray,
    grid: Grid,
    join_tree: tp._TreeResult,
    split_tree: tp._TreeResult,
    *,
    floor: float,
    threshold: float,
    scale_index: int,
    peak_rule: str = "relative",
    pit_rule: str = "relative",
    peak_min: float = 0.05,
    pit_min: float = 0.05,
) -> list[PointCandidate]:
    """Measure both extrema classes on an already smoothed field.

    Reference fields use the numerical floor and old persistence threshold
    at each scale. For a draw both are frozen to the first reference scale.
    If the explicit old cut lies below the floor, archive those extra extrema
    for legacy selection without including them in the relative search.
    """

    if any(rule not in {"legacy", "relative"} for rule in (peak_rule, pit_rule)):
        raise ValueError("Point rules must be 'legacy' or 'relative'.")
    if any(not 0 <= limit <= 1 for limit in (peak_min, pit_min)):
        raise ValueError("Relative point thresholds must lie between 0 and 1.")
    if any(not np.isfinite(v) or v < 0 for v in (floor, threshold)):
        raise ValueError("Persistence cuts must be finite and nonnegative.")

    boundary = tp.boundary_mask(grid.mask)
    result = []
    for kind, tree, rule, limit in (
        ("peak", join_tree, peak_rule, peak_min),
        ("pit", split_tree, pit_rule, pit_min),
    ):
        discovered = tp._surviving_extrema(tree, floor)
        legacy = tp._surviving_extrema(tree, threshold)
        for key in sorted(discovered | legacy):
            point, indices = _measure(tree, key, kind, field, grid, boundary)
            global_extremum = key == tree.global_extremum
            relative = key in discovered and (
                global_extremum or point.relative_prominence >= limit
            )
            result.append(
                PointCandidate(
                    key=key,
                    scale_index=scale_index,
                    global_extremum=global_extremum,
                    rule=rule,
                    discovered=key in discovered,
                    legacy_pass=key in legacy,
                    relative=bool(relative),
                    feature=point,
                    raw_feature=point,
                    region_indices=indices,
                    raw_region_indices=indices,
                )
            )
        if kind == "peak":
            _global_geometry(result, tree, field, grid, boundary)
    return result


def group_points(
    levels: list[list[PointCandidate]],
    grid: Grid,
    *,
    min_scales: int | None = None,
    draw: bool = False,
) -> list[PointGroup]:
    """Match each scale to the first, separately for peaks and pits.

    Relative strength is tested after grouping the discoveries. Legacy
    grouping uses its original prefiltered scale lists. Detections outside
    the active pool stay in the archive and do not compete for a match.
    """

    if min_scales is None:
        min_scales = min(2, len(levels))
    if not 1 <= min_scales <= len(levels):
        raise ValueError("min_scales must be between 1 and the number of scales.")

    groups = []
    maximum = max(3 * grid.typical_spacing, 0.08 * _domain_length(grid))
    for kind, prefix in (("peak", "P"), ("pit", "D")):
        branches = [{0: p} for p in levels[0] if p.kind == kind]
        active = [i for i, group in enumerate(branches) if _in_pool(group[0])]
        anchors = [_point_geometry(branches[i][0].feature, grid) for i in active]
        for k, level in enumerate(levels[1:], start=1):
            points = [p for p in level if p.kind == kind]
            pool = [p for p in points if _in_pool(p)]
            matches, _ = _assignment(
                anchors,
                [_point_geometry(p.feature, grid) for p in pool],
                maximum_distance=maximum,
            )
            used = set()
            for i, j in matches:
                branches[active[i]][k] = pool[j]
                used.add(pool[j].key)
            branches.extend({k: p} for p in points if p.key not in used)

        for number, members in enumerate(branches, start=1):
            first = members[min(members)]
            n_pass = sum(p.passes for p in members.values())
            if kind == "pit" and first.feature.boundary_type == "outer+mask":
                status = "corner"
            elif 0 not in members:
                status = "later_only"
            elif not _in_pool(first):
                status = (
                    "below_floor" if first.rule == "relative" else "low_persistence"
                )
            elif len(members) < min_scales:
                status = "one_scale" if len(members) == 1 else "insufficient_scales"
            elif n_pass < min_scales or (draw and not first.passes):
                status = "low_strength"
            else:
                status = "selected"
            groups.append(PointGroup(f"{prefix}{number:03d}", members, n_pass, status))
    return groups


def _in_pool(point: PointCandidate) -> bool:
    return point.discovered if point.rule == "relative" else point.legacy_pass
