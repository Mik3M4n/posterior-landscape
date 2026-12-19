"""Coherent two-arm connections and optional flat regions in the candidate archive.

A shoulder has no extremum in a merge tree. Connectivity therefore uses the
same-type extrema of the original coherent matcher, independently of any
change of morphology permitted in the point catalogue. Only the anchors are
needed to test a link. Transverse measurements of posterior curves are
deferred until the link has been assigned.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace

import numpy as np

from . import ensemble as en
from . import matching
from . import topology as tp
from .candidate_points import PointGroup
from .config import AnalysisSettings, CatalogueSettings
from .io import Grid

# These are shared by all arms, paired links and flat regions. Missing values
# are left empty when a measurement was not performed or is inapplicable.
_MEASUREMENTS = (
    "m1",
    "m2",
    "a_id",
    "b_id",
    "a_m1",
    "a_m2",
    "b_m1",
    "b_m2",
    "arm_a",
    "arm_b",
    "strength",
    "probability",
    "strength_valid",
    "region_valid",
    "visible",
    "retained",
    "fallback",
    "centroid1",
    "centroid2",
    "boundary",
    "collar_contrast",
    "area",
)
CONNECTION_FIELDS = (
    "k",
    "scale",
    "id",
    "kind",
    "selected",
    "status",
    "n_scales",
    "a_scales",
    "b_scales",
    "curve_mass",
    *_MEASUREMENTS,
)
ASSIGNMENT_FIELDS = (
    "id",
    "kind",
    "candidate_id",
    "matched",
    "clean",
    "ambiguous",
    "topology_matched",
    "status",
    "distance",
    "event_ambiguous",
    "arm_ambiguous",
    "endpoint_ambiguous",
    *_MEASUREMENTS,
)


@dataclass
class LinkReference:
    """Reference anchors only. Curves and masks are not copied to the workers."""

    points: list[tp.PointFeature]
    branches: list[tp.BranchFeature]
    events: list[tp.CurveEventFeature]
    plateaus: list[tp.PlateauFeature]
    floor: float
    components: np.ndarray


def _anchor_arm(kind, saddle, end, anchors, prominence, persistence, boundary):
    """Tree incidence and anchor positions without a traced curve."""

    return tp.BranchFeature(
        kind=kind,
        saddle_index=saddle,
        extremum_index=end,
        topology_points_geometry=anchors,
        points_geometry=anchors,
        points_mass=np.empty((0, 2)),
        prominence=prominence,
        event_persistence=persistence,
        length=math.nan,
        boundary=boundary,
    )


def _graph(prepared, grid, floor, detect_plateaus):
    """Build the tree incidence graph and pair its arms before any pruning."""

    points, branches, seeds = [], [], []
    field = prepared.field
    boundary = tp.boundary_mask(grid.mask)
    for kind, extremum, role, tree in (
        ("ridge", "peak", "join", prepared.join_tree),
        ("valley", "pit", "split", prepared.split_tree),
    ):
        keys = tp._surviving_extrema(tree, floor)
        for key in sorted(keys):
            idx = tp._index(key, grid.shape)
            points.append(
                tp.PointFeature(
                    extremum,
                    idx,
                    field[idx],
                    float(tree.extrema[key]["persistence"] or 0.0),
                    bool(boundary[idx]),
                    boundary_type=tp._boundary_type(idx, grid, boundary),
                )
            )
        seen = set()
        for event in tree.events:
            persistence = event["persistence"]
            if persistence < floor:
                continue
            saddle = tp._index(event["saddle"], grid.shape)
            if saddle not in seen:
                seen.add(saddle)
                points.append(
                    tp.PointFeature(
                        "saddle",
                        saddle,
                        field[saddle],
                        persistence,
                        bool(boundary[saddle]),
                        role=role,
                    )
                )
            for seed in event["branches"]:
                if seed["extremum"] not in keys:
                    continue
                end = tp._index(seed["extremum"], grid.shape)
                anchors = np.array(
                    [[grid.geometry1[i], grid.geometry2[j]] for i, j in (saddle, end)]
                )
                branches.append(
                    _anchor_arm(
                        kind,
                        saddle,
                        end,
                        anchors,
                        seed["prominence"],
                        persistence,
                        bool(boundary[saddle] or boundary[end]),
                    )
                )
                seeds.append(seed)

    events = []
    for i, j in tp._event_branch_pairs(branches):
        first, second = branches[i], branches[j]
        events.append(
            tp.CurveEventFeature(
                kind=first.kind,
                saddle_index=first.saddle_index,
                arm_indices=(i, j),
                topology_geometry=np.vstack(
                    [
                        first.topology_points_geometry,
                        second.topology_points_geometry[-1],
                    ]
                ),
                curve_geometry=np.empty((0, 2)),
                boundary=first.boundary or second.boundary,
            )
        )
    plateaus = tp._plateaus(field, grid, boundary) if detect_plateaus else []
    # Basin labels have no role in the link catalogue.
    empty = np.empty((0, 0), dtype=np.intp)
    graph = tp.FieldAnalysis(
        field,
        prepared.scale,
        floor,
        replace(prepared.threshold_diagnostics, threshold=floor),
        points,
        branches,
        events,
        [],
        plateaus,
        empty,
        empty,
    )
    en.assign_reference_identifiers(graph, grid)
    return graph, seeds


def _measure(graph, seeds, prepared, grid, analysis, indices):
    """Trace requested arm pairs with the same geometry used by analyze_field."""

    if not indices:
        return
    boundary = tp.boundary_mask(grid.mask)
    derivatives = (
        tp._derivatives(prepared.field, grid) if analysis.hessian_refinement else None
    )
    support = (
        tp.DomainSupport(grid)
        if analysis.ridge_region_policy == "mask_supported"
        else None
    )
    for i in indices:
        event = graph.events[i]
        arms = []
        for j in event.arm_indices:
            arm = graph.branches[j]
            measured = tp._trace_branch(
                prepared,
                grid,
                kind=arm.kind,
                saddle_flat=tp._flat(arm.saddle_index, grid.shape),
                branch_information=seeds[j],
                event_persistence=arm.event_persistence,
                derivatives=derivatives,
                boundary=boundary,
                curve_points=analysis.curve_points,
                curve_smoothing_cells=analysis.curve_smoothing_cells,
                ridge_region_policy=analysis.ridge_region_policy,
                region_support=support,
            )
            measured.identifier = arm.identifier
            graph.branches[j] = measured
            arms.append(measured)
        # Each arm is part of at most one pair. Measuring one pair at a time
        # keeps the number of live full-grid background arrays bounded.
        (measured_event,) = tp._curve_events(arms, prepared.field, grid)
        measured_event.arm_indices = event.arm_indices
        measured_event.identifier = event.identifier
        measured_event.arm_identifiers = event.arm_identifiers
        graph.events[i] = measured_event
        measured_event.window_mask = None
        for arm in arms:
            arm.background_density = arm.feature_region_mask = None


def _mass(index, grid):
    return grid.m1[index[0]], grid.m2[index[1]]


def _strength_allowed(kind, strength, options):
    family = "plateau" if kind == "depression_floor" else kind
    return getattr(options, family + "_rule") == "legacy" or bool(
        np.isfinite(strength) and strength >= getattr(options, family + "_min")
    )


def _flat_strength(plateau, field):
    """Relative version of the signed contrast with the two-step collar."""

    inside = float(np.median(field[plateau.region_mask]))
    higher = max(inside, inside - plateau.contrast)
    return abs(plateau.contrast) / higher if higher > 0 else math.nan


def _geometries(points, grid):
    return json.dumps(
        tp._geometry_to_mass(points, grid).tolist(), separators=(",", ":")
    )


def _records(graph, grid, point_groups, k, measured, *, reference):
    """Describe every detection with the IDs of its two original endpoints."""

    lookup = {
        (g.members[k].kind, g.members[k].feature.index): g.id
        for g in point_groups
        if k in g.members
    }
    common = {"k": k, "scale": graph.scale}
    rows = []
    for arm in graph.branches:
        first = "peak" if arm.kind == "ridge" else "pit"
        m1, m2 = _mass(arm.saddle_index, grid)
        a1, a2 = _mass(arm.extremum_index, grid)
        rows.append(
            dict(
                **common,
                id=arm.identifier,
                kind=arm.kind + "_arm",
                m1=m1,
                m2=m2,
                a_id=lookup[first, arm.extremum_index],
                a_m1=a1,
                a_m2=a2,
                boundary=arm.boundary,
                n_scales=arm.scale_count if reference and k == 0 else None,
                curve_mass=_geometries(arm.points_geometry, grid)
                if arm.points_mass.size
                else "",
            )
        )
    for i, event in enumerate(graph.events):
        a, b = (rows[j] for j in event.arm_indices)
        item = dict(
            **common,
            id=event.identifier,
            kind=event.kind,
            m1=a["m1"],
            m2=a["m2"],
            a_id=a["a_id"],
            b_id=b["a_id"],
            a_m1=a["a_m1"],
            a_m2=a["a_m2"],
            b_m1=b["a_m1"],
            b_m2=b["a_m2"],
            arm_a=a["id"],
            arm_b=b["id"],
            a_scales=a["n_scales"],
            b_scales=b["n_scales"],
            boundary=event.boundary,
        )
        if i in measured:
            item.update(
                strength=event.relative_contrast,
                probability=event.region_probability
                if event.kind == "ridge"
                else event.deficit_probability,
                strength_valid=event.strength_valid,
                region_valid=event.region_valid,
                visible=event.curve_available,
                retained=event.retained_fraction,
                fallback=event.fallback_fraction,
                centroid1=event.mass_centroid[0],
                centroid2=event.mass_centroid[1],
                curve_mass=_geometries(event.curve_geometry, grid),
            )
        rows.append(item)
    for p in graph.plateaus:
        rows.append(
            dict(
                **common,
                id=p.identifier,
                kind=p.kind,
                m1=p.center_mass[0],
                m2=p.center_mass[1],
                area=p.area,
                probability=p.probability_mass,
                boundary=p.boundary,
                strength=_flat_strength(p, graph.density),
                collar_contrast=p.contrast,
            )
        )
    return rows


def reference_links(
    prepared_levels: list[tp.PreparedField],
    grid: Grid,
    point_groups: list[PointGroup],
    analysis: AnalysisSettings,
    catalogue: CatalogueSettings,
    floors: list[float],
) -> tuple[LinkReference, list[dict]]:
    """Retain recurring arms incident on selected extrema, then original pairs."""

    graphs = []
    for prepared, floor in zip(prepared_levels, floors, strict=True):
        graph, seeds = _graph(prepared, grid, floor, analysis.detect_plateaus)
        _measure(graph, seeds, prepared, grid, analysis, range(len(graph.events)))
        graphs.append(graph)
    primary = graphs[0]
    en.add_scale_persistence(primary, graphs[1:], grid)
    rows = []
    for k, graph in enumerate(graphs):
        records = _records(
            graph, grid, point_groups, k, range(len(graph.events)), reference=True
        )
        for rec in records:
            rec.update(selected=False, status="other_scale" if k else "filtered")
        rows.extend(records)

    # Retain exactly those extrema selected by the point catalogue. Keep
    # their original pairings. Never construct a new pair after pruning.
    extrema = {
        (g.anchor.kind, g.anchor.feature.index) for g in point_groups if g.selected
    }
    for point in primary.points:
        if point.kind != "saddle":
            point.scale_count = (
                catalogue.minimum_scales if (point.kind, point.index) in extrema else 0
            )
    en.retain_scale_persistent_reference(
        primary, minimum_scales=catalogue.minimum_scales
    )
    en.remove_corner_boundary_pits(primary)
    kept = [*primary.branches, *primary.events, *primary.plateaus]
    old_ids = [v.identifier for v in kept]
    en.assign_reference_identifiers(primary, grid)
    rename = {old: v.identifier for old, v in zip(old_ids, kept, strict=True)}
    for rec in rows:
        if rec["k"] != 0:
            continue
        if rec["id"] in rename:
            passes = rec["kind"].endswith("_arm") or _strength_allowed(
                rec["kind"], rec["strength"], catalogue
            )
            rec.update(selected=passes, status="selected" if passes else "low_strength")
        for key in ("id", "arm_a", "arm_b"):
            if key in rec:
                rec[key] = rename.get(rec[key], "X" + rec[key])
    primary.events = [
        e
        for e in primary.events
        if _strength_allowed(e.kind, e.relative_contrast, catalogue)
    ]
    primary.plateaus = [
        p
        for p in primary.plateaus
        if _strength_allowed(p.kind, _flat_strength(p, primary.density), catalogue)
    ]
    # Keep only the anchors for assignment. Serializing the full reference
    # would send all profiles, curves and masks to every worker.
    for i, arm in enumerate(primary.branches):
        anchors = _anchor_arm(
            arm.kind,
            arm.saddle_index,
            arm.extremum_index,
            arm.topology_points_geometry[[0, -1]],
            arm.prominence,
            arm.event_persistence,
            arm.boundary,
        )
        anchors.identifier = arm.identifier
        primary.branches[i] = anchors
    for event in primary.events:
        event.projection_m1 = event.projection_m2 = np.empty(0)
        event.curve_geometry = np.empty((0, 2))
    for p in primary.plateaus:
        p.region_mask = np.empty((0, 0), dtype=bool)
    return LinkReference(
        primary.points,
        primary.branches,
        primary.events,
        primary.plateaus,
        floors[0],
        matching.support_component_labels(grid),
    ), rows


def _pairs(template, draw, position, limit, spacing, factor=1.0, compatible=None):
    """Apply the native one-to-one assignment and nearest-alternative flag."""
    x = [position(p) for p in template]
    y = [position(p) for p in draw]
    pairs, _ = en._assignment(
        x, y, maximum_distance=factor * limit, compatibility=compatible
    )
    for i, j in pairs:
        distance, _, ambiguous = en._match_quality(
            x, y, i, j, resolution=factor * spacing, compatibility=compatible
        )
        yield i, j, distance, ambiguous


def _topology_matches(ref, draw, grid):
    """Match original arms only when both of their anchors correspond."""

    spacing = grid.typical_spacing
    limit = max(4.0 * spacing, 0.10 * en._domain_length(grid))
    points, ambiguous = {}, {}
    for kind in ("peak", "pit"):
        a = [v for v in ref.points if v.kind == kind]
        b = [v for v in draw.points if v.kind == kind]
        for i, j, _, amb in _pairs(
            a, b, lambda v: en._point_geometry(v, grid), limit, spacing
        ):
            key = matching.point_key(a[i])
            points[key] = matching.point_key(b[j])
            ambiguous[key] = amb
    points.update(
        matching.match_saddles(
            ref.points,
            draw.points,
            ref.branches,
            draw.branches,
            points,
            grid,
            maximum_distance=limit,
            assignment=en._assignment,
            component_labels=ref.components,
        )
    )

    # Store detections by their original IDs. Endpoint ambiguity propagates
    # to the arm and both arms' flags propagate to the paired event.
    answers = {}
    mapped = {}
    for kind in ("ridge", "valley"):
        ii = [i for i, v in enumerate(ref.branches) if v.kind == kind]
        jj = [j for j, v in enumerate(draw.branches) if v.kind == kind]
        a = [ref.branches[i] for i in ii]
        b = [draw.branches[j] for j in jj]
        compat = matching.branch_compatibility(
            a, b, points, maximum_distance=limit, component_labels=ref.components
        )
        for i, j, d, amb in _pairs(
            a, b, en._branch_topology_geometry, limit, spacing, math.sqrt(2), compat
        ):
            mapped[ii[i]] = jj[j]
            answers[a[i].identifier] = {
                "candidate_id": b[j].identifier,
                "distance": d,
                "arm_ambiguous": amb,
                "endpoint_ambiguous": ambiguous[matching.branch_anchor_keys(a[i])[1]],
            }

    measured = set()
    for kind in ("ridge", "valley"):
        a = [e for e in ref.events if e.kind == kind]
        jj = [j for j, e in enumerate(draw.events) if e.kind == kind]
        b = [draw.events[j] for j in jj]
        compat = matching.event_compatibility(a, b, mapped)
        for i, j in zip(*np.nonzero(compat)):
            b[j] = matching.aligned_event(a[i], b[j], mapped)
        for i, j, d, amb in _pairs(
            a, b, en._event_topology_geometry, limit, spacing, math.sqrt(3), compat
        ):
            arms = [answers[ref.branches[h].identifier] for h in a[i].arm_indices]
            answers[a[i].identifier] = {
                "candidate_id": b[j].identifier,
                "distance": d,
                "event_ambiguous": amb,
                "arm_ambiguous": any(t["arm_ambiguous"] for t in arms),
                "endpoint_ambiguous": any(t["endpoint_ambiguous"] for t in arms),
            }
            measured.add(jj[j])
    for kind in ("plateau", "depression_floor"):
        a = [p for p in ref.plateaus if p.kind == kind]
        b = [p for p in draw.plateaus if p.kind == kind]
        for i, j, d, amb in _pairs(
            a, b, lambda v: en._plateau_geometry(v, grid), limit, spacing
        ):
            answers[a[i].identifier] = {
                "candidate_id": b[j].identifier,
                "distance": d,
                "event_ambiguous": amb,
            }
    return answers, measured


def draw_links(
    prepared: list[tp.PreparedField] | tp.PreparedField,
    grid: Grid,
    reference: LinkReference,
    point_groups: list[PointGroup],
    analysis: AnalysisSettings,
    catalogue: CatalogueSettings,
) -> tuple[list[dict], list[dict]]:
    """Archive every scale and measure assigned pairs only at the first scale.

    All draw levels use the discovery floor of the first reference level.
    Arm and pair identifiers are local to a given draw and scale.
    """

    levels = [prepared] if isinstance(prepared, tp.PreparedField) else prepared
    graph, seeds = _graph(levels[0], grid, reference.floor, analysis.detect_plateaus)
    matches, measured = _topology_matches(reference, graph, grid)
    _measure(graph, seeds, levels[0], grid, analysis, measured)
    rows = _records(graph, grid, point_groups, 0, measured, reference=False)
    by_id = {v["id"]: v for v in rows}
    for v in rows:
        v.update(selected=False, status="unassigned")
    assignments = []
    for feature in (*reference.branches, *reference.events, *reference.plateaus):
        name = feature.identifier
        kind = feature.kind
        if isinstance(feature, tp.BranchFeature):
            kind += "_arm"
        record = {
            "id": name,
            "kind": kind,
            "candidate_id": "",
            "matched": False,
            "topology_matched": False,
            "clean": False,
            "ambiguous": False,
            "status": "unmatched",
        }
        assignments.append(record)
        if name not in matches:
            continue
        match = matches[name]
        obj = by_id[match["candidate_id"]]
        passes = kind.endswith("_arm") or _strength_allowed(
            kind, obj["strength"], catalogue
        )
        status = "selected" if passes else "low_strength"
        obj.update(selected=passes, status=status)
        record.update(match)
        record.update({k: obj.get(k) for k in _MEASUREMENTS})
        if kind in ("ridge", "valley"):
            # Endpoints in the raw table follow the draw orientation. In
            # assignments they follow the reference orientation instead.
            arm_a = matches[feature.arm_identifiers[0]]["candidate_id"]
            if arm_a != obj["arm_a"]:
                for left, right in (
                    ("a_id", "b_id"),
                    ("a_m1", "b_m1"),
                    ("a_m2", "b_m2"),
                    ("arm_a", "arm_b"),
                ):
                    record[left], record[right] = record[right], record[left]
        ambiguity = any(
            match.get(k, False)
            for k in ("arm_ambiguous", "endpoint_ambiguous", "event_ambiguous")
        )
        record.update(
            topology_matched=True,
            matched=passes,
            status=status,
            ambiguous=passes and ambiguity,
            clean=passes and not ambiguity,
        )
    # Each later graph reuses its prepared trees. Archive its original
    # incidence, without running a second assignment or tracing any arms.
    for k, level in enumerate(levels[1:], start=1):
        extra, _ = _graph(level, grid, reference.floor, analysis.detect_plateaus)
        detections = _records(extra, grid, point_groups, k, (), reference=False)
        for item in detections:
            item.update(selected=False, status="other_scale")
        rows.extend(detections)
    return rows, assignments
