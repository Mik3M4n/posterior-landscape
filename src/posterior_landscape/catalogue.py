"""Measure multi-scale candidates and persist a reselectable catalogue."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import __version__, candidate_links, topology
from .candidate_points import (
    discover_points,
    global_windows,
    group_points,
    legacy_window,
)
from .catalogue_selection import select_and_match, summarize_connections
from .config import (
    AnalysisSettings,
    CatalogueSettings,
    Settings,
    save_settings,
    validate_catalogue,
)
from .ensemble import _domain_length, compute_ensemble_summary
from .io import Grid, density_in_feature_measure, open_density_store, validate_store
from .local_shoulders import (
    group_shoulders,
    legacy_shoulders,
    local_shoulders,
    reference_profiles,
)
from .reselect import select_fronts
from .validation import validate_catalogue_input

GEOMETRY = "base centroid1 centroid2 centroid_valid probability geometry_valid".split()
TABLES = {
    "candidates": [
        *(
            "id kind k scale representative selected status n_scales n_pass passes "
            "m1 m2 q x y key i j global_extremum discovered legacy_pass relative "
            "strength value persistence boundary associated associated_with overlap_count "
            "n_sections n_used n_natural n_symmetric n_missing n_bounded "
            "track_index slope_contrast floor legacy_threshold"
        ).split(),
        *GEOMETRY,
        *["raw_" + key for key in GEOMETRY],
    ],
    "windows": ["k", "rule", "upper_limit", *GEOMETRY],
    "fronts": ["id", "k", "point", "m1", "m2"],
    "sections": (
        "id k slice q i j on center end t_on t_center t_end alpha_max slope_pre "
        "slope_post contrast endpoint cs used_for_CS peak_keys global_limits "
        "global_legacy qualifying_hit peak_ids"
    ).split(),
    "connections": candidate_links.CONNECTION_FIELDS,
    "connection_assignments": candidate_links.ASSIGNMENT_FIELDS,
}


@dataclass
class _Context:
    grid: Grid
    analysis: AnalysisSettings
    options: CatalogueSettings
    floor: float
    threshold: float
    links: candidate_links.LinkReference | None


def _geometry(feature):
    return dict(
        base=feature.base_level,
        centroid1=feature.mass_centroid[0],
        centroid2=feature.mass_centroid[1],
        centroid_valid=feature.measurement_valid,
        geometry_valid=feature.geometry_valid,
        probability=(
            feature.feature_probability
            if feature.kind == "peak"
            else feature.deficit_probability
        ),
    )


def _position(m1, m2, x, y):
    return dict(m1=m1, m2=m2, q=m2 / m1 if m1 else math.nan, x=x, y=y)


def _points(groups, grid, scales, floors, thresholds, allow_weak):
    for group in groups:
        anchor = group.anchor
        status = group.selection_status(allow_weak)
        for k, point in group.members.items():
            p = point.raw_feature
            i, j = p.index
            yield dict(
                id=group.id,
                kind=p.kind,
                k=k,
                scale=scales[k],
                representative=point is anchor,
                selected=status == "selected",
                status=status,
                n_scales=len(group.members),
                n_pass=group.n_pass,
                passes=point.passes,
                key=point.key,
                i=i,
                j=j,
                global_extremum=point.global_extremum,
                discovered=point.discovered,
                legacy_pass=point.legacy_pass,
                relative=point.relative,
                strength=point.strength,
                value=p.value,
                persistence=p.persistence,
                boundary=p.boundary_type,
                associated=False,
                associated_with="",
                overlap_count=0,
                floor=floors[k],
                legacy_threshold=thresholds[k],
                **_position(
                    grid.m1[i], grid.m2[j], grid.geometry1[i], grid.geometry2[j]
                ),
                **_geometry(point.feature),
                **{"raw_" + key: value for key, value in _geometry(p).items()},
            )


def _fronts(groups, grid, scales, result):
    for index, (representative, group) in enumerate(groups, 1):
        identifier = f"S{index:03d}"
        for k, front in group.items():
            m1, m2 = front.front_mass
            x, y = topology._mass_to_geometry(front.front_mass, grid)
            result["candidates"].append(
                dict(
                    id=identifier,
                    kind="shoulder",
                    k=k,
                    scale=scales[k],
                    representative=front is representative,
                    strength=front.contrast,
                    centroid1=front.mass_centroid[0],
                    centroid2=front.mass_centroid[1],
                    centroid_valid=front.region_valid
                    and np.isfinite(front.mass_centroid).all(),
                    geometry_valid=front.region_valid,
                    probability=front.region_probability,
                    n_sections=front.n_sections,
                    n_used=front.n_used,
                    n_natural=front.n_natural,
                    n_symmetric=front.n_symmetric,
                    n_missing=front.n_missing,
                    n_bounded=front.n_bounded,
                    track_index=front.track_index,
                    slope_contrast=front.slope_contrast,
                    **_position(m1, m2, x, y),
                )
            )
            curve = topology._geometry_to_mass(front.center_curve_geometry, grid)
            for i, (u, v) in enumerate(curve):
                result["fronts"].append(dict(id=identifier, k=k, point=i, m1=u, m2=v))
            for section in front.sections:
                result["sections"].append(
                    {key: section.get(key) for key in TABLES["sections"]}
                    | {"id": identifier, "k": k}
                )


def _window_overlaps(k, prepared, points, grid, result):
    """Save only the window changes and their hits on sampled front sections."""
    sections = [v for v in result["sections"] if v["k"] == k]
    indices = np.array([s["i"] * grid.shape[1] + s["j"] for s in sections], dtype=int)
    raw_hits = [[] for _ in sections]
    limit_hits = [[] for _ in sections]
    if sections:
        for point in points:
            if point.kind == "peak" and not point.global_extremum:
                for idx in np.flatnonzero(np.isin(indices, point.region_indices)):
                    raw_hits[idx].append(str(point.key))
    args = (prepared.join_tree, prepared.field, grid, points)
    for limit, feature, region in global_windows(*args):
        result["windows"].append(
            dict(k=k, rule="relative", upper_limit=limit, **_geometry(feature))
        )
        for idx in np.flatnonzero(np.isin(indices, region)):
            limit_hits[idx].append(repr(float(limit)))
    feature, region = legacy_window(*args)
    result["windows"].append(
        dict(k=k, rule="legacy", upper_limit=1.0, **_geometry(feature))
    )
    old = np.isin(indices, region)
    for idx, section in enumerate(sections):
        section.update(
            peak_keys="|".join(raw_hits[idx]),
            global_limits="|".join(limit_hits[idx]),
            global_legacy=bool(old[idx]),
        )


def _prepare(density, grid, analysis):
    return [
        topology.prepare_field(
            density,
            grid,
            scale=scale,
            support_mass=analysis.support_mass,
            persistence_threshold=analysis.persistence_threshold,
            persistence_gap_min_log=analysis.persistence_gap_min_log,
        )
        for scale in analysis.scales
    ]


def _measure(prepared, ctx, *, reference=False, profiles=None):
    """Share each merge tree between the point and connection searches."""
    g, a, options = ctx.grid, ctx.analysis, ctx.options
    result = {key: [] for key in TABLES}
    levels, shoulder_levels = [], []
    floors, thresholds = [], []
    for k, item in enumerate(prepared):
        diag = item.threshold_diagnostics
        floors.append(diag.numerical_floor if reference else ctx.floor)
        thresholds.append(diag.threshold if reference else ctx.threshold)
        levels.append(
            discover_points(
                item.field,
                g,
                item.join_tree,
                item.split_tree,
                floor=floors[k],
                threshold=thresholds[k],
                scale_index=k,
                peak_rule=options.peak_rule,
                pit_rule=options.pit_rule,
                peak_min=options.peak_min,
                pit_min=options.pit_min,
            )
        )
        if a.detect_shoulders:
            common = dict(
                alpha_threshold=a.shoulder_alpha_threshold,
                curve_points=a.curve_points,
                curve_smoothing_cells=a.curve_smoothing_cells,
            )
            args = item.field, g, item.support_threshold
            if options.shoulder_rule == "legacy":
                fronts = legacy_shoulders(*args, **common)
            else:
                fronts = local_shoulders(
                    *args,
                    **common,
                    strength_mass=options.strength_mass,
                    profiles=profiles if k == 0 else None,
                )
            shoulder_levels.append(fronts)

    groups = group_points(
        levels, g, min_scales=options.minimum_scales, draw=not reference
    )
    result["candidates"].extend(
        _points(
            groups,
            g,
            a.scales,
            floors,
            thresholds,
            not reference and not options.require_recurrence,
        )
    )
    if shoulder_levels:
        _fronts(group_shoulders(shoulder_levels, g), g, a.scales, result)
    for k, points in enumerate(levels):
        _window_overlaps(k, prepared[k], points, g, result)
    select_fronts(result["candidates"], result["sections"], result["windows"], options)
    if options.connections:
        if reference:
            ctx.links, result["connections"] = candidate_links.reference_links(
                prepared, g, groups, a, options, floors
            )
        else:
            result["connections"], result["connection_assignments"] = (
                candidate_links.draw_links(prepared, g, ctx.links, groups, a, options)
            )
    return result


_worker_context: _Context | None = None


def _configure(context):
    global _worker_context
    _worker_context = context


def _worker(item, *, context=None):
    ctx = context if context is not None else _worker_context
    if ctx is None:
        raise RuntimeError("Missing catalogue worker context.")
    row, values = item
    density = density_in_feature_measure(values, ctx.grid)
    return row, _measure(_prepare(density, ctx.grid, ctx.analysis), ctx)


def _tables(stack, directory, connections):
    writers = {}
    for key, fields in TABLES.items():
        if not connections and key.startswith("connection"):
            continue
        file = stack.enter_context(
            gzip.open(
                directory / f"{key}.csv.gz",
                "wt",
                encoding="utf-8",
                newline="",
                compresslevel=4,
            )
        )
        writers[key] = csv.DictWriter(file, fieldnames=["row", *fields])
        writers[key].writeheader()
    return writers


def _write(writers, row, data):
    for name, writer in writers.items():
        writer.writerows({"row": row, **record} for record in data[name])


def _draw_table(store, count, settings):
    n = store.number_draws
    if count is None:
        count = n
    if not 1 <= count <= n:
        raise ValueError(f"--draws must be between 1 and {n}.")
    if count < n and (
        not np.all(store.weights > 0) or not np.allclose(store.weights, 1 / n, atol=0)
    ):
        raise ValueError("Subsampling requires equally weighted draws.")
    indices = ((2 * np.arange(count) + 1) * n) // (2 * count)
    weights = store.weights[indices]
    data = pd.DataFrame(dict(row=indices, weight=weights / weights.sum()))
    if settings.association.enabled != "off" and store.h0 is not None:
        if store.chain_id is None:
            raise ValueError("Associations require aligned chain IDs.")
        if not np.allclose(store.weights, 1 / n):
            raise ValueError("Associations require equally weighted draws.")
        data["parameter"] = store.h0[indices]
        data["chain_id"] = store.chain_id[indices]
    return data


def _extract(directory, settings, store, grid, summary, draws, workers, batch_size):
    a, options = settings.analysis, settings.catalogue
    prepared = _prepare(summary.reference_density, grid, a)
    floors = [p.threshold_diagnostics.numerical_floor for p in prepared]
    cuts = [p.threshold_diagnostics.threshold for p in prepared]
    ctx = _Context(grid, a, options, floors[0], cuts[0], None)
    profiles = None
    if a.detect_shoulders and a.scales[0] == 0 and options.shoulder_rule != "legacy":
        profiles = reference_profiles(
            prepared[0].field,
            grid,
            prepared[0].support_threshold,
            store=store,
            summary=summary,
            batch_size=batch_size,
        )
    reference = _measure(prepared, ctx, reference=True, profiles=profiles)
    del prepared, profiles
    np.savez_compressed(
        directory / "reference_field.npz",
        density=summary.reference_density,
        m1=grid.m1,
        m2=grid.m2,
        geometry1=grid.geometry1,
        geometry2=grid.geometry2,
        mask=grid.mask,
        cell_weights=grid.cell_weights,
    )
    draws.to_csv(directory / "draws.csv", index=False)
    with ExitStack() as stack:
        writers = _tables(stack, directory, options.connections)
        _write(writers, -1, reference)
        if workers > 1:
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_configure,
                    initargs=(ctx,),
                )
            )
            measure = pool.map
            worker = _worker
        else:
            measure = map
            worker = partial(_worker, context=ctx)
        rows = draws.row.tolist()
        for start in range(0, len(rows), batch_size):
            subset = rows[start : start + batch_size]
            inputs = ((row, store.batch(row, row + 1)[0]) for row in subset)
            for row, products in measure(worker, inputs):
                _write(writers, row, products)
            print(f"Candidate catalogue {start + len(subset)}/{len(rows)}", flush=True)
    return floors, cuts


def _manifest(settings, store, grid, draws):
    a = settings.analysis
    stat = settings.input.file.stat()
    metadata = dict(
        package_version=__version__,
        schema=1,
        reference_draws=store.number_draws,
        draws=len(draws),
        scales=a.scales,
        spacing=grid.typical_spacing,
        diagonal=_domain_length(grid),
        ordered=bool(grid.ordered_domain),
        input={**asdict(settings.input), "file": str(settings.input.file.resolve())},
        input_bytes=stat.st_size,
        input_mtime_ns=stat.st_mtime_ns,
        quadrature_signature=grid.quadrature_signature,
        analysis=asdict(a),
        catalogue=asdict(settings.catalogue),
        association=asdict(settings.association),
        connections=settings.catalogue.connections,
    )
    fingerprint = hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode()
    ).hexdigest()
    return dict(metadata, fingerprint=fingerprint)


def run_catalogue(settings: Settings, *, draws: int | None = None) -> Path:
    """Extract the independent catalogue, retaining the full reference when sampling."""
    from .pipeline import (
        _automatic_batch_size,
        _automatic_workers,
        _h0_unavailable_message,
    )

    a, options = settings.analysis, settings.catalogue
    if not options.enabled:
        raise ValueError("Set [catalogue] enabled = true for the 1.0 catalogue.")
    validate_catalogue(options, a.scales)
    directory = settings.output.directory / "catalogue"
    if (
        a.detect_shoulders
        and options.shoulder_rule != "legacy"
        and options.strength_mass < a.support_mass
    ):
        raise ValueError(
            "catalogue.strength_mass must be at least analysis.support_mass."
        )
    if a.run == "1d":
        raise ValueError("A 2D analysis is required for catalogue extraction.")
    if directory.is_symlink() or any(
        p.resolve().is_relative_to(directory.resolve())
        for p in (settings.source, settings.input.file)
    ):
        raise ValueError("Use a separate, non-symlink catalogue directory for output.")

    with open_density_store(
        settings.input.file,
        input_settings=settings.input,
        association_settings=settings.association,
    ) as store:
        grid = validate_store(
            store,
            log_base=a.log_base,
            geometry=a.geometry,
            feature_measure=a.feature_measure,
            input_settings=settings.input,
        )
        validate_catalogue_input(settings, grid)
        if settings.association.enabled != "off" and store.h0 is None:
            print(_h0_unavailable_message(settings), flush=True)
        sample = _draw_table(store, draws, settings)
        metadata = _manifest(settings, store, grid, sample)
        workers = min(_automatic_workers(settings.compute.workers), len(sample))
        batch = _automatic_batch_size(settings.compute.batch_size, grid, workers)
        if directory.exists() and any(directory.iterdir()):
            manifest = directory / "manifest.json"
            if not manifest.is_file():
                raise FileExistsError(f"Unrecognized catalogue directory {directory}.")
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if not settings.output.overwrite:
                if (
                    previous.get("fingerprint") == metadata["fingerprint"]
                    and previous.get("completed")
                    and all((directory / f).is_file() for f in previous["files"])
                ):
                    print(f"Catalogue is already complete at {directory}")
                    return directory
                raise FileExistsError(
                    "The catalogue directory is incomplete or belongs to different settings. "
                    "Choose a fresh output directory or set output.overwrite=true."
                )
        directory.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"Reference: {store.number_draws} draws. Measuring {len(sample)} draws on "
            f"{len(a.scales)} widths with {workers} worker(s).",
            flush=True,
        )
        summary = compute_ensemble_summary(
            store,
            grid,
            credible_mass=a.credible_mass,
            ordered_tails=False,
            batch_size=batch,
        )
        with TemporaryDirectory(dir=directory.parent) as tmp:
            stage = Path(tmp)
            save_settings(settings, stage / "settings.ini")
            floors, cuts = _extract(
                stage, settings, store, grid, summary, sample, workers, batch
            )
            select_and_match(
                stage,
                options,
                a.scales,
                metadata["spacing"],
                metadata["diagonal"],
                settings.association,
                metadata["ordered"],
            )
            if options.connections:
                summarize_connections(stage, sample.set_index("row").weight)
            metadata.update(
                completed=True,
                floors=floors,
                legacy_thresholds=cuts,
                files=sorted(p.name for p in stage.iterdir()),
            )
            (stage / "manifest.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            # Publish the manifest last. Never remove unrelated files in a run directory.
            directory.mkdir(exist_ok=True)
            old_manifest = directory / "manifest.json"
            if old_manifest.exists():
                old_manifest.unlink()
                for stale in set(previous.get("files", [])) - set(metadata["files"]):
                    if Path(stale).name == stale and stale in {
                        "associations.csv",
                        "association_samples.csv.gz",
                        "connections.csv.gz",
                        "connection_assignments.csv.gz",
                        "connection_summary.csv",
                    }:
                        (directory / stale).unlink(missing_ok=True)
            for name in metadata["files"]:
                os.replace(stage / name, directory / name)
            os.replace(stage / "manifest.json", old_manifest)
    print(f"Candidate catalogue saved at {directory}")
    return directory
