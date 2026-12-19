"""Re-run candidate selection and matching using the saved scale measurements."""

from __future__ import annotations

import csv
import gzip
import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .candidate_points import PointCandidate, group_points
from .config import AssociationSettings, CatalogueSettings, validate_catalogue
from .topology import PointFeature


def _flag(value) -> bool:
    if value in (True, "True", "true", "1"):
        return True
    if value in (False, "False", "false", "0"):
        return False
    raise ValueError(f"Unknown catalogue flag {value!r}.")


def _strength(candidate: dict) -> float:
    x = candidate["strength"]
    return math.nan if x is None or x == "" else float(x)


def _active_windows(windows: list[dict], options: CatalogueSettings) -> dict[int, dict]:
    """First qualifying-merge geometry for each smoothing scale."""

    active = {}
    for w in windows:
        if w["rule"] != options.peak_rule:
            continue
        k = int(w["k"])
        if w["rule"] == "relative":
            limit = float(w["upper_limit"])
            if limit < options.peak_min:
                continue
            if k in active and float(active[k]["upper_limit"]) <= limit:
                continue
        active[k] = w
    return active


def select_fronts(
    candidates: list[dict],
    sections: list[dict],
    windows: list[dict],
    options: CatalogueSettings,
) -> None:
    """Update overlap and inclusion for each front in a single field.

    All sections count for overlap, including those with no contrast
    measurement. Peaks need only qualify at that same scale. The full
    front group is associated if any section at any width intersects.
    """

    fronts = defaultdict(list)
    peaks = {}
    primary = {}
    for record in candidates:
        k = int(record["k"])
        if record["kind"] == "shoulder":
            fronts[record["id"]].append(record)
        elif record["kind"] == "peak" and _flag(record["passes"]):
            if _flag(record["global_extremum"]):
                primary[k] = record["id"]
            else:
                peaks[k, int(record["key"])] = record["id"]

    active = _active_windows(windows, options)
    associated = defaultdict(set)
    counts = defaultdict(int)
    for section in sections:
        k = int(section["k"])
        identifier = section["id"]
        hits = {
            peaks[k, int(key)]
            for key in section["peak_keys"].split("|")
            if key and (k, int(key)) in peaks
        }
        if k in primary:
            if options.peak_rule == "legacy":
                inside = _flag(section["global_legacy"])
            else:
                limit = float(active[k]["upper_limit"])
                inside = any(
                    float(stop) == limit
                    for stop in section["global_limits"].split("|")
                    if stop
                )
            if inside:
                hits.add(primary[k])
        section.update(qualifying_hit=bool(hits), peak_ids="|".join(sorted(hits)))
        counts[identifier, k] += bool(hits)
        associated[identifier].update(hits)

    for identifier, members in fronts.items():
        labels = sorted(associated[identifier])
        for member in members:
            strength = _strength(member)
            member["passes"] = options.shoulder_rule != "relative" or (
                math.isfinite(strength) and strength >= options.shoulder_min
            )
        n_pass = sum(member["passes"] for member in members)
        if len(members) < options.minimum_scales:
            status = "one_scale" if len(members) == 1 else "insufficient_scales"
        elif n_pass < options.minimum_scales:
            status = "low_strength"
        else:
            status = "associated" if labels else "standalone"
        for member in members:
            member.update(
                n_scales=len(members),
                n_pass=n_pass,
                status=status,
                selected=(
                    n_pass >= options.minimum_scales
                    and not (labels and options.separate_associated)
                ),
                associated=bool(labels),
                associated_with="|".join(labels),
                overlap_count=counts[identifier, int(member["k"])],
            )


def _restore_point(record: dict, options: CatalogueSettings) -> PointCandidate:
    """Recover the small subset of a point needed for grouping across scales."""

    kind = record["kind"]
    index = (int(record["i"]), int(record["j"]))
    native = PointFeature(
        kind=kind,
        index=index,
        value=float(record["value"]),
        persistence=float(record["persistence"]),
        boundary=record["boundary"] != "none",
        boundary_type=record["boundary"],
        relative_prominence=_strength(record),
    )
    cut = options.peak_min if kind == "peak" else options.pit_min
    global_extremum = _flag(record["global_extremum"])
    discovered = _flag(record["discovered"])
    empty = np.empty(0, dtype=np.intp)
    return PointCandidate(
        key=int(record["key"]),
        scale_index=int(record["k"]),
        global_extremum=global_extremum,
        rule=options.peak_rule if kind == "peak" else options.pit_rule,
        discovered=discovered,
        legacy_pass=_flag(record["legacy_pass"]),
        relative=discovered and (global_extremum or native.relative_prominence >= cut),
        feature=native,
        raw_feature=native,
        region_indices=empty,
        raw_region_indices=empty,
    )


def select_points(
    candidates: list[dict],
    windows: list[dict],
    options: CatalogueSettings,
    grid,
    n_scales: int,
    *,
    draw: bool,
) -> None:
    """Regroup a field and restore the active global-peak window in place."""

    levels = [[] for _ in range(n_scales)]
    records = {}
    active = _active_windows(windows, options)
    for record in candidates:
        if record["kind"] == "shoulder":
            continue
        if record["kind"] not in ("peak", "pit"):
            raise ValueError(f"Unknown candidate kind {record['kind']!r}.")
        p = _restore_point(record, options)
        k = p.scale_index
        marker = k, p.kind, p.key
        if not 0 <= k < n_scales or marker in records:
            raise ValueError(f"Invalid or duplicate point in archive at {marker}.")
        levels[k].append(p)
        records[marker] = record
        if p.global_extremum and p.kind == "peak":
            if k not in active:
                raise ValueError(f"Missing global-peak window at scale index {k}.")
            window = active[k]
            for key in (
                "base",
                "centroid1",
                "centroid2",
                "centroid_valid",
                "probability",
                "geometry_valid",
            ):
                record[key] = window[key]

    for points in levels:
        points.sort(key=lambda point: point.key)
    groups = group_points(levels, grid, min_scales=options.minimum_scales, draw=draw)
    # Match the order of a fresh extraction. Changing the point rule can
    # move an extremum between a first-scale group and a later singleton.
    ordered = []
    for group in groups:
        status = group.selection_status(draw and not options.require_recurrence)
        for k, point in group.members.items():
            record = records[k, point.kind, point.key]
            record.update(
                id=group.id,
                relative=point.relative,
                passes=point.passes,
                n_pass=group.n_pass,
                n_scales=len(group.members),
                representative=point is group.anchor,
                selected=status == "selected",
                status=status,
            )
            ordered.append(record)
    ordered.extend(c for c in candidates if c["kind"] == "shoulder")
    candidates[:] = ordered


def _stream_groups(reader):
    """Keep only one draw from each long table in memory."""

    return groupby(reader, lambda r: int(r["row"]))


def _compressed_table(path: Path, mode: str):
    return gzip.open(path, mode, encoding="utf-8", newline="", compresslevel=4)


def _rewrite_archive(source, target, grid, n_scales, options):
    with (
        _compressed_table(source / "candidates.csv.gz", "rt") as c_in,
        _compressed_table(source / "sections.csv.gz", "rt") as s_in,
        _compressed_table(source / "windows.csv.gz", "rt") as w_in,
        _compressed_table(target / "candidates.csv.gz", "wt") as c_out,
        _compressed_table(target / "sections.csv.gz", "wt") as s_out,
        (source / "draws.csv").open(encoding="utf-8", newline="") as draws,
    ):
        cr, sr = csv.DictReader(c_in), csv.DictReader(s_in)
        cw = csv.DictWriter(c_out, fieldnames=cr.fieldnames)
        sw = csv.DictWriter(s_out, fieldnames=sr.fieldnames)
        cw.writeheader()
        sw.writeheader()
        groups = _stream_groups(cr)
        windows = _stream_groups(csv.DictReader(w_in))
        sections = _stream_groups(sr)
        current = next(sections, None)
        rows = [-1] + [int(d["row"]) for d in csv.DictReader(draws)]
        if len(set(rows)) != len(rows):
            raise ValueError("Duplicate draw IDs in catalogue.")
        for row in rows:
            c_id, records = next(groups, (None, None))
            w_id, limits = next(windows, (None, None))
            if c_id != row or w_id != row:
                raise ValueError(f"Missing or misordered candidate data for row {row}.")
            candidates, bounds = list(records), list(limits)
            parts = []
            if current is not None and current[0] == row:
                parts = list(current[1])
                current = next(sections, None)
            # Missing sections could silently turn an associated front into
            # a standalone reference feature.
            expected = {
                (r["id"], r["k"]): int(r["n_sections"])
                for r in candidates
                if r["kind"] == "shoulder"
            }
            if Counter((s["id"], s["k"]) for s in parts) != expected:
                raise ValueError(f"Inconsistent shoulder sections for row {row}.")
            select_points(candidates, bounds, options, grid, n_scales, draw=row != -1)
            select_fronts(candidates, parts, bounds, options)
            cw.writerows(candidates)
            sw.writerows(parts)
        if current or next(groups, None) or next(windows, None):
            raise ValueError("Unexpected rows at the end of the catalogue.")


_ALLOWED = {
    "peak_rule",
    "pit_rule",
    "shoulder_rule",
    "peak_min",
    "pit_min",
    "shoulder_min",
    "minimum_scales",
    "distance_fraction",
    "require_recurrence",
    "separate_associated",
    "mixed",
}


def _selection_options(original, scales, changes):
    unknown = set(changes) - _ALLOWED
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Cannot reselect {names} from this archive.")
    for name, value in changes.items():
        default = getattr(CatalogueSettings, name)
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean.")
        elif isinstance(default, int):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number.")
    options = replace(original, connections=False, **changes)
    validate_catalogue(options, scales)
    if (original.shoulder_rule == "legacy") != (options.shoulder_rule == "legacy"):
        raise ValueError("Changing the shoulder detector requires a new extraction.")
    return options


def reselect(source: Path, output: Path, **changes) -> Path:
    """Select and reassign measured points and shoulders in a fresh directory.

    Accepts the catalogue directory itself. No input density, chain, or
    analysis settings file is accessed. Connections depend on the topology
    and are deliberately omitted from the reselected output.
    """

    from .catalogue_selection import select_and_match

    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new catalogue directory. {output} exists.")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or not manifest.get("completed"):
        raise ValueError(f"Unsupported or incomplete catalogue at {source}.")
    scales = tuple(manifest["scales"])
    original = CatalogueSettings(**manifest["catalogue"])
    options = _selection_options(original, scales, changes)
    association = AssociationSettings(**manifest["association"])
    with np.load(source / "reference_field.npz", allow_pickle=False) as arrays:
        grid = SimpleNamespace(
            geometry1=arrays["geometry1"],
            geometry2=arrays["geometry2"],
            typical_spacing=manifest["spacing"],
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        target = Path(temp)
        for name in ("draws.csv", "windows.csv.gz", "reference_field.npz"):
            shutil.copyfile(source / name, target / name)
        if (source / "fronts.csv.gz").is_file():
            shutil.copyfile(source / "fronts.csv.gz", target / "fronts.csv.gz")
        _rewrite_archive(source, target, grid, len(scales), options)
        select_and_match(
            target,
            options,
            scales,
            manifest["spacing"],
            manifest["diagonal"],
            association,
            manifest["ordered"],
        )
        manifest.pop("fingerprint", None)
        manifest.update(
            catalogue=asdict(options),
            connections=False,
            reselected_from=str(source),
            selection_changes=changes,
            files=sorted(p.name for p in target.iterdir()),
        )
        (target / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        target.rename(output)
    return output
