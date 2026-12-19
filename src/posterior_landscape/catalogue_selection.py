"""One-to-one assignment and posterior summaries for archived detections."""

from __future__ import annotations

import csv
import gzip
import math
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .catalogue_association import catalogue_associations
from .config import AssociationSettings, CatalogueSettings
from .ensemble import _match_quality, weighted_quantile


def feasible_pairs(distances: np.ndarray, limit: float) -> dict[int, int]:
    """Maximise the number of admissible pairs, then minimise total distance."""
    n, m = distances.shape
    # Each reference may be left unmatched. The penalty exceeds the largest
    # possible sum of feasible distances. Forbidden edges cost more still.
    penalty = (n + 1) * limit
    costs = np.column_stack(
        (
            np.where(distances <= limit, distances, 2 * penalty),
            np.full((n, n), penalty),
        )
    )
    rows, cols = linear_sum_assignment(costs)
    return {int(i): int(j) for i, j in zip(rows, cols) if j < m}


MEASUREMENTS = (
    "k scale key m1 m2 q strength probability centroid1 centroid2 centroid_valid "
    "geometry_valid n_scales n_pass associated n_natural n_symmetric n_missing"
).split()
MATCH_FIELDS = [
    "row",
    "id",
    "ref_kind",
    "candidate_id",
    "matched",
    "ambiguous",
    "clean",
    "kind",
    "distance",
    "margin",
    "eligible",
    *MEASUREMENTS,
]


def match_draw(row, references, candidates, *, mixed, spacing, limit):
    """Match positions in analysis coordinates. Pits always compete separately."""
    pools = (
        [("peak", "shoulder"), ("pit",)]
        if mixed
        else [("peak",), ("shoulder",), ("pit",)]
    )
    for kinds in pools:
        refs = [t for t in references if t["kind"] in kinds]
        if not refs:
            continue
        pool = [t for t in candidates if t["kind"] in kinds]
        a, b = [
            np.array([(float(t["x"]), float(t["y"])) for t in items]).reshape(-1, 2)
            for items in (refs, pool)
        ]
        distances = cdist(a, b)
        matches = feasible_pairs(distances, limit)
        for i, ref in enumerate(refs):
            result = dict(
                row=row,
                id=ref["id"],
                ref_kind=ref["kind"],
                matched=i in matches,
                kind="unmatched",
                clean=False,
                ambiguous=False,
                eligible=int(np.sum(distances[i] <= limit)),
            )
            if i in matches:
                j = matches[i]
                detection = pool[j]
                # Keep the native ambiguity convention. Competitors on either
                # side matter, including near ties just outside the limit.
                distance, margin, ambiguous = _match_quality(
                    a, b, i, j, resolution=spacing
                )
                result.update(
                    candidate_id=detection["id"],
                    kind=detection["kind"],
                    distance=distance,
                    margin=margin,
                    ambiguous=ambiguous,
                    clean=not ambiguous,
                )
                result.update({k: detection.get(k) for k in MEASUREMENTS})
            yield result


def _mass(weights, mask):
    """Normalize once more after CSV round-trip, including the all-matched case."""
    return math.fsum(weights[mask]) / math.fsum(weights)


def _summaries(assignments, reference, weights):
    lookup = reference.set_index("id")
    for identifier, sample in assignments.groupby("id", sort=True):
        seed = lookup.loc[identifier]
        w = weights.loc[sample.row].to_numpy()
        if len(sample) != len(weights) or not sample.row.is_unique:
            raise ValueError(f"Incomplete assignments for {identifier}.")
        present = sample.matched.to_numpy(bool)
        clean = sample.clean.to_numpy(bool)
        info = dict(
            id=identifier,
            ref_kind=seed.kind,
            ref_m1=seed.m1,
            ref_m2=seed.m2,
            n=len(sample),
            matched=int(present.sum()),
            clean=int(clean.sum()),
            ambiguous=int(sample.ambiguous.sum()),
            none=int((~present).sum()),
            P_morph=_mass(w, present),
            P_clean=_mass(w, clean),
        )
        for kind in ("peak", "shoulder", "pit"):
            match = sample.kind.eq(kind).to_numpy() & present
            valid = match & clean
            info[kind] = int(match.sum())
            info["P_" + kind] = _mass(w, match)
            info["clean_" + kind] = int(valid.sum())
            if not valid.any():
                continue
            for key in (
                "m1",
                "m2",
                "q",
                "centroid1",
                "centroid2",
                "strength",
                "probability",
            ):
                values = sample[key].to_numpy(float)
                use = valid & np.isfinite(values) & (w > 0)
                if key.startswith("centroid"):
                    use &= sample.centroid_valid.eq(True).to_numpy()
                prefix = f"{kind}_{key}"
                info[prefix + "_n"] = int(use.sum())
                if use.any():
                    qv = weighted_quantile(values[use], (0.05, 0.5, 0.95), w[use])
                    for label, value in zip(("05", "50", "95"), qv):
                        info[f"{prefix}_{label}"] = value
        yield info


def select_and_match(
    directory: Path,
    options: CatalogueSettings,
    scales: tuple[float, ...],
    spacing: float,
    diagonal: float,
    association: AssociationSettings,
    ordered: bool,
) -> None:
    """Stream the candidate inventory one draw at a time, retaining all rows."""
    limit = max(4 * spacing, options.distance_fraction * diagonal)
    draws = pd.read_csv(directory / "draws.csv", float_precision="round_trip")
    weights = draws.set_index("row", verify_integrity=True).weight
    match_path = directory / "assignments.csv"
    with (
        gzip.open(
            directory / "candidates.csv.gz", "rt", encoding="utf-8", newline=""
        ) as src,
        match_path.open("w", encoding="utf-8", newline="") as dst,
    ):
        reader = csv.DictReader(src)
        groups = groupby(reader, lambda item: int(item["row"]))
        header, ref_rows = next(groups)
        if header != -1:
            raise ValueError("The reference must precede the posterior draws.")
        median = pd.DataFrame(list(ref_rows))
        strengths = median.pivot(index="id", columns="k", values="strength")
        strengths = strengths.reindex(columns=[str(i) for i in range(len(scales))])
        reference = median[median.representative == "True"].join(
            strengths.add_prefix("strength"), on="id"
        )
        reference.to_csv(directory / "reference.csv", index=False)
        refs = reference[reference.selected == "True"].to_dict(orient="records")
        writer = csv.DictWriter(dst, fieldnames=MATCH_FIELDS)
        writer.writeheader()
        for expected, (row, entries) in zip(draws.row, groups, strict=True):
            if row != expected:
                raise ValueError("Candidate rows are not aligned with the draw index.")
            pool = [
                r
                for r in entries
                if r["representative"] == "True" and r["selected"] == "True"
            ]
            writer.writerows(
                match_draw(
                    row, refs, pool, mixed=options.mixed, spacing=spacing, limit=limit
                )
            )
    matches = pd.read_csv(match_path, float_precision="round_trip")
    if matches.empty:
        pd.DataFrame(
            columns=["id", "ref_kind", "n", "matched", "clean", "P_morph"]
        ).to_csv(directory / "summary.csv", index=False)
        return
    summary = pd.DataFrame(_summaries(matches, reference, weights))
    summary.to_csv(directory / "summary.csv", index=False)
    if association.enabled != "off" and "parameter" in draws:
        catalogue_associations(directory, matches, draws, association, ordered=ordered)


def summarize_connections(directory, weights):
    """Keep the original endpoint-constrained topology separate from mixed matches."""
    path = directory / "connection_assignments.csv.gz"
    if not path.exists():
        return
    samples = pd.read_csv(
        path, usecols=["row", "id", "kind", "matched", "clean", "ambiguous"]
    )
    records = []
    for (identifier, kind), sample in samples.groupby(["id", "kind"]):
        if len(sample) != len(weights) or not sample.row.is_unique:
            raise ValueError(f"Incomplete connection assignments for {identifier}.")
        w = weights.loc[sample.row].to_numpy()
        records.append(
            dict(
                id=identifier,
                kind=kind,
                n=len(sample),
                matched=sample.matched.sum(),
                ambiguous=sample.ambiguous.sum(),
                clean=sample.clean.sum(),
                P_morph=_mass(w, sample.matched.to_numpy(bool)),
                P_clean=_mass(w, sample.clean.to_numpy(bool)),
            )
        )
    pd.DataFrame(
        records,
        columns=[
            "id",
            "kind",
            "n",
            "matched",
            "ambiguous",
            "clean",
            "P_morph",
            "P_clean",
        ],
    ).to_csv(directory / "connection_summary.csv", index=False)
