"""External-parameter associations for clean draw matches of a single morphology."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .association import (
    _binary_association,
    _circular_h0_nulls,
    _conditional_association,
    _continuous_association,
    _joint_association,
)
from .config import AssociationSettings

# A reference can change morphology in a draw. The measured position, strength
# and probability are properties of the draw detection.
_MEASURES = {
    "peak": ("peak_centroid", "A_P", "feature_probability"),
    "shoulder": ("shoulder_front", "C_S", "region_probability"),
    "pit": ("pit_centroid", "A_D", "deficit_probability"),
}


def _varies(values: np.ndarray) -> bool:
    """Reject constants before rank correlation and nearest-neighbour jitter."""
    if len(values) < 2:
        return False
    return np.ptp(values) > 16 * np.finfo(float).eps * np.max(np.abs(values))


def _measurements(group: pd.DataFrame, ordered: bool) -> pd.DataFrame:
    """Return one audit row per clean assignment, including missing estimates."""
    sample = group.loc[group.clean].copy()
    front = sample.kind.eq("shoulder")
    valid = front | sample.centroid_valid.eq(True)
    sample["position_method"] = sample.kind.map({k: v[0] for k, v in _MEASURES.items()})
    axes = ["position1", "position2"]
    for i, name in enumerate(axes, start=1):
        sample[name] = np.where(front, sample[f"m{i}"], sample[f"centroid{i}"]).astype(
            float
        )
    xy = sample[axes].to_numpy(dtype=float)
    sample.loc[~valid | ~np.isfinite(xy).all(axis=1), axes] = np.nan
    if ordered:
        x = sample.position1
        y = sample.position2
        positive = (x > 0) & (y > 0)
        sample["m_parallel"] = np.sqrt(x[positive]) * np.sqrt(y[positive])
        sample["q"] = y[positive] / x[positive]
        axes.extend(("m_parallel", "q"))
    return sample[
        ["id", "ref_kind", "kind", "position_method", *axes, "strength", "probability"]
    ]


def catalogue_associations(
    directory: Path,
    assignments: pd.DataFrame,
    draws: pd.DataFrame,
    options: AssociationSettings,
    *,
    ordered: bool = True,
) -> Path:
    """Write morphology-specific estimates and the contributing posterior rows.

    The native estimators require equally weighted samples and circular shifts
    within each chain in draw order. Positions must never mix centroids and
    front locations, even for detections assigned to one reference ID.
    """
    if draws.empty or draws.row.isna().any() or draws.row.duplicated().any():
        raise ValueError("Association requires distinct, nonmissing draw rows.")
    draws = draws.set_index("row").sort_index()
    weights = draws.weight.to_numpy(dtype=float)
    if not (np.isfinite(weights).all() and (weights > 0).all()) or not np.allclose(
        weights / weights.sum(), 1 / len(weights)
    ):
        raise ValueError("Catalogue associations require equal-weight posterior draws.")
    parameter = draws.parameter.to_numpy(dtype=float)
    if not np.isfinite(parameter).all() or draws.chain_id.isna().any():
        raise ValueError("Each draw requires a finite parameter and a chain ID.")
    rng = np.random.default_rng(options.random_seed)
    nulls = _circular_h0_nulls(
        parameter, draws.chain_id.to_numpy(), options.permutations, rng
    )
    records = []
    samples = []
    for identifier, rows in assignments.groupby("id", sort=True):
        group = rows.set_index("row", verify_integrity=True).sort_index()
        if not group.index.equals(draws.index) or group.ref_kind.nunique() != 1:
            raise ValueError(
                f"{identifier} needs one assignment per draw and one reference kind."
            )
        ref_kind = group.ref_kind.iloc[0]
        if not group.clean.equals(group.matched & ~group.ambiguous):
            raise ValueError(f"Inconsistent assignment flags for {identifier}.")
        sample = _measurements(group, ordered)
        samples.append(sample.join(draws[["parameter", "chain_id"]]))
        # Always include the reference morphology, even if it is never seen.
        kinds = [ref_kind, *sorted(set(group.loc[group.matched, "kind"]) - {ref_kind})]
        for kind in kinds:
            method, strength, probability = _MEASURES[kind]
            detected = group.matched & group.kind.eq(kind)
            clean = (group.clean & detected).to_numpy()
            include = (~group.ambiguous).to_numpy()
            values = sample.loc[sample.kind == kind].reindex(draws.index)
            x = values.position1.to_numpy(dtype=float)
            y = values.position2.to_numpy(dtype=float)
            located = clean & np.isfinite(x) & np.isfinite(y)
            record = {
                "id": identifier,
                "ref_kind": ref_kind,
                "kind": kind,
                "position_method": method,
                "strength_name": strength,
                "probability_name": probability,
                "parameter_name": options.parameter_name,
                "parameter_unit": options.parameter_unit,
                "n_draws": len(draws),
                "n_matched": int(detected.sum()),
                "n_ambiguous": int((detected & group.ambiguous).sum()),
                "n_clean": int(clean.sum()),
                "n_position": int(located.sum()),
                "n_comparison": int((include & ~clean).sum()),
            }
            effect = p_perm = np.nan
            if _varies(parameter[include]):
                effect, p_perm, _, _ = _binary_association(
                    parameter, clean, include, nulls
                )
            record.update(occurrence_rrb=effect, occurrence_p_perm=p_perm)
            quantities = ["position1", "position2", "strength", "probability"]
            if ordered:
                quantities.extend(("m_parallel", "q"))
            for name in quantities:
                z = values[name].to_numpy(dtype=float)
                keep = clean & np.isfinite(z)
                rho = mi = np.nan
                if _varies(parameter[keep]) and _varies(z[keep]):
                    rho, mi, _, _ = _continuous_association(
                        parameter, z, keep, nulls, k=options.knn
                    )
                record[name + "_n"] = int(keep.sum())
                record[name + "_rho"] = rho
                record[name + "_mi_bits"] = mi

            joint = conditional = lower = upper = np.nan
            if all(_varies(v[located]) for v in (parameter, x, y)):
                joint, _, _ = _joint_association(
                    parameter, x, y, located, nulls, k=options.knn
                )
                conditional, lower, upper, _ = _conditional_association(
                    parameter, x, y, located, nulls, options, rng
                )
            record.update(
                position_vector_mi_bits=joint,
                position2_given_position1_cmi_bits=conditional,
                position2_given_position1_cmi_lower=lower,
                position2_given_position1_cmi_upper=upper,
            )
            records.append(record)

    path = directory / "associations.csv"
    summary = pd.DataFrame(records) if records else pd.DataFrame(columns=["id", "kind"])
    audit = pd.concat(samples) if samples else pd.DataFrame(columns=["id", "kind"])
    summary.to_csv(path, index=False)
    audit.to_csv(directory / "association_samples.csv.gz", index_label="row")
    return path
