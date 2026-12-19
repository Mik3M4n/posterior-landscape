"""Inspect connection strengths at fixed reference topology."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .candidate_links import _strength_allowed
from .config import CatalogueSettings, validate_catalogue


def select_reference_connections(
    directory: str | Path,
    *,
    ridge_rule: str | None = None,
    ridge_min: float | None = None,
    valley_rule: str | None = None,
    valley_min: float | None = None,
    plateau_rule: str | None = None,
    plateau_min: float | None = None,
) -> pd.DataFrame:
    """Return all primary reference records with a boolean ``reselected`` column.

    Pass the original catalogue directory. Omitted options retain the run's
    settings. The legacy rule has no strength cut. The relative rule requires
    a finite strength at least as large as the specified minimum. Plateaus and
    depression floors share one rule. Arms, extrema and recurrence stay fixed.
    This does not assign posterior draws or estimate support for new selections.

    Example
    -------
    >>> from posterior_landscape.connection_selection import select_reference_connections
    >>> table = select_reference_connections("results/catalogue", ridge_rule="relative",
    ...                                      ridge_min=0.25, valley_rule="legacy")
    >>> ridges = table.loc[table.reselected & (table.kind == "ridge")]
    """
    source = Path(directory).expanduser()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or not manifest.get("completed"):
        raise ValueError(f"Unsupported or incomplete catalogue at {source}.")
    if not manifest.get("connections"):
        raise ValueError("Use the original catalogue with connections enabled.")
    options = manifest["catalogue"]
    for family, rule, minimum in (
        ("ridge", ridge_rule, ridge_min),
        ("valley", valley_rule, valley_min),
        ("plateau", plateau_rule, plateau_min),
    ):
        if rule is not None:
            options[family + "_rule"] = rule
        if minimum is not None:
            if isinstance(minimum, bool) or not isinstance(minimum, (float, int)):
                raise ValueError(f"{family}_min must be a number.")
            options[family + "_min"] = minimum
    settings = CatalogueSettings(**options)
    validate_catalogue(settings, tuple(manifest["scales"]))

    # The writer places all reference rows first, before any posterior draws.
    frames = []
    with pd.read_csv(
        source / "connections.csv.gz", chunksize=256, float_precision="round_trip"
    ) as reader:
        for chunk in reader:
            frames.append(chunk.loc[(chunk.row == -1) & (chunk.k == 0)])
            if (chunk.row != -1).any():
                break
    table = pd.concat(frames, ignore_index=True)
    table["reselected"] = pd.Series(
        [
            row.status in {"selected", "low_strength"}
            and (
                row.kind.endswith("_arm")
                or _strength_allowed(row.kind, row.strength, settings)
            )
            for row in table.itertuples()
        ],
        dtype=bool,
    )
    return table
