"""Offline inspection never changes endpoint selection or recurrence."""

import json
from dataclasses import asdict

import pandas as pd
import pytest

from posterior_landscape.config import CatalogueSettings
from posterior_landscape.connection_selection import select_reference_connections


def archive(path, rows):
    settings = CatalogueSettings(enabled=True, valley_rule="relative", valley_min=0.2)
    manifest = {
        "schema": 1,
        "completed": True,
        "scales": [0.0, 0.1],
        "connections": True,
        "catalogue": asdict(settings),
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    fields = ["row", "k", "kind", "strength", "status"]
    data = pd.DataFrame(rows, columns=fields)
    data["selected"] = data.status == "selected"
    data.to_csv(path / "connections.csv.gz", index=False)


def test_reference_selection_preserves_the_original_topology(tmp_path):
    archive(
        tmp_path,
        [
            (-1, 0, "ridge_arm", None, "selected"),
            (-1, 0, "ridge", 0.15, "selected"),
            (-1, 0, "valley", 0.1, "low_strength"),
            (-1, 0, "valley", 0.9, "filtered"),
            (-1, 0, "plateau", 0.25, "selected"),
            (-1, 0, "depression_floor", 0.2, "selected"),
            (-1, 1, "ridge", 0.9, "other_scale"),
            (0, 0, "ridge", 0.7, "selected"),
        ],
    )
    baseline = select_reference_connections(tmp_path)
    assert baseline.reselected.equals(baseline.selected)
    changed = select_reference_connections(
        tmp_path,
        ridge_rule="relative",
        ridge_min=0.2,
        valley_rule="legacy",
        plateau_rule="relative",
        plateau_min=0.25,
    )
    assert changed.reselected.tolist() == [True, False, True, False, True, False]
    assert changed.selected.equals(baseline.selected)
    assert select_reference_connections(tmp_path).equals(baseline)


def test_empty_reference_and_invalid_options(tmp_path):
    archive(tmp_path, [])
    result = select_reference_connections(tmp_path)
    assert result.empty and result.reselected.dtype == bool
    for changes in (
        {"ridge_min": False},
        {"valley_min": 1.1},
        {"plateau_rule": "invalid"},
    ):
        with pytest.raises(ValueError):
            select_reference_connections(tmp_path, **changes)
