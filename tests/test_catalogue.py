"""Public commands, matching conventions, format independence and safeguards."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from posterior_landscape.__main__ import main
from posterior_landscape.catalogue_selection import feasible_pairs, match_draw
from posterior_landscape.config import load_settings


def test_feasible_assignment_precedes_distance_minimization():
    # The unconstrained solution uses the diagonal and loses the second match.
    assert feasible_pairs(np.array([[0, 0.9], [0.9, 1.1]]), 1.0) == {0: 1, 1: 0}
    assert feasible_pairs(np.empty((2, 0)), 1.0) == {}
    assert feasible_pairs(np.empty((0, 1)), 1.0) == {}


def test_mixed_pool_one_to_one_and_ambiguity():
    refs = [{"id": "S1", "kind": "shoulder", "x": 1, "y": 1}]
    pool = [
        {"id": "P1", "kind": "peak", "x": 1.09, "y": 1},
        {"id": "P2", "kind": "peak", "x": 1.11, "y": 1},
        {"id": "D1", "kind": "pit", "x": 1, "y": 1},
    ]

    def compare(mixed):
        return list(match_draw(0, refs, pool, mixed=mixed, spacing=0.025, limit=0.1))

    (mixed,) = compare(True)
    assert mixed["kind"] == "peak" and mixed["eligible"] == 1
    assert mixed["ambiguous"] and not mixed["clean"]
    assert compare(False)[0]["kind"] == "unmatched"
    refs.append({"id": "P1", "kind": "peak", "x": 1.07, "y": 1})
    assert len({r["candidate_id"] for r in compare(True) if r["matched"]}) == 2


def make_input(directory):
    axis = np.geomspace(1, 50, 39)
    x, y = np.meshgrid(np.log(axis), np.log(axis), indexing="ij")
    mask = x >= y
    densities = np.stack(
        [
            np.where(mask, np.exp(-((x - m) ** 2 + (y - 1.1) ** 2) / 0.16) + 0.0002, 0)
            for m in np.linspace(2.2, 2.45, 6)
        ]
    )
    arrays = {"p": densities, "m1": axis, "m2": axis, "mask": mask}
    np.savez(directory / "draws.npz", **arrays)
    with h5py.File(directory / "draws.h5", "w") as handle:
        for name, value in arrays.items():
            handle[name] = value


def ini(folder, kind, extra="", scales="0, 0.04"):
    path = folder / f"{kind}.ini"
    path.write_text(
        f"""[input]
file = draws.{kind}
domain = ordered
density_measure = log
[analysis]
geometry = log
feature_measure = linear
scales = {scales}
detect_shoulders = false
[compute]
workers = 1
[output]
directory = out-{kind}
[catalogue]
enabled = true
{extra}
""",
        encoding="utf-8",
    )
    return str(path)


@pytest.mark.parametrize("name", ["gw", "pixelpop"])
def test_baseline_ini(name):
    config = load_settings(Path(__file__).parents[1] / f"settings.{name}.v1.ini")
    options = config.catalogue
    assert options.enabled and options.mixed and options.separate_associated
    assert options.peak_min == options.pit_min == 0.05
    assert options.shoulder_rule == "recurrence"
    assert config.analysis.detect_shoulders
    assert options.minimum_scales == 2


@pytest.mark.parametrize(
    "extra",
    [
        "pit_min = nan",
        "distance_fraction = 0",
        "peak_rule = rel",
        "minimum_scales = 3",
        "shoulde_rule = relative",
    ],
)
def test_config_errors(tmp_path, extra):
    with pytest.raises(ValueError):
        load_settings(ini(tmp_path, "npz", extra))


def test_nodal_npz_and_h5_agree_in_different_measure(tmp_path):
    make_input(tmp_path)
    for kind in ("h5", "npz"):
        config = ini(tmp_path, kind)
        assert main(["catalogue", config, "--draws", "3"]) == 0
        out = tmp_path / f"out-{kind}" / "catalogue"
        manifest = json.loads((out / "manifest.json").read_text())
        assert (manifest["reference_draws"], manifest["draws"]) == (6, 3)
        assert pd.read_csv(out / "draws.csv").row.tolist() == [1, 3, 5]
        table = pd.read_csv(out / "summary.csv")
        assert table.P_morph.between(0, 1).all()
        before = (out / "manifest.json").stat().st_mtime_ns
        assert main(["catalogue", config, "--draws", "3"]) == 0
        assert main(["catalogue", config, "--draws", "4"]) == 1
        assert (out / "manifest.json").stat().st_mtime_ns == before
    for name in ("summary.csv", "candidates.csv.gz", "assignments.csv"):
        h5, npz = [
            pd.read_csv(tmp_path / f"out-{k}" / "catalogue" / name)
            for k in ("h5", "npz")
        ]
        pd.testing.assert_frame_equal(h5, npz, rtol=1e-12, atol=1e-14)
    (tmp_path / "draws.npz").unlink()
    replay = ["reselect", str(out), "--output", str(tmp_path / "choice"), "--no-mixed"]
    assert main(replay) == 0
    assert main(replay) == 1
    assert (tmp_path / "choice" / "reference.csv").is_file()
