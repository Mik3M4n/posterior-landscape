"""Reselecting measured candidates must not require any posterior surfaces."""

from types import SimpleNamespace

import numpy as np
import pytest

from posterior_landscape.reselect import select_fronts


def options(**changes):
    defaults = dict(
        peak_rule="relative",
        pit_rule="relative",
        shoulder_rule="recurrence",
        peak_min=0.05,
        pit_min=0.05,
        shoulder_min=0.10,
        minimum_scales=2,
        require_recurrence=True,
        separate_associated=True,
    )
    return SimpleNamespace(**(defaults | changes))


def bands():
    peaks = [
        dict(
            kind="peak",
            id=f"P{j:03d}",
            key=key,
            k=k,
            global_extremum=(j == 1),
            passes=(j != 3),
        )
        for k in (0, 1)
        for j, key in enumerate([8, 14, 30], 1)
    ]
    fronts = [
        dict(kind="shoulder", id="S001", k=0, strength=np.nan),
        dict(kind="shoulder", id="S001", k=1, strength=0.16),
        dict(kind="shoulder", id="S002", k=1, strength=0.12),
    ]
    sections = [
        dict(id="S001", k=0, peak_keys="30", global_limits="", global_legacy=False),
        dict(
            id="S001",
            k=1,
            peak_keys="30|14",
            global_limits="0.05|1",
            global_legacy=False,
        ),
        dict(id="S002", k=1, peak_keys="", global_limits="", global_legacy=True),
    ]
    windows = [
        dict(k=k, rule="relative", upper_limit=limit)
        for k in (0, 1)
        for limit in [1.0, 0.05, 0.10]
    ]
    return peaks, fronts, sections, windows


@pytest.mark.parametrize("from_file", [False, True])
def test_partial_overlap_at_one_width_separates_whole_front(from_file):
    peaks, fronts, sections, windows = bands()
    if from_file:
        for record in peaks + fronts + sections + windows:
            record.update({k: str(v) for k, v in record.items()})
    select_fronts(peaks + fronts, sections, windows, options())
    assert [s["peak_ids"] for s in sections] == ["", "P001|P002", ""]
    assert [f["overlap_count"] for f in fronts] == [0, 1, 0]
    assert [f["status"] for f in fronts] == ["associated", "associated", "one_scale"]
    assert not any(f["selected"] for f in fronts)
    for f in fronts[:2]:
        assert f["associated_with"] == "P001|P002"
        assert f["n_pass"] == 2

    select_fronts(peaks + fronts, sections, windows, options(separate_associated=False))
    assert all(f["selected"] for f in fronts[:2])
    assert not fronts[2]["selected"]


def test_reselection_uses_actual_window_and_removes_previous_overlap():
    peaks, fronts, sections, windows = bands()
    select_fronts(peaks + fronts, sections, windows, options())
    assert sections[1]["qualifying_hit"]
    for p in peaks:
        if p["id"] == "P002":
            p["passes"] = False
    # A centre can fall outside the intermediate window at a different cut.
    select_fronts(peaks + fronts, sections, windows, options(peak_min=0.06))
    assert not sections[1]["qualifying_hit"]
    assert [f["selected"] for f in fronts] == [True, True, False]
    assert not any(f["associated"] for f in fronts)
    assert all(f["associated_with"] == "" for f in fronts)
    select_fronts(peaks + fronts, sections, windows, options(peak_rule="legacy"))
    assert [f["associated"] for f in fronts] == [False, False, True]
    assert sections[-1]["peak_ids"] == "P001"


def test_unbounded_front_can_recur_but_does_not_pass_contrast_cut():
    _, fronts, sections, windows = bands()
    select_fronts(fronts, sections, windows, options(shoulder_rule="relative"))
    assert [f["passes"] for f in fronts] == [False, True, True]
    assert [f["status"] for f in fronts] == [
        "low_strength",
        "low_strength",
        "one_scale",
    ]
    assert all(f["n_pass"] == 1 for f in fronts)
    assert not any(f["selected"] for f in fronts)
    select_fronts(fronts, sections, windows, options(minimum_scales=3))
    assert fronts[0]["status"] == "insufficient_scales"
    assert not any(f["selected"] for f in fronts)


def _archived_points():
    records = []
    windows = []
    for k in (0, 1):
        for i, strength in [(1, 0.1), (12, 0.05), (20, 0.01)]:
            records.append(
                dict(
                    k=k,
                    kind="peak",
                    i=i,
                    j=2,
                    key=i * 24 + 2,
                    boundary="none",
                    value=2.0,
                    persistence=1.0,
                    global_extremum=(i == 1),
                    legacy_pass=(i != 12),
                    discovered=True,
                    strength=strength,
                )
            )
        windows.extend(
            dict(
                k=k,
                rule=rule,
                upper_limit=limit,
                centroid1=position,
                centroid2=4.2,
                centroid_valid=True,
                geometry_valid=True,
                base=0.1,
                probability=0.5,
            )
            for rule, limit, position in [
                ("relative", 0.05, 2.0),
                ("relative", 1.0, 3.0),
                ("legacy", "", 4.0),
            ]
        )
    return records, windows


def test_reselection_from_saved_points_restores_measurements_and_ids():
    from posterior_landscape.reselect import select_points

    data, windows = _archived_points()
    grid = SimpleNamespace(
        geometry1=np.arange(24), geometry2=np.arange(24), typical_spacing=1
    )

    def replay(**kw):
        select_points(data, windows, options(**kw), grid, 2, draw=True)
        return [r["id"] for r in data if r["selected"] and r["representative"]]

    assert replay() == ["P001", "P002"]
    assert data[0]["centroid1"] == 2.0
    assert replay(peak_min=0.15) == ["P001"]
    assert data[0]["centroid1"] == 3.0
    assert replay(peak_rule="legacy") == ["P001", "P003"]
    assert data[0]["centroid1"] == 4.0
    assert replay(require_recurrence=False) == ["P001", "P002", "P003"]
    assert replay() == ["P001", "P002"]
    assert data[0]["centroid1"] == 2.0


def test_only_measured_criteria_can_be_reselected():
    from posterior_landscape.config import CatalogueSettings
    from posterior_landscape.reselect import _selection_options

    opts = CatalogueSettings(enabled=True)
    for change in (
        {"shoulder_rule": "legacy"},
        {"strength_mass": 0.8},
        {"shoulder_min": -0.5},
        {"peak_rule": "wrong"},
        {"minimum_scales": 1.1},
        {"distance_fraction": 0.0},
        {"separate_associated": "false"},
        {"peak_min": np.nan},
        {"ridge_min": 0.2},
    ):
        with pytest.raises(ValueError):
            _selection_options(opts, (0.0, 0.02), change)
    changed = _selection_options(
        opts, (0.0, 0.02), {"shoulder_rule": "relative", "shoulder_min": 0.15}
    )
    assert changed.shoulder_rule == "relative"
    assert not changed.connections


def test_archive_reselection_matches_a_new_extraction(tmp_path):
    import gzip
    import json
    from dataclasses import replace

    from test_local_shoulders import population

    from posterior_landscape.catalogue import run_catalogue
    from posterior_landscape.config import load_settings
    from posterior_landscape.reselect import reselect

    grid, density = population()
    _, no_front = population(False)
    source = tmp_path / "input.npz"
    np.savez(
        source,
        p=np.stack([density, no_front, density]),
        m1=grid.m1,
        m2=grid.m2,
        mask=grid.mask,
        log_base=np.e,
    )
    settings_file = tmp_path / "options.ini"
    settings_file.write_text(
        """[input]
file = input.npz
domain = ordered
[analysis]
scales = 0, 0.04
detect_shoulders = true
log_base = e
[compute]
workers = 1
[output]
directory = original
[catalogue]
enabled = true
connections = false
""",
        encoding="utf-8",
    )
    settings = load_settings(settings_file)
    original = run_catalogue(settings)
    cuts = dict(
        peak_rule="legacy",
        pit_rule="legacy",
        shoulder_rule="relative",
        shoulder_min=0.85,
        mixed=False,
        require_recurrence=False,
    )
    changed = run_catalogue(
        replace(
            settings,
            catalogue=replace(settings.catalogue, **cuts),
            output=replace(settings.output, directory=tmp_path / "other"),
        )
    )
    source.unlink()
    settings_file.unlink()

    def compare(left, right):
        for name in ("summary.csv", "reference.csv", "assignments.csv", "draws.csv"):
            assert (left / name).read_bytes() == (right / name).read_bytes()
        for name in ("candidates", "windows", "fronts", "sections"):
            path = f"{name}.csv.gz"
            with gzip.open(left / path) as x, gzip.open(right / path) as y:
                assert x.read() == y.read()

    result = reselect(original, tmp_path / "reranked", **cuts)
    compare(result, changed)
    before = (original / "summary.csv").read_bytes()
    assert (result / "summary.csv").read_bytes() != before
    restored = reselect(
        result,
        tmp_path / "restored",
        **{key: getattr(settings.catalogue, key) for key in cuts},
    )
    compare(original, restored)
    manifest = json.loads((result / "manifest.json").read_text())
    assert sorted(p.name for p in result.iterdir()) == sorted(
        ["manifest.json", *manifest["files"]]
    )
    assert "fingerprint" not in manifest
    assert not manifest["connections"]
    with pytest.raises(FileExistsError):
        reselect(original, result)
    with pytest.raises(ValueError):
        reselect(original, tmp_path / "no_output", shoulder_rule="legacy")
    assert not (tmp_path / "no_output").exists()

    sections = result / "sections.csv.gz"
    with gzip.open(sections) as stream:
        header = stream.readline()
    with gzip.open(sections, "wb") as stream:
        stream.write(header)
    with pytest.raises(ValueError, match="shoulder sections"):
        reselect(result, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()
