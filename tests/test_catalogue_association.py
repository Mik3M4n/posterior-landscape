"""Checks on the catalogue interface to the native association estimators."""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from posterior_landscape.catalogue_association import catalogue_associations
from posterior_landscape.config import AssociationSettings


def sample():
    n = 120
    x = np.arange(n)
    rows = 5 + 10 * x
    draws = pd.DataFrame(
        {
            "row": rows,
            "parameter": 40.0 + x,
            "chain_id": np.repeat(["a", "b"], n // 2),
            "weight": np.full(n, 1 / n),
        }
    )
    matched = x < n - 4
    ambiguous = (x % 18 == 0) & matched
    frame = pd.DataFrame(
        {
            "id": "S007",
            "ref_kind": "shoulder",
            "row": rows,
            "matched": matched,
            "kind": np.where(
                matched, np.where(x < 60, "peak", "shoulder"), "unmatched"
            ),
            "clean": matched & ~ambiguous,
            "ambiguous": ambiguous,
            "m1": 190.0 - x,
            "m2": 15 + x / 11,
            "centroid1": 50 + x * 0.1,
            "centroid2": 20 + x * 0.03,
            "centroid_valid": (x < 59),
            "probability": np.where(x < 60, x / n, np.nan),
            "strength": np.where(x % 17 == 0, np.nan, x / n),
        }
    )
    return frame, draws


OPTIONS = AssociationSettings(permutations=3, uncertainty_resamples=3, random_seed=2)


def test_separate_locations_and_keep_row_ids(tmp_path):
    a, d = sample()
    path = catalogue_associations(
        tmp_path, a.iloc[::-1], d.sample(frac=1, random_state=1), OPTIONS
    )
    result = pd.read_csv(path).set_index("kind")
    p, s = result.loc["peak"], result.loc["shoulder"]
    assert s.position_method == "shoulder_front" and s.strength_name == "C_S"
    assert p.position_method == "peak_centroid" and p.strength_name == "A_P"
    assert p.n_position == p.n_clean - 1
    assert s.n_position == s.n_clean
    assert s.probability_n == 0
    assert s.strength_n < s.n_clean
    assert np.isclose(p.position1_rho, 1)
    assert np.isclose(s.position1_rho, -1)
    assert p.position_vector_mi_bits > 0
    assert np.isfinite(s.position2_given_position1_cmi_bits)
    assert (result.n_comparison + result.n_clean == (~a.ambiguous).sum()).all()
    rows = pd.read_csv(tmp_path / "association_samples.csv.gz").set_index("row")
    assert set(rows.index) == set(a.loc[a.clean, "row"])
    assert rows.loc[15, "chain_id"] == "a"
    assert rows.loc[15, "parameter"] == 41
    assert rows.loc[15, "position1"] == 50.1
    assert np.isclose(rows.loc[15, "m_parallel"], np.sqrt(50.1 * 20.03))
    assert np.isclose(rows.loc[15, "q"], 20.03 / 50.1)
    assert rows.loc[605, "position1"] == 130
    assert np.isnan(rows.loc[595, "position1"])
    assert np.isfinite(rows.loc[595, "strength"])


def test_constant_parameter_and_short_series(tmp_path):
    a, d = sample()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d["parameter"] = 7
        out = pd.read_csv(
            catalogue_associations(tmp_path, a, d, OPTIONS, ordered=False)
        )
        assert "m_parallel_n" not in out
        assert out.position1_rho.isna().all()
        assert out.position_vector_mi_bits.isna().all()
        assert out.occurrence_rrb.isna().all()
        a, d = sample()
        out = pd.read_csv(
            catalogue_associations(tmp_path, a.iloc[:10], d.iloc[:10], OPTIONS)
        )
        assert out.position1_rho.isna().all()
        assert out.position_vector_mi_bits.isna().all()
        assert out.position1_n.sum() == a.iloc[:10].clean.sum()


def test_constant_centroid_and_custom_labels(tmp_path):
    a, d = sample()
    a["ref_kind"] = "pit"
    a.loc[a.matched, "kind"] = "pit"
    a["centroid1"] = 7
    a["strength"] = 0.3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = pd.read_csv(
            catalogue_associations(
                tmp_path, a, d, replace(OPTIONS, parameter_name="omega")
            )
        )
    row = out.iloc[0]
    assert row.parameter_name == "omega"
    assert row.strength_name == "A_D"
    assert np.isnan(row.strength_rho)
    assert np.isnan(row.position1_rho)
    assert np.isclose(row.position2_rho, 1)
    assert np.isnan(row.position_vector_mi_bits)


def test_alignment_and_weights_checked(tmp_path):
    a, d = sample()
    with pytest.raises(ValueError, match="one assignment per draw"):
        catalogue_associations(tmp_path, a.iloc[1:], d, OPTIONS)
    d.loc[1, "weight"] = 0.002
    with pytest.raises(ValueError, match="equal-weight"):
        catalogue_associations(tmp_path, a, d, OPTIONS)


def test_unmatched_and_empty_catalogue(tmp_path):
    a, d = sample()
    a["matched"] = False
    a["clean"] = False
    a["ambiguous"] = False
    a["kind"] = "unmatched"
    out = pd.read_csv(catalogue_associations(tmp_path, a, d, OPTIONS))
    assert len(out) == 1 and out.loc[0, "kind"] == "shoulder"
    assert out.loc[0, "n_clean"] == 0 and out.loc[0, "n_position"] == 0
    assert np.isnan(out.loc[0, "position1_mi_bits"])
    assert pd.read_csv(tmp_path / "association_samples.csv.gz").empty
    out = pd.read_csv(catalogue_associations(tmp_path, a.iloc[:0], d, OPTIONS))
    assert out.empty
    assert pd.read_csv(tmp_path / "association_samples.csv.gz").empty


def test_front_without_centroid(tmp_path):
    a, d = sample()
    a["centroid1"] = None
    a["centroid2"] = None
    a["centroid_valid"] = False
    out = pd.read_csv(catalogue_associations(tmp_path, a, d, OPTIONS)).set_index("kind")
    assert out.loc["peak", "m_parallel_n"] == 0
    assert out.loc["shoulder", "m_parallel_n"] == out.loc["shoulder", "n_clean"]
