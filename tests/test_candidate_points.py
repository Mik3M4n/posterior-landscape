"""Small surfaces with known saddles for the optional multiscale catalogue."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from posterior_landscape import topology
from posterior_landscape.candidate_points import (
    discover_points,
    global_windows,
    group_points,
    legacy_window,
)
from posterior_landscape.io import Grid, quadrature_weights


def grid_and_density() -> tuple[Grid, np.ndarray]:
    axis = np.arange(1.0, 22.0)
    ell = np.log(axis)
    weights = quadrature_weights(axis)
    grid = Grid(
        axis,
        axis,
        ell,
        ell,
        axis,
        axis,
        np.ones((21, 21), dtype=bool),
        weights,
        weights,
        np.e,
        "linear",
        feature_measure="linear",
        domain="full",
        ordered_domain=False,
    )
    # The 10 and 9.9 maxima merge at 9.82, then merge with the 8 peak at 3.
    heights = np.array(
        [1, 2, 6, 9, 10, 9.82, 9.9, 8, 7, 5, 4, 3, 4, 6, 8, 7, 6, 4, 3, 2, 1]
    )
    return grid, heights[:, None] * np.exp(-0.2 * (axis[None, :] - 11.0) ** 2)


class CandidatePointTests(unittest.TestCase):
    def setUp(self):
        self.grid, self.density = grid_and_density()
        self.prepared = topology.prepare_field(self.density, self.grid)

    def candidates(self, k=0, **kwargs):
        p = self.prepared
        kwargs.setdefault("threshold", p.threshold_diagnostics.threshold)
        kwargs.setdefault("floor", p.threshold_diagnostics.numerical_floor)
        return discover_points(
            p.field, self.grid, p.join_tree, p.split_tree, scale_index=k, **kwargs
        )

    def test_prepared_field_reuses_trees_without_altering_catalogue(self):
        options = dict(detect_shoulders=False, detect_plateaus=False)
        native = topology.analyze_field(self.density, self.grid, **options)
        with patch.object(topology, "_build_tree", side_effect=AssertionError):
            self.candidates()
            reuse = topology.analyze_field(
                self.density, self.grid, prepared=self.prepared, **options
            )
        self.assertEqual(native.persistence_threshold, reuse.persistence_threshold)
        np.testing.assert_array_equal(native.peak_labels, reuse.peak_labels)
        np.testing.assert_array_equal(native.pit_labels, reuse.pit_labels)
        for a, b in zip(native.points, reuse.points, strict=True):
            self.assertEqual((a.kind, a.index), (b.kind, b.index))
            np.testing.assert_allclose(a.mass_centroid, b.mass_centroid)
            np.testing.assert_equal(a.feature_region_mask, b.feature_region_mask)
        with self.assertRaises(ValueError):
            topology.analyze_field(
                self.density, self.grid, scale=0.1, prepared=self.prepared, **options
            )

    def test_global_window_ignores_a_small_adjacent_fluctuation(self):
        main, weak, other = (p for p in self.candidates() if p.kind == "peak")
        self.assertFalse(weak.passes)
        self.assertAlmostEqual(weak.strength, 1 - 9.82 / 9.9)
        self.assertAlmostEqual(other.strength, 1 - 3 / 8)
        self.assertTrue(main.global_extremum)
        self.assertTrue(main.passes)
        self.assertAlmostEqual(main.strength, 1 - 9.82 / 10)
        self.assertAlmostEqual(main.feature.relative_prominence, 1 - 3 / 10)
        self.assertFalse(main.raw_feature.measurement_valid)
        self.assertTrue(main.feature.measurement_valid)
        self.assertIn(main.key, main.region_indices)
        self.assertNotIn(main.key, main.raw_region_indices)
        isolated = self.candidates(peak_min=1.0)[0]
        self.assertEqual(isolated.feature.base_level, 0.0)

    def test_archive_survives_explicit_cut_below_numerical_floor(self):
        relative = self.candidates(threshold=0, floor=0.001)
        legacy = self.candidates(threshold=0, floor=0.001, peak_rule="legacy")
        weak = relative[1]
        self.assertEqual(weak.key, legacy[1].key)
        self.assertFalse(weak.discovered)
        self.assertTrue(weak.legacy_pass)
        self.assertFalse(weak.relative)
        self.assertTrue(legacy[1].passes)
        self.assertFalse(group_points([relative], self.grid)[1].selected)
        self.assertTrue(group_points([legacy], self.grid)[1].selected)

    def test_independent_pit_rule(self):
        self.prepared = topology.prepare_field(11.0 - self.density, self.grid)
        relative = self.candidates(peak_rule="legacy")
        legacy = self.candidates(pit_rule="legacy")
        a = next(p for p in relative if p.feature.index == (6, 10))
        b = next(p for p in legacy if p.feature.index == (6, 10))
        self.assertEqual(a.kind, "pit")
        self.assertAlmostEqual(a.strength, 1 - 1.1 / 1.18)
        self.assertTrue(a.passes)
        self.assertFalse(b.passes)

    def test_anchor_recurrence_and_archive(self):
        # The weak local peak passes twice but fails the first cut.
        levels = [
            self.candidates(),
            self.candidates(1, peak_min=0),
            self.candidates(2, peak_min=0),
        ]
        references = group_points(levels, self.grid)
        self.assertEqual(references[1].n_pass, 2)
        self.assertTrue(references[1].selected)
        self.assertFalse(group_points(levels, self.grid, draw=True)[1].selected)
        self.assertFalse(group_points(levels, self.grid, min_scales=3)[1].selected)
        levels[0].pop(1)
        groups = group_points(levels, self.grid)
        extras = [g for g in groups if g.status == "later_only"]
        self.assertEqual(len(extras), 2)
        self.assertTrue(all(not g.selected for g in extras))
        self.assertEqual(sum(len(g.members) for g in groups), sum(map(len, levels)))
        self.assertEqual(len(groups), len({g.id for g in groups}))

    def test_window_reselection_exactly_reproduces_direct_geometry(self):
        points = self.candidates()
        args = (self.prepared.join_tree, self.prepared.field, self.grid, points)
        windows = global_windows(*args)
        limits = [limit for limit, *_ in windows]
        self.assertEqual(limits, [points[1].strength, points[2].strength, 1.0])
        self.assertIs(windows[1][1], points[0].feature)
        for cut in (0, *limits, np.nextafter(limits[0], np.inf), 0.99):
            with self.subTest(cut=cut):
                point = self.candidates(peak_min=cut)[0]
                _, feature, indices = next(w for w in windows if cut <= w[0])
                self.assertEqual(point.feature.base_level, feature.base_level)
                np.testing.assert_equal(
                    feature.mass_centroid, point.feature.mass_centroid
                )
                np.testing.assert_array_equal(indices, point.region_indices)
        old, indices = legacy_window(*args)
        legacy = self.candidates(peak_rule="legacy")[0]
        self.assertEqual(old.base_level, legacy.feature.base_level)
        np.testing.assert_array_equal(indices, legacy.region_indices)

    def test_window_reselection_never_promotes_a_subfloor_peak(self):
        points = self.candidates(floor=0.001, threshold=0)
        args = (self.prepared.join_tree, self.prepared.field, self.grid, points)
        windows = global_windows(*args)
        self.assertEqual([w[0] for w in windows], [points[2].strength, 1.0])
        self.assertLess(windows[0][1].base_level, legacy_window(*args)[0].base_level)

    def test_corner_pit_is_archived(self):
        self.grid.mask[:] = self.grid.m1[:, None] >= self.grid.m2[None, :]
        self.prepared = topology.prepare_field(self.density, self.grid)
        groups = group_points([self.candidates()], self.grid)
        corners = [
            g
            for g in groups
            if g.anchor.kind == "pit" and g.anchor.feature.boundary_type == "outer+mask"
        ]
        self.assertTrue(corners)
        self.assertTrue(all(g.status == "corner" for g in corners))

    def test_invalid_thresholds(self):
        for kwargs in (
            {"floor": -1},
            {"threshold": np.nan},
            {"peak_min": 1.1},
            {"pit_min": np.inf},
            {"peak_rule": "invalid"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.candidates(**kwargs)
        with self.assertRaises(ValueError):
            group_points([self.candidates()], self.grid, min_scales=2)
