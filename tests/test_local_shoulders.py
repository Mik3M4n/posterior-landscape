"""Small analytic checks on the direction, onset and support of fixed-q fronts."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from posterior_landscape import topology
from posterior_landscape.ensemble import compute_ensemble_summary
from posterior_landscape.io import DensityStore, Grid, quadrature_weights
from posterior_landscape.local_shoulders import (
    _sampling,
    _section,
    _sections,
    front_position,
    group_shoulders,
    legacy_shoulders,
    local_shoulders,
    reference_profiles,
)


def population(bump: bool = True) -> tuple[Grid, np.ndarray]:
    axis = np.linspace(0.0, 3.8, 101)
    masses = np.exp(axis)
    mask = masses[:, None] >= masses[None, :]
    w = quadrature_weights(axis)
    grid = Grid(
        masses,
        masses,
        axis,
        axis,
        axis,
        axis,
        mask,
        w,
        w,
        np.e,
        "log",
        domain="ordered",
    )
    t = (axis[:, None] + axis[None, :]) / 2
    excess = 0.30 * np.exp(-0.5 * ((t - 1.6) / 0.14) ** 2)
    density = np.where(mask, np.exp(-1.5 * t + bump * excess), 0.0)
    return grid, density / grid.integrate(density)


class LocalShoulderTests(unittest.TestCase):
    def test_single_and_double_profile(self):
        t = np.linspace(-0.75, 0.75, 241)
        ok = np.ones_like(t, dtype=bool)
        y = -3 * t + 0.12 * np.exp(-0.5 * (t / 0.06) ** 2)
        (single,) = _sections(t, y, ok, ok, ok, 0, 2.0)
        self.assertAlmostEqual(single["t_center"], 0.0)
        self.assertGreater(single["cs"], 0.0)
        self.assertEqual(_sections(t, y, ok, ok, ok, 0, -2.0), [])
        y += 0.12 * np.exp(-0.5 * ((t + 0.28) / 0.06) ** 2)
        first, second = _sections(t, y, ok, ok, ok, 0, 2.0)
        self.assertLess(first["end"], second["on"])
        self.assertAlmostEqual(second["t_center"], 0.0)
        self.assertGreater(second["t_on"], -0.10)

    def test_return_cap_and_missing_endpoint(self):
        t = np.arange(11, dtype=float)
        y = np.zeros_like(t)
        y[5] = np.log(2.0)
        kappa = -np.ones_like(t)
        ok = np.ones_like(t, dtype=bool)

        def measure():
            return _section(t, y, kappa, ok, 2, 5, 0.0, 0, 11)

        result = measure()
        self.assertEqual((result["end"], result["endpoint"]), (8, "symmetric"))
        self.assertAlmostEqual(result["cs"], 0.5)
        kappa[7] = 1.0
        result = measure()
        self.assertEqual((result["end"], result["endpoint"]), (7, "natural"))
        ok[6] = False
        result = measure()
        self.assertEqual(result["endpoint"], "missing")
        self.assertTrue(np.isnan(result["cs"]))
        self.assertFalse(result["bounded"])

    def test_power_law_and_curved_front(self):
        grid, law = population(False)
        threshold = topology.hpd_threshold(law, 0.995, grid)
        self.assertEqual(local_shoulders(law, grid, threshold), [])
        grid, density = population()
        threshold = topology.hpd_threshold(density, 0.995, grid)
        (front,) = local_shoulders(density, grid, threshold, curve_points=64)
        self.assertTrue(front.region_valid)
        self.assertAlmostEqual(np.mean(np.log(front.front_mass)), 1.6, delta=0.03)
        self.assertFalse(np.allclose(front.mass_centroid, front.front_mass))
        self.assertEqual(front.center_curve_geometry.shape, (64, 2))
        self.assertTrue(grid.mask[tuple(front.section_indices.T)].all())
        used = [s["cs"] for s in front.sections if s["used_for_CS"]]
        self.assertEqual(front.n_used, len(used))
        self.assertAlmostEqual(front.contrast, np.median(used))
        self.assertEqual(
            front.n_sections, front.n_natural + front.n_symmetric + front.n_missing
        )
        self.assertGreater(front.region_probability, 0)
        (minimal,) = local_shoulders(
            density, grid, threshold, curve_points=64, store_sections=False
        )
        self.assertEqual(minimal.sections, ())
        np.testing.assert_array_equal(minimal.section_indices, front.section_indices)

    def test_grouping_preserves_singletons_with_native_medoid(self):
        grid, density = population()
        levels = []
        for width in (0.0, 0.04):
            field = topology.smooth_density(density, grid, width)
            threshold = topology.hpd_threshold(field, 0.995, grid)
            levels.append(local_shoulders(field, grid, threshold))
        ((front, members),) = group_shoulders(levels, grid)
        self.assertEqual(set(members), {0, 1})
        self.assertIs(front, topology._persistent_shoulders(levels, grid)[0])
        ((singleton, members),) = group_shoulders([[], levels[1]], grid)
        self.assertEqual(set(members), {1})
        self.assertIs(singleton, levels[1][0])
        self.assertEqual(topology._persistent_shoulders([[], levels[1]], grid), [])

    def test_position_is_invariant_to_geometry_and_base(self):
        grid, _ = population()
        t = np.array([1.0, 1.1, 1.2, 1.3, 1.4])
        r = np.array([0.1, 0.3, 0.2, 0.0, 0.4])
        curve = np.column_stack((t + r, t - r))
        expected = np.exp([1.4, 1.0])
        np.testing.assert_allclose(front_position(curve, grid), expected)
        np.testing.assert_allclose(
            front_position(curve / np.log(10.0), replace(grid, log_base=10.0)), expected
        )
        np.testing.assert_allclose(
            front_position(np.exp(curve), replace(grid, geometry="linear")), expected
        )

    def test_weighted_profiles_preserve_input_and_normalization(self):
        grid, excess = population()
        _, law = population(False)
        store = DensityStore()
        store.draws = np.stack((3 * law, 5 * excess))
        original = store.draws.copy()
        for weights in ([0.5, 0.5], [0.0, 1.0], [0.90, 0.10]):
            store.weights = np.array(weights)
            summary = compute_ensemble_summary(
                store, grid, credible_mass=0.90, batch_size=1, ordered_tails=False
            )
            field = summary.reference_density
            threshold = topology.hpd_threshold(field, 0.995, grid)
            profiles = reference_profiles(
                field, grid, threshold, store=store, summary=summary, batch_size=1
            )
            sampling = _sampling(field, grid, threshold)
            a = sampling.interpolate(law, grid.mask)
            b = sampling.interpolate(excess, grid.mask)
            expected = (
                np.logaddexp(a, b) - np.log(2)
                if weights[0] == 0.5
                else (a if weights[0] > 0.5 else b)
            )
            np.testing.assert_allclose(
                profiles[sampling.physical],
                expected - np.log(summary.reference_normalization),
                atol=1e-12,
            )
            self.assertTrue(np.isnan(profiles[~sampling.physical]).all())
            np.testing.assert_array_equal(store.draws, original)

    def test_disconnected_support_and_invalid_inputs(self):
        grid, field = population()
        mask = grid.mask.copy()
        mask[66:71] = False
        grid = replace(grid, mask=mask)
        threshold = topology.hpd_threshold(field, 0.95, grid)
        for obj in local_shoulders(field, grid, threshold):
            self.assertTrue(mask[tuple(obj.section_indices.T)].all())
            if obj.region_valid:
                self.assertFalse(obj.window_mask[~mask].any())
        with self.assertRaises(ValueError):
            local_shoulders(field, grid, threshold, strength_mass=-1)
        with self.assertRaises(ValueError):
            local_shoulders(field, grid, threshold, profiles=np.ones(1))
        self.assertEqual(local_shoulders(field, grid, np.inf), [])

    def test_legacy_adapter_preserves_native_region_and_slope(self):
        grid, field = population()
        threshold = topology.hpd_threshold(field, 0.995, grid)
        (old,) = topology._shoulders(
            field,
            grid,
            threshold,
            alpha_threshold=2.0,
            curve_points=160,
            curve_smoothing_cells=2.0,
        )
        (adapter,) = legacy_shoulders(field, grid, threshold)
        self.assertAlmostEqual(old.slope_contrast, adapter.slope_contrast)
        self.assertTrue(np.isnan(adapter.contrast))
        self.assertEqual(adapter.n_symmetric, 0)
        self.assertEqual(adapter.n_used, 0)
        self.assertEqual(adapter.n_natural, adapter.n_bounded)
        self.assertEqual(adapter.section_indices.shape, (adapter.n_sections, 2))
        np.testing.assert_array_equal(old.window_mask, adapter.window_mask)
        np.testing.assert_array_equal(
            old.center_curve_geometry, adapter.center_curve_geometry
        )
        np.testing.assert_array_equal(old.mass_centroid, adapter.mass_centroid)
        self.assertEqual(old.region_probability, adapter.region_probability)
