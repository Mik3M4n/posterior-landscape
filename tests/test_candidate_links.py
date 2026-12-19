"""Connections in the optional 2D candidate catalogue."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from posterior_landscape import candidate_links as links
from posterior_landscape import topology
from posterior_landscape.candidate_points import discover_points, group_points
from posterior_landscape.config import AnalysisSettings, CatalogueSettings
from posterior_landscape.io import Grid, quadrature_weights


class CandidateLinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        axis = np.arange(1.0, 32.0)
        ell, w = np.log(axis), quadrature_weights(axis)
        grid = Grid(
            axis,
            axis,
            ell,
            ell,
            axis,
            axis,
            np.ones((31, 31), dtype=bool),
            w,
            w,
            np.e,
            "linear",
            feature_measure="linear",
            input_density_measure="linear",
            domain="full",
            ordered_domain=False,
        )
        # Two separated modes with a common saddle at (16,16).
        density = np.exp(-0.08 * (axis[None, :] - 16.0) ** 2) * (
            1
            + 10 * np.exp(-0.2 * (axis[:, None] - 9.0) ** 2)
            + 7 * np.exp(-0.2 * (axis[:, None] - 23.0) ** 2)
        )
        cls.analysis = AnalysisSettings(
            scales=(0.0, 0.5),
            curve_points=32,
            geometry="linear",
            feature_measure="linear",
            ordered_tails=False,
        )
        cls.settings = CatalogueSettings(enabled=True, minimum_scales=2)
        cls.grid, cls.density = grid, density
        cls.levels = [
            topology.prepare_field(density, grid, scale=s) for s in cls.analysis.scales
        ]
        cls.floors = [p.threshold_diagnostics.numerical_floor for p in cls.levels]
        cls.groups = group_points(
            [
                discover_points(
                    p.field,
                    grid,
                    p.join_tree,
                    p.split_tree,
                    floor=cls.floors[k],
                    threshold=p.threshold_diagnostics.threshold,
                    scale_index=k,
                )
                for k, p in enumerate(cls.levels)
            ],
            grid,
        )

    def reference(self, groups=None, **options):
        return links.reference_links(
            self.levels,
            self.grid,
            self.groups if groups is None else groups,
            self.analysis,
            replace(self.settings, **options),
            self.floors,
        )

    def draw(self, reference, **options):
        return links.draw_links(
            self.levels[0],
            self.grid,
            reference,
            self.groups,
            self.analysis,
            replace(self.settings, **options),
        )

    def test_measurements_match_native_geometry_at_each_scale(self):
        with patch.object(topology, "_build_tree", side_effect=AssertionError):
            ref, rows = self.reference()
            raw, matched = self.draw(ref)
        self.assertTrue(all(set(r) <= set(links.CONNECTION_FIELDS) for r in rows + raw))
        self.assertTrue(all(set(r) <= set(links.ASSIGNMENT_FIELDS) for r in matched))
        self.assertEqual(len({(r["k"], r["id"]) for r in rows}), len(rows))
        for k, scale in enumerate(self.analysis.scales):
            native = topology.analyze_field(
                self.density,
                self.grid,
                scale=scale,
                persistence_threshold=self.floors[k],
                detect_shoulders=False,
                curve_points=self.analysis.curve_points,
            )
            pairs = [
                r for r in rows if r["k"] == k and r["kind"] in {"ridge", "valley"}
            ]
            self.assertEqual(len(pairs), len(native.events))
            for r, event in zip(pairs, native.events, strict=True):
                self.assertEqual(r["kind"], event.kind)
                self.assertEqual(r["selected"], k == 0)
                np.testing.assert_equal(r["strength"], event.relative_contrast)
                np.testing.assert_equal(
                    r["probability"],
                    event.region_probability
                    if r["kind"] == "ridge"
                    else event.deficit_probability,
                )
                if event.curve_available:
                    np.testing.assert_allclose(
                        json.loads(r["curve_mass"]), event.curve_geometry
                    )
        self.assertTrue(matched)
        self.assertTrue(all(m["clean"] and m["distance"] == 0 for m in matched))
        self.assertEqual({m["candidate_id"] for m in matched}, {r["id"] for r in raw})

    def test_removed_endpoint_leaves_only_the_original_unpaired_arm(self):
        groups = [
            replace(g, status="low_strength") if g.id == "P002" else g
            for g in self.groups
        ]
        ref, rows = self.reference(groups)
        ridge = [r for r in rows if not r["k"] and r["kind"] == "ridge"]
        self.assertEqual(len(ridge), 1)
        self.assertFalse(ridge[0]["selected"])
        arms = {r["id"]: r for r in rows if not r["k"] and r["kind"] == "ridge_arm"}
        self.assertEqual(set(arms), {ridge[0]["arm_a"], ridge[0]["arm_b"]})
        self.assertEqual([r["a_id"] for r in arms.values() if r["selected"]], ["P001"])
        raw, matched = self.draw(ref)
        self.assertFalse(any(m["kind"] == "ridge" for m in matched))
        draw_pair = next(r for r in raw if r["kind"] == "ridge")
        self.assertEqual(draw_pair["status"], "unassigned")
        self.assertNotIn("strength", draw_pair)

    def test_draw_levels_are_indexed_without_extra_tracing_or_matching(self):
        ref, _ = self.reference()
        with patch.object(
            topology, "_trace_branch", wraps=topology._trace_branch
        ) as trace:
            primary, expected = self.draw(ref)
            calls = trace.call_count
            trace.reset_mock()
            raw, matched = links.draw_links(
                self.levels, self.grid, ref, self.groups, self.analysis, self.settings
            )
            self.assertEqual(trace.call_count, calls)
        np.testing.assert_equal(matched, expected)
        np.testing.assert_equal([r for r in raw if r["k"] == 0], primary)
        self.assertEqual(len({(r["k"], r["id"]) for r in raw}), len(raw))
        groups = {g.id: g for g in self.groups}
        extra = {r["id"]: r for r in raw if r["k"] == 1}
        self.assertIn("ridge", {r["kind"] for r in extra.values()})
        for r in extra.values():
            self.assertEqual(r["status"], "other_scale")
            self.assertEqual(r["scale"], self.analysis.scales[1])
            self.assertFalse(r["selected"] or r.get("curve_mass"))
            for side in ("a", "b"):
                if side + "_id" in r:
                    point = groups[r[side + "_id"]].members[1]
                    expected_kind = "peak" if r["kind"].startswith("ridge") else "pit"
                    self.assertEqual(point.kind, expected_kind)
                    i, j = point.feature.index
                    self.assertEqual(r[side + "_m1"], self.grid.m1[i])
                    self.assertEqual(r[side + "_m2"], self.grid.m2[j])
                if "arm_" + side in r:
                    arm = extra[r["arm_" + side]]
                    self.assertEqual(arm["a_id"], r[side + "_id"])

    def test_relative_cut_flags_reference_and_draw_without_erasing_geometry(self):
        options = {"ridge_rule": "relative", "ridge_min": 1.0}
        ref, rows = self.reference(**options)
        self.assertEqual([p.kind for p in ref.events], ["valley"])
        ridge = next(r for r in rows if not r["k"] and r["kind"] == "ridge")
        self.assertEqual(ridge["status"], "low_strength")
        # A draw can pass the anchor test but fail the requested contrast.
        ref, _ = self.reference()
        raw, matched = self.draw(ref, **options)
        m = next(r for r in matched if r["kind"] == "ridge")
        self.assertTrue(m["topology_matched"])
        self.assertFalse(m["matched"] or m["clean"])
        self.assertEqual(m["status"], "low_strength")
        self.assertEqual(m["strength"], ridge["strength"])
        self.assertEqual(
            m["candidate_id"], next(r["id"] for r in raw if r["kind"] == "ridge")
        )
        self.assertTrue(next(r["clean"] for r in matched if r["kind"] == "valley"))

    def test_plateau_strength_uses_the_higher_median_for_both_signs(self):
        for kind, inner, delta in [
            ("plateau", 4.0, 1.0),
            ("depression_floor", 3.0, -1.0),
        ]:
            for factor in (1.0, 100.0):
                flat = topology.PlateauFeature(
                    kind,
                    (0, 0),
                    (1.0, 1.0),
                    1.0,
                    1.0,
                    factor * delta,
                    False,
                    np.array([[True, False]]),
                )
                strength = links._flat_strength(
                    flat, factor * np.array([[inner, inner - delta]])
                )
                self.assertEqual(strength, 0.25)
                options = replace(
                    self.settings, plateau_rule="relative", plateau_min=0.3
                )
                self.assertFalse(links._strength_allowed(kind, strength, options))
