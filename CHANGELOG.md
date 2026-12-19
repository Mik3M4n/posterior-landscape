# Changelog

## 1.0.0 — 2026-12-19

### Candidate catalogue

- Add `posterior-landscape catalogue`, the opt-in `[catalogue]` section
  for `run`, and `reselect` for saved point and shoulder inventories.
  See [settings](docs/catalogue.md), [GW](settings.gw.v1.ini) and
  [PixelPop](settings.pixelpop.v1.ini) examples.
- Archive the reference and individual draws at each smoothing width,
  including excluded extrema, front sections, peak associations, alternative
  global-peak windows, branch endpoints, original pairs and selection reasons.
  Keep source row numbers, ambiguity flags and missing matches.
- Separate discovery from selection. Add `peak_rule`, `pit_rule`, `shoulder_rule`,
  `ridge_rule`, `valley_rule`, `plateau_rule` and corresponding `*_min` cuts.
  Default point cuts are 0.05 in relative prominence and depth. Set
  `minimum_scales` for recurrence and `require_recurrence` for draw extrema.
- Measure the global peak at its first qualifying merger. Preserve the native
  prominence and original measurement alongside the revised region.
- Add local shoulder sections, interpolated profiles, a front position,
  bounded contrast and endpoint flags. `strength_mass` controls the measurement
  support. `separate_associated` excludes partly and fully peak-associated
  fronts from independent matching by default.
- Allow peaks and shoulders to exchange morphology with `mixed`. Apply
  `distance_fraction` before one-to-one assignment, maximize the number of
  admissible pairs and minimize total distance. Report morphology-specific
  recovery and clean conditional measurements, including
  [external-parameter associations](docs/catalogue-associations.md).
- Preserve the original pairing of saddle arms and the coherent endpoint
  constraints in the separate connection tables. `connections` controls
  their extraction. Record detections at every width, with full reference
  measurements and geometry for assigned draw pairs at the first width.

### Compatibility

- Leave the default 2D reports, independent 1D analysis, viewer, and HDF5
  schema unchanged. Accept completed 1.0 runs for compatibility checks.
  The viewer continues to open the original reports.
- Protect the new analysis from in-place conversion of nodal NPZ draws.
  Warn when reproducing historical cross-measure NPZ results. See
  [compatibility](COMPATIBILITY.md) for the scope of this issue.
- Restore two missing nodal regression fixtures from the verified 0.8.6
  source. Their [provenance](tests/data/README.md) includes the source digest.

## 0.9.0 — GW population mass-plane viewer — 2026-11-23

- Bundle the optional [local viewer](viewer/README.md) (viewer v2.2.1) for
  gravitational-wave population reconstructions in the ordered component-mass
  plane. Explore the 3D median surface with selectable feature labels and
  uncertainty regions, or animate the surface using the matching posterior draws.
- Export a paper figure with optional mass marginals, independent 1D markers,
  projected 2D features, and the saved overlap and capture fractions.
- The viewer opens existing supported results, including v0.8.8 mass-plane runs,
  without rerunning the analysis. Feature measurements, result schemas and
  default analysis dependencies are unchanged. Analysis checkpoints remain
  version-specific.

## 0.8.8 — 2026-10-13

- Add `analysis.matching_policy = coherent` as the corrected default. Match
  arms through corresponding saddle and extremum identities and preserve
  both original arms of paired events. Distinguish join and split saddles
  even when they occupy the same grid index, and align event orientation
  before recording endpoint summaries.
- Remove boundary membership as an independent matching veto. Peaks and
  ridges on the ordered diagonal, at array limits, and at their intersections
  remain eligible subject to coordinate limits and consistent identities.
- Add `analysis.ridge_region_policy = mask_supported` as the corrected
  default. Allow one-sided ridge regions bounded by support, record boundary
  termination, and measure only their supported extent without doubling a
  width or inventing exterior density or contrast.
- Preserve full native active bins and diagonal weights for finite-cell
  regions. Leave nodal quadrature, conservative cell-measure conversion,
  smoothing, threshold selection, and independent 1D analysis unchanged.
- Retain explicit `matching_policy = legacy` and
  `ridge_region_policy = legacy_two_sided` for historical scientific
  reproduction. The new matching and ridge policies are independent of
  grid placement and apply to nodal and finite-cell analyses alike.
- Record matching and region policies with separately versioned schemas;
  reject incompatible topology checkpoints and completed-output reuse,
  including downstream association-only reuse.
- Keep valley shoulder/deficit definitions and the legacy corner-pit
  exclusion outside this correction. Add focused matching, boundary-region,
  finite-cell, and resume regression coverage and migration instructions.
- Require fresh PixelPop and FullPop baseline reruns to establish posterior
  recovery probabilities and conditional region summaries. Do not carry
  previous PixelPop numerical persistence thresholds into new variations.

## 0.8.7 — 2026-10-12

- Add explicit finite-volume input support with `input.grid_location =
  cell_centres` and native `input.grid_measure = linear` or `log`. Cell edges
  are inferred once in the native coordinate; all integration widths refer
  to the same physical bins.
- Preserve each finite cell's probability during density-measure conversion
  using axis-width ratios. Retain the existing centre Jacobian and
  trapezoidal quadrature in default `nodes` mode; `grid_measure` has no
  numerical effect in that mode.
- Propagate the selected quadrature through normalization, reference fields,
  support regions, finite-region moments, physical areas, marginals, the
  independent 1D workflow, projections, interval capture, and tail summaries.
- Compute finite-cell joint either/both/exactly-one tail probabilities from
  axis interval-overlap products, retaining full diagonal bins. Keep the
  primary-tail conditional composition separate from the overall
  exactly-one curve; retain the existing nodal tail calculation.
- Accept inclusive ordered masks, including floating-point boundary
  tolerance. Every active finite cell, including a diagonal cell, receives
  its full nominal area; no geometric clipping is inferred.
- Record the quadrature convention, inferred edges and weights, active and
  diagonal cell counts, and normalization diagnostics in numerical outputs
  and metadata. Add all-draw validation with
  `posterior-landscape validate settings.ini --all-draws --json`.
- Include quadrature semantics in fingerprints and resume/cache guards,
  including independent 1D, projection comparison, and batch reuse.
- Add a PixelPop baseline example and migration instructions. PixelPop must
  be rerun in a fresh output directory with automatic persistence selection;
  previous numerical thresholds are not carried forward.

## 0.8.6 — 2026-08-20

- Preserve draw-level comparison and global-tail products in the full output
  profile.
- Materialize an `essential/` compact view alongside `full/` from the same
  completed run, without repeating topology or posterior calculations.

## 0.8.5 — 2026-08-20

- Excluded pits touching both the outer domain and support/mask boundaries
  from the physical reference catalogue, together with their incident valley
  branches and paired events. Single-boundary pits and their valleys remain
  available as physical transition structures.

## 0.8.4 — 2026-08-20

- Enforced the configured two-of-three multiscale requirement before the
  posterior-median reference catalogue is identified and numbered.
- Preserved each retained curve event's original hierarchy arms when
  multiscale filtering removes an unstable endpoint; surviving arms are not
  paired again.
- Prevented branch matching from substituting a boundary saddle or extremum
  for an interior hierarchy endpoint.

## 0.8.3 — 2026-08-19

- Made the automatic 2D persistence threshold insensitive to a lone dominant
  finite feature by excluding the terminal persistence gap from calibration.
- Excluded the join- and split-tree global extrema from automatic threshold
  calibration while retaining them in the catalogue.
- Added the configurable natural-log gap requirement
  `persistence_gap_min_log` (default `1.0`) and recorded the selected gap or
  conservative fallback in the existing numerical outputs, manifest, and log.
- Left explicit thresholds, 1D analysis, shoulders, plateaus, geometry,
  projections, and external-parameter associations unchanged.

## 0.8.1 — 2026-08-18

- Fixed full 1D association outputs for configured scalar parameters other
  than H0 while preserving the private legacy implementation identifiers.
- Applied configured parameter and coordinate labels to public association
  figures, tables, and combined 1D--2D diagnostics.
- Made final external-parameter filenames consistent with resume checks.
- Added a production-output regression with enough draws to exercise the
  previously skipped output cell; the v0.8.0 1D cache remains reusable.

## 0.8.0 — 2026-08-14

- Added explicit full, ordered, mask, and v0.7-compatible input domains.
- Added configurable coordinate datasets, names, labels, and units.
- Added linear or logarithmic input-density measures with internal Jacobian
  conversion to the selected feature measure.
- Generalized the aligned scalar association from hard-coded H0 to a
  configurable external parameter.
- Made independent 1D marginal analysis explicit and optional.
- Made ordered-tail summaries explicit, optional, and valid only on ordered
  domains.
- Made directional shoulders optional while retaining the v0.7 LVK algorithm.
- Added compact and full output profiles; figures are PDF and tables are CSV.
- Added a read-only `validate` command and a small public Python API.
- Added generic full-domain coverage and a numerical v0.7 regression fixture.

The production LVK density file is external to the distribution and must be
used for the final real-data release certification.
