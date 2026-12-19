# Multiscale candidate catalogue

The catalogue separates three operations. A detector first records candidates
at each smoothing width. A selection rule defines a reference list on the
normalized posterior median and a list of eligible detections in each
posterior draw. A one-to-one assignment then measures the recovery of each
reference. An excluded candidate stays in the inventory.

## Run one reconstruction

Start with [settings.gw.v1.ini](../settings.gw.v1.ini) for nodal masses or
[settings.pixelpop.v1.ini](../settings.pixelpop.v1.ini) for the pilot's
cell-centred grid. Both describe densities per unit natural logarithm of each
mass. Verify the input measure, grid placement, quadrature and mask against
the reconstruction before changing the paths. The two examples differ in
their grids and widths. The code has no population-specific IDs or mass cuts.

```sh
posterior-landscape validate settings.gw.v1.ini --all-draws
posterior-landscape catalogue settings.gw.v1.ini
```

Files appear in `output/gw-v1/catalogue/`. For a pilot, use a **separate
output directory** and append `--draws 100`. The reference still uses all
draws. For equal weights the sample consists of the middle row of each
of 100 equal intervals in input order, with zero-based index
`floor((j + 0.5) * N / 100)`. A subsample is a computational test. Use the
full ensemble for final estimates. Unequal weights require the full ensemble.

The command `run` with `[catalogue] enabled = true` performs **both**
analyses. The original reports and viewer retain the previous selection and
matching conventions. Their IDs and figures do not describe the new tables.
Use `catalogue` alone for the revised 2D analysis. It skips the original
reports, plots, 1D analysis and tails. A completed extraction is reused when
the input path, size, modification time, settings, sample size, version and
output inventory agree. This check uses file metadata. It cannot certify identical contents.
An interrupted candidate extraction restarts from the beginning. Keep
`overwrite = false` and use different directories for different inputs.

## Options

Omitting `[catalogue]` preserves the old workflow. These are the defaults
within the new section. The [scientific note](selection-and-matching.tex)
gives the definitions and the [input guide](inputs-and-settings.md) describes
the settings shared with the original workflow.

| Option | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Set true for the multiscale catalogue. Requires a 2D analysis. |
| `peak_rule`, `pit_rule` | `relative` | Apply a dimensionless cut after grouping. `legacy` uses the original persistence cut before grouping. |
| `peak_min`, `pit_min` | 0.05 | Minimum relative prominence or depth at each qualifying width. |
| `shoulder_rule` | `recurrence` | Local fronts with no strength cut. `relative` also requires measured contrast. `legacy` uses the original front detector. |
| `shoulder_min` | 0 | Minimum local contrast with `relative`. Missing contrast fails even at zero. |
| `strength_mass` | 0.999 | Highest-density support for local interval measurements, at least `analysis.support_mass`. |
| `minimum_scales` | 2, or 1 for a single width | Number of qualifying widths, including for recurring arms. Use distinct increasing widths. |
| `require_recurrence` | true | Apply the strength and recurrence tests to draw extrema. False admits the eligible first-width pool before these tests. The reference selection and front recurrence are unchanged. |
| `separate_associated` | true | Keep partially and fully overlapping fronts in the archive and remove them from independent matching. |
| `mixed` | true | Allow a reference peak to match a shoulder and vice versa. Pits match pits. |
| `distance_fraction` | 0.05 | Fraction of the **grid diagonal** in analysis coordinates for point and front assignment. The distance is at least four grid spacings. |
| `connections` | true | Archive branches, pairs and enabled flat regions. Use false for points and shoulders alone. |
| `ridge_rule`, `valley_rule`, `plateau_rule` | `legacy` | Preserve native eligibility without an extra strength cut. `relative` applies a separate cut to each family. |
| `ridge_min`, `valley_min`, `plateau_min` | 0 | Minimum relative contrast of the corresponding family. Plateaus and depression floors share the last rule. |

All `*_min` values lie in [0, 1]. Distance fraction and strength mass lie in
(0, 1]. Enable `analysis.detect_shoulders` and `analysis.detect_plateaus`
explicitly for these detectors. Local shoulders require at least four
positive coordinates on each axis. The ordered-mass example uses
`shoulder_alpha_threshold = 2` for log-mass density. Adjust this slope
criterion when changing feature measure. The examples use natural logarithms
for the analysis geometry. Changing the log base changes the units of
smoothing widths. The initial density, grid and renormalization are shared
with the standard 2D workflow. See [the NPZ caveat](../COMPATIBILITY.md).

### Discovery and matching

The inventory includes extrema surviving the numerical floor or the
specified legacy persistence threshold. For the relative rule only the
former enter grouping. The floor is the larger of 0.0001 times the dynamic
range and the numerical precision term. The reference uses the floor and
legacy threshold at each width. Individual draws use the values from the
first reference width at every width. The original automatic gap threshold
is recorded even if the relative rule is selected. It then has no role in
the relative cut.

A point reference must be detected at the first width and pass at the
required number of widths. An eligible draw extremum must also pass at the
first width. Global extrema remain eligible independently of relative
strength. They can be boundary extrema with no valid measurement. Pits
tagged `outer+mask` are excluded at the first width. Examine `boundary`,
`global_extremum`, `geometry_valid` and `centroid_valid` before assigning
physical meaning to an extremum. A small isolated concentration may have a
large relative prominence and little integrated probability.

A front may first appear at a later width. Any section centre in a qualifying
peak region at the same width associates the front group with that peak.
The peak need only pass at that width. The global-peak test uses the union
of the native and revised regions. The front location uses the medians of
the log common scale and log mass-ratio coordinates on its centre curve.
The assigned position is the summit for a peak, the minimum for a pit and
this front point for a shoulder. The [external parameter analysis](catalogue-associations.md)
uses finite centroids for extrema and the front point for shoulders.

Among pairs inside the distance limit, the assignment maximizes the number
of matches, then minimizes their total length. A competing distance for
either member within one grid spacing of the assigned distance, or shorter,
flags ambiguity. The competitor can lie just outside the limit. A clean
match has no such flag. The algorithm has no information about astrophysical
identity or a preferred mass-ratio interval.

Connections retain their original two arms and require compatible extrema
and saddles. They use the coherent matcher with its own 0.10 diagonal
fraction. This is independent of the `mixed` pool and the original report's
`matching_policy`. The graph is built at the numerical floor, even if a
legacy point cut would admit additional subfloor extrema. Pruning never
creates a new pair. Both ridge and valley strengths use one minus the
exponential of the negative weighted median transverse log contrast.
For flat regions the absolute difference between the interior and collar
median densities is divided by the larger median. The plateau detector's
native contrast and size requirements still apply.

## Files

Start with `reference.csv`. Filter `selected` for the working list. Join to
`summary.csv` by `id`. An unselected reference has no posterior support
estimate. Absence of an estimate differs from zero recovery.

| File | Contents |
| --- | --- |
| `reference.csv` | One representative per reference group, including excluded groups. Inspect `status`, `n_pass`, `associated_with`, `strength0`, `strength1`, etc. |
| `summary.csv` | Counts, weighted frequencies and 5th, 50th and 95th percentiles for clean finite measurements by assigned morphology. Each measurement has its own sample count. |
| `assignments.csv` | One row per selected reference and draw, including missing and ambiguous matches. `ref_kind` is the reference type and `kind` is the assigned type. |
| `candidates.csv.gz` | All detected extrema and recovered fronts at all widths, including singletons. `representative` marks the measurement used for matching. `passes` refers to one width and `selected` to the group. |
| `fronts.csv.gz`, `sections.csv.gz` | Ordered front vertices and constituent profiles with local endpoints, overlap flags, `cs` and `used_for_CS`. Endpoint is `natural`, `symmetric` or `missing`. |
| `windows.csv.gz` | Alternative global-peak measurements and the upper cut for each interval of validity. |
| `connections.csv.gz` | All detected arms, original pairs and enabled flat regions at every width. Curves and transverse pair measurements are computed on the reference and for assigned first-width draw pairs. Empty fields denote unavailable quantities. |
| `connection_assignments.csv.gz`, `connection_summary.csv` | First-width endpoint-constrained matches and recovery counts. `topology_matched` precedes any extra contrast cut. |
| `associations.csv`, `association_samples.csv.gz` | Optional associations by assigned morphology and their aligned clean samples. |
| `draws.csv` | Input row, normalized weight, and aligned scalar and chain ID when available. |
| `reference_field.npz` | Normalized unsmoothed median in feature measure, coordinate axes, geometry axes, mask and quadrature weights. |
| `manifest.json`, `settings.ini` | Effective configuration, version, extraction details and file inventory. Reselection writes the updated choices and parent path to its manifest. |

The reference is row −1. Other rows are original zero-based draw numbers.
Use `(row, k, id)` for a detection at width index `k`. To inspect an assigned
candidate use `(row, k, candidate_id)` in the draw inventory. A connection
assignment refers to width index zero. IDs are local to an extraction and
may change when the selection rule changes. For extrema, the flattened grid
`key` plus row, width and type identifies the same detection.

The global peak's `strength` uses `raw_base`, the native measurement. Its
`base`, probability and centroid refer to the first merger with a qualifying
peak or the isolated-peak baseline. The `raw_*` columns preserve the
original values. For shoulders, `strength` is the local contrast. The secant slope difference over the chosen interval is stored in
`slope_contrast`. The two shoulder detectors use different intervals. Missing strengths must be
distinguished from small strengths.

`P_morph` counts all matches, including ambiguous ones. For a positive
reference it is `P_peak + P_shoulder`. `P_clean` counts only unambiguous
matches. The columns `clean_peak` and `clean_shoulder` are unweighted counts.
A missing centroid excludes only the corresponding centroid measurement.

## Change the selection without density draws

```sh
posterior-landscape reselect output/gw-v1/catalogue --output output/strict \
    --peak-min 0.10 --shoulder-rule relative --shoulder-min 0.10
posterior-landscape reselect output/gw-v1/catalogue --output output/same-type \
    --no-mixed --distance-fraction 0.05
```

The target must be new. This repeats grouping, overlap, assignment,
summaries and available associations. Use `reselect --help` for the full list.
You can change peak and pit rules, cuts, recurrence, front inclusion,
distance and morphology choices. Local front selection can switch between
`recurrence` and `relative`. Changing detectors, discovery settings, sampling
widths, support or the underlying density requires a new extraction.

For a reference-only inspection of connection strength at fixed endpoints,
use the original extraction with

```python
from posterior_landscape.connection_selection import select_reference_connections

links = select_reference_connections(
    "output/gw-v1/catalogue", valley_rule="relative", valley_min=0.1
)
print(links[links.reselected])
```

This view keeps the original topology. Reassigning connections after changing
the reference requires the input fields. To prevent stale associations,
`reselect` omits all connection products. The original inventory is retained.
