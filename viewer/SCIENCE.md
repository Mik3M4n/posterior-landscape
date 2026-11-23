# Scientific conventions

This guide explains how to read the joint mass density, feature markers and
uncertainty regions, 1D projections, and animations. The viewer reads completed
analysis products; it does not rerun feature detection or change the posterior
draws and their weights.

## Geometry

### Paper figure

The heatmap is a population density per unit natural-log mass in both coordinates.
Population-density HPDs rank that density and use the source quadrature over
the full ordered domain, even when the figure crops the axes. The top and right
PDFs use the saved marginal quantiles: integrating the joint median generally
does **not** give the median of the draw-by-draw marginals. One-dimensional
catalogue bars summarize the mass location of an independently recovered feature;
their vertical (or horizontal) anchor on the median PDF has no amplitude meaning.

The profile of a measured 2D region uses the saved projection for that axis
(density for concentrations and ridge regions; missing density for depressions).
The curve pools valid draws for the parent feature; a comparison tagged with a
configuration instead reports that configuration’s extent and correspondence.
Its extent describes a region, not a location credible interval. The shoulder
overlay instead marginalizes the *front-position distribution*, shared with its
joint location contours, and scales the result for visibility. Its height is
not a population-density contribution.

Correspondence is per (axis, independent 1D feature, 2D feature or configuration).
The displayed **J** is the ratio of log-length of the interval intersection to
that of the union, and **C** is the fraction of projected *region weight* in
the independent 1D interval (Eqs. 15–16 of the [methods paper](https://arxiv.org/abs/2610.40272)). Summaries are
read from the run's `draw_jaccard_*` and `projection_capture_*` columns on the
common valid draws. Neither is calculated from the plotted median curves or
from a shoulder front guide. Missing comparisons are not zero. The reference
overlap used to select counterparts is distinct from the reported posterior J.

Reference maxima and saddles that anchor reference ridge curves are distinct
from the medians of recovered peak locations and curves. Population HPDs,
peak/front location HPDs, and pointwise trajectory corridors describe different
objects. The corresponding layers can be displayed independently.

| Feature | Median display | Uncertainty display |
|---|---|---|
| Peak / pit | Saved local maximum / minimum positions | Saved location HPD masks |
| Valley / ridge arm | Median trajectory, anchored to topological endpoints | Pointwise transverse corridors; these are not joint location HPDs |
| Shoulder | Front point from the per-draw medians of t and r | Original package point-location recipe applied to those points |
| Plateau | Saved plateau position | Available reference boundary, dotted |
| Composite event | Saved reference connector | No invented event HPD; select member arms for their corridors |

The ordered display domain includes the equal-mass boundary (`m2 <= m1`),
matching the package convention. Saved positive finite density values on that
boundary are included in the native surface and annotation interpolation mesh.
Boundary markers and curves keep their exact mass coordinates. The same ordering
rule is used for original-density movies and bundled draw pools; it does not
change feature-recovery flags or any posterior summary. No density is extrapolated
onto a boundary that is absent from the saved surface support.

For each shoulder draw, t=(ln m1+ln m2)/2 and r=(ln m1-ln m2)/2 are evaluated along
the saved front. Their within-draw medians define the point
(exp(t+r), exp(t-r)). The marker summarizes these per-draw points; it is not a
density-weighted shoulder centroid or a median taken over all curves at once.
`front_log_points` is shared by every application product.

Point-summary quantiles use the v0.8.6 package convention: NumPy quantiles for equal
weights, inverse cumulative-weight quantiles otherwise. Curve medians, corridors
and endpoint table summaries retain the production notebook's inverse cumulative
weight convention. Table locations agree with their displayed markers or endpoints.

Optional position labels reuse these table values and, when requested, their
central 90% marginal intervals. They appear beside the name as a coordinate pair
or a pair of trajectory endpoints, in solar masses. They do not substitute
centroids or infer intervals from the displayed HPD boundaries. If no interval
is available, only the saved reference position is shown. These posterior
summaries stay fixed during movies, independently of the moving draw geometry.

Shoulder HPDs retain the original 0.75-native-cell kernel used for package point
locations, followed by masking, normalization and physical-area density ranking.
This is an existing location-summary recipe; the application adds no new smoothing,
segmentation, component deletion or grid coarsening. Posterior density surfaces are
never spatially smoothed or downsampled. Contour line subdivision only follows the
height of the rendered native surface.

Uncertainty-boundary colours may be changed globally or per feature. This changes
only the line colour, not the saved region, its level, the density mesh or feature
geometry. Markers, trajectories, labels and fills retain their feature colours.

Surface label contents can be chosen globally, by feature class, or for one
feature. Individual choices override class choices. These controls only determine
which existing summaries are printed; they do not change selection, geometry,
uncertainty regions, recovery flags, or table values. Hiding labels leaves the
selected geometry visible, and the same choices apply during movies.

## Probabilities

- P_morph: sum of normalized posterior weights for recovered/matched draws.
- P_loc: package location support. For point features it equals morphology
  support; curves additionally require the saved curve-availability flag.
- P_reg: support for a valid finite measurement region where that package
  quantity or corresponding flag is supplied. It is not the mass of the region.
- Geometry support is retained separately rather than silently relabelled P_reg.

All these probabilities are unconditional over the full posterior. The interface
does not make inclusion decisions from a probability threshold. Missing or
inapplicable statistics stay unavailable. A recovered feature can lack geometry
needed to draw it, which is reported separately during movies.

## Strength and 1D manifestations

Peak relative prominence uses `relative_prominence` with `measurement_valid`.
Valley relative depth is `1-exp(-log_contrast)` with `geometry_valid`. Shoulder
strength uses `slope_contrast` with `region_valid`. Each selection also requires
morphological recovery and finite values. The reported median and central 68.3%
interval use the normalized posterior weights on that selection.

Optional plot labels reuse these exact table summaries, with the appropriate
symbol (`A_P`, `A_V`, or `Delta_alpha`). They show the median alone or the same
central 68.3% interval. Missing strengths are omitted. The posterior summaries
stay fixed in movies, including at individual draws and interpolated frames;
feature recovery controls whether the corresponding label is visible. They are
never computed from the selected movie pool or substituted with per-draw values.

Independent 1D manifestations use the supplied package summary CSVs and saved
primary matches. They preserve `center_q05/q50/q95`, location recovery, class
fractions and relationship labels. No nearest-mass association or extra scientific
interpretation is substituted. Location intervals are 90%; class fractions
condition on 1D location recovery. Native 1D strength intervals are not relabelled
as 68.3% intervals when that product only supplies 90% bounds.

## Movies and bundles

The opening and closing holds show the median surface. During the draw sequence,
each selected draw shows its normalized density and its own feature records.
Positive smoothness interpolates density before logarithmic height; moving feature
positions are interpolated in log mass and projected onto that surface. Neither
kind of interpolated frame contributes to any posterior summary.

Full-posterior probabilities stay fixed, even when a movie shows a small draw pool.
The fraction of time a feature is visible is not an estimator of its recovery
probability. The median's posterior uncertainty regions are not per-draw feature
measurement windows and are shown only in the median sections/transitions.

Bundles retain the complete results file plus an optional density-draw pool. Draw
IDs remain their original posterior indices. Table statistics and HPDs continue to
use the full results, not the pool. A source fingerprint and saved source signature
connect the movie pool to the original analysis; loading the raw density file also
checks coordinates, draw metadata and normalization.


## External-parameter panels

The scalar parameter rows retain the original posterior draw index. The density
source is verified by the original loader (coordinates, mask, posterior weights,
chain and parameter metadata, source signature when saved, and normalization). Bundles retain
all parameter rows; movie selection never changes the background posterior.
Legacy `h0` fields are storage aliases; they do not assign a physical meaning.
Menu names and mathematical labels change presentation only. They do not alter
sample values, weights, ordering, feature IDs, positions or uncertainty regions.
For several selected parameters, one shared finite/positive-weight mask is used
for every corner panel and its sample count is displayed. Missing draw values
hide the current marker. The saved posterior weights are normalized on that mask.

Only parameter panels use weighted 1D/2D histograms (Freedman–Diaconis-derived bins,
bounded to 12–64 for display). These are descriptive plots, with no new HPD claim,
feature measurement, spatial smoothing or H0-information estimator. The 3D density
mesh and its feature definitions remain unchanged. When interpolating between two
real draws the displayed parameter value is `(1-w)*left + w*right`, using the same
frame weight as the density. It is a visual transition, not a new posterior sample.
During transitions involving the median, a real endpoint marker fades without
changing its value; no median-surface parameter is fabricated. `parameter_markers.csv`
and the original frame timeline make these choices inspectable in movie exports.
