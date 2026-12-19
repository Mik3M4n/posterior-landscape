# External parameters in the multiscale catalogue

The catalogue uses the scalar sample aligned with each density draw. The
`[association]` section sets the input dataset, chain IDs, parameter label,
number of neighbours, number of permutations, resampling count and seed.
The estimators require equally weighted draws. With no chain IDs the
package treats the supplied sequence as one chain.

## Positions

The pair `(id, kind)` identifies a row of `associations.csv`. The ID refers
to the reference surface. The kind refers to the detection in an individual
draw. For example, a reference shoulder recovered as a peak in 40 draws
and as a shoulder in 20 gives two rows, each with its own position estimate.

| Draw morphology | Position | Strength | Probability or deficit |
| --- | --- | --- | --- |
| Peak | Density-weighted centroid of the finite peak region | Relative prominence `A_P` | Integrated region probability |
| Pit | Deficit-weighted centroid of a finite pit | Relative depth `A_D` | Integrated deficit |
| Shoulder | Representative point of the front | Local contrast `C_S` | Transition-band probability |

A summit can be used to assign a peak even when its centroid cannot be
measured. An absent centroid excludes that draw from the position analysis.
A shoulder front can have a measured position even when its contrast or
band probability is unavailable. The strength and probability tests use
the finite values of their respective observables, independently of position
validity. For ordered positive masses, `m_parallel` and `q` use the two
positions in this table, with `m_parallel = sqrt(position1 * position2)`
and `q = position2 / position1`. The ratio of peak centroids may differ
from the ratio at a summit reported in the assignment table.

## Samples and estimates

`n_draws` is the total number of analysed draws. Within each morphology,
`n_matched = n_clean + n_ambiguous` and `n_position` counts clean matches
with two measured coordinates. The occurrence statistic compares draws
with a clean match of this morphology against the `n_comparison` draws
with a clean alternative morphology or no match. Ambiguity in either
morphology removes the draw from this comparison. The rank-biserial
coefficient requires at least 20 draws in each group.

For each continuous quantity, `_n` counts the clean, finite measurements,
`_rho` gives Spearman's coefficient and `_mi_bits` gives the nearest-neighbour
mutual information in bits. The joint statistic uses the two positions.
The conditional statistic gives the information in the second coordinate
about the scalar at fixed first coordinate. These estimates require more
than `max(knn + 2, 20)` samples, increased to `max(knn + 2, 30)` for the
conditional information. A blank statistic denotes an insufficient
sample or a constant variable. The counts remain available in either case.

The null samples use circular shifts of the external parameter within
chains, in increasing input row order, before applying the feature mask.
The occurrence statistic uses a two-sided permutation probability.
Information estimates subtract the median under the shifts and are
truncated at zero. With zero permutations the offset is zero and the
permutation probability is unavailable. The conditional limits are the
5th and 95th percentiles over subsamples without replacement, using
the same null offset.

`association_samples.csv.gz` lists the input `row`, external parameter,
chain ID and measurements for each clean assignment, including missing
measurements. To compare two estimates on common draws, select the two
desired ID and morphology pairs, retain finite measurements and join by
`row`. Check the size of the intersection before interpreting a difference.
