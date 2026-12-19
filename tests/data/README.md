# Nodal regression fixtures

The two `nodal_086_*_science.npz` files were regenerated from unmodified
[posterior-landscape 0.8.6, commit 0bb17d8](https://github.com/Mik3M4n/posterior-landscape/commit/0bb17d8505a06eb2ef64f3203c83737921795f8b).
The release archive for 0.9.0 omitted the binary fixtures. The 22 package
sources at this commit reproduce the SHA-256 recorded for the original
`posterior-landscape 6.zip` sources,
`f77cf5d18501b34a5e2ed0039aeb6cef5e347343c04b20cc39ecf55203f97833`.
To verify this digest, sort the `*.py` files recursively by their POSIX
paths relative to `src/posterior_landscape`. Append each UTF-8 relative
path and the corresponding file bytes, in order, without separators.

The fixture writer and snapshot reader are from
[`tests/test_nodal_opt_in.py` in 0.9.0](https://github.com/Mik3M4n/posterior-landscape/blob/ac15329dd3ff7917cac727e4c80397fb41b9f4a0/tests/test_nodal_opt_in.py).
For each measure (`log` and `linear`), use a fresh directory, call
`_write_fixture(directory, feature_measure=measure)`, and run
`python -m posterior_landscape settings.ini` in that directory with the
verified 0.8.6 package on the import path. Save
`_snapshot(directory / "result")` with `numpy.savez_compressed` using
the dictionary items as keyword arguments. The runs used Python 3.12.16,
NumPy 2.3.3, SciPy 1.16.2, h5py 3.14.0, Numba 0.62.1 and pandas 2.3.3.
The log fixture contains 3,033 keys and the linear fixture contains 2,559.

The inputs are 40
deterministic density draws on an inclusive, ordered 41 by 41 geometric grid,
with aligned H0 values and two chains. The original default nodal quadrature
normalizes the input. The fixtures intentionally include nonzero smoothing,
point/curve finite geometry, independently fitted marginals, tail summaries,
projections and parameter associations.

`_snapshot()` records every numerical HDF5 dataset and attribute, numeric
nested notebook state, exported NPZ array, and scientific CSV field. Metadata
such as version, source path, run signatures and logs is not included. New
metadata can be added without regenerating these scientific expectations.
The snapshot also retains CSV identifiers and classifications, so a changed
catalogue cannot pass by matching only numerical arrays.

Regenerate these fixtures only with the verified 0.8.6 source. Tests compare omitted grid
placement, explicit `nodes` with `grid_measure = linear`, and explicit `nodes`
with `grid_measure = log`. All scientific values must match at `rtol=1e-12`,
`atol=1e-14` (including NaN locations). Text arrays, including CSV columns
with empty cells, must match exactly.

These fixtures test historical reproducibility. The input is a float64
nodal NPZ. In 0.8.6, constructing the median modifies an in-memory view
of these draws. When the input measure is logarithmic and the feature
measure is linear, the subsequent draw analysis therefore applies the
Jacobian a second time. This affects the linear fixture. The input file
on disk is unchanged. For a scientific check of the conversion, use HDF5
input, whose slices are independent arrays.
