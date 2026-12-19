# Posterior Landscape Viewer

Explore a reconstructed gravitational-wave population in the plane of primary and secondary component masses, $m_2 \leq m_1$. The viewer reads a completed [posterior-landscape](../README.md) analysis and runs on your computer. Use it to select recovered features, export figures, or make a movie of individual posterior density draws.

![Median population density on the binary component-mass plane, with labelled peaks, valley trajectories and a high-mass shoulder.](images/mass-plane-surface.png)

The viewer reads the original reports from `run`. To inspect the separate 1.0 candidate tables see the [catalogue guide](../docs/catalogue.md).

## Run locally

Install **Python 3.12** and download or clone this repository. Open a terminal in the **repository root**. The first `cd viewer` matters: the repository's top-level `run.py` starts the analysis; **`viewer/run.py` starts the viewer**. You don't need Jupyter or an installation of the analysis package to open existing results.

**macOS / Linux**

```bash
cd viewer
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

**Windows (PowerShell)**

```powershell
cd viewer
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

Open **[http://127.0.0.1:8765](http://127.0.0.1:8765)** in your browser. Files you choose are read by the viewer running on this computer. Keep the terminal open; press **Ctrl+C** there to stop. Next time, from `viewer/`, run `.venv/bin/python run.py` (macOS/Linux) or `.\.venv\Scripts\python.exe run.py` (Windows). Installation is only needed once.

## Open a run

Drop the analysis output ZIP onto **Choose files**, or select the individual files below. When the ZIP contains both `full/` and `essential/`, select **`full/results.h5`** and click **Open landscape** for the most complete set of overlays. All inputs must come from the **same run**.

| What you want to display | Files to open |
|---|---|
| Median surface, joint paper figure, marginal **density curves**, and available 2D feature overlays | `results.h5` |
| Independent 1D **feature markers** on the top or right marginal | Add the summary CSV for that axis (listed below). |
| Matched projected extents, overlap $J$, and capture fraction $C$ | Add the corresponding comparison CSV alongside the summary. |
| A movie of posterior realizations | Add the original density-draw HDF5 used for the analysis, in its original draw order. |

| Axis | Independent feature summary | Joint–marginal comparison |
|---|---|---|
| Primary mass (top) | `fullpop_dP_dlnm1_pm1_feature_posterior_summary.csv` | `one_two_dimensional_feature_comparison.csv` |
| Secondary mass (right) | `fullpop_dP_dlnm2_pm2_feature_posterior_summary.csv` | `one_two_dimensional_m2_feature_comparison.csv` |

## Make a figure or movie

- **3D surface:** Under **Pin features**, choose which features to show. Set their labels, uncertainty contours or trajectory bands, adjust the camera, and click **Update preview**. Choose **Generate PNG & PDF** to export.
- **Paper figure:** Display either or both marginal panels. Choose independent 1D markers, projections of the pinned 2D features, and the matched pairs for which to show extents or statistics. Click **Update paper preview**, then **Generate paper PNG & PDF**. Paper label offsets are independent of the 3D offsets.
- **Movie:** Choose the draws, timing and camera. Set **Smoothness** to zero to show actual posterior draws in sequence, or increase it for smooth transitions. Preview and export the MP4.

![Paper-figure export showing the joint mass density, peak locations, valley trajectories, shoulder front and the two marginal mass distributions.](images/mass-plane-paper.png)

**Save version** keeps settings within the current session. To retain your selections and label offsets after the session ends, download a **viewer bundle** and open it next time.

See **[Scientific conventions](SCIENCE.md)** for what each marker, contour, shaded band and projected curve measures; how recovery probabilities, strengths, overlap and capture are defined; and how actual posterior draws differ from interpolated movie frames.
