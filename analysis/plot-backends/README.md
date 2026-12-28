# Native plotting backend evaluation

The standalone crate compares production Kuva 0.6.0, Rizzma 1.14.1
and Matplotlib on one shared render specification. The fixture producer
reads the saved binned 3489 common-cube Python FITS products. It uses
the average spectrum around H-alpha, the saved BEST H-alpha flux and
velocity planes, and the saved RSP temperature and iron abundance planes.
All renderers consume the same samples, coordinate limits and colour limits.
The benchmark renders only SVG. GNU time records process wall time, CPU
time and peak RSS for three fresh processes per backend, including startup
and serialization. Interpret the first Matplotlib invocation separately if
it creates a font cache. The allocation also records the job-wide peak.

## Native plotting inventory

| Source | Current drawing path |
| --- | --- |
| `plot_cube_maps.rs` and `lvmdap-plot-{cube,ssp}-maps` | SSP, emission-line, index and flux maps through the shared heatmap renderer |
| `plot_map_dap.rs`, `plot_vel_map.rs` | Fiber scatter, RGB composites, scalar maps and velocity pairs |
| `plot_spec.rs`, `plot_spec_art.rs`, `plot_spec_simple.rs` | Model, observed and residual spectra, plus inset specifications |
| `plot_spectra_ax.rs`, `plot_stpop.rs` | Shared spectral axes and stellar-synthesis fit diagnostics |
| `plot_rss_diagnostics.rs`, `plot_stellar_ccf.rs` | RSS diagnostics and stellar cross-correlation panels |
| `plot_pdf.rs` | Gridded likelihood heatmaps and contour panels |
| `lvmdap-compare-plot.rs` | Validation scatter plots |

Production `plots` enables optional Kuva 0.6.0 with default features
disabled. The prototype lockfile records Rizzma's separate graph, including
its font parser and vector/raster drawing dependencies. Neither renderer
automatically supplies Astropy WCSAxes, Seaborn, Matplotlib's style configuration
or the Python APIs around them. Keep spectral, WCS, masking and interpolation
logic in the existing backend-independent figure builders.

## Preliminary compatibility and effort

Rizzma exposes Matplotlib-like subplot placement, image limits, labelled
colour bars and TeX-subset math text. These address gaps in the current
Kuva renderers, including the spectrum renderer that emits the main panel
alone and cube maps whose colour-bar units appear in the title. Confirm
tick placement, panel spacing, masked samples, raster orientation, contour
levels, and labels on rendered files before changing the production backend.
Rizzma 1.14.1 declares Rust 1.85. Check the actual linked runtime and verify
rendering on each eligible node before making a portability claim.

Preliminary estimate is 5–8 engineer-days for all current native drawing
paths and their validation. This assumes reusing the existing figure-data
builders and budgets about half the time for map coordinates, contour
semantics, visual regression tests and cluster smoke tests. The three-example
prototype is narrower than a complete renderer migration.

The guarded benchmark is queued across the existing eligible validation nodes,
with the first admission selected by the production-aware guard. The completed
benchmark seals the nine representative SVGs and all timing samples for the
existing dashboard publisher. Fidelity, time, memory and multi-node results
are pending. Keep Kuva in production while the comparison runs.

## Delegated candidates

The existing Scientific AI adapter routed separate requests for the spectral
axes, one heatmap, stellar CCF panels and likelihood contours. Each task has
a detached v3.0.1 worktree under `/tmp/lvmdap-rizzma-draft-*`. The generated
text remains in the candidate worktree. Dispatch status and model identity
are under `runs/plot-backend-eval/delegation/`.

node C produced the spectral axes draft and one revision. Code review found
incorrect Rizzma types and API signatures in both. The revision also omitted
opacity handling and applied the legend unconditionally. Neither is ready to
integrate. The local heatmap and CCF requests had no accepted model response.
The DeepSeek budget guard deferred the contour task before dispatch. Keep
these tasks independent of the three-backend benchmark and its publication.

## Initial node C benchmark and visual review

All three renderers produced the three requested documents headlessly.
Each measurement includes startup, reading the same saved fixture and
writing three SVGs. The cold Matplotlib run took 1.89 s.

| Backend | Median wall time (s) | Highest process peak RSS (MiB) |
| --- | ---: | ---: |
| Matplotlib | 0.70 | 82.4 |
| Kuva | Below timer resolution (0.01 s) | 5.5 |
| Rizzma | 0.01 | 5.3 |

The two Rust times are near the timer's resolution. This run does not
rank their rendering speed. The SVGs and per-run results were delivered
to the project dashboard. The native x86-64 binary linked only the standard GNU/Linux runtime
libraries and requires glibc 2.39. That matches the three node A
hosts. node E, node D and node F require the same private glibc
2.39 deployment approach used for v3.0.1 before a runtime smoke test.

Rizzma preserved the H-alpha and stellar map orientation, the masked
footprint and labelled colour bars in the visual review. Its effective
temperature subscript rendered. The wavelength label displayed a
literal TeX command, and very small spectral flux ticks used crowded
decimal notation. These need formatting fixes before integration.
The first Kuva prototype omitted its available colour bars. Its map
axes also expanded under the equal-aspect layout. A corrected Kuva
baseline is queued. Retain Kuva in production. Headless runtime smoke
tests on the other cluster nodes remain pending.

## Owner decision on 27 December 2026

Rizzma is the preferred backend for gradual migration. This comparison
crate is the first stage. The Rizzma spectral panels share a power of ten
for flux density. Each map uses its own colour-bar power only where
appropriate. Scaling is for display, with data and limits transformed by the
same factor and the factor identified in the axis or colour-bar units.
The saved science arrays are preserved. Wavelength labels use Å and
the layout leaves room for titles, labels, and colour bars. The original
Matplotlib renderer supplies the graphical reference for the queued
replay. Production Kuva remains installed while each migrated drawing
path is reviewed.

node C reviewed the notation approach and proposed mechanical label
and array checks. The earlier DeepSeek contour and CCF requests
returned truncated responses and no usable draft. They consumed a
combined recorded peak-rate commitment of USD 0.020216700. The
cumulative cap remains USD 10.
