# Changelog

Versions of the Rust port of LVM-DAP. Each version is a git tag (`vX.Y.Z`) on the branch `port/lvmdap-rust`; a
published tag is never moved, and later changes take a new version. Every difference from the Python pipeline is
listed with its evidence in [port/discrepancies.md](port/discrepancies.md).

## 3.1.4 (2026-12-30)

Follows the corrected Python 2.1.6 (sdss/lvmdap ab624ab).

- When the median continuum `med_flux` is negative, the adopted stellar model (fibre fit and `lvm-dap-gen-out-mod`)
  is replaced by its smooth trend: the cubic spline through its medians in bins of `nsp_width` (51 Å), constant
  beyond the outer nodes. Absorption is no longer inverted into false emission. Zero, positive and NaN fluxes are
  unchanged. `negative_continuum_trend: false` (or `LVMDAP_NEGATIVE_CONTINUUM_TREND=0`) restores 3.1.3.

## 3.1.3 (2026-12-29)

Alignment of `lvm-dap-gen-out-mod` with the Python 2.1.6 correction (sdss/lvmdap fdc7660). The fibre fit
(`lvm-dap-conf`, `lvm-dap-run`) is unchanged from 3.1.2 and already agrees with fdc7660.

- The stellar plane is attenuated first and then scaled to `med_flux_st` over WAVENORM·(1 + z) ± 45 Å, with no
  condition on the sign of the flux (3.1.2 kept the uncorrected level for fibres with `med_flux_st <= 0`).
- A missing WAVENORM card means 5500 Å, as in Python (3.1.2 skipped the correction).
- `LVMDAP_ADOPTED_MODEL_RENORM=0` still reproduces 2.1.6 bit for bit.

## 3.1.2 (2026-12-29)

Correction release with a deliberate deviation from Python 2.1.6 (owner request).

- The adopted stellar model is no longer too low by the dust attenuation. When a fibre adopts an earlier stellar
  fit, the attenuated model is renormalized to the observed median flux over the pixels that define it
  (`src/rss_adopt_fit.rs`). Python 2.1.6 and Rust ≤ 3.1.1 multiplied the attenuated model by the already attenuated
  median flux, which diluted every stellar absorption feature by about 10^(-0.4 A_V) and biased the Balmer emission
  low. `lvm-dap-gen-out-mod` applies the same normalization to the stellar plane it rebuilds.
- `adopted_model_renorm: false` (config YAML) or `LVMDAP_ADOPTED_MODEL_RENORM=0` (environment) restores the 2.1.6
  behaviour, for parity replays against the Python references. See
  [port/discrepancies.md](port/discrepancies.md) ("Adopted stellar model level").

## 3.1.1 (2026-12-29)

Correction release. Products of frames with at least one strong-stellar fibre are unchanged.

- Builds without the `plots` feature compile again (four figure dispatchers
  lacked the `plots` gate in 3.1.0). Production builds, which enable `plots`,
  are unaffected; the installed bundles are built from 97d1da7.


- Frames in which no fibre passes the strong-stellar cut no longer stop
  after the first pass. As in Python 2.1.6 (dap.py 1392-1408), every
  fibre adopts the integrated RSP and COEFFS tables with its own id.
  Release 3.1.0 stopped with "Unsupported: no spectra with a strong stellar
  component". Found by the inject-and-recover simulation at twice the frame
  noise; see port/discrepancies.md (29 Dec 2026). Verified: the twice-noise
  refit of binned frame 3489 now completes and writes the final products.

## 3.1.0 (2026-12-28)

Rizzma release. The fitted products are unchanged: with the same random seed,
the binned frame 3489 run gives the same values in all 28,875 product columns
as 3.0.3.

- Every figure can now be drawn with Rizzma 1.14.1 as well as Kuva. Both
  renderers are built into the release, and the config YAML key
  `plot_backend` chooses one at run time: `rizzma` (the default, also when
  the key is absent) or `kuva`. The release bundle carries the production
  configuration `share/lvm-dap_SN5_general_3.1.0.yaml`, which is the 2.1.6
  general template with `plot_backend: rizzma`. Build with
  `--features "openblas64 tap qhull wcs plots rizzma"`; without `rizzma`
  figures are drawn with Kuva.
- Rizzma figures follow matplotlib more closely than Kuva: the RA axis is
  inverted, spectra break at masked pixels instead of joining across them,
  and masked wavelength ranges are shaded. On binned frames the Rizzma fibre-map
  markers cover the bin aperture (the median distance to the nearest bin), as
  Python decided; Kuva keeps its fixed small point. Rizzma SVG files are larger
  because text is written as outlines. The documentation page "Kuva and
  Rizzma figures" compares 17 figures from both renderers.
- Fixed the `stellar_resume` annotation: the A_V, <log t> and <log Z>
  labels kept their raw TeX because five replacement patterns had line
  breaks where `\rm` and `\right` belong. This applies to both renderers.
- Known limit, shared by both renderers: the right panel of the stellar CCF
  figure is empty because its moment-width line falls outside the fixed
  0 to 1 limits.

## 3.0.3 (2026-12-28)

- `lvm-dap-clean-st-mw` now draws the two Milky Way foreground maps of the
  Local Volume refit when `do_plots: 1`, as Python 2.1.6 does: the
  subtracted MW H-alpha flux (C02) and the [NII]/H-alpha/[OIII] C02 RGB map.
  3.0.2 refused `do_plots: 1` at that point, so with plots enabled the refit
  stopped after the archive was written and `lvm-dap-run` reported it
  incomplete. Plotting errors are printed and do not stop the run, as in
  Python. Found by the first binned production pilot. Measured values are
  unchanged.

## 3.0.2 (2026-12-28)

Final Kuva-based release. The Rust functional inventory is complete.

- Added the native `lvm-dap-sim` command behind `openblas64`. All five
  products matched the saved seed-216 reference. The stellar diagnostic
  preserves the input MODEL plane's float32 reduction.
- Integrated native Kuva spectral-fit, stellar and cube diagnostics.
- Documented the SDSS-V science workflows and the scope of the saved
  comparisons. The DAP product format stays at 2.1.6.

- Fixed the simulator synthesis driver's undefined `full_verbose` failure.
  Detailed diagnostics are off by default and can be enabled independently
  of stellar-model computation.

## 3.0.1 (2026-12-26)

- Ported the Local Volume foreground remeasurement and refit.
- Matched NumPy scalar rounding in stellar convolution and the Milky Way width limit.
- Accepted signed int8 FITS columns as written by Astropy and protected scaled archive columns.
- Verified the binned 3489, 6109 and 9379 products against Python. Repeated 6109 with the same Rust binaries on node A and node C.

## 3.0.0 (2026-12-25)

First tagged release: a standalone Rust implementation of LVM-DAP 2.1.6 (sdss/lvmdap commit 8d55494). The
algorithms are those of 2.1.6, replicated exactly; this list gives what differs from Python 2.1.6.

### Program and products

- The pipeline is a set of Rust executables with the names, arguments, help texts, messages and exit codes of the
  Python commands. No Python interpreter is needed.
- Program version 3.0.0: `DAP_VER`/`dap_ver` header cards, the `lvm-dap-conf --version` text, the Gaia cache
  `CODEVER` card and `code_version` strings. Python writes 2.1.6.
- `DAP_DATE`/`dap_date` is the release date 2026-12-25. Python writes 2026-12-16.
- The product format is unchanged: `PRODVER` stays 2.1.6, and all extensions, columns and header cards are the same.
- Every command accepts `--version` as its only argument (`<command> 3.0.0`). In Python only `lvm-dap` did.

### Documented numerical differences

- **D8, `get_ratio`** (owner decision, 25 Dec 2026): where the stellar model is <= 0 the continuum ratio is exactly 1,
  `np.divide(res_min, model, out=np.zeros_like(res_min), where=model>0) + 1`, also in the identical line of
  `SPS_subtract_continuum`. 2.1.6 divides by zero there.
- **World coordinates** through the `fits-well` crate 0.5.0 instead of astropy/WCSLIB (owner decision, 25 Dec 2026):
  coordinates within 1e-8 arcsec of astropy (largest difference found: 4.7e-9 arcsec), WCS header keywords identical
  to astropy's, everything else bit-identical.
- **Figures** with the `kuva` crate instead of matplotlib (owner decision, 24 Dec 2026): same data, axis limits,
  labels and units; the images are not pixel-identical.

### Not ported in this version

- `lvm-dap-clean-st-mw` (Local Volume refit used by `lvm-dap-run`), `lvm-dap-conf-v120`,
  `lvm-dap-gas-cube-extractor`, `lvm-dap-preprocess-manga`, `lvm-dap-sim`, `lvm-dap-mwm-dap`, the
  `lvmdap.analysis.plotting` functions, `StPopSynt.plot_final_resume` and `io.probe_method_time_consumption`.
- The four interactive tkinter tools stay in Python (`python_tools/`, owner decision, 24 Dec 2026).

### Development · final Kuva RGB display

- Scale each final BEST emission-line RGB channel independently by its
  99th percentile over finite, unmasked sky measurements. Red is [N II]
  6583, green is Hα 6563, and blue is [O III] 5007. Clip the normalized
  display values to [0,1] and render unavailable or non-positive channels
  black. Preserve the existing sky geometry and science FITS.

### Development · migration scope

- Keep the Python `cProfile` wrapper `probe_method_time_consumption` outside the required Rust port.
