# Changelog

Versions of the Rust port of LVM-DAP. Each version is a git tag (`vX.Y.Z`) on the branch `port/lvmdap-rust`; a
published tag is never moved, and later changes take a new version. Every difference from the Python pipeline is
listed with its evidence in [port/discrepancies.md](port/discrepancies.md).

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
