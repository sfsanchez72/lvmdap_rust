# Python 2.1.6 issues pending upstream correction

Reference commit `8d5549427a5dfd86f21f1d017831c024d18ea1d9`.

| Issue | Location | Effect | Pending correction |
| --- | --- | --- | --- |
| Undefined simulator verbosity | `lvmdap/modelling/auto_rsp_tools.py:793` and `:840` | Both branches of `model_rsp_elines_single_main` read an undefined `full_verbose` variable. The function then reads `self.verbose` in four diagnostic calls despite having no `self`. | Add a quiet-default keyword-only `full_verbose=0` and use the function's resolved `verbose` in those four calls. |
| Compact DAP line names in the simulator | `lvmdap/_cmdline/sim_spec_rsp.py:570`–`571` | The sealed binned 6109 fixture fails before synthesis with `ValueError: could not convert string to float: 'C01'`. The CLI assumes that the final token of each selected `e_flux_` column is a numeric wavelength. | Determine how to distinguish emission-line error columns from other compact columns and preserve wavelength mapping. This issue is separate from the verbosity correction. |

The comparison-only [patch](../port/patches/python-2.1.6-simulator-verbosity.patch)
applies the first correction to a temporary module copy. The test first invokes
the original pinned helper and checks for the original `NameError`. It then
checks the patched helper and Rust with diagnostics disabled and enabled, using
binned 6109 spectra and exercising both a fresh synthesis instance and a reused
one. The patch changes only diagnostic handling. The pinned checkout and
production Python should remain read-only.

The guarded helper replay passed in both verbosity modes at 12,401
samples per spectrum. The patched CLI completed two simulated spectra
using the separate H-alpha input fixture and seed 216. The original
compact-table defect remains reproducible. Full Rust CLI parity is pending.

## Future Python improvement: final emission-line RGB scaling

Adopt the Rust final-plot display convention: apply each line's own
99th-percentile normalization to valid, finite, unmasked [N II] 6583,
Hα 6563 and [O III] 5007 values, in red, green and blue order. Clip
normalized intensities to [0,1]. Render unavailable or non-positive
channels black. Preserve science data, FITS products and the plot's
sky geometry. The original Python 2.1.6 baseline remains unchanged.

## Local Volume refit stops when the MW component cannot be identified

Found by the 29 Dec 2026 inject-and-recover test on NGC 1365 (binned frame
6101) at one and two times the frame noise. After the first pass,
`lvm-dap-clean-st-mw` chooses the Milky Way component as the one whose median
BEST Hα velocity is closer to zero. Component 2 uses only fibres flagged as
`second`. If either median has no finite values, `dap_clean_st_mw.py` raises
`ValueError: Cannot identify the MW component from the two BEST Hα
velocities`. `local_runner.py` then reports "refit incomplete" and keeps only
the first-pass products. Rust reproduces this exactly, so it is a property of
the 2.1.6 algorithm at low signal-to-noise, not a port difference. A future
Python release could fall back to the first-pass products as the final ones,
or skip the MW subtraction, when no second component is detected. The pinned
2.1.6 baseline stays unchanged.
