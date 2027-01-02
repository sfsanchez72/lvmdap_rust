# Changelog

Versions of the Rust port of LVM-DAP. Each version is a git tag (`vX.Y.Z`) (development branch `port/lvmdap-rust`; `main` in the public repository); a
published tag is never moved, and later changes take a new version. Every difference from the Python pipeline is
listed with its evidence in [port/discrepancies.md](port/discrepancies.md).

## 3.2.5 (2027-01-01)

- Production default (owner decision 2027-01-01): `stellar_kinematics_method: fourier` in the survey configuration
  (`lvm-dap_SN5_general_3.1.0.yaml`). The stellar velocity and dispersion of the directly fitted spectra, and through
  the FIT3D fit with fixed kinematics their stellar populations, change with respect to 3.2.4. A missing, null or
  empty entry also selects `fourier`, as in Python 2.1.7 (tag 2.1.7.270101). In the simulations of the paper (S/N 20) the velocity rms of the
  directly fitted spectra drops from 71 to 15 km/s (sigma* 12-199 km/s) and from 21 to 9 km/s (sigma* 3-28 km/s);
  sigma* has a positive bias of about +10 to +30 km/s, mostly due to gas emission lines that the strong-line mask
  leaves in the fit window (Python 2.1.7 test: +21.6 km/s with the strong-line mask, -5.5 km/s with all the injected
  lines masked), and sigma* below about 40 km/s (one pixel of the fit) is not resolved.
- Optional extra line mask in the stellar kinematics, off in the survey configuration (owner decision 2027-01-01;
  note for Python docs/NOTE_PYTHON_stellar_kinematics_mask_lines.md): new key `stellar_kinematics_mask_lines`, rest wavelengths masked
  at +-3 LSF around `r (1 + z)` for the line-mask redshift and for `z_gas_input`, in the `grid_self`, `fourier` and
  `fourier_grid` step (also in the LV refit). null = no change, and the survey configuration keeps null. The
  YAML comment gives the 17 H I, He I, [Ne III] and [S II] lines of `emission_lines_long_list.LVM` inside
  3750-4200 Å of Python 2.1.7 (5bab2b3, same rule) for bright nebular fields. Binned Rosette simulation, S/N 20, 109 spectra, `fourier`, simulated without Ca II emission, with the first
  13-line list (the same lines without H epsilon, He I 4009 and [S II] 4069, 4076):
  velocity slope 1.16 -> 1.00, rms 51.0 -> 15.2 km/s, |dv*| > 50 km/s 40 -> 0 spectra, sigma* robust scatter
  41.3 -> 22.3 km/s, sigma* at the limit 27 -> 6. The joint simulators no longer put Ca II H and K in emission (an
  artefact of the reference-DAP gas fluxes). On the four binned observed frames the 17-line mask did not improve
  the kinematics: in IC 1613 (3489) the median v* moved from -239 to -274 km/s (systemic -234), in the LMC (9379,
  58 direct fits) from 265.5 to 258.6 km/s (Gaia mean 279) with a larger scatter (56 -> 62 km/s). The gain in the
  simulations probably comes from lines injected from DAP gas fluxes that contain residuals of the stellar
  subtraction (owner), so the mask stays off.

- Stellar kinematics (owner decision of 2027-01-01; transcribed in Python 2.1.7, d188f34): two new values of
  `stellar_kinematics_method` for the directly fitted spectra, at the point where grid_self runs. `fourier` fits v*
  and sigma* directly: the `rsp-nl-file` templates, rebinned to ln(lambda), are convolved with a Gaussian line-of-sight
  velocity distribution through its analytic Fourier transform (valid below one pixel), the weights are non-negative
  least squares at every step, a multiplicative Legendre polynomial (`stellar_fourier_mdegree`, default 4) absorbs the
  continuum shape, and v* and sigma* are bounded by the redshift window and the sigma* limits. It implements the method
  of Cappellari & Emsellem (2004) and Cappellari (2017) from the papers; it contains no code of pPXF. `fourier_grid`
  keeps the Fourier v* and takes sigma* from the grid_self grid with its velocity axis centred on it
  (`stellar_hybrid_vel_range`, default 5 km/s). In both, FIT3D is then repeated with the two values fixed, as for
  grid_self. Simulations with known input: see the manuscript appendix.
- Stellar velocity window of the Local Volume refit (owner decision of 2027-01-01; note for Python
  docs/NOTE_PYTHON_stellar_velocity_tolerance_LV.md): the refit written by `lvm-dap-clean-st-mw` widens the redshift
  range and the gas map to +-500 km/s, but the stellar velocities were still held within +-`velocity_tolerance`
  (150 km/s) of the integrated stellar/gas velocities, in the combined window and in the `grid` search, which is not
  re-centred per fibre (NGC 1365: 1340-1772 km/s for every fibre). New key `stellar_velocity_tolerance` (unset =
  `velocity_tolerance`) replaces `velocity_tolerance` in those places only; the refit sets 500 km/s. Stellar
  velocities of LV galaxies change where a fibre lies more than about 150 km/s from the integrated velocity.
- `nx_range` and `ny_range` (as Python 2.1.6 `load_LVM_rss` and `dap.py`): a YAML with a spectral or spectrum range,
  the usual way to make a quick run on a few spectra, stopped with `Unsupported: nx_range/ny_range header updates`.
  The header is now updated as in Python: `NAXIS1 = nx_range[1] - nx_range[0] + 1` and
  `CRVAL1 = CRVAL1 + nx_range[0] * CDELT1`; `NAXIS2` is the number of spectra of the position table. Reported by the
  preparation of the MWM-LVM tutorials (note of 2026-12-31).

## 3.2.4 (2026-12-31)

- `lvm-dap-yaml-edit --help` lists the override syntax (`--KEY=VALUE`, `--A.B`, `--KEY[i]`) and an example after
  the Python 2.1.6 text (owner decision 2027-01-01, port/discrepancies.md). Parsing is unchanged.
- Input masks of any integer or float type (same version, 2027-01-01): the `MASK` extension was read only as uint8,
  and files with an int64 mask (for example mosaicked RSS files) stopped with `MASK dtype int64 not yet replicated`.
  As in Python, a pixel is bad where `MASK != 0`, for every dtype. Binned frame 6109 with its uint8 mask and with the
  same mask as int64 gives identical products.
- MW component of Local Volume refits (owner decision of 2026-12-31, same version): when the two BEST Hα velocities
  cannot identify the MW component (no second component, or equal medians), the run no longer stops with the Python
  ValueError; the component whose median Hα velocity is nearest the MW guess (0 km/s) is used, C01 when none has a
  finite velocity. A warning names the choice.
- Continuum ratio (owner decision of 2026-12-31, same version): the D8 rule of 25 Dec 2026 (ratio exactly 1 where the
  stellar model is <= 0, in `get_ratio` and `SPS_subtract_continuum`) also applies to the third copy of the
  expression, `StPopSynt._subtract_continuum` in the gas fit, which still refused those fibres (4 Local Volume frames).
- SIMBAD lookups (2027-01-01, same version): the VOTable reader accepts `unicodeChar` columns (text, like astropy's
  UnicodeChar), which SIMBAD's answers now contain. Before, every SIMBAD lookup failed ("numeric array column") and a
  galaxy outside the LV table ran as a MW field. Checked against Python 2.1.6 with an empty table: NGC 4945 (61394)
  and a MW field (60797) give the same type, name, redshift and source. NED handling is unchanged (as in Python).
- Local Volume frames without MW background apertures (owner decision of 2026-12-31, same version): with the YAML key
  `mw_donor_table`, `lvm-dap-clean-st-mw` takes the nearest Milky Way pointing (`mw_donor_rules`, default
  `[gaia, gaia-mixed]`) of an index of the 2.1.6 binned `avg_` DAP files (expnum, ra, dec, MW rule, file), reads the
  BEST line means (flux, velocity, dispersion, flux error) from its `avg_` file, and builds the MW model of every
  aperture from them with the usual line-group subtraction, instead of stopping with "No MW background fibers
  outside the detected galaxy region". If none of the 10 nearest pointings has a usable `avg_` file, or without the
  key (joshua, which cannot read the products), the run stops as before. The the Slurm controller scheduler builds the index
  (`mw_donors/build_mw_donor_table.py`, primary headers only) and adds the key to the frame YAMLs.
- Stellar templates (owner decision of 2026-12-31): the production configuration uses the DESI RSP version 57
  (`desi-rsp-hotstars/desi-d57ts-obs-cl-342.fits` and `-36.fits`, Zenodo 10.5281/zenodo.25768488) instead of
  version 48. The 3.2.4 binned production was restarted from scratch with them; version 48 products were removed.
  The number of pixels differs (12442 against 12443/12445); the code does not assume a fixed length.
- Map colour scale (owner decision of 2026-12-31, same version): the 1st and 99th percentiles of the displayed
  values (Python 2.1.6: 2 and 98) in the fibre maps, the cube maps and the automatic RGB maximum. The YAML key
  `map_percentiles: [lo, hi]` selects other values; `[2, 98]` restores the Python figures. Figures only.
- Map fonts (owner decision of 2026-12-31, same version): title, axis labels and tick labels of the Rizzma fibre
  and RGB maps at 20 pt (YAML key `map_fontsize`), with the axes box moved to (0.17, 0.12, 0.78) to fit them.
- Final release of the port (owner decision of 2026-12-31): README and manual state that the port is complete;
  later changes will be maintenance releases. No code change.
- Figures (rebuild of 3.2.4, same version by owner decision): the Rizzma fibre maps keep the sky aspect
  1/cos(Dec) of matplotlib's `set_aspect(_sky_map_aspect, adjustable='box')` (the axes box is sized to it; before,
  an equal aspect in degrees compressed RA by cos(Dec), a factor of 3 at Dec -71), and the markers keep the bin
  aperture in that box. Rizzma figures are written as PNG when `out-plot-format: png` (the default), as Python;
  Kuva figures and documents assembled from several figures stay SVG.
- BEST degenerate blends, second version of the rule (Python 2.1.6 cdb6bfa): when the brightest line of a degenerate
  group has less than `best_degenerate_min_visible` (now 0.1) of its profile unmasked, there is no measurement and
  all the lines of the group become NaN (flag 4). 3.2.3 kept the fitted values, which are extrapolations. The error
  of the filled flux is `max(0.2, 0.1 / visible)` of it, in quadrature. Replay of the revised Python reference
  (49 apertures, 1020 groups): all 3095 columns bit-identical.

## 3.2.3 (2026-12-31)

- BEST degenerate blends (Python 2.1.6 e6ffeb2): when the group is replaced by its aperture flux, the masked pixels
  of the brightest line are filled with its Gaussian profile (centre and instrumental width already adopted, within
  `n_width` widths, least-squares scale on the unmasked pixels; error of the pixels used plus 20% of the filled flux
  in quadrature). A group whose brightest line has less than `best_degenerate_min_visible` (0.3) of its profile
  unmasked keeps the fitted BEST values (replaced in 3.2.4). `degen_<line>_best`: 3 = carrier with more than 1% of
  the profile filled, 4 = group not replaced because of the mask. The flag is written as int16 (was FITS logical) and is kept in the
  compact products. Replay of the Python reference (49 apertures): all 3095 columns bit-identical.
- Gaia cache (Python 2c1ccd2): a cached cone whose centre is within 5 arcsec of the requested one is reused
  (`same_query`); everything else in the query must be identical. `lvm-dap-clean-st-mw` keeps the exact match.

## 3.2.2 (2026-12-30)

- Rest wavelength of [S III] 9069 set to 9069.00 A (Python 2.1.6: 9068.60 in the full list, 9068.62 in the strong
  list). The measured velocities of this line were 11-15 km/s above those of Halpha in the Rosette, the Helix and
  the LMC, while [S III] 9530.98 and the Paschen lines 9015, 9229 and 9546 are not shifted.
  - Line lists: legacy tree `legacy-8d55494-siii9069`, made from the pinned 2.1.6 `_legacy` by
    `deploy/make-legacy-tree.sh` (both lists together; the strong lines are matched to the full list within 0.05 A).
    Use it as `LVMDAP_SOURCE_ROOT`; the pinned tree reproduces 9068.60. The tree also carries `lvmdap/etc` (Gaia
    passband tables) of the same Python commit, which lvm-dap-conf and lvm-dap-clean-st-mw read from
    `LVMDAP_SOURCE_ROOT` (the script takes it as a third argument since the commit after the v3.2.2 tag).
  - `src/redshift.rs` reference lines: [S III] 9069 at 9069.0 and [S III] 9531 at 9530.98 (was 9068.62 and 9530.62).
  - Columns are renamed from `*_[SIII]_9068.60_*` to `*_[SIII]_9069.00_*`. Parity with Python 2.1.6 differs in
    this line only. For earlier products, v_corrected = v - 13.2 km/s.

## 3.2.1 (2026-12-30)

Follows the Local Volume star cleaning of Python 2.1.6 (sdss/lvmdap fac00ed, owner's main version since 2026-12-30).

- `lvm-dap-clean-st-mw` (Local Volume refit) no longer fits the Gaia stars with RSP templates. For each fibre with a
  Galactic Gaia star (parallax >= 5 x error) and a first-pass catalogue `gaia_frac` above `lv_star_min_gaia_frac`
  (0.1), the guess is its first-pass stellar model minus the inverse-distance mean of the stellar models of at least
  3 star-free fibres in the two surrounding rings, with negatives set to 0. It is subtracted from the spectrum; the
  errors are not changed. Fibres at or below the threshold are left as observed without a warning; fibres without a
  catalogue `gaia_frac` or with fewer than 3 neighbours are flagged.
- The guess fraction replaces `gaia_frac` in the refit PT and in `GAIA_FIBER`, and the subtracted stars are added to
  `model_spec` and `mod_joint_spec` before `res_joint_spec`. `MWERR` is `OBS+FGVAR`.
- New `lv_star_cleaning_method` (Rust option, owner 2026-12-30; not in Python): `guess` (packaged and default) is this
  rule; `template` restores the 3.2.0 template fit, with the star error in `error`, `MWERR = OBS+FGVAR+STAR` and no
  guess `gaia_frac`. Any other value is an error.
- With `guess`, a fibre whose star-free neighbours have a bad first-pass fit takes the template fit instead (owner
  2026-12-30, Rust only): median `MIN_CHISQ` of the neighbours above `lv_star_guess_chi2_factor` (e.g. 2.0) times the
  median `MIN_CHISQ` of the frame. Its star error is added to `error` and its template star to the MODEL, and its
  `gaia_frac` is the template star over the first-pass stellar model. New PT column `gaia_clean_method` (0 not
  cleaned, 1 guess, 2 template); `MWERR` is `OBS+FGVAR+STAR` when any fibre used the template. Off by default (null,
  owner 2026-12-30, as Python 7bb40c3): in IC 1613 the template fallback was not better than the guess.
- The Magellanic Cloud cleaning (`gaia_star_cleaning`) and the other pointings are unchanged.
- Local Volume products of Rust 3.1.x and 3.2.0 (previous rule) differ from these in the fibres with stars.

## 3.2.0 (2026-12-30)

Follows Python 2.1.6 `grid_self` and `stellar_sigma` (sdss/lvmdap c5c79ca, merged into main at bf5792b). The Local
Volume star cleaning of sdss/lvmdap fac00ed is not yet in this release.

- `stellar_kinematics_method: grid_self` (the packaged value, and now the default when the key is absent) runs a
  narrow (v*, sigma*) grid for each directly fitted (bright) spectrum. The FIT3D search is the first loop; the
  grid uses that spectrum's own RSP mixture (positive `coeffs_ssp_MC`), its A_V, and half widths
  `stellar_grid_self_vel_range` and `stellar_grid_self_sigma_range` (null: `velocity_tolerance` / 5). A velocity at the
  grid edge moves the grid, at most 3 times. FIT3D is then repeated with v* and sigma* fixed, starting from a copy of
  the first loop. Any failure keeps the first loop. Before this change, `grid_self` outside the Local Volume refit
  silently kept the FIT3D search, as in Python. `fit3d` turns the grid off. The integrated spectrum, the
  redshift-only fits, adopted fibres and the Local Volume refit (`grid_self` -> `grid`) are unchanged.
- New optional `stellar_sigma: [start, step, min, max]` (km/s): the sigma* search of the stars only (integrated
  and fibre RSP fits, the CCF search, `nnls`/`grid` and the `grid_self` limits). The gas width limits keep
  `sigma[3]`. null (packaged) keeps `sigma`, so results do not change.
- Stellar sigma* limit of the Magellanic Cloud pointings (owner 2026-12-30; Rust only, not yet in Python
  `local_runner`): `lvm-dap-run` sets `stellar_sigma` from `stellar_sigma_cloud` (packaged `[30, 10, 0.1, 90]`)
  for the LMC, SMC and Bridge when `stellar_sigma` is null, and opens a null `stellar_grid_self_sigma_range` to the
  upper limit. Milky Way pointings keep `sigma` (30 km/s); Local Volume galaxies keep the adopted scheme of their
  refit (`sigma` widened to 300 km/s by `lvm-dap-clean-st-mw`). The gas width limit is not changed.
- `lvm-dap-conf` prints `# Stellar GRID_SELF fiber N: ...` per fibre and a summary with the number of failed grids
  (Python's parallel workers discard their lines).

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
