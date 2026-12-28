# Stage 2 · Multi-component scan and continuum masks (`dap.py:520-548`)

Reference: LVM-DAP 2.1.6 at `8d55494`. Rust implementation: `src/multicomp.rs`, plus `npcompat::matvec_forder`,
`dgemv_n_haswell`, `dgemv_t_haswell` and `ddot_haswell`. Trace driver: `lvmdap-trace make-masks`.

## Production call and dtypes

`dap.py:520-548` runs when `multicomp_continuum_mask: true`; the production YAML for 9379 also sets `secondary: true`,
so `stage1` is true and the LMC cloud windows apply. The block does the following:

- **LSF mean.** `lsf_mean = np.mean(LSF_rss, axis=0)`, because an SFrame primary header has no `LVMCUBE`. Rust reads
  the keyword, and a true value returns an explicit "not yet replicated" error.
  - Sums are sequential over rows in float32.
  - The divisor is an `np.intp` scalar, so the division runs in a float64 loop and is cast to float32. By the
    double-rounding theorem this equals a float32 division.
- **Mask LSF.** `np.where(isfinite & > 0, LSF_rss, lsf_mean)`, in float32.
- **Masks.** `make_masks(wl__w, rss_flux, rss_eflux, bad_pixels, mask_lsf, strong['wl'], strong['wl'], float(redshift[0]),
  gas_prior_redshift, mask_settings, return_scan_metadata=stage1, windows=_cloud_scan_windows(args))`.
- **Outputs.** The `tab_PT` columns `ncomp_scan` and `vcomp_scan_1..3` (unit km/s), the
  `multicomp_n_fibers_ge1/ge2` counts, and the summary line.

Dtypes on this path:

| Array | dtype |
|---|---|
| `wl__w` | float64 |
| `rss_flux`, `rss_eflux` | float64 |
| `LSF_rss`, `mask_lsf`, the line list `wl` | float32 |
| `bad_pixels` | bool |

The traced run records `bad_pixels_dtype` = bool. Every promotion was checked under NEP 50:

- `rest[:, None] * (1 + v / C)` is float32 × float64 array, which gives float64. `catalogue_prior_mask` casts `rest`
  to float.
- **Gas redshift branch (`gas_z != stellar_z`).** `np.asarray(rest) * (1 + gas_z)` is a float32 array times a Python
  float, so it **stays float32**. Inside `line_windows`, `center * sigma_int / C_KMS` is therefore a float32 scalar
  expression; the remaining terms widen to float64. Rust: `line_windows_f32`.
- All `np.interp` calls convert a float32 `fp` to float64 exactly. Comparisons and `hypot` with a float32 `lsf[peak]`
  widen to float64.
- `signal >= peak_nsigma * error` uses float64 errors on this path. Other error dtypes return an explicit error,
  because NEP 50 would keep the product in float32.

## Numerical kernels

- **`A @ v` in `matched_line_grid` uses an F-ordered operand.** `square[:, keep]` and `template[good][:, keep]` come
  from boolean indexing on axis 1, and NumPy returns such arrays with strides `(8, 8k)`.
  - NumPy's matmul `gemv` helper then calls `cblas_dgemv(RowMajor, Trans)`, which OpenBLAS runs as **`dgemv_n`**, not
    `dgemv_t`. Copying the operand to C order changes the result: 89 of 161 `denom` values on fibre 26 of 9379
    differ by 1 ULP.
  - **Discovery.** The first Rust run used `dgemv_t` and matched every discrete output, but not 96 scores. An in-situ
    replay of 4142 `@` operands matched only because `A.copy()` is C-ordered. The cause was located by comparing
    intermediates: signal, effective error, `inst`, `sigmas`, `template` and `weights` were bit-identical, but
    `denom` differed.
  - **Kernel structure** (`dgemv_n_haswell`, OpenBLAS 0.3.30 `dgemv_n_4.c` with `dgemv_n_microk_haswell-4.c`):
    - row blocks of up to 2048, each a multiple of 4;
    - 4-column groups: `t4 = fma(a2, x2, a0*x0)`, `t5 = fma(a3, x3, a1*x1)`, `y = fma(alpha, t4+t5, y)`;
    - a 2-column AVX2 kernel without FMA in the products;
    - a 1-column SSE kernel;
    - the scalar C tail for the last `m % 4` rows, **not** FMA-contracted. This was determined empirically: of three
      candidate forms, only this one matched.
  - **Special cases.** A one-row operand (k = 1) gives a 1×1 output, which uses `ddot`. An empty inner dimension gives
    zeros.
  - **Check** (`tests/extra/check_gemv.py c f0`): 356 shapes × 3 seeds, operands built exactly as `x[:, mask]`, all
    bit-exact. The C-ordered `dgemv_t` path is also bit-exact on 356 shapes × 3 seeds. Production forces one BLAS
    thread, and the checks use `OPENBLAS_NUM_THREADS=1`.
- **Elementwise kernels.** `np.exp`, `np.hypot` and `np.sqrt` match glibc bitwise on this host (see stage 1 notes).
- **Median filter.** `median_filter(finite, size=window)` is applied to a 1-D row. With an odd window and reflect mode
  the output is a selection of input values, so the 2-D selection routine gives identical values; the signal array
  was compared bit for bit (1 351 709 values, 0 differences).
- **`residual_error_floor`.** Uses `nanmedian_axis0` per column. With fewer than 600 rows this is the masked
  `np.ma.median` path, `(lo + hi) / 2`. NaN propagates through `np.maximum`.
- **Reductions.**
  - Score: `np.sum(where(sig, sn, 0)**2, axis=0)`, reduced sequentially over the 19 lines.
  - Coverage: `square.sum(axis=1)`, a pairwise sum per row.
- **`np.argmax`.** Returns the first maximum; a NaN counts as the maximum.
- **Python `max(half_range, 15 + …)`.** Keeps the first argument unless the second is strictly greater.
- **`print_progress_bar`.** Writes `\r### label: |bar| pct% (i/n)` with `{percent:5.1f}` and a newline only at the end.
  The progress text is compared byte for byte, split only on `\n`.

## Translated items (method record)

| Python | Rust |
|---|---|
| `component_scan.residual_error_floor` | `multicomp::residual_error_floor` (zero model, the call made by the scan) |
| `component_scan.matched_line_grid` | `multicomp::matched_line_grid` |
| `component_scan.doublet_consistency` | `multicomp::doublet_consistency` |
| `component_scan.scan_components` (`return_halpha_only=True`) | `multicomp::scan_components` |
| `component_scan._pick_components` | `multicomp::pick_components` |
| `multicomp_continuum.scan_before_continuum` (`negate=False`) | `multicomp::scan_before_continuum` |
| `multicomp_continuum.line_windows` | `line_windows`, `line_windows_f32` |
| `multicomp_continuum.continuum_mask` | `multicomp::continuum_mask` |
| `multicomp_continuum.make_masks` | `multicomp::make_masks` |
| `multicomp_continuum.assert_mask_superset` | inside `make_masks` (same message) |
| `multicomp_continuum.catalogue_prior_mask` | `multicomp::catalogue_prior_mask` |
| `dap._cloud_scan_windows` | `multicomp::cloud_scan_windows` |
| `pek_tools.print_progress_bar` | `multicomp::Stdout::progress` |

Branches that are not covered yet return explicit errors or are not reachable from this call:

- `scan_components` with `return_halpha_only=False` and the "Scored scan requires return_halpha_only" error;
- `scan_before_continuum(negate=True)` (used at `dap.py:699` only through the integrated call, still pending);
- `intervals` (not called here);
- the `LVMCUBE` branch;
- non-float64 errors.

## Validation

`tests/extra/pilot_make_masks.sh` gives 32/32 cases: **27 bit-exact and 5 with identical errors**.

- **Frames.** Four real frames (6109, 3489, 6101, 9379), each run as:
  - production with the LMC cloud windows;
  - without the cloud windows;
  - with a gas redshift that differs from the stellar one (the float32-centre branch).
- **Branches on 9379.**
  - Gas redshift and cloud handling: no gas redshift; `stage1` off; SMC wide, LV (no windows) and MagBridge narrow
    cloud settings.
  - Redshift values: NaN stellar redshift, zero and negative redshifts.
  - Configuration: no `mask_to_val`; no general mask or sky list; tight and loose settings; a low S/N cut.
  - Line lists: a strong list without Hα (all NaN) and one without the [N II]/[O III] doublets.
- **Errors.** Five error cases: half range below 10; S/N cut 0; NaN prior; reversed and infinite cloud bounds.

On the production run up to 99 of 109 fibres have two or more candidates. The masks and reference masks are
compared as full (109, 12401) arrays.

7/7 negative controls are detected: one ULP in a score, one mask bit, one ULP in `vcomp_scan_2`, one ULP in the
float32 `lsf_mean`, one kind bit, one progress-bar character, and the `ge2` count.

# Stage 2 · Integrated spectra (`dap.py:550-614`)

Rust implementation: `src/integrated.rs`. Trace driver: `lvmdap-trace integrated`.

## Translated items

| Python | Rust |
|---|---|
| `create_integrated_spectra` | `integrated::create_integrated_spectra` |
| `_mean_valid_spectra` | `integrated::mean_valid_spectra` |
| `nanaverage` | inside `create_integrated_spectra` |
| `prepare_integrated_spectrum` | `integrated::prepare_integrated_spectrum` |

The call block covers:

- the LV `integrated_fiberids` subset, which replaces the `int_*` and `rat_flux_cw` keys;
- `bad_integrated`;
- the one-row `repair_masked_rss_spectra`;
- the automatic `flux_scale` (`-0.1|median|`, and `3|median| + 10 std`).

## Reduction orders

- **`np.sum(axis=0)`** on (nrow, ncol) adds rows in order to the identity `+0.0`. This also holds with
  `where=`, and for the `(8, 0)`-strided broadcast weights: the zero strides make the axis order ambiguous, so the
  iterator keeps C order. `lsf_mean_f32` in `multicomp.rs` now also starts from `+0.0`; the result changes only for
  an all-`-0.0` column.
- **`np.nanmean(masked_flux[:, mask], axis=1)`.** The boolean-column slice is F-ordered and `_replace_nan` copies it
  with `order='K'`, so the inner loop runs over the contiguous axis 0. The sum along axis 1 is therefore
  **sequential**, not pairwise. The division by the intp count runs in float64.
- **`np.nanmedian(…, axis=1)` over a band.** Fewer than 600 columns take the masked median path; an all-NaN row
  gives NaN.
- **1-D `np.nanmedian`** (used by the prepare step) is `np.median` of the non-NaN values.
- **`np.std` of the (1, n) spectrum** uses a pairwise mean, squared deviations and a pairwise sum.
- **NEP 50.** `np.where(valid_lsf, LSF_rss, 0.0)` stays float32, and its product with the float64 weights is float64.

## Validation

`tests/extra/pilot_integrated.sh` gives 24/24 cases: 22 bit-exact and 2 with identical errors. Covered:

- the four frames, each with and without `mask_to_val`;
- S/N cuts that select fewer than 3 fibres, a float cut, and a negative cut;
- `z = 0`;
- LV fibre subsets (8 fibres, 2 fibres, none found);
- given integer and float flux scales;
- forced `cw` and `we` fallbacks (`--negate-band`, applied to the input on both sides);
- NaN bands over Hα and over a quarter of the spectrum, which exercise all-NaN medians and the non-finite
  replacement;
- the "Halpha … outside the spectrum" and zero-size maximum errors.

# Stage 2 · Spectrum decomposition (`decompose_spectrum`, `median_fit_spectrum`) and FITPACK

The first dependency of `estimate_integrated_redshift`.

- **`src/fitpack.rs`.** Ports the FITPACK Fortran shipped with SciPy 1.17: `fpbspl`, `fpgivs`, `fprota`, `fpback`, the
  `fpcurf` branch with iopt = 0 and s = 0, and `splev` with ext = 0. The `fpcurf` branch sets interior knots at the
  data points (midpoints for even k), runs one Givens least-squares pass and a back substitution, and exits with
  ier = -1. Together these give `UnivariateSpline(x, y, k, s=0)(wave)`.
  - The order of floating-point operations is that of the Fortran source, with no contraction.
  - Bit-exactness against the compiled SciPy library confirms that it was built without FMA contraction.
- **`src/decompose.rs`.** `median_fit_spectrum` (spline branch) and `decompose_spectrum`.
  - The NumPy float `arange` follows the `DOUBLE_fill` rule: `start + i*((start + step) - start)`.
  - Bin medians use `np.median`.
  - `UnivariateSpline.validate_input` checks are included, with the same messages.
  - Repeated wavelengths, where `np.argsort` tie order would matter, return an explicit error.
- **Check** (`tests/extra/check_decompose.py`): **68/68 bit-exact** on all seven outputs. Inputs come from the four
  real frames:
  - spectra: the fibre mean and three fibres (NaNs interpolated as in `estimate_integrated_redshift`);
  - parameter sets: (3, 5, 21, 5) as in the reference call, (3, 5, 11, 11), and (2.5, 7.5, 30, 0);
  - short `median_fit_spectrum` inputs that force spline orders k = 1, 2, 3, the fewer-than-2-node branch, and a
    NaN in the input.
- **Not translated yet:** the Legendre branch of `median_fit_spectrum`, and the `config`/`fit_func`/`method`
  options of `decompose_spectrum`.

# Stage 2 · Integrated gas redshift (`estimate_integrated_redshift`, dap.py 630-651)

`src/redshift.rs` holds the code; the driver is `lvmdap-trace integrated … --redshift 1`.

**Code translated:**
- `peak_finder` (pyFIT3D), with `stats.median_filter`, `round_up_to_odd` and `hyperbolic_fit_par`. Python negative-index
  wrap-around at j = 0 is kept, as are the `print_verbose` lines.
- The SciPy fallback: `ndimage.median_filter(size=3, mode='nearest')`, and `signal.find_peaks` with
  `_local_maxima_1d`, height, `_select_by_peak_distance` and `_peak_prominences` (see D6).
- `optimize.linear_sum_assignment`, as `rectangular_lsap.cpp` (shortest augmenting path; tie-break on unassigned
  columns; `remaining` swap order).
- `match_lines`, `refine_redshift`, `redshift_to_velocity` and `find_redshift_weights`. The stable sort key is
  (-score, -n, rms); the 50 km/s merge is kept; for the matched-weight sum see D5.
- `print_solution`, and the full logging of `estimate_integrated_redshift`. That includes `.5g` formatting and the
  NumPy 2 `np.float64(...)` list repr in "Updated redshift limits".

**Numerical details:**
- NumPy scalar `x ** 2` calls libm `pow`. Rust calls glibc `pow` through `black_box`, so the compiler cannot rewrite it
  as `x*x`.
- Array `**2` is a square.
- `__sigma_to_FWHM__` uses `pow(…, 0.5)`.

**Check** (`tests/extra/pilot_redshift.sh`): **22/22 bit-exact**, covering decomposition arrays, peaks, solutions,
`z_guess` and its type, `gas_args.redshift` values and types, and the log.
- Frames: production settings on all four frames, plus a wide z range with min_matches = 1 and verbose output on
  each frame (5–8 solutions each).
- Branches: auto-redshift off; `gas_prior_redshift`; no wavelength mask; the backup `find_peaks` path (3 cases,
  up to 19 solutions); tiny and huge velocity tolerance; huge `n_cut_peaks` (no good peaks); `n_iter` 0; an empty
  z range; NaN Hα band; float SN cut.
- Negative controls detected 4/4: a one-ULP shift in a solution z, a changed log line, a z_guess type, and one bit
  of `bg_spec`.

# Stage 2 · Integrated multi-component masks (dap.py 694-705)

This is the same `make_masks` as the per-fibre call, now with one row.

**Inputs:**
- `int_fit_flux[None]`, `int_fit_eflux[None]` and `bad_integrated[None]`, all from the integrated block;
- the float32 `lsf_mean[None]` (dap.py 520);
- `float(args.redshift[0])` as the stellar prior. This is the input redshift, not the gas redshift: `gas_args` is a
  `deepcopy` (dap_core re-exports `copy = deepcopy`), so the redshift block does not change `args`;
- `gas_prior_z` (dap.py 525);
- cloud windows and mask settings.

Driver: `lvmdap-trace integrated … --int-masks 1`. Tracer: `trace_integrated.py --int-masks 1`, which execs dap.py 520,
525 and 694-705 unchanged.

**Check** (`tests/extra/pilot_int_masks.sh`): **22/22** (18 bit-exact, 4 identical errors). Negative controls: 3/3.
- Frames: production chain (gas prior, LMC cloud, after the redshift block) and no-prior/no-cloud on all four frames.
- Variants: prior offset; wide SMC cloud and narrow cloud; scan half-range 50; low and high SN thresholds; σ_int 80;
  LV fibre subset; NaN Hα band.
- Errors: half range < 10, SN cut 0, reversed cloud, cloud without prior.
- Results: 0, 1, 2 and 3 components all occur.

# Stage 3 entry · `decompose_spectrum_masked_iterative` and `interpolate_emission_line_regions`

These are the first steps of `fit_individual_rss_spectrum_or_adopt_result`. Both are ported in `src/decompose.rs`.

- **`decompose_spectrum_masked_iterative`** (default spline fit; `config=None`, `fit_func=None`):
  - line windows `|wave - c| <= nsigma*interp(c, wave, lsf, left=right=NaN)` around `tab_el['wl']*(1+z)`, combined
    with the continuum mask;
  - `_fit` sets masked and bad pixels to NaN and checks that the trend is finite;
  - `_emission_from_trend` clips negatives to the minimum positive residual;
  - the iteration schedule follows the reference;
  - the interpolated stellar continuum uses `np.interp` over the anchors.
- **`interpolate_emission_line_regions`**: windows only for centres inside the grid; scalar `np.interp` for σ_inst;
  anchors exclude bad pixels.

**Check** (`tests/extra/check_masked_decompose.py`): **65/65** on the four real frames (60 bit-exact, 5 identical
errors). One-ULP negative control detected.
- Spectra: three fibres per frame with their bad-pixel masks and per-fibre LSF, plus the fibre mean with `lsf_mean`.
- Variants: with and without a continuum mask; no `tab_el`; high z, where centres leave the grid; non-integer
  scales; `n_iter` 0 and 2; NaN input at bad pixels.
- Errors: z ≤ -1, negative nsigma, too few anchors (both functions), invalid trend.
- **Not translated yet:** `lsf=None` (the `tab_el['lsf']` column), `config['smooth_size']`, and `fit_func`.

# Stage 3 · `process_elines_spec`

`src/elines.rs` holds the port of `process_elines_spec`.

**Pieces:**
- `peak_finder` with `dmin=2`;
- `running_std_spec` in pixel mode, with `ddof=1` NumPy `_nanvar`;
- the noise model `0.5*(2*std + eflux)` smoothed by the spline `median_fit_spectrum`;
- peak significance and catalogue matching within the velocity tolerance;
- the Gaussian `eline` model (c = 299792, `(2*3.1416)**0.5` via libm `pow`, glibc `exp`) accumulated in peak order;
- optional `interpolate_emission_line_regions`;
- verbose logging, including `peak_finder`'s `print_verbose`.

**Check** (`tests/extra/check_process_elines.py`): **37/37** (36 bit-exact including the stdout, 1 identical error).
- Input: the reference masked-decomposition `eline_residual` of the fibre mean and three fibres per frame, on the
  four real frames.
- Settings: production (2, 1, 15, 150) with verbose output, `interpolate_stellar=True`, a loose setting
  (1, 0, 5, 600), and the width < 2 error.
- 0 to 44 lines matched per case.
