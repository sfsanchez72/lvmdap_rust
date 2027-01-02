# Known numerical differences

## D1 · Blended velocity uncertainty depends on the Jacobian

| Item | Value |
|---|---|
| Fixture | `tests/check_reference.py`, signed blend at 5000 Å (amplitude 20) and 5002 Å (amplitude −3), σ = 0.9 Å, noise 0.1 with `default_rng(42)`, 30 MC draws with seed 216 |
| Quantity | `e_velocity_kms` (shared by both components) |
| Reference | `flux_elines_tools._fit_emission_components_mc`, SciPy `least_squares` with its default 2-point Jacobian |
| Rust | Projected damped Gauss–Newton with an analytic Jacobian (`src/catalogue.rs`) |
| Test bounds | Initial target 1e-4 km/s, current fixture bound 0.001 km/s (prints `KNOWN DIFFERENCE`) |

| Run | vs 2-point Jacobian | vs 3-point Jacobian |
|---|---:|---:|
| Codex handoff (development machine) | 6.2866635e-4 km/s | 7.76e-7 km/s |
| Replication, 20 Dec 2026 (this workstation) | 2.2016215e-4 km/s | 1.0263e-6 km/s |
| the reference host baseline, 20 Dec 2026 (i7-14700, affinity 0–1, OpenBLAS 0.3.30 from the SciPy wheel) | 2.20162149e-4 km/s | 1.02634315e-6 km/s |

The node A run matches the development host at every printed digit, with the same versions (Rust 1.100.1, Python 3.12.16,
NumPy 2.3.5, SciPy 1.17.0). So the earlier "machine dependence" is so far only between the Codex
development machine and these two hosts. Disposition unchanged: open. Evidence is in
`runs/A-8d55494/0.1.0-63e61fa/baseline/node-a/attempt-1/verify.log` (local, untracked).

Both runs used Rust 1.100.1, Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Linux x86-64.

**Diagnosis so far.** The 3-point Jacobian closes the gap to about 1e-6 km/s, which points to derivative
sensitivity rather than solver convergence. The exact 2-point value differs between machines with identical
package versions. The SciPy 2-point reference itself looks machine-dependent at this level (BLAS or CPU
rounding), which also matters for the cross-host tests.

**Disposition.** Open. Next: save the converged parameters, residual, both Jacobians, active bounds, singular
values and draws, and evaluate both Jacobians at identical parameters on both machines. Extend to weak and
negative amplitudes, fixed velocity, low S/N and bounds before promoting any change.

## D2 · Stellar grid σ* from the quadratic parameterization

**Disposition.** Resolved (2026-12-23, commit fef7efb). The owner's condition is met: Rust now uses the same
algorithm as Python 2.1.6, the quadratic solved on physical axes with the same operations in the same order,
and agrees bit for bit.

- **Original difference.** The 0.1.0 code in `src/stellar.rs`, which `lvmdap-stellar` grid mode used, did not
  replicate Python 2.1.6. It refined the minimum with closed-form sums on a dimensionless [-1, 0, 1]² grid and
  solved the shape fits with nalgebra. Python fits `np.linalg.lstsq` on physical axes, tests `np.linalg.det`,
  then calls `np.linalg.solve` and `np.linalg.inv`. Largest σ* difference: about 8.10e-6 km/s in the handoff
  run and 6.14e-6 km/s in the replication (two-pass case; interior case 2.28e-6 km/s). Rust matched the
  normalized Python quadratic to 1e-11.
- **Cause.** Classified (A): a numerical difference in the Rust port, not a limitation of the Python method.
  The first quantity to differ was the minimum χ² (0 to 1.2e-11, from the nalgebra shape fits). The quadratic
  then gave σ* -1.5e-7 to -1.08e-5 km/s and e_σ* up to 1.3e-10 on seven diagnostic cases.
- **Fix.** `src/stellar_grid.rs` is the line-by-line port. Shape fits use dgemm/dgemv/ddot and dpbsv. The
  refinement uses dgelsd for lstsq (rcond = eps × 9, row-major design as `np.c_`), dgetrf for det
  (sign·exp(logdet)), and dgesv for solve and inv, so every operation matches NumPy. Commit fef7efb switches
  `lvmdap-stellar` grid and grid2 to it and removes the old grid code from `src/stellar.rs`; nothing else used it.
- **Evidence.** All checks were bit-exact, with the pinned OpenBLAS and `OPENBLAS_NUM_THREADS=1`:
  - Seven D2 cases (σ* 5 to 155 km/s, S/N variants; six interior, one at the grid edge) through
    `lvmdap-stellar`. At every stage the χ² grid, argmin, lstsq coefficients, Hessian, det test, solve, step
    test, branch, σ* and e_σ* were identical.
  - `tests/check_stellar.py` grid and grid2, now asserted bit-exact. The 1e-4 km/s bound is kept, and the
    dimensionless-quadratic comparison is retired.
  - `tests/extra/check_stellar_grid_parts.py`: 7,766,292 values, including `_quadratic_2d` on 6,832 cells.
  - `tests/extra/check_stellar_grid_fit.py`: 56 calls, 24 of them two-pass, 1,087 values.
  - Both replays use the binned SFrames and now fail when nothing is compared.
  - `verify.sh` and `check_distinct_rows.py` exit 0.
  - Logs: runs/claude-audit-2212/d2_resolution/.

## D3 · NaN sign or payload in sums that create NaN

| Item | Value |
|---|---|
| Kernel | `src/npcompat.rs::np_sum` versus `np.sum` (NumPy 2.3.5) |
| Case | A row that holds a data NaN (positive quiet NaN) and also `+inf` and `-inf`. The block sums `inf + -inf` to the x86 default NaN, which is negative. |
| Observation | NumPy returns the left operand's NaN (`fff8…`, negative). Rust returns the positive NaN (`7ff8…`). LLVM may commute `fadd`, and Rust does not specify NaN payload or sign. |
| Scope | 2 of 74 kernel cases, one element each. Every finite result, `nanstd` and the median filter match bit for bit in all cases, including NaN-heavy and IC342 data. |

**Disposition.** Open. The value class matches (NaN). Only the NaN sign and payload bits differ. This
matters only if downstream code inspects the sign of a NaN. Exact replication would need operand-ordered
adds (inline assembly) in this kernel. The comparator reports it, and it is not hidden.

## D4 · Tie order of NumPy's unstable argsort in `cluster_emission_lines`

| Item | Value |
|---|---|
| Function | `cluster_emission_lines` (`dap_tools.py:9526`), `np.argsort(wl)` with the default unstable kind |
| Case | Two lines in a list share the same float32 wavelength |
| Observation | The order of equal keys depends on the NumPy sort implementation, which is chosen by CPU features at run time (the reference host: AVX2, no AVX512). The Python reference is therefore not deterministic across hosts for this input. |
| Rust | Returns an explicit error ("duplicate wavelengths: NumPy argsort tie order not replicated"). It does not pick an order. |
| Scope | The shipped `emission_lines_long_list.LVM` and `emission_lines_strong.LVM` have no duplicate wavelengths, so production runs are unaffected. |

**Disposition.** Open. `cluster_emission_lines` stays below VERIFIED until the tie order is replicated for the
production CPU or the owner decides otherwise.

**Resolved 23 Dec 2026 (Claude), via D8.** `lines.rs::cluster_emission_lines` now uses `np_argsort::np_argsort_f64`, the replicated NumPy 2.3.5 AVX2 tie order. Its input `np.asarray(tab_el['wl'], dtype=float)` is contiguous float64. `tests/extra/check_cluster_ties.py` makes 300 calls on the shipped long and strong catalogues, 200 of them with repeated float32 wavelengths. All are identical.

## D5 · `set` iteration order in `find_redshift_weights`

| Item | Value |
|---|---|
| Function | `find_redshift_weights` (`dap_tools.py:7929`): `matched_weight = sum(line_weights.get(name, 1.0) for name in matched_names)`, where `matched_names` is a Python `set` of strings |
| Observation | CPython's string hash is randomized per process (`PYTHONHASHSEED`), so the order in which the set is iterated changes from run to run. CPython 3.12 `sum()` uses Neumaier compensated summation, which makes the rounded result independent of order for these few positive table weights (0.6 to 3.0) in every case seen. That is not guaranteed in general. |
| Rust | `py_sum_floats` is CPython 3.12's float `sum()` (int start 0, then Neumaier, compensation added at the end), applied in match order. The names are distinct, because the assignment is one-to-one, so the members are the same as the set's. |
| Evidence | `tests/extra/pilot_redshift.sh`: 22/22 cases match bit for bit, including `matched_weight` for every solution. Each case ran in a fresh Python process with a random hash seed. |
| Scope | It would only matter if two orders rounded differently and the difference then changed the solution ranking. The Python reference itself would then not be reproducible from run to run. |

**Disposition.** Open, kept for record. Exact replication of a per-process random order is impossible. `find_redshift_weights`
can be VERIFIED on the evidence above, with this note attached.

## D6 · Peak distance filter tie order (`scipy.signal.find_peaks`, `distance=2`)

| Item | Value |
|---|---|
| Function | `estimate_integrated_redshift` fallback: `find_peaks(smooth_z, height=…, prominence=…, distance=2)` |
| Observation | `_select_by_peak_distance` orders peaks with the unstable `np.argsort(heights)`. Peaks are removed only when they lie closer than `distance`. Local maxima from `_local_maxima_1d` are always at least 2 samples apart, so with `distance=2` nothing is ever removed and the order has no effect. |
| Rust | Implements the general algorithm with a stable sort. It is exact for the only value the reference uses (`distance=2`). |

**Disposition.** Closed for the reference call (proved no-op). Reopen if another caller passes `distance > 2`.

## D7 · Tie order of NumPy's unstable argsort in `list_eml_compare`

| Item | Value |
|---|---|
| Function | `list_eml_compare` (`tools.py:3408`): five default-kind `np.argsort`/`np.sort` calls (peaks, reference list, distance rows along axis 1, sorted-distance columns along axis 0, final list) |
| Case | Duplicate or NaN values in any of those arrays, for example a line listed twice in the reference file, two peaks at the same wavelength, or two reference lines equidistant from a peak |
| Rust | `redshift::list_eml_compare` returns an explicit error ("... NumPy argsort tie order not replicated") before printing anything. It does not pick an order. Otherwise it is bit-identical, including the reference's crossed associations (e.g. EML 3728.82 matched to peak 3726.21). |
| Evidence | `tests/extra/check_list_eml_compare.py`: 126 calls on real peaks against the shipped LVM long, strong and sky lists. 108 calls are identical (values, names, stdout); 18 refusals are confirmed to have real ties. |
| Scope | The shipped LVM lists have no duplicate wavelengths. Equidistant ties need exact float equality. |

**Disposition.** Resolved by D8 (23 Dec): `list_eml_compare` uses the replicated argsort. 168 calls are identical, 46 of them with ties.
`detect_create_ConfigEmissionModel` reaches it only through its crossmatch branch. Its only caller is `_cmdline/sim_spec_rsp.py`, and it stays below VERIFIED for the same reason.
Also, `create_ConfigEmissionModel` requires the four guess lists to have equal lengths. Python would silently truncate through `zip` when the wavelength, sigma or v0 list is longer than the flux list; no caller does this.

## spectra::round_up_to_odd for negative inputs (22 Dec 2026, Claude)
`(n.ceil() as usize) | 1` saturates negatives to 1, whereas Python gives the odd integer
(e.g. -2 → -1). Only `median_box_py` (src/seg_tools.rs) is exposed to arbitrary box sizes and it
reimplements the Python rule (negative boxes → empty result, as Python's empty `range`).
Production callers pass `int(1.5*sigma_mean) >= 3`. `std_m` on a Python *list* of length 1
raises ZeroDivisionError; the Rust (ndarray semantics) returns NaN/inf — no production caller.

## pyFIT3D.common.io FITS helpers (src/pyfits.rs, 22 Dec 2026, Claude)

The astropy 7.2 behaviour is replicated for what LVM-DAP writes: primary/IMAGE HDUs with BITPIX
8/16/32/64/-32/-64 and no scaling, card images kept verbatim until modified, astropy's type-sensitive
`Card.value` change detection, `Header.set/append/insert/_relativeinsert` placement (including trailing
blank cards) and `update_header`. These are deliberately refused with `FitsError::Unsupported`
instead of approximated: BZERO/BSCALE/BLANK-scaled data (astropy rescales to float or uint), modified
long-string (CONTINUE) or HIERARCH cards, complex values, and table HDUs as data. astropy accepts
some non-standard/truncated files with `silentfix`; here a malformed header is an error
(`get_data_from_fits_py` maps truncation to the reference "not a valid FITS file." path).

## kin_rss_elines_main / fit_elines_main input dtypes (22 Dec 2026, Claude)

The Rust RSS drivers and `fit_elines_main` take float64 spectra, errors and guide maps. The
legacy `dap_*` command scripts can pass float32 error spectra read from FITS, and
`kin_*_elines` read guide maps with `get_data_from_fits` (often float32). With a float32 guide
value, `guide_vel` computes `vel ± half_range` in float32. These float32 paths are not
replicated yet and must not be routed through the float64 API without a dedicated port.
- Evidence (22 Dec 2026): `fit_elines_main` on real Halpha spectra with float32 flux/eflux differs
  from the same values widened to float64 in 12/12 cases (RND/LM/BOTH, given/synthesised errors;
  max |Δ| up to 3e-2 in parameters). So float32 callers (`kin_cube_elines`/`kin_rss_elines` reading
  FITS, float32 guide maps) need a dedicated float32-aware fitter path. `dap_tools.fit_emission_line_system`
  casts to float64 and is unaffected.

## spectra.rs convolution/dust helpers are not exact (22 Dec 2026, Claude)
`spectra::{convolve_sigma, shift_convolve, smooth_ratio, cardelli_extlaw, calzetti_extlaw, spec_apply_dust}` come
from the 0.1.0 import. They use Horner polynomials, `powi`, a direct `iter().sum()` kernel normalisation, a
clamped direct convolution and `powf(10, ...)` per pixel. They are approximations, not replications.
The exact ports are in `src/pyfit3d_stats.rs`, replayed bit-for-bit by `tests/extra/check_pyfit3d_stats.py`. They
reproduce `np.convolve` through `_pyarray_correlate` (sequential `small_correlate` sums for kernels ≤ 11, otherwise
`0.0 + cblas_ddot`), SciPy `interp1d._call_linear`, `np.clip(-0.0) = +0.0`, the `pow` used for array `**3`, and Python's
argument evaluation order in `shift_convolve`. New pyFIT3D ports must use `pyfit3d_stats`. The old helpers remain only for
their existing (non-pyFIT3D) callers.

## D8 · Uninitialised ratio in `fit_WLS_invmat(smooth_cont=True)` without `nl_ratio_smooth_dw`

| Item | Value |
|---|---|
| Function | `StPopSynt.fit_WLS_invmat` (`stellar.py:1467`), `smooth_cont` branch: `ratio = np.divide(msk_flux, msk_model_now, where=msk_model_now != 0)` has no `out=` argument |
| Case | `nl_ratio_smooth_dw` unset (or 0) and at least one masked model pixel equal to 0. NumPy then leaves those ratio entries uninitialised, and they flow into `smooth_ratio` and change the smoothed model and `chi_sq`. |
| Rust | `synthesis::StellarSynthesis::fit_wls_with` returns an explicit `Unsupported("D8: ...")` error for that input. It does not invent values. With `nl_ratio_smooth_dw` set, which is the production path (`dap_core` passes `stellar_ratio_smooth_dw`, 5 Å in `lvm-dap_SN5_general_2.1.6.yaml`), the uninitialised entries are masked by `usable`. That path is fully defined and replicated. |
| Evidence | `tests/extra/check_synthesis_kin.py`: 14 cases on real fibres, both branches, 0 refusals (the RSP models are strictly positive there). `tests/extra/check_sigma_profile_error.py` covers the error estimate. |
| Scope | Reachable only with zero-valued template models inside the fitted window, or with an all-zero coefficient vector. |

**Disposition.** Open. `fit_WLS_invmat` stays below VERIFIED for this branch until the owner decides.

### D8 (cont.) · Other `np.divide(..., where=...)` calls without `out=`

The same NumPy behaviour appears in the gas and single-SSP steps. Rust refuses each input that would read
uninitialised memory with an explicit `Unsupported("D8: ...")` error:

| Function | Uninitialised entries when | Rust |
|---|---|---|
| `StPopSynt._subtract_continuum` (`np.divide(res, model, where=model > 0)`) | any model pixel ≤ 0 or NaN | ratio 1 (owner decision of 25 Dec extended on 31 Dec 2026; see the end of the file) |
| `StPopSynt._rescale` (`np.divide(..., where=model_joint != 0)`) | any joint-model pixel == 0 | refused |
| `StellarSynthesis.rsp_single_fit` (four normalisations, `where=norm != 0`) | normalisation-window mean or median == 0 | refused |
| `StellarSynthesis.get_ratio` / `SPS_subtract_continuum` (`where=model > 0`) | any model pixel ≤ 0 | refused when the ratio is used. The driver discards both `get_ratio` results in the below-cut branch, so those calls only need their errors replicated: Rust computes them with NaN in place of the undefined entries. |

`gas_fit_no_rsp`'s `np.divide(..., where=y_ratio != 0)` is always passed through `np.where(y_ratio > 0, ratio, x)`,
so its undefined entries are never selected, and Rust replicates it exactly.

Evidence (real fibres, 0 refusals):
- `tests/extra/check_synthesis_sfh.py`: 8 cases, 1,139,575 values;
- `tests/extra/check_synthesis_below_cut.py`: 10 cases, 1,741,228 values, all through `SPS_subtract_continuum`.

### StellarSynthesis output methods (preserved imperfections, no differences)

The Rust ports replicate these inconsistencies in the reference exactly:

| Method | Imperfection | Rust |
|---|---|---|
| `output_return` | mass = M/L × med_flux × **3600**; `log_ML = log10(M/L / 3600)` | replicated |
| `output` | mass and log_ML use **3500** (the same factor as `resume_results`) | replicated |
| `output` / `output_return` | the chi-square denominator uses `len(sel_wl)` (the full spectrum length), not the number of selected pixels as in `resume_results` | replicated |
| `output` / `output_return` | read the deprecated `msk_eflux` key (the same array as `msk_sigma_flux`) and the stored `res_joint` | replicated |
| `output` (path form) | `write_header` is ignored; the header is written only when the file does not exist | replicated |
| `output_coeffs_MC_return` | with one model Python returns a 1-D row (no `vstack`) | Rust returns one row; the replay compares `np.atleast_2d` |
| `output` / `output_return` before `_MC_averages` | AttributeError on `teff_min` | Rust returns an error |

`output` with plotting enabled is refused (D8, as for the other plotting branches).

### dap_core.fit_masked_residual_continuum (22 Dec 2026)
Ported for both methods. The Legendre branch (`Legendre.fit(...).convert()`, including NumPy's series
arithmetic inside `convert`) was added the same day and is bit-identical (tests/extra/check_legendre.py).
Remaining explicit `Unsupported` errors, not approximations: `spline_s > 0` (UnivariateSpline smoothing) and
`min_points_bin = 0` (nanmedian of an empty bin); `return_nodes=True` is not exposed (never used in the reference); no production call uses any of these.
- decompose_spectrum(_masked_iterative): `config=` (smooth_size override) and `fit_func=` are not exposed; no production call passes them (22 Dec 2026).

### linked_line_fitter (22 Dec 2026)
`_flux_mapping` and `fit_linked_lines` are ported (src/linked_lines.rs; tests/extra/check_linked_lines.py,
check_einsum_ikklil.py, check_lsq_trf.py for `x_scale='jac'`/`max_nfev`). Scope limits, all explicit:
- `flux_lower_nsigma` (BVLS bounded amplitudes via `flux_lower_bound.bounded_coefficients`): ported 23 Dec 2026
  (Claude), including the ratio-adjusted lower amplitudes, `fbound` flags and the conditional covariance on the
  F-ordered `x[variable][:, free]` selections (strided einsum); replayed in check_linked_lines.py (88 bounded
  fits, all fbound codes). Superseded entry: it previously returned `LinkedError::Unsupported`.
- Line indices, group labels and dict keys are integers (as at every call site); Python would accept other
  hashables. `IndexError('Invalid line index ...')` prints the integer (Python prints `np.int64(i)` for NumPy keys).
- `np.einsum('ik,kl,il->i')` reproduces NumPy 2.3.5's nditer summation order for unit column strides (all
  call sites); `np.errstate(over/invalid='raise')` is replicated per ufunc from operands/results and, for the
  BLAS matmul, from the FPU status flags.

## flux_elines_tools (22 Dec 2026)

`src/flux_elines.rs` ports `_np_column_names`, `_gaussian_kinematic_error`, `momana_spec_wave_corrected`,
`_fit_emission_components_mc`, `flux_elines_RSS_EW_tab` and `flux_elines_RSS_EW_cl` (plot=0). Bit-exact on real LVM
fibres (tests/extra/check_flux_elines.py), including the number of RNG draws consumed. Documented limits:

- `random_state=None` without a run seed draws from operating-system entropy (`default_rng(None)`); the port
  returns `Unsupported` at the first draw that would need it (calls that return before drawing match exactly).
  Run-seeded calls pass the generator/seed resolved by `resolve_random_seed` (already verified).
- `np.argsort` tie order for repeated catalogue wavelengths is not replicated (policy D7, owner decision open);
  the port refuses at the first valid fibre. No shipped catalogue contains repeated (float32) wavelengths.
- The tab metadata is returned as the NAME/WAVE/UNIT cards (insertion order) appended to the copied header,
  not an astropy Header object; `plot=1` of `_cl` (interactive figure) is refused.
- `np.std(axis=0)` and the column means use sequential row accumulation as NumPy's axis-0 reduction does; the
  first-row initialisation versus `0.0 +` can differ only in the sign of an exact zero.

## Legacy line moments: momana_spec_wave(_250427), flux_elines_cube_EW, flux_elines_RSS_EW(_tab/_cl_250427) (22 Dec 2026)

`src/flux_elines_legacy.rs`, bit-exact on real fibres (tests/extra/check_flux_elines_legacy.py), including the
global legacy `np.random` draw count, the in-place modification of the input arrays and the error messages. The
reference imperfections are reproduced deliberately (stale `w`/`e_val` after the first loop, fibre-0 A_corr window,
wrapping negative slice ends, `astype(int)` -> INT64_MIN, `tmp_oline` NameError in `flux_elines_RSS_EW`,
`end_i_0 = nw - 4` clipping). Not reproduced: console prints and matplotlib figures (`plot=1` refused where the
reference would draw). Header results are returned as the assigned (keyword, value) cards; astropy's `Card.value`
getter right-strips string values under `strip_header_whitespace` (default), the raw assigned value is returned.
Scalar `x**2` on NumPy float64 is evaluated with glibc `pow` as `npy_pow` does. `str(np.float32)` follows NumPy
2.3.5 (positional only for 1e-4 <= |x| < 1e6, established empirically). Catalogue files: Python `str.split`
separators \x1c-\x1f, `float()` literals with underscores and non-UTF-8 files are refused (`Unsupported`).

## flux_lower_bound / lsq_linear(method='bvls') (22 Dec 2026)

- `src/flux_lower_bound.rs` replicates SciPy 1.17 `lsq_linear(method='bvls')` (lsq_linear.py + bvls.py) including
  `np.linalg.lstsq` rcond (-1 initial, None inside BVLS), NumPy `np.dot` shape-class dispatch, first-occurrence
  argmax/argmin and the final `nit = iteration + 1` semantics. Verbose printing (verbose>0) is not reproduced; the DAP
  always calls with verbose=0. Only dense ndarray designs are supported (sparse/LinearOperator raise in SciPy for bvls).
- Coverage note: termination status 2 (relative cost change < tol) was never reached on the real-spectrum replay
  (statuses 0, 1, 3 and validation errors were); its code path is a direct transcription.

## dap_core.reconstruct_pm_from_strong (22 Dec 2026)

- `src/pm_reconstruct.rs`. The int8 `fbound_*_pm` columns are held as the table's integer column type (values
  -1..2 identical; dtype width not modelled by `MTable`).
- Refused (Unsupported) instead of replicated: `table[name] = scalar` onto an existing
  non-float64 column (astropy would cast in place); float writes into integer/text columns.
- KeyError/IndexError/OverflowError messages follow astropy/NumPy/CPython (`'name'`, `index 0 is out of bounds for
  axis 0 with size 0`, `(34, 'Numerical result out of range')`).

## two_component table helpers (22 Dec 2026)

- `_copy_primary_best`: NumPy truncates text assigned into a narrower `<U` column; `MTable` does not record the
  itemsize, so an assignment that could truncate (longer than every existing value) is refused (Unsupported).
  Masked sources into unmasked targets and other casts outside float/int/bool/text pairs are refused as well.
- `blank_row`: a masked `id`/`fiberid` entry is refused. `lock_halpha_only`: rows of different length refused.
- `_store`: `fbound` int8 columns are held as the table's integer type.

## np.median signed zero (22 Dec 2026)

- `npcompat::np_median` now replicates NumPy's mean of the middle element(s) starting from +0.0
  (`np.median([-0.0])` and `np.median([-0.0, -0.0])` are +0.0). Earlier it returned -0.0 for such inputs. Found while
  auditing the DeepSeek `clean_map` candidate (rejected for the same defect); only signed-zero results change.

## DeepSeek candidates audited 22 Dec 2026 (capacity dispatch)

- Accepted, integrated as byte-identical blobs and replayed on real data (check_deepseek_batch1.py, check_blend_groups.py):
  `gas_width.blend_groups`, `strong_priority.np_group_seed` (0/1 integers for the boolean mask),
  `gaia_stars.chord`, `stellar_grid._knots`, `step3_refine.joint_pixels`.
- Contracts: `_knots` assumes finite `x`/`dw`; Python raises ValueError/OverflowError from `int(np.ceil(...))`,
  while the port saturates. `joint_pixels` panics where Python raises ValueError for empty `ends`.
  `blend_groups` ties follow the open decision D7.
- Rejected: `clean_map` (signed-zero median; Claude port a470dd4). `_kinematics`: its interp lacks NumPy's
  exact-hit and NaN-retry branches. `detect_lines`: `(x*100).round()/100` differs from Python `round(x, 2)` for some
  3-decimal halfway inputs, e.g. 4614.495 (Python 4614.49, candidate 4614.5). The audit note's example 4685.685
  was wrong (both give 4685.69); the defect itself is confirmed.

## fit_rss_pm_clusters, invalid_line_fit, emission_line_data_issue (22 Dec 2026)

- `pm_clusters::invalid_line_fit` replaces the pre-exact `gas::invalid_line_fit` (kept for its existing callers).
  It adds the `background` subtraction (`np.nan_to_num`), the per-line or broadcast `sigma_cap`, Python's
  `sum()` of profiles (elementwise, from integer 0), the pairwise `np.sum` and the builtin `max` tolerance.
- `fit_rss_pm_clusters` is replicated for plot=False and verbose=False. Not reproduced: the unconditional
  "invalid fit" stdout line and the verbose prints.
- Refusals (Unsupported): scalar assignment into an existing non-float64 table column, ragged FIT3D parameter
  rows, and SciPy-path refusals. FIT3D exceptions are re-raised exactly where Python re-raises them (engine
  'fit3d' without recovery).
- Replays: check_rss_pm_clusters.py (120 calls, all engines including the "Both" spelling, recovery, the
  bootstrap table, empirical errors, the argparse error) and check_line_validity.py (480 + 480 calls).

## smooth_spec_clip_cube, proceed_loop and other 22 Dec ports (Claude)

- `pyFIT3D tools.smooth_spec_clip_cube` (`recipe_ports::smooth_spec_clip_cube`) reproduces three pinned quirks:
  - `[:, wavepix_min:wavepix_max]` slices the spatial y axis of the (nw, ny) slice, with the bounds clamped against nw;
  - `finite.any()` skips slices whose finite values are all zero;
  - `sigma` is unused.

  SciPy `median_filter(size=(w, 1), mode='wrap')` is replicated for w = 1 (copy) and w >= 3 (NI_RankFilter with
  NI_Select over the periodic window). w = 2 dispatches to SciPy's separable maximum filter and returns Err. That
  path is unused (the only caller, gas_cube_extractor, passes 75). Only float64 cubes are covered.
- `dap_tools.redshift_to_velocity`: for a Python `float` z, `(1+z)**2` raises OverflowError when the result
  overflows. A NumPy float64 returns inf instead. Both variants are provided: `redshift_to_velocity_pyfloat` and
  `redshift_to_velocity_opt`.
- `_cmdline/cube_gen.fiber_footprints`: np.mgrid raises ValueError for a fibre whose clipped window is inverted
  (stop < start). The Rust candidate returns None for the whole call, because the caller consumes the generator
  with list().
- Float64 `np.exp`, `np.sin`, `np.cos` and `np.arcsin` equal libm on this build. The NumPy SIMD paths are
  AVX512F-only, and the CPU has AVX2 only (checked on 3M samples). Ports call the Rust std (libm) functions.
- Small `np.dot` / `np.linalg.norm` (spatial_gas_seed.guess_halpha_flux), measured on this NumPy 2.3.5/OpenBLAS
  build over 100k random pairs: n = 2 gives `(0.0 + a0*b0) + a1*b1` with no FMA (two -0.0 products sum to +0.0),
  and n = 1 gives the bare product (sign kept). The port encodes exactly this rule (`small_dot`).

### Claude cont. 11 (22 Dec 2026, 21:50-22:05 UTC): small helper ports
- `cmapCLC`/`cmaps_CLC` `get_continuous_cmap`, `vel_cmap`, `vel_map`, `vel_map_CLC` are still PENDING. They build matplotlib
  `LinearSegmentedColormap` objects, and matplotlib is not installed in the validation environment, so they cannot be
  replayed yet. `hex_to_rgb`/`rgb_to_dec` are ported (Python `int(s, 16)` literal rules, character slicing).
- `pointing_type.number` and `bin_frame._exposure_number` reproduce CPython's Unicode handling: Nd digits map to ASCII in
  `float()`, `\d` matches any Nd digit, and `float()` does not strip U+001C-U+001F although `str.strip()` does. The
  table is Unicode 15.0 (CPython 3.12) and must be regenerated if the reference interpreter changes.
- `clean_nan`/`create_mask_map` (src/fit3d_file_tools.rs) write plain FITS only: a `.gz` output path returns Err
  because the Rust FITS layer has no gzip writer (astropy would gzip). Integer images keep NumPy's scalar conversion:
  ValueError for NaN and OverflowError for out-of-range badval, even when no pixel is NaN.
- `med2df` / `npcompat::median_filter_2d`: SciPy 1.17 `NI_InitFilterOffsets` (mode 'reflect') maps an offset that is
  a multiple of -2*len below -2*len to index -1. That is an out-of-bounds read whose value is undefined, so it cannot
  be replicated. It happens exactly when `size // 2 >= 4 * n` on an axis with n > 1. A random-permutation sweep
  (n <= 6, sizes <= 33) found that all 1,298 divergences from a periodic-reflect model fall in that domain. The Rust
  port returns Err there. Two-element footprints (SciPy's maximum_filter1d path) also return Err.
- `read_img_header` (src/fit3d_file_tools.rs): long-string values on CONTINUE cards are joined as astropy 7.2 does.
  Each subcard is matched lazily with `_strg_comment_RE`, rstripped, and one trailing `&` dropped. The pieces are
  joined without unescaping, then `'joined' / comments` is re-parsed with `''` -> `'` applied once and rstripped.
  Verified on the real FMODORIG cards and crafted quote/ampersand cases. A first card whose value alone is unparsable
  (e.g. `'x' y&'`) is still rejected by `pyfits::Header` when the file is read.
- `get_Ha`: when an H-alpha or continuum box falls outside the cube, Python leaves that plane of `np.ndarray((3, ny,
  nx))` uninitialised and then uses it. Those values are undefined memory, so the Rust port returns Err for such
  redshifts.
- NumPy reduction order after fancy indexing (`make_line`): `r1[:, iis]` is an F-ordered copy. With nfib > 1,
  `np.sum(..., axis=1)` adds the columns sequentially from +0.0 rather than pairwise per row; a single fibre is
  C-contiguous too and gets the pairwise sum. The batch-7 recipe note initially said pairwise for all rows, which is
  why every local model and DeepSeek failed it. The note is corrected and the task was ported directly.
- `joint_spatial_settings` (node B candidate): Python `int(neighbors)` / `int(iterations)` are unbounded, while the Rust
  contract returns i64 (`as i64` saturates). Values >= 2**63 are outside any configuration and outside the replay grid.
  Below that the results are bit-exact (2**53 is included in the grid).
- `np.median` NaN propagation (`gaia_limits`): NumPy returns the NaN element itself (`_median_nancheck`), so the sign
  and payload are kept (`inf - inf` gives -NaN 0xfff8…). The port returns the last NaN in input order. That is exact
  whenever the NaNs share a bit pattern; with mixed payloads, which NaN NumPy's partition leaves last is not modelled.
  `np.median([])` is the run-time 0/0 default NaN 0xfff8… (negative), which the port reproduces.
- `get_SN_rss` / `get_SN_cube`: `scipy.ndimage.median_filter` over a window containing NaN is not modelled. SciPy
  1.17's 1-D path (`_rank_filter_1d`) gives a heap-order-dependent result there; the port returns Err. Real LVM
  SFrames have no NaN in the S/N windows (checked: 0 of 4 x 109 x 183 pixels), and for finite data every SciPy branch
  gives the same order statistic. The fancy-indexed RSS block is F-ordered, so `np.ma` mean/std over axis 1 sum
  sequentially (pairwise for one spectrum).
- LLVM NaN-sign folding (`vel_eline`): rustc/LLVM may rewrite `(-a) + b` as `b - a`. IEEE leaves NaN signs
  unspecified, so this changes the NaN that NumPy propagates (-NaN in Python, +NaN after folding). Where the NaN sign
  is observable, the negated values are wrapped in `std::hint::black_box`.

## stellar_grid exact port (Claude, 23 Dec 2026)

- `src/stellar_grid.rs` replaces, for exact replication, the approximate nalgebra code imported with port 0.1.0
  (`stellar.rs::fit_stellar_kinematics_grid` / `grid_two_pass`). That older code solves the shape fits with
  nalgebra and is not bit-compatible, so callers should use `stellar_grid::fit_stellar_kinematics_grid`.
  The old grid code was removed from `stellar.rs` in fef7efb (D2).
- NumPy and SciPy linear algebra is reproduced by issuing the same OpenBLAS/LAPACK calls, not by reimplementing it:
  - `matmul`: dgemm, dgemv or ddot;
  - `solveh_banded`: dpbsv;
  - `lstsq`: dgelsd;
  - `det`: dgetrf, then sign*exp(logdet);
  - `solve` and `inv`: dgesv.
  Bit-exactness therefore holds for the pinned OpenBLAS builds, single-threaded (OPENBLAS_NUM_THREADS=1).

## gaia_photometry (Claude, 23 Dec 2026)

- `src/gaia_photometry.rs` contract notes:
  - `load_rsp` reads plain FITS only; the Rust FITS layer has no gzip reader (astropy also reads `.fits.gz`).
  - `predict_pairs` takes the `gs.values` columns as `StarColumns` and omits the arguments the reference never
    reads (`errors`, `continuum`).
  - The unused `response_on_lvm` interpolation is skipped; it has no observable effect.
- Layout-dependent order: `passbands()` returns a transposed view, so `synthetic_bands` sums F-ordered weights column
  by column and calls dgemv RowMajor/Trans with lda 2. Both are replicated, and the replay is bit-exact on real data.

## lvmdap.stellar_nnls (Claude, aaf6e1f)

- `scipy.optimize.nnls` is the SciPy 1.17 `__nnls.c` (in `_slsqplib`) translated line by line, calling SciPy's LP64
  OpenBLAS `ddot/dnrm2/dlarfgp/dlarf/dlartgp` through FFI; bit-exact only against that pinned library, single-threaded.
- `load_templates` keeps no module-level `_TEMPLATES` cache: each call rereads the file. Results are identical unless
  the file changes during a run. Scaled (BZERO/BSCALE) template images are refused instead of being rescaled.
- `_Fitter.broadened(sigma, z)` takes no `z` (unused in Python); `lsf_obs`, `bad` are not stored (unused by methods).
- Replay: tests/extra/check_stellar_nnls.py, 596,932 values bit-exact (runs/claude-audit-2212/stellar_nnls.log).

## lvmdap.step3_refine linear / windows (Claude)

- `windows`: `cKDTree.query_pairs(chord(40))` is reproduced as the brute-force set of pairs whose ckdtree
  `sqeuclidean_distance_double` is `<= r*r` (eps = 0). ckdtree can also accept a whole node pair when its rectangle
  maximum distance is below the bound; the two rules can differ only for pairs within rounding of exactly 40
  arcsec. Pair order does not reach any output (only |v[a]-v[b]| percentiles and counts).
- `args` is the explicit `WindowArgs` (vwin None for 'auto'); the record keeps NumPy/Python types as fields.
- Replay: tests/extra/check_step3_linear_windows.py, 43,164 values bit-exact (runs/claude-audit-2212/step3_linear_windows.log).

## lvmdap.step3_refine forced_fit / _forced_catalog / _fit_fixed (Claude)

- `forced_fit` runs the fibres in order (the `fiber_workers=1` path of `fiber_results`); the multiprocessing pool
  returns the same per-fibre results in fibre order, so the outputs are the same for any worker count.
- `cKDTree(xyz[spatial]).query(xyz[ok], k=[1..k])` is brute force over the ckdtree squared distance, sorted
  ascending (ties by index), then `sqrt`. Only a tie exactly at the k-th distance could select a different
  neighbour; the neighbour order never reaches the outputs (medians).
- Inputs: `pt['second']` as a bool slice, the catalogue as its `id`/`wl` columns; the astropy Table is returned as
  `ForcedOut` columns with the `line_keys` names, `pt['forced_status']` is `ForcedOut.status`, and warnings are
  returned as strings.
- Not replayed: the "Degenerate forced-secondary null scale" warning (needs a MAD of exactly 0 over >= 100 null
  samples); the code path is a direct translation.
- Replays: tests/extra/check_step3_fit_fixed.py (6,336 values) and check_step3_forced.py (18,963,746 values),
  bit-exact.

## step3_refine.refine / store_measurement / store_refinement_errors / spectrum_columns (Claude, 23 Dec 2026)

Ported in `src/step3_refine.rs` on `strong_priority::MTable`; replayed bit-exactly on real LVM fibres
(tests/extra/check_step3_refine.py, 466,444 values: every refined flag -1/0/1/2, joint_fit and overlapping_pair
paths, analytic errors, calibration, invalid calibration). Caveats, all refused or recorded rather than silent:
- Column dtypes created by `refine` (`fbound_*` int8, `rbound_*` int16) are held as `MData::I64`; the values are
  exact but the on-disk dtype must be restored by the FITS writer from the column-name convention.
- `table[backup][row] = table[name][row]` from a masked element is refused (`Unsupported`): astropy would write the
  fill value into the plain `_seq` column. The LVM measurement tables replayed are unmasked.
- `print_progress_bar` text is returned in `RefineOut.progress` instead of printed.
- Errors are returned as `"<PythonClass>: message"` strings; refine catches FloatingPointError/LinAlgError from
  joint_fit only when flux_lower_nsigma is set, as in Python.
- `status_hdu`: only the signed-column encoding (`(int16(x)+128).astype(uint8)`, TZERO=-128) is ported as
  `status_columns`; the BinTableHDU construction stays PENDING until the table writer is ported.

## pek_tools.fit_pek_rss (Claude, 23 Dec 2026)

Ported in `src/pek_tools.rs`; real-fibre replay tests/extra/check_fit_pek_rss.py (8-fibre batches on four frames,
eight option sets incl. catalogue LSF, restarts, fixed velocities, nsigma, caps, two workers, verbose, errors):
2,485,527 values bit-exact (table, model, printed text). Notes:
- `fiber_workers > 1` runs the fibres in-process in order. Each fibre fit is independent of the others, so the
  table and model equal the fork-pool result; the printed text replicates the parallel path (progress bars only,
  worker stdout discarded as `_fit_worker` redirects it to /dev/null).
- `np.dot(residual, residual)` goes through the linked `scipy_cblas_ddot64_` (`DOUBLE_dot`), and NumPy-scalar /
  Python-float squares through glibc `pow`, as in the reference.
- `fbound_*_pek` (int8) is held as `MData::I64`; the writer must restore the dtype.
- Repeated catalogue wavelengths are refused by `_clusters`/argsort (tie order, existing D7 caveat).

## table_accumulator.TableAccumulator / astropy vstack (Claude, 23 Dec 2026)

- `vstack_outer` reproduces astropy 7.2 `vstack(join_type='outer')` on `MTable`. Because MTable holds int8/int16 columns
  as int64, two dtype effects cannot be reproduced: (i) numpy promotes int16+float32 to float32, while the port gives
  float64 (values identical, dtype differs); (ii) the TableMergeError text names such a column 'int16', where the port
  says 'int64'. The replay keeps int16 away from float32 and out of conflict sequences.
- Masked rows of a column missing from a table hold the masked constant's data, as in astropy: 0, False, or the
  text "0.0" cut to the column's character width. The width is the longest stored string, because MTable does
  not record the declared numpy U width (which can be wider).
- Table/column metadata (meta, unit, description) is not held by MTable, so `metadata_conflicts` has no effect.
  A non-integer `batch_size` is not representable (the Rust argument is i64).

## two_component.run_two_component (Claude, 23 Dec 2026)

- `fiber_workers > 1` (with at least two fibres): the forked pool is reproduced by fitting the fibres in order and
  discarding their printed text (workers write to /dev/null). This equals Python only when every fibre owns its random
  stream (`fiber_np` with a run seed, through `fiber_random_state`). Otherwise the Python result depends on the worker
  scheduling (forked copies of the legacy RandomState and run-seed counter), so the port refuses the call (Unsupported).
  `max_workers < 1` raises the ProcessPoolExecutor ValueError.
- `memory_diagnostics` reports: with profiling enabled, `after_secondary_fiber_{i+1}` and the `component_loop` pool
  PSS line are printed over the Rust buffers (owner option (a), 25 Dec 2026; see the memory_diagnostics wiring
  section). The `elapsed` timers are not reproduced.
- `dst[key][i] = src[key][0]` into the primary tables follows numpy casting. Cases MTable cannot decide are refused:
  a masked element into an unmasked column, a non-finite value into an integer column, text possibly wider than an
  existing column's itemsize, and text/number mixes.
- `copy_primary_best`: `best_method_*_best` columns are always 'U3' in the pinned `select_best_emission_lines`, so
  values are stored truncated to 3 characters (numpy behaviour), instead of being refused as a possible truncation.
- `create_best_emission_model`: the per-line scratch buffer now starts at -0.0 (the IEEE additive identity), so it
  holds the bare `eline(...)` value. A negative-flux line whose Gaussian underflows then adds -0.0, and the
  float32 row keeps -0.0 as in numpy. Found by the run_two_component replay; the dap_models and
  subtract_component replays are unchanged.

## two_component.mw_lsr_outside (Claude, 23 Dec 2026)

- The astropy 7.2 ICRS -> LSRK radial-velocity transform is reproduced operation by operation
  (`lsrk_radial_velocity`): Longitude wrapping, erfa s2p/c2s/pdp, the unit-vector differential carried in
  kpc mas / (rad yr), and the hard-coded LSRK offset. The unit scales are astropy's floats, written as constants:
  deg->rad 0.017453292519943295, km/s->kpc mas/(rad yr) 0.2109495265696987 and its inverse 4.740470463533348.
  The velocities are bit-exact against astropy, including at the poles and the RA 0/360 edges.
- The header is passed as numeric (keyword, value) cards. Non-numeric cards are not representable. The
  Latitude ValueError text omits astropy's "got ..." Quantity rendering.

## fiber_parallel.worker_count (Claude, 23 Dec 2026)

- `str(value).isdecimal()` accepts Unicode Nd digits. Non-ASCII text is refused (Unsupported) rather than
  classified without the Unicode table; values beyond int64 are refused. The SLURM_CPUS_PER_TASK value is passed
  by the caller. The case is configuration parsing only, with no observational data involved.

## step3_refine.status_hdu (Claude, 23 Dec 2026)

- Built on `fits_table::bintable_hdu`. The serialized HDU is byte-identical to astropy's. Float status values must
  be finite and within int16 (numpy's out-of-range float->int16 cast is undefined), and text/vector status columns
  are refused.

## memory_diagnostics.enabled / every (Claude, 23 Dec 2026)

- These are the import-time settings, taken from the passed environment values. `int()` whitespace follows CPython
  (ASCII C-locale spaces plus non-ASCII Unicode spaces); non-ASCII digits and values beyond int64 are refused.
- The /proc and Python-object reports (`_status_kib`, `_uss_kib`, `_cgroup_mib`, `_nbytes`, `_desc`,
  `_table_bytes`, `_report_table_objects`, `report`) describe the Python process and remain unported diagnostics.
  (Superseded on 23 Dec: `_status_kib`, `_uss_kib` and `_cgroup_mib` are now ported, and `_desc` was accepted from batch 14. See below.)

## yaml_edit.split_path (Claude, 23 Dec 2026)

- The path regex is matched by hand with identical semantics. List indices beyond int64 are refused (Python ints
  are unbounded).

## set_dap_redshift.gas_region_prior (Claude, 23 Dec 2026)

- The YAML rules are passed already converted (`float()` / `str()`). Missing keys and non-numeric YAML values
  (KeyError / ValueError in Python) are not representable in the typed Rust arguments.

## pointing_type.in_table (Claude, 23 Dec 2026)

- astropy's `SkyCoord.separation` is reproduced through Longitude wrapping, degree differences, and the deg->rad /
  rad->deg scales; it is bit-exact. A short CSV row (DictReader gives None for is_lv, raising AttributeError in
  Python) is not representable. `in_services` (SIMBAD/NED queries) and `classify`/`main` (file locking, network,
  CSV rewrite) remain unported.

## bin_frame.hexdist / assign (Claude, 23 Dec 2026)

- `np.linalg.solve(basis, qr.T)` is one OpenBLAS dgesv call with all fibres as right-hand sides, as in NumPy.
  A non-integer radius (ValueError in Python) is not representable.
- Validated on the real lattices of three unbinned lvmSFrames (exposures 3595, 4289, 4297; SLITMAP read only,
  from the owner's analysis directories) and synthetic 24-ring lattices. The binned handoff frames are refused by
  `axial` itself. `axial` needs cKDTree (not yet ported).

## spatial_gas_seed.integrated_seed_weights (Claude, 23 Dec 2026)

- `flux >= sn_cut * error` follows NumPy 2 scalar promotion (float32 when the error column is float32); tested at
  the exact threshold. Only float32/float64 flux columns are supported (others refused).
- No real DAP integrated best table is available locally, so the tables are synthetic one-row tables over the
  real catalogues read with read_tab_EL.

## dap_tools.sort_table_by_id (Claude, 23 Dec 2026)

- `Table.sort` uses NumPy's default argsort, which is unstable here (SIMD dispatch; it differed from a stable sort
  in 984 of 1000 tied random arrays). The Rust port returns the unique order when the kept `__order__` values are
  distinct and refuses ties as Unsupported. All callers (dap variants) sort per-fibre tables by the
  pointing-table ids, which are unique per fibre, so ties don't arise there. Python also leaves an `__order__`
  column on the input table; the Rust port returns a permutation and has no input table to modify.

## dap_tools.Table_mean_rows (Claude, 23 Dec 2026)

- `np.nanmean` follows NumPy's `_replace_nan` + `np.sum` + `_divide_by_count` (float32: float32(float64 / count)).
  Integer columns use `np.mean`'s float64 accumulator within one 8192-element ufunc buffer; longer integer columns,
  masked columns and empty tables are refused. The all-NaN RuntimeWarning is not reproduced (the value is NaN).

## bin_frame.axial (Claude, 23 Dec 2026)

- `cKDTree(xy).query(xy, k=2)[0][:, 1]` is computed by brute force with scipy's 2-D squared-distance expression
  ((0 + dx*dx) + dy*dy, then sqrt). Exact k-nearest distances don't depend on the tree layout. All distances
  were compared bit for bit with cKDTree on 29 position sets (5 unbinned real frames: 3503, 3595, 4289, 4297,
  5020; rotated/scaled copies). Neighbour indices (tie-dependent) are not produced. This is not a general
  cKDTree port.
- `xy.mean(0)` is the sequential axis-0 sum; `np.median` mean-of-two follows np.mean; `np.mod` is npy_divmod.
  An empty neighbour ring reproduces NumPy's zero-size minimum ValueError text.

## bin_frame.aperture_layout (Claude, 23 Dec 2026)

- SLITMAP columns are passed as float64 slices when present. The ValueError text of the reused
  `square_coordinates` port (which returns None) is reconstructed in Python's check order. A radius of 0 reaches
  `assign`'s ValueError on the hexagonal path; on the square path NumPy's floor_divide by zero (0 with a warning)
  is reproduced. Square grids are synthetic: no real SLITMAP with X/Y columns is available.

## bin_frame.bin_sframe (Claude, 23 Dec 2026)

- End-to-end port that writes the same `lvmSFrame-bin-<expnum>.fits`. The headers follow astropy's ImageHDU and
  PrimaryHDU construction: template cards with standard comments, `Header._strip` of the source, then
  update_header's NAXISn and `update_extend`'s EXTEND. SLITMAP text columns keep their source width
  (new `OutCol::TextW`). Sums follow NumPy's axis-0 float32 reductions: identity 0, then row by row; Python float
  factors are cast to float32 under NEP 50; LSF divides in float64, and `nanmean` gives float32(float64 / count).
- Validated byte for byte on 7 written files: real frames 3595 (radii 1-3), 4297, 4289, 3503 and 5020, read
  only. The radius-0 error and the binned frames' layout error match too.
- Refused as Unsupported: non-float32 FLUX/IVAR/LSF/SKY, non-uint8 MASK, scaled (BZERO/BSCALE/BLANK) images,
  scaled or vector SLITMAP columns, and non-int64 fiberid/fibstatus.

## production_products: stamp_product, compact_model_derived, product_parameter_tables (Claude, 23 Dec 2026)

- `product_parameter_tables` keeps Python dict semantics: a repeated output key keeps its first position and
  takes the last table. astropy's `table[[]]`, when there are no identifiers and no compact measurements, is a
  zero-row selection of all columns; this is reproduced. Chunk numbers beyond int64 are refused.
- `compact_model_derived` works on planes of one dtype (float32 or float64); a missing plane gives
  `list.index`'s ValueError text.
- The parameter tables are synthetic: no real DAP output is available locally. Their columns are named from
  the real emission-line catalogue and their values come from real spectra.
- `combined_secondary_best` reuses the verified `vstack_outer`; MTable stores integers as int64, so the kind-'u'
  fill (0) path and declared U widths wider than the stored strings are not represented. Masked
  forced_status/second columns are refused.
- `model_product_hdus` returns the PRIMARY/ERROR/MASK HDUs as `HDUList.writeto` serializes them. Headers follow
  astropy's construction (template cards, `Header._strip`, NAXISn, EXTEND from update_extend, EXTNAME). The
  NAME/CONTENT deletion loop reproduces the KeyError for a repeated keyword. NAMEi values must be strings;
  non-float MODEL data and scaled headers are refused. Headers are synthetic (from a real frame's primary
  header); data are real spectra.
- `dap_product_hdus` takes the HDUs as stored in a FITS file (header, raw data) and returns the written HDUs.
  Rebuilt tables follow `BinTableHDU.from_columns(..., header=copy)`: template cards, stripped header,
  `_clear_table_keywords`, then column keywords re-added in KEYWORD_NAMES order without comments. Raw cells are
  copied and logical cells normalized to T/F. Pass-through HDUs are written verbatim. Scaled (TSCAL/TZERO) and
  heap columns are refused. Python also stamps the caller's primary header in place; the Rust port returns a
  stamped copy. FITS string values are compared without their trailing blank padding, as astropy does.
- `output_precision.cast_output_table` and `write_dap_tables` (src/output_precision.rs) work on HDUs as stored
  in a FITS file. Rebuilt tables reuse the dap_product_hdus `from_columns` header path; float64 cells are cast
  with `as f32`, the same IEEE round-to-nearest as numpy. TFORM is matched on the stored text (case-sensitive,
  `\d*D`) as in Python. `write_dap_tables` writes the HDUs as given, with no added primary.
- `cube_io._make_parameter_hdu` (`make_parameter_hdu`): tables are MTable values, with column units passed
  separately as `str(unit)` strings. Spaxel coordinates outside the map are refused; Python would wrap negative
  indices or raise IndexError, but its only caller validates coordinates first. COEFFS `rsp`/`id_fib` values
  are cast to int like `np.asarray(..., dtype=int)`, and non-finite values are refused. Duplicate pixels keep
  the last value, as numpy fancy assignment does.
- `pyFIT3D tools.indices_spec` and `get_index` (src/fit3d_indices.rs) are ported for plot=0. The unused
  `median_filter(res__w, size=int(3*FWHM/cdelt))` result is dropped, but its `int()` error for cdelt 0/NaN is
  kept. Noise draws come from the global legacy RandomState, passed explicitly. NumPy negative-index wrapping
  in the band sums is reproduced (for example, a grid starting at 4000 A wraps the D4000 blue band); positive
  overruns give NumPy's IndexError text. flux/res lengths that differ from wave are refused instead of
  broadcast.
- `pyFIT3D tools.index_seg_cube`: Python allocates the output cube with `np.empty`, so pixels with segment
  label < 1 hold uninitialized memory. The replay found nonzero leftover values in 20 of 48 such cells. Rust
  writes 0 there. This is the only nondeterministic part: headers, labelled pixels and the full-label output
  are byte-identical. An empty indices file is refused; Python returns empty arrays and fails only when a
  label >= 1 is present. `read_indices_file` parses tokens with Python `float()` semantics and gives the same
  ValueError text.
- `pyfits::array_to_fits` with a dict header: a commentary key (COMMENT/HISTORY) now appends a card, as
  astropy `Header.set` does through `header[k] = (v, None)`. Before, Rust returned Unsupported.
- `pyFIT3D tools.radial_profile` (src/fit3d_radial.rs) is ported for plain arrays. MaskedArray input is not
  representable in the Rust API. With no selected pixel Python returns `np.empty` memory; Rust returns NaN.
  `np.digitize` is reproduced for monotonic bins without NaN.
- `tools.radial_sum_cube_e` keeps the reference's in-place `cube *= 1 - mask`, its Python slice wrap for
  `nw < 100`, and its mixed indexing (radii by scan order, spectra by y-flipped index).
- `tools.get_slice`: the pinned NumPy 2.x has no `np.int`, so the reference raises AttributeError before it
  reads the file. The port returns the same error text.
- `src/gzip_read.rs` (infrastructure): a pure-Rust RFC 1951/1952 reader. Like astropy's `gzip.GzipFile`
  path, `read_hdus_raw` now decompresses files that start with the gzip magic bytes. It handles multiple
  members, zero padding, CRC/ISIZE checks and Python's error texts. Writing gzip is still unsupported: Python
  output carries an mtime, so its bytes are not reproducible in any case.
- `tools.get_CS_slice` (src/fit3d_seg_files.rs): float32 maps compute `ix * Ha` in float32 (NEP 50). The
  reference's off-by-one `zip` pairing (IDs 1..ns-1 with entries 0..ns-2) is kept, as is the savetxt
  fmt-shape error for a single-label segmentation (the empty file is still created). Integer flux maps are
  refused: NumPy's small-integer overflow rules are not reproduced. NaN segmentations are refused.
- `tools.imarith` and `csv_to_map_seg` (src/fit3d_seg_files.rs) handle float32/float64 images. imarith also
  takes int32/int64 segmentations for csv_to_map_seg (values cast float64 -> int32 with x86 semantics).
  Integer imarith images and operands are refused; so are operand arrays with a different shape, since NumPy
  broadcasting is not reproduced. The `genfromtxt` subset matches NumPy on comments, blank lines,
  invalid/empty fields (NaN), squeeze and the column-count error. The "Reading input files" print is not
  reproduced.
- pyFIT3D cube readers `read_SSP`, `read_ELINES`, `read_SFH`, `read_flux_elines`, `read_indices`
  (src/fit3d_cube_readers.rs): Python dicts are ordered vectors that keep the position of overwritten keys.
  `read_flux_elines` wavelength keys follow NumPy's float -> str promotion when the lines file supplies text.
  `read_SFH` keeps its literal `'UNITS_{i}'` lookup (always 'fraction') and its character-set `strip` calls.
  Its `eval` is limited to signed float literals; any other expression is refused. The "missing wavelength
  information." print is not reproduced (None is returned).
- `tools.correct_vel_map_cube_rot` (src/fit3d_cube_tools.rs) reproduces scipy 1.17
  `interp1d(..., fill_value='extrapolate')` `_call_linear`: stable sort, clipped searchsorted, float32
  y-differences for float32 cubes. Float32 velocity maps evaluate `1 + (v - v_final)/c` in float32. The
  per-pixel '.' progress prints are not reproduced; the dimension check returns "SystemExit".
- `tools.read_coeffs_CS` includes a `np.loadtxt(usecols, unpack)` subset with NumPy 2.3's bad-float and
  short-row error texts. Empty files are refused.
- `tools.spec_extract_cube` / `spec_extract_diffuse` (src/fit3d_cube_tools.rs) reproduce:
  - the label-0 wrap into the last RSS row;
  - `.replace('fits', ...)` on whole path strings;
  - the IndexError for a single region;
  - the UnboundLocalError (after the `.pt.txt` header line) for an all-zero segmentation;
  - the `SystemExit` dimension check;
  - the stray `test.int.fits` and `seg.<name>` outputs;
  - float32 statistics with weak Python scalars.
  Flux maps whose shape differs from the segmentation are refused (NumPy would broadcast or raise). Prints
  are not reproduced.
- `array_to_fits` to a `.gz` name now writes gzip like astropy, but with stored (uncompressed) deflate blocks.
  Python's zlib output carries the current mtime and is not reproducible; the decompressed FITS bytes are
  identical.
- `tools.map_auto_ssp_AGE_MET_rnd_seg` / `map_auto_ssp_rnd_seg` (src/fit3d_cube_tools.rs) reproduce:
  - the `coeffs_` prefix on the whole path;
  - the comma `loadtxt` (one-row tables give the scalar-index IndexError);
  - `met_lumI` computed but never written;
  - pairwise `coeff_mass.sum(axis=0)`;
  - the elines parser (comment skipping inside the for-loop, eval of tokens, KeyError 'eline', unpack
    errors on blank lines);
  - `int(n_models / ns)`;
  - the files written in reference order, with AGE/MET/CRVAL1 keywords.
  `eval` supports numeric literals and bare names (NameError) only. Prints are not reproduced.
- `tools.sum_mass_age` / `pack_results_name` / `pack_NAME` (src/fit3d_cube_tools.rs) reproduce:
  - the first-row-per-ID coefficient filter;
  - the structured loadtxt of pack files (object fields keep whitespace and NumPy's error texts);
  - missing listed maps failing as the reference does (get_data_from_fits returns the file name);
  - the stdout summary and pack CSV text;
  - the COMMENT card placement.
  Refused explicitly:
  - float32 flux maps (the accumulators would be float32);
  - shape-mismatched maps (NumPy broadcasting);
  - float maps cast into integer cubes;
  - single-row pack files;
  - header strings needing CONTINUE cards or new HIERARCH keys (e.g. DESC longer than 68 characters).
- `pyfits::Header::set` now handles commentary keywords like astropy `_update`: insertion after the last card
  of the same keyword, otherwise `append(bottom=True)`. Only for string values up to 72 characters without
  before/after; other cases remain Unsupported.

## D8 · NumPy argsort tie order replicated for this host (resolves the D4/D7 blocker)

| Item | Value |
|---|---|
| Finding | NumPy 2.3.5 on the reference host (AVX2, no AVX-512) runs default-kind `np.argsort` for float64 through Intel x86-simd-sort (commit 6a7a01da, bundled by NumPy 2.3.5) `avx2_argsort(arr, arg, n, hasnan=true)`, not through NumPy's scalar introsort. Even n=4 differs from the stable order. |
| Rust | `src/np_argsort.rs` emulates the AVX2 kernel lane by lane: NaN arrays go to libstdc++ `std::sort` with the NaN-last comparator; sorted inputs keep the identity; otherwise a sampled pivot (3rd of 4), the 4x-unrolled compress-store partition, 4-lane bitonic key/index networks for ranges ≤256, and a `std::sort` fallback at depth 2·log2(n). libstdc++ introsort/heap/insertion sort are transcribed. |
| Evidence | `tests/extra/check_np_argsort.py`: 401 arrays (ties, NaN, ±0, ±inf, sorted/descending/all-equal, network and unroll boundaries, depth fallback taken 8 times, real pixel-distance grids and LVM fluxes). All permutations are identical to `np.argsort`. |
| Scope | Matches the reference on AVX2 hosts without AVX-512 running NumPy 2.3.5. On AVX-512 hosts (or without AVX2) NumPy itself uses different code and gives a different tie order, so the Python reference is host-dependent there too. |

## dap_clean_st_mw.galaxy_mask (Claude, 23 Dec 2026)
`src/clean_st_mw.rs::galaxy_mask` builds on the verified `multicomp::matched_line_grid`.
- `np.ma` row mean and std are replicated as filled-zero pairwise sums divided by the unmasked count, with the same `danom*danom` order. Rows that are fully masked give NaN.
- `int(half_width/5)` truncates. An empty velocity grid reproduces NumPy's `argmax` ValueError, and the first maximum is taken.
- A residual/band shape mismatch (a numpy.ma MaskError in Python) is refused as Unsupported.
- `tests/extra/check_galaxy_mask.py` makes 20 calls on 4 real SFrame frames × 24 fibres. Flags and velocities are identical, covering 350 Hα and 10 continuum-only detections plus the error path.
- No discrepancy.

## pyFIT3D tools.gen_rebin / gen_frac_radius (Claude, 23 Dec 2026; were BLOCKED after 3 local-worker failures)
`src/fit3d_rebin.rs` replicates the pinned library code paths.
- **`np.histogram` (NumPy 2.3.5, array-bins path):**
  - Errors:
    - The weight-shape check comes first, then the monotonic-bins check.
  - Processing in blocks of 65,536 values:
    - Without weights: a NaN-last sort of each block plus `_search_sorted_inclusive`, which uses a left search for every edge except the last, and a right search for the last.
    - With weights: the default float64 `np.argsort` (`np_argsort_f64`, D8 tie order), a sequential `cumsum` prefixed with zero, and `cum_n += cw[idx]`.
  - Output: `np.diff`.
- **`gen_rebin`:** divides only the bins with N > 0.
- **`gen_frac_radius`:**
  - Pre-histogram steps and errors:
    - `np.max(r)` propagates NaN.
    - `np.arange(0, r_max, 1)` gives ValueErrors for NaN and inf.
  - Interpolation and errors:
    - `interp1d` (SciPy 1.17.0, linear, float64/int) does a mergesort argsort of x, then calls `np.interp` (the existing `npcompat::np_interp`) before its bounds check.
    - An empty x raises `_reshape_yi`'s reshape ValueError before the `minval` check.
    - Bounds messages use `str(np.float64)`.
- Float64 inputs only. Python int weights would make `/=` fail with UFuncTypeError; that path is out of contract.
- **Test:** `tests/extra/check_gen_rebin.py` makes 108 + 240 calls on 4 real frames (tied ring radii, a 120,000-value two-block case, NaN data, error paths). Outputs are bit-identical. A stable-sort mutant is detected.
- No discrepancy.


## D8 follow-up: argsort tie refusals and approximations replaced (Claude, 23 Dec 2026)
Every Rust site that refused ties or emulated a default-kind float64 `np.argsort` now calls `np_argsort_f64`. Each Python call site was checked to be default kind on contiguous float64:
| Site | Python call | Former behaviour | New tie evidence |
|---|---|---|---|
| `decompose::median_nodes` | `median_fit_spectrum` `np.argsort(w)` on `wave[finite]` | refused | `check_decompose_ties.py`: 80 calls with repeated wavelengths (the result is order-independent anyway, because only per-bin medians follow) |
| `flux_elines::flux_elines_rss_ew_tab/_cl` | `np.argsort(waves)` | refused | `check_flux_elines.py`: 12 calls with duplicated catalogue lines; RNG draw counts identical |
| `pek_tools::argsort` (`_clusters`, the PM-dependent `_clusters`, `cat_w` in the weighted fit) | `np.argsort(np.asarray(wl, float))` | refused | `check_pm_dependent_clusters.py`: 200 tie calls |
| `lines::cluster_emission_lines` | `np.argsort(wl)` | refused (D4) | `check_cluster_ties.py`: 200 tie calls |
| `gas::blend_groups` and `local_candidates::blend_groups` | `np.argsort(centers)` | stable `total_cmp` sort (wrong on ties and on the sign of NaN) | `check_blend_groups.py`: 315 tie calls |
| `redshift::find_peaks` distance step | SciPy `_select_by_peak_distance` `np.argsort(priority)` | `partial_cmp` sort, argued safe only for distance ≤ 2 | `check_find_peaks_ties.py`: 480 calls, 430 with tied heights, distances 1–25 |

Still refused: `dap_tools::sort_table_by_id`. It sorts an int64 `__order__` column, which goes through x86-simd-sort's 64-bit integer argsort, and that kernel is not replicated. Regressions: pek_helpers, fit_pek_rss, flux_elines, flux_elines_legacy, decompose_direct, elines_direct, peak_finder, measured_peaks, gas_config, list_eml_compare and np_argsort are all unchanged (log: `runs/claude-audit-2212/argsort_regressions.log`).

## pyFIT3D tools.ReadDatacubes, non-plotting members (Claude, 23 Dec 2026)
`src/fit3d_readdatacubes.rs` covers construction, `_check_files` (including the missing-SSP prints and SystemExit), the five `_read_*` wrappers, `_init_params`/`_init_distances`, `get_signal`, `get_central_spaxel`, `get_ellipse_pars` (an in-place `mask &=` when a mask is passed), `get_pixel_distance`, `get_half_radius`, `set_ellipse_pars`, `set_central_spaxel` and `radial_profile`.
- `read_flux_elines`' "missing wavelength information." print is reproduced in `stdout`.
- `get_central_spaxel` returns length-1 arrays for a unique maximum and ints when the maximum is tied. Rust stores f64 values plus an `x0_is_array` flag.
- A NaN image maximum is refused (Python's later steps fail on empty arrays).
- New finding (D9 below): `norm = image[mask].sum()` reduces a big-endian FITS array.
- `get_half_radius` on float32 maps uses `gen_frac_radius_x32`:
  - The histogram and cumsum are float32.
  - `frac*max` is float32 (NEP 50).
  - `interp1d` takes its `_call_linear` branch, not `np.interp`.
  - Bounds messages print the widened float64 repr (`np.float32.__format__`).
- The `_plot_*` and `plot_maps` members follow the open plot/GUI policy.
- **Tests:**
  - `tests/extra/check_readdatacubes.py` runs on real pyPipe3D products (NGC2916 CALIFA; NGC4030/NGC2906 MUSE, read-only) plus the missing-SSP case: 685,699 values, bit-identical.
  - `check_gen_rebin.py` now also makes 292 float32-X `gen_frac_radius` calls.
- No discrepancy.

## D9 · NumPy reductions over non-native (big-endian, FITS-read) arrays are buffered (finding, 23 Dec 2026)
`np.sum` of a big-endian array, for example a boolean-indexed slice of a FITS plane, goes through 8,192-element cast buffers. The result is `0 + pw(c1) + pw(c2) + …`, not a single pairwise sum. This was verified empirically for float32 and float64 with sizes 5,000–106,276, and it is replicated by `fit3d_readdatacubes::np_sum_swapped`. Arrays that the reference first converts (`np.asarray(x, float)`, arithmetic results) are native and unaffected.

Caution for earlier ports: any direct reduction over a raw FITS array longer than 8,192 elements must use this model. The ports checked in this session convert first, or were validated bit-exactly on long real FITS arrays.

## dap_tools header_columns_space / read_coeffs_RSP / read_elines_RSP (Claude, 23 Dec 2026)
`src/dap_tools_rsp.rs` replicates the parsing steps:
- Python text-mode reading.
- `re.split(' +')`, with Python negative indexing for `column`.
- The reversed duplicate-suffix pass.
- `str.split()` whitespace, which includes `\x1c`–`\x1f`.

It also replicates the NumPy and astropy error texts (inhomogeneous rows, 1-D indexing, axis bounds, the Table duplicate-name message, UnboundLocalError, ZeroDivisionError). Tables are returned as `MTable`. The `model` column's NumPy width (`U<longest cell>`) is representational only.

Test: `tests/extra/check_rsp_readers.py` replays the shipped real outputs (dap-4-00006109 and m_dap-4-00006109) plus 20 edge-case files. All are identical. No discrepancy.

## dap_tools fit_legendre_polynomial / list_columns (Claude, 23 Dec 2026)
- **`fit_legendre_polynomial`** composes the verified `legendre` replication: `Legendre.fit(...).convert()` evaluated on the unit domain.
- **`list_columns`** returns the printed text. It keeps the reference's padding of the last row to `len(sobj)` entries, which `zip` then truncates.
- **Test:** `tests/extra/check_dap_small.py` makes 105 fits on real SFrame spectra (including NaN y and constant x) and 55 `list_columns` variants. All are identical.
- **Test-harness note:** OpenBLAS `xerbla` writes the DLASCL warning for NaN input to C stdout. The Python process prints the same lines. The test strips exactly that trailing text from the driver's binary stream.
- No discrepancy.

## PyYAML safe_dump, _info_yaml_value, dap_info_table (Claude, 23 Dec 2026)
- **`src/pyyaml_dump.rs`** transcribes PyYAML 6.0.3 `SafeDumper` (the pure-Python emitter path that `yaml.safe_dump` uses).
  - **Representer and serializer:** implicit tuples come from the resolver.
  - **Resolver regexes:** run on a backtracking matcher that keeps Python's `$`-before-final-newline behaviour.
  - **Emitter:** the state machine with `write_indicator`/`write_indent` bookkeeping, and the plain, single-quoted and double-quoted writers with 80-column folding.
- **Reference details reproduced:**
  - `check_simple_key` counts the prepared tag (`!!str` and so on), so keys longer than 122 characters become `? ` complex keys.
  - `check_empty_document` is never true, because serializer events always carry a tag.
  - `allow_unicode=None` escapes every non-ASCII character.
- **`py_str` and `repr` of nested values:** `str.isprintable` is tabulated only for ASCII, Latin-1, Greek letters and general punctuation. Other code points return Unsupported.
- **Test:** `tests/extra/check_pyyaml_dump.py` runs 786 cases, including all 13 shipped DAP configurations. All are identical.

## PyYAML safe_load, ast.literal_eval, yaml_edit (Claude, 23 Dec 2026)
- **`src/pyyaml_load.rs`** transcribes PyYAML 6.0.3 `SafeLoader`:
  - Reader: string streams; file streams with 4096-character reads, universal newlines and the lazily fired printable check.
  - Scanner, parser and composer, including the lazy pull order that decides which error is reported first.
  - `SafeConstructor`, including deferred (generator) collection filling, merge keys and `!!value`.
  - Marks with snippets, and CPython's UTF-8 decode-error text for `%`-escapes.
  - `.nan` is CPython's runtime `-inf/inf` (0xfff8000000000000).
- **Refused (Unsupported) where Python succeeds:** `!!timestamp`/`!!binary`/`!!set`/`!!omap`/`!!pairs` objects, integers outside i64, and shared or recursive collections. A tree cannot carry object identity, which also drives PyYAML's `&id001` anchors on dump.
- **`src/py_literal_eval.rs`:** `ast.literal_eval` returns one of three outcomes:
  - the value;
  - "Python raises", which `parse_value` turns back into the string;
  - Unsupported, for complex numbers, bytes, sets, Ellipsis, `\N{...}`, r/b/f prefixes, line continuations, tuple dict keys, i64 overflow and lone surrogates.
- **`yaml_edit` functions:** `parse_value`, `set_by_path`, `edit_yaml` (output file truncated before dumping, so a RepresenterError leaves it empty) and `_parse_override_tokens`.
- **Tests:**
  - `check_pyyaml_load.py`: 2260 strings and 290 files, with 1793 identical errors.
  - `check_yaml_edit.py`: 105 `parse_value` calls, 12 token-parse calls and 172 `edit_yaml` calls on the 13 shipped configurations, with byte-identical output files.
- **Still pending:** `main`, the argparse CLI and the `lvm-dap-yaml-edit` binary. The binary still uses its serde_yaml approximation.

## Local batches 12-13 audit and gaia_live.cache_paths (Claude, 23 Dec 2026)
- **Batch-12 candidates (node A, DeepSeek):** `match_fibers`, `chan_color`, `_clean_fits_string`, `as_text`, `_text` and `_cap_cloud_refinement`.
- **Batch-13 candidates (DeepSeek):** `best_suffixes`, `component_schema`, `validate_ids` and `print_progress_bar`.
- **Integration:** all ten were reviewed against the pinned Python and integrated byte-identically in `src/local_candidates/`. They were replayed independently on real data and accepted through `local_audit`, using `check_local_batch12.py` and `check_local_batch13.py`.
- **Contract scope notes:**
  - `match_fibers` takes int64 ids, which stand for the `as_text` string ids with the same equality and hash semantics.
  - `validate_ids` covers the int64 column. The unsigned-overflow branch is outside the contract.
- **`gaia_live.cache_paths`:** every local model failed the recipe at the first case (Python float `repr`). It is ported by Claude in `src/gaia_live.rs`, with 600 independent calls identical.

## _no_traceback, initialize_dap_parameters and local batch 14 (Claude, 23 Dec 2026)
- **`_no_traceback`** (`src/cli_hooks.rs`): one port covers the 14 AST-identical definitions (dap_core and 13 `_cmdline` scripts). It prints `str(exc)` using `BaseException.__str__` rules: no args gives an empty string, one arg its `str`, several the tuple repr, and `KeyError` the repr.
  - Exception classes with their own `__str__` are refused rather than approximated: the multi-arg `OSError` family, `UnicodeError` and `SyntaxError`.
  - Replay: each module's own function called as the excepthook on 25 exception shapes, 350 calls identical.
- **`dap_core.initialize_dap_parameters`** (`src/dap_core_params.rs`): the `Namespace` is modelled as its ordered `__dict__`. Missing defaults are appended in source order, as `setattr` extends `__dict__`.
  - The `flux_scale[0] == -1 and flux_scale[1] == 1` test short-circuits and uses Python numeric equality (`True == 1`, `-1.0 == -1`). `list(flux_scale_org)` follows `list()` semantics for list, tuple, str and dict.
  - Python error texts (AttributeError, IndexError, TypeError, KeyError) are preserved. Defaults assigned before an error persist, and nothing is printed.
  - Replay: 900 namespaces from the 13 shipped configurations with perturbations, final `__dict__`, output and errors identical.
- **Batch-14 local candidates:** `derived_columns` (node A) and `_desc` (DeepSeek) were integrated byte-identically and accepted after an independent real-data replay (`check_local_batch14.py`).
  - `derived_columns` is called with int-free float columns, under the same dict-key presence semantics as the pinned code.
  - `_desc` takes the shape tuple, the formatted dtype string and `nbytes` as read from the live objects.

## memory_diagnostics /proc readers (Claude, 23 Dec 2026)
- **What is ported:** `_status_kib`, `_uss_kib` and `_cgroup_mib` (`src/memory_diagnostics.rs`). The `*_at` variants take the file locations, and the plain functions read `/proc/self/...` and `/sys/fs/cgroup`.
- **Line iteration** replays `open(path, encoding='ascii')` on a regular file:
  - CPython decodes 8192-byte chunks. The lines completed before the first chunk holding a non-ASCII byte are processed, and a pending trailing `\r` is held back. Then UnicodeDecodeError (a ValueError) ends the scan.
  - `_status_kib` keeps the entries already read. `_uss_kib` returns None. In `_cgroup_mib` the exception is not caught, so the port returns Err.
  - procfs short reads could split chunks differently. That only matters for non-ASCII bytes, which these kernel files never contain.
- **Text handling:** universal newlines, ASCII `str.strip()`/`split()` and `int()` token rules (sign and single underscores) are replayed. Integers beyond int64 are refused.
- **Cgroup roots:** `0::` paths are inserted at the front of the root list. `os.path.isfile` follows symlinks. An unparsable `memory.current` falls through to the next root. `memory.max` gives None for `max`, unreadable or unparsable values.
- **Testing:** 360 cases on captured real files and perturbations were identical (`check_memory_proc.py`).
- **Not ported (they describe the Python process):** `_nbytes` of arbitrary Python objects, `_table_bytes`, `_report_table_objects` (`sys.getsizeof`) and `report`.

## fiber_parallel /proc readers and py_textio (Claude, 23 Dec 2026)
- **What is ported:** `_pss_kib` and `_worker_pids` (`src/fiber_parallel.rs`), on a shared CPython text-I/O model (`src/py_textio.rs`). The model covers the locale encoding (UTF-8, strict), universal newlines, `str.split()` with Unicode whitespace, and `int()` tokens.
- **Line iteration** decodes `read1(8192)` chunks with the incremental UTF-8 decoder. A truncated tail is held for the next chunk, and UnicodeDecodeError positions are relative to that decoder input. `read()` decodes the whole file at once.
- **CPython quirk replayed:** a non-final input ending in 0xED plus a continuation byte 0xA0–0xBF is held for the next chunk. The surrogate check waits for the complete sequence. By contrast, 0xE0 0x80, 0xF0 0x80 and 0xF4 0x90 fail at once. This was confirmed by probes and by a deterministic sweep across offsets 8186–8193.
- **Uncaught errors:** ValueError (`int()` text with the `%.200R` repr), IndexError and UnicodeDecodeError are not caught by the Python code. The port returns them as `Err("Type: message")`. OSError gives 0 and the empty set respectively.
- **Refusals (Unsupported):**
  - non-ASCII tokens that could be Unicode decimal digits;
  - integers beyond int64.
- **Non-ASCII tokens that cannot be digits** raise Python's ValueError. These are characters in U+0080–065F, U+2000–2BFF, U+3000–303F and U+1F300–1FAFF, ranges checked to hold no Nd character in Unicode 15.
- **Printable table:** `pyyaml_dump`'s `str.isprintable` table gained the fully assigned blocks U+20A0–20C0 and U+1F600–1F64F. This only turns refusals into results, and the dump and yaml_edit replays were rerun and stay identical.
- **Testing:** 708 cases were identical (`check_fiber_proc.py`).
- **procfs reads:** these may return short chunks. That would change the chunking only for non-ASCII content, which these kernel files never hold.

## gaia_live query / parameters_query / cache_directory / cache_provenance (Claude, 23 Dec 2026)
- **ADQL builders:**
  - `{x:.10f}` uses exact decimal expansion, with NaN/inf spelled as Python does.
  - `{gmax}`/`{nmax}` go through `str()` for int, float (shortest repr) and bool (`PyNum`).
  - `CONE_COLUMNS` is the pinned `SOURCE_COLUMNS` without `has_xp_continuous`/`non_single_star`.
- **`cache_directory`:**
  - Truthiness of `gaia_cache_dir`, `PurePosixPath` normalisation, and `expanduser` with `HOME` passed explicitly (`HOME.rstrip('/') or '/'`, then the home path is parsed and the rest appended).
  - A `HOME` starting with `~` raises the RuntimeError. A truthy non-str value raises the Path TypeError.
  - `~user` forms and an unset `HOME` would need password-database lookups, so they are refused.
- **`cache_provenance`:**
  - name, a self-contained SHA-256 (FIPS 180-4) and the size, with `read_bytes` OSError texts.
  - The hash was checked against hashlib on the real SFrames and YAML files.
- **Testing:** 665 calls identical (`check_gaia_live_small.py`).

## gaia_live.exposure_geometry (Claude, 23 Dec 2026)
- **Exposure number:** `int(header.get('EXPOSURE', header.get('EXPNUM')))` covers int, bool, float (truncation, NaN/inf errors), str (`int()` rules) and missing (the TypeError text). A negative value raises the ValueError.
- **Science fibres:** finite float64 `ra`/`dec`, and `telescope` (when the column exists) read with numpy `S` semantics: trailing NULs dropped, then `str.strip().lower() == 'sci'`.
- **`BINRA`/`BINDEC`:** honoured when both are int, float or bool (bool is an int subclass) and finite.
- **Fibre-mean fallback:** the mean of the science-fibre unit vectors uses the audited `unit_vectors` candidate.
  - `np.mean(axis=0)` is a sequential row sum from the first row, then `/ n`.
  - `rad2deg` is `x*(180/π)`, and `% 360` is numpy's `divmod` remainder.
- **Returned header:** the primary header is the crate's `pyfits::Header`. It keeps the physical CONTINUE cards of long strings, where astropy shows one logical card, and the test compares logical keywords.
- **Refusals:** non-float64 coordinate columns and non-ASCII strings are refused.
- **Testing:** 84 files (4 real SFrames, real-fibre pointings; 80 derived variants) identical (`check_exposure_geometry.py`).

## gaia_live.write_header and pyfits ASCII error texts (Claude, 23 Dec 2026)
- **`write_header`:** `header[card] = info[key]` in `HEADER_KEYS` order, on the crate's pyfits model of astropy cards.
  - Non-finite Python floats (np.float64 included) are written as `'NaN'`. None gives an undefined value, and np.bool_/np.int64 map as astropy does.
  - A missing key raises KeyError after the earlier cards are written.
  - Container values (astropy "Illegal value") are refused.
- **pyfits:** the `Card` value and comment setters now raise astropy's full non-printable ValueError text, including `{value!r} contains characters not representable in ASCII or non-printable characters.`
  - Before this change they stopped after "...printable ASCII characters".
  - The pyfits-dependent header/product replays were rerun and stay byte-identical: fits_table, make_parameter_hdu, dap_product_hdus and model_product_hdus.
- **Testing:** 96 writes on the four real SFrame primary headers (CONTINUE cards included), `Header.tostring()` byte-identical (`check_gaia_write_header.py`).

## LVMview_DAP_model channel_group / chan_color / spectrum_style; model _text (Claude, 23 Dec 2026)
- **Colour and style helpers:** these are the model viewer's versions, with the two-component palette and residual overrides.
  - The index uses Python's non-negative `%`.
  - `spectrum_style` returns the ordered dict: `update` replaces in place and appends new keys. `i == -1` raises ZeroDivisionError.
  - 31820 calls over every string constant of the module, unknown names, i = -25..60 and both modes were identical (`check_view_dap_model_style.py`).
- **`LVMview_DAP_model._text`** is AST-identical to `LVMview_DAP_cube._text` (an accepted local candidate). It is replayed from its own module in `check_local_batch12.py`.

## gaia_stars.values (Claude, 23 Dec 2026)
- **Behaviour:** `np.ma.asarray(table[col], dtype=float).filled(nan)` for present numeric columns, and NaN for absent ones. Masked elements become NaN, bool gives 0/1, integers use NumPy's round-to-nearest cast (checked beyond 2**53), and float32 is widened exactly.
- **Not modelled:** string columns, which Python would parse with `float()`.
- **Testing:** 2688 calls on the real SLITMAP columns identical (`check_gaia_values.py`).

## Local batch 15 and gaia_stars.cloud_members (Claude, 23 Dec 2026)
- **`_line_key` (DeepSeek):** integrated byte-identically. The independent replay covered 660 keys from the real PM_ELINES rows, the shipped emission-line lists and edge variants (`check_local_batch15.py`).
- **`cloud_members` (node A) rejected:** the candidate converted degrees as `x * PI / 180.0` (and `x * PI / 180.0 / 2.0` in `chord`).
  - NumPy's `deg2rad` is `x * (PI/180)`, and the two differ in the last bit for about 29% of inputs (checked).
  - The categorical output hid the difference on the recipe cases, but the operation order is not the pinned one.
- **Replacement:** Claude's port (`src/gaia_stars.rs`) keeps NumPy's order. It was replayed on 17588 stars, including positions within a few ulp of the 12°/6° cloud boundaries, and was identical (`check_gaia_cloud_members.py`).
- **Batch 16, `PDF_get` (DeepSeek):** accepted and integrated byte-identically. The return value is `np.average(data, weights=COEFF, axis=0)`.
  - The weight sum is NumPy's pairwise sum, since the `(nz,1,1)` weights coalesce into a contiguous vector.
  - The numerator is sequential over z, and pairwise when `ny*nx == 1`.
  - A weight-length mismatch or a zero sum gives None.
  - Independent replay: 160 calls with real `ImageHDU` float32 cubes, the real COEFFS table and long weights, identical (`check_local_batch16.py`).
  - The unused plotting arguments and the discarded unweighted average have no effect.

## dap_core.create_dap_info_hdu, astropy string rstrip, PM-dependent _table_value (Claude, 23 Dec 2026)
- **`create_dap_info_hdu(args, extra)`** (`src/dap_core_params.rs`) builds `{**vars(args), **(extra or {})}`.
  - An equal key in `extra` replaces the existing value in place; Python dict semantics keep the first key object, including for 1 == 1.0 == True.
  - The `dap_info_table` rows become three `dtype=str` columns with NumPy `U` widths (at least 1), written as `nA`.
  - Non-ASCII text raises astropy's `UnicodeEncodeError` message for the first failing value in column order.
  - Replay: 600 namespaces from the 13 shipped configurations, compared on written INFO bytes or exception text, identical (`check_dap_info_hdu.py`).
- **Shared fix to `fits_table` text cells:** every BinTableHDU string write in astropy runs `fits.util._rstrip_inplace` (from `_scale_back_strings`).
  - From the last character down to index 1, a space becomes NUL while all later bytes are NUL. Index 0 is never touched, so `'   '` is written as `' '`. Tabs and other whitespace are kept.
  - The Rust writer padded with NULs but kept trailing spaces. No earlier replay had a value with trailing spaces; the INFO table's `'  a b  '` exposed it.
  - Now replicated for `Text` and `TextW`. All dependent replays were rerun and are byte-identical: fits_table, make_parameter_hdu, dap/model_product_hdus, status_hdu, output_precision_cast, exposure_number, hex_assign, aperture_layout, axial, batch-8 audits and bin_sframe (`runs/claude-audit-2212/regression_rstrip.log`).
  - The batch-8 `limits` replay cannot link because that candidate was never accepted, which was already the case before this change.
- **`pek_tools_PM_dependent._table_value`:** this copy inlines `_measurement_column`, with AST-identical lookup code, and moves `tab[key]` inside the try. On astropy Tables that access never raises the caught exceptions, so the existing `pek_tools::table_value` is the port.
  - Local batch 17: node B and node C failed its digit-leading-suffix cases, so the task was blocked.
  - Replay: the full check_pek_helpers real-measurement sweep with the PM copy substituted (5640 values), plus 240 adversarial name sets (832 values and 128 ValueErrors), identical (`check_pek_pm_table_value.py`).
- **`gaia_live.normalize` / `empty_rows`** (`src/gaia_live.rs`): the input columns are modelled as numeric `pyfits::Column`, NumPy `S` bytes or `U` text, each with an optional MaskedColumn mask.
  - Column names are lowered with astropy's sequential `rename_columns`, so the first collision raises `KeyError: 'Column x already exists'`. Missing columns are reported sorted. `validate_ids` checks kind and mask, then positive/unique (the batch-13 candidate).
  - The flag columns become `S41`/`S16` through `filled('')`: truncated, trailing NULs dropped, non-ASCII text giving `UnicodeEncodeError`. A masked numeric flag column gives NumPy's fill-value `TypeError`.
  - `has_xp_continuous`: an `S`/`U` value is ASCII-decoded, cut to `U8`, lowered and compared with `true`/`1`/`t`. A numeric value is nonzero → True (NaN is True, masked is False).
  - Other columns go through `gaia_stars.values`.
  - Replay: 170 Gaia-like tables at real SLITMAP positions, 123 normalised and 47 error paths, plus `empty_rows`, identical (`check_gaia_normalize.py`).
  - Refused as Unsupported: non-ASCII column names, `float()` of text numeric columns, and the float-repr cast of plain numeric flag columns. None of these occur in Gaia TAP/ECSV output.
- **`gaia_live.status_table`** is `step3_refine.status_hdu(table, name, extra_signed=FLAGS)` with `FLAGS = ('gaia_star', 'gaia_star_scat', 'gaia_fg_dominated')` and the default name 'PT'. The pinned function's import is satisfied with the pinned `status_hdu`.
  - Replay: 32 GAIA_FIBER-shaped real-fibre tables with int8/int16/int64, masked and wrap-around flags, absent flag columns and both names. Written bytes identical (`check_gaia_status_table.py`).
- **`gaia_live.retry`:** `socket.setdefaulttimeout` becomes a thread-local default timeout that the Rust TAP client will read. It is set for the duration and restored afterwards, including on failure.
  - Up to three attempts, sleeping 1 s then 2 s; the third error propagates. The sleep is injectable through `retry_with` for the replay.
  - Replay: 30 call patterns, identical results, call counts, sleeps and timeouts seen and restored.
- **`gaia_live.atomic_write`:** the temporary name is `.{uuid4().hex}.{name}`. The uuid4 is generated from /dev/urandom with the version/variant bits set; the random value cannot be replayed, but the name pattern is checked.
  - `os.replace` follows; the temporary file is unlinked if it still exists, and the error propagates.
  - Replay: four writer outcomes (success, failure before writing, failure after a partial write, replace failure), identical (`check_gaia_retry_atomic.py`).
- **`magellanic_star_cleaning.fiber_adjacency`** (`src/magellanic.rs`) finds the science fibres (chararray comparison ignores trailing NUL/whitespace), using `xpmm`/`ypmm` or else the unit vectors of `ra`/`dec` or `fib_ra`/`fib_dec`.
  - cKDTree k=2 distances are computed by brute force with scipy's `sqeuclidean` order `((0+d0²)+d1²)[+d2²]`; exact k-NN distances do not depend on the tree layout.
  - The pitch is the `np.median`; the ball query keeps squared distance `<= r*r` with `r = pitch*(1+√3)/2`. Ball membership could differ from scipy only for a point whose distance rounds to exactly r, which hex lattices (neighbours at 1, √3 pitches; threshold 1.366) never produce.
  - Replay: the 4 real binned SFrames, the real unbinned SFrame 3595 (read-only) and 40 written variants covering every branch and error. 8199 neighbourhoods identical (`check_magellanic_adjacency.py`).
- **`_provenance.source_git_sha` / `dap_git_sha`** (`src/provenance.rs`) take `SOURCE_ROOT` as an argument, and the optional `lvmdap._build_info.DAP_GIT_SHA` is passed in, since a Rust build has no wheel module.
  - Git runs as a subprocess with stderr discarded. Any failure (OSError or nonzero exit) gives None; the sha is Python-stripped and gets `-dirty` when porcelain status prints anything.
  - Replay: 8 real git states (including the read-only reference checkout) × with/without build info, identical (`check_provenance.py`).
- **`_cmdline/info_yaml.main` (`lvm-dap-info-yaml`)** (`src/info_yaml.rs`) replicates argparse 3.12.16 for this parser:
  - help text, abbreviations `--h`…`--help`, and the required/unrecognized errors (extras in encounter order, surplus positionals included);
  - `-h=X` and `--help=X` give "ignored explicit argument", while `-hX…` combined flags show help (3.12.16 sends the unknown rest to extras);
  - `--` makes the rest positional; negative-number and space-containing tokens are positional.
  - **INFO and REPLAY:** INFO/REPLAY membership, the astropy 7.2 long-string REPLAY value (CONTINUE cards, the shared `long_string_value`), CPython's non-strict `a2b_base64` (non-alphabet characters skipped, early stop after complete padding, its two `binascii.Error` messages), strict UTF-8 decode, and the write with errno exceptions.
  - The binary now uses this port instead of the original import's CFITSIO approximation, which had different usage and error text.
  - An uncaught exception is printed as its `Type: message` line with exit 1; Python prints a traceback.
  - Replay: 52 argument vectors on 23 real or DAP-like files (REPLAY from every shipped configuration, gzip, corrupt base64, non-UTF-8, missing INFO, missing paths), identical in exit/exception, stdout, stderr and written bytes (`check_info_yaml_main.py`). verify.sh's binary INFO-replay checks pass.
- **`src/py_argparse.rs`:** Python 3.12.16 `_parse_known_args`, transcribed from the environment's argparse source, for parsers with single positionals and zero-argument options:
  - the 'O'/'A'/'-' pattern;
  - `consume_positionals` with `(-*A-*)` matches; the first `--` is removed only when a positional match absorbs it, otherwise it stays in the extras, e.g. `in out --create-missing -- --k v` → extras `['--', '--k', 'v']`;
  - `consume_optional`: ambiguity at consumption time, explicit-argument errors, combined short flags with unknown tails sent to extras while queued help still runs;
  - abbreviations and negative-number/space positionals.
  - The help/usage texts are those of an 80-column terminal; argparse wraps by `COLUMNS`.
  - `info_yaml.main` now uses it. Its earlier token model gave `unrecognized arguments: x y` for `a b x -- y`, where argparse reports `x -- y`; this was caught by the new cases.
- **`yaml_edit.main` and `additional_tools._yaml_edit`** (the `lvm-dap-yaml-edit` entry point):
  - `main` collects overrides in a dict (first position, last value) and calls `edit_yaml(parse_values=True)`.
  - `_yaml_edit`'s inner helpers are AST-identical to the module-level ones. Overrides are applied in order as a list, a non-mapping document raises `SystemExit('Top-level YAML must be a mapping (dict).')`, and the output is opened only after every override succeeds.
  - The binary now uses `additional_yaml_edit` instead of the original import's serde_yaml approximation. `SystemExit` messages go to stderr with exit 1.
  - Replay: 129 argument vectors × both functions on the 13 shipped configurations, identical in exit/exception, stdout, stderr and written YAML bytes (`check_yaml_edit_cli.py`). verify.sh's binary checks pass.
- **`gaia_velocity_lookup.load_velocity_map` and its `velocity_at` closure** (`src/gaia_velocity_lookup.rs`).
  - The nearest-cell fallback `q @ g_vec.T` follows NumPy's BLAS summation order, determined on this machine: a 1-row block goes through gemv, `fma(q2,g2, fma(q0,g0, q1*g1))` (1334/1334), and larger blocks through dgemm, `fma(q2,g2, fma(q1,g1, q0*g0))`. Plain left-to-right sums disagree in about 30% of dots.
  - Block sizes follow `step = max(1, int(4e7 // n_valid))`. `argmax` takes the first maximum, then `degrees(arccos(clip()))`.
  - **Existing behaviour kept:** `full=True` ignores `max_sep_deg`.
  - ECSV maps are refused as Unsupported (no ECSV reader); the shipped map is FITS.
  - Replay: the real `_legacy/gaia_rv_map.fits` and six written variants × 4 settings (holes from `min_stars` 40/150; 33k/134k invalid cells). 528 calls, including real SFrame pointings, hole positions and step+1 arrays, identical (`check_gaia_velocity_map.py`).
- **`set_dap_redshift._main` and the `lvm-dap-yaml-set-z` command** (`src/set_dap_redshift.rs::set_z_main`, `src/bin/lvm-dap-yaml-set-z.rs`).
  - Parser: `py_argparse` was extended to `store` options with `nargs=None`/N, using the 3.12.16 `consume_optional`/`_match_argument` paths ("expected one argument" / "expected N arguments", explicit `=` arguments). Conversions run at `take_action` time: `np.float64`/`np.int64`/`float`, then `choices`, which quote `str(value)` (`'2.0'`). The `OverflowError` that `np.int64` raises on huge integers escapes argparse uncaught (traceback, no excepthook yet). The usage is wrapped by `HelpFormatter._format_usage`'s `get_lines` for any program name; the help body is the 80-column text.
  - Printed values: the Namespace repr (`np.float64(...)`, `np.int64(...)`, Python-float defaults); `pprint` of the long Namespace string under `--debug` (`_pprint_str` chunking); `_no_traceback` printing `str(value)` to stdout once installed.
  - **Existing behaviours kept:**
    - `velocity_at(full=True)` ignores `--max-sep`, so the "beyond --max-sep" exit cannot trigger on a valid cell.
    - When `--hvcor-sign` is given, the Cloud MW bounds are `np.float64` and `yaml.safe_dump` raises RepresenterError after the output file is opened, leaving it empty.
    - A short `redshift` list raises IndexError in `edit_yaml`.
  - `gas_region_prior` on the loaded YAML follows Python's lazy lookup/conversion order (KeyError/TypeError order). The verified arithmetic was factored into `region_distance` (unchanged; its 357-call replay still passes). Two-bool `ra_deg`/`dec_deg` pairs (a float16 array in NumPy) are refused.
  - Not replicated: NumPy RuntimeWarning stderr lines (they name the source file) and traceback frames (only the final `Type: message` line).
  - Replay: 180 cases identical (stdout, stderr, exit or exception, excepthook state, output YAML bytes), with the clock seed fixed (`check_set_z_main.py`).
    - Inputs: 4 real SFrames, the shipped map and gas rules, example configs, real-header HVCOR variants with the real SLITMAP, and rule/config/argparse variants.
    - Outcomes: 100 full runs, 41 argparse exits, 3 SystemExit, 36 exceptions of 8 types.
    - The release binary matches the pinned entry point run as a console script on 10 runs, including the wall-clock seed.
- **`gaia_stars.fiber_radii`** (`src/gaia_stars.rs`).
  - Behaviour: the `try/except Exception` fallback (unscaled radius on any open/read failure or without an exact-name `nmember` column); dict construction (last duplicate `fiberid` wins); `radius*sqrt(n)` for finite `n >= 1`.
  - Vector (TDIM) columns are refused, because Python fails outside the `try` for them.
  - Replay: 210 calls on the 4 real binned SFrames, the real AMRITA frame (no `nmember`), 7 written SLITMAP variants and 2 unreadable files, identical (`check_gaia_fiber_radii.py`).
- **`dap_tools.rsp_print_header` and `local_runner.write_yaml`** (`src/dap_tools_rsp.rs`, `src/yaml_edit.rs::local_runner_write_yaml`).
  - **Existing behaviour kept:** `rsp_print_header` writes its 22 column lines, then raises `NameError: name 'self' is not defined` at `self.filename`. The path form appends; the stream form accepts only a real `io.TextIOWrapper` (anything else goes to `open()`).
  - `write_yaml` truncates the file, then runs `safe_dump(sort_keys=False)`.
  - Replay: 5 header calls (new file, append, missing directory, directory, text stream) plus every shipped YAML (17 documents with the written extras) and 2 error paths, identical (`check_rsp_header_write_yaml.py`).
- **pyFIT3D `io.remove_isfile`, `clean_preview_results`, `clean_preview_results_files` and `array_to_hdu`** (`src/pyio.rs`, `src/pyfits.rs`).
  - The removal helpers: `os.path.isfile` follows symlinks, but the link itself is removed; directories and dangling links are kept; the first `OSError` stops the sequence.
  - `array_to_hdu` reuses the `array_to_fits` construction, factored out without changes (`check_pyfits` still byte-identical), with `LABEL` set after `PIPELINE`. The returned HDUList is represented by the bytes `writeto` produces for it.
  - Replay: 12 removal sequences (including 3 PermissionErrors) with identical filesystem state, and 41 HDULists byte-identical (`check_io_remove_array_to_hdu.py`).
- **`dap.py` `_resolve_multicomp_forced`, `_stamp_pilot_header`, `_main`** (`src/dap_cli.rs`).
  - Behaviour: `getattr` with a default (an attribute set to None is used as "None", which gives the ArgumentTypeError); `header[key] = (value, comment)` as `Header.set`; the two printed lines.
  - Replay: 64 resolver calls, plus 20 real primary headers (SFrames and AMRITA, fresh and with existing cards), plus stdout, identical (`check_dap_cli_helpers.py`).
- **`scipy.special.wofz`** (`src/faddeeva.rs`): a statement-by-statement port of xsf `Faddeeva::w` as pinned by scipy 1.17.0 (xsf 0d0a593f, MIT). The Chebyshev tables are translated mechanically. The complex exponential follows glibc `cexp`, including the integer threshold `t = 709` in its overflow scaling; a float threshold changed 18 results near overflow and was corrected. Replay: 109025 arguments covering every branch, bitwise identical (`check_faddeeva.py`).
- **`gas._voigt_model` / `EmissionLines._voigt_model`** (`fit3d_gas::voigt_model`; `EmissionLines._create_single_model` now dispatches `voigt` to it instead of returning `VoigtNotPorted`):
  - astropy 7.2 Voigt1D `evaluate` with NumPy's complex128 multiply and Smith division (`(re + im*0) * (1/g)`, not `re/g`);
  - the class-level `_last_z`/`_last_w` cache: a one-element `z` with `|z| <= 1e-15` returns 0;
  - a zero Gaussian width divides by `+0`.
  - Replay: 469 calls on the WAVE grids of the four real binned SFrames, bitwise identical (`check_voigt_model.py`). No shipped configuration uses `voigt`.
- **Boost.Math non-central chi-squared cdf (`scipy.special.chndtr`)** (`src/boost_gamma.rs`, `src/boost_horner.rs`). This is a port of the Boost.Math pinned by scipy 1.17.0 (5e088ffe) under scipy's `SpecialPolicy`: it covers `gamma_p`/`gamma_q`, `gamma_p_derivative`, `regularised_gamma_prefix`, 53-bit Temme, 53-bit `erfc`, `log1pmx` and integer `lgamma`.
  - GCC's `BOOST_MATH_POLY_METHOD`/`RATIONAL_METHOD` 3 evaluators were translated mechanically.
  - `long double` literals are rounded twice (x87 64-bit significand, then double), and `float` literals become floats.
  - On x86-64 the Lanczos sum is the SSE2 specialisation `detail/lanczos_sse2.hpp`, with even/odd numerator and denominator lanes. The generic rational form gave 1–2 ulp differences in about 18% of results until it was replaced.
  - That difference was isolated by building the same Boost headers locally with g++ 13 -O2. The local build is diagnostic only: it reproduces scipy bit for bit.
  - Scope: integer `a` (even `df`); other paths return `Unported`.
  - Replay: the full 3.9M-argument `aperture_lookup` grid plus 400000 random arguments (df 2–40) plus edge cases, bitwise identical (`check_boost_ncx2.py`).
- **`scipy.special.chdtr`** (`src/cephes_igam.rs`): xsf cephes `igam`/`igamc` with `igam_fac`, the series and continued fraction, `lgam` (x > 0), `ratevl` Lanczos, `log1p`, `log1pmx` and `expm1`. Scope: the uniform asymptotic series (`a > 20` near `x`) and `lgam1p`'s zeta Taylor series return `Unported`; they are reached only for odd `df` near 1–3, which are excluded and counted in the test. Replay: 449625 arguments, bitwise identical (`check_cephes_chdtr.py`).
- **`gaia_stars.aperture_lookup` / `light_fraction`** (`src/gaia_stars.rs`):
  - routing follows `rv_continuous.cdf`: `x == 0` stays 0, `nc != 0` uses Boost `chndtr`, `nc == 0` uses cephes `chdtr`;
  - the table is stored as float32 and cached once per process (`lru_cache`);
  - interpolation is `RegularGridInterpolator` linear. Float32 values take the Python `_evaluate_linear` path (hypercube order `(lo,lo),(lo,hi),(hi,lo),(hi,hi)`, weights `(1*wa)*wb`), with `find_interval_ascending` and the `bounds_error` ValueError text.
  - Replay: the full 2001×2001 table bitwise, plus 26 `light_fraction` calls on the fibre geometry of the four real SFrames (192097 values) and the error paths, identical (`check_gaia_light_fraction.py`).
- **`gaia_stars.pairs`** (`src/gaia_stars.rs`): `cKDTree.query_ball_point` is evaluated as its leaf test for every star: `((0 + d0²) + d1²) + d2² <= r*r` with `d = star - fibre`, results sorted. Then `np.linalg.norm` (left-associated), `rad2deg` as `x * (180/π)`, `light_fraction` and the keep mask; `len(fibers)` is the table row count.
  - **Not modelled:** the tree's node-level shortcuts (rectangle pruning, whole-node acceptance from incrementally tracked rectangle distances) could disagree with the leaf test only when a squared chord lies within rounding of `r²`. The real-data replay reports the closest candidate at a relative distance of 2.8e-5 from the boundary.
  - Replay: 28 calls on the fibres of the four real SFrames (20997 kept pairs) plus the error paths, identical (`check_gaia_pairs.py`).
- **`gaia_stars.match`** (`src/gaia_stars.rs::match_stars`): tables are ordered `MCol` columns (int64, float64, bool, `S<n>`, `U<n>`). `predict_pairs` is injected as a closure, as in the reference.
  - Ported operations: weighted `np.bincount` (sequential, in input order) and `np.divide(..., where=denom > 0)` into NaN. The brightest star per fibre comes from `np.lexsort((-weight, fi))` (a stable sort) and its first occurrence.
  - Dict-update column order is preserved, including the later overwrite of `member_class`.
  - Without `predict_pairs`, the reference's broadcasting is replicated: one pair gives an empty selection (NumPy accepts the size-0 boolean mask on a length-1 axis); more pairs raise a ValueError.
  - Replay: 26 calls on real SFrame fibres with a full normalised Gaia schema, Magellanic Cloud fields, an explicit `member_class`, the empty catalogue and error paths. 13384 recorded pairs; all 65+55 columns identical by name, order, dtype and bits (`check_gaia_match.py`).
- **astropy ECSV reader** (`src/astropy_ecsv.rs`): `Table.read(path, format='ascii.ecsv')` for one-dimensional bool, int64, float64, float32 and string columns.
  - Replicated steps: `str.splitlines`; `EcsvHeader.process_lines` (a `# ` line inside a folded YAML scalar disappears, as in astropy); the `%ECSV` regex; `textwrap.dedent`; the `TableLoader` YAML (new astropy mode in `pyyaml_load`: `!!omap` → ordered dict via `_construct_odict`); the header/data name check; the Python `_csv` reader state machine (dialect: skipinitialspace, doublequote, QUOTE_MINIMAL, non-strict, quoted fields across lines); strip of spaces/tabs; the column-count error; `""` → masked `"0"`; the `convert_numpy` bool converter; Python `int()`/`float()`; and the error texts.
  - Refused as Unsupported: subtype/multidimensional/JSON columns, mixins, other datatypes, AstropyLoader-specific tags, compressed or non-UTF-8 input, non-ASCII digits.
- **`gaia_live.cached` and `cache_hit`** (`src/gaia_live.rs`): the meta checks (`QUERY`, `GAIAREL`, truthy `CACHE_KEYS`), then `normalize(keep_meta=True)`.
  - Candidate glob and stem regex, both parsed from the right.
  - Larger caches: the TOP-cap test uses `np.max` (NaN propagates; an empty capped cache raises ValueError), then the cone/magnitude cut and `[:nmax]`.
  - `(OSError, KeyError, ValueError)` → `Ignoring invalid Gaia cache: {exc}` warnings.
- **`gaia_live.acquire` / `acquire_locked`**: the checks, `round(radius, 10)` (half-even fixed formatting), the lock (`LOCK_SH` offline on an existing lock file; otherwise mkdir and `LOCK_EX`), the cache hit and the offline RuntimeError are ported.
  - **Not ported:** the online archive query (`split_catalog`: HTTPS TAP POST and VOTable parsing). No TLS/HTTP crate is available offline, so it is refused as Unsupported after the reference's own timeout check. Both stay PENDING.
  - Replay (`check_gaia_cache.py`, 107 requests, identical): 39 ECSV files written by astropy at the four real exposures' geometry, including 25 textual mutations, plus cache directories (exact, larger, capped, wrong-query, missing-key, broken, directory and dangling-symlink entries). It covers `cache_hit` rows, paths and warnings, and offline `acquire` (status, provenance, errors). The only refusal is the documented ECSV subtype case.
- **pocketfft real transforms** (`src/pocketfft.rs`): scipy 1.17.0 `scipy.fft.rfft`/`irfft`, i.e. pypocketfft over pocketfft_hdronly.h at commit 9367142748fcc9696a1c9e5a99b76ed9897c9daa (BSD-3).
  - Transcribed: the `rfftp` factorisation, twiddles and radix-2/3/4/5 kernels in the reference's operation order. scipy's build has no FMA contraction.
  - Long-double literals are rounded twice. `sincos_2pibyn` uses the angle `double(0.25L*pi/n)`, and `norm_fct` = `double(1/(long double)N)`; both are emulated exactly with integer arithmetic.
  - The r2c/c2r packing is transcribed; `next_fast_len(real=True)` is the 5-smooth search.
  - Refused as Unsupported: radix > 5 (`radfg`/`radbg`, Bluestein). 5-smooth lengths never need them.
- **NumPy complex128 multiply**: on this host (AVX2/FMA3) NumPy 2.3 dispatches `simd_cmul`, i.e. `fmaddsub`: `re = fma(ar, br, -(ai*bi))`, `im = fma(ar, bi, ai*br)`.
  - 25% of products differ from the textbook formula, so `cmul` replicates the fused form. This is host-dispatch dependent, like the earlier gemv/dgemm FMA findings.
- **`scipy.signal.correlate(mode='full', method='fft')`** for real 1-D inputs = `irfft(rfft(a, n) * rfft(b[::-1], n), n)[:la+lb-1]`, with `n = next_fast_len(la+lb-1, True)`.
  - Replay (`check_pocketfft.py`): 174 lengths up to 174960, with truncation/padding, plus 3299 `next_fast_len`/`norm_fct` probes and 440 correlations (including real SFrame spectra). All bitwise identical.
- **`stellar_ccf`** (`src/stellar_ccf.rs`): `_correlation`, `_main_lobe` and `measure_stellar_ccf`, transcribed statement by statement.
  - Building blocks: fft `correlate` (pocketfft), scipy `tukey` expression order, spline `median_fit_spectrum`, `gaussian_filter1d(mode='nearest')`, NumPy `searchsorted` (binsearch with the sorted-keys shortcut), `argmax` (NaN first), `np.average`/`np.std(ddof=1)` pairwise sums, and Python `max`/`min` tie rules.
  - `model @ _LSF_WEIGHTS` calls the same OpenBLAS `cblas_dgemv` (RowMajor, NoTrans) that NumPy's matmul calls. `_LSF_NODES`/`_LSF_WEIGHTS` (`hermgauss(12)`, weights / sqrt(pi)) are held as float64 bits and re-checked against Python.
  - Mocks: `Generator(PCG64(SeedSequence([base, crc32])))`, normal draws `0. + scale*z`.
  - `except Exception` in `prepare` and in the mock loop is honoured for real errors; Unsupported refusals propagate. `seed=None` (OS entropy) is refused when draws are needed.
  - Replay (`check_stellar_ccf.py`): 57 calls on real fibres of the four SFrames and on synthetic DESI-template stars on the real grid with real errors, plus every early-return branch. 16 calls reach calibrated velocities and mocks. All outputs, including the `_curve` diagnostic, are bitwise identical.
- **`np.convolve`, `scipy.signal.convolve(method='auto')` and `pyFIT3D stellar.convolve`** (`src/signal_conv.rs`): the NumPy 2.3.5 / scipy 1.17.0 sources are transcribed.
  - NumPy:
    - `_pyarray_correlate` builds the left edge from shrinking `DOUBLE_dot` windows, then the centre with `small_correlate` (an unrolled sequential sum for kernels of at most 11 taps) or `DOUBLE_dot`, then the right edge.
    - `DOUBLE_dot` is `0. + cblas_ddot` from the same OpenBLAS (C-contiguous copies through `NPY_ARRAY_DEFAULT`).
  - scipy:
    - `choose_conv_method`/`_fftconv_faster` (1-D constants);
    - `fftconvolve` (pocketfft rfft/irfft at `next_fast_len`, then `_centered`; a length-1 operand drops the axis and becomes the broadcast product);
    - the fft NaN/inf RuntimeWarning.
  - Refused (Unsupported): the direct `_sigtools._correlateND` branch, reached only by 'same' with a volume shorter than the kernel. `stellar.convolve` never reaches it, because its padded SED is 2*nx longer than any kernel the reference builds.
  - Replay (`check_signal_conv.py`): 2158 calls, bitwise identical in outputs, method choices, warnings and errors. They cover DESI templates with StPopSynt `norm.pdf` kernels, SFrame fibres, small_correlate sizes 1..11, BLAS sizes and every mode. 12 calls are the documented refusals.
- **`dap_tools.stddev_fit_spectrum`** (`src/legendre.rs`):
  - It is `median_fit_spectrum` with `np.nanstd` nodes (`_nanvar` pairwise, ddof 0); an empty bin, possible when `min_points_bin=0`, gives NaN.
  - Legendre path: `min`/`max` propagate NaN.
  - Spline path: the scipy 1.17 `validate_input` with s=0 performs only the strict test ("x must be strictly increasing if s = 0"). Because the std nodes are not sorted, real fibres often reach this test; Rust raises it exactly as Python does.
  - Smoothing s>0 is refused as Unsupported, as in `median_fit_spectrum`.
  - Note: the extra non-strict check in `decompose::median_fit_spectrum_spline` cannot be reached there, because medians of sorted bins increase strictly.
- **`analysis/stats.downgrade_resolution`** (`src/signal_conv.rs`):
  - `dwl = diff[0]`; with a scalar sigma it either returns the input when `2.355*sigma_ < 2`, or applies `gaussian_kernel(sigma_, 50)` through `convolve(method='fft', mode='same')` (`fftconvolve` + NaN warning).
  - A per-pixel sigma does one convolution per pixel and keeps sample j.
  - The tqdm progress bar (stderr, verbose) is not reproduced.
- **Replay** (`check_stddev_downgrade.py`): 603 calls on SFrame fibres and DESI templates. Every output, node, warning count and error is bitwise identical (184 fits, 249 convolutions).
- **`spatial_gas_seed.measure_halpha_weighted_seed`** (`src/spatial_gas_seed.rs`): transcribed onto the verified `measured_peaks` and `guess_halpha_flux`.
  - Supporting lines: `rsplit('_', 1)` gives IndexError or the Python `float()` ValueError. They are ordered by a stable descending-weight sort.
  - Redshift grid: `np.arange(zmin, zmax, 5/C)` (NaN bounds give "arange: cannot compute length"), with step `clip(rint(...))` (half-even).
  - Selection: first-argmin nearest unused peak; strict best-score update.
  - Replay (`check_halpha_weighted_seed.py`): 180 calls on real gas spectra, bitwise identical (133 seeds, 23 errors).
  - `filter_spatial_seeds` and `filter_joint_spatial_seeds` remain PENDING: they call `griddata(method='linear')`, i.e. Qhull Delaunay, which awaits the owner's Qhull decision.
- **NumPy `str(ndarray)` for 1-D float64** (`src/np_arrayprint.rs`): transcribes `FloatingFormat` (maxprec, precision 8, the exp switch at 1e8 / 1e-4 / ratio 1000, pad and nan/inf widths), `_formatArray`/`_extendLine` (width 75) and summarisation above 1000 elements.
  - Dragon4 unique digits come from Rust's shortest `{:e}`; when the cutoff is shorter, they come from the exact half-even rounding of `{:.N}`/`{:.Ne}`.
  - Replay (`check_np_arrayprint.py`): 522 arrays, identical.
- **`dap_tools.find_redshift_spec`** (`src/recipe_ports.rs`): nanstd/nanmax threshold clipped to [0.1, 0.8]; `peak_finder(nsearch=1, dmin=2)`; flux filter; the stdout line; `find_redshift` with the single-peak `(6562.85, 6562.85)` reference.
  - Errors are replicated: empty window (fmax reduction), NaN arange, and empty z grid (argmax of an empty sequence).
  - `do_plot` is refused (matplotlib).
  - Replay (`check_find_redshift_spec.py`): 240 calls on real fibres. z and stdout are bitwise identical (43 errors).
- **`dap_tools.find_redshift_elines`** (`src/redshift.rs`): candidates are every `obs/rest - 1` in [zmin, zmax] (observation-major order). Each is refined with `refine_redshift`, with no range re-check after refinement. `score = n - 0.25*mean((dv/vt)^2)`. Solutions are stable-sorted on (-n, rms, -score) and merged within `merge_velocity`. Default names are `f"{w:.2f}"`.
  - To carry arbitrary names, `match_lines`/`refine_redshift` were split into index-based cores (`match_lines_idx`, `refine_redshift_idx`) behind unchanged wrappers. The operations and their order are the same, and the `pilot_redshift.sh` trace replays are still 22/22 PASS.
  - Replay (`check_find_redshift_elines.py`): 100 calls on peaks of real gas spectra with the reference line lists. All 262 solutions, with every match, are bitwise identical.
- **General `find_redshift_weights`** (`src/redshift.rs::find_redshift_weights_general`): handles arbitrary rest lines, names, weights dict (last value of a repeated key), groups, `obs_sn`, residual weight and the error branches.
  - Without `obs_sn`, the weights of the distinct matched names are summed with CPython's Neumaier `sum` in first-match order (D5: CPython set order is hash-randomised).
  - With `obs_sn`, the terms are `np.float64`, so CPython's `sum()` adds them sequentially without the Neumaier fast path; the first port used Neumaier and was 2 ulp off.
- **`dap_tools.find_and_subtract_elines_spec`** (`src/elines.rs`):
  - peaks: `peak_finder(dmin=int(0.3)=0)`;
  - noise: running std (pixels, ddof 1) passed through a spline `median_fit_spectrum`;
  - peak selection: first-argmin nearest pixel, NaN first;
  - redshift: the general `find_redshift_weights` on the use_for_z lines;
  - subtraction: matched/all at z_best or at the window centre; Gaussian `eline(dap_fwhm=1)` models from the LSF at the nearest pixel;
  - verbose stdout is reproduced; `do_plot` is refused.
  - Replay (`check_find_and_subtract.py`): 48 calls on real fibres with the strong list (repeated names), the production table and column variants, plus 40 direct `find_redshift_weights` calls. Everything is bitwise identical (135 solutions, 715 subtracted lines, 13 errors).
- **`dap_tools.dap_indices_spec`** (`src/fit3d_indices.rs`): same code as pyFIT3D `indices_spec`, now one table-driven core (`indices_spec_table`) with arbitrary `__indices__`/`_INDICES_POS`, NumPy column indexing errors in Python statement order, and `print_verbose` lines (`str(np.float64)`).
  - **Reference imperfection, replicated:** the default `dap_tools.__indices__` has only six columns (no OLb/OLr), so the default call raises `IndexError: index 6 is out of bounds for axis 0 with size 6` at the OLb assignment, before any RNG draw.
  - Replay (`check_dap_indices_spec.py`): 96 calls on real SFrame spectra, bitwise identical including RNG state. Tables covered: default, pyFIT3D, sky (6 and 8 columns), permuted positions, empty.
  - The `indices_spec`/`get_index` replay is still bit-identical after the refactor (681 values).
- **`config.ConfigRSP` and `modelling/auto_rsp_tools.ConfigAutoSSP`** (`src/auto_ssp.rs`):
  - The `auto_rsp_tools` class is textually identical to pyFIT3D `ConfigAutoSSP` once docstrings and comments are removed, so the same Rust code serves both.
  - `ConfigRSP` reads the file only when `gas_fit` is true; the "Number of systems" line prints inside that block.
  - The redshift/sigma/AV overrides are applied after the file (pyFIT3D applies them after the `n_systems` line), and the AttributeError names `ConfigRSP`.
  - The final values are fixed: MIN_DELTA_CHI_SQ = 0.0001, MAX_N_ITER = 1, CUT_MEDIAN_FLUX = 0.0, ABS_MIN = 0.0.
  - The file block was factored out of `ConfigAutoSsp::new` with the same operations and order, and `check_config_auto_ssp.py` still passes.
  - Replay (`check_config_rsp.py`): 96 loads, identical in attributes, int/float types, systems, errors and stdout.
- **`modelling/auto_rsp_tools.load_rss` and pyFIT3D `auto_ssp_tools.load_rss`** (same code; `src/auto_ssp.rs`): float32/float64 primaries keep their dtype.
  - `output_seds` combines rows 0, 1 and 2 in that dtype. With fewer rows or 1-D data it raises the NumPy IndexErrors.
  - Non-finite error pixels are set to 1. Without an error file, the errors are `0.1*sqrt(abs(f))`; for float32 the 0.1 is a weak Python scalar, so the result stays float32.
  - `wl__w` is int64 when CRVAL1 and CDELT1 are ints. Big-endian FITS byte order is storage only; values are compared.
  - Integer images and cubes with `output_seds` are refused (Unsupported).
  - Replay (`check_load_rss_rsp.py`): 34 loads (17 per copy), bitwise identical, using the shipped example frames and real SFrame rows.
- **`dump_rss_output`** (pyFIT3D `auto_ssp_tools` and the identical `modelling/auto_rsp_tools` copy; `src/auto_ssp.rs`):
  - Same sequence as Python: `array_to_fits(overwrite=True)` to `<name>.gz`, then `write_img_header` with CRPIX1, CRVAL1, CDELT1, NAME0..5, FILENAME and COMMENT.
  - CRVAL1 and CDELT1 are `np.float64` for an ndarray wavelength and Python floats for a list; both serialise identically.
  - The gzip container is not compared, since Python stamps it with the real-clock mtime. The decompressed FITS bytes are compared, with `time.time()` pinned.
  - A FILENAME longer than one card is refused: astropy writes CONTINUE cards and the Rust header writer does not.
  - Replay (`check_dump_rss_output.py`): 36 calls; 24 gunzipped files byte-identical and 12 identical IndexErrors (one-sample wavelength).
- **pyFIT3D `StPopSynt.output_coeffs_MC_to_screen`** (`src/stpopsynt.rs`, new gated module for the pyFIT3D age/metallicity class; distinct from the lvmdap `StellarSynthesis` override):
  - The three header lines always print; the rows and the closing border go through `print_verbose` (True, or int ≥ 1).
  - `C = 0` when the entry is out of range, None or NaN; rows with C < 1e-5 are skipped.
  - Replay (`check_stpopsynt_coeffs_screen.py`): 24 calls on 3 real pyFIT3D SSP libraries; 604 printed lines identical.
- **pyFIT3D `StPopSynt` writers** (`src/stpopsynt.rs`): `output_coeffs_MC`, `_print_header`, `output_to_screen` and `output`.
  - **Kept imperfection:** `output_coeffs_MC(write_header=True)`, the default, calls `print_verbose(..., file=f)`. `io.print_verbose` has no `file` parameter, so the reference creates/opens the file in append mode and then raises `TypeError: print_verbose() got an unexpected keyword argument 'file'`. The pyFIT3D `auto_ssp_spec` driver therefore fails at this call; Rust replicates it.
  - `output_to_screen` formats `AV_min` with `'6.4'` (no presentation type), so an int `AV_min` raises the reference ValueError. Its plot branch (matplotlib) is not ported.
  - `output` writes the header only when the file is new; `write_header` matters only for open streams, and Rust supports file names only.
  - Replay (`check_stpopsynt_output.py`): 18 states on 3 real pyFIT3D SSP libraries; 72 files and the printed text byte-identical.
- **pyFIT3D `StPopSynt`, four more methods** (`src/stpopsynt.rs`):
  - `output_coeffs_MC_return_test`: built with vstack, so it returns a 1-D row for one model and raises UnboundLocalError for zero.
  - `output_fits`: same array_to_fits + write_img_header sequence as `dump_rss_output`, without FILENAME.
  - `output_single_ssp`: removes the old file, writes the header, then the `{:=04d}` rows. A float ID raises ValueError after the header has been written.
  - `output_gas_emission_return`: the reference uses undefined `filename`/`spec_id`/`append`, so a fitted system raises `NameError: name 'filename' is not defined`. This is replicated; earlier unfitted systems still print first.
  - Replay (`check_stpopsynt_output2.py`): 21 calls; arrays bitwise, 7 files byte-identical, text and errors identical.
- **pyFIT3D `StPopSynt.output_gas_emission`** (`src/stpopsynt.rs`):
  - A fitted system calls the ported `EmissionLinesRND/LM.output(filename, None, None, append, spec_id)`, already verified by `check_gas_output.py`.
  - An unfitted system writes `output_config_final_fit` with chi_sq=nan and zero parameters/errors.
  - Replay (`check_stpopsynt_gas_emission.py`): 15 calls over 12 shipped configs, files byte-identical. Only the unfitted branch is replayed here.
- **pyFIT3D `StPopSynt.output_fits_hdu`** (`src/stpopsynt.rs`, plus `pyfits::array_to_hdu_updated`):
  - Builds the list from the six base spectra plus `gas_model_NP` / `raw_model_elines`, in the reference order for the four bool flag combinations.
  - The result is the `array_to_hdu('output_spectra', ...)` HDUList after `hdu[0].header.update(h)`. Each `_update(Card(k, v))` sets the value and blanks the comment of an existing key; new keys are appended and COMMENT goes through the commentary path.
  - The HDUList is represented by its `writeto` bytes.
  - Replay (`check_stpopsynt_fits_hdu.py`): 16 calls on real fibres; bytes and spectra list identical. `check_pyfits.py`, `check_io_remove_array_to_hdu.py` and `check_dump_rss_output.py` still pass after the `build_hdul` extension.
- **pyFIT3D `StPopSynt._MC_averages`** (`src/stpopsynt.rs::mc_averages`):
  - Uses `self.models`, a pairwise `sum` and `np.dot` (`0.+ddot`) in the reference order.
  - Two intermediates are evaluated but unused: the mass-weighted AV error and `_min_coeffs_norm`.
  - For all-zero coefficients, `get_tZ_from_coeffs` returns int zeros, so `age_min`/`met_min` = `10**0` stay int 1. M/L == 0 becomes int 1.
  - Replay (`check_stpopsynt_mc_averages.py`): 21 states on 3 real libraries; all 14 attributes bitwise identical, with types.
- **pyFIT3D `StPopSynt.correct_elines_mask`** (`src/stpopsynt.rs`):
  - e_masks = e_w*(1+z) ± window, where window is the default 4 Å scaled by sigma_inst when set.
  - comp_masks = `np.sort(np.append(masks, e_masks, axis=0), axis=0)`: each column is sorted independently, NaN last, as in NumPy.
  - With spectra, it recomputes sel_wl_emasks, sel_nl_wl and sel_AV, rescaling nl_wl_range first when `update_nl_range`.
  - Replay (`check_stpopsynt_elines_mask.py`): 30 calls; arrays, selections and text identical.
- **pyFIT3D `StPopSynt._fit_sigma`** (inherited by StellarSynthesis; `src/synthesis.rs::fit_sigma`), wired into `non_linear_fit_kin(fit_sigma_rnd=False)`, which was previously Unsupported:
  - Uses `self.models_nl_fit`; spec_apply_dust is applied to the float32/64 model rows.
  - The instrumental kernel `norm.pdf` = exp(-(x*x)/2)/sqrt(2π)/scale (libm exp, as NumPy on this AVX2 host) is applied when sigma_inst > 0.01.
  - Broad loop with the legacy RNG draws (2 for the parameter, 1 for the delta). Each step: stellar.convolve, np.interp onto the redshifted grid, scipy nnls on the error-weighted valid pixels, and the axis-0 model sum accumulated row by row.
  - chi² = pairwise sum / (n_valid - 1). The best entry is the argmin over the whole chain; e_sigma = delta_sigma.
  - Replay (`check_synthesis_kin.py`): 5 new `fit_sigma_rnd=False` cases on real LVM fibres with the DESI libraries (sigma_inst 0.01/2.5/None/1.2/0.8, strict bounds, 4- and 36-model libraries). All 19 cases, 1412 values, RNG state and stdout identical.
- **`StellarSynthesis.non_linear_fit_rsp`** (`src/synthesis.rs`), on `self.models_nl_fit`:
  - **Kept imperfection:** outside the guided-errors branch, the sigma report calls `print_verbose(..., verbose=self)`, so the reference always raises `TypeError: '>=' not supported between instances of 'StellarSynthesis' and 'int'` after the sigma fit. The AV fit and the final assignments are never reached. A None `e_sigma` fails earlier, in its format.
  - delta_sigma ≤ 0 reads the missing `cf.losvd_set` (AttributeError), as in non_linear_fit_kin.
  - Replay (`check_synthesis_kin.py`): 5 cases on real fibres, with RNG state, stdout and the guided-branch values identical. Totals: 24 cases, 1518 values.
- **pyFIT3D `StPopSynt.__init__`, `_load_ssp_fits`, `non_linear_fit`, `ssp_fit`, `ssp_single_fit`**
  - **Where:** `src/synthesis.rs` — `StellarSynthesis::new_stpopsynt`, `non_linear_fit`, `ssp_fit`, `ssp_single_fit`, `fit3d_mc_averages`; and `src/stpopsynt.rs::stellar_models_from_ssp`.
  - **Shared code:** these run on the same state as the lvmdap subclass. All the inherited methods are the same pyFIT3D code (fit_WLS_invmat, _fit_redshift/_sigma/_sigma_rnd/_AV, gas_fit, _calc_coeffs_MC).
  - **Library loading:** both libraries are read with `SSPModels`. The `StellarModels` view carries header, flux dtype, wavelength, WAVENORM and NORM-based M/L, and has no RSP parameter columns.
  - **Moments:** `get_model_from_coeffs` computes no moments for such a view. Every caller uses `return_tZ=False`.
  - **Kept imperfections:**
    - `__init__` always calls `_greet()`.
    - `non_linear_fit` rebinds `coeffs_now, chi_sq` from the smooth-continuum fit, so these become the final `best_*_nl_fit`.
    - It prints 'Deriving redshift, sigma, AV... DONE!' unconditionally, and the guided report with `verbose=True`.
    - `ssp_fit` always draws 20 MC realisations whatever `n_MC` is. Only the first `n_MC` reach the chain (IndexError above 20).
    - `ssp_fit` raises KeyError `raw_model_elines` (after the in-place smoothing) unless gas_fit ran.
    - `ssp_fit` prints `coeffs_now` under the print options that pyFIT3D modelling/gas.py sets at import (precision 4, suppress, linewidth 200). `np_arrayprint::array_str_f64_opts` handles this; its replay now covers both option sets.
    - `ssp_single_fit` restricts the norm window to `sel_wl`, always prints its table, and uses the argmin of the mean chi^2 for both rows.
  - **Refused (not compared):**
    - Inputs where `_subtract_continuum` or `ssp_single_fit` would read uninitialised `np.divide(..., where=)` output (D8).
    - The `_calc_coeffs_MC` fallback `out_coeffs = coeffs_input_zero`. That makes `coeffs_ssp_MC` a NumPy scalar (mean of a 1-D array), which the typed state cannot hold.
  - **Replay:** `tests/extra/check_stpopsynt_fit.py` on real fibres with gsd01_156/gsd01_3/MILES. The spectra are cut to the library coverage, and the config is the production LVM config without [SIII].
    - 17 cases bit-identical (597,780 values, next np.random draw, stdout); 2 refused.
- **pyFIT3D `auto_ssp_elines_single_main` (`sps_class=StPopSynt`)**
  - **Where:** `src/synthesis.rs::auto_ssp_elines_single_main`, which reuses `RspSingleArgs`.
  - **Order:** the driver prints the median-flux line unconditionally and sets `SPS.cut`. Then it runs `non_linear_fit`, `calc_SN_norm_window`, and the SFH loop: `gas_fit`, `ssp_fit(20)` or `ssp_single_fit`, `resume_results`, and, for the MC fit, the pyFIT3D `output_coeffs_MC_to_screen` and `output_to_screen` texts.
  - **resume_results:** for a pyFIT3D state it now fills `output_results` with the age/metallicity attributes set by `_MC_averages`.
  - **Refused:** plotting.
  - **Replay:** `tests/extra/check_auto_ssp_elines_single_main.py` (real fibres, gsd01/MILES): 11 cases, including single-SSP, guided, ratio False and below-cut. 400,837 values, the next RNG draw and stdout identical.
- **pyFIT3D `auto_ssp_spec` and `auto_ssp_elines_single`** (`src/synthesis.rs::auto_ssp_spec`, `SspSpecArgs`)
  - **Time:** `time.time()` is an input `now`.
  - **Seed:** `resolve_random_seed` runs outside a run context, so the seed is the given one or the printed `int(now)`. `np.random.seed(seed)` re-seeds the caller's generator.
  - **Input:** `error_file` is never read and `losvd_in_AA` is unused, as in the reference. A spectrum without an error column gets 0.1*sqrt(|f|).
  - **Kept imperfections:**
    - The MC branch writes elines and `output.*.fits`, then always raises the TypeError of `output_coeffs_MC(write_header=True)`, so `output()` and the time lines are never reached.
    - The single-SSP branch below the cut writes the chi_sq header, then raises AttributeError `output_table`.
    - `output_spectra_list` is rebuilt from the final state with the expressions of `ssp_init`/`resume_results` (no listed array changes afterwards).
  - **Refused:** with `verbose`, the mean input S/N reads uninitialised `np.divide` output where `ef == 0` (D8).
  - **Replay:** `tests/extra/check_auto_ssp_spec.py`: 9 cases (3/4 columns, variance, seed None, below cut, fit_gas False, nl file None, wrapper). 19 files byte-identical; stdout and the next RNG draw identical.
- **pyFIT3D `auto_ssp_elines_rnd`, `auto_ssp_elines_rnd_rss_main`, `auto_ssp_elines_rnd_rss`** (`src/synthesis.rs`)
  - `auto_ssp_elines_rnd` is the MC branch of `auto_ssp_spec`. The replay calls it directly.
  - **The RSS drivers cannot complete in the reference.** For the first fibre, `output_coeffs_MC(stream, write_header=True)` raises the `print_verbose(file=)` TypeError, after the first fit and its elines output (spec_id 0). So `output()`, the later fibres, `dump_rss_output` and the time lines are never reached. An empty RSS raises the `transpose` ValueError.
  - **Guided input:** `load_rss(output_seds=True)` gives a 1-D spectrum. The driver then iterates over its wavelength scalars, and `_create_spectra_dict` raises IndexError (`raw_eflux[sel_wl]` on a 0-d value) after the greeting. This is replicated through `scalar_flux`.
  - **Files:** the three outputs are truncated before the loop and then appended to (byte-identical to the stream writes).
  - **Refused:** float32 RSS rows (the reference keeps float32 arithmetic) and integer wavelengths.
  - **Replays:**
    - `tests/extra/check_auto_ssp_rss.py`: 6 cases, 18 files byte-identical; float32 refused.
    - `check_auto_ssp_spec.py`: 10 cases, 22 files.
- **`lvmdap.modelling.auto_rsp_tools` drivers**
  - `auto_ssp_spec`, `auto_ssp_elines_single`, `auto_ssp_elines_rnd`, `auto_ssp_elines_rnd_rss_main` and `auto_ssp_elines_rnd_rss` are the pyFIT3D bodies, except that the RSS pair forwards `verbose` and the spectrum driver has no `lvmdap_dir`.
  - **Kept imperfection:** the module never defines or imports `auto_ssp_elines_single_main`. Every call therefore raises NameError at that point: after the seed, the file cleaning, `read_spectra` and the verbose S/N line, or, in the RSS versions, after the system parameters, the verbose header and the guided lines of the first fibre.
  - **Where:** `src/synthesis.rs::auto_rsp_tools_auto_ssp_spec`, `auto_rsp_tools_auto_ssp_elines_rnd_rss_main` and `auto_rsp_tools_auto_ssp_elines_rnd_rss`.
  - **Replays:**
    - `check_auto_ssp_spec.py`: 13 cases, 3 of them lvmdap.
    - `check_auto_ssp_rss.py`: 9 cases, 3 of them lvmdap.
    - The real `lvmdap.dap_tools` needs matplotlib, which is missing, so the replays stub it with the pinned binArray/bin1D/median_fit_spectrum.
  - **`auto_rsp_elines_rnd`** (`src/synthesis.rs::auto_rsp_elines_rnd`): the verbose banners around `auto_rsp_elines_single_main` with `out_file="NOT_USED"` and `single_ssp=False`. `spec_id`, `guided_errors`, `R_V`, `extlaw` and medres are left at the driver defaults. `spaxel_id`, `refine_gas`, `sigma_gas` and `out_path` are unused. Replayed in `check_rsp_single_main.py` (3 of its 19 cases).
- **`auto_rsp_tools.test_gas_fit_no_rsp`** (`src/synthesis.rs::StellarSynthesis::test_gas_fit_no_rsp`):
  - Prints `coeffs=` and `model_min=` under pyFIT3D gas.py's import-time print options, then runs `_EL_fit`.
  - `orig_flux_ratio` is the unscaled `orig_flux`; `ratio` is unused.
  - Replayed in `check_synthesis_gas.py`: 3 of 11 cases. The namespace now also carries `itertools`, as the module does.
- **`dap_core.estimate_gas_redshift`** (`src/gas_redshift.rs`): exact composition of pyFIT3D `peak_finder`, the SciPy `median_filter` 'nearest' filters (sizes 51 and 3), `find_peaks` and the general `find_redshift_weights`.
  - `dmin=0.3` in `peak_finder` behaves as the ported integer `dmin=0`, because peak index steps are >= 1.
  - A float `min_matches` is used as its ceiling in `find_redshift_weights`, which compares `nmatch < min_matches`.
  - `plot=True` is refused.
  - **Replay** (`check_gas_redshift.py`): 86 real-fibre cases, 175 solutions, bit-identical.
  - The replay imports the pinned dap_core through `tests/extra/mpl_stub.py`, an import-only matplotlib stand-in that records any use. It must stay unused while the replayed calls run.
- **`dap_core.fit_individual_rss_spectrum`** (`src/rss_fiber_fit.rs`).
  - **Kept imperfection:** the function can never return. It ends with `SPS.output_fits_hdu(gas_models=True)`, but `StPopSynt.output_fits_hdu` takes `gas_model_NP`/`gas_model_PM`, so it raises TypeError. Nothing in the pipeline calls the function; the production path is `fit_individual_rss_spectrum_or_adopt_result`.
  - **What the port reproduces:** everything up to that error, in reference order: the printed text, the legacy RNG draws, the run-seed counter and earlier exceptions.
  - **Argument copy:** `copy` is `deepcopy` in dap_core, so the caller's `args.redshift` is never changed.
  - **Reused port:** the per-cluster FIT3D loop is the validated `fit_rss_pm_clusters` loop, with engine fit3d, no recovery, half-width 1 and no empirical errors.
  - **Refused:** verbose, plot and SPS_master.
  - **`_close_fit_diagnostic_figure`:** a no-op, because the port draws no figures.
  - **Replay** (`check_rss_fiber_fit.py`): 7 cases identical.
- **`dap_core.compare_halpha_fixed_refined`** (`src/halpha_compare.rs`), with a port of SciPy 1.17 `_minimize_scalar_bounded` (xatol 1e-5, maxiter 500).
  - **Numerics:** `lstsq(rcond=None)` is `dgelsd` with eps*max(m,n); `design @ pars` is `dgemv_t`; `np.nanargmin` takes the first minimum.
  - **LinAlgError:** a LAPACK failure gives (inf, nan), as in the reference.
  - **Replay** (`check_halpha_compare.py`): 65 real-fibre cases and 15 direct minimiser runs, bit-identical.
- **`auto_rsp_tools.auto_rsp_elines_single_main` / `auto_rsp_elines_rnd` with `SPS_master`** (`src/synthesis.rs::auto_rsp_elines_single_main_master`, `auto_rsp_elines_rnd_master`).
  - **Reuse.** `SPS` is the master and is modified in place: `cf = SPS_master.config` receives the new `*_set` lists, and the driver attributes are reassigned.
  - **Masks.** The `mask_list`, `elines_mask_file` and `out_file` attributes are stored only, so a file mask list keeps the master's masks. An ndarray mask list replaces `SPS.masks` only during `_create_spectra_dict`.
  - **Fit.** `_multi_AV`, `_fitting_init`, `ssp_init` and the shared driver tail then run.
  - **Below the cut.** `best_redshift` and `best_sigma` keep the master's values, because `SPS_master` is `SPS`. `best_Av` keeps a value created by an earlier below-cut run; otherwise the AttributeError fallback gives `cf.AV`.
  - **Replay.** `check_rsp_single_main.py` adds 6 chained master cases (array mask, file mask, below cut, the wrapper, verbose).
- **`dap_core.fit_individual_rss_spectrum_or_adopt_result`** (`src/rss_adopt_fit.rs`): the production per-fibre fit.
  - **Composition.** It follows the reference in order: decomposition or adoption; the Ca H+K redshift; direct kinematics (CCF seeded by `SeedSequence([run base, crc32(str(pt_id))])`, search ranges or the free z search, `max_stellar_sigma`, `nnls`/`grid`); the adopted model or `auto_rsp_elines_rnd`; the `stellar_redshift_only` return; the residual continua; PM; NP; the bootstrap and strong-line reconstruction; fit quality; the `id` columns; `output_fits_hdu`.
  - **Numerics.** The adopted model `np.nansum(flux_models.T * coeffs, axis=1)` is reduced sequentially per wavelength, because the product is F-ordered (checked against NumPy). The integrated CCF template `coeffs[positive] @ flux_models[positive]` uses NumPy's vector–matrix `gemv`.
  - **sigma_error_fallback.** It is accepted but has no effect. With a zero `delta_sigma`, `non_linear_fit_kin` raises AttributeError (`losvd_set`) before reading it, and the driver's fallback sets `e_sigma = nan`.
  - **Refused.**
    - `verbose=True`, because `fit_emission_line_system` verbose output is not ported.
    - Plotting: `plot=True`, a true `args.plot`, and `_plot_stellar_ccf`. That function draws only when a CCF curve exists and `fixed_stellar_redshift` (or `args.plot`) is set.
    - The NNLS/grid summary print of a non-empty `lines_masked` array.
  - **Replay** (`check_rss_adopt_fit.py`): 15 calls in 9 chains, all bit-identical, none refused.
    - Paths covered: no master; a master; adoption; `stellar_redshift_only` with a template; CCF with `pm_strong_clusters` and engine 'both'; `nnls` with `max_stellar_sigma`; `grid` two-pass; `z_gas_input` with fixed velocity, continuum mask, `wspline` and direct names; `fit_NP=False` / `fit_PM=False` with a fixed stellar redshift; a failed CCF; 5 input errors.
    - Compared: tables, output spectra, stdout, RNG state and the run-seed counter.
- **`gas_width.correct_degenerate_best_groups`** (`src/gas_width_degen.rs`; not called within lvmdap). It reuses the validated `blend_groups` (with NaN separations continuing the group, as in Python), `group_window`, `aperture_error` and `aperture_flux` ports.
  - **Numerics.** `np.minimum` / `np.maximum` propagate NaN in the width cap. `np.argmax(|F|)` takes the first maximum.
  - **Cell assignment.** A float assigned into an integer column truncates; NaN raises `ValueError: cannot convert float NaN to integer`. A missing carrier column raises `KeyError`.
  - **Replay** (`check_gas_width_degen.py`): 16 cases on real fibre residuals, with 88 groups replaced and both error classes reached; all identical.
- **`dap_masking.detect_lvm_artifacts`** (`src/lvm_artifacts.rs`): exact port of the one- and two-pixel detector.
  - **Numerics.** The baseline uses `np.interp` over the pixel index, then `median_filter(mode='nearest')`. The pixel widths come from `np.gradient`. `np.maximum` / `np.minimum` / `np.sign` keep their NaN semantics, and the Gaussian expectations keep the reference evaluation order. The isolation windows use `ceil(3 sigma) + 2` pixels.
  - **Earlier port.** `preparation::detect_lvm_artifacts` is an earlier approximate translation. Its conditions and operation order differ, so it is not a validated port; it is kept only for its existing callers.
  - **Replay** (`check_lvm_artifacts.py`): 20 cases on real fibres with injected spikes, with 3347 flagged pixels and 8 error paths; all identical.
- **`magellanic_star_cleaning.fit_star_residual`** (`src/star_residual_fit.rs`; gated `openblas64` like `gaia_photometry`).
  - **NumPy layouts.** These decide the BLAS calls:
    - `np.column_stack` gives a C-ordered design matrix;
    - the SVD is `dgesdd` job 'S';
    - `u[:, keep]` is F-ordered, so `.T @ observed` is a row-major gemv (ddot at rank 1);
    - `vh[keep].T / singular[keep]` is F-ordered, so `@ t` is `cblas_dgemv(RowMajor, Trans)`;
    - `design @ covariance_factor` is `cblas_dgemm(RowMajor, NoTrans, Trans)`.
  - **Row norms.** Each row of squares is summed in order.
  - **Outcomes.** A LinAlgError returns None, as in the reference. An empty parameter list raises the `column_stack` ValueError.
  - **Replay** (`check_star_residual_fit.py`): 26 cases with real Gaia DR4 stars, the DESI cl-36 and cl-4 libraries and real fibres, all bit-identical. The cases are 23 fits (one rank-deficient), 2 None and 1 ValueError.
- **`magellanic_star_cleaning.clean_gaia_star_fibers`** (`src/gaia_star_clean.rs`; gated `openblas64`).
  - **Reused validated ports:** `fiber_radii`, `pairs`, `fiber_adjacency`, `neighbor_statistics`, `unit_vectors` and `fit_star_residual`.
  - **Neighbour arcs.** These are `rad2deg(2 arcsin(clip(norm/2, 0, 1)))`, with each norm summed in order over its three components.
  - **Ratio.** `np.median` is taken on the compare band.
  - **Output.** The verbose JSON follows `json.dumps` (`NaN` / `Infinity` / `null`), and the print order is preserved.
  - **Error order.** The reference error order is kept: `fiber_radii`, then `pairs`, then `load_rsp`, then `fiber_adjacency`, with the extinction table loaded at the first fit.
  - **Interface assumptions.** The catalogue `ra`/`dec` are taken as plain float columns (Gaia positions are never masked). The pt `fiberid` NumPy dtype name is passed in for the `KeyError` text.
  - **Replay** (`check_gaia_star_clean.py`): 21 cases on the four real binned SFrames with their real Gaia DR4 cache catalogues, 444 fibres cleaned. Flags, flux/error (bitwise), stdout and exceptions are all identical.
- **`magellanic_star_cleaning.clean_magellanic_star_fibers`** (`src/gaia_star_clean.rs`).
  - **Ported steps:**
    - the method check;
    - the footprint (`or` truthiness);
    - `exposure_geometry` and the `cloud_map_region` gate;
    - the footprint exposure check;
    - `acquire`, where any exception is printed as an unavailable catalogue;
    - the header `GDRCOADD FWHMMED` seeing. `isinstance(int, float)` admits bool, Python int and float, but not NumPy integers. A non-finite or non-positive value falls back to `gaia_star_seeing_arcsec`.
  - **Only refusal:** an uncached online Gaia query. `acquire`'s TAP path is not ported, and its `Unsupported` error propagates instead of being printed.
  - **Replay** (`check_magellanic_clean.py`): 16 cases on the four real binned SFrames (three outside the Magellanic footprint, LMC exposure 9379 cleaned), plus header-seeing variants. All identical, and the test is offline-safe.
  - **Real-data note.** The production cache entry for 9379 was fetched for query centre 81.6506580284 / −67.5483569275. The pinned `exposure_geometry` of the binned frame now gives 81.65056911 / −67.54841321, so the reference misses that cache entry and re-queries the archive (reference behaviour, unchanged). The first run of this test did exactly that: it made one anonymous public Gaia TAP query, and the downloaded scratch copy was deleted. The test now rewrites the QUERY metadata for the current centre and uses a closed local TAP URL.
- **`dap_clean_st_mw.mw_component` / `subtract_line_groups`** (`src/mw_line_groups.rs`; `clean_st_mw.rs` already holds `galaxy_mask`).
  - **`mw_component`.** It reproduces:
    - the cloud rule (`MWRULE` values with trailing blanks stripped, as astropy does);
    - `int(MWRESULT)` with Python's int/str/float/bool rules and error texts;
    - the `BEST_ELINES_*` MW-marker set with header truthiness;
    - the median |Hα velocity| per component, with the `pt['second']` selection for C02 and `min` over the dict.
  - **`subtract_line_groups`:**
    - lines are taken in column order;
    - the scalar `np.interp` LSF and the builtin `min(disp, limit)` set the width;
    - a missing or invalid e_flux masks ±3 widths and adds the line unconditionally, with the printout in insertion order;
    - for each `blend_groups` group, the profiles are summed in group order and the group is kept only if the aperture flux exceeds `n_sigma` times the aperture error;
    - kept groups add `(profile/flux*error)²` to the variance.
  - **Replay** (`check_mw_line_groups.py`): the pinned functions are extracted by AST (the module imports astroquery) and bound to the real `gas_width` and `dap_tools.eline`. It runs 14 `subtract_line_groups` cases on the real LMC frame 9379 (9025 line groups) and 39 `mw_component` cases on scratch FITS files. Everything is identical, including the arrays bitwise.
- **`dap_clean_st_mw.write_clean_frame`** (`src/clean_frame_write.rs`).
  - **Writing.** astropy `writeto` of the reopened file writes the unmodified headers and data unchanged. The port therefore copies the original bytes and patches the selected FLUX / IVAR (`divide(1, e², where=finite & >0)`, else 0) / ERROR / ERR cells, big-endian in the image dtype with NumPy's float64→float32 cast.
  - **Checks reproduced:**
    - the FLUX/SLITMAP row-count, exposure, fibre-order (science and `fibstatus == 0` inside `ny_range`) and IVAR/ERROR checks;
    - the wavelength check: `CRVAL1 + k*CDELT1`, the ×10e9 rescale below a median of 1, and `allclose(rtol=0, atol=|Δλ|·1e-4)`.
  - **Refused (Unsupported):**
    - scaled (BZERO/BSCALE) or integer images;
    - extensions with a shape different from FLUX;
    - broadcast-shaped assignments.
  - **Replay** (`check_clean_frame_write.py`): 26 cases on the four real binned SFrames plus ERROR / no-error copies. All 13 written files are byte-identical to astropy's, and the 13 error texts are identical.
- **`cube_gen.resample_frame` / `reconstruct_block`** (`src/cube_resample.rs`).
  - **resample_frame:**
    - searchsorted-right linear interpolation on the heliocentric-shifted grid, with squared weights for the variance;
    - the variance is `np.divide(factor**2, ivar, out=float64, where=valid)`, computed in the IVAR dtype (float32 in LVM frames) and then widened;
    - images are read in their stored dtype.
  - **reconstruct_block:** Gaussian-footprint accumulation in fibre/pixel order, with the reference's `where` / `divide` defaults and C `pow` for the Python-float powers.
  - **Refused:** flux unit conversion between different units (astropy.units). The factor is 1.0 only for the identical unit.
  - **Deferred:** `read_frame` (astropy units / SkyCoord) and `make_spatial_grid` (astropy WCS TAN projection) stay pending under the astropy.wcs deferral.
  - **Replay** (`check_cube_resample.py`): 18 wavelength blocks (in-range and beyond the frame range) on the four real binned SFrames, a user spaxel size, and a two-frame accumulation of 9379. 46.3M values are bit-identical.
  - **Note:** a 6101+6109 "pair" spans two distant fields (a 3044×2895 grid, about 32 GB per block). It exhausted memory on 24 Dec and is no longer used. The replay runs in a memory-capped scope.
- **`gas_cube_extractor.read_fit_elines_rss`** (`src/gas_elines_rss.rs`).
  - **Exact semantics:**
    - the `for line in f` / `f.readline()` interleaving, and `[:-1]` (it removes a real character at EOF without a newline);
    - universal newlines and `str.split()` whitespace (including U+001C..U+001F);
    - `ns = last_seg + 1` (the final segment is dropped), and list/dict aliasing while the segment id is unchanged;
    - dict keys with Python `1 == 1.0` equality, and `np.unique(np.concatenate)` with its int64 dtype when every wavelength list is a nonempty all-int list;
    - every error class in source order.
  - **`eval` scope:** `eval` runs in the module globals and function locals.
    - Tokens naming a resolvable object (builtins, keywords, module globals, function locals, the genexpr `v`; 266 names) are refused as Unsupported, as are expressions, complex numbers and literals the port does not claim (e.g. `01`).
    - Other identifiers (e.g. `nan`) raise NameError.
    - `#` starts a comment; an empty or sign-only token is a SyntaxError.
  - **Limits:** ints beyond 2**53 are refused.
  - **Difference (error ordering only):** invalid UTF-8 is reported as UnicodeDecodeError before parsing, whereas Python decodes in 8 KiB chunks and may raise an earlier parse error first.
  - **Replay** (`check_gas_elines_rss.py`): 436 identical-input files (34 handcrafted, 400 seeded fuzz, 2 OS errors).
    - 119 results are bit-identical, including the dtype.
    - 313 errors have the same class, across 8 classes.
    - There are 4 listed refusals and 0 mismatches.
  - **Drafts:** the node C draft was rejected (it does not compile and omits the interleaving, the ns quirk, aliasing and unique). The DeepSeek Flash answer was empty: the reasoning budget was exhausted at USD 0.010.
- **`gas_cube_extractor.get_gas_cube`** (`src/gas_elines_rss.rs`).
  - **Behaviour replicated:** the pinned function's first `get_slice` call raises `AttributeError: module 'numpy' has no attribute 'int'` under NumPy 2.x, before reading the slice config. The f-string and the deepcopy of the cube that precede it cannot fail for array inputs.
  - **Port:** every call returns that error with the identical message, reusing the validated `fit3d_radial::get_slice`. The rest of the body (median/gaussian filtering, smooth_spec_clip_cube) is unreachable and is deliberately not emulated.
  - **Replay** (`check_get_gas_cube.py`): 8 cases (4 cubes cut from the binned SFrames, 12 fibres × 400 waves, plus 4 synthetic). The reference and Rust messages are identical and the inputs are unmodified.
- **Float formatting fixes (24 Dec 2026).** None of these changes any validated result: the fixed cases were not hit before.
  - **`npcompat::py_repr_f64`:**
    - The problem: Rust's shortest-digit output breaks exact ties differently from Python's dtoa. For 1359694344624045.25, Rust gave `.3` and Python gives `.2`.
    - The fix: take the digit count from Rust's shortest form, then re-render at that precision with correct rounding (round-half-even).
    - Replay `check_py_repr_f64.py`: 115,423 values (random bits and magnitudes, 29,400 constructed ties, boundaries) are identical to `repr`.
    - Sampled regressions of 8 callers' replays (pyio, dump_rss_output, read_fit_elines, dap_info_hdu, gas_config, flux_elines_legacy, set_z_main, analysis_stats) were rerun unchanged and pass.
  - **`readers::np_str_f32`** (and `fit3d_rebin::py_repr_f32`, now delegating to it):
    - The old version used the float64 cutoff. NumPy 2.x `str(np.float32)` prints positionally only for 1e-4 <= |x| < 1e6 (compared in double), with Dragon4 unique digits.
    - Replay `check_np_str_f32.py`: 96,516 values, 0 mismatches.
  - **`load_LVM_rss` mean_flux log line:**
    - The pinned f-string formats `float(np.float32)`, i.e. the widened float64 repr, not `str(np.float32)`. For float64 FLUX it formats `str(np.float64)` (previously Rust `{:?}`, wrong at or above 1e16 and at ties).
    - Replay `check_load_lvm_rss_f64.py`: 20 rescaled-FLUX variants of the four binned SFrames (float64 ×1e30/×1e3/×1, float32 ×1e12/×1e20), all identical.
    - The 44-case pilot and its 7 negative controls were rerun and pass.
  - **BSCALE/BZERO/BLANK images (Claude, 24 Dec 2026):** `readers::read_any`, which every extension of both loaders goes through, now applies astropy's `_scale_data` to the stored values. CFITSIO's own double-precision scaling is switched off with `ffpscl(1, 0)` and restored afterwards.
    - Integer images become float64 when BITPIX > 16 and float32 otherwise. Float images keep their dtype.
    - `np.multiply(data, BSCALE, data)` and then `data += BZERO` run in that dtype, with weak scalars.
    - BLANK applies only to integer BITPIX, and NaN is set only when BLANK is truthy, so BLANK = 0 leaves the values as numbers. BLANK alone, with no scale cards, still forces the float conversion. A non-integer BLANK, or a BLANK on a float image, is ignored as in astropy; its VerifyWarning is not replicated.
    - Replay `check_load_lvm_rss_scaled.py`: 80 cases on the four binned SFrames, run through both loaders. They cover int16, int32 and uint8 with BSCALE/BZERO, BLANK (with NaNs injected), BLANK = 0, BLANK alone, float32/float64 FLUX and float32 IVAR with scale cards. 72 are identical and 8 are listed refusals.
    - Regression checks pass: pilot 44/44 with its 7 negative controls detected, and `check_load_lvm_rss_f64` 20/20.
  - **Unscaled integer FLUX (Claude, 24 Dec 2026):** NumPy promotion through both loaders is now replicated.
    - `np.nanmedian` of an int array is `np.median` (float64).
    - After the reset, `flux_scale` is the Python int 1, so integer FLUX and ERROR keep their dtype. Otherwise int × float gives float64. In `load_in_rss` it is always float64.
    - `np.abs` wraps at the signed minimum.
    - An integer LSF / 2.354 is float64, cast to float32 in `load_LVM_rss`.
    - The no-error fallback: `median_filter` keeps the dtype, the subtraction wraps, and `np.nanstd` is `np.var` with float64 accumulation.
    - Replay `check_load_lvm_rss_int.py`: 80 cases on the four binned SFrames, run through both loaders. They cover int16/int32/int64/uint8 FLUX on the reset and no-reset paths, the fallback on 12,401-pixel rows, int16 ERROR with -32768, and int16 LSF. 76 are identical and 4 are listed refusals. Regression checks pass: pilot 44/44 with 7 negative controls detected, scaled 72/80 with 8 refusals, f64 20/20.
  - **Listed refusals for `load_LVM_rss` / `load_in_rss`** (no LVM product uses them):
    - integer IVAR (`np.sqrt` gives float16, float32 or float64 depending on the dtype);
    - pseudo-integer images (uint16/32/64 and int8);
    - integer BZERO/BSCALE cards beyond 2**53;
    - integer values beyond 2**53, or a fallback row sum beyond 2**53. Below that bound the float64 sums are exact in any order, so NumPy's 8192-element buffering cannot change them. A negative control confirmed that the replay cannot tell buffered from whole-row summation at these magnitudes, which is why the bound is enforced.
- **`gas_tools.kin_rss_elines`** (`src/kin_elines.rs`).
  - **Imperfection replicated:** the pinned body tests `if sigma_val is not None:` before its own `sigma_val = sigma_val * __FWHM_to_sigma__`. `sigma_val` is not a parameter, so it is a local, and every call raises UnboundLocalError.
  - **Effects before the error, in order:** `resolve_random_seed`, the `print_time` line, `np.random.seed` (with its range ValueError) and legacy global seeding, the second clock read, the default out_file from `sys.argv[0]`, and `remove_isfile(out_file)`.
  - **Replay** (`check_kin_rss_elines.py`): 6 cases (explicit, run-level, clock and out-of-range seeds; existing, missing and default out_file). Stdout, exception, out_file removal and the next legacy RNG draws are identical.
- **`lvm-dap-bin-frame` = `_cmdline/bin_frame.main`** (`src/bin_frame.rs::bin_frame_main`, binary `src/bin/lvm-dap-bin-frame.rs`).
  - **Implementation:**
    - the Python 3.12 argparse parser via `py_argparse`, with the help text verbatim at 80 columns;
    - `type=int` with `int()` semantics (whitespace, underscores), and `parser.error` for radius < 1 and for `bin_sframe` ValueErrors;
    - the validated `bin_sframe` with its printed line;
    - other exceptions propagate (status 1).
  - **Build:** the binary is declared with `required-features = ["openblas64"]`, because `bin_frame` uses LAPACK. It links only when the NumPy OpenBLAS path is supplied, as the replay harness does. Featureless builds skip it.
  - **Replay** (`check_bin_frame_cli.py`): 18 argument vectors on a reduced copy of real unbinned frame 4297 (all HDUs and the full SLITMAP, 200 wavelength columns; owner frame opened read-only) and on binned frame 6109 (layout refusal). Exit codes, stdout, stderr and 6 written FITS files are byte-identical.
- **`dap_tools.read_LVMSIM_PT`** (`src/lvmsim_pt.rs::read_lvmsim_pt`).
  - **NumPy 2 promotion replicated:**
    - a float32 `x`/`y` divides by 3600.0 in float32;
    - the NumPy-scalar `np.cos` (libm) makes `ra` float64;
    - a Python-scalar `deccen` keeps `dec` float32 for a float32 `y`;
    - `fiberid` keeps the FITS big-endian dtype.
  - **Refused (`Unsupported`):** text `id` columns (Python gives `str` of the elements), empty tables, scaled or vector columns, and integer DEC beyond 2**24 in float32 arithmetic.
  - **Replay** (`check_read_lvmsim_pt.py`): 33 cases on FIBERID tables built from the 109 science-fibre offsets of binned frames 6109 and 3489, covering the formats E/D/J/I/B/K/L, integer and logical RA/DEC, slices, exposures and seven error classes. Bit-identical apart from 2 listed refusals.
- **`dap_tools.read_RSS_PT` and `read_MaStar_PT`** (`src/pt_tables.rs`). The whole astropy Table is returned as an ordered list of typed columns with their dtypes. FITS columns keep their big-endian dtypes, and text columns become `<U{repeat}`.
  - **Replicated:**
    - astropy's in-place column replacement (position kept, dtype replaced) and appended columns;
    - the bare try/except on `tab['fiberid']`;
    - row-index ids (RSS) and NumPy-scalar `str` ids (MaStar);
    - the int64 exposure column and Python slicing.
  - **Refused:** empty tables, scaled or vector columns, non-ASCII text.
  - **Replay** (`check_read_pt_tables.py`): 40 cases each on the real SLITMAP columns of binned frames 6109 and 9379, covering `id`/`ID` in seven formats, pre-existing columns, slices and error classes. Names, order, dtypes and values are identical apart from 2 listed refusals.
- **`dap_tools.load_LVMSIM_rss`** (`src/lvmsim_rss.rs`).
  - **Replicated:**
    - the ERR fallback `3 * np.nanstd(np.abs(flux)) * np.ones(shape)`: NumPy 2.3 `_nanvar` over the flattened array, with pairwise sums in the array dtype and both count divisions in float64 cast back. The float32 scalar times the float64 ones gives float64;
    - Python int/float arithmetic for the wavelength list and the header values;
    - weak-scalar `* flux_scale` (float32 stays float32);
    - astropy's value setter for CRVAL1/CDELT1/NAXIS1/NAXIS2, the two prints, and Python slicing.
  - **Refused:** integer or scaled images, non-2-D TARGET/ERR, non-numeric CRVAL1/CDELT1.
  - **Replay** (`check_load_lvmsim_rss.py`): 39 cases each on simulator-style files built from the FLUX/SKY/IVAR of binned frames 6109 and 3489 (a 400-column subset and the full 12401 columns, with and without injected NaNs). Arrays are bit-identical; `Header.tostring()` and stdout are identical.

## dap_tools.read_DAP_file (Claude, 23 Dec 2026)

- `src/read_dap.rs` reproduces the pinned `read_DAP_file`, including its astropy and packaging behaviour:
  - astropy 7.2 left `join` (unstable key sort, `_1`/`_2` renames, right row -1 for unmatched rows, mask only
    under the global masked flag);
  - packaging 26.3 `Version` comparison;
  - `np.isclose` and line-identifier normalization;
  - the wide-by-key pivot and the band/global metric merge.
  pyfits keeps the trailing blanks of string header values, so `OUTPROF`/`PRODVER` are compared after
  rstrip, as astropy does.
- Refused with `Unsupported` rather than approximated:
  - `GAS_SPATIAL_SEED` (needs `Table.read` with units and masks);
  - non-ASCII column names;
  - duplicate or float join keys (astropy row order is unspecified there);
  - undefined header values;
  - PRODVER parts beyond u128.
- Replay: tests/extra/check_read_dap_file.py on a real DAP 1.2.0 product (frame 6109, 1754 rows × 3755
  columns), its 300-fibre subset and about 25 derived variants (compact/tagged layouts, PRODVER 2.x, chunked
  and conflicting tables, error paths). Tables, masks, dtypes, units, stdout and warnings were identical in 27
  of 28 cases, with 1 listed refusal (`GAS_SPATIAL_SEED`) and 0 mismatches (runs/claude-audit-2212/read_dap_file.log).

## cube_io.load_3dcubegen_cube (src/cube_load.rs), 2026-12-24

- Exact port of the LVMCUBE (named-cube) path: statement order, error messages, dtypes and printed lines (returned as
  `log`). Input order: ROI → WCS → CRVAL3/CRPIX3 → CDELT3/CD3_3 → CUNIT3 → WAVE check → finite/increasing → linear →
  celestial → BUNIT factor → footprint → SLITMAP checks → LSF → headers.
- The PT `fiberid` column keeps the FITS big-endian dtype (`>i8`) in Python. Rust returns int64 values. Byte order is
  representation only, and the replay compares kind, size and values.
- pyfits keeps the trailing blanks of string header values. astropy strips them (BUNIT in the error message, CTYPE3,
  SPECSYS, CUNIT3), so the port strips them too.
- `WCS(header).has_celestial` is reproduced by the celestial-pair rule (RA/DEC, xLON/xLAT, yzLN/yzLT with one
  projection code). Other celestial-looking CTYPE forms are refused.
- Refused with `Unsupported` rather than approximated (decisions logged, item left open on these paths):
  - plain (non-LVMCUBE) cubes at `wcs.celestial.all_pix2world`: the RA/Dec need WCSLIB;
  - CUNIT3 other than "Angstrom" or empty. WCSLIB's unit parser rejects some astropy spellings: `AA` raises
    InvalidTransformError in WCS(header). Other length units need astropy conversion factors;
  - WAVE BUNIT other than the astropy Angstrom spellings;
  - scaled images and string-valued numeric cards.
- Replay: tests/extra/check_load_3dcubegen_cube.py. It uses cubes reconstructed by the pinned lvm-dap-3dcube-gen from
  binned SFrames 3489 and 6109 (39×41×12401), cropped variants and 31 header/data edits per frame. 82 cases were
  identical (wave, RSS flux/error, LSF, input mask, PT columns, rss/primary header card images, printed lines, error
  class and message), with 4 listed refusals (CUNIT3 nm/AA) and 163,286,018 values compared
  (runs/claude-audit-2212/cube_load/replay.log).

## cube_io.write_dap_parameter_cubes (src/cube_write.rs), 2026-12-24

- Exact translation of cube_io.py:571-760. The file is assembled in memory in the reference HDU order and written
  once (plain FITS, or gzip for `.gz`). Python streams through a temporary file and gzip-compresses it at level 4.
  The decompressed FITS stream is the compared product, because Python's gzip header records the random temporary
  file name, so the .gz container bytes cannot be reproduced. Temporary-file naming and atomic rename are I/O
  details with no effect on the product.
- `WCS(original).celestial.to_header(relax=True)` is emulated for RA---TAN/DEC--TAN with CDELT. These are the headers
  written by the pinned lvm-dap-3dcube-gen, themselves WCSLIB output. The rules were probed on astropy 7.2 / WCSLIB:
  - card images: WCSLIB text, with unpadded strings kept verbatim by astropy;
  - values at `%.14G` with ".0" appended;
  - LONPOLE: echoed when given, else 180 (0 at CRVAL2 = 90); LATPOLE = CRVAL2;
  - MJDREF = 0.0 and RADESYS = 'ICRS' by default; SPECSYS is appended when present;
  - |CRVAL2| > 90 raises InvalidTransformError.

  Refused (`Unsupported`):
  - PC/CD/CROTA/PV/PS, EQUINOX/EPOCH, DATE*, MJD* other than MJDREF = 0, other RADESYS values;
  - alternate WCS letters, other projections;
  - values needing exponent notation;
  - table meta lists or column keywords.
- Lone primary: `PrimaryHDU(header=hdr).writeto` strips EXTEND and does not add it back, and `fits.append` never
  rewrites the primary. The port writes no EXTEND either.
- Table meta: astropy places `Table.meta` scalar cards right after TFIELDS. A meta EXTNAME keeps its place, takes
  the new name and has no comment. These rules were probed and are replicated.
- pyfits (shared): keywords longer than 8 characters become HIERARCH cards as astropy formats them:
  - `HIERARCH KEY = value`, with the value padding stripped;
  - one character over 80 drops the space before `=`; more raises ValueError.

  This was a latent gap of the `_make_parameter_hdu` port, reached only with at least 1000 planes (NAME_1000).
  Regressions rerun identical: check_make_parameter_hdu, check_load_3dcubegen_cube, check_set_z_main,
  check_magellanic_clean and check_read_dap_file.
- The missing secondary id raises `KeyError: np.str_('…')`, because the identifiers come from np.char.strip.
- Units: the API takes `str(column.unit)` per column, as Python sees them after astropy parsing. Units follow
  product_parameter_tables renames (component_column), as astropy's rename_column keeps them.
- Replay: tests/extra/check_write_dap_parameter_cubes.py. Inputs:
  - the LVMCUBE from the pinned cube_gen on binned SFrame 6109 (60-pixel wavelength crop) and its PT from the pinned
    load_3dcubegen_cube;
  - RSP/COEFFS/NP_ELINES_B/R/I tables from a real production DAP product (6109, 1105 spaxels), plus a sparse
    NP_ELINES_R_SEC built from them;
  - the product primary header and INFO table, and synthetic AVG/GAIA/step-3 tables.

  Results: 16 of 16 cases identical. The 8 products (full/compact, precision 64/32, .gz, MWRESULT, no primary,
  PM_ELINES under compact) match byte for byte, 323,501,760 bytes in all. The 8 error paths match in exception
  class and message (runs/claude-audit-2212/cube_write/replay.log).

## local_runner.write_exposure_catalog (src/local_runner.rs, src/py_csv.rs), 2026-12-24

- Exact translation of local_runner.py:68-101, with Python 3.12 `csv` (excel dialect) ported from CPython
  `Modules/_csv.c` and `Lib/csv.py`:
  - reader: the full state machine, an end-of-line event per line, lines split as with `newline=''`, the EOF
    pending-record rule, the 131072 field limit, and NUL as an ordinary character;
  - DictReader: fieldnames from the first record, blank rows skipped, restkey None, restval None, duplicate names
    keeping the last value;
  - DictWriter: extrasaction='raise' with Python's message, QUOTE_MINIMAL, doubled quotes, `""` for a single empty
    field, and "\r\n". After a writerow error the destination keeps the header line, as in Python.
- Refused (`Unsupported`), all edge inputs:
  - non-UTF-8 catalogues (the UnicodeDecodeError text is not replicated);
  - str() of Undefined/complex header values;
  - two or more unknown row keys at once: Python's message lists a set whose order depends on string hash
    randomisation, so no exact output exists.
- The ValueError message prints `catalog` as given. Python prints `str(Path)`, which normalises the path (for
  example "./a" becomes "a"); callers pass normalised paths.
- Replay: tests/extra/check_write_exposure_catalog.py. Inputs: the pinned seed catalogue with the 4 binned SFrame
  headers (6101 matches one row, the others raise), the SEED_CATALOG fallback, 7 header variants and 29 crafted
  CSVs covering every reader, DictReader and DictWriter branch. 46 of 46 cases identical: outcome, error class and
  message, and destination bytes (runs/claude-audit-2212/exposure_catalog/replay.log).

## local_runner.run_prepared and run_command (src/local_runner.rs), 2026-12-24

- Exact translation of local_runner.py:27-50 and 104-205.
  - `run_command`: prints `shlex.join` (shlex.quote: ASCII `\w@%+=:,./-` safe, `'"'"'` escaping), flushes, then
    runs the child with exactly the given environment. A killed child returns the negative signal number. A
    missing executable raises FileNotFoundError after the command line has been printed.
  - `run_prepared`:
    - YAML via the ported safe_load and write_yaml; a non-mapping YAML raises `'<type>' object has no attribute
      'get'`;
    - Cloud and pointing-note rewrites force a single pass; an empty or whitespace OBJECT gives a single pass;
    - `mkdir(exist_ok=True)` semantics, including FileExistsError when the path is a file;
    - the .gz then .fits first-pass lookup and the refit checks, with Python's messages and return values;
    - `TemporaryDirectory` as `<gettempdir()>/tmpXXXXXXXX` with mode 0700, removed afterwards.
- `bin_dir` is a parameter: the Python original uses `Path(sys.executable).parent`, the directory of the DAP
  commands. The random temporary name differs from Python's, as it does between any two Python runs.
- `gettempdir()` is TMPDIR when it is a directory, else /tmp. Python's longer fallback list (TEMP, TMP, /var/tmp,
  /usr/tmp, cwd, with a writability probe) is not replicated.
- Replay: tests/extra/check_run_prepared.py, on binned SFrames 6101 (Local Volume row) and 3489 (no row), the
  pinned generic YAML and the seed catalogue. The DAP and cleaner are shell stubs that log their argv and the
  catalogue they receive; the real commands are separate ledger items. 23 of 23 cases are identical (return value
  or exception text, stdout, stderr, stub log, every output file) (runs/claude-audit-2212/run_prepared/replay.log).

## local_runner.main (src/local_runner.rs), py_json.loads (src/py_json.rs), argparse required options, 2026-12-24

- `local_runner.main` is translated exactly from local_runner.py:207-292.
  - Parser: the pinned parser (help verbatim at 80 columns, usage wrapped by `wrap_usage`). It has the three
    required options, the `choices` check (3.12.16 prints `choose from compact, full`, without quotes) and the
    `type=int` check.
  - Error order is Python's: the catalogue-directory `parser.error`, the generic YAML (a non-mapping is a
    `parser.error`), then config.update in Python's key order, then `mkdir(parents=True, exist_ok=True)`.
  - Commands run in Python's order: set-z through `run_command`, then `lvm-dap-pointing-type` through
    `subprocess.run(stdout=PIPE, text=True)` (universal newlines, stderr inherited), then `json.loads` of its
    output and `run_prepared`.
  - Exceptions from a non-dict classification or a missing `type` key keep Python's TypeError and KeyError texts.
- Paths follow Python's pathlib exactly:
  - `str(PurePosixPath)` normalisation, joins with `/` and `.name`;
  - `Path.expanduser` with HOME, refusing `~user` forms and a missing HOME as Unsupported;
  - `Path.resolve()` as the 3.12 `posixpath.realpath` (`_joinrealpath` with its `seen` map, then abspath and
    normpath), with the RuntimeError for a symlink loop;
  - the `Path.mkdir` recursion.
  - `run_prepared` now builds its paths with the same pathlib joins. The run_prepared replay is still 23/23.
- `root` (`Path(__file__).resolve().parents[2]`), `bin_dir` (`Path(sys.executable).parent`), `os.environ` and
  `SEED_CATALOG` are parameters.
- `py_json.loads` translates the CPython 3.12 C scanner (`_json.c`):
  - its error texts and code-point positions, the number grammar with backtracking, surrogate pairs, NaN and
    Infinity, the BOM error, and the dict rule for repeated keys (first position, last value).
  - Refused as Unsupported: integers outside i64, lone surrogates (not representable in a Rust String) and
    nesting deeper than 200 (Python raises RecursionError near its C limit).
- `py_argparse::Parser` has a new `required` list (required options). The missing-argument error lists the
  missing positionals first, then the missing required options. This is Python's registration order for parsers
  that register their positionals first, as the pinned local runner does. Existing parsers pass `&[]` and behave
  as before.
- Replay: tests/extra/check_local_runner_main.py.
  - json.loads: 3067 documents (68 fixed, 3000 random token strings). 3066 identical, of which 2947 are errors;
    1 is the documented lone-surrogate refusal.
  - main: 43 cases on binned SFrames 6101 and 3489, with stub DAP commands. All identical: result, stdout,
    stderr, stub log and every file (runs/claude-audit-2212/local_runner_main/replay.log).
  - Regression replays, all identical: run_prepared 23/23, yaml_edit 129 vectors, info_yaml 56, set_z 180,
    bin_frame CLI 18.

## pointing_type.classify and main (src/pointing_type.rs), py_json.dumps, 2026-12-24

- `classify` translates pointing_type.py:187-269 exactly.
  - `number()` of the header values (bool/int/float/str; a missing or undefined value gives NaN), the
    no-pointing dict, and the Cloud footprint from the ported `cloud_map_region`.
  - EXPOSURE through `str(...).strip()`; the cache parent made with `mkdir(parents=True, exist_ok=True)`; the
    `with_suffix(suffix + '.lock')` lock file (append mode, `flock(LOCK_EX)` via `File::lock`), including the
    ValueError for an empty name; the catalogue or `SEED_CATALOG` read with the ported csv.DictReader.
  - The exposure-number pass and in_table's per-row lookups raise Python's KeyError and AttributeError in
    Python's order.
  - The appended row follows Python's key order and csv text of each value (str, repr of floats, '' for
    missing). It is written through `gaia_live.atomic_write`, with DictWriter's ValueError for fields not in
    the header.
- `main`: the pinned parser (required `--catalog-cache`, `type=float` with Python `float()` text rules), the
  default radius from GENERIC_YAML, the radius and z_max `parser.error` checks, `fits.getheader` and
  `json.dumps(result, allow_nan=False)`.
- `in_services` (SIMBAD/NED over the network) is a separate ledger item and a parameter here. Its exceptions
  that main catches (DALServiceError, RequestException, astroquery TimeoutError, RemoteServiceError) are passed
  as `Err("Network: <str(exc)>")`; main then prints Python's stderr line and returns other_result('none') with
  its note.
- `py_json.dumps` translates the C encoder: ', ' and ': ' separators, ensure_ascii escapes (lowercase \uXXXX,
  surrogate pairs), float repr, and the allow_nan ValueError text.
- Refusals (Unsupported):
  - a header value without a Python str() (fits Undefined);
  - a catalogue candidate whose name is missing (a None name from a short row);
  - a non-UTF-8 catalogue;
  - an os.replace or unlink failure inside atomic_write (Python's two-filename OSError text).
- Replay: tests/extra/check_pointing_type_classify.py. 59 of 59 cases identical (result, stdout, stderr,
  services-stub calls, every file including the written cache CSV and lock file). Inputs: the four binned
  SFrame headers and edited copies, and the seed catalogue with edited copies. The services cases use a
  pointing 0.05 deg off NGC1365, so the table has no match
  (runs/claude-audit-2212/pointing_type/replay.log).

## dap_core.parse_dap_arguments (src/dap_args.rs), argparse nargs='?', 2026-12-24

- Exact translation of dap_core.py:2341-2580.
  - First pass: `parse_known_args` on the static parser (help verbatim at 80 columns, usage built from the
    actions).
  - YAML: `# Reading configuration` line, safe_load, the dictionary check, `lvmdap_dir`, the two `stellar_ccf`
    pops.
  - Gaia options: added with SUPPRESS defaults, both underscore and hyphen spellings.
  - YAML keys: `set_defaults` for keys that name an existing option (the existing-option set is taken before
    the loop), `add_argument('--key', default=value)` for the others, with `..` replaced by `lvmdap_dir` in
    string values; then `--flux-scale` (np.float64, nargs=2, metavar min max), with argparse's conflict error.
  - Final `parse_args`:
    - conversion at take_action time in command-line order: str_to_bool, np.int64 with its uncaught
      OverflowError, int, float, np.float64, and choices with the 3.12.16 `choose from a, b` text;
    - namespace insertion order: action defaults, then parser defaults, then new SUPPRESS dests in first-action
      order;
    - the unseen string-default conversion (`action.default is getattr(namespace, dest)`, tracked through
      default-object identities) before the "required" error;
    - then the "unrecognized arguments" error with the full dynamic usage.
  - After parsing: resolve_pilot_fit and worker_count with `str(value)` semantics; `print(cmd_args)`;
    `print(args)` as the Namespace repr (`**{...}` for non-identifier names); the debug pprint lines; the
    `plot == 1` message.
- `sys.excepthook = _no_traceback` is reported as `hooked`. `matplotlib.use('TkAgg')` has no counterpart.
- Refused (Unsupported): two given actions sharing a dest, non-ASCII attribute names (`str.isidentifier`), and an
  option with an empty dest.
- `py_argparse` changes:
  - `nargs='?'` (`OPTIONAL`: the `(A?)` match, const when no argument);
  - `Parsed.order` (first take_action order);
  - `parse_raw`, which returns the missing required names instead of raising, so the caller can run Python's
    final action loop first.
  - `parse_ex` keeps its previous behaviour.
- Replay: tests/extra/check_parse_dap_arguments.py. 78 of 78 argument vectors identical (namespace names and
  value reprs in order, stdout, stderr, excepthook). Inputs: the 12 shipped DAP YAMLs, 29 edited copies of the
  2.1.6 configuration, and a binned SFrame path (runs/claude-audit-2212/parse_dap_arguments/replay.log).
  Regression replays, all identical: local_runner.main 43, pointing_type 59, yaml_edit 129, info_yaml 56,
  set_z 180, bin_frame CLI 18.

## scipy.spatial.cKDTree (src/ckdtree.rs) and gas_cube_extractor.get_cs_map, 2026-12-24

- `cKDTree` transcribed from the scipy v1.17.0 sources (`build.cxx`, `query.cxx`, `distance.h`, `_ckdtree.pyx`):
  - construction for every leafsize/compact/balanced option, including the sliding-midpoint and collapsed-bounds
    paths;
  - the GNU libstdc++ `nth_element` (introselect, median-of-three, unguarded partition, heap select, insertion
    sort), `partition`, `min_element` and `max_element` element orders;
  - the k-NN query for p = 2 with no periodic box: node priority queue, bounded neighbour heap, `eps`, the
    distance bound, and the four-accumulator squared distance.
- Tie resolution between equidistant points therefore matches scipy. Other p norms, `boxsize`, and the other
  query types are not ported.
- `get_cs_map`:
  - `fits.open(...)[0].data`; `data > 0` points and `data < 9999` queries in row-major order, compared in the
    native dtype;
  - `griddata(method='nearest')` (NearestNDInterpolator: NaN where nothing is found, float64 output), `reshape`,
    and `* good_pix_mask.astype(int)`.
  - Python's errors are replicated: missing file, no data, 1-D and 3-D unpacking, reshape, incompatible mask.
  - Refused (Unsupported): scaled FITS images (BZERO/BSCALE/BLANK) and masks that need broadcasting.
- Replay: tests/extra/check_cs_map.py (runs/claude-audit-2212/cs_map/replay.log).
  - cKDTree: 496 tree/query cases (365,454 neighbours) on real SLITMAP fibre positions of the four binned
    SFrames, pixel grids, hexagonal lattices, duplicates, and 3-D/5-D sets. Index permutation identical,
    distances bitwise identical, neighbour indices identical.
  - get_cs_map: 137 calls on cont_seg_all segmentations of real Halpha maps, with dtype, gzip and error
    variants. All bitwise identical, error texts included.

## gas_cube_extractor._main (src/gas_cube_main.rs), textwrap and argparse help (src/py_help.rs), 2026-12-24

- The pinned module cannot be imported. `from lvmdap._cmdline.dap import N_MC` raises ImportError (dap.py
  defines `N_MC` only inside `_main`), and matplotlib is absent. The port is therefore `_main` as a function:
  `N_MC` and `CWD` (the import-time `os.getcwd()`) are caller-supplied, and the replay uses N_MC = 20 on both
  sides. The `lvm-dap-gas-cube-extractor` entry point itself stays PENDING.
- Replicated, in order:
  - argparse, with the help text generated at the terminal width;
  - the excepthook switch and the debug pprints;
  - the emission-line list (universal newlines, `split()`, `float`, IndexError/ValueError);
  - `os.walk` (scandir errors ignored, no symlinked directories followed), sorted;
  - the per-cube checks and messages and the four-outputs skip;
  - the cube read (`cube[1]` IndexError, the `gaussian_filter` rank RuntimeError);
  - `get_wave_from_header` KeyErrors for the cube (axis 3) and the output RSS;
  - the `(nan_to_num(cube) != 0).any(axis=0)` mask, `get_cs_map`, and `get_gas_cube` with its NumPy 2 `np.int`
    AttributeError, where every complete run ends.
- The error cube's `gaussian_filter` values are never used before that exception, so they are not computed; only
  the call's input checks are evaluated.
- Refused (Unsupported): integer cubes, header-only HDUs, unreadable FITS, non-UTF-8 lists or file names, and
  `%` in help texts.
- `py_help`:
  - `textwrap.wrap`/`fill` with the default TextWrapper: the `wordsep_re` split transcribed for ASCII text
    (whitespace runs, em-dashes, words cut after a letter-hyphen-letter), `_wrap_chunks`, and the
    break-on-hyphen long-word rule;
  - argparse `HelpFormatter.format_help` (3.12.16: every option string with its arguments, help position
    min(24, ...), sections, blank-line collapsing).
  - Non-ASCII text is refused.
- Replay: tests/extra/check_gas_cube_main.py (runs/claude-audit-2212/gas_cube_main/replay.log). 51 argument
  vectors identical (outcome, stdout, stderr, excepthook).
  - The workspace comes from the four binned SFrames: cubes 240 px around Halpha, and cont_seg_all
    segmentations.
  - Help is checked at 60/80/132 columns with four CWD strings, including hyphen and long-word wrapping.

## gas_tools.detect_create_ConfigEmissionModel: verification on binned SFrames, 2026-12-24

- The port (43934a9) had stayed below VERIFIED because its crossmatch branch inherited the `list_eml_compare`
  tie refusal. D8 resolved that refusal (replicated argsort).
- check_gas_config.py now takes an optional binned-frame root. It adds 16 calls: the two brightest-Halpha
  fibres of each of the four binned SFrames, in an Halpha window and an Hbeta-[OIII] window. These use the
  crossmatch against the shipped LVM long list, the redshift scan (-0.002..0.002) and sort_by_flux. Each call
  has its own label, so every config file is compared.
- Result: 36 calls identical (33 returns, 3 identical errors/None), 35 config files byte-identical, stdout
  identical (runs/claude-audit-2212/detect_create/replay.log).

## cube_gen.read_frame (src/cube_frame.rs)

- Replay tests/extra/check_read_frame.py, 63 files: the four binned SFrames, cropped copies (600 columns), and
  copies altered for each check (missing HDU, unequal shapes, SLITMAP rows, no usable fibres, WAVE length/value,
  float64 WAVE, CRVAL1 in the primary header or absent, decreasing grid, CTYPE1 AWAV/FREQ, SPECSYS HELIOCEN in
  FLUX or primary, HELIORV_SCI/HVCOR int/text/bad text/absent/below -c, no BUNIT, RA below 0 and at or above
  360). 59 identical: rows, RA/Dec, wave and shift bits, str(flux_unit), wave_type, header keyword sequence and
  every error text.
- Refused (Unsupported): unit strings other than `Angstrom` (CUNIT1, WAVE BUNIT) and FLUX BUNIT other than
  `erg / (Angstrom s cm2)`. These need astropy.units parsing and scaling, which is not ported (4 cases).
- Header representation: pyfits keeps long-string CONTINUE cards as separate cards (written back verbatim),
  while astropy folds them into one card. The replay compares the keyword sequence with CONTINUE folded.
- RA follows `Longitude._wrap_at(360 deg)`: floor_divide wraps and the two rounding fix-ups, only when a value is
  out of range.
- The module is built with the `openblas64` feature, like bin_frame (its SLITMAP reader).

## dap_clean_st_mw.galaxy_redshift (src/clean_st_mw_redshift.rs)

- Replay tests/extra/check_galaxy_redshift.py: 56 calls in 13 scenarios. They cover the real Local Volume seed
  catalogue (813 rows) and its cache built over successive calls, plus hand-made caches (no target column, short
  row, bad/empty/nan/underscore redshift, is_lv false, empty file, extra fields, quoted fields, CRLF). All 56 are
  identical: result bits or exception text, SIMBAD/NED calls in order with their criteria, and cache bytes after
  every call.
- SIMBAD and NED are caller-supplied, deterministic stubs (no network). Masked values are astropy MaskedColumn
  entries.
- Refused: non-ASCII targets or catalogue fields (`str.casefold`/`str.upper` beyond ASCII). None occur in the
  catalogue.

## dap_tools.get_DAP_tab (src/get_dap_tab.rs)

- Replay tests/extra/check_get_dap_tab.py on a real legacy product (DAP 1.2, exposure 6109, 1754 fibres, read
  only): 13 cases, all identical. Compared: every column (name, order, dtype, mask, data bits) and stdout, or the
  exception text. Cases: whole product with kel_ext 0/1 and verbose; 300-fibre subsets with fibres missing from
  RSP, NP bands, PE, KEL and COEFFS (masked joins); NaN/zero/negative wl and non-eline rows; missing or existing
  rename columns; no positive wl (UnboundLocalError); kel_ext 1 without KEL.
- Fixed in the shared `read_dap::rename`: the astropy KeyError text is `repr(msg)` (single quotes). The
  read_DAP_file replay compares exception classes only and still passes (28 cases, 27 identical, 1 listed
  refusal).
- Refused: non-text `model`, and float32 or text `wl` / `id_rsp` columns. None occur in DAP products.

## dap_tools.read_rsp (src/read_rsp.rs)

- Replay tests/extra/check_read_rsp.py on all 338 real DAP 1.2 `.rsp.txt` tables (DR20 analysis, read-only) and
  16 variants. 347 identical: column names, dtypes, value bits and `meta['comments']`. 7 listed refusals.
- astropy 7.2's guessing ends at `NoHeader` for these files (read trace checked). The port replicates that
  reader: `splitlines`, the `\s*#` comment rule and `meta['comments']`, the csv split with skipinitialspace and
  " \t" stripping, and the int64 → float → str converters.
- Refused: inputs where another guessed format or an unported path could apply. These are a text first data line
  (Basic), a comma in the first comment (CommentedHeader), quotes, `|`/`\`/ECSV/Daophot markers, inconsistent rows,
  `BAD`/empty fields (fill values/masks), text columns and underscores.

## Legacy _cmdline auto_rsp_elines_rnd copies (src/legacy_rsp_rnd.rs)

- One port of the shared body:
  - `LegacyRnd::V120` covers dap_v120, dap.251218, dap.back and dap_joshua. Their bodies are AST-identical; the last
    three lack the unused `bin_AV` parameter, which matters only for positional calls past `SPS_master`.
  - `LegacyRnd::Sim` covers sim_spec_rsp, which also forwards `lvmdap_dir` in both calls.
- Order kept:
  - `ssp_nl_fit_file` defaults to `ssp_file`;
  - `cc_redshift_boundaries` is None only when `delta_redshift == 0`;
  - autodetection (`detect_create_ConfigEmissionModel`, chunks=4, the fixed keywords) and the three writers;
  - the first fit, forwarding `SPS_master` and `SN_CUT`;
  - the refinement detection on `output_spectra_list[0] - output_spectra_list[1]`;
  - the second fit, without `SPS_master` or `SN_CUT`;
  - the unconditional banners.
- **`StellarSynthesis::output_spectra_list`** (new field in src/synthesis.rs):
  - Python keeps the array objects of the list's last build: `ssp_init` builds it from the arrays it resets, and
    `resume_results` rebuilds it.
  - Below the S/N cut without verbose, `resume_results` never runs, so the list still holds the `ssp_init` arrays
    (the initial `orig_flux_ratio` and zeros), not the final spectra.
  - The refinement detection reads that stale list, and the Rust field reproduces it. A direct expression on the
    final state differed in the replay (case 7) until the field was added.
- **Replay:** tests/extra/check_legacy_rsp_rnd.py on real fibres of the 6109 frame with the DESI cl-36/cl-4
  templates.
  - 12 cases: predefined config, autodetect with and without refine, `delta_redshift` 0, cwd output, `fit_gas`
    False, below the cut, the `SPS_master` chain, sim_spec_rsp, cl-4, and `plot=None`.
  - Compared bit for bit: state, master identity, stdout, every written file and the next RNG draw.
  - Result: 11 identical (10 ok, 1 TypeError) and 1 refusal.
- **Reference imperfection kept:** the wrapper's default `plot=None` raises TypeError in `_fit_AV` (`self.plot > 0`).
  The real `_main` callers pass `args.plot`.
- **Refused (Unsupported):**
  - None `w_min`/`w_max` or None redshift bounds in a detection branch (TypeError in Python);
  - `config_file` None without `fit_gas`;
  - (24 Dec 2026: the dap.231118/231124 copies, `LegacyRnd::Old`, are now ported; see below.)
- **dap.231118 / dap.231124 (`LegacyRnd::Old`, 24 Dec 2026).** The two copies are textually identical. They call the
  pyFIT3D `auto_ssp_elines_single_main(..., sps_class=StellarSynthesis)` without `SPS_master`/`SN_CUT`/`lvmdap_dir`.
  - New `synthesis::auto_ssp_elines_single_main_stellar`. The lvmdap constructor runs with the driver's keywords
    (`R_V`/`extlaw` None, so 3.1/'CCM'; `verbose` False). Then come the StPopSynt `non_linear_fit`,
    `calc_SN_norm_window` and SFH loop.
  - Method resolution: on this object only `_MC_averages` (called inside StPopSynt `ssp_fit`) and
    `output_coeffs_MC_to_screen` resolve to the lvmdap overrides. `ssp_fit` now dispatches `_MC_averages` by class
    (pyFIT3D objects are unchanged).
  - **Reference imperfection kept:** StPopSynt `output_to_screen` prints `<AGE>`/`<MET>` from attributes that lvmdap
    `_MC_averages` never sets, so they print the int 0 of `ssp_init` (`0.0000`).
  - The snapshot `_main`/`_dap_yaml` never reach this function under NumPy 2 (`np.float`). It is replayed directly.
  - Replay (check_legacy_rsp_rnd.py cases 12-21, both copies): predefined config, autodetect with and without
    refine, `delta_redshift` 0, `fit_gas` False, cwd output, cl-4, `plot=None` and a None-bound detection.
    9 identical bit for bit (1,461,734 values: state, RNG continuation, stdout, written files) and 1 refusal
    (None redshift bounds; TypeError in Python, as for the other copies).

## dap_v120._main (lvm-dap-outdate) (src/dap_v120_main.rs)

- Replicated end to end:
  - the argparse parser, including the help, the np.float64 positional `sigma-inst` (converted when
    `consume_positionals` takes it, via the new `py_argparse::Parser::parse_ex_with`), tuple metavars in the
    help/usage (`py_help::HAct::with_metavar_tuple`), choices, and int64/float64 errors;
  - the `--debug` pprints and the `_no_traceback` hook;
  - the output names (`os.path.join`), `--clear-outputs` and the clock seed;
  - the single and RSS branches with every writer.
- RSS branch: `y_ratio` is carried from `SPS.ratio_master`. The bare `except:` around `output` sets the 22
  attributes to NaN and writes again; the second error propagates.
- Kept imperfections:
  - the guided-sigma branch is dead (`is_guided_sigma = False`);
  - `--n-mc`, `--ext-curve`, `--RV` and `--verbose` are parsed and ignored;
  - `model_spectra` is collected and never used.
- OPEN (degenerate input): a 3-column spectrum file that is not (id, wave, flux) makes the flux column the
  wavelengths (reference `read_spectra` usecols=(1, 2)). The selection is then empty. The reference continues
  through `rsp_single_fit` and raises `ValueError` in `fit_elines_main.redefine_max_flux` (empty flux); Rust
  stops earlier with `Wls(Shape)` (`fit_wls_invmat` refuses empty input). Both runs end in an error, but the
  error class differs, so this case stays open.
- Found while investigating that case: `emission_rnd_fit::redefine_max_flux` reported the empty-flux NumPy
  ValueError as `FitError::Shape`. It now carries the message ("zero-size array to reduction operation
  maximum/minimum which has no identity", `FitError::Value`), and the stellar gas fit forwards it as
  `SynthError::Value`. Only the error label changes; no numerical path does.
- Refused (Unsupported):
  - `--plot` other than 0 (D8);
  - float32, integer-wavelength and non-2-D RSS frames (same as the verified pyFIT3D RSS driver);
  - a clock seed outside [0, 2**32).
- `V120MainResult::next_draw` exposes the generator after `_main`, so the replay can compare the next
  `np.random` draw.
- The `_main` copies in dap.251218.py, dap.back.py and dap_joshua.py are AST-identical to dap_v120._main. Their
  module constants, imports and `_no_traceback` are the same; their `auto_rsp_elines_rnd` differs only by the
  unused `bin_AV` keyword. All four are served by `dap_v120_main`. Replay with V120_MODULE set to each file:
  9/9 cases identical each (argparse, single autodetect, RSS with error file, NotImplementedError).

## pyFIT3D.common.io ReadArguments / readFileArgumentParser (24 Dec 2026)
- Fixed: `pyio::convert_arg_line_to_args` split with Rust `split_whitespace`. Python's `str.split()` also
  splits on `\x1c`–`\x1f`, so it now uses `py_isspace`. Found by the fromfile replay; check_pyio.py is still
  identical.
- `ReadArguments`: `eval` conversions are modelled for Python literals only. Other expressions (names,
  arithmetic) are refused. Verbose output that would print the identity lambda's address is refused. The base
  class without a subclass raises the reference TypeError (no subclass exists in 2.1.6).
- `readFileArgumentParser`: `fromfile_prefix_chars` is supported through `read_arguments::parse_args_fromfile`.
  Non-UTF-8 argument files (surrogateescape) and nesting beyond 100 levels are refused.

## lvmdap.fiber_parallel fiber_results / _start_worker / _fit_worker / _limit_native_pools (24 Dec 2026)
- `fiber_results` with more than one worker evaluates the fibres in index order in the worker context: stdout
  discarded and memory profiling off. The rows are yielded in index order, as the ordered fork pool yields
  them. This equals the pool when the fit depends only on its index and on shared state it reads but does not
  write. `fit` is a Rust `Fn`, which cannot mutate captured state without interior mutability. Python's forked
  workers write to private copies, so a fit that mutates shared state is schedule-dependent in Python itself.
- `_start_worker` (stores the fit in a module global) is the closure capture. `_fit_worker` sets the thread
  variables and `LVMDAP_MEM_PROFILE='0'` only in the child, so the Rust parent environment is not changed. Its
  threadpoolctl/_limit_native_pools step limits a worker's own pools, so it is not applied to the Rust parent.
- The `# MEM {stage}: ... peak PSS=` figure is sampled from the Rust process, after each fibre (no workers
  exist). Python samples the parent and its workers every 0.1 s. The figure is diagnostic and differs between
  runs; the line format is identical.
- `_limit_native_pools` (src/native_pools.rs) uses dlopen with RTLD_NOW|RTLD_NOLOAD|RTLD_LOCAL, the mode
  ctypes passes.
- Replays: tests/extra/check_fiber_results.py (15 cases, real fork pool, 6109 binned SFrame) and
  check_native_pools.py (6 synthetic maps + real process).

## lvmdap.cmapCLC / cmaps_CLC colour maps (24 Dec 2026)
- matplotlib is not installed in the py312 validation environment. The reference values come from an existing
  interpreter that has it (matplotlib 3.11.2), run read-only with `-B -E -s` and PYTHONDONTWRITEBYTECODE; nothing
  was installed or modified. `$MPL_PYTHON` selects the interpreter (tests/extra/check_cmaps.py).
- Ported: `LinearSegmentedColormap` LUT creation (`_create_lookup_table`, gamma 1) and `Colormap.__call__` for
  float/int arrays with `bytes`. Refused: `alpha`, masked arrays and the scalar-tuple form.
- Replay: 139,740 values (LUTs and calls, float bits and uint8) and 8 error cases identical.

## lvmdap.analysis.plotting contours_from_pdf / build_comparison_table (24 Dec 2026)
- `contours_from_pdf`: SciPy 1.17 `brenth` ported (Python checks, NaN guard, C solver). The call sequences
  and roots are identical in the replay.
- `build_comparison_table`: the pandas 3.1 subset it uses, for a unique index and int64/float64 columns.
  Duplicated index keys, and duplicated column names in a reindexing alignment, are refused. pandas is absent
  from py312; the reference runs read-only under the existing lvmdap-2.1.5 interpreter (pandas 3.1.2).
- Kept imperfection: `filter(like=label)` is a substring test, so with labels 'DAP'/'mDAP' the other table's
  columns enter the residuals (sorted-union columns, all-NaN differences). The replay shows it.

## lvmdap.io.read_iso (24 Dec 2026)
- pandas 3.1 parses floats with fast_float, so the values are correctly rounded; out-of-range values become
  +-inf or 0. Rust's `str::parse::<f64>` gives the same bits (14 files, including 1,754 rows of real 6109 RSP
  values in repr form and the edge tokens).
- Refused (Unsupported): columns pandas leaves as str/bool/uint64, and names without '.gz' (pandas then parses
  the compressed bytes). The replay replaces the reference text of the '.gz'-less case by 'Unsupported'.
- No isochrone file exists in the reference tree or the handoff; the inputs are isochrone-layout gzip files built
  from real DAP values.

## pyFIT3D.common.gas_tools.kin_cube_elines (24 Dec 2026)
- `src/kin_cube_driver.rs` runs the verified `kin_cube_elines_main`, `load_spec` and output writers in the
  reference order. Replay: 5 cases identical (stdout, out_file, 176 FITS files byte for byte, next RNG draws).
- Refused (Unsupported):
  - float32 cubes and error cubes;
  - float32 velocity maps;
  - float32 sigma maps, unless `sigma_val` replaces them.
  In the reference these keep float32 arithmetic: NumPy 2 promotes `float32 * python float` to float32, inside
  `fit_elines_main` and in `guide_vel` / `guide_sigma` ranges. The float64 port would round differently (a
  float32 sigma map changed 15 of 36 output files). Also refused: integer wavelengths, cubes that are not 3-D,
  negative error extensions, plot != 0.

## pek_tools_PM_dependent.fit_pek_rss (24 Dec 2026)
- `src/pek_pm_fit.rs`: one bounded trf fit per fibre and cluster (`lsq_trf`, `x_scale='jac'`), NumPy matmul
  dispatch (`linked_lines::matmul`), SVD covariance `vt.T * s**-2 @ vt` with libm `pow` (NumPy has no fast path
  for -2; this CPU has no AVX512, so there is no SVML pow). `_table_value` is the verified `pek_tools::table_value`.
- `linked_lines::cov_from_svd` now delegates to `cov_from_svd_weights` (same operations; weights `1/sval**2`).
- Replay: 4 binned SFrames x 7 option sets, 2,058,327 values bit-exact (table, model, printed text).

## _cmdline.preprocess_muse._main / lvm-dap-preprocess-muse (24 Dec 2026)
- `src/preprocess_muse.rs` ports specutils 1.20.3 `gaussian_smooth` and astropy 7.2 `Gaussian1DKernel` /
  `convolve`:
  - the kernel is `ceil(8 stddev)` rounded up to odd, centre-sampled, and normalised by its pairwise sum;
  - the convolution uses boundary 'fill' 0 and the C 1-D loop over the flipped kernel;
  - when the array sum is NaN, each pixel is `top / bot` over the non-NaN pixels; otherwise `top` is divided
    by the kernel sum;
  - the result is cast back to the input float dtype.
- Kept imperfections:
  - a pointing without its `e_` file reuses the previous pointing's error HDU list (data and header);
  - a first pointing without one raises UnboundLocalError;
  - `sigma_inst < 2.2` gives a NaN width, so math.ceil raises a ValueError;
  - `sigma_inst == 2.2` fails the specutils stddev check;
  - the PT file lists skipped spaxels too.
- Not reproduced: the tqdm bars on stderr. Outputs are gzip files with stored blocks; the decompressed FITS bytes
  match astropy's.
- Refused (Unsupported):
  - scaled (BSCALE/BZERO/BLANK) or table HDUs;
  - integer cubes;
  - rows whose length differs from the wavelength axis;
  - non-increasing wavelengths;
  - an empty spaxel/row list (NumPy would write a 1-D empty array).
- Replay: `_main` 10/10 identical (1.6 MB of decompressed FITS byte for byte, stdout, errors, help); CLI 7/7.

## fiber_parallel.copy_stellar_fit (24 Dec 2026)
- `deepcopy(master, memo)` with the memo seeded by the `flux_models` / `wavelength` arrays of `models` and
  `ssp_nl_fit`, so those arrays are shared. The pinned synthesis code rebinds them and never writes into them, so
  the shared and independent copies hold the same values. Rust: `StellarSynthesis::clone`.
- Replay (check_rss_adopt_fit.py case 9, real 6109 fibres, DESI RSP library): fresh fit; a copy as SPS_master;
  the original master reused afterwards; a copy of the copy. All 19 calls of the file are identical.

## cmdline_tools/make_binned_sframe.py (24 Dec 2026)
- The script runs `lvmdap._cmdline.bin_frame.main()`, so its Rust form is the lvm-dap-bin-frame binary invoked as
  make_binned_sframe.py (argparse prog = basename of argv[0]). Replay (check_make_binned_sframe_cli.py): 10 argument
  vectors, real script against the binary, on a reduced copy of real unbinned frame 4297 and binned 6109. Statuses,
  stdout/stderr and 3 written FITS files are byte-identical.

## _cmdline dap.231118 / dap.231124 `_dap_yaml` (24 Dec 2026)
- One port (`src/dap_2311_yaml.rs`) covers both bodies; they are identical up to the `--flux-scale` argument,
  whose `type=np.float` raises AttributeError under the pinned NumPy 2.3.5 (alias removed in 1.24). Nothing after
  that line runs in the reference environment, so the port ends there with NumPy's message (kept imperfection).
- Replicated before it: argparse (help, errors), `print(cmd_args)`, `print(args)`, excepthook/debug pprint, the YAML
  load and, per item, the `..` substitution (KeyError / TypeError) and `add_argument('--' + k)` (TypeError, empty
  dest ValueError, --help/--debug conflicts), and the AttributeError of a non-mapping document.
- `_main` of both modules: its third `add_argument` passes `type=np.float`, so parser construction raises the
  same AttributeError for any arguments (-h included), before any output and before the excepthook is installed.
- Replay (check_dap_2311_yaml.py): 27 cases x 2 modules = 54 identical (23 `_dap_yaml` cases with the three pinned
  real configurations and crafted ones; 4 `_main` cases).

## astropy Table.write(format='ecsv', delimiter=',') (24 Dec 2026, support for the v120 `_dap_yaml` family)
- `src/astropy_ecsv_write.rs`:
  - float64/int64/bool/str 1-D columns, no units or meta;
  - YAML header as `get_yaml_from_header` dumps it (sorted top keys, flow ColumnDicts; scalar style from the
    PyYAML 6.0.3 emitter analysis through `pyyaml_dump::single_line_str_scalar`);
  - rows through `DefaultSplitter.join` (strip of ' \t', csv QUOTE_MINIMAL, `""` for a lone empty field);
  - values as `str()` of the NumPy scalars.
- Refused: names that need `ECSVHeaderSplitterQuoteAll` (first name `\s*#`, surrounding whitespace), non-ASCII,
  double-quoted or folded YAML scalars, other delimiters.
- Replay (check_ecsv_write.py): 34 tables byte-identical, covering:
  - the pinned emission-line lists' flux_elines names with real 6109 DAP values;
  - PT-like tables;
  - special and random-bit floats;
  - 29 YAML-sensitive names.
  2 documented refusals.

## dap_v120._dap_yaml phase A (24 Dec 2026, src/dap_v120_yaml.rs, openblas64)
- Ported up to `only_integrated` (`quit()`, exit 0): arguments, YAML options, input frame, mean spectrum, integrated
  legacy V120 fit, its outputs, and the fe/PT ECSV tables. Phase B (the RSS stage) is refused (Unsupported); the
  ledger item stays PENDING until it is ported.
- Kept imperfections:
  - YAML options cannot be given on the command line: the first parser rejects them.
  - `--lvmsim` / `--in_rss` with any string value are `!= False` and select the other readers.
  - `m_flux[m_flux <= 0] = e_flux[m_flux < 0] / 1e6` raises NumPy's boolean-assignment ValueError when a pixel is
    exactly 0. It is reached on real data: the plain mean of 6109 fibres 3-9.
  - `alrady exists` in the makedirs print.
  - PyYAML loads `5e-05` (no dot) as a str. The Rust port refuses non-numeric values where numbers are needed.
- Validation inputs: `random_state=None` in `flux_elines_RSS_EW_cl` draws from operating-system entropy when
  `run_random_seed` is unset (the reference itself is not reproducible). The replay sets `(BASE, 0)` on both sides.
- `LSF_mean` (from the file's LSF extension) only feeds `tab_el['lsf']`, which phase A never reads. It is not
  computed.
- Refused: plotting, the LVMSIM/RSS readers, `mask_to_val` false, `auto_redshift`, non-numeric YAML numbers and phase B.
- Shared fix in `StellarSynthesis::rsp_single_fit` (synthesis.rs): the method now stores `output_table`. Python
  builds `self.output_table` there as (i, teff, logg, meta, alph, C_mean, C_median), and `output_single_ssp`
  prints the first five fields. Previously the below-cut branch followed by `output_single_ssp` raised
  AttributeError in Rust while Python wrote the table. Found by the v120 `single_rsp` case. Regression replays:
  check_synthesis_below_cut, check_rsp_single_main, check_dap_v120_main, check_legacy_rsp_rnd.
- Second bug found by the replay: v120 overwrites `tab_el['blended']` with its own `4*sigma_gas` flags before
  `flux_elines_RSS_EW_cl`. The first draft passed the line file's flags (4 FE values of the [OII] doublet
  differed).
- Replay: tests/extra/check_dap_v120_yaml.py, 13 cases on lvmSFrame-bin-00006109 (fibres 0-12, 3-9, 20-40), desi cl-36.
  - 11 cases identical: stdout, stderr, outcome, excepthook, next np.random draw and every output file byte for byte.
  - 2 cases refused as designed (`--lvmsim`, and get_ratio's D8 `np.divide(where=)` without `out=`).

## dap_v120._dap_yaml phase B (24 Dec 2026, src/dap_v120_yaml.rs, openblas64)

Phase B covers the per-fibre RSS fit (`only_integrated=False`), from the per-fibre loop to "ALL DONE": the model
stack, the tables, the FE, KIN and chi-square analyses, and the gzipped DAP file.
- Kept as in Python:
  - `X_sq_st_pek` reads plane 8;
  - `w_range_fe` is `10*int(nanmedian(inst_disp))`, with a minimum of 6.0;
  - the float32 planes and the float32 `get_X_sq` path, which is a local copy (the shared one is float64);
  - the bare excepts: gas smoothing over the whole loop, the per-row residual smoothing, and the 22-NaN
    output fallback.
- `flux_elines_RSS_EW_cl` takes `sigma__yx=disp_mean`, a scalar that Python broadcasts. The Rust kernel takes one
  value per fibre, so the caller broadcasts it.
- astropy writes `table.meta['comments']` as COMMENT cards. Only `read_rsp`'s `ascii.read(comment='\s*#')` keeps
  comment lines. tab_DAP inherits them through its left joins, and `tab_sig_kms = tab_DAP[cols]` keeps that meta,
  so the RSP and ELINES_SIGMA_CHI HDUs both carry the 30 cards. Rust adds the same cards to those two HDUs. A comment
  longer than one card (72 characters, or non-ASCII) is refused.
- `dump_model=True` (the MODEL file): see the last item.
- Inputs: fibres whose stellar model has pixels <= 0 hit the D8 refusal in get_ratio, where Python divides with
  `np.divide(where=)` and no `out=`, so its result is undefined there. A Rust-only probe of ny_range windows on the
  binned 6109 frame found 64-68 and 72-76 refused. Windows 0, 16, 24, 32, 40, 48, 56 and 80 hit the
  flux_elines broadcast error, which is now fixed. Window 8-12 completes.
- Replay: check_dap_v120_yaml.py case 13 (6109 binned, fibres 8-12, SN_CUT=0, cl-36) is identical: stdout,
  stderr, outcome, next RNG draw and all 22 output files. The DAP file is compared after decompression; its gzip
  header carries the time stamp.
- dump_model=True (ported after the first phase B commit):
  - the patch (21-pixel median of plane 0 minus plane 8, then the negative and positive NP split) is float32;
  - `model_spectra/f_scale` divides float32 by the weak Python float, which becomes float32 1e16;
  - array_to_fits and write_img_header write the 13 keys of `h`.
  - FILENAME is a long path, so pyfits now writes astropy's long-string CONTINUE cards (`_format_long_image`,
    `_words_group`, with Python's slice clamping). Six edge strings (blanks, quotes, over-wide words, comments)
    match `astropy.io.fits.Card(...).image`.
  - Case 14 (fibres 8-12, dump_model) is identical: stdout, the next RNG draw and all 24 files.
- `--lvmsim` and `--in_rss`:
  - Both branches now call their ported loaders, `load_LVMSIM_rss` (m2a=1, flux_scale=1e16) and `load_in_rss`
    (nHDU=0), and propagate the loaders' exceptions.
  - On the binned 6109 SFrame these match Python exactly: KeyError for the missing TARGET extension, and
    AttributeError for `'NoneType' object has no attribute 'shape'` (case 16).
  - A frame that loads is still refused. read_LVMSIM_PT gives a float32 dec and a big-endian fiberid, and the RSS
    branch falls back through read_MaStar_PT, read_RSS_PT and a bare-except table. These change the PT outputs, and
    no simulator or RSS-format input is available to validate them.

## _dap_yaml of dap.251218, dap.back and dap_joshua (24 Dec 2026, src/dap_v120_yaml.rs `Variant`)

The three older copies share dap_v120's code path through `dap_yaml_variant`, and each difference from dap_v120
is a switch.
- Parameters and small branches:
  - `n_leg` default 51 (not 11);
  - `mask_SN = SN_map > 3`, printed as the literal 3;
  - the KIN velocity range is 3 sd (not 5 sd), sigma bounds mean -1.5/+1.5 sd, and `kin_rss_elines_main` runs
    with `guided=True`;
  - no try around the gas smoothing: an exception there is refused, never swallowed;
  - the LSF fallback reads `rss_flux.shape[1]` before `rss_flux` exists, which raises UnboundLocalError when the
    file has no LSF extension;
  - dap.back lacks the `w_Ha` patch of 25.12.02;
  - `dap_ver` is '1.1.0.251027'.
- Final block (`variant_tail`):
  - `model_spectra_out` is float32 in dap.251218 and float64 in dap.back and dap_joshua. Planes 0-4 are copies of
    the stacked model; plane 5 = 0 - 6, and plane 8 = 1 + 7 + l_smooth (float64, cast on assignment);
  - there is no residual smoothing;
  - dap.back and dap_joshua take `np.abs` of the line fluxes in the eline models;
  - `error_map`: sqrt((|e|^2 + |out0|)/2) in dap.251218, |e| in the other two;
  - dap.back and dap_joshua use `np.sum` (NaN propagates), 1/n_free_st for all three totals, and store X_sq_st in
    the _np and _pek columns;
  - per-line windows are wave +- 0.5*w_range_FE without (1+z); there are no fr columns and no averaged-model
    block;
  - dump_model writes model_spectra_out / f_scale without the patch.
- The module copies of `auto_rsp_elines_rnd` differ from dap_v120's only by the unused `bin_AV` parameter, so
  `LegacyRnd::V120` serves all four.
- Replay: V120_VARIANT=251218|back|joshua check_dap_v120_yaml.py, 16 cases each. 15 are identical (stdout,
  stderr, outcome, hook, next RNG draw and every file, including the RSS phase B and dump_model cases 13 and 14);
  1 is refused by design (D8).
- `--lvmsim` and `--in_rss` frames that load (ported after the exception-only wiring):
  - Simulator branch:
    - `LvmsimRss` maps onto the reader layout, with `LSF_rss_org = 0.0*flux` in the flux dtype;
    - read_LVMSIM_PT runs with exposure 666; its float32 `dec` is written as float32 to the PT ECSV (`str(np.float32)`)
      and to both PT tables;
    - a FIBERID `id` column that is not int64 is refused.
  - RSS branch:
    - load_in_rss with nHDU=0 and LSF zeros;
    - `try read_MaStar_PT except try read_RSS_PT`, mapped onto the read_PT layout when the columns are exactly id
      (text), ra, dec, mask, fiberid and exposure (8-byte, either byte order);
    - int64 ids (a PT `fiberid` column, or the bare-except fallback table) are refused.
  - The older copies' UnboundLocalError now tests the file for an LSF extension, as Python's `fits.open()['LSF']`
    does.
  - `fits.PrimaryHDU(header=hdr_0)` without data: SIMPLE, BITPIX 8 and NAXIS 0 with standard comments, then
    hdr_0 after `Header.strip()`; EXTEND = True goes back after NAXIS when the extensions are written. The RSS
    frame keeps its data in the primary HDU, which exposed this.
  - Inputs: tests/extra/make_crafted_rss_inputs.py builds 24-fibre simulator and RSS-format frames from the binned
    6109 SFrame; no real frames of either kind are available. Replay cases 16-19 (integrated and RSS, each format):
    identical for all four copies. The crafted RSS frame has no LSF extension, so the older copies end in their
    UnboundLocalError there, while their simulator cases run through to the DAP file.
- `_dap_yaml` pointing tables are now generic (all four copies):
  - the reader's table is kept whole, in column order with dtypes: read_MaStar_PT keeps CATALOGUE's columns
    (ID, RA, DEC, ...), read_RSS_PT keeps PT's, and the bare-except `Table()` has id/ID int64, ra/dec = 1.0*id,
    exposure float64;
  - ids are text or int64 everywhere they are used: elines, kel, coeffs, rsp, fe tables, the PE join, sort_table_by_id,
    m_tab_PT (Table_mean_rows) and the DAP file;
  - a Rust refusal from a reader propagates instead of being taken as the Python exception that leads to the
    fallback;
  - still refused: int16/int32 ids or PT columns.
  - Replay cases 20-25 (crafted frames rss_nopt, rss_fib and mastar, each integrated and RSS) are identical. The full
    suite of 26 cases per copy has 25 identical and 1 refused (D8) for each of v120, 251218, back and joshua.
- `gen_output_model._main` (lvm-dap-gen-out-mod):
  - float32 paths on an lvmSFrame:
    - `fit_legendre_polynomial` normalises x and takes the fit domain in float32 (numpy float32 scalars); the fit
      itself is float64 (`mapdomain` promotes);
    - `Cardelli_extlaw` computes `x[i] = 10000/l[i]` and `y[i]` as float32 scalar operations on the float32 WAVE;
    - the model planes are float32 arithmetic.
    - Both helpers are in tests/extra/check_f32_legendre_dust.py: 148 calls, 1.8 M values, identical. With float64
      inputs every value would differ.
  - `0.0*flux` keeps -0.0 and NaN under the line models.
  - A YAML `output_path` is shadowed by the `-output_path` default (same dest), as in Python.
  - Refused:
    - WAVE that is not float32;
    - float32 DAP columns where Python stays in float32;
    - duplicate fiberids (astropy's unstable sort);
    - float32 header values whose `str` differs from the float64 one.
  - Replay: 22 cases on binned 6109 with DAP tables made by dap_v120 (fibres 8-12 and 20-28), all identical,
    including the output-model FITS files.
- `lvm-dap-gen-out-mod` (src/bin/lvm-dap-gen-out-mod.rs): the program name is the basename of argv[0]; help is
  wrapped at $COLUMNS (80 when unset). Exceptions exit with status 1: through `_no_traceback`, `str(value)` goes to
  stdout; with --debug, the traceback's last line goes to stderr. Console replay
  (tests/extra/check_gen_output_model_cli.py): 7 cases identical (help at 80/100 columns, argparse errors, a full run
  whose output FITS data and non-clock header cards match, AttributeError with and without --debug).
- `dap_tools._map_marker_diameter` (dap_misc::map_marker_diameter, openblas64 builds):
  - `np.unique(axis=0)` is a value sort with deduplication;
  - the cKDTree k=2 distances are the exact second-nearest distances (`bin_frame::knn2_distances`), and their
    median does not depend on the row order;
  - the `ax.update_datalim` corners are returned for comparison;
  - refused: non-finite coordinates, and ra/dec of different lengths.
  - Replay (tests/extra/check_map_marker_diameter.py): 420 cases on the SLITMAP positions of the four binned
    SFrames, bit-identical (405 returned, 15 ValueError).
- `pointing_type.in_services` (pointing_type::in_services):
  - the SIMBAD query and `Ned.query_object` are injected closures; the live clients stay out of scope, like the
    `lvm-dap-pointing-type` binary;
  - a masked `rvz_redshift`/`Redshift` is NaN (`number`);
  - the RemoteServiceError skip uses an ASCII casefold; non-ASCII texts are refused;
  - ties keep the first galaxy.
  - Replay (tests/extra/check_pointing_type_in_services.py): 63 cases identical in result, exception and stub
    calls; the functions run from the hash-checked pinned source, with stand-in exception classes.
- `gaia_live.probe_schema` (gaia_live::probe_schema):
  - `tap(archive, adql, timeout)` is injected and returns the colnames; the live TAP service is out of scope;
  - the TOP 0 cone query runs first, then the parameter probes in PARAMETERS order;
  - the first query with missing columns raises the ValueError with the names sorted.
  - Replay (tests/extra/check_gaia_live_probe_schema.py): 56 cases identical in outcome and TAP call log.
- `gaia_live.split_catalog` (gaia_live::split_catalog):
  - `tap` and `time.sleep` are injected (retry: three attempts, 1 s and 2 s pauses); the live TAP service is out of
    scope;
  - astropy 7.2 `rows[key] = array` replaces an existing column with a plain one or appends a new one;
  - membership flags and AP values are written at the returned rows of each 1000-id batch;
  - an id outside the batch raises `KeyError: np.int64(id)`;
  - the result is `normalize(rows)`.
  - Replay (tests/extra/check_gaia_live_split_catalog.py): 17 cases (0 to 2100 rows, so up to three batches, plus
    every fault path) identical in normalized columns, exceptions, TAP calls and pauses.
- `dap_tools.read_file` (src/read_file.rs; dead code, unreachable from the 2.1.6 entry points):
  - `DIR_redux`/`DIR_agcam` are inputs; when None they raise NameError at the statement that reads them;
  - HDUs are taken by position, so an SFrame (SKY at HDU 6) raises KeyError 'targettype';
  - an undefined POSCIPA reads as None and gives 0.0, and a missing one goes through the bare except;
  - make_line on a float32 WAVE compares in float32 (`recipe_ports::make_line_wave_f32`, weak-scalar bounds cast
    to float32); check_make_line.py still matches (528 calls).
  - Refused: the guider-coadd branch (astropy WCS `pixel_to_world`).
  - Replay (tests/extra/check_read_file.py): 352 cases on SFrame- and CFrame-layout copies of the four binned
    frames, bit-identical (312 returned, 36 KeyError/IndexError, 2 NameError, 2 FileNotFoundError).
- `gaia_live.acquire` / `acquire_locked`, archive-query path (gaia_live::acquire_with):
  - split_catalog runs with the cache meta in astropy's order (QUERY, DATE, ARCHIVE, GAIAREL, CODEVER, CACHEID);
  - the catalogue is written as space-delimited ECSV through atomic_write;
  - the `# Gaia TAP ...: query {:.2f} s` line is printed, then cache_provenance;
  - `tap`, `time.sleep`, `perf_counter`, `datetime.now(timezone.utc).isoformat()` and `uuid4().hex` (CACHEID)
    are injected; `acquire` (no services) still refuses the query.
  - Replay (tests/extra/check_gaia_acquire_query.py): 28 cases over the four real exposures, identical in rows,
    meta, status, provenance, stdout and the 12 cache files (bytes). The cases are cold queries of 0-2100 stars,
    cache hits, refresh, a larger radius, a cached subset, TAP failure and a bad timeout.
  - The cache and offline paths keep their replay (check_gaia_cache.py, 107 requests).
- PyYAML emitter (pyyaml_dump): the flow sequence and flow mapping states are transcribed from PyYAML 6.0.3, with
  collection tags (`!!omap`) and the `width` argument (best_width); `dump_nodes` dumps an already represented tree.
  `astropy_ecsv_write::ecsv_text_meta` writes astropy 7.2 ECSV with a ' ' or ',' delimiter and str table meta:
  - astropy's `CsvWriter` writes an empty field `""` with a space delimiter;
  - the header is `yaml.dump(..., default_flow_style=None, Dumper=TableDumper, width=130)`.
  - Replay (tests/extra/check_ecsv_meta_write.py): 56 tables byte-identical, covering ADQL wrapped at width 130,
    timestamps, number-like strings and unwrappable words.
  - check_pyyaml_dump.py (786 cases) and check_ecsv_write.py (34 identical, 2 refused) still match.
    check_ecsv_write.py's driver match gains the F32 arm added in d007c7f.
- `_cmdline/gaia_stars.py` (`prefetch_frame`, `prefetch`, `main`) and `cmd:lvm-dap-gaia-stars`
  (gaia_stars_cmd, src/bin/lvm-dap-gaia-stars.rs):
  - The `ProcessPoolExecutor` is modelled as one worker that runs each job when `wait(FIRST_COMPLETED)`
    returns it, earliest submission first. That is the only order possible with `--jobs 1`. With more
    workers, Python's completion order (the manifest row order and the progress lines) depends on timing.
    The Rust order is one of Python's possible orders; it is not replayable.
  - The parent's `perf_counter`/`sleep` (submission pause) and the worker's services are injected separately,
    as the separate processes have them.
  - The worker's `warnings.warn` messages are returned and printed as `UserWarning: message`; Python prints
    the source location as well.
  - The binary has no live TAP client (HTTPS + VOTable): a run that needs a query stops with an Unsupported
    refusal, exit 1. Cache hits and `--gaia-offline` runs are complete.
  - argparse: `py_argparse` gains '+' and PARSER (subcommand) positionals, as the last positional, via
    `parse_raw_pos`. The usage of those `nargs` (`paths [paths ...]`, `{prefetch} ...`) is formatted here;
    the rest of the help comes from `py_help`. int/float arguments with non-ASCII digits, and ints beyond
    64 bits, are refused.
  - `exposure_geometry` now reproduces `fits.open`'s own errors instead of refusing:
    - an empty file gives "OSError: Empty or corrupt FITS file";
    - a first card that is not a SIMPLE card gives "No SIMPLE card found ...";
    - open errors 2/13/20/21 give the Python OSError subclass with the repr of the path;
    - astropy's relaxed SIMPLE match (VerifyWarning) is refused.
  - Replays:
    - tests/extra/check_gaia_stars_prefetch.py: 45 scenarios identical. 12 are prefetch runs through the
      pinned main with the real fork ProcessPoolExecutor and a stubbed TAP; 33 are argparse/CLI cases. Stdout,
      return codes or exceptions, pause sleeps, warnings, argparse stderr and 31 manifest/cache/lock files
      match byte for byte.
    - tests/extra/check_gaia_stars_cli.py: the binary against the console entry point with real clocks and
      the network blocked on the Python side. 15 runs are identical, with manifest `seconds` blanked; the query
      refusal is as documented.
  - Regressions still match:
    - check_gaia_cache (107);
    - check_gaia_acquire_query (28);
    - check_local_runner_main (43);
    - check_gas_cube_main;
    - check_preprocess_muse_cli (7).
- `gaia_live.annotate` (gaia_live::annotate):
  - Integration of exposure_geometry, gs.limits, acquire, load_rsp, predict_pairs, fiber_radii, gs.match and
    status_table, with Python's info dict order:
    - the limits' F_stat/F_scat and the provenance's gaia_cache_bytes are appended;
    - an int or bool `GDRCOADD FWHMMED` keeps its type, as the `isinstance(seeing, (int, float))` gate does.
  - The failure path, under Python's catch-all, covers refresh+offline, footprint mismatch, invalid limits,
    offline misses and every downstream exception. Its message is ASCII backslash-escaped.
  - Rust refusals (Unsupported) propagate instead of becoming a 'failed' status.
  - `perf_counter` is injected; the acquire services come in `io`.
  - `fits_table::OutCol::Bytes` writes NumPy `S<n>` columns as astropy does: `nA`, raw bytes, NUL padded, with
    the `_rstrip_inplace` pass (checked: trailing spaces become NULs, as for unicode).
  - `open_fits` is factored out of exposure_geometry (same checks).
  - Replay (tests/extra/check_gaia_annotate.py): 29 cases on the four real binned SFrames with the real
    Gaia DR4 cache entries. Flags, info (types and bits), stdout, warnings and both HDUs (written bytes) are
    identical.
    - 3489/6109 hit their cache, with and without a stellar model and with a 40-row cap.
    - The 6101/9379 entries belong to another query, so those exposures run offline (failure path).
    - The pinned module's sockets are blocked.
    - Not exercised by real data: the seeing fallback (all four frames carry the card) and the archive-query
      path (covered by check_gaia_acquire_query).

## scipy RBFInterpolator, thin-plate spline (src/rbf_interp.rs, 25 Dec 2026)

- Building block for `dap_core.propagate_stellar_field_errors` and `dap_tools.interp2d_scattered`. The pinned callers
  use `RBFInterpolator(y, d, kernel='thin_plate_spline', smoothing=s)` with the default degree and no neighbours. The
  port does not depend on the open Qhull decision.
- Replicated from scipy 1.17's NumPy backend:
  - the pythran `_build_system` and `_build_evaluation_coefficients` (shift/scale, `r**2*log(r)`, monomial products);
  - SciPy's LP64 `dgesv`, and the LinAlgError text with the monomial rank (`np.linalg.matrix_rank` via NumPy's
    `dgesdd`);
  - the evaluation chunking of `__call__`;
  - `vec @ coeffs` dispatched as NumPy's matmul does for a C-contiguous left operand and the Fortran `dgesv` solution:
    `ddot` for 1x1, `dgemv(ColMajor, Trans)` for one row or column, otherwise `dgemm(RowMajor, NoTrans, Trans)`.
- Refused (Unsupported): kernels other than thin_plate_spline, and `neighbors` (KDTree).
- Replay (tests/extra/check_rbf_interp.py): fibre positions and median fluxes of the four binned SFrames.
  - 34 cases: identity and one-column `d`, smoothing, single-row and 1x1 output, chunked evaluation (25,600 targets),
    degree -1/0/2, a 3-D `d`, plus the error paths (duplicate point, a single declination giving rank 2/3, too few
    points, bad shapes).
  - Result: 33 identical (96,089 values, plus exception types and messages) and 1 refusal (the gaussian kernel).

## Kuva figure data parity: pyFIT3D io.plot_spectra_ax (25 Dec 2026)

- `plot_spectra_ax` is split into `spectra_ax_spec` (what the routine hands to the axes) and `render_ax` (kuva SVG).
- Test harness for every kuva figure (tests/extra/plot_capture_mpl.py):
  - The routine runs from the pinned 2.1.6 source (AST extraction, no lvmdap import) on a real matplotlib Agg axes.
  - The pinned py312 environment has neither matplotlib nor seaborn, so the read-only lvmdap-2.1.5 conda environment
    (matplotlib 3.11.2) is used as the runtime only.
  - The axes is read back: title, lines (x/y bits, RGBA, alpha, linewidth, label), legend (loc, frameon) and the
    limits the routine set.
- Normalisation: matplotlib's `add_line` stores `_child{n}` for the `label=''` the routine passes. The test reads that
  back as `''` (no legend entry in either).
- Replay (check_plot_spectra_ax.py, spectra of the four binned SFrames): 12 cases. 11 identical (31,000 values) and 1
  refusal (seaborn palettes other than "colorblind").
- Not drawn by kuva: per-line alpha (kept in the spec).
- The ledger item stays PENDING until the owner picks the verification criterion (docs/OPEN_DECISIONS.md).

## Kuva figure data parity: dap_core._plot_stellar_ccf (25 Dec 2026)

- src/plot_stellar_ccf.rs: `ccf_figure` (what the routine hands to matplotlib) and `render` (two-panel kuva SVG,
  feature `plots`).
- Replay (check_plot_stellar_ccf.py; capture in plot_capture_ccf.py): CCF results of the pinned
  measure_stellar_ccf on fibres of the four binned SFrames, on synthetic stellar spectra, and on its early-return
  branches.
  - 19 cases: 14 figures, plus 5 with no figure (no curve, or a curve without 'ccf').
  - All identical: size, width ratios, span (xmin and the stored width xmax - xmin), lines (data bits, RGBA,
    linewidth with None = rcParams default, linestyle, marker, label), axis labels, title text and size, legend texts
    and size, savefig path and dpi.
  - Every figure also renders as a kuva SVG.
- Not yet wired into rss_adopt_fit, which still refuses where the reference draws. The reference writes a PNG and
  kuva an SVG, so the output file set would differ. That belongs with the dap.py driver port.
- The ledger item stays PENDING until the owner picks the kuva verification criterion.

## Kuva figure data parity: dap_core.plot_first_last_rss_diagnostics (25 Dec 2026)

- src/plot_rss_diagnostics.rs: `figures` (the figures in save order, with what each holds) and `render` (kuva SVG).
- NumPy 2 dtype rules kept:
  - `np.where(usable, x, nan)` keeps float32 for MODEL planes, so stellar + NP/PM sums are float32 arithmetic.
  - PEK (float64) promotes to float64; BEST keeps its own dtype.
- Replay (check_plot_rss_diagnostics.py; capture in plot_capture_diag.py): six fibres of each binned SFrame, with MODEL
  planes built from them (float32 and float64), PEK and BEST variants, a wavelength subset with empty views, and the
  three shape errors.
  - 13 cases, 78 figures, 2,945,448 values identical. The comparison covers paths, sizes, lines (bits, RGBA, lw,
    alpha, label), labels, titles and the legend; every figure also renders.
- Visual difference only: kuva draws through NaN samples, where matplotlib leaves gaps.
- The item stays PENDING until the owner picks the kuva verification criterion.

## Kuva figure data parity: StPopSynt.plot_best (25 Dec 2026)

- src/plot_stpop.rs: `plot_best_figure` gives what plot_best hands to matplotlib (chi-square title, nanmin/nanmax
  limits, masked residual line as drawn, limits, figure size and dpi). The model comes from the caller.
- Replay (check_plot_best.py; capture in plot_capture_best.py): real fibres of the four binned SFrames, with
  plot modes 0/2/3, no filename, an empty selection, a NaN wavelength in the selection, NaN max_flux and inf sigma.
  - 17 cases: 16 identical (9 figures, 892,872 drawn values, plus the error texts and the no-figure branches).
  - 1 refusal: plot == 1 (interactive `plt.cla()`/`plt.pause`). Python draws on screen and saves nothing.
- Not wired into the Rust fit loops (`plot` = 2 still refused there).
- The item stays PENDING until the owner picks the kuva verification criterion.

## Kuva figure data parity: dap_tools.map_plot_DAP and the scatter class (25 Dec 2026)

- src/plot_map_dap.rs: `map_figure` (what the routine hands to matplotlib) and `render` (kuva scatter with
  per-point colours).
- Replicated: the masks and the skip message, display limits, clip, marker diameter in data units (the scatter
  class's `size_data`), PowerNorm and colormap lookup, and the autoscale limits (nonsingular, 0.05 margins, reversed RA).
- src/mpl_cmaps.rs tabulates the matplotlib 3.11.2 lookup tables of plasma and Spectral, the two colormaps the
  callers use (generated by tests/extra/gen_mpl_cmaps.py). Other colormaps are refused.
- Not replicated: the scatter class converts the data-unit diameter to points at each draw (`_resize`,
  `_redraw_later`) through matplotlib's layout. kuva sizes markers itself, so marker pixel sizes differ (visual
  difference only).
- Replay (check_plot_map_dap.py; capture in plot_capture_map.py): SLITMAP ra/dec and per-fibre values measured on
  FLUX of the four binned SFrames (BINNED 19).
  - 16 cases: 15 identical (14 figures, 1,259 points: offsets, arrays, RGBA, diameter, norm, limits and labels; plus
    the skip message), 1 refusal (viridis, not tabulated).
- The items stay PENDING until the owner picks the kuva verification criterion.

## Kuva figure data parity: dap_tools.map_plot_DAP_rgb (25 Dec 2026)

- src/plot_map_dap.rs: `rgb_figure` and `render_rgb`.
- Replicated: both limit branches and the two skip messages, channel scaling, colours (NaN channels become vmin;
  clip; `** gamma` with NumPy's fast scalar powers for 1, -1, 0, 0.5 and 2), aspect only with `equal`, marker
  diameter, limits with `invert_xaxis`, and the three channel titles.
- `np_clip` keeps x on ties (NumPy 2: `clip(-0.0, 0.0, 1.0)` is -0.0). map_figure was switched to it as well, and its
  replay was rerun: still 15/16 identical, 1 refusal.
- Replay (check_plot_map_rgb.py; capture in plot_capture_map.py): SLITMAP ra/dec and three band sums on FLUX of the
  four binned SFrames, covering the dap.py and dap_clean_st_mw calls and variants.
  - 19 cases, all identical: 17 figures with 1,837 points (offsets, RGBA, diameter, limits, labels and titles), plus
    the two skip messages.
- The item stays PENDING until the owner picks the kuva verification criterion.

## Kuva figure data parity: dap_tools.plot_spec (25 Dec 2026)

- src/plot_spec.rs: `spec_figure` (the figure as handed to matplotlib) and `render` (the kuva main panel).
- Replicated, including inherited bugs:
  - `dir + '/' + file` (`dir=''` gives an absolute path).
  - On a 7-row file, the UnboundLocalError on `smooth` (Python 3.12 text).
  - The ratio polyfit (np.polyfit, poly1d Horner) with its bare `except`.
  - The float32 comparison of `tab_el['wl']` with the inset bounds.
  - The zoom indicator's default alpha 0.5.
- Replay (check_plot_spec.py; capture in plot_capture_spec.py):
  - Inputs: the reference's example m_dap-4-00006109.output.fits and .rsp.txt with the four dap_v120 calls and
    variants; 6-row files built from fibres of the four binned SFrames; a zero observed pixel, a 7-row file and a
    missing file.
  - 17 cases, all identical: 15 figures with 3,231,244 line values, plus legend, insets, spans, texts, labels and
    limits; and both error texts.
- Not wired into dap_v120 (which still refuses `do_plots == 1`).
- The item stays PENDING until the owner picks the kuva verification criterion.
- plot_spectra (`Variant::Spectra`, same module):
  - Differences replicated from the Python: no read_rsp; `data[:, n_sp, :]`; `res = data[0] - data[1]`; the ax1, line
    style, inset text colour and label differences; figure size fixed at (19, 6); default `x_max` 9400.
  - Inherited bug replicated: `wave` is used in the polyfit before its assignment, so with `n_ord > 2` the bare
    `except` always disables the rescaling.
  - Replay: 13 more cases on 3-fibre cubes built from the binned SFrames (the dap_v120 calls, n_ord 2, plot_res,
    show_scale False, no_model, a 7-plane cube and an out-of-range n_sp), all identical.
  - Together with plot_spec: 30 cases, 27 figures, 7,803,164 values.

## plot_spec_art / plot_spec_art_hdu kuva port (Claude, 24 Dec 2026)

- `src/plot_spec_art.rs::art_figure` replicates both functions, including the operation order (`data/(med + 0.05*std)`, gas,
  smooth, the ratio polyfit with no try, `gamma_scale` on each line). It also replicates both prints and the
  `mean < 1e-5` reset. The `_hdu` differences are kept: `hdu=None` returns 0, `smooth = zeros_like(data[3])`, figsize
  (21, 11), and "observed-frame". The file form raises UnboundLocalError ('smooth') on files that do not have 6 rows.
- `ylim0 = (sign*np.abs(y_min**gamma), y_max**gamma)`: with negative y_min, CPython's complex power gives a complex
  value, and NumPy 2's `np.abs` of a complex is the SIMD `cabs` (`larger*sqrt(fma(r, r, 1))`). That differs from libm
  `hypot` in about 38% of values (1 ulp in the dap.py call). `np_abs` reproduces it and matched 200,000 random values on
  NumPy 2.3.5 and 2.4.6.
- `f'{x}'` of a float32 NumPy scalar formats `float(x)`, so the printed S/N line uses the float64 repr.
- NaN operand rule (`plot_spec_art::np_pair`): when both operands of `a + b` or `a * b` are NaN, NumPy 2 returns the
  first operand's NaN. The exception is the final partial block of the unrolled AVX2 loop (8 float64 / 16 float32
  elements, only when n > block and n % block != 0), where it returns the second operand's NaN. Subtract and divide
  always return the first operand's NaN. This was measured on both NumPy versions. It decides the NaN sign at the last
  pixel of the example file (-NaN from 0/0 times +NaN from `nan**g`). The same rule now applies in
  `plot_spec.rs` (polyfit products, `d0 - d1 + smooth`), and its 30/30 rerun is still identical.
- Refused (Unsupported): the ratio polyfit on float32 HDU data (`np.polyfit` in float32 lstsq).
- `tests/extra/check_plot_spec_art.py` (capture `plot_capture_art.py`, matplotlib 3.11.2 read-only env) covers the
  dap.py 16-inset call on the example output (file, float64 HDU, float32 HDU), the defaults, gamma 1, log, hdu=None,
  a 7-row file, a missing file, and 3 variants on each of the four binned SFrames. Result: 24 cases, 19 figures,
  9,506,858 values; 22 identical, 2 refused, 0 mismatches. Items stay PENDING (kuva criterion open).
- `plot_spec_art_working` (`ArtArgs::working = Some(file_ssp)`) is in the same module. It calls `read_rsp` first, then
  normalises by `np.median` over 0.45-0.55 of the row with no prints and no mean reset. The polyfit of
  `ssp/data[0]` runs in a bare `try`. The ax0 lines use raw NumPy powers, observed and model first. The y label is
  `Flux$^{0.5}_\lambda$`. The same test, extended with 7 example-file cases (16 insets, defaults with polyfit, gamma
  1 / 0.5, missing RSP, 7-row file, missing file) and 2 per binned SFrame, gives 39 cases, 31 figures and 14,274,030
  values: 37 identical, 2 refused (the float32 polyfit cases from above), 0 mismatches.

## plot_spec_no_sc, plot_spec_simple and plot_spectra_simple kuva ports (Claude, 24 Dec 2026)

- `plot_spec_no_sc` is `plot_spec::Variant::NoSc`. Its figsize is fixed at (19, 6). After the polyfit only
  `ssp_model` is rescaled (no `data[0]` line), and `res = data[0] - data[1]`, so 7 rows do not raise.
  `check_plot_spec.py` gained 14 cases (example file with 16/4 insets, show_scale False with the polyfit, plot_res,
  7-row file, missing file / RSP, 4 binned files). Result: 44 cases, 39 figures, 10,836,960 values, all identical.
- `src/plot_spec_simple.rs::simple_figure` (`SimpleArgs::n_sp = Some(n)` for `plot_spectra_simple`). It reads the RSP
  table first; the Row index error text is astropy's (`index n out of range for table with length m`). The cube
  index is `data[n_sp, :, :]`, i.e. axis 0, unlike `plot_spectra`. It normalises by `np.median` over 0.45-0.55.
  Colours are `vel_map_CLC()(np.linspace(0, 1, 10))` through `cmaps.rs`. The ax1 band is
  `fill_between(np.arange(x_min, 1.1*x_max, 100), -5 + 0*x, 5 + 0*x)`, compared as call arguments. The 15 ax2 texts
  use `np.round(v, 3)` = `rint(v*1000)/1000` printed with the float repr.
  Refused: id_lines, non-float64 data, missing RSP columns.
  `tests/extra/check_plot_spec_simple.py` (capture `plot_capture_simple.py`): 24 cases, 19 figures, 2,210,894 values,
  all identical (including the table and cube IndexErrors). Items stay PENDING (kuva criterion open).

## plotty kuva port; viridis table (Claude, 24 Dec 2026)

- `src/plot_map_dap.rs::plotty_figure` handles the scatter with default viridis and a linear Normalize. The limit
  logic matters: `plt.colorbar()`'s `_process_values` assigns `norm.vmin, norm.vmax = _nonsingular(..., expander=0.1)`
  to the shared norm before `plt.draw()`. Each changed limit fires the norm callback (`Colorbar.update_normal`),
  which re-enters `_process_values` on the intermediate state. As a result, equal limits widen by 10%, and reversed
  limits (a, b) do not raise: they end as (b - 0.1|b|, a). `colorbar_norm` replicates the recursion. The colorbar y
  limits are `norm.inverse([0, 1])` = (vmin, vmin + 1*(vmax - vmin)), which can be 1 ulp off vmax.
  Refused: non-finite inputs (scatter masking).
- `tests/extra/gen_mpl_cmaps.py` now also writes viridis. The existing plasma and Spectral tables are unchanged.
  map_plot_DAP's viridis case is no longer refused, and `check_plot_map_dap.py` gives 16/16 identical.
- `tests/extra/check_plotty.py` (capture `plot_capture_plotty.py`) uses SLITMAP coordinates and per-fibre median
  fluxes from the four binned SFrames. Result: 15 cases, 15 figures, 9,162 values, all identical (given/None/equal/
  zero/swapped limits, one fibre, marker sizes). Items stay PENDING (kuva criterion open).

## StPopSynt.plot_last kuva port (Claude, 24 Dec 2026)

- `src/plot_stpop.rs::plot_last_figure` returns the saved figure, if any, and the patched (max_flux, min_flux).
  `xlim` is computed before the `self.plot` test, so an empty selection raises in every mode. The title order is
  chi², z, sigma, A_V, and lw is [1, 2, 2, 1]. Non-finite max/min flux become 1000 / -10 and are kept on `self`; this
  side effect is also in `synthesis.rs::plot_last_check`. `plot == 1` (interactive) is refused.
- `check_plot_best.py` gained 16 plot_last cases (binned SFrame fibres; modes 0/1/2/3, no filename, empty selection,
  NaN/inf max/min, NaN wavelengths, NaN/inf/-0 title values). Combined with plot_best: 37 cases, 20 figures,
  1,984,160 values; 35 identical, 2 refused (the interactive mode of each), 0 mismatches. Items stay PENDING (kuva
  criterion open).

## Live Gaia DR4 TAP query (Claude, 25 Dec 2026; owner request)

- `src/gaia_tap.rs` (under `openblas64`) is `gaia_live.tap`. The POST to `{archive}/sync` carries the same urlencoded
  form (REQUEST=doQuery, LANG=ADQL, FORMAT=votable, QUERY=adql) and the timeout. It goes through ureq + rustls with
  Mozilla roots (feature `tap`). Owner decision: the HTTP bytes need not match urllib's.
  - Python's error classes are kept: `HTTPError: HTTP Error {code}: {reason}`, `URLError: <urlopen error [Errno n]
    strerror>` (also `[Errno -2] Name or service not known`) and `TimeoutError: The read operation timed out`.
  - `retry` (three attempts, 1 s and 2 s pauses) and `split_catalog` were already ported and now receive the live
    `tap`.
- `votable_table` replicates astropy 7.2 `Table.read(format='votable')` for TABLEDATA, BINARY and BINARY2: the first
  TABLE, FIELD ID or `fix_id(name)` as the column name, and the astropy converters with their masks.
  - Integers: '' and 'nan' are masked, `0x` hex is accepted, the VALUES null is masked, and values are clamped to the
    dtype range.
  - Floats: Python `float()`; unparsable cells are masked.
  - Booleans and chars as astropy parses them; BINARY2 ignores the null bit for char columns (astropy issue 8995).
  - Refused (Unsupported): FITS serialization, remote streams, array, bit, complex and unicodeChar columns, and
    malformed XML.
  - Column names are lower-cased one at a time, as `rename_columns` does (`KeyError: 'Column a already exists'`).
  - A fixed-size char cell longer than its arraysize keeps its first n characters (the record array's `U{n}`).
  - FIELD DESCRIPTION is kept as the column description, stripped; the last one wins.
- Python's cache ECSV carries the VOTable descriptions of the numeric source columns. In `normalize`, `rows.copy()`
  followed by `np.ma.asarray(col, dtype=float).filled(nan)` keeps `info.description`, but not the unit or meta.
  `source_id`, the byte-string flags, `has_xp_continuous` and the AP/membership columns that `split_catalog` assigns
  have none. `normalize_descriptions`, `split_catalog_described` and `ecsv_text_meta_described` (`{name, datatype,
  description}`) replicate this. Found by the live comparison: the catalogue values were bit-identical, but the
  header text differed.
- `check_gaia_votable.py` compares the parser with astropy on 15 synthetic VOTables (TABLEDATA, BINARY, BINARY2;
  nulls, hex, out-of-range, booleans, chars, VALUES null, fix_id, descriptions, VOTable 1.2) and on real archive
  payloads given on the command line. Result: 13 identical, 3 refused (empty integer cell before 1.3, a field with no
  ID or name, numeric arrays), 0 mismatches, including a real 73-star gaiadr4 payload.
- `gaia_live::acquire(..., code_version)` (Gaia star cleaning) and `annotate` with no injected services use the live
  services when built with `tap`. CODEVER is the caller's version string, and DATE is
  `datetime.now(timezone.utc).isoformat()`.
- `lvm-dap-gaia-stars` requires `openblas64 tap`, and the Unsupported refusal is removed. Production build:
  `cargo build --release --features "openblas64 tap"`.
- `check_gaia_stars_cli.py`: the refusal case became a query to a closed local port, run on both sides. Python and Rust
  give the same status, output, manifest (`URLError: <urlopen error [Errno 111] Connection refused>` after the 1 s
  and 2 s retries) and files. Result: 15 runs identical, plus that case.
- `check_gaia_tap_live.py` compares the Python and Rust prefetch of the binned exposures against the real archive. It
  checks the cache ECSV text (DATE/CACHEID blanked) and each catalogue column bit for bit. On 25 Dec 2026 the archive
  was overloaded ("maximum number of synchronous queued jobs (150) reached", HTTP 503 on many attempts, on both
  sides), so frames are retried.
  - Run of 05:57-06:08 UTC: all four exposures (3489: 80 stars, 6101: 73, 6109: 483, 9379: 769) gave catalogues on
    both sides. Every column was bit-identical. The cache text differed only in the DATE and CACHEID values (the
    test's blanking regex was then fixed).
  - Final run (06:2x-06:5x UTC): 3489 (80 stars) and 6109 (483 stars) identical (catalogue and cache text, CODEVER
    included). 6101 and 9379 never succeeded on both sides in the same attempt: each of the 16 attempts failed with
    the archive's 503 on at least one side (Rust got 9379 in 4 of 8, Python in 1).
  - The 503 text is the same on both sides: `HTTPError: HTTP Error 503: 503`.

## ReadDatacubes.plot_maps kuva input (Claude, 25 Dec 2026)

- `src/plot_cube_maps.rs::cube_map_figures` returns the imshow figures that `plot_maps(datacube)` saves, in order,
  plus the exception that stopped it. Methods: `_plot_all_maps` (SSP, SFH, ELINES, indices, flux_elines),
  `_plot_SSP_maps`, `_plot_SFH_maps`, `_plot_ELINES_maps`, `_plot_indices_maps` and `_plot_flux_elines_maps`.
  - Each figure carries its file name, title, colour-bar label and `np.percentile(v[sel], [2, 98])` limits. The
    limits are computed in float32 for float32 maps, and for flux_elines products with BITPIX -32.
  - The image is the data as `AxesImage.set_data` holds it. `cbook.safe_masked_invalid` masks every non-finite pixel,
    so ±inf and any NaN become the canonical NaN. The first replay missed this: SSP ML/Mass and the flux_elines
    error planes contain infinities.
  - `getattr` AttributeError for unknown names. A missing SFH product raises `TypeError: 'NoneType' object is not
    subscriptable`; missing ELINES, indices or flux_elines products raise `AttributeError: 'NoneType' object has no
    attribute 'items'`.
- `tests/extra/check_cube_maps.py` (capture `plot_capture_cube_maps.py`) ran on pyPipe3D outputs (NGC2916, NGC4030,
  MUSE): all maps, each datacube, 'all', a bogus name and a missing product. Result: 11 cases, 2,059 figures, all
  identical (sizes, axes, titles, colour-bar labels, limits, data bits). Items stay PENDING (kuva criterion open).

## dap_clean_st_mw.archive_mw_component (src/mw_archive.rs), Claude, 25 Dec 2026

- Works on the stored HDUs. HDUs astropy leaves untouched are copied byte for byte. `FIRSTPASS_*` copies are
  rebuilt as `BinTableHDU(data=hdu.data[rows], header=hdu.header.copy(), name=...)`, with component columns renamed
  to `_C02` (`ColDefs.change_name`) and the MW/MWCOMP/HISTORY cards added. Foreground tables follow, in order:
  `measurements[order]`, `id_fib` replaced or appended, `split_fe_table`, `component_column`,
  `split_fits_emission_hdus`, compact names, the MW cards, then `cast_output_table`. `PT` gets `second` and the
  three Gaia flags. The MODEL gets the MW plane appended, with float32/float64 promotion of `np.concatenate`,
  `org_spec` replaced, `res_joint_spec` recomputed in the result dtype, the NAME/CONTENT cards, the HISTORY card
  and the BITPIX/NAXIS3 updates. Both primaries get the MW cards (`MWSRC` = `os.path.relpath(source.resolve(),
  dap_path.parent)`) and `update_extend`. Writing goes through a temporary directory beside the refit, MODEL
  first.
- Replicated astropy imperfection (found by the replay). On the `PT` read from the file, `data[name] = values`
  for a logical (`L`) column updates only the converted bool array. A later `BinTableHDU.from_columns` copies the
  raw 'T'/'F' bytes, so the rebuilt table keeps the old logical values: `second` (an `L` column in the real
  products) is lost when Gaia flags are appended afterwards. Numeric columns, and logical columns of a table
  already rebuilt in memory, keep the assignment. Without a rebuild, the assignment is written out.
- `.gz` products are written as a gzip container with stored blocks. The decompressed FITS stream is the compared
  product, as for the other gzip outputs (Python's gzip header records the time).
- Replay: `tests/extra/check_mw_archive.py`, run on the real two-component product of the binned exposure 6109
  (90 fibres; DAP tables and the 10-plane float32 MODEL, full resolution and a 1,500-pixel subset). 16 cases:
  - components 2 and 3; precision 64 and 32; `.fits.gz` and `.fits`;
  - PT with and without `second`, with all, none or some of the flags;
  - MODEL with ERROR/MASK extensions; float64 mw_model (promotion);
  - all 10 error paths.
  Result: all output files identical, all exception texts identical.

## dap_tools.PDF_plot / PDF_plot_cl matplotlib inputs (src/plot_pdf.rs), Claude, 25 Dec 2026

- The data handed to matplotlib:
  - `imshow`: Greys, origin 'lower', aspect 'auto'. The image is `np.average(cube, axis=0)` in float32: float32
    sums, sequential over the planes and pairwise for one-pixel planes, divided by the `np.intp` count in
    float64.
  - `get_den_levels`: float32 for float32 maps, through the new `get_den_levels_f32` (float32 ratios and pairwise
    sums, `np.interp` in float64). The weighted map goes through the verified `PDF_get`.
  - Contours: line and filled, colours, `alpha=0.3`, the `'\#n'` label, and colormap rows plus `to_hex(...,
    keep_alpha=True)`.
  - Axis labels, the final limits and lines of the marginal panels, and the return value.
- matplotlib 3.11 argument errors are replicated: `Input z must be at least a (2, 2) shaped array`, and `Contour
  levels must be increasing`. That check has no in-range substitution and fires on many real flux maps, where
  two levels coincide. NumPy's weight-shape message is the one of the pinned 2.3.5.
- Replay: `tests/extra/check_plot_pdf.py` (capture `plot_capture_pdf.py`, real matplotlib). Inputs are float32
  cubes cut from the four binned SFrames and the real COEFFS table. Result: 42 cases, 20 figures identical (calls,
  final axes, return values), all error texts identical. `render` draws each figure with kuva (main panel with
  Greys image and contours, plus the marginal panels); every SVG renders. The items stay PENDING until the kuva
  criterion is decided.

## dap_tools.plot_rss_spectrum_colored (src/plot_rss_colored.rs), Claude, 25 Dec 2026

- The pinned function cannot draw: dap_tools never imports `Normalize` or `LineCollection`. Every call that passes
  the argument checks and the percentile step ends with `NameError: name 'Normalize' is not defined`, before a
  figure exists. Replicated as is, with the earlier exceptions in Python's order:
  - rss dimension; rss/wave length mismatch; unknown mean_method;
  - `np.nanpercentile` range check (NaN included);
  - an RSS without finite pixels: `nanpercentile` returns the scalar `nanmean` of the empty array, and unpacking
    it raises a TypeError;
  - one or three percentiles (unpacking errors).
- Replay: `tests/extra/check_plot_rss_colored.py` (pinned module with the matplotlib stub). Inputs: the FLUX and
  WAVE of the four binned SFrames and subsets. Result: 64 calls, identical exception texts. Since no figure is
  produced, the kuva criterion does not apply.

## scipy.spatial.Delaunay / find_simplex / LinearNDInterpolator / griddata (src/qhull.rs, feature `qhull`)

- Owner decision of 25 Dec 2026: Qhull 8.0.2 (qhull_r 2020.2.r), the version bundled in the pinned SciPy 1.17.0
  `_qhull` module, vendored as `vendor/qhull-8.0.2` (conda-forge `qhull-2020.2` headers and `libqhull_r.so.8.0.2`,
  sha256 278bf5e6...09ce). `src/qhull_shim.c` transcribes SciPy's `_Qhull.__init__` (mode `d`, options
  `Qbb Qc Qz Q12` + required `Qt`, `Qx` from 5-D; SciPy joins a Python set, so its option order varies, and Qhull's
  flags are order-free), `triangulate`, `get_paraboloid_shift_scale` and `get_simplex_facet_array` (lower-Delaunay
  facets, `id_map`, the `qh_ORIENTclock` swap of the first two vertices and neighbours, coplanar via
  `qh_nearvertex`). `qh_new_qhull_scipy` without a feasible point is `qh_new_qhull` for Delaunay input.
- Ported to Rust from `_qhull.pyx` / `_interpnd.pyx` v1.17.0: `_get_barycentric_transforms` (SciPy's own LP64
  OpenBLAS `scipy_dgetrf_`/`scipy_dgecon_`/`scipy_dgetrs_`, rcond limit `1000*eps`, NaN for singular simplices),
  `_find_simplex` (lift, positive-distance walk, directed walk of `1 + nsimplex/4` hops, brute force with the
  `eps_broad` neighbour check), `LinearNDInterpolator._do_evaluate`, `NearestNDInterpolator` (cKDTree k = 1) and
  `griddata(method='linear'|'nearest')` for 2-D and higher points. `rescale=True` and `method='cubic'` are not
  used by LVM-DAP and are not ported.
- Replay `tests/extra/check_qhull.py` (log runs/claude-audit-2512/qhull/check_qhull.log): 40/40 cases identical bit
  for bit (simplices and their order, neighbors, equations, coplanar, good, paraboloid scale/shift, transforms,
  find_simplex, LinearND, griddata linear and nearest) on the four real binned SFrames and the real unbinned
  lvmSFrame-00006107 (1944 fibres, hexagonal grid with cocircular points); 27,893 triangles.

## spatial_gas_seed.filter_spatial_seeds / filter_joint_spatial_seeds (src/spatial_gas_seed.rs, feature `qhull`)

- Ported from the pinned module, with the DeepSeek draft b0374b797d82 used only as a reading aid. The SkyCoord
  neighbour geometry is reproduced through astropy's unit vectors (`wrap_at_360`, degrees to radians, cos/sin
  products in astropy's order), cKDTree queries and `griddata` (nearest, then linear when the centred anchors have
  rank 2; QhullError is ignored as in Python). `np.std(ddof=1)`, `np.remainder` and the masked iteration order are
  the reference ones.
- Replay `tests/extra/check_spatial_seed_filters.py` (log runs/claude-audit-2512/spatial_seed/check.log): 450/450
  identical on the gas seeds of the 6109 reference run and of the 3489/6101 2.1.6 production products, with the
  measured seeds and with NaN, outlier and weak-S/N variants.

## dap_core.interpolate_rsp_coeffs / interpolate_stellar_field / propagate_stellar_field_errors, dap_tools.interp2d_scattered (src/stellar_field.rs)

- `interp2d_scattered`: nearest (cKDTree), linear (griddata with nearest fill) and spline/rbf (SciPy RBFInterpolator
  thin-plate kernel, `src/rbf_interp.rs`); other methods raise the reference ValueError. The three-entry weight
  cache of `propagate_stellar_field_errors` keeps the reference FIFO order keyed by the validity mask.
- Errors are carried as `"Class: message"`; ValueError, RuntimeError, LinAlgError and QhullError are caught where
  Python catches them, and refusals (`Unsupported`) are never swallowed.
- Replays: `tests/extra/check_stellar_field.py` 75/75 identical on the real PT/RSP/COEFFS of the three binned
  products (subsets of fibres, NaN/duplicate/linear/smoothing variants, interp2d methods), and the exact calls
  captured in the 6109 lvm-dap-conf run (interpolate_rsp_coeffs with one bright fibre and decimals 8; the two
  Halpha `interp2d_scattered` spline calls): 3/3 identical (log runs/claude-audit-2512/stellar_field/captured.log).

## dap_core.estimate_rss_gas_velocity_map, pek_tools.interpolate_ha_kinematics (src/gas_velocity_map.rs)

- All branches are ported: the spatial peak prepass, Halpha-weighted seeds, the joint spatial filter, the Halpha
  identity guard, the plain spatial filter, the classic `estimate_gas_redshift` path with and without the spatial
  search lines, and the stellar fallback for an invalid search interval.
- Replay `tests/extra/check_gas_velocity_map.py` on the call captured in the 6109 lvm-dap-conf run (production
  YAML and random_seed): 7/7 cases identical (every key, float bits, ints, flags and source strings); log
  runs/claude-audit-2512/gas_map/check.log.
- `interpolate_ha_kinematics`: `tests/extra/check_ha_kinematics.py`, 81/81 identical on the real Halpha fits of the
  three binned products (NP, PEK and BEST columns used as the `_pm` columns, since the PM table is not written to
  the products; S/N cuts 3 to 1e6, NaN coordinates, two, three collinear and four anchors).
- Difference: the "No usable ... anchors" warning is printed to stderr as `UserWarning: <message>` without the
  Python `warnings` file:line prefix and source line. No product is affected.

## lvm-dap-conf driver (`_cmdline/dap.py` `_dap_yaml` / `_run_dap_yaml`, src/dap_conf.rs, src/bin/lvm-dap-conf.rs)

- Whole driver ported (dap.py 230-2720): integrated fit, m_ products, bright-fibre RSP interpolation, gas prepass,
  RSS fits, Gaia annotation, Halpha maps, RSS PEK/BEST, Stage 1 two-component fits, negative control, Step 3
  forced secondaries, DAP/avg DAP files, RSS and averaged MODEL files and `stage1-timing.tsv`.
- Refused (error, no silent fallback): non-compact output profiles, `in_cube`, `only_integrated`,
  `multicomp_refine` (Step 3 joint refinement), `gaia_star_cleaning` (to be wired next). `do_plots: 1` prints a
  warning on stderr per skipped figure and continues (owner decision 25 Dec 2026).
- Rust bugs found by the first full 6109 comparison and fixed:
  - the gas prepass got the integrated BEST table from before the integrated Stage 1 update (dap.py 1033
    `tab_m_best = changed[0]`); the seed line weights and hence the RSS Stage 1 seeds differed;
  - `mean_line_free` used only the first row of a 2-D bad-pixel mask;
  - HIERARCH keywords were upper-cased; astropy keeps the case given at creation (lookups are case-insensitive);
  - `best_method_*_best` columns are `U3` in the reference (fixed width 3A), `res_smooth_nclip` is int32,
    `sigma_kms_*` columns are float32 (integrated tables), and the units `km s-1` (`vcomp_scan_*`,
    `second_vel_det`) and `Angstrom` (`res_smooth_scale`) are written;
  - `INTSEC`/`INTREF` are copied to the m_dap primary header by value (no comment), as `hdr[key] = other[key]`;
  - the avg DAP `AVG_PARAM_STATS` HDU has no COMMENT card (a new BinTableHDU in the reference);
  - PIPELINE card: pyFIT3D `__version__` 'pyPipe3D v1.1.5', not the DAP version.
- Expected differences (not defects): the program name in the `COMMENT 'OUTPUT <program> FITS'` card, the
  `UNIXTIME` value (keyword, position, type and width are compared), the config path in INFO and in the REPLAY
  YAML, and the wall-clock values of `stage1-timing.tsv` (keys and their order are compared).
- `stage1-timing.tsv`: the same keys as the reference, in first-insertion order, including the per-fibre
  `run_two_component` timings merged in fibre order (src/stage_timing.rs). Values are wall-clock seconds.
- float32 sigma_kms fix drafted by node C Qwen2.5-Coder-7B through controller/local_coding.py and reviewed.
- Fixes from the later 6109 comparisons (run 4: every numeric column and image bit-identical):
  - PEK extensions of the DAP file come from the `split_fe_table` copies made in Stage G (dap.py 2040), before
    Stage 1 updates `tab_PEK` in place; they are re-split only by the Step 3 refinement (2231). NP/PM/BEST are
    split after Stage 1 (2292-2302). Rust now keeps the Stage-G split (`tab_pek_split`).
  - `fit_rss_pm_clusters` receives the float32 RSS stellar model (`output_model[1]`) without conversion, so
    `np.median`/`np.std` of the continuum slices run in float32 (dap_core.py 7238-7245);
    `reconstruct_pm_from_strong` converts to float64 (dap_core.py 6726) and stays float64. A first fix applied
    float32 in both places and left ~400 EW/e_EW differences; restricting it to `fit_rss_pm_clusters` removed them.
  - `sigma_kms_*`: `sigma_obs**2 - lsf_here**2` on np.float64 scalars uses C `pow`; `x*x` differs in the last bit
    in rare cases (fibre 43 HI 3711.97: f32 0x3b3ffd58 vs 0x3b3ffd57). Rust uses `np_sq` (libm pow).
  - `best_method_*_best_sec` text columns have width 3 like `*_best`.
  - INFO header of m_dap and avg_dap: astropy re-creates the table header at dap.py 1267
    (`BinTableHDU(data, header=old.copy())`) and 2486 (`hdu_info.copy()`); the non-column cards (REPLAY) keep
    their order and the column cards are appended after them, so REPLAY comes right after EXTNAME. The RSS DAP
    INFO is a new HDU with REPLAY added at the end. Rust reproduces both (`table_header_from_old`).
- `gaia_star_cleaning` (dap.py 1324-1372) wired: `clean_magellanic_star_fibers` with the stellar/gas prior windows
  of `tab_el` at `redshift[0]` and the integrated `z_gas` plus the multi-component mask; invalid cleaned samples
  masked (repaired with `mask_to_val`, NaN otherwise); PT columns `gaia_mw_star`, `cleaned`, `gaia_clean_warning`
  (int16). Averages leave the cleaned fibres out (2328-2337 tables by `id`, 2655-2670 model channels and errors;
  averaged MODEL `secondary_accepted` from `avg_pt`). Test frame: LMC binned 9379 with its production YAML
  (`gas_prior_source: LMC`, `gaia_star_cleaning: true`); local paths substituted for the production node paths
  (`lvmdap_dir`, `rsp-file`, `rsp-nl-file`, `gaia_cache_dir`: same files, `_legacy` identical to the reference),
  plus `output_path`, `do_plots: 0` and `random_seed`, identical in the Python and Rust YAMLs.
- `_plot_stellar_ccf` (dap_core.py 8092-8099) is called for the integrated fit whenever a CCF exists, whatever
  `do_plots` says; the reference catches any plotting exception, prints `# Stellar CCF plot failed (<type>: <msg>)`
  and continues. Rust does not draw the figure (not ported) and prints the same line with
  `NotImplementedError: _plot_stellar_ccf figure not ported to Rust; plot skipped`, then continues (owner decision of
  25 Dec 2026 on skipped plots). Expected log difference: the message inside the parentheses (in the matplotlib-stub
  reference run it is the stub's ValueError; with matplotlib the reference writes a PNG instead).
- Cross-machine checks of lvm-dap-conf on binned 6109 (25 Dec 2026), identical Python environment (all compiled
  libraries byte-identical) and the same Rust sources:
  - a second i7-14700 node (glibc 2.39, node A binary): Python and Rust bit-identical to each other and to node A.
  - a Xeon E5-2630 v3 node (glibc 2.31, binary built there): Python bit-identical to node A; Rust identical in
    every line, stellar and model product, but 74 Gaia annotation columns (GAIA_STARS, GAIA_FIBER, PT gaia_frac)
    differ from Python in the last bits (relative <= 6.3e-13). NumPy and the C libm agree on that machine for sin,
    cos, tan, asin, acos, atan, atan2, exp, log, log10, pow, sqrt and hypot; the function responsible is not yet
    identified (not urgent per owner). Recorded, not fixed.
- Fibre pools (25 Dec 2026). Until now every `fiber_results` pool of lvm-dap-conf ran serially in Rust (one core
  whatever `--fiber-workers`), emulating the forked workers with per-fibre copies. They now run on
  `min(workers, n)` threads (`fiber_parallel::ordered_parallel`), results collected in fibre order:
  bright_stellar (dap.py 1496), preliminary_RSS_stellar_NP_PM (dap.py 1816), preliminary_PEK (pek_tools.py 1423)
  and component_loop (two_component.py 1391). Each fibre starts from a copy of the state the forked worker would
  hold (stellar master, adopted RSP table, primary tables as at pool start, the parent random state and run seed;
  `fiber_random_state` gives every fibre its own stream), so results do not depend on the number of workers or on
  scheduling. Worker stdout goes to /dev/null as in `_fit_worker` (`pyout::with_quiet`; the crate-level
  `println!`/`print!` honour it); the parent prints the progress bars. Per-fibre `timing` dictionaries are
  returned with the result and merged in fibre order. forced_secondary (step3_refine.py 834, 13 s on 9379) is
  still evaluated serially (same results).
- Speed of the template broadening (25 Dec 2026). Profile of the first 9379 bright fibre (one worker): Python
  50 s CPU, Rust 230 s; `to_observed` 126 calls / `shift_convolve` 5252 calls in both (same call structure),
  `np.convolve` 15 s in NumPy against 215 s in Rust. Cause: `npcompat::ddot_haswell`, the exact emulation of the
  OpenBLAS Haswell ddot, used `f64::mul_add`, which without FMA enabled at compile time is a libm `fma()` call per
  element. Corrections, all bit-identical: (1) with the openblas64 feature `ddot_haswell` calls `cblas_ddot` of
  the pinned NumPy's own OpenBLAS (the routine `DOUBLE_dot` calls; checked equal to the emulation for n = 1 to
  36392); (2) the emulations `ddot_haswell`, `dgemv_t_haswell`, `dgemv_n_haswell_variant` run with AVX2+FMA
  (`#[target_feature]`, chosen at run time) when the CPU has them, otherwise libm `fma()` (both are the correctly
  rounded fused multiply-add; unit test `hw_fma_paths_are_bit_identical`); (3) `to_observed` reuses a template
  already broadened on the same thread when the observed and template wavelengths, the template fluxes, redshift,
  sigma and sigma_inst are bitwise identical (54 of 126 calls in that fibre); the reference recomputes it.
  With (2) alone the fibre took 49 s CPU. Remaining `mul_add` uses: `pocketfft::cmul`, `gaia_velocity_lookup`
  (3-term dots), `plot_spec_art` (plots); not in the fitting hot path.
- Fibre pools use one OpenBLAS thread while the workers run (`threadpool_limits(limits=1)` in `_fit_worker`),
  restored afterwards.

## lvm-dap-conf on the binned LMC frame 9379, and lvm-dap-run / lvm-dap-pointing-type (25 Dec 2026)

- 9379 (binned, Cloud pointing, 109 fibres, 57 bright stellar fibres), new build, 2 workers, same YAML, seed and
  Gaia catalogue as the Python reference: every science table, column and image identical to Python. One
  difference was found and fixed: the PT column `MWCOMP` (two_component.py 1162, `np.zeros(len(pt),
  dtype=np.int16)`; only Cloud frames have it) was written as int64 (`K`) instead of int16 (`I`), in the DAP and
  `m_` DAP files; `dap_conf::out_cols` now writes it as int16. Rerun after the fix: identical except the
  expected input path (`output_path` in INFO/REPLAY) and the program name in the MODEL COMMENT card. All 21 DR20
  Helix figures identical. Time on node A (shared node, cores 0-1, 2 workers): Rust 19:20 wall, 1529 s CPU,
  1.49 GB max RSS (about 1.5 min of it overlapped a 2-CPU cargo build); Python 1:47:07.
- lvm-dap-run (`local_runner.main`) and lvm-dap-pointing-type (`pointing_type.main`) now have Rust binaries
  (`src/bin/lvm-dap-run.rs`, `src/bin/lvm-dap-pointing-type.rs`, feature `tap`). The runner launches its
  subcommands from its own directory, as Python does from `Path(sys.executable).parent`; `root` (the tree with
  `_legacy`) is `LVMDAP_SOURCE_ROOT`, as for lvm-dap-conf.
- Python side of these comparisons: the pinned environment has no astroquery/pyvo (imported by pointing_type,
  hence by local_runner). They are taken from a separate overlay of links (astroquery 0.4.12, pyvo 1.10.0,
  requests 2.34.2, the poetry.lock versions; urllib3 2.8.0 where poetry.lock has 1.26.11), and the console
  scripts are wrappers in a separate bin directory (tests/extra/make_pyrun_bin.sh). The pinned environment is not
  modified.
- SIMBAD/NED clients (`src/simbad_ned.rs`, the `simbad_redshift_query` and `in_services` services): the requests of
  astroquery 0.4.12 / pyvo 1.10.0 in the same order (per mirror: VOSI capabilities and its sibling URL, the three
  `list_votable_fields` TAP queries, the cone query with MAXREC = hard limit; NED ConeSearchByTarget), the same
  timeouts ((5, 30) s; NED 60 s), failover rules and error texts (pyvo endpoint messages, DALQueryError /
  DALFormatError, the SIMBAD failover message, NED RemoteServiceError).
  - Replay on saved responses (tests/extra/check_simbad_ned.py; VOTables in TABLEDATA and BINARY2 with masked
    redshifts, two real NED answers, HTTP errors, connection failures, timeouts): 10/10 scenarios identical, result
    or error text and the whole request sequence (method, URL, parameters in order, timeouts).
  - Live test, 6109 (25 Dec 2026, all three SIMBAD mirrors unavailable: CDS 404 on the capabilities endpoints,
    Harvard read timeouts, IDIA no connection): stdout (classification JSON), stderr (diagnostic line) and the
    catalogue file identical.
  - Existing behaviour kept: in NED's ConeSearchByTarget answer the column named `Redshift` (ID `n_zdf`, read with
    `use_names_over_ids=True`) is the number of redshift measurements; `in_services` uses it as the redshift, so a
    NED lookup only qualifies a galaxy when that count is 0 (|0| < z_max).
  - Existing behaviour kept: a SIMBAD galaxy without a redshift whose name NED cannot resolve ("Failed to resolve
    input object name") raises RemoteServiceError without 'no object found', so the pointing is classified as
    "SIMBAD/NED unavailable; run as MW".
  - Not replicated: astroquery's on-disk response cache for NED (active by default, 7 days, pickled
    `requests.Response` under ~/.astropy/cache/astroquery/Ned). Python can answer a repeated NED lookup from that
    cache, Rust always queries NED. Same classification unless NED's answer changed, or NED is unreachable, within
    the 7 days.
  - Approximated: the text of connection-level errors (requests/urllib3 exception reprs) in the stderr diagnostic
    line; the classification does not depend on it.

## lvm-dap-conf `do_plots: 1` figures wired into the Rust driver (Claude, 25 Dec 2026)

- Sites, in the Python order (dap.py): integrated spectrum `output_m.{label}.{fmt}` (1124, `plot_spec_art_hdu`, no
  try: an exception stops the run after its prints); stellar velocity-map interpolation `vel_map_interp_{label}.png`
  (1546-1558, inline matplotlib, new `src/plot_vel_map.rs`, no try); final BEST maps `{label}_{field}` for
  `flux_Halpha_6562.85_best_Cnn` and `med_flux_st`, then the BEST RGB maps `{label}_{Cnn}` (2493-2537, from
  `read_DAP_file` of the written DAP file; components from `re.fullmatch(r'flux_.*_best_(C[0-9]{2})')`, sorted;
  `bin_size = hdr_0.get('BINNED', 1) or 1`; the skip and `# Unable to ...` messages); first/last RSS diagnostics
  (2542-2550, `# Saved N first/last RSS diagnostic figures`); averaged spectrum `output_avg.{label}.{fmt}` (2610-2641,
  after the averaged MODEL is built and before the flux scaling).
- Figures are drawn with kuva (feature `plots`) and written as SVG at the reference path with its extension replaced
  by `.svg` (the reference writes PNGs). Built without `plots`, each figure prints a stderr warning instead.
- `str(exc)` of the caught exceptions drops the Python type prefix; refusals (`Unsupported: ...`) are not Python
  exceptions and stop the run. `read_DAP_file` warnings are printed as `UserWarning: <message>` (Python's warnings
  module adds the source location; not reproduced).
- Driver-level data parity (owner criterion: plotted data, limits, labels, units; no pixels): with
  `LVMDAP_RS_PLOT_TRACE=FILE` the Rust driver writes one JSON line per figure call with its inputs (arrays as
  digests of their exact bits, NaN canonical; scalars as Python values). `tests/extra/plot_capture_driver.py` writes
  the same lines from the Python driver by wrapping the four routines in the `lvmdap._cmdline.dap` namespace and
  matplotlib's `subplots` / `Axes.scatter` / `Figure.savefig` for calls made from dap.py, while real matplotlib
  3.11.2 (the poetry.lock version, from a separate overlay; the pinned env is unchanged) draws the reference PNGs.
  Equal inputs plus the per-routine parity replays above give figure parity.
- Result, binned frame 6109, production YAML with `do_plots: 1` (Python with matplotlib 3.11.2 vs Rust
  `--features plots`, separate Gaia cache copies): 14/14 figure calls identical (integrated spectrum, velocity map
  subplots/4 scatters/savefig, 3 BEST maps, 2 RGB maps, first/last diagnostics, averaged spectrum); products
  identical (tables 69/6, columns 16904/6, header cards 37872/6, images 11/0; the 6 differences are the input YAML
  path, output path and program name, as without plots); stdout identical except the Gaia cache directory in the
  Namespace line and matplotlib's 16 `findfont` font-weight warnings (stderr of the Python renderer). Wall time
  Python 1:57:49 (1.30 GB), Rust 13:38 (1.43 GB), cores 0-1 shared with other runs.
- Found during this check: `read_DAP_file` of the written product needs the TZERO-scaled int8 columns
  (`forced_status`, Gaia flags) read as astropy does (float64); fixed in `src/pt_tables.rs`, whole 6109 and 9379
  products replay identical.

## D8 get_ratio: documented difference from 2.1.6 (owner decision, 25 Dec 2026)

`StellarSynthesis.get_ratio` and `SPS_subtract_continuum` (`lvmdap/modelling/synthesis.py` lines 1462 and 1362, the
same expression) compute `ratio = np.divide(res_min, model, where=model>0) + 1` without `out=`: where `model <= 0`
(or NaN) NumPy leaves the entries of a fresh uninitialised array, so 2.1.6's continuum ratio there is whatever memory
held; the ratio is then median-filtered and interpolated, so those values reach the fit. Rust refused these fibres
(D8). This stopped `lvm-dap-run` with its default YAML (`lvm-dap_SN5_general_2.1.6`, `gas_fit_no_rsp` ->
`SPS_subtract_continuum`) on binned frame 6109.

Owner decision: where the model is <= 0 the ratio is exactly 1,
`np.divide(res_min, model, out=np.zeros_like(res_min), where=model>0) + 1`. Implemented in Rust
(`src/synthesis.rs`, `get_ratio`, which `sps_subtract_continuum` calls); the refusal is removed. This is a deliberate
difference from 2.1.6, not a replication. It is applied to both occurrences of the expression (the decision names
get_ratio; `SPS_subtract_continuum` carries the identical line, and it is the path that stopped lvm-dap-run).

Comparison reference: a patched copy of the pinned reference with only these two lines changed (production Python and
the pinned reference untouched; the copy carries PATCHED_D8.txt). Results of the checks are recorded below.

Checks of the D8 decision (25 Dec 2026):
- 6109 and 9379, production YAMLs, Rust with the decision against the earlier Rust products (= Python 2.1.6): no
  numeric difference, all images identical (6109: columns 16904/6, 9379: 16909/6; the 6 are the YAML path in INFO).
  Header cards: the YAML path in REPLAY and `DAP_SHA`/`DAP_GIT_SHA = '8d55494-dirty'` (the runs point
  LVMDAP_SOURCE_ROOT at the patched copy, whose working tree differs from the commit: correct provenance).
- lvm-dap-run, production YAML, binned 6109, Rust with the decision against unpatched Python 2.1.6: products
  identical except output_path / gaia_cache_dir (INFO, REPLAY, written YAMLs); stdout identical except Python's
  `threadpoolctl is not installed` RuntimeWarning (pinned environment). Python 1:55:08 / 0.95 GB, Rust 8:53 / 1.43 GB.
- lvm-dap-run, DEFAULT YAML (`lvm-dap_SN5_general_2.1.6`, `stellar_kinematics_method: grid_self`), binned 6109,
  Python = patched copy, Rust = decision: both complete (2.1.6 Rust stopped on D8 before). Same random_seed
  2612251655 (Python's clock seed, reused by Rust's lvm-dap-yaml-set-z from the copied frame YAML, the program's own
  reuse path); same pointing classification (SIMBAD/NED unavailable on both sides, run as MW). Products identical
  except the paths; stdout identical except Python's environment warnings (fresh-compile SyntaxWarnings of the copy,
  threadpoolctl) and the stellar CCF plot line (below). Python 50:25 / 0.95 GB, Rust 6:56 (5:46 rerun) / 1.43 GB.
- Stellar CCF figure (`_plot_stellar_ccf`, called for the integrated fit with `grid_self`): the Rust driver printed
  a placeholder `# Stellar CCF plot failed (NotImplementedError: ... not ported ...)`. It now draws the verified
  kuva port (src/plot_stellar_ccf.rs) and writes `ccf_integrated.{label}.svg` (feature `plots`; otherwise a stderr
  warning). The pinned Python environment has no matplotlib: its stub makes the call raise
  `ValueError: not enough values to unpack`, printed by the except clause; with matplotlib 3.11.2 the reference saves
  the PNG and prints nothing, which is what Rust now does.
- Unit replays against the patched reference (`LVMDAP_REF_PATCH=D8` lets the hash guard of check_wls.reference accept
  a copy whose only change is the two documented lines: undoing them must give the pinned hash):
  check_synthesis_below_cut 10/10 (1,741,228 values), check_synthesis_gas 11/11 (894,243 values),
  check_synthesis_kin 24/24, check_synthesis_av 17/17; RNG state and stdout identical, 0 refusals.
  Note: Python-side BLAS must run single-threaded (OPENBLAS_NUM_THREADS=1, as verify.sh and the production runs do);
  with two OpenBLAS threads NumPy's dot products change their summation order and one fitted coefficient differed
  by 1-2 ulp in 5 gas cases, also against the unpatched reference and at older commits (not a port difference).
  check_synthesis_sfh 8/8 (1,139,575 values), check_rsp_single_main (25 end-to-end cases and the table checks),
  check_rss_adopt_fit 19/19 (with the new `label` / `output_path` fields of AdoptArgs); all identical, 0 refusals.
- With `--features plots` the default-YAML run writes `ccf_integrated.dap-rsp342-sn5-00006109.svg` and prints no CCF
  line (products as above).

## dap_tools.interp2d_scattered_linear / interp2d_scattered_array, pek_tools_PM_dependent.interpolate_ha_kinematics (src/stellar_field.rs, src/gas_velocity_map.rs; 25 Dec 2026)

- `interp2d_scattered_linear` and `interp2d_scattered_array` ("not called within lvmdap") share one body: the
  NearestNDInterpolator built first (cKDTree), then `nearest` everywhere, or `LinearNDInterpolator(fill_value=nan)`
  with nearest values where the result is not finite. The linear variant keeps anchors where X, Y and val are
  finite; the array variant only filters X and Y (NaN values stay anchors), and a target row is replaced as a whole
  when any of its values is not finite. Each value column is interpolated with the same simplex and barycentric
  weights, accumulated in vertex order as SciPy's `_do_evaluate`. Rust takes 1-D (flattened) coordinates with the
  shapes kept by the caller, and float64 values; NumPy keeps an integer dtype for `nearest` with integer values
  (same values).
- `pek_tools_PM_dependent.interpolate_ha_kinematics(tab_pt, tab_pm, sn_cut)` is `pek_tools.interpolate_ha_kinematics`
  with the line key fixed to `Halpha_6562.85` and the warning text `No usable Halpha anchors; ...`; its
  `_table_value` inlines the same `_measurement_column` lookup (old names within 0.004 A), so the Rust function is a
  wrapper over the verified one.
- Replays on the pinned-reference products of binned 6109 and 9379: `tests/extra/check_interp2d_variants.py` 90/90
  identical (anchors every 2nd/3rd fibre, targets outside the hull and NaN, linear/nearest/invalid method, NaN
  values and coordinates, 1-3 value columns, collinear anchors, shape errors; QhullError texts compared exactly up
  to the options block, which is compared as a token set because SciPy's option order follows the Python hash seed);
  `tests/extra/check_ha_kinematics.py` 114/114 (both modules, plus old-name columns for the PM-dependent variant);
  `tests/extra/check_stellar_field.py` 50/50 (interp2d_scattered methods and the stellar-field interpolation).
  Logs: runs/claude-audit-2512/{interp2d_variants,ha_kin_pmd,stellar_field_2512b}/check.log.

## dap_tools.DAP_extract_coeffs (src/dap_extract_coeffs.rs, src/py_set_order.rs; 25 Dec 2026)

- `rsp_ids = list(set(rsp_ids))` makes the template order (and so the vstack order of the rows before the final
  `sort('rsp')`, and the order of equal-`rsp` rows after it) depend on CPython's string hash, i.e. on
  PYTHONHASHSEED. Rust reproduces CPython 3.12 exactly: SipHash-1-3 over the Latin-1/UCS-2/UCS-4 bytes of each
  string, with the secret derived from the seed by `lcg_urandom` (seed 0 gives the zero key), and the set's
  insertion/probing (LINEAR_PROBES 9, PERTURB_SHIFT 5, resize at fill*5 >= mask*3). The seed comes from
  PYTHONHASHSEED as in Python; when it is unset or `random`, Python uses a random secret (order not reproducible),
  and Rust uses seed 0 (documented difference: a fixed order instead of a random one).
- vstack follows astropy (outer join, native-endian common dtype: FITS `>f8` columns become `float64`, missing
  columns masked, the last non-None unit/description kept). `id_fib` takes `rsp.split(".")[1]` (an id without '.'
  gives `IndexError: list index out of range`) parsed with Python `int()` rules (`ValueError: invalid literal for
  int() with base 10: '...'`), `id_rsp.astype(int)` gives NumPy's error text, and the renames astropy's KeyError
  texts. The final `sort('rsp')` is NumPy's default (unstable) argsort, reproduced by src/np_argsort.rs on the
  keys as float64 (refused above 2**53), so the order of equal-`rsp` rows also follows the set order.
- Replays on the pinned-reference DAP products of binned 6109 and 9379 (`tests/extra/check_dap_extract_coeffs.py`,
  run under PYTHONHASHSEED=0, 1, 7 and 4294967295, the same seed in both): 35/35 identical for every seed
  (set-order unit cases with ASCII, Latin-1, UCS-2 and UCS-4 strings and resizes; whole tables, first 10 rows,
  one row, no W column, bad id). Logs: runs/claude-audit-2512/extract_coeffs/seed*.log.

## memory_diagnostics report wired into lvm-dap-conf (owner option (a); src/memory_diagnostics.rs, src/dap_conf.rs; 25 Dec 2026)

- With `LVMDAP_MEM_PROFILE` set, every `_mem.report(...)` checkpoint of `_run_dap_yaml` (after_imports to
  before_average_model, the per-fibre `before_rss_fiber` / `after_fit_before_retain` / `rss_fiber` reports every
  `LVMDAP_MEM_EVERY` fibres and at the last one, `after_secondary_fiber_N` inside `run_two_component`) prints the same
  lines as Python, in the same order and at the same place in stdout (`after_rss_fits_before_stack` after the Gaia
  annotation). The `fiber_results` pool lines (`bright_stellar`, `preliminary_RSS_stellar_NP_PM`, `preliminary_PEK`,
  `component_loop`, `forced_secondary`) are printed under Python's conditions. The PSS is sampled from this process
  every 0.1 s around the pool (Rust uses threads, not forked workers); Rust fits the Step 3 forced fibres serially and
  samples around that loop.
- Values differ by design (owner option (a)): process figures (t, RSS, HWM, USS, CGROUP, PSS) and shallow
  `sys.getsizeof` sizes are not comparable. The sizes describe Rust buffers: `last_model_hdu` is float32 (Python
  float64); `output_model` and `gas_spectra_for_pek` grow one row per fibre in Rust (Python preallocates the full
  lists); Rust table byte counts are 8 bytes per numeric cell (int8 flag columns are held as i64).
- Replay on binned 6109 (production YAML with output paths changed, `--fiber-workers 2`, MemoryMax=6G, single-threaded
  BLAS; Python 1:16:50, Rust 3:08): all 508 normalized `# MEM...` lines have identical labels, object names, fields
  and order. 46 lines differ only in the buffer sizes above (12 `last_model_hdu`, 15 `output_model`, 17
  `gas_spectra_for_pek`, 1 `tab_best` byte count). The stdout without `# MEM` lines, timings and paths is identical,
  and the products differ only in the YAML path (INFO, REPLAY) and the entry-script COMMENT. Logs:
  runs/memprof-6109/{py.log,rs.log,py_mem_norm.txt,rs_mem_norm.txt,stdout_diff.txt,cmp_py_vs_rs.json}.
- The replay found two driver defects, both fixed:
  1. `correct_degenerate_best_groups` adds `degen_{key}_best` int8 columns to `tab_best` in place. Rust copied only
     float columns back from its working table, so these columns were missing (3318 instead of 3556 columns at
     after_pm_pek_best). The compact profile drops them, so compact products were not affected. A `full`-profile
     product would have lacked them (inferred from `product_parameter_tables`; no full-profile replay was run). They are now copied back and written as astropy writes an int8 Table column
     (TFORM `L`, nonzero as T; checked with astropy 7.2's BinTableHDU and table_to_hdu).
  2. Text captured from `fit_pek_rss` / `run_two_component` already carries its line ends (progress bars as
     `\r...` with a final `\n`), but the driver printed each entry with an extra newline. This affected the earlier
     runs as well: one line per progress bar and a blank line after `# Component subtraction` (6109: Python 130
     stdout lines with 2 blank, Rust 352 with 8). It is now printed verbatim, and the stdout bytes match.

## _cmdline/cube_gen.py make_spatial_grid / generate_cube / main, lvm-dap-3dcube-gen (src/cube_gen.rs; 25 Dec 2026)

- WCS (owner decision of 24 Dec 2026): `wcs.world_to_pixel` and `wcs.all_pix2world` of the RA---TAN/DEC--TAN grid go
  through the fits-well crate 0.5.0 (Cargo feature `wcs`, no default features, so no rayon threads); no WCSLIB.
  These are the only WCS-computed values. Status: **verified within tolerance** (1e-8 arcsec). Everything else is
  bit-identical when Python's coordinates are injected.
- Not WCS: the reference direction (ERFA `s2c`/`c2s` formulas, NumPy pairwise mean, `Longitude` wrap in radians) is
  bit-identical to astropy on all four binned frames. The `wcs.to_header()` cards are the WCSLIB cards of
  `cube_write::celestial_to_header` (same keywords, order, `%.14G` values and comments as astropy 7.2).
- `np.unique(axis=0)` + `cKDTree.query(k=2)`: the minimum nearest-distinct-neighbour distance by direct search
  (`sqrt(dx*dx + dy*dy)`, the sums cKDTree forms in 2-D).
- Scratch cubes: float32/uint8 big-endian files in `.lvmdap-cubegen-*` under the output directory, written block by
  block and copied into the staged FITS (same bytes as astropy's memmaps and writeto), then `os.replace`. Blocks run
  in groups of `--fiber-workers` threads (Python: a forked pool). Results are identical (blocks are independent).
- Warnings are printed as `UserWarning: message` (Python prefixes the source location), as in the other ports.
- Refused (Unsupported): `.gz` output names (astropy would gzip), flux units other than the one `read_frame`
  accepts, non-numeric `BINNED`.
- Replay `tests/extra/check_cube_gen.py` on the four binned SFrames (log runs/claude-audit-2512/cube_gen/check.log):
  10/10 cases. The cases are each frame at the default spaxel size, `--spaxel-size 40`, `--fiber-workers 2`, the
  LMC frame twice (multi-frame header branch), and the errors (negative and NaN spaxel size, a missing input).
  - With Python's coordinates injected: cube files byte-identical, printed text and warnings identical.
  - The CLI with fits-well's coordinates: exit status, stdout and stderr identical. The argparse paths (help,
    missing `--output`, invalid float, `--fiber-workers 0`, unknown option) are identical too (6/6).
  - Largest WCS differences: projected positions 1.4e-10 arcsec, SLITMAP ra/dec 6.8e-10 arcsec.
- How the products change with fits-well's coordinates (reported, owner request). The projected positions set the
  minimum fibre spacing, and so the default spaxel size. PIXSCALE changes by at most 7e-13 relative (3489:
  47.429969279183844 vs 47.42996927915293), which changes KERRAD, the last `%.14G` digit of CDELT1/2 in 4 of the 6
  default-size runs, and the reconstructed values:
  - FLUX: up to 2891 of 19.8M float32 values (0.015%), max relative 4.4e-5 on near-zero fluxes (6109: 439 values,
    max abs 5.4e-20);
  - IVAR: up to 890 values, max relative 1.2e-7;
  - SKY: up to 70 values, max relative 1.2e-7;
  - LSF: at most 1 value;
  - MASK: identical.
  With `--spaxel-size` given, only KERRAD and a few hundred values at the float32 rounding level change.

## cube_io.load_3dcubegen_cube: plain cubes and CUNIT3 (src/cube_load.rs; 25 Dec 2026)

The two refusals left open on 24 Dec are now ported. The WCS part is **verified within tolerance**, the rest is
bit-identical.
- Plain (non-LVMCUBE) cubes: `wcs.celestial.all_pix2world(xx, yy, 0)` through fits-well 0.5.0 (owner decision of
  24 Dec 2026). `wcs.celestial` is WCSLIB `wcssub(WCSSUB_CELESTIAL)`:
  - the longitude and latitude axes are renumbered 1 and 2 in header order, with their CTYPE, CUNIT, CRVAL, CRPIX,
    CDELT, CROTA, PC or CD sub-matrix and PV cards, plus LONPOLE, LATPOLE, RADESYS and EQUINOX;
  - with DEC on axis 1, `all_pix2world` returns (dec, ra) and the reference's `ra, dec = ...` keeps that order.
    This existing imperfection is reproduced;
  - a non-zero PC/CD element linking a celestial axis with axis 3 raises `NonseparableSubimageCoordinateSystemError`
    (WCSLIB status 13, text probed);
  - `WCS(header)` raises `InvalidTransformError` when `celset` finds no pole latitude: cylindrical, pseudo-cylindrical
    and quad-cube projections with the cube's explicit LATPOLE = CRVAL2. The port raises it at the same statement,
    mapped from fits-well's `PoleDefect::NoLatitude`. Other fits-well errors are refusals;
  - pixels the projection rejects give NaN, as astropy does.
- CUNIT3 and the WAVE BUNIT:
  - `u.Unit` for Angstrom/AA/angstrom, nm/nanometer, um, micron, mm, cm, m and pm, with astropy's `_to(u.AA)` scales
    (for example nm 9.999999999999998), multiplied element by element as in `to_value`. The printed line uses
    `str(unit)`;
  - non-length units (Hz, A, deg, s) raise 'Cube axis 3 must be a wavelength axis';
  - with CTYPE3 WAVE/AWAV, `WCS(header)` runs WCSLIB `wcs_units` first. AA and micron ("Invalid symbol in EXPON
    context") and Hz/A ("Mismatched units type") raise the probed InvalidTransformError text. Without CTYPE3 the
    axis is linear and unchecked;
  - other spellings, other CTYPE3 values, and a non-length BUNIT are refused.
- Replay tests/extra/check_load_3dcubegen_cube.py on binned 3489 and 6109 (runs/claude-audit-2512/cube_load/replay.log):
  160 identical, 0 refusals, 246,324,185 values compared.
  - 56 plain-cube cases: TAN, CD and PC rotations, CROTA2, SIN, ZEA+LONPOLE, CAR, AIT, GLON/GLAT, DEC first, SIN
    beyond the sphere, RA coupled to axis 3, nm, and mm without CTYPE3, with and without create_cube_mask, plus ROIs;
  - 16 unit cases.
  RA/Dec of plain cubes: largest difference from astropy 4.7e-9 arcsec (tolerance 1e-8). Every other output (wave,
  flux, error, LSF, mask, the other PT columns, headers, printed lines, errors) is bit-identical.

## WCSLIB celestial header rules shared by the cube loader and writer (src/wcslib_cel.rs; 25 Dec 2026)

- `cube_io.write_dap_parameter_cubes` takes `WCS(original).celestial.to_header(relax=True)`. It no longer refuses
  everything other than RA---TAN/DEC--TAN with CDELT. The `wcshdo` card layout and values were probed on astropy
  7.2 / its WCSLIB:
  - cards: WCSAXES, CRPIX, PCi_j, CDELT, CUNIT, CTYPE, CRVAL, PVi_m, LONPOLE, LATPOLE, MJDREF, RADESYS, EQUINOX,
    SPECSYS;
  - linear form: PC when any PCi_j is present (missing elements identity). Otherwise CD (missing elements 0, `cdfix`
    unit diagonal for an all-zero row and column, CDELT then 1, so a cube with only CD3_3 gets 1 deg/pixel
    celestial axes: an existing imperfection, reproduced). Otherwise CROTA of the latitude axis, with PC from plain
    cos/sin of CROTA*D2R (CROTA2 = 90 gives PC1_1 = 6.1232339957368E-17), lambda = CDELT_lng/CDELT_lat,
    PC_lng,lat = -sin/lambda and PC_lat,lng = sin*lambda. CROTA1 is ignored. Only PC elements that differ from
    identity are written;
  - CTYPE comments: "{axis}, {projection} projection" cut to 47 characters, from the WCSLIB axis names (Right
    ascension, Declination, Galactic, Ecliptic, Helioecliptic, Supergalactic, generic Longitude/Latitude) and the 28
    projection names. yzLN/yzLT axes get "Coordinate type code{projection} projection";
  - PV cards of the latitude axis: "{code} projection parameter", in header order;
  - LONPOLE and LATPOLE as WCSLIB `celset` leaves them. For theta0 = 90 projections (zenithal, XPH): LONPOLE given,
    else 180 (0 at CRVAL = 90), and LATPOLE = CRVAL of the latitude axis. For the others, fits-well's `celset` port
    gives the pole (CAR without LATPOLE: LONPOLE 0.0, LATPOLE 85.078469942344, identical text);
  - RADESYS: written for RA/ELON/HLON axes. ICRS has no EQUINOX. FK5 and FK4/FK4-NO-E take EQUINOX, default 2000
    or 1950. Without RADESYS, EQUINOX < 1984 gives FK4, else FK5; neither gives ICRS;
  - `%.14G` values keep exponent text such as -5.5555555555556E-05 and 2E-05;
  - CRDERi then CSYERi of the kept axes, renumbered ("[deg] Random/Systematic error in coordinate"), after
    LATPOLE; TIMESYS ("Time scale") before MJDREF;
  - DATE-OBS / MJD-OBS through WCSLIB `datfix`. With only DATE-OBS, MJD-OBS comes from the integer
    Julian-day-number formula (C division) plus (hour + (minute + sec/60)/60)/24. With only MJD-OBS, DATE-OBS is the
    date, plus the time with seconds rounded to the millisecond (written without decimals when whole); the carry
    stops at the hour, so MJD 59999.999999999 gives '2023-02-24T24:00:00', an existing imperfection reproduced.
    With both, both are written as given, even when inconsistent. The two formulas were validated against astropy
    on 1500 random dates and 4505 random MJDs (identical text);
  - any other card `wcshdo` would write is refused: CNAME, time keys (TIMEUNIT, TREFPOS, XPOSURE, TSTART, ...),
    spectral auxiliaries (VELOSYS, SSYSOBS, ZSOURCE, RESTFRQ, ...).
- The cube loader uses the same sub-WCS (the same linear form) as the fits-well input, so PC/CD/CROTA/cdfix
  resolve identically in both routines.
- Still refused: CUNIT other than deg, RADESYS GAPPT and others, PV on the longitude axis, EPOCH and DATE*/MJD*
  other than DATE-OBS/MJD-OBS, RESTFRQ, RESTWAV, VELREF, OBSGEO, WCSNAME, PS, alternate WCS letters, and RA/Dec of
  XPH cubes in the loader (fits-well has no XPH).
- Check tests/extra/check_wcshdo.py: the celestial part of the pinned lvm-dap-3dcube-gen cube headers of binned 6109
  and 9379, with 109 variants each. The variants cover every projection, with and without LATPOLE, a southern
  CRVAL, the linear forms, PV, the axis systems, RADESYS/EQUINOX, poles, exponent values, coupling and |CRVAL2| > 90.
  Result: 232 of 240 card images or exception texts identical, and the 8 listed refusals (arcsec, GAPPT, PV1_1,
  VELOSYS) (runs/claude-audit-2512/cube_write/wcshdo.log). The variants also include dates, CRDER/CSYER, TIMESYS and
  a MUSE-like CD header. After the refactor, the write_dap_parameter_cubes replay is still 16 of 16 byte-identical,
  load_3dcubegen_cube 160 of 160, and cube_gen 10 of 10.
  |CRVAL2| > 90 matches by class only; the WCSLIB message has source line numbers, as in the original TAN port.

## _cmdline/cube2map.py::_main, lvm-dap-cube2map (src/cube2map.rs; 25 Dec 2026)

- Port of the whole `_main`:
  - the argparse parser and help (formatted at run time by py_help);
  - the debug `pprint` of the Namespace (wl_range is the default int tuple or the list of floats given);
  - `_no_traceback` without `--debug`;
  - the wavelength `CRVAL3 + CD3_3 * (arange(NAXIS3) + 1 - CRPIX3)`, with NumPy int/float promotion for each
    operation;
  - `np.nanmean` of the flux planes in the data dtype (NaN replaced by 0, planes summed in order, quotient in
    float64, cast back);
  - the error map `sqrt(nansum(err**2)/mask.sum())` in float64 (NumPy 2 promotion of float32 / int64);
  - the SNR map with `where=error_map > 0`;
  - the "Mean of empty slice" and "invalid value encountered in divide" RuntimeWarnings;
  - `WCS(header, naxis=2).to_header()`, then OBJECT, CUBEPATH (CONTINUE cards for long paths), WLINI and WLFIN;
  - the PrimaryHDU, ERROR_MAP and SNR_MAP layout;
  - the output name `{basename without '.fits'}_{int(wli)}-{int(wlf)}.map.fits.gz`.
- `WCS(naxis=2).to_header()` (`cube_write::wcs_naxis2_to_header`): WCSLIB reads only axes 1 and 2, so the cards of
  higher axes are dropped (CD3_3, CTYPE3, CRDER3, ...). Then the celestial header rules of src/wcslib_cel.rs apply
  (the CD matrix becomes PC plus CDELT; RADESYS/EQUINOX; DATE-OBS/MJD-OBS datfix; CSYER). WCSs whose celestial axes
  are not axes 1 and 2 are refused.
- Fix in py_argparse, a shared module: CPython 3.12.16 matches an option with integer nargs N as `[AO]{N}`. So
  option-like strings are accepted as its values (`-w -inf 5550`, and `-w -v 1` gives "invalid float value: '-v'").
  This applies for N >= 2; an explicit nargs=1 is not distinguished from nargs None. The integer-nargs CLIs were
  replayed again with this change (runs/claude-audit-2512/argparse_ao/).
- Warnings go to stderr as `RuntimeWarning: message`; Python adds the source location and the code line.
  Refused (Unsupported): the traceback of an exception under `--debug`; scaled or non-float images; data that is not
  3-D; a flux/error shape mismatch; an NAXIS3 that differs from the data.
- Inputs: no MUSE cube is available. Following the owner decision for missing inputs ("verified with synthetic
  data"), the test builds MUSE-format cubes from the LVM cubes that the pinned lvm-dap-3dcube-gen made from binned
  SFrames 6109 and 9379:
  - a 5300-5700 A crop;
  - a MUSE-style header (CD matrix, CD3_3, AWAV, FK5, DATE-OBS/MJD-OBS, CSYER, CRDER3);
  - a STAT HDU of 1/sqrt(IVAR);
  - an OBJECT card.
  Variants: a PC/CDELT header with integer CRVAL3/CD3_3/CRPIX3 and no MJD-OBS, float64 data, an all-NaN spaxel
  row, a long path (CONTINUE), and 'a.fits.b.fits'.
- Check tests/extra/check_cube2map.py runs the pinned `_main` as a subprocess and the Rust binary with the same
  argv, working directory and COLUMNS. matplotlib is imported but unused, so it is stubbed after astropy is
  imported.
  Result: 37 of 37 cases identical (runs/claude-audit-2512/cube2map/check.log). Compared: exit status, stdout, the
  warnings (by category and message), argparse stderr, and the decompressed output bytes. The cases cover:
  - default, given, empty and partly covered windows;
  - verbose and debug;
  - `-o`;
  - a missing file, a missing CD3_3 or OBJECT, and a missing output directory;
  - NaN and -inf windows (astropy's "Floating point nan values are not allowed in FITS headers.");
  - eight CTYPE1/CTYPE2 pairs: a lone RA or DEC, RA with GLAT, TAN with SIN, RA twice, DEC with ZEA, GLON with DEC, and
    DEC first (its RA value becomes a latitude above 90);
  - help and the argparse errors.
- WCSLIB errors raised by `WCS(header)`, now with astropy's exact text (src/wcslib_cel.rs, probed on astropy 7.2):
  - `wcs_types`: the first celestial axis fixes its expected partner (RA <-> DEC, xLON <-> xLAT, xyLN <-> xyLT,
    same projection). A later celestial CTYPE that differs gives "InconsistentAxisTypesError: ERROR 4 in wcs_types()
    at line 3190 ...: Inconsistent projection types (expected DEC--TAN, got GLAT-TAN in CTYPE2).". A lone celestial
    axis gives "... line 3205 ...: Unmatched celestial axes.". The cube loader raises these at `WCS(header)`, before
    the CUNIT3 and pole checks, as wcsset does.
  - |CRVAL| > 90 on the latitude axis: zenithal and XPH projections give WCSLIB's two-part celset text ("ERROR 7 in
    wcsset() ... ERROR 4 in celset() ... No valid solution for latp ..."), whatever LATPOLE is. The writer replay had
    only compared the class of this error; it now compares the text. astropy accepts such headers for the other
    projections (CAR, AIT, MER, CEA). fits-well's pole has not been compared there, so the writer now refuses them
    (variant dec100_car, listed). check_wcshdo: 234 of 244 identical and 10 listed refusals (wcshdo.log).
- verify.sh test (tests/check_reference.py): HEAD's src/bin/lvm-dap-cube2map.rs was a fitsio approximation, not a
  port; it read only CRVAL3/CD3_3/CRPIX3 and ignored the celestial WCS. The test cube had CTYPE1 RA---TAN and no
  latitude axis, which the pinned cube2map rejects ("Unmatched celestial axes."). So the cube now gets CTYPE2
  DEC--TAN and CRVAL2. The numerical assertions (mean, RMS and S/N maps, endpoints, NaNs) are unchanged, plus a
  check that the DEC--TAN card is present.

## Program version 3.0.0 and release date (owner decision, 26 Dec 2026; src/version.rs)

- **Expected difference.** The Rust port is version 3.0.0 (Cargo.toml). `DAP_VERSION` (`lvmdap.__version__` in
  Python, '2.1.6') is now `crate::version::VERSION`, so the DAP_VER / dap_ver header cards, the `lvm-dap --version`
  text of lvm-dap-conf, `code_version` ('3.0.0+<sha>') and the Gaia cache CODEVER card of lvm-dap-gaia-stars carry
  3.0.0. `DAP_DATE` (Python `dap_date = '2026-12-16'`) is the release date '2026-12-25' (`RELEASE_DATE`).
- **Not changed.** PRODVER (product format, `production_products.PRODUCT_VERSION`) stays '2.1.6'. The two
  dap_v120 variants keep their own dap_ver ('1.2.0.260421' / '1.1.0.251027'), which are not `__version__`.
- **Readers.** `read_DAP_file` tests `Version(DAP_VER) >= Version('2.0.0')`: 3.0.0 takes the same 2.x branch, and
  the verbose line reads `# LVM-DAP version: 3.0.0 (2.x)`. `gaia_live.cached` checks only that CODEVER is non-empty,
  so caches written by either side stay valid for the other.
- **Comparisons.** tests/extra/cmp_dap_products.py reports, and does not count as differences, header cards whose
  Python value starts with '2.1.6' and Rust value with '3.0.0' with the same remainder and comment, DAP_DATE
  '2026-12-16' against '2026-12-25' with the same comment and card width, and text cells with the same version
  pattern. Every such case is listed under "EXPECTED program-version differences".
- **`--version`.** Every Rust command accepts `--version` as its only argument and prints `<command> 3.0.0`; in Python
  only `lvm-dap` handled it (lvm-dap-conf keeps the Python form `lvm-dap <version> (<path>)`). Any other argument
  list is parsed as before.

## _cmdline/dap_clean_st_mw.py::measure_mw_foreground and main, lvm-dap-clean-st-mw (src/mw_foreground.rs, src/clean_st_mw_main.rs; 26 Dec 2026)

- **measure_mw_foreground.** The per-fibre PM (`fit_rss_pm_clusters`, `reconstruct_pm_from_strong`), NP
  (`flux_elines_RSS_EW_cl`, direct names, `max(30, N_MC)` draws from the fibre stream of `fiber_random_state(2, i)`),
  PEK (`fit_pek_rss` with the scalar bounds/restart broadcast to every fibre), sigma columns, BEST and the degenerate
  group correction, in the reference order. The catalogue `blended` flag is computed in float64 from the float32 rest
  wavelengths with zero separations replaced by inf; the replacement LSF is the float32 masked median (even counts:
  `(lo + hi) / 2` in float32). `random_seed` None (OS entropy) is refused.
- **Validation.** tests/extra/check_mw_foreground.py wraps the pinned function inside the pinned `main` on the real
  first pass of the binned SFrame 3489 (IC 1613; 109 fibres, 67 galaxy and 42 MW donor fibres, 34 Gaia stars
  subtracted), saves its exact inputs and returned tables, and replays them in Rust: NP, PM, PEK and BEST, 12154
  columns, every value, mask, name and order identical. The 238 `degen_*_best` flags are np.int8 in Python and
  int64 in the Rust table; `dap_conf::out_cols` writes them as int8 (as for lvm-dap-conf's BEST), so the FITS columns
  agree (runs/claude-audit-2512/mw_foreground/check.log, check_rs.log).
- **main.** Float32 stores of the reference are kept: the MW plane is rounded to float32 after `subtract_line_groups`
  (`mw_model[i] = model`, one store per row) and after the donor interpolation; the LSF is `LSF / 2.354` in float32.
  Refused: a target missing from the Local Volume catalogue (SIMBAD `query_object` / NED lookups of
  `galaxy_redshift` not ported), `do_plots: 1` (MW maps), `random_seed` None. `args.output_dir.resolve()`: the
  absolute path, with symlinks resolved when the directory exists.

### Local Volume refit follow-up (binned IC 1613 frame 3489)

The Rust refit now selects the brightest eligible galaxy continuum fibre,
excluding Gaia fibres whose cleaning failed. It reuses the selected template,
extinction and velocity prior for the integrated fit and bright-fibre fits,
with the pinned sigma cap and per-fibre random stream. The kernel in
`convolve_sigma` evaluates the squared normalized offset with scalar libm
`pow`, preserving the pinned NumPy scalar operation. The old multiplication
differed by one ULP in 12 of 601 taps and changed the adopted solution for
fibre 42 on frame 3489.

The FITS table reader accepts Astropy's signed int8 column representation
(`TFORM=B`, `TZERO=-128`, no `TSCAL`). Other scaled columns retain their
existing refusal. Archives reject assigning to scaled PT columns.

The C02 foreground discrepancy at row 51, pixel 7366 came from the
He I 7281.35 width cap. Python squares the intrinsic width as a NumPy
scalar and the instrumental width as a NumPy array. Using scalar libm
`pow` for the former reproduces the reference rounding. The full binned
3489 replay matched all 17 products after checking run metadata. Binned
6109 and 9379 each matched seven products. The same 6109 binary produced
the same result on node A and node C.

## 2026-12-29 · Unported branch found by the inject-and-recover simulation (open)

- Where: `src/dap_conf.rs` (the strong-stellar selection in the RSS fit). When no spectrum passes
  `flux_c > sn_cut_st * flux_e`, the Python reference copies the integrated RSP fit to every fibre. Rust returns
  `Unsupported: ... not yet wired` and stops after the first pass.
- Found by: the K = 2 noise level of the inject-and-recover test (binned frame 3489, Rust bins, 3.1.0, noise twice the
  frame uncertainty). No fibre had a strong stellar component. K = 0.5 and K = 1 do not reach this branch.
- Status (29 Dec, owner request): ported exactly from dap.py 1392-1408. Every fibre adopts copies of the
  integrated RSP and COEFFS tables with `id` replaced by the fibre id (appended when absent), accumulated in fibre
  order in batches of 64. No bright-fibre fits, interpolation, velocity-map figure or SPS update take place, and the
  bright-fibre tables stay absent, as in Python. No tolerance changed. Verified (29 Dec): the K = 2 refit with the
  fixed build logs "No spectra with strong stellar component: END ALL" in the first pass, then completes the Local
  Volume refit (1 strong-stellar fibre) and writes the final products. Closed; ships in 3.1.1.

## 2026-12-29 · Adopted stellar model level (deliberate deviation from Python 2.1.6, 3.1.2)

- Found by: the DESI-RSP simulations of the Python 2.1.x paper (owner bug report "the adopted stellar model is too
  low by the dust attenuation", 29 Dec 2026). Same bug in Python 2.1.2–2.1.6 (`dap_core.py:8009` in 2.1.6) and in
  Rust ≤ 3.1.1, which replicated it exactly.
- Cause: in the adopted branch of the fibre fit the model is rebuilt from the coefficients normalized to sum 1,
  attenuated by A_V and multiplied by the observed (already attenuated) median flux `med_flux`. It is never
  renormalized after the dust, so its level is low by about 10^(-0.4 A_V q(λ_norm)). The smooth additive correction
  restores the total continuum, so the stellar absorption is diluted by that factor: Balmer absorption is
  under-subtracted and the Balmer emission fluxes (Hδ, Hγ, Hβ; weakly Hα) are biased low. The report measured
  −35 %, −20 % and −6 % in the BEST Hδ, Hγ and Hβ fluxes for 125 stars at S/N 20.
- Rust change (owner request): `src/rss_adopt_fit.rs` (adopted branch) multiplies the attenuated model by
  `med_flux / median(model)` over the same pixels that define `med_flux`, instead of by `med_flux`.
  `src/gen_output_model.rs` applies the same normalization, over WAVENORM·(1+z) ± 45 Å, to the stellar plane it
  rebuilds from `med_flux_st`. When that median is not finite or not positive, the 2.1.6 level is kept.
  `med_flux`, A_V, the kinematics and the coefficients are not changed. The first-pass fits (non-adopted
  branch and the integrated spectrum) fit attenuated templates and are unchanged.
- Switch: on by default. `adopted_model_renorm: false` in the config YAML, or `LVMDAP_ADOPTED_MODEL_RENORM=0` in
  the environment, gives the 2.1.6 behaviour bit for bit. Parity replays against the pinned Python 2.1.6 references
  must use that setting until the Python reference is corrected and regenerated. No tolerance changed and no
  reference was modified.
- Expected differences with the default: `model_ssp_min_uncorr`, the residual and gas planes, and every emission
  line measured on the stellar-subtracted spectrum in fibres fitted through the adopted branch with A_V > 0.
  Fibres with A_V = 0 change only by the template normalization (small). Unit tests: `stellar_level::tests`.
- Verified (29 Dec 2026). The bug is real in the Rust products: rebuilding the adopted model of the 3.1.0 product of
  binned frame 5584 (Rust bins, 83 fibres, A_V 0–0.72) with the 2.1.6 formula gives a level / observed continuum at
  5450–5550 Å equal to 10^(-0.4 A_V) (median ratio 0.998, correlation 1.000); the templates are normalized to 1 at
  WAVENORM (0.993–1.017). A/B test with installed 3.1.2 on the same frame and seed (2612291405), default against
  `LVMDAP_ADOPTED_MODEL_RENORM=0`: A_V, stellar dispersion and med_flux identical; BEST C01 fluxes new/old in fibres
  with A_V > 0.3 (42): Hδ 1.071, Hγ 1.040, Hβ 1.016, Hα 1.002; fibres with A_V < 0.05 and [O III] 5007,
  [N II] 6583, [S II] 6716: 1.000.
- 3.1.3 alignment with Python fdc7660 (owner review, 29 Dec 2026). `src/rss_adopt_fit.rs` already matches
  `scale_to_observed_flux` in `dap_core.py` (same formula, pixels, order and fallback); unchanged.
  `src/gen_output_model.rs` (`stellar_plane`) now follows `gen_output_model.py` of fdc7660: (1) no condition on the
  flux; 3.1.2 kept the 2.1.6 level when `med_flux_st <= 0`, which differed from Python by 37 % at A_V = 0.5 and 75 % at
  A_V = 1.5 for a flux of −0.3; (2) the convolved model is attenuated without the flux, its median over the finite
  window pixels is taken (`level` = 1 when not finite or not positive) and it is multiplied by
  `(med_flux_st / f_scale) / level`; (3) a missing WAVENORM card gives 5500 Å (3.1.2 skipped the correction); a
  non-numeric card is refused. The window is `|wave − WAVENORM·(1 + z)| <= 45` in float64, as NumPy 2 promotes the
  float32 WAVE against the float64 redshift scalar. With `LVMDAP_ADOPTED_MODEL_RENORM=0` the 2.1.6 expression (flux
  before the dust) is unchanged. Unit tests `gen_output_model::stellar_plane_tests`: target −0.3 at A_V = 0, 0.5 and 1.5
  reaches the window median; target 0 gives a zero model; missing WAVENORM equals 5500; renorm off is bit-identical to
  the 2.1.6 expression.
  Replay (`tests/extra/check_gen_output_model.py`, 22 cases on binned frame 6109, two DAP tables): against the pinned
  8d55494 with the three fdc7660 files overlaid (module-hash assertion skipped in a temporary copy) and Rust defaults,
  stdout, stderr, outcomes and all files identical, 0 mismatches; against the unmodified pinned 2.1.6 with
  `LVMDAP_ADOPTED_MODEL_RENORM=0`, likewise 0 mismatches. No pin, reference or tolerance changed.

## 2026-12-30 · Stellar model scaled to a negative median continuum (3.1.4, Python ab624ab)

Owner rule of 29 Dec 2026, Python 2.1.6 commit ab624ab (sdss/lvmdap,
`residual_continuum.stellar_model_for_negative_flux`, called in `dap_core` and `gen_output_model`). The port
(prepared in 375c542 from the uncommitted Python tree) was checked against the committed source and released in 3.1.4.

- Problem: in faint fibres `med_flux` (median of the observed spectrum in WAVENORM(1+z) ± 45 Å) can be negative
  after the sky subtraction (93% of the fibres of 6109). The 3.1.3 model, like fdc7660, is then multiplied by a
  negative number: inverted, its Balmer absorption becomes false emission subtracted from the gas.
- Rule: when `med_flux < 0`, replace the scaled model by the cubic spline through its medians in bins of
  `nsp_width` (default 51 Å; `median_fit_spectrum(..., method='spline', spline_k=3, spline_s=0, min_points_bin=3)`),
  constant beyond the first and last nodes, zeros if any sample is not finite. No mask; `smooth_method` is not
  read. Zero, positive and NaN fluxes: unchanged. `med_flux`, `e_med_flux`, `flux`, coefficients, A_V and kinematics
  unchanged.
- Rust: `src/stellar_level.rs::trend_for_negative_flux` (nodes from `decompose::median_nodes`, trend from
  `decompose::median_fit_spectrum_spline`), called in `src/rss_adopt_fit.rs` (adopted branch, width from
  `residual_cont::nspline_width`) and `src/gen_output_model.rs` (sign of `med_flux_st`, model already divided by
  `F_SCALE`). As in Python, `nsp_width` is read and validated only when the flux is negative.
- Switch: YAML `negative_continuum_trend: false` or `LVMDAP_NEGATIVE_CONTINUUM_TREND=0` gives the 3.1.3 behaviour
  (replay of the fdc7660 references). The rule is never applied with `adopted_model_renorm: false` (2.1.6 replay).
- Tests: four unit tests mirroring `tests/test_negative_stellar_continuum.py` (unchanged for 0, 1e-3, 2, NaN
  without reading the width; level −2 kept in the window with < 5% of the inverted line at Hδ; NaN samples and
  constant edges; all-NaN model gives zeros).
- Replay (30 Dec 2026): release 3.1.4 `lvm-dap-conf` on binned frame 6109 (archive inputs, seed 1797573812, two CPUs,
  Slurm) against the Python ab624ab reference (`pyref_ab624ab/6109`, 101 of 109 fibres with negative `med_flux`):
  all 16,904 product columns and all 11 images identical; only the version, date and SHA cards and the INFO
  configuration strings (paths) differ.

## 2026-12-30 · grid_self narrow stellar grid and stellar_sigma (prepared, unreleased; Python c5c79ca)

- **Source:** provisional Python branch `grid-self-default`, c5c79ca (A: e20c89e + bcdc8cc, B: c5c79ca), not in
  sdss/lvmdap main. Rust commit 382ca9f; no tag, no deployment (owner's decision pending).
- **Port:** `stellar_grid::fit_stellar_kinematics_grid_self` and the block after the first FIT3D loop in
  `rss_adopt_fit.rs`. The order of operations, min/max clipping, edge shifts (at most 3), the second FIT3D call from
  `copy_stellar_fit` of the first loop with the fiber's random stream continued, and "any failure keeps the first
  loop" follow the Python code. `RssFitArgs::stellar_sigma_settings` reproduces `_stellar_sigma_settings`, including the
  character iteration of a string value and the `ValueError` messages. The default `stellar_kinematics_method`
  is now `grid_self` in both places (fibre fit and LV conversion).
- **Not ported, on purpose:** `sigma_error_fallback`. In the reference the fixed-sigma branch of
  `non_linear_fit_kin` reads the missing `cf.losvd_set` and raises first, so `e_sigma` is nan, as Rust already gives;
  the grid `e_sigma` then replaces it.
- **Rust only:** `# Stellar GRID_SELF summary: N of M ... K failed` after the bright-fibre stage (Python's parallel
  workers discard their per-fibre lines; Rust's do too).
- **Unit tests:** `grid_self_narrow_range_around_first_fit` (13 x 7 grid, no shift), `grid_self_moves_from_the_edge`,
  `grid_self_errors`, `stellar_sigma_is_for_the_stars_only` (Python test_stellar_grid.py and the validation part of
  test_stellar_ccf.py; the mock-based CCF tests are covered by the runs below: default method and 1/5 rule in the
  logs, `fit3d` gives one fit and no GRID_SELF lines).
- **Simulations** (note of 2026-12-30, cases 3, 4 and one label of case 6; Slurm, 2 CPUs, same run seeds as Python;
  `analysis/sim_gridself_run.sh`, results in `analysis/sim_gridself_results/`):
  - Case 3 `sig200_st25_sn20_el1_r9`, `now.yaml`: 211/211 grids, 0 failed. Recovery equal to Python's to 0.1 km/s
    per sigma* range (v* rms 69.5 vs 69.4; sigma* at the 30 km/s limit in all ranges); Balmer -0.2, -1.4, -3.0,
    -5.0% (Python -0.2, -1.3, -3.0, -5.3%).
  - Case 4, `wide.yaml` (sigma max 250 for stars and gas): 211/211 grids, 0 failed. Per range equal to Python's
    (e.g. 150-200 km/s: recovered median 185, scatter 53.0, v* rms 98.7); Balmer -0.4, -2.9, -6.5, -9.9%
    (Python -0.4, -2.9, -6.5, -9.7%).
  - Case 6 label `st25_sn20_el1_r9`: v* rms 20.7 (first loop, Python and Rust) -> 12.4 with the grid (Python 12.5).
  - Fibre by fibre the products are close but not identical: in case 3, 133/210 fibres agree in v* within
    1e-6 km/s and 6 differ by more than 1 km/s (max 36 km/s, fibres at the sigma* limit). **The same level is
    already present without the grid:** the Rust first loop of `st25_sn20_el1_r9` (fit3d) against Python's
    fdc7660 first loop differs by more than 1 km/s in 7/211 fibres (median 0.05 km/s, max 17.5 km/s). The
    integrated fit is identical. The differences come from the FIT3D fibre fit on these full-resolution
    simulated frames, not from the grid port. Open: not traced further (owner rule: no new exhaustive campaigns).
  - Run time (2 CPUs, `--fiber-workers 2`): case 3 2007 s with the grid vs 1435 s first loop only (+40%);
    `st25_sn20_el1_r9` 1848 vs 1249 s (+48%); case 4 2514 s.
  - `--output-profile full` is not wired for the RSS products of `lvm-dap-conf` in Rust; the runs use `compact`
    (the RSP, COEFFS and BEST tables compared here are in both).

## 2026-12-30 · Stellar sigma* limit by pointing type in lvm-dap-run (Rust only, deliberate, unreleased)

- **Owner decision (2026-12-30):** 30 km/s stays for the Milky Way pointings; Local Volume galaxies take 150 km/s
  and the Magellanic Clouds a limit set by their known dispersion. The runner, which writes the per-pointing YAML,
  applies it.
- **Rust:** `local_runner::stellar_sigma_by_pointing`, called from `run_prepared` after the cloud and note edits.
  Kind `cloud` when `gas_prior_source` is LMC, SMC or MagBridge; kind `lv` when `lvm-dap-pointing-type` returns `lv`
  without a note (also when the frame has no OBJECT and runs a single pass). With `stellar_sigma` null and
  `stellar_sigma_<kind>` set, it writes `stellar_sigma` and, if null, `stellar_grid_self_sigma_range` = upper limit,
  and prints `# Stellar sigma* by pointing (...)`. Packaged: `stellar_sigma_lv: [30, 10, 0.1, 150]`,
  `stellar_sigma_cloud: [30, 10, 0.1, 90]` (about 3 x the SMC literature value of 27.5 km/s, so that the per-fibre
  scatter of 30-50 km/s is not cut at the true value). Milky Way pointings are unchanged; the gas keeps `sigma[3]`.
- **Difference from Python:** Python `local_runner.run_prepared` (c5c79ca) has no such rule. With the packaged YAML,
  Rust and Python YAMLs and products differ for LV and cloud pointings until Python adopts it. Note for the Python
  session: `docs/NOTE_PYTHON_stellar_sigma_by_pointing.md`.
- **Evidence:** Rust simulation on `sig200_st25_sn20_el1_r9` (`analysis/sim_gridself_results/recovery.txt`, stars-only
  wide run): widening only the stellar limit to 250 km/s gives the same stellar recovery and the same Balmer loss as
  widening stars and gas (H-delta -9.8% vs -9.9%; -5.0% at 30 km/s). For galaxies the owner accepts this loss to
  measure resolved dispersions.
- **Unit test:** `lv_and_cloud_limits_and_explicit_values_win`.
- **Correction (same day, before any release):** the Local Volume part was removed. The adopted scheme already
  widens `sigma` to `[sigma[0], 10, sigma[2], 300]` (stars and gas) in the LV refit (`dap_clean_st_mw.py` line 1010 of
  sdss/lvmdap bf5792b; `clean_st_mw_main.rs`), and a first-pass `stellar_sigma` would cap the stars of the refit
  at 150 km/s. Only `stellar_sigma_cloud` remains (Magellanic Clouds and Bridge, which have no refit).

## 2026-12-30 · Local Volume star cleaning from the first-pass stellar models (Python fac00ed; Rust 3.2.1)

- **Python:** `subtract_star_guess` and `archive_mw_component(..., star_model=)` in `lvmdap/_cmdline/dap_clean_st_mw.py`
  (sdss/lvmdap fac00ed), replacing `clean_gaia_star_fibers(method='subtract')` in the LV refit.
- **Rust:** `gaia_star_clean::subtract_star_guess` (Gaia match and adjacency) and `star_guess_rings` (rings, threshold,
  guess, flags, `gaia_frac`); `clean_st_mw_main` replaces the template fit; `mw_archive` writes `MWERR = OBS+FGVAR`,
  the `gaia_frac` PT column, `GAIA_FIBER.gaia_frac` by `fiberid`, and adds the guess to `model_spec`/`mod_joint_spec`
  before `res_joint_spec` (float32 cast as NumPy when the MODEL is float32).
- **Operation order:** the row sums of `gaia_frac` use the NumPy pairwise sum (`np_sum`); `np.nan_to_num` maps +inf to
  the largest float, as in NumPy.
- **Unit tests:** port of `tests/test_lv_star_guess.py` (7 cases in 5 tests, `star_guess_tests`), with the Gaia match
  and the adjacency given directly instead of monkeypatched.
- **Not ported:** nothing. The old template fit is kept for the Magellanic Clouds (`clean_magellanic_star_fibers`).
- **Rust option (owner 2026-12-30, deliberate):** `lv_star_cleaning_method: guess | template` chooses between this rule
  (default, equal to Python fac00ed) and the previous template fit (equal to Python before fac00ed, e.g. ab624ab).
  Python has no such key; with `guess` or the key absent, Rust follows fac00ed.
- **Rust option (owner 2026-12-30, deliberate):** with `guess`, a fibre whose eligible star-free neighbours have a median
  first-pass `MIN_CHISQ` (RSP table, matched by `id`) above `lv_star_guess_chi2_factor` (2.0) x the median over the
  frame takes the template fit (`clean_gaia_star_fibers_only` on those fibres; star error added, template star in the
  MODEL, PT `gaia_clean_method = 2`). The test comes after the three-neighbour check. In IC 1613 (3489 binned, first
  pass of the Python control) `MIN_CHISQ` has median 4.4 and 90th percentile 9.2. Not in Python; `null` gives fac00ed.
- **Default off (owner 2026-12-30, same day):** `lv_star_guess_chi2_factor` absent or null = no fallback, as in Python
  7bb40c3 (sdss/lvmdap), so the default products equal Python. Evidence (IC 1613 binned, `analysis/lvstar_3489_results/`):
  the fallback took fibres 73, 76, 79 and 82 (threshold 8.69). Their residual scatter at 5000-9000 Å was 0.99-1.00 times
  the pure guess, and 1.24 times for fibre 76 (the brightest star); the Python session found 2.41 for fibre 76.

## 2026-12-30 · Inject-and-recover with release 3.2.1

Repetition of the 3.1.4 inject-and-recover runs (same Rust-binned frames 3489, 6101, 9379, sim.yaml, pipeline seed
2612281608 and noise seeds) with release 3.2.1 (sim.yaml plus the 3.2.x keys of the release YAML). Results in
analysis/sim_recovery_results/*-v321.csv; script analysis/sim_recovery_chain321.sh.

- 9379 (LMC, stellar_sigma_cloud 90 km/s): Balmer bias within +-0.014 and robust scatter 0.002-0.075, as with 3.1.4.
  Truth fits 3.2.1/3.1.4 median BEST C01 flux ratio 0.996 (Hdelta) to 0.999 (Halpha).
- 3489 and 6101 (LV, star cleaning from the first-pass models): noise dominated as with 3.1.4; the differences lie
  within the robust scatter (0.36 to 3.4).
- 6101 K=2: the LV refit stops with "Cannot identify the MW component from the two BEST Halpha velocities", as with 3.1.4.

## 2026-12-30 · Release 3.2.2: rest wavelength of [S III] 9069 (deliberate deviation from Python 2.1.6)

Owner note lvmdap_ver2/AI/NOTE_RUST_SIII9069_wavelength.md; owner decision to change it in Rust. Python 2.1.6 keeps
9068.60 (full list) and 9068.62 (strong list); the measured velocities of this line are 11-15 km/s above Halpha while
[S III] 9530.98 and the Paschen lines are not shifted.

- Line lists: legacy tree legacy-8d55494-siii9069 (deploy/make-legacy-tree.sh from the pinned tree; only line 228 of
  emission_lines_long_list.LVM and line 18 of emission_lines_strong.LVM change, to 9069.00). SIII_LVM_9060.config
  already uses 9069.
- src/redshift.rs REFERENCE_LINES: [S III] 9069 at 9069.0 and [S III] 9531 at 9530.98 (were 9068.62 and 9530.62).
- Columns renamed *_[SIII]_9068.60_* -> *_[SIII]_9069.00_*. Parity with Python 2.1.6 differs in this line only (and in
  lines tied to it, below). tests/extra/dap_compare_figures.py and lvmdap_helix_figures.py keep 9068.60 because they
  read Python 2.1.6 products.
- Test (binned Rosette 6109, same YAML and inputs as the 3.1.4 replay, job 68619): v([S III] 9069) - v(Halpha) median
  +11.2 -> -1.8 km/s (NP), +10.9 -> -1.8 (PEK), +11.1 -> -2.1 (BEST); [S III] 9069 flux median ratio 0.9997 (NP), Halpha
  1.0000. PEK ties H I 9015 to [S III] 9069: its PEK offset moves from +10.9 to -1.8 km/s. analysis/siii9069_results.
- Library tests: 58 pass; npcompat::blas_ddot_matches_emulation fails also on 3.2.1 (environment, pre-existing).
- Deployment fix after the v3.2.2 tag: the legacy tree must also contain lvmdap/etc (gaia_dr4_bp_rp.dat,
  gaia_dr4_g23_r31.dat), read from LVMDAP_SOURCE_ROOT by lvm-dap-conf (Gaia annotation) and lvm-dap-clean-st-mw. The
  release-3.1.x/3.2.1 schedulers point to legacy-8d55494, which has only _legacy (dry runs only so far; the binned
  feeder used the full 8d55494 reference checkout). deploy/make-legacy-tree.sh now copies ETC (third argument); the
  installed legacy-8d55494-siii9069 trees (8 hosts) include it. The 3.2.2 schedulers and the feeder use this tree.

## 2026-12-31 · Release 3.2.3: BEST masked degenerate blends (Python e6ffeb2) and Gaia cache centre tolerance (2c1ccd2)

- Owner note lvmdap_ver2/AI/NOTE_RUST_BEST_masked_degenerate_blends.md. src/gas_width_degen.rs fill_masked_aperture
  (exact NumPy order: np.gradient, pairwise sums of the compacted selections, (lost*profile)/norm) and min_visible;
  calls in dap_conf.rs and mw_foreground.rs read best_degenerate_min_visible (default 0.3). degen_ flags 3 and 4;
  split_fits_emission_hdus writes degen_ as int16; compact_measurement keeps degen_.
- Replay of /storage/sanchez/LVM/lvmdap_paper_2.1.6/degen_mask_ref (inputs.npz -> best_after.npz, 49 rows): 1002
  groups replaced, all 3095 columns bit-identical (analysis/degen_mask_ref_export.py; ignored test
  gas_width_degen::masked_core_tests::replay_python_reference). Python test file ported (6 tests).
- gaia_live.rs same_query/cached(tolerance) with CENTER_TOLERANCE_ARCSEC = 5 in cache_hit; float() of an unparsable
  centre is a ValueError (caught by cache_hit as an invalid cache). clean_st_mw_main keeps tolerance 0 as Python.
  Python edge not replicated: a non-string QUERY meta value raises TypeError in Python; Rust treats it as missing.

## 2026-12-31 · Release 3.2.4: second version of the BEST masked-blend rule (Python cdb6bfa)

The owner note was revised (second version): below best_degenerate_min_visible (now 0.1) the group is not measured
(all lines NaN, flag 4) instead of keeping the fitted values (3.2.3, first version), and the error of the filled flux
is max(0.2, 0.1/visible) of it. Python's builtin max is replicated (the second value only when larger). Replay of
the revised degen_mask_ref/best_after.npz (best_after_v1_rejected.npz is the first version): 1020 groups, all 3095
columns bit-identical; row 2 Hbeta 197427.902433 +- 132382.318246 flag 3, row 37 HeI 4471 9372.877592 +- 709.001396
flag 3, as in the note. Ported test_best_table cases (0, 2, 3, 6 masked pixels).

Gaia cache centre check (31 Dec, all 18,330 entries vs the Rust centre): 6,600 exact, 11,724 within 5 arcsec (median
0.24 arcsec, now reused), 6 beyond 5 arcsec (exposures 24198, 27750, 43518, 46077, 22228, 24121; 0.9 deg to 357 deg):
their entries are for another position and are not reused; a run of these frames queries the archive.

## 2026-12-31 · 3.2.4 rebuild: Rizzma map aspect and PNG output

- Owner: the map axes were not square. Rizzma 1.14.1 has only an equal aspect; render_rizzma and render_rgb_rizzma
  used it in degrees, so RA was compressed by cos(Dec) (frame 62233, Dec -71: box 640 x 219 px). Now the axes box
  is sized to aspect * yrange / xrange with aspect = _sky_map_aspect (matplotlib adjustable='box', anchor C), and the
  marker diameter (Python _map_marker_diameter, bin spacing) is converted with that box. Checked on 62233: square box,
  markers touching at the bin spacing.
- PNG: plot_backend::rizzma_svg keeps the PNG of each Rizzma figure (Figure::encode_png) under the hash of its SVG
  when out_plot_format is png; write_figure writes it at the reference path. Documents assembled from several SVGs and
  Kuva figures stay SVG. Colour limits unchanged (2nd-98th percentiles for maps, 99th per RGB channel, as Python).
- Owner decision: same version number 3.2.4 (tag v3.2.4 unchanged at the earlier snapshot; the rebuild is identified
  by its commit in `lvm-dap --version`); the earlier 3.2.4 install is kept on each host as 3.2.4-d6c2760.

## 3.2.4 · map colour scale at the 1st and 99th percentiles (owner decision, 31 Dec 2026)

Python 2.1.6 sets the colour limits of the fibre maps (`_map_display_limits`), of the cube maps (`plot_cube_maps`)
and the automatic maximum of the RGB maps at the 2nd and 98th percentiles. At the owner's request the Rust default
is the 1st and 99th percentiles (`plot_backend::map_percentiles`, YAML key `map_percentiles`, packaged
`[1, 99]`). `map_percentiles: [2, 98]` restores the Python limits. Figures only; no product value changes.
Frame 62233 Halpha: limits 1256.6-12566.6 instead of 1291.8-10003.9.

Map fonts (same decision): the title, axis labels and tick labels of the Rizzma fibre and RGB maps are 20 pt
(`plot_backend::map_fontsize`, YAML `map_fontsize`), and the largest axes box is (0.17, 0.12, 0.78 x 0.78) instead of
(0.12, 0.12, 0.80 x 0.80). Figures only.

## 3.2.4 production fixes (31 Dec 2026, owner decisions; same version)

- VOTable `unicodeChar` (src/gaia_tap.rs): read as text as astropy's UnicodeChar converter does (binary: UTF-16BE,
  variable length in characters, fixed cells cut at the first NUL; never masked; BINARY2 null bitmap ignored as for
  char). Before: refused as "numeric array column", which made every SIMBAD lookup fail (filter table). Checked
  against astropy 5.3.4 on a test table (test unicode_char_binary).
- MW component (src/mw_line_groups.rs `mw_component`): the Python ValueError "Cannot identify the MW component from
  the two BEST Hα velocities" is replaced by a choice: the component with the smallest |median Hα velocity| among
  those with finite values (tie: C01; none: C01) and a warning. Deliberate difference from Python 2.1.6 (owner).
- NED unknown names (src/pointing_type.rs `in_services`): a RemoteServiceError containing "failed to resolve input
  object name" (NED's current text) skips the galaxy like "no object found"; Python 2.1.6 re-raises it and the
  pointing runs as MW. Test unresolved_name_is_skipped.
- Lookup changes withdrawn from production (31 Dec 2026, owner): the unicodeChar reader and the NED "failed to resolve"
  rule above are kept on branch lookup-fixes-20261231, not in the 3.2.4 build. With them, faint LEDA galaxies with
  NED redshift 0.0 turn Milky Way pointings into Local Volume ones; the MW fallback after a failed lookup agrees with
  2.1.6 (all 275 such frames: gas prior gaia / gaia-mixed). The LV catalogue (1974 rows, 171 added from 2.1.6) is the
  reference. src/gaia_tap.rs and src/pointing_type.rs are back at 37d0829.
- D8 extended (src/synthesis.rs `subtract_continuum`, `StPopSynt._subtract_continuum`): ratio exactly 1 where the
  model is <= 0 or NaN, the owner rule of 25 Dec 2026 for get_ratio / SPS_subtract_continuum applied to the third copy
  of the expression. 4 Local Volume frames (29 runs) stopped on the refusal.
- MW model of the nearest pointing (src/mw_donor.rs, src/clean_st_mw_main.rs; owner decision of 31 Dec 2026, no
  Python counterpart): when galaxy apertures exist and no background aperture is left, and the YAML sets
  `mw_donor_table`, the MW measurements of every aperture are the BEST line means of the nearest pointing of the
  table (great-circle distance from POSCIRA/POSCIDE, else the mean aperture position; same exposure excluded; MW rule
  in `mw_donor_rules`, default gaia / gaia-mixed; finite positive Hα flux). The MW model, its variance and masks come
  from `subtract_line_groups` on those values, as for measured apertures; the log names the donor exposure, distance
  and rule. Without the key, the Python error as before. Table: 2.1.6 binned avg_ DAP files, AVG_PARAM_STATS BEST
  means (the Slurm controller release-3.2.4/mw_donors/build_mw_donor_table.py).
- MW donor, revised (31 Dec 2026, owner): the table is only an index (expnum, ra, dec, mwrule, mwresult, file
  relative to the header ROOT or the YAML key `mw_donor_root`); the BEST line means are read from the nearest
  pointing's avg_ file (AVG_PARAM_STATS, source BEST, `flux|vel|disp_<line>_best` mean, flux `error`). Up to the 10
  nearest eligible pointings are tried for a finite positive Hα flux; otherwise the run stops with an error naming
  them.
- `lvm-dap-yaml-edit --help` (1 Jan 2027, owner): after the Python 2.1.6 help text, which is unchanged, the Rust help
  adds an "overrides" section (`--KEY=VALUE` / `--KEY VALUE` read as YAML, `--A.B` nested keys, `--KEY[i]` list items,
  `--create-missing`) and an example. Only the help differs; parsing, messages, errors and exit codes are those of
  Python. Reason: an independent install found the help showed only `--create-missing`, not the override syntax.
- Stellar velocity window of the LV refit (1 Jan 2027, owner; 3.2.5 candidate; note for Python in
  docs/NOTE_PYTHON_stellar_velocity_tolerance_LV.md): new YAML key `stellar_velocity_tolerance` (km/s; unset =
  `velocity_tolerance`) replaces `velocity_tolerance` in the LV tracer window (dap.py 752), the combined stellar/gas
  window (dap.py 835-839) and the half width of the `grid` stellar search (dap_core.py 7958), and nowhere else.
  `lvm-dap-clean-st-mw` writes 500 km/s into the refit YAML (unless the YAML already sets it), matching the +-500 km/s of
  the redshift range and gas map of that pass. Python 2.1.6 keeps 150 km/s there, so LV refit stellar velocities differ
  where a fibre lies more than about 150 km/s from the integrated stellar/gas velocity (e.g. NGC 1365 window
  1340-1772 km/s in 2.1.6 / 3.2.4).
- `stellar_kinematics_method: fourier` and `fourier_grid` (1 Jan 2027, owner; 3.2.5; transcribed in Python 2.1.7, d188f34):
  src/stellar_fourier.rs, an independent implementation from the published equations of the penalized pixel fitting
  method (Cappellari & Emsellem 2004; analytic Fourier transform of the Gaussian LOSVD, Cappellari 2017), without
  code of pPXF (its licence forbids redistribution). For the directly fitted spectra, at the point of grid_self:
  `fourier` fits v* and sigma* (36 non-linear templates, NNLS weights, multiplicative Legendre polynomial of degree
  `stellar_fourier_mdegree`, default 4, bounds from the redshift window and the sigma* limits); `fourier_grid` keeps
  the Fourier v* and takes sigma* from the grid_self grid with its velocity axis centred on that v* (half width
  `stellar_hybrid_vel_range`, default 5 km/s, no shifts). FIT3D is then repeated with both fixed, as for grid_self.
  Default stays grid_self.

### Production default `stellar_kinematics_method: fourier` (3.2.5, owner decision 2027-01-01)

- The survey configuration `deploy/lvm-dap_SN5_general_3.1.0.yaml` selects `fourier` (it selected `grid_self` up to
  3.2.4), and a missing, null or empty entry also means `fourier`, as in Python 2.1.7 tag 2.1.7.270101
  (`dap_core.py` 7933, `_cmdline/dap.py` 716). Against the pinned Python 2.1.6 the production stellar kinematics of
  the directly fitted spectra differ; Python 2.1.7 has the same method (agreement within 0.06 km/s in v*). Spectra below SN_CUT_ST and the integrated fit are
  not affected. The LV refit keeps `fourier` (only `grid_self` is turned into `grid` there).

### Extra stellar-kinematics line mask `stellar_kinematics_mask_lines` (3.2.5, owner decision 2027-01-01)

- New YAML key; null, missing or empty changes nothing, so the pinned 2.1.6 comparisons are unaffected with it
  unset. The survey configuration keeps null (owner decision 2027-01-01, after the observed-frame test); the
  optional list is the 17 H I, He I, [Ne III] and [S II] lines of Python 2.1.7 (5bab2b3). Masked pixels: |w - r (1 + z)| <= 3 LSF, z = line-mask redshift and z_gas_input, added to the mask of
  the grid_self/fourier/fourier_grid step only. Differs from pinned Python 2.1.6 (no such key); Python 2.1.7 (5bab2b3)
  has the same key, rule and list, and is asked to keep it off by default as well
  (docs/NOTE_PYTHON_stellar_kinematics_mask_lines.md).
