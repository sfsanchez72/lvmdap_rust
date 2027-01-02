# Note for the Python session: stellar kinematics methods `fourier` and `fourier_grid` (Rust 3.2.5, 2027-01-01)

Owner decision of 2027-01-01: the Rust DAP 3.2.5 adds two values of `stellar_kinematics_method`, and the Python
version should get the same ones ("Write also a note for change the python version too"). This note is meant to be
enough to implement them in Python 2.1.6 (checked against 17a833d) with the same results as Rust up to floating-point
rounding. Rust source: `src/stellar_fourier.rs` (the fit) and `src/rss_adopt_fit.rs` (where it is called).

Recommended route: transcribe `src/stellar_fourier.rs` (about 200 lines) into Python line by line, with the same
operation order. The Rust module is the project's own code (MIT licence), written from the published method
(Cappellari & Emsellem 2004, PASP 116, 138; Cappellari 2017, MNRAS 466, 798) without any code of pPXF, so a Python
transcription has no licence issue and gives the closest parity. Section 3 below describes the same steps in prose.
Licence limit: the code of pPXF itself may not be redistributed ("redistribution of the code is not allowed"); do not
copy or import `ppxf.py` into lvmdap. pPXF may be used outside the package to check results.

## 1. Problem and evidence

In grid_self the velocity of a directly fitted spectrum comes from the FIT3D search plus a narrow (v*, sigma*) grid.
In the simulated frames of the paper (truth known) the velocity error grows with sigma*, and at S/N 20 up to 19% of
the fibres have |v_rec - v_true| > 100 km/s. A direct fit of the templates convolved with a Gaussian LOSVD removes
most of it.

Recovery of the injected stellar velocity, directly fitted spectra at nominal S/N 20, 36 templates (rms in km/s):

| Frame (paper simulations, DESI RSP v48) | grid_self | fourier | pPXF (36 templates, reference) |
|---|---|---|---|
| sig200_st25_sn20_el1_r9 (sigma* 12-199 km/s, 210 fibres) | 71.2 (19% > 100) | 14.7 (0%) | 17.3 |
| st25_sn20_el1_r9 (sigma* 3-28 km/s, 211 fibres) | 20.7 | 9.1 | 10.1 |

sigma*: same scatter as grid_self or smaller, with a positive bias (+7 to +24 km/s) that pPXF with the same 36
templates shows too (template mismatch: pPXF with the 342 templates that made the stars is nearly unbiased below
100 km/s). `fourier_grid` was added to keep the Fourier velocity and take sigma* from the grid; its results and the
joint v*-sigma* simulations are in the Rust manuscript appendix (to be added when the runs finish).
Four binned frames (3489, 6101, 6109, 9379), same build, velocity difference from pPXF within 15 km/s: fourier 16 of
69 spectra, grid_self 9 of 69.

## 2. Where it goes

`lvmdap/dap_core.py`, the grid_self block (lines 8104-8148): extend the condition to
`kinematics_method in ('grid_self', 'fourier', 'fourier_grid')`; the same inputs (`grid_bad` = `bad_pixel_mask` |
`continuum_mask` | `observed_line_mask`; `s_low, s_high` from `_stellar_sigma_fallback`; `z_bounds =
args.redshift[2:4]`; `w_range_nl = args.w_range_nl`, observed wavelengths); the same continuation (FIT3D with z and
sigma* fixed, `SPS_master=copy_stellar_fit(SPS)`, `strict_sigma_bounds=True`, `sigma_error_fallback = e_sigma`; the
random stream continues); the same failure rule (any exception keeps the first loop, with the log line below).
The LV refit turns grid_self into grid (dap.py 717); it leaves `fourier` and `fourier_grid` as they are.

New YAML keys (all optional): `stellar_fourier_mdegree` (int, default 4), `stellar_hybrid_vel_range` (km/s, default 5).

Log lines: `# Stellar FOURIER fiber {i}: v=..+-.. km/s[ (edge)], sigma=..+-.. km/s[ (edge)]; first loop v=.., sigma=..`
(`FOURIER_GRID` for the hybrid), and `... failed ({type}: {message}); first loop kept`.

## 3. The fit (`fourier`), exactly as in Rust (`src/stellar_fourier.rs`, `fit_stellar_kinematics_fourier`)

Inputs: `wl, flux, eflux` (linear grid), `bad = grid_bad`, templates = `SPS.models_nl_fit` (the rsp-nl-file, rest
frame, not broadened; wavelength `tw`, fluxes `tf[k]` as float64), `w_nl = args.w_range_nl`, start
`z_start = SPS.best_redshift`, `sigma_start = SPS.best_sigma` (first loop), `z_bounds`, `sigma_bounds = (s_low, s_high)`,
`mdegree`. C = 299792.458.

1. Selected pixels: `sel = (wl >= w_nl[0]) & (wl <= w_nl[1])`; fewer than 20: error
   `fourier: fewer than 20 pixels in the fitted range`. `w = wl[sel]`, n = len(w).
2. Bin edges of a grid `x`: `[x0 - (x1-x0)/2, midpoints, x[-1] + (x[-1]-x[-2])/2]` (n+1 values). `e_lin = edges(w)`.
3. Log grid with the same number of pixels: `l0, l1 = ln(e_lin[0]), ln(e_lin[n])`; `d = (l1 - l0)/n`;
   `velscale = C*d`; `e_log[j] = exp(l0 + d*j)`, j = 0..n.
4. Flux-conserving rebinning `rebin(e_in, y, bad_in, e_out)`: for each output bin [a, b]: bad if `a < e_in[0]` or
   `b > e_in[-1]`; otherwise `sum(overlap_k * y_k) / (b - a)` over the input bins with positive overlap
   (`overlap = min(e_in[k+1], b) - max(e_in[k], a)`), and bad if any of them is bad or has a non-finite y.
   Galaxy: `g, gb = rebin(e_lin, flux[sel], b_in, e_log)` with `b_in = bad | ~isfinite(flux) | ~(eflux > 0) |
   ~isfinite(eflux)`; variance `var, _ = rebin(e_lin, eflux[sel]**2, b_in, e_log)` (the mean variance, not the
   propagated one).
5. Good pixels: `~gb & (var > 0) & isfinite(g)`; fewer than 20: error `fourier: fewer than 20 good pixels`.
   `norm = sorted(g[good])[len//2]` (the upper middle element, NOT np.median for an even count); not finite or <= 0:
   error `fourier: non-positive median flux in the fitted range`. `gn = g[good]/norm`, `noise = sqrt(var[good])/norm`.
6. Velocity bounds `v_lo, v_hi = C*ln(1+z_bounds[0]), C*ln(1+z_bounds[1])`.
   `m0 = ceil((max(|v_lo|, |v_hi|) + 5*sigma_bounds[1]) / velscale) + 2`; `nt = n + 2*m0`.
   Template edges `e_t[j] = exp(l0 + d*(j - m0))`, j = 0..nt; template bin edges `te = edges(tw)`; if
   `e_t[0] < te[0]` or `e_t[nt] > te[-1]`: error `fourier: templates do not cover the fitted range and the velocity limits`.
7. `npad` = the smallest power of two >= 2*nt. For each template k: `t, tb = rebin(te, tf[k], zeros, e_t)`; any tb:
   error `fourier: non-finite template values in the range`; `tn = sorted(t)[len//2]` (upper middle), replaced by 1
   when not finite or <= 0; `T_k = scipy.fft.rfft(t/tn, npad)`.
8. Legendre rows at the good pixels: `x_j = -1 + 2*j/(n-1)` (j = index on the n-pixel log grid), `P_0..P_m` by the
   three-term recurrence `P_l = ((2l-1) x P_{l-1} - (l-1) P_{l-2}) / l`.
9. Model columns for (V, sigma): `mu = V/velscale`, `sp = sigma/velscale`; for k = 0..npad/2,
   `om = 2*pi*k/npad`, kernel `exp(-0.5*om^2*sp^2) * (cos(om*mu) - i*sin(om*mu))`;
   `conv_k = scipy.fft.irfft(T_k * kernel, npad)`; column k = `conv_k[good + m0]`.
10. Residuals of p = (V, sigma, c_1..c_m): `poly = 1 + sum_l c_l P_l(x)`; `A[i,k] = poly_i * col_k[i] / noise_i`,
    `b_i = gn_i / noise_i`; `w, _ = scipy.optimize.nnls(A, b)` (default maxiter, 3 x n_templates);
    residual `b - A @ w`.
11. `s_lo = max(sigma_bounds[0], 0.01*velscale)`, `s_hi = sigma_bounds[1]`; if `not s_hi > s_lo` or
    `not v_hi > v_lo`: error `fourier: empty parameter range`.
    `clamp(x, a, b) = min(max(x, a + 1e-3*(b-a)), b - 1e-3*(b-a))`;
    `V0 = clamp(C*ln(1+z_start), v_lo, v_hi)`;
    `S0 = clamp(max(sigma_start, 0.5*velscale) if finite else 0.5*velscale, s_lo, s_hi)`.
    `scipy.optimize.least_squares(residuals, [V0, S0, 0, ..., 0], bounds=([v_lo, s_lo, -inf, ...],
    [v_hi, s_hi, inf, ...]))` with the defaults (method 'trf', jac '2-point', x_scale 1, ftol = xtol = gtol = 1e-8).
    The Rust `lsq_trf` is a replica of SciPy 1.17's `least_squares` with these settings, `stellar_nnls::nnls` of
    `scipy.optimize.nnls` and `pocketfft` of `scipy.fft`, so a transcription that calls the SciPy functions
    reproduces the Rust arithmetic.
12. At the solution: residual `r`; `dof = max(ng - n_params - n_templates, 1)`; `chi2 = sum(r^2)/dof`;
    `cov = inv(J.T @ J)` with J = `result.jac`; `e_V = sqrt(max(cov[0,0], 0)*chi2)`,
    `e_sigma = sqrt(max(cov[1,1], 0)*chi2)` (NaN both if J.T J is singular).
13. Output: `z = exp(V/C) - 1`, `e_z = e_V/C*(1+z)`, `sigma`, `e_sigma`, `chi2`, `n_pixels = ng`,
    `z_at_edge` / `sigma_at_edge` when within 1e-3 of the range from either bound.

## 4. The hybrid (`fourier_grid`)

Run the fit of section 3, then `fit_stellar_kinematics_grid_self(wl, flux, eflux, lsf, grid_bad, SPS=SPS,
w_range_nl=..., vel_range=stellar_hybrid_vel_range (default 5.0), sigma_range=grid_self_sigma (as for grid_self),
z_bounds=..., sigma_bounds=(s_low, s_high), dw=...)`, centred on the Fourier values (`z0 = z_fourier`,
`sigma0 = sigma_fourier`; A_V and template as grid_self: the first-loop A_V and the positive coeffs_ssp_MC mixture),
with `max_shifts = 0`. Result: z, e_z and z_at_edge from the Fourier fit; sigma, e_sigma and sigma_at_edge from the
grid. Then FIT3D with both fixed, as above.

## 5. What must not change

The default stays `grid_self`; `fit3d`, `nnls`, `grid` and `grid_self` results are unchanged. Spectra that are not
directly fitted (below SN_CUT_ST in the 3750-4200 A window, or adopting the integrated fit) never reach the method.

## 6. Test and expected values

- Unit test as Rust `recovers_injected_kinematics`: two synthetic absorption templates (lines at 3820, 3860, 3889,
  3934, 3968.5, 4005, 4046, 4101.7, 4144, 4172 A), 0.7 t1 + 0.3 t2 broadened in ln(lambda) to v = 150 km/s,
  sigma = 60 km/s, error 0.002: recovered within 2 km/s (v) and 3 km/s (sigma), with z bounds +-0.003,
  sigma bounds (1, 300), mdegree 2.
- Simulated frame `sig200_st25_sn20_el1_r9` (inputs and truth in the paper's `sim_desi/input`; YAML of the Rust run in
  `(local path)`; Rust products in
  `(local path)`): 210 directly fitted spectra; velocity rms
  14.7 km/s, no fibre beyond 100 km/s; per-fibre v and sigma should match the Rust RSP table within about 1 km/s
  (the solvers are replicas, so larger differences point to an implementation difference).

## 7. Effect on products and papers

Only when the YAML selects one of the new values. The Rust production adopts `fourier` from 3.2.5 (owner decision of
2027-01-01), so the stellar
velocity and dispersion of the directly fitted spectra change, and through the fixed-kinematics FIT3D the stellar
population fit of those spectra. The Rust manuscript describes the methods and the simulations in its appendix.

## 8. Status

Rust: implemented in the 3.2.5 candidate (unit tests pass; simulations and binned frames run). Python: pending.
Owner decisions: 2027-01-01 (methods, note for Python, and `fourier` as the production default of the survey
configuration from Rust 3.2.5; the fallback without the key stays `grid_self`). Python should adopt the same default
in its survey YAML once the method is in place.

## 9. Update (2027-01-01, evening)

Python implemented the method in 2.1.7 (d188f34, `lvmdap/stellar_fourier.py`, a transcription of the Rust module),
made it the default also for a missing or null entry (tag 2.1.7.270101), and found agreement with Rust within
0.06 km/s in v* and 0.45 km/s in sigma* on 210 simulated spectra. Rust 3.2.5 now uses the same fallback (`fourier`).
The Python reply, `(local path)`,
explains the worse Rust joint simulations (window of 150 km/s; gas lines outside the strong-line mask in the binned
frame; Ca II H and K injected in emission by both simulators) and shows that the sigma* bias is mostly due to the
unmasked gas lines. A wider stellar mask (Balmer lines to 3750 A, He I, [Ne III]) is pending a test in the DAP and an
owner decision for both codes.
