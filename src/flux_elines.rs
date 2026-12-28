//! `lvmdap.flux_elines_tools` (pinned reference 8d55494): `_np_column_names`, `_gaussian_kinematic_error`,
//! `momana_spec_wave_corrected`, `_fit_emission_components_mc`, `flux_elines_RSS_EW_tab` and
//! `flux_elines_RSS_EW_cl` (non-plotting path).
//!
//! Replicated NumPy/SciPy details: `np.random.Generator` (PCG64, SeedSequence, ziggurat normals; draws consumed
//! in the reference order), `scipy.optimize.least_squares(trf, x_scale='jac', max_nfev, ftol/xtol/gtol)`
//! (`crate::lsq_trf`), `np.linalg.lstsq(rcond=None)`, `np.linalg.pinv` (dgesdd + the transposed `matmul`
//! NumPy performs, i.e. `cblas_dgemm(RowMajor, Trans, Trans)`), the Gram product `(A).T @ (A)` of two separate
//! temporaries (`cblas_dgemm(RowMajor, Trans, NoTrans)`), `epsilon @ J_pinv.T` (`NoTrans, Trans`), row
//! reductions with NumPy's pairwise sum, column reductions (`axis=0`) as sequential sums, `np.median` (rows),
//! `np.std(ddof=1)`.
//!
//! Not replicated (explicit errors): `random_state=None` with Monte Carlo draws (operating-system entropy) and
//! `np.argsort` tie order for repeated rest wavelengths: replicated via `np_argsort` (D8; formerly refused, D7).
use crate::linked_lines::matmul;
use crate::lsq_trf::{least_squares_opts, LsqOptions};
use crate::npcompat::{np_median, np_sum, py_format_f};
use crate::rng::{int_words, seed_words, Generator};
use crate::synthesis::np_lstsq;
use std::os::raw::{c_char, c_int};

pub const C_KMS: f64 = 299792.458;
pub const NP_LABELS: [&str; 8] = ["flux", "vel", "disp", "EW", "e_flux", "e_vel", "e_disp", "e_EW"];
const UNITS: [&str; 8] = ["10^-16 erg/s/cm^2", "km/s", "Angstrom", "Angstrom", "10^-16 erg/s/cm^2", "km/s", "Angstrom", "Angstrom"];
const NAN: f64 = f64::NAN;
const ROW: c_int = 101;
const COL: c_int = 102;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_dgemm64_"]
    fn gemm(layout: c_int, ta: c_int, tb: c_int, m: i64, n: i64, k: i64, alpha: f64, a: *const f64, lda: i64,
            b: *const f64, ldb: i64, beta: f64, c: *mut f64, ldc: i64);
    #[link_name = "scipy_cblas_ddot64_"]
    fn ddot(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
    #[link_name = "scipy_LAPACKE_dgesdd64_"]
    fn gesdd(layout: c_int, job: c_char, m: i64, n: i64, a: *mut f64, lda: i64, s: *mut f64, u: *mut f64, ldu: i64,
             vt: *mut f64, ldvt: i64) -> i64;
}

#[derive(Debug, Clone, PartialEq)]
pub enum FluxElinesError {
    /// ValueError raised by the reference.
    Value(String),
    /// numpy.linalg.LinAlgError propagated by the reference.
    LinAlg(String),
    /// A reference behaviour that is not reproducible or not ported.
    Unsupported(String),
}
use FluxElinesError::*;

/// `_SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))`.
pub fn sigma_to_fwhm() -> f64 { 2.0 * (2.0 * 2.0f64.ln()).sqrt() }

/// `np.random.default_rng(seed)` for a non-negative integer seed.
pub fn default_rng(seed: u64) -> Generator {
    if seed <= u32::MAX as u64 { return Generator::new(seed as u32); }
    Generator::from_words(&seed_words(&int_words(seed)))
}

fn normals(rng: &mut Generator, n: usize) -> Vec<f64> { (0..n).map(|_| rng.normal()).collect() }

/// `_np_column_names(names, waves, strip_whitespace)`.
pub fn np_column_names(names: &[String], waves: &[String], strip_whitespace: bool) -> Vec<String> {
    let mut out = vec![];
    for label in NP_LABELS {
        for (name, wave) in names.iter().zip(waves) {
            let mut field = format!("{label} {name}");
            if strip_whitespace { field = field.trim_end().to_string(); }
            out.push(format!("{field}_{wave}").replace(' ', "_"));
        }
    }
    out
}

/// `_gaussian_kinematic_error(width, flux, flux_error)`.
pub fn gaussian_kinematic_error(width: f64, flux: f64, flux_error: f64) -> f64 {
    if !(flux.is_finite() && flux != 0.0) { return NAN; }
    2.0 / 3.0f64.sqrt() * width * flux_error / flux.abs()
}

/// `np.std(a, ddof=1)` of a 1-D array.
fn std1(a: &[f64]) -> f64 {
    let n = a.len();
    let mean = np_sum(a) / n as f64;
    let sq: Vec<f64> = a.iter().map(|x| { let d = x - mean; d * d }).collect();
    let div = n.saturating_sub(1) as f64;
    (np_sum(&sq) / div).sqrt()
}

/// `np.std(a, axis=0, ddof=1)` of a C-contiguous (r, c) array with c >= 2 (sequential column sums).
fn std_axis0(a: &[f64], r: usize, c: usize) -> Vec<f64> {
    let mut mean = vec![0.0; c];
    for i in 0..r { for j in 0..c { mean[j] += a[i * c + j]; } }
    for m in mean.iter_mut() { *m /= r as f64; }
    let mut ss = vec![0.0; c];
    for i in 0..r { for j in 0..c { let d = a[i * c + j] - mean[j]; ss[j] += d * d; } }
    let div = r.saturating_sub(1) as f64;
    ss.iter().map(|s| (s / div).sqrt()).collect()
}

/// `np.median(a, axis=1)` of a C-contiguous (r, c) array.
fn median_rows(a: &[f64], c: usize) -> Vec<f64> { a.chunks(c).map(np_median).collect() }

/// `np.linalg.svd(a, full_matrices=False)` for a row-major (m, n) array: (u row-major m×k, s, vt row-major k×n).
fn svd(a: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), FluxElinesError> {
    let k = m.min(n);
    let mut af = vec![0.0; m * n];
    for r in 0..m { for c in 0..n { af[c * m + r] = a[r * n + c]; } }
    let mut s = vec![0.0; k.max(1)];
    let mut u = vec![0.0; (m * k).max(1)];
    let mut vt = vec![0.0; (k * n).max(1)];
    // SAFETY: column-major m×n input; reduced U (m×k) and VT (k×n) column-major.
    let info = unsafe { gesdd(COL, b'S' as c_char, m as i64, n as i64, af.as_mut_ptr(), m.max(1) as i64, s.as_mut_ptr(),
                              u.as_mut_ptr(), m.max(1) as i64, vt.as_mut_ptr(), k.max(1) as i64) };
    if info > 0 { return Err(LinAlg("SVD did not converge".into())); }
    if info < 0 { return Err(Value(format!("dgesdd argument {}", -info))); }
    let ur: Vec<f64> = (0..m * k).map(|q| { let (r, c) = (q / k, q % k); u[c * m + r] }).collect();
    let vr: Vec<f64> = (0..k * n).map(|q| { let (r, c) = (q / n, q % n); vt[c * k + r] }).collect();
    s.truncate(k);
    Ok((ur, s, vr))
}

/// `np.linalg.pinv(a)` (rcond 1e-15) for a row-major (m, n) array with m >= n; returns row-major (n, m).
fn pinv(a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, FluxElinesError> {
    let (u, mut s, vt) = svd(a, m, n)?;
    let k = s.len();
    // amax propagates NaN
    let smax = s.iter().copied().fold(f64::NEG_INFINITY, |acc, v| if acc.is_nan() || v.is_nan() { NAN } else if v > acc { v } else { acc });
    let cutoff = 1e-15 * smax;
    for v in s.iter_mut() { *v = if *v > cutoff { 1.0 / *v } else { 0.0 }; }
    // multiply(s[:, None], u.T): F-ordered (k, m), element (i, j) at i + j*k
    let mut t = vec![0.0; k * m];
    for i in 0..k { for j in 0..m { t[i + j * k] = s[i] * u[j * k + i]; } }
    let mut out = vec![0.0; n * m];
    if n == 1 && m == 1 {
        let mut sum = 0.0;
        // DOUBLE_dot over the k core elements: sum = 0. + ddot
        // SAFETY: vt.T row (n == 1) has k elements with stride n; t column has k contiguous elements.
        sum += unsafe { ddot(k as i64, vt.as_ptr(), n as i64, t.as_ptr(), 1) };
        out[0] = sum;
    } else if n == 1 || m == 1 || k == 1 {
        return Err(Unsupported("np.linalg.pinv special-case matmul layout".into()));
    } else {
        // SAFETY: vt is row-major k×n (lda n), t is the row-major m×k transpose of T (ldb k), out is n×m.
        unsafe { gemm(ROW, TRANS, TRANS, n as i64, m as i64, k as i64, 1.0, vt.as_ptr(), n as i64, t.as_ptr(), k as i64,
                      0.0, out.as_mut_ptr(), m as i64) };
    }
    Ok(out)
}

/// `(A).T @ (A)` for two separate C-contiguous (m, n) temporaries of identical values.
fn gram(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    if n == 1 {
        let mut sum = 0.0;
        // SAFETY: two contiguous vectors of length m.
        sum += unsafe { ddot(m as i64, a.as_ptr(), 1, a.as_ptr(), 1) };
        out[0] = sum;
        return out;
    }
    let b = a.to_vec();
    // SAFETY: A stored row-major m×n (op(A) = A^T, lda n); B row-major m×n (ldb n); out n×n.
    unsafe { gemm(ROW, TRANS, NO_TRANS, n as i64, n as i64, m as i64, 1.0, a.as_ptr(), n as i64, b.as_ptr(), n as i64,
                  0.0, out.as_mut_ptr(), n as i64) };
    out
}

/// Options of `momana_spec_wave_corrected` beyond the arrays (defaults as in the reference signature).
#[derive(Clone, Debug)]
pub struct MomanaOpts {
    pub n_mc: i64,
    pub f_width: f64,
    pub subtract_gas_baseline: bool,
    pub baseline_sidebands: (f64, f64),
    pub min_valid_fraction: f64,
    pub reject_masked_core: bool,
    pub continuum_systematic: f64,
    pub flux_systematic_fraction: f64,
    pub velocity_systematic_kms: f64,
    pub dispersion_systematic_kms: f64,
    pub ssp_continuum_fractional_error: f64,
    pub analytic_errors: bool,
    pub flux_error_only: bool,
}

impl Default for MomanaOpts {
    fn default() -> Self {
        MomanaOpts { n_mc: 200, f_width: 1.5, subtract_gas_baseline: true, baseline_sidebands: (30.0, 60.0),
                     min_valid_fraction: 0.9, reject_masked_core: true, continuum_systematic: 0.0,
                     flux_systematic_fraction: 0.0, velocity_systematic_kms: 0.0, dispersion_systematic_kms: 0.0,
                     ssp_continuum_fractional_error: 0.0, analytic_errors: false, flux_error_only: false }
    }
}

/// `_moments(draws, offsets)` on C-contiguous (r, n) draws: (total, v, sv).
#[allow(clippy::too_many_arguments)]
fn moments_rows(draws: &[f64], n: usize, offsets: &[f64], dx: &[f64], dx2: &[f64], dw: f64, centre: f64, wave: f64)
                -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let r = offsets.len();
    let (mut total, mut v, mut sv) = (vec![0.0; r], vec![NAN; r], vec![NAN; r]);
    for i in 0..r {
        let line: Vec<f64> = draws[i * n..(i + 1) * n].iter().map(|d| d - offsets[i]).collect();
        let t = np_sum(&line) * dw;
        total[i] = t;
        if !(t.is_finite() && t > 0.0) { continue; }
        let l1: Vec<f64> = line.iter().zip(dx).map(|(a, b)| a * b).collect();
        let l2: Vec<f64> = line.iter().zip(dx2).map(|(a, b)| a * b).collect();
        let first = np_sum(&l1) * dw / t;
        let second = np_sum(&l2) * dw / t - first * first;
        if second.is_finite() && second > 0.0 {
            v[i] = C_KMS * ((centre + first) / wave - 1.0);
            sv[i] = C_KMS * second.sqrt() / wave;
        }
    }
    (total, v, sv)
}

/// `momana_spec_wave_corrected(gas, wave, vel, sigma, crval, cdelt, ...)` -> (F, v, sigma_v, EW, eF, ev, esv, eEW).
#[allow(clippy::too_many_arguments)]
pub fn momana_spec_wave_corrected(gas: &[f64], wave: f64, vel: f64, sigma: f64, crval: f64, cdelt: f64,
                                  egas: Option<&[f64]>, ssp_in: Option<&[f64]>, essp_in: Option<&[f64]>,
                                  bad_in: Option<&[bool]>, o: &MomanaOpts, rng: Option<&mut Generator>)
                                  -> Result<[f64; 8], FluxElinesError> {
    let nanr = [NAN; 8];
    if gas.len() < 3 { return Ok(nanr); }
    if !(wave.is_finite() && wave > 0.0 && vel.is_finite() && sigma.is_finite() && sigma > 0.0 && crval.is_finite()
         && cdelt.is_finite() && cdelt > 0.0 && o.f_width.is_finite() && o.f_width > 0.0) {
        return Err(Value("Invalid wavelength grid, center, line sigma, or f_width".into()));
    }
    if !o.analytic_errors && o.n_mc < 2 { return Err(Value("n_MC must be at least 2 for uncertainty estimation".into())); }
    if !(0.0 < o.min_valid_fraction && o.min_valid_fraction <= 1.0) {
        return Err(Value("min_valid_fraction must be in (0, 1]".into()));
    }
    let (side_inner, side_outer) = o.baseline_sidebands;
    if !(0.0 <= side_inner && side_inner < side_outer) {
        return Err(Value("baseline_sidebands must be (inner, outer), 0 <= inner < outer".into()));
    }
    let floors = [o.continuum_systematic, o.flux_systematic_fraction, o.velocity_systematic_kms,
                  o.dispersion_systematic_kms, o.ssp_continuum_fractional_error];
    if !floors.iter().all(|f| f.is_finite() && *f >= 0.0) {
        return Err(Value("Systematic terms must be finite and nonnegative".into()));
    }
    let nw = gas.len();
    let wl: Vec<f64> = (0..nw).map(|i| crval + cdelt * i as f64).collect();
    let bad: Vec<bool> = match bad_in { None => vec![false; nw], Some(b) => b.to_vec() };
    if bad.len() != nw { return Err(Value("bad_pixel_mask must match the gas spectrum shape".into())); }
    let centre = wave * (1.0 + vel / C_KMS);
    let half_width = o.f_width * sigma_to_fwhm() * sigma;
    let window: Vec<bool> = wl.iter().map(|&w| w >= centre - half_width && w <= centre + half_width).collect();
    if !window.iter().any(|&b| b) { return Ok(nanr); }
    let sides: Vec<bool> = wl.iter().map(|&w| (w >= centre - half_width - side_outer && w <= centre - half_width - side_inner)
                                             || (w >= centre + half_width + side_inner && w <= centre + half_width + side_outer)).collect();
    let valid_flux: Vec<bool> = (0..nw).map(|i| !bad[i] && gas[i].is_finite()).collect();
    let eflux: Vec<f64> = match egas {
        None => {
            let sv: Vec<f64> = (0..nw).filter(|&i| sides[i] && valid_flux[i]).map(|i| gas[i]).collect();
            if sv.len() < 5 { return Ok(nanr); }
            let med = np_median(&sv);
            let dev: Vec<f64> = sv.iter().map(|x| (x - med).abs()).collect();
            let noise = 1.4826 * np_median(&dev);
            if !noise.is_finite() || noise <= 0.0 { return Ok(nanr); }
            vec![noise; nw]
        }
        Some(e) => {
            if e.len() != nw { return Err(Value("egas_flux__w must match the gas spectrum shape".into())); }
            e.to_vec()
        }
    };
    let measured: Vec<bool> = (0..nw).map(|i| valid_flux[i] && eflux[i].is_finite() && eflux[i] > 0.0).collect();
    let line_valid: Vec<bool> = (0..nw).map(|i| window[i] && measured[i]).collect();
    let side_valid: Vec<bool> = (0..nw).map(|i| sides[i] && measured[i]).collect();
    let n_line = line_valid.iter().filter(|&&b| b).count();
    let n_side = side_valid.iter().filter(|&&b| b).count();
    let use_baseline = o.subtract_gas_baseline && n_side >= 5;
    let sel = |m: &[bool], a: &[f64]| -> Vec<f64> { (0..nw).filter(|&i| m[i]).map(|i| a[i]).collect() };
    let mut e_f = NAN;
    if o.analytic_errors && n_line > 0 {
        let sq: Vec<f64> = sel(&line_valid, &eflux).iter().map(|e| e * e).collect();
        let mut variance = np_sum(&sq);
        if use_baseline {
            let ss: Vec<f64> = sel(&side_valid, &eflux).iter().map(|e| e * e).collect();
            let mean = np_sum(&ss) / ss.len() as f64;
            variance += (n_line * n_line) as f64 * (std::f64::consts::PI / 2.0) * mean / n_side as f64;
        }
        e_f = cdelt * variance.sqrt();
    }
    let partial = |e: f64| [NAN, NAN, NAN, NAN, e, NAN, NAN, NAN];
    let nwin = window.iter().filter(|&&b| b).count();
    if o.flux_error_only || n_line < 5 || (n_line as f64 / nwin as f64) < o.min_valid_fraction { return Ok(partial(e_f)); }
    if o.reject_masked_core && (0..nw).any(|i| window[i] && !measured[i] && (wl[i] - centre).abs() <= sigma) {
        return Ok(partial(e_f));
    }
    let baseline = if use_baseline { np_median(&sel(&side_valid, gas)) } else { 0.0 };
    let lw = sel(&line_valid, &wl);
    let y = sel(&line_valid, gas);
    let ey = sel(&line_valid, &eflux);
    let dx: Vec<f64> = lw.iter().map(|w| w - centre).collect();
    let dx2: Vec<f64> = dx.iter().map(|d| d * d).collect();
    let dw = cdelt;
    let nl = y.len();
    let (f0, v0, s0) = moments_rows(&y, nl, &[baseline], &dx, &dx2, dw, centre, wave);
    let (flux, velocity, sigv) = (f0[0], v0[0], s0[0]);
    if !sigv.is_finite() { return Ok(partial(e_f)); }
    let (mut e_v, mut e_sigv);
    let n_mc = o.n_mc.max(0) as usize;
    let mut rng = rng;
    let mut f_mc: Vec<f64> = vec![];
    if o.analytic_errors {
        e_v = gaussian_kinematic_error(sigv, flux, e_f);
        e_sigv = e_v;
    } else {
        let g = rng.as_deref_mut().ok_or_else(|| Unsupported("random_state=None draws from operating-system entropy".into()))?;
        let z = normals(g, n_mc * nl);
        let draws: Vec<f64> = (0..n_mc * nl).map(|q| y[q % nl] + z[q] * ey[q % nl]).collect();
        let mut baseline_draws = if use_baseline {
            let gs = sel(&side_valid, gas);
            let es = sel(&side_valid, &eflux);
            let ns = gs.len();
            let zz = normals(g, n_mc * ns);
            let bg: Vec<f64> = (0..n_mc * ns).map(|q| gs[q % ns] + zz[q] * es[q % ns]).collect();
            median_rows(&bg, ns)
        } else { vec![0.0; n_mc] };
        if o.continuum_systematic != 0.0 {
            for b in baseline_draws.iter_mut() { *b += 0.0 + o.continuum_systematic * g.normal(); }
        }
        let (fm, vm, sm) = moments_rows(&draws, nl, &baseline_draws, &dx, &dx2, dw, centre, wave);
        let fin: Vec<f64> = fm.iter().copied().filter(|v| v.is_finite()).collect();
        e_f = if fin.len() >= 2 { std1(&fin) } else { NAN };
        let kin: Vec<usize> = (0..n_mc).filter(|&q| vm[q].is_finite() && sm[q].is_finite()).collect();
        let need = 2usize.max((0.5 * o.n_mc as f64) as i64 as usize);
        e_v = if kin.len() >= need { std1(&kin.iter().map(|&q| vm[q]).collect::<Vec<_>>()) } else { NAN };
        e_sigv = if kin.len() >= need { std1(&kin.iter().map(|&q| sm[q]).collect::<Vec<_>>()) } else { NAN };
        if e_f.is_finite() { e_f = e_f.hypot(flux.abs() * o.flux_systematic_fraction); }
        if e_v.is_finite() { e_v = e_v.hypot(o.velocity_systematic_kms); }
        if e_sigv.is_finite() { e_sigv = e_sigv.hypot(o.dispersion_systematic_kms); }
        f_mc = fm;
    }
    let (mut ew, mut e_ew) = (NAN, NAN);
    if let Some(ssp) = ssp_in {
        if ssp.len() != nw { return Err(Value("flux_ssp__w must match the gas spectrum shape".into())); }
        let mut ssp_valid: Vec<bool> = (0..nw).map(|i| !bad[i] && ssp[i].is_finite()).collect();
        if let Some(essp) = essp_in {
            if essp.len() != nw { return Err(Value("eflux_ssp__w must match the gas spectrum shape".into())); }
            for i in 0..nw { ssp_valid[i] = ssp_valid[i] && essp[i].is_finite() && essp[i] >= 0.0; }
        }
        let mut cont_valid: Vec<bool> = (0..nw).map(|i| ssp_valid[i] && sides[i]).collect();
        if cont_valid.iter().filter(|&&b| b).count() < 5 {
            cont_valid = (0..nw).map(|i| ssp_valid[i] && window[i]).collect();
        }
        if cont_valid.iter().filter(|&&b| b).count() >= 3 {
            let cs = sel(&cont_valid, ssp);
            let c = np_median(&cs);
            if c.is_finite() && c != 0.0 {
                ew = -flux / c.abs();
                if !o.analytic_errors {
                    let g = rng.as_deref_mut().unwrap();
                    let mut c_mc = match essp_in {
                        Some(essp) => {
                            let es = sel(&cont_valid, essp);
                            let ncv = cs.len();
                            let zz = normals(g, n_mc * ncv);
                            let sim: Vec<f64> = (0..n_mc * ncv).map(|q| cs[q % ncv] + zz[q] * es[q % ncv]).collect();
                            median_rows(&sim, ncv)
                        }
                        None => vec![c; n_mc],
                    };
                    if o.ssp_continuum_fractional_error != 0.0 {
                        for v in c_mc.iter_mut() { *v *= 1.0 + (0.0 + o.ssp_continuum_fractional_error * g.normal()); }
                    }
                    let ew_mc: Vec<f64> = f_mc.iter().zip(&c_mc).map(|(f, cc)| -f / cc.abs()).collect();
                    let good: Vec<f64> = ew_mc.into_iter().filter(|v| v.is_finite()).collect();
                    if good.len() >= 2 {
                        e_ew = std1(&good);
                        if o.flux_systematic_fraction != 0.0 { e_ew = e_ew.hypot(ew.abs() * o.flux_systematic_fraction); }
                    }
                }
            }
        }
    }
    Ok([flux, velocity, sigv, ew, e_f, e_v, e_sigv, e_ew])
}

/// Options of `_fit_emission_components_mc`.
#[derive(Clone, Debug)]
pub struct ComponentOpts {
    pub velocity_range: f64,
    pub width_range: (f64, f64),
    pub full_refit_mc: bool,
    pub fixed_velocity: bool,
    pub analytic_errors: bool,
}

impl Default for ComponentOpts {
    fn default() -> Self {
        ComponentOpts { velocity_range: 60.0, width_range: (0.6, 1.8), full_refit_mc: false, fixed_velocity: false,
                        analytic_errors: false }
    }
}

/// `_fit_emission_components_mc(...)` -> result (8 × nlines, row-major).
#[allow(clippy::too_many_arguments)]
pub fn fit_emission_components_mc(wl: &[f64], flux: &[f64], eflux: &[f64], bad: &[bool], centers_rest: &[f64],
                                  input_vel: f64, input_sigma: f64, n_mc: f64, ssp: Option<&[f64]>, essp: Option<&[f64]>,
                                  rng: Option<&mut Generator>, o: &ComponentOpts) -> Result<Vec<f64>, FluxElinesError> {
    let nl = centers_rest.len();
    let mut result = vec![NAN; 8 * nl];
    if !(input_sigma.is_finite() && input_sigma > 0.0 && input_vel.is_finite()) { return Ok(result); }
    let nw = wl.len();
    let f = 1.0 + input_vel / C_KMS;
    let centers: Vec<f64> = centers_rest.iter().map(|c| c * f).collect();
    let cmin = centers.iter().copied().fold(f64::INFINITY, |a, v| if a.is_nan() || v.is_nan() { NAN } else if v < a { v } else { a });
    let cmax = centers.iter().copied().fold(f64::NEG_INFINITY, |a, v| if a.is_nan() || v.is_nan() { NAN } else if v > a { v } else { a });
    let lo = cmin - 4.5 * input_sigma;
    let hi = cmax + 4.5 * input_sigma;
    let win: Vec<bool> = wl.iter().map(|&w| w >= lo && w <= hi).collect();
    let ok = |i: usize| !bad[i] && flux[i].is_finite() && eflux[i].is_finite() && eflux[i] > 0.0;
    let measured: Vec<bool> = (0..nw).map(|i| win[i] && ok(i)).collect();
    let nmeas = measured.iter().filter(|&&b| b).count();
    let nwin = win.iter().filter(|&&b| b).count();
    if nmeas < 6usize.max(nl * 4) || (nmeas as f64) < 0.65 * nwin as f64 { return Ok(result); }
    let idx: Vec<usize> = (0..nw).filter(|&i| measured[i]).collect();
    let x: Vec<f64> = idx.iter().map(|&i| wl[i]).collect();
    let y: Vec<f64> = idx.iter().map(|&i| flux[i]).collect();
    let ey: Vec<f64> = idx.iter().map(|&i| eflux[i]).collect();
    let m = x.len();
    let side: Vec<bool> = (0..nw).map(|i| ((wl[i] >= lo - 35.0 && wl[i] < lo - 8.0) || (wl[i] > hi + 8.0 && wl[i] <= hi + 35.0)) && ok(i)).collect();
    let sidx: Vec<usize> = (0..nw).filter(|&i| side[i]).collect();
    let ns = sidx.len();
    let fside: Vec<f64> = sidx.iter().map(|&i| flux[i]).collect();
    let eside: Vec<f64> = sidx.iter().map(|&i| eflux[i]).collect();
    let bg = if ns >= 8 { np_median(&fside) } else { 0.0 };
    let z: Vec<f64> = y.iter().map(|v| v - bg).collect();
    let root2pi = (2.0 * std::f64::consts::PI).sqrt();
    let templates = |v: f64, sa: f64| -> Vec<f64> {
        let ff = 1.0 + v / C_KMS;
        let cc: Vec<f64> = centers_rest.iter().map(|c| c * ff).collect();
        let mut t = vec![0.0; m * nl];
        for r in 0..m { for j in 0..nl { let d = (x[r] - cc[j]) / sa; t[r * nl + j] = (-0.5 * d * d).exp() / (root2pi * sa); } }
        t
    };
    let x0 = templates(input_vel, input_sigma);
    let a0: Vec<f64> = (0..m * nl).map(|q| x0[q] / ey[q / nl]).collect();
    let b0: Vec<f64> = z.iter().zip(&ey).map(|(a, b)| a / b).collect();
    let rcond = f64::EPSILON * (m.max(nl) as f64);
    let (f_init, _) = np_lstsq(&a0, m, nl, &b0, rcond).ok_or_else(|| LinAlg("SVD did not converge in Linear Least Squares".into()))?;
    let (sigma_lo, sigma_hi) = (o.width_range.0 * input_sigma, o.width_range.1 * input_sigma);
    let mut p0 = f_init.clone();
    let mut lower = vec![f64::NEG_INFINITY; nl];
    let mut upper = vec![f64::INFINITY; nl];
    if o.fixed_velocity {
        p0.push(input_sigma); lower.push(sigma_lo); upper.push(sigma_hi);
    } else {
        p0.extend([input_vel, input_sigma]);
        lower.extend([input_vel - o.velocity_range, sigma_lo]);
        upper.extend([input_vel + o.velocity_range, sigma_hi]);
    }
    let npar = p0.len();
    let fixed_velocity = o.fixed_velocity;
    let fitted_v = |p: &[f64]| if fixed_velocity { input_vel } else { p[p.len() - 2] };
    let resid = |p: &[f64], ys: &[f64]| -> Vec<f64> {
        let t = templates(fitted_v(p), p[p.len() - 1]);
        let mv = matmul(&t, m, nl, &p[..nl], 1);
        (0..m).map(|r| (mv[r] - ys[r]) / ey[r]).collect()
    };
    let opts = LsqOptions { x_scale_jac: true, max_nfev: Some(90), ftol: 1e-6, xtol: 1e-6, gtol: 1e-6 };
    let best = match least_squares_opts(|p: &[f64]| Ok(resid(p, &z)), &p0, &lower, &upper, &opts) {
        Ok(b) => b,
        Err(_) => return Ok(result),
    };
    let fit = best.x.clone();
    let mut errs = vec![NAN; npar];
    let mut rng = rng;
    let mut good_rows: Vec<usize> = vec![];
    let mut params: Vec<f64> = vec![];
    if !o.analytic_errors {
        // the reference builds default_rng(resolve_random_seed(None)) when no generator is passed: callers pass
        // that generator explicitly; without one the stream is operating-system entropy and is refused here
        let g = rng.as_deref_mut().ok_or_else(|| Unsupported("random_state=None draws from operating-system entropy".into()))?;
        let xf = templates(fitted_v(&fit), fit[npar - 1]);
        let af: Vec<f64> = (0..m * nl).map(|q| xf[q] / ey[q / nl]).collect();
        let cov = pinv(&gram(&af, m, nl), nl, nl)?;
        let formal: Vec<f64> = (0..nl).map(|j| { let d = cov[j * nl + j]; (if d.is_nan() || d >= 0.0 { d } else { 0.0 }).sqrt() }).collect();
        let n_mc = { let v = n_mc as i64; if v > 2 { v as usize } else { 2 } };
        params = vec![NAN; n_mc * npar];
        if o.full_refit_mc {
            let ropts = LsqOptions { x_scale_jac: true, max_nfev: Some(65), ftol: 1e-5, xtol: 1e-5, gtol: 1e-5 };
            for r in 0..n_mc {
                let nd: Vec<f64> = normals(g, m).iter().zip(&ey).map(|(a, b)| a * b).collect();
                let mut bg_draw = bg;
                if ns >= 8 {
                    let zz = normals(g, ns);
                    let s: Vec<f64> = (0..ns).map(|q| fside[q] + zz[q] * eside[q]).collect();
                    bg_draw = np_median(&s);
                }
                let ys: Vec<f64> = (0..m).map(|q| y[q] + nd[q] - bg_draw).collect();
                if let Ok(sol) = least_squares_opts(|p: &[f64]| Ok(resid(p, &ys)), &fit, &lower, &upper, &ropts) {
                    params[r * npar..(r + 1) * npar].copy_from_slice(&sol.x);
                }
            }
        } else {
            let jp = pinv(&best.jac, m, npar)?;
            let mut eps = normals(g, n_mc * m);
            if ns >= 8 {
                let zz = normals(g, n_mc * ns);
                let se: Vec<f64> = (0..n_mc * ns).map(|q| zz[q] * eside[q % ns]).collect();
                let s: Vec<f64> = (0..n_mc * ns).map(|q| fside[q % ns] + se[q]).collect();
                let sd = median_rows(&s, ns);
                let corr: Vec<f64> = (0..n_mc * m).map(|q| (sd[q / m] - bg) / ey[q % m]).collect();
                for (e, c) in eps.iter_mut().zip(&corr) { *e -= c; }
            }
            let mut prod = vec![0.0; n_mc * npar];
            // SAFETY: eps row-major n_mc×m (lda m); jp row-major npar×m used as op(B) = B^T (ldb m); prod n_mc×npar.
            unsafe { gemm(ROW, NO_TRANS, TRANS, n_mc as i64, npar as i64, m as i64, 1.0, eps.as_ptr(), m as i64,
                          jp.as_ptr(), m as i64, 0.0, prod.as_mut_ptr(), npar as i64) };
            for r in 0..n_mc { for j in 0..npar { params[r * npar + j] = fit[j] + prod[r * npar + j]; } }
        }
        good_rows = (0..n_mc).filter(|&r| params[r * npar..(r + 1) * npar].iter().all(|v| v.is_finite())).collect();
        if good_rows.len() >= 2 {
            let gp: Vec<f64> = good_rows.iter().flat_map(|&r| params[r * npar..(r + 1) * npar].iter().copied()).collect();
            errs = std_axis0(&gp, good_rows.len(), npar);
        } else {
            errs = vec![NAN; npar];
            errs[..nl].copy_from_slice(&formal);
        }
    }
    for j in 0..nl {
        let fj = fit[j];
        result[j] = fj;
        result[nl + j] = fitted_v(&fit);
        result[2 * nl + j] = fit[npar - 1];
        result[4 * nl + j] = errs[j];
        result[5 * nl + j] = if o.fixed_velocity { NAN } else { errs[npar - 2] };
        result[6 * nl + j] = errs[npar - 1];
        if let Some(ssp) = ssp {
            let mut csel: Vec<bool> = (0..nw).map(|i| side[i] && ssp[i].is_finite()).collect();
            if csel.iter().filter(|&&b| b).count() < 3 { csel = (0..nw).map(|i| measured[i] && ssp[i].is_finite()).collect(); }
            let cidx: Vec<usize> = (0..nw).filter(|&i| csel[i]).collect();
            if cidx.len() >= 3 {
                let cs: Vec<f64> = cidx.iter().map(|&i| ssp[i]).collect();
                let c = np_median(&cs);
                if c.is_finite() && c != 0.0 {
                    result[3 * nl + j] = -fj / c.abs();
                    if !o.analytic_errors && good_rows.len() >= 2 {
                        let ng = good_rows.len();
                        let mut c_mc = vec![c; ng];
                        if let Some(es) = essp {
                            if cidx.iter().all(|&i| es[i].is_finite()) {
                                let g = rng.as_deref_mut().unwrap();
                                let nc = cidx.len();
                                let zz = normals(g, ng * nc);
                                let sim: Vec<f64> = (0..ng * nc).map(|q| cs[q % nc] + zz[q] * es[cidx[q % nc]]).collect();
                                c_mc = median_rows(&sim, nc);
                            }
                        }
                        let ew: Vec<f64> = good_rows.iter().zip(&c_mc).map(|(&r, cc)| {
                            let d = cc.abs();
                            -params[r * npar + j] / (if d.is_nan() || d >= 1e-30 { d } else { 1e-30 })
                        }).collect();
                        result[7 * nl + j] = std1(&ew);
                    } else if errs[j].is_finite() {
                        result[7 * nl + j] = errs[j] / c.abs();
                    }
                }
            }
        }
    }
    Ok(result)
}

/// Options of `flux_elines_RSS_EW_tab` / `_cl` (defaults as in the reference signature).
#[derive(Clone, Debug)]
pub struct TabOpts {
    pub f_width: f64,
    pub min_valid_fraction: f64,
    pub reject_masked_core: bool,
    pub subtract_gas_baseline: bool,
    /// The value returned by `resolve_random_seed(random_state)` (None: entropy; refused when draws are needed).
    pub random_state: Option<u64>,
    pub full_refit_mc: bool,
    pub fixed_velocity: bool,
    pub template_velocity_range: f64,
    pub direct_names: bool,
    /// `_mc_lines` broadcast to the catalogue length (one value broadcasts).
    pub mc_lines: Vec<bool>,
    /// `fits.conf.strip_header_whitespace`.
    pub strip_header_whitespace: bool,
}

impl Default for TabOpts {
    fn default() -> Self {
        TabOpts { f_width: 2.0, min_valid_fraction: 0.9, reject_masked_core: true, subtract_gas_baseline: true,
                  random_state: None, full_refit_mc: false, fixed_velocity: false, template_velocity_range: 60.0,
                  direct_names: false, mc_lines: vec![true], strip_header_whitespace: true }
    }
}

/// The metadata returned with the measurements: column names (`_direct_names=True`) or the NAME/WAVE/UNIT
/// cards added to the copied header, in insertion order.
#[derive(Clone, Debug, PartialEq)]
pub enum NpMetadata { Names(Vec<String>), Cards(Vec<(String, String)>) }

/// `flux_elines_RSS_EW_tab(flux__wyx, header, n_MC, tab_elines, vel__yx, sigma__yx, ...)`; `flux` is row-major
/// (nx, nw); `vel`/`sig` hold one value per fibre (broadcast scalars before calling). Returns (out row-major
/// (8*ne, nx), metadata).
#[allow(clippy::too_many_arguments)]
pub fn flux_elines_rss_ew_tab(flux: &[f64], nx: usize, nw: usize, crval: f64, cdelt: f64, n_mc: f64,
                              waves: &[f64], names: &[String], blended: Option<&[bool]>, vel: &[f64], sig: &[f64],
                              eflux: Option<&[f64]>, ssp: Option<&[f64]>, essp: Option<&[f64]>, bad_in: Option<&[bool]>,
                              o: &TabOpts) -> Result<(Vec<f64>, NpMetadata), FluxElinesError> {
    if !cdelt.is_finite() || cdelt <= 0.0 { return Err(Value("CDELT1 must be positive".into())); }
    let wl: Vec<f64> = (0..nw).map(|i| crval + cdelt * i as f64).collect();
    for (arr, name) in [(eflux, "eflux"), (ssp, "stellar"), (essp, "stellar error")] {
        if let Some(a) = arr { if a.len() != nx * nw { return Err(Value(format!("{name} RSS shape mismatch"))); } }
    }
    let mut bad: Vec<bool> = match bad_in { None => vec![false; nx * nw], Some(b) => b.to_vec() };
    if bad.len() != nx * nw { return Err(Value("bad_pixel_mask RSS shape mismatch".into())); }
    for q in 0..nx * nw {
        if !flux[q].is_finite() { bad[q] = true; }
        if let Some(e) = eflux { if !e[q].is_finite() || e[q] <= 0.0 { bad[q] = true; } }
    }
    if vel.len() != nx { return Err(Value("vel__yx must be scalar or one value per fiber".into())); }
    if sig.len() != nx { return Err(Value("sigma__yx must be scalar or one value per fiber".into())); }
    let ne = waves.len();
    let flags: Vec<bool> = blended.map(|b| b.to_vec()).unwrap_or_else(|| vec![false; ne]);
    let mut out = vec![NAN; ne * 8 * nx];
    let formatted: Vec<String> = waves.iter().map(|w| py_format_f(*w, 2)).collect();
    let metadata = if o.direct_names {
        NpMetadata::Names(np_column_names(names, &formatted, o.strip_header_whitespace))
    } else {
        let mut cards = vec![];
        for (k, (name, wave)) in names.iter().zip(&formatted).enumerate() {
            for (mm, (label, unit)) in NP_LABELS.iter().zip(UNITS).enumerate() {
                let q = mm * ne + k;
                cards.push((format!("NAME{q}"), format!("{label} {name}")));
                cards.push((format!("WAVE{q}"), wave.clone()));
                cards.push((format!("UNIT{q}"), unit.to_string()));
            }
        }
        NpMetadata::Cards(cards)
    };
    let mc_lines: Vec<bool> = if o.mc_lines.len() == 1 { vec![o.mc_lines[0]; ne] } else { o.mc_lines.clone() };
    if mc_lines.len() != ne { return Err(Value("_mc_lines cannot be broadcast to the catalogue length".into())); }
    // default_rng(resolve_random_seed(random_state)); a None seed (entropy) is refused at the first draw
    let mut rng: Option<Generator> =
        if mc_lines.iter().any(|&b| b) || !o.direct_names { o.random_state.map(default_rng) } else { None };
    let fwhm = sigma_to_fwhm();
    let n_mc_int = n_mc as i64;
    // np.argsort(waves) (default kind, float64): NumPy 2.3.5 AVX2 tie order, NaN last (D8; formerly refused, D7)
    let order: Vec<usize> = crate::np_argsort::np_argsort_f64(waves);
    for i in 0..nx {
        if !(sig[i].is_finite() && sig[i] > 0.0 && vel[i].is_finite()) { continue; }
        let row = |a: &[f64]| a[i * nw..(i + 1) * nw].to_vec();
        let fi = row(flux);
        let bi: Vec<bool> = bad[i * nw..(i + 1) * nw].to_vec();
        let ei_opt = eflux.map(row);
        let si = ssp.map(row);
        let esi = essp.map(row);
        let mut groups: Vec<Vec<usize>> = vec![];
        let mut group: Vec<usize> = if ne > 0 { vec![order[0]] } else { vec![] };
        for p in order.windows(2) {
            let (prev, cur) = (p[0], p[1]);
            if flags[prev] && flags[cur] && (waves[cur] - waves[prev] < 4.0 * sig[i]) {
                group.push(cur);
            } else {
                groups.push(std::mem::take(&mut group));
                group = vec![cur];
            }
        }
        if !group.is_empty() { groups.push(group); }
        let noise_err = |fi: &[f64], bi: &[bool]| -> Option<Vec<f64>> {
            let v: Vec<f64> = (0..nw).filter(|&q| !bi[q]).map(|q| fi[q]).collect();
            if v.len() < 5 { return None; }
            let med = np_median(&v);
            let dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
            let std = 1.4826 * np_median(&dev);
            Some(vec![if 1e-30 > std { 1e-30 } else { std }; nw])
        };
        let mopts = |k: usize, flux_error_only: bool| MomanaOpts {
            n_mc: n_mc_int, f_width: o.f_width, subtract_gas_baseline: o.subtract_gas_baseline,
            min_valid_fraction: o.min_valid_fraction, reject_masked_core: o.reject_masked_core,
            analytic_errors: !mc_lines[k], flux_error_only, ..Default::default()
        };
        for indices in groups {
            if !indices.iter().all(|&k| waves[k].is_finite()) { continue; }
            if indices.len() >= 2 {
                let ei = match &ei_opt { None => match noise_err(&fi, &bi) { Some(e) => e, None => continue }, Some(e) => e.clone() };
                let cr: Vec<f64> = indices.iter().map(|&k| waves[k]).collect();
                let copts = ComponentOpts { velocity_range: o.template_velocity_range, full_refit_mc: o.full_refit_mc,
                                            fixed_velocity: o.fixed_velocity,
                                            analytic_errors: !indices.iter().any(|&k| mc_lines[k]), ..Default::default() };
                let mut est = fit_emission_components_mc(&wl, &fi, &ei, &bi, &cr, vel[i], sig[i], n_mc, si.as_deref(),
                                                         esi.as_deref(), rng.as_mut(), &copts)?;
                let nl = indices.len();
                for (j, &k) in indices.iter().enumerate() {
                    if !mc_lines[k] {
                        let fe = momana_spec_wave_corrected(&fi, waves[k], vel[i], sig[i], crval, cdelt, ei_opt.as_deref(),
                                                            si.as_deref(), esi.as_deref(), Some(&bi), &mopts(k, true), rng.as_mut())?[4];
                        set_analytic(&mut est, nl, j, waves[k], fe, o.fixed_velocity);
                    }
                    for mm in 0..8 { out[(mm * ne + k) * nx + i] = est[mm * nl + j]; }
                }
                continue;
            }
            let k = indices[0];
            let wave = waves[k];
            let cen = wave * (1.0 + vel[i] / C_KMS);
            let half = o.f_width * fwhm * sig[i];
            if cen - half < wl[0] || cen + half > wl[nw - 1] { continue; }
            let r = momana_spec_wave_corrected(&fi, wave, vel[i], sig[i], crval, cdelt, ei_opt.as_deref(), si.as_deref(),
                                               esi.as_deref(), Some(&bi), &mopts(k, false), rng.as_mut())?;
            let (f, mut vout, sv, ew, ef, mut ev, esv, eew) = (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
            if o.fixed_velocity && vout.is_finite() { vout = vel[i]; ev = NAN; }
            let x = sv * wave / C_KMS;
            let use_template = !(f.is_finite() && vout.is_finite() && sv.is_finite() && sv > 0.0 && ef.is_finite() && ef > 0.0)
                || !(0.5 * sig[i] <= x && x <= 2.0 * sig[i]);
            if use_template {
                let ei = match &ei_opt { None => match noise_err(&fi, &bi) { Some(e) => e, None => continue }, Some(e) => e.clone() };
                let copts = ComponentOpts { velocity_range: o.template_velocity_range, full_refit_mc: o.full_refit_mc,
                                            fixed_velocity: o.fixed_velocity, analytic_errors: !mc_lines[k], ..Default::default() };
                let mut est = fit_emission_components_mc(&wl, &fi, &ei, &bi, &[wave], vel[i], sig[i], n_mc, si.as_deref(),
                                                         esi.as_deref(), rng.as_mut(), &copts)?;
                if !mc_lines[k] { set_analytic(&mut est, 1, 0, wave, ef, o.fixed_velocity); }
                for mm in 0..8 { out[(mm * ne + k) * nx + i] = est[mm]; }
            } else {
                let fac = wave / C_KMS;
                let vals = [f, vout, sv * fac, ew, ef, ev, esv * fac, eew];
                for mm in 0..8 { out[(mm * ne + k) * nx + i] = vals[mm]; }
            }
        }
    }
    Ok((out, metadata))
}

/// `set_analytic_template_errors(result, k, flux_error)` on column `j` of an (8 × nl) result.
fn set_analytic(est: &mut [f64], nl: usize, j: usize, wave: f64, flux_error: f64, fixed_velocity: bool) {
    let width_error = gaussian_kinematic_error(est[2 * nl + j], est[j], flux_error);
    est[4 * nl + j] = if est[j].is_finite() { flux_error } else { NAN };
    est[5 * nl + j] = if fixed_velocity { NAN } else { width_error * C_KMS / wave };
    est[6 * nl + j] = width_error;
    est[7 * nl + j] = NAN;
}

/// `flux_elines_RSS_EW_cl(...)` without plotting (`plot=1` is refused, as the other plotting branches).
#[allow(clippy::too_many_arguments)]
pub fn flux_elines_rss_ew_cl(flux: &[f64], nx: usize, nw: usize, crval: f64, cdelt: f64, n_mc: f64, waves: &[f64],
                             names: &[String], blended: Option<&[bool]>, vel: &[f64], sig: &[f64], eflux: Option<&[f64]>,
                             ssp: Option<&[f64]>, essp: Option<&[f64]>, bad: Option<&[bool]>, plot: i64, o: &TabOpts)
                             -> Result<(Vec<f64>, NpMetadata), FluxElinesError> {
    let r = flux_elines_rss_ew_tab(flux, nx, nw, crval, cdelt, n_mc, waves, names, blended, vel, sig, eflux, ssp, essp, bad, o)?;
    if plot == 1 { return Err(Unsupported("flux_elines_RSS_EW_cl plot=1 (interactive figure)".into())); }
    Ok(r)
}
