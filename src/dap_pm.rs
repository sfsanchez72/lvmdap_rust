//! `dap_core` PM-cluster helpers that need NumPy's LAPACK/BLAS (scipy_openblas64_).
use crate::npcompat::np_sum;
use std::os::raw::{c_char, c_int};

const ROW: c_int = 101;
const COL: c_int = 102;
const NO_TRANS: c_int = 111;

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_dgemm64_"]
    fn gemm(layout: c_int, ta: c_int, tb: c_int, m: i64, n: i64, k: i64, alpha: f64, a: *const f64, lda: i64,
            b: *const f64, ldb: i64, beta: f64, c: *mut f64, ldc: i64);
    #[link_name = "scipy_cblas_dgemv64_"]
    fn gemv(layout: c_int, trans: c_int, m: i64, n: i64, alpha: f64, a: *const f64, lda: i64, x: *const f64, incx: i64,
            beta: f64, y: *mut f64, incy: i64);
    #[link_name = "scipy_cblas_ddot64_"]
    fn ddot(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
    #[link_name = "scipy_LAPACKE_dgesdd64_"]
    fn gesdd(layout: c_int, job: c_char, m: i64, n: i64, a: *mut f64, lda: i64, s: *mut f64, u: *mut f64, ldu: i64,
             vt: *mut f64, ldvt: i64) -> i64;
}

/// `np.searchsorted(a, v, side)`.
fn searchsorted(a: &[f64], v: f64, right: bool) -> usize {
    if right { a.partition_point(|&x| x <= v) } else { a.partition_point(|&x| x < v) }
}

#[derive(Debug, PartialEq)]
pub enum PmError { Value(String) }

/// `dap_core.pm_cluster_weighted_errors(wl, eflux, rest_waves, fluxes, vel, sigma, bad_pixel_mask, fit_padding,
/// fit_background)` → (flux errors, velocity error, sigma error).
#[allow(clippy::too_many_arguments)]
pub fn pm_cluster_weighted_errors(wl: &[f64], eflux: &[f64], rest_waves: &[f64], fluxes: &[f64], vel: f64, sigma: f64,
                                  bad: Option<&[bool]>, fit_padding: f64, fit_background: bool)
                                  -> Result<(Vec<f64>, f64, f64), PmError> {
    if wl.len() != eflux.len() || bad.is_some_and(|b| b.len() != wl.len()) {
        return Err(PmError::Value("wl, eflux, and mask must have the same one-dimensional shape".into()));
    }
    if rest_waves.len() != fluxes.len() || rest_waves.is_empty() {
        return Err(PmError::Value("rest_waves and fluxes must have identical non-empty shapes".into()));
    }
    let n = fluxes.len();
    let fallback = (vec![f64::NAN; n], f64::NAN, f64::NAN);
    let c = 299792.458;
    if !rest_waves.iter().all(|x| x.is_finite()) || !fluxes.iter().all(|x| x.is_finite()) || !vel.is_finite()
        || !sigma.is_finite() || sigma <= 0.0 { return Ok(fallback); }
    let centers: Vec<f64> = rest_waves.iter().map(|r| r * (1.0 + vel / c)).collect();
    // np.min / np.max (finite values here)
    let cmin = centers.iter().copied().fold(f64::INFINITY, f64::min);
    let cmax = centers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = searchsorted(wl, cmin - fit_padding, false);
    let hi = searchsorted(wl, cmax + fit_padding, true).max(lo);
    let idx: Vec<usize> = (lo..hi).filter(|&k| !bad.is_some_and(|b| b[k]) && wl[k].is_finite() && eflux[k].is_finite() && eflux[k] > 0.0).collect();
    let npar = n + 2 + fit_background as usize;
    if idx.len() <= npar + 2 { return Ok(fallback); }
    let m = idx.len();
    let norm = (2.0 * std::f64::consts::PI).sqrt() * sigma;
    // whitened Jacobian, column-major m × npar
    let mut a = vec![0.0f64; m * npar];
    for (r, &k) in idx.iter().enumerate() {
        let (x, e) = (wl[k], eflux[k]);
        let delta: Vec<f64> = centers.iter().map(|cj| (x - cj) / sigma).collect();
        let prof: Vec<f64> = delta.iter().map(|d| (-0.5 * (d * d)).exp() / norm).collect();
        let dv: Vec<f64> = (0..n).map(|j| fluxes[j] * prof[j] * (delta[j] / sigma) * (rest_waves[j] / c)).collect();
        let ds: Vec<f64> = (0..n).map(|j| fluxes[j] * prof[j] * (delta[j] * delta[j] - 1.0) / sigma).collect();
        for j in 0..n { a[j * m + r] = prof[j] / e; }
        a[n * m + r] = np_sum(&dv) / e;
        a[(n + 1) * m + r] = np_sum(&ds) / e;
        if fit_background { a[(n + 2) * m + r] = 1.0 / e; }
    }
    let mut s = vec![0.0f64; npar];
    let mut u = vec![0.0f64; m * npar];
    let mut vt = vec![0.0f64; npar * npar];
    // SAFETY: column-major m×npar input; reduced U is m×npar and VT npar×npar.
    let info = unsafe { gesdd(COL, b'S' as c_char, m as i64, npar as i64, a.as_mut_ptr(), m as i64, s.as_mut_ptr(),
                              u.as_mut_ptr(), m as i64, vt.as_mut_ptr(), npar as i64) };
    if info > 0 { return Ok(fallback); }  // LinAlgError: SVD did not converge
    if info < 0 { return Err(PmError::Value(format!("gesdd argument {info}"))); }
    if s[npar - 1] <= s[0] * 1e-10 { return Ok(fallback); }
    // row-major VT and (VT.T * (1/s**2))
    let vtr: Vec<f64> = (0..npar * npar).map(|q| vt[(q % npar) * npar + q / npar]).collect();
    let w: Vec<f64> = s.iter().map(|x| 1.0 / (x * x)).collect();
    let at: Vec<f64> = (0..npar * npar).map(|q| { let (i, k) = (q / npar, q % npar); vtr[k * npar + i] * w[k] }).collect();
    let mut cov = vec![0.0f64; npar * npar];
    let p = npar as i64;
    // SAFETY: contiguous row-major npar×npar operands and a disjoint destination.
    unsafe { gemm(ROW, NO_TRANS, NO_TRANS, p, p, p, 1.0, at.as_ptr(), p, vtr.as_ptr(), p, 0.0, cov.as_mut_ptr(), p) };
    let err: Vec<f64> = (0..npar).map(|i| { let d = cov[i * npar + i]; (if d.is_nan() { d } else { d.max(0.0) }).sqrt() }).collect();
    Ok((err[..n].to_vec(), err[n], err[n + 1]))
}

/// `np.dot(x, y)` for contiguous 1-D float64 (cblas_ddot).
fn np_dot(x: &[f64], y: &[f64]) -> f64 {
    // SAFETY: two contiguous vectors of equal length.
    unsafe { ddot(x.len() as i64, x.as_ptr(), 1, y.as_ptr(), 1) }
}

/// `A @ x` for a C-contiguous m×k A (NumPy matmul: ddot when m == 1, else cblas_dgemv row-major).
fn matvec(a: &[f64], m: usize, k: usize, x: &[f64]) -> Vec<f64> {
    if m == 0 { return vec![]; }
    if m == 1 { return vec![np_dot(&a[..k], x)]; }
    let mut y = vec![0.0; m];
    // SAFETY: A is m×k row-major, x has k values and y has m values.
    unsafe { gemv(ROW, NO_TRANS, m as i64, k as i64, 1.0, a.as_ptr(), k as i64, x.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1) };
    y
}

/// `dap_core.score_pm_cluster_common_pixels(wl, gas_spec, eflux, rest_waves, fit_params, z, bad_pixel_mask,
/// fit_padding)`. `fit_params` is row-major with `ncol` columns.
#[allow(clippy::too_many_arguments)]
pub fn score_pm_cluster_common_pixels(wl: &[f64], gas: &[f64], eflux: &[f64], rest: &[f64], params: &[f64], ncol: usize,
                                      z: f64, bad: Option<&[bool]>, fit_padding: f64) -> Result<f64, PmError> {
    if !(wl.len() == gas.len() && wl.len() == eflux.len()) { return Err(PmError::Value("PM quality arrays must be matching 1D spectra".into())); }
    let nrow = if ncol == 0 { 0 } else { params.len() / ncol };
    let nl = rest.len();
    if nrow < nl || ncol < 4 { return Ok(f64::NAN); }
    let p = |i: usize, j: usize| params[i * ncol + j];
    if !((0..nl).all(|i| p(i, 1).is_finite() && p(i, 2).is_finite() && p(i, 3).is_finite()) && (0..nl).all(|i| p(i, 2) > 0.0)) {
        return Ok(f64::NAN);
    }
    if bad.is_some_and(|b| b.len() != wl.len()) { return Err(PmError::Value("PM quality mask must match wavelength array".into())); }
    let c0: Vec<f64> = rest.iter().map(|r| r * (1.0 + z)).collect();
    // np.min / np.max propagate NaN
    let fold = |init: f64, f: fn(f64, f64) -> f64| c0.iter().copied().fold(init, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { f(a, b) });
    let (lo, hi) = if nl == 0 { return Err(PmError::Value("zero-size array to reduction operation minimum which has no identity".into())) }
                   else { (fold(f64::INFINITY, f64::min) - fit_padding, fold(f64::NEG_INFINITY, f64::max) + fit_padding) };
    let idx: Vec<usize> = (0..wl.len()).filter(|&k| wl[k] >= lo && wl[k] <= hi && !bad.is_some_and(|b| b[k]) && wl[k].is_finite()
        && gas[k].is_finite() && eflux[k].is_finite() && eflux[k] > 0.0).collect();
    let dof = idx.len() as i64 - (nl as i64 + 2);
    if dof <= 0 { return Ok(f64::NAN); }
    let norm: Vec<f64> = (0..nl).map(|j| (2.0 * std::f64::consts::PI).sqrt() * p(j, 2)).collect();
    let centers: Vec<f64> = (0..nl).map(|j| rest[j] * (1.0 + p(j, 3) / 299792.458)).collect();
    let mut prof = vec![0.0; idx.len() * nl];
    for (r, &k) in idx.iter().enumerate() {
        for j in 0..nl {
            let t = (wl[k] - centers[j]) / p(j, 2);
            prof[r * nl + j] = (-0.5 * (t * t)).exp() / norm[j];
        }
    }
    let amp: Vec<f64> = (0..nl).map(|j| p(j, 1)).collect();
    let model = matvec(&prof, idx.len(), nl, &amp);
    let res: Vec<f64> = idx.iter().zip(&model).map(|(&k, m)| (gas[k] - m) / eflux[k]).collect();
    let score = np_dot(&res, &res) / dof as f64;
    Ok(if score.is_finite() { score } else { f64::NAN })
}

/// `dap_core.choose_fit3d_recovery(...)` → (use_recovery, first_score, second_score). Candidates are the row-major
/// `params` of each fit (None when absent).
#[allow(clippy::too_many_arguments)]
pub fn choose_fit3d_recovery(wl: &[f64], gas: &[f64], eflux: &[f64], rest: &[f64], z: f64, primary: Option<(&[f64], usize)>,
                             recovery: Option<(&[f64], usize)>, bad: Option<&[bool]>) -> Result<(bool, f64, f64), PmError> {
    let score = |c: Option<(&[f64], usize)>| match c {
        None => Ok(f64::NAN),
        Some((p, nc)) => score_pm_cluster_common_pixels(wl, gas, eflux, rest, p, nc, z, bad, 30.0),
    };
    let first = score(primary)?;
    let second = score(recovery)?;
    let use_rec = second.is_finite() && (!first.is_finite() || second < first);
    Ok((use_rec, first, second))
}
