//! `dap_core.compare_halpha_fixed_refined` and SciPy 1.17 `minimize_scalar(method='bounded')`
//! (`_minimize_scalar_bounded`, xatol=1e-5, maxiter=500, disp=0).
//!
//! Replicated details:
//! - The design `np.column_stack((profiles, ones))` is C-contiguous (n, 4).
//! - `design @ pars` is OpenBLAS `dgemv_t`.
//! - `np.linalg.lstsq(rcond=None)` is `dgelsd` with `rcond = eps * max(m, n)`. A LAPACK failure gives
//!   (inf, nan), as the reference's LinAlgError branch does.
//! - `np.sum` is pairwise; `np.exp` on float64 equals libm on this host.
use crate::npcompat::{dgemv_t_haswell, np_interp, np_sum};
use crate::stellar_grid::np_linspace;
use crate::synthesis::np_lstsq;

/// The `OptimizeResult` fields read by the reference.
#[derive(Clone, Copy, Debug)]
pub struct Bounded { pub x: f64, pub fun: f64, pub success: bool, pub nfev: i64 }

fn np_sign(x: f64) -> f64 { if x.is_nan() { f64::NAN } else if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 } }
fn np_maximum(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if b > a { b } else { a } }

/// `scipy.optimize._optimize._minimize_scalar_bounded(func, (x1, x2))`.
pub fn minimize_scalar_bounded(mut func: impl FnMut(f64) -> f64, x1: f64, x2: f64) -> Result<Bounded, String> {
    let (xatol, maxfun) = (1e-5f64, 500i64);
    if !(x1.is_finite() && x2.is_finite()) { return Err("ValueError: Optimization bounds must be finite scalars.".into()); }
    if x1 > x2 { return Err("ValueError: The lower bound exceeds the upper bound.".into()); }
    let mut flag = 0;
    let sqrt_eps = 2.2e-16f64.sqrt();
    let golden_mean = 0.5 * (3.0 - 5.0f64.sqrt());
    let (mut a, mut b) = (x1, x2);
    let mut fulc = a + golden_mean * (b - a);
    let (mut nfc, mut xf) = (fulc, fulc);
    let (mut rat, mut e) = (0.0f64, 0.0f64);
    let mut x;
    let mut fx = func(xf);
    let mut num = 1i64;
    let mut fu = f64::INFINITY;
    let (mut ffulc, mut fnfc) = (fx, fx);
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
    let mut tol2 = 2.0 * tol1;
    while (xf - xm).abs() > (tol2 - 0.5 * (b - a)) {
        let mut golden = true;
        if e.abs() > tol1 {
            golden = false;
            let mut r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if q > 0.0 { p = -p; }
            q = q.abs();
            r = e;
            e = rat;
            if (p.abs() < (0.5 * q * r).abs()) && (p > q * (a - xf)) && (p < q * (b - xf)) {
                rat = (p + 0.0) / q;
                x = xf + rat;
                if ((x - a) < tol2) || ((b - x) < tol2) {
                    let si = np_sign(xm - xf) + if (xm - xf) == 0.0 { 1.0 } else { 0.0 };
                    rat = tol1 * si;
                }
            } else {
                golden = true;
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }
        let si = np_sign(rat) + if rat == 0.0 { 1.0 } else { 0.0 };
        x = xf + si * np_maximum(rat.abs(), tol1);
        fu = func(x);
        num += 1;
        if fu <= fx {
            if x >= xf { a = xf; } else { b = xf; }
            fulc = nfc; ffulc = fnfc;
            nfc = xf; fnfc = fx;
            xf = x; fx = fu;
        } else {
            if x < xf { a = x; } else { b = x; }
            if (fu <= fnfc) || (nfc == xf) {
                fulc = nfc; ffulc = fnfc;
                nfc = x; fnfc = fu;
            } else if (fu <= ffulc) || (fulc == xf) || (fulc == nfc) {
                fulc = x; ffulc = fu;
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
        tol2 = 2.0 * tol1;
        if num >= maxfun { flag = 1; break; }
    }
    if xf.is_nan() || fx.is_nan() || fu.is_nan() { flag = 2; }
    Ok(Bounded { x: xf, fun: fx, success: flag == 0, nfev: num })
}

/// `compare_halpha_fixed_refined` result, in dictionary order.
#[derive(Clone, Copy, Debug)]
pub struct HalphaCompare { pub chi2_fixed: f64, pub chi2_refined: f64, pub velocity_refined: f64, pub flux_ha_fixed: f64,
                           pub flux_ha_refined: f64 }

impl HalphaCompare {
    fn fallback() -> Self { Self { chi2_fixed: f64::NAN, chi2_refined: f64::NAN, velocity_refined: f64::NAN,
                                   flux_ha_fixed: f64::NAN, flux_ha_refined: f64::NAN } }
}

/// `dap_core.compare_halpha_fixed_refined(wl, gas, eflux, lsf, velocity_fixed, velocity_range, sigma_observed,
/// bad_pixel_mask)`.
#[allow(clippy::too_many_arguments)]
pub fn compare_halpha_fixed_refined(wl: &[f64], gas: &[f64], eflux: &[f64], lsf: &[f64], velocity_fixed: f64,
                                    velocity_range: f64, sigma_observed: Option<f64>, bad_pixel_mask: Option<&[bool]>)
                                    -> Result<HalphaCompare, String> {
    let n = wl.len();
    let zeros = vec![false; n];
    let bad = bad_pixel_mask.unwrap_or(&zeros);
    if gas.len() != n || eflux.len() != n || lsf.len() != n || bad.len() != n || !velocity_fixed.is_finite()
        || !velocity_range.is_finite() || velocity_range <= 0.0 {
        return Ok(HalphaCompare::fallback());
    }
    let rest = [6548.05f64, 6562.85, 6583.45];
    let c_kms = 299792.458f64;
    let v0 = velocity_fixed;
    let pad = 15.0 + 6583.45 * velocity_range / c_kms;
    let low = rest[0] * (1.0 + v0 / c_kms) - pad;
    let high = rest[2] * (1.0 + v0 / c_kms) + pad;
    let keep: Vec<usize> = (0..n).filter(|&i| wl[i] >= low && wl[i] <= high && !bad[i] && gas[i].is_finite()
                                                 && eflux[i].is_finite() && eflux[i] > 0.0).collect();
    if keep.len() <= 4 { return Ok(HalphaCompare::fallback()); }
    let x: Vec<f64> = keep.iter().map(|&i| wl[i]).collect();
    let y: Vec<f64> = keep.iter().map(|&i| gas[i]).collect();
    let ey: Vec<f64> = keep.iter().map(|&i| eflux[i]).collect();
    let mut sigma = sigma_observed.unwrap_or(f64::NAN);
    if !sigma.is_finite() || sigma <= 0.0 {
        sigma = np_interp(&[rest[1] * (1.0 + v0 / c_kms)], wl, lsf)[0];
    }
    if !sigma.is_finite() || sigma <= 0.0 { return Ok(HalphaCompare::fallback()); }
    let m = x.len();
    let root = (2.0 * std::f64::consts::PI).sqrt() * sigma;
    let fit_at = |v: f64| -> (f64, f64) {
        let centers: Vec<f64> = rest.iter().map(|&r| r * (1.0 + v / c_kms)).collect();
        let mut design = vec![0.0f64; m * 4];
        for i in 0..m {
            for k in 0..3 {
                let u = (x[i] - centers[k]) / sigma;
                design[i * 4 + k] = (-0.5 * (u * u)).exp() / root;
            }
            design[i * 4 + 3] = 1.0;
        }
        let a: Vec<f64> = (0..m * 4).map(|t| design[t] / ey[t / 4]).collect();
        let b: Vec<f64> = (0..m).map(|i| y[i] / ey[i]).collect();
        let rcond = f64::EPSILON * (m.max(4) as f64);
        let pars = match np_lstsq(&a, m, 4, &b, rcond) { Some((p, _)) => p, None => return (f64::INFINITY, f64::NAN) };
        let model = dgemv_t_haswell(&design, m, 4, &pars);
        let terms: Vec<f64> = (0..m).map(|i| { let r = (y[i] - model[i]) / ey[i]; r * r }).collect();
        (np_sum(&terms), pars[1])
    };
    let (chi_fixed, flux_fixed) = fit_at(v0);
    let trial = np_linspace(v0 - velocity_range, v0 + velocity_range, 21);
    let costs: Vec<f64> = trial.iter().map(|&v| fit_at(v).0).collect();
    if !costs.iter().any(|c| c.is_finite()) { return Ok(HalphaCompare::fallback()); }
    // np.nanargmin: first minimum among the non-NaN costs
    let mut j = usize::MAX;
    for (k, &c) in costs.iter().enumerate() {
        if c.is_nan() { continue; }
        if j == usize::MAX || c < costs[j] { j = k; }
    }
    let mut best_v = trial[j];
    if 0 < j && j < trial.len() - 1 {
        let opt = minimize_scalar_bounded(|v| fit_at(v).0, trial[j - 1], trial[j + 1])?;
        if opt.success && opt.fun.is_finite() && opt.fun < costs[j] { best_v = opt.x; }
    }
    let (chi_free, flux_free) = fit_at(best_v);
    Ok(HalphaCompare { chi2_fixed: chi_fixed, chi2_refined: chi_free, velocity_refined: best_v, flux_ha_fixed: flux_fixed,
                       flux_ha_refined: flux_free })
}
