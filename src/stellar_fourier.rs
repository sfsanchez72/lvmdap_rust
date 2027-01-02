//! Rust addition (owner decision 2027-01-01, release 3.2.5; no Python counterpart): stellar velocity and dispersion by
//! direct fitting of the log-rebinned spectrum with templates convolved with a Gaussian line-of-sight velocity
//! distribution (LOSVD), following the method of Cappellari & Emsellem (2004, PASP 116, 138) with the analytic Fourier
//! transform of the LOSVD of Cappellari (2017, MNRAS 466, 798). Selected with `stellar_kinematics_method: fourier`.
//!
//! This is an independent implementation written from the published equations; it contains no code of pPXF, whose
//! licence does not allow redistribution. pPXF was used only as an external reference to check the results.
//!
//! Model, for galaxy pixel j on a uniform ln(lambda) grid of step d (velocity scale c d):
//!   G(j) = P(x_j) * sum_k w_k [T_k * L](j),  w_k >= 0,  P(x) = 1 + sum_{l=1..m} c_l P_l(x),  x in [-1, 1],
//! where T_k are the templates rebinned onto the same ln(lambda) grid (extended to both sides), L is the Gaussian LOSVD
//! with mean V = c ln(1 + z) and dispersion sigma, and the convolution is made in Fourier space with the analytic
//! transform exp(-i omega V/(c d) - omega^2 (sigma/(c d))^2 / 2), valid for sigma below one pixel. The weights w_k
//! are solved by NNLS at every evaluation; (V, sigma, c_1..c_m) are found by bounded non-linear least squares (the
//! trust-region solver of `lsq_trf`). As in the DAP, the templates are not convolved with the LSF, so sigma is the
//! broadening in excess of that of the templates.

use crate::stellar_grid::GridResult;

const C_KMS: f64 = 299792.458;

/// Flux-conserving rebinning of a density sampled on bins with edges `e_in` (increasing) onto bins with edges
/// `e_out`. An output bin is bad if it is not fully covered by the input range or overlaps a bad input bin.
fn rebin(e_in: &[f64], y: &[f64], bad: &[bool], e_out: &[f64]) -> (Vec<f64>, Vec<bool>) {
    let m = e_out.len() - 1;
    let mut out = vec![0.0; m];
    let mut ob = vec![false; m];
    let mut i = 0usize;
    for j in 0..m {
        let (a, b) = (e_out[j], e_out[j + 1]);
        if a < e_in[0] || b > e_in[e_in.len() - 1] { ob[j] = true; continue; }
        while i + 1 < e_in.len() && e_in[i + 1] <= a { i += 1; }
        let mut k = i;
        let mut s = 0.0;
        while k + 1 < e_in.len() && e_in[k] < b {
            let o = e_in[k + 1].min(b) - e_in[k].max(a);
            if o > 0.0 {
                if bad[k] || !y[k].is_finite() { ob[j] = true; }
                s += o * y[k];
            }
            k += 1;
        }
        out[j] = s / (b - a);
    }
    (out, ob)
}

fn edges(w: &[f64]) -> Vec<f64> {
    let n = w.len();
    let mut e = Vec::with_capacity(n + 1);
    e.push(w[0] - 0.5 * (w[1] - w[0]));
    for i in 0..n - 1 { e.push(0.5 * (w[i] + w[i + 1])); }
    e.push(w[n - 1] + 0.5 * (w[n - 1] - w[n - 2]));
    e
}

/// Legendre polynomials P_0..P_m at x (three-term recurrence).
fn legendre_rows(x: f64, m: usize) -> Vec<f64> {
    let mut p = vec![1.0; m + 1];
    if m >= 1 { p[1] = x; }
    for l in 2..=m { p[l] = ((2 * l - 1) as f64 * x * p[l - 1] - (l - 1) as f64 * p[l - 2]) / l as f64; }
    p
}

/// Result of the Fourier-LOSVD fit (as `GridResult`, plus the number of function evaluations).
pub struct FourierFit { pub grid: GridResult, pub nfev: usize, pub velscale: f64 }

/// Fit the stellar velocity and dispersion.
///
/// `wl, flux, eflux, bad`: the observed spectrum (linear wavelength grid); `templates`: (wavelength, row-major
/// n_templates x n_wave flux) in the rest frame, not broadened; `w_nl`: the fitted observed range; `z_start`,
/// `sigma_start`: starting values; `z_bounds`, `sigma_bounds`: limits (km/s for sigma); `mdegree`: degree of the
/// multiplicative Legendre polynomial (0: none).
#[allow(clippy::too_many_arguments)]
pub fn fit_stellar_kinematics_fourier(wl: &[f64], flux: &[f64], eflux: &[f64], bad: &[bool], templates: (&[f64], &[f64]),
                                      w_nl: (f64, f64), z_start: f64, sigma_start: f64, z_bounds: (f64, f64),
                                      sigma_bounds: (f64, f64), mdegree: usize) -> Result<FourierFit, String> {
    let _prof = crate::prof::scope("stellar_fourier::fit");
    // galaxy range and log grid with the same number of pixels
    let sel: Vec<usize> = (0..wl.len()).filter(|&i| wl[i] >= w_nl.0 && wl[i] <= w_nl.1).collect();
    if sel.len() < 20 { return Err("fourier: fewer than 20 pixels in the fitted range".into()); }
    let w: Vec<f64> = sel.iter().map(|&i| wl[i]).collect();
    let e_lin = edges(&w);
    let n = w.len();
    let (l0, l1) = (e_lin[0].ln(), e_lin[n].ln());
    let d = (l1 - l0) / n as f64;
    let velscale = C_KMS * d;
    let e_log: Vec<f64> = (0..=n).map(|j| (l0 + d * j as f64).exp()).collect();
    let f_in: Vec<f64> = sel.iter().map(|&i| flux[i]).collect();
    let v_in: Vec<f64> = sel.iter().map(|&i| eflux[i] * eflux[i]).collect();
    let b_in: Vec<bool> = sel.iter().map(|&i| bad[i] || !flux[i].is_finite() || !(eflux[i] > 0.0) || !eflux[i].is_finite()).collect();
    let (g, gb) = rebin(&e_lin, &f_in, &b_in, &e_log);
    // variance of a flux-conserving mean: sum (o/dw)^2 var; the bins of the log grid are about one input pixel wide,
    // so the simple mean of the variances is a close approximation (correlations between pixels are neglected)
    let (var, _) = rebin(&e_lin, &v_in, &b_in, &e_log);
    let good: Vec<usize> = (0..n).filter(|&j| !gb[j] && var[j] > 0.0 && g[j].is_finite()).collect();
    if good.len() < 20 { return Err("fourier: fewer than 20 good pixels".into()); }
    let mut gs: Vec<f64> = good.iter().map(|&j| g[j]).collect();
    gs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let norm = gs[gs.len() / 2];
    if !(norm.is_finite() && norm > 0.0) { return Err("fourier: non-positive median flux in the fitted range".into()); }
    let gn: Vec<f64> = good.iter().map(|&j| g[j] / norm).collect();
    let noise: Vec<f64> = good.iter().map(|&j| var[j].sqrt() / norm).collect();

    // template grid: the galaxy log grid extended by `m0` pixels below and enough above to cover the velocity range and
    // five times the largest dispersion
    let (v_lo, v_hi) = (C_KMS * (1.0 + z_bounds.0).ln(), C_KMS * (1.0 + z_bounds.1).ln());
    let reach = (v_lo.abs().max(v_hi.abs()) + 5.0 * sigma_bounds.1) / velscale;
    let m0 = reach.ceil() as usize + 2;
    let nt = n + 2 * m0;
    let (tw, tf) = templates;
    let ntw = tw.len();
    if ntw < 2 || tf.len() % ntw != 0 { return Err("fourier: template shape".into()); }
    let ntemp = tf.len() / ntw;
    let te = edges(tw);
    let e_t: Vec<f64> = (0..=nt).map(|j| (l0 + d * (j as f64 - m0 as f64)).exp()).collect();
    if e_t[0] < te[0] || e_t[nt] > te[ntw] { return Err("fourier: templates do not cover the fitted range and the velocity limits".into()); }
    let npad = (2 * nt).next_power_of_two();
    let nb = vec![false; ntw];
    let mut tft: Vec<Vec<(f64, f64)>> = Vec::with_capacity(ntemp);
    for k in 0..ntemp {
        let (t, tb) = rebin(&te, &tf[k * ntw..(k + 1) * ntw], &nb, &e_t);
        if tb.iter().any(|&b| b) { return Err("fourier: non-finite template values in the range".into()); }
        let mut s: Vec<f64> = t.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let tn = s[s.len() / 2];
        let tn = if tn.is_finite() && tn > 0.0 { tn } else { 1.0 };
        let t: Vec<f64> = t.iter().map(|v| v / tn).collect();
        tft.push(crate::pocketfft::rfft(&t, npad)?);
    }
    let xg: Vec<f64> = good.iter().map(|&j| -1.0 + 2.0 * j as f64 / (n - 1) as f64).collect();
    let leg: Vec<Vec<f64>> = xg.iter().map(|&x| legendre_rows(x, mdegree)).collect();
    let ng = good.len();

    // model columns for (V, sigma): templates convolved with the LOSVD, sampled at the good galaxy pixels
    let columns = |v: f64, s: f64| -> Result<Vec<Vec<f64>>, String> {
        let (mu, sp) = (v / velscale, s / velscale);
        let nf = npad / 2 + 1;
        let kern: Vec<(f64, f64)> = (0..nf).map(|k| {
            let om = 2.0 * std::f64::consts::PI * k as f64 / npad as f64;
            let a = (-0.5 * om * om * sp * sp).exp();
            (a * (om * mu).cos(), -a * (om * mu).sin())
        }).collect();
        let mut cols = Vec::with_capacity(ntemp);
        for t in &tft {
            let prod: Vec<(f64, f64)> = t.iter().zip(&kern).map(|(a, b)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)).collect();
            let conv = crate::pocketfft::irfft(&prod, npad)?;
            cols.push(good.iter().map(|&j| conv[j + m0]).collect::<Vec<f64>>());
        }
        Ok(cols)
    };
    // residuals for p = (V, sigma, c_1..c_m); the weights by NNLS
    let solve = |p: &[f64]| -> Result<(Vec<f64>, Vec<f64>), String> {
        let cols = columns(p[0], p[1])?;
        let poly: Vec<f64> = leg.iter().map(|r| 1.0 + (1..=mdegree).map(|l| p[1 + l] * r[l]).sum::<f64>()).collect();
        let mut a = vec![0.0; ng * ntemp];
        for i in 0..ng { for k in 0..ntemp { a[i * ntemp + k] = poly[i] * cols[k][i] / noise[i]; } }
        let b: Vec<f64> = (0..ng).map(|i| gn[i] / noise[i]).collect();
        let (wts, _) = crate::stellar_nnls::nnls(&a, ng, ntemp, &b, 0)?;
        let res: Vec<f64> = (0..ng).map(|i| b[i] - (0..ntemp).map(|k| a[i * ntemp + k] * wts[k]).sum::<f64>()).collect();
        Ok((res, wts))
    };
    let s_lo = sigma_bounds.0.max(0.01 * velscale);
    let s_hi = sigma_bounds.1;
    if !(s_hi > s_lo) || !(v_hi > v_lo) { return Err("fourier: empty parameter range".into()); }
    let clamp = |x: f64, a: f64, b: f64| x.max(a + 1e-3 * (b - a)).min(b - 1e-3 * (b - a));
    let v0 = clamp(C_KMS * (1.0 + z_start).ln(), v_lo, v_hi);
    let s0 = clamp(if sigma_start.is_finite() { sigma_start.max(0.5 * velscale) } else { 0.5 * velscale }, s_lo, s_hi);
    let mut x0 = vec![v0, s0];
    let mut lb = vec![v_lo, s_lo];
    let mut ub = vec![v_hi, s_hi];
    for _ in 0..mdegree { x0.push(0.0); lb.push(-f64::INFINITY); ub.push(f64::INFINITY); }
    let r = crate::lsq_trf::least_squares(|p: &[f64]| solve(p).map(|(res, _)| res).map_err(crate::lsq_trf::LsqError::Fun), &x0, &lb, &ub)
        .map_err(|e| format!("fourier: least squares failed ({e:?})"))?;
    let (res, _) = solve(&r.x)?;
    let np = r.x.len();
    let dof = (ng as f64 - np as f64 - ntemp as f64).max(1.0);
    let chi2 = res.iter().map(|v| v * v).sum::<f64>() / dof;
    // formal errors from the Jacobian at the solution, scaled by sqrt(chi2)
    let j = nalgebra::DMatrix::from_row_slice(res.len(), np, &r.jac);
    let jtj = j.transpose() * &j;
    let (e_v, e_s) = match jtj.try_inverse() {
        Some(cov) => ((cov[(0, 0)].max(0.0) * chi2).sqrt(), (cov[(1, 1)].max(0.0) * chi2).sqrt()),
        None => (f64::NAN, f64::NAN),
    };
    let (v, s) = (r.x[0], r.x[1]);
    let z = (v / C_KMS).exp() - 1.0;
    let tol = |x: f64, a: f64, b: f64| (x - a).abs() <= 1e-3 * (b - a) || (b - x).abs() <= 1e-3 * (b - a);
    Ok(FourierFit {
        grid: GridResult { z, e_z: e_v / C_KMS * (1.0 + z), z_at_edge: tol(v, v_lo, v_hi), sigma: s, e_sigma: e_s,
                           sigma_at_edge: tol(s, s_lo, s_hi), chi2, n_pixels: ng as i64, av: f64::NAN, n_grid: (0, 0),
                           lines_masked: Vec::new(), pass1: None },
        nfev: r.nfev, velscale })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic spectrum: two absorption templates, one shifted and broadened combination, recovered within errors.
    #[test]
    fn recovers_injected_kinematics() {
        let tw: Vec<f64> = (0..3000).map(|i| 3600.0 + 0.5 * i as f64).collect();
        let line = |w: f64, c: f64, a: f64, s: f64| a * (-0.5 * ((w - c) / s).powi(2)).exp();
        let lines = [3820.0, 3860.0, 3889.0, 3934.0, 3968.5, 4005.0, 4046.0, 4101.7, 4144.0, 4172.0];
        let t1: Vec<f64> = tw.iter().map(|&w| 1.0 - lines.iter().map(|&c| line(w, c, 0.4, 0.6)).sum::<f64>()).collect();
        let t2: Vec<f64> = tw.iter().map(|&w| 1.0 - lines.iter().enumerate().map(|(i, &c)| line(w, c + 7.0, 0.2 + 0.03 * i as f64, 0.5)).sum::<f64>()).collect();
        let tf: Vec<f64> = t1.iter().chain(&t2).copied().collect();
        // observed: 0.7 t1 + 0.3 t2 at v = 150 km/s, sigma = 60 km/s (Gaussian broadening in ln lambda)
        let (v_true, s_true) = (150.0, 60.0);
        let wl: Vec<f64> = (0..2000).map(|i| 3650.0 + 0.5 * i as f64).collect();
        let flux: Vec<f64> = wl.iter().map(|&w| {
            let mut acc = 0.0; let mut norm = 0.0;
            for k in -200..=200 {
                let u = k as f64 * 2.0; // km/s
                let g = (-0.5 * ((u - v_true) / s_true).powi(2)).exp();
                let wr = w * (-u / C_KMS).exp();
                let i = ((wr - 3600.0) / 0.5).floor() as usize;
                let f = (wr - tw[i]) / 0.5;
                let t = |x: &Vec<f64>| x[i] * (1.0 - f) + x[i + 1] * f;
                acc += g * (0.7 * t(&t1) + 0.3 * t(&t2)); norm += g;
            }
            acc / norm
        }).collect();
        let err = vec![0.002; wl.len()];
        let bad = vec![false; wl.len()];
        let r = fit_stellar_kinematics_fourier(&wl, &flux, &err, &bad, (&tw, &tf), (3750.0, 4200.0), 0.0, 30.0,
                                               (-0.003, 0.003), (1.0, 300.0), 2).unwrap();
        let v = C_KMS * (1.0 + r.grid.z).ln();
        assert!((v - v_true).abs() < 2.0, "v = {v}");
        assert!((r.grid.sigma - s_true).abs() < 3.0, "sigma = {}", r.grid.sigma);
    }

    #[test]
    fn rejects_short_ranges() {
        let wl: Vec<f64> = (0..100).map(|i| 3600.0 + 0.5 * i as f64).collect();
        let f = vec![1.0; 100];
        let r = fit_stellar_kinematics_fourier(&wl, &f, &f, &vec![false; 100], (&wl, &f), (3750.0, 4200.0), 0.0, 30.0,
                                               (-0.001, 0.001), (1.0, 30.0), 0);
        assert!(r.is_err());
    }
}
