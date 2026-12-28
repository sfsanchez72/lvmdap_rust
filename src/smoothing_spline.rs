//! SciPy 1.17 `make_smoothing_spline(x, y, w, lam)` with a given `lam`, `BSpline.__call__` (k = 3) and
//! `lvmdap.residual_continuum.weighted_spline`.
//!
//! Replicated: the `BSpline.design_matrix` entries (Cox–de Boor recursion of `_deBoor_D`), the banded system built
//! exactly as SciPy does (divided-difference penalty, `wE *= 6`), `solve_banded((2, 2), X + lam*wE, y)` through
//! SciPy's own LAPACK `dgbsv`, the boundary coefficient transform, and spline evaluation summing
//! `c[l + a - k] * B_a` for a = 0..k.
use crate::npcompat::np_sum;
use std::os::raw::c_int;

#[link(name = "scipy_openblas")]
extern "C" {
    #[link_name = "scipy_dgbsv_"]
    fn dgbsv(n: *const c_int, kl: *const c_int, ku: *const c_int, nrhs: *const c_int, ab: *mut f64, ldab: *const c_int,
             ipiv: *mut c_int, b: *mut f64, ldb: *const c_int, info: *mut c_int);
}

#[derive(Debug, PartialEq)]
pub enum SplineError { Value(String), LinAlg(String) }

/// `_find_interval(t, k, xval, prev_l, extrapolate)` (the result does not depend on `prev_l`).
pub(crate) fn find_interval(t: &[f64], k: usize, x: f64, extrapolate: bool) -> Option<usize> {
    let n = t.len() - k - 1;
    if x.is_nan() { return None; }
    if (x < t[k] || x > t[n]) && !extrapolate { return None; }
    let mut l = k;
    l += 1;
    while l != n && x >= t[l] { l += 1; }
    Some(l - 1)
}

/// `_deBoor_D(t, x, k, ell, 0, h)`: the k+1 non-zero B-spline values at x on interval `ell`.
pub(crate) fn de_boor(t: &[f64], x: f64, k: usize, ell: usize) -> Vec<f64> {
    let mut h = vec![0.0; k + 1];
    let mut hh = vec![0.0; k + 1];
    h[0] = 1.0;
    for j in 1..=k {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for n in 1..=j {
            let ind = ell + n;
            let (xb, xa) = (t[ind], t[ind - j]);
            if xb == xa { h[n] = 0.0; continue; }
            let w = hh[n - 1] / (xb - xa);
            h[n - 1] += w * (xb - x);
            h[n] = w * (x - xa);
        }
    }
    h
}

/// A cubic B-spline (knots, coefficients).
#[derive(Clone, Debug)]
pub struct BSpline { pub t: Vec<f64>, pub c: Vec<f64> }

impl BSpline {
    /// `BSpline.__call__(x)` with `extrapolate=True`, nu = 0.
    pub fn eval(&self, xs: &[f64]) -> Vec<f64> {
        let k = 3;
        xs.iter().map(|&x| match find_interval(&self.t, k, x, true) {
            None => f64::NAN,
            Some(l) => {
                let b = de_boor(&self.t, x, k, l);
                let mut s = 0.0;
                for (a, ba) in b.iter().enumerate() { s += self.c[l + a - k] * ba; }
                s
            }
        }).collect()
    }
}

fn coeff_of_divided_diff(x: &[f64]) -> Vec<f64> {
    (0..x.len()).map(|i| {
        let mut pp = 1.0;
        for k in 0..x.len() { if k != i { pp *= x[i] - x[k]; } }
        1.0 / pp
    }).collect()
}

/// `scipy.interpolate.make_smoothing_spline(x, y, w=w, lam=lam)` for 1-D y and a scalar lam.
pub fn make_smoothing_spline(x: &[f64], y: &[f64], w: Option<&[f64]>, lam: f64) -> Result<BSpline, SplineError> {
    if x.windows(2).any(|p| p[1] - p[0] <= 0.0) { return Err(SplineError::Value("``x`` should be an ascending array".into())); }
    let n = x.len();
    if y.len() != n { return Err(SplineError::Value("``x`` should be 1D and x.shape == y.shape".into())); }
    let ones = vec![1.0; n];
    let w = match w { None => &ones[..], Some(w) => { if w.iter().any(|&v| v <= 0.0) { return Err(SplineError::Value("Invalid vector of weights".into())); } w } };
    let mut t = vec![x[0]; 3];
    t.extend_from_slice(x);
    t.extend([x[n - 1]; 3]);
    if n <= 4 { return Err(SplineError::Value("``x`` and ``y`` length must be at least 5".into())); }
    let k = 3;
    let ncol = t.len() - k - 1;
    // design-matrix rows: (interval, values) per data point
    let rows: Vec<(usize, Vec<f64>)> = x.iter().map(|&xv| { let l = find_interval(&t, k, xv, false).unwrap(); (l, de_boor(&t, xv, k, l)) }).collect();
    let xb = |r: usize, c: usize| -> f64 { let (l, v) = &rows[r]; if c + k >= *l && c <= *l { v[c + k - l] } else { 0.0 } };
    let mut xm = vec![[0.0f64; 5]; n]; // xm[col][row]
    for i in 1..4 { for d in 0..n - 4 { xm[2 + d][i] = xb(i + d, 3 + d); } }
    xm[1][1] = xb(0, 0);
    xm[0][2] = (x[2] + x[1] - 2.0 * x[0]) * xb(0, 0);
    xm[1][2] = xb(1, 1) + xb(1, 2);
    xm[0][3] = (x[2] - x[0]) * xb(1, 1);
    xm[1][3] = xb(2, 2);
    xm[n - 2][1] = xb(n - 3, ncol - 3);
    xm[n - 1][1] = (x[n - 1] - x[n - 3]) * xb(n - 2, ncol - 2);
    xm[n - 2][2] = xb(n - 2, ncol - 3) + xb(n - 2, ncol - 2);
    xm[n - 1][2] = (2.0 * x[n - 1] - x[n - 2] - x[n - 3]) * xb(n - 1, ncol - 1);
    xm[n - 2][3] = xb(n - 1, ncol - 1);
    let mut we = vec![[0.0f64; 5]; n];
    let c3 = coeff_of_divided_diff(&x[..3]);
    for r in 0..3 { we[0][2 + r] = c3[r] / w[r]; }
    let c4 = coeff_of_divided_diff(&x[..4]);
    for r in 0..4 { we[1][1 + r] = c4[r] / w[r]; }
    for j in 2..n - 2 {
        let cj = coeff_of_divided_diff(&x[j - 2..j + 3]);
        let span = x[j + 2] - x[j - 2];
        for r in 0..5 { we[j][r] = span * cj[r] / w[j - 2 + r]; }
    }
    let ce = coeff_of_divided_diff(&x[n - 4..]);
    for r in 0..4 { we[n - 2][r] = -ce[r] / w[n - 4 + r]; }
    let cl = coeff_of_divided_diff(&x[n - 3..]);
    for r in 0..3 { we[n - 1][r] = cl[r] / w[n - 3 + r]; }
    for col in we.iter_mut() { for v in col.iter_mut() { *v *= 6.0; } }
    if lam < 0.0 { return Err(SplineError::Value("Regularization parameter should be non-negative".into())); }
    // ab = X + lam * wE, checked for finiteness as solve_banded does
    let ldab = 7usize;
    let mut a2 = vec![0.0f64; ldab * n];
    for j in 0..n { for r in 0..5 {
        let v = xm[j][r] + lam * we[j][r];
        if !v.is_finite() { return Err(SplineError::Value("array must not contain infs or NaNs".into())); }
        a2[j * ldab + 2 + r] = v;
    } }
    if y.iter().any(|v| !v.is_finite()) { return Err(SplineError::Value("array must not contain infs or NaNs".into())); }
    let mut b = y.to_vec();
    let mut ipiv = vec![0 as c_int; n];
    let (nn, kl, ku, nrhs, ld, ldb) = (n as c_int, 2 as c_int, 2 as c_int, 1 as c_int, ldab as c_int, n as c_int);
    let mut info: c_int = 0;
    // SAFETY: band storage ldab×n, pivots n, right-hand side n×1, as dgbsv requires.
    unsafe { dgbsv(&nn, &kl, &ku, &nrhs, a2.as_mut_ptr(), &ld, ipiv.as_mut_ptr(), b.as_mut_ptr(), &ldb, &mut info) };
    if info > 0 { return Err(SplineError::LinAlg("singular matrix".into())); }
    if info < 0 { return Err(SplineError::Value(format!("illegal value in {}-th argument of internal gbsv/gtsv", -info))); }
    let c = b;
    let nt = t.len();
    let (c0, c1, cm0, cm1) = (c[0], c[1], c[n - 1], c[n - 2]);
    let mut cc = vec![c0 * (t[5] + t[4] - 2.0 * t[3]) + c1, c0 * (t[5] - t[3]) + c1];
    cc.extend_from_slice(&c[1..n - 1]);
    cc.push(cm0 * (t[nt - 4] - t[nt - 6]) + cm1);
    cc.push(cm0 * (2.0 * t[nt - 4] - t[nt - 5] - t[nt - 6]) + cm1);
    Ok(BSpline { t, c: cc })
}

pub const CLIP_SIGMA: f64 = 3.0;
pub const CLIP_PASSES: usize = 3;
pub const DEFAULT_SCALE: f64 = 25.0;

/// `residual_continuum.weighted_spline(wave, residual, mask, eflux, scale)` → (trend, scale or NaN, rejected).
pub fn weighted_spline(wave: &[f64], residual: &[f64], mask: &[bool], eflux: &[f64], scale: f64) -> Result<(Vec<f64>, f64, i64), String> {
    let nw = wave.len();
    if residual.len() != nw || eflux.len() != nw || mask.len() != nw {
        return Err("ValueError: Continuum wavelength, residual, mask and error must have equal 1D shapes".into());
    }
    let mut rows: Vec<usize> = (0..nw).filter(|&i| !mask[i] && wave[i].is_finite() && residual[i].is_finite() && eflux[i].is_finite() && eflux[i] > 0.0).collect();
    rows.sort_by(|&a, &b| wave[a].partial_cmp(&wave[b]).unwrap()); // stable
    let initial = rows.len() as i64;
    let fit = |rows: &[usize]| -> Result<(BSpline, Vec<f64>), SplineError> {
        let x: Vec<f64> = rows.iter().map(|&i| wave[i]).collect();
        let y: Vec<f64> = rows.iter().map(|&i| residual[i]).collect();
        let e: Vec<f64> = rows.iter().map(|&i| eflux[i]).collect();
        let emin = e.iter().copied().fold(f64::INFINITY, |a, b| if b < a { b } else { a });
        let mut wts: Vec<f64> = e.iter().map(|v| { let q = emin / v; q * q }).collect();
        let mean = np_sum(&wts) / wts.len() as f64;
        for v in wts.iter_mut() { *v /= mean; }
        let lam = x.len() as f64 / (x[x.len() - 1] - x[0]) * scale.powf(4.0);
        let s = make_smoothing_spline(&x, &y, Some(&wts), lam)?;
        let sv = s.eval(&x);
        let delta: Vec<f64> = (0..x.len()).map(|q| (y[q] - sv[q]) / e[q]).collect();
        if !delta.iter().all(|d| d.is_finite()) { return Err(SplineError::Value("Non-finite spline residual".into())); }
        Ok((s, delta))
    };
    let attempt = |rows: &mut Vec<usize>| -> Result<Option<(Vec<f64>, f64, i64)>, SplineError> {
        if rows.len() >= 200 && rows.windows(2).all(|p| wave[p[1]] - wave[p[0]] > 0.0) {
            let (mut s, mut delta) = fit(rows)?;
            for _ in 0..CLIP_PASSES {
                let keep: Vec<bool> = delta.iter().map(|&d| d <= CLIP_SIGMA).collect();
                if keep.iter().all(|&b| b) { break; }
                *rows = rows.iter().zip(&keep).filter(|(_, &k)| k).map(|(&r, _)| r).collect();
                if rows.len() < 200 { break; }
                let r = fit(rows)?; s = r.0; delta = r.1;
            }
            if rows.len() >= 200 {
                let (lo, hi) = (wave[rows[0]], wave[rows[rows.len() - 1]]);
                let fin: Vec<usize> = (0..nw).filter(|&i| wave[i].is_finite()).collect();
                // np.clip(x, lo, hi) = minimum(maximum(x, lo), hi)
                let xc: Vec<f64> = fin.iter().map(|&i| { let a = if wave[i] >= lo { wave[i] } else { lo }; if a <= hi { a } else { hi } }).collect();
                let v = s.eval(&xc);
                let mut trend = vec![0.0; nw];
                for (q, &i) in fin.iter().enumerate() { trend[i] = v[q]; }
                if trend.iter().all(|x| x.is_finite()) { return Ok(Some((trend, scale, initial - rows.len() as i64))); }
            }
        }
        Ok(None)
    };
    match attempt(&mut rows) {
        Ok(Some(r)) => return Ok(r),
        Ok(None) | Err(_) => {}
    }
    Ok((vec![0.0; nw], f64::NAN, initial - rows.len() as i64))
}
