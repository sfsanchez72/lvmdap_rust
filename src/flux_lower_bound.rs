//! `lvmdap.flux_lower_bound` (pinned reference 8d55494): `line_limits`, `bounded_coefficients`,
//! `coefficient_covariance` (`flags_for_flux` is in `crate::recipe_ports`), with SciPy 1.17
//! `optimize.lsq_linear(method='bvls')` (`_lsq/lsq_linear.py` + `_lsq/bvls.py`, pure NumPy) replicated exactly:
//! `np.linalg.lstsq` (`rcond=-1` initial solve, `rcond=None` inside BVLS), `np.dot` through NumPy's
//! `cblas_matrixproduct` (scalar/vector/matrix shape classes, gemv/ddot/daxpy), first-occurrence `argmax`/`argmin`
//! with NaN priority, NaN-propagating `max`, and the loop-variable semantics of `nit`.
use crate::linked_lines::{cov_from_svd, matmul, np_svd};
use crate::synthesis::np_lstsq;
use std::os::raw::c_int;

const COL: c_int = 102;
const NO_TRANS: c_int = 111;

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_dgemv64_"]
    fn gemv(layout: c_int, trans: c_int, m: i64, n: i64, alpha: f64, a: *const f64, lda: i64, x: *const f64, incx: i64,
            beta: f64, y: *mut f64, incy: i64);
    #[link_name = "scipy_cblas_ddot64_"]
    fn ddot(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
}

#[derive(Debug, Clone, PartialEq)]
pub enum FlbError {
    Value(String),
    FloatingPoint(String),
    LinAlg(String),
}
use FlbError::*;

pub const TERMINATION_MESSAGES: [(i32, &str); 5] = [
    (-1, "The algorithm was not able to make progress on the last iteration."),
    (0, "The maximum number of iterations is exceeded."),
    (1, "The first-order optimality measure is less than `tol`."),
    (2, "The relative change of the cost function is less than `tol`."),
    (3, "The unconstrained solution is optimal."),
];

fn message(status: i32) -> &'static str { TERMINATION_MESSAGES.iter().find(|(s, _)| *s == status).unwrap().1 }

/// `DOUBLE_dot`: `0.0 + cblas_ddot`.
fn ddot0(n: usize, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64 {
    let mut sum = 0.0;
    // SAFETY: callers pass n elements reachable with the given strides.
    sum += unsafe { ddot(n as i64, x, incx, y, incy) };
    sum
}

/// `np.dot(v, v)` for a 1-D vector.
fn dot_vv(v: &[f64]) -> f64 {
    match v.len() {
        0 => 0.0,
        1 => v[0] * v[0],
        n => ddot0(n, v.as_ptr(), 1, v.as_ptr(), 1),
    }
}

/// `np.dot(A, x)` for a C-contiguous (m, n) `A` and 1-D `x` (NumPy `cblas_matrixproduct`).
fn dot_mv(a: &[f64], m: usize, n: usize, x: &[f64]) -> Vec<f64> {
    let a_matrix = m > 1 && n > 1;
    let x_scalar = n <= 1;
    let a_scalar = m <= 1 && n <= 1;
    if a_scalar || x_scalar {
        if a_scalar && !x_scalar {
            // A (1, 1) cannot meet a longer x (shape check); not reachable
            unreachable!()
        }
        // vector (A column, m values) times the scalar x[0]: daxpy into a zeroed buffer, or one product
        let s = x[0];
        if m == 1 { return vec![s * a[0]]; }
        return a.iter().map(|&v| 0.0 + s * v).collect();
    }
    if !a_matrix {
        // A is a row (m == 1): vector . vector
        return vec![ddot0(n, a.as_ptr(), 1, x.as_ptr(), 1)];
    }
    matmul(a, m, n, x, 1)
}

/// `A.T.dot(r)` for a C-contiguous (m, n) `A` and `r` of length m (`A.T` is F-contiguous).
fn dot_tmv(a: &[f64], m: usize, n: usize, r: &[f64]) -> Vec<f64> {
    if n > 1 && m > 1 {
        let mut y = vec![0.0; n];
        // SAFETY: A.T is the column-major (n, m) view of A (lda = n), r has m values, y has n.
        unsafe { gemv(COL, NO_TRANS, n as i64, m as i64, 1.0, a.as_ptr(), n as i64, r.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1) };
        return y;
    }
    if m <= 1 {
        // r is a scalar
        let s = r[0];
        if n == 1 { return vec![s * a[0]]; }
        return a.iter().map(|&v| 0.0 + s * v).collect();
    }
    // n == 1, m > 1: A.T is a row: vector . vector
    vec![ddot0(m, a.as_ptr(), 1, r.as_ptr(), 1)]
}

/// NaN-propagating `np.max`.
fn np_max(v: &[f64]) -> f64 {
    let mut m = v[0];
    for &x in &v[1..] {
        if m.is_nan() { break; }
        if x.is_nan() || x > m { m = x; }
    }
    m
}

/// `np.argmax`: first NaN if any, else the first maximum.
fn argmax(v: &[f64]) -> usize {
    if let Some(i) = v.iter().position(|x| x.is_nan()) { return i; }
    let mut k = 0;
    for i in 1..v.len() { if v[i] > v[k] { k = i; } }
    k
}

/// `np.argmin`: first NaN if any, else the first minimum.
fn argmin(v: &[f64]) -> usize {
    if let Some(i) = v.iter().position(|x| x.is_nan()) { return i; }
    let mut k = 0;
    for i in 1..v.len() { if v[i] < v[k] { k = i; } }
    k
}

fn lstsq(a: &[f64], m: usize, n: usize, b: &[f64], rcond: f64) -> Result<Vec<f64>, FlbError> {
    np_lstsq(a, m, n, b, rcond).map(|r| r.0).ok_or_else(|| LinAlg("SVD did not converge in Linear Least Squares".into()))
}

fn columns(a: &[f64], m: usize, n: usize, cols: &[usize]) -> Vec<f64> {
    let k = cols.len();
    let mut out = vec![0.0; m * k];
    for i in 0..m { for (j, &c) in cols.iter().enumerate() { out[i * k + j] = a[i * n + c]; } }
    out
}

fn kkt(g: &[f64], on_bound: &[f64]) -> f64 {
    let gk: Vec<f64> = g.iter().zip(on_bound).map(|(&gi, &ob)| if ob == 0.0 { gi.abs() } else { gi * ob }).collect();
    np_max(&gk)
}

/// Result of `lsq_linear` (fields used by the DAP).
#[derive(Debug, Clone, PartialEq)]
pub struct LsqLinearResult {
    pub x: Vec<f64>,
    pub fun: Vec<f64>,
    pub cost: f64,
    pub optimality: f64,
    pub active_mask: Vec<f64>,
    pub nit: i64,
    pub status: i32,
    pub message: &'static str,
    pub success: bool,
}

/// `scipy.optimize.lsq_linear(A, b, bounds=(lb, ub), method='bvls', tol, max_iter)` for a dense C-contiguous
/// (m, n) `A`.
#[allow(clippy::too_many_arguments)]
pub fn lsq_linear_bvls(a: &[f64], m: usize, n: usize, b: &[f64], lb: &[f64], ub: &[f64], tol: f64,
                       max_iter: Option<usize>) -> Result<LsqLinearResult, FlbError> {
    if max_iter == Some(0) { return Err(Value("`max_iter` must be None or positive integer.".into())); }
    if b.len() != m { return Err(Value("Inconsistent shapes between `A` and `b`.".into())); }
    if lb.iter().zip(ub).any(|(l, u)| l >= u) {
        return Err(Value("Each lower bound must be strictly less than each upper bound.".into()));
    }
    let x_lsq = lstsq(a, m, n, b, -1.0)?;
    let in_bounds = x_lsq.iter().zip(lb.iter().zip(ub)).all(|(&x, (&l, &u))| x >= l && x <= u);
    if in_bounds {
        let ax = matmul(a, m, n, &x_lsq, 1);
        let r: Vec<f64> = ax.iter().zip(b).map(|(p, q)| p - q).collect();
        let cost = 0.5 * dot_vv(&r);
        let g = dot_tmv(a, m, n, &r);
        let g_norm = np_max(&g.iter().map(|x| x.abs()).collect::<Vec<_>>());
        return Ok(LsqLinearResult { x: x_lsq, fun: r, cost, optimality: g_norm, active_mask: vec![0.0; n], nit: 0, status: 3,
                                    message: message(3), success: true });
    }
    // bvls(A, b, x_lsq, lb, ub, tol, max_iter, verbose=0)
    let mut x = x_lsq.clone();
    let mut on_bound = vec![0.0; n];
    for i in 0..n { if x[i] <= lb[i] { x[i] = lb[i]; on_bound[i] = -1.0; } }
    for i in 0..n { if x[i] >= ub[i] { x[i] = ub[i]; on_bound[i] = 1.0; } }
    let mut active: Vec<bool> = on_bound.iter().map(|&o| o != 0.0).collect();
    let mut free: Vec<usize> = (0..n).filter(|&i| on_bound[i] == 0.0).collect();
    let resid = |x: &[f64]| -> Vec<f64> { dot_mv(a, m, n, x).iter().zip(b).map(|(p, q)| p - q).collect() };
    let mut r = resid(&x);
    let mut cost = 0.5 * dot_vv(&r);
    let mut g = dot_tmv(a, m, n, &r);
    let mut iteration: i64 = 0;
    let b_free_of = |x: &[f64], active: &[bool]| -> Vec<f64> {
        let xa: Vec<f64> = x.iter().zip(active).map(|(&v, &ac)| v * if ac { 1.0 } else { 0.0 }).collect();
        dot_mv(a, m, n, &xa).iter().zip(b).map(|(p, q)| q - p).collect()
    };
    while !free.is_empty() {
        iteration += 1;
        let a_free = columns(a, m, n, &free);
        let b_free = b_free_of(&x, &active);
        let rc = f64::EPSILON * (m.max(free.len()) as f64);
        let z = lstsq(&a_free, m, free.len(), &b_free, rc)?;
        let lbv: Vec<bool> = free.iter().zip(&z).map(|(&i, &zi)| zi < lb[i]).collect();
        let ubv: Vec<bool> = free.iter().zip(&z).map(|(&i, &zi)| zi > ub[i]).collect();
        let v: Vec<bool> = lbv.iter().zip(&ubv).map(|(&p, &q)| p || q).collect();
        for (j, &i) in free.iter().enumerate() { if lbv[j] { x[i] = lb[i]; active[i] = true; on_bound[i] = -1.0; } }
        for (j, &i) in free.iter().enumerate() { if ubv[j] { x[i] = ub[i]; active[i] = true; on_bound[i] = 1.0; } }
        for (j, &i) in free.iter().enumerate() { if !v[j] { x[i] = z[j]; } }
        r = resid(&x);
        cost = 0.5 * dot_vv(&r);
        g = dot_tmv(a, m, n, &r);
        if v.iter().any(|&q| q) {
            free = free.iter().zip(&v).filter(|(_, &q)| !q).map(|(&i, _)| i).collect();
        } else {
            break;
        }
    }
    let max_iter = max_iter.unwrap_or(n) as i64 + iteration;
    let mut status: Option<i32> = None;
    let mut optimality = kkt(&g, &on_bound);
    let start = iteration;
    for it in start..max_iter {
        iteration = it;
        if optimality < tol { status = Some(1); }
        if status.is_some() { break; }
        let gob: Vec<f64> = g.iter().zip(&on_bound).map(|(p, q)| p * q).collect();
        let mv = argmax(&gob);
        on_bound[mv] = 0.0;
        loop {
            let free: Vec<usize> = (0..n).filter(|&i| on_bound[i] == 0.0).collect();
            let active: Vec<bool> = on_bound.iter().map(|&o| o != 0.0).collect();
            let mut x_free: Vec<f64> = free.iter().map(|&i| x[i]).collect();
            let a_free = columns(a, m, n, &free);
            let b_free = b_free_of(&x, &active);
            let rc = f64::EPSILON * (m.max(free.len()) as f64);
            let z = lstsq(&a_free, m, free.len(), &b_free, rc)?;
            let lbv: Vec<usize> = (0..free.len()).filter(|&j| z[j] < lb[free[j]]).collect();
            let ubv: Vec<usize> = (0..free.len()).filter(|&j| z[j] > ub[free[j]]).collect();
            let vv: Vec<usize> = lbv.iter().chain(&ubv).copied().collect();
            if !vv.is_empty() {
                let num: Vec<f64> = lbv.iter().map(|&j| lb[free[j]] - x_free[j]).chain(ubv.iter().map(|&j| ub[free[j]] - x_free[j])).collect();
                let alphas: Vec<f64> = num.iter().zip(&vv).map(|(&p, &j)| p / (z[j] - x_free[j])).collect();
                let i = argmin(&alphas);
                let i_free = vv[i];
                let alpha = alphas[i];
                for xv in x_free.iter_mut() { *xv *= 1.0 - alpha; }
                for (xv, &zv) in x_free.iter_mut().zip(&z) { *xv += alpha * zv; }
                for (j, &fi) in free.iter().enumerate() { x[fi] = x_free[j]; }
                on_bound[free[i_free]] = if i < lbv.len() { -1.0 } else { 1.0 };
            } else {
                for (j, &fi) in free.iter().enumerate() { x[fi] = z[j]; }
                break;
            }
        }
        r = resid(&x);
        let cost_new = 0.5 * dot_vv(&r);
        let cost_change = cost - cost_new;
        if cost_change < tol * cost { status = Some(2); }
        cost = cost_new;
        g = dot_tmv(a, m, n, &r);
        optimality = kkt(&g, &on_bound);
    }
    let status = status.unwrap_or(0);
    Ok(LsqLinearResult { x, fun: r, cost, optimality, active_mask: on_bound, nit: iteration + 1, status,
                         message: message(status), success: status > 0 })
}

/// `line_limits(wave, spectrum, error, centers, widths, pixel_step, nsigma)` -> (lower, upper_flag).
pub fn line_limits(wave: &[f64], spectrum: &[f64], error: &[f64], centers: &[f64], widths: &[f64], pixel_step: f64,
                   nsigma: f64) -> Result<(Vec<f64>, Vec<f64>), FlbError> {
    if !nsigma.is_finite() || nsigma <= 0.0 {
        return Err(Value("pek_flux_lower_nsigma must be finite and positive or null".into()));
    }
    let mut lower = vec![f64::NEG_INFINITY; centers.len()];
    let mut upper = vec![f64::NAN; centers.len()];
    let sqpi = std::f64::consts::PI.sqrt();
    let s2p = (2.0 * std::f64::consts::PI).sqrt();
    for (i, (&c, &w)) in centers.iter().zip(widths).enumerate() {
        let core: Vec<usize> = (0..wave.len()).filter(|&q| (wave[q] - c).abs() <= 2.0 * w).collect();
        if core.is_empty() { continue; }
        let noise = crate::npcompat::np_median(&core.iter().map(|&q| error[q]).collect::<Vec<_>>());
        lower[i] = -nsigma * noise * (2.0 * sqpi * w * pixel_step).sqrt();
        upper[i] = 1.5 * s2p * np_max(&core.iter().map(|&q| spectrum[q]).collect::<Vec<_>>()) * w;
    }
    Ok((lower, upper))
}

/// `bounded_coefficients(design, rhs, lower)` -> (x, active_mask == -1).
pub fn bounded_coefficients(design: &[f64], m: usize, n: usize, rhs: &[f64], lower: &[f64])
                            -> Result<(Vec<f64>, Vec<bool>), FlbError> {
    let ub = vec![f64::INFINITY; n];
    let r = lsq_linear_bvls(design, m, n, rhs, lower, &ub, 1e-10, None)?;
    if !r.success { return Err(FloatingPoint(format!("Bounded flux solve failed: {}", r.message))); }
    Ok((r.x, r.active_mask.iter().map(|&a| a == -1.0).collect()))
}

/// `coefficient_covariance(jacobian)` for a C-contiguous (m, n) Jacobian (None when rank deficient).
pub fn coefficient_covariance(j: &[f64], m: usize, n: usize) -> Result<Option<Vec<f64>>, FlbError> {
    if n == 0 { return Ok(None); }
    let (s, vt) = np_svd(j, m, n).map_err(LinAlg)?;
    if s.len() == n && !s.is_empty() && s[s.len() - 1] > s[0] * 1e-10 {
        return Ok(Some(cov_from_svd(&vt, &s, n)));
    }
    Ok(None)
}
