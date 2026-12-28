//! `scipy.optimize.least_squares` (SciPy 1.17.0) with `method='trf'`, `jac='2-point'`,
//! `loss='linear'`, `x_scale=None` (ones) or `'jac'` (`least_squares_opts`), `tr_solver='exact'`, default tolerances and
//! `max_nfev=None` or a given limit, for finite bounds or a mix of finite/infinite bounds (`trf_bounds`).
//!
//! Replicated pieces: `VectorFunction` caching (a trial point equal to the cached one is not
//! re-evaluated), `approx_derivative` with `_adjust_scheme_to_bounds('1-sided')`, NumPy's
//! `cblas_matrixproduct` dispatch (ddot/dgemv/scalar paths from NumPy's OpenBLAS64), and
//! `scipy.linalg.svd` through SciPy's own OpenBLAS `dgesdd` with the queried workspace.
//! Scalar `**` goes through libm `pow`; array `**2` and `**0.5` use square and sqrt.
use crate::npcompat::np_sum;
use crate::redshift::np_scalar_pow;
use std::ffi::{c_char, c_int};

const EPS: f64 = f64::EPSILON;

#[derive(Debug, Clone, PartialEq)]
pub enum LsqError {
    /// ValueError raised by SciPy (message as in the reference).
    Value(String),
    /// numpy.linalg.LinAlgError (SVD did not converge).
    LinAlg(String),
    /// Error raised by the residual function.
    Fun(String),
}

#[derive(Debug, Clone)]
pub struct LsqResult {
    pub x: Vec<f64>,
    pub cost: f64,
    pub fun: Vec<f64>,
    pub status: i32,
    pub nfev: usize,
    pub njev: usize,
    pub success: bool,
    /// `result.jac`: the Jacobian at the returned point (row-major m×n values).
    pub jac: Vec<f64>,
}

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_dgemv64_"]
    fn gemv64(layout: c_int, trans: c_int, m: i64, n: i64, alpha: f64, a: *const f64,
              lda: i64, x: *const f64, incx: i64, beta: f64, y: *mut f64, incy: i64);
    #[link_name = "scipy_cblas_ddot64_"]
    fn ddot64(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
}

// SciPy's own LP64 OpenBLAS/LAPACK (scipy.libs/libscipy_openblas-*.so), Fortran interface.
#[link(name = "scipy_openblas")]
extern "C" {
    #[link_name = "scipy_dgesdd_"]
    fn dgesdd(jobz: *const c_char, m: *const c_int, n: *const c_int, a: *mut f64, lda: *const c_int,
              s: *mut f64, u: *mut f64, ldu: *const c_int, vt: *mut f64, ldvt: *const c_int,
              work: *mut f64, lwork: *const c_int, iwork: *mut c_int, info: *mut c_int, jobz_len: usize);
}

/// A 2-D NumPy array view with contiguous storage in C or Fortran order.
#[derive(Clone, Debug)]
struct Mat {
    data: Vec<f64>,
    rows: usize,
    cols: usize,
    c_order: bool,
}

impl Mat {
    fn at(&self, i: usize, j: usize) -> f64 {
        if self.c_order { self.data[i * self.cols + j] } else { self.data[i + j * self.rows] }
    }
    fn t(&self) -> Mat {
        Mat { data: self.data.clone(), rows: self.cols, cols: self.rows, c_order: !self.c_order }
    }
}

/// `np.dot(a, b)` for two 1-D float64 arrays.
fn vdot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    if a.len() == 1 {
        return b[0] * a[0];
    }
    // DOUBLE_dot: `sum = 0.; sum += cblas_ddot(...)`
    // SAFETY: equal-length contiguous vectors.
    0.0 + unsafe { ddot64(a.len() as i64, a.as_ptr(), 1, b.as_ptr(), 1) }
}

/// `np.linalg.norm(x)` (2-norm of a 1-D array): `sqrt(x.dot(x))`.
fn norm(x: &[f64]) -> f64 {
    vdot(x, x).sqrt()
}

/// `np.linalg.norm(x, ord=np.inf)`: `abs(x).max()` (NaN propagates).
fn norm_inf(x: &[f64]) -> f64 {
    let mut it = x.iter().map(|v| v.abs());
    let first = it.next().expect("zero-size array to reduction operation maximum");
    it.fold(first, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else if b > a { b } else { a })
}

/// `a.dot(x)` for a 2-D `a` and 1-D `x` (NumPy `cblas_matrixproduct`).
fn matvec(a: &Mat, x: &[f64]) -> Vec<f64> {
    assert_eq!(a.cols, x.len());
    let (r, c) = (a.rows, a.cols);
    let a_matrix = r > 1 && c > 1;
    if x.len() == 1 && c == 1 {
        // multiplication by a scalar: l == 1 → product, otherwise daxpy into zeros
        if r == 1 { return vec![x[0] * a.data[0]]; }
        return (0..r).map(|i| 0.0 + x[0] * a.at(i, 0)).collect();
    }
    if !a_matrix {
        // a is a row (1, c): vector dot product
        let row: Vec<f64> = (0..c).map(|j| a.at(0, j)).collect();
        return vec![vdot(&row, x)];
    }
    let (layout, lda) = if a.c_order { (101, c) } else { (102, r) };
    let mut out = vec![0.0; r];
    // SAFETY: a is r×c in the stated layout, x has c entries, out has r entries.
    unsafe {
        gemv64(layout, 111, r as i64, c as i64, 1.0, a.data.as_ptr(), lda as i64,
               x.as_ptr(), 1, 0.0, out.as_mut_ptr(), 1)
    };
    out
}

/// `scipy.linalg.svd(a, full_matrices=False)` (gesdd). Returns (U, s, Vt) as Fortran arrays.
fn svd(a: &Mat) -> Result<(Mat, Vec<f64>, Mat), LsqError> {
    if a.data.iter().any(|v| !v.is_finite()) {
        return Err(LsqError::Value("array must not contain infs or NaNs".into()));
    }
    let (m, n) = (a.rows as c_int, a.cols as c_int);
    let k = m.min(n);
    let mut af: Vec<f64> = (0..a.cols).flat_map(|j| (0..a.rows).map(move |i| (i, j))).map(|(i, j)| a.at(i, j)).collect();
    let jobz = b'S' as c_char;
    let (ldu, ldvt) = (m.max(1), k.max(1));
    let mut s = vec![0.0; k as usize];
    let mut u = vec![0.0; (m * k) as usize];
    let mut vt = vec![0.0; (k * n) as usize];
    let mut iwork = vec![0 as c_int; 8 * k.max(1) as usize];
    let mut info: c_int = 0;
    let mut wq = [0.0f64; 1];
    let lw: c_int = -1;
    // SAFETY: workspace query; arrays sized for jobz='S'.
    unsafe {
        dgesdd(&jobz, &m, &n, af.as_mut_ptr(), &m, s.as_mut_ptr(), u.as_mut_ptr(), &ldu,
               vt.as_mut_ptr(), &ldvt, wq.as_mut_ptr(), &lw, iwork.as_mut_ptr(), &mut info, 1)
    };
    if info != 0 {
        return Err(LsqError::Value(format!("internal gesdd error {info}")));
    }
    let lwork = wq[0] as c_int;
    let mut work = vec![0.0; lwork.max(1) as usize];
    // SAFETY: as above with the queried workspace.
    unsafe {
        dgesdd(&jobz, &m, &n, af.as_mut_ptr(), &m, s.as_mut_ptr(), u.as_mut_ptr(), &ldu,
               vt.as_mut_ptr(), &ldvt, work.as_mut_ptr(), &lwork, iwork.as_mut_ptr(), &mut info, 1)
    };
    if info > 0 {
        return Err(LsqError::LinAlg("SVD did not converge".into()));
    }
    if info < 0 {
        return Err(LsqError::Value(format!("illegal value in {}-th argument of internal gesdd", -info)));
    }
    Ok((Mat { data: u, rows: m as usize, cols: k as usize, c_order: false }, s,
        Mat { data: vt, rows: k as usize, cols: n as usize, c_order: false }))
}

fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter().zip(lb).zip(ub).all(|((&v, &l), &u)| v >= l && v <= u)
}

/// `make_strictly_feasible(x, lb, ub, rstep)`.
fn make_strictly_feasible(x: &[f64], lb: &[f64], ub: &[f64], rstep: f64) -> Vec<f64> {
    let active = find_active_constraints(x, lb, ub, rstep);
    let mut out = x.to_vec();
    for i in 0..x.len() {
        if active[i] == -1 {
            out[i] = if rstep == 0.0 { nextafter(lb[i], ub[i]) } else { lb[i] + rstep * f64_max1(lb[i].abs()) };
        } else if active[i] == 1 {
            out[i] = if rstep == 0.0 { nextafter(ub[i], lb[i]) } else { ub[i] - rstep * f64_max1(ub[i].abs()) };
        }
    }
    for i in 0..x.len() {
        if out[i] < lb[i] || out[i] > ub[i] {
            out[i] = 0.5 * (lb[i] + ub[i]);
        }
    }
    out
}

/// `np.maximum(1, v)` (NaN propagates).
fn f64_max1(v: f64) -> f64 {
    if v.is_nan() { v } else if v > 1.0 { v } else { 1.0 }
}

fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else if b > a { b } else { a }
}

fn np_minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else if b < a { b } else { a }
}

fn nextafter(x: f64, y: f64) -> f64 {
    extern "C" { fn nextafter(x: f64, y: f64) -> f64; }
    // SAFETY: libm function on plain values.
    unsafe { nextafter(x, y) }
}

/// `find_active_constraints(x, lb, ub, rtol)`.
fn find_active_constraints(x: &[f64], lb: &[f64], ub: &[f64], rtol: f64) -> Vec<i32> {
    let mut active = vec![0; x.len()];
    if rtol == 0.0 {
        for i in 0..x.len() {
            if x[i] <= lb[i] { active[i] = -1; }
            if x[i] >= ub[i] { active[i] = 1; }
        }
        return active;
    }
    for i in 0..x.len() {
        let lower_dist = x[i] - lb[i];
        let upper_dist = ub[i] - x[i];
        let lower_thr = rtol * f64_max1(lb[i].abs());
        let upper_thr = rtol * f64_max1(ub[i].abs());
        if lb[i].is_finite() && lower_dist <= np_minimum(upper_dist, lower_thr) { active[i] = -1; }
        if ub[i].is_finite() && upper_dist <= np_minimum(lower_dist, upper_thr) { active[i] = 1; }
    }
    active
}

/// `CL_scaling_vector(x, g, lb, ub)`.
fn cl_scaling_vector(x: &[f64], g: &[f64], lb: &[f64], ub: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![1.0; x.len()];
    let mut dv = vec![0.0; x.len()];
    for i in 0..x.len() {
        if g[i] < 0.0 && ub[i].is_finite() { v[i] = ub[i] - x[i]; dv[i] = -1.0; }
    }
    for i in 0..x.len() {
        if g[i] > 0.0 && lb[i].is_finite() { v[i] = x[i] - lb[i]; dv[i] = 1.0; }
    }
    (v, dv)
}

/// `step_size_to_bound(x, s, lb, ub)` → (min_step, hits).
fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64]) -> (f64, Vec<i32>) {
    let steps: Vec<f64> = (0..x.len()).map(|i| {
        if s[i] != 0.0 { np_maximum((lb[i] - x[i]) / s[i], (ub[i] - x[i]) / s[i]) } else { f64::INFINITY }
    }).collect();
    let min_step = steps.iter().copied().reduce(np_minimum).unwrap();
    let hits = steps.iter().zip(s).map(|(&st, &si)| {
        let sign = if si > 0.0 { 1 } else if si < 0.0 { -1 } else { 0 }; // np.sign(NaN) = NaN → int cast
        if st == min_step { if si.is_nan() { i32::MIN } else { sign } } else { 0 }
    }).collect();
    (min_step, hits)
}

/// `intersect_trust_region(x, s, Delta)`.
fn intersect_trust_region(x: &[f64], s: &[f64], delta: f64) -> Result<(f64, f64), LsqError> {
    let a = vdot(s, s);
    if a == 0.0 {
        return Err(LsqError::Value("`s` is zero.".into()));
    }
    let b = vdot(x, s);
    let c = vdot(x, x) - np_scalar_pow(delta, 2.0);
    if c > 0.0 {
        return Err(LsqError::Value("`x` is not within the trust region.".into()));
    }
    let d = (b * b - a * c).sqrt();
    let q = -(b + d.copysign(b));
    let t1 = q / a;
    let t2 = c / q;
    Ok(if t1 < t2 { (t1, t2) } else { (t2, t1) })
}

/// `evaluate_quadratic(J, g, s, diag)` for 1-D `s`.
fn evaluate_quadratic(j: &Mat, g: &[f64], s: &[f64], diag: &[f64]) -> f64 {
    let js = matvec(j, s);
    let mut q = vdot(&js, &js);
    let sd: Vec<f64> = s.iter().zip(diag).map(|(a, b)| a * b).collect();
    q += vdot(&sd, s);
    let l = vdot(s, g);
    0.5 * q + l
}

/// `build_quadratic_1d(J, g, s, diag, s0)`.
fn build_quadratic_1d(j: &Mat, g: &[f64], s: &[f64], diag: &[f64], s0: Option<&[f64]>) -> (f64, f64, f64) {
    let v = matvec(j, s);
    let mut a = vdot(&v, &v);
    let sd: Vec<f64> = s.iter().zip(diag).map(|(x, y)| x * y).collect();
    a += vdot(&sd, s);
    a *= 0.5;
    let mut b = vdot(g, s);
    match s0 {
        Some(s0) => {
            let u = matvec(j, s0);
            b += vdot(&u, &v);
            let mut c = 0.5 * vdot(&u, &u) + vdot(g, s0);
            let s0d: Vec<f64> = s0.iter().zip(diag).map(|(x, y)| x * y).collect();
            b += vdot(&s0d, s);
            c += 0.5 * vdot(&s0d, s0);
            (a, b, c)
        }
        None => (a, b, 0.0),
    }
}

/// `minimize_quadratic_1d(a, b, lb, ub, c)`; `c_is_int_zero` keeps the `+ 0` of the default.
fn minimize_quadratic_1d(a: f64, b: f64, lb: f64, ub: f64, c: f64) -> (f64, f64) {
    let mut t = vec![lb, ub];
    if a != 0.0 {
        let extremum = -0.5 * b / a;
        if lb < extremum && extremum < ub {
            t.push(extremum);
        }
    }
    let y: Vec<f64> = t.iter().map(|&ti| ti * (a * ti + b) + c).collect();
    // np.argmin: first NaN wins, else first minimum
    let mut k = 0;
    for i in 0..y.len() {
        if y[i].is_nan() { k = i; break; }
        if y[i] < y[k] { k = i; }
    }
    (t[k], y[k])
}

fn py_max(a: f64, b: f64) -> f64 { if b > a { b } else { a } }
fn py_min(a: f64, b: f64) -> f64 { if b < a { b } else { a } }

/// `solve_lsq_trust_region(n, m, uf, s, V, Delta, initial_alpha)`.
fn solve_lsq_trust_region(n: usize, m: usize, uf: &[f64], s: &[f64], v: &Mat, delta: f64,
                          initial_alpha: f64) -> (Vec<f64>, f64) {
    let phi_and_derivative = |alpha: f64, suf: &[f64]| -> (f64, f64) {
        let denom: Vec<f64> = s.iter().map(|x| x * x + alpha).collect();
        let q: Vec<f64> = suf.iter().zip(&denom).map(|(a, b)| a / b).collect();
        let p_norm = norm(&q);
        let phi = p_norm - delta;
        let r: Vec<f64> = suf.iter().zip(&denom).map(|(a, b)| (a * a) / np_scalar_pow(*b, 3.0)).collect();
        let phi_prime = -np_sum(&r) / p_norm;
        (phi, phi_prime)
    };
    let suf: Vec<f64> = s.iter().zip(uf).map(|(a, b)| a * b).collect();
    let full_rank = if m >= n {
        let threshold = EPS * m as f64 * s[0];
        s[s.len() - 1] > threshold
    } else {
        false
    };
    if full_rank {
        let w: Vec<f64> = uf.iter().zip(s).map(|(a, b)| a / b).collect();
        let p: Vec<f64> = matvec(v, &w).into_iter().map(|x| -x).collect();
        if norm(&p) <= delta {
            return (p, 0.0);
        }
    }
    let mut alpha_upper = norm(&suf) / delta;
    let mut alpha_lower = if full_rank {
        let (phi, phi_prime) = phi_and_derivative(0.0, &suf);
        -phi / phi_prime
    } else {
        0.0
    };
    let mut alpha = if !full_rank && initial_alpha == 0.0 {
        py_max(0.001 * alpha_upper, np_scalar_pow(alpha_lower * alpha_upper, 0.5))
    } else {
        initial_alpha
    };
    for _ in 0..10 {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = py_max(0.001 * alpha_upper, np_scalar_pow(alpha_lower * alpha_upper, 0.5));
        }
        let (phi, phi_prime) = phi_and_derivative(alpha, &suf);
        if phi < 0.0 {
            alpha_upper = alpha;
        }
        let ratio = phi / phi_prime;
        alpha_lower = py_max(alpha_lower, alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < 0.01 * delta {
            break;
        }
    }
    let w: Vec<f64> = suf.iter().zip(s).map(|(a, b)| a / (b * b + alpha)).collect();
    let mut p: Vec<f64> = matvec(v, &w).into_iter().map(|x| -x).collect();
    let f = delta / norm(&p);
    for x in &mut p { *x *= f; }
    (p, alpha)
}

/// `select_step(...)` → (step, step_h, predicted_reduction).
#[allow(clippy::too_many_arguments)]
fn select_step(x: &[f64], j_h: &Mat, diag_h: &[f64], g_h: &[f64], mut p: Vec<f64>, mut p_h: Vec<f64>,
               d: &[f64], delta: f64, lb: &[f64], ub: &[f64], theta: f64)
               -> Result<(Vec<f64>, Vec<f64>, f64), LsqError> {
    let xp: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + b).collect();
    if in_bounds(&xp, lb, ub) {
        let p_value = evaluate_quadratic(j_h, g_h, &p_h, diag_h);
        return Ok((p, p_h, -p_value));
    }
    let (p_stride, hits) = step_size_to_bound(x, &p, lb, ub);
    let mut r_h = p_h.clone();
    for i in 0..r_h.len() { if hits[i] != 0 { r_h[i] *= -1.0; } }
    let mut r: Vec<f64> = d.iter().zip(&r_h).map(|(a, b)| a * b).collect();
    for v in &mut p { *v *= p_stride; }
    for v in &mut p_h { *v *= p_stride; }
    let x_on_bound: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + b).collect();
    let (_, to_tr) = intersect_trust_region(&p_h, &r_h, delta)?;
    let (to_bound, _) = step_size_to_bound(&x_on_bound, &r, lb, ub);
    let r_stride = py_min(to_bound, to_tr);
    let (r_stride_l, r_stride_u) = if r_stride > 0.0 {
        let l = (1.0 - theta) * p_stride / r_stride;
        let u = if r_stride == to_bound { theta * to_bound } else { to_tr };
        (l, u)
    } else {
        (0.0, -1.0)
    };
    let r_value = if r_stride_l <= r_stride_u {
        let (a, b, c) = build_quadratic_1d(j_h, g_h, &r_h, diag_h, Some(&p_h));
        let (rs, rv) = minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c);
        for v in &mut r_h { *v *= rs; }
        for (v, w) in r_h.iter_mut().zip(&p_h) { *v += w; }
        r = r_h.iter().zip(d).map(|(a, b)| a * b).collect();
        rv
    } else {
        f64::INFINITY
    };
    for v in &mut p { *v *= theta; }
    for v in &mut p_h { *v *= theta; }
    let p_value = evaluate_quadratic(j_h, g_h, &p_h, diag_h);
    let mut ag_h: Vec<f64> = g_h.iter().map(|v| -v).collect();
    let mut ag: Vec<f64> = d.iter().zip(&ag_h).map(|(a, b)| a * b).collect();
    let to_tr = delta / norm(&ag_h);
    let (to_bound, _) = step_size_to_bound(x, &ag, lb, ub);
    let ag_stride = if to_bound < to_tr { theta * to_bound } else { to_tr };
    let (a, b, _) = build_quadratic_1d(j_h, g_h, &ag_h, diag_h, None);
    let (ag_stride, ag_value) = minimize_quadratic_1d(a, b, 0.0, ag_stride, 0.0);
    for v in &mut ag_h { *v *= ag_stride; }
    for v in &mut ag { *v *= ag_stride; }
    Ok(if p_value < r_value && p_value < ag_value {
        (p, p_h, -p_value)
    } else if r_value < p_value && r_value < ag_value {
        (r, r_h, -r_value)
    } else {
        (ag, ag_h, -ag_value)
    })
}

/// SciPy `VectorFunction` with finite-difference Jacobian and its x/f/J cache.
struct VectorFunction<'a, F> {
    fun: &'a mut F,
    x: Vec<f64>,
    f: Vec<f64>,
    j: Mat,
    f_updated: bool,
    j_updated: bool,
    lb: Vec<f64>,
    ub: Vec<f64>,
}

fn array_equal(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y)
}

impl<'a, F: FnMut(&[f64]) -> Result<Vec<f64>, LsqError>> VectorFunction<'a, F> {
    fn approx_derivative(fun: &mut F, x0: &[f64], f0: &[f64], lb: &[f64], ub: &[f64]) -> Result<Mat, LsqError> {
        if x0.iter().zip(lb).zip(ub).any(|((&x, &l), &u)| x < l || x > u) {
            return Err(LsqError::Value("`x0` violates bound constraints.".into()));
        }
        let rstep = np_scalar_pow(EPS, 0.5);
        let mut h: Vec<f64> = x0.iter().map(|&x| {
            let sign = if x >= 0.0 { 1.0 } else { -1.0 };
            rstep * sign * f64_max1(x.abs())
        }).collect();
        let unbounded = lb.iter().zip(ub).all(|(&l, &u)| l == f64::NEG_INFINITY && u == f64::INFINITY);
        if !unbounded {
            let h_total: Vec<f64> = h.iter().map(|v| v * 1.0).collect();
            let mut adj = h.clone();
            for i in 0..x0.len() {
                let lower_dist = x0[i] - lb[i];
                let upper_dist = ub[i] - x0[i];
                let xi = x0[i] + h_total[i];
                let violated = xi < lb[i] || xi > ub[i];
                let fitting = h_total[i].abs() <= np_maximum(lower_dist, upper_dist);
                if violated && fitting { adj[i] *= -1.0; }
                if upper_dist >= lower_dist && !fitting { adj[i] = upper_dist / 1.0; }
                if upper_dist < lower_dist && !fitting { adj[i] = -lower_dist / 1.0; }
            }
            h = adj;
        }
        let n = x0.len();
        let mut evals = Vec::with_capacity(n);
        for i in 0..n {
            let mut x1 = x0.to_vec();
            x1[i] = x0[i] + h[i];
            evals.push(fun(&x1)?);
        }
        let m = f0.len();
        let mut jt = Vec::with_capacity(n * m);
        for i in 0..n {
            let dx = x0[i] + h[i] - x0[i];
            if evals[i].len() != m {
                return Err(LsqError::Value("could not broadcast input array".into()));
            }
            jt.extend(evals[i].iter().zip(f0).map(|(a, b)| (a - b) / dx));
        }
        // J_transposed (n, m) C-order → J = J_transposed.T, Fortran-ordered (m, n)
        Ok(Mat { data: jt, rows: m, cols: n, c_order: m == 1 })
    }

    fn new(fun: &'a mut F, x0: &[f64], lb: &[f64], ub: &[f64]) -> Result<Self, LsqError> {
        let f = fun(x0)?;
        let j = Self::approx_derivative(fun, x0, &f, lb, ub)?;
        Ok(Self { fun, x: x0.to_vec(), f, j, f_updated: true, j_updated: true, lb: lb.to_vec(), ub: ub.to_vec() })
    }

    fn update_x(&mut self, x: &[f64]) {
        if !array_equal(x, &self.x) {
            self.x = x.to_vec();
            self.f_updated = false;
            self.j_updated = false;
        }
    }

    fn update_fun(&mut self) -> Result<(), LsqError> {
        if !self.f_updated {
            self.f = (self.fun)(&self.x.clone())?;
            self.f_updated = true;
        }
        Ok(())
    }

    fn eval(&mut self, x: &[f64]) -> Result<Vec<f64>, LsqError> {
        self.update_x(x);
        self.update_fun()?;
        Ok(self.f.clone())
    }

    fn jac(&mut self, x: &[f64]) -> Result<Mat, LsqError> {
        self.update_x(x);
        if !self.j_updated {
            self.update_fun()?;
            let x = self.x.clone();
            let f = self.f.clone();
            self.j = Self::approx_derivative(self.fun, &x, &f, &self.lb, &self.ub)?;
            self.j_updated = true;
        }
        Ok(self.j.clone())
    }
}

/// `least_squares(fun, x0, bounds=(lb, ub))` with the defaults listed in the module docs.
pub fn least_squares<F>(fun: F, x0: &[f64], lb: &[f64], ub: &[f64]) -> Result<LsqResult, LsqError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, LsqError>,
{
    least_squares_opts(fun, x0, lb, ub, &LsqOptions::default())
}

/// The non-default `least_squares` options supported: `x_scale='jac'` and `max_nfev`.
#[derive(Clone, Debug)]
pub struct LsqOptions {
    pub x_scale_jac: bool,
    pub max_nfev: Option<usize>,
    /// `ftol`, `xtol`, `gtol` (SciPy defaults 1e-8; values below EPS only warn in SciPy and are not used here).
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
}

impl Default for LsqOptions {
    fn default() -> Self { LsqOptions { x_scale_jac: false, max_nfev: None, ftol: 1e-8, xtol: 1e-8, gtol: 1e-8 } }
}

/// `scipy.optimize._lsq.least_squares.TERMINATION_MESSAGES[status]`.
pub fn termination_message(status: i32) -> &'static str {
    match status {
        -2 => "Stopped because `callback` function raised `StopIteration` or returned `True`",
        -1 => "Improper input parameters status returned from `leastsq`",
        0 => "The maximum number of function evaluations is exceeded.",
        1 => "`gtol` termination condition is satisfied.",
        2 => "`ftol` termination condition is satisfied.",
        3 => "`xtol` termination condition is satisfied.",
        _ => "Both `ftol` and `xtol` termination conditions are satisfied.",
    }
}

/// `compute_jac_scale(J, scale_inv_old)` for a dense J: `np.sum(J**2, axis=0)**0.5` (each column of the
/// F-ordered J is contiguous, so the reduction is NumPy's pairwise sum), zeros set to 1 on the first call,
/// `np.maximum(scale_inv, scale_inv_old)` afterwards; returns (1/scale_inv, scale_inv).
fn compute_jac_scale(j: &Mat, old: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let mut inv: Vec<f64> = (0..j.cols).map(|c| {
        let sq: Vec<f64> = (0..j.rows).map(|r| { let v = j.at(r, c); v * v }).collect();
        np_sum(&sq).sqrt()
    }).collect();
    match old {
        None => for v in inv.iter_mut() { if *v == 0.0 { *v = 1.0; } },
        Some(o) => for (v, &p) in inv.iter_mut().zip(o) { *v = np_maximum(*v, p); },
    }
    (inv.iter().map(|v| 1.0 / v).collect(), inv)
}

/// `least_squares(fun, x0, bounds=(lb, ub), method='trf', x_scale=..., max_nfev=...)`.
pub fn least_squares_opts<F>(mut fun: F, x0: &[f64], lb: &[f64], ub: &[f64], opts: &LsqOptions) -> Result<LsqResult, LsqError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, LsqError>,
{
    if opts.max_nfev == Some(0) {
        return Err(LsqError::Value("`max_nfev` must be None or positive integer.".into()));
    }
    let n = x0.len();
    if lb.len() != n || ub.len() != n {
        return Err(LsqError::Value("Inconsistent shapes between bounds and `x0`.".into()));
    }
    if lb.iter().zip(ub).any(|(l, u)| l >= u) {
        return Err(LsqError::Value("Each lower bound must be strictly less than each upper bound.".into()));
    }
    if !in_bounds(x0, lb, ub) {
        return Err(LsqError::Value("Initial guess is outside of provided bounds".into()));
    }
    let x0 = make_strictly_feasible(x0, lb, ub, 1e-10);
    let mut vf = VectorFunction::new(&mut fun, &x0, lb, ub)?;
    let f0 = vf.eval(&x0)?;
    let j0 = vf.jac(&x0)?;
    if !f0.iter().all(|v| v.is_finite()) {
        return Err(LsqError::Value("Residuals are not finite in the initial point.".into()));
    }
    trf_bounds(&mut vf, &x0, f0, j0, lb, ub, opts.ftol, opts.xtol, opts.gtol, opts)
}

#[allow(clippy::too_many_arguments)]
fn trf_bounds<F: FnMut(&[f64]) -> Result<Vec<f64>, LsqError>>(
    vf: &mut VectorFunction<'_, F>, x0: &[f64], f0: Vec<f64>, j0: Mat, lb: &[f64], ub: &[f64],
    ftol: f64, xtol: f64, gtol: f64, opts: &LsqOptions,
) -> Result<LsqResult, LsqError> {
    let mut x = x0.to_vec();
    let mut f = f0;
    let mut f_true = f.clone();
    let mut nfev = 1usize;
    let mut j = j0;
    let mut njev = 1usize;
    let (m, n) = (j.rows, j.cols);
    let mut cost = 0.5 * vdot(&f, &f);
    let mut g = matvec(&j.t(), &f);
    let (mut scale, mut scale_inv) = if opts.x_scale_jac {
        compute_jac_scale(&j, None)
    } else {
        let scale = vec![1.0; n];
        let inv: Vec<f64> = scale.iter().map(|s| 1.0 / s).collect();
        (scale, inv)
    };
    let (mut v, dv) = cl_scaling_vector(&x, &g, lb, ub);
    for i in 0..n { if dv[i] != 0.0 { v[i] *= scale_inv[i]; } }
    let q: Vec<f64> = (0..n).map(|i| x0[i] * scale_inv[i] / v[i].sqrt()).collect();
    let mut delta = norm(&q);
    if delta == 0.0 { delta = 1.0; }
    let mut g_norm;
    let mut f_aug = vec![0.0; m + n];
    let max_nfev = opts.max_nfev.unwrap_or(n * 100);
    let mut alpha = 0.0;
    let mut status: Option<i32> = None;
    loop {
        let (mut v, dv) = cl_scaling_vector(&x, &g, lb, ub);
        let gv: Vec<f64> = g.iter().zip(&v).map(|(a, b)| a * b).collect();
        g_norm = norm_inf(&gv);
        if g_norm < gtol { status = Some(1); }
        if status.is_some() || nfev == max_nfev { break; }
        for i in 0..n { if dv[i] != 0.0 { v[i] *= scale_inv[i]; } }
        let d: Vec<f64> = (0..n).map(|i| v[i].sqrt() * scale[i]).collect();
        let diag_h: Vec<f64> = (0..n).map(|i| g[i] * dv[i] * scale[i]).collect();
        let g_h: Vec<f64> = (0..n).map(|i| d[i] * g[i]).collect();
        f_aug[..m].copy_from_slice(&f);
        let mut jaug = vec![0.0; (m + n) * n];
        for r in 0..m { for c in 0..n { jaug[r * n + c] = j.at(r, c) * d[c]; } }
        let j_h = Mat { data: jaug[..m * n].to_vec(), rows: m, cols: n, c_order: true };
        for k in 0..n { jaug[(m + k) * n + k] = diag_h[k].sqrt(); }
        let (u, s, vt) = svd(&Mat { data: jaug, rows: m + n, cols: n, c_order: true })?;
        let vmat = vt.t();
        let uf = matvec(&u.t(), &f_aug);
        let theta = py_max(0.995, 1.0 - g_norm);
        let mut actual_reduction = -1.0;
        let (mut x_new, mut f_new, mut cost_new) = (vec![], vec![], 0.0);
        while actual_reduction <= 0.0 && nfev < max_nfev {
            let (p_h, a) = solve_lsq_trust_region(n, m, &uf, &s, &vmat, delta, alpha);
            alpha = a;
            let p: Vec<f64> = d.iter().zip(&p_h).map(|(a, b)| a * b).collect();
            let (step, step_h, predicted) = select_step(&x, &j_h, &diag_h, &g_h, p, p_h, &d, delta, lb, ub, theta)?;
            let xs: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
            x_new = make_strictly_feasible(&xs, lb, ub, 0.0);
            f_new = vf.eval(&x_new)?;
            nfev += 1;
            let step_h_norm = norm(&step_h);
            if !f_new.iter().all(|v| v.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = 0.5 * vdot(&f_new, &f_new);
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(delta, actual_reduction, predicted, step_h_norm,
                                                       step_h_norm > 0.95 * delta);
            let step_norm = norm(&step);
            status = check_termination(actual_reduction, cost, step_norm, norm(&x), ratio, ftol, xtol);
            if status.is_some() { break; }
            alpha *= delta / delta_new;
            delta = delta_new;
        }
        if actual_reduction > 0.0 {
            x = x_new;
            f = f_new;
            f_true = f.clone();
            cost = cost_new;
            j = vf.jac(&x)?;
            njev += 1;
            g = matvec(&j.t(), &f);
            if opts.x_scale_jac {
                let (sc, inv) = compute_jac_scale(&j, Some(&scale_inv));
                scale = sc;
                scale_inv = inv;
            }
        }
    }
    let status = status.unwrap_or(0);
    let jac: Vec<f64> = (0..m * n).map(|q| j.at(q / n, q % n)).collect();
    Ok(LsqResult { x, cost, fun: f_true, status, nfev, njev, success: status > 0, jac })
}

fn update_tr_radius(delta: f64, actual: f64, predicted: f64, step_norm: f64, bound_hit: bool) -> (f64, f64) {
    let ratio = if predicted > 0.0 {
        actual / predicted
    } else if predicted == actual && actual == 0.0 {
        1.0
    } else {
        0.0
    };
    let mut delta = delta;
    if ratio < 0.25 {
        delta = 0.25 * step_norm;
    } else if ratio > 0.75 && bound_hit {
        delta *= 2.0;
    }
    (delta, ratio)
}

fn check_termination(df: f64, f: f64, dx_norm: f64, x_norm: f64, ratio: f64, ftol: f64, xtol: f64) -> Option<i32> {
    let ftol_ok = df < ftol * f && ratio > 0.25;
    let xtol_ok = dx_norm < xtol * (xtol + x_norm);
    match (ftol_ok, xtol_ok) {
        (true, true) => Some(4),
        (true, false) => Some(2),
        (false, true) => Some(3),
        _ => None,
    }
}
