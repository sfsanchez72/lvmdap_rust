//! SciPy 1.17 `scipy.interpolate.RBFInterpolator` (NumPy backend, `neighbors=None`) with the thin-plate-spline
//! kernel, as LVM-DAP 2.1.6 calls it (`dap_core.propagate_stellar_field_errors`, `dap_tools.interp2d_scattered`):
//! `RBFInterpolator(y, d, kernel='thin_plate_spline', smoothing=s)` and `interp(x)`.
//!
//! Replicated step by step:
//! - `__init__`: `y` must be 2-D, `d.shape[0] == ny`, scalar or per-point `smoothing`, `epsilon` 1.0 (scale-invariant
//!   kernel), `degree = max(min_degree, 0) = 1` unless given (degree < -1 raises; 0 warns), the monomial powers
//!   (`_monomial_powers_impl`: degree by degree, `combinations_with_replacement`) and the "At least N data points"
//!   check.
//! - `_build_system` (pythran): `shift = (max + min)/2`, `scale = (max - min)/2` with zeros replaced by 1,
//!   `yeps = y*epsilon`, `yhat = (y - shift)/scale`; the kernel block (lower triangle, mirrored)
//!   `r**2*log(r)` (0 at r == 0) with `r = sqrt(sum((a - b)**2))`; the polynomial block `prod(yhat**powers)`, its
//!   transpose, a zero corner, `smoothing` added on the diagonal; `rhs = [d; 0]`, both Fortran-ordered.
//! - `dgesv` (SciPy's LP64 OpenBLAS LAPACK) with `info > 0` -> LinAlgError "Singular matrix." (with the monomial
//!   rank text when the polynomial matrix lacks full column rank, rank as `np.linalg.matrix_rank`).
//! - `__call__`: `memory_budget = max(x.size + y.size + d.size, 1_000_000)`, chunks of
//!   `memory_budget // (nmonos + ny) + 1` rows when that is <= nx; per chunk the pythran evaluation matrix
//!   (`kernel_vector`, `polynomial_vector`) and `vec @ coeffs` issued as NumPy's matmul issues it for a C-contiguous
//!   left operand and the Fortran-ordered `dgesv` solution: `0.0 + ddot` (1x1 output), `dgemv(ColMajor, Trans)` (one row
//!   or one column), else `dgemm(RowMajor, NoTrans, Trans)`.
//! Other kernels and `neighbors` (KDTree) are refused.

use std::os::raw::{c_char, c_int};

const COL: c_int = 102;
const ROW: c_int = 101;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_ddot64_"]
    fn ddot64(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
    #[link_name = "scipy_cblas_dgemv64_"]
    fn dgemv64(layout: c_int, trans: c_int, m: i64, n: i64, alpha: f64, a: *const f64, lda: i64, x: *const f64,
               incx: i64, beta: f64, y: *mut f64, incy: i64);
    #[link_name = "scipy_cblas_dgemm64_"]
    fn dgemm64(layout: c_int, ta: c_int, tb: c_int, m: i64, n: i64, k: i64, alpha: f64, a: *const f64, lda: i64,
               b: *const f64, ldb: i64, beta: f64, c: *mut f64, ldc: i64);
    #[link_name = "scipy_dgesdd_64_"]
    fn dgesdd64(jobz: *const c_char, m: *const i64, n: *const i64, a: *mut f64, lda: *const i64, s: *mut f64,
                u: *mut f64, ldu: *const i64, vt: *mut f64, ldvt: *const i64, work: *mut f64, lwork: *const i64,
                iwork: *mut i64, info: *mut i64, jobz_len: usize);
}

#[link(name = "scipy_openblas")]
extern "C" {
    #[link_name = "scipy_dgesv_"]
    fn dgesv(n: *const c_int, nrhs: *const c_int, a: *mut f64, lda: *const c_int, ipiv: *mut c_int, b: *mut f64,
             ldb: *const c_int, info: *mut c_int);
}

#[derive(Clone, Debug, PartialEq)]
pub enum RbfError {
    /// ValueError with Python's message.
    Value(String),
    /// numpy.linalg.LinAlgError with Python's message.
    LinAlg(String),
    /// Paths outside the pinned use (other kernels, `neighbors`).
    Unsupported(String),
}

/// `_monomial_powers_impl(ndim, degree)` (row-major, `nmonos x ndim`).
pub fn monomial_powers(ndim: usize, degree: i64) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    if degree < 0 { return out; }
    for deg in 0..=degree as usize {
        // combinations_with_replacement(range(ndim), deg), lexicographic
        let mut idx = vec![0usize; deg];
        loop {
            let mut row = vec![0i64; ndim];
            for &v in &idx { row[v] += 1; }
            out.push(row);
            if deg == 0 || ndim == 0 { break; }
            // next combination with replacement
            let mut k = deg;
            let mut moved = false;
            while k > 0 {
                k -= 1;
                if idx[k] + 1 < ndim {
                    let v = idx[k] + 1;
                    for t in k..deg { idx[t] = v; }
                    moved = true;
                    break;
                }
            }
            if !moved { break; }
        }
    }
    out
}

fn tps(r: f64) -> f64 { if r == 0.0 { 0.0 } else { r * r * r.ln() } }

fn norm(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for k in 0..a.len() { let d = a[k] - b[k]; s += d * d; }
    s.sqrt()
}

fn poly(xhat: &[f64], p: &[i64]) -> f64 {
    let mut v = 1.0;
    for k in 0..xhat.len() { v *= xhat[k].powi(p[k] as i32); }
    v
}

/// `np.linalg.matrix_rank` of a C-ordered `m x n` matrix (`dgesdd` jobz='N', tol `S.max()*max(m,n)*eps`).
pub(crate) fn matrix_rank(a: &[f64], m: usize, n: usize) -> usize {
    if m == 0 || n == 0 { return 0; }
    let mut f: Vec<f64> = (0..m * n).map(|t| { let (i, j) = (t % m, t / m); a[i * n + j] }).collect();
    let k = m.min(n);
    let mut s = vec![0.0; k];
    let (mi, ni, lda, one) = (m as i64, n as i64, m as i64, 1i64);
    let mut iwork = vec![0i64; 8 * k];
    let mut info = 0i64;
    let mut q = 0.0;
    let mut dummy = [0.0f64; 1];
    let lw = -1i64;
    unsafe {
        dgesdd64(b"N".as_ptr() as *const c_char, &mi, &ni, f.as_mut_ptr(), &lda, s.as_mut_ptr(), dummy.as_mut_ptr(), &one,
                 dummy.as_mut_ptr(), &one, &mut q, &lw, iwork.as_mut_ptr(), &mut info, 1);
    }
    let lwork = (q as i64).max(1);
    let mut work = vec![0.0; lwork as usize];
    unsafe {
        dgesdd64(b"N".as_ptr() as *const c_char, &mi, &ni, f.as_mut_ptr(), &lda, s.as_mut_ptr(), dummy.as_mut_ptr(), &one,
                 dummy.as_mut_ptr(), &one, work.as_mut_ptr(), &lwork, iwork.as_mut_ptr(), &mut info, 1);
    }
    let smax = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let tol = smax * (m.max(n) as f64) * f64::EPSILON;
    s.iter().filter(|&&v| v > tol).count()
}

/// A fitted `RBFInterpolator` (thin-plate spline, global).
#[derive(Clone, Debug)]
pub struct Rbf {
    /// Data points, C-ordered `ny x ndim`.
    pub y: Vec<f64>,
    pub ny: usize,
    pub ndim: usize,
    /// Columns of `d` after `reshape(ny, -1)`.
    pub nd: usize,
    pub powers: Vec<Vec<i64>>,
    pub epsilon: f64,
    pub shift: Vec<f64>,
    pub scale: Vec<f64>,
    /// `dgesv` solution, Fortran-ordered `(ny + nmonos) x nd`.
    pub coeffs: Vec<f64>,
}

/// `smoothing`: a scalar or one value per point.
#[derive(Clone, Debug)]
pub enum Smoothing { Scalar(f64), PerPoint(Vec<f64>) }

/// NumPy `a @ x` for a C-contiguous float64 matrix `a` (`m x n`) and a contiguous vector `x`: `0.0 + ddot` for a
/// single row, else `dgemv(ColMajor, Trans, n, m)` (SciPy-OpenBLAS ILP64, the BLAS NumPy links).
pub(crate) fn matvec(a: &[f64], m: usize, n: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; m];
    if m == 0 { return out; }
    if n == 0 { return out; }
    unsafe {
        if m == 1 {
            out[0] = 0.0 + ddot64(n as i64, a.as_ptr(), 1, x.as_ptr(), 1);
        } else {
            dgemv64(COL, TRANS, n as i64, m as i64, 1.0, a.as_ptr(), n as i64, x.as_ptr(), 1, 0.0, out.as_mut_ptr(), 1);
        }
    }
    out
}

impl Rbf {
    /// `RBFInterpolator(y, d, neighbors, smoothing, kernel, epsilon, degree)`. `y` is C-ordered `ny x ndim`; `d` is
    /// C-ordered `ny x nd` (`nd = prod(d.shape[1:])`).
    pub fn new(y: &[f64], ny: usize, ndim: usize, d: &[f64], d_rows: usize, smoothing: &Smoothing, kernel: &str,
               epsilon: Option<f64>, degree: Option<i64>, neighbors: Option<usize>) -> Result<Rbf, RbfError> {
        if neighbors.is_some() { return Err(RbfError::Unsupported("RBFInterpolator neighbors (KDTree)".into())); }
        if d_rows != ny { return Err(RbfError::Value(format!("Expected the first axis of `d` to have length {ny}."))); }
        let nd = if ny == 0 { 0 } else { d.len() / ny };
        let sm: Vec<f64> = match smoothing {
            Smoothing::Scalar(v) => vec![*v; ny],
            Smoothing::PerPoint(v) => {
                if v.len() != ny { return Err(RbfError::Value(format!("Expected `smoothing` to be a scalar or have shape ({ny},)."))); }
                v.clone()
            }
        };
        let kernel = kernel.to_lowercase();
        const AVAILABLE: [&str; 8] = ["linear", "thin_plate_spline", "cubic", "quintic", "multiquadric",
                                      "inverse_multiquadric", "inverse_quadratic", "gaussian"];
        if !AVAILABLE.contains(&kernel.as_str()) {
            return Err(RbfError::Value(format!("`kernel` must be one of {{{}}}.",
                AVAILABLE.iter().map(|k| format!("'{k}'")).collect::<Vec<_>>().join(", "))));
        }
        if kernel != "thin_plate_spline" { return Err(RbfError::Unsupported(format!("RBFInterpolator kernel '{kernel}'"))); }
        let epsilon = epsilon.unwrap_or(1.0);
        let min_degree = 1i64;
        let degree = match degree {
            None => min_degree.max(0),
            Some(g) if g < -1 => return Err(RbfError::Value("`degree` must be at least -1.".into())),
            Some(g) => g,
        };
        let powers = monomial_powers(ndim, degree);
        let r = powers.len();
        if r > ny {
            return Err(RbfError::Value(format!(
                "At least {r} data points are required when `degree` is {degree} and the number of dimensions is {ndim}.")));
        }
        // _build_system
        let n = ny + r;
        let mut shift = vec![0.0; ndim];
        let mut scale = vec![0.0; ndim];
        for k in 0..ndim {
            let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
            for i in 0..ny {
                let v = y[i * ndim + k];
                // np.min/np.max propagate NaN
                if v.is_nan() || mn.is_nan() { mn = f64::NAN; } else if v < mn { mn = v; }
                if v.is_nan() || mx.is_nan() { mx = f64::NAN; } else if v > mx { mx = v; }
            }
            shift[k] = (mx + mn) / 2.0;
            scale[k] = (mx - mn) / 2.0;
            if scale[k] == 0.0 { scale[k] = 1.0; }
        }
        let yeps: Vec<f64> = y.iter().map(|v| v * epsilon).collect();
        let yhat: Vec<f64> = (0..ny * ndim).map(|t| (y[t] - shift[t % ndim]) / scale[t % ndim]).collect();
        let mut lhs = vec![0.0; n * n]; // Fortran: (i, j) at i + j*n
        for i in 0..ny {
            for j in 0..=i {
                let v = tps(norm(&yeps[i * ndim..(i + 1) * ndim], &yeps[j * ndim..(j + 1) * ndim]));
                lhs[i + j * n] = v;
                lhs[j + i * n] = v;
            }
        }
        for i in 0..ny {
            for (jj, p) in powers.iter().enumerate() {
                let v = poly(&yhat[i * ndim..(i + 1) * ndim], p);
                lhs[i + (ny + jj) * n] = v;
                lhs[(ny + jj) + i * n] = v;
            }
        }
        for i in 0..ny { lhs[i + i * n] += sm[i]; }
        let mut rhs = vec![0.0; n * nd]; // Fortran (n x nd)
        for i in 0..ny { for c in 0..nd { rhs[i + c * n] = d[i * nd + c]; } }
        let pmat: Vec<f64> = (0..ny * r).map(|t| { let (i, jj) = (t / r, t % r); lhs[i + (ny + jj) * n] }).collect();
        let (ni, nrhs) = (n as c_int, nd as c_int);
        let ld = (n.max(1)) as c_int;
        let mut ipiv = vec![0 as c_int; n];
        let mut info: c_int = 0;
        if n > 0 && nd > 0 {
            unsafe { dgesv(&ni, &nrhs, lhs.as_mut_ptr(), &ld, ipiv.as_mut_ptr(), rhs.as_mut_ptr(), &ld, &mut info) };
        } else if n > 0 {
            // dgesv with nrhs = 0 still factorises the matrix
            let mut b = vec![0.0; n];
            let zero: c_int = 0;
            unsafe { dgesv(&ni, &zero, lhs.as_mut_ptr(), &ld, ipiv.as_mut_ptr(), b.as_mut_ptr(), &ld, &mut info) };
        }
        if info < 0 { return Err(RbfError::Value(format!("The {}-th argument had an illegal value.", -info))); }
        if info > 0 {
            let mut msg = "Singular matrix.".to_string();
            if r > 0 {
                let rank = matrix_rank(&pmat, ny, r);
                if rank < r {
                    msg = format!("Singular matrix. The matrix of monomials evaluated at the data point coordinates does not have full column rank ({rank}/{r}).");
                }
            }
            return Err(RbfError::LinAlg(msg));
        }
        Ok(Rbf { y: y.to_vec(), ny, ndim, nd, powers, epsilon, shift, scale, coeffs: rhs })
    }

    /// `_build_evaluation_coefficients` for C-ordered `x` (`nx x ndim`): C-ordered `nx x (ny + nmonos)`.
    fn evaluation(&self, x: &[f64], nx: usize) -> Vec<f64> {
        let (ny, nd_, r) = (self.ny, self.ndim, self.powers.len());
        let k = ny + r;
        let yeps: Vec<f64> = self.y.iter().map(|v| v * self.epsilon).collect();
        let mut vec = vec![0.0; nx * k];
        for i in 0..nx {
            let xi = &x[i * nd_..(i + 1) * nd_];
            let xeps: Vec<f64> = xi.iter().map(|v| v * self.epsilon).collect();
            let xhat: Vec<f64> = (0..nd_).map(|c| (xi[c] - self.shift[c]) / self.scale[c]).collect();
            for j in 0..ny { vec[i * k + j] = tps(norm(&xeps, &yeps[j * nd_..(j + 1) * nd_])); }
            for (jj, p) in self.powers.iter().enumerate() { vec[i * k + ny + jj] = poly(&xhat, p); }
        }
        vec
    }

    /// `vec @ coeffs` as NumPy's matmul issues it (C-contiguous `vec`, Fortran `coeffs`): C-ordered `q x nd`.
    fn matmul(&self, vec: &[f64], q: usize) -> Vec<f64> {
        let k = self.ny + self.powers.len();
        let s = self.nd;
        let mut out = vec![0.0; q * s];
        if q == 0 || s == 0 { return out; }
        let (qi, si, ki) = (q as i64, s as i64, k as i64);
        unsafe {
            if q == 1 && s == 1 {
                out[0] = 0.0 + ddot64(ki, vec.as_ptr(), 1, self.coeffs.as_ptr(), 1);
            } else if q == 1 {
                dgemv64(COL, TRANS, ki, si, 1.0, self.coeffs.as_ptr(), ki, vec.as_ptr(), 1, 0.0, out.as_mut_ptr(), 1);
            } else if s == 1 {
                dgemv64(COL, TRANS, ki, qi, 1.0, vec.as_ptr(), ki, self.coeffs.as_ptr(), 1, 0.0, out.as_mut_ptr(), 1);
            } else {
                dgemm64(ROW, NO_TRANS, TRANS, qi, si, ki, 1.0, vec.as_ptr(), ki, self.coeffs.as_ptr(), ki, 0.0,
                        out.as_mut_ptr(), si);
            }
        }
        out
    }

    /// `interp(x)` for C-ordered `x` (`nx x ndim`): C-ordered `nx x nd`.
    pub fn call(&self, x: &[f64], nx: usize, ndim: usize) -> Result<Vec<f64>, RbfError> {
        if ndim != self.ndim {
            return Err(RbfError::Value(format!("Expected the second axis of `x` to have length {}.", self.ndim)));
        }
        let budget = (nx * ndim + self.ny * self.ndim + self.ny * self.nd).max(1_000_000);
        let chunksize = budget / (self.powers.len() + self.ny) + 1;
        if chunksize <= nx {
            let mut out = Vec::with_capacity(nx * self.nd);
            let mut i = 0;
            while i < nx {
                let e = (i + chunksize).min(nx);
                let v = self.evaluation(&x[i * ndim..e * ndim], e - i);
                out.extend(self.matmul(&v, e - i));
                i += chunksize;
            }
            Ok(out)
        } else {
            let v = self.evaluation(x, nx);
            Ok(self.matmul(&v, nx))
        }
    }
}
