//! `lvmdap.stellar_grid` (LVM-DAP 2.1.6) building blocks: `_spline_basis`, `_shape_chi2` and `_quadratic_2d`.
//!
//! Every NumPy/SciPy linear-algebra call is issued as NumPy 2.3 and SciPy 1.17 issue it, against the same OpenBLAS
//! builds, so results agree bit for bit with single-threaded OpenBLAS:
//! - `matmul`: `0.0 + cblas_ddot` for vector @ vector (`DOUBLE_dot`), `cblas_dgemv(RowMajor, Trans, ...)` for
//!   vector @ C-contiguous matrix, `cblas_dgemm(RowMajor, NoTrans, NoTrans, ...)` for matrix @ matrix;
//! - `scipy.linalg.solveh_banded(lower=True)` with four bands: SciPy's LAPACK `dpbsv` (LP64 `libscipy_openblas`);
//! - `np.linalg.lstsq(rcond=None)`: `dgelsd` (`synthesis::np_lstsq`), `np.linalg.det`: `dgetrf`, then
//!   `sign * exp((0.0 + log|u00|) + log|u11|)` as `_umath_linalg.det` does; `np.linalg.solve`: `dgesv`;
//! - `BSpline.design_matrix(x, t, 3).toarray()`: SciPy's `_dierckx.data_matrix` (`_find_interval`, `_deBoor_D`).
use crate::local_candidates::_knots::_knots;
use crate::smoothing_spline::{de_boor, find_interval};
use std::os::raw::c_int;

const DEGREE: usize = 3;
const ROW: c_int = 101;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;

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
    #[link_name = "scipy_dgetrf_64_"]
    fn dgetrf(m: *const i64, n: *const i64, a: *mut f64, lda: *const i64, ipiv: *mut i64, info: *mut i64);
    #[link_name = "scipy_dgesv_64_"]
    fn dgesv(n: *const i64, nrhs: *const i64, a: *mut f64, lda: *const i64, ipiv: *mut i64, b: *mut f64, ldb: *const i64,
             info: *mut i64);
}

#[link(name = "scipy_openblas")]
extern "C" {
    #[link_name = "scipy_dpbsv_"]
    fn dpbsv(uplo: *const u8, n: *const c_int, kd: *const c_int, nrhs: *const c_int, ab: *mut f64, ldab: *const c_int,
             b: *mut f64, ldb: *const c_int, info: *mut c_int);
}

#[derive(Debug, Clone, PartialEq)]
pub enum GridError {
    /// Python ValueError (non-finite input to `solveh_banded`, out-of-bounds design points).
    Value(String),
    /// numpy/scipy LinAlgError.
    LinAlg(String),
}

/// NumPy `DOUBLE_dot` (vector @ vector in `matmul`): `0.0 + cblas_ddot`.
pub fn mm_dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    // SAFETY: both slices hold n contiguous values.
    0.0 + unsafe { ddot(x.len() as i64, x.as_ptr(), 1, y.as_ptr(), 1) }
}

/// `v @ A` for a C-contiguous (k, n) matrix A with n >= 2 (NumPy `matmul` vector-matrix branch); n == 1 is the
/// scalar-output `DOUBLE_dot` branch.
pub fn mm_vec_mat(v: &[f64], a: &[f64], k: usize, n: usize) -> Vec<f64> {
    assert_eq!(v.len(), k);
    assert_eq!(a.len(), k * n);
    if n == 1 {
        return vec![mm_dot(v, a)];
    }
    let mut y = vec![0.0; n];
    // SAFETY: A is k x n row-major with lda = n; x has k values and y has n.
    unsafe { gemv(ROW, TRANS, k as i64, n as i64, 1.0, a.as_ptr(), n as i64, v.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1) };
    y
}

/// `A @ B` for C-contiguous A (m, k) and B (k, n), m >= 2, n >= 2 (NumPy `matmul` matrix-matrix branch).
fn mm_mat_mat(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    // SAFETY: row-major A (lda = k), B (ldb = n), C (ldc = n) with the stated shapes.
    unsafe {
        gemm(ROW, NO_TRANS, NO_TRANS, m as i64, n as i64, k as i64, 1.0, a.as_ptr(), k as i64, b.as_ptr(), n as i64, 0.0,
             c.as_mut_ptr(), n as i64)
    };
    c
}

/// `_spline_basis(x, dw)`: the dense cubic B-spline design matrix, row-major (len(x), n_basis), and n_basis.
pub fn spline_basis(x: &[f64], dw: f64) -> Result<(Vec<f64>, usize), GridError> {
    let t = _knots(x, dw);
    let k = DEGREE;
    if t.windows(2).any(|p| p[1] < p[0]) {
        return Err(GridError::Value("Expect t to be a 1-D sorted array_like".into()));
    }
    let nt = t.len();
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in x {
        // Python min()/max() keep the first of incomparable values; only finite x reach this point in the pipeline
        if v < xmin { xmin = v; }
        if v > xmax { xmax = v; }
    }
    if xmin < t[k] || xmax > t[nt - k - 1] {
        return Err(GridError::Value("Out of bounds w/ x".into()));
    }
    let nb = nt - k - 1;
    let mut out = vec![0.0; x.len() * nb];
    for (r, &xv) in x.iter().enumerate() {
        let l = find_interval(&t, k, xv, false).ok_or_else(|| GridError::Value(format!("Out of bounds with x = {xv}")))?;
        let h = de_boor(&t, xv, k, l);
        for (a, hv) in h.iter().enumerate() {
            out[r * nb + l - k + a] = 1.0 * hv;
        }
    }
    Ok((out, nb))
}

/// `products = [basis[:, :n_basis - d] * basis[:, d:] for d in range(_DEGREE + 1)]` (each C-contiguous).
pub fn band_products(basis: &[f64], npix: usize, nb: usize) -> Vec<Vec<f64>> {
    (0..=DEGREE).map(|d| {
        let w = nb - d;
        let mut p = Vec::with_capacity(npix * w);
        for r in 0..npix {
            for c in 0..w {
                p.push(basis[r * nb + c] * basis[r * nb + c + d]);
            }
        }
        p
    }).collect()
}

/// NumPy `ndarray.max()` of a float64 row: NaN propagates (the first NaN is returned).
fn np_max(v: &[f64]) -> f64 {
    let mut m = v[0];
    if m.is_nan() { return m; }
    for &x in &v[1..] {
        if x.is_nan() { return x; }
        if x > m { m = x; }
    }
    m
}

/// `scipy.linalg.solveh_banded(band, rhs, lower=True)` for a (4, n) lower band.
fn solveh_banded_lower4(band: &[f64], rhs: &[f64], n: usize) -> Result<Vec<f64>, GridError> {
    if band.iter().chain(rhs).any(|v| !v.is_finite()) {
        return Err(GridError::Value("array must not contain infs or NaNs".into()));
    }
    // Fortran layout of the (4, n) C array: ab[d + 4*j] = band[d][j]
    let mut ab = vec![0.0; 4 * n];
    for d in 0..4 {
        for j in 0..n {
            ab[d + 4 * j] = band[d * n + j];
        }
    }
    let mut b = rhs.to_vec();
    let (ni, kd, nrhs, ldab, ldb) = (n as c_int, 3 as c_int, 1 as c_int, 4 as c_int, (n as c_int).max(1));
    let mut info: c_int = 0;
    // SAFETY: ab is 4 x n column-major (ldab 4), b holds n values.
    unsafe { dpbsv(b"L".as_ptr(), &ni, &kd, &nrhs, ab.as_mut_ptr(), &ldab, b.as_mut_ptr(), &ldb, &mut info) };
    if info > 0 {
        return Err(GridError::LinAlg(format!("{info}th leading minor not positive definite")));
    }
    if info < 0 {
        return Err(GridError::Value(format!("illegal value in {}th argument of internal pbsv", -info)));
    }
    Ok(b)
}

/// `_shape_chi2(models, flux, error, basis, products)`: models row-major (n_models, n_pix), basis (n_pix, n_basis).
pub fn shape_chi2(models: &[f64], n_models: usize, flux: &[f64], error: &[f64], basis: &[f64], nb: usize,
                  products: &[Vec<f64>]) -> Result<Vec<f64>, GridError> { let _prof = crate::prof::scope("stellar_grid::shape_chi2");
    let npix = flux.len();
    assert_eq!(models.len(), n_models * npix);
    let w: Vec<f64> = models.chunks(npix).flat_map(|row| row.iter().zip(error).map(|(m, e)| m / e)).collect();
    let w2: Vec<f64> = w.iter().map(|x| x * x).collect();
    let b: Vec<f64> = flux.iter().zip(error).map(|(f, e)| f / e).collect();
    let wb: Vec<f64> = w.chunks(npix).flat_map(|row| row.iter().zip(&b).map(|(x, y)| x * y)).collect();
    // (w * b[None, :]) @ basis
    let rhs = if n_models == 1 { mm_vec_mat(&wb, basis, npix, nb) } else { mm_mat_mat(&wb, basis, n_models, npix, nb) };
    let bb = mm_dot(&b, &b);
    let mut chi2 = Vec::with_capacity(n_models);
    for i in 0..n_models {
        let mut band = vec![0.0; (DEGREE + 1) * nb];
        let w2i = &w2[i * npix..(i + 1) * npix];
        for (d, product) in products.iter().enumerate() {
            let v = mm_vec_mat(w2i, product, npix, nb - d);
            band[d * nb..d * nb + nb - d].copy_from_slice(&v);
        }
        let m = np_max(&band[..nb]);
        // Python max(float(m), 1e-300): the first argument wins unless 1e-300 > m (so NaN is kept)
        let ridge = 1e-10 * if 1e-300 > m { 1e-300 } else { m };
        for v in band[..nb].iter_mut() {
            *v += ridge;
        }
        let rhs_i = &rhs[i * nb..(i + 1) * nb];
        let coefficients = solveh_banded_lower4(&band, rhs_i, nb)?;
        chi2.push(bb - mm_dot(&coefficients, rhs_i));
    }
    Ok(chi2)
}

/// Python slice `start:stop` (step 1) of a length-n axis, as index range.
fn py_slice(start: i64, stop: i64, n: usize) -> std::ops::Range<usize> {
    let n = n as i64;
    let fix = |v: i64| if v < 0 { (v + n).max(0) } else { v.min(n) };
    let (a, b) = (fix(start), fix(stop));
    if b > a { a as usize..b as usize } else { 0..0 }
}

/// `np.linalg.det` of a 2x2 matrix (row-major input), as `_umath_linalg.det`.
fn np_det2(h: &[f64; 4]) -> f64 {
    // linearize to Fortran order
    let mut a = [h[0], h[2], h[1], h[3]];
    let (m, lda) = (2i64, 2i64);
    let mut ipiv = [0i64; 2];
    let mut info = 0i64;
    // SAFETY: a is 2 x 2 column-major, ipiv has 2 entries.
    unsafe { dgetrf(&m, &m, a.as_mut_ptr(), &lda, ipiv.as_mut_ptr(), &mut info) };
    let (sign, logdet) = if info == 0 {
        let change = (0..2).filter(|&i| ipiv[i] != i as i64 + 1).count();
        let mut s = if change % 2 == 1 { -1.0 } else { 1.0 };
        let mut acc = 0.0f64;
        for i in 0..2 {
            let mut e = a[i * 3];
            if e < 0.0 {
                s = -s;
                e = -e;
            }
            acc += e.ln();
        }
        (s, acc)
    } else {
        (0.0, f64::NEG_INFINITY)
    };
    sign * logdet.exp()
}

/// `np.linalg.solve(A, b)` for a 2x2 A (row-major) and a length-2 b.
fn np_solve2(h: &[f64; 4], rhs: [f64; 2]) -> Result<[f64; 2], GridError> {
    let mut a = [h[0], h[2], h[1], h[3]];
    let mut b = rhs;
    let (n, nrhs, lda) = (2i64, 1i64, 2i64);
    let mut ipiv = [0i64; 2];
    let mut info = 0i64;
    // SAFETY: a is 2 x 2 column-major, b holds 2 values.
    unsafe { dgesv(&n, &nrhs, a.as_mut_ptr(), &lda, ipiv.as_mut_ptr(), b.as_mut_ptr(), &lda, &mut info) };
    if info > 0 {
        return Err(GridError::LinAlg("Singular matrix".into()));
    }
    Ok(b)
}

/// `_quadratic_2d(chi, i, j, hz, hs)` on a row-major chi (n_sigma, n_z): `Ok(None)` where the reference returns None,
/// otherwise (dz, ds, hessian row-major).
pub fn quadratic_2d(chi: &[f64], ns: usize, nz: usize, i: i64, j: i64, hz: f64, hs: f64)
                    -> Result<Option<(f64, f64, [f64; 4])>, GridError> {
    assert_eq!(chi.len(), ns * nz);
    let rows = py_slice(i - 1, i + 2, ns);
    let cols = py_slice(j - 1, j + 2, nz);
    let values: Vec<f64> = rows.flat_map(|r| cols.clone().map(move |c| chi[r * nz + c])).collect();
    if !values.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }
    if values.len() != 9 {
        return Err(GridError::LinAlg("Incompatible dimensions".into()));
    }
    let mut design = Vec::with_capacity(54);
    for a in -1i64..=1 {
        for b in -1i64..=1 {
            let (s, z) = (a as f64 * hs, b as f64 * hz);
            design.extend([1.0, z, s, z * z, z * s, s * s]);
        }
    }
    let rcond = f64::EPSILON * 9.0;
    let (coef, _rank) = crate::synthesis::np_lstsq(&design, 9, 6, &values, rcond)
        .ok_or_else(|| GridError::LinAlg("SVD did not converge in Linear Least Squares".into()))?;
    let (bz, bs, czz, czs, css) = (coef[1], coef[2], coef[3], coef[4], coef[5]);
    let hessian = [2.0 * czz, czs, czs, 2.0 * css];
    if !(hessian[0] > 0.0 && np_det2(&hessian) > 0.0) {
        return Ok(None);
    }
    let [dz, ds] = np_solve2(&hessian, [-bz, -bs])?;
    if dz.abs() > hz || ds.abs() > hs {
        return Ok(None);
    }
    Ok(Some((dz, ds, hessian)))
}

pub const DETECT_NSIGMA: f64 = 5.0;
pub const DETECT_WIDTH: f64 = 21.0;
pub const SIGMA_INT_KMS: f64 = 30.0;
const C_KMS: f64 = 299792.458;
const SIGMA_REFERENCE: f64 = 3975.0;

/// The result dictionary of `fit_stellar_kinematics_grid` (`pass1` is set by the two-pass variant).
#[derive(Clone, Debug)]
pub struct GridResult {
    pub z: f64,
    pub e_z: f64,
    pub z_at_edge: bool,
    pub sigma: f64,
    pub e_sigma: f64,
    pub sigma_at_edge: bool,
    pub chi2: f64,
    pub n_pixels: i64,
    pub av: f64,
    /// (z_grid.size, s_grid.size)
    pub n_grid: (i64, i64),
    pub lines_masked: Vec<f64>,
    pub pass1: Option<Box<GridResult>>,
}

/// `np.linspace(start, stop, num)` (endpoint=True, float64).
pub fn np_linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 { return vec![]; }
    let div = (num - 1) as f64;
    let delta = stop - start;
    let step = delta / div;
    let mut y: Vec<f64> = (0..num).map(|i| {
        if step == 0.0 { (i as f64 / div) * delta + start } else { i as f64 * step + start }
    }).collect();
    if num > 1 { y[num - 1] = stop; }
    y
}

/// `np.nanmedian` of a 1-D float64 array (`_nanmedian1d`): `np.median` of the non-NaN values, or the last element
/// when every value is NaN.
fn nanmedian_1d(a: &[f64]) -> f64 {
    let v: Vec<f64> = a.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() { return *a.last().unwrap_or(&f64::NAN); }
    crate::npcompat::np_median(&v)
}

/// Python `round(x, 2)` for a float: correctly rounded decimal (ties to even on the exact binary value), re-parsed.
fn py_round2(x: f64) -> f64 {
    if !x.is_finite() { return x; }
    format!("{x:.2}").parse().unwrap()
}

/// NumPy `np.nanargmin` of a flat array (ValueError on an all-NaN slice).
fn nanargmin(a: &[f64]) -> Result<usize, String> {
    let mut best: Option<usize> = None;
    for (k, &v) in a.iter().enumerate() {
        let v = if v.is_nan() { f64::INFINITY } else { v };
        match best {
            None => best = Some(k),
            Some(b) => {
                let bv = if a[b].is_nan() { f64::INFINITY } else { a[b] };
                if v < bv { best = Some(k); }
            }
        }
    }
    if a.iter().all(|v| v.is_nan()) { return Err("ValueError: All-NaN slice encountered".into()); }
    best.ok_or_else(|| "ValueError: attempt to get argmin of an empty sequence".into())
}

/// `np.linalg.inv` of a 2x2 matrix (row-major in and out): `dgesv` with an identity right-hand side.
fn np_inv2(h: &[f64; 4]) -> Result<[f64; 4], String> {
    let mut a = [h[0], h[2], h[1], h[3]];
    let mut b = [1.0, 0.0, 0.0, 1.0];
    let (n, lda) = (2i64, 2i64);
    let mut ipiv = [0i64; 2];
    let mut info = 0i64;
    // SAFETY: 2 x 2 column-major A and B.
    unsafe { dgesv(&n, &n, a.as_mut_ptr(), &lda, ipiv.as_mut_ptr(), b.as_mut_ptr(), &lda, &mut info) };
    if info > 0 { return Err("LinAlgError: Singular matrix".into()); }
    Ok([b[0], b[2], b[1], b[3]])
}

/// `np.maximum(x, 0)` for one float64 (scalar loop: `(x >= 0 || isnan(x)) ? x : 0`).
fn np_maximum0(x: f64) -> f64 {
    if x >= 0.0 || x.is_nan() { x } else { 0.0 }
}

struct Prepared<'a> {
    wl: &'a [f64],
    flux: &'a [f64],
    eflux: &'a [f64],
    tw: Vec<f64>,
    tf: Vec<f64>,
    dtw: f64,
    z_grid: Vec<f64>,
    s_grid: Vec<f64>,
    dw: f64,
    av: f64,
}

impl Prepared<'_> {
    fn broadened(&self, sigma: f64) -> Result<Vec<f64>, String> {
        let pixels = sigma * SIGMA_REFERENCE / C_KMS / self.dtw;
        if pixels > 0.0 {
            crate::ndimage_gauss::gaussian_filter1d(&self.tf, pixels, crate::ndimage_gauss::Mode::Nearest, 0.0, 4.0)
        } else {
            Ok(self.tf.clone())
        }
    }

    fn grid_pass(&self, use_: &[bool]) -> Result<GridResult, String> {
        let nuse = use_.iter().filter(|&&u| u).count();
        if nuse < 20 { return Err("ValueError: fewer than 20 usable pixels in the grid window".into()); }
        let pick = |v: &[f64]| -> Vec<f64> { v.iter().zip(use_).filter(|p| *p.1).map(|p| *p.0).collect() };
        let (x, f, e) = (pick(self.wl), pick(self.flux), pick(self.eflux));
        let npix = x.len();
        let (basis, nb) = spline_basis(&x, self.dw).map_err(|e| format!("{e:?}"))?;
        let products = band_products(&basis, npix, nb);
        let (ns, nz) = (self.s_grid.len(), self.z_grid.len());
        let mut chi = vec![0.0; ns * nz];
        for (i, &sigma) in self.s_grid.iter().enumerate() {
            let b = self.broadened(sigma)?;
            let mut models = Vec::with_capacity(nz * npix);
            for &z in &self.z_grid {
                let zf = 1.0 + z;
                let xs: Vec<f64> = x.iter().map(|v| v / zf).collect();
                models.extend(crate::npcompat::np_interp(&xs, &self.tw, &b));
            }
            let row = shape_chi2(&models, nz, &f, &e, &basis, nb, &products).map_err(|e| format!("{e:?}"))?;
            chi[i * nz..(i + 1) * nz].copy_from_slice(&row);
        }
        let n_dof = (nuse as i64 - nb as i64 - 2).max(1);
        let chi_red: Vec<f64> = chi.iter().map(|c| c / n_dof as f64).collect();
        let flat = nanargmin(&chi_red)?;
        let (i, j) = (flat / nz, flat % nz);
        let chi_min = chi_red[flat];
        let mut z_edge = nz > 1 && (j == 0 || j == nz - 1);
        let mut s_edge = ns > 1 && (i == 0 || i == ns - 1);
        let (mut z_best, mut s_best) = (self.z_grid[j], self.s_grid[i]);
        let (mut e_z, mut e_s) = (f64::NAN, f64::NAN);
        let hz = if nz > 1 { self.z_grid[1] - self.z_grid[0] } else { 0.0 };
        let hs = if ns > 1 { self.s_grid[1] - self.s_grid[0] } else { 0.0 };
        let refined = if !(z_edge || s_edge) && nz > 2 && ns > 2 {
            quadratic_2d(&chi_red, ns, nz, i as i64, j as i64, hz, hs).map_err(|e| format!("{e:?}"))?
        } else {
            None
        };
        if let Some((dz, ds, hessian)) = refined {
            z_best += dz;
            s_best += ds;
            let nd = n_dof as f64;
            let inv = np_inv2(&[hessian[0] * nd, hessian[1] * nd, hessian[2] * nd, hessian[3] * nd])?;
            let (c00, c11) = (2.0 * inv[0] * chi_min, 2.0 * inv[3] * chi_min);
            e_z = np_maximum0(c00).sqrt();
            e_s = np_maximum0(c11).sqrt();
        } else {
            if nz > 1 {
                let (b, er, ed) = crate::local_candidates::_parabola::_parabola(&self.z_grid, &chi_red[i * nz..(i + 1) * nz], n_dof as f64);
                z_best = b; e_z = er; z_edge = ed != 0;
            }
            if ns > 1 {
                let col: Vec<f64> = (0..ns).map(|r| chi_red[r * nz + j]).collect();
                let (b, er, ed) = crate::local_candidates::_parabola::_parabola(&self.s_grid, &col, n_dof as f64);
                s_best = b; e_s = er; s_edge = ed != 0;
            }
        }
        // float(max(s_best, 0.))
        let s_best = if 0.0 > s_best { 0.0 } else { s_best };
        Ok(GridResult { z: z_best, e_z, z_at_edge: z_edge, sigma: s_best, e_sigma: e_s, sigma_at_edge: s_edge, chi2: chi_min,
                        n_pixels: nuse as i64, av: self.av, n_grid: (nz as i64, ns as i64), lines_masked: vec![], pass1: None })
    }
}

/// `fit_stellar_kinematics_grid(wl, flux, eflux, lsf, bad, template=, w_range_nl=, z0=, z_range=, sigma_range=, av=,
/// step_kms=, dw=, refine_bad=, detect_nsigma=)`. Python exceptions are returned as `Err("<Class>: <message>")`.
#[allow(clippy::too_many_arguments)]
pub fn fit_stellar_kinematics_grid(wl: &[f64], flux: &[f64], eflux: &[f64], lsf: &[f64], bad: &[bool],
                                   template: Option<(&[f64], &[f64])>, w_range_nl: (f64, f64), z0: f64,
                                   z_range: (f64, f64), sigma_range: (f64, f64), av: f64, step_kms: f64, dw: f64,
                                   refine_bad: Option<&[bool]>, detect_nsigma: f64) -> Result<GridResult, String> { let _prof = crate::prof::scope("stellar_grid::fit_stellar_kinematics_grid");
    let (ttw, ttf) = template.ok_or("ValueError: no template")?;
    let n = wl.len();
    let bad: Vec<bool> = (0..n).map(|k| bad[k] || !flux[k].is_finite() || !eflux[k].is_finite() || !(eflux[k] > 0.0)).collect();
    let (w0, w1) = w_range_nl;
    let window = (w0 * (1.0 + z0), w1 * (1.0 + z0));
    let in_window: Vec<bool> = wl.iter().map(|&w| w >= window.0 && w <= window.1).collect();
    let ok: Vec<bool> = (0..n).map(|k| in_window[k] && !bad[k]).collect();
    if ok.iter().filter(|&&v| v).count() < 20 { return Err("ValueError: fewer than 20 usable pixels in the grid window".into()); }
    let lsf_sel: Vec<f64> = (0..n).map(|k| if ok[k] && lsf[k] > 0.0 { lsf[k] } else { f64::NAN }).collect();
    let lsf_obs = nanmedian_1d(&lsf_sel);
    if !(lsf_obs.is_finite() && lsf_obs > 0.0) { return Err("ValueError: no valid LSF in the grid window".into()); }

    let (z_lo, z_hi) = z_range;
    let (s_lo, s_hi) = sigma_range;
    let dz = z_hi - z0;
    let ext = 1.0 + if 0.0 > dz { 0.0 } else { dz };
    let keep: Vec<usize> = (0..ttw.len())
        .filter(|&k| ttw[k] > w0 / ext - 60.0 && ttw[k] < w1 * ext + 60.0 && ttf[k].is_finite()).collect();
    let tw: Vec<f64> = keep.iter().map(|&k| ttw[k]).collect();
    let tf: Vec<f64> = keep.iter().map(|&k| ttf[k]).collect();
    if tw.len() < 20 { return Err("ValueError: template does not cover the grid window".into()); }
    let diffs: Vec<f64> = tw.windows(2).map(|p| p[1] - p[0]).collect();
    let dtw = crate::npcompat::np_median(&diffs);
    let uniform = crate::decompose::np_arange(tw[0], tw[tw.len() - 1], dtw);
    let tf = crate::npcompat::np_interp(&uniform, &tw, &tf);
    let tw = uniform;
    let tf = crate::pyfit3d_stats::spec_apply_dust(&tw, &tf, av, None, None)?;
    let absf: Vec<f64> = tf.iter().map(|v| v.abs()).collect();
    let norm = nanmedian_1d(&absf);
    let tf: Vec<f64> = tf.iter().map(|v| v / norm).collect();

    let count = |span: f64, step: f64| -> usize { (3i64).max((span / step).round_ties_even() as i64 + 1) as usize };
    let z_grid = if z_hi > z_lo { np_linspace(z_lo, z_hi, count((z_hi - z_lo) * C_KMS, step_kms)) } else { vec![z_lo] };
    let s_grid = if s_hi > s_lo { np_linspace(s_lo, s_hi, count(s_hi - s_lo, step_kms)) } else { vec![s_lo] };
    let prep = Prepared { wl, flux, eflux, tw, tf, dtw, z_grid, s_grid, dw, av };

    let mut result = prep.grid_pass(&ok)?;
    let Some(refine_bad) = refine_bad else { return Ok(result) };

    let base: Vec<bool> = (0..n).map(|k| refine_bad[k] || !flux[k].is_finite() || !eflux[k].is_finite() || !(eflux[k] > 0.0)).collect();
    let clean: Vec<bool> = (0..n).map(|k| in_window[k] && !base[k]).collect();
    let iw: Vec<usize> = (0..n).filter(|&k| in_window[k]).collect();
    let mut template_obs = vec![f64::NAN; n];
    let zf = 1.0 + result.z;
    let xs: Vec<f64> = iw.iter().map(|&k| wl[k] / zf).collect();
    let tb = prep.broadened(result.sigma)?;
    for (q, v) in crate::npcompat::np_interp(&xs, &prep.tw, &tb).into_iter().enumerate() { template_obs[iw[q]] = v; }
    let wiw: Vec<f64> = iw.iter().map(|&k| wl[k]).collect();
    let mfs = |spec: Vec<f64>| crate::legendre::median_fit_spectrum(&wiw, &spec, dw, "spline", 11, 3, 0.0, 1);
    let mut c_obs = vec![f64::NAN; n];
    let mut c_mod = vec![f64::NAN; n];
    for (q, v) in mfs(iw.iter().map(|&k| if clean[k] { flux[k] } else { f64::NAN }).collect())?.into_iter().enumerate() { c_obs[iw[q]] = v; }
    for (q, v) in mfs(iw.iter().map(|&k| if clean[k] { template_obs[k] } else { f64::NAN }).collect())?.into_iter().enumerate() { c_mod[iw[q]] = v; }
    let residual: Vec<f64> = (0..n).map(|k| flux[k] - template_obs[k] * c_obs[k] / c_mod[k]).collect();
    let usable: Vec<bool> = (0..n).map(|k| clean[k] && residual[k].is_finite() && c_mod[k] > 0.0).collect();
    let mut local = vec![f64::NAN; n];
    let uidx: Vec<usize> = (0..n).filter(|&k| usable[k]).collect();
    let wu: Vec<f64> = uidx.iter().map(|&k| wl[k]).collect();
    let ru: Vec<f64> = uidx.iter().map(|&k| residual[k]).collect();
    // np.searchsorted(side='left'): first index with wu[i] >= v (NaN sorts last)
    let ss = |v: f64| wu.partition_point(|&w| w < v || (v.is_nan() && !w.is_nan()));
    for &k in &uidx {
        let (a, b) = (ss(wl[k] - DETECT_WIDTH / 2.0), ss(wl[k] + DETECT_WIDTH / 2.0));
        if b >= a + 5 {
            let near = &ru[a..b];
            let med = crate::npcompat::np_median(near);
            let dev: Vec<f64> = near.iter().map(|v| (v - med).abs()).collect();
            local[k] = 1.4826 * crate::npcompat::np_median(&dev);
        }
    }
    let high: Vec<bool> = (0..n).map(|k| usable[k] && local[k].is_finite() && local[k] > 0.0 && residual[k] > detect_nsigma * local[k]).collect();
    let mut edges = Vec::new();
    let mut prev = false;
    for k in 0..=n {
        let cur = if k < n { high[k] } else { false };
        if cur != prev { edges.push(k); }
        prev = cur;
    }
    let mut detected = vec![false; n];
    let mut found = Vec::new();
    for pair in edges.chunks(2) {
        let (a, b) = (pair[0], pair[1]);
        if b - a < 2 { continue; }
        let mut peak = a;
        for k in a..b { if residual[k] > residual[peak] { peak = k; } }
        let width = 3.0 * lsf_obs.hypot(wl[peak] * SIGMA_INT_KMS / C_KMS);
        for k in 0..n { if wl[k] >= wl[a] - width && wl[k] <= wl[b - 1] + width { detected[k] = true; } }
        found.push(py_round2(wl[peak] / (1.0 + result.z)));
    }
    let second: Vec<bool> = (0..n).map(|k| in_window[k] && !base[k] && !detected[k]).collect();
    let mut result2 = prep.grid_pass(&second)?;
    result2.lines_masked = found;
    result.lines_masked = vec![];
    result2.pass1 = Some(Box::new(result));
    Ok(result2)
}

/// `fit_stellar_kinematics_grid_self(wl, flux, eflux, lsf, bad, SPS=, w_range_nl=, vel_range=, sigma_range=,
/// z_bounds=, sigma_bounds=, dw=5., max_shifts=3)` (Python c5c79ca, owner 2026-12-30): a narrow (v*, sigma*) grid
/// around a spectrum's own first FIT3D fit, with its own RSP mixture as template. `template` is that mixture (the
/// positive `coeffs_ssp_MC` times the flux models, `None` when no coefficient is positive), `z0`, `sigma0` and `av`
/// the first-fit values. `vel_range` and `sigma_range` are half widths in km/s (`None` for sigma: the whole
/// `sigma_bounds`). A velocity at the edge of the grid moves the grid there, at most `max_shifts` times and never
/// beyond `z_bounds`; `z0` (the wavelength window), the template, A_V and the sigma* range stay fixed. Returns the
/// last grid result and the number of shifts (`result['shifts']`).
#[allow(clippy::too_many_arguments)]
pub fn fit_stellar_kinematics_grid_self(wl: &[f64], flux: &[f64], eflux: &[f64], lsf: &[f64], bad: &[bool],
                                        template: Option<(&[f64], &[f64])>, z0: f64, sigma0: f64, av: f64,
                                        w_range_nl: (f64, f64), vel_range: f64, sigma_range: Option<f64>,
                                        z_bounds: (f64, f64), sigma_bounds: (f64, f64), dw: f64, max_shifts: i64)
                                        -> Result<(GridResult, i64), String> { let _prof = crate::prof::scope("stellar_grid::fit_stellar_kinematics_grid_self");
    let template = template.ok_or("ValueError: no positive RSP coefficient")?;
    if !(z0.is_finite() && sigma0.is_finite() && av.is_finite() && vel_range > 0.0) {
        return Err("ValueError: invalid first fit or velocity range".into());
    }
    let half = vel_range / C_KMS;
    let (mut s_lo, mut s_hi) = sigma_bounds;
    if let Some(r) = sigma_range {
        // min(max(sigma0, s_lo), s_hi), then max(s_lo, sigma0 - r), min(s_hi, sigma0 + r) (Python min/max order)
        let a = if s_lo > sigma0 { s_lo } else { sigma0 };
        let sigma0 = if s_hi < a { s_hi } else { a };
        let lo = sigma0 - r;
        let hi = sigma0 + r;
        s_lo = if lo > s_lo { lo } else { s_lo };
        s_hi = if hi < s_hi { hi } else { s_hi };
    }
    let mut centre = z0;
    let mut shift = 0i64;
    loop {
        let a = centre - half;
        let low = if z_bounds.0 > a { z_bounds.0 } else { a };
        let b = centre + half;
        let high = if z_bounds.1 < b { z_bounds.1 } else { b };
        if !(low < high) { return Err("ValueError: first velocity outside the redshift bounds".into()); }
        let result = fit_stellar_kinematics_grid(wl, flux, eflux, lsf, bad, Some(template), w_range_nl, z0, (low, high),
                                                 (s_lo, s_hi), av, 5.0, dw, None, DETECT_NSIGMA)?;
        let at_bound = result.z <= z_bounds.0 || result.z >= z_bounds.1;
        if !result.z_at_edge || at_bound || shift >= max_shifts { return Ok((result, shift)); }
        centre = result.z;
        shift += 1;
    }
}

/// Counts of the `grid_self` second fits of the directly fitted spectra in this process (Python prints only one
/// line per fiber, and its parallel workers discard it): (done, failed).
pub static GRID_SELF_DONE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static GRID_SELF_FAILED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
mod grid_self_tests {
    use super::*;

    // Python tests/test_stellar_grid.py `_template` / `_observed`, with a fixed deterministic pattern in place of the
    // numpy random draws (the properties tested do not depend on them).
    fn template() -> (Vec<f64>, Vec<f64>) {
        let wave: Vec<f64> = (0..2400).map(|i| 3400.0 + 0.5 * i as f64).collect();
        let mut spec = vec![1.0; wave.len()];
        let mut u = 0.123456789f64;
        let mut next = || { u = (u * 9301.0 + 0.49297).fract(); u };
        let lines: Vec<(f64, f64, f64)> = (0..60).map(|_| (3600.0 + 900.0 * next(), 0.05 + 0.35 * next(), 0.6 + 1.4 * next())).collect();
        for (c, d, w) in lines { for (k, &x) in wave.iter().enumerate() { spec[k] -= d * (-0.5 * ((x - c) / w).powi(2)).exp(); } }
        for (c, d) in [(3933.66, 0.6), (3968.47, 0.55), (4101.74, 0.3)] {
            for (k, &x) in wave.iter().enumerate() { spec[k] -= d * (-0.5 * ((x - c) / 2.0).powi(2)).exp(); }
        }
        (wave, spec)
    }

    fn observed(z_true: f64, sigma_true: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>, (Vec<f64>, Vec<f64>)) {
        let (tw, tf) = template();
        let px = sigma_true * SIGMA_REFERENCE / C_KMS / 0.5;
        let r = (4.0 * px).ceil() as i64;
        let ker: Vec<f64> = (-r..=r).map(|j| (-0.5 * (j as f64 / px).powi(2)).exp()).collect();
        let ks: f64 = ker.iter().sum();
        let n = tf.len() as i64;
        let smooth: Vec<f64> = (0..n).map(|i| (-r..=r).map(|j| tf[(i + j).clamp(0, n - 1) as usize] * ker[(j + r) as usize]).sum::<f64>() / ks).collect();
        let wl: Vec<f64> = (0..1200).map(|i| 3700.0 + 0.5 * i as f64).collect();
        let flux: Vec<f64> = wl.iter().enumerate().map(|(k, &w)| {
            let x = w / (1.0 + z_true);
            let j = (((x - 3400.0) / 0.5).floor() as usize).min(tw.len() - 2);
            let t = (x - tw[j]) / 0.5;
            let m = smooth[j] * (1.0 - t) + smooth[j + 1] * t;
            m * (1.0 + 0.2 * (w - 4000.0) / 300.0) + 0.01 * (((k * 7919) % 101) as f64 / 50.0 - 1.0)
        }).collect();
        (wl.clone(), flux, vec![0.01; wl.len()], (tw, tf))
    }

    fn self_fit(offset: f64, max_shifts: i64) -> (GridResult, i64, f64) {
        let z_true = 0.0002;
        let (wl, flux, err, (tw, tf)) = observed(z_true, 20.0);
        // coeffs [1, -0.5]: only the first (positive) model enters the template
        let lsf = vec![0.8; wl.len()];
        let bad = vec![false; wl.len()];
        let (g, s) = fit_stellar_kinematics_grid_self(&wl, &flux, &err, &lsf, &bad, Some((&tw, &tf)), z_true + offset / C_KMS,
                                                      10.0, 0.0, (3750.0, 4200.0), 30.0, Some(30.0),
                                                      (-300.0 / C_KMS, 300.0 / C_KMS), (0.1, 30.0), 5.0, max_shifts).unwrap();
        let dv = (g.z - z_true) * C_KMS;
        (g, s, dv)
    }

    #[test]
    fn grid_self_narrow_range_around_first_fit() {
        let (g, s, dv) = self_fit(15.0, 3);
        assert_eq!(g.n_grid, (13, 7));
        assert_eq!(s, 0);
        assert!(dv.abs() < 5.0, "dv={dv}");
        assert!(g.sigma <= 30.0);
    }

    #[test]
    fn grid_self_moves_from_the_edge() {
        let (_, s, dv) = self_fit(70.0, 3);
        assert!(s > 0);
        assert!(dv.abs() < 5.0, "dv={dv}");
        let (g, _, dv) = self_fit(70.0, 0);
        assert!(g.z_at_edge);
        assert!((dv - 40.0).abs() <= 1.0, "dv={dv}");
    }

    #[test]
    fn grid_self_errors() {
        let (wl, flux, err, (tw, tf)) = observed(0.0, 20.0);
        let lsf = vec![0.8; wl.len()];
        let bad = vec![false; wl.len()];
        let run = |t: Option<(&[f64], &[f64])>, z0: f64, vr: f64| fit_stellar_kinematics_grid_self(
            &wl, &flux, &err, &lsf, &bad, t, z0, 10.0, 0.0, (3750.0, 4200.0), vr, Some(30.0), (-300.0 / C_KMS, 300.0 / C_KMS),
            (0.1, 30.0), 5.0, 3).map(|_| ()).unwrap_err();
        assert_eq!(run(None, 0.0, 30.0), "ValueError: no positive RSP coefficient");
        assert_eq!(run(Some((&tw, &tf)), f64::NAN, 30.0), "ValueError: invalid first fit or velocity range");
        assert_eq!(run(Some((&tw, &tf)), 0.0, 0.0), "ValueError: invalid first fit or velocity range");
        assert_eq!(run(Some((&tw, &tf)), 400.0 / C_KMS, 30.0), "ValueError: first velocity outside the redshift bounds");
    }
}
