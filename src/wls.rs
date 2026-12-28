//! WLS_invmat (pyFIT3D/common/stats.py:44–97), float64 contiguous model rows.
//! The two paths associate their products differently. Keep the Gram matrix,
//! explicit inverse and singular-matrix fallback in the reference order.
use crate::npcompat::np_sum;
use std::ffi::{c_char, c_int};

#[derive(Debug, PartialEq)]
pub enum Error {
    Shape,
    Lapack(i64),
}

#[derive(Debug)]
pub struct Fit {
    pub model: Vec<f64>,
    pub coeffs: Vec<f64>,
    pub used_pinv: bool,
}

const ROW: c_int = 101;
const COL: c_int = 102;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;
const UPPER: c_int = 121;

// The CBLAS enum arguments and LAPACKE layout use C int even in ILP64.
#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_dsyrk64_"]
    fn syrk(layout: c_int, uplo: c_int, trans: c_int, n: i64, k: i64, alpha: f64,
            a: *const f64, lda: i64, beta: f64, c: *mut f64, ldc: i64);
    #[link_name = "scipy_cblas_dgemm64_"]
    fn gemm(layout: c_int, ta: c_int, tb: c_int, m: i64, n: i64, k: i64,
            alpha: f64, a: *const f64, lda: i64, b: *const f64, ldb: i64,
            beta: f64, c: *mut f64, ldc: i64);
    #[link_name = "scipy_cblas_dgemv64_"]
    fn gemv(layout: c_int, trans: c_int, m: i64, n: i64, alpha: f64, a: *const f64,
            lda: i64, x: *const f64, incx: i64, beta: f64, y: *mut f64, incy: i64);
    #[link_name = "scipy_cblas_ddot64_"]
    fn dot(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
    #[link_name = "scipy_LAPACKE_dgesv_work64_"]
    fn gesv(layout: c_int, n: i64, nrhs: i64, a: *mut f64, lda: i64, piv: *mut i64,
            b: *mut f64, ldb: i64) -> i64;
    #[link_name = "scipy_LAPACKE_dgesdd64_"]
    fn gesdd(layout: c_int, job: c_char, m: i64, n: i64, a: *mut f64, lda: i64,
             s: *mut f64, u: *mut f64, ldu: i64, vt: *mut f64, ldvt: i64) -> i64;
}

fn gram(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    assert_eq!(m.checked_mul(n), Some(a.len()));
    if m == 1 { return mv(a, a, false); }
    let mut g = vec![0.; m * m];
    // SAFETY: A is m×n, and g has room for both triangles of m×m.
    unsafe { syrk(ROW, UPPER, NO_TRANS, m as i64, n as i64, 1., a.as_ptr(),
                  n as i64, 0., g.as_mut_ptr(), m as i64) };
    for i in 0..m {
        for j in 0..i {
            g[i*m+j] = g[j*m+i];
        }
    }
    g
}

fn mm(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, trans_b: bool) -> Vec<f64> {
    assert_eq!(m.checked_mul(k), Some(a.len()));
    assert_eq!(k.checked_mul(n), Some(b.len()));
    if m == 1 && n == 1 { return mv(a, b, false); }
    let (tb, stride) = if trans_b { (TRANS, k) } else { (NO_TRANS, n) };
    let mut out = vec![0.; m * n];
    // SAFETY: checked contiguous A and B, non-overlapping m×n destination.
    unsafe { gemm(ROW, NO_TRANS, tb, m as i64, n as i64, k as i64, 1.,
                  a.as_ptr(), k as i64, b.as_ptr(), stride as i64, 0.,
                  out.as_mut_ptr(), n as i64) };
    out
}

fn mv(a: &[f64], x: &[f64], transpose: bool) -> Vec<f64> {
    let k = x.len();
    let size = a.len() / k;
    assert_eq!(a.len(), size * k);
    if size == 1 {
        // SAFETY: both contiguous vectors have length k.
        return vec![unsafe { dot(k as i64, a.as_ptr(), 1, x.as_ptr(), 1) }];
    }
    let (layout, stride) = if transpose { (COL, size) } else { (ROW, k) };
    let mut out = vec![0.; size];
    // SAFETY: A or its column-major transpose is size×k, x and out are disjoint.
    unsafe { gemv(layout, NO_TRANS, size as i64, k as i64, 1., a.as_ptr(),
                  stride as i64, x.as_ptr(), 1, 0., out.as_mut_ptr(), 1) };
    out
}

fn transpose(a: &[f64], m: usize) -> Vec<f64> {
    (0..a.len()).map(|i| a[(i % m) * m + i / m]).collect()
}

fn inverse_or_pinv(g: &[f64], m: usize) -> Result<(Vec<f64>, bool), Error> {
    assert_eq!(m.checked_mul(m), Some(g.len()));
    let n = m as i64;
    let mut a = transpose(g, m);
    let mut inv = vec![0.; g.len()];
    let mut piv = vec![0; m];
    for i in 0..m {
        inv[i*m+i] = 1.;
    }
    // SAFETY: two column-major m×m matrices and m pivot indices, all disjoint.
    let info = unsafe { gesv(COL, n, n, a.as_mut_ptr(), n, piv.as_mut_ptr(), inv.as_mut_ptr(), n) };
    if info < 0 { return Err(Error::Lapack(info)); }
    if info == 0 { return Ok((transpose(&inv, m), false)); }

    // inv failed. NumPy pinv runs reduced SVD on the original, unfactored G.
    let mut a = transpose(g, m);
    let mut s = vec![0.; m];
    let mut u = vec![0.; g.len()];
    let mut vt = vec![0.; g.len()];
    // SAFETY: for a square input, reduced U and VT each require m×m doubles.
    let info = unsafe { gesdd(COL, b'S' as c_char, n, n, a.as_mut_ptr(), n, s.as_mut_ptr(),
                              u.as_mut_ptr(), n, vt.as_mut_ptr(), n) };
    if info != 0 { return Err(Error::Lapack(info)); }
    let cutoff = 1e-15 * s[0];
    // Column-major U and VT are row-major U.T and VT.T without another copy.
    for (row, value) in u.chunks_exact_mut(m).zip(s) {
        let factor = if value > cutoff { 1. / value } else { 0. };
        for v in row { *v *= factor; }
    }
    Ok((mm(&vt, &u, m, m, m, false), true))
}

/// A contains one row per model. Weights are used directly, once per pixel.
pub fn wls_invmat(y: &[f64], a: &[f64], dy: Option<&[f64]>) -> Result<Fit, Error> {
    let n = y.len();
    if n == 0 || a.is_empty() || a.len() % n != 0 || dy.is_some_and(|w| w.len() != n) {
        return Err(Error::Shape);
    }
    let m = a.len() / n;
    if m.checked_mul(m).and_then(|v| v.checked_mul(8)).is_none_or(|v| v > isize::MAX as usize) {
        return Err(Error::Shape);
    }
    let mean = np_sum(y) / n as f64;
    let b: Vec<_> = y.iter().map(|&v| v / mean).collect();
    let (mut coeffs, used_pinv) = if let Some(dy) = dy {
        let weighted: Vec<_> = a.iter().zip(dy.iter().cycle()).map(|(v, w)| v * w).collect();
        let wb: Vec<_> = b.iter().zip(dy).map(|(v, w)| v * w).collect();
        let g = mm(a, &weighted, m, n, m, true);
        let (inv, singular) = inverse_or_pinv(&g, m)?;
        let rhs = mv(a, &wb, false);
        (mv(&inv, &rhs, false), singular)
    } else {
        let (inv, singular) = inverse_or_pinv(&gram(a, m, n), m)?;
        let product = mm(&inv, a, m, m, n, false);
        (mv(&product, &b, false), singular)
    };
    for v in &mut coeffs { *v *= mean; }
    Ok(Fit { model: mv(a, &coeffs, true), coeffs, used_pinv })
}
