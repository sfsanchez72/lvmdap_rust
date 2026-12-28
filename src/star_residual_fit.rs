//! `magellanic_star_cleaning.fit_star_residual`: weighted SVD fit of the RSP template shapes, each with its linear
//! wavelength tilt, to a star residual.
//!
//! NumPy layout details replicated (they decide the BLAS calls):
//! - **Inputs.** `np.column_stack` gives a C-ordered design matrix. `np.linalg.svd(full_matrices=False)` is LAPACK
//!   `dgesdd` with job 'S'.
//! - **`u[:, keep].T @ observed`.** `u[:, keep]` is F-ordered, so its transpose is C-ordered. The product is a
//!   `cblas_dgemv` (ColMajor, Trans), or `ddot` for rank 1.
//! - **`vh[keep].T / singular[keep]`.** The result is F-ordered (n, rank). The product `covariance_factor @ t` is
//!   `cblas_dgemv(RowMajor, Trans, rank, n, lda=n)`.
//! - **`design @ covariance_factor`.** This is `cblas_dgemm(RowMajor, NoTrans, Trans)`, or gemv for rank 1.
//!   `np.linalg.norm(axis=1)` then sums each row in order from 0.
use crate::gaia_photometry::{linear_extrapolate, rsp_template_shape, RspLibrary};
use crate::local_candidates::redden::redden;
use crate::npcompat::np_sum;
use std::os::raw::{c_char, c_int};

const ROW: c_int = 101;
const COL: c_int = 102;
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
    #[link_name = "scipy_LAPACKE_dgesdd64_"]
    fn gesdd(layout: c_int, job: c_char, m: i64, n: i64, a: *mut f64, lda: i64, s: *mut f64, u: *mut f64, ldu: i64,
             vt: *mut f64, ldvt: i64) -> i64;
}

/// `A @ x` for a C-contiguous m×k A (NumPy matmul: ddot when m == 1, else cblas_dgemv).
fn matvec(a: &[f64], m: usize, k: usize, x: &[f64]) -> Vec<f64> {
    if m == 0 { return vec![]; }
    // SAFETY: A is m×k row-major, x has k values and y has m values.
    if m == 1 { return vec![unsafe { ddot(k as i64, a.as_ptr(), 1, x.as_ptr(), 1) }]; }
    let mut y = vec![0.0; m];
    unsafe { gemv(ROW, NO_TRANS, m as i64, k as i64, 1.0, a.as_ptr(), k as i64, x.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1) };
    y
}

/// The result of a successful fit: (model, model_error, template_pairs, chi_sq_reduced).
pub type StarFit = (Vec<f64>, Vec<f64>, Vec<Vec<i64>>, f64);

/// `fit_star_residual(wave, residual, error, usable, parameters, library)`.
/// - `parameters` holds (temperature, gravity, a0) rows.
/// - `extinction` is the pinned `extinction_curve()` table, used by `redden`.
/// - `Ok(None)` is the reference `None`; errors are Python `"Class: message"` texts.
pub fn fit_star_residual(wave: &[f64], residual: &[f64], error: &[f64], usable: &[bool], parameters: &[[f64; 3]],
                         library: &RspLibrary, extinction: &(Vec<f64>, Vec<f64>)) -> Result<Option<StarFit>, String> {
    let nw = wave.len();
    let factor: Vec<f64> = wave.iter().map(|w| (w - 6500.) / 1000.).collect();
    let mut columns: Vec<Vec<f64>> = Vec::new();
    let mut pairs = Vec::new();
    for &[temperature, gravity, a0] in parameters {
        let (shape, indices) = rsp_template_shape(library, temperature, gravity)?;
        let template = redden(wave, &linear_extrapolate(wave, &library.native, &shape)?, a0, &extinction.0, &extinction.1);
        let tilted: Vec<f64> = template.iter().zip(&factor).map(|(t, f)| t * f).collect();
        columns.push(template);
        columns.push(tilted);
        pairs.push(indices);
    }
    if columns.is_empty() { return Err("ValueError: need at least one array to concatenate".into()); }
    let nc = columns.len();
    let design: Vec<f64> = (0..nw * nc).map(|q| columns[q % nc][q / nc]).collect();
    let use_: Vec<usize> = (0..nw).filter(|&k| usable[k] && residual[k].is_finite() && error[k].is_finite() && error[k] > 0.0
        && design[k * nc..(k + 1) * nc].iter().all(|v| v.is_finite())).collect();
    let m = use_.len();
    if m <= nc { return Ok(None); }
    let mut weighted = Vec::with_capacity(m * nc);
    for &k in &use_ { for c in 0..nc { weighted.push(design[k * nc + c] / error[k]); } }
    let observed: Vec<f64> = use_.iter().map(|&k| residual[k] / error[k]).collect();
    // np.linalg.svd(weighted, full_matrices=False)
    let kk = m.min(nc);
    let mut af = vec![0.0; m * nc];
    for r in 0..m { for c in 0..nc { af[c * m + r] = weighted[r * nc + c]; } }
    let mut s = vec![0.0; kk];
    let mut u = vec![0.0; m * kk];
    let mut vt = vec![0.0; kk * nc];
    // SAFETY: column-major m×nc input; reduced U (m×kk) and VT (kk×nc), column-major.
    let info = unsafe { gesdd(COL, b'S' as c_char, m as i64, nc as i64, af.as_mut_ptr(), m as i64, s.as_mut_ptr(),
                              u.as_mut_ptr(), m as i64, vt.as_mut_ptr(), kk as i64) };
    if info > 0 { return Ok(None); } // LinAlgError -> None
    if info < 0 { return Err(format!("ValueError: dgesdd argument {}", -info)); }
    let cutoff = f64::EPSILON * m.max(nc) as f64 * s[0];
    let keep: Vec<usize> = (0..kk).filter(|&j| s[j] > cutoff).collect();
    let rank = keep.len();
    if rank == 0 { return Ok(None); }
    // u[:, keep].T: C-ordered (rank, m); column j of U is contiguous in the column-major output
    let ut: Vec<f64> = keep.iter().flat_map(|&j| u[j * m..(j + 1) * m].iter().copied()).collect();
    let t = matvec(&ut, rank, m, &observed);
    // covariance_factor F-ordered (nc, rank): stored as rank rows of nc, row j = vh[keep[j]] / singular[keep[j]]
    let cf: Vec<f64> = keep.iter().flat_map(|&j| (0..nc).map(move |c| (j, c))).map(|(j, c)| vt[c * kk + j] / s[j]).collect();
    let mut coefficients = vec![0.0; nc];
    // SAFETY: cf is rank×nc row-major (lda nc); t has rank values and coefficients nc.
    unsafe { gemv(ROW, TRANS, rank as i64, nc as i64, 1.0, cf.as_ptr(), nc as i64, t.as_ptr(), 1, 0.0, coefficients.as_mut_ptr(), 1) };
    let model = matvec(&design, nw, nc, &coefficients);
    let dc: Vec<f64> = if rank == 1 {
        matvec(&design, nw, nc, &cf)
    } else {
        let mut out = vec![0.0; nw * rank];
        // SAFETY: design nw×nc row-major; cf rank×nc row-major used transposed; out nw×rank row-major.
        unsafe { gemm(ROW, NO_TRANS, TRANS, nw as i64, rank as i64, nc as i64, 1.0, design.as_ptr(), nc as i64, cf.as_ptr(),
                      nc as i64, 0.0, out.as_mut_ptr(), rank as i64) };
        out
    };
    let model_error: Vec<f64> = dc.chunks(rank).map(|r| np_sum(&r.iter().map(|x| x * x).collect::<Vec<_>>()).sqrt()).collect();
    let fitted = matvec(&weighted, m, nc, &coefficients);
    let sq: Vec<f64> = observed.iter().zip(&fitted).map(|(o, f)| (o - f).powi(2)).collect();
    let chi_sq = np_sum(&sq) / (m - rank) as f64;
    Ok(Some((model, model_error, pairs, chi_sq)))
}
