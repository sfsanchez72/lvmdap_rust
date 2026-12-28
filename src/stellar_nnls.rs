//! `lvmdap.stellar_nnls` (LVM-DAP 2.1.6): `load_templates`, `_Fitter` and `fit_stellar_kinematics_nnls`, with
//! `scipy.optimize.nnls` (SciPy 1.17 `__nnls.c`, the C translation of Lawson & Hanson's NNLS) translated line by
//! line. Its BLAS/LAPACK calls (`ddot`, `dnrm2`, `dlarfgp`, `dlarf`, `dlartgp`) go to SciPy's own LP64 OpenBLAS, as
//! in `_slsqplib`. The C code is compiled without FMA contraction, so plain Rust arithmetic matches it.
use crate::ndimage_gauss::{gaussian_filter1d, Mode};
use crate::npcompat::{np_interp, np_sum};
use crate::pyfits::{read_hdus_raw, Header, Pixels, Value};
use std::os::raw::{c_char, c_int};
use std::path::Path;

pub const C_KMS: f64 = 299792.458;
pub const SIGMA_REFERENCE: f64 = 3975.0;

#[link(name = "scipy_openblas")]
extern "C" {
    #[link_name = "scipy_ddot_"]
    fn ddot_(n: *const c_int, x: *const f64, incx: *const c_int, y: *const f64, incy: *const c_int) -> f64;
    #[link_name = "scipy_dnrm2_"]
    fn dnrm2_(n: *const c_int, x: *const f64, incx: *const c_int) -> f64;
    #[link_name = "scipy_dlarfgp_"]
    fn dlarfgp_(n: *const c_int, alpha: *mut f64, x: *mut f64, incx: *const c_int, tau: *mut f64);
    #[link_name = "scipy_dlarf_"]
    fn dlarf_(side: *const c_char, m: *const c_int, n: *const c_int, v: *const f64, incv: *const c_int, tau: *const f64,
              c: *mut f64, ldc: *const c_int, work: *mut f64, side_len: usize);
    #[link_name = "scipy_dlartgp_"]
    fn dlartgp_(f: *const f64, g: *const f64, cs: *mut f64, sn: *mut f64, r: *mut f64);
}

extern "C" {
    fn nextafter(x: f64, y: f64) -> f64;
    fn pow(x: f64, y: f64) -> f64;
}

/// `__nnls(m, n, a, b, ...)` on a column-major `a` (m x n) and `b` (both overwritten). Returns (x, rnorm, info).
#[allow(clippy::many_single_char_names)]
pub fn nnls_c(m: usize, n: usize, a: &mut [f64], b: &mut [f64], maxiter: i32) -> (Vec<f64>, f64, i32) {
    let (mi, ni) = (m as c_int, n as c_int);
    let mut x = vec![0.0f64; n];
    let mut w = vec![0.0f64; n];
    let mut zz = vec![0.0f64; m];
    let mut indices: Vec<usize> = (0..n).collect();
    let one: c_int = 1;
    let mut info = 1;
    if mi <= 0 || ni <= 0 { return (x, f64::NAN, 2); }
    let (mut indz, mut iteration, mut iz, mut izmax) = (0usize, 0i32, 0usize, 0usize);
    let (mut jj, mut tau, mut tmp_work) = (0usize, 0.0f64, 0.0f64);
    let mut pivot;
    let ap = a.as_mut_ptr();
    let at = |i: usize, j: usize| i + j * m;
    'outer: while indz < m.min(n) {
        for i in indz..n {
            let j = indices[i];
            let t = (m - indz) as c_int;
            // SAFETY: column j from row indz holds m - indz values; b likewise.
            w[j] = unsafe { ddot_(&t, ap.add(at(indz, j)), &one, b.as_ptr().add(indz), &one) };
        }
        let j;
        loop {
            let mut wmax = 0.0f64;
            for k in indz..n {
                let jx = indices[k];
                if w[jx] > wmax { wmax = w[jx]; izmax = k; }
            }
            if wmax <= 0.0 { break 'outer; }
            iz = izmax;
            let jc = indices[iz];
            pivot = a[at(indz, jc)];
            let t = (m - indz) as c_int;
            // SAFETY: x points at the m - indz - 1 values below the pivot of column jc.
            unsafe { dlarfgp_(&t, &mut pivot, ap.add(at(indz + 1, jc).min(a.len().saturating_sub(1))), &one, &mut tau) };
            let indz_c = indz as c_int;
            let unorm = if indz > 0 { unsafe { dnrm2_(&indz_c, ap.add(at(0, jc)), &one) } } else { 0.0 };
            let spacing = if unorm > 0.0 { let up = unsafe { nextafter(unorm, 2.0 * unorm) }; up - unorm } else { 0.0 };
            if pivot.abs() > 100.0 * spacing {
                zz.copy_from_slice(b);
                let t = (m - indz) as c_int;
                let pivot2 = a[at(indz, jc)];
                a[at(indz, jc)] = 1.0;
                // SAFETY: v is column jc from row indz (m - indz values), c is zz from indz, work holds one value.
                unsafe { dlarf_(b"L".as_ptr() as *const c_char, &t, &one, ap.add(at(indz, jc)), &one, &tau,
                                zz.as_mut_ptr().add(indz), &t, &mut tmp_work, 1) };
                let ztest = zz[indz] / pivot;
                if ztest > 0.0 {
                    j = jc;
                    break;
                } else {
                    a[at(indz, jc)] = pivot2;
                }
            }
            w[jc] = 0.0;
        }
        b.copy_from_slice(&zz);
        indices[iz] = indices[indz];
        indices[indz] = j;
        indz += 1;
        if indz < n {
            let t = (m - indz + 1) as c_int;
            for k in indz..n {
                let jk = indices[k];
                // SAFETY: v = column j from row indz-1, c = column jk from row indz-1, both m - indz + 1 values.
                unsafe { dlarf_(b"L".as_ptr() as *const c_char, &t, &one, ap.add(at(indz - 1, j)), &one, &tau,
                                ap.add(at(indz - 1, jk)), &t, &mut tmp_work, 1) };
            }
        }
        a[at(indz - 1, j)] = pivot;
        if indz < m { for i in indz..m { a[j * m + i] = 0.0; } }
        w[j] = 0.0;
        solve_triangular(a, m, &indices, indz, &mut zz, &mut jj);
        loop {
            iteration += 1;
            if iteration >= maxiter { info = 3; break 'outer; }
            let mut alpha = 2.0f64;
            for ip in 0..indz {
                let k = indices[ip];
                if zz[ip] <= 0.0 {
                    let t = -x[k] / (zz[ip] - x[k]);
                    if alpha > t { alpha = t; jj = ip; }
                }
            }
            if alpha == 2.0 { break; }
            for ip in 0..indz {
                let k = indices[ip];
                x[k] = x[k] + alpha * (zz[ip] - x[k]);
            }
            let mut i = indices[jj];
            loop {
                x[i] = 0.0;
                if jj != indz - 1 {
                    jj += 1;
                    for jr in jj..indz {
                        let ii = indices[jr];
                        indices[jr - 1] = ii;
                        let (mut cc, mut ss) = (0.0f64, 0.0f64);
                        let pf = unsafe { ap.add(at(jr - 1, ii)) };
                        // SAFETY: f and r alias the same element, as in the C call.
                        unsafe { dlartgp_(pf, ap.add(at(jr, ii)), &mut cc, &mut ss, pf) };
                        a[at(jr, ii)] = 0.0;
                        for k in 0..n {
                            if k != ii {
                                let tmp = a[at(jr - 1, k)];
                                a[at(jr - 1, k)] = cc * tmp + ss * a[at(jr, k)];
                                a[at(jr, k)] = -ss * tmp + cc * a[at(jr, k)];
                            }
                        }
                        let tmp = b[jr - 1];
                        b[jr - 1] = cc * tmp + ss * b[jr];
                        b[jr] = -ss * tmp + cc * b[jr];
                    }
                }
                indz -= 1;
                indices[indz] = i;
                let mut nobreak = false;
                jj = 0;
                while jj < indz {
                    i = indices[jj];
                    if x[i] <= 0.0 { break; }
                    if jj == indz - 1 { nobreak = true; }
                    jj += 1;
                }
                if nobreak { break; }
            }
            zz.copy_from_slice(b);
            solve_triangular(a, m, &indices, indz, &mut zz, &mut jj);
        }
        for k in 0..indz { x[indices[k]] = zz[k]; }
    }
    let rnorm = if indz < m {
        let t = (m - indz) as c_int;
        // SAFETY: b from indz holds m - indz values.
        unsafe { dnrm2_(&t, b.as_ptr().add(indz), &one) }
    } else {
        w.iter_mut().for_each(|v| *v = 0.0);
        0.0
    };
    (x, rnorm, info)
}

/// The permuted back substitution of `__nnls` (`jj` keeps its C value afterwards).
fn solve_triangular(a: &[f64], m: usize, indices: &[usize], indz: usize, zz: &mut [f64], jj: &mut usize) {
    for k in 0..indz {
        let ip = indz - 1 - k;
        if k != 0 {
            for i in 0..=ip { zz[i] = zz[i] - a[i + *jj * m] * zz[ip + 1]; }
        }
        *jj = indices[ip];
        zz[ip] = zz[ip] / a[ip + *jj * m];
    }
}

/// `scipy.optimize.nnls(A, b, maxiter=maxiter)` for a row-major A (m, n). Errors as Python would raise them.
pub fn nnls(a_rows: &[f64], m: usize, n: usize, b: &[f64], maxiter: i32) -> Result<(Vec<f64>, f64), String> { let _prof = crate::prof::scope("stellar_nnls::nnls");
    if a_rows.iter().chain(b).any(|v| !v.is_finite()) { return Err("ValueError: array must not contain infs or NaNs".into()); }
    if b.len() != m { return Err("ValueError: Incompatible dimensions.".into()); }
    let maxiter = if maxiter == 0 { 3 * n as i32 } else { maxiter };
    let mut a = vec![0.0f64; m * n];
    for j in 0..n { for i in 0..m { a[i + j * m] = a_rows[i * n + j]; } }
    let mut bb = b.to_vec();
    let (x, rnorm, info) = nnls_c(m, n, &mut a, &mut bb, maxiter);
    if info == 3 { return Err("RuntimeError: Maximum number of iterations reached.".into()); }
    Ok((x, rnorm))
}

fn card(h: &Header, k: &str) -> Result<Value, String> {
    h.get(k).cloned().ok_or(format!("KeyError: \"Keyword '{k}' not found.\""))
}

/// `load_templates(path, w_min, w_max)` -> (wave, data (n_templates, n_keep) row-major, n_templates, dtw).
#[derive(Clone, Debug)]
pub struct Templates { pub tw: Vec<f64>, pub tf: Vec<f64>, pub n_templates: usize, pub dtw: f64 }

pub fn load_templates(path: &Path, w_min: f64, w_max: f64) -> Result<Templates, String> {
    let hdus = read_hdus_raw(path).map_err(|e| format!("OSError: {e:?}"))?;
    let (h, raw) = hdus.first().cloned().ok_or("IndexError: no HDU")?;
    let num = |v: &Value| v.as_f64().ok_or("TypeError: non-numeric card".to_string());
    let nw = num(&card(&h, "NAXIS1")?)? as usize;
    let nt = num(&card(&h, "NAXIS2")?)? as usize;
    let bitpix = num(&card(&h, "BITPIX")?)? as i64;
    if h.contains("BZERO") || h.contains("BSCALE") { return Err("Unsupported: scaled template data".into()); }
    let nb = nw * nt * (bitpix.unsigned_abs() as usize / 8);
    let data: Vec<f64> = match Pixels::from_be_bytes(bitpix, raw.get(..nb).ok_or("OSError: truncated")?).map_err(|e| format!("{e:?}"))? {
        Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::F64(v) => v,
        Pixels::I16(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I32(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I64(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::U8(v) => v.iter().map(|&x| x as f64).collect(),
    };
    let crval = num(&card(&h, "CRVAL1")?)?;
    let cdelt_v = card(&h, "CDELT1")?;
    let cdelt = num(&cdelt_v)?;
    let crpix_v = card(&h, "CRPIX1")?;
    let crpix = num(&crpix_v)?;
    let crpix_int = matches!(crpix_v, Value::Int(_) | Value::NpInt(_));
    let wave: Vec<f64> = (0..nw).map(|i| {
        let t = if crpix_int { ((i as i64 + 1) - crpix as i64) as f64 } else { (i as i64 + 1) as f64 - crpix };
        crval + cdelt * t
    }).collect();
    let keep: Vec<usize> = (0..nw).filter(|&i| wave[i] > w_min && wave[i] < w_max).collect();
    let tw = keep.iter().map(|&i| wave[i]).collect();
    let tf = (0..nt).flat_map(|r| keep.iter().map(move |&i| (r, i))).map(|(r, i)| data[r * nw + i]).collect();
    Ok(Templates { tw, tf, n_templates: nt, dtw: cdelt })
}

/// The `_Fitter` result dictionary.
#[derive(Clone, Debug)]
pub struct NnlsResult {
    pub z: f64, pub e_z: f64, pub z_at_edge: bool, pub sigma: f64, pub e_sigma: f64, pub sigma_at_edge: bool,
    pub chi2: f64, pub coeffs: Vec<f64>, pub model: Vec<f64>, pub lines_masked: Vec<f64>, pub n_pixels: i64, pub av: f64,
}

/// `_Fitter(wl, flux, eflux, bad, lsf_obs, av, templates, ratio_dw)`.
pub struct Fitter<'a> {
    pub wl: &'a [f64], pub flux: &'a [f64], pub eflux: &'a [f64], pub av: f64, pub t: &'a Templates, pub ratio_dw: Option<f64>,
}

impl Fitter<'_> {
    /// `broadened(sigma, z)`: per template row (`gaussian_filter1d(..., axis=1, mode='nearest')`).
    pub fn broadened(&self, sigma: f64) -> Result<Vec<f64>, String> {
        let pixels = sigma * SIGMA_REFERENCE / C_KMS / self.t.dtw;
        if !(pixels > 0.0) { return Ok(self.t.tf.clone()); }
        let nw = self.t.tw.len();
        let mut out = Vec::with_capacity(self.t.tf.len());
        for r in 0..self.t.n_templates {
            out.extend(gaussian_filter1d(&self.t.tf[r * nw..(r + 1) * nw], pixels, Mode::Nearest, 0.0, 4.0)?);
        }
        Ok(out)
    }

    /// `fit(ok, z, broadened)` -> (x, chi2, model).
    pub fn fit(&self, ok: &[bool], z: f64, broadened: &[f64]) -> Result<(Vec<f64>, f64, Vec<f64>), String> {
        let n = self.wl.len();
        let nt = self.t.n_templates;
        let ntw = self.t.tw.len();
        let zf = 1.0 + z;
        let rest: Vec<f64> = self.wl.iter().map(|w| w / zf).collect();
        let dust = crate::pyfit3d_stats::spec_apply_dust(&rest, &vec![1.0; n], self.av, None, None)?;
        let mut models = Vec::with_capacity(nt * n);
        for r in 0..nt {
            let row = np_interp(&rest, &self.t.tw, &broadened[r * ntw..(r + 1) * ntw]);
            models.extend(row.iter().zip(&dust).map(|(m, d)| m * d));
        }
        let okx: Vec<usize> = (0..n).filter(|&k| ok[k]).collect();
        let nok = okx.len();
        // a = (models[:, ok] / eflux[ok]).T, row-major (nok, nt)
        let mut a = vec![0.0f64; nok * nt];
        for (q, &k) in okx.iter().enumerate() {
            for r in 0..nt { a[q * nt + r] = models[r * n + k] / self.eflux[k]; }
        }
        let b: Vec<f64> = okx.iter().map(|&k| self.flux[k] / self.eflux[k]).collect();
        let (x, mut residual_norm) = nnls(&a, nok, nt, &b, 2000)?;
        let mut model = matmul_vec_mat(&x, &models, nt, n);
        if let Some(rdw) = self.ratio_dw.filter(|&v| v != 0.0) {
            let usable: Vec<bool> = (0..n).map(|k| ok[k] && model[k] != 0.0).collect();
            let mut ratio = vec![f64::NAN; n];
            for k in 0..n { if usable[k] { ratio[k] = self.flux[k] / model[k]; } }
            let wok: Vec<f64> = okx.iter().map(|&k| self.wl[k]).collect();
            let rok: Vec<f64> = okx.iter().map(|&k| ratio[k]).collect();
            let smooth = crate::legendre::median_fit_spectrum(&wok, &rok, rdw, "spline", 11, 3, 0.0, 1)?;
            let mut factor = vec![1.0f64; n];
            for (q, &k) in okx.iter().enumerate() {
                factor[k] = if smooth[q].is_finite() && smooth[q] > 0.0 { smooth[q] } else { 1.0 };
            }
            for k in 0..n { model[k] *= factor[k]; }
            let sq: Vec<f64> = okx.iter().map(|&k| { let v = (self.flux[k] - model[k]) / self.eflux[k]; v * v }).collect();
            residual_norm = np_sum(&sq).sqrt();
        }
        let dof = (nok as i64 - 1).max(1) as f64;
        // residual_norm ** 2 is C pow
        let chi = unsafe { pow(residual_norm, std::hint::black_box(2.0)) } / dof;
        Ok((x, chi, model))
    }

    /// `run(ok, z0, z_grid, sigma_grid)`.
    pub fn run(&self, ok: &[bool], z0: f64, z_grid: &[f64], sigma_grid: &[f64]) -> Result<NnlsResult, String> {
        let (s_first, s_last) = (sigma_grid[0], sigma_grid[sigma_grid.len() - 1]);
        let mut coarse: Vec<f64> = [0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0].into_iter().filter(|&s| s_first <= s && s <= s_last).collect();
        if coarse.is_empty() { coarse.push(s_first); }
        let start: Vec<Vec<f64>> = coarse.iter().map(|&s| self.broadened(s)).collect::<Result<_, _>>()?;
        let mut best = 0usize;
        let mut best_k = self.fit(ok, z0, &start[0])?.1;
        for q in 1..coarse.len() {
            let k = self.fit(ok, z0, &start[q])?.1;
            if k < best_k { best = q; best_k = k; }
        }
        let n_dof = (ok.iter().filter(|&&v| v).count() as i64 - 1).max(1) as f64;
        let chi_z: Vec<f64> = z_grid.iter().map(|&z| self.fit(ok, z, &start[best]).map(|r| r.1)).collect::<Result<_, _>>()?;
        let (z_best, e_z, z_edge) = crate::local_candidates::_parabola::_parabola(z_grid, &chi_z, n_dof);
        let chi_s: Vec<f64> = sigma_grid.iter().map(|&s| self.broadened(s).and_then(|b| self.fit(ok, z_best, &b)).map(|r| r.1))
            .collect::<Result<_, _>>()?;
        let (s_best, e_s, s_edge) = crate::local_candidates::_parabola::_parabola(sigma_grid, &chi_s, n_dof);
        let (x, chi2, model) = self.fit(ok, z_best, &self.broadened(s_best)?)?;
        Ok(NnlsResult { z: z_best, e_z, z_at_edge: z_edge != 0, sigma: s_best, e_sigma: e_s, sigma_at_edge: s_edge != 0, chi2,
                        coeffs: x, model, lines_masked: vec![], n_pixels: 0, av: self.av })
    }
}

/// NumPy `x @ M` for a 1-D x (k) and a C-contiguous M (k, n): the no-BLAS loop when k == 1 (`0 + x*m`), the
/// scalar-output dot when n == 1, otherwise `cblas_dgemv(RowMajor, Trans, k, n, lda=n)`.
fn matmul_vec_mat(x: &[f64], m: &[f64], k: usize, n: usize) -> Vec<f64> {
    if k == 1 { return m.iter().map(|v| 0.0 + x[0] * v).collect(); }
    crate::stellar_grid::mm_vec_mat(x, m, k, n)
}

/// `fit_stellar_kinematics_nnls(wl, flux, eflux, lsf, bad, rsp_file=, w_range_nl=, z0=, z_range=, sigma_range=, av=,
/// line_rest=, tol_kms=, z_step_kms=, sigma_step=, ratio_dw=)`.
#[allow(clippy::too_many_arguments)]
pub fn fit_stellar_kinematics_nnls(wl: &[f64], flux: &[f64], eflux: &[f64], lsf: &[f64], bad: &[bool], rsp_file: &Path,
                                   w_range_nl: (f64, f64), z0: f64, z_range: (f64, f64), sigma_range: (f64, f64), av: f64,
                                   line_rest: Option<&[f64]>, tol_kms: f64, z_step_kms: f64, sigma_step: f64,
                                   ratio_dw: Option<f64>) -> Result<NnlsResult, String> { let _prof = crate::prof::scope("stellar_nnls::fit_stellar_kinematics_nnls");
    let n = wl.len();
    let bad: Vec<bool> = (0..n).map(|k| bad[k] || !flux[k].is_finite() || !eflux[k].is_finite() || !(eflux[k] > 0.0)).collect();
    let (w0, w1) = w_range_nl;
    let window = [w0 * (1.0 + z0), w1 * (1.0 + z0)];
    let sel: Vec<bool> = wl.iter().map(|&w| w >= window[0] && w <= window[1]).collect();
    let ok: Vec<bool> = (0..n).map(|k| sel[k] && !bad[k]).collect();
    if ok.iter().filter(|&&v| v).count() < 20 { return Err("ValueError: fewer than 20 usable pixels in the NNLS window".into()); }
    let lsel: Vec<f64> = (0..n).map(|k| if sel[k] && lsf[k] > 0.0 { lsf[k] } else { f64::NAN }).collect();
    let finite: Vec<f64> = lsel.iter().copied().filter(|v| !v.is_nan()).collect();
    let lsf_obs = if finite.is_empty() { *lsel.last().unwrap_or(&f64::NAN) } else { crate::npcompat::np_median(&finite) };
    if !(lsf_obs.is_finite() && lsf_obs > 0.0) { return Err("ValueError: no valid LSF in the NNLS window".into()); }
    let templates = load_templates(rsp_file, w0 - 200.0, w1 + 200.0)?;
    let (z_lo, z_hi) = z_range;
    let grid = |lo: f64, hi: f64, span: f64, step: f64| -> Vec<f64> {
        if hi > lo {
            let k = (5i64).max((span / step).floor() as i64 + 1) as usize;
            crate::stellar_grid::np_linspace(lo, hi, k)
        } else { vec![lo] }
    };
    let z_grid = grid(z_lo, z_hi, (z_hi - z_lo) * C_KMS, z_step_kms);
    let (s_lo, s_hi) = sigma_range;
    let sigma_grid = grid(s_lo, s_hi, s_hi - s_lo, sigma_step);
    let fitter = Fitter { wl, flux, eflux, av, t: &templates, ratio_dw };
    let (mut result, line_mask, found) = match line_rest {
        None => (fitter.run(&ok, z0, &z_grid, &sigma_grid)?, vec![false; n], vec![]),
        Some(rest) => {
            let first = fitter.run(&ok, z0, &z_grid, &sigma_grid)?;
            let (mask, found) = crate::recipe_ports::detect_lines(wl, flux, eflux, &first.model, &bad, lsf_obs, rest, first.z, tol_kms, &window);
            let ok2: Vec<bool> = (0..n).map(|k| ok[k] && !mask[k]).collect();
            (fitter.run(&ok2, first.z, &z_grid, &sigma_grid)?, mask, found)
        }
    };
    result.lines_masked = found;
    result.n_pixels = (0..n).filter(|&k| sel[k] && !bad[k] && !line_mask[k]).count() as i64;
    result.av = av;
    Ok(result)
}
