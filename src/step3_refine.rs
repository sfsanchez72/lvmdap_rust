//! `lvmdap.step3_refine` (LVM-DAP 2.1.6): `linear` and `windows`.
//!
//! - `linear`: `np.linalg.lstsq(rcond=None)` (dgelsd, `crate::synthesis::np_lstsq`), `np.linalg.svd(full_matrices=
//!   False)` (dgesdd, `crate::linked_lines::np_svd`), `(vt.T/s**2)@vt` (the F-ordered quotient handed to
//!   `cblas_dgemm(RowMajor, Trans, NoTrans)`), `design@a` and `np.sum` exactly as NumPy dispatches them.
//! - `windows`: `cKDTree(xyz).query_pairs(chord(40))` as the brute-force set of pairs whose ckdtree squared
//!   distance (`sqeuclidean_distance_double`) is `<= r*r` (pair order does not reach any output), `np.percentile`
//!   (linear), the `auto` window, adoption rules and the half-separation cap.
use crate::linked_lines::{matmul, np_svd};
use crate::npcompat::np_sum;
use crate::synthesis::np_lstsq;

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_dgemm64_"]
    fn gemm(layout: i32, ta: i32, tb: i32, m: i64, n: i64, k: i64, alpha: f64, a: *const f64, lda: i64,
            b: *const f64, ldb: i64, beta: f64, c: *mut f64, ldc: i64);
}

/// `linear(design, y, error)` -> Ok(None) | Ok(Some((a, covariance row-major n×n, chi))). `design` is the
/// C-contiguous (m, n) matrix. Err carries NumPy's LinAlgError.
pub fn linear(design: &[f64], m: usize, n: usize, y: &[f64], error: &[f64]) -> Result<Option<(Vec<f64>, Vec<f64>, f64)>, String> {
    let mut weighted = vec![0.0f64; m * n];
    for i in 0..m { for j in 0..n { weighted[i * n + j] = design[i * n + j] / error[i]; } }
    if y.len() <= n { return Ok(None); }
    let yw: Vec<f64> = (0..m).map(|i| y[i] / error[i]).collect();
    let rcond = f64::EPSILON * m.max(n) as f64;
    let (a, rank) = np_lstsq(&weighted, m, n, &yw, rcond).ok_or("LinAlgError: SVD did not converge in Linear Least Squares")?;
    if rank != a.len() as i64 || !a.iter().all(|v| v.is_finite()) { return Ok(None); }
    let (s, vt) = np_svd(&weighted, m, n).map_err(|e| format!("LinAlgError: {e}"))?;
    let p = s.len();
    let s2: Vec<f64> = s.iter().map(|x| x * x).collect();
    // vt.T / s**2: F-ordered (n, p) temporary, memory index i + k*n
    let mut tmem = vec![0.0f64; n * p];
    for i in 0..n { for k in 0..p { tmem[i + k * n] = vt[k * n + i] / s2[k]; } }
    let covariance = if n == 1 && p == 1 {
        matmul(&tmem, 1, 1, &vt, 1)
    } else {
        let mut out = vec![0.0f64; n * n];
        // SAFETY: tmem is the row-major (p×n) transpose of the (n×p) left operand, vt is row-major p×n.
        unsafe { gemm(101, 112, 111, n as i64, n as i64, p as i64, 1.0, tmem.as_ptr(), n as i64, vt.as_ptr(), n as i64, 0.0,
                      out.as_mut_ptr(), n as i64) };
        out
    };
    let model = matmul(design, m, n, &a, 1);
    let sq: Vec<f64> = (0..m).map(|i| { let r = (y[i] - model[i]) / error[i]; r * r }).collect();
    Ok(Some((a, covariance, np_sum(&sq))))
}

fn sqeuclidean(u: &[f64], v: &[f64]) -> f64 {
    let mut s = 0.0 + 0.0 + 0.0 + 0.0;
    for i in 0..u.len() { let d = u[i] - v[i]; s += d * d; }
    s
}

/// `windows` configuration: `multicomp_refine_vwin` ('auto' -> None, else its float value), `_vwin_sn`, `_vwin_q`.
#[derive(Clone, Copy, Debug)]
pub struct WindowArgs { pub vwin: Option<f64>, pub vwin_sn: f64, pub vwin_q: f64 }

/// The `windows` record: per component (primary, secondary) pairs, quantile, adopted value and source.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowRecord { pub pairs: [i64; 2], pub quantile_kms: [f64; 2], pub adopted_kms: [f64; 2], pub source: [&'static str; 2] }

fn np_maximum(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a >= b { a } else { b } }
fn np_minimum(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a <= b { a } else { b } }

/// `windows(xyz, p, s, args)`: `xyz` row-major (n, 3); `p`, `s` are the five rows (vel, e_vel, flux, e_flux, disp).
/// Returns (win row-major (n, 2), capped, record).
pub fn windows(xyz: &[f64], p: &[Vec<f64>; 5], s: &[Vec<f64>; 5], args: WindowArgs) -> Result<(Vec<f64>, Vec<bool>, WindowRecord), String> {
    let n = xyz.len() / 3;
    let idx: Vec<usize> = (0..n).filter(|&i| xyz[3 * i..3 * i + 3].iter().all(|v| v.is_finite())).collect();
    let r = crate::local_candidates::chord::chord(&[40.0 / 3600.0])[0];
    let tub = r * r;
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (q, &i) in idx.iter().enumerate() {
        for &j in &idx[q + 1..] {
            if sqeuclidean(&xyz[3 * i..3 * i + 3], &xyz[3 * j..3 * j + 3]) <= tub { pairs.push((i, j)); }
        }
    }
    let mut counts = [0i64; 2];
    let mut qs = [f64::NAN; 2];
    for (c, data) in [p, s].into_iter().enumerate() {
        let (v, ev, f, ef) = (&data[0], &data[1], &data[2], &data[3]);
        let eligible: Vec<bool> = (0..n).map(|k| v[k].is_finite() && ev[k].is_finite() && ev[k] >= 0.0 && ef[k] > 0.0
                                                 && f[k] >= args.vwin_sn * ef[k]).collect();
        let d: Vec<f64> = pairs.iter().filter(|(a, b)| eligible[*a] && eligible[*b]).map(|(a, b)| (v[*a] - v[*b]).abs()).collect();
        counts[c] = d.len() as i64;
        if !d.is_empty() {
            qs[c] = crate::dap_misc::np_percentile_linear(&d, &[args.vwin_q]).map_err(|e| format!("{e:?}"))?[0];
        }
    }
    let mut adoption = [0.0f64; 2];
    let mut source = [""; 2];
    for i in 0..2 {
        let j = 1 - i;
        if counts[i] >= 30 { adoption[i] = qs[i]; source[i] = "own"; }
        else if counts[j] >= 30 { adoption[i] = qs[j]; source[i] = "other"; }
        else { adoption[i] = 10.0; source[i] = "10 km/s"; }
    }
    let mut win = vec![0.0f64; n * 2];
    for (c, (data, v)) in [p, s].into_iter().zip(adoption).enumerate() {
        for k in 0..n {
            let ev = if data[1][k].is_finite() && data[1][k] >= 0.0 { data[1][k] } else { 0.0 };
            win[2 * k + c] = match args.vwin { None => np_maximum(v, 3.0 * ev), Some(w) => w };
        }
    }
    let mut capped = vec![false; n];
    if args.vwin.is_none() {
        for k in 0..n {
            let sep = (p[0][k] - s[0][k]).abs();
            if sep.is_finite() {
                let cap = sep / 2.0;
                capped[k] = win[2 * k] > cap || win[2 * k + 1] > cap;
                for c in 0..2 { win[2 * k + c] = np_minimum(win[2 * k + c], cap); }
            }
        }
    }
    Ok((win, capped, WindowRecord { pairs: counts, quantile_kms: qs, adopted_kms: adoption, source }))
}

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_dgeqrf_64_"]
    fn dgeqrf(m: *const i64, n: *const i64, a: *mut f64, lda: *const i64, tau: *mut f64, work: *mut f64, lwork: *const i64, info: *mut i64);
    #[link_name = "scipy_dgesv_64_"]
    fn dgesv(n: *const i64, nrhs: *const i64, a: *mut f64, lda: *const i64, ipiv: *mut i64, b: *mut f64, ldb: *const i64, info: *mut i64);
    #[link_name = "scipy_dorgqr_64_"]
    fn dorgqr(m: *const i64, n: *const i64, k: *const i64, a: *mut f64, lda: *const i64, tau: *const f64, work: *mut f64,
              lwork: *const i64, info: *mut i64);
}

const C_KMS: f64 = 299792.458;

/// `np.linalg.qr(a, mode='reduced')` for one C-ordered (m, n) matrix as `_umath_linalg` runs it: `qr_r_raw`
/// (dgeqrf on the Fortran copy, written back) and `qr_reduced` (dorgqr on the first mc columns).
/// Returns (q row-major m×mc, |diag(r)| of length min(m, n)).
fn np_qr_reduced(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let (q, diag, _) = np_qr_reduced_r(a, m, n);
    (q, diag)
}

/// As [`np_qr_reduced`], also returning `r = triu(a[:mc, :])` row-major (mc×n).
fn np_qr_reduced_r(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mn = m.min(n);
    let (mi, ni, lda) = (m as i64, n as i64, m.max(1) as i64);
    let mut af = vec![0.0f64; m * n];
    for j in 0..n { for i in 0..m { af[j * m + i] = a[i * n + j]; } }
    let mut tau = vec![0.0f64; mn.max(1)];
    let mut info = 0i64;
    let mut wq = 0.0f64;
    let q1 = -1i64;
    // SAFETY: column-major m×n buffer with lda = max(m, 1); workspace query then the call with that workspace.
    unsafe { dgeqrf(&mi, &ni, af.as_mut_ptr(), &lda, tau.as_mut_ptr(), &mut wq, &q1, &mut info) };
    let lw = (wq as i64).max(n.max(1) as i64);
    let mut work = vec![0.0f64; lw as usize];
    unsafe { dgeqrf(&mi, &ni, af.as_mut_ptr(), &lda, tau.as_mut_ptr(), work.as_mut_ptr(), &lw, &mut info) };
    let diag: Vec<f64> = (0..mn).map(|i| af[i * m + i].abs()).collect();
    let mc = mn;
    let mut qf = af[..m * mc].to_vec();
    let (mci, ki) = (mc as i64, mn as i64);
    unsafe { dorgqr(&mi, &mci, &ki, qf.as_mut_ptr(), &lda, tau.as_ptr(), &mut wq, &q1, &mut info) };
    let lw = (wq as i64).max(mc.max(1) as i64);
    let mut work = vec![0.0f64; lw as usize];
    unsafe { dorgqr(&mi, &mci, &ki, qf.as_mut_ptr(), &lda, tau.as_ptr(), work.as_mut_ptr(), &lw, &mut info) };
    let mut q = vec![0.0f64; m * mc];
    for j in 0..mc { for i in 0..m { q[i * mc + j] = qf[j * m + i]; } }
    let mut r = vec![0.0f64; mc * n];
    for i in 0..mc { for j in i..n { r[i * n + j] = af[j * m + i]; } }
    (q, diag, r)
}

/// `_umath_linalg` solve/inv core: `dgesv` on the Fortran copy of a C-ordered (k×k) `a` with a Fortran (k×nrhs) `b`.
fn np_gesv(a: &[f64], k: usize, bf: &mut [f64], nrhs: usize) -> Result<(), String> {
    let mut af = vec![0.0f64; k * k];
    for i in 0..k { for j in 0..k { af[j * k + i] = a[i * k + j]; } }
    let (ki, ni, ld) = (k as i64, nrhs as i64, k.max(1) as i64);
    let mut ipiv = vec![0i64; k.max(1)];
    let mut info = 0i64;
    // SAFETY: Fortran k×k and k×nrhs buffers with leading dimension max(k, 1).
    unsafe { dgesv(&ki, &ni, af.as_mut_ptr(), &ld, ipiv.as_mut_ptr(), bf.as_mut_ptr(), &ld, &mut info) };
    if info > 0 { return Err("LinAlgError: Singular matrix".into()); }
    Ok(())
}

/// `np.searchsorted(a, v)` (side='left', NaN sorted last).
fn searchsorted_left(a: &[f64], v: f64) -> usize {
    let lt = |x: f64, y: f64| x < y || (y.is_nan() && !x.is_nan());
    let (mut lo, mut hi) = (0usize, a.len());
    while lo < hi { let mid = lo + (hi - lo) / 2; if lt(a[mid], v) { lo = mid + 1 } else { hi = mid } }
    lo
}

/// `_fit_fixed(w, y, e, bad, centers, width)` -> (flux, err, n_good).
pub fn fit_fixed(w: &[f64], y: &[f64], e: &[f64], bad: &[bool], centers: &[f64], width: &[f64]) -> Result<(Vec<f64>, Vec<f64>, Vec<i64>), String> {
    let nw = w.len();
    let kc = centers.len();
    let mut dmin = f64::INFINITY;
    let mut nan = false;
    for p in w.windows(2) { let d = p[1] - p[0]; if d.is_nan() { nan = true } else if d < dmin { dmin = d } }
    if nw < 2 { return Err("ValueError: zero-size array to reduction operation minimum which has no identity".into()); }
    if nan { return Err("ValueError: cannot convert float NaN to integer".into()); }
    let nf = (4.0 / dmin).ceil();
    if !nf.is_finite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
    let n = nf as i64 + 1;
    if 2 * n + 1 <= 0 {
        // empty window (non-increasing wavelengths): nothing is valid
        return Ok((vec![f64::NAN; kc], vec![f64::NAN; kc], vec![0; kc]));
    }
    let nwin = (2 * n + 1) as usize;
    let sqrt2pi = (2.0 * std::f64::consts::PI).sqrt();
    let mut idx = vec![0usize; kc * nwin];
    let mut xs = vec![0.0f64; kc * nwin];
    let mut good = vec![false; kc * nwin];
    let mut g = vec![0.0f64; kc * nwin];
    let mut weight = vec![0.0f64; kc * nwin];
    for c in 0..kc {
        let pix = searchsorted_left(w, centers[c]) as i64;
        for q in 0..nwin {
            let ix = (pix + q as i64 - n).clamp(0, nw as i64 - 1) as usize;
            let k = c * nwin + q;
            idx[k] = ix;
            xs[k] = w[ix] - centers[c];
            good[k] = xs[k].abs() <= 4.0 && !bad[ix] && y[ix].is_finite() && e[ix].is_finite() && e[ix] > 0.0;
            let z = xs[k] / width[c];
            g[k] = (-0.5 * (z * z)).exp() / (sqrt2pi * width[c]);
        }
        for q in 1..nwin { let k = c * nwin + q; good[k] = good[k] && idx[k] != idx[k - 1]; }
        for q in 0..nwin { let k = c * nwin + q; if good[k] { weight[k] = 1.0 / e[idx[k]]; } }
    }
    let counts: Vec<i64> = (0..kc).map(|c| good[c * nwin..(c + 1) * nwin].iter().filter(|&&b| b).count() as i64).collect();
    let mut flux = vec![f64::NAN; kc];
    let mut err = vec![f64::NAN; kc];
    let mut cand: Vec<(usize, Vec<f64>, Vec<f64>)> = Vec::new();
    for c in 0..kc {
        let row = c * nwin..(c + 1) * nwin;
        let g2: Vec<f64> = g[row.clone()].iter().map(|v| v * v).collect();
        let g2g: Vec<f64> = row.clone().map(|k| if good[k] { g[k] * g[k] } else { 0.0 }).collect();
        let valid = counts[c] >= 6 && np_sum(&g2g) >= 0.6 * np_sum(&g2);
        if !valid { continue; }
        let mut aw = vec![0.0f64; nwin * 3];
        for q in 0..nwin {
            let k = c * nwin + q;
            aw[q * 3] = g[k] * weight[k];
            aw[q * 3 + 1] = 1.0 * weight[k];
            aw[q * 3 + 2] = (xs[k] / 4.0) * weight[k];
        }
        let (qm, diag, r) = np_qr_reduced_r(&aw, nwin, 3);
        let (mut dlo, mut dhi) = (diag[0], diag[0]);
        for &v in &diag[1..] {
            if v.is_nan() || dlo.is_nan() { dlo = f64::NAN } else if v < dlo { dlo = v }
            if v.is_nan() || dhi.is_nan() { dhi = f64::NAN } else if v > dhi { dhi = v }
        }
        if !(dlo > dhi * 1e-12) { continue; }
        let mc = diag.len();
        let mut proj = vec![0.0f64; mc];
        for q in 0..nwin {
            let k = c * nwin + q;
            let ywv = (if good[k] { y[idx[k]] } else { 0.0 }) * weight[k];
            for t in 0..mc { proj[t] = qm[q * mc + t] * ywv + proj[t]; }
        }
        cand.push((c, r, proj));
    }
    // np.linalg.solve / inv run on the whole stack: a singular matrix raises for all.
    let mut out = Vec::with_capacity(cand.len());
    for (c, r, proj) in &cand {
        let mut b = proj.clone();
        np_gesv(r, 3, &mut b, 1)?;
        out.push((*c, b[0]));
    }
    let mut errs = Vec::with_capacity(cand.len());
    for (c, r, _) in &cand {
        let mut eye = vec![0.0f64; 9];
        for d in 0..3 { eye[d * 3 + d] = 1.0; }
        np_gesv(r, 3, &mut eye, 3)?;
        let row0 = [eye[0], eye[3], eye[6]];
        let sq: Vec<f64> = row0.iter().map(|v| v * v).collect();
        errs.push((*c, np_sum(&sq).sqrt()));
    }
    for (c, f) in out { flux[c] = f; }
    for (c, s) in errs { err[c] = s; }
    Ok((flux, err, counts))
}

/// NumPy 2.3.5 (SSE baseline) `DOUBLE_sum_of_products_contig_contig_outstride0_two`: two-lane accumulators, blocks
/// of eight taken as muladd(a3,b3,acc) -> a2 -> a1 -> a0, a zero-padded two-lane tail, then lane0 + lane1 + out.
fn sumprod_contig_contig_outstride0(a: &[f64], b: &[f64], out: f64) -> f64 {
    let mut acc = [0.0f64; 2];
    let mut i = 0usize;
    let count = a.len();
    while count - i >= 8 {
        for l in 0..2 {
            let ab3 = a[i + 6 + l] * b[i + 6 + l] + acc[l];
            let ab2 = a[i + 4 + l] * b[i + 4 + l] + ab3;
            let ab1 = a[i + 2 + l] * b[i + 2 + l] + ab2;
            acc[l] = a[i + l] * b[i + l] + ab1;
        }
        i += 8;
    }
    while i < count {
        for l in 0..2 {
            let (x, y) = if i + l < count { (a[i + l], b[i + l]) } else { (0.0, 0.0) };
            acc[l] = x * y + acc[l];
        }
        i += 2;
    }
    (acc[0] + acc[1]) + out
}

/// The best pair of `_scan_velocity_pairs`: (coefficients, covariance row-major, chi2, [v_primary, v_secondary]).
pub type ScanBest = (Vec<f64>, Vec<f64>, f64, [f64; 2]);

/// `_scan_velocity_pairs(x, y, e, rest, sigma, grids, background)`; `background` row-major (n_pixel, n_bg).
#[allow(clippy::too_many_arguments)]
pub fn scan_velocity_pairs(x: &[f64], y: &[f64], e: &[f64], rest: [&[f64]; 2], sigma: [&[f64]; 2], grids: [&[f64]; 2],
                           background: &[f64], n_bg: usize) -> Result<Option<ScanBest>, String> {
    let m = x.len();
    let sqrt2pi = (2.0 * std::f64::consts::PI).sqrt();
    // templates[c][g] row-major (m, L_c)
    let templates: Vec<Vec<Vec<f64>>> = (0..2).map(|c| grids[c].iter().map(|&g| {
        let f = 1.0 + g / C_KMS;
        let l = rest[c].len();
        let mut t = vec![0.0f64; m * l];
        for p in 0..m { for k in 0..l {
            let sd = sigma[c][if sigma[c].len() == 1 { 0 } else { k }];
            let z = (x[p] - rest[c][k] * f) / sd;
            t[p * l + k] = (-0.5 * (z * z)).exp() / (sqrt2pi * sd);
        } }
        t
    }).collect()).collect();
    let (l0, l1) = (rest[0].len(), rest[1].len());
    let ncol = l0 + l1 + n_bg;
    let g1 = grids[1].len();
    let yw: Vec<f64> = (0..m).map(|p| y[p] / e[p]).collect();
    let mut best: Option<ScanBest> = None;
    for (i, a) in templates[0].iter().enumerate() {
        let design = |j: usize| -> Vec<f64> {
            let mut d = vec![0.0f64; m * ncol];
            for p in 0..m {
                d[p * ncol..p * ncol + l0].copy_from_slice(&a[p * l0..(p + 1) * l0]);
                d[p * ncol + l0..p * ncol + l0 + l1].copy_from_slice(&templates[1][j][p * l1..(p + 1) * l1]);
                d[p * ncol + l0 + l1..(p + 1) * ncol].copy_from_slice(&background[p * n_bg..(p + 1) * n_bg]);
            }
            d
        };
        let candidates: Vec<usize> = if g1 == 1 { vec![0] } else {
            let mut score = vec![f64::INFINITY; g1];
            for (j, sc) in score.iter_mut().enumerate() {
                let d = design(j);
                let w: Vec<f64> = (0..m * ncol).map(|q| d[q] / e[q / ncol]).collect();
                let (q, diag) = np_qr_reduced(&w, m, ncol);
                let mc = diag.len();
                let (mut dmin, mut dmax) = (diag[0], diag[0]);
                for &v in &diag[1..] {
                    if v.is_nan() || dmin.is_nan() { dmin = f64::NAN } else if v < dmin { dmin = v }
                    if v.is_nan() || dmax.is_nan() { dmax = f64::NAN } else if v > dmax { dmax = v }
                }
                if !(dmin > dmax * 1e-12) { continue; }
                let mut proj = vec![0.0f64; mc];
                for p in 0..m { for k in 0..mc { proj[k] = q[p * mc + k] * yw[p] + proj[k]; } }
                let resid: Vec<f64> = (0..m).map(|p| yw[p] - sumprod_contig_contig_outstride0(&q[p * mc..(p + 1) * mc], &proj, 0.0)).collect();
                let sq: Vec<f64> = resid.iter().map(|r| r * r).collect();
                *sc = np_sum(&sq);
            }
            // np.argmin (first NaN wins, else the first minimum)
            let am = score.iter().position(|v| v.is_nan()).unwrap_or_else(|| {
                let mut b = 0usize;
                for (k, v) in score.iter().enumerate() { if *v < score[b] { b = k; } }
                b
            });
            if score.iter().any(|v| v.is_finite()) { vec![am] } else { vec![] }
        };
        for j in candidates {
            if let Some((coef, cov, chi)) = linear(&design(j), m, ncol, y, e)? {
                if best.as_ref().is_none_or(|b| chi < b.2) {
                    best = Some((coef, cov, chi, [grids[0][i], grids[1][j]]));
                }
            }
        }
    }
    Ok(best)
}

/// `flux_lower_bound` errors with their Python exception class.
fn flb_err(e: crate::flux_lower_bound::FlbError) -> String {
    use crate::flux_lower_bound::FlbError::*;
    match e { Value(s) => format!("ValueError: {s}"), FloatingPoint(s) => format!("FloatingPointError: {s}"), LinAlg(s) => format!("LinAlgError: {s}") }
}

/// `_bounded_joint` result: (coeff[:n], covariance[:n,:n] row-major, chi, velocity, flags).
pub type BoundedJoint = (Vec<f64>, Vec<f64>, f64, [f64; 2], Vec<i64>);

/// `_bounded_joint(x, y, e, rest, sigma, grids, background, scale, pixel_step, scipy_velocity=)`.
#[allow(clippy::too_many_arguments)]
pub fn bounded_joint(x: &[f64], y: &[f64], e: &[f64], rest: [&[f64]; 2], sigma: [&[f64]; 2], grids: [&[f64]; 2],
                     background: &[f64], n_bg: usize, scale: f64, pixel_step: f64, scipy_velocity: bool)
                     -> Result<Option<BoundedJoint>, String> {
    use crate::flux_lower_bound::{bounded_coefficients, coefficient_covariance, line_limits};
    let m = x.len();
    let widths: Vec<f64> = sigma[0].iter().chain(sigma[1]).copied().collect();
    let rest_all: Vec<f64> = rest[0].iter().chain(rest[1]).copied().collect();
    let n = rest_all.len();
    let labels: Vec<usize> = std::iter::repeat_n(0usize, sigma[0].len()).chain(std::iter::repeat_n(1usize, sigma[1].len())).collect();
    let ncol = n + n_bg;
    let yw: Vec<f64> = (0..m).map(|p| y[p] / e[p]).collect();
    let sqrt2pi = (2.0 * std::f64::consts::PI).sqrt();
    type Eval = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<bool>, Vec<f64>, Vec<f64>);
    let evaluate = |velocity: &[f64; 2]| -> Result<Eval, String> {
        let centers: Vec<f64> = (0..n).map(|k| rest_all[k] * (1.0 + velocity[labels[k]] / C_KMS)).collect();
        let mut weighted = vec![0.0f64; m * ncol];
        for p in 0..m {
            for k in 0..n {
                let z = (x[p] - centers[k]) / widths[k];
                weighted[p * ncol + k] = ((-0.5 * (z * z)).exp() / (sqrt2pi * widths[k])) / e[p];
            }
            for b in 0..n_bg { weighted[p * ncol + n + b] = background[p * n_bg + b] / e[p]; }
        }
        let (lower, upper_flag) = line_limits(x, y, e, &centers, &widths, pixel_step, scale).map_err(flb_err)?;
        let mut lb = lower.clone();
        lb.extend(std::iter::repeat_n(f64::NEG_INFINITY, n_bg));
        let (coef, active) = bounded_coefficients(&weighted, m, ncol, &yw, &lb).map_err(flb_err)?;
        let model = matmul(&weighted, m, ncol, &coef, 1);
        let residual: Vec<f64> = (0..m).map(|p| model[p] - yw[p]).collect();
        Ok((residual, weighted, coef, active, lower, upper_flag))
    };
    let candidates: Vec<[f64; 2]> = if scipy_velocity {
        let lo = [grids[0][0], grids[1][0]];
        let hi = [grids[0][grids[0].len() - 1], grids[1][grids[1].len() - 1]];
        let free: Vec<usize> = (0..2).filter(|&c| hi[c] > lo[c]).collect();
        let mut velocity = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
        if !free.is_empty() {
            let x0: Vec<f64> = free.iter().map(|&c| velocity[c]).collect();
            let lbf: Vec<f64> = free.iter().map(|&c| lo[c]).collect();
            let ubf: Vec<f64> = free.iter().map(|&c| hi[c]).collect();
            let base = velocity;
            let opt = crate::lsq_trf::least_squares(|trial: &[f64]| {
                let mut cand = base;
                for (q, &c) in free.iter().enumerate() { cand[c] = trial[q]; }
                evaluate(&cand).map(|r| r.0).map_err(crate::lsq_trf::LsqError::Fun)
            }, &x0, &lbf, &ubf).map_err(|e| match e {
                crate::lsq_trf::LsqError::Value(s) => format!("ValueError: {s}"),
                crate::lsq_trf::LsqError::LinAlg(s) => format!("LinAlgError: {s}"),
                crate::lsq_trf::LsqError::Fun(s) => s,
            })?;
            if !opt.success { return Ok(None); }
            for (q, &c) in free.iter().enumerate() { velocity[c] = opt.x[q]; }
        }
        vec![velocity]
    } else {
        grids[0].iter().flat_map(|&a| grids[1].iter().map(move |&b| [a, b])).collect()
    };
    let mut best: Option<(f64, [f64; 2], Eval)> = None;
    for velocity in candidates {
        let ev = evaluate(&velocity)?;
        let chi = matmul(&ev.0, 1, m, &ev.0, 1)[0];
        if best.as_ref().is_none_or(|b| chi < b.0) { best = Some((chi, velocity, ev)); }
    }
    let Some((chi, velocity, (_, design, coeff, active, lower, upper_flag))) = best else { return Ok(None) };
    let mut covariance = vec![f64::NAN; ncol * ncol];
    let free: Vec<usize> = (0..ncol).filter(|&k| !active[k]).collect();
    let sub: Vec<f64> = (0..m).flat_map(|p| free.iter().map(move |&k| (p, k))).map(|(p, k)| design[p * ncol + k]).collect();
    if let Some(cond) = coefficient_covariance(&sub, m, free.len()).map_err(flb_err)? {
        let f = free.len();
        for (a, &ka) in free.iter().enumerate() { for (b, &kb) in free.iter().enumerate() { covariance[ka * ncol + kb] = cond[a * f + b]; } }
    }
    if active.iter().any(|&a| a) {
        if let Some(unc) = coefficient_covariance(&design, m, ncol).map_err(flb_err)? {
            for k in (0..ncol).filter(|&k| active[k]) { covariance[k * ncol + k] = unc[k * ncol + k]; }
        }
    }
    let flags = crate::local_candidates::flags_for_flux::flags_for_flux(&coeff[..n], &lower, &upper_flag, &active[..n]);
    let cov_n: Vec<f64> = (0..n).flat_map(|r| covariance[r * ncol..r * ncol + n].to_vec()).collect();
    Ok(Some((coeff[..n].to_vec(), cov_n, chi, velocity, flags)))
}

/// `joint_fit` result: (flux[:n], cov[:n,:n] row-major, chi, vel, edge, flags (bounded path only)).
pub type JointFit = (Vec<f64>, Vec<f64>, f64, [f64; 2], bool, Option<Vec<i64>>);

/// `joint_fit(w, y, e, bad, rest, sigma, v, win, padding, full_grid=, flux_lower_nsigma=, scipy_velocity=)`.
#[allow(clippy::too_many_arguments)]
pub fn joint_fit(w: &[f64], y: &[f64], e: &[f64], bad: &[bool], rest: [&[f64]; 2], sigma: [&[f64]; 2], v: [f64; 2], win: [f64; 2],
                 padding: f64, full_grid: bool, flux_lower_nsigma: Option<f64>, scipy_velocity: bool) -> Result<Option<JointFit>, String> {
    use crate::local_candidates::velocity_grid::velocity_grid;
    let fine: Vec<Vec<f64>> = (0..2).map(|c| velocity_grid(v[c], win[c], 0.5)).collect();
    let take = crate::local_candidates::joint_pixels::joint_pixels(w, y, e, bad, rest[0], &fine[0], rest[1], &fine[1], padding);
    let idx: Vec<usize> = (0..w.len()).filter(|&k| take[k] != 0).collect();
    let x: Vec<f64> = idx.iter().map(|&k| w[k]).collect();
    let yy: Vec<f64> = idx.iter().map(|&k| y[k]).collect();
    let ee: Vec<f64> = idx.iter().map(|&k| e[k]).collect();
    let n = rest[0].len() + rest[1].len();
    if x.len() <= n + 2 { return Ok(None); }
    let mean = np_sum(&x) / x.len() as f64;
    let (mut lo, mut hi) = (x[0], x[0]);
    for &t in &x { if t < lo { lo = t } if t > hi { hi = t } }
    let ptp = hi - lo;
    let scale = if 1.0 > ptp { 1.0 } else { ptp };
    let mut background = vec![0.0f64; x.len() * 2];
    for (p, &t) in x.iter().enumerate() { background[2 * p] = 1.0; background[2 * p + 1] = (t - mean) / scale; }
    let refine = |coarse_v: [f64; 2]| -> Vec<Vec<f64>> {
        (0..2).map(|c| fine[c].iter().copied().filter(|g| (g - coarse_v[c]).abs() <= 4.0).collect()).collect()
    };
    if let Some(nsig) = flux_lower_nsigma {
        let diffs: Vec<f64> = w.windows(2).map(|p| p[1] - p[0]).collect();
        let dx = crate::npcompat::np_median(&diffs);
        let grids = if !(full_grid || scipy_velocity) {
            let cg: Vec<Vec<f64>> = (0..2).map(|c| velocity_grid(v[c], win[c], 2.0)).collect();
            let Some(coarse) = bounded_joint(&x, &yy, &ee, rest, sigma, [&cg[0], &cg[1]], &background, 2, nsig, dx, false)? else { return Ok(None) };
            refine(coarse.3)
        } else { fine.clone() };
        let Some((flux, cov, chi, vel, fbound)) = bounded_joint(&x, &yy, &ee, rest, sigma, [&grids[0], &grids[1]], &background, 2, nsig, dx,
                                                               scipy_velocity)? else { return Ok(None) };
        let edge = (0..2).any(|c| fine[c].len() > 1 && [fine[c][0], fine[c][fine[c].len() - 1]].iter().any(|&g| (vel[c] - g).abs() <= 1e-5));
        return Ok(Some((flux, cov, chi, vel, edge, Some(fbound))));
    }
    let mut grids: Vec<Vec<f64>> = fine.clone();
    if !full_grid {
        let coarse_g: Vec<Vec<f64>> = (0..2).map(|c| velocity_grid(v[c], win[c], 2.0)).collect();
        let Some(coarse) = scan_velocity_pairs(&x, &yy, &ee, rest, sigma, [&coarse_g[0], &coarse_g[1]], &background, 2)? else { return Ok(None) };
        grids = refine(coarse.3);
    }
    let Some((flux, cov, chi, vel)) = scan_velocity_pairs(&x, &yy, &ee, rest, sigma, [&grids[0], &grids[1]], &background, 2)? else { return Ok(None) };
    let edge = (0..2).any(|c| fine[c].len() > 1 && (vel[c] == fine[c][0] || vel[c] == fine[c][fine[c].len() - 1]));
    let p = flux.len();
    let cov_n: Vec<f64> = (0..n).flat_map(|r| cov[r * p..r * p + n].to_vec()).collect();
    Ok(Some((flux[..n].to_vec(), cov_n, chi, vel, edge, None)))
}

pub const LINE_IDS: [&str; 7] = ["Hbeta", "[OIII]", "[NII]", "Halpha", "[NII]", "[SII]", "[SII]"];
pub const LINE_HINTS: [f64; 7] = [4861.0, 5007.0, 6548.0, 6563.0, 6583.0, 6716.0, 6731.0];

/// `_forced_catalog(catalog)` -> the selected row indices (in `LINE_IDS` order).
pub fn forced_catalog(ids: &[String], wl: &[f64]) -> Result<Vec<usize>, String> {
    LINE_IDS.iter().zip(LINE_HINTS).map(|(name, hint)| {
        let found: Vec<usize> = (0..ids.len()).filter(|&k| ids[k] == *name && (wl[k] - hint).abs() < 2.0).collect();
        if found.len() != 1 {
            return Err(format!("ValueError: Expected one {name} entry near {hint} Å in the configured line list"));
        }
        Ok(found[0])
    }).collect()
}

/// `forced_fit` configuration (`args.multicomp_forced_*`, `args.emission_lines_file_sky`).
#[derive(Clone, Debug)]
pub struct ForcedArgs { pub anchor_sn: f64, pub anchor_dv: f64, pub k: i64, pub radius: f64, pub min_anchors: f64, pub sky_file: std::path::PathBuf }

/// `forced_fit` outputs: the table columns (keys from `line_keys`), the float32 model, the record and warnings.
#[derive(Clone, Debug)]
pub struct ForcedOut {
    pub keys: Vec<String>, pub status: Vec<i8>, pub vel: Vec<f64>, pub disp: Vec<f64>, pub count: Vec<i64>,
    pub flux: Vec<Vec<f64>>, pub error: Vec<Vec<f64>>, pub pixels: Vec<Vec<i64>>, pub model: Vec<Vec<f32>>,
    pub err_scale: f64, pub null_n: usize, pub anchor_n: i64, pub warnings: Vec<String>,
    /// The per-fibre loop (`fiber_results(fit_forced_fiber, n, fiber_workers, 'forced_secondary')`) ran: some anchor.
    pub loop_ran: bool,
}

fn np_maximum_v(a: &[f64], b: f64) -> Vec<f64> { a.iter().map(|&x| np_maximum(x, b)).collect() }

/// `forced_fit(w, res, e, bad, lsf, pt, catalog, p, s, xyz, args)` with `fiber_workers=1` (fibres in order).
/// `pt_second` is `pt['second']`; the catalog is given by its `id`/`wl` columns. `pt['forced_status']` is `out.status`.
#[allow(clippy::too_many_arguments)]
pub fn forced_fit(w: &[f64], res: &[Vec<f64>], e: &[Vec<f64>], bad: &[Vec<bool>], lsf: &[Vec<f64>], pt_second: &[bool],
                  cat_ids: &[String], cat_wl: &[f64], p: &[Vec<f64>; 5], s: &[Vec<f64>; 5], xyz: &[f64], args: &ForcedArgs)
                  -> Result<ForcedOut, String> {
    use crate::npcompat::{np_interp, np_median};
    let sel = forced_catalog(cat_ids, cat_wl)?;
    let rest: Vec<f64> = sel.iter().map(|&k| cat_wl[k]).collect();
    let ids_sel: Vec<String> = sel.iter().map(|&k| cat_ids[k].clone()).collect();
    let (v, f, ef, sigma) = (&s[0], &s[2], &s[3], &s[4]);
    let n = pt_second.len();
    let nl = rest.len();
    let xyz_ok: Vec<bool> = (0..n).map(|i| xyz[3 * i..3 * i + 3].iter().all(|t| t.is_finite())).collect();
    let qualified: Vec<bool> = (0..n).map(|i| pt_second[i] && v[i].is_finite() && ef[i] > 0.0 && f[i] >= args.anchor_sn * ef[i]
                                              && sigma[i] > 0.0 && sigma[i].is_finite()).collect();
    let mut anchors = qualified.clone();
    if anchors.iter().any(|&a| a) {
        let vq: Vec<f64> = (0..n).filter(|&i| qualified[i]).map(|i| v[i]).collect();
        let med = np_median(&vq);
        for i in 0..n { anchors[i] = anchors[i] && (v[i] - med).abs() <= args.anchor_dv; }
    }
    let mut vel = vec![f64::NAN; n];
    let mut disp = vec![f64::NAN; n];
    let mut count = vec![0i64; n];
    let mut status = vec![0i8; n];
    let mut flux = vec![vec![f64::NAN; nl]; n];
    let mut error = vec![vec![f64::NAN; nl]; n];
    let mut pixels = vec![vec![0i64; nl]; n];
    let mut model = vec![vec![0.0f32; w.len()]; n];
    let mut null: Vec<f64> = Vec::new();
    let mut warnings = Vec::new();
    let any_anchor = anchors.iter().any(|&a| a);
    if any_anchor {
        let va: Vec<f64> = (0..n).filter(|&i| anchors[i]).map(|i| v[i]).collect();
        let sa: Vec<f64> = (0..n).filter(|&i| anchors[i]).map(|i| sigma[i]).collect();
        let (mv, ms) = (np_median(&va), np_median(&sa));
        vel.iter_mut().for_each(|x| *x = mv);
        disp.iter_mut().for_each(|x| *x = ms);
        status.iter_mut().for_each(|x| *x = 3);
        let spatial: Vec<usize> = (0..n).filter(|&i| anchors[i] && xyz_ok[i]).collect();
        if !spatial.is_empty() {
            let k = (args.k).min(spatial.len() as i64).max(0) as usize;
            let rad = crate::local_candidates::chord::chord(&[args.radius / 3600.0])[0];
            for i in (0..n).filter(|&i| xyz_ok[i]) {
                let mut d: Vec<(f64, usize)> = spatial.iter().enumerate()
                    .map(|(q, &sidx)| (sqeuclidean(&xyz[3 * sidx..3 * sidx + 3], &xyz[3 * i..3 * i + 3]), q)).collect();
                d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
                let close: Vec<usize> = d[..k].iter().filter(|(d2, _)| d2.sqrt() <= rad).map(|&(_, q)| q).collect();
                count[i] = close.len() as i64;
                if count[i] as f64 >= args.min_anchors {
                    let vv: Vec<f64> = close.iter().map(|&q| v[spatial[q]]).collect();
                    let ss: Vec<f64> = close.iter().map(|&q| sigma[spatial[q]]).collect();
                    vel[i] = np_median(&vv);
                    disp[i] = np_median(&ss);
                    status[i] = 2;
                }
            }
        }
        for i in 0..n { if pt_second[i] { status[i] = 1; } }
        let text = std::fs::read_to_string(&args.sky_file).map_err(|e| format!("FileNotFoundError: {e}"))?;
        let mut sky = Vec::new();
        for t in text.lines() {
            if t.trim().is_empty() || t.trim_start().starts_with('#') { continue; }
            let tok = t.split_whitespace().next().unwrap_or("");
            sky.push(tok.parse::<f64>().map_err(|_| format!("ValueError: could not convert string to float: '{tok}'"))?);
        }
        let mut null_grid: Vec<f64> = w.iter().copied().filter(|&x| x >= 6450.0 && x <= 6700.0).collect();
        if !sky.is_empty() {
            null_grid.retain(|&g| {
                let mut m = f64::INFINITY;
                let mut nan = false;
                for &sk in &sky { let d = (g - sk).abs(); if d.is_nan() { nan = true } else if d < m { m = d } }
                !nan && m > 5.0
            });
        }
        for i in 0..n {
            let centers: Vec<f64> = rest.iter().map(|r| r * (1.0 + vel[i] / C_KMS)).collect();
            let widths = np_maximum_v(&np_interp(&centers, w, &lsf[i]), disp[i]);
            let (fitted, unc, npx) = fit_fixed(w, &res[i], &e[i], &bad[i], &centers, &widths)?;
            let ok: Vec<usize> = (0..nl).filter(|&k| fitted[k].is_finite()).collect();
            let row_model = if ok.is_empty() { None } else {
                let (cs, ws): (Vec<f64>, Vec<f64>) = ok.iter().map(|&k| (centers[k], widths[k])).unzip();
                let prof = crate::local_candidates::profiles::profiles(w, &cs, &ws);
                let fo: Vec<f64> = ok.iter().map(|&k| fitted[k]).collect();
                Some(matmul(&prof, w.len(), ok.len(), &fo, 1))
            };
            let pc: Vec<f64> = rest.iter().map(|r| r * (1.0 + p[0][i] / C_KMS)).collect();
            let pw = np_maximum_v(&np_interp(&pc, w, &lsf[i]), p[4][i]);
            let mut samples = Vec::new();
            if pw.iter().all(|x| x.is_finite()) {
                let exclude: Vec<f64> = centers.iter().chain(&pc).copied().collect();
                let extents: Vec<f64> = widths.iter().chain(&pw).copied().collect();
                let nc: Vec<f64> = null_grid.iter().copied()
                    .filter(|&g| exclude.iter().zip(&extents).all(|(&x, &ext)| (g - x).abs() > 4.0 + 3.0 * ext)).collect();
                let nw = np_maximum_v(&np_interp(&nc, w, &lsf[i]), disp[i]);
                let (nf, ne, _) = fit_fixed(w, &res[i], &e[i], &bad[i], &nc, &nw)?;
                for k in 0..nc.len() { if nf[k].is_finite() && ne[k] > 0.0 { samples.push(nf[k] / ne[k]); } }
            }
            flux[i] = fitted; error[i] = unc; pixels[i] = npx;
            match row_model { None => status[i] = -1, Some(m) => model[i] = m.iter().map(|&x| x as f32).collect() }
            null.extend(samples);
        }
    }
    let mut scale = f64::NAN;
    if null.len() >= 100 {
        let med = np_median(&null);
        let dev: Vec<f64> = null.iter().map(|x| (x - med).abs()).collect();
        scale = 1.4826 * np_median(&dev);
        if scale > 0.0 && scale.is_finite() {
            for row in error.iter_mut() { for x in row.iter_mut() { *x *= scale; } }
        } else {
            scale = f64::NAN;
            warnings.push("Degenerate forced-secondary null scale; errors unscaled".to_string());
        }
    } else if any_anchor {
        warnings.push("Fewer than 100 forced-secondary null measurements; errors unscaled".to_string());
    }
    let keys = crate::strong_priority::line_keys(&ids_sel, &rest);
    Ok(ForcedOut { keys, status, vel, disp, count, flux, error, pixels, model, err_scale: scale, null_n: null.len(),
                   anchor_n: anchors.iter().filter(|&&a| a).count() as i64, warnings, loop_ran: any_anchor })
}

/// `refinement_errors(w, gas, error, bad, rest, widths, starts, windows, padding, flux, velocity, at_floor, chi,
/// sequential)` -> (e_new (3, n), e_linear (3, n), e_seq (3, n), dof); `sequential` = (flux, velocity per line).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn refinement_errors(w: &[f64], gas: &[f64], error: &[f64], bad: &[bool], rest: [&[f64]; 2], widths: [&[f64]; 2], starts: [f64; 2],
                         windows: [f64; 2], padding: f64, flux: &[f64], velocity: &[f64; 2], at_floor: &[bool], chi: f64,
                         sequential: (&[f64], &[f64])) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, i64), String> {
    use crate::local_candidates::velocity_grid::velocity_grid;
    let grids: Vec<Vec<f64>> = (0..2).map(|c| velocity_grid(starts[c], windows[c], 0.5)).collect();
    let take = crate::local_candidates::joint_pixels::joint_pixels(w, gas, error, bad, rest[0], &grids[0], rest[1], &grids[1], padding);
    let idx: Vec<usize> = (0..w.len()).filter(|&k| take[k] != 0).collect();
    let x: Vec<f64> = idx.iter().map(|&k| w[k]).collect();
    let e: Vec<f64> = idx.iter().map(|&k| error[k]).collect();
    let labels: Vec<usize> = std::iter::repeat_n(0usize, rest[0].len()).chain(std::iter::repeat_n(1usize, rest[1].len())).collect();
    let wavelengths: Vec<f64> = rest[0].iter().chain(rest[1]).copied().collect();
    let wd: Vec<f64> = widths[0].iter().chain(widths[1]).copied().collect();
    let diffs: Vec<f64> = w.windows(2).map(|p| p[1] - p[0]).collect();
    let dx = crate::npcompat::np_median(&diffs);
    let free = [windows[0] > 0.0, windows[1] > 0.0];
    let (e_new, e_linear, dof) = crate::joint_uncertainty::joint_errors(&x, &e, &wavelengths, &wd, flux, velocity, &labels, &free, at_floor, dx, chi)?;
    let (seq_flux, seq_velocity) = sequential;
    let nl = wavelengths.len();
    let sv = |k: usize| seq_velocity[if seq_velocity.len() == 1 { 0 } else { k }];
    let seq_centers: Vec<f64> = (0..nl).map(|k| wavelengths[k] * (1.0 + sv(k) / C_KMS)).collect();
    let prof = crate::local_candidates::profiles::profiles(&x, &seq_centers, &wd);
    let seq_model = matmul(&prof, x.len(), nl, seq_flux, 1);
    let sq: Vec<f64> = (0..x.len()).map(|q| { let r = (gas[idx[q]] - seq_model[q]) / e[q]; r * r }).collect();
    let seq_chi = np_sum(&sq);
    let e_seq = crate::local_candidates::analytic_errors::analytic_errors(&x, &e, &seq_centers, &wd, seq_flux, dx, seq_chi,
                                                                          (x.len() as i64 - 3 * nl as i64) as f64);
    Ok((e_new, e_linear, e_seq, dof))
}

/// `doublet_ratios` configuration: `args.oii_doublet_ratio` / `args.sii_doublet_ratio` (None = default bounds).
#[derive(Clone, Copy, Debug, Default)]
pub struct DoubletArgs { pub oii: Option<(f64, f64)>, pub sii: Option<(f64, f64)> }

/// `doublet_ratios(rest, args)` -> {numerator: (denominator, low, high)} in insertion order; Err is Python's ValueError.
pub fn doublet_ratios(rest: &[f64], args: &DoubletArgs) -> Result<Vec<(usize, (usize, f64, f64))>, String> {
    let (ol, oh) = args.oii.map_or((None, None), |(a, b)| (Some(a), Some(b)));
    let (sl, sh) = args.sii.map_or((None, None), |(a, b)| (Some(a), Some(b)));
    match crate::local_candidates::doublet_ratios::doublet_ratios(rest, ol, oh, sl, sh) {
        Some((num, den, lo, hi)) => Ok((0..num.len()).map(|q| (num[q] as usize, (den[q] as usize, lo[q], hi[q]))).collect()),
        None => {
            let bad = |b: Option<(f64, f64)>, d: (f64, f64)| { let (l, h) = b.unwrap_or(d); !(l.is_finite() && h.is_finite() && 0.0 < l && l < h) };
            let key = if bad(args.oii, (0.35, 1.50)) { "oii_doublet_ratio" } else { "sii_doublet_ratio" };
            Err(format!("ValueError: {key} requires two increasing positive bounds"))
        }
    }
}

/// `overlapping_pair` configuration.
#[derive(Clone, Copy, Debug)]
pub struct OverlapArgs { pub doublets: DoubletArgs, pub pek_fit_padding: f64, pub pek_flux_lower_nsigma: Option<f64> }

/// `overlapping_pair` result: (candidates, fitted_widths, result tuple, missing secondary).
#[derive(Clone, Debug)]
pub struct OverlapPair {
    pub candidates: [Vec<usize>; 2], pub fitted_widths: [Vec<f64>; 2],
    pub flux: Vec<f64>, pub covariance: Vec<f64>, pub chi2: f64, pub speed: [f64; 2], pub edge: bool,
    pub fbound: Vec<i8>, pub rbound: Vec<i8>, pub e_vel: Vec<f64>, pub e_disp: Vec<f64>, pub missing_secondary: bool,
}

/// `overlapping_pair(w, gas, error, bad, lsf, rest, group, subset, widths, starts, windows, args)`.
#[allow(clippy::too_many_arguments)]
pub fn overlapping_pair(w: &[f64], gas: &[f64], error: &[f64], bad: &[bool], lsf: &[f64], rest: &[f64], group: &[usize],
                        subset: [&[usize]; 2], widths: [&[f64]; 2], starts: [f64; 2], windows: [f64; 2], args: &OverlapArgs)
                        -> Result<Option<OverlapPair>, String> {
    use crate::linked_lines::{fit_linked_lines, LinkedError, LinkedOptions};
    use crate::npcompat::np_interp;
    let lines: Vec<f64> = group.iter().map(|&g| rest[g]).collect();
    let ratios = doublet_ratios(&lines, &args.doublets)?;
    if ratios.is_empty() { return Ok(None); }
    let ng = lines.len();
    let centers: Vec<[f64; 2]> = lines.iter().map(|&l| [l * (1.0 + starts[0] / C_KMS), l * (1.0 + starts[1] / C_KMS)]).collect();
    let mut sigmas = vec![[0.0f64; 2]; ng];
    for c in 0..2 {
        let cc: Vec<f64> = centers.iter().map(|x| x[c]).collect();
        let ins = np_interp(&cc, w, lsf);
        for k in 0..ng { sigmas[k][c] = ins[k].hypot(cc[k] * 30.0 / C_KMS); }
    }
    for c in 0..2 {
        let pos: Vec<usize> = subset[c].iter().map(|idx| group.iter().rposition(|g| g == idx).ok_or(format!("KeyError: {idx}")))
            .collect::<Result<_, _>>()?;
        for (q, &p) in pos.iter().enumerate() { sigmas[p][c] = widths[c][q]; }
    }
    let radius_factor = (-2.0 * 0.1f64.ln()).sqrt();
    let valid: Vec<bool> = (0..w.len()).map(|q| !bad[q] && gas[q].is_finite() && error[q].is_finite() && error[q] > 0.0).collect();
    let inside = |q: usize, k: usize, c: usize| {
        let pr = radius_factor * sigmas[k][c];
        w[q] > centers[k][c] - pr && w[q] < centers[k][c] + pr
    };
    let mut active: Vec<usize> = Vec::new();
    for &(num, (den, _, _)) in &ratios {
        let both = [group[num], group[den]];
        let measured_pair = (0..2).all(|c| both.iter().all(|b| subset[c].contains(b)));
        let overlaps = (0..w.len()).any(|q| valid[q] && ((inside(q, num, 0) && inside(q, den, 1)) || (inside(q, den, 0) && inside(q, num, 1))));
        if measured_pair || overlaps { active.extend(both); }
    }
    if active.is_empty() { return Ok(None); }
    let union = |a: &[usize]| { let mut u: Vec<usize> = a.iter().chain(&active).copied().collect(); u.sort_unstable(); u.dedup(); u };
    let candidates = [union(subset[0]), union(subset[1])];
    let lengths = [candidates[0].len(), candidates[1].len()];
    let mut bounds: Vec<(i64, (i64, f64, f64))> = Vec::new();
    let mut offset = 0usize;
    for cand in &candidates {
        let rr: Vec<f64> = cand.iter().map(|&k| rest[k]).collect();
        for (nn, (d, lo, hi)) in doublet_ratios(&rr, &args.doublets)? {
            let key = (offset + nn) as i64;
            let val = ((offset + d) as i64, lo, hi);
            match bounds.iter_mut().find(|e| e.0 == key) { Some(e) => e.1 = val, None => bounds.push((key, val)) }
        }
        offset += cand.len();
    }
    let labels: Vec<i64> = std::iter::repeat_n(0i64, lengths[0]).chain(std::iter::repeat_n(1i64, lengths[1])).collect();
    let fixed: Vec<(i64, f64)> = (0..2).filter(|&i| windows[i] <= 0.0).map(|i| (i as i64, starts[i])).collect();
    let all_rest: Vec<f64> = candidates.iter().flatten().map(|&k| rest[k]).collect();
    let mut o = LinkedOptions::new(starts[0]);
    o.velocity_groups = Some(labels.clone());
    o.dispersion_groups = Some(labels.clone());
    o.bad_pixel_mask = Some(bad.to_vec());
    o.component_velocity_starts = vec![(0, starts[0]), (1, starts[1])];
    o.component_velocity_bounds = (0..2).filter(|&i| !fixed.iter().any(|e| e.0 == i as i64))
        .map(|i| (i as i64, (starts[i] - windows[i], starts[i] + windows[i]))).collect();
    o.fixed_velocities = fixed;
    o.background_degree = 1;
    o.fit_padding = args.pek_fit_padding;
    o.bounded_ratios = bounds;
    o.flux_lower_nsigma = args.pek_flux_lower_nsigma;
    let fitted = fit_linked_lines(w, gas, error, &all_rest, lsf, &o).map_err(|e| match e {
        LinkedError::Value(s) => format!("ValueError: {s}"), LinkedError::Index(s) => format!("IndexError: {s}"),
        LinkedError::Unsupported(s) => format!("Unsupported: {s}"),
    })?;
    if !fitted.success { return Ok(None); }
    let missing: Vec<bool> = (0..2).flat_map(|c| candidates[c].iter().map(move |k| !subset[c].contains(k))).collect();
    let sig = |i: usize| fitted.e_flux[i].is_finite() && fitted.e_flux[i] > 0.0 && fitted.flux[i] >= 3.0 * fitted.e_flux[i];
    if (0..missing.len()).any(|i| missing[i] && !sig(i)) { return Ok(None); }
    let speed = [fitted.vel[0], fitted.vel[lengths[0]]];
    let fitted_widths = [fitted.disp[..lengths[0]].to_vec(), fitted.disp[lengths[0]..].to_vec()];
    let nt = all_rest.len();
    let mut covariance = vec![0.0f64; nt * nt];
    for i in 0..nt { covariance[i * nt + i] = fitted.e_flux[i] * fitted.e_flux[i]; }
    let edge = (0..2).any(|c| windows[c] > 0.0 && { let a = (speed[c] - starts[c]).abs(); (a - windows[c]).abs() <= 1e-08 + 1e-05 * windows[c].abs() });
    let rbound = fitted.rbound.clone().ok_or("KeyError: 'rbound'")?;
    Ok(Some(OverlapPair {
        candidates, fitted_widths, flux: fitted.flux.clone(), covariance, chi2: fitted.chi2, speed, edge,
        fbound: fitted.fbound.clone().unwrap_or_else(|| vec![-1; nt]), rbound, e_vel: fitted.e_vel.clone(),
        e_disp: fitted.e_disp.clone(), missing_secondary: missing[lengths[0]..].iter().any(|&m| m),
    }))
}

// ---------------------------------------------------------------------------------------------------------------
// Table bookkeeping (astropy Table semantics on `strong_priority::MTable`)
// ---------------------------------------------------------------------------------------------------------------

use crate::strong_priority::{MCol, MData, MTable};

pub const HA: &str = "Halpha_6562.85";

fn has(t: &MTable, name: &str) -> bool { t.cols.iter().any(|c| c.name == name) }

/// `table[name][row]` as float (the raw stored value, as `np.asarray` sees it).
fn tget(t: &MTable, name: &str, row: usize) -> Result<f64, String> {
    let c = t.get(name).ok_or(format!("KeyError: {name}"))?;
    Ok(match &c.data {
        MData::F64(v) => v[row], MData::F32(v) => v[row] as f64, MData::I64(v) => v[row] as f64,
        MData::Bool(v) => v[row] as i64 as f64, MData::Str(_) => return Err(format!("ValueError: text column {name}")),
    })
}

/// `table[name][row]` with the masked-element truthiness of `np.isfinite(...)` (masked -> not finite).
fn tget_finite(t: &MTable, name: &str, row: usize) -> Result<Option<f64>, String> {
    let c = t.get(name).ok_or(format!("KeyError: {name}"))?;
    if c.mask.as_ref().is_some_and(|m| m[row]) { return Ok(None); }
    let v = tget(t, name, row)?;
    Ok(if v.is_finite() { Some(v) } else { None })
}

/// `table[name][row] = value` with NumPy casting into the column dtype.
fn tset(t: &mut MTable, name: &str, row: usize, value: f64) -> Result<(), String> {
    let c = t.cols.iter_mut().find(|c| c.name == name).ok_or(format!("KeyError: {name}"))?;
    match &mut c.data {
        MData::F64(v) => v[row] = value,
        MData::F32(v) => v[row] = value as f32,
        MData::I64(v) => v[row] = value as i64,
        MData::Bool(v) => v[row] = value != 0.0,
        MData::Str(_) => return Err(format!("ValueError: float into text column {name}")),
    }
    if let Some(m) = &mut c.mask { m[row] = false; }
    Ok(())
}

/// `if name not in table.colnames: table[name] = np.full(len(table), np.nan)`.
fn ensure_nan(t: &mut MTable, name: &str) {
    if !has(t, name) { let n = t.len; t.cols.push(MCol { name: name.to_string(), data: MData::F64(vec![f64::NAN; n]), mask: None }); }
}

/// `if name not in table.colnames: table[name] = np.full(len(table), -1, dtype=intN)` (stored as I64).
fn ensure_minus1(t: &mut MTable, name: &str) {
    if !has(t, name) { let n = t.len; t.cols.push(MCol { name: name.to_string(), data: MData::I64(vec![-1; n]), mask: None }); }
}

/// `rows` argument of `spectrum_columns`: `slice(None)` or an integer index array (`np.flatnonzero(...)`).
#[derive(Clone, Debug)]
pub enum Rows { All, Index(Vec<usize>) }

/// `spectrum_columns(table, suffix, n, rows)` -> five rows (vel, e_vel, flux, e_flux, disp) of length `n`;
/// `data[j, rows] = np.asarray(table[key], float)` with NumPy broadcasting (length-1 columns broadcast).
pub fn spectrum_columns(table: Option<&MTable>, suffix: &str, n: usize, rows: &Rows) -> Result<[Vec<f64>; 5], String> {
    let mut data: [Vec<f64>; 5] = std::array::from_fn(|_| vec![f64::NAN; n]);
    if let Some(t) = table {
        for (j, name) in ["vel", "e_vel", "flux", "e_flux", "disp"].iter().enumerate() {
            let key = format!("{name}_{HA}{suffix}");
            if has(t, &key) {
                let dst: Vec<usize> = match rows { Rows::All => (0..n).collect(), Rows::Index(ix) => ix.clone() };
                if let Some(&bad) = dst.iter().find(|&&d| d >= n) {
                    return Err(format!("IndexError: index {bad} is out of bounds for axis 1 with size {n}"));
                }
                if t.len != dst.len() && t.len != 1 {
                    return Err(format!("ValueError: shape mismatch: value array of shape ({},) could not be broadcast to indexing result of shape ({},)", t.len, dst.len()));
                }
                for (r, &d) in dst.iter().enumerate() { data[j][d] = tget(t, &key, if t.len == 1 { 0 } else { r })?; }
            }
        }
    }
    Ok(data)
}

/// `table[backup][row] = table[name][row]`; a masked source element is refused (astropy would store its fill).
fn copy_elem(t: &mut MTable, name: &str, backup: &str, row: usize) -> Result<(), String> {
    if t.get(name).and_then(|c| c.mask.as_ref()).is_some_and(|m| m[row]) {
        return Err(format!("Unsupported: masked element {name}[{row}] copied to {backup}"));
    }
    let old = tget(t, name, row)?;
    tset(t, backup, row, old)
}

/// `store_measurement(table, idx, suffix, key, flux, error, velocity, continuum)`.
#[allow(clippy::too_many_arguments)]
pub fn store_measurement(table: &mut MTable, idx: usize, suffix: &str, key: &str, flux: f64, error: f64, velocity: f64,
                         continuum: &dyn Fn(f64) -> f64) -> Result<(), String> {
    let rest: f64 = key.rsplit_once('_').map(|x| x.1).unwrap_or("").parse()
        .map_err(|_| format!("ValueError: could not convert string to float: '{key}'"))?;
    let center = rest * (1.0 + velocity / C_KMS);
    let level = continuum(center);
    let ok = level.is_finite() && level.abs() > 1e-20;
    let columns = [("flux", flux), ("e_flux", error), ("vel", velocity),
                   ("EW", if ok { -flux / level.abs() } else { f64::NAN }), ("e_EW", if ok { error / level.abs() } else { f64::NAN })];
    for (field, value) in columns {
        let name = format!("{field}_{key}{suffix}");
        let backup = format!("{name}_seq");
        ensure_nan(table, &name);
        ensure_nan(table, &backup);
        copy_elem(table, &name, &backup, idx)?;
        tset(table, &name, idx, value)?;
    }
    Ok(())
}

/// `store_refinement_errors(table, row, suffix, key, values, raw, sequential)` (three entries each).
pub fn store_refinement_errors(table: &mut MTable, row: usize, suffix: &str, key: &str, values: [f64; 3], raw: [f64; 3],
                               sequential: [f64; 3]) -> Result<(), String> {
    for (q, field) in ["e_flux", "e_vel", "e_disp"].iter().enumerate() {
        let name = format!("{field}_{key}{suffix}");
        for (column, entry) in [(format!("{name}_raw"), raw[q]), (format!("{name}_analytic_seq"), sequential[q])] {
            ensure_nan(table, &column);
            tset(table, &column, row, entry)?;
        }
        if *field == "e_flux" { continue; }
        ensure_nan(table, &name);
        let backup = format!("{name}_seq");
        ensure_nan(table, &backup);
        copy_elem(table, &name, &backup, row)?;
        tset(table, &name, row, values[q])?;
    }
    Ok(())
}

/// `refine` configuration (`args.*`).
#[derive(Clone, Debug)]
pub struct RefineArgs {
    pub multicomp_refine_dv: f64, pub pek_max_cluster_span: f64, pub pek_max_adjacent_distance: f64, pub pek_fit_padding: f64,
    pub pek_flux_lower_nsigma: Option<f64>, pub multicomp_scipy_experiment: bool, pub multicomp_analytic_errors: bool,
    pub joint_flux_error_scale: Option<f64>, pub joint_flux_error_systematic: Option<f64>, pub doublets: DoubletArgs,
}

/// The `pt` columns written by `refine`, and its QA table rows (id, cluster, chi2, vbound, p_min, p_max, s_min, s_max).
#[derive(Clone, Debug, Default)]
pub struct RefineOut {
    pub refined: Vec<i8>, pub refine_vwin: Vec<[f64; 2]>, pub refine_dv: Vec<f64>, pub refine_rho_halpha: Vec<f64>,
    pub refine_vbound: Vec<bool>, pub refine_vcap: Vec<bool>,
    pub qa: Vec<(String, i64, f64, bool, f64, f64, f64, f64)>,
    pub progress: Vec<(String, &'static str)>,
}

enum Res { Joint(JointFit), Overlap(OverlapPair) }

/// `refine(w, gas, e, bad, stellar, pt, catalog, tab_best, tab_pek, second, p, s, win, capped, args, lsf=)`.
/// `pt_id`, `pt_second`, `pt_second_vel_det` are the `pt` columns; `second` holds the secondary BEST/PEK tables.
#[allow(clippy::too_many_arguments)]
pub fn refine(w: &[f64], gas: &[Vec<f64>], e: &[Vec<f64>], bad: &[Vec<bool>], stellar: &[Vec<f64>], pt_id: &[String], pt_second: &[bool],
              pt_second_vel_det: Option<&[f64]>, cat_ids: &[String], cat_wl: &[f64], tab_best: &mut MTable, mut tab_pek: Option<&mut MTable>,
              mut sec: Option<&mut MTable>, mut pek: Option<&mut MTable>, p: &[Vec<f64>; 5], s: &[Vec<f64>; 5], win: &[[f64; 2]],
              capped: &[bool], args: &RefineArgs, lsf: Option<&[Vec<f64>]>) -> Result<RefineOut, String> {
    let (scale, systematic) = crate::local_candidates::joint_flux_calibration::joint_flux_calibration(args.joint_flux_error_scale, args.joint_flux_error_systematic)
        .ok_or("ValueError: Joint flux error scale must be positive and systematic fraction non-negative")?;
    let keys = crate::strong_priority::line_keys(cat_ids, cat_wl);
    let rest = cat_wl.to_vec();
    let n = pt_second.len();
    let mut v: Vec<[f64; 2]> = (0..n).map(|i| [p[0][i], s[0][i]]).collect();
    if let (Some(_), Some(det)) = (lsf, pt_second_vel_det) {
        for i in 0..n { if !v[i][1].is_finite() { v[i][1] = det[i]; } }
    }
    let dv: Vec<f64> = v.iter().map(|x| (x[0] - x[1]).abs()).collect();
    let eligible: Vec<bool> = (0..n).map(|i| pt_second[i] && dv[i].is_finite() && dv[i] < args.multicomp_refine_dv).collect();
    let mut flags = vec![0i8; n];
    let mut edges = vec![false; n];
    let mut rho = vec![f64::NAN; n];
    let mut out = RefineOut::default();
    let ov_args = OverlapArgs { doublets: args.doublets, pek_fit_padding: args.pek_fit_padding, pek_flux_lower_nsigma: args.pek_flux_lower_nsigma };
    if let Some(sec_t) = sec.as_deref_mut() {
        let id_fib = |t: &MTable| -> Result<Vec<i64>, String> { Ok(t.get("id_fib").ok_or("KeyError: id_fib")?.as_float()?.iter().map(|&x| x as i64).collect()) };
        let sec_ids = id_fib(sec_t)?;
        let inverse = |i: usize| sec_ids.iter().rposition(|&x| x == i as i64);
        let pek_ids = match pek.as_deref() { Some(t) => id_fib(t)?, None => vec![] };
        let pek_index = |i: usize| pek_ids.iter().rposition(|&x| x == i as i64);
        let groups = crate::pek_tools::clusters(cat_wl, args.pek_max_cluster_span, args.pek_max_adjacent_distance).map_err(|e| format!("{e:?}"))?;
        let rows: Vec<usize> = (0..n).filter(|&i| eligible[i]).collect();
        for (progress, &i) in rows.iter().enumerate() {
            if let Some(pb) = crate::pek_tools::print_progress_bar(progress as i64, rows.len() as i64, "Step 3 joint refinement", 40) { out.progress.push(pb); }
            let j = inverse(i).ok_or(format!("KeyError: {i}"))?;
            let mut results: Vec<(usize, [Vec<usize>; 2], [Vec<f64>; 2], Res, bool)> = Vec::new();
            flags[i] = -1;
            for (gi, group) in groups.iter().enumerate() {
                let mut subset: [Vec<usize>; 2] = [vec![], vec![]];
                let mut widths: [Vec<f64>; 2] = [vec![], vec![]];
                for (c, (table, row)) in [(&*tab_best, i), (&*sec_t, j)].into_iter().enumerate() {
                    for &k in group {
                        let mut ok = true;
                        for field in ["flux", "disp"] {
                            let name = format!("{field}_{}_best", keys[k]);
                            if !has(table, &name) || tget_finite(table, &name, row)?.is_none() { ok = false; break; }
                        }
                        if ok && tget(table, &format!("disp_{}_best", keys[k]), row)? > 0.0 {
                            subset[c].push(k);
                            widths[c].push(tget(table, &format!("disp_{}_best", keys[k]), row)?);
                        }
                    }
                }
                let joint = match lsf {
                    Some(l) => overlapping_pair(w, &gas[i], &e[i], &bad[i], &l[i], &rest, group, [&subset[0], &subset[1]],
                                                [&widths[0], &widths[1]], v[i], win[i], &ov_args)?,
                    None => None,
                };
                if let Some(jp) = joint {
                    let (cands, fw, miss) = (jp.candidates.clone(), jp.fitted_widths.clone(), jp.missing_secondary);
                    results.push((gi, cands, fw, Res::Overlap(jp), miss));
                    continue;
                }
                if subset.iter().any(|x| x.is_empty()) { continue; }
                let has_opts = args.pek_flux_lower_nsigma.is_some();
                let r0: Vec<f64> = subset[0].iter().map(|&k| rest[k]).collect();
                let r1: Vec<f64> = subset[1].iter().map(|&k| rest[k]).collect();
                let result = match joint_fit(w, &gas[i], &e[i], &bad[i], [&r0, &r1], [&widths[0], &widths[1]], v[i], win[i], args.pek_fit_padding,
                                             false, args.pek_flux_lower_nsigma, has_opts && args.multicomp_scipy_experiment) {
                    Ok(r) => r,
                    Err(msg) if has_opts && (msg.starts_with("FloatingPointError") || msg.starts_with("LinAlgError")) => None,
                    Err(msg) => return Err(msg),
                };
                match result {
                    None => { results.clear(); break; }
                    Some(r) => results.push((gi, subset, widths, Res::Joint(r), false)),
                }
            }
            if results.is_empty() { continue; }
            flags[i] = if results.iter().any(|r| r.4) { 2 } else { 1 };
            for (gi, subset, widths, result, _) in &results {
                // (flux, cov, chi, vel, edge), fbound (len > 5), overlap extras (len > 6)
                let (flux, cov, chi, vel, edge, fbound, extra) = match result {
                    Res::Joint(r) => (&r.0, &r.1, r.2, r.3, r.4, r.5.clone(), None),
                    Res::Overlap(o) => (&o.flux, &o.covariance, o.chi2, o.speed, o.edge, Some(o.fbound.iter().map(|&x| x as i64).collect::<Vec<i64>>()), Some(o)),
                };
                let nl = flux.len();
                let len_le6 = extra.is_none();
                let errors: Vec<f64> = (0..nl).map(|q| { let d = cov[q * nl + q]; (if d.is_nan() { d } else if 0.0 >= d { 0.0 } else { d }).sqrt() }).collect();
                let mut error_model: Option<(Vec<f64>, Vec<f64>, Vec<f64>)> = None;
                if len_le6 && args.multicomp_analytic_errors {
                    let mut seq_f = Vec::new();
                    let mut seq_v = Vec::new();
                    for (c, (table, row)) in [(&*tab_best, i), (&*sec_t, j)].into_iter().enumerate() {
                        for &k in &subset[c] {
                            seq_f.push(tget(table, &format!("flux_{}_best", keys[k]), row)?);
                            seq_v.push(tget(table, &format!("vel_{}_best", keys[k]), row)?);
                        }
                    }
                    let at_floor: Vec<bool> = match &fbound { Some(fb) => fb.iter().map(|&x| x == 1).collect(), None => vec![false; nl] };
                    let r0: Vec<f64> = subset[0].iter().map(|&k| rest[k]).collect();
                    let r1: Vec<f64> = subset[1].iter().map(|&k| rest[k]).collect();
                    let (e_new, mut e_raw, e_seq, _) = refinement_errors(w, &gas[i], &e[i], &bad[i], [&r0, &r1], [&widths[0], &widths[1]], v[i], win[i],
                                                                         args.pek_fit_padding, flux, &vel, &at_floor, chi, (&seq_f, &seq_v))?;
                    e_raw[..nl].copy_from_slice(&errors);
                    error_model = Some((e_new, e_raw, e_seq));
                }
                edges[i] |= edge;
                out.qa.push((pt_id[i].clone(), *gi as i64, chi, edge, v[i][0] - win[i][0], v[i][0] + win[i][0], v[i][1] - win[i][1], v[i][1] + win[i][1]));
                let flat: Vec<&String> = subset.iter().flatten().map(|&k| &keys[k]).collect();
                if len_le6 && flat.iter().filter(|k| k.as_str() == HA).count() == 2 {
                    let pos: Vec<usize> = (0..flat.len()).filter(|&q| flat[q] == HA).collect();
                    let (a, b) = (pos[0], pos[1]);
                    rho[i] = if errors[a] * errors[b] > 0.0 { cov[a * nl + b] / (errors[a] * errors[b]) } else { f64::NAN };
                }
                let st = &stellar[i];
                let cont = |x: f64| crate::npcompat::np_interp(&[x], w, st)[0];
                let mut offset = 0usize;
                for (c, group) in subset.iter().enumerate() {
                    for (local, &k) in group.iter().enumerate() {
                        let key = &keys[k];
                        let base_err = match &error_model { None => errors[offset], Some((en, _, _)) => en[offset] };
                        let reported = crate::local_candidates::calibrated_flux_error::calibrated_flux_error(&[base_err], &[flux[offset]], scale, systematic)[0];
                        let (b, srow): (&mut MTable, usize) = if c == 0 { (&mut *tab_best, i) } else { (&mut *sec_t, j) };
                        store_measurement(b, srow, "_best", key, flux[offset], reported, vel[c], &cont)?;
                        let col3 = |m: &Vec<f64>| [m[offset], m[nl + offset], m[2 * nl + offset]];
                        if let Some((en, er, es)) = &error_model {
                            store_refinement_errors(b, srow, "_best", key, col3(en), col3(er), col3(es))?;
                        }
                        if let Some(fb) = &fbound {
                            let flag = format!("fbound_{key}_best");
                            ensure_minus1(b, &flag);
                            let saved = format!("{flag}_seq");
                            if !has(b, &saved) { let col = b.get(&flag).unwrap().clone(); b.cols.push(MCol { name: saved, ..col }); }
                            tset(b, &flag, srow, fb[offset] as f64)?;
                        }
                        let disp_best = tget(b, &format!("disp_{key}_best"), srow);
                        let (pt_tab, prow): (Option<&mut MTable>, Option<usize>) = if c == 0 { (tab_pek.as_deref_mut(), Some(i)) } else { (pek.as_deref_mut(), pek_index(i)) };
                        let mut pt_tab = pt_tab;
                        if let Some(o) = extra {
                            let method_name = format!("best_method_{key}_best");
                            if let Some(col) = b.cols.iter_mut().find(|col| col.name == method_name) {
                                match &mut col.data { MData::Str(vs) => vs[srow] = "JNT".to_string(), _ => return Err(format!("ValueError: non-text {method_name}")) }
                            }
                            let entries: [(Option<&mut MTable>, Option<usize>, &str); 2] = [(Some(&mut *b), Some(srow), "_best"), (pt_tab.as_deref_mut(), prow, "_pek")];
                            for (dest, row, suffix) in entries {
                                let (Some(dest), Some(row)) = (dest, row) else { continue };
                                let bound = format!("rbound_{key}{suffix}");
                                ensure_minus1(dest, &bound);
                                tset(dest, &bound, row, o.rbound[offset] as f64)?;
                                for (field, value) in [("disp", widths[c][local]), ("e_vel", o.e_vel[offset]), ("e_disp", o.e_disp[offset])] {
                                    let name = format!("{field}_{key}{suffix}");
                                    ensure_nan(dest, &name);
                                    let backup = format!("{name}_seq");
                                    ensure_nan(dest, &backup);
                                    copy_elem(dest, &name, &backup, row)?;
                                    tset(dest, &name, row, value)?;
                                }
                            }
                        }
                        if let (Some(pt_t), Some(prow)) = (pt_tab, prow) {
                            let name = format!("disp_{key}_pek");
                            if len_le6 && has(pt_t, &name) {
                                let bk = format!("{name}_seq");
                                ensure_nan(pt_t, &bk);
                                copy_elem(pt_t, &name, &bk, prow)?;
                                tset(pt_t, &name, prow, disp_best.clone()?)?;
                            }
                            store_measurement(pt_t, prow, "_pek", key, flux[offset], reported, vel[c], &cont)?;
                            if let Some((en, er, es)) = &error_model {
                                store_refinement_errors(pt_t, prow, "_pek", key, col3(en), col3(er), col3(es))?;
                            }
                            if let Some(fb) = &fbound {
                                let flag = format!("fbound_{key}_pek");
                                ensure_minus1(pt_t, &flag);
                                let saved = format!("{flag}_seq");
                                if !has(pt_t, &saved) { let col = pt_t.get(&flag).unwrap().clone(); pt_t.cols.push(MCol { name: saved, ..col }); }
                                tset(pt_t, &flag, prow, fb[offset] as f64)?;
                            }
                        }
                        offset += 1;
                    }
                }
            }
        }
    }
    let _ = &mut sec;
    out.refined = flags;
    out.refine_vwin = win.to_vec();
    out.refine_dv = dv;
    out.refine_rho_halpha = rho;
    out.refine_vbound = edges;
    out.refine_vcap = capped.to_vec();
    Ok(out)
}

/// `status_hdu(table, name, extra_signed=())`: the signed status columns present in the table, stored as
/// `(int16(x) + 128).astype(uint8)` with `TZERO = -128`. Returns (column name, stored bytes) per signed column.
pub fn status_columns(colnames: &[&str], extra_signed: &[&str], column: &dyn Fn(&str) -> Vec<i64>) -> Vec<(String, Vec<u8>)> {
    ["refined", "forced_status"].iter().chain(extra_signed.iter()).filter(|k| colnames.contains(k))
        .map(|k| (k.to_string(), column(k).iter().map(|&x| ((x as i16).wrapping_add(128)) as u8).collect())).collect()
}

/// `status_hdu(table, name, extra_signed=())`: `fits.BinTableHDU` of the table with the signed status columns
/// ('refined', 'forced_status', then `extra_signed`, when present) stored as `(int16(x) + 128).astype(u1)` and
/// a `TZEROn = -128` card appended for each. Masks of the signed columns are dropped (`np.asarray` reads the data).
/// Float status values must be finite and within int16; text or vector status columns are refused.
pub fn status_hdu(cols: &[(String, crate::fits_table::OutCol)], name: &str, extra_signed: &[&str])
                  -> Result<(crate::pyfits::Header, Vec<u8>), String> {
    use crate::fits_table::OutCol;
    let names: Vec<&str> = cols.iter().map(|c| c.0.as_str()).collect();
    let as_i64 = |key: &str| -> Result<Vec<i64>, String> {
        let col = &cols.iter().find(|c| c.0 == key).unwrap().1;
        let float = |v: f64| -> Result<i64, String> {
            if v.is_finite() && v > -32769.0 && v < 32768.0 { Ok(v.trunc() as i64) }
            else { Err(format!("Unsupported: float status value {v} cast to int16")) }
        };
        Ok(match col {
            OutCol::I8(v) => v.iter().map(|&x| x as i64).collect(),
            OutCol::U8(v, _) => v.iter().map(|&x| x as i64).collect(),
            OutCol::I16(v, _) => v.iter().map(|&x| x as i64).collect(),
            OutCol::I32(v, _) => v.iter().map(|&x| x as i64).collect(),
            OutCol::I64(v, _) => v.clone(),
            OutCol::Bool(v, _) => v.iter().map(|&x| x as i64).collect(),
            OutCol::F32(v, _) => v.iter().map(|&x| float(x as f64)).collect::<Result<_, _>>()?,
            OutCol::F64(v, _) => v.iter().map(|&x| float(x)).collect::<Result<_, _>>()?,
            OutCol::Text(..) | OutCol::TextW(..) | OutCol::Bytes(..) | OutCol::F64Vec(..) | OutCol::F32Vec(..) => return Err(format!("Unsupported: status column {key} of text/vector type")),
        })
    };
    let signed: Vec<&str> = ["refined", "forced_status"].iter().chain(extra_signed.iter()).copied().filter(|k| names.contains(k)).collect();
    let mut values = Vec::new();
    for k in &signed { values.push((k.to_string(), as_i64(k)?)); }
    let mut copy: Vec<(String, OutCol)> = cols.to_vec();
    for (k, v) in &values {
        // (np.asarray(x, 'i2') + 128).astype('u1'): int16 wrap, int16 add, low byte
        let col: Vec<u8> = v.iter().map(|&x| ((x as i16).wrapping_add(128)) as u8).collect();
        copy.iter_mut().find(|c| &c.0 == k).unwrap().1 = OutCol::U8(col, None);
    }
    let (mut header, data) = crate::fits_table::bintable_hdu(&copy, Some(name)).map_err(|e| format!("{e:?}"))?;
    for k in &signed {
        let field = names.iter().position(|n| n == k).unwrap() + 1;
        header.setitem(&format!("TZERO{field}"), crate::pyfits::Value::Int(-128)).map_err(|e| format!("{e:?}"))?;
    }
    Ok((header, data))
}
