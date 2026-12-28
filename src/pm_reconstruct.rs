//! `lvmdap.dap_core.reconstruct_pm_from_strong` (pinned reference 8d55494, dap_core.py:6663): fixed-kinematics
//! weak-line amplitudes from strong-line PM anchors, on the minimal astropy-like table of `strong_priority`.
//!
//! Replicated: the anchor/weak/cluster loops in catalogue order; nearest-anchor `argmin` (first occurrence);
//! `np.interp` LSF lookups; NumPy-scalar `**2` through glibc `pow`; Python-float `**2` through `pow` with
//! Python's `OverflowError`; keys re-parsed from their `.2f` text (`float(key.rsplit('_', 1)[1])`);
//! `np.searchsorted` windows; Gaussian profiles with libm `exp`; `np.linalg.svd(full_matrices=False)` with
//! `vt.T @ (u.T @ b / s)` (F-ordered operands: gemv on the transposed memory, 1×1 via `0.0 + ddot`); the
//! optional noise lower bound (`flux_lower_bound`); `np.median`/`np.std` continua for EW.
//! Table writes: `table[name] = scalar` appends a broadcast float64 column, or fills an existing float64 column
//! in place; `col[0] = value` writes row 0 and unmasks it.
use crate::flux_lower_bound::{bounded_coefficients, coefficient_covariance, line_limits, FlbError};
use crate::gas::flags_for_flux;
use crate::npcompat::{np_interp, np_median, np_sum, py_format_f};
use crate::strong_priority::{MCol, MData, MTable};
use std::os::raw::{c_char, c_int};

const C_KMS: f64 = 299792.458;
const COL: c_int = 102;
const NO_TRANS: c_int = 111;

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_dgemv64_"]
    fn gemv(layout: c_int, trans: c_int, m: i64, n: i64, alpha: f64, a: *const f64, lda: i64, x: *const f64, incx: i64,
            beta: f64, y: *mut f64, incy: i64);
    #[link_name = "scipy_cblas_ddot64_"]
    fn ddot(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
    #[link_name = "scipy_LAPACKE_dgesdd64_"]
    fn gesdd(layout: c_int, jobz: c_char, m: i64, n: i64, a: *mut f64, lda: i64, s: *mut f64, u: *mut f64, ldu: i64,
             vt: *mut f64, ldvt: i64) -> i64;
}

extern "C" {
    fn pow(x: f64, y: f64) -> f64;
}

#[derive(Debug, Clone, PartialEq)]
pub enum PmError {
    Value(String),
    Key(String),
    Index(String),
    Overflow(String),
    LinAlg(String),
    Unsupported(String),
}
use PmError::*;

/// NumPy float64 scalar `x ** 2` (npy_pow -> glibc pow).
pub(crate) fn np_sq(x: f64) -> f64 {
    // SAFETY: libm pow on plain doubles.
    unsafe { pow(x, std::hint::black_box(2.0)) }
}

/// Python float `x ** 2`: C pow, with OverflowError on an infinite result from finite input.
pub(crate) fn py_sq(x: f64) -> Result<f64, PmError> {
    let r = np_sq(x);
    if r.is_infinite() && x.is_finite() {
        return Err(Overflow("(34, 'Numerical result out of range')".into()));
    }
    Ok(r)
}

/// `float(np.interp(x, xp, fp))`; an empty `xp` raises NumPy's ValueError.
fn interp1(x: f64, xp: &[f64], fp: &[f64]) -> Result<f64, PmError> {
    if xp.is_empty() { return Err(Value("array of sample points is empty".into())); }
    Ok(np_interp(&[x], xp, fp)[0])
}

fn key_of(id: &str, wl: f64) -> String { format!("{id}_{}", py_format_f(wl, 2)) }

fn rest_of(key: &str) -> f64 {
    let tail = key.rsplit_once('_').map(|(_, t)| t).unwrap_or(key);
    tail.parse::<f64>().unwrap()
}

fn has(t: &MTable, name: &str) -> bool { t.get(name).is_some() }

/// `float(table[name][0])`.
pub(crate) fn get0(t: &MTable, name: &str) -> Result<f64, PmError> {
    let c = t.get(name).ok_or_else(|| Key(format!("'{name}'")))?;
    if t.len == 0 { return Err(Index("index 0 is out of bounds for axis 0 with size 0".into())); }
    let v = c.as_float().map_err(Unsupported)?;
    Ok(v[0])
}

/// `table[name] = scalar`.
pub(crate) fn set_scalar(t: &mut MTable, name: &str, val: f64) -> Result<(), PmError> {
    let n = t.len;
    match t.cols.iter_mut().find(|c| c.name == name) {
        None => { t.cols.push(MCol { name: name.into(), data: MData::F64(vec![val; n]), mask: None }); Ok(()) }
        Some(c) => match &mut c.data {
            MData::F64(v) => { v.iter_mut().for_each(|x| *x = val); if let Some(m) = &mut c.mask { m.iter_mut().for_each(|b| *b = false); } Ok(()) }
            _ => Err(Unsupported(format!("scalar assignment into non-float64 column {name}"))),
        },
    }
}

/// `table[name][0] = value`.
fn set0(t: &mut MTable, name: &str, val: f64) -> Result<(), PmError> {
    let n = t.len;
    let c = t.cols.iter_mut().find(|c| c.name == name).ok_or_else(|| Key(format!("'{name}'")))?;
    if n == 0 { return Err(Index("index 0 is out of bounds for axis 0 with size 0".into())); }
    match &mut c.data {
        MData::F64(v) => v[0] = val,
        MData::F32(v) => v[0] = val as f32,
        _ => return Err(Unsupported(format!("float assignment into non-float column {name}"))),
    }
    if let Some(m) = &mut c.mask { m[0] = false; }
    Ok(())
}

fn set0_flag(t: &mut MTable, name: &str, flag: i8) -> Result<(), PmError> {
    let n = t.len;
    let c = t.cols.iter_mut().find(|c| c.name == name).ok_or_else(|| Key(format!("'{name}'")))?;
    if n == 0 { return Err(Index("index 0 is out of bounds for axis 0 with size 0".into())); }
    match &mut c.data {
        MData::I64(v) => v[0] = flag as i64,
        MData::F64(v) => v[0] = flag as f64,
        MData::F32(v) => v[0] = flag as f32,
        _ => return Err(Unsupported(format!("flag assignment into column {name}"))),
    }
    if let Some(m) = &mut c.mask { m[0] = false; }
    Ok(())
}

/// `np.std(a)` (ddof 0).
fn np_std(a: &[f64]) -> f64 {
    let n = a.len() as f64;
    let mean = np_sum(a) / n;
    let sq: Vec<f64> = a.iter().map(|x| { let d = x - mean; d * d }).collect();
    (np_sum(&sq) / n).sqrt()
}

/// `u.T @ v` / `vt.T @ v` for a C-contiguous (r, k) matrix `u` (the F-ordered transpose): gemv on the transposed
/// memory, or `0.0 + ddot` for a 1×1 output (matmul scalar_out).
fn tmatvec(u: &[f64], r: usize, k: usize, v: &[f64]) -> Vec<f64> {
    if k == 1 {
        let mut s = 0.0;
        // SAFETY: r contiguous values in each operand.
        s += unsafe { ddot(r as i64, u.as_ptr(), 1, v.as_ptr(), 1) };
        return vec![s];
    }
    let mut y = vec![0.0; k];
    // SAFETY: u.T is column-major (k, r) with lda k; v has r values, y has k.
    unsafe { gemv(COL, NO_TRANS, k as i64, r as i64, 1.0, u.as_ptr(), k as i64, v.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1) };
    y
}

/// `np.linalg.svd(a, full_matrices=False)` for a row-major (m, n) array with m >= n: (u row-major m×n, s, vt row-major n×n).
fn svd(a: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), PmError> {
    let k = m.min(n);
    let mut af = vec![0.0; m * n];
    for r in 0..m { for c in 0..n { af[c * m + r] = a[r * n + c]; } }
    let mut s = vec![0.0; k.max(1)];
    let mut u = vec![0.0; (m * k).max(1)];
    let mut vt = vec![0.0; (k * n).max(1)];
    // SAFETY: column-major m×n input; reduced U (m×k) and VT (k×n) column-major.
    let info = unsafe { gesdd(COL, b'S' as c_char, m as i64, n as i64, af.as_mut_ptr(), m.max(1) as i64, s.as_mut_ptr(),
                              u.as_mut_ptr(), m.max(1) as i64, vt.as_mut_ptr(), k.max(1) as i64) };
    if info > 0 { return Err(LinAlg("SVD did not converge".into())); }
    if info < 0 { return Err(Value(format!("dgesdd argument {}", -info))); }
    let ur: Vec<f64> = (0..m * k).map(|q| { let (r, c) = (q / k, q % k); u[c * m + r] }).collect();
    let vr: Vec<f64> = (0..k * n).map(|q| { let (r, c) = (q / n, q % n); vt[c * k + r] }).collect();
    s.truncate(k);
    Ok((ur, s, vr))
}

fn flb(e: FlbError) -> PmError {
    match e { FlbError::Value(s) => Value(s), FlbError::FloatingPoint(s) => Value(s), FlbError::LinAlg(s) => LinAlg(s) }
}

/// `reconstruct_pm_from_strong(wl, gas_spec, eflux, lsf, bad_pixel_mask, tab_el, el_clusters, tab_PM_strong,
/// stellar_model, fit_padding, flux_lower_nsigma=...)`. Catalogues are given as (ids, float(wl)) pairs.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_pm_from_strong(wl: &[f64], gas_spec: &[f64], eflux: &[f64], lsf: &[f64], bad: &[bool],
                                  el_ids: &[String], el_wl: &[f64], clusters: &[(Vec<String>, Vec<f64>)],
                                  strong: &MTable, stellar: &[f64], fit_padding: f64, flux_lower_nsigma: Option<f64>)
                                  -> Result<MTable, PmError> { let _prof = crate::prof::scope("pm_reconstruct::reconstruct_pm_from_strong");
    let nw = wl.len();
    if [gas_spec.len(), eflux.len(), lsf.len(), bad.len(), stellar.len()].iter().any(|&l| l != nw) {
        return Err(Value("PM reconstruction requires same-length spectral arrays".into()));
    }
    if !wl.windows(2).all(|w| w[1] - w[0] > 0.0) {
        return Err(Value("PM reconstruction requires increasing wavelength".into()));
    }
    let mut result = strong.clone();
    let el_keys: Vec<String> = el_ids.iter().zip(el_wl).map(|(i, &w)| key_of(i, w)).collect();
    let mut pixel_step = f64::NAN;
    if flux_lower_nsigma.is_some() {
        let d: Vec<f64> = wl.windows(2).map(|w| w[1] - w[0]).collect();
        pixel_step = np_median(&d);
        for key in &el_keys {
            let flag = format!("fbound_{key}_pm");
            if !has(&result, &flag) {
                let n = result.len;
                result.cols.push(MCol { name: flag, data: MData::I64(vec![-1; n]), mask: None });
            }
        }
    }
    // strong anchors
    let mut anchors: Vec<[f64; 6]> = vec![];
    for (key, &rest_wl) in el_keys.iter().zip(el_wl) {
        if !has(strong, &format!("flux_{key}_pm")) { continue; }
        let v = get0(strong, &format!("vel_{key}_pm"))?;
        let sigma_obs = get0(strong, &format!("disp_{key}_pm"))?;
        if !(v.is_finite() && sigma_obs.is_finite() && sigma_obs > 0.0) { continue; }
        let rest = rest_wl;
        let wave_obs = rest * (1.0 + v / C_KMS);
        let sigma_inst = interp1(wave_obs, wl, lsf)?;
        if !(sigma_inst.is_finite() && sigma_inst > 0.0) { continue; }
        anchors.push([rest, v, sigma_obs, sigma_inst, get0(strong, &format!("e_vel_{key}_pm"))?,
                      get0(strong, &format!("e_disp_{key}_pm"))?]);
    }
    const FIELDS: [&str; 8] = ["flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW"];
    if anchors.is_empty() {
        for key in &el_keys {
            for f in FIELDS {
                let col = format!("{f}_{key}_pm");
                if !has(&result, &col) { set_scalar(&mut result, &col, f64::NAN)?; }
            }
        }
        return Ok(result);
    }
    // weak lines at the nearest anchor's kinematics
    let mut weak: Vec<(String, (f64, f64))> = vec![];
    for (key, &rest_wl) in el_keys.iter().zip(el_wl) {
        let rest = rest_wl;
        if has(strong, &format!("flux_{key}_pm")) { continue; }
        let d: Vec<f64> = anchors.iter().map(|a| (a[0] - rest).abs()).collect();
        let k = match d.iter().position(|x| x.is_nan()) {
            Some(p) => p,
            None => { let mut b = 0; for i in 1..d.len() { if d[i] < d[b] { b = i; } } b }
        };
        let [rest_a, vel, sigma_a, lsf_a, e_vel, e_sigma_a] = anchors[k];
        let center = rest * (1.0 + vel / C_KMS);
        let lsf_here = interp1(center, wl, lsf)?;
        if !(lsf_here.is_finite() && lsf_here > 0.0) {
            return Err(Value(format!("Invalid fiber LSF at {} A", py_format_f(center, 2))));
        }
        let diff = np_sq(sigma_a) - np_sq(lsf_a);
        let intrinsic = if diff > 0.0 { diff } else { 0.0 };
        let wave_a = rest_a * (1.0 + vel / C_KMS);
        let scale = center / wave_a;
        let sigma = (intrinsic * np_sq(scale) + py_sq(lsf_here)?).sqrt();
        let e_sigma = if e_sigma_a.is_finite() { (np_sq(scale) * sigma_a / sigma).abs() * e_sigma_a } else { f64::NAN };
        match weak.iter_mut().find(|(k2, _)| k2 == key) {
            Some(w) => w.1 = (center, sigma),
            None => weak.push((key.clone(), (center, sigma))),
        }
        for (f, val) in [("flux", f64::NAN), ("e_flux", f64::NAN), ("vel", vel), ("e_vel", e_vel), ("disp", sigma),
                         ("e_disp", e_sigma), ("EW", f64::NAN), ("e_EW", f64::NAN)] {
            set_scalar(&mut result, &format!("{f}_{key}_pm"), val)?;
        }
    }
    let weak_get = |k: &str, weak: &[(String, (f64, f64))]| weak.iter().find(|(w, _)| w == k).map(|w| w.1);
    let valid: Vec<bool> = (0..nw).map(|i| !bad[i] && wl[i].is_finite() && gas_spec[i].is_finite() && eflux[i].is_finite() && eflux[i] > 0.0).collect();
    let root2pi = (2.0 * std::f64::consts::PI).sqrt();
    for (cids, cwl) in clusters {
        if cids.is_empty() { continue; }
        let ckeys: Vec<String> = cids.iter().zip(cwl).map(|(i, &w)| key_of(i, w)).collect();
        let pending: Vec<String> = ckeys.iter().filter(|k| weak_get(k, &weak).is_some()).cloned().collect();
        if pending.is_empty() { continue; }
        let mut centers = vec![];
        for key in &ckeys {
            if let Some((c, _)) = weak_get(key, &weak) {
                centers.push(c);
            } else {
                let rest = rest_of(key);
                let vel = get0(&result, &format!("vel_{key}_pm"))?;
                if vel.is_finite() { centers.push(rest * (1.0 + vel / C_KMS)); }
            }
        }
        if centers.is_empty() { continue; }
        let mut cmin = centers[0];
        let mut cmax = centers[0];
        for &c in &centers[1..] { if c < cmin { cmin = c; } if c > cmax { cmax = c; } }
        let (vlo, vhi) = (cmin - fit_padding, cmax + fit_padding);
        let lo = wl.partition_point(|&w| w < vlo);
        let hi = wl.partition_point(|&w| w <= vhi);
        let idx: Vec<usize> = (lo..hi.max(lo)).filter(|&i| valid[i]).collect();
        let np_ = pending.len();
        if idx.len() < np_ { continue; }
        let x: Vec<f64> = idx.iter().map(|&i| wl[i]).collect();
        let ef: Vec<f64> = idx.iter().map(|&i| eflux[i]).collect();
        let mut residual: Vec<f64> = idx.iter().map(|&i| gas_spec[i]).collect();
        for key in &ckeys {
            if weak_get(key, &weak).is_some() { continue; }
            let f = get0(&result, &format!("flux_{key}_pm"))?;
            let vel = get0(&result, &format!("vel_{key}_pm"))?;
            let sigma = get0(&result, &format!("disp_{key}_pm"))?;
            if !(f.is_finite() && vel.is_finite() && sigma.is_finite() && sigma > 0.0) { continue; }
            let rest = rest_of(key);
            let center = rest * (1.0 + vel / C_KMS);
            let denom = root2pi * sigma;
            for (r, &xv) in residual.iter_mut().zip(&x) {
                let d = (xv - center) / sigma;
                let t = (-0.5 * (d * d)).exp() / denom;
                *r -= f * t;
            }
        }
        let m = x.len();
        let mut a = vec![0.0; m * np_];
        for (j, key) in pending.iter().enumerate() {
            let (c, s) = weak_get(key, &weak).unwrap();
            let denom = root2pi * s;
            for r in 0..m {
                let d = (x[r] - c) / s;
                a[r * np_ + j] = (-0.5 * (d * d)).exp() / denom / ef[r];
            }
        }
        let b: Vec<f64> = residual.iter().zip(&ef).map(|(r, e)| r / e).collect();
        let (u, sval, vt) = match svd(&a, m, np_) {
            Ok(r) => r,
            Err(LinAlg(_)) => continue,
            Err(e) => return Err(e),
        };
        if sval.len() != np_ || sval.is_empty() || sval[sval.len() - 1] <= f64::EPSILON * (m.max(np_) as f64) * sval[0] {
            continue;
        }
        let ub = tmatvec(&u, m, np_, &b);
        let w: Vec<f64> = ub.iter().zip(&sval).map(|(p, s)| p / s).collect();
        let mut fluxes = tmatvec(&vt, np_, np_, &w);
        // np.sum((vt.T / s[None, :]) ** 2, axis=1): F-ordered k×k, sequential over the reduced axis
        let mut errors: Vec<f64> = (0..np_).map(|i| {
            let mut acc = 0.0;
            for j in 0..np_ { let q = vt[j * np_ + i] / sval[j]; let q2 = q * q; if j == 0 { acc = q2; } else { acc += q2; } }
            acc.sqrt()
        }).collect();
        if let Some(ns) = flux_lower_nsigma {
            let cs: Vec<f64> = pending.iter().map(|k| weak_get(k, &weak).unwrap().0).collect();
            let ws: Vec<f64> = pending.iter().map(|k| weak_get(k, &weak).unwrap().1).collect();
            let (lower, upper_flag) = line_limits(&x, &residual, &ef, &cs, &ws, pixel_step, ns).map_err(flb)?;
            let (fx, active) = match bounded_coefficients(&a, m, np_, &b, &lower) {
                Ok(r) => r,
                Err(FlbError::FloatingPoint(_)) | Err(FlbError::LinAlg(_)) => continue,
                Err(e) => return Err(flb(e)),
            };
            let free: Vec<usize> = (0..np_).filter(|&j| !active[j]).collect();
            let mut sub = vec![0.0; m * free.len()];
            for r in 0..m { for (q, &j) in free.iter().enumerate() { sub[r * free.len() + q] = a[r * np_ + j]; } }
            let conditional = match coefficient_covariance(&sub, m, free.len()) {
                Ok(c) => c,
                Err(FlbError::FloatingPoint(_)) | Err(FlbError::LinAlg(_)) => continue,
                Err(e) => return Err(flb(e)),
            };
            fluxes = fx;
            let nf = free.len();
            for (q, &j) in free.iter().enumerate() {
                errors[j] = match &conditional { None => f64::NAN, Some(c) => c[q * nf + q].sqrt() };
            }
            for (j, key) in pending.iter().enumerate() {
                let flag = flags_for_flux(fluxes[j], lower[j], upper_flag[j], active[j]);
                set0_flag(&mut result, &format!("fbound_{key}_pm"), flag)?;
            }
        }
        for (j, key) in pending.iter().enumerate() {
            set0(&mut result, &format!("flux_{key}_pm"), fluxes[j])?;
            set0(&mut result, &format!("e_flux_{key}_pm"), errors[j])?;
        }
    }
    for (key, (center, _)) in &weak {
        let f = get0(&result, &format!("flux_{key}_pm"))?;
        let e_f = get0(&result, &format!("e_flux_{key}_pm"))?;
        let cont: Vec<f64> = (0..nw).filter(|&i| wl[i] > center - 20.0 && wl[i] < center + 20.0).map(|i| stellar[i])
            .filter(|v| v.is_finite()).collect();
        if cont.is_empty() { continue; }
        // reconstruct_pm_from_strong converts the stellar model to float64 (dap_core.py 6726)
        let c = np_median(&cont);
        if !c.is_finite() || c.abs() < 1e-20 { continue; }
        let e_cont = np_std(&cont);
        set0(&mut result, &format!("EW_{key}_pm"), -f / c)?;
        let t1 = py_sq(e_f / c)?;
        let t2 = py_sq(e_cont * f / py_sq(c)?)?;
        set0(&mut result, &format!("e_EW_{key}_pm"), (t1 + t2).sqrt())?;
    }
    Ok(result)
}

/// The `args` attributes read by `fit_pm_cluster_scipy`, already converted as the reference converts them:
/// `float(pm_scipy_initial_sigma_kms=30)`, `pm_scipy_velocity_bounds=None` (mapped through `float`),
/// `float(velocity_tolerance=30)`, `pm_scipy_sigma_kms_bounds=None` (passed through), `int(pm_scipy_max_nfev=150)`.
#[derive(Debug, Clone, PartialEq)]
pub struct PmScipyArgs {
    pub initial_sigma_kms: f64,
    pub velocity_bounds: Option<(f64, f64)>,
    pub velocity_tolerance: f64,
    pub sigma_kms_bounds: Option<(f64, f64)>,
    pub max_nfev: i64,
}

impl Default for PmScipyArgs {
    fn default() -> Self {
        PmScipyArgs { initial_sigma_kms: 30.0, velocity_bounds: None, velocity_tolerance: 30.0, sigma_kms_bounds: None,
                      max_nfev: 150 }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum PmScipyError {
    Value(String),
    Runtime(String),
    Index(String),
    Overflow(String),
    Unsupported(String),
}

fn dot0(x: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0;
    if !x.is_empty() {
        // SAFETY: equal-length contiguous vectors.
        s += unsafe { ddot(x.len() as i64, x.as_ptr(), 1, y.as_ptr(), 1) };
    }
    s
}

fn nan_min2(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if b < a { b } else { a } }
fn nan_max2(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if b > a { b } else { a } }

/// `fit_pm_cluster_scipy(wl, gas_spec, eflux, lsf, cluster, z, args, bad_pixel_mask, sigma_bounds,
/// fit3d_initial_params, fixed_velocity, velocity_halfwidth)` -> (pars, errs), each row-major (n, 4).
/// `fit3d_initial_params` is given as (data row-major, shape); a 1-D seed has shape `[len]`.
#[allow(clippy::too_many_arguments)]
pub fn fit_pm_cluster_scipy(wl: &[f64], gas: &[f64], eflux: &[f64], lsf: &[f64], cluster_wl: &[f64], z: f64,
                            args: &PmScipyArgs, bad: Option<&[bool]>, sigma_bounds: Option<(f64, f64)>,
                            fit3d_initial_params: Option<(&[f64], &[usize])>, fixed_velocity: bool,
                            velocity_halfwidth: Option<f64>) -> Result<(Vec<f64>, Vec<f64>), PmScipyError> { let _prof = crate::prof::scope("pm_reconstruct::fit_pm_cluster_scipy");
    use crate::linked_lines::{fit_linked_lines, LinkedError, LinkedOptions};
    use PmScipyError as E;
    let rest = cluster_wl;
    let n = rest.len();
    let interp = |x: &[f64]| -> Result<Vec<f64>, PmScipyError> {
        if wl.is_empty() { return Err(E::Value("array of sample points is empty".into())); }
        Ok(np_interp(x, wl, lsf))
    };
    let mut velocity_0 = z * C_KMS;
    let mut sigma_0 = args.initial_sigma_kms;
    if let Some((data, shape)) = fit3d_initial_params {
        if shape.len() == 2 && shape[0] >= n && shape[1] >= 4 {
            let nc = shape[1];
            let fv: Vec<f64> = (0..n).map(|i| data[i * nc + 3]).collect();
            let fs: Vec<f64> = (0..n).map(|i| data[i * nc + 2]).collect();
            if fv.iter().all(|v| v.is_finite()) && fs.iter().all(|v| v.is_finite()) && fs.iter().all(|&v| v > 0.0) {
                let fit3d_v = np_median(&fv);
                let centers: Vec<f64> = rest.iter().map(|r| r * (1.0 + fit3d_v / C_KMS)).collect();
                let inst = interp(&centers)?;
                let x2: Vec<f64> = centers.iter().map(|c| { let q = c / C_KMS; q * q }).collect();
                if inst.iter().all(|v| v.is_finite()) && inst.iter().all(|&v| v > 0.0) && x2.iter().all(|v| v.is_finite())
                    && dot0(&x2, &x2) > 0.0 {
                    let d: Vec<f64> = fs.iter().zip(&inst).map(|(s, i)| s * s - i * i).collect();
                    let intrinsic_var = dot0(&x2, &d) / dot0(&x2, &x2);
                    if intrinsic_var.is_finite() {
                        velocity_0 = fit3d_v;
                        sigma_0 = (if intrinsic_var > 0.0 { intrinsic_var } else { 0.0 }).sqrt();
                    }
                }
            }
        }
    }
    let mut velocity_bounds = args.velocity_bounds;
    if let Some(h) = velocity_halfwidth {
        let center = z * C_KMS;
        velocity_bounds = Some((center - h, center + h));
    }
    let velocity_bounds = velocity_bounds.unwrap_or_else(|| {
        let c = z * C_KMS;
        (c - args.velocity_tolerance, c + args.velocity_tolerance)
    });
    let mut sigma_kms_bounds = args.sigma_kms_bounds;
    if sigma_kms_bounds.is_none() {
        if let Some((smin, smax)) = sigma_bounds {
            if !(0.0 < smin && smin < smax) {
                return Err(E::Value("Invalid existing FIT3D observed-sigma bounds".into()));
            }
            let pysq = |x: f64| py_sq(x).map_err(|_| E::Overflow("(34, 'Numerical result out of range')".into()));
            let mut required_lower = 0.0f64;
            let mut allowed_upper = f64::INFINITY;
            for &rw in rest {
                let c0 = rw * (1.0 + velocity_bounds.0 / C_KMS);
                let c1 = rw * (1.0 + velocity_bounds.1 / C_KMS);
                let (cmin, cmax) = (nan_min2(c0, c1), nan_max2(c0, c1));
                let mut sample: Vec<f64> = (0..wl.len()).filter(|&i| wl[i] >= cmin && wl[i] <= cmax).map(|i| lsf[i]).collect();
                sample.extend(interp(&[cmin, cmax])?);
                if !sample.iter().all(|v| v.is_finite()) || sample.iter().any(|&v| v <= 0.0) {
                    return Err(E::Runtime("SciPy PM: invalid LSF in allowed centroid interval".into()));
                }
                let inst_min = sample.iter().copied().fold(f64::INFINITY, |a, b| if b < a { b } else { a });
                let inst_max = sample.iter().copied().fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
                let dl = pysq(smin)? - pysq(inst_min)?;
                let low = C_KMS * (if dl > 0.0 { dl } else { 0.0 }).sqrt() / cmin;
                if inst_max >= smax {
                    return Err(E::Runtime("SciPy PM: LSF exceeds the FIT3D observed-width maximum".into()));
                }
                let high = C_KMS * (pysq(smax)? - pysq(inst_max)?).sqrt() / cmax;
                if low > required_lower { required_lower = low; }
                if high < allowed_upper { allowed_upper = high; }
            }
            if required_lower >= allowed_upper {
                return Err(E::Runtime("SciPy PM: no intrinsic sigma obeys FIT3D width bounds".into()));
            }
            sigma_kms_bounds = Some((required_lower, allowed_upper));
        }
    }
    if fixed_velocity { velocity_0 = z * C_KMS; }
    let mut o = LinkedOptions::new(velocity_0);
    if fixed_velocity { o.fixed_velocities = vec![(0, velocity_0)]; }
    o.initial_sigma_kms = sigma_0;
    o.velocity_bounds = Some(velocity_bounds);
    o.sigma_kms_bounds = sigma_kms_bounds;
    o.bad_pixel_mask = bad.map(|b| b.to_vec());
    o.fit_padding = 30.0;
    o.max_nfev = args.max_nfev;
    o.background_degree = -1;
    let ans = fit_linked_lines(wl, gas, eflux, rest, lsf, &o).map_err(|e| match e {
        LinkedError::Value(s) => E::Value(s), LinkedError::Index(s) => E::Index(s), LinkedError::Unsupported(s) => E::Unsupported(s),
    })?;
    let mut pars = vec![0.0; n * 4];
    let mut errs = vec![0.0; n * 4];
    for i in 0..n {
        pars[i * 4..i * 4 + 4].copy_from_slice(&[rest[i], ans.flux[i], ans.disp[i], ans.vel[i]]);
        errs[i * 4..i * 4 + 4].copy_from_slice(&[f64::NAN, ans.e_flux[i], ans.e_disp[i], ans.e_vel[i]]);
    }
    let ok = (0..n).all(|i| pars[i * 4 + 1..i * 4 + 4].iter().all(|v| v.is_finite())) && (0..n).all(|i| pars[i * 4 + 2] > 0.0);
    if !ok {
        return Err(E::Runtime(format!("SciPy PM cluster has no evaluable line model: {}", ans.message)));
    }
    Ok((pars, errs))
}
