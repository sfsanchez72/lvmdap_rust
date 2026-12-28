//! Exact ports of pyFIT3D `common/stats.py` convolution helpers (`round_up_to_odd`, `smooth_ratio`,
//! `convolve_sigma`, `shift_convolve`) and `modelling/dust.py`, with the NumPy/SciPy kernels they reach:
//! `np.convolve(..., 'same')` (multiarray `_pyarray_correlate`: sequential sums for kernels <= 11 via
//! `small_correlate`, otherwise `0.0 + cblas_ddot` per output; both established empirically) and
//! `scipy.interpolate.interp1d(kind='linear', fill_value='extrapolate')` (`_call_linear`).
//! NumPy `log`/`exp`/`power` on float64 equal libm on the AVX2 host (checked), as do Rust's `ln`/`exp`/`powf`.
use crate::npcompat::{ddot_haswell, np_sum};

pub const C: f64 = 299792.458;
const LNWL_FRAC: f64 = 5.0; // __shift_convolve_lnwl_frac__

/// Python `int(x)` for a float: truncation, with the reference errors for NaN/inf.
pub fn py_int(x: f64) -> Result<i64, String> {
    if x.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
    if x.is_infinite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
    Ok(x.trunc() as i64)
}

/// `round_up_to_odd(n)`: `int(np.ceil(n))`, plus one when even (Python modulo, so -2 -> -1).
pub fn round_up_to_odd(n: f64) -> Result<i64, String> {
    let n = py_int(n.ceil())?;
    Ok(if n.rem_euclid(2) == 0 { n + 1 } else { n })
}

/// `np.convolve(a, v, mode='same')` for float64 (`a` is swapped with `v` when shorter, as NumPy does).
pub fn np_convolve_same(a: &[f64], v: &[f64]) -> Result<Vec<f64>, String> { let _prof = crate::prof::scope("pyfit3d_stats::np_convolve_same");
    let (a, v) = if v.len() > a.len() { (v, a) } else { (a, v) };
    if a.is_empty() { return Err("ValueError: a cannot be empty".into()); }
    if v.is_empty() { return Err("ValueError: v cannot be empty".into()); }
    let k: Vec<f64> = v.iter().rev().copied().collect(); // v[::-1], made contiguous
    let (n1, n2) = (a.len(), k.len());
    let n_left = n2 / 2;
    let n_right = n2 - n_left - 1;
    let dot = |x: &[f64], y: &[f64]| -> f64 { 0.0 + ddot_haswell(x, y) };
    let mut out = Vec::with_capacity(n1);
    let mut n = n2 - n_left;
    for i in 0..n_left {
        let off = n_left - i;
        out.push(dot(&a[..n], &k[off..off + n]));
        n += 1;
    }
    let mid = n1 - n2 + 1;
    for i in 0..mid {
        let x = &a[i..i + n2];
        out.push(if n2 <= 11 {
            let mut s = 0.0;
            for j in 0..n2 { s += x[j] * k[j]; }
            s
        } else {
            dot(x, &k)
        });
    }
    let mut ip = mid;
    let mut n = n2;
    for _ in 0..n_right {
        n -= 1;
        out.push(dot(&a[ip..ip + n], &k[..n]));
        ip += 1;
    }
    Ok(out)
}

/// `interp1d(x, y, assume_sorted=True, kind='linear', bounds_error=False, fill_value='extrapolate')(x_new)`.
pub fn interp1d_linear_extrapolate(x: &[f64], y: &[f64], x_new: &[f64]) -> Result<Vec<f64>, String> { let _prof = crate::prof::scope("pyfit3d_stats::interp1d_linear_extrapolate");
    if x.len() != y.len() { return Err("ValueError: x and y arrays must be equal in length along interpolation axis.".into()); }
    if x.len() < 2 { return Err("ValueError: x and y arrays must have at least 2 entries".into()); }
    let n = x.len();
    // NumPy searchsorted(side='left') with its NaN-aware less-than
    let less = |a: f64, b: f64| a < b || (b.is_nan() && !a.is_nan());
    Ok(x_new.iter().map(|&v| {
        let i = x.partition_point(|&a| less(a, v)).clamp(1, n - 1);
        let (lo, hi) = (i - 1, i);
        let slope = (y[hi] - y[lo]) / (x[hi] - x[lo]);
        slope * (v - x[lo]) + y[lo]
    }).collect())
}

/// `convolve_sigma(flux, sigma, side_box)`.
pub fn convolve_sigma(flux: &[f64], sigma: f64, side_box: i64) -> Result<Vec<f64>, String> { let _prof = crate::prof::scope("pyfit3d_stats::convolve_sigma");
    let nk = 2 * side_box + 1;
    if nk < 0 { return Err(format!("ValueError: negative dimensions are not allowed ({nk})")); }
    let kernel: Vec<f64> = (0..nk).map(|x| {
        let t = (x - side_box) as f64 / sigma;
        // map over np.arange: NumPy scalars, so `** 2` is npy_pow = libm pow(t, 2.0), which is not always t*t
        // (12 of the 601 kernel values of fibre 42 of binned 3489 differ by one ulp)
        (-0.5 * crate::redshift::np_scalar_pow(t, 2.0)).exp()
    }).collect();
    let norm = np_sum(&kernel);
    let kernel: Vec<f64> = kernel.iter().map(|k| k / norm).collect();
    let p = kernel.len();
    if flux.is_empty() { return Err("ValueError: can't extend empty axis 0 using modes other than 'constant' or 'empty'".into()); }
    let mut pad = Vec::with_capacity(flux.len() + 2 * p);
    pad.extend(std::iter::repeat_n(flux[0], p));
    pad.extend_from_slice(flux);
    pad.extend(std::iter::repeat_n(flux[flux.len() - 1], p));
    let c = np_convolve_same(&pad, &kernel)?;
    Ok(c[p..c.len() - p].to_vec())
}

/// `conv_interp` inside `shift_convolve`. `box_` is evaluated by the caller (Python argument order).
fn conv_interp(w_out: &[f64], w_in: &[f64], f_in: &[f64], sigma: f64, box_: i64, conv: bool) -> Result<Vec<f64>, String> {
    if conv {
        let f = convolve_sigma(f_in, sigma, if box_ < 3 { 3 } else { box_ })?;
        interp1d_linear_extrapolate(w_in, &f, w_out)
    } else {
        interp1d_linear_extrapolate(w_in, f_in, w_out)
    }
}

/// `np.arange(stop)` for a float stop: `ceil(stop)` values `0.0, 1.0, ...`.
fn arange_f(stop: f64) -> Vec<f64> {
    let n = stop.ceil();
    let n = if n.is_nan() || n <= 0.0 { 0 } else { n as usize };
    (0..n).map(|i| i as f64).collect()
}

/// ndarray `.min()` / `.max()` (NaN propagates).
fn amin(v: &[f64]) -> f64 { v.iter().copied().reduce(|a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }).unwrap_or(f64::NAN) }
fn amax(v: &[f64]) -> f64 { v.iter().copied().reduce(|a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }).unwrap_or(f64::NAN) }

/// `interp1d(...)` as above for a float32 `y`: `y_hi - y_lo` is taken in float32, then promoted (checked).
pub fn interp1d_linear_extrapolate_f32(x: &[f64], y: &[f32], x_new: &[f64]) -> Result<Vec<f64>, String> { let _prof = crate::prof::scope("pyfit3d_stats::interp1d_linear_extrapolate_f32");
    if x.len() != y.len() { return Err("ValueError: x and y arrays must be equal in length along interpolation axis.".into()); }
    if x.len() < 2 { return Err("ValueError: x and y arrays must have at least 2 entries".into()); }
    let n = x.len();
    let less = |a: f64, b: f64| a < b || (b.is_nan() && !a.is_nan());
    Ok(x_new.iter().map(|&v| {
        let i = x.partition_point(|&a| less(a, v)).clamp(1, n - 1);
        let (lo, hi) = (i - 1, i);
        let slope = (y[hi] - y[lo]) as f64 / (x[hi] - x[lo]);
        slope * (v - x[lo]) + y[lo] as f64
    }).collect())
}

/// Template flux handed to `shift_convolve`: float64, or float32 as read from RSP FITS files.
#[derive(Clone, Copy, Debug)]
pub enum FluxIn<'a> { F64(&'a [f64]), F32(&'a [f32]) }

/// `shift_convolve(wave_obs, wave_in, flux_in, redshift, sigma, sigma_inst)`.
pub fn shift_convolve(wave_obs: &[f64], wave_in: &[f64], flux_in: &[f64], redshift: f64, sigma: f64, sigma_inst: Option<f64>)
                      -> Result<Vec<f64>, String> {
    shift_convolve_in(wave_obs, wave_in, FluxIn::F64(flux_in), redshift, sigma, sigma_inst)
}

/// `shift_convolve` for either input dtype. float32 matters only where the reference interpolates the raw
/// flux; `np.convolve` with the float64 kernel promotes the padded float32 flux exactly.
pub fn shift_convolve_in(wave_obs: &[f64], wave_in: &[f64], flux_in: FluxIn, redshift: f64, sigma: f64, sigma_inst: Option<f64>)
                         -> Result<Vec<f64>, String> { let _prof = crate::prof::scope("pyfit3d_stats::shift_convolve_in");
    let zf = 1.0 + redshift;
    let wave_in_of: Vec<f64> = wave_in.iter().map(|w| w * zf).collect();
    if wave_in_of.len() < 2 { return Err("IndexError: index 1 is out of bounds".into()); }
    let dpix_ini = wave_in_of[1] - wave_in_of[0];
    let Some(sigma_inst) = sigma_inst else {
        let rsigma = sigma / dpix_ini;
        let wide: Vec<f64>;
        let f = match flux_in { FluxIn::F64(f) => f, FluxIn::F32(f) => { wide = f.iter().map(|&v| v as f64).collect(); &wide } };
        return conv_interp(wave_obs, &wave_in_of, f, rsigma, py_int(3.0 * rsigma)?, true);
    };
    let dpix = dpix_ini;
    let (w_min, w_max) = (amin(&wave_in_of), amax(&wave_in_of));
    let n_sub = (w_max - w_min) / dpix;
    let wave: Vec<f64> = arange_f(n_sub).iter().map(|i| w_min + dpix * i).collect();
    let ln_wave: Vec<f64> = wave.iter().map(|w| w.ln()).collect();
    if ln_wave.len() < 2 { return Err("IndexError: index 1 is out of bounds".into()); }
    let ln_dpix = (ln_wave[1] - ln_wave[0]) / LNWL_FRAC;
    let (ln_min, ln_max) = (amin(&ln_wave), amax(&ln_wave));
    let n_ln = (ln_max - ln_min) / ln_dpix;
    let new_ln_wave: Vec<f64> = arange_f(n_ln).iter().map(|i| ln_min + ln_dpix * i).collect();
    let rsigma_inst = sigma_inst / dpix;
    let new_wave_inst: Vec<f64> = new_ln_wave.iter().map(|v| v.exp()).collect();
    // Keyword arguments are evaluated in order: the nested f_in calls run before the outer sigma/box.
    let f1 = match flux_in {
        FluxIn::F64(f) => conv_interp(&wave, &wave_in_of, f, f64::NAN, 0, false)?,
        FluxIn::F32(f) => interp1d_linear_extrapolate_f32(&wave_in_of, f, &wave)?,
    };
    let box_mid = py_int(6.0 * rsigma_inst)?;
    let f2 = conv_interp(&new_wave_inst, &wave, &f1, rsigma_inst, box_mid, rsigma_inst > 0.5)?;
    let s_out = (if sigma == 0.0 { 1.0 } else { sigma }) / C / ln_dpix;
    let box_out = py_int(5.0 * (500.0 / C) / ln_dpix)?;
    conv_interp(wave_obs, &new_wave_inst, &f2, s_out, box_out, true)
}

/// `smooth_ratio(flux_ratio, sigma, kernel_size_factor)`. Like the reference it replaces non-finite
/// values of `flux_ratio` by 1 in place.
pub fn smooth_ratio(flux_ratio: &mut [f64], sigma: f64, kernel_size_factor: Option<f64>) -> Result<Vec<f64>, String> { let _prof = crate::prof::scope("pyfit3d_stats::smooth_ratio");
    let sigma = if sigma < 1.0 { 1.0 } else { sigma };
    let ksf = kernel_size_factor.unwrap_or(7.0 * (2.0 * crate::redshift::np_scalar_pow(2.0 * 2f64.ln(), 0.5)));
    for v in flux_ratio.iter_mut() { if !v.is_finite() { *v = 1.0; } }
    let ks = round_up_to_odd(py_int(ksf * sigma)? as f64)?;
    if ks < 0 { return Err("smooth_ratio: negative kernel size not supported".into()); }
    let sm = crate::redshift::st_median_filter(ks as usize, flux_ratio);
    // np.clip(x, 0, None): NaN kept, -0.0 -> +0.0 (checked); then non-finite -> 1
    Ok(sm.into_iter().map(|x| if x.is_nan() { x } else if x > 0.0 { x } else { 0.0 })
        .map(|x| if x.is_finite() { x } else { 1.0 }).collect())
}

// ------------------------------------------------------------------------------------------ dust.py

/// `Cardelli_extlaw(l, R_V)`.
pub fn cardelli_extlaw(l: &[f64], r_v: f64) -> Vec<f64> {
    l.iter().map(|&li| cardelli_xy(10000.0 / li, 10000.0 / li - 1.82, r_v)).collect()
}

/// `Cardelli_extlaw(l, R_V)` for a float32 `l` (an lvmSFrame WAVE): `x[i] = 10000/l[i]` and
/// `y[i] = 10000/l[i] - 1.82` are float32 scalar operations (weak Python operands), stored into float64 arrays.
pub fn cardelli_extlaw_f32(l: &[f32], r_v: f64) -> Vec<f64> {
    l.iter().map(|&li| cardelli_xy((10000.0f32 / li) as f64, (10000.0f32 / li - 1.82f32) as f64, r_v)).collect()
}

/// The float64 body of `Cardelli_extlaw` for one element.
fn cardelli_xy(x: f64, y: f64, r_v: f64) -> f64 {
    let p = f64::powf;
    {
        let (mut a, mut b, mut fa, mut fb) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        if x >= 8.0 && x <= 10.0 {
            let t = x - 8.0;
            a = -1.073 - 0.628 * t + 0.137 * (t * t) - 0.07 * p(t, 3.0);
            b = 13.67 + 4.257 * t - 0.42 * (t * t) + 0.374 * p(t, 3.0);
        }
        if x >= 5.9 && x < 8.0 {
            let t = x - 5.9;
            fa = -0.04473 * (t * t) - 0.009779 * p(t, 3.0);
            fb = 0.213 * (t * t) + 0.1207 * p(t, 3.0);
        }
        if x >= 3.3 && x < 8.0 {
            let (u, v) = (x - 4.67, x - 4.62);
            a = 1.752 - 0.316 * x - 0.104 / (u * u + 0.341) + fa;
            b = -3.09 + 1.825 * x + 1.206 / (v * v + 0.263) + fb;
        }
        if x >= 1.1 && x < 3.3 {
            a = 1.0 + 0.17699 * y - 0.50447 * (y * y) - 0.02427 * p(y, 3.0) + 0.72085 * p(y, 4.0) + 0.01979 * p(y, 5.0)
                - 0.7753 * p(y, 6.0) + 0.32999 * p(y, 7.0);
            b = 1.41338 * y + 2.28305 * (y * y) + 1.07233 * p(y, 3.0) - 5.38434 * p(y, 4.0) - 0.62251 * p(y, 5.0)
                + 5.3026 * p(y, 6.0) - 2.09002 * p(y, 7.0);
        }
        if x >= 0.3 && x < 1.1 {
            a = 0.574 * p(x, 1.61);
            b = -0.527 * p(x, 1.61);
        }
        a + b / r_v
    }
}

/// `Charlot_extlaw(l, mu)` -> (t_lambda_Y, t_lambda_O).
pub fn charlot_extlaw(l: &[f64], mu: f64) -> (Vec<f64>, Vec<f64>) {
    let y: Vec<f64> = l.iter().map(|v| (v / 5500.0).powf(-0.7)).collect();
    let o = y.iter().map(|v| mu * v).collect();
    (y, o)
}

/// `Calzetti_extlaw(l, R_V)`; prints the reference warning when a wavelength is outside (1200, 22000).
pub fn calzetti_extlaw(l: &[f64], r_v: f64) -> Vec<f64> {
    let k = 2.659 / r_v;
    let q = l.iter().map(|&li| {
        let x = 10000.0 / li;
        let mut q = 0.0;
        if li >= 1200.0 && li <= 6300.0 {
            q = k * (-2.156 + 1.509 * x - 0.198 * (x * x) + 0.011 * x.powf(3.0)) + 1.0;
        }
        if li >= 6300.0 && li <= 22000.0 {
            q = k * (-1.857 + 1.04 * x) + 1.0;
        }
        q
    }).collect();
    if l.iter().any(|&v| v < 1200.0 || v > 22000.0) {
        println!("[Calzetti_extlaw] WARNING! some lambda outside valid range (1200, 22000.)");
    }
    q
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExtLaw { Ccm, Cal }

/// `calc_extlaw(l, R_V, extlaw)`; `extlaw` other than 'CCM'/'CAL' raises the reference ValueError.
pub fn calc_extlaw(l: &[f64], r_v: f64, extlaw: Option<&str>) -> Result<Vec<f64>, String> {
    match extlaw {
        Some("CCM") => Ok(cardelli_extlaw(l, r_v)),
        Some("CAL") => Ok(calzetti_extlaw(l, r_v)),
        other => Err(format!("ValueError: [lvmdap.pyFIT3D.modelling.dust]: extlaw {} not inexistent. TryCCM (Cardelli extinction law) orCAL (Calzetti extinction law).",
                             other.unwrap_or("None"))),
    }
}

/// `spec_apply_dust(wave, flux, AV, R_V, extlaw='CCM')` with a float32 `wave` (Cardelli law only).
pub fn spec_apply_dust_ccm_f32(wave: &[f32], flux: &[f64], av: f64, r_v: f64) -> Result<Vec<f64>, String> {
    let q = cardelli_extlaw_f32(wave, r_v);
    let s = -0.4 * av;
    let dust: Vec<f64> = q.iter().map(|q| 10f64.powf(s * q)).collect();
    if wave.is_empty() || flux.len() % wave.len() != 0 { return Err("ValueError: operands could not be broadcast together".into()); }
    Ok(flux.iter().enumerate().map(|(i, f)| f * dust[i % wave.len()]).collect())
}

/// `spec_apply_dust(wave, flux, AV, R_V, extlaw)` for `flux` rows of `wave.len()` values (1-D or 2-D).
pub fn spec_apply_dust(wave: &[f64], flux: &[f64], av: f64, r_v: Option<f64>, extlaw: Option<&str>) -> Result<Vec<f64>, String> { let _prof = crate::prof::scope("pyfit3d_stats::spec_apply_dust");
    let q = calc_extlaw(wave, r_v.unwrap_or(3.1), Some(extlaw.unwrap_or("CCM")))?;
    let s = -0.4 * av;
    let dust: Vec<f64> = q.iter().map(|q| 10f64.powf(s * q)).collect();
    if wave.is_empty() || flux.len() % wave.len() != 0 { return Err("ValueError: operands could not be broadcast together".into()); }
    Ok(flux.iter().enumerate().map(|(i, f)| f * dust[i % wave.len()]).collect())
}
