//! `lvmdap/stellar_ccf.py` (LVM-DAP 2.1.6): per-spectrum stellar cross-correlation guesses
//! (`_correlation`, `_main_lobe`, `measure_stellar_ccf`), transcribed statement by statement.
//!
//! Building blocks:
//! - `scipy.signal.correlate(method='fft')` is `pocketfft::correlate_full_fft`.
//! - `tukey(M, 0.1)` follows scipy's expression order.
//! - `median_fit_spectrum(..., method='spline')` is `decompose::median_fit_spectrum_spline`.
//! - `gaussian_filter1d(mode='nearest')` is `ndimage_gauss`.
//! - `model @ _LSF_WEIGHTS` is the same OpenBLAS `cblas_dgemv` NumPy's matmul calls (RowMajor, NoTrans, lda 12).
//! - `np.average` and `np.std(ddof=1)` use NumPy pairwise sums.
//! - `np.searchsorted` is NumPy's binsearch, including the sorted-keys shortcut.
//! - The noisy mocks use `Generator(PCG64(SeedSequence(entropy))).normal(0., noise_error)`.
//!
//! `_LSF_NODES` and `_LSF_WEIGHTS` are the module constants `hermgauss(12)` with the weights divided by
//! `sqrt(pi)`, held as their float64 bits; the replay re-checks them against Python. A Python `except Exception`
//! in `prepare` and in the mock loop is honoured for real errors, but Unsupported refusals propagate.
use crate::npcompat::{np_interp, np_median, np_sum};

pub const C_KMS: f64 = 299792.458;
pub const NOISY_MOCKS: usize = 50;
pub const CCF_COLUMNS: [&str; 6] = ["ccf_vel", "e_ccf_vel", "ccf_disp", "e_ccf_disp", "ccf_peak", "ccf_valid"];
const LSF_NODES: [u64; 12] = [0xc00f1e2816564d1d, 0xc0082a43be9fd8fd, 0xc0023c6e354e051a, 0xbff9901baab5e16f, 0xbfee544851fcf567, 0xbfd41c83aac617e1,
                              0x3fd41c83aac617e1, 0x3fee544851fcf567, 0x3ff9901baab5e16f, 0x40023c6e354e051a, 0x40082a43be9fd8fd, 0x400f1e2816564d1d];
const LSF_WEIGHTS: [u64; 12] = [0x3e8421b5e3a9a587, 0x3f095c5c157281bd, 0x3f620cd2ffcb83b7, 0x3f9dd0c3d967e096, 0x3fc2cfd0f478e08f, 0x3fd496261e3f1ff7,
                                0x3fd496261e3f1ff7, 0x3fc2cfd0f478e08f, 0x3f9dd0c3d967e096, 0x3f620cd2ffcb83b7, 0x3f095c5c157281bd, 0x3e8421b5e3a9a587];

pub fn lsf_nodes() -> [f64; 12] { LSF_NODES.map(f64::from_bits) }
pub fn lsf_weights() -> [f64; 12] { LSF_WEIGHTS.map(f64::from_bits) }

/// `_SIGMA_GRID_KMS = np.arange(0., 401., 20.)`.
fn sigma_grid() -> Vec<f64> { crate::decompose::np_arange(0.0, 401.0, 20.0) }

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_dgemv64_"]
    fn gemv(layout: i32, trans: i32, m: i64, n: i64, alpha: f64, a: *const f64, lda: i64, x: *const f64, incx: i64,
            beta: f64, y: *mut f64, incy: i64);
}

/// `scipy.signal.windows.tukey(M, alpha)` (sym=True, 0 < alpha < 1): `concat(w1, ones, w3)` over the slices
/// `n[0:width+1]`, `n[width+1:M-width-1]`, `n[M-width-1:]` with `width = floor(alpha*(M-1)/2.0)`.
pub fn tukey(m: usize, alpha: f64) -> Result<Vec<f64>, String> {
    if m <= 1 || alpha <= 0.0 { return Ok(vec![1.0; m]); }
    if alpha >= 1.0 { return Err("Unsupported: tukey alpha >= 1 (hann window) not ported".into()); }
    let width = (alpha * (m - 1) as f64 / 2.0).floor() as usize;
    let mm1 = (m - 1) as f64;
    let pi = std::f64::consts::PI;
    let s1 = (0, (width + 1).min(m));
    let s2 = ((width + 1).min(m), (m - width - 1).max((width + 1).min(m)));
    let s3 = (m - width - 1, m);
    let mut w = Vec::with_capacity(m);
    for i in s1.0..s1.1 { w.push(0.5 * (1.0 + (pi * (-1.0 + 2.0 * i as f64 / alpha / mm1)).cos())); }
    for _ in s2.0..s2.1 { w.push(1.0); }
    for i in s3.0..s3.1 { w.push(0.5 * (1.0 + (pi * (-2.0 / alpha + 1.0 + 2.0 * i as f64 / alpha / mm1)).cos())); }
    Ok(w)
}

/// NumPy's float64 `<` for sorting and searching (NaNs sort last).
fn np_lt(a: f64, b: f64) -> bool { a < b || (b.is_nan() && !a.is_nan()) }

/// `np.searchsorted(arr, keys)` (side='left'), NumPy `binsearch<left>` with its sorted-keys shortcut.
pub fn searchsorted_left(arr: &[f64], keys: &[f64]) -> Vec<usize> {
    let n = arr.len();
    let mut out = Vec::with_capacity(keys.len());
    if keys.is_empty() { return out; }
    let (mut min_idx, mut max_idx) = (0usize, n);
    let mut last = keys[0];
    for &k in keys {
        if np_lt(last, k) { max_idx = n; } else { min_idx = 0; max_idx = if max_idx < n { max_idx + 1 } else { n }; }
        last = k;
        while min_idx < max_idx {
            let mid = min_idx + ((max_idx - min_idx) >> 1);
            if np_lt(arr[mid], k) { min_idx = mid + 1; } else { max_idx = mid; }
        }
        out.push(min_idx);
    }
    out
}

/// `np.argmax` (the first NaN wins, otherwise the first maximum).
fn argmax(a: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in a.iter().enumerate() {
        if x.is_nan() { return i; }
        if x > a[best] { best = i; }
    }
    best
}

/// `np.maximum(x, 0)` (NaN propagates).
fn np_max0(x: f64) -> f64 { if x.is_nan() { x } else if x >= 0.0 { x } else { 0.0 } }

/// `_correlation(data, template, window, extent)`.
pub fn correlation(data: &[f64], template: &[f64], window: &[f64], extent: usize) -> Result<Vec<f64>, String> {
    let middle = template.len() - 1;
    let (a, b) = (middle - extent, middle + extent + 1);
    let dw: Vec<f64> = data.iter().zip(window).map(|(&d, &w)| d * w).collect();
    let tw: Vec<f64> = template.iter().zip(window).map(|(&t, &w)| t * w).collect();
    let numerator = crate::pocketfft::correlate_full_fft(&dw, &tw)?;
    let d2: Vec<f64> = data.iter().zip(window).map(|(&d, &w)| (d * d) * w).collect();
    let power_data = crate::pocketfft::correlate_full_fft(&d2, window)?;
    let t2: Vec<f64> = template.iter().zip(window).map(|(&t, &w)| (t * t) * w).collect();
    let power_template = crate::pocketfft::correlate_full_fft(window, &t2)?;
    let sel = |v: &[f64]| -> Vec<f64> { (a..b).map(|i| v.get(i).copied().unwrap_or(f64::NAN)).collect() };
    let (num, pd, pt) = (sel(&numerator), sel(&power_data), sel(&power_template));
    Ok((0..num.len()).map(|i| {
        let overlap = pd[i] > 0.0 && pt[i] > 0.0;
        let norm = np_max0(pd[i]).sqrt() * np_max0(pt[i]).sqrt();
        if overlap { num[i] / norm } else { 0.0 }
    }).collect())
}

/// `np.average(a, weights=w)` (ZeroDivisionError when the weights sum to zero).
fn np_average(a: &[f64], w: &[f64]) -> Result<f64, String> {
    let scl = np_sum(w);
    if scl == 0.0 { return Err("ZeroDivisionError: Weights sum to zero, can't be normalized".into()); }
    let prod: Vec<f64> = a.iter().zip(w).map(|(&x, &y)| x * y).collect();
    Ok(np_sum(&prod) / scl)
}

/// `_main_lobe(velocity, ccf)` -> (centre, width, peak).
pub fn main_lobe(velocity: &[f64], ccf: &[f64]) -> Result<(f64, f64, f64), String> {
    let pi = argmax(ccf);
    let peak = ccf[pi];
    if peak <= 0.0 { return Ok((f64::NAN, f64::NAN, peak)); }
    let left = ccf[..pi].iter().rposition(|&x| x <= 0.0);
    let right = ccf[pi + 1..].iter().position(|&x| x <= 0.0);
    let start = left.map_or(0, |l| l + 1);
    let stop = right.map_or(ccf.len(), |r| pi + 1 + r);
    if (stop as i64) - (start as i64) < 3 { return Ok((f64::NAN, f64::NAN, peak)); }
    let v = &velocity[start..stop];
    let w = &ccf[start..stop];
    let centre = np_average(v, w)?;
    let dev: Vec<f64> = v.iter().map(|&x| (x - centre) * (x - centre)).collect();
    let width = np_average(&dev, w)?.sqrt();
    Ok((centre, width, peak))
}

/// The `_curve` diagnostic entry of the result.
#[derive(Clone, Debug, PartialEq)]
pub struct CcfCurve {
    pub velocity: Vec<f64>,
    pub z_centre: f64,
    pub search_kms: (f64, f64),
    /// `keep['ccf']` (absent when the observed spectrum could not be prepared).
    pub ccf: Option<Vec<f64>>,
    pub centre: f64,
    pub width: f64,
    pub calibration: Option<(Vec<f64>, Vec<f64>)>,
}

/// `_curve`: absent, set to NaN by `dict.fromkeys(result, np.nan)`, or the diagnostic.
#[derive(Clone, Debug, PartialEq)]
pub enum CurveEntry { Absent, Nan, Curve(CcfCurve) }

/// The returned dict: the `CCF_COLUMNS` values, `unresolved_sigma_limit` and `_curve`. `ccf_valid` is NaN or the
/// int 0, 1 or 3.
#[derive(Clone, Debug, PartialEq)]
pub struct CcfResult {
    pub ccf_vel: f64, pub e_ccf_vel: f64, pub ccf_disp: f64, pub e_ccf_disp: f64, pub ccf_peak: f64,
    pub ccf_valid: Option<i64>, pub unresolved_sigma_limit: f64, pub curve: CurveEntry,
}

impl CcfResult {
    fn empty() -> Self {
        CcfResult { ccf_vel: f64::NAN, e_ccf_vel: f64::NAN, ccf_disp: f64::NAN, e_ccf_disp: f64::NAN, ccf_peak: f64::NAN,
                    ccf_valid: None, unresolved_sigma_limit: f64::NAN, curve: CurveEntry::Absent }
    }
    /// `dict.fromkeys(result, np.nan)`.
    fn all_nan(&self) -> Self {
        let mut r = Self::empty();
        if self.curve != CurveEntry::Absent { r.curve = CurveEntry::Nan; }
        r
    }
}

/// Inputs of `measure_stellar_ccf`.
pub struct CcfInput<'a> {
    pub wave: &'a [f64], pub flux: &'a [f64], pub error: &'a [f64], pub lsf: &'a [f64], pub excluded: &'a [bool],
    /// `(template_wave, template_flux)` or None.
    pub template: Option<(&'a [f64], &'a [f64])>,
    pub z_centre: f64, pub redshift_bounds: (f64, f64), pub window: (f64, f64), pub continuum_width: f64,
    /// SeedSequence entropy words (`None`: fresh OS entropy, refused when draws are needed).
    pub seed_words: Option<Vec<u32>>,
    pub half_range_kms: f64,
}

fn is_unsupported(e: &str) -> bool { e.starts_with("Unsupported") }

/// `measure_stellar_ccf(wave, flux, error, lsf, excluded, template, z_centre, redshift_bounds, window,
/// continuum_width, seed=, half_range_kms=)`.
pub fn measure_stellar_ccf(inp: &CcfInput) -> Result<CcfResult, String> { let _prof = crate::prof::scope("stellar_ccf::measure_stellar_ccf");
    let mut result = CcfResult::empty();
    let half = inp.half_range_kms;
    let wave = inp.wave;
    let z = inp.z_centre;
    let Some((twave, tflux)) = inp.template else { return Ok(result) };
    if wave.len() < 2 || !(half > 0.0) || inp.excluded.iter().all(|&e| e) || !z.is_finite() || z <= -1.0 {
        return Ok(result);
    }
    let (low0, high0) = (inp.window.0 * (1.0 + z), inp.window.1 * (1.0 + z));
    // Python max/min on two numbers: the second wins only when strictly larger/smaller
    let low = if wave[0] > low0 { wave[0] } else { low0 };
    let last = wave[wave.len() - 1];
    let high = if last < high0 { last } else { high0 };
    if !(0.0 < low && low < high) { return Ok(result); }
    let pixel_velocity = 5.0;
    let step = pixel_velocity / C_KMS;
    let log_wave: Vec<f64> = wave.iter().map(|&w| w.ln()).collect();
    let log_grid = crate::decompose::np_arange(low.ln(), high.ln(), step);
    let grid: Vec<f64> = log_grid.iter().map(|&x| x.exp()).collect();
    let ce = (half / pixel_velocity / (1.0 + z)).ceil();
    if !ce.is_finite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
    let extent = (ce as i64).min(grid.len() as i64 - 1);
    if extent < 1 { return Ok(result); }
    let extent = extent as usize;
    let velocity: Vec<f64> = (-(extent as i64)..=(extent as i64))
        .map(|i| C_KMS * (z + (1.0 + z) * ((i as f64) * step).exp_m1())).collect();
    let (v_low, v_high) = (C_KMS * inp.redshift_bounds.0, C_KMS * inp.redshift_bounds.1);
    let cz = C_KMS * z;
    let search: Vec<bool> = velocity.iter().map(|&v| (v - cz).abs() <= half).collect();
    if search.iter().filter(|&&s| s).count() < 3 { return Ok(result); }
    let vsearch: Vec<f64> = velocity.iter().zip(&search).filter(|(_, &s)| s).map(|(&v, _)| v).collect();

    let n = wave.len();
    let right: Vec<usize> = searchsorted_left(&log_wave, &log_grid).into_iter().map(|r| r.clamp(1, n - 1)).collect();
    let (start, stop) = (right[0] - 1, right[right.len() - 1] + 1);
    let right: Vec<usize> = right.iter().map(|&r| r - start).collect();
    let left: Vec<usize> = right.iter().map(|&r| r - 1).collect();
    let coords = &log_wave[start..stop];
    let fraction: Vec<f64> = (0..log_grid.len())
        .map(|i| (log_grid[i] - coords[left[i]]) / (coords[right[i]] - coords[left[i]])).collect();
    let rebin = |values: &[f64]| -> Vec<f64> {
        (0..fraction.len()).map(|i| (1.0 - fraction[i]) * values[left[i]] + fraction[i] * values[right[i]]).collect()
    };
    let nn = stop - start;
    let lsf = &inp.lsf[start..stop];
    let valid_lsf: Vec<bool> = lsf.iter().map(|&s| s.is_finite() && s > 0.0).collect();
    if !valid_lsf.iter().any(|&v| v) { return Ok(result); }
    let med = np_median(&lsf.iter().zip(&valid_lsf).filter(|(_, &v)| v).map(|(&s, _)| s).collect::<Vec<f64>>());
    let inst: Vec<f64> = (0..nn).map(|i| if valid_lsf[i] { lsf[i] } else { med }).collect();
    let nodes = lsf_nodes();
    let weights12 = lsf_weights();
    let sqrt2 = 2f64.sqrt();
    let mut sample = vec![0.0f64; nn * 12];
    for i in 0..nn { let s = sqrt2 * inst[i]; for j in 0..12 { sample[i * 12 + j] = wave[start + i] + s * nodes[j]; } }
    let scaled: Vec<f64> = sample.iter().map(|&s| s / (1.0 + z)).collect();
    let model = np_interp(&scaled, twave, tflux);
    let mut native_template = vec![0.0f64; nn];
    // SAFETY: model is nn x 12 row-major (lda 12), weights12 has 12 values, native_template has nn.
    unsafe { gemv(101, 111, nn as i64, 12, 1.0, model.as_ptr(), 12, weights12.as_ptr(), 1, 0.0, native_template.as_mut_ptr(), 1) };
    let log_template = rebin(&native_template);
    let (t0, tl) = (twave[0], twave[twave.len() - 1]);
    let valid: Vec<bool> = (0..nn).map(|i| {
        let in_t = scaled[i * 12] >= t0 && scaled[i * 12 + 11] <= tl;
        let e = inp.error[start + i];
        valid_lsf[i] && in_t && !inp.excluded[start + i] && inp.flux[start + i].is_finite() && e.is_finite() && e > 0.0
            && native_template[i].is_finite()
    }).collect();
    let good: Vec<bool> = (0..left.len()).map(|i| valid[left[i]] && valid[right[i]]).collect();
    if good.iter().filter(|&&g| g).count() < 3 { return Ok(result); }
    let weights: Vec<f64> = tukey(grid.len(), 0.1)?.iter().zip(&good).map(|(&t, &g)| t * if g { 1.0 } else { 0.0 }).collect();

    let prepare = |values: &[f64]| -> Result<Option<Vec<f64>>, String> {
        let masked: Vec<f64> = values.iter().zip(&good).map(|(&v, &g)| if g { v } else { f64::NAN }).collect();
        match crate::decompose::median_fit_spectrum_spline(&grid, &masked, inp.continuum_width, 3, 1) {
            Ok(cont) => Ok(Some((0..values.len()).map(|i| {
                let usable = good[i] && values[i].is_finite() && cont[i].is_finite() && cont[i] > 0.0;
                (if usable { values[i] / cont[i] } else { 1.0 }) - 1.0
            }).collect())),
            Err(e) if is_unsupported(&e) => Err(e),
            Err(_) => Ok(None),
        }
    };
    let any_nonzero = |v: &[f64]| v.iter().any(|&x| x != 0.0);
    let prepared_template = match prepare(&log_template)? {
        Some(p) if any_nonzero(&p) => p,
        _ => return Ok(result),
    };
    let moments = |values: &[f64], keep: &mut Option<Vec<f64>>| -> Result<(f64, f64, f64), String> {
        let prepared = match prepare(values)? { Some(p) if any_nonzero(&p) => p, _ => return Ok((f64::NAN, f64::NAN, f64::NAN)) };
        let curve = correlation(&prepared, &prepared_template, &weights, extent)?;
        let cs: Vec<f64> = curve.iter().zip(&search).filter(|(_, &s)| s).map(|(&c, _)| c).collect();
        *keep = Some(cs.clone());
        main_lobe(&vsearch, &cs)
    };
    let observed: Vec<f64> = inp.flux[start..stop].to_vec();
    let mut keep = None;
    let (centre, width, peak) = moments(&rebin(&observed), &mut keep)?;
    let mut curve = CcfCurve { velocity: vsearch.clone(), z_centre: z, search_kms: (vsearch[0], vsearch[vsearch.len() - 1]),
                               ccf: keep, centre, width, calibration: None };
    result.curve = CurveEntry::Curve(curve.clone());
    result.ccf_peak = peak;
    if !peak.is_finite() { return Ok(result); }
    result.ccf_valid = Some(0);
    if peak < 0.2 || !(v_low <= centre && centre <= v_high) { return Ok(result); }

    let (mut cal_w, mut cal_s, mut cal_b): (Vec<f64>, Vec<f64>, Vec<f64>) = (vec![], vec![], vec![]);
    for s in sigma_grid() {
        let broadened = if s != 0.0 {
            crate::ndimage_gauss::gaussian_filter1d(&log_template, s / pixel_velocity, crate::ndimage_gauss::Mode::Nearest, 0.0, 4.0)
                .map_err(|e| format!("ValueError: {e}"))?
        } else { log_template.clone() };
        let (mc, mw, _) = moments(&broadened, &mut None)?;
        if !(mc.is_finite() && mw.is_finite()) || (!cal_w.is_empty() && mw <= cal_w[cal_w.len() - 1]) { break; }
        cal_w.push(mw);
        cal_s.push(s);
        cal_b.push(mc - cz);
    }
    curve.calibration = Some((cal_s.clone(), cal_w.clone()));
    result.curve = CurveEntry::Curve(curve);
    if cal_w.is_empty() { return Ok(result.all_nan()); }

    let calibrated = |centre: f64, width: f64, peak: f64| -> (f64, f64) {
        if !(peak >= 0.2) || !(v_low <= centre && centre <= v_high) { return (f64::NAN, f64::NAN); }
        let mut centre = centre;
        let mut dispersion = f64::NAN;
        let unresolved = width < cal_w[0];
        if unresolved {
            dispersion = 0.0;
            centre -= cal_b[0];
        } else if cal_w.len() > 1 && width <= cal_w[cal_w.len() - 1] {
            dispersion = np_interp(&[width], &cal_w, &cal_s)[0];
            centre -= np_interp(&[width], &cal_w, &cal_b)[0];
        }
        if !(v_low <= centre && centre <= v_high) { return (f64::NAN, f64::NAN); }
        (centre, dispersion)
    };
    let (mv, md) = calibrated(centre, width, peak);
    if !mv.is_finite() { return Ok(result); }
    if width < cal_w[0] { result.unresolved_sigma_limit = sigma_grid()[1]; }
    result.ccf_vel = mv;
    result.ccf_disp = md;
    result.ccf_valid = Some(if md.is_finite() { 3 } else { 1 });
    let words = inp.seed_words.as_ref().ok_or("Unsupported: measure_stellar_ccf seed=None (OS entropy)")?;
    let mut rng = crate::rng::Generator::from_words(&crate::rng::seed_words(words));
    let noise: Vec<f64> = (0..nn).map(|i| if valid[i] { inp.error[start + i] } else { 0.0 }).collect();
    let mut draws: Vec<(f64, f64)> = Vec::new();
    for _ in 0..NOISY_MOCKS {
        let noisy: Vec<f64> = (0..nn).map(|i| observed[i] + (0.0 + noise[i] * rng.normal())).collect();
        match moments(&rebin(&noisy), &mut None) {
            Ok((c, w, p)) => draws.push(calibrated(c, w, p)),
            Err(e) if is_unsupported(&e) => return Err(e),
            Err(_) => continue,
        }
    }
    if draws.is_empty() || !draws.iter().any(|d| d.0.is_finite()) { return Ok(result.all_nan()); }
    for col in 0..2 {
        let finite: Vec<f64> = draws.iter().map(|d| if col == 0 { d.0 } else { d.1 }).filter(|x| x.is_finite()).collect();
        if finite.len() >= 2 {
            let nf = finite.len() as f64;
            let mean = np_sum(&finite) / nf;
            let sq: Vec<f64> = finite.iter().map(|&x| (x - mean) * (x - mean)).collect();
            let sd = (np_sum(&sq) / (nf - 1.0)).sqrt();
            if col == 0 { result.e_ccf_vel = sd; } else { result.e_ccf_disp = sd; }
        }
    }
    if !md.is_finite() { result.e_ccf_disp = f64::NAN; }
    Ok(result)
}
