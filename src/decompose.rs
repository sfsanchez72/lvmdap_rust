//! Exact translation of `dap_tools.median_fit_spectrum` (method = 'spline') and `dap_tools.decompose_spectrum`
//! (LVM-DAP 2.1.6), on top of the FITPACK port in `fitpack.rs`.
use crate::fitpack::{curfit_interpolating, splev};
use crate::npcompat::np_median;

/// `np.arange(start, stop, step)` for float64: length `ceil((stop - start) / step)`, then
/// `buffer[i] = start + i*delta` with `delta = (start + step) - start` (NumPy `DOUBLE_fill`).
pub fn np_arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let len = ((stop - start) / step).ceil();
    let len = if len.is_nan() || len <= 0.0 { 0 } else { len as usize };
    let mut out = Vec::with_capacity(len);
    if len >= 1 {
        out.push(start);
    }
    if len >= 2 {
        out.push(start + step);
    }
    let delta = if len >= 2 { out[1] - start } else { 0.0 };
    for i in 2..len {
        out.push(start + i as f64 * delta);
    }
    out
}

/// `median_fit_spectrum(wave, spec, dw, method='spline', spline_k=3, spline_s=0.0, min_points_bin=1)`.
pub fn median_fit_spectrum_spline(wave: &[f64], spec: &[f64], dw: f64, spline_k: usize, min_points_bin: usize)
    -> Result<Vec<f64>, String> {
    let (xn, yn) = match median_nodes(wave, spec, dw, min_points_bin)? { Some(v) => v, None => return Ok(vec![f64::NAN; wave.len()]) };
    let k = spline_k.min(xn.len() - 1).max(1);
    // UnivariateSpline.validate_input with s = 0
    if xn.windows(2).any(|p| !(p[1] - p[0] >= 0.0)) {
        return Err("ValueError: x must be increasing".into());
    }
    if xn.windows(2).any(|p| !(p[1] - p[0] > 0.0)) {
        return Err("ValueError: x must be strictly increasing if s = 0".into());
    }
    let spl = curfit_interpolating(&xn, &yn, k);
    Ok(splev(&spl, wave))
}

/// The binned-median node stage of `median_fit_spectrum`, shared by both methods: `None` when fewer than two
/// finite samples or nodes remain (the function then returns an all-NaN trend).
pub fn median_nodes(wave: &[f64], spec: &[f64], dw: f64, min_points_bin: usize) -> Result<Option<(Vec<f64>, Vec<f64>)>, String> {
    if dw <= 0.0 {
        return Err("ValueError: `dw` must be > 0.".into());
    }
    let finite: Vec<usize> = (0..wave.len()).filter(|&i| wave[i].is_finite() && spec[i].is_finite()).collect();
    if finite.len() < 2 {
        return Ok(None);
    }
    // idx = np.argsort(w) on w = wave[finite] (default kind, float64): NumPy 2.3.5 AVX2 tie order (D8)
    let wf: Vec<f64> = finite.iter().map(|&i| wave[i]).collect();
    let idx: Vec<usize> = crate::np_argsort::np_argsort_f64(&wf).into_iter().map(|k| finite[k]).collect();
    let w: Vec<f64> = idx.iter().map(|&i| wave[i]).collect();
    let s: Vec<f64> = idx.iter().map(|&i| spec[i]).collect();
    let wmin = w.iter().copied().fold(f64::INFINITY, f64::min);
    let wmax = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut bins = np_arange(wmin, wmax + dw, dw);
    if bins.len() < 2 {
        bins = vec![wmin, wmax + 1e-06];
    }
    let (mut xn, mut yn) = (Vec::new(), Vec::new());
    for i in 0..bins.len() - 1 {
        let sel: Vec<usize> = (0..w.len()).filter(|&q| w[q] >= bins[i] && w[q] < bins[i + 1]).collect();
        if sel.len() >= min_points_bin && !sel.is_empty() {
            xn.push(np_median(&sel.iter().map(|&q| w[q]).collect::<Vec<_>>()));
            yn.push(np_median(&sel.iter().map(|&q| s[q]).collect::<Vec<_>>()));
        }
    }
    if xn.len() < 2 {
        return Ok(None);
    }
    Ok(Some((xn, yn)))
}

/// Output of `decompose_spectrum`.
pub struct Decomposition {
    pub trend_cw: Vec<f64>,
    pub trend_cw_broad: Vec<f64>,
    pub eline_only: Vec<f64>,
    pub st_flux_cw: Vec<f64>,
    pub pos_abs_flux_cw: Vec<f64>,
    pub bg_spec: Vec<f64>,
    pub res_bg_spec: Vec<f64>,
    pub warnings: Vec<String>,
}

/// `np.minimum` (NaN-propagating).
fn np_minimum(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, &y)| if x.is_nan() || y.is_nan() { f64::NAN } else if x <= y { x } else { y }).collect()
}

/// The `method`, `degree`, `spline_k`, `spline_s`, `min_points_bin` options passed through to `median_fit_spectrum`.
#[derive(Clone, Debug)]
pub struct FitCfg { pub method: String, pub degree: i64, pub spline_k: usize, pub spline_s: f64, pub min_points_bin: usize }

impl Default for FitCfg {
    fn default() -> Self { FitCfg { method: "spline".into(), degree: 11, spline_k: 3, spline_s: 0.0, min_points_bin: 1 } }
}

impl FitCfg {
    fn fit(&self, wave: &[f64], y: &[f64], dw: f64) -> Result<Vec<f64>, String> {
        if self.method == "spline" && self.spline_s == 0.0 && self.min_points_bin >= 1 {
            return median_fit_spectrum_spline(wave, y, dw, self.spline_k, self.min_points_bin);
        }
        crate::dap_models::median_fit_spectrum_any(wave, y, dw, &self.method, self.degree, self.spline_k, self.spline_s, self.min_points_bin)
    }
}

/// `decompose_spectrum(wl, int_flux_cw, n_narrow, n_medium, n_broad, n_iter)` with the default spline fit.
pub fn decompose_spectrum(wl: &[f64], flux: &[f64], n_narrow: f64, n_medium: f64, n_broad: f64, n_iter: i64)
    -> Result<Decomposition, String> {
    decompose_spectrum_with(wl, flux, n_narrow, n_medium, n_broad, n_iter, &FitCfg::default())
}

/// `decompose_spectrum(..., method, degree, spline_k, spline_s, min_points_bin)` (`config=None`, `fit_func=None`).
pub fn decompose_spectrum_with(wl: &[f64], flux: &[f64], n_narrow: f64, n_medium: f64, n_broad: f64, n_iter: i64, cfg: &FitCfg)
    -> Result<Decomposition, String> { let _prof = crate::prof::scope("decompose::decompose_spectrum_with");
    if wl.len() != flux.len() {
        return Err(format!("ValueError: wl and int_flux_cw must have the same shape, got ({},) and ({},).", wl.len(), flux.len()));
    }
    let fit = |y: &[f64], s: f64| cfg.fit(wl, y, s);
    let trend_cw = fit(flux, n_medium)?;
    let trend_cw_broad = fit(flux, n_broad)?;
    let mut eline: Vec<f64> = flux.iter().zip(&trend_cw).map(|(f, t)| f - t).collect();
    let mut warnings = Vec::new();
    let neg: Vec<bool> = eline.iter().map(|&e| e < 0.0).collect();
    if neg.iter().any(|&b| b) {
        let pos: Vec<f64> = eline.iter().copied().filter(|&e| e > 0.0).collect();
        let fill = if !pos.is_empty() {
            pos.iter().copied().fold(f64::INFINITY, f64::min) // np.nanmin of values > 0 (no NaN)
        } else {
            warnings.push("No positive residual in int_flux_cw - trend_cw; clipping eline_only at 0 instead of the minimum positive value.".into());
            0.0
        };
        for (e, &n) in eline.iter_mut().zip(&neg) {
            if n {
                *e = fill;
            }
        }
    }
    let st: Vec<f64> = flux.iter().zip(&eline).map(|(f, e)| f - e).collect();
    let pos_abs: Vec<f64> = trend_cw.iter().zip(&st).map(|(t, s)| t - s).collect();
    let mut bg0 = np_minimum(&trend_cw, flux);
    let mut bg = bg0.clone();
    for _ in 0..n_iter.max(0) {
        bg = fit(&bg0, n_narrow)?;
        bg0 = np_minimum(&bg, flux);
    }
    bg = np_minimum(&bg, &trend_cw_broad);
    bg = np_minimum(&bg, flux);
    bg = fit(&bg, n_narrow)?;
    let res: Vec<f64> = flux.iter().zip(&bg).map(|(f, b)| f - b).collect();
    Ok(Decomposition { trend_cw, trend_cw_broad, eline_only: eline, st_flux_cw: st, pos_abs_flux_cw: pos_abs, bg_spec: bg,
                       res_bg_spec: res, warnings })
}

/// Output of `decompose_spectrum_masked_iterative`.
pub struct MaskedDecomposition {
    pub trend_cw: Vec<f64>,
    pub trend_cw_broad: Vec<f64>,
    pub eline_only: Vec<f64>,
    pub st_flux_cw: Vec<f64>,
    pub pos_abs_flux_cw: Vec<f64>,
    pub bg_spec: Vec<f64>,
    pub res_bg_spec: Vec<f64>,
    pub line_mask: Vec<bool>,
    pub stellar_interpolated: Vec<f64>,
    pub eline_residual: Vec<f64>,
    pub warnings: Vec<String>,
}

const INSUFFICIENT: &str =
    "InsufficientEmissionLineDataError: Fewer than two valid continuum samples outside emission-line masks";

/// Fill `v[mask]` by `np.interp(wave[mask], wave[anchors], v[anchors])`.
fn interp_fill(wave: &[f64], v: &mut [f64], mask: &[bool], anchors: &[bool]) {
    let xp: Vec<f64> = (0..wave.len()).filter(|&i| anchors[i]).map(|i| wave[i]).collect();
    let fp: Vec<f64> = (0..wave.len()).filter(|&i| anchors[i]).map(|i| v[i]).collect();
    let xs: Vec<f64> = (0..wave.len()).filter(|&i| mask[i]).map(|i| wave[i]).collect();
    let r = crate::npcompat::np_interp(&xs, &xp, &fp);
    for (k, i) in (0..wave.len()).filter(|&i| mask[i]).enumerate() {
        v[i] = r[k];
    }
}

/// `decompose_spectrum_masked_iterative(wl, flux, n_narrow, n_medium, n_broad, tab_el=rest, redshift, mask_nsigma,
/// lsf, bad_pixel_mask, continuum_mask, n_iter)` with the default spline fit (`config=None`, `fit_func=None`).
/// `rest` is `np.asarray(tab_el['wl'], dtype=float)`; `lsf=None` (the tab_el 'lsf' column) is not translated.
#[allow(clippy::too_many_arguments)]
pub fn decompose_spectrum_masked_iterative(wave: &[f64], flux: &[f64], n_narrow: f64, n_medium: f64, n_broad: f64,
                                           rest: Option<&[f64]>, redshift: f64, mask_nsigma: f64, lsf: &[f64],
                                           bad_pixel_mask: Option<&[bool]>, continuum_mask: Option<&[bool]>, n_iter: i64)
    -> Result<MaskedDecomposition, String> {
    decompose_spectrum_masked_iterative_with(wave, flux, n_narrow, n_medium, n_broad, rest, redshift, mask_nsigma, lsf, bad_pixel_mask,
                                             continuum_mask, n_iter, &FitCfg::default())
}

/// `decompose_spectrum_masked_iterative(..., method, degree, spline_k, spline_s, min_points_bin)`.
#[allow(clippy::too_many_arguments)]
pub fn decompose_spectrum_masked_iterative_with(wave: &[f64], flux: &[f64], n_narrow: f64, n_medium: f64, n_broad: f64,
                                                rest: Option<&[f64]>, redshift: f64, mask_nsigma: f64, lsf: &[f64],
                                                bad_pixel_mask: Option<&[bool]>, continuum_mask: Option<&[bool]>, n_iter: i64,
                                                cfg: &FitCfg) -> Result<MaskedDecomposition, String> { let _prof = crate::prof::scope("decompose::decompose_spectrum_masked_iterative_with");
    let n = wave.len();
    if flux.len() != n {
        return Err("ValueError: wl and int_flux_cw must be 1D arrays of equal length".into());
    }
    if !wave.iter().all(|w| w.is_finite()) {
        return Err("ValueError: wl must contain finite wavelengths".into());
    }
    if !redshift.is_finite() || redshift <= -1.0 {
        return Err("ValueError: redshift must be finite and greater than -1".into());
    }
    if !mask_nsigma.is_finite() || mask_nsigma < 0.0 {
        return Err("ValueError: mask_nsigma must be finite and nonnegative".into());
    }
    let bad: Vec<bool> = match bad_pixel_mask {
        None => vec![false; n],
        Some(b) if b.len() != n => return Err("ValueError: bad_pixel_mask must have the same shape as wl".into()),
        Some(b) => b.to_vec(),
    };
    let mut line_mask = match continuum_mask {
        None => vec![false; n],
        Some(c) if c.len() != n => return Err("ValueError: continuum_mask must match the wavelength grid".into()),
        Some(c) => c.to_vec(),
    };
    if let Some(rest) = rest {
        if !rest.iter().all(|r| r.is_finite()) {
            return Err("ValueError: tab_el['wl'] must contain finite wavelengths".into());
        }
        if lsf.len() != n {
            return Err("ValueError: lsf and wl must have the same shape".into());
        }
        for &r in rest {
            let center = r * (1.0 + redshift);
            let sigma = crate::multicomp::interp_lr(center, wave, lsf, f64::NAN, f64::NAN);
            if sigma.is_finite() && sigma > 0.0 {
                let lim = mask_nsigma * sigma;
                for i in 0..n {
                    if (wave[i] - center).abs() <= lim {
                        line_mask[i] = true;
                    }
                }
            }
        }
    }
    let fit = |y: &[f64], bw: f64| -> Result<Vec<f64>, String> {
        let fy: Vec<f64> = (0..n).map(|i| if line_mask[i] || bad[i] { f64::NAN } else { y[i] }).collect();
        let out = cfg.fit(wave, &fy, bw)?;
        if (0..n).any(|i| flux[i].is_finite() && !out[i].is_finite()) {
            return Err("ValueError: Masked median_fit_spectrum returned an invalid trend. Check whether tab_el leaves sufficient unmasked continuum pixels for the requested smoothing method.".into());
        }
        Ok(out)
    };
    let mut warnings = Vec::new();
    let mut emission = |trend: &[f64]| -> Vec<f64> {
        let mut line: Vec<f64> = flux.iter().zip(trend).map(|(f, t)| f - t).collect();
        let neg: Vec<bool> = line.iter().map(|&l| l < 0.0).collect();
        if neg.iter().any(|&b| b) {
            let pos: Vec<f64> = line.iter().copied().filter(|&l| l > 0.0 && l.is_finite()).collect();
            let fill = if pos.is_empty() {
                warnings.push("No positive residual in int_flux_cw - trend_cw; clipping eline_only at 0 instead of the minimum positive value.".to_string());
                0.0
            } else {
                pos.iter().copied().fold(f64::INFINITY, f64::min)
            };
            for (l, &b) in line.iter_mut().zip(&neg) {
                if b {
                    *l = fill;
                }
            }
        }
        line
    };
    let mini = |a: &[f64], b: &[f64]| -> Vec<f64> {
        a.iter().zip(b).map(|(&x, &y)| if x.is_nan() || y.is_nan() { f64::NAN } else if x <= y { x } else { y }).collect()
    };
    let sub = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
    let mut trend_cw = fit(flux, n_medium)?;
    let mut eline = emission(&trend_cw);
    let mut line_free = sub(flux, &eline);
    let mut bg_input = mini(&trend_cw, &line_free);
    for _ in 0..n_iter.max(0) {
        let bg_spec = fit(&bg_input, n_narrow)?;
        bg_input = mini(&bg_spec, &line_free);
        trend_cw = fit(&line_free, n_medium)?;
        eline = emission(&trend_cw);
        line_free = sub(flux, &eline);
        bg_input = mini(&bg_input, &line_free);
    }
    let st = sub(flux, &eline);
    let pos_abs = sub(&trend_cw, &st);
    let trend_broad = fit(&st, n_broad)?;
    let mut bg = mini(&bg_input, &trend_broad);
    bg = mini(&bg, &st);
    bg = fit(&bg, n_narrow)?;
    let res = sub(flux, &bg);
    let mut si = st.clone();
    if line_mask.iter().any(|&b| b) {
        let anchors: Vec<bool> = (0..n).map(|i| !line_mask[i] && !bad[i] && st[i].is_finite()).collect();
        if anchors.iter().filter(|&&b| b).count() < 2 {
            return Err(INSUFFICIENT.into());
        }
        interp_fill(wave, &mut si, &line_mask, &anchors);
    }
    let er = sub(flux, &si);
    Ok(MaskedDecomposition { trend_cw, trend_cw_broad: trend_broad, eline_only: eline, st_flux_cw: st, pos_abs_flux_cw: pos_abs,
                             bg_spec: bg, res_bg_spec: res, line_mask, stellar_interpolated: si, eline_residual: er, warnings })
}

/// `interpolate_emission_line_regions(wl, spectrum, lsf, tab_el, redshift, mask_nsigma, bad_pixel_mask, continuum_mask)`.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_emission_line_regions(wave: &[f64], spec: &[f64], lsf: &[f64], rest: &[f64], redshift: f64, mask_nsigma: f64,
                                         bad_pixel_mask: Option<&[bool]>, continuum_mask: Option<&[bool]>)
    -> Result<(Vec<f64>, Vec<bool>), String> {
    let n = wave.len();
    if spec.len() != n || lsf.len() != n {
        return Err("ValueError: wl, spectrum and lsf must have identical 1D shapes".into());
    }
    if !wave.iter().all(|w| w.is_finite()) || !wave.windows(2).all(|p| p[1] - p[0] > 0.0) {
        return Err("ValueError: wl must be finite and strictly increasing".into());
    }
    if !redshift.is_finite() || redshift <= -1.0 {
        return Err("ValueError: redshift must be finite and greater than -1".into());
    }
    if !mask_nsigma.is_finite() || mask_nsigma < 0.0 {
        return Err("ValueError: mask_nsigma must be finite and nonnegative".into());
    }
    let mut line_mask = match continuum_mask {
        None => vec![false; n],
        Some(c) if c.len() != n => return Err("ValueError: continuum_mask must match the wavelength grid".into()),
        Some(c) => c.to_vec(),
    };
    for &r in rest {
        let center = r * (1.0 + redshift);
        if !center.is_finite() || center < wave[0] || center > wave[n - 1] {
            continue;
        }
        let sigma = crate::npcompat::np_interp(&[center], wave, lsf)[0];
        if sigma.is_finite() && sigma > 0.0 {
            let lim = mask_nsigma * sigma;
            for i in 0..n {
                if (wave[i] - center).abs() <= lim {
                    line_mask[i] = true;
                }
            }
        }
    }
    let mut cleaned = spec.to_vec();
    if line_mask.iter().any(|&b| b) {
        let mut anchors: Vec<bool> = (0..n).map(|i| !line_mask[i] && spec[i].is_finite()).collect();
        if let Some(b) = bad_pixel_mask {
            if b.len() != n {
                return Err("ValueError: bad_pixel_mask must have the same shape as wl".into());
            }
            for i in 0..n {
                anchors[i] = anchors[i] && !b[i];
            }
        }
        if anchors.iter().filter(|&&b| b).count() < 2 {
            return Err(INSUFFICIENT.into());
        }
        interp_fill(wave, &mut cleaned, &line_mask, &anchors);
    }
    Ok((cleaned, line_mask))
}
