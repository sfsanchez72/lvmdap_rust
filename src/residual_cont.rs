//! `lvmdap.residual_continuum` argument helpers and `dap_core._residual_continuum` / `_weighted_continuum_mask`.
use crate::dap_models::{py_float, Setting};
use crate::smoothing_spline::{weighted_spline, CLIP_PASSES, CLIP_SIGMA, DEFAULT_SCALE};

/// The attributes of the argparse namespace these helpers read (`getattr` with defaults; absent ≠ None).
#[derive(Clone, Debug, Default)]
pub struct Args { pub attrs: Vec<(String, Setting)>, pub w_range: Option<(f64, f64)> }

impl Args {
    pub fn get(&self, k: &str) -> Option<&Setting> { self.attrs.iter().rev().find(|a| a.0 == k).map(|a| &a.1) }
    fn method_is(&self, m: &str) -> bool { matches!(self.get("smooth_method"), Some(Setting::Text(s)) if s == m) }
}

/// Python `float(value)` for a setting.
pub fn setting_float(v: &Setting) -> Result<f64, String> {
    match v {
        Setting::Num(x) => Ok(*x),
        Setting::Bool(b) => Ok(*b as i64 as f64),
        Setting::Text(s) => py_float(s).ok_or_else(|| format!("ValueError: could not convert string to float: '{s}'")),
        Setting::None => Err("TypeError: float() argument must be a string or a real number, not 'NoneType'".into()),
    }
}

/// `uses_weighted_spline(args)`.
pub fn uses_weighted_spline(args: &Args) -> bool { args.get("smooth_method").map_or(true, |_| args.method_is("wspline")) }

/// `scale_from_args(args)`.
pub fn scale_from_args(args: &Args) -> Result<f64, String> {
    if args.get("smooth_method").is_none() { return Ok(DEFAULT_SCALE); }
    let scale = match args.get("n_medium") { Some(v) => setting_float(v)?, None => DEFAULT_SCALE };
    if !scale.is_finite() || scale <= 0.0 { return Err("ValueError: n_medium must be finite and positive for smooth_method: wspline".into()); }
    Ok(scale)
}

/// `nspline_width(args)`.
pub fn nspline_width(args: &Args) -> Result<f64, String> {
    let width = match args.get("nsp_width") { Some(v) => setting_float(v)?, None => 51.0 };
    if !width.is_finite() || width <= 0.0 { return Err("ValueError: nsp_width must be finite and positive for smooth_method: nspline".into()); }
    Ok(width)
}

/// A metadata value: float or int.
#[derive(Clone, Debug, PartialEq)]
pub enum Meta { F(f64), I(i64) }

/// `metadata(args)`.
pub fn metadata(args: &Args) -> Result<Vec<(String, Meta)>, String> {
    if args.method_is("nspline") { return Ok(vec![("res_smooth_scale".into(), Meta::F(nspline_width(args)?))]); }
    if !uses_weighted_spline(args) { return Ok(vec![]); }
    Ok(vec![("res_smooth_scale".into(), Meta::F(scale_from_args(args)?)), ("res_smooth_clip".into(), Meta::F(CLIP_SIGMA)),
            ("res_smooth_niter".into(), Meta::I(CLIP_PASSES as i64))])
}

/// `dap_core._weighted_continuum_mask(args, wave, flux, line_mask, bad_pixels, stellar_selection)`.
pub fn weighted_continuum_mask(args: &Args, wave: &[f64], flux: &[f64], line_mask: &[bool], bad_pixels: Option<&[bool]>,
                               stellar_selection: Option<&[bool]>) -> Result<Option<Vec<bool>>, String> {
    if !uses_weighted_spline(args) && !args.method_is("nspline") { return Ok(None); }
    let n = wave.len();
    if args.method_is("nspline") {
        let mut ex: Vec<bool> = (0..n).map(|i| !flux[i].is_finite() || flux[i] == 0.0).collect();
        if let Some(b) = bad_pixels { for i in 0..n { ex[i] |= b[i]; } }
        return Ok(Some(ex));
    }
    let mut ex: Vec<bool> = (0..n).map(|i| line_mask[i] || !flux[i].is_finite() || flux[i] == 0.0).collect();
    if let Some(b) = bad_pixels { for i in 0..n { ex[i] |= b[i]; } }
    match stellar_selection {
        Some(s) => for i in 0..n { ex[i] |= !s[i]; },
        None => {
            let mask_file = match args.get("mask_file") { Some(Setting::Text(s)) => Some(s.clone()), _ => None };
            let m = crate::lines::load_general_wavelength_mask(wave, &mask_file, &None, None, None, 1.0).map_err(|e| e.to_string())?;
            for i in 0..n { ex[i] |= m[i]; }
            let (lo, hi) = args.w_range.ok_or("AttributeError: 'Namespace' object has no attribute 'w_range'")?;
            for i in 0..n { ex[i] |= wave[i] < lo || wave[i] > hi; }
        }
    }
    Ok(Some(ex))
}

/// The `**legacy_options` of `_residual_continuum`.
#[derive(Clone, Debug)]
pub struct Legacy { pub method: String, pub degree: i64, pub spline_k: usize, pub spline_s: f64, pub min_points_bin: usize }

/// `dap_core._residual_continuum(args, wave, residual, mask, eflux, dw, bad_pixels, legacy_direct, **legacy)`
/// → (trend, scale, n_clipped).
#[allow(clippy::too_many_arguments)]
pub fn residual_continuum(args: &Args, wave: &[f64], residual: &[f64], mask: &[bool], eflux: &[f64], dw: f64,
                          bad_pixels: Option<&[bool]>, legacy_direct: bool, legacy: &Legacy) -> Result<(Vec<f64>, f64, i64), String> {
    let n = wave.len();
    if args.method_is("nspline") {
        let width = nspline_width(args)?;
        let ex: Vec<bool> = (0..n).map(|i| bad_pixels.is_some_and(|b| b[i])).collect();
        let y: Vec<f64> = (0..n).map(|i| if ex[i] { f64::NAN } else { residual[i] }).collect();
        let trend = crate::decompose::median_fit_spectrum_spline(wave, &y, width, 3, 3)?;
        if !trend.iter().all(|x| x.is_finite()) { return Ok((vec![0.0; n], f64::NAN, 0)); }
        return Ok((trend, width, 0));
    }
    if uses_weighted_spline(args) {
        let m: Vec<bool> = (0..n).map(|i| mask[i] || bad_pixels.is_some_and(|b| b[i])).collect();
        return weighted_spline(wave, residual, &m, eflux, scale_from_args(args)?);
    }
    let trend = if legacy_direct {
        let y: Vec<f64> = (0..n).map(|i| if mask[i] { f64::NAN } else { residual[i] }).collect();
        crate::dap_models::median_fit_spectrum_any(wave, &y, dw, &legacy.method, legacy.degree, legacy.spline_k, legacy.spline_s, legacy.min_points_bin)?
    } else {
        crate::dap_models::fit_masked_residual_continuum(wave, residual, mask, dw, &legacy.method, legacy.degree, legacy.spline_k, legacy.spline_s, legacy.min_points_bin)?
    };
    Ok((trend, f64::NAN, 0))
}
