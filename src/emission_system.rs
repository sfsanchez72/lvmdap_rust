//! `dap_tools.py::fit_emission_line_system` (LVM-DAP 2.1.6) with plot=False.
//! Builds the eline (+ poly1d background) configuration from the data and calls
//! `fit_elines_main` on the masked, error-scaled window.
use crate::emission_model::EmissionModels;
use crate::fit_elines::{fit_elines_main, ElinesError, ElinesFit, FitElinesOpts};
use crate::npcompat::np_sum;
use crate::rng::LegacyRandomState;

const C: f64 = 299792.458;
const N_PARS: usize = 9;

#[derive(Debug, PartialEq)]
pub enum SystemError {
    /// ValueError with the reference message.
    Value(String),
    /// InsufficientEmissionLineDataError with the reference message.
    Insufficient(String),
    Fit(ElinesError),
    Config,
}

impl From<ElinesError> for SystemError { fn from(e: ElinesError) -> Self { SystemError::Fit(e) } }

#[derive(Debug, Clone)]
pub struct SystemOpts {
    pub redshift: f64,
    pub velocity_range: f64,
    pub fit_padding: f64,
    pub local_window: f64,
    pub sigma_guess: f64,
    pub sigma_bounds: (f64, f64),
    pub error_scale: f64,
    pub tie_kinematics: bool,
    pub add_background: bool,
    pub chi_goal: f64,
    pub chi_step: f64,
    pub n_mc: i64,
    pub n_loops: i64,
    pub run_mode: String,
    pub redefine_max: bool,
    pub max_factor: f64,
    pub redefine_min: bool,
    pub min_factor: f64,
    pub fine_search: bool,
    pub scale_ini: f64,
    pub bg_order: i64,
    pub initial_velocity: Option<f64>,
    pub fixed_velocity: bool,
}

impl Default for SystemOpts {
    fn default() -> Self {
        Self {
            redshift: 0.0, velocity_range: 200.0, fit_padding: 25.0, local_window: 50.0,
            sigma_guess: 1.2, sigma_bounds: (0.5, 2.0), error_scale: 0.5, tie_kinematics: true,
            add_background: true, chi_goal: 1.0, chi_step: 0.05, n_mc: 30, n_loops: 15,
            run_mode: "both".into(), redefine_max: true, max_factor: 2.0, redefine_min: true,
            min_factor: 0.012, fine_search: false, scale_ini: 0.15, bg_order: 2,
            initial_velocity: None, fixed_velocity: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SystemFit {
    pub fit: ElinesFit,
    pub config: EmissionModels,
    pub mask: Vec<bool>,
    pub wavelength: Vec<f64>,
    pub flux: Vec<f64>,
    pub eflux: Vec<f64>,
}

fn py_max(v: &[f64]) -> f64 { v[1..].iter().fold(v[0], |a, &b| if b > a { b } else { a }) }
fn py_min2(a: f64, b: f64) -> f64 { if b < a { b } else { a } }
fn py_max2(a: f64, b: f64) -> f64 { if b > a { b } else { a } }
/// `np.clip(x, lo, hi)` for scalars: `minimum(maximum(x, lo), hi)` with NaN propagation.
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    let m = if x.is_nan() || lo.is_nan() { f64::NAN } else if lo > x { lo } else { x };
    if m.is_nan() || hi.is_nan() { f64::NAN } else if hi < m { hi } else { m }
}
fn np_std(a: &[f64]) -> f64 {
    let n = a.len() as f64;
    let mean = np_sum(a) / n;
    let x: Vec<f64> = a.iter().map(|&v| (v - mean) * (v - mean)).collect();
    (np_sum(&x) / n).sqrt()
}
/// `np.median` of a NaN-free 1-D array (mean of the middle one or two values).
fn np_median(a: &[f64]) -> f64 {
    if a.iter().any(|v| v.is_nan()) { return f64::NAN; }
    let mut s = a.to_vec();
    s.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let n = s.len();
    if n % 2 == 1 { (0.0 + (-0.0 + s[n / 2])) / 1.0 } else { (0.0 + ((-0.0 + s[n / 2 - 1]) + s[n / 2])) / 2.0 }
}
/// `np.nanmedian` of a 1-D array (`_nanmedian1d`: drop NaNs, all-NaN → last element).
fn np_nanmedian(a: &[f64]) -> f64 {
    let v: Vec<f64> = a.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() { return *a.last().unwrap_or(&f64::NAN); }
    np_median(&v)
}
fn reduce_max(a: &[f64]) -> f64 { a[1..].iter().fold(a[0], |m, &b| if m.is_nan() || b.is_nan() { f64::NAN } else if b > m { b } else { m }) }
fn reduce_min(a: &[f64]) -> f64 { a[1..].iter().fold(a[0], |m, &b| if m.is_nan() || b.is_nan() { f64::NAN } else if b < m { b } else { m }) }

/// `fit_emission_line_system(wl, flux, eflux, line_wavelengths, **opts)` with plot=False, ax=None,
/// verbose=False. `bad_pixel_mask` is `None` or one flag per pixel.
pub fn fit_emission_line_system(
    wl: &[f64], flux: &[f64], eflux: &[f64], line_wavelengths: &[f64], o: &SystemOpts,
    bad_pixel_mask: Option<&[bool]>, rng: &mut LegacyRandomState,
) -> Result<SystemFit, SystemError> {
    let val = |m: &str| SystemError::Value(m.into());
    let add_background = if o.bg_order == 0 { false } else { o.add_background };
    if !(wl.len() == flux.len() && flux.len() == eflux.len()) {
        return Err(val("wl, flux, and eflux must have the same shape."));
    }
    if line_wavelengths.is_empty() {
        return Err(val("line_wavelengths must contain at least one wavelength."));
    }
    if !line_wavelengths.iter().all(|v| v.is_finite()) {
        return Err(val("line_wavelengths contains non-finite values."));
    }
    if o.velocity_range <= 0.0 {
        return Err(val("velocity_range must be greater than zero."));
    }
    if o.sigma_bounds.0 <= 0.0 || o.sigma_bounds.1 <= o.sigma_bounds.0 {
        return Err(val("sigma_bounds must satisfy 0 < minimum < maximum."));
    }
    let mut lines = line_wavelengths.to_vec();
    lines.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bad: Vec<bool> = match bad_pixel_mask {
        None => vec![false; wl.len()],
        Some(b) if b.len() == wl.len() => b.to_vec(),
        Some(_) => return Err(val("bad_pixel_mask must have the same shape as wl")),
    };
    let observed: Vec<f64> = lines.iter().map(|l| l * (1.0 + o.redshift)).collect();
    let w_min = reduce_min(&observed) - o.fit_padding;
    let w_max = reduce_max(&observed) + o.fit_padding;
    let fit_mask: Vec<bool> = (0..wl.len()).map(|i| !bad[i] && wl[i] > w_min && wl[i] < w_max
        && wl[i].is_finite() && flux[i].is_finite() && eflux[i].is_finite()).collect();
    if fit_mask.iter().filter(|&&b| b).count() < 5 {
        return Err(SystemError::Insufficient(format!(
            "Insufficient valid data between {w_min:.2} and {w_max:.2} Angstrom.")));
    }
    let idx: Vec<usize> = (0..wl.len()).filter(|&i| fit_mask[i]).collect();
    let fit_wl: Vec<f64> = idx.iter().map(|&i| wl[i]).collect();
    let fit_flux: Vec<f64> = idx.iter().map(|&i| flux[i]).collect();
    let mut fit_eflux: Vec<f64> = idx.iter().map(|&i| o.error_scale * eflux[i].abs()).collect();
    let valid: Vec<f64> = fit_eflux.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    if valid.is_empty() {
        return Err(SystemError::Insufficient("eflux does not contain positive uncertainties.".into()));
    }
    let representative = np_nanmedian(&valid);
    for v in &mut fit_eflux {
        if !(v.is_finite() && *v > 0.0) { *v = representative; }
    }
    let central_velocity = o.redshift * C;
    let velocity_guess = if o.fixed_velocity || o.initial_velocity.is_none() {
        central_velocity
    } else {
        let v = o.initial_velocity.unwrap();
        if !v.is_finite() { return Err(val("initial_velocity must be finite")); }
        np_clip(v, central_velocity - o.velocity_range, central_velocity + o.velocity_range)
    };
    let mut cfg = EmissionModels::new(None, o.chi_goal, o.chi_step, false).map_err(|_| SystemError::Config)?;
    for (line_number, (&rest_wl, &observed_wl)) in lines.iter().zip(&observed).enumerate() {
        let local: Vec<f64> = (0..wl.len()).filter(|&i| !bad[i] && wl[i] > observed_wl - o.local_window
            && wl[i] < observed_wl + o.local_window && flux[i].is_finite()).map(|i| flux[i]).collect();
        if local.is_empty() {
            return Err(SystemError::Insufficient(format!("No valid data around the line at {rest_wl:.2} Angstrom.")));
        }
        let local_max = reduce_max(&local);
        let local_min = reduce_min(&local);
        let local_scale = py_max(&[local_max.abs(), local_min.abs(), np_std(&local), f64::EPSILON]);
        let b0 = local_min;
        let b1 = 1.5 * local_max;
        let mut lower = py_min2(b0, b1);
        let mut upper = py_max2(b0, b1);
        if (lower - upper).abs() <= 1e-8 + 1e-5 * upper.abs() {
            lower -= local_scale;
            upper += local_scale;
        }
        let flux_guess = np_clip(local_max, lower, upper);
        let mut guess = vec![0.0; N_PARS];
        let mut p0 = vec![0.0; N_PARS];
        let mut p1 = vec![0.0; N_PARS];
        let mut links = vec![-1i64; N_PARS];
        let mut to_fit = vec![false; N_PARS];
        guess[0] = rest_wl;
        guess[1] = flux_guess;
        p0[1] = lower;
        p1[1] = upper;
        to_fit[1] = true;
        if o.tie_kinematics && line_number > 0 {
            for k in [2, 3] {
                guess[k] = if k == 2 { 1.0 } else { 0.0 };
                p0[k] = guess[k];
                p1[k] = guess[k];
                links[k] = 1;
                to_fit[k] = true;
            }
        } else {
            guess[2] = o.sigma_guess;
            p0[2] = o.sigma_bounds.0;
            p1[2] = o.sigma_bounds.1;
            to_fit[2] = true;
            guess[3] = velocity_guess;
            p0[3] = central_velocity - o.velocity_range;
            p1[3] = central_velocity + o.velocity_range;
            to_fit[3] = !o.fixed_velocity;
        }
        cfg.add_model("eline", &mut guess, to_fit, p0, p1, links, N_PARS).map_err(|_| SystemError::Config)?;
    }
    if add_background {
        let mut guess = vec![0.0; N_PARS];
        let mut p0 = vec![0.0; N_PARS];
        let mut p1 = vec![0.0; N_PARS];
        let links = vec![-1i64; N_PARS];
        let mut to_fit = vec![false; N_PARS];
        // fit_flux is finite, so the nan-reductions equal the plain ones
        let flux_scale = py_max(&[reduce_min(&fit_flux).abs(), reduce_max(&fit_flux).abs(), np_std(&fit_flux), f64::EPSILON]);
        let mean_wavelength = np_sum(&fit_wl) / fit_wl.len() as f64;
        guess[0] = np_nanmedian(&fit_flux);
        p0[0] = -1.5 * flux_scale;
        p1[0] = 1.5 * flux_scale;
        to_fit[0] = true;
        if o.bg_order == 2 {
            guess[1] = 0.0;
            p0[1] = -1.5 * flux_scale / mean_wavelength;
            p1[1] = 1.5 * flux_scale / mean_wavelength;
            to_fit[1] = true;
        }
        cfg.add_model("poly1d", &mut guess, to_fit, p0, p1, links, N_PARS).map_err(|_| SystemError::Config)?;
    }
    let fo = FitElinesOpts {
        run_mode: o.run_mode.clone(), n_mc: o.n_mc, n_loops: o.n_loops, scale_ini: o.scale_ini,
        fine_search: o.fine_search, redefine_max: o.redefine_max, max_factor: o.max_factor,
        redefine_min: o.redefine_min, min_factor: o.min_factor, plot: 0, ..FitElinesOpts::default()
    };
    let fit = fit_elines_main(&fit_wl, &fit_flux, &fit_eflux, &cfg, &fo, rng)?;
    Ok(SystemFit { fit, config: cfg, mask: fit_mask, wavelength: fit_wl, flux: fit_flux, eflux: fit_eflux })
}
