//! Level of the adopted stellar model (3.1.2, deliberate deviation from Python 2.1.6).
//!
//! When the DAP adopts an earlier stellar fit, it rebuilds the model from the normalized coefficients,
//! attenuates it by A_V and multiplies it by the *observed* median flux `med_flux`, which is already
//! attenuated. Python 2.1.6 never renormalizes after the dust is applied, so the model is too low by
//! about 10^(-0.4 A_V q(λ_norm)); the smooth additive correction fills the gap and every stellar
//! absorption feature is diluted (Balmer emission measured too faint). The same pattern is in
//! `gen_output_model`. See `port/discrepancies.md` ("Adopted stellar model level").
//!
//! The correction normalizes the attenuated model to 1 in the pixels that define `med_flux` before
//! scaling it. It is on by default. The 2.1.6 behaviour, needed to replay Python references, is selected
//! with the YAML key `adopted_model_renorm: false` (lvm-dap-conf / lvm-dap-run) or the environment
//! variable `LVMDAP_ADOPTED_MODEL_RENORM=0` (any program, including `lvm-dap-gen-out-mod`).

use crate::pyyaml_dump::PyVal;
use std::sync::atomic::{AtomicU8, Ordering};

/// 0 = not set (environment, else on), 1 = on, 2 = off (2.1.6 behaviour).
static STATE: AtomicU8 = AtomicU8::new(0);

/// True when the attenuated adopted model is renormalized (the corrected behaviour).
pub fn enabled() -> bool {
    match STATE.load(Ordering::SeqCst) {
        1 => true,
        2 => false,
        _ => !matches!(std::env::var("LVMDAP_ADOPTED_MODEL_RENORM").ok().as_deref().map(str::trim),
                       Some("0" | "false" | "False" | "no" | "off")),
    }
}

/// Select the behaviour for the rest of the process.
pub fn set(on: bool) { STATE.store(if on { 1 } else { 2 }, Ordering::SeqCst); }

/// Apply the YAML value of `adopted_model_renorm`; `None` keeps the default (environment, else on).
pub fn select_from(v: Option<&PyVal>) -> Result<(), String> {
    match v {
        None | Some(PyVal::None) => Ok(()),
        Some(PyVal::Bool(b)) => { set(*b); Ok(()) }
        Some(PyVal::Int(i)) | Some(PyVal::NpInt64(i)) => { set(*i != 0); Ok(()) }
        Some(_) => Err("TypeError: adopted_model_renorm must be true or false".into()),
    }
}

/// Factor that brings `model` to `target` in the pixels `window` (median of the finite values there).
/// Returns `None` when the median is not finite or not positive; callers then keep the 2.1.6 level.
pub fn renorm_factor(model: &[f64], window: &[bool]) -> Option<f64> {
    let sel: Vec<f64> = model.iter().zip(window).filter(|(v, &w)| w && v.is_finite()).map(|(&v, _)| v).collect();
    if sel.is_empty() { return None; }
    let m = crate::npcompat::np_median(&sel);
    (m.is_finite() && m > 0.0).then_some(m)
}

// ---------------------------------------------------------------------------------------------------------------
// Negative median continuum (3.1.4; Python 2.1.6 sdss/lvmdap ab624ab, owner rule of 2026-12-29).
//
// When the observed median flux of the normalization window is negative (faint fibres after the sky subtraction),
// the scaled model is inverted and its absorption becomes false emission. Python
// `residual_continuum.stellar_model_for_negative_flux` then keeps only the trend of the scaled model: the cubic
// spline through its medians in bins of `nsp_width` (`median_fit_spectrum(..., method='spline', spline_k=3,
// spline_s=0, min_points_bin=3, return_nodes=True)`), constant beyond the outermost nodes, zeros when not finite.
// Zero, positive and NaN fluxes leave the model unchanged. YAML `negative_continuum_trend: false` or
// `LVMDAP_NEGATIVE_CONTINUUM_TREND=0` keeps the 3.1.3 behaviour (replay of the fdc7660 references). The rule is
// part of the corrected level: with `adopted_model_renorm: false` (2.1.6 replay) it is never applied.

/// 0 = not set (environment, else on), 1 = on, 2 = off (3.1.3 behaviour).
static NEG_STATE: AtomicU8 = AtomicU8::new(0);

/// True when a model scaled to a negative flux is replaced by its trend.
pub fn negative_trend_enabled() -> bool {
    if !enabled() { return false; }
    match NEG_STATE.load(Ordering::SeqCst) {
        1 => true,
        2 => false,
        _ => !matches!(std::env::var("LVMDAP_NEGATIVE_CONTINUUM_TREND").ok().as_deref().map(str::trim),
                       Some("0" | "false" | "False" | "no" | "off")),
    }
}

/// Select the negative-continuum behaviour for the rest of the process.
pub fn set_negative_trend(on: bool) { NEG_STATE.store(if on { 1 } else { 2 }, Ordering::SeqCst); }

/// Apply the YAML value of `negative_continuum_trend`; `None` keeps the default (environment, else on).
pub fn select_negative_from(v: Option<&PyVal>) -> Result<(), String> {
    match v {
        None | Some(PyVal::None) => Ok(()),
        Some(PyVal::Bool(b)) => { set_negative_trend(*b); Ok(()) }
        Some(PyVal::Int(i)) | Some(PyVal::NpInt64(i)) => { set_negative_trend(*i != 0); Ok(()) }
        Some(_) => Err("TypeError: negative_continuum_trend must be true or false".into()),
    }
}

/// `stellar_model_for_negative_flux(args, wave, model, observed_flux)`. `width` is called only when the flux is
/// negative, as `nspline_width(args)` is in Python (its ValueError is raised only then). Returns `None` when the
/// model is unchanged.
pub fn trend_for_negative_flux(wave: &[f64], model: &[f64], observed_flux: f64,
                               width: impl FnOnce() -> Result<f64, String>) -> Result<Option<Vec<f64>>, String> {
    if !(observed_flux < 0.0) { return Ok(None); }
    let dw = width()?;
    let nodes = crate::decompose::median_nodes(wave, model, dw, 3)?;
    let trend = crate::decompose::median_fit_spectrum_spline(wave, model, dw, 3, 3)?;
    if !trend.iter().all(|v| v.is_finite()) { return Ok(Some(vec![0.0; wave.len()])); }
    // all-finite trend implies at least two nodes
    let (xn, yn) = nodes.ok_or("internal: finite trend without nodes")?;
    let (x0, y0, x1, y1) = (xn[0], yn[0], xn[xn.len() - 1], yn[yn.len() - 1]);
    Ok(Some(wave.iter().zip(&trend).map(|(&w, &t)| {
        let t = if w < x0 { y0 } else { t };
        if w > x1 { y1 } else { t }
    }).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factor_is_window_median() {
        let m = [1.0, 0.5, 0.6, f64::NAN, 0.7, 9.0];
        let w = [false, true, true, true, true, false];
        assert_eq!(renorm_factor(&m, &w), Some(0.6));
        assert_eq!(renorm_factor(&m, &[false; 6]), None);
        assert_eq!(renorm_factor(&[-1.0, -2.0], &[true, true]), None);
    }

    /// The renormalized attenuated model matches the continuum level for every A_V.
    #[test]
    fn level_independent_of_av() {
        let wl: Vec<f64> = (0..400).map(|i| 3800.0 + 10.0 * i as f64).collect();
        let tpl: Vec<f64> = wl.iter().map(|&w| 1.0 + 0.2 * ((w - 5500.0) / 1000.0)).collect();
        let win: Vec<bool> = wl.iter().map(|&w| (5455.0..=5545.0).contains(&w)).collect();
        for av in [0.0, 0.5, 1.0, 2.0] {
            let obs = crate::pyfit3d_stats::spec_apply_dust(&wl, &tpl, av, Some(3.1), Some("CCM")).unwrap();
            let flux_st = crate::npcompat::np_median(&obs.iter().zip(&win).filter(|(_, &w)| w).map(|(&v, _)| v).collect::<Vec<_>>());
            let dusty = obs.clone();
            let old: Vec<f64> = dusty.iter().map(|&v| v * flux_st).collect();
            let k = renorm_factor(&dusty, &win).unwrap();
            let new: Vec<f64> = dusty.iter().map(|&v| v * (flux_st / k)).collect();
            let i = wl.iter().position(|&w| w == 5500.0).unwrap();
            assert!((new[i] / obs[i] - 1.0).abs() < 1e-3, "av={av}");
            if av > 0.0 { assert!(old[i] / obs[i] < 0.99, "av={av}"); }
        }
    }

    fn neg_case(flux: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<bool>) {
        let wave: Vec<f64> = (0..12401).map(|i| 3600.0 + 0.5 * i as f64).collect();
        let win: Vec<bool> = wave.iter().map(|&w| (w - 5500.0).abs() <= 45.0).collect();
        let cont: Vec<f64> = wave.iter().map(|&w| (w / 5500.0).powf(-1.0)).collect();
        let tpl: Vec<f64> = wave.iter().zip(&cont).map(|(&w, &c)| c * (1.0 - 0.5 * (-0.5 * ((w - 4101.77) / 4.0).powi(2)).exp())).collect();
        let level = renorm_factor(&tpl, &win).unwrap_or(1.0);
        let model: Vec<f64> = tpl.iter().map(|&v| v * (flux / level)).collect();
        (wave, cont, model, win)
    }

    #[test]
    fn negative_trend_unchanged_for_nonnegative_and_nan() {
        for f in [0.0, 1e-3, 2.0, f64::NAN] {
            let (wave, _, model, _) = neg_case(f);
            assert!(trend_for_negative_flux(&wave, &model, f, || Err("width must not be read".into())).unwrap().is_none());
        }
    }

    #[test]
    fn negative_trend_keeps_level_without_line() {
        let (wave, cont, model, win) = neg_case(-2.0);
        let t = trend_for_negative_flux(&wave, &model, -2.0, || Ok(51.0)).unwrap().unwrap();
        let tw: Vec<f64> = t.iter().zip(&win).filter(|(_, &w)| w).map(|(&v, _)| v).collect();
        assert!((crate::npcompat::np_median(&tw) + 2.0).abs() < 0.01);
        let core: Vec<usize> = (0..wave.len()).filter(|&i| (wave[i] - 4101.77).abs() < 5.0).collect();
        let inv = core.iter().map(|&i| (model[i] + 2.0 * cont[i]).abs()).fold(0.0, f64::max);
        let tr = core.iter().map(|&i| (t[i] + 2.0 * cont[i]).abs()).fold(0.0, f64::max);
        assert!(tr < 0.05 * inv);
        assert!(t.iter().all(|&v| v.is_finite() && v < 0.0));
    }

    #[test]
    fn negative_trend_nan_samples_and_constant_edges() {
        let (wave, _, mut model, _) = neg_case(-1.0);
        for v in model.iter_mut().take(20) { *v = f64::NAN; }
        let t = trend_for_negative_flux(&wave, &model, -1.0, || Ok(51.0)).unwrap().unwrap();
        assert!(t.iter().all(|v| v.is_finite()));
        let (_, yn) = crate::decompose::median_nodes(&wave, &model, 51.0, 3).unwrap().unwrap();
        assert_eq!(t[0], yn[0]);
        assert_eq!(t[t.len() - 1], yn[yn.len() - 1]);
    }

    #[test]
    fn negative_trend_without_usable_model_is_zero() {
        let (wave, _, _, _) = neg_case(-1.0);
        let t = trend_for_negative_flux(&wave, &vec![f64::NAN; wave.len()], -1.0, || Ok(51.0)).unwrap().unwrap();
        assert!(t.iter().all(|&v| v == 0.0));
    }
}
