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
}
