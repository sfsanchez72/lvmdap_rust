//! EmissionLines model evaluation and EmissionLinesRND._invert_matrix
//! (pyFIT3D/modelling/gas.py:376-457 and 867-890, LVM-DAP 2.1.6).
use crate::emission_model::EmissionModels;
use crate::emission_rnd::{coeffs_to_models, models_flux_stacked, wls_models};
use crate::fit3d_gas::{eline_model, poly1d_model, voigt_model};
use crate::rng::LegacyRandomState;

#[derive(Debug, PartialEq)]
pub enum ModelError {
    /// Python raises ValueError("[fit_elines] '<type>' model not implemented").
    NotImplemented(String),
    /// IndexError or a broadcast failure in the reference.
    Shape,
    Wls(crate::wls::Error),
}

/// `EmissionLines._create_single_model`. `parameters` defaults to a copy of
/// `latest_fit`; a missing row is Python's IndexError.
pub fn create_single_model(
    cfg: &EmissionModels, latest_fit: &[Vec<f64>], wave: &[f64], i_model: usize,
    normed: bool, ignore_poly1d: bool, parameters: Option<&[Vec<f64>]>,
) -> Result<Vec<f64>, ModelError> {
    let parameters = parameters.unwrap_or(latest_fit);
    let kind = cfg.types.get(i_model).ok_or(ModelError::Shape)?;
    let row = || parameters.get(i_model).ok_or(ModelError::Shape);
    match kind.as_str() {
        "voigt" => voigt_model(row()?, wave).ok_or(ModelError::Shape),
        "eline" => Ok(eline_model(row()?, wave, normed)),
        "poly1d" if ignore_poly1d => Ok(vec![0.0; wave.len()]),
        "poly1d" => Ok(poly1d_model(row()?, wave)),
        other => Err(ModelError::NotImplemented(format!(
            "[fit_elines] '{other}' model not implemented"))),
    }
}

/// `EmissionLines.create_system_model`: `np.zeros` plus each model in config order.
pub fn create_system_model(
    cfg: &EmissionModels, latest_fit: &[Vec<f64>], wave: &[f64],
    normed: bool, ignore_poly1d: bool, parameters: Option<&[Vec<f64>]>,
) -> Result<Vec<f64>, ModelError> {
    let mut system = vec![0.0; wave.len()];
    for i_model in 0..cfg.types.len() {
        let model = create_single_model(cfg, latest_fit, wave, i_model, normed, ignore_poly1d, parameters)?;
        if model.len() != system.len() {
            return Err(ModelError::Shape);
        }
        for (s, m) in system.iter_mut().zip(model) {
            *s += m;
        }
    }
    Ok(system)
}

/// `EmissionLinesRND._invert_matrix`: stacked bases, one noisy WLS fit
/// (consumes `len(flux_fit)` legacy Gaussian draws), coefficient update with
/// history, then the system model of the updated `latest_fit` with the default
/// `normed=False` (the `normed` argument only affects the stacked bases).
pub fn invert_matrix(
    cfg: &mut EmissionModels, latest_fit: &mut Vec<Vec<f64>>, chain: &mut Vec<Vec<Vec<f64>>>,
    wave: &[f64], flux_fit: &[f64], sigma_flux: &[f64], rng: &mut LegacyRandomState,
    normed: bool, threshold: bool,
) -> Result<Vec<f64>, ModelError> {
    let mut stacked = models_flux_stacked(cfg, latest_fit, wave, normed).map_err(ModelError::Wls)?;
    let (_, coeffs) = wls_models(flux_fit, sigma_flux, &mut stacked, rng).map_err(ModelError::Wls)?;
    coeffs_to_models(cfg, latest_fit, chain, &coeffs, threshold).map_err(ModelError::Wls)?;
    create_system_model(cfg, latest_fit, wave, false, false, None)
}
