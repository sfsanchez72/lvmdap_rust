//! EmissionLinesRND methods from pyFIT3D/modelling/gas.py.
use crate::emission_model::EmissionModels;
use crate::fit3d_gas::{eline_model, np_array_pow_int};
use crate::npcompat::np_median;
use crate::rng::LegacyRandomState;
use crate::wls::{wls_invmat, Error};

/// _coeffs_to_models, lines 829–865. After replacing the free fluxes and
/// polynomial coefficients, restore fixed values from the configuration
/// and resolve links before appending to the fitting history.
pub fn coeffs_to_models(
    cfg: &mut EmissionModels, latest: &mut Vec<Vec<f64>>, chain: &mut Vec<Vec<Vec<f64>>>,
    coeffs: &[f64], threshold: bool,
) -> Result<(), Error> {
    let mut result = Vec::new();
    let mut k = 0;
    let n = cfg.types.len();
    if [latest.len(), cfg.guess.len(), cfg.to_fit.len(), cfg.links.len(),
        cfg.lower.len(), cfg.upper.len()].iter().any(|&len| len != n)
    {
        return Err(Error::Shape);
    }
    for (i, pars) in latest.iter().enumerate() {
        let mask = &cfg.to_fit[i];
        let links = &cfg.links[i];
        let mut current = pars.clone();
        if mask.len() != pars.len() || links.len() != pars.len() {
            return Err(Error::Shape);
        }
        if cfg.types[i] == "eline" && *mask.get(1).ok_or(Error::Shape)? && links[1] == -1 {
            current[1] = *coeffs.get(k).ok_or(Error::Shape)?;
            k += 1;
            if threshold {
                let lo = *cfg.lower[i].get(1).ok_or(Error::Shape)?;
                let hi = *cfg.upper[i].get(1).ok_or(Error::Shape)?;
                if current[1] < lo { current[1] = lo; }
                if current[1] > hi { current[1] = hi; }
            }
        } else if cfg.types[i] == "poly1d" {
            let count = mask.iter().filter(|&&fit| fit).count();
            // Assign the entire remaining slice, including NumPy singleton broadcast.
            let tail = coeffs.get(k..).unwrap_or_default();
            if tail.len() != count && tail.len() != 1 { return Err(Error::Shape); }
            let slots = current.iter_mut().zip(mask).filter(|(_, fit)| **fit);
            for ((slot, _), &value) in slots.zip(tail.iter().cycle()) { *slot = value; }
            k += count;
        }
        result.push(current.iter().zip(mask).zip(links)
            .filter_map(|((&value, &fit), &link)| (fit && link == -1).then_some(value))
            .collect());
    }
    *latest = cfg.get_updated_guess(&result, None, false).map_err(|_| Error::Shape)?;
    chain.push(latest.clone());
    Ok(())
}

/// _models_flux_stacked, lines 762–798. A link indexes a row already
/// emitted, which need not have the same index as the configuration model.
pub fn models_flux_stacked(
    cfg: &EmissionModels, latest: &[Vec<f64>], wave: &[f64], normed: bool,
) -> Result<Vec<Vec<f64>>, Error> {
    let mut out: Vec<Vec<f64>> = vec![];
    for (i, kind) in cfg.types.iter().enumerate() {
        let pars = latest.get(i).ok_or(Error::Shape)?;
        let fit = cfg.to_fit.get(i).ok_or(Error::Shape)?;
        if kind == "eline" && *fit.get(1).ok_or(Error::Shape)? {
            if pars.len() < 4 { return Err(Error::Shape); }
            let tmp = eline_model(pars, wave, normed);
            let link = *cfg.links.get(i).and_then(|r| r.get(1)).ok_or(Error::Shape)?;
            if link == -1 {
                out.push(tmp);
            } else {
                let index = link.checked_sub(1).ok_or(Error::Shape)?;
                let index = if index < 0 { out.len() as i64 + index } else { index };
                let row = out.get_mut(index as usize).ok_or(Error::Shape)?;
                let ratio = *cfg.lower.get(i).and_then(|r| r.get(1)).ok_or(Error::Shape)?;
                for (value, component) in row.iter_mut().zip(tmp) {
                    *value = component * ratio + *value;
                }
            }
        } else if kind == "poly1d" {
            for (j, &active) in fit.get(..pars.len()).ok_or(Error::Shape)?.iter().enumerate() {
                if active { out.push(np_array_pow_int(wave, j as i64)); }
            }
        }
    }
    Ok(out)
}

/// _WLS_models, lines 800–827. A single row is scaled in place and returns
/// two identical coefficients. Multiple rows are left untouched.
pub fn wls_models(
    flux: &[f64], sigma: &[f64], rows: &mut [Vec<f64>], rng: &mut LegacyRandomState,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let n = flux.len();
    // gas.py:813 draws randn(n_w) before any failure: the IndexError for an empty
    // stack (models_stacked[0]) and every broadcast error come after the draw.
    // Draw even when sigma is zero so subsequent fits use the same stream.
    // n_w = len(self.wavelength); callers pass flux_fit on the same grid.
    let noise = rng.randn(n);
    if n == 0 || rows.is_empty() || rows.iter().any(|row| row.len() != n)
        || (sigma.len() != n && sigma.len() != 1)
    {
        return Err(Error::Shape);
    }
    let observed: Vec<_> = flux.iter().zip(noise).zip(sigma.iter().cycle())
        .map(|((&f, noise), &s)| f + noise * s).collect();
    if rows.len() > 1 {
        let fit = wls_invmat(&observed, &rows.concat(), None)?;
        return Ok((fit.model, fit.coeffs));
    }
    let model = &mut rows[0];
    let mut ratios: Vec<_> = observed.iter().zip(model.iter())
        .map(|(&o, &m)| if m != 0.0 { o / m } else { 0.0 }).collect();
    for r in &mut ratios {
        if !r.is_finite() { *r = 0.0; }
    }
    // Only the median from pdl_stats is used. NumPy's mean adds positive zero.
    let scale = 0.0 + np_median(&ratios);
    for value in model.iter_mut() { *value *= scale; }
    Ok((model.clone(), vec![scale, scale]))
}
