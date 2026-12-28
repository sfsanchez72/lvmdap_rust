//! `EmissionLinesLM` (pyFIT3D/modelling/gas.py:1420–1715, LVM-DAP 2.1.6) with plot=0:
//! `__init__`, `FITfunc` and `fit` on top of `scipy.optimize.least_squares` (src/lsq_trf.rs).
//!
//! Reference behaviour kept on purpose: the guess randomisation after a failed fit only consumes
//! draws (FITfunc rebuilds parameters from `self.config.guess` and `latest_fit`), the starting
//! point of each fit is the last *evaluated* point (usually a Jacobian probe), the model is the
//! average of identical models over every attempted configuration, and `self.config` ends as the
//! last attempted configuration.
use crate::emission_config::{get_tofit, list_pars, vectorize_pars};
use crate::emission_lines::{create_system_model, ModelError};
use crate::emission_model::EmissionModels;
use crate::fit3d_gas::{calc_chi_sq, pdl_stats};
use crate::lsq_trf::{least_squares, LsqError};
use crate::npcompat::np_sum;
use crate::rng::LegacyRandomState;

#[derive(Debug, PartialEq)]
pub enum LmError {
    Model(ModelError),
    Shape,
    PlotUnsupported,
}

impl From<ModelError> for LmError {
    fn from(e: ModelError) -> Self { LmError::Model(e) }
}

#[derive(Clone, Debug)]
pub struct EmissionLinesLm {
    pub config: EmissionModels,
    pub wavelength: Vec<f64>,
    pub flux: Vec<f64>,
    pub sigma_flux: Vec<f64>,
    pub latest_fit: Vec<Vec<f64>>,
    pub latest_chi_sq: f64,
    pub fitting_chain: Vec<Vec<Vec<f64>>>,
    pub chi_sq_chain: Vec<f64>,
    pub final_fit_params_mean: Vec<Vec<f64>>,
    pub final_fit_params_std: Vec<Vec<f64>>,
    pub n_loops: i64,
    pub n_mc: i64,
    pub n_loops_real: i64,
    pub scale_ini: f64,
    pub plot: i64,
    pub model_configurations: Vec<EmissionModels>,
    pub best_fits_loc: Vec<usize>,
    pub model: Vec<f64>,
    pub final_chi_sq: f64,
}

/// `EmissionLines.update_fitting(parameters, placeholder=None, inplace=True)` on `cfg`.
fn update_fitting(cfg: &mut EmissionModels, latest_fit: &mut Vec<Vec<f64>>,
                  chain: &mut Vec<Vec<Vec<f64>>>, pars: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, LmError> {
    let updated = cfg.get_updated_guess(pars, None, false).map_err(|_| LmError::Shape)?;
    *latest_fit = updated.clone();
    chain.push(updated.clone());
    Ok(updated)
}

impl EmissionLinesLm {
    /// `EmissionLinesLM.__init__` (deep copy of the configuration, `_set_linkings()` start).
    #[allow(clippy::too_many_arguments)]
    pub fn new(wavelength: Vec<f64>, flux: Vec<f64>, sigma_flux: Vec<f64>, config: &EmissionModels,
               n_mc: i64, n_loops: i64, scale_ini: f64, plot: i64) -> Result<Self, LmError> {
        let config = config.clone();
        let types: Vec<_> = config.types.iter().map(String::as_str).collect();
        let latest_fit = crate::emission_links::set_linkings(
            &config.guess, &types, &config.links, &config.lower, &config.upper).map_err(|_| LmError::Shape)?;
        let zeros: Vec<Vec<f64>> = config.guess.iter().map(|g| vec![0.0; g.len()]).collect();
        Ok(Self {
            wavelength, flux, sigma_flux, latest_fit, latest_chi_sq: 1e12, fitting_chain: vec![],
            chi_sq_chain: vec![], final_fit_params_mean: zeros.clone(), final_fit_params_std: zeros,
            n_loops, n_mc, n_loops_real: 0, scale_ini, plot, model_configurations: vec![],
            best_fits_loc: vec![], model: vec![], final_chi_sq: f64::NAN, config,
        })
    }

    fn system(&self, parameters: Option<&[Vec<f64>]>) -> Result<Vec<f64>, LmError> {
        Ok(create_system_model(&self.config, &self.latest_fit, &self.wavelength, false, false, parameters)?)
    }

    /// `fit(check_stats)` with plot=0.
    pub fn fit(&mut self, rng: &mut LegacyRandomState, check_stats: bool) -> Result<(), LmError> {
        if self.plot != 0 { return Err(LmError::PlotUnsupported); }
        let guess_model = self.system(None)?;
        let mut success_count = 0;
        let mut perturbate_guess = false;
        let mut i_iter = 0;
        self.best_fits_loc.clear();
        let mut stop = false;
        let st = pdl_stats(&self.flux);
        let (mean, prms) = (st[0], st[1]);
        if check_stats && !((mean != prms) | (mean != 0.0)) { stop = true; }
        if !stop && !self.flux.iter().all(|v| v.is_nan()) && self.config.free > 0 {
            while success_count < self.n_loops {
                i_iter += 1;
                if i_iter > self.n_mc { break; }
                let mut current_cf = self.config.clone();
                if perturbate_guess {
                    current_cf.guess = current_cf.randomize_guess(None, rng).map_err(|_| LmError::Shape)?;
                    perturbate_guess = false;
                }
                let noise = rng.randn(self.flux.len());
                if self.sigma_flux.len() != self.flux.len() { return Err(LmError::Shape); }
                let flux_real: Vec<f64> = (0..self.flux.len())
                    .map(|i| self.flux[i] + noise[i] * self.sigma_flux[i]).collect();
                match self.least_squares_once(&current_cf, &flux_real) {
                    Ok(true) => {
                        self.best_fits_loc.push(self.fitting_chain.len() - 1);
                        success_count += 1;
                    }
                    Ok(false) | Err(_) => perturbate_guess = true,
                }
                self.model_configurations.push(current_cf);
            }
            let mut model = vec![0.0; self.wavelength.len()];
            for cf in self.model_configurations.clone() {
                self.config = cf;
                let m = self.system(None)?;
                for (a, b) in model.iter_mut().zip(&m) { *a += b; }
            }
            let k = self.model_configurations.len() as f64;
            self.model = model.into_iter().map(|v| v / k).collect();
        }
        if stop || self.best_fits_loc.is_empty() {
            self.final_chi_sq = f64::NAN;
            self.model = guess_model;
            return Ok(());
        }
        let width = self.fitting_chain[0].first().map_or(0, Vec::len);
        if self.fitting_chain.iter().flatten().any(|r| r.len() != width)
            || self.fitting_chain.iter().any(|f| f.len() != self.fitting_chain[0].len()) {
            return Err(LmError::Shape);
        }
        let best: Vec<Vec<f64>> = self.best_fits_loc.iter().map(|&i| self.fitting_chain[i].concat()).collect();
        let nb = best.len();
        let size = best[0].len();
        let mut sum = vec![0.0; size];
        for r in &best { for (s, v) in sum.iter_mut().zip(r) { *s += v; } }
        let mean: Vec<f64> = sum.iter().map(|s| s / nb as f64).collect();
        let mut sq = vec![0.0; size];
        for r in &best { for j in 0..size { let d = r[j] - mean[j]; sq[j] += d * d; } }
        let denom = nb.saturating_sub(1) as f64;
        let std: Vec<f64> = sq.iter().map(|s| (s / denom).sqrt()).collect();
        let rows = |v: &[f64]| -> Vec<Vec<f64>> { v.chunks(width.max(1)).map(<[f64]>::to_vec).collect() };
        let cf = self.model_configurations.last().expect("configurations").clone();
        let tofit = get_tofit(&rows(&mean), &cf.to_fit, &cf.links).map_err(|_| LmError::Shape)?;
        self.final_fit_params_mean = update_fitting(&mut self.config, &mut self.latest_fit,
                                                    &mut self.fitting_chain, &tofit)?;
        self.final_fit_params_std = rows(&std);
        let params = self.final_fit_params_mean.clone();
        self.model = self.system(Some(&params))?;
        self.final_chi_sq = calc_chi_sq(&self.flux, &self.model, &self.sigma_flux, self.config.free as i64 + 1).0;
        Ok(())
    }

    /// One `least_squares(fun=self.FITfunc, ...)` call; Ok(success) or Err on any exception.
    fn least_squares_once(&mut self, cf: &EmissionModels, flux_real: &[f64]) -> Result<bool, LsqError> {
        let x0 = vectorize_pars(&self.latest_fit, &cf.to_fit, &cf.links, true)
            .map_err(|e| LsqError::Fun(e.to_string()))?;
        let (lb, ub) = cf.boundaries.clone().ok_or_else(|| LsqError::Fun("boundaries".into()))?;
        let sigma = self.sigma_flux.clone();
        let wave = self.wavelength.clone();
        let fitfunc = |x: &[f64]| -> Result<Vec<f64>, LsqError> {
            let parts = list_pars(x, &cf.to_fit, &cf.links).map_err(|e| LsqError::Fun(e.to_string()))?;
            let updated: Vec<Vec<f64>> = parts.iter().map(|p| p.to_vec()).collect();
            update_fitting(&mut self.config, &mut self.latest_fit, &mut self.fitting_chain, &updated)
                .map_err(|e| LsqError::Fun(format!("{e:?}")))?;
            let model = create_system_model(&self.config, &self.latest_fit, &wave, false, false, None)
                .map_err(|e| LsqError::Fun(format!("{e:?}")))?;
            if model.len() != flux_real.len() || sigma.len() != model.len() {
                return Err(LsqError::Fun("broadcast".into()));
            }
            let res: Vec<f64> = (0..model.len())
                .map(|i| if sigma[i] != 0.0 { (model[i] - flux_real[i]) / sigma[i] } else { 0.0 }).collect();
            // update_chi_square(residuals, inplace=True)
            let n_obs = res.iter().filter(|&&r| r != 0.0).count() as i64;
            let sq: Vec<f64> = res.iter().map(|r| r * r).collect();
            let chi = np_sum(&sq) / (n_obs - 1 - self.config.free as i64) as f64;
            self.latest_chi_sq = chi;
            self.chi_sq_chain.push(chi);
            Ok(res)
        };
        Ok(least_squares(fitfunc, &x0, &lb, &ub)?.success)
    }
}
