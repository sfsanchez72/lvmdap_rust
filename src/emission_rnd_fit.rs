//! EmissionLinesRND fitting loop (pyFIT3D/modelling/gas.py, LVM-DAP 2.1.6):
//! __init__ (242, 630), update_chi_square (496), _update_parameters (643),
//! _update_parameters_final (702), _narrow_range (892), _stats_results (908),
//! _add_back_noise (934), _MC_search (951) and fit (1090), with plot=0.
//!
//! The legacy NumPy RandomState is shared with the caller, so every draw keeps
//! the reference order: randn(n_rand) then rand(n_rand) per _MC_search, one
//! randn(n_w) per _WLS_models, and one randn(n) per randomize_flux loop.
use crate::emission_config::get_tofit;
use crate::emission_lines::{create_system_model, invert_matrix, ModelError};
use crate::emission_links::correct_guess;
use crate::emission_model::EmissionModels;
use crate::fit3d_gas::{calc_chi_sq, pdl_stats};
use crate::redshift::np_scalar_pow;
use crate::rng::LegacyRandomState;

const I_FLUX: usize = 1;
const I_SIGMA: usize = 2;
const I_V0: usize = 3;

/// `__sigma_to_FWHM__ = 2*(2*np.log(2))**0.5` (scalar power through libm).
pub fn sigma_to_fwhm() -> f64 {
    2.0 * np_scalar_pow(2.0 * 2f64.ln(), 0.5)
}

#[derive(Debug, PartialEq)]
pub enum FitError {
    Model(ModelError),
    /// IndexError (rnd tables, empty config) or a NumPy shape/broadcast error.
    Shape,
    /// plot != 0 needs matplotlib and is outside the replicated scope.
    PlotUnsupported,
    /// A NumPy ValueError with its message (e.g. the max/min of an empty flux in `redefine_max_flux`).
    Value(String),
}

impl From<ModelError> for FitError {
    fn from(e: ModelError) -> Self { FitError::Model(e) }
}

#[derive(Clone, Debug)]
pub struct EmissionLinesRnd {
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
    pub scale_ini: f64,
    pub plot: i64,
    pub n_loops_real: i64,
    pub model: Vec<f64>,
    pub fine_search: bool,
    pub scale: f64,
    pub rnd: Vec<f64>,
    pub rnd_lin: Vec<f64>,
    pub flux_fit: Vec<f64>,
    pub best_fits_loc: Vec<usize>,
    pub final_chi_sq: f64,
    pub residuals: Vec<f64>,
}

fn scalar_or(v: &[f64], i: usize) -> f64 { if v.len() == 1 { v[0] } else { v[i] } }

/// NumPy reduction over axis 0 of a (k, ...) stack: identity-initialised and sequential.
fn sum_axis0(rows: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; rows[0].len()];
    for r in rows {
        for (o, v) in out.iter_mut().zip(r) { *o += v; }
    }
    out
}

impl EmissionLinesRnd {
    /// `EmissionLinesRND.__init__` (deep-copies the configuration).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        wavelength: Vec<f64>, flux: Vec<f64>, sigma_flux: Vec<f64>, config: &EmissionModels,
        n_mc: i64, n_loops: i64, scale_ini: f64, plot: i64, fine_search: Option<bool>,
    ) -> Result<Self, FitError> {
        let config = config.clone();
        let types: Vec<_> = config.types.iter().map(String::as_str).collect();
        let latest_fit = crate::emission_links::set_linkings(
            &config.guess, &types, &config.links, &config.lower, &config.upper)
            .map_err(|_| FitError::Shape)?;
        let zeros: Vec<Vec<f64>> = config.guess.iter().map(|g| vec![0.0; g.len()]).collect();
        let n = wavelength.len();
        Ok(Self {
            wavelength, flux, sigma_flux, latest_fit, latest_chi_sq: 1e12,
            fitting_chain: vec![], chi_sq_chain: vec![],
            final_fit_params_mean: zeros.clone(), final_fit_params_std: zeros,
            n_loops, n_mc, scale_ini, plot, n_loops_real: 0, model: vec![0.0; n],
            fine_search: fine_search.unwrap_or(false), // __ELRND_fine_search_option__ = False
            scale: 0.0, rnd: vec![], rnd_lin: vec![], flux_fit: vec![], best_fits_loc: vec![],
            final_chi_sq: f64::NAN, residuals: vec![], config,
        })
    }

    fn ddof(&self) -> i64 { self.config.free as i64 + 1 }

    fn system(&self, parameters: Option<&[Vec<f64>]>) -> Result<Vec<f64>, FitError> {
        Ok(create_system_model(&self.config, &self.latest_fit, &self.wavelength, false, false, parameters)?)
    }

    /// `update_fitting(parameters, placeholder=None, inplace=True)`.
    fn update_fitting(&mut self, new: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, FitError> {
        let updated = self.config.get_updated_guess(new, None, false).map_err(|_| FitError::Shape)?;
        self.latest_fit = updated.clone();
        self.fitting_chain.push(updated.clone());
        Ok(updated)
    }

    /// `EmissionLines.update_chi_square`.
    pub fn update_chi_square(&mut self, residuals: &[f64], inplace: bool) -> f64 {
        let n_obs = residuals.iter().filter(|&&r| r != 0.0).count() as i64;
        let sq: Vec<f64> = residuals.iter().map(|r| r * r).collect();
        let chi = crate::npcompat::np_sum(&sq) / (n_obs - 1 - self.config.free as i64) as f64;
        if inplace {
            self.latest_chi_sq = chi;
            self.chi_sq_chain.push(chi);
        }
        chi
    }

    fn free_mask(&self, i: usize) -> Vec<bool> {
        self.config.to_fit[i].iter().zip(&self.config.links[i]).map(|(&f, &l)| f && l == -1).collect()
    }

    /// `_update_parameters(i_param, i_MC, n_MC)`.
    fn update_parameters(&mut self, i_param: usize, i_mc: i64, n_mc: i64) -> Result<(), FitError> {
        let old = self.latest_fit.clone();
        let mut new_pars = Vec::new();
        for (i_m, mut pars) in old.into_iter().enumerate().take(self.config.types.len()) {
            let p0 = &self.config.lower[i_m];
            let p1 = &self.config.upper[i_m];
            let m = self.free_mask(i_m);
            let n = pars.len();
            if self.config.types[i_m] != "poly1d" {
                let delta_factor = i_mc as f64 / n_mc as f64;
                let d = delta_factor * (p1[i_param] - p0[i_param]);
                let k = (i_param + n * i_m) * i_mc as usize;
                let rnd_lin = *self.rnd_lin.get(k).ok_or(FitError::Shape)?;
                pars[i_param] = p0[i_param] + rnd_lin * d;
            } else {
                for (j, p) in pars.iter_mut().enumerate() {
                    let rnd = *self.rnd.get((j + n * i_m) * i_mc as usize).ok_or(FitError::Shape)?;
                    *p *= 1.0 + self.scale * rnd;
                }
            }
            for j in 0..n { if m[j] && pars[j] < p0[j] { pars[j] = p0[j]; } }
            for j in 0..n { if m[j] && pars[j] > p1[j] { pars[j] = p1[j]; } }
            new_pars.push(pars.iter().zip(&m).filter(|(_, &k)| k).map(|(&v, _)| v).collect());
        }
        self.update_fitting(&new_pars)?;
        Ok(())
    }

    /// `_update_parameters_final(i_MC, n_MC)`.
    fn update_parameters_final(&mut self, i_mc: i64, n_mc: i64) -> Result<(), FitError> {
        let old = self.latest_fit.clone();
        let mut new_pars = Vec::new();
        for (i_m, mut pars) in old.into_iter().enumerate().take(self.config.types.len()) {
            let p0 = self.config.lower[i_m].clone();
            let p1 = self.config.upper[i_m].clone();
            let m = self.free_mask(i_m);
            let a0: Vec<f64> = pars.iter().zip(&p0).map(|(&p, &l)| if l < 0.7 * p { 0.7 * p } else { l }).collect();
            let a1: Vec<f64> = pars.iter().zip(&p1).map(|(&p, &u)| if u > 1.3 * p { 1.3 * p } else { u }).collect();
            let delta: Vec<f64> = a0.iter().zip(&a1).map(|(&lo, &hi)| self.scale * (hi - lo) / (5 * n_mc) as f64).collect();
            if self.config.types[i_m] == "eline" {
                let n = pars.len();
                for i in 0..n {
                    let rnd = *self.rnd.get((i + n * i_m) * i_mc as usize).ok_or(FitError::Shape)?;
                    if i == I_V0 || i == I_SIGMA {
                        pars[i] += rnd * delta[i];
                    } else {
                        pars[i] *= 1.0 + self.scale * rnd;
                    }
                }
                for i in 0..n { if pars[i] < a0[i] { pars[i] = a0[i]; } }
                for i in 0..n { if pars[i] > a1[i] { pars[i] = a1[i]; } }
                if pars[I_FLUX] < p0[I_FLUX] { pars[I_FLUX] = p0[I_FLUX]; }
                if pars[I_FLUX] > p1[I_FLUX] { pars[I_FLUX] = p1[I_FLUX]; }
            }
            new_pars.push(pars.iter().zip(&m).filter(|(_, &k)| k).map(|(&v, _)| v).collect());
        }
        self.update_fitting(&new_pars)?;
        Ok(())
    }

    /// `_narrow_range()`.
    fn narrow_range(&mut self) -> Result<(), FitError> {
        let cf = &self.config;
        let width = self.latest_fit.first().map_or(0, Vec::len);
        if self.latest_fit.iter().chain(&cf.lower).chain(&cf.upper).any(|r| r.len() != width)
            || cf.lower.len() != self.latest_fit.len() || width <= I_V0 {
            return Err(FitError::Shape);
        }
        let mut lo = cf.lower.clone();
        let mut hi = cf.upper.clone();
        for (i, pars) in self.latest_fit.iter().enumerate() {
            let mut delta: Vec<f64> = (0..width).map(|j| 0.5 * (cf.upper[i][j] - cf.lower[i][j]).abs()).collect();
            delta[I_V0] *= 0.5;
            if cf.types[i] == "eline" {
                for j in 0..width {
                    lo[i][j] = pars[j] - delta[j];
                    hi[i][j] = pars[j] + delta[j];
                }
            }
            for j in 0..width {
                if lo[i][j] < cf.lower[i][j] { lo[i][j] = cf.lower[i][j]; }
                if hi[i][j] > cf.upper[i][j] { hi[i][j] = cf.upper[i][j]; }
            }
        }
        self.config.update_ranges(Some(&lo), Some(&hi)).map_err(|_| FitError::Shape)?;
        let cf = &mut self.config;
        let types: Vec<_> = cf.types.iter().map(String::as_str).collect();
        cf.guess = correct_guess(&mut cf.guess, &types, &cf.to_fit, &cf.links, &cf.lower, &cf.upper)
            .map_err(|_| FitError::Shape)?;
        Ok(())
    }

    /// `_stats_results()`.
    fn stats_results(&mut self) -> Result<(), FitError> {
        let width = self.fitting_chain.first().and_then(|f| f.first()).map_or(0, Vec::len);
        if self.fitting_chain.iter().flatten().any(|r| r.len() != width) {
            return Err(FitError::Shape); // np.asarray of a ragged chain
        }
        let best: Vec<Vec<f64>> = self.best_fits_loc.iter()
            .map(|&i| self.fitting_chain.get(i).map(|f| f.concat()).ok_or(FitError::Shape))
            .collect::<Result<_, _>>()?;
        let n = best.len();
        let shape = |flat: Vec<f64>| -> Vec<Vec<f64>> { flat.chunks(width.max(1)).map(<[f64]>::to_vec).collect() };
        let mean = {
            let s = sum_axis0(&best);
            s.into_iter().map(|v| v / n as f64).collect::<Vec<f64>>()
        };
        let std = |ddof: usize| -> Vec<f64> {
            let sq: Vec<Vec<f64>> = best.iter()
                .map(|r| r.iter().zip(&mean).map(|(v, m)| { let x = v - m; x * x }).collect()).collect();
            let denom = n.saturating_sub(ddof) as f64;
            sum_axis0(&sq).into_iter().map(|v| (v / denom).sqrt()).collect()
        };
        let final_mean = if n > 1 {
            self.final_fit_params_std = shape(std(1));
            if n > 3 {
                (0..mean.len()).map(|j| {
                    let col: Vec<f64> = best.iter().map(|r| r[j]).collect();
                    if col.iter().any(|v| v.is_nan()) { return f64::NAN; }
                    let mut s = col; s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let k = s.len();
                    if k % 2 == 1 { 0.0 + s[k / 2] } else { (0.0 + s[k / 2 - 1] + s[k / 2]) / 2.0 }
                }).collect()
            } else {
                mean.clone()
            }
        } else {
            self.final_fit_params_std = shape(std(0));
            mean.clone()
        };
        let rows = shape(final_mean);
        let tofit = get_tofit(&rows, &self.config.to_fit, &self.config.links).map_err(|_| FitError::Shape)?;
        self.final_fit_params_mean = self.update_fitting(&tofit)?;
        let params = self.final_fit_params_mean.clone();
        self.model = self.system(Some(&params))?;
        self.final_chi_sq = calc_chi_sq(&self.flux, &self.model, &self.sigma_flux, self.ddof()).0;
        Ok(())
    }

    /// `_add_back_noise(noise)`.
    fn add_back_noise(&mut self, noise: f64) {
        for i_m in 0..self.config.types.len() {
            if self.config.types[i_m] == "eline" {
                let e_f = noise * sigma_to_fwhm() * self.final_fit_params_mean[i_m][I_SIGMA];
                let a = self.final_fit_params_std[i_m][I_FLUX];
                self.final_fit_params_std[i_m][I_FLUX] = (np_scalar_pow(a, 2.0) + np_scalar_pow(e_f, 2.0)).sqrt();
            }
        }
    }

    fn chi(&self, model: &[f64]) -> f64 {
        calc_chi_sq(&self.flux_fit, model, &self.sigma_flux, self.ddof()).0
    }

    /// `EmissionLines.redefine_max_flux(flux_max, redefine_min, max_factor, min_factor)`.
    pub fn redefine_max_flux(
        &mut self, flux_max: Option<f64>, redefine_min: bool, max_factor: f64, min_factor: f64,
    ) -> Result<(), FitError> {
        self.latest_fit = redefine_max_flux(&mut self.config, &self.flux, flux_max, redefine_min, max_factor, min_factor)?;
        Ok(())
    }

    fn correct_config_guess(&mut self) -> Result<(), FitError> {
        correct_config_guess(&mut self.config)
    }

    /// `EmissionLines.update_config(new_guess, update_ranges, frac_range)`.
    pub fn update_config(
        &mut self, new_guess: Option<&[Vec<f64>]>, update_ranges: bool, frac_range: f64,
    ) -> Result<&EmissionModels, FitError> {
        update_config(&mut self.config, &self.latest_fit, new_guess, update_ranges, frac_range)?;
        Ok(&self.config)
    }

    /// `_MC_search(...)`.
    pub fn mc_search(
        &mut self, rng: &mut LegacyRandomState, oversize_chi: bool, vel_fixed: bool,
        sigma_fixed: bool, redshift_flux_threshold: bool, sigma_flux_threshold: bool,
    ) -> Result<Vec<f64>, FitError> {
        self.scale = self.scale_ini;
        let mut model_flux = self.system(None)?;
        let mut chi_ini = self.chi(&model_flux);
        if oversize_chi { chi_ini *= 3.0; }
        let mut saved = self.latest_fit.clone();
        let width = self.config.guess.first().ok_or(FitError::Shape)?.len();
        let n_rand = self.config.types.len() * width * usize::try_from(self.n_mc).unwrap_or(0);
        self.rnd = rng.randn(n_rand);
        self.rnd_lin = rng.rand(n_rand).into_iter().map(|r| 0.8 + 0.4 * r).collect();

        let stages = [
            (I_V0, if !vel_fixed { 3 } else { self.n_mc / 2 }, redshift_flux_threshold, true),
            (I_SIGMA, if !sigma_fixed { 3 } else { self.n_mc / 3 }, sigma_flux_threshold, false),
        ];
        for (i_param, n_stage, threshold, always) in stages {
            if !always && !self.config.check_par_fit("eline", I_SIGMA as isize).map_err(|_| FitError::Shape)? {
                continue;
            }
            for i_mc in 0..n_stage {
                self.n_loops_real += 1;
                self.update_parameters(i_param, i_mc, n_stage)?;
                let model = invert_matrix(&mut self.config, &mut self.latest_fit, &mut self.fitting_chain,
                    &self.wavelength, &self.flux_fit, &self.sigma_flux, rng, true, threshold)?;
                let chi = self.chi(&model);
                if chi <= chi_ini {
                    saved = self.latest_fit.clone();
                    chi_ini = chi;
                    model_flux = model;
                }
            }
            self.latest_fit = saved.clone();
        }

        let mut i_mc = 0;
        let n_mc = self.n_mc / 3;
        while self.fine_search && i_mc < n_mc {
            self.n_loops_real += 1;
            self.update_parameters_final(i_mc, n_mc)?;
            let model = self.system(None)?;
            let mut chi = self.chi(&model);
            if oversize_chi { chi *= 3.0; }
            if chi <= chi_ini {
                chi_ini = chi;
                model_flux = model;
                saved = self.latest_fit.clone();
                self.scale *= 0.99;
                if self.scale < 0.1 * self.scale_ini { self.scale = 0.1 * self.scale_ini; }
            } else {
                self.scale = self.scale_ini;
                if (chi - chi_ini).abs() < self.config.chi_step || chi_ini < self.config.chi_goal {
                    i_mc = self.n_mc;
                }
            }
            i_mc += 1;
        }
        self.latest_fit = saved;
        Ok(model_flux)
    }

    /// `fit(...)` with plot=0.
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        &mut self, rng: &mut LegacyRandomState, vel_fixed: bool, sigma_fixed: bool,
        randomize_flux: bool, check_stats: bool, redshift_flux_threshold: bool,
        sigma_flux_threshold: bool, oversize_chi: bool,
    ) -> Result<(), FitError> {
        if self.plot != 0 { return Err(FitError::PlotUnsupported); }
        let mut stop = 0;
        let mut i_iter = 0;
        let mut i_loops = 0;
        self.fitting_chain.clear();
        self.best_fits_loc.clear();
        let guess_model = self.system(None)?;
        let mut model_flux = guess_model.clone();
        if check_stats {
            let st = pdl_stats(&self.flux);
            let (mean, prms) = (st[0], st[1]);
            if !((mean != prms) | (mean != 0.0)) { stop = 2; }
        }
        self.flux_fit = self.flux.clone();
        while i_iter < self.n_loops && stop == 0 {
            let chi_iter = self.latest_chi_sq;
            if randomize_flux {
                let noise = rng.randn(self.flux.len());
                if self.sigma_flux.len() != self.flux.len() && self.sigma_flux.len() != 1 {
                    return Err(FitError::Shape);
                }
                self.flux_fit = self.flux.iter().zip(noise).enumerate()
                    .map(|(i, (&f, r))| f + r * scalar_or(&self.sigma_flux, i) * 0.5).collect();
            }
            let model = if self.config.free > 0 {
                self.mc_search(rng, oversize_chi, vel_fixed, sigma_fixed, redshift_flux_threshold, sigma_flux_threshold)?
            } else {
                self.system(None)?
            };
            self.fitting_chain.push(self.latest_fit.clone());
            self.latest_chi_sq = calc_chi_sq(&self.flux, &model, &self.sigma_flux, self.ddof()).0;
            self.chi_sq_chain.push(self.latest_chi_sq);
            model_flux = model;
            if self.latest_chi_sq < chi_iter || self.config.free == 0 {
                self.narrow_range()?;
                self.best_fits_loc.push(self.fitting_chain.len() - 1);
                i_iter += 1;
            } else {
                i_loops += 1;
                if i_loops > 5 * self.n_loops { stop = 1; }
            }
        }
        if stop > 1 || !model_flux.iter().any(|v| v.is_finite()) || self.best_fits_loc.is_empty() {
            println!("RND unable to fit...");
            self.final_chi_sq = f64::NAN;
            self.model = guess_model;
        } else {
            self.model = model_flux;
            self.residuals = self.flux.iter().zip(&self.model).map(|(f, m)| f - m).collect();
            self.stats_results()?;
            let stback = pdl_stats(&self.residuals);
            self.add_back_noise(stback[1]);
        }
        Ok(())
    }
}

/// `EmissionLines.redefine_max_flux` on a configuration and observed flux; returns the new
/// `latest_fit` (`copy(cf.guess)`).
pub fn redefine_max_flux(
config: &mut EmissionModels, flux: &[f64], flux_max: Option<f64>, redefine_min: bool,
max_factor: f64, min_factor: f64,
) -> Result<Vec<Vec<f64>>, FitError> {
    // ndarray.max/min propagate NaN; an empty flux raises ValueError
    let ext = |f: fn(f64, f64) -> f64, name: &str| -> Result<f64, FitError> {
        let mut it = flux.iter().copied();
        let first = it.next().ok_or_else(|| FitError::Value(format!("ValueError: zero-size array to reduction operation {name} which has no identity")))?;
        Ok(it.fold(first, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { f(a, b) }))
    };
    let flux_max = match flux_max { Some(v) => v, None => ext(f64::max, "maximum")? };
    let flux_min = ext(f64::min, "minimum")?;
    let cf = &*config;
    let sqrt_2pi = np_scalar_pow(2.0 * std::f64::consts::PI, 0.5);
    let mut new0 = Vec::new();
    let mut new1 = Vec::new();
    for i in 0..cf.guess.len().min(cf.to_fit.len()).min(cf.types.len()).min(cf.links.len())
        .min(cf.lower.len()).min(cf.upper.len()) {
        let (pars, mask, links) = (&cf.guess[i], &cf.to_fit[i], &cf.links[i]);
        let (mut p0, mut p1) = (cf.lower[i].clone(), cf.upper[i].clone());
        let m = *links.get(I_FLUX).ok_or(FitError::Shape)? == -1;
        if cf.types[i] == "eline" && m {
            let mut factor_1 = flux_max * pars[I_SIGMA] * sqrt_2pi;
            let factor_0 = min_factor * factor_1;
            factor_1 *= max_factor;
            if p1[I_FLUX] > factor_1 {
                p1[I_FLUX] = factor_1;
                if redefine_min { p0[I_FLUX] = factor_0; }
            }
        } else if cf.types[i] == "poly1d" && m {
            let n_pars = mask.iter().filter(|&&b| b).count();
            for k in 0..n_pars {
                if p0[k] < flux_min { p0[k] = flux_min; }
                if p1[k] > flux_max { p1[k] = flux_max; }
            }
        }
        new0.push(p0);
        new1.push(p1);
    }
    config.update_ranges(Some(&new0), Some(&new1)).map_err(|_| FitError::Shape)?;
    correct_config_guess(config)?;
    Ok(config.guess.clone())
}

/// `ConfigEmissionModel._correct_guess()`.
pub fn correct_config_guess(cf: &mut EmissionModels) -> Result<(), FitError> {
    let types: Vec<_> = cf.types.iter().map(String::as_str).collect();
    cf.guess = correct_guess(&mut cf.guess, &types, &cf.to_fit, &cf.links, &cf.lower, &cf.upper)
        .map_err(|_| FitError::Shape)?;
    Ok(())
}

/// `EmissionLines.update_config(new_guess, update_ranges, frac_range)` on a configuration
/// (`new_guess=None` uses `latest_fit`).
pub fn update_config(
    config: &mut EmissionModels, latest_fit: &[Vec<f64>], new_guess: Option<&[Vec<f64>]>,
    update_ranges: bool, frac_range: f64,
) -> Result<(), FitError> {
    let new_guess = new_guess.map_or_else(|| latest_fit.to_vec(), <[Vec<f64>]>::to_vec);
    if update_ranges {
        let width = new_guess.first().map_or(0, Vec::len);
        if new_guess.iter().any(|r| r.len() != width) || width <= I_V0
            || config.types.len() != new_guess.len() {
            return Err(FitError::Shape);
        }
        let mut p0 = new_guess.clone();
        let mut p1 = new_guess.clone();
        for (i, pars) in new_guess.iter().enumerate() {
            if config.types[i] != "eline" { continue; }
            for j in 0..width {
                let mut delta = pars[j] * frac_range;
                if j == I_V0 { delta *= 0.5; }
                p0[i][j] = pars[j] - delta;
                p1[i][j] = pars[j] + delta;
            }
        }
        config.update_ranges(Some(&p0), Some(&p1)).map_err(|_| FitError::Shape)?;
    }
    let cf = &*config;
    let types: Vec<_> = cf.types.iter().map(String::as_str).collect();
    let linked = crate::emission_links::set_linkings(&new_guess, &types, &cf.links, &cf.lower, &cf.upper)
        .map_err(|_| FitError::Shape)?;
    config.guess = linked;
    correct_config_guess(config)?;
    Ok(())
}
