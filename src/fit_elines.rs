//! `pyFIT3D/common/gas_tools.py`: `guide_vel`, `guide_sigma` and `fit_elines_main` (plot=0,
//! verbose=False). Run modes RND, LM and BOTH share the caller's legacy RandomState.
//!
//! Kept from the reference: the guides write `fit` (0/1/2) into the boolean `to_fit` mask
//! without refreshing `n_free_param`; `fit == 2` frees the parameter but keeps its range; BOTH
//! seeds LM from a deep copy updated with the RND mean and calls `fit()` with its default
//! `check_stats=True`; a successful LM run inherits the RND standard deviations.
use crate::emission_lm::{EmissionLinesLm, LmError};
use crate::emission_model::EmissionModels;
use crate::emission_rnd_fit::{redefine_max_flux, EmissionLinesRnd, FitError};
use crate::rng::LegacyRandomState;

const I_SIGMA: usize = 2;
const I_V0: usize = 3;

#[derive(Debug, PartialEq)]
pub enum ElinesError {
    Rnd(FitError),
    Lm(LmError),
    Shape,
    VerboseUnsupported,
}

impl From<FitError> for ElinesError { fn from(e: FitError) -> Self { ElinesError::Rnd(e) } }
impl From<LmError> for ElinesError { fn from(e: LmError) -> Self { ElinesError::Lm(e) } }

#[derive(Debug, Clone)]
pub enum ElinesFit {
    Rnd(EmissionLinesRnd),
    Lm(EmissionLinesLm),
}

fn guide(config: &mut EmissionModels, index: usize, value: f64, mask: Option<i64>, fit: Option<i64>,
         range: impl Fn(f64) -> (f64, f64)) -> Result<(), ElinesError> {
    let mut new_guess = config.guess.clone();
    let mut new0 = config.lower.clone();
    let mut new1 = config.upper.clone();
    let n = config.types.len().min(config.guess.len()).min(config.to_fit.len()).min(config.links.len())
        .min(config.lower.len()).min(config.upper.len());
    for i_m in 0..n {
        let link = *config.links[i_m].get(index).ok_or(ElinesError::Shape)?;
        if link == -1 && config.types[i_m] == "eline" && mask == Some(1) {
            new_guess[i_m][index] = value;
            if let Some(f) = fit {
                config.to_fit[i_m][index] = f != 0;
                if f == 1 {
                    let (lo, hi) = range(value);
                    new0[i_m][index] = lo;
                    new1[i_m][index] = hi;
                }
            }
        }
    }
    config.update_ranges(Some(&new0), Some(&new1)).map_err(|_| ElinesError::Shape)?;
    let types: Vec<_> = config.types.iter().map(String::as_str).collect();
    config.guess = crate::emission_links::set_linkings(&new_guess, &types, &config.links, &config.lower, &config.upper)
        .map_err(|_| ElinesError::Shape)?;
    Ok(())
}

/// `guide_vel(config, vel, mask, fit, half_range)`; `mask`/`fit` are the Python ints
/// (bools converted with `int`), `None` for Python `None`.
pub fn guide_vel(config: &mut EmissionModels, vel: Option<f64>, mask: Option<i64>, fit: Option<i64>,
                 half_range: f64) -> Result<(), ElinesError> {
    match vel {
        None => Ok(()),
        Some(v) => guide(config, I_V0, v, mask, fit, |v| (v - half_range, v + half_range)),
    }
}

/// `guide_sigma(config, sigma, mask, fit, half_range_frac)`.
pub fn guide_sigma(config: &mut EmissionModels, sigma: Option<f64>, mask: Option<i64>, fit: Option<i64>,
                   half_range_frac: f64) -> Result<(), ElinesError> {
    match sigma {
        // `sigma is None or sigma <= 0` returns; NaN is neither, so it guides
        Some(s) if !(s <= 0.0) => guide(config, I_SIGMA, s, mask, fit,
                                        |s| (s * (1.0 - half_range_frac), s * (1.0 + half_range_frac))),
        _ => Ok(()),
    }
}

/// Keyword arguments of `fit_elines_main` (after its `None` → default substitutions).
#[derive(Clone, Debug)]
pub struct FitElinesOpts {
    pub run_mode: String,
    pub n_mc: i64,
    pub n_loops: i64,
    pub scale_ini: f64,
    pub fine_search: bool,
    pub redefine_max: bool,
    pub flux_max: Option<f64>,
    pub max_factor: f64,
    pub redefine_min: bool,
    pub min_factor: f64,
    pub plot: i64,
    pub randomize_flux: bool,
    pub vel_guide: Option<f64>,
    pub vel_mask: Option<i64>,
    pub vel_fixed: Option<i64>,
    pub vel_guide_half_range: f64,
    pub sigma_guide_half_range_frac: f64,
    pub sigma_guide: Option<f64>,
    pub sigma_fixed: Option<i64>,
    pub check_stats: bool,
    pub rnd_redshift_flux_threshold: bool,
    pub rnd_sigma_flux_threshold: bool,
    pub oversize_chi: bool,
    pub update_config_frac_range: f64,
    pub verbose: bool,
}

impl Default for FitElinesOpts {
    fn default() -> Self {
        Self {
            run_mode: "RND".into(), n_mc: 50, n_loops: 15, scale_ini: 0.15, fine_search: false,
            redefine_max: false, flux_max: None, max_factor: 2.0, redefine_min: false, min_factor: 0.012,
            plot: 0, randomize_flux: false, vel_guide: None, vel_mask: None, vel_fixed: Some(2),
            vel_guide_half_range: 30.0, sigma_guide_half_range_frac: 0.2, sigma_guide: None,
            sigma_fixed: Some(2), check_stats: true, rnd_redshift_flux_threshold: true,
            rnd_sigma_flux_threshold: false, oversize_chi: true, update_config_frac_range: 0.25,
            verbose: false,
        }
    }
}

/// `fit_elines_main(wavelength, flux, sigma_flux, config, **opts)`.
pub fn fit_elines_main(
    wavelength: &[f64], flux: &[f64], sigma_flux: &[f64], config: &EmissionModels,
    o: &FitElinesOpts, rng: &mut LegacyRandomState,
) -> Result<ElinesFit, ElinesError> {
    let mode = o.run_mode.to_uppercase();
    let mode = if ["RND", "LM", "BOTH"].contains(&mode.as_str()) { mode } else { "RND".into() };
    // `vel_fixed = 2 if vel_fixed is None else vel_fixed` (same for sigma_fixed)
    let vel_fix = Some(o.vel_fixed.unwrap_or(2));
    let sigma_fix = Some(o.sigma_fixed.unwrap_or(2));
    // `_MC_search` tests `vel_fixed == 0`
    let vel_fixed = vel_fix != Some(0);
    let sigma_fixed = sigma_fix != Some(0);
    let mut el: Option<ElinesFit> = None;
    if mode == "RND" || mode == "BOTH" {
        let mut e = EmissionLinesRnd::new(wavelength.to_vec(), flux.to_vec(), sigma_flux.to_vec(), config,
                                          o.n_mc, o.n_loops, o.scale_ini, o.plot, Some(o.fine_search))?;
        guide_vel(&mut e.config, o.vel_guide, o.vel_mask, vel_fix, o.vel_guide_half_range)?;
        guide_sigma(&mut e.config, o.sigma_guide, o.vel_mask, sigma_fix, o.sigma_guide_half_range_frac)?;
        e.latest_fit = e.config.guess.clone();
        if o.redefine_max {
            e.redefine_max_flux(o.flux_max, o.redefine_min, o.max_factor, o.min_factor)?;
        }
        e.fit(rng, vel_fixed, sigma_fixed, o.randomize_flux, o.check_stats, o.rnd_redshift_flux_threshold,
              o.rnd_sigma_flux_threshold, o.oversize_chi)?;
        el = Some(ElinesFit::Rnd(e));
    }
    if mode == "LM" || mode == "BOTH" {
        let conf = if let Some(ElinesFit::Rnd(e)) = &el {
            let mut copy = e.clone();
            let mean = e.final_fit_params_mean.clone();
            copy.update_config(Some(&mean), true, o.update_config_frac_range)?;
            copy.config
        } else {
            config.clone()
        };
        let mut lm = EmissionLinesLm::new(wavelength.to_vec(), flux.to_vec(), sigma_flux.to_vec(), &conf,
                                          o.n_mc, o.n_loops, o.scale_ini, o.plot)?;
        if mode == "LM" {
            guide_vel(&mut lm.config, o.vel_guide, o.vel_mask, vel_fix, o.vel_guide_half_range)?;
            guide_sigma(&mut lm.config, o.sigma_guide, o.vel_mask, sigma_fix, o.sigma_guide_half_range_frac)?;
            lm.latest_fit = lm.config.guess.clone();
            if o.redefine_max {
                lm.latest_fit = redefine_max_flux(&mut lm.config, &lm.flux, o.flux_max, o.redefine_min,
                                                  o.max_factor, o.min_factor)?;
            }
        }
        lm.fit(rng, true)?;
        if mode == "BOTH" {
            if !lm.best_fits_loc.is_empty() {
                if let Some(ElinesFit::Rnd(e)) = &el {
                    lm.final_fit_params_std = e.final_fit_params_std.clone();
                }
                el = Some(ElinesFit::Lm(lm));
            }
        } else {
            el = Some(ElinesFit::Lm(lm));
        }
    }
    let el = el.ok_or(ElinesError::Shape)?;
    if o.verbose { el.output_to_screen(None)?; }
    Ok(el)
}

impl ElinesFit {
    /// `EmissionLines.output_to_screen(spec_id)` (identical for the RND and LM classes).
    pub fn output_to_screen(&self, spec_id: Option<i64>) -> Result<(), ElinesError> {
        let (config, chi, mean, std) = match self {
            ElinesFit::Rnd(e) => (&e.config, e.final_chi_sq, &e.final_fit_params_mean, &e.final_fit_params_std),
            ElinesFit::Lm(e) => (&e.config, e.final_chi_sq, &e.final_fit_params_mean, &e.final_fit_params_std),
        };
        print!("{}", output_to_screen_text(config, chi, mean, std, spec_id)?);
        Ok(())
    }
}

/// Text printed by `EmissionLines.output_to_screen`.
pub fn output_to_screen_text(config: &EmissionModels, chi: f64, mean: &[Vec<f64>], std: &[Vec<f64>], spec_id: Option<i64>)
                             -> Result<String, ElinesError> {
    let mut out = String::new();
    if let Some(ix) = spec_id { out += &format!("-> ID {ix}\n"); }
    out += &format!("-> number of models = {} | chi^2 = {}\n", config.types.len(), crate::npcompat::py_repr_f64(chi));
    // np.max of an empty list raises ValueError
    let max_model_name = config.types.iter().map(|t| t.chars().count()).max().ok_or(ElinesError::Shape)?;
    let rj = |x: String, w: usize| -> String { let n = x.chars().count(); if n >= w { x } else { format!("{}{}", " ".repeat(w - n), x) } };
    let center = |x: &str, w: usize| -> String {
        let n = x.chars().count();
        if n >= w { return x.to_string(); }
        let l = (w - n) / 2;
        format!("{}{}{}", " ".repeat(l), x, " ".repeat(w - n - l))
    };
    let f = |x: f64, p: usize| crate::npcompat::py_format_f(x, p);
    let mut bar = String::new();
    let mut last_model = String::new();
    for (i_m, model) in config.types.iter().enumerate() {
        let pars: Vec<(String, usize)> = match model.as_str() {
            "eline" => vec![("wave".into(), 0), ("flux".into(), 1), ("sigma".into(), 2), ("vel".into(), 3)],
            "poly1d" => {
                let n = config.to_fit[i_m].iter().filter(|&&b| b).count();
                (0..n).map(|i| (format!("coeff{i}"), i)).collect()
            }
            _ => return Err(ElinesError::Shape),
        };
        let mut msg = format!("| {} ", rj(model.clone(), max_model_name));
        let space_after_model = " ".repeat(msg.chars().count());
        let mut msg_pars = String::new();
        for (name, i_p) in &pars {
            let val = *mean.get(i_m).and_then(|r| r.get(*i_p)).ok_or(ElinesError::Shape)?;
            let e_val = *std.get(i_m).and_then(|r| r.get(*i_p)).ok_or(ElinesError::Shape)?;
            let m = format!("| {} +/- {} ", rj(f(val, 4), 9), rj(f(e_val, 4), 7));
            if *i_p == 0 { msg_pars += &space_after_model; }
            msg_pars += &format!("| {} ", center(name, m.chars().count() - 3));
            msg += &m;
        }
        msg_pars += "|";
        msg += "|";
        if i_m == 0 {
            bar = format!("{}{}", space_after_model, "-".repeat(msg_pars.chars().count().saturating_sub(space_after_model.chars().count())));
            out += &format!("{bar}\n{msg_pars}\n");
            bar = "-".repeat(msg.chars().count());
            out += &format!("{bar}\n");
        } else if last_model != *model {
            out += &format!("{bar}\n{msg_pars}\n");
            bar = "-".repeat(msg.chars().count());
            out += &format!("{bar}\n");
        }
        out += &format!("{msg}\n");
        bar = "-".repeat(msg.chars().count());
        last_model = model.clone();
    }
    out += &format!("{bar}\n");
    Ok(out)
}
