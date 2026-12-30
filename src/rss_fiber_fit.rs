//! `dap_core.fit_individual_rss_spectrum` and `dap_core._close_fit_diagnostic_figure`.
//!
//! The reference function cannot return.
//! - It ends with `SPS.output_fits_hdu(gas_models=True)`, but the method it reaches is `StPopSynt.output_fits_hdu(self,
//!   gas_model_NP=False, gas_model_PM=False)`, so every run that gets that far raises
//!   `TypeError: StPopSynt.output_fits_hdu() got an unexpected keyword argument 'gas_models'`.
//! - The replicated behaviour is therefore everything before that call: the printed text, the legacy NumPy RNG
//!   draws, the run-seed counter consumed by `flux_elines_RSS_EW_cl`, and every error raised on the way.
//! - dap_core imports `from copy import deepcopy as copy`, so `args = copy(args_copy)` is a deep copy. The
//!   `args.redshift` updates are local, and the caller's namespace is left unchanged.
//!
//! Composition, as in the reference:
//! - `decompose_spectrum` and `process_elines_spec`.
//! - The Ca H+K `fit_emission_line_system` with `run_mode='BOTH'`, then the absorption-line redshift adoption.
//! - `auto_rsp_elines_rnd` (SPS_master=None), `_weighted_continuum_mask` and `_residual_continuum`.
//! - The per-cluster FIT3D loop. It is the `fit_rss_pm_clusters` loop with engine 'fit3d', no recovery,
//!   `gas_fit_halfwidth=1`, no fixed velocity, no bootstrap table and no empirical errors, so the validated port is
//!   reused.
//! - `create_elines_model_pm`, `create_rsp_table`, `create_coeffs_table`, `create_elines_table`,
//!   `flux_elines_RSS_EW_cl` (n_MC=5, sigma 0.8) and `create_elines_model_el`.
//!
//! Refused (documented):
//! - `verbose=True` (`fit_emission_line_system` verbose output is not ported).
//! - A true `plot` or `args.plot` (matplotlib).
//! - A non-None `SPS_master`.
use std::path::PathBuf;

use crate::emission_system::{fit_emission_line_system, SystemError, SystemOpts};
use crate::fit_elines::ElinesFit;
use crate::flux_elines::{flux_elines_rss_ew_cl, FluxElinesError, NpMetadata, TabOpts};
use crate::gas_output::PyNum;
use crate::npcompat::{np_median, py_repr_f64};
use crate::pm_clusters::{fit_rss_pm_clusters_log, PmClusterArgs, PmcError, RecoveryArg};
use crate::residual_cont::{residual_continuum, weighted_continuum_mask, Args as ResidArgs, Legacy};
use crate::rng::LegacyRandomState;
use crate::strong_priority::{MData, MTable};
use crate::synthesis::{auto_rsp_elines_rnd, MaskList, RspSingleArgs, SynthError};

const C_KMS: f64 = 299792.458; // pyFIT3D constants __c__

/// The `args` attributes `fit_individual_rss_spectrum` reads. Attributes read through `getattr(args, name, default)`
/// are `Option`s holding the attribute when present.
#[derive(Clone, Debug)]
pub struct RssFitArgs {
    /// `args.redshift` (the function works on a deep copy).
    pub redshift: Vec<PyNum>,
    pub sigma: [Option<PyNum>; 4],
    /// `getattr(args, 'stellar_sigma', None)`: the sigma* search of the stars only (None: unset or null).
    pub stellar_sigma: Option<crate::pyyaml_dump::PyVal>,
    pub av: [Option<PyNum>; 4],
    pub rsp_file: PathBuf,
    pub rsp_nl_file: Option<PathBuf>,
    pub config_file: PathBuf,
    pub lvmdap_dir: Option<String>,
    pub w_range: (Option<f64>, Option<f64>),
    pub w_range_nl: (Option<f64>, Option<f64>),
    pub flux_scale: (Option<f64>, Option<f64>),
    pub mask_file: Option<PathBuf>,
    pub emission_lines_file: Option<PathBuf>,
    pub ignore_gas: bool,
    pub sigma_inst: Option<f64>,
    /// `args.sigma_gas` (also read with `getattr(..., np.nan)`).
    pub sigma_gas: Option<f64>,
    pub plot: i64,
    pub verbose: Option<bool>,
    pub full_verbose: Option<bool>,
    pub n_narrow: Option<i64>,
    pub n_medium: Option<i64>,
    pub n_broad: Option<i64>,
    pub n_iter: Option<i64>,
    pub peak_threshold: Option<f64>,
    pub n_cut_peaks: Option<f64>,
    pub velocity_tolerance: Option<f64>,
    pub sn_cut: Option<f64>,
    pub line_group_window_n_sigma: Option<f64>,
    pub best_degenerate_n_sigma: Option<f64>,
    /// The attributes read by `_weighted_continuum_mask` / `_residual_continuum` (smooth_method, n_medium, ...).
    pub resid: ResidArgs,
    pub argv0: String,
}

impl RssFitArgs {
    /// `dap_core._stellar_sigma_settings(args)`: the sigma* search (start, step, min, max) of the stars.
    /// `stellar_sigma` unset or null keeps `sigma`, whose maximum also limits the gas widths. A set value
    /// must give four finite numbers with step >= 0 and 0 <= min <= start <= max (Python `ValueError`).
    pub fn stellar_sigma_settings(&self) -> Result<[Option<PyNum>; 4], String> {
        stellar_sigma_from(&self.sigma, self.stellar_sigma.as_ref())
    }
}

/// `_stellar_sigma_settings` on an explicit `sigma` and `stellar_sigma` (None: unset).
pub fn stellar_sigma_from(sigma: &[Option<PyNum>; 4], stellar_sigma: Option<&crate::pyyaml_dump::PyVal>)
                          -> Result<[Option<PyNum>; 4], String> {
    match crate::local_runner::stellar_sigma_values(stellar_sigma)? {
        None => Ok(*sigma),
        Some(v) => Ok([Some(PyNum::Float(v[0])), Some(PyNum::Float(v[1])), Some(PyNum::Float(v[2])), Some(PyNum::Float(v[3]))]),
    }
}

/// The emission-line catalogue and clusters: (ids as `str(id)`, float64 rest wavelengths).
#[derive(Clone, Debug)]
pub struct LineList { pub ids: Vec<String>, pub wl: Vec<f64>, pub blended: Option<Vec<bool>> }

/// `fit_individual_rss_spectrum` keyword arguments.
#[derive(Clone, Debug)]
pub struct RssFitOpts {
    pub eline_spec: Option<Vec<f64>>,
    pub z_guess: Option<f64>,
    pub dap_fwhm: f64,
    pub plot: bool,
    pub sps_master: bool,
    pub list_abs_lines: Vec<f64>,
    pub adopt_st_z: bool,
    pub sn_cut_st_z: f64,
    pub bad_pixel_mask: Option<Vec<bool>>,
}

impl Default for RssFitOpts {
    fn default() -> Self {
        Self { eline_spec: None, z_guess: None, dap_fwhm: 1.0, plot: false, sps_master: false,
               list_abs_lines: vec![3968.469, 3933.663], adopt_st_z: true, sn_cut_st_z: 10.0, bad_pixel_mask: None }
    }
}

/// How the call ended: a Python exception (`"Class: message"`) or a refusal.
#[derive(Clone, Debug, PartialEq)]
pub enum RssFitError { Py(String), Unsupported(String) }

fn py(m: impl Into<String>) -> RssFitError { RssFitError::Py(m.into()) }

fn synth(e: SynthError) -> RssFitError {
    match e {
        SynthError::Unsupported(m) => RssFitError::Unsupported(m),
        other => py(format!("{other:?}")),
    }
}

fn system(e: SystemError) -> RssFitError {
    match e {
        SystemError::Value(m) => py(format!("ValueError: {m}")),
        other => py(format!("{other:?}")),
    }
}

fn pmc(e: PmcError) -> RssFitError {
    match e {
        PmcError::Value(m) => py(format!("ValueError: {m}")),
        PmcError::Overflow(m) => py(format!("OverflowError: {m}")),
        PmcError::Key(m) => py(format!("KeyError: {m}")),
        PmcError::Unsupported(m) => RssFitError::Unsupported(m),
        PmcError::Fit3d(m) => py(format!("Fit3d {m}")),
        other => py(format!("{other:?}")),
    }
}

fn fe(e: FluxElinesError) -> RssFitError {
    match e {
        FluxElinesError::Value(m) => py(format!("ValueError: {m}")),
        FluxElinesError::LinAlg(m) => py(format!("LinAlgError: {m}")),
        FluxElinesError::Unsupported(m) => RssFitError::Unsupported(m),
    }
}

/// `dap_core._close_fit_diagnostic_figure(result)`. There are no pyplot figures in the port: the plotting paths are
/// refused, so `result.get('figure')` is always None and nothing is closed.
pub fn close_fit_diagnostic_figure<T>(_result: Option<&T>) {}

fn final_mean(e: &ElinesFit) -> (&Vec<Vec<f64>>, &Vec<Vec<f64>>) {
    match e {
        ElinesFit::Rnd(x) => (&x.final_fit_params_mean, &x.final_fit_params_std),
        ElinesFit::Lm(x) => (&x.final_fit_params_mean, &x.final_fit_params_std),
    }
}

/// `np.median` of a float64 array (NaN for an empty array, with NumPy's RuntimeWarning on stderr).
fn median_or_nan(v: &[f64]) -> f64 { if v.is_empty() { f64::NAN } else { np_median(v) } }

/// `fit_individual_rss_spectrum(wl, flux, eflux, lsf, tab_PT, i_fib, tab_el, el_clusters, hdr_flux, args_copy, ...)`.
/// - `n_pt` is `len(tab_PT)` and `pt_has_id` says whether `'id'` is among its columns.
/// - `hdr_crval1` / `hdr_cdelt1` are `hdr_flux['CRVAL1']` / `['CDELT1']`, None when the key is missing.
/// - `run_seed` is the `run_random_seed` context value (base, count). `flux_elines_RSS_EW_cl` consumes one seed from
///   it through `resolve_random_seed(None)`.
/// - Always returns an error: the reference TypeError at `output_fits_hdu`, or an earlier exception or refusal.
#[allow(clippy::too_many_arguments)]
pub fn fit_individual_rss_spectrum(rng: &mut LegacyRandomState, wl: &[f64], flux: &[f64], eflux: &[f64], lsf: &[f64],
                                   n_pt: usize, pt_has_id: bool, i_fib: i64, tab_el: &LineList, el_clusters: &[LineList],
                                   hdr_crval1: Option<f64>, hdr_cdelt1: Option<f64>, args_copy: &RssFitArgs,
                                   o: &RssFitOpts, run_seed: &mut Option<(u64, u64)>) -> RssFitError {
    let mut args = args_copy.clone(); // copy = deepcopy in dap_core
    match run(rng, wl, flux, eflux, lsf, n_pt, pt_has_id, i_fib, tab_el, el_clusters, hdr_crval1, hdr_cdelt1, &mut args, o, run_seed) {
        Ok(()) => py("TypeError: StPopSynt.output_fits_hdu() got an unexpected keyword argument 'gas_models'"),
        Err(e) => e,
    }
}

#[allow(clippy::too_many_arguments)]
fn run(rng: &mut LegacyRandomState, wl: &[f64], flux: &[f64], eflux: &[f64], lsf: &[f64], n_pt: usize, pt_has_id: bool,
       i_fib: i64, tab_el: &LineList, el_clusters: &[LineList], hdr_crval1: Option<f64>, hdr_cdelt1: Option<f64>,
       args: &mut RssFitArgs, o: &RssFitOpts, run_seed: &mut Option<(u64, u64)>) -> Result<(), RssFitError> {
    let n = wl.len();
    if [flux.len(), eflux.len(), lsf.len()].iter().any(|&m| m != n) {
        return Err(py("ValueError: wl, flux, eflux, and lsf must be 1D arrays of equal length"));
    }
    if !(0 <= i_fib && (i_fib as usize) < n_pt) {
        return Err(py(format!("IndexError: i_fib={i_fib} is outside tab_PT (n={n_pt})")));
    }
    if !pt_has_id {
        return Err(py("KeyError: \"tab_PT must contain an 'id' column\""));
    }
    let r0 = args.redshift.first().copied().ok_or_else(|| py("IndexError: list index out of range"))?;
    let rs = |k: usize, a: &RssFitArgs| a.redshift.get(k).copied().ok_or_else(|| py("IndexError: list index out of range"));
    let mut z = match o.z_guess { None => r0.f(), Some(v) => v };
    let mut z_fit_min = z + (rs(2, args)?.f() - rs(0, args)?.f());
    let mut z_fit_max = z + (rs(3, args)?.f() - rs(0, args)?.f());
    let verbose = args.verbose.unwrap_or(false);
    if verbose { return Err(RssFitError::Unsupported("fit_individual_rss_spectrum verbose=True".into())); }
    if o.plot || args.plot != 0 { return Err(RssFitError::Unsupported("fit_individual_rss_spectrum plot (matplotlib)".into())); }
    if o.sps_master { return Err(RssFitError::Unsupported("fit_individual_rss_spectrum SPS_master".into())); }

    let eline_spec = match &o.eline_spec {
        None => crate::decompose::decompose_spectrum(wl, flux, args.n_narrow.unwrap_or(3) as f64, args.n_medium.unwrap_or(5) as f64,
                                                     args.n_broad.unwrap_or(21) as f64, args.n_iter.unwrap_or(5))
            .map_err(py)?.eline_only,
        Some(e) => {
            if e.len() != n { return Err(py("ValueError: eline_spec and wl must have equal shapes")); }
            e.clone()
        }
    };
    let mut plog = Vec::new();
    let initial = crate::elines::process_elines_spec(wl, flux, eflux, &eline_spec, lsf, &tab_el.wl, z,
                                                     args.peak_threshold.unwrap_or(1.0), args.n_cut_peaks.unwrap_or(2.0),
                                                     args.n_medium.unwrap_or(5), args.velocity_tolerance.unwrap_or(100.0),
                                                     verbose, None, true, &mut plog);
    for l in &plog { println!("{l}"); }
    let initial = initial.map_err(py)?;
    let spec_stellar = initial.stellar_spectrum.clone();
    let stellar_emission_mask = initial.stellar_line_mask.clone();
    let bad = o.bad_pixel_mask.as_deref();

    let abs_opts = SystemOpts {
        redshift: z, fit_padding: 30.0, velocity_range: 1.5 * args.velocity_tolerance.unwrap_or(50.0), sigma_guess: 1.2,
        sigma_bounds: (0.5, 2.5), error_scale: 1.0, tie_kinematics: true, add_background: true, bg_order: 1,
        run_mode: "BOTH".into(), ..SystemOpts::default()
    };
    let out_abs = match fit_emission_line_system(wl, &spec_stellar, eflux, &o.list_abs_lines, &abs_opts, bad, rng) {
        Ok(r) => Some(r),
        Err(SystemError::Insufficient(m)) => { println!("# No measurable stellar absorption-line fit: {m}"); None }
        Err(e) => return Err(system(e)),
    };
    if let Some(r) = &out_abs {
        args.redshift[0] = PyNum::Float(z);
        close_fit_diagnostic_figure(Some(r));
        let (mean, _std) = final_mean(&r.fit);
        let row0 = mean.first().ok_or_else(|| py("IndexError: index 0 is out of bounds for axis 0 with size 0"))?;
        let vel_map_st = *row0.get(3).ok_or_else(|| py("IndexError: index 3 is out of bounds"))?;
        let z_st = vel_map_st / C_KMS;
        println!("# Velocity derived from abs. lines: {}", py_repr_f64(vel_map_st));
        println!("# Redshift derived from abs. lines: {}", py_repr_f64(z_st));
        // np.min / np.max of the list
        let l = &o.list_abs_lines;
        if l.is_empty() { return Err(py("ValueError: zero-size array to reduction operation minimum which has no identity")); }
        let lmin = l[1..].iter().fold(l[0], |m, &b| if m.is_nan() || b.is_nan() { f64::NAN } else if b < m { b } else { m });
        let lmax = l[1..].iter().fold(l[0], |m, &b| if m.is_nan() || b.is_nan() { f64::NAN } else if b > m { b } else { m });
        let w_min_st_sn = lmin * (1.0 + z_st) - 20.0;
        let w_max_st_sn = lmax * (1.0 + z_st) + 20.0;
        let ratio: Vec<f64> = (0..n).filter(|&i| wl[i] > w_min_st_sn && wl[i] < w_max_st_sn).map(|i| spec_stellar[i] / eflux[i]).collect();
        let sn_obs = median_or_nan(&ratio);
        println!("# S/N in the region of the absorption lines: {}", py_repr_f64(sn_obs));
        if (sn_obs > o.sn_cut_st_z) & o.adopt_st_z {
            println!("# Adopting the redshift derived from the absorption lines: {}", py_repr_f64(z_st));
            z = z_st;
            args.redshift[0] = PyNum::Float(z_st);
            z_fit_min = z - 15.0 / C_KMS;
            z_fit_max = z + 15.0 / C_KMS;
            args.redshift[1] = PyNum::Float(1.0 / C_KMS);
        }
    }

    let mut a = RspSingleArgs::new(args.rsp_file.clone(), args.config_file.clone(), "NOT_USED");
    a.ssp_nl_fit_file = args.rsp_nl_file.clone();
    a.lvmdap_dir = args.lvmdap_dir.clone();
    a.w_min = args.w_range.0; a.w_max = args.w_range.1;
    a.nl_w_min = args.w_range_nl.0; a.nl_w_max = args.w_range_nl.1;
    a.mask_list = args.mask_file.clone().map(MaskList::File);
    a.min = args.flux_scale.0; a.max = args.flux_scale.1;
    a.elines_mask_file = args.emission_lines_file.clone();
    a.fit_gas = !args.ignore_gas;
    a.redshift_set = [Some(PyNum::Float(z)), Some(rs(1, args)?), Some(PyNum::Float(z_fit_min)), Some(PyNum::Float(z_fit_max))];
    // 2.1.6 c5c79ca: the stellar sigma* search is `stellar_sigma` when set (`_stellar_sigma_settings`)
    a.sigma_set = args.stellar_sigma_settings().map_err(py)?;
    a.av_set = args.av;
    a.sigma_inst = args.sigma_inst;
    a.plot = Some(o.plot as i64);
    a.sn_cut = args.sn_cut.unwrap_or(3.0);
    a.verbose = verbose as i64;
    a.full_verbose = args.full_verbose.unwrap_or(false) as i64;
    a.argv0 = args.argv0.clone();
    let mut sps = auto_rsp_elines_rnd(rng, wl, &spec_stellar, eflux, &a).map_err(synth)?;

    let (model_uncorr, sel_wl) = {
        let s = sps.spectra.as_ref().ok_or_else(|| py("AttributeError: 'StellarSynthesis' object has no attribute 'spectra'"))?;
        if s.model_ssp_min_uncorr.len() != n { return Err(py("KeyError: 'model_ssp_min_uncorr'")); }
        (s.model_ssp_min_uncorr.clone(), if s.sel_wl.len() == n { Some(s.sel_wl.clone()) } else { None })
    };
    let spline_mask = weighted_continuum_mask(&args.resid, wl, flux, &stellar_emission_mask, bad, sel_wl.as_deref()).map_err(py)?;
    let diff: Vec<f64> = (0..n).map(|i| spec_stellar[i] - model_uncorr[i]).collect();
    let legacy = Legacy { method: "legendre".into(), degree: 11, spline_k: 3, spline_s: 0.0, min_points_bin: 3 };
    let (res_smooth, _smooth_scale, _smooth_nclip) =
        residual_continuum(&args.resid, wl, &diff, &stellar_emission_mask, eflux, 11.0, spline_mask.as_deref(), true, &legacy).map_err(py)?;
    let stellar_model: Vec<f64> = (0..n).map(|i| model_uncorr[i] + res_smooth[i]).collect();
    {
        let s = sps.spectra.as_mut().unwrap();
        s.orig_flux = flux.to_vec();
        s.orig_flux_ratio = flux.to_vec();
        s.model_ssp_min = stellar_model.clone();
        s.res_ssp = (0..n).map(|i| flux[i] - stellar_model[i]).collect();
        s.res_ssp_no_corr = (0..n).map(|i| flux[i] - model_uncorr[i]).collect();
    }
    let gas_spec: Vec<f64> = (0..n).map(|i| flux[i] - stellar_model[i]).collect();

    // tab_PM = Table({'id_fib': [i_fib]}); tab_PM['id'] = [pt_id] (the id is not read again before the TypeError)
    let mut tab_pm = MTable { len: 1, cols: vec![] };
    tab_pm.set_column("id_fib", MData::I64(vec![i_fib]));
    let clusters: Vec<(Vec<String>, Vec<f64>)> = el_clusters.iter().map(|c| (c.ids.clone(), c.wl.clone())).collect();
    let sigma3 = args.sigma[3].ok_or_else(|| py("TypeError: float() argument must be a string or a real number, not 'NoneType'"))?.f();
    let pm_args = PmClusterArgs {
        sigma3, sigma_gas: args.sigma_gas.unwrap_or(f64::NAN), engine: "fit3d".into(), recovery: RecoveryArg::Bool(false),
        velocity_tolerance: args.velocity_tolerance.unwrap_or(30.0),
        line_group_window_n_sigma: args.line_group_window_n_sigma.unwrap_or(3.0),
        best_degenerate_n_sigma: args.best_degenerate_n_sigma.unwrap_or(2.0), ..PmClusterArgs::default()
    };
    let mut log = Vec::new();
    let r = fit_rss_pm_clusters_log(wl, &gas_spec, eflux, lsf, &stellar_model, &clusters, &mut tab_pm, z, &pm_args, Some(1.0),
                                    false, None, bad, None, false, rng, i_fib, &mut log);
    for l in &log { print!("{l}"); }
    r.map_err(pmc)?;

    let pm_names: Vec<String> = tab_pm.cols.iter().map(|c| c.name.clone()).collect();
    let pm_cols: Vec<Vec<f64>> = tab_pm.cols.iter().map(|c| match &c.data { MData::F64(v) => v.clone(), _ => vec![] }).collect();
    let raw_model_elines = crate::dap_tables::create_elines_model_pm(wl, &pm_names, &pm_cols, 1, o.dap_fwhm, verbose)
        .map_err(synth)?.swap_remove(0);
    {
        let s = sps.spectra.as_mut().unwrap();
        s.orig_flux = flux.to_vec();
        s.orig_flux_ratio = flux.to_vec();
        s.model_joint = (0..n).map(|i| s.model_ssp_min[i] + raw_model_elines[i]).collect();
        s.res_joint = (0..n).map(|i| s.orig_flux[i] - s.model_joint[i]).collect();
        s.raw_model_elines = raw_model_elines;
    }
    crate::dap_tables::create_rsp_table(i_fib, &sps, None).map_err(synth)?;
    crate::dap_tables::create_coeffs_table(i_fib, &sps).map_err(synth)?;
    crate::dap_tables::create_elines_table(i_fib, &sps).map_err(synth)?;

    let crval = hdr_crval1.ok_or_else(|| py("KeyError: \"Keyword 'CRVAL1' not found.\""))?;
    let cdelt = hdr_cdelt1.ok_or_else(|| py("KeyError: \"Keyword 'CDELT1' not found.\""))?;
    // rng = np.random.default_rng(resolve_random_seed(random_state=None)) inside flux_elines_RSS_EW_tab
    let seed = match run_seed {
        None => None,
        Some((base, count)) => { let s = (*base + *count) % (1u64 << 32); *count += 1; Some(s) }
    };
    let to = TabOpts { random_state: seed, ..TabOpts::default() };
    let (fe_data, meta) = flux_elines_rss_ew_cl(&gas_spec, 1, n, crval, cdelt, 5.0, &tab_el.wl, &tab_el.ids, tab_el.blended.as_deref(),
                                                &[z * 299792.458], &[0.8], Some(eflux), Some(&stellar_model), None, None,
                                                o.plot as i64, &to).map_err(fe)?;
    let nrow = fe_data.len();
    let cards = match meta { NpMetadata::Cards(c) => c, NpMetadata::Names(_) => return Err(RssFitError::Unsupported("direct names".into())) };
    let card = |k: &str| cards.iter().rev().find(|c| c.0 == k).map(|c| c.1.clone());
    let mut fe_names = Vec::with_capacity(nrow);
    for k in 0..nrow {
        let nm = card(&format!("NAME{k}")).ok_or_else(|| py(format!("KeyError: \"Keyword 'NAME{k}' not found.\"")))?;
        let wv = card(&format!("WAVE{k}")).ok_or_else(|| py(format!("KeyError: \"Keyword 'WAVE{k}' not found.\"")))?;
        fe_names.push(format!("{nm}_{wv}").replace(' ', "_"));
    }
    let mut seen = std::collections::HashSet::new();
    if fe_names.iter().any(|c| !seen.insert(c.clone())) {
        return Err(py("ValueError: Duplicate column names"));
    }
    if seen.contains("id_fib") {
        return Err(py("ValueError: Duplicate column names"));
    }
    let mut names = vec!["id_fib".to_string()];
    names.extend(fe_names);
    let mut cols: Vec<Vec<f64>> = vec![vec![]];
    cols.extend(fe_data.iter().map(|&v| vec![v]));
    crate::dap_tables::create_elines_model_el(wl, &names, &cols, 1, o.dap_fwhm, verbose).map_err(synth)?;
    Ok(())
}

#[cfg(test)]
mod stellar_sigma_tests {
    use super::*;
    use crate::pyyaml_dump::PyVal;

    // Python tests/test_stellar_ccf.py::test_stellar_sigma_is_for_the_stars_only (the validation part)
    #[test]
    fn stellar_sigma_is_for_the_stars_only() {
        let sigma = [Some(PyNum::Int(1)), Some(PyNum::Int(5)), Some(PyNum::Float(0.1)), Some(PyNum::Int(30))];
        let set = PyVal::List(vec![PyVal::Int(40), PyVal::Int(10), PyVal::Float(0.1), PyVal::Int(250)]);
        let got = stellar_sigma_from(&sigma, Some(&set)).unwrap();
        assert_eq!(got.map(|v| v.unwrap().f()), [40.0, 10.0, 0.1, 250.0]);
        assert_eq!(stellar_sigma_from(&sigma, None).unwrap(), sigma);
        assert_eq!(stellar_sigma_from(&sigma, Some(&PyVal::None)).unwrap(), sigma);
        let wrong = [
            PyVal::List(vec![PyVal::Int(40), PyVal::Int(10), PyVal::Float(0.1)]),
            PyVal::List(vec![PyVal::Int(1), PyVal::Int(5), PyVal::Int(10), PyVal::Int(30)]),
            PyVal::Str("abcd".into()),
            PyVal::Int(250),
            PyVal::List(vec![PyVal::Int(40), PyVal::Int(-1), PyVal::Float(0.1), PyVal::Int(250)]),
            PyVal::List(vec![PyVal::Int(40), PyVal::Int(10), PyVal::Float(0.1), PyVal::Float(f64::INFINITY)]),
        ];
        for w in &wrong {
            assert!(stellar_sigma_from(&sigma, Some(w)).unwrap_err().starts_with("ValueError: stellar_sigma needs"), "{w:?}");
        }
        // Python iterates a string by character: "3214" is [3, 2, 1, 4]
        let quirk = stellar_sigma_from(&sigma, Some(&PyVal::Str("3214".into()))).unwrap();
        assert_eq!(quirk.map(|v| v.unwrap().f()), [3.0, 2.0, 1.0, 4.0]);
    }
}
