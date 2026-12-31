//! `lvmdap.modelling.synthesis.StellarSynthesis` (subclass of pyFIT3D `StPopSynt`): construction and the
//! fitting stages used by `auto_rsp_elines_single_main`. Ported method by method; state mirrors the Python
//! attributes so that each stage can be replayed against the reference.
use crate::auto_ssp::ConfigAutoSsp;
use crate::dap_misc::{print_verbose, Verbose};
use crate::fit3d_gas::pdl_stats;
use crate::gas_output::PyNum;
use crate::npcompat::{np_median, np_sum, py_repr_f64};
use crate::pyio::{loadtxt, sel_waves, Table};
use crate::ssp::{fit_wls_invmat_default, ModelsError, StellarModels};
use crate::decompose::median_fit_spectrum_spline;
use crate::fit3d_gas::calc_chi_sq;
use crate::pyfit3d_stats::smooth_ratio;
use crate::rng::LegacyRandomState;
use std::path::{Path, PathBuf};

pub const C: f64 = 299792.458;
const MASK_ELINES_WINDOW: f64 = 4.0; // __mask_elines_window__

#[derive(Debug)]
pub enum SynthError { Io(String), Value(String), Type(String), Index(String), Models(String), Wls(String), Unsupported(String), Name(String) }

fn pv(text: &str, v: i64) { let _ = print_verbose(text, Verbose::Int(v), 1, "\n"); }

/// `trim_waves(wave, wave_range)` with Python `None` bounds: `[None, None]` (equal) selects everything,
/// a single `None` raises TypeError on the comparison.
pub fn trim_opt(wave: &[f64], r: (Option<f64>, Option<f64>)) -> Result<Vec<bool>, SynthError> {
    match r {
        (None, None) => Ok(vec![true; wave.len()]),
        (Some(a), Some(b)) => Ok(if a == b { vec![true; wave.len()] } else { wave.iter().map(|&w| w >= a && w <= b).collect() }),
        _ => Err(SynthError::Type("TypeError: '>=' not supported between instances of 'float' and 'NoneType'".into())),
    }
}

/// `f'{x:.Nf}'` of a Python/NumPy number.
fn fmt_f(x: PyNum, p: usize) -> String { crate::npcompat::py_format_f(x.f(), p) }
/// `f'{x}'` / `str(x)`.
fn fmt_s(x: PyNum) -> String { match x { PyNum::Int(i) => i.to_string(), PyNum::Float(v) => py_repr_f64(v) } }

/// Mask list argument: a NumPy array (already a table) or a file name.
#[derive(Clone, Debug)]
pub enum MaskList { Array(Table), File(PathBuf) }

/// The `spectra` dictionary.
#[derive(Clone, Debug, Default)]
pub struct Spectra {
    pub orig_wave: Vec<f64>, pub orig_flux: Vec<f64>, pub orig_sigma_flux: Vec<f64>,
    pub sel_wl: Vec<bool>, pub sel_nl_wl: Vec<bool>, pub sel_av: Vec<bool>, pub sel_wl_range: Vec<bool>,
    pub sel_nl_wl_range: Vec<bool>, pub sel_wl_masks: Vec<bool>, pub sel_wl_emasks: Vec<bool>,
    pub raw_wave: Vec<f64>, pub raw_flux: Vec<f64>, pub raw_sigma_flux: Vec<f64>,
    pub msk_wave: Vec<f64>, pub msk_flux: Vec<f64>, pub msk_sigma_flux: Vec<f64>,
    // ssp_init / calc_SN_norm_window
    pub orig_flux_ratio: Vec<f64>, pub sel_norm_window: Vec<bool>, pub model_ssp_min: Vec<f64>,
    pub model_ssp_min_uncorr: Vec<f64>, pub res_ssp_no_corr: Vec<f64>, pub model_joint: Vec<f64>,
    pub res_joint: Vec<f64>, pub res_ssp: Vec<f64>, pub raw_flux_no_gas: Vec<f64>,
    pub raw_model_elines: Vec<f64>,
    /// `model_min` (set by `rsp_single_fit`).
    pub model_min: Vec<f64>,
    /// `res_joint_no_corr` and `gas_model_NP`, set by `dap_core.fit_individual_rss_spectrum_or_adopt_result`
    /// (None: the key is absent).
    pub res_joint_no_corr: Vec<f64>,
    pub gas_model_np: Option<Vec<f64>>,
}

/// Constructor arguments of `StellarSynthesis` (Python keyword defaults in `Default`).
#[derive(Clone, Debug)]
pub struct SynthArgs {
    pub ssp_file: PathBuf,
    pub out_file: String,
    pub ssp_nl_fit_file: Option<PathBuf>,
    pub sigma_inst: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub w_min: Option<f64>,
    pub w_max: Option<f64>,
    pub nl_w_min: Option<f64>,
    pub nl_w_max: Option<f64>,
    pub elines_mask_file: Option<PathBuf>,
    pub mask_list: Option<MaskList>,
    pub r_v: Option<f64>,
    pub extlaw: Option<String>,
    pub ratio_master: Option<Vec<f64>>,
    /// The flux and error are 0-d NumPy scalars: what the pyFIT3D RSS driver passes when iterating a 1-D spectrum.
    /// `_create_spectra_dict` then raises IndexError at `raw_eflux[sel_wl]`, after the greeting.
    pub scalar_flux: bool,
    pub fit_gas: bool,
    pub verbose: i64,
    pub full_verbose: i64,
    pub plot: Option<i64>,
    pub guided_errors: Option<[f64; 3]>,
    /// `sys.argv[0]` for the reference messages.
    pub argv0: String,
}

impl SynthArgs {
    pub fn new(ssp_file: PathBuf, out_file: &str) -> Self {
        Self { ssp_file, out_file: out_file.into(), ssp_nl_fit_file: None, sigma_inst: None, min: None, max: None, w_min: None,
               w_max: None, nl_w_min: None, nl_w_max: None, elines_mask_file: None, mask_list: None, r_v: Some(3.1),
               extlaw: Some("CCM".into()), ratio_master: None, scalar_flux: false, fit_gas: true, verbose: 0, full_verbose: 0, plot: None, guided_errors: None,
               argv0: String::new() }
    }
}

/// Attributes `auto_rsp_elines_single_main` assigns on the instance (`SPS.wavelength = wavelength`, ...).
#[derive(Clone, Debug, Default)]
pub struct DriverIn { pub wavelength: Vec<f64>, pub flux: Vec<f64>, pub eflux: Vec<f64>, pub min: Option<f64>, pub max: Option<f64> }

/// Attributes the driver adds to the configuration object (`getattr` defaults when unset).
#[derive(Clone, Debug, Default)]
pub struct CfExtra {
    pub redshift_set: Option<[Option<PyNum>; 4]>,
    pub sigma_set: Option<[Option<PyNum>; 4]>,
    pub av_set: Option<[Option<PyNum>; 4]>,
    pub strict_redshift_bounds: bool,
    pub strict_sigma_bounds: bool,
    pub nl_ratio_smooth_dw: Option<f64>,
}

/// Attributes set by `ssp_init`, `_calc_coeffs_MC`, `StellarSynthesis._MC_averages` and `resume_results`.
#[derive(Clone, Debug, Default)]
pub struct McState {
    pub coeffs_input_mc: Vec<f64>, pub coeffs_input_mc_rms: Vec<f64>, pub coeffs_ssp_mc: Vec<f64>, pub coeffs_ssp_mc_rms: Vec<f64>,
    pub orig_best_coeffs: Vec<f64>, pub coeffs_norm: Vec<f64>, pub min_coeffs_norm: Vec<f64>, pub final_av: Vec<f64>,
    /// `mass_to_light` (int 0 from ssp_init, int 1 when the dot product is 0).
    pub mass_to_light: PyNum,
    pub teff_min: f64, pub logg_min: f64, pub meta_min: f64, pub alph_min: f64,
    pub teff_min_mass: f64, pub logg_min_mass: f64, pub meta_min_mass: f64, pub alph_min_mass: f64,
    pub e_teff_min: f64, pub e_logg_min: f64, pub e_meta_min: f64, pub e_alph_min: f64,
    pub e_teff_min_mass: f64, pub e_logg_min_mass: f64, pub e_meta_min_mass: f64, pub e_alph_min_mass: f64,
    /// `AV_min`, `e_AV_min`, `AV_min_mass`, `e_AV_min_mass` (int 0 from ssp_init until `_MC_averages`).
    pub av_min: PyNum, pub e_av_min: PyNum, pub av_min_mass: PyNum, pub e_av_min_mass: PyNum,
    /// `rms`, `med_flux` (int 0 from ssp_init until `resume_results`).
    pub rms: PyNum, pub med_flux: PyNum,
    /// `output_results` of `resume_results`: chi_joint, age_min (0), e_age_min (0), met_min (0), e_met_min (0), AV_min, e_AV_min,
    /// redshift, e_redshift, sigma, e_sigma, FLUX, redshift, med_flux, rms, age_min_mass (0), e_age_min_mass (0),
    /// met_min_mass (0), e_met_min_mass (0), systemic_velocity, lml, lmass.
    pub output_results: Vec<Option<PyNum>>,
    /// `_MC_averages` has run (the TEFF/LOGG/META/ALPHAM moments exist only then).
    pub averaged: bool,
}

/// Values `auto_rsp_elines_single_main` assigns on the instance before refitting the spectra dictionary.
#[derive(Clone, Debug, Default)]
pub struct DriverAttrs {
    pub sigma_inst: Option<f64>,
    pub w_min: Option<f64>, pub w_max: Option<f64>, pub nl_w_min: Option<f64>, pub nl_w_max: Option<f64>,
    pub r_v: Option<f64>, pub extlaw: Option<String>,
    pub min: Option<f64>, pub max: Option<f64>,
    pub fit_gas: bool,
    pub guided_errors: Option<[f64; 3]>,
    pub plot: Option<i64>,
    pub verbose: i64,
}

/// Which template library a stage uses (`self.models` / `self.models_nl_fit`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lib { Models, NlFit }

#[derive(Clone, Debug)]
pub struct StellarSynthesis {
    pub config: ConfigAutoSsp,
    pub fit_gas: bool,
    pub verbose: i64,
    pub full_verbose: i64,
    /// `R_V` / `extlaw`: the driver may reset them to None (then `spec_apply_dust` applies its defaults).
    pub r_v: Option<f64>,
    pub extlaw: Option<String>,
    pub n_loops_nl_fit: i64,
    pub sigma_inst: Option<f64>,
    /// `sigma_mean` (an int when set to 1 by `_subtract_continuum` or copied from an int `best_sigma`).
    pub sigma_mean: Option<PyNum>,
    pub filename: PathBuf,
    pub filename_nl_fit: PathBuf,
    pub out_file: String,
    /// `plot` (None after the driver assigns `plot=None`; `self.plot > 0` then raises TypeError).
    pub plot: Option<i64>,
    pub argv0: String,
    /// Attributes assigned by `auto_rsp_elines_single_main` after construction.
    pub drv: Option<DriverIn>,
    pub guided_errors: Option<[f64; 3]>,
    pub cfx: CfExtra,
    // _load_masks
    pub w_min: Option<f64>, pub w_max: Option<f64>, pub nl_w_min: Option<f64>, pub nl_w_max: Option<f64>,
    pub wl_range: (f64, f64), pub nl_wl_range: (Option<f64>, Option<f64>),
    pub elines_mask_file: Option<PathBuf>,
    pub e_masks: Option<Vec<[f64; 2]>>,
    pub e_w: Option<Vec<f64>>,
    pub masks: Option<Table>,
    pub comp_masks: Option<Vec<Vec<f64>>>,
    // _create_spectra_dict
    pub spectra: Option<Spectra>,
    /// `self.output_spectra_list`: built by `ssp_init` from the arrays it resets and rebuilt by `resume_results`. Python
    /// keeps the array objects, and later code rebinds (never mutates) them, so between rebuilds the list holds the
    /// values of its last build (e.g. below the cut without verbose: the `ssp_init` arrays). Empty before `ssp_init`.
    pub output_spectra_list: Vec<Vec<f64>>,
    pub valid_flux: i64,
    pub ratio_master: Vec<f64>,
    pub min_flux: f64, pub max_flux: f64, pub median_flux: f64,
    // models
    pub models: StellarModels,
    pub models_nl_fit: StellarModels,
    // _multi_AV
    pub av_arr: Vec<f64>, pub ini_av_arr: Vec<f64>, pub delta_av_arr: Vec<f64>, pub ini_delta_av_arr: Vec<f64>,
    // _fitting_init
    pub best_chi_sq_nl_fit: f64,
    pub best_coeffs_nl_fit: Vec<f64>,
    pub coeffs_ssp_chain: Vec<Vec<f64>>, pub chi_sq_ssp_chain: Vec<f64>,
    pub best_coeffs_ssp: Vec<f64>, pub best_chi_sq_ssp: f64, pub n_loops_ssp: i64,
    pub redshift_chain: Vec<PyNum>, pub coeffs_redshift_chain: Vec<Vec<f64>>, pub chi_sq_redshift_chain: Vec<f64>,
    pub best_coeffs_redshift: Vec<f64>, pub best_chi_sq_redshift: f64, pub best_redshift: PyNum,
    pub n_loops_redshift: i64, pub e_redshift: Option<PyNum>,
    pub sigma_chain: Vec<PyNum>, pub coeffs_sigma_chain: Vec<Vec<f64>>, pub chi_sq_sigma_chain: Vec<f64>,
    pub best_coeffs_sigma: Vec<f64>, pub best_chi_sq_sigma: f64, pub best_sigma: PyNum,
    pub n_loops_sigma: i64, pub e_sigma: Option<PyNum>,
    pub av_chain: Vec<PyNum>, pub coeffs_av_chain: Vec<Vec<f64>>, pub chi_sq_av_chain: Vec<f64>,
    pub best_coeffs_av: Vec<f64>, pub best_chi_sq_av: f64, pub best_av: PyNum,
    pub n_loops_av: i64, pub e_av: Option<PyNum>,
    // ssp_init
    pub n_models_elines: i64,
    pub systemic_velocity: f64,
    pub sn_norm_window: PyNum,
    /// `_calc_coeffs_MC` / `_MC_averages` / `resume_results` results.
    pub mc: McState,
    /// `best_Av` / `e_Av` (lower-case v), set only by the below-cut driver branch.
    pub best_av_lc: Option<PyNum>, pub e_av_lc: Option<PyNum>,
    /// pyFIT3D `StPopSynt` (age/metallicity SSPModels) instead of the lvmdap RSP class: `self.models` as loaded by
    /// `SSPModels`, and the attributes its `_MC_averages` sets.
    pub fit3d_models: Option<crate::fit3d_ssp::Fit3dSspModels>,
    pub fit3d_mc: Option<crate::stpopsynt::McAverages>,
    /// `ssp_single_fit`: `self.output_table` and the spectra entries raw_flux_no_gas_norm_mean, raw_eflux_norm_mean,
    /// raw_flux_no_gas_norm_median and raw_eflux_norm_median.
    pub fit3d_output_table: Option<Vec<(PyNum, [f64; 4])>>,
    pub fit3d_norm: Option<[Vec<f64>; 4]>,
    /// `SPS.cut` set by the pyFIT3D `auto_ssp_elines_single_main`.
    pub fit3d_cut: Option<bool>,
    /// `config.systems[i]['EL']` (None after ssp_init).
    pub systems_el: Vec<Option<crate::fit_elines::ElinesFit>>,
    pub spec_id: Option<i64>,
}

fn key(cf: &ConfigAutoSsp, k: &str) -> Result<PyNum, SynthError> {
    cf.get(k).ok_or_else(|| SynthError::Value(format!("AttributeError: 'ConfigAutoSSP' object has no attribute '{k}'")))
}

/// The six base `output_spectra_list` entries from the current arrays (`ssp_init` / `resume_results`).
fn output_spectra_list(s: &Spectra) -> Vec<Vec<f64>> {
    let (ofr, ms, mj) = (&s.orig_flux_ratio, &s.model_ssp_min, &s.model_joint);
    let n = ofr.len();
    vec![ofr.clone(), ms.clone(), mj.clone(), s.res_ssp_no_corr.clone(), (0..n).map(|i| ofr[i] - mj[i]).collect(),
         (0..n).map(|i| ofr[i] - (mj[i] - ms[i])).collect()]
}

impl StellarSynthesis {
    /// `sps.spectra` as `memory_diagnostics.report(sps=...)` sees it: (key, ndarray) in the reference dict order.
    /// The base keys of `_create_spectra_dict` (with the `orig_eflux` / `raw_eflux` / `msk_eflux` aliases of the
    /// sigma arrays), then the keys the fit adds, present when the Rust field is set: `orig_flux_ratio` ..
    /// `raw_flux_no_gas`; the four `*_norm_mean` / `*_norm_median` arrays and `model_min`, written together by
    /// `rsp_single_fit`; `raw_model_elines`, `res_joint_no_corr` and `gas_model_NP`. None without spectra.
    pub fn mem_spectra(&self) -> Option<Vec<(&'static str, crate::memory_diagnostics::Obj<'static>)>> {
        use crate::memory_diagnostics::Obj;
        let s = self.spectra.as_ref()?;
        let f = |v: &Vec<f64>| Obj::array(&[v.len()], "float64");
        let b = |v: &Vec<bool>| Obj::array(&[v.len()], "bool");
        let mut out: Vec<(&'static str, Obj<'static>)> = vec![
            ("orig_wave", f(&s.orig_wave)), ("orig_flux", f(&s.orig_flux)), ("orig_sigma_flux", f(&s.orig_sigma_flux)),
            ("sel_wl", b(&s.sel_wl)), ("sel_nl_wl", b(&s.sel_nl_wl)), ("sel_AV", b(&s.sel_av)), ("sel_wl_range", b(&s.sel_wl_range)),
            ("sel_nl_wl_range", b(&s.sel_nl_wl_range)), ("sel_wl_masks", b(&s.sel_wl_masks)), ("sel_wl_emasks", b(&s.sel_wl_emasks)),
            ("raw_wave", f(&s.raw_wave)), ("raw_flux", f(&s.raw_flux)), ("raw_sigma_flux", f(&s.raw_sigma_flux)),
            ("msk_wave", f(&s.msk_wave)), ("msk_flux", f(&s.msk_flux)), ("msk_sigma_flux", f(&s.msk_sigma_flux)),
            ("orig_eflux", f(&s.orig_sigma_flux)), ("raw_eflux", f(&s.raw_sigma_flux)), ("msk_eflux", f(&s.msk_sigma_flux)),
        ];
        if !s.orig_flux_ratio.is_empty() { out.push(("orig_flux_ratio", f(&s.orig_flux_ratio))); }
        if !s.sel_norm_window.is_empty() { out.push(("sel_norm_window", b(&s.sel_norm_window))); }
        for (k, v) in [("model_ssp_min", &s.model_ssp_min), ("model_ssp_min_uncorr", &s.model_ssp_min_uncorr), ("res_ssp_no_corr", &s.res_ssp_no_corr),
                       ("model_joint", &s.model_joint), ("res_joint", &s.res_joint), ("res_ssp", &s.res_ssp), ("raw_flux_no_gas", &s.raw_flux_no_gas)] {
            if !v.is_empty() { out.push((k, f(v))); }
        }
        if !s.model_min.is_empty() {
            let n = s.raw_wave.len();
            for k in ["raw_flux_no_gas_norm_mean", "raw_eflux_norm_mean", "raw_flux_no_gas_norm_median", "raw_eflux_norm_median"] {
                out.push((k, Obj::array(&[n], "float64")));
            }
            out.push(("model_min", f(&s.model_min)));
        }
        if !s.raw_model_elines.is_empty() { out.push(("raw_model_elines", f(&s.raw_model_elines))); }
        if !s.res_joint_no_corr.is_empty() { out.push(("res_joint_no_corr", f(&s.res_joint_no_corr))); }
        if let Some(g) = &s.gas_model_np { out.push(("gas_model_NP", f(g))); }
        Some(out)
    }
}

impl StellarSynthesis {
    /// `StellarSynthesis(config, wavelength, flux, eflux, ssp_file, out_file, ...)`.
    pub fn new(config: ConfigAutoSsp, wavelength: &[f64], flux: &[f64], eflux: &[f64], a: &SynthArgs) -> Result<Self, SynthError> {
        Self::new_impl(config, wavelength, flux, eflux, a, false)
    }

    /// pyFIT3D `StPopSynt.__init__`: the lvmdap sequence, except that `_greet()` always runs and `_load_ssp_fits`
    /// reads both libraries with `SSPModels` (age/metallicity from the NAME cards, M/L from NORM).
    pub fn new_stpopsynt(config: ConfigAutoSsp, wavelength: &[f64], flux: &[f64], eflux: &[f64], a: &SynthArgs) -> Result<Self, SynthError> {
        Self::new_impl(config, wavelength, flux, eflux, a, true)
    }

    fn new_impl(config: ConfigAutoSsp, wavelength: &[f64], flux: &[f64], eflux: &[f64], a: &SynthArgs, pyfit3d: bool) -> Result<Self, SynthError> {
        if a.full_verbose != 0 {
            return Err(SynthError::Unsupported("full_verbose prints NumPy arrays; not ported".into()));
        }
        let filename_nl_fit = a.ssp_nl_fit_file.clone().unwrap_or_else(|| a.ssp_file.clone());
        let placeholder = |p: &Path| StellarModels::new(p).map_err(|e| SynthError::Models(format!("{e:?}")));
        // Python loads the models after the masks and the spectra; load errors are reported in that order below.
        let mut s = Self {
            config, fit_gas: a.fit_gas, verbose: a.verbose, full_verbose: a.full_verbose, r_v: Some(a.r_v.unwrap_or(3.1)),
            extlaw: Some(a.extlaw.clone().unwrap_or_else(|| "CCM".into())), n_loops_nl_fit: 0, sigma_inst: a.sigma_inst,
            sigma_mean: None, filename: a.ssp_file.clone(), filename_nl_fit: filename_nl_fit.clone(), out_file: a.out_file.clone(),
            plot: Some(a.plot.unwrap_or(0)), argv0: a.argv0.clone(), drv: None, guided_errors: a.guided_errors, cfx: CfExtra::default(),
            w_min: None, w_max: None, nl_w_min: None, nl_w_max: None, wl_range: (0.0, 0.0), nl_wl_range: (None, None),
            elines_mask_file: None, e_masks: None, e_w: None, masks: None, comp_masks: None, spectra: None, valid_flux: 0,
            ratio_master: vec![], min_flux: 0.0, max_flux: 0.0, median_flux: 0.0,
            models: StellarModels::empty(), models_nl_fit: StellarModels::empty(),
            av_arr: vec![], ini_av_arr: vec![], delta_av_arr: vec![], ini_delta_av_arr: vec![],
            best_chi_sq_nl_fit: 0.0, best_coeffs_nl_fit: vec![], coeffs_ssp_chain: vec![], chi_sq_ssp_chain: vec![],
            best_coeffs_ssp: vec![], best_chi_sq_ssp: 0.0, n_loops_ssp: 0, redshift_chain: vec![], coeffs_redshift_chain: vec![],
            chi_sq_redshift_chain: vec![], best_coeffs_redshift: vec![], best_chi_sq_redshift: 0.0, best_redshift: PyNum::Int(0),
            n_loops_redshift: 0, e_redshift: None, sigma_chain: vec![], coeffs_sigma_chain: vec![], chi_sq_sigma_chain: vec![],
            best_coeffs_sigma: vec![], best_chi_sq_sigma: 0.0, best_sigma: PyNum::Int(0), n_loops_sigma: 0, e_sigma: None,
            av_chain: vec![], coeffs_av_chain: vec![], chi_sq_av_chain: vec![], best_coeffs_av: vec![], best_chi_sq_av: 0.0,
            best_av: PyNum::Int(0), n_loops_av: 0, e_av: None, n_models_elines: 0, systemic_velocity: 0.0,
            sn_norm_window: PyNum::Int(0), output_spectra_list: vec![], systems_el: vec![], spec_id: None, mc: McState::default(), best_av_lc: None, e_av_lc: None,
            fit3d_models: None, fit3d_mc: None, fit3d_output_table: None, fit3d_norm: None, fit3d_cut: None,
        };
        s.load_masks(a.w_min, a.w_max, a.nl_w_min, a.nl_w_max, a.mask_list.clone(), a.elines_mask_file.clone())?;
        if pyfit3d || s.verbose != 0 { s.greet()?; }
        if a.scalar_flux {
            return Err(SynthError::Index("IndexError: too many indices for array: array is 0-dimensional, but 1 were indexed".into()));
        }
        s.create_spectra_dict(wavelength, flux, eflux, a.min, a.max, a.ratio_master.clone())?;
        if pyfit3d {
            let load = |p: &Path| crate::fit3d_ssp::Fit3dSspModels::new(p).map_err(|e| SynthError::Models(format!("{e:?}")));
            let m = load(&s.filename)?;
            s.models = crate::stpopsynt::stellar_models_from_ssp(&m);
            s.fit3d_models = Some(m);
            // `if self.filename_nl_fit:` (always a non-empty path here)
            s.models_nl_fit = crate::stpopsynt::stellar_models_from_ssp(&load(&filename_nl_fit)?);
        } else {
            s.models = placeholder(&s.filename)?;
            s.models_nl_fit = placeholder(&filename_nl_fit)?;
        }
        s.multi_av()?;
        s.fitting_init()?;
        s.ssp_init()?;
        Ok(s)
    }

    fn lib(&mut self, l: Lib) -> &mut StellarModels { match l { Lib::Models => &mut self.models, Lib::NlFit => &mut self.models_nl_fit } }

    /// `_load_masks(w_min, w_max, nl_w_min, nl_w_max, mask_list, elines_mask_file)`.
    fn load_masks(&mut self, w_min: Option<f64>, w_max: Option<f64>, nl_w_min: Option<f64>, nl_w_max: Option<f64>,
                  mask_list: Option<MaskList>, elines_mask_file: Option<PathBuf>) -> Result<(), SynthError> {
        self.w_min = Some(w_min.unwrap_or(f64::NEG_INFINITY));
        self.w_max = Some(w_max.unwrap_or(f64::INFINITY));
        self.nl_w_min = nl_w_min.or(w_min);
        self.nl_w_max = nl_w_max.or(w_max);
        self.elines_mask_file = elines_mask_file;
        self.wl_range = (self.w_min.unwrap(), self.w_max.unwrap());
        self.nl_wl_range = (self.nl_w_min, self.nl_w_max);
        self.e_masks = None;
        self.e_w = None;
        self.masks = None;
        let base = self.argv0.rsplit('/').next().unwrap_or("").to_string();
        match mask_list {
            Some(MaskList::Array(t)) => self.masks = Some(t),
            Some(MaskList::File(p)) => {
                if p.is_file() {
                    self.masks = Some(loadtxt(&p, None).map_err(io_err)?);
                } else {
                    pv(&format!("{base}: {}: mask list file not found", p.display()), self.full_verbose);
                }
            }
            None => pv(&format!("{base}: no mask list file"), self.verbose),
        }
        self.comp_masks = self.masks.as_ref().map(table_rows).transpose()?;
        if let Some(f) = self.elines_mask_file.clone() {
            if f.is_file() {
                let t = loadtxt(&f, Some(&[0])).map_err(io_err)?;
                self.e_w = Some(match t { Table::Empty => vec![], Table::Row(r) => r, Table::Rows(r) => r.into_iter().map(|x| x[0]).collect() });
            } else {
                pv(&format!("{base}: {}: emission lines mask file not found", f.display()), self.full_verbose);
                self.elines_mask_file = None;
            }
        } else {
            pv(&format!("{base}: no elines mask file"), self.full_verbose);
        }
        let z = key(&self.config, "redshift")?;
        self.redshift_correct_masks(z, None, false)
    }

    /// `redshift_correct_masks(redshift, eline_half_range, correct_wl_ranges)`.
    pub fn redshift_correct_masks(&mut self, redshift: PyNum, eline_half_range: Option<f64>, correct_wl_ranges: bool) -> Result<(), SynthError> {
        let zf = 1.0 + redshift.f();
        let mut ehr = eline_half_range.unwrap_or(MASK_ELINES_WINDOW);
        if correct_wl_ranges {
            let nl = |v: Option<f64>| v.map(|x| x * zf).ok_or_else(|| SynthError::Type("TypeError: unsupported operand type(s) for *: 'NoneType' and 'float'".into()));
            let (a, b) = (nl(self.w_min)?, nl(self.w_max)?);
            let (c, d) = (nl(self.nl_w_min)?, nl(self.nl_w_max)?);
            self.wl_range = (a, b);
            self.nl_wl_range = (Some(c), Some(d));
        }
        if let Some(e_w) = &self.e_w {
            ehr *= match (self.sigma_inst, self.sigma_mean) { (None, _) => 1.0, (Some(si), None) => si, (Some(_), Some(sm)) => sm.f() };
            if ehr < 4.0 { ehr = 4.0; }
            let em: Vec<[f64; 2]> = e_w.iter().map(|w| [w * zf - ehr, w * zf + ehr]).collect();
            self.e_masks = Some(em.clone());
            if let Some(m) = &self.masks {
                self.comp_masks = Some(sorted_append(&table_rows(m)?, &em, matches!(m, Table::Rows(_)))?);
            }
        }
        if let Some(mut s) = self.spectra.take() {
            let em = self.e_masks.as_ref().map(|e| Table::Rows(e.iter().map(|r| r.to_vec()).collect()));
            if em.is_some() {
                s.sel_wl_emasks = sel_waves(em.as_ref(), &s.raw_wave).map_err(io_err)?;
            }
            s.sel_wl_range = trim_opt(&s.raw_wave, (Some(self.wl_range.0), Some(self.wl_range.1)))?;
            s.sel_nl_wl_range = trim_opt(&s.raw_wave, self.nl_wl_range)?;
            let n = s.raw_wave.len();
            s.sel_wl = (0..n).map(|i| s.raw_flux[i] > 0.0 && s.sel_wl_range[i] && s.sel_wl_masks[i]).collect();
            s.sel_nl_wl = (0..n).map(|i| s.raw_flux[i] > 0.0 && s.sel_wl_masks[i] && s.sel_nl_wl_range[i] && s.sel_wl_emasks[i]).collect();
            s.sel_av = (0..n).map(|i| s.raw_flux[i] > 0.0 && s.sel_wl_range[i] && s.sel_wl_masks[i] && s.sel_wl_emasks[i]).collect();
            self.spectra = Some(s);
        }
        Ok(())
    }

    /// `_greet()` (verbose only).
    fn greet(&self) -> Result<(), SynthError> {
        let cf = &self.config;
        let ns = match cf.n_systems { PyNum::Int(i) => i, PyNum::Float(x) => x as i64 };
        let sys_str = if cf.n_systems.f() > 1.0 { "systems" } else { "system" };
        let msg = "---[ StPopSynt ]";
        let fmt2 = |x: f64| crate::npcompat::py_format_f(x, 2);
        let mut mc = "| Input config: \n".to_string();
        mc += &format!("| - MIN_DELTA_CHI_SQ = {}\n", fmt_s(cf.min_delta_chi_sq));
        mc += &format!("| - MAX_N_ITER = {}\n", fmt_s(cf.max_n_iter));
        mc += &format!("| - CUT_MEDIAN_FLUX = {}\n", fmt_s(cf.cut_median_flux));
        let nlf = |v: Option<f64>| v.map(fmt2).ok_or_else(|| SynthError::Type("TypeError: unsupported format string passed to NoneType.__format__".into()));
        mc += &format!("| - Wavelength range - [{}, {}] - Non-linear analysis: [{}, {}]\n", nlf(self.w_min)?, nlf(self.w_max)?,
                       nlf(self.nl_w_min)?, nlf(self.nl_w_max)?);
        mc += &format!("| - Instrumental dispersion: {}", self.sigma_inst.map_or("None".to_string(), py_repr_f64));
        let g = |k: &str| key(cf, k).map(|v| fmt_f(v, 6));
        let red = format!("| - Redshift - guess:{} delta:{} min:{} max:{}", g("redshift")?, g("delta_redshift")?, g("min_redshift")?, g("max_redshift")?);
        let sig = format!("| - Sigma    - guess:{} delta:{} min:{} max:{}", g("sigma")?, g("delta_sigma")?, g("min_sigma")?, g("max_sigma")?);
        let av = format!("| - AV       - guess:{} delta:{} min:{} max:{}", g("AV")?, g("delta_AV")?, g("min_AV")?, g("max_AV")?);
        let clen = |s: &str| s.chars().count();
        let mut max_len = clen(&red).max(clen(&sig)).max(clen(&av));
        let mut el = String::new();
        if self.fit_gas {
            el += "| Emission lines analysis:\n";
            el += &format!("| - Number of {sys_str} = {}\n", fmt_s(cf.n_systems));
            for i in 0..ns.max(0) as usize {
                let s = cf.systems.get(i).ok_or_else(|| SynthError::Index("IndexError: list index out of range".into()))?;
                let m = format!("| - wavelength range: {}-{} - config file: {}\n", fmt_s(s.start_w), fmt_s(s.end_w), s.config_file);
                max_len = max_len.max(clen(&m));
                el += &m;
            }
            el.pop();
        }
        let bar = "-".repeat(max_len);
        pv(&format!("{msg}{}", "-".repeat(max_len.saturating_sub(clen(msg)))), self.verbose);
        pv(&mc, self.verbose); pv(&red, self.verbose); pv(&sig, self.verbose); pv(&av, self.verbose);
        if self.fit_gas { pv(&bar, self.verbose); pv(&el, self.verbose); }
        pv(&bar, self.verbose);
        Ok(())
    }

    /// `_create_spectra_dict(wavelength, flux, eflux, min, max, ratio_master)`.
    pub fn create_spectra_dict(&mut self, wavelength: &[f64], flux: &[f64], eflux: &[f64], min: Option<f64>, max: Option<f64>,
                               ratio_master: Option<Vec<f64>>) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::create_spectra_dict");
        let raw_wave = wavelength.to_vec();
        let mut raw_flux = flux.to_vec();
        let mut raw_eflux = eflux.to_vec();
        if !raw_eflux.iter().any(|&x| x != 0.0) {
            raw_eflux = flux.iter().map(|f| 0.05 * f).collect();
        }
        let sigma_e = np_median(&raw_eflux);
        let cap = sigma_e * 1.5;
        let raw_eflux: Vec<f64> = raw_eflux.iter().map(|&e| if e > cap { cap } else { e }).collect();
        let n = raw_wave.len();
        let sel_wl_range = trim_opt(&raw_wave, (Some(self.wl_range.0), Some(self.wl_range.1)))?;
        let sel_nl_wl_range = trim_opt(&raw_wave, self.nl_wl_range)?;
        let sel_wl_masks = sel_waves(self.masks.as_ref(), &raw_wave).map_err(io_err)?;
        let em = self.e_masks.as_ref().map(|e| Table::Rows(e.iter().map(|r| r.to_vec()).collect()));
        let sel_wl_emasks = sel_waves(em.as_ref(), &raw_wave).map_err(io_err)?;
        let valid: Vec<bool> = raw_flux.iter().map(|&f| f > 0.0).collect();
        let sel_wl: Vec<bool> = (0..n).map(|i| valid[i] && sel_wl_range[i] && sel_wl_masks[i]).collect();
        let mut sel_nl_wl: Vec<bool> = (0..n).map(|i| valid[i] && sel_wl_masks[i] && sel_nl_wl_range[i] && sel_wl_emasks[i]).collect();
        let sel_av: Vec<bool> = (0..n).map(|i| valid[i] && sel_wl_range[i] && sel_wl_masks[i] && sel_wl_emasks[i]).collect();
        self.valid_flux = 2;
        if !sel_nl_wl.iter().any(|&b| b) {
            self.valid_flux = 1;
            let both: Vec<bool> = (0..n).map(|i| sel_wl[i] && sel_wl_emasks[i]).collect();
            if !both.iter().any(|&b| b) {
                self.valid_flux = 0;
            } else {
                sel_nl_wl = both;
                self.nl_wl_range = (Some(self.wl_range.0), Some(self.wl_range.1));
            }
        }
        self.ratio_master = ratio_master.unwrap_or_else(|| vec![1.0; n]);
        if self.ratio_master.len() != n { return Err(SynthError::Value("ValueError: operands could not be broadcast together".into())); }
        for (f, r) in raw_flux.iter_mut().zip(&self.ratio_master) { *f /= r; if !f.is_finite() { *f = 0.0; } }
        let flux_copy = raw_flux.clone();
        self.min_flux = raw_flux.iter().copied().fold(f64::INFINITY, f64::min);
        self.max_flux = raw_flux.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if n == 0 { return Err(SynthError::Value("ValueError: zero-size array to reduction operation fmin which has no identity".into())); }
        self.median_flux = np_median(&raw_flux);
        if let Some(m) = min { self.min_flux = m; }
        if let Some(mx) = max {
            let sel: Vec<f64> = (0..n).filter(|&i| sel_wl[i]).map(|i| raw_flux[i]).collect();
            let tmp = 3.0 * np_median(&sel);
            self.max_flux = tmp;
            if mx < tmp { self.max_flux = mx; }
        }
        let pick = |v: &[f64]| -> Vec<f64> { (0..n).filter(|&i| sel_wl[i]).map(|i| v[i]).collect() };
        self.spectra = Some(Spectra {
            orig_wave: wavelength.to_vec(), orig_flux: flux_copy, orig_sigma_flux: eflux.to_vec(),
            msk_wave: pick(&raw_wave), msk_flux: pick(&raw_flux), msk_sigma_flux: pick(&raw_eflux),
            sel_wl, sel_nl_wl, sel_av, sel_wl_range, sel_nl_wl_range, sel_wl_masks, sel_wl_emasks,
            raw_wave, raw_flux, raw_sigma_flux: raw_eflux, ..Default::default()
        });
        Ok(())
    }

    /// `_multi_AV()`.
    fn multi_av(&mut self) -> Result<(), SynthError> {
        let av = key(&self.config, "AV")?.f();
        self.av_arr = vec![av; self.models.n_models];
        self.ini_av_arr = vec![av; self.models_nl_fit.n_models];
        self.delta_av_arr = vec![av; self.models.n_models];
        self.ini_delta_av_arr = vec![av; self.models_nl_fit.n_models];
        Ok(())
    }

    /// `_fitting_init()` with `_init_ssp_fit`, `_init_redshift_fit`, `_init_sigma_fit`, `_init_AV_fit`.
    fn fitting_init(&mut self) -> Result<(), SynthError> {
        let nnl = self.models_nl_fit.n_models;
        self.best_chi_sq_nl_fit = 1e12;
        self.best_coeffs_nl_fit = vec![0.0; nnl];
        self.coeffs_ssp_chain.clear(); self.chi_sq_ssp_chain.clear();
        self.best_coeffs_ssp = vec![0.0; nnl]; self.best_chi_sq_ssp = 1e12; self.n_loops_ssp = 0;
        self.redshift_chain.clear(); self.coeffs_redshift_chain.clear(); self.chi_sq_redshift_chain.clear();
        self.best_coeffs_redshift = vec![0.0; nnl]; self.best_chi_sq_redshift = 1e12;
        self.best_redshift = key(&self.config, "redshift")?; self.n_loops_redshift = 0; self.e_redshift = Some(PyNum::Int(0));
        self.sigma_chain.clear(); self.coeffs_sigma_chain.clear(); self.chi_sq_sigma_chain.clear();
        self.best_coeffs_sigma = vec![0.0; nnl]; self.best_chi_sq_sigma = 1e12;
        self.best_sigma = key(&self.config, "sigma")?; self.n_loops_sigma = 0; self.e_sigma = Some(PyNum::Int(0));
        self.av_chain.clear(); self.coeffs_av_chain.clear(); self.chi_sq_av_chain.clear();
        self.best_coeffs_av = vec![0.0; nnl]; self.best_chi_sq_av = 1e12;
        self.best_av = key(&self.config, "AV")?; self.n_loops_av = 0; self.e_av = Some(PyNum::Int(0));
        Ok(())
    }

    /// `ssp_init()` (the spectra fields and scalar results it resets).
    pub fn ssp_init(&mut self) -> Result<(), SynthError> {
        self.n_models_elines = 0;
        let wn = value_f64(&self.models.wavenorm)?;
        let (l, r) = (wn - 45.0, wn + 45.0);
        let s = self.spectra.as_mut().ok_or_else(|| SynthError::Type("TypeError: 'NoneType' object is not subscriptable".into()))?;
        let n = s.raw_wave.len();
        s.orig_flux_ratio = s.raw_flux.clone();
        s.sel_norm_window = s.raw_wave.iter().map(|&w| w > l && w < r).collect();
        for v in [&mut s.model_ssp_min, &mut s.model_ssp_min_uncorr, &mut s.res_ssp_no_corr, &mut s.model_joint, &mut s.res_joint,
                  &mut s.res_ssp, &mut s.raw_flux_no_gas] { *v = vec![0.0; n]; }
        self.output_spectra_list = output_spectra_list(s);
        let nm = self.models.n_models;
        self.mc = McState { coeffs_input_mc: vec![0.0; nm], coeffs_input_mc_rms: vec![0.0; nm], coeffs_ssp_mc: vec![0.0; nm],
                            coeffs_ssp_mc_rms: vec![0.0; nm], orig_best_coeffs: vec![0.0; nm], coeffs_norm: vec![0.0; nm],
                            min_coeffs_norm: vec![0.0; nm], final_av: vec![0.0; nm], mass_to_light: PyNum::Int(0),
                            av_min: PyNum::Int(0), e_av_min: PyNum::Int(0), av_min_mass: PyNum::Int(0), e_av_min_mass: PyNum::Int(0),
                            rms: PyNum::Int(0), med_flux: PyNum::Int(0), ..McState::default() };
        self.systemic_velocity = C * self.best_redshift.f();
        let z = Some(self.best_redshift);
        let i0 = Some(PyNum::Int(0));
        self.mc.output_results = vec![i0, i0, i0, i0, i0, i0, i0, z, self.e_redshift, Some(self.best_sigma), self.e_sigma, i0, z, i0, i0,
                                      i0, i0, i0, i0, Some(PyNum::Float(self.systemic_velocity)), i0, i0];
        self.sigma_mean = None;
        self.systems_el = vec![None; self.config.systems.len()];
        Ok(())
    }

    fn take_lib(&mut self, l: Lib) -> StellarModels { std::mem::replace(self.lib(l), StellarModels::empty()) }
    fn put_lib(&mut self, l: Lib, m: StellarModels) { *self.lib(l) = m; }

    /// `fit_WLS_invmat(ssp=<self.models|self.models_nl_fit>, sel_wavelengths=sel)` with the best parameters.
    pub fn fit_wls_invmat(&mut self, lib: Lib, sel: Option<Vec<bool>>) -> Result<(Vec<f64>, f64, Vec<f64>), SynthError> { let _prof = crate::prof::scope("synthesis::fit_wls_invmat");
        let mut m = self.take_lib(lib);
        let (z, sg, av) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f());
        let r = self.fit_wls_with(&mut m, z, sg, av, false, sel);
        self.put_lib(lib, m);
        r
    }

    /// `fit_WLS_invmat(ssp, sigma=sigma, redshift=redshift, AV=AV, smooth_cont, sel_wavelengths)` on any library.
    pub fn fit_wls_with(&self, ssp: &mut StellarModels, redshift: f64, sigma: f64, av: f64, smooth_cont: bool,
                        sel: Option<Vec<bool>>) -> Result<(Vec<f64>, f64, Vec<f64>), SynthError> { let _prof = crate::prof::scope("synthesis::fit_wls_with");
        let sigma_inst = self.sigma_inst;
        let s = self.spectra.as_ref().ok_or_else(|| SynthError::Type("TypeError: 'NoneType' object is not subscriptable".into()))?;
        let sel = sel.unwrap_or_else(|| s.sel_wl.clone());
        let pick = |v: &[f64]| -> Vec<f64> { v.iter().zip(&sel).filter(|p| *p.1).map(|p| *p.0).collect() };
        let (msk_sigma, msk_flux) = (pick(&s.raw_sigma_flux), pick(&s.raw_flux));
        if s.raw_wave.len() < 2 { return Err(SynthError::Value("ValueError: zero-size array to reduction operation minimum which has no identity".into())); }
        ssp.to_observed(&s.raw_wave, sigma_inst, sigma, redshift, None).map_err(models_err)?;
        let zf = 1.0 + redshift;
        let rest: Vec<f64> = s.raw_wave.iter().map(|w| w / zf).collect();
        ssp.apply_dust_to_flux_models_obsframe(&rest, av, self.r_v, self.extlaw.as_deref()).map_err(models_err)?;
        let n = s.raw_wave.len();
        let rows: Vec<Vec<f64>> = ssp.flux_models_obsframe_dust.chunks(n).map(pick).collect();
        let (coeffs, mut chi_sq, mut model) = fit_wls_invmat_default(&msk_flux, &msk_sigma, &rows).map_err(|e| SynthError::Wls(format!("{e:?}")))?;
        if smooth_cont {
            let sigma_mean = match sigma_inst { None => sigma, Some(si) => (si * si + (5000.0 * sigma / C) * (5000.0 * sigma / C)).sqrt() };
            let ratio_dw = self.cfx.nl_ratio_smooth_dw.filter(|&d| d != 0.0);
            if let Some(dw) = ratio_dw {
                let msk_wave = pick(&s.raw_wave);
                // np.divide(..., where=model != 0) leaves the masked entries uninitialised; they are replaced by NaN.
                let input: Vec<f64> = msk_flux.iter().zip(&model).map(|(&f, &m)| {
                    if m != 0.0 { let r = f / m; if r.is_finite() { r } else { f64::NAN } } else { f64::NAN } }).collect();
                let smooth = median_fit_spectrum_spline(&msk_wave, &input, dw, 3, 1).map_err(SynthError::Value)?;
                for (m, sm) in model.iter_mut().zip(&smooth) { *m *= if sm.is_finite() && *sm > 0.0 { *sm } else { 1.0 }; }
            } else {
                if model.iter().any(|&m| m == 0.0) {
                    return Err(SynthError::Unsupported("D8: np.divide(where=model != 0) without out= leaves uninitialised ratios that reach smooth_ratio".into()));
                }
                let mut ratio: Vec<f64> = msk_flux.iter().zip(&model).map(|(f, m)| f / m).collect();
                if !sigma_mean.is_finite() {
                    return Err(SynthError::Value(if sigma_mean.is_nan() { "ValueError: cannot convert float NaN to integer".into() }
                                                  else { "OverflowError: cannot convert float infinity to integer".into() }));
                }
                let f = smooth_ratio(&mut ratio, sigma_mean.trunc(), None).map_err(SynthError::Value)?;
                for (m, x) in model.iter_mut().zip(&f) { *m *= x; }
            }
            chi_sq = calc_chi_sq(&msk_flux, &model, &msk_sigma, ssp.n_models as i64 + 1).0;
        }
        Ok((coeffs, chi_sq, model))
    }

    /// `get_best_model_from_coeffs(ssp, coeffs)`.
    pub fn get_best_model_from_coeffs(&mut self, lib: Lib, coeffs: &[f64]) -> Result<Vec<f64>, SynthError> {
        let wave = self.spectra.as_ref().map(|s| s.raw_wave.clone()).unwrap_or_default();
        let (z, sigma, av, si, rv, law) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f(), self.sigma_inst, self.r_v, self.extlaw.clone());
        self.lib(lib).get_model_from_coeffs(coeffs, &wave, sigma, z, av, si, rv, law.as_deref())
            .map(|r| r.0).map_err(models_err)
    }

    /// `update_ssp_parameters(coeffs, chi_sq)`.
    pub fn update_ssp_parameters(&mut self, coeffs: Vec<f64>, chi_sq: f64) {
        self.coeffs_ssp_chain.push(coeffs);
        self.chi_sq_ssp_chain.push(chi_sq);
    }

    // ---------------------------------------------------------------- driver steps
    /// The `SPS.<attr> = <arg>` block of `auto_rsp_elines_single_main` followed by `_create_spectra_dict`,
    /// `_multi_AV`, `_fitting_init` and `ssp_init` (the branch without `SPS_master`).
    pub fn driver_assign(&mut self, wavelength: &[f64], flux: &[f64], eflux: &[f64], at: &DriverAttrs,
                         y_ratio: Option<Vec<f64>>) -> Result<(), SynthError> {
        self.drv = Some(DriverIn { wavelength: wavelength.to_vec(), flux: flux.to_vec(), eflux: eflux.to_vec(), min: at.min, max: at.max });
        self.sigma_inst = at.sigma_inst;
        self.w_min = at.w_min; self.w_max = at.w_max; self.nl_w_min = at.nl_w_min; self.nl_w_max = at.nl_w_max;
        self.r_v = at.r_v; self.extlaw = at.extlaw.clone();
        self.fit_gas = at.fit_gas;
        self.guided_errors = at.guided_errors;
        self.plot = at.plot;
        self.verbose = at.verbose;
        self.create_spectra_dict(wavelength, flux, eflux, at.min, at.max, y_ratio)?;
        self.multi_av()?;
        self.fitting_init()?;
        self.ssp_init()
    }

    /// `SPS.config.redshift = cf.redshift_set[0]` ... `SPS.config.max_AV = cf.AV_set[3]`.
    pub fn apply_config_sets(&mut self) -> Result<(), SynthError> {
        let none_sub = || SynthError::Type("TypeError: 'NoneType' object is not subscriptable".into());
        let sets = [(self.cfx.redshift_set, ["redshift", "delta_redshift", "min_redshift", "max_redshift"]),
                    (self.cfx.sigma_set, ["sigma", "delta_sigma", "min_sigma", "max_sigma"]),
                    (self.cfx.av_set, ["AV", "delta_AV", "min_AV", "max_AV"])];
        for (set, names) in sets {
            let v = set.ok_or_else(none_sub)?;
            for j in 0..4 { self.set_cfk(names[j], v[j]); }
        }
        Ok(())
    }

    // ---------------------------------------------------------------- non-linear kinematics
    fn cfk(&self, k: &str) -> Result<PyNum, SynthError> { key(&self.config, k) }
    fn set_cfk(&mut self, k: &str, v: Option<PyNum>) {
        let i = crate::auto_ssp::CONFIG_KEYS.iter().position(|x| *x == k).unwrap();
        self.config.keys[i] = v;
    }

    fn get_last_chi_sq_redshift(&self) -> f64 { self.chi_sq_redshift_chain.last().copied().unwrap_or(1e12) }
    fn get_last_coeffs_redshift(&self) -> Vec<f64> {
        self.coeffs_redshift_chain.last().cloned().unwrap_or_else(|| vec![0.0; self.models_nl_fit.n_models]) }
    fn get_last_chi_sq_sigma(&self) -> f64 { self.chi_sq_sigma_chain.last().copied().unwrap_or(1e12) }
    fn get_last_coeffs_sigma(&self) -> Vec<f64> {
        self.coeffs_sigma_chain.last().cloned().unwrap_or_else(|| vec![0.0; self.models_nl_fit.n_models]) }

    /// `plot_last(...)` with plotting off: only `np.nanmin(raw_wave[sel])` can raise.
    fn plot_last_check(&self, sel: &[bool]) -> Result<(), SynthError> {
        let s = self.spectra.as_ref().unwrap();
        if !sel.iter().any(|&b| b) { return Err(SynthError::Value("ValueError: zero-size array to reduction operation fmin which has no identity".into())); }
        let _ = s;
        match self.plot { Some(0) | None => Ok(()), Some(_) => Err(SynthError::Unsupported("plotting".into())) }
    }

    /// `if self.plot > 0:` (plotting itself is not ported).
    fn plot_gt0(&self) -> Result<(), SynthError> {
        match self.plot {
            None => Err(SynthError::Type("TypeError: '>' not supported between instances of 'NoneType' and 'int'".into())),
            Some(p) if p > 0 => Err(SynthError::Unsupported("plotting".into())),
            _ => Ok(()),
        }
    }

    /// `StellarSynthesis.non_linear_fit_rsp(guide_sigma, fit_sigma_rnd, sigma_rnd_medres_merit, correct_wl_ranges)` on
    /// `self.models_nl_fit`.
    /// - The guided branch only assigns the config values and errors.
    /// - Otherwise: redshift (`_fit_redshift`) when delta_redshift > 0, the smooth-continuum fit, then
    ///   `_fit_sigma` / `_fit_sigma_rnd` when delta_sigma > 0 (else the reference reads the missing `cf.losvd_set`).
    /// - The sigma report then calls `print_verbose(..., verbose=self)`, which always raises
    ///   `TypeError: '>=' not supported between instances of 'StellarSynthesis' and 'int'`, so the AV fit and the
    ///   final assignments are never reached. Formatting a None `e_sigma` fails first.
    pub fn non_linear_fit_rsp(&mut self, rng: &mut LegacyRandomState, guide_sigma: bool, fit_sigma_rnd: bool, medres: bool,
                              correct_wl_ranges: bool) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::non_linear_fit_rsp");
        let f8 = |x: Option<PyNum>| -> Result<String, SynthError> {
            x.map(|v| fmt_f(v, 8)).ok_or_else(|| SynthError::Type("TypeError: unsupported format string passed to NoneType.__format__".into())) };
        pv("", self.verbose);
        pv("-----------------------------------------------------------------------", self.verbose);
        pv("--[ BEGIN non-linear fit ]---------------------------------------------", self.verbose);
        let mut ssp = self.take_lib(Lib::NlFit);
        let r = (|| -> Result<(), SynthError> {
            let sel_av = self.spectra.as_ref().ok_or_else(|| SynthError::Type("TypeError: 'NoneType' object is not subscriptable".into()))?.sel_av.clone();
            let (z0, s0, a0) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f());
            let (coeffs_now, chi_sq, _) = self.fit_wls_with(&mut ssp, z0, s0, a0, false, Some(sel_av))?;
            pv("-[ non-linear fit report ]-----------------------------", self.verbose);
            if let Some(ge) = self.guided_errors {
                self.best_redshift = self.cfk("redshift")?;
                self.e_redshift = Some(PyNum::Float(ge[0]));
                pv(&format!("- Redshift: {} +- {}", f8(Some(self.best_redshift))?, f8(self.e_redshift)?), self.verbose);
                self.best_sigma = self.cfk("sigma")?;
                self.e_sigma = Some(PyNum::Float(ge[1]));
                pv(&format!("- Sigma:    {} +- {}", f8(Some(self.best_sigma))?, f8(self.e_sigma)?), self.verbose);
                self.best_av = self.cfk("AV")?;
                self.e_av = Some(PyNum::Float(ge[2]));
                pv(&format!("- AV:       {} +- {}", f8(Some(self.best_av))?, f8(self.e_av)?), self.verbose);
                let z = self.best_redshift;
                self.redshift_correct_masks(z, None, correct_wl_ranges)?;
                self.sigma_mean = Some(self.sigma_mean_of(self.best_sigma));
            } else {
                let cut = match self.config.cut_median_flux { PyNum::Int(i) => i.to_string(), PyNum::Float(x) => py_repr_f64(x) };
                pv(&format!(" - cut value: {cut}"), self.verbose);
                if self.cfk("delta_redshift")?.f() > 0.0 {
                    self.fit_redshift(rng, &mut ssp, correct_wl_ranges)?;
                    self.best_chi_sq_nl_fit = self.get_last_chi_sq_redshift();
                    self.best_coeffs_nl_fit = self.get_last_coeffs_redshift();
                } else {
                    let rs = self.cfx.redshift_set.ok_or_else(|| SynthError::Type("TypeError: 'NoneType' object is not subscriptable".into()))?;
                    self.best_redshift = rs[0].ok_or_else(|| SynthError::Type("TypeError: unsupported format string passed to NoneType.__format__".into()))?;
                    self.e_redshift = Some(PyNum::Float(0.0));
                }
                pv(&format!("- Redshift: {} +- {}", f8(Some(self.best_redshift))?, f8(self.e_redshift)?), self.verbose);
                let z = self.best_redshift;
                self.redshift_correct_masks(z, None, correct_wl_ranges)?;
                let sel_nl = self.spectra.as_ref().unwrap().sel_nl_wl.clone();
                let (z1, s1, a1) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f());
                let r = self.fit_wls_with(&mut ssp, z1, s1, a1, true, Some(sel_nl))?;
                self.best_coeffs_sigma = r.0;
                if self.cfk("delta_sigma")?.f() > 0.0 {
                    // _fit_sigma / _fit_sigma_rnd use self.models_nl_fit: put the library back for them
                    let lib = std::mem::replace(&mut ssp, StellarModels::empty());
                    self.put_lib(Lib::NlFit, lib);
                    if !fit_sigma_rnd {
                        self.fit_sigma(rng, guide_sigma)?;
                    } else {
                        pv("- fit_sigma_rnd", self.full_verbose);
                        self.fit_sigma_rnd(rng, guide_sigma, medres)?;
                    }
                    ssp = self.take_lib(Lib::NlFit);
                    self.best_chi_sq_nl_fit = self.get_last_chi_sq_sigma();
                    self.best_coeffs_nl_fit = self.get_last_coeffs_sigma();
                } else {
                    return Err(SynthError::Value("AttributeError: 'ConfigAutoSSP' object has no attribute 'losvd_set'".into()));
                }
                let _ = (f8(Some(self.best_sigma))?, f8(self.e_sigma)?);
                return Err(SynthError::Type("TypeError: '>=' not supported between instances of 'StellarSynthesis' and 'int'".into()));
            }
            self.best_chi_sq_nl_fit = chi_sq;
            self.best_coeffs_nl_fit = coeffs_now;
            pv("------------------------[ END non-linear fit report]--", self.full_verbose);
            pv("", self.full_verbose);
            pv("-----------------------------------------------[ END non-linear fit ]--", self.full_verbose);
            pv("-----------------------------------------------------------------------", self.full_verbose);
            Ok(())
        })();
        if ssp.n_models > 0 || ssp.wavelength.len() > 0 { self.put_lib(Lib::NlFit, ssp); }
        r
    }

    /// `StellarSynthesis.non_linear_fit_kin(guide_sigma, fit_sigma_rnd, sigma_rnd_medres_merit, correct_wl_ranges)`.
    pub fn non_linear_fit_kin(&mut self, rng: &mut LegacyRandomState, guide_sigma: bool, fit_sigma_rnd: bool, medres: bool,
                              correct_wl_ranges: bool) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::non_linear_fit_kin");
        let none_sub = || SynthError::Type("TypeError: 'NoneType' object is not subscriptable".into());
        let rs = self.cfx.redshift_set.ok_or_else(none_sub)?;
        let (nl_w_min, nl_w_max) = (self.nl_w_min, self.nl_w_max);
        let guess = rs[0];
        self.set_cfk("redshift", guess);
        let mut kin = self.clone();
        let mul_err = || SynthError::Type("TypeError: unsupported operand type(s) for *: 'NoneType' and 'int'".into());
        let g = guess.ok_or_else(|| SynthError::Type("TypeError: unsupported operand type(s) for +: 'int' and 'NoneType'".into()))?.f();
        let (lo, hi) = (nl_w_min.ok_or_else(mul_err)? * (1.0 + g), nl_w_max.ok_or_else(mul_err)? * (1.0 + g));
        let d = self.drv.clone().ok_or_else(|| SynthError::Value("AttributeError: 'StellarSynthesis' object has no attribute 'wavelength'".into()))?;
        let mask_w: Vec<bool> = d.wavelength.iter().map(|&w| w > lo && w < hi).collect();
        let sl = |v: &[f64]| -> Vec<f64> { v.iter().zip(&mask_w).filter(|p| *p.1).map(|p| *p.0).collect() };
        let sb = |v: &[bool]| -> Vec<bool> { v.iter().zip(&mask_w).filter(|p| *p.1).map(|p| *p.0).collect() };
        let kd = DriverIn { wavelength: sl(&d.wavelength), flux: sl(&d.flux), eflux: sl(&d.eflux), min: d.min, max: d.max };
        if self.ratio_master.len() != mask_w.len() { return Err(SynthError::Index("IndexError: boolean index did not match indexed array".into())); }
        kin.ratio_master = sl(&self.ratio_master);
        kin.create_spectra_dict(&kd.wavelength, &kd.flux, &kd.eflux, kd.min, kd.max, Some(kin.ratio_master.clone()))?;
        kin.drv = Some(kd);
        let (a, b) = (nl_w_min.unwrap() * 0.9, nl_w_max.unwrap() * 1.1);
        let mask_w_nl: Vec<bool> = self.models_nl_fit.wavelength.iter().map(|&w| w > a && w < b).collect();
        let mut ssp = self.models_nl_fit.restrict_wave(&mask_w_nl);
        let mut s = self.spectra.clone().ok_or_else(none_sub)?;
        s.sel_av = sb(&s.sel_av);
        s.raw_flux = sl(&s.raw_flux);
        s.sel_nl_wl = sb(&s.sel_nl_wl);
        pv("", self.verbose);
        pv("-----------------------------------------------------------------------", self.verbose);
        pv("--[ BEGIN non-linear fit ]---------------------------------------------", self.verbose);
        let (z0, s0, a0) = (kin.best_redshift.f(), kin.best_sigma.f(), kin.best_av.f());
        let (mut coeffs_now, mut chi_sq, _) = kin.fit_wls_with(&mut ssp, z0, s0, a0, false, Some(s.sel_av.clone()))?;
        pv("-[ non-linear fit report ]-----------------------------", self.verbose);
        let f8 = |x: Option<PyNum>| -> Result<String, SynthError> {
            x.map(|v| fmt_f(v, 8)).ok_or_else(|| SynthError::Type("TypeError: unsupported format string passed to NoneType.__format__".into())) };
        if let Some(ge) = self.guided_errors {
            self.best_redshift = self.cfk("redshift")?;
            self.e_redshift = Some(PyNum::Float(ge[0]));
            pv(&format!("- Redshift: {} +- {}", f8(Some(self.best_redshift))?, f8(self.e_redshift)?), self.verbose);
            self.best_sigma = self.cfk("sigma")?;
            self.e_sigma = Some(PyNum::Float(ge[1]));
            pv(&format!("- Sigma:    {} +- {}", f8(Some(self.best_sigma))?, f8(self.e_sigma)?), self.verbose);
            self.best_av = self.cfk("AV")?;
            self.e_av = Some(PyNum::Float(ge[2]));
            pv(&format!("- AV:       {} +- {}", f8(Some(self.best_av))?, f8(self.e_av)?), self.verbose);
            let z = self.best_redshift;
            self.redshift_correct_masks(z, None, correct_wl_ranges)?;
            self.sigma_mean = Some(self.sigma_mean_of(self.best_sigma));
        } else {
            let dz = self.cfk("delta_redshift")?;
            if dz.f() > 0.0 {
                kin.fit_redshift(rng, &mut ssp, correct_wl_ranges)?;
                self.best_redshift = kin.best_redshift;
                self.e_redshift = kin.e_redshift;
                self.best_chi_sq_nl_fit = self.get_last_chi_sq_redshift();
                self.best_coeffs_nl_fit = self.get_last_coeffs_redshift();
            } else {
                self.best_redshift = rs[0].ok_or_else(|| SynthError::Type("TypeError: unsupported format string passed to NoneType.__format__".into()))?;
                self.e_redshift = Some(PyNum::Float(0.0));
            }
            pv(&format!("- Redshift: {} +- {}", f8(Some(self.best_redshift))?, f8(self.e_redshift)?), self.verbose);
            let kz = kin.best_redshift;
            kin.redshift_correct_masks(kz, None, correct_wl_ranges)?;
            let (z1, s1, a1) = (kin.best_redshift.f(), kin.best_sigma.f(), kin.best_av.f());
            let r = kin.fit_wls_with(&mut ssp, z1, s1, a1, true, Some(s.sel_nl_wl.clone()))?;
            coeffs_now = r.0; chi_sq = r.1;
            self.best_coeffs_sigma = coeffs_now.clone();
            kin.best_coeffs_sigma = coeffs_now.clone();
            let ds = self.cfk("delta_sigma")?;
            if ds.f() > 0.0 {
                if !fit_sigma_rnd {
                    kin.fit_sigma(rng, guide_sigma)?;
                } else {
                    pv("- fit_sigma_rnd", self.full_verbose);
                    kin.fit_sigma_rnd(rng, guide_sigma, medres)?;
                }
                self.best_sigma = kin.best_sigma;
                self.e_sigma = kin.e_sigma;
                self.best_chi_sq_nl_fit = self.get_last_chi_sq_sigma();
                self.best_coeffs_nl_fit = self.get_last_coeffs_sigma();
            } else {
                return Err(SynthError::Value("AttributeError: 'ConfigAutoSSP' object has no attribute 'losvd_set'".into()));
            }
            pv(&format!("- Sigma:    {} +- {}", f8(Some(self.best_sigma))?, f8(self.e_sigma)?), self.verbose);
            self.sigma_mean = Some(self.sigma_mean_of(self.best_sigma));
        }
        self.best_chi_sq_nl_fit = chi_sq;
        self.best_coeffs_nl_fit = coeffs_now;
        pv("------------------------[ END non-linear fit report]--", self.full_verbose);
        pv("", self.verbose);
        pv("-----------------------------------------------[ END non-linear fit ]--", self.full_verbose);
        pv("-----------------------------------------------------------------------", self.full_verbose);
        Ok(())
    }

    fn sigma_mean_of(&self, best_sigma: PyNum) -> PyNum {
        let b = best_sigma.f();
        match self.sigma_inst { None => best_sigma, Some(si) => PyNum::Float((si * si + (5000.0 * b / C) * (5000.0 * b / C)).sqrt()) }
    }

    /// `_fit_redshift(ssp, correct_wl_ranges)` (full_verbose prints are not ported: `new` refuses full_verbose).
    fn fit_redshift(&mut self, rng: &mut LegacyRandomState, ssp: &mut StellarModels, correct_wl_ranges: bool) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::fit_redshift");
        let mut n_loops = 0i64;
        pv("", self.verbose);
        let (zmin, zmax, dz) = (self.cfk("min_redshift")?, self.cfk("max_redshift")?, self.cfk("delta_redshift")?);
        let mut red = zmin;
        let mut delta_red: Option<PyNum> = None;
        while red.f() < zmax.f() {
            delta_red = Some(dz);
            self.n_loops_nl_fit += 1;
            self.n_loops_redshift += 1;
            self.redshift_correct_masks(red, None, correct_wl_ranges)?;
            n_loops += 1;
            let sel = self.spectra.as_ref().unwrap().sel_nl_wl.clone();
            let (sg, av) = (self.best_sigma.f(), self.best_av.f());
            let (coeffs, chi_sq, _) = self.fit_wls_with(ssp, red.f(), sg, av, true, Some(sel.clone()))?;
            self.coeffs_redshift_chain.push(coeffs.clone());
            self.chi_sq_redshift_chain.push(chi_sq);
            self.redshift_chain.push(red);
            self.plot_last_check(&sel)?;
            if n_loops > 1 && chi_sq < self.best_chi_sq_redshift {
                self.best_chi_sq_redshift = chi_sq;
                self.best_coeffs_redshift = coeffs;
                self.best_redshift = red;
            }
            red = py_add(red, dz);
        }
        self.e_redshift = Some(delta_red.ok_or_else(|| SynthError::Value("UnboundLocalError: cannot access local variable 'delta_red'".into()))?);
        let n_first_loop = n_loops as usize;
        n_loops = 0;
        self.plot_gt0()?;
        let mut low = self.best_redshift.f() - 1.5 * dz.f();
        let mut high = self.best_redshift.f() + 1.5 * dz.f();
        let mut low_n = PyNum::Float(low);
        let mut high_n = PyNum::Float(high);
        if self.cfx.strict_redshift_bounds {
            // max(low, cf.min_redshift) / min(high, cf.max_redshift): the first argument wins ties
            if zmin.f() > low { low_n = zmin; low = zmin.f(); }
            if zmax.f() < high { high_n = zmax; high = zmax.f(); }
        }
        let _ = (low, high);
        let step = 0.1 * dz.f();
        let mut red = low_n;
        while red.f() < high_n.f() {
            self.n_loops_nl_fit += 1;
            self.n_loops_redshift += 1;
            self.redshift_correct_masks(red, None, correct_wl_ranges)?;
            n_loops += 1;
            let sel = self.spectra.as_ref().unwrap().sel_nl_wl.clone();
            let (sg, av) = (self.best_sigma.f(), self.best_av.f());
            let (coeffs, chi_sq, _) = self.fit_wls_with(ssp, red.f(), sg, av, true, Some(sel.clone()))?;
            self.coeffs_redshift_chain.push(coeffs.clone());
            self.chi_sq_redshift_chain.push(chi_sq);
            self.redshift_chain.push(red);
            self.plot_last_check(&sel)?;
            let rc: Vec<f64> = self.redshift_chain.iter().skip(n_first_loop + 1).map(|v| v.f()).collect();
            let cc: Vec<f64> = self.chi_sq_redshift_chain.iter().skip(n_first_loop + 1).copied().collect();
            if cc.len() > 2 {
                let (fa, fb, fc) = (cc[cc.len() - 3], cc[cc.len() - 2], cc[cc.len() - 1]);
                if fb < fa && fb < fc && fb <= self.best_chi_sq_redshift {
                    let (mut zr, ez) = hyperbolic_fit_par_py(&rc, &cc);
                    if self.cfx.strict_redshift_bounds {
                        let v = zr.f();
                        zr = PyNum::Float(if v.is_nan() { v } else { v.max(zmin.f()).min(zmax.f()) });
                    }
                    pv(&format!("update best chi_sq ]=------ {}", py_repr_f64(chi_sq)), self.verbose);
                    self.best_chi_sq_redshift = fb;
                    self.best_coeffs_redshift = coeffs;
                    self.best_redshift = zr;
                    pv(&format!("sigma best redshift ]=----- {}", ez.map_or("None".to_string(), py_repr_f64)), self.verbose);
                    self.e_redshift = ez.map(PyNum::Float);
                }
            }
            // update_parameter_function = p + d * np.random.rand()
            red = PyNum::Float(red.f() + step * rng.random_sample());
        }
        let _ = n_loops;
        self.plot_gt0()?;
        Ok(())
    }

    /// pyFIT3D `StPopSynt._fit_sigma(guided, ssp=None)` on `self.models_nl_fit` (inherited by StellarSynthesis).
    /// - The dust-attenuated models are convolved with the instrumental kernel `norm.pdf(wl, wl_cent, sigma_inst)`
    ///   when sigma_inst > 0.01.
    /// - Broad loop (`_loop_sigma_broad`): p += d*(rand - 0.25*rand), d *= 1 + (0.2 | 0.15)*rand. Each step:
    ///   LOSVD convolution, np.interp onto the redshifted grid, scipy nnls on the error-weighted valid pixels,
    ///   chi^2 / (n_valid - 1).
    /// - The best entry is the argmin over the whole sigma chain; `e_sigma = delta_sigma`.
    pub fn fit_sigma(&mut self, rng: &mut LegacyRandomState, guided: bool) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::fit_sigma");
        let ssp = self.take_lib(Lib::NlFit);
        let r = self.fit_sigma_inner(rng, &ssp, guided);
        self.put_lib(Lib::NlFit, ssp);
        r
    }

    fn fit_sigma_inner(&mut self, rng: &mut LegacyRandomState, ssp: &StellarModels, guided: bool) -> Result<(), SynthError> {
        let s = self.spectra.clone().ok_or_else(|| SynthError::Type("TypeError: 'NoneType' object is not subscriptable".into()))?;
        let (wl, fl, sg) = (&s.raw_wave, &s.raw_flux, &s.raw_sigma_flux);
        let valid: Vec<bool> = s.sel_nl_wl.iter().zip(sg).map(|(&a, &e)| a && e != 0.0).collect();
        let nw = ssp.wavelength.len();
        let nm = ssp.n_models;
        let rows: Vec<f64> = match &ssp.flux_models {
            crate::pyfits::Pixels::F64(v) => v.clone(),
            crate::pyfits::Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
            _ => return Err(SynthError::Unsupported("_fit_sigma: integer flux models".into())),
        };
        let mut models_obs = crate::pyfit3d_stats::spec_apply_dust(&ssp.wavelength, &rows, self.best_av.f(), self.r_v, self.extlaw.as_deref())
            .map_err(SynthError::Value)?;
        let wl_cent = ssp.wavelength[nw / 2];
        let c2pi = (2.0 * std::f64::consts::PI).sqrt();
        let norm_pdf = |loc: f64, scale: f64| -> Vec<f64> {
            ssp.wavelength.iter().map(|&w| {
                let x = (w - loc) / scale;
                if !x.is_finite() { return if x.is_nan() { f64::NAN } else { 0.0 }; }
                (-(x * x) / 2.0).exp() / c2pi / scale
            }).collect()
        };
        let conv = |sed: &[f64], k: Option<&[f64]>| crate::signal_conv::stellar_convolve(nw, sed, k, 100).map_err(SynthError::Value);
        if let Some(si) = self.sigma_inst {
            if si > 0.01 {
                let k = norm_pdf(wl_cent, si);
                for j in 0..nm {
                    let r = conv(&models_obs[j * nw..(j + 1) * nw], Some(&k))?;
                    models_obs[j * nw..(j + 1) * nw].copy_from_slice(&r);
                }
            }
        }
        let zf = 1.0 + self.best_redshift.f();
        let xp: Vec<f64> = ssp.wavelength.iter().map(|w| w * zf).collect();
        let vidx: Vec<usize> = (0..wl.len()).filter(|&i| valid[i]).collect();
        let nvalid = vidx.len() as f64;
        let (smin, smax, ds) = (self.cfk("min_sigma")?, self.cfk("max_sigma")?, self.cfk("delta_sigma")?);
        let mut sigma = smin;
        let mut d = ds;
        while sigma.f() < smax.f() {
            let skip = self.cfx.strict_sigma_bounds && sigma.f() < smin.f();
            if !skip {
                self.n_loops_sigma += 1;
                self.n_loops_nl_fit += 1;
                let mut losvd = sigma;
                if self.sigma_inst.is_none() { losvd = PyNum::Float(losvd.f() * C / wl_cent); }
                let kernel = if losvd.f() > 0.0 { Some(norm_pdf(wl_cent, losvd.f() / C * wl_cent)) } else { None };
                let mut mc = vec![0.0f64; nm * wl.len()];
                for j in 0..nm {
                    let cj = conv(&models_obs[j * nw..(j + 1) * nw], kernel.as_deref())?;
                    let r = crate::npcompat::np_interp(wl, &xp, &cj);
                    mc[j * wl.len()..(j + 1) * wl.len()].copy_from_slice(&r);
                }
                // A.T (n_valid, n_models), row-major
                let mut at = vec![0.0f64; vidx.len() * nm];
                for (i, &p) in vidx.iter().enumerate() { for j in 0..nm { at[i * nm + j] = mc[j * wl.len() + p] / sg[p]; } }
                let b: Vec<f64> = vidx.iter().map(|&p| fl[p] / sg[p]).collect();
                let (w, _) = crate::stellar_nnls::nnls(&at, vidx.len(), nm, &b, 0).map_err(SynthError::Value)?;
                // (models_conv * w[:, None]).sum(axis=0): rows accumulated in order
                let mut model = vec![0.0f64; wl.len()];
                for j in 0..nm {
                    for i in 0..wl.len() {
                        let t = mc[j * wl.len() + i] * w[j];
                        model[i] = if j == 0 { t } else { model[i] + t };
                    }
                }
                let terms: Vec<f64> = vidx.iter().map(|&p| { let r = model[p] - fl[p]; (r * r) / (sg[p] * sg[p]) }).collect();
                let x = crate::npcompat::np_sum(&terms) / (nvalid - 1.0);
                self.coeffs_sigma_chain.push(w);
                self.chi_sq_sigma_chain.push(x);
                self.sigma_chain.push(losvd);
                self.plot_last_check(&s.sel_nl_wl)?;
            }
            let r1 = rng.random_sample();
            let r2 = rng.random_sample();
            sigma = PyNum::Float(sigma.f() + d.f() * (r1 - 0.25 * r2));
            let r3 = rng.random_sample();
            let frac = if guided { 0.2 } else { 0.15 };
            d = PyNum::Float(d.f() * (1.0 + frac * r3));
        }
        if self.chi_sq_sigma_chain.is_empty() {
            return Err(SynthError::Value("ValueError: attempt to get argmin of an empty sequence".into()));
        }
        let ch = &self.chi_sq_sigma_chain;
        let mut k = 0;
        for i in 1..ch.len() { if ch[k].is_nan() { break; } if ch[i].is_nan() || ch[i] < ch[k] { k = i; } }
        self.best_coeffs_sigma = self.coeffs_sigma_chain[k].clone();
        self.best_chi_sq_sigma = self.chi_sq_sigma_chain[k];
        self.best_sigma = self.sigma_chain[k];
        if self.sigma_inst.is_none() { self.best_sigma = PyNum::Float(self.best_sigma.f() * wl_cent / C); }
        self.e_sigma = Some(ds);
        self.plot_gt0()?;
        Ok(())
    }

    /// `_fit_sigma_rnd(guided, ssp=None, calc_coeffs=True, medres_merit)` on `self.models_nl_fit`.
    fn fit_sigma_rnd(&mut self, rng: &mut LegacyRandomState, guided: bool, medres: bool) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::fit_sigma_rnd");
        let mut ssp = self.take_lib(Lib::NlFit);
        let r = self.fit_sigma_rnd_inner(rng, &mut ssp, guided, medres);
        self.put_lib(Lib::NlFit, ssp);
        r
    }

    fn fit_sigma_rnd_inner(&mut self, rng: &mut LegacyRandomState, ssp: &mut StellarModels, guided: bool, medres: bool) -> Result<(), SynthError> {
        pv("", self.verbose);
        if medres {
            // print_verbose(..., verbose=self.full_verbose, level=0)
            let _ = print_verbose("- using median(abs(res/(np.abs(res) + obs))) as merit function", Verbose::Int(self.full_verbose), 0, "\n");
        }
        let s = self.spectra.clone().unwrap();
        let sel = s.sel_nl_wl.clone();
        let pick = |v: &[f64]| -> Vec<f64> { v.iter().zip(&sel).filter(|p| *p.1).map(|p| *p.0).collect() };
        let (msk_flux, msk_sigma) = (pick(&s.raw_flux), pick(&s.raw_sigma_flux));
        let usable: Vec<bool> = msk_flux.iter().zip(&msk_sigma).map(|(f, e)| f.is_finite() && e.is_finite() && *e > 0.0).collect();
        let mut profile: Vec<(f64, f64)> = Vec::new();
        let record = |profile: &mut Vec<(f64, f64)>, sigma: f64, model: &[f64]| {
            let m: Vec<f64> = model.iter().zip(&usable).filter(|p| *p.1).map(|p| *p.0).collect();
            let mut chi = f64::NAN;
            if !m.is_empty() && m.iter().all(|x| x.is_finite()) {
                let res: Vec<f64> = (0..msk_flux.len()).filter(|&i| usable[i]).zip(&m).map(|(i, mm)| (msk_flux[i] - mm) / msk_sigma[i]).collect();
                chi = crate::ssp::np_dot_vec(&res, &res);
            }
            profile.push((sigma, chi));
        };
        let medcalc = |model_now: &[f64]| -> f64 {
            let mut r: Vec<f64> = (0..s.raw_flux.len()).filter(|&i| sel[i]).map(|i| s.raw_flux[i] - model_now[i]).collect();
            for (x, f) in r.iter_mut().zip(&msk_flux) { *x = *x / (x.abs() + f); if !x.is_finite() { *x = 0.0; } }
            let a: Vec<f64> = r.iter().map(|x| x.abs()).collect();
            pdl_stats(&a)[2]
        };
        let (smin, smax, ds) = (self.cfk("min_sigma")?, self.cfk("max_sigma")?, self.cfk("delta_sigma")?);
        let mut delta_sigma = ds;
        let nm1 = ssp.n_models as i64 + 1;
        // broad loop
        let mut sigma = smin;
        let mut d = ds;
        while sigma.f() < smax.f() {
            let skip = self.cfx.strict_sigma_bounds && sigma.f() < smin.f();
            if !skip {
                self.n_loops_sigma += 1;
                self.n_loops_nl_fit += 1;
                delta_sigma = d;
                let coeffs = self.best_coeffs_sigma.clone();
                let (z, av) = (self.best_redshift.f(), self.best_av.f());
                let model_now = ssp.get_model_from_coeffs(&coeffs, &s.raw_wave, sigma.f(), z, av, self.sigma_inst, self.r_v, self.extlaw.as_deref())
                    .map_err(models_err)?.0;
                let msk_model = pick(&model_now);
                let mut chi_sq = calc_chi_sq(&msk_flux, &msk_model, &msk_sigma, nm1).0;
                if medres { chi_sq = medcalc(&model_now); }
                record(&mut profile, sigma.f(), &msk_model);
                self.coeffs_sigma_chain.push(coeffs.clone());
                self.chi_sq_sigma_chain.push(chi_sq);
                self.sigma_chain.push(sigma);
                self.plot_last_check(&sel)?;
                if self.sigma_chain.len() > 1 && chi_sq < self.best_chi_sq_sigma {
                    self.best_chi_sq_sigma = chi_sq;
                    self.best_coeffs_sigma = coeffs;
                    self.best_sigma = sigma;
                }
            }
            // p + d * (np.random.rand() - 0.25 * np.random.rand()), then the delta update
            let r1 = rng.random_sample();
            let r2 = rng.random_sample();
            sigma = PyNum::Float(sigma.f() + d.f() * (r1 - 0.25 * r2));
            let r3 = rng.random_sample();
            let frac = if guided { 0.2 } else { 0.15 };
            d = PyNum::Float(d.f() * (1.0 + frac * r3));
        }
        self.e_sigma = Some(delta_sigma);
        self.plot_gt0()?;
        // narrow loop
        let mut n_loops = 0i64;
        let smooth_cont = self.sigma_inst.is_none();
        let bs = self.best_sigma.f();
        let mut min_s = PyNum::Float(bs - 1.5 * ds.f());
        let mut max_s = PyNum::Float(bs + 1.5 * ds.f());
        if self.cfx.strict_sigma_bounds {
            if !(min_s.f() > smin.f()) { min_s = smin; }
        } else if min_s.f() <= 0.0 {
            min_s = PyNum::Float(10.0);
        }
        if max_s.f() > smax.f() { max_s = smax; }
        let mut d = 0.33 * ds.f();
        let mut sigma = min_s;
        while sigma.f() < max_s.f() {
            self.n_loops_sigma += 1;
            self.n_loops_nl_fit += 1;
            n_loops += 1;
            let (z, av) = (self.best_redshift.f(), self.best_av.f());
            let (coeffs, mut chi_sq, msk_model) = self.fit_wls_with(ssp, z, sigma.f(), av, smooth_cont, Some(sel.clone()))?;
            if medres {
                let model_now = crate::ssp::np_dot_vec_mat(&coeffs, &ssp.flux_models_obsframe_dust, coeffs.len(), s.raw_wave.len());
                chi_sq = medcalc(&model_now);
            }
            record(&mut profile, sigma.f(), &msk_model);
            self.coeffs_sigma_chain.push(coeffs.clone());
            self.chi_sq_sigma_chain.push(chi_sq);
            self.sigma_chain.push(sigma);
            self.plot_last_check(&sel)?;
            if guided && n_loops == 1 {
                self.best_sigma = sigma; self.best_chi_sq_sigma = chi_sq; self.best_coeffs_sigma = coeffs.clone();
            }
            if chi_sq < self.best_chi_sq_sigma {
                self.best_sigma = sigma; self.best_chi_sq_sigma = chi_sq; self.best_coeffs_sigma = coeffs;
            }
            sigma = PyNum::Float(sigma.f() + d);
            let r = rng.random_sample();
            d = if guided { d + 0.05 * d * r } else { d * (1.0 + 0.05 * r) };
        }
        self.best_sigma = match self.best_sigma { PyNum::Int(i) => PyNum::Int(i.abs()), PyNum::Float(x) => PyNum::Float(x.abs()) };
        self.e_sigma = Some(PyNum::Float(sigma_profile_error(&profile, true)));
        self.plot_gt0()?;
        Ok(())
    }

    // ---------------------------------------------------------------- AV
    fn get_last_av(&self) -> Result<PyNum, SynthError> { match self.av_chain.last() { Some(v) => Ok(*v), None => self.cfk("AV") } }
    fn get_last_chi_sq_av(&self) -> f64 { self.chi_sq_av_chain.last().copied().unwrap_or(1e12) }
    fn get_last_coeffs_av(&self) -> Vec<f64> {
        self.coeffs_av_chain.last().cloned().unwrap_or_else(|| vec![0.0; self.models_nl_fit.n_models]) }

    /// `_fit_AV(ssp=None)` on `self.models_nl_fit`.
    pub fn fit_av(&mut self, rng: &mut LegacyRandomState) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::fit_av");
        let mut ssp = self.take_lib(Lib::NlFit);
        let r = self.fit_av_inner(rng, &mut ssp);
        self.put_lib(Lib::NlFit, ssp);
        r
    }

    fn fit_av_inner(&mut self, rng: &mut LegacyRandomState, ssp: &mut StellarModels) -> Result<(), SynthError> {
        self.best_chi_sq_av = self.get_last_chi_sq_av();
        let mut force_update = true;
        let (amin, amax, da) = (self.cfk("min_AV")?, self.cfk("max_AV")?, self.cfk("delta_AV")?);
        let sel = self.spectra.as_ref().unwrap().sel_av.clone();
        let mut av = amin;
        while av.f() < amax.f() {
            self.n_loops_av += 1;
            self.n_loops_nl_fit += 1;
            let (z, sg) = (self.best_redshift.f(), self.best_sigma.f());
            let (coeffs, chi_sq, _) = self.fit_wls_with(ssp, z, sg, av.f(), false, Some(sel.clone()))?;
            self.coeffs_av_chain.push(coeffs.clone());
            self.chi_sq_av_chain.push(chi_sq);
            self.av_chain.push(av);
            self.plot_last_check(&sel)?;
            if force_update && chi_sq < self.best_chi_sq_av {
                self.best_chi_sq_av = chi_sq;
                self.best_coeffs_av = coeffs.clone();
                self.best_av = av;
            }
            if self.chi_sq_av_chain.len() > 2 {
                let n = self.chi_sq_av_chain.len();
                let (fa, fb, fc) = (self.chi_sq_av_chain[n - 3], self.chi_sq_av_chain[n - 2], self.chi_sq_av_chain[n - 1]);
                if fb < fa && fb < fc && fb <= self.best_chi_sq_av {
                    let xs: Vec<f64> = self.av_chain.iter().map(|v| v.f()).collect();
                    let (pav, _) = hyperbolic_fit_par_py(&xs, &self.chi_sq_av_chain);
                    self.best_chi_sq_av = fb;
                    self.best_coeffs_av = coeffs;
                    self.best_av = pav;
                    force_update = false;
                }
            }
            // x + d * np.random.random_sample(2)[0]: two draws, the first is used
            let r0 = rng.random_sample();
            let _ = rng.random_sample();
            av = PyNum::Float(av.f() + da.f() * r0);
        }
        let last_av = self.get_last_av()?;
        let chi = self.get_last_chi_sq_av();
        let ba = self.best_av;
        let mut e = if last_av.f() != ba.f() {
            let slope = (chi.sqrt() - self.best_chi_sq_av.sqrt()) / (last_av.f() - ba.f());
            if slope > 0.0 { PyNum::Float((ba.f() / slope / 3.0).abs()) } else { da }
        } else { da };
        if e.f() < 0.25 * da.f() { e = PyNum::Float(da.f() * 0.5); }
        if e.f() < 0.0001 || e.f().is_nan() { e = PyNum::Float(da.f() * 0.5); }
        self.e_av = Some(e);
        self.plot_gt0()?;
        Ok(())
    }

    /// The fitting block of `auto_rsp_elines_single_main` for a valid spectrum, up to the second
    /// `calc_SN_norm_window()`: `SPS_AV = deepcopy(SPS)`, the kinematic fit inside the bare `try/except`,
    /// the AV fit on `bin_AV`-binned non-linear templates, and the report.
    pub fn driver_kin_av(&mut self, rng: &mut LegacyRandomState, is_guided_sigma: bool, fit_sigma_rnd: bool, medres: bool,
                         bin_av: usize, verbose: i64, full_verbose: i64) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::driver_kin_av");
        let mut sps_av = self.clone();
        pv("-> NL kin fitting", verbose);
        match self.non_linear_fit_kin(rng, is_guided_sigma, fit_sigma_rnd, medres, false) {
            Ok(()) => {}
            Err(e @ SynthError::Unsupported(_)) => return Err(e),
            Err(_) => {
                pv("-> NL kin not fitted", verbose);
                let none_fmt = || SynthError::Type("TypeError: unsupported format string passed to NoneType.__format__".into());
                self.best_redshift = self.cfk("redshift")?;
                self.e_redshift = Some(PyNum::Float(0.0));
                pv(&format!("- Redshift: {} +- {}", fmt_f(self.best_redshift, 8), fmt_f(PyNum::Float(0.0), 8)), verbose);
                self.best_sigma = self.cfk("sigma")?;
                self.e_sigma = Some(PyNum::Float(f64::NAN));
                pv(&format!("- Sigma:    {} +- {}", fmt_f(self.best_sigma, 8), "nan"), verbose);
                let _ = none_fmt;
            }
        }
        let dav = self.cfk("delta_AV")?;
        if dav.f() > 0.0 {
            pv("# Fitting Av", full_verbose);
            sps_av.models_nl_fit = bin_array_nanmean(&self.models_nl_fit, bin_av);
            sps_av.multi_av()?;
            sps_av.fitting_init()?;
            sps_av.ssp_init()?;
            sps_av.fit_av(rng)?;
            self.best_chi_sq_nl_fit = sps_av.get_last_chi_sq_av();
            self.best_coeffs_nl_fit = sps_av.get_last_coeffs_av();
            self.best_av = sps_av.best_av;
            self.e_av = sps_av.e_av;
        }
        let e = self.e_av.ok_or_else(|| SynthError::Type("TypeError: unsupported format string passed to NoneType.__format__".into()))?;
        pv(&format!("- AV:       {} +- {}", fmt_f(self.best_av, 8), fmt_f(e, 8)), verbose);
        self.calc_sn_norm_window()
    }

    // ---------------------------------------------------------------- gas
    fn get_last_coeffs_ssp(&self) -> Vec<f64> {
        self.coeffs_ssp_chain.last().cloned().unwrap_or_else(|| vec![0.0; self.models_nl_fit.n_models]) }

    /// `gas_fit(ratio)`.
    pub fn gas_fit(&mut self, rng: &mut LegacyRandomState, ratio: bool) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::gas_fit");
        let c = self.get_last_coeffs_ssp();
        let model_min = self.get_best_model_from_coeffs(Lib::Models, &c)?;
        if self.sn_norm_window.f() > 10.0 { self.subtract_continuum(&model_min)?; }
        self.el_fit(rng, &model_min, 1, true)?;
        let s = self.spectra.as_mut().unwrap();
        s.raw_flux_no_gas = s.orig_flux.iter().zip(&s.raw_model_elines).map(|(a, b)| a - b).collect();
        let y_ratio = if !ratio { self.ratio_master.clone() } else { self.rescale(&model_min)? };
        let s = self.spectra.as_mut().unwrap();
        // np.where(y > 0, np.divide(x, y, where=y != 0), x): the uninitialised entries (y == 0) are discarded
        s.orig_flux_ratio = s.orig_flux.iter().zip(&y_ratio).map(|(&x, &y)| if y > 0.0 { x / y } else { x }).collect();
        s.raw_flux_no_gas = s.raw_flux_no_gas.iter().zip(&y_ratio).map(|(&x, &y)| if y > 0.0 { x / y } else { x }).collect();
        Ok(())
    }

    /// `_subtract_continuum(model, ratio_range=0.2, ratio_std=0.02)`.
    fn subtract_continuum(&mut self, model: &[f64]) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::subtract_continuum");
        // D8 owner decision of 25 Dec 2026 (get_ratio / SPS_subtract_continuum), extended on 31 Dec 2026 to this third
        // copy of the expression: where the model is <= 0 (or NaN) the ratio is exactly 1,
        // np.divide(res, model, out=np.zeros_like(res), where=model > 0) + 1. Python 2.1.6 leaves those entries
        // uninitialised; Rust refused the fibre before.
        let s = self.spectra.as_ref().unwrap();
        let ratio: Vec<f64> = s.raw_flux.iter().zip(model).map(|(f, m)| if *m > 0.0 { (f - m) / m + 1.0 } else { 0.0 + 1.0 }).collect();
        let sm = match self.sigma_mean { None => { self.sigma_mean = Some(PyNum::Int(1)); 1.0 } Some(v) => v.f() };
        let s = self.spectra.as_ref().unwrap();
        let y_ratio = ratio_spline(&s.raw_wave, &ratio, 7.0, sm, true)?;
        let sel: Vec<f64> = (0..y_ratio.len()).filter(|&i| s.sel_norm_window[i] && model[i] > 0.0).map(|i| y_ratio[i]).collect();
        let st = pdl_stats(&sel);
        if st[0] > 1.0 - 0.2 && st[0] < 1.0 + 0.2 && st[1] > 0.02 {
            let s = self.spectra.as_mut().unwrap();
            for i in 0..y_ratio.len() {
                let y = y_ratio[i];
                if y > st[3] - st[1] && y < st[3] + st[1] && y != 0.0 {
                    s.raw_flux[i] /= y;
                    s.orig_flux[i] /= y;
                }
            }
        }
        Ok(())
    }

    /// `_EL_fit(model_min, half_range_sysvel=120, correct_wl_range, guide_vel)`.
    fn el_fit(&mut self, rng: &mut LegacyRandomState, model_min: &[f64], correct_wl_range: i64, guide_vel: bool) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::el_fit");
        use crate::fit_elines::{fit_elines_main, ElinesFit, ElinesError, FitElinesOpts};
        let mut cwr = correct_wl_range;
        if cwr > 2 {
            pv(&format!("{}: [StPopSynth._EL_fit()]: {cwr}: correct mode not recognized. Setting up to zero.",
                        self.argv0.rsplit('/').next().unwrap_or("")), self.verbose);
            cwr = 0;
        }
        if cwr == 2 { return Err(SynthError::Unsupported("_EL_fit correct_wl_range=2".into())); }
        self.systemic_velocity = C * self.best_redshift.f();
        let n = self.spectra.as_ref().unwrap().raw_wave.len();
        self.spectra.as_mut().unwrap().raw_model_elines = vec![0.0; n];
        self.n_models_elines = 0;
        if !self.fit_gas { return Ok(()); }
        pv("Gas fit...", self.verbose);
        let mut model_elines = vec![0.0; n];
        let mut n_models = 0i64;
        let nsys = self.config.systems.len().min(self.config.systems_config.len());
        if self.systems_el.len() < self.config.systems.len() { self.systems_el.resize(self.config.systems.len(), None); }
        for i_s in 0..nsys {
            let els = self.config.systems[i_s].clone();
            let cfg = self.config.systems_config[i_s].clone();
            let (mut sw, mut ew) = (els.start_w, els.end_w);
            if cwr > 0 {
                let zf = py_add(PyNum::Int(1), self.best_redshift);
                sw = py_mul(sw, zf);
                ew = py_mul(ew, zf);
            }
            n_models += cfg.types.iter().filter(|t| t.as_str() != "poly1d").count() as i64;
            let s = self.spectra.as_ref().unwrap();
            let flux_el: Vec<f64> = s.orig_flux.iter().zip(model_min).map(|(a, b)| a - b).collect();
            let sel_range = trim_opt(&s.raw_wave, (Some(sw.f()), Some(ew.f())))?;
            let mut sel_masks = vec![true; n];
            if let Some(mf) = &els.mask_file {
                if Path::new(mf).is_file() {
                    let t = loadtxt(Path::new(mf), None).map_err(io_err)?;
                    sel_masks = sel_waves(Some(&t), &s.raw_wave).map_err(io_err)?;
                }
            }
            let keep: Vec<usize> = (0..n).filter(|&i| sel_range[i] && sel_masks[i]).collect();
            let w: Vec<f64> = keep.iter().map(|&i| s.raw_wave[i]).collect();
            let f: Vec<f64> = keep.iter().map(|&i| flux_el[i]).collect();
            let e: Vec<f64> = keep.iter().map(|&i| s.raw_sigma_flux[i]).collect();
            let o = FitElinesOpts {
                run_mode: "BOTH".into(), n_mc: 30, n_loops: 5, fine_search: false, vel_mask: Some(1), vel_fixed: Some(1),
                vel_guide: if guide_vel { Some(self.systemic_velocity) } else { None }, vel_guide_half_range: 120.0,
                redefine_max: true, max_factor: 2.0, redefine_min: true, min_factor: 0.01 * 1.2, update_config_frac_range: 0.25,
                plot: self.plot.unwrap_or(0), verbose: self.verbose == 1, ..FitElinesOpts::default()
            };
            let el = fit_elines_main(&w, &f, &e, &cfg, &o, rng).map_err(|x| match x {
                ElinesError::VerboseUnsupported => SynthError::Unsupported("verbose fit_elines_main".into()),
                ElinesError::Rnd(crate::emission_rnd_fit::FitError::Value(m)) => SynthError::Value(m),
                other => SynthError::Value(format!("{other:?}")) })?;
            let (ecfg, latest, mean) = match &el {
                ElinesFit::Rnd(r) => (&r.config, &r.latest_fit, &r.final_fit_params_mean),
                ElinesFit::Lm(l) => (&l.config, &l.latest_fit, &l.final_fit_params_mean),
            };
            let s = self.spectra.as_ref().unwrap();
            let m = crate::emission_lines::create_system_model(ecfg, latest, &s.raw_wave, false, true, Some(mean))
                .map_err(|x| SynthError::Value(format!("{x:?}")))?;
            for (a, b) in model_elines.iter_mut().zip(&m) { *a += b; }
            self.systems_el[i_s] = Some(el);
        }
        self.spectra.as_mut().unwrap().raw_model_elines = model_elines;
        pv("Gas fit... DONE!", self.verbose);
        self.n_models_elines = n_models;
        Ok(())
    }

    /// `_rescale(model_min, ratio_range=0.2, ratio_std=0.02)`.
    fn rescale(&mut self, model_min: &[f64]) -> Result<Vec<f64>, SynthError> {
        let mut y_ratio = self.ratio_master.clone();
        if self.sn_norm_window.f() > 10.0 {
            let s = self.spectra.as_ref().unwrap();
            let joint: Vec<f64> = model_min.iter().zip(&s.raw_model_elines).map(|(a, b)| a + b).collect();
            if joint.iter().any(|&m| m == 0.0) {
                return Err(SynthError::Unsupported("D8: np.divide(res, joint, where=joint != 0) without out= in _rescale".into()));
            }
            let res_joint: Vec<f64> = (0..joint.len()).map(|i| (s.raw_flux[i] - model_min[i]) - s.raw_model_elines[i]).collect();
            let ratio: Vec<f64> = res_joint.iter().zip(&joint).map(|(r, m)| r / m + 1.0).collect();
            let sm = self.sigma_mean.ok_or_else(|| SynthError::Type("TypeError: unsupported operand type(s) for *: 'float' and 'NoneType'".into()))?.f();
            y_ratio = ratio_spline(&s.raw_wave, &ratio, 5.0, sm, false)?;
            let sel: Vec<f64> = (0..y_ratio.len()).filter(|&i| s.sel_norm_window[i] && model_min[i] > 0.0).map(|i| y_ratio[i]).collect();
            let st = pdl_stats(&sel);
            if st[0] > 1.0 - 0.2 && st[0] < 1.0 + 0.2 && st[1] > 0.02 {
                if self.spec_id == Some(0) { self.ratio_master = y_ratio.clone(); } else { y_ratio = self.ratio_master.clone(); }
            } else {
                y_ratio = self.ratio_master.clone();
            }
        }
        Ok(y_ratio)
    }

    // ---------------------------------------------------------------- RSP Monte Carlo fit
    /// `fit_WLS_invmat_MC(ssp=self.models, n_MC)` with the best parameters and `sel_wl`.
    fn fit_wls_invmat_mc(&mut self, rng: &mut LegacyRandomState, n_mc: usize) -> Result<(Vec<Vec<f64>>, Vec<f64>), SynthError> { let _prof = crate::prof::scope("synthesis::fit_wls_invmat_mc");
        let mut ssp = self.take_lib(Lib::Models);
        let r = self.fit_wls_invmat_mc_inner(rng, &mut ssp, n_mc);
        self.put_lib(Lib::Models, ssp);
        r
    }

    fn fit_wls_invmat_mc_inner(&self, rng: &mut LegacyRandomState, ssp: &mut StellarModels, n_mc: usize) -> Result<(Vec<Vec<f64>>, Vec<f64>), SynthError> {
        let s = self.spectra.as_ref().unwrap();
        let sel = s.sel_wl.clone();
        if s.raw_wave.len() < 2 { return Err(SynthError::Value("ValueError: zero-size array to reduction operation minimum which has no identity".into())); }
        let (z, sg, av) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f());
        ssp.to_observed(&s.raw_wave, self.sigma_inst, sg, z, None).map_err(models_err)?;
        let rest: Vec<f64> = s.raw_wave.iter().map(|w| w / (1.0 + z)).collect();
        ssp.apply_dust_to_flux_models_obsframe(&rest, av, self.r_v, self.extlaw.as_deref()).map_err(models_err)?;
        let pick = |v: &[f64]| -> Vec<f64> { v.iter().zip(&sel).filter(|p| *p.1).map(|p| *p.0).collect() };
        let n = s.raw_wave.len();
        let rows: Vec<Vec<f64>> = ssp.flux_models_obsframe_dust.chunks(n).map(pick).collect();
        let (msk_sigma, msk_flux) = (pick(&s.raw_sigma_flux), pick(&s.raw_flux_no_gas));
        let mut coeffs = Vec::with_capacity(n_mc);
        let mut chis = Vec::with_capacity(n_mc);
        for _ in 0..n_mc {
            let rnd = rng.randn(msk_flux.len());
            let pert: Vec<f64> = (0..msk_flux.len()).map(|i| msk_flux[i] + rnd[i].clamp(-1.0, 1.0) * msk_sigma[i]).collect();
            let (c, chi, _) = fit_wls_invmat_default(&pert, &msk_sigma, &rows).map_err(|e| SynthError::Wls(format!("{e:?}")))?;
            coeffs.push(c);
            chis.push(chi);
        }
        Ok((coeffs, chis))
    }

    /// `_calc_coeffs_MC(ssp=self.models, coeffs_MC, chi_sq_MC, models_MC)`; `coeffs_MC` is normalised in place
    /// (the chain entries appended by `rsp_fit` are views of it). Returns `chi_sq_min_now`.
    fn calc_coeffs_mc(&mut self, coeffs_mc: &mut [Vec<f64>], chi_sq_mc: &[f64]) -> Result<f64, SynthError> { let _prof = crate::prof::scope("synthesis::calc_coeffs_mc");
        let mut ssp = self.take_lib(Lib::Models);
        let r = self.calc_coeffs_mc_inner(&mut ssp, coeffs_mc, chi_sq_mc);
        self.put_lib(Lib::Models, ssp);
        r
    }

    fn calc_coeffs_mc_inner(&mut self, ssp: &mut StellarModels, coeffs_mc: &mut [Vec<f64>], chi_sq_mc: &[f64]) -> Result<f64, SynthError> {
        let wn = ssp.wavenorm.clone();
        let corr = match (&wn, self.best_redshift) {
            (crate::pyfits::Value::Int(w) | crate::pyfits::Value::NpInt(w), PyNum::Int(z)) => (w * (1 + z)) as f64,
            _ => value_f64(&wn)? * (1.0 + self.best_redshift.f()),
        };
        let (l, r) = (corr - 45.0, corr + 45.0);
        let (z, sg, av) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f());
        {
            let s = self.spectra.as_mut().unwrap();
            s.sel_norm_window = s.raw_wave.iter().map(|&w| w > l && w < r).collect();
        }
        let s = self.spectra.as_ref().unwrap().clone();
        ssp.to_observed(&s.raw_wave, self.sigma_inst, sg, z, None).map_err(models_err)?;
        let rest: Vec<f64> = s.raw_wave.iter().map(|w| w / (1.0 + z)).collect();
        ssp.apply_dust_to_flux_models_obsframe(&rest, av, self.r_v, self.extlaw.as_deref()).map_err(models_err)?;
        let nm = ssp.n_models;
        let nw = s.raw_wave.len();
        let dust = ssp.flux_models_obsframe_dust.clone();
        let mut coeffs_input_zero = vec![0.0; nm];
        let mut coeffs_rms = vec![0.0; nm];
        let mut best_coeffs = vec![0.0; nm];
        let mut best_coeffs_rms = vec![0.0; nm];
        let mut model_ssp_min = vec![0.0; nw];
        let mut chi_sq_min_now = 1e12;
        let mut out_coeffs: Vec<Vec<f64>> = Vec::new();
        let n_mc = coeffs_mc.len();
        if coeffs_mc.iter().flatten().any(|&c| c != 0.0) {
            // coeffs_MC.sum(axis=0): sequential over the rows
            let mut coeffs_input = coeffs_mc[0].clone();
            for row in coeffs_mc.iter().skip(1) { for (a, b) in coeffs_input.iter_mut().zip(row) { *a += b; } }
            let norm = np_sum(&coeffs_input);
            for a in coeffs_input.iter_mut() { *a /= norm; }
            coeffs_input_zero = coeffs_input.clone();
            for row in coeffs_mc.iter_mut() { for a in row.iter_mut() { *a /= norm; } }
            coeffs_rms = (0..nm).map(|j| {
                let col: Vec<f64> = coeffs_mc.iter().map(|r| r[j]).collect();
                let m = nanmean_1d(&col);
                let sq: Vec<f64> = col.iter().map(|c| { let d = c - m; d * d }).collect();
                (nansum_1d(&sq) / (col.len() as f64 - 1.0)).sqrt()
            }).collect();
            let mut i_mc = 0usize;
            let mut ini_cat = 0usize;
            let mut fact_q = 0.0f64;
            let mut chi_sq_cat = vec![0.0; n_mc];
            let mut coeffs_cat = vec![vec![0.0; nm]; n_mc];
            let mut model_cat = vec![vec![0.0; nw]; n_mc];
            for _j in 0..n_mc {
                if i_mc == 0 { fact_q = 0.0; } else if i_mc == 1 { fact_q = 1.0; }
                i_mc += 1;
                let mut coeffs_now: Vec<f64> = if i_mc > 1 {
                    coeffs_input_zero.iter().zip(&coeffs_rms).map(|(a, r)| (a + 2.0 * fact_q * r).clamp(0.0, 1.0)).collect()
                } else { coeffs_input.clone() };
                let sum = np_sum(&coeffs_now);
                for a in coeffs_now.iter_mut() { *a /= sum; }
                let mut model_now = crate::ssp::np_dot_vec_mat(&coeffs_now, &dust, nm, nw);
                let nwin: Vec<usize> = (0..nw).filter(|&i| s.sel_norm_window[i]).collect();
                let keep: Vec<usize> = nwin.iter().copied().filter(|&i| s.raw_flux_no_gas[i] > 0.0 && model_now[i] > 0.0).collect();
                let mf: Vec<f64> = keep.iter().map(|&i| s.raw_flux_no_gas[i]).collect();
                let mm: Vec<f64> = keep.iter().map(|&i| model_now[i]).collect();
                let med_m = np_median(&mm);
                let med_norm = if med_m != 0.0 { np_median(&mf) / med_m } else { 1.0 };
                for x in model_now.iter_mut() { *x *= med_norm; }
                let m: Vec<usize> = (0..nw).filter(|&i| s.raw_flux_no_gas[i] != 0.0 && model_now[i] != 0.0 && s.raw_sigma_flux[i] != 0.0 && s.sel_wl[i]).collect();
                let fo: Vec<f64> = m.iter().map(|&i| s.raw_flux_no_gas[i]).collect();
                let fm: Vec<f64> = m.iter().map(|&i| model_now[i]).collect();
                let ef: Vec<f64> = m.iter().map(|&i| s.raw_sigma_flux[i]).collect();
                let chi_sq = calc_chi_sq(&fo, &fm, &ef, 0).0;
                if chi_sq < 1.1 * chi_sq_min_now {
                    coeffs_input = coeffs_now.clone();
                    fact_q *= 0.95;
                    if chi_sq < chi_sq_min_now { chi_sq_min_now = chi_sq; }
                    best_coeffs = coeffs_now.clone();
                    chi_sq_cat[ini_cat] = chi_sq;
                    coeffs_cat[ini_cat] = coeffs_now;
                    model_cat[ini_cat] = model_now;
                    ini_cat += 1;
                }
            }
            let mut sum_w = PyNum::Int(0);
            let mut out_model = vec![0.0; nw];
            for i in 0..ini_cat {
                let c = chi_sq_cat[i];
                if c < 1.1 * chi_sq_min_now {
                    for (o, m) in out_model.iter_mut().zip(&model_cat[i]) { *o += m / c; }
                    out_coeffs.push(coeffs_cat[i].clone());
                    sum_w = PyNum::Float(sum_w.f() + 1.0 / c);
                }
            }
            if out_coeffs.is_empty() || out_coeffs.iter().flatten().all(|x| x.is_nan()) {
                if !best_coeffs.iter().all(|&b| b == 0.0) {
                    return Err(SynthError::Unsupported("_calc_coeffs_MC: out_coeffs replaced by the 1-D coeffs_input_zero".into()));
                }
            }
            if sum_w.f() == 0.0 {
                let mut k = 0;
                for i in 1..chi_sq_mc.len() { if chi_sq_mc[i] < chi_sq_mc[k] || (chi_sq_mc[i].is_nan() && !chi_sq_mc[k].is_nan()) { k = i; } }
                model_ssp_min = crate::ssp::np_dot_vec_mat(&coeffs_mc[k], &dust, nm, nw);
            } else {
                let w = sum_w.f();
                model_ssp_min = out_model.iter().map(|o| o / w).collect();
            }
        }
        let orig;
        if best_coeffs.iter().all(|&b| b == 0.0) {
            orig = vec![0.0; nm];
        } else {
            orig = best_coeffs.clone();
            let k = out_coeffs.len() as f64;
            // out_coeffs.mean(axis=0) and .std(axis=0): sequential row sums
            let mut mean = out_coeffs[0].clone();
            for r in out_coeffs.iter().skip(1) { for (a, b) in mean.iter_mut().zip(r) { *a += b; } }
            for a in mean.iter_mut() { *a /= k; }
            let mut var: Vec<f64> = out_coeffs[0].iter().zip(&mean).map(|(x, m)| (x - m) * (x - m)).collect();
            for r in out_coeffs.iter().skip(1) { for ((a, x), m) in var.iter_mut().zip(r).zip(&mean) { *a += (x - m) * (x - m); } }
            let sd: Vec<f64> = var.iter().map(|v| (v / k).sqrt()).collect();
            best_coeffs = mean;
            best_coeffs_rms = sd.iter().zip(&coeffs_rms).map(|(a, b)| (a * a + b * b).sqrt()).collect();
        }
        let mut norm = np_sum(&best_coeffs);
        if norm == 0.0 { norm = 1.0; }
        self.mc.coeffs_norm = best_coeffs.iter().map(|c| c / norm).collect();
        self.mc.min_coeffs_norm = orig.iter().map(|c| c / norm).collect();
        self.mc.coeffs_input_mc = coeffs_input_zero;
        self.mc.coeffs_input_mc_rms = coeffs_rms;
        self.mc.coeffs_ssp_mc = best_coeffs;
        self.mc.coeffs_ssp_mc_rms = best_coeffs_rms;
        self.mc.orig_best_coeffs = orig;
        let s = self.spectra.as_mut().unwrap();
        s.model_ssp_min_uncorr = model_ssp_min.clone();
        s.model_ssp_min = model_ssp_min;
        Ok(chi_sq_min_now)
    }

    /// `StellarSynthesis.rsp_fit(n_MC)`.
    pub fn rsp_fit(&mut self, rng: &mut LegacyRandomState, n_mc: usize) -> Result<f64, SynthError> { let _prof = crate::prof::scope("synthesis::rsp_fit");
        let (mut coeffs_mc, chi_sq_mc) = self.fit_wls_invmat_mc(rng, n_mc)?;
        let base = self.coeffs_ssp_chain.len();
        for i in 0..n_mc { self.update_ssp_parameters(coeffs_mc[i].clone(), chi_sq_mc[i]); }
        let chi_sq = self.calc_coeffs_mc(&mut coeffs_mc, &chi_sq_mc)?;
        // the chain entries are views of coeffs_MC: they see the in-place normalisation
        for i in 0..n_mc { self.coeffs_ssp_chain[base + i] = coeffs_mc[i].clone(); }
        let s = self.spectra.as_mut().unwrap();
        let n = s.raw_wave.len();
        let res_ssp: Vec<f64> = (0..n).map(|i| s.raw_flux_no_gas[i] - s.model_ssp_min[i]).collect();
        let mut ratio: Vec<f64> = (0..n).map(|i| {
            let m = s.model_ssp_min[i];
            if m == 0.0 { 0.0 } else { let r = s.raw_flux_no_gas[i] / m; if r.is_finite() { r } else { 0.0 } }
        }).collect();
        let sm = self.sigma_mean_of(self.best_sigma);
        self.sigma_mean = Some(sm);
        let smi = py_int_f(sm.f())?;
        let sm_rat = smooth_ratio(&mut ratio, smi as f64, None).map_err(SynthError::Value)?;
        let s = self.spectra.as_mut().unwrap();
        s.model_ssp_min_uncorr = s.model_ssp_min.clone();
        for (m, r) in s.model_ssp_min.iter_mut().zip(&sm_rat) { *m *= r; }
        s.model_joint = (0..n).map(|i| s.model_ssp_min[i] + s.raw_model_elines[i]).collect();
        s.res_joint = (0..n).map(|i| res_ssp[i] - s.raw_model_elines[i]).collect();
        s.res_ssp = res_ssp;
        s.res_ssp_no_corr = (0..n).map(|i| s.orig_flux[i] - s.model_ssp_min_uncorr[i]).collect();
        self.mc_averages();
        Ok(chi_sq)
    }

    /// pyFIT3D `StPopSynt.ssp_fit(n_MC=20)`.
    /// - `fit_WLS_invmat_MC` always runs 20 realisations; only the first `n_MC` update the SSP chain.
    /// - `_calc_coeffs_MC` sees all 20.
    /// - The verbose `coeffs_now` line prints the NumPy array under the print options set by importing pyFIT3D
    ///   modelling/gas.py (precision 4, suppress, linewidth 200).
    /// - The ratio is smoothed with `int(self.sigma_mean)` as stored (not recomputed).
    /// - Then the age/metallicity `_MC_averages` runs.
    pub fn ssp_fit(&mut self, rng: &mut LegacyRandomState, n_mc: usize) -> Result<f64, SynthError> { let _prof = crate::prof::scope("synthesis::ssp_fit");
        let (mut coeffs_mc, chi_sq_mc) = self.fit_wls_invmat_mc(rng, 20)?;
        let base = self.coeffs_ssp_chain.len();
        for i in 0..n_mc {
            if i >= coeffs_mc.len() { return Err(SynthError::Index(format!("IndexError: index {i} is out of bounds for axis 0 with size {}", coeffs_mc.len()))); }
            self.update_ssp_parameters(coeffs_mc[i].clone(), chi_sq_mc[i]);
        }
        let chi_sq = self.calc_coeffs_mc(&mut coeffs_mc, &chi_sq_mc)?;
        for i in 0..n_mc { self.coeffs_ssp_chain[base + i] = coeffs_mc[i].clone(); }
        if self.verbose != 0 {
            pv(&format!("coeffs_now ------------------ {}", crate::np_arrayprint::array_str_f64_opts(&self.mc.coeffs_ssp_mc, 4, true, 200)), self.verbose);
        }
        let s = self.spectra.as_mut().unwrap();
        let n = s.raw_wave.len();
        s.model_ssp_min_uncorr = s.model_ssp_min.clone();
        let res_ssp: Vec<f64> = (0..n).map(|i| s.raw_flux_no_gas[i] - s.model_ssp_min[i]).collect();
        let mut ratio: Vec<f64> = (0..n).map(|i| {
            let m = s.model_ssp_min[i];
            if m == 0.0 { 0.0 } else { let r = s.raw_flux_no_gas[i] / m; if r.is_finite() { r } else { 0.0 } }
        }).collect();
        let sm = self.sigma_mean.ok_or_else(|| SynthError::Type(
            "TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType'".into()))?;
        let smi = match sm { PyNum::Int(i) => i, PyNum::Float(x) => py_int_f(x)? };
        let sm_rat = smooth_ratio(&mut ratio, smi as f64, None).map_err(SynthError::Value)?;
        let s = self.spectra.as_mut().unwrap();
        for (m, r) in s.model_ssp_min.iter_mut().zip(&sm_rat) { *m *= r; }
        // s['raw_model_elines'] exists only after gas_fit
        if s.raw_model_elines.len() != n { return Err(SynthError::Name("KeyError: 'raw_model_elines'".into())); }
        s.model_joint = (0..n).map(|i| s.model_ssp_min[i] + s.raw_model_elines[i]).collect();
        s.res_joint = (0..n).map(|i| res_ssp[i] - s.raw_model_elines[i]).collect();
        s.res_ssp = res_ssp;
        s.res_ssp_no_corr = (0..n).map(|i| s.orig_flux[i] - s.model_ssp_min_uncorr[i]).collect();
        // `self._MC_averages()` resolves by class: lvmdap StellarSynthesis overrides it (TEFF/LOGG/META/ALPHAM)
        if self.fit3d_models.is_some() { self.fit3d_mc_averages()?; } else { self.mc_averages(); }
        Ok(chi_sq)
    }

    /// pyFIT3D `StPopSynt._MC_averages()` on the SSPModels library (`stpopsynt::mc_averages`).
    pub fn fit3d_mc_averages(&mut self) -> Result<(), SynthError> {
        let m = self.fit3d_models.as_ref().ok_or_else(|| SynthError::Unsupported("_MC_averages: not a pyFIT3D StPopSynt".into()))?;
        let r = crate::stpopsynt::mc_averages(m, &self.mc.coeffs_ssp_mc, &self.mc.coeffs_ssp_mc_rms, self.best_av.f());
        self.mc.final_av = r.final_av.clone();
        self.mc.mass_to_light = r.mass_to_light;
        self.fit3d_mc = Some(r);
        Ok(())
    }

    /// pyFIT3D `StPopSynt.non_linear_fit(guide_sigma, fit_sigma_rnd, sigma_rnd_medres_merit, correct_wl_ranges)` on
    /// `self.models_nl_fit`.
    /// - The guided branch prints with `verbose=True`.
    /// - Otherwise redshift, sigma and AV are fitted when their deltas are > 0, and the unconditional
    ///   'Deriving redshift, sigma, AV... DONE!' line is printed.
    /// - The best chi^2/coeffs end as the first fit's.
    pub fn non_linear_fit(&mut self, rng: &mut LegacyRandomState, guide_sigma: bool, fit_sigma_rnd: bool, medres: bool,
                          correct_wl_ranges: bool) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::non_linear_fit");
        let f8 = |x: Option<PyNum>| -> Result<String, SynthError> {
            x.map(|v| fmt_f(v, 8)).ok_or_else(|| SynthError::Type("TypeError: unsupported format string passed to NoneType.__format__".into())) };
        pv("", self.full_verbose);
        pv("-----------------------------------------------------------------------", self.full_verbose);
        pv("--[ BEGIN non-linear fit ]---------------------------------------------", self.full_verbose);
        let mut ssp = self.take_lib(Lib::NlFit);
        let sel_av = match self.spectra.as_ref() { Some(s) => s.sel_av.clone(), None => {
            self.put_lib(Lib::NlFit, ssp);
            return Err(SynthError::Type("TypeError: 'NoneType' object is not subscriptable".into())); } };
        let (z0, s0, a0) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f());
        let first = self.fit_wls_with(&mut ssp, z0, s0, a0, false, Some(sel_av));
        self.put_lib(Lib::NlFit, ssp);
        let (mut coeffs_now, mut chi_sq, _) = first?;
        pv("-[ non-linear fit report ]-----------------------------", self.full_verbose);
        if let Some(ge) = self.guided_errors {
            self.best_redshift = self.cfk("redshift")?;
            self.e_redshift = Some(PyNum::Float(ge[0]));
            println!("- Redshift: {} +- {}", f8(Some(self.best_redshift))?, f8(self.e_redshift)?);
            self.best_sigma = self.cfk("sigma")?;
            self.e_sigma = Some(PyNum::Float(ge[1]));
            println!("- Sigma:    {} +- {}", f8(Some(self.best_sigma))?, f8(self.e_sigma)?);
            self.best_av = self.cfk("AV")?;
            self.e_av = Some(PyNum::Float(ge[2]));
            println!("- AV:       {} +- {}", f8(Some(self.best_av))?, f8(self.e_av)?);
            let z = self.best_redshift;
            self.redshift_correct_masks(z, None, correct_wl_ranges)?;
            self.sigma_mean = Some(self.sigma_mean_of(self.best_sigma));
        } else {
            pv("Deriving redshift, sigma, AV...", self.verbose);
            if self.cfk("delta_redshift")?.f() > 0.0 {
                let mut lib = self.take_lib(Lib::NlFit);
                let r = self.fit_redshift(rng, &mut lib, correct_wl_ranges);
                self.put_lib(Lib::NlFit, lib);
                r?;
                self.best_chi_sq_nl_fit = self.get_last_chi_sq_redshift();
                self.best_coeffs_nl_fit = self.get_last_coeffs_redshift();
            }
            pv(&format!("- Redshift: {} +- {}", f8(Some(self.best_redshift))?, f8(self.e_redshift)?), self.verbose);
            let z = self.best_redshift;
            self.redshift_correct_masks(z, None, correct_wl_ranges)?;
            let sel_nl = self.spectra.as_ref().unwrap().sel_nl_wl.clone();
            let (z1, s1, a1) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f());
            let mut lib = self.take_lib(Lib::NlFit);
            let r = self.fit_wls_with(&mut lib, z1, s1, a1, true, Some(sel_nl));
            self.put_lib(Lib::NlFit, lib);
            // `coeffs_now, chi_sq, _ = self.fit_WLS_invmat(..., smooth_cont=True, ...)` rebinds the final values
            let (c2, x2, _) = r?;
            coeffs_now = c2; chi_sq = x2;
            self.best_coeffs_sigma = coeffs_now.clone();
            if self.cfk("delta_sigma")?.f() > 0.0 {
                if !fit_sigma_rnd {
                    self.fit_sigma(rng, guide_sigma)?;
                } else {
                    pv("- fit_sigma_rnd", self.verbose);
                    self.fit_sigma_rnd(rng, guide_sigma, medres)?;
                }
                self.best_chi_sq_nl_fit = self.get_last_chi_sq_sigma();
                self.best_coeffs_nl_fit = self.get_last_coeffs_sigma();
            }
            pv(&format!("- Sigma:    {} +- {}", f8(Some(self.best_sigma))?, f8(self.e_sigma)?), self.verbose);
            self.sigma_mean = Some(self.sigma_mean_of(self.best_sigma));
            if self.cfk("delta_AV")?.f() > 0.0 {
                self.fit_av(rng)?;
                self.best_chi_sq_nl_fit = self.get_last_chi_sq_av();
                self.best_coeffs_nl_fit = self.get_last_coeffs_av();
            }
            pv(&format!("- AV:       {} +- {}", f8(Some(self.best_av))?, f8(self.e_av)?), self.verbose);
            println!("Deriving redshift, sigma, AV... DONE!");
        }
        self.best_chi_sq_nl_fit = chi_sq;
        self.best_coeffs_nl_fit = coeffs_now;
        pv("------------------------[ END non-linear fit report]--", self.full_verbose);
        pv("", self.full_verbose);
        pv("-----------------------------------------------[ END non-linear fit ]--", self.full_verbose);
        pv("-----------------------------------------------------------------------", self.full_verbose);
        Ok(())
    }

    /// `StellarSynthesis._MC_averages()`.
    pub fn mc_averages(&mut self) { let _prof = crate::prof::scope("synthesis::mc_averages");
        use crate::ssp::np_dot_vec;
        let ssp = &self.models;
        let c = self.mc.coeffs_ssp_mc.clone();
        let norm = np_sum(&c);
        let cn: Vec<f64> = c.iter().map(|x| x / norm).collect();
        let sig = self.mc.coeffs_ssp_mc_rms.clone();
        let sn: Vec<f64> = (0..c.len()).map(|i| if c[i] > 0.0 { sig[i] * cn[i] / c[i] } else { 0.0 }).collect();
        self.mc.final_av = vec![self.best_av.f(); c.len()];
        let fav = self.mc.final_av.clone();
        let cm: Vec<f64> = cn.iter().zip(&ssp.mass_to_light).map(|(a, b)| a * b).collect();
        let sm: Vec<f64> = sn.iter().zip(&ssp.mass_to_light).map(|(a, b)| a * b).collect();
        let l_teff = np_dot_vec(&c, &ssp.teff_models);
        let l_logg = np_dot_vec(&c, &ssp.logg_models);
        let l_meta = np_dot_vec(&c, &ssp.meta_models);
        let l_alph = np_dot_vec(&c, &ssp.alph_models);
        let l_av = np_dot_vec(&c, &fav);
        let l_teff_m = np_dot_vec(&cm, &ssp.teff_models);
        let l_logg_m = np_dot_vec(&cm, &ssp.logg_models);
        let l_meta_m = np_dot_vec(&cm, &ssp.meta_models);
        let l_alph_m = np_dot_vec(&cm, &ssp.alph_models);
        let l_av_m = np_dot_vec(&cm, &fav);
        let e_teff = np_dot_vec(&sig, &ssp.teff_models);
        let e_logg = np_dot_vec(&sig, &ssp.logg_models);
        let e_meta = np_dot_vec(&sig, &ssp.meta_models);
        let e_alph = np_dot_vec(&sig, &ssp.alph_models);
        let e_av = np_dot_vec(&sig, &fav);
        let _ = (np_dot_vec(&sm, &ssp.teff_models), np_dot_vec(&sm, &ssp.logg_models), np_dot_vec(&sm, &ssp.meta_models),
                 np_dot_vec(&sm, &ssp.alph_models), np_dot_vec(&sm, &fav));
        let mut ml = np_dot_vec(&ssp.mass_to_light, &cn);
        let m = &mut self.mc;
        m.averaged = true;
        m.teff_min = crate::redshift::np_scalar_pow(10.0, l_teff);
        m.logg_min = l_logg; m.meta_min = l_meta; m.alph_min = l_alph; m.av_min = PyNum::Float(l_av);
        let ml_n = if ml == 0.0 { ml = 1.0; PyNum::Int(1) } else { PyNum::Float(ml) };
        m.mass_to_light = ml_n;
        m.teff_min_mass = crate::redshift::np_scalar_pow(10.0, l_teff_m / ml);
        m.logg_min_mass = l_logg_m / ml; m.meta_min_mass = l_meta_m / ml; m.alph_min_mass = l_alph_m / ml;
        m.av_min_mass = PyNum::Float(l_av_m / ml);
        m.e_teff_min = (0.43 * e_teff * m.teff_min).abs();
        m.e_logg_min = (0.43 * e_teff * m.logg_min).abs();
        m.e_meta_min = (0.43 * e_teff * m.meta_min).abs();
        m.e_alph_min = (0.43 * e_teff * m.alph_min).abs();
        m.e_av_min = PyNum::Float((0.43 * e_av * l_av).abs());
        m.e_teff_min_mass = (0.43 * e_teff * m.teff_min_mass).abs();
        m.e_logg_min_mass = (0.43 * e_logg * m.logg_min_mass).abs();
        m.e_meta_min_mass = (0.43 * e_meta * m.meta_min_mass).abs();
        m.e_alph_min_mass = (0.43 * e_alph * m.alph_min_mass).abs();
        m.e_av_min_mass = PyNum::Float((0.43 * e_av * m.av_min_mass.f()).abs());
    }

    /// `resume_results()`.
    pub fn resume_results(&mut self) -> Result<(), SynthError> {
        // the list is rebuilt from arrays this method does not change; nothing before it raises
        self.output_spectra_list = output_spectra_list(self.spectra.as_ref().unwrap());
        let s = self.spectra.as_ref().unwrap();
        let n = s.raw_wave.len();
        let res_joint: Vec<f64> = (0..n).map(|i| s.orig_flux_ratio[i] - s.model_joint[i]).collect();
        let sel: Vec<usize> = (0..n).filter(|&i| s.sel_wl[i]).collect();
        let terms: Vec<f64> = sel.iter().map(|&i| { let r = res_joint[i]; let e = s.raw_sigma_flux[i]; (r * r) / (e * e) }).collect();
        let chi = nansum_1d(&terms);
        let n_obs = sel.iter().filter(|&&i| s.raw_sigma_flux[i] != 0.0).count() as i64;
        let den = n_obs - self.models.n_models as i64 - self.n_models_elines - 1;
        let chi_joint = chi / den as f64;
        let nw: Vec<usize> = (0..n).filter(|&i| s.sel_norm_window[i]).collect();
        let rj: Vec<f64> = nw.iter().map(|&i| res_joint[i]).collect();
        let rms = np_std_1d(&rj);
        let mf: Vec<f64> = nw.iter().map(|&i| s.raw_flux_no_gas[i]).collect();
        let med_flux = np_median(&mf);
        let fl: Vec<f64> = sel.iter().map(|&i| s.orig_flux[i]).collect();
        let flux = np_sum(&fl);
        let ml = self.mc.mass_to_light.f();
        let mass = ml * med_flux * 3500.0;
        let (lmass, lml) = if mass > 0.0 { (PyNum::Float(mass.log10()), PyNum::Float((ml / 3500.0).log10())) } else { (PyNum::Int(0), PyNum::Int(0)) };
        self.mc.rms = PyNum::Float(rms);
        self.mc.med_flux = PyNum::Float(med_flux);
        let z = Some(self.best_redshift);
        let i0 = Some(PyNum::Int(0));
        if let Some(f) = &self.fit3d_mc {
            // pyFIT3D StPopSynt: the age/metallicity attributes set by its _MC_averages
            let fl = |x: f64| Some(PyNum::Float(x));
            self.mc.output_results = vec![Some(PyNum::Float(chi_joint)), Some(f.age_min), fl(f.e_age_min), Some(f.met_min), fl(f.e_met_min),
                                          fl(f.av_min), fl(f.e_av_min), z, self.e_redshift, Some(self.best_sigma), self.e_sigma,
                                          Some(PyNum::Float(flux)), z, Some(self.mc.med_flux), Some(self.mc.rms), fl(f.age_min_mass),
                                          fl(f.e_age_min_mass), fl(f.met_min_mass), fl(f.e_met_min_mass),
                                          Some(PyNum::Float(self.systemic_velocity)), Some(lml), Some(lmass)];
            return Ok(());
        }
        let m = &self.mc;
        self.mc.output_results = vec![Some(PyNum::Float(chi_joint)), i0, i0, i0, i0, Some(m.av_min), Some(m.e_av_min), z, self.e_redshift,
                                      Some(self.best_sigma), self.e_sigma, Some(PyNum::Float(flux)), z, Some(m.med_flux), Some(m.rms),
                                      i0, i0, i0, i0, Some(PyNum::Float(self.systemic_velocity)), Some(lml), Some(lmass)];
        Ok(())
    }

    /// `StellarSynthesis.output_coeffs_MC_return()`: (column labels, rows of
    /// ID, TEFF, LOGG, META, ALPHAM, COEFF (normalised), Min.Coeff (normalised), log(M/L), AV, N.Coeff, Err.Coeff).
    /// With a single model Python returns a 1-D array (no vstack); the caller sees one row here.
    pub fn output_coeffs_mc_return(&self) -> Result<(String, Vec<Vec<f64>>), SynthError> {
        self.output_coeffs_mc_return_rows(true)
    }

    fn output_coeffs_mc_return_rows(&self, _ret: bool) -> Result<(String, Vec<Vec<f64>>), SynthError> {
        let cols = "ID,TEFF,LOGG,META,ALPHAM,COEFF,Min.Coeff,log(M/L),AV,N.Coeff,Err.Coeff".to_string();
        let m = &self.models;
        let mc = &self.mc;
        let mut norm = np_sum(&mc.coeffs_ssp_mc);
        if norm == 0.0 { norm = 1.0; }
        let mut rows = Vec::with_capacity(m.n_models);
        for i in 0..m.n_models {
            // `_coeffs[i]` falls back to 0, but `_coeffs_norm[i]` raises first for a short coefficient vector
            if i >= mc.coeffs_ssp_mc.len() || i >= mc.orig_best_coeffs.len() || i >= mc.coeffs_ssp_mc_rms.len() {
                return Err(SynthError::Index("IndexError: index out of bounds in output_coeffs_MC_return".into()));
            }
            let mut c = mc.coeffs_ssp_mc[i];
            if c.is_nan() { c = 0.0; }
            let ml = if m.mass_to_light_f32 { ((m.mass_to_light[i] as f32).log10()) as f64 } else { m.mass_to_light[i].log10() };
            rows.push(vec![i as f64, m.teff_models[i], m.logg_models[i], m.meta_models[i], m.alph_models[i],
                           mc.coeffs_ssp_mc[i] / norm, mc.orig_best_coeffs[i] / norm, ml, self.best_av.f(), c, mc.coeffs_ssp_mc_rms[i]]);
        }
        Ok((cols, rows))
    }

    /// Shared quantities of `output` / `output_return`: (chi_joint, rms, med_flux, FLUX, mass, lml, lmass) with the
    /// method's mass factor (3500 in `output`, 3600 in `output_return`; both pinned). The chi-square denominator
    /// uses the full spectrum length, and the deprecated `msk_eflux` alias is the same array as `msk_sigma_flux`.
    fn rsp_summary(&self, k: f64) -> (f64, f64, f64, f64, f64, PyNum, PyNum) {
        let s = self.spectra.as_ref().unwrap();
        let n = s.sel_wl.len();
        let sel: Vec<usize> = (0..n).filter(|&i| s.sel_wl[i]).collect();
        let terms: Vec<f64> = sel.iter().zip(s.msk_flux.iter().zip(&s.msk_sigma_flux))
            .map(|(&i, (&f, &e))| { let d = s.model_joint[i] - f; (d * d) / (e * e) }).collect();
        let chi = nansum_1d(&terms);
        let den = n as i64 - self.models.n_models as i64 - self.n_models_elines - 1;
        let chi_joint = chi / den as f64;
        let nw: Vec<usize> = (0..s.sel_norm_window.len()).filter(|&i| s.sel_norm_window[i]).collect();
        let rms = np_std_1d(&nw.iter().map(|&i| s.res_joint[i]).collect::<Vec<_>>());
        let mut med_flux = np_median(&nw.iter().map(|&i| s.raw_flux_no_gas[i]).collect::<Vec<_>>());
        if med_flux < 0.0 { med_flux = med_flux.abs(); }
        let flux = np_sum(&sel.iter().map(|&i| s.orig_flux[i]).collect::<Vec<_>>());
        let ml = self.mc.mass_to_light.f();
        let mass = ml * med_flux * k;
        let (lml, lmass) = if mass > 0.0 { (PyNum::Float((ml / k).log10()), PyNum::Float(mass.log10())) } else { (PyNum::Int(0), PyNum::Int(0)) };
        (chi_joint, rms, med_flux, flux, mass, lml, lmass)
    }

    /// The 30 comma-separated fields written by `output` and returned by `output_return` (Python f-string text).
    fn rsp_fields(&self, k: f64) -> Vec<String> {
        let (chi_joint, rms, med_flux, flux, _, lml, lmass) = self.rsp_summary(k);
        let f = py_repr_f64;
        let mc = &self.mc;
        vec![f(chi_joint), f(mc.teff_min), f(mc.e_teff_min), f(mc.logg_min), f(mc.e_logg_min), f(mc.meta_min),
             f(mc.e_meta_min), f(mc.alph_min), f(mc.e_alph_min), pystr(mc.av_min), pystr(mc.e_av_min), pystr(self.best_redshift), pyostr(self.e_redshift),
             pystr(self.best_sigma), pyostr(self.e_sigma), f(flux), pystr(self.best_redshift), f(med_flux), f(rms),
             f(mc.teff_min_mass), f(mc.e_teff_min_mass), f(mc.logg_min_mass), f(mc.e_logg_min_mass),
             f(mc.meta_min_mass), f(mc.e_meta_min_mass), f(mc.alph_min_mass), f(mc.e_alph_min_mass), f(self.systemic_velocity),
             pystr(lml), pystr(lmass)]
    }

    fn no_teff_min(&self) -> Result<(), SynthError> {
        if self.mc.averaged { Ok(()) } else { Err(SynthError::Value("AttributeError: 'StellarSynthesis' object has no attribute 'teff_min'".into())) }
    }

    /// `StellarSynthesis.output_return()`: (column labels, the RSP summary fields as Python f-string text).
    pub fn output_return(&self) -> Result<(String, Vec<String>), SynthError> {
        self.no_teff_min()?;
        let cols = "MIN_CHISQ,Teff,e_Teff,Log_g,e_Log_g,Fe,e_Fe,alpha,e_alpha,Av,e_Av,z,e_z,disp,e_disp,flux,redshift,med_flux,e_med_flux,Teff_MW,e_Teff_MW,Log_g_MW,e_Log_g_MW,Fe_MW,e_Fe_MW,alpha_MW,e_alpha_MW,sys_vel,log_ML,log_Mass".to_string();
        Ok((cols, self.rsp_fields(3600.0)))
    }

    /// `StellarSynthesis._print_header(filename)` (path form): appends the 30 column descriptions.
    pub fn print_header(&self, filename: &Path) -> Result<(), SynthError> {
        let names = ["MIN_CHISQ", "Teff", "e_Teff", "Log_g", "e_Log_g", "Fe", "e_Fe", "alpha", "e_alpha", "Av", "e_Av", "z", "e_z",
                     "disp", "e_disp", "flux", "redshift", "med_flux", "e_med_flux", "Teff_MW", "e_Teff_MW", "Log_g_MW", "e_Log_g_MW",
                     "Fe_MW", "e_Fe_MW", "alpha_MW", "e_alpha_MW", "sys_vel", "log_ML", "log_Mass"];
        let text: String = names.iter().enumerate().map(|(i, n)| format!("# ({}) {}\n", i + 1, n)).collect();
        append_text(filename, &text)
    }

    /// `StellarSynthesis.output(filename, write_header, block_plot)` (path form; `write_header` is unused for paths,
    /// the header is written when the file does not exist). Plotting is refused (D8).
    pub fn output(&self, filename: &Path, _write_header: bool) -> Result<(), SynthError> {
        self.output_rsp_with_flux_dtype(filename, false)
    }

    /// Preserve NumPy's float32 accumulation for the simulator's original
    /// MODEL plane. Synthesis itself uses the existing float64 state.
    pub(crate) fn output_rsp_with_flux_dtype(
        &self, filename: &Path, original_flux_is_f32: bool,
    ) -> Result<(), SynthError> {
        if self.plot.unwrap_or(0) != 0 { return Err(SynthError::Unsupported("plotting".into())); }
        self.no_teff_min()?;
        let (chi_joint, rms, med_flux, _, mass, lml, lmass) = self.rsp_summary(3500.0);
        let f = py_repr_f64;
        let mc = &self.mc;
        let mut r = format!("MSP CHISQ={} TEFF={}+-{}", f(chi_joint), f(mc.teff_min), f(mc.e_teff_min));
        r += &format!(" LOGG={}+-{}", f(mc.logg_min), f(mc.e_logg_min));
        r += &format!(" META={}+-{}", f(mc.meta_min), f(mc.e_meta_min));
        r += &format!(" ALPHAM={}+-{}", f(mc.alph_min), f(mc.e_alph_min));
        r += &format!(" AV={}+-{}", pystr(mc.av_min), pystr(mc.e_av_min));
        r += &format!(" REDSHIFT={}+-{}", pystr(self.best_redshift), pyostr(self.e_redshift));
        r += &format!(" SIGMA_DISP_km_s={}+-{}", pystr(self.best_sigma), pyostr(self.e_sigma));
        r += &format!(" RMS={} MED_FLUX={}", f(rms), f(med_flux));
        r += &format!(" TEFF_mass={}+-{}", f(mc.teff_min_mass), f(mc.e_teff_min_mass));
        r += &format!(" LOGG_mass={}+-{}", f(mc.logg_min_mass), f(mc.e_logg_min_mass));
        r += &format!(" META_mass={}+-{}", f(mc.meta_min_mass), f(mc.e_meta_min_mass));
        r += &format!(" ALPHAM_mass={}+-{}", f(mc.alph_min_mass), f(mc.e_alph_min_mass));
        r += &format!(" MASS={} log_M/L={} log_Mass={}", f(mass), pystr(lml), pystr(lmass));
        println!("{r}");
        println!("--------------------------------------------------------------");
        if !filename.exists() { self.print_header(filename)?; }
        let mut fields = self.rsp_fields(3500.0);
        if original_flux_is_f32 {
            let spectra = self.spectra.as_ref().unwrap();
            let flux: Vec<f32> = spectra.orig_flux.iter().zip(&spectra.sel_wl)
                .filter_map(|(&value, &selected)| selected.then_some(value as f32)).collect();
            fields[15] = py_repr_f64(f64::from(np_sum(&flux)));
        }
        append_text(filename, &format!("{}\n", fields.join(",")))
    }

    /// `StellarSynthesis.output_coeffs_MC(filename, write_header)` (path form): appends the coefficient table and
    /// prints the screen table (rows with COEFF > 1e-5, plus the input MC coefficients and their rms).
    pub fn output_coeffs_mc(&self, filename: &Path, write_header: bool) -> Result<(), SynthError> {
        let cols = ["ID", "TEFF", "LOGG", "META", "ALPHAM", "COEFF", "Min.Coeff", "log(M/L)", "AV", "N.Coeff", "Err.Coeff"];
        let w = [4usize, 7, 7, 7, 7, 6, 9, 8, 4, 7, 9];
        let title = format!("|{}|", cols.iter().zip(&w).map(|(c, w)| format!(" {} ", center(c, *w))).collect::<Vec<_>>().join("|"));
        let border = "-".repeat(title.chars().count());
        let mut text = String::new();
        if write_header { text += &format!("#{}\n", title.replace('|', "")); }
        let (_, rows) = self.output_coeffs_mc_return_rows(false)?;
        println!("{border}");
        println!("{title}");
        println!("{border}");
        let mc = &self.mc;
        for r in &rows {
            let i = r[0] as usize;
            let c = r[9];
            text += &format!(" {:0>4}  {}  {}  {}  {}  {}  {}  {}  {}  {}  {}\n", i, feq(r[1], 7, 4), feq(r[2], 7, 4), feq(r[3], 7, 4),
                             feq(r[4], 7, 4), feq(r[5], 6, 4), feq(r[6], 9, 4), feq(r[7], 8, 4), feq(r[8], 4, 2), feq(c, 7, 4), feq(r[10], 9, 4));
            if c > 1e-5 {
                println!("| {:0>4} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {}", i, feq(r[1], 7, 4), feq(r[2], 7, 4),
                         feq(r[3], 7, 4), feq(r[4], 7, 4), feq(r[5], 6, 4), feq(r[6], 9, 4), feq(r[7], 8, 4), feq(r[8], 4, 2), feq(c, 7, 4),
                         feq(r[10], 9, 4), feq(mc.coeffs_input_mc[i], 6, 4), feq(mc.coeffs_input_mc_rms[i], 6, 4));
            }
        }
        println!("{border}");
        append_text(filename, &text)
    }

    /// `StellarSynthesis.output_coeffs_MC_to_screen()` (prints with `print`; the astropy Table it returns is not built).
    pub fn output_coeffs_mc_to_screen(&self) {
        let cols = ["ID", "TEFF", "LOGG", "META", "ALPHAM", "COEFF", "Min.Coeff", "log(M/L)", "AV", "N.Coeff", "Err.Coeff"];
        let w = [4usize, 7, 7, 7, 7, 6, 9, 8, 4, 7, 9];
        let title = format!("|{}|", cols.iter().zip(&w).map(|(c, w)| format!(" {} ", center(c, *w))).collect::<Vec<_>>().join("|"));
        let border = "-".repeat(title.chars().count());
        println!("{border}");
        println!("{title}");
        println!("{border}");
        let m = &self.models;
        let mc = &self.mc;
        for i in 0..m.n_models {
            let mut c = mc.coeffs_ssp_mc.get(i).copied().unwrap_or(0.0);
            if c.is_nan() { c = 0.0; }
            if c < 1e-05 { continue; }
            let ml = if m.mass_to_light_f32 { ((m.mass_to_light[i] as f32).log10()) as f64 } else { m.mass_to_light[i].log10() };
            let av = self.best_av.f();
            println!("| {:0>4} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {}", i,
                     feq(m.teff_models[i], 7, 4), feq(m.logg_models[i], 7, 4), feq(m.meta_models[i], 7, 4), feq(m.alph_models[i], 7, 4),
                     feq(mc.coeffs_norm[i], 6, 4), feq(mc.min_coeffs_norm[i], 9, 4), feq(ml, 8, 4), feq(av, 4, 2), feq(c, 7, 4),
                     feq(mc.coeffs_ssp_mc_rms[i], 9, 4), feq(mc.coeffs_input_mc[i], 6, 4), feq(mc.coeffs_input_mc_rms[i], 6, 4));
        }
        println!("{border}");
    }

    /// The SFH loop of `auto_rsp_elines_single_main` (`gas_fit`, `rsp_fit(n_MC=__n_Monte_Carlo__)`, `resume_results`).
    pub fn driver_sfh(&mut self, rng: &mut LegacyRandomState, ratio: bool, single_ssp: bool, verbose: i64) -> Result<(), SynthError> {
        let mut min_chi_sq = 1e12;
        let mut n_iter = 0i64;
        let (mdcs, mni) = (self.config.min_delta_chi_sq, self.config.max_n_iter);
        while min_chi_sq > mdcs.f() && (n_iter as f64) < mni.f() {
            pv(&format!("# Deriving SFH... attempt {} of {}", n_iter + 1, fmt_s(mni)), verbose);
            self.gas_fit(rng, ratio)?;
            let now = if single_ssp { self.rsp_single_fit()? } else { self.rsp_fit(rng, 20)? };
            self.resume_results()?;
            pv(&format!("# Deriving SFH... attempt {} DONE!", n_iter + 1), verbose);
            if !single_ssp && verbose == 1 { self.output_coeffs_mc_to_screen(); }
            if now < min_chi_sq { min_chi_sq = now; }
            n_iter += 1;
        }
        Ok(())
    }

    // ---------------------------------------------------------------- single-RSP (below-cut) branch
    /// `StellarSynthesis.rsp_model(coeffs_input)`: the stellar model from supplied coefficients; returns 1.
    /// The four normalised spectra it stores (`np.divide(..., where=norm != 0)` without `out=`) are read only by
    /// `rsp_single_fit`, which recomputes them first, so their undefined entries are never observed and are not built.
    /// `coeffs_ssp_MC` keeps the caller's sequence (a list in Python stays a list).
    pub fn rsp_model(&mut self, coeffs_input: &[f64]) -> Result<i64, SynthError> { let _prof = crate::prof::scope("synthesis::rsp_model");
        pv("", self.verbose);
        pv("-----------------------------------------------------------------------", self.full_verbose);
        pv("--[ BEGIN non-linear parameters taken ]--------------------------------", self.full_verbose);
        let (z, sg, av) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f());
        let wave = self.spectra.as_ref().unwrap().raw_wave.clone();
        let (si, rv, law) = (self.sigma_inst, self.r_v, self.extlaw.clone());
        {
            let m = &mut self.models;
            m.to_observed(&wave, si, sg, z, None).map_err(models_err)?;
            let rest: Vec<f64> = wave.iter().map(|w| w / (1.0 + z)).collect();
            m.apply_dust_to_flux_models_obsframe(&rest, av, rv, law.as_deref()).map_err(models_err)?;
        }
        let wn = value_f64(&self.models.wavenorm)?;
        let (l, r) = (wn - 45.0, wn + 45.0);
        let nw = wave.len();
        let s = self.spectra.as_mut().unwrap();
        s.sel_norm_window = wave.iter().map(|&w| w > l && w < r).collect();
        let fl: Vec<f64> = (0..nw).filter(|&i| s.sel_norm_window[i] && s.sel_wl[i]).map(|i| s.raw_flux_no_gas[i]).collect();
        let norm_median = np_median(&fl);
        let dust = &self.models.flux_models_obsframe_dust;
        if coeffs_input.len() > self.models.n_models {
            return Err(SynthError::Index(format!("IndexError: index {} is out of bounds for axis 0 with size {}", self.models.n_models, self.models.n_models)));
        }
        // model_min = 0.0*row0, then model_min + c*row for each coefficient in order (NaN/inf in row 0 propagate)
        let mut model_min: Vec<f64> = dust[..nw].iter().map(|x| 0.0 * x).collect();
        for (k, &c) in coeffs_input.iter().enumerate() {
            let row = &dust[k * nw..(k + 1) * nw];
            for i in 0..nw { model_min[i] = model_min[i] + c * row[i]; }
        }
        self.mc.coeffs_ssp_mc = coeffs_input.to_vec();
        let scaled: Vec<f64> = model_min.iter().map(|x| x * norm_median).collect();
        let s = self.spectra.as_mut().unwrap();
        s.model_ssp_min = scaled.clone();
        s.model_ssp_min_uncorr = scaled.clone();
        s.model_min = scaled;
        Ok(1)
    }

    /// `StellarSynthesis.rsp_single_fit()`; returns `chi_sq_median_norm[i_C_median_min]`.
    pub fn rsp_single_fit(&mut self) -> Result<f64, SynthError> { let _prof = crate::prof::scope("synthesis::rsp_single_fit");
        pv("", self.verbose);
        pv("-----------------------------------------------------------------------", self.verbose);
        pv("--[ BEGIN RSP single fit ]---------------------------------------------", self.verbose);
        let (z, sg, av) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f());
        let wave = self.spectra.as_ref().unwrap().raw_wave.clone();
        let (si, rv, law) = (self.sigma_inst, self.r_v, self.extlaw.clone());
        {
            let m = &mut self.models;
            m.to_observed(&wave, si, sg, z, None).map_err(models_err)?;
            let rest: Vec<f64> = wave.iter().map(|w| w / (1.0 + z)).collect();
            m.apply_dust_to_flux_models_obsframe(&rest, av, rv, law.as_deref()).map_err(models_err)?;
        }
        let wn = value_f64(&self.models.wavenorm)?;
        let (l, r) = (wn - 45.0, wn + 45.0);
        let nw = wave.len();
        let s = self.spectra.as_mut().unwrap();
        s.sel_norm_window = wave.iter().map(|&w| w > l && w < r).collect();
        let fl: Vec<f64> = (0..nw).filter(|&i| s.sel_norm_window[i]).map(|i| s.raw_flux_no_gas[i]).collect();
        let norm_mean = np_sum(&fl) / fl.len() as f64;
        let norm_median = np_median(&fl);
        if norm_mean == 0.0 || norm_median == 0.0 {
            return Err(SynthError::Unsupported("D8: np.divide(x, norm, where=norm != 0) without out= in rsp_single_fit".into()));
        }
        let f_mean: Vec<f64> = s.raw_flux_no_gas.iter().map(|x| x / norm_mean).collect();
        let e_mean: Vec<f64> = s.raw_sigma_flux.iter().map(|x| x / norm_mean).collect();
        let f_med: Vec<f64> = s.raw_flux_no_gas.iter().map(|x| x / norm_median).collect();
        let e_med: Vec<f64> = s.raw_sigma_flux.iter().map(|x| x / norm_median).collect();
        let dust = self.models.flux_models_obsframe_dust.clone();
        let nm = self.models.n_models;
        let mut chi_mean = Vec::with_capacity(nm);
        let mut chi_median = Vec::with_capacity(nm);
        for row in dust.chunks(nw) {
            chi_mean.push(calc_chi_sq(&f_mean, row, &e_mean, 0).0);
            chi_median.push(calc_chi_sq(&f_med, row, &e_med, 0).0);
        }
        let (sm, sd) = (np_sum(&chi_mean), np_sum(&chi_median));
        let cmn: Vec<f64> = chi_mean.iter().map(|c| c / sm).collect();
        let cdn: Vec<f64> = chi_median.iter().map(|c| c / sd).collect();
        let cols = ["ID", "TEFF", "LOGG", "MET", "ALPHAM", "MEAN(CHISQ)", "MEDIAN(CHISQ)"];
        // '| {0:^4} | {1:^7} | {2:^7} | {3:^6} | {3:^6} | {4:^11} | {5:^13} |' (field 3 twice)
        let title = format!("| {} | {} | {} | {} | {} | {} | {} |", center(cols[0], 4), center(cols[1], 7), center(cols[2], 7),
                            center(cols[3], 6), center(cols[3], 6), center(cols[4], 11), center(cols[5], 13));
        let border = "-".repeat(title.chars().count());
        pv(&border, self.verbose); pv(&title, self.verbose); pv(&border, self.verbose);
        let i_mean = np_argmin(&cmn);
        let i_median = np_argmin(&cmn);
        let model_min: Vec<f64> = dust[i_median * nw..(i_median + 1) * nw].iter().map(|x| x * norm_median).collect();
        let mut coeffs_single = vec![0.0; nm];
        coeffs_single[i_median] = 1.0;
        self.mc.coeffs_ssp_mc = coeffs_single;
        let s = self.spectra.as_mut().unwrap();
        s.model_ssp_min = model_min.clone();
        s.model_ssp_min_uncorr = model_min.clone();
        s.model_min = model_min;
        let m = &self.models;
        let row = |i: usize| format!("| {:0>4} | {} | {} | {} | {} | {} | {} |", i, feq(m.teff_models[i], 7, 4), feq(m.logg_models[i], 7, 4),
                                     feq(m.meta_models[i], 6, 4), feq(m.alph_models[i], 6, 4), feq(cmn[i_mean], 11, 4), feq(cdn[i_median], 13, 4));
        pv(&row(i_mean), self.verbose);
        if i_median != i_mean { pv(&row(i_median), self.verbose); }
        // self.output_table: [i, teff, logg, meta, alph, C_mean, C_median] per model; output_single_ssp prints the
        // first five fields ('{:=04d}\t{:=7.4f}\t{:=6.4f}\t{:=6.4f}\t{:=6.4f}')
        self.fit3d_output_table = Some((0..nm).map(|i| (PyNum::Int(i as i64), [m.teff_models[i], m.logg_models[i], m.meta_models[i],
                                                                               m.alph_models[i]])).collect());
        pv(&border, self.verbose);
        Ok(cdn[i_median])
    }

    /// pyFIT3D `StPopSynt.ssp_single_fit()`; returns `chi_sq_median_norm[i_C_median_min]`.
    /// Differences from `rsp_single_fit`:
    /// - headers go through full_verbose and the table is always printed;
    /// - the norm window is also restricted to `sel_wl`;
    /// - `len_chi_sq_mean=` is printed;
    /// - the AGE/MET columns are shown;
    /// - no model or coefficients are set.
    /// As in the reference, `i_C_median_min` is the argmin of the mean chi^2.
    pub fn ssp_single_fit(&mut self) -> Result<f64, SynthError> {
        pv("", self.full_verbose);
        pv("-----------------------------------------------------------------------", self.full_verbose);
        pv("--[ BEGIN non-linear fit ]---------------------------------------------", self.full_verbose);
        let (z, sg, av) = (self.best_redshift.f(), self.best_sigma.f(), self.best_av.f());
        let wave = self.spectra.as_ref().unwrap().raw_wave.clone();
        let (si, rv, law) = (self.sigma_inst, self.r_v, self.extlaw.clone());
        {
            let m = &mut self.models;
            m.to_observed(&wave, si, sg, z, None).map_err(models_err)?;
            let rest: Vec<f64> = wave.iter().map(|w| w / (1.0 + z)).collect();
            m.apply_dust_to_flux_models_obsframe(&rest, av, rv, law.as_deref()).map_err(models_err)?;
        }
        let wn = value_f64(&self.models.wavenorm)?;
        let (l, r) = (wn - 45.0, wn + 45.0);
        let nw = wave.len();
        let s = self.spectra.as_mut().unwrap();
        s.sel_norm_window = wave.iter().map(|&w| w > l && w < r).collect();
        let fl: Vec<f64> = (0..nw).filter(|&i| s.sel_norm_window[i] && s.sel_wl[i]).map(|i| s.raw_flux_no_gas[i]).collect();
        let norm_mean = np_sum(&fl) / fl.len() as f64;
        let norm_median = np_median(&fl);
        if norm_mean == 0.0 || norm_median == 0.0 {
            return Err(SynthError::Unsupported("D8: np.divide(x, norm, where=norm != 0) without out= in ssp_single_fit".into()));
        }
        let f_mean: Vec<f64> = s.raw_flux_no_gas.iter().map(|x| x / norm_mean).collect();
        let e_mean: Vec<f64> = s.raw_sigma_flux.iter().map(|x| x / norm_mean).collect();
        let f_med: Vec<f64> = s.raw_flux_no_gas.iter().map(|x| x / norm_median).collect();
        let e_med: Vec<f64> = s.raw_sigma_flux.iter().map(|x| x / norm_median).collect();
        let dust = self.models.flux_models_obsframe_dust.clone();
        let nm = self.models.n_models;
        let mut chi_mean = Vec::with_capacity(nm);
        let mut chi_median = Vec::with_capacity(nm);
        for row in dust.chunks(nw) {
            chi_mean.push(calc_chi_sq(&f_mean, row, &e_mean, 0).0);
            chi_median.push(calc_chi_sq(&f_med, row, &e_med, 0).0);
        }
        self.fit3d_norm = Some([f_mean, e_mean, f_med, e_med]);
        println!("len_chi_sq_mean={}", chi_mean.len());
        let (sm, sd) = (np_sum(&chi_mean), np_sum(&chi_median));
        let cmn: Vec<f64> = chi_mean.iter().map(|c| c / sm).collect();
        let cdn: Vec<f64> = chi_median.iter().map(|c| c / sd).collect();
        let title = format!("| {} | {} | {} | {} | {} |", center("ID", 4), center("AGE", 7), center("MET", 6),
                            center("MEAN(CHISQ)", 11), center("MEDIAN(CHISQ)", 13));
        let border = "-".repeat(title.chars().count());
        println!("{border}"); println!("{title}"); println!("{border}");
        if cmn.is_empty() { return Err(SynthError::Value("ValueError: attempt to get argmin of an empty sequence".into())); }
        let i_mean = np_argmin(&cmn);
        let i_median = np_argmin(&cmn);
        let m = self.fit3d_models.as_ref().ok_or_else(|| SynthError::Unsupported("ssp_single_fit: not a pyFIT3D StPopSynt".into()))?;
        let id = |i: usize| format!("{i:04}");
        let row = |i: usize| format!("| {} | {} | {} | {} | {} |", id(i), feq(m.age_models[i], 7, 4), feq(m.metallicity_models[i], 6, 4),
                                     feq(cmn[i_mean], 11, 4), feq(cdn[i_median], 13, 4));
        println!("{}", row(i_mean));
        if i_median != i_mean { println!("{}", row(i_median)); }
        self.fit3d_output_table = Some((0..nm).map(|i| (PyNum::Int(i as i64), [m.age_models[i], m.metallicity_models[i], cmn[i], cdn[i]])).collect());
        println!("{border}");
        Ok(cdn[i_median])
    }

    /// `get_ratio(model)` (also the body of `SPS_subtract_continuum` before its rescaling).
    /// Owner decision D8 (25 Dec 2026), a documented difference from 2.1.6: where `model > 0` is false the ratio is
    /// exactly 1, i.e. `np.divide(res_min, model, out=np.zeros_like(res_min), where=model>0) + 1` (2.1.6 leaves
    /// those entries uninitialised: `np.divide(..., where=model>0)` without `out=`). `result_unused` is kept for
    /// the callers; the value no longer depends on it.
    pub fn get_ratio(&self, model: &[f64], _result_unused: bool) -> Result<Vec<f64>, SynthError> { let _prof = crate::prof::scope("synthesis::get_ratio");
        let s = self.spectra.as_ref().unwrap();
        let ratio: Vec<f64> = s.raw_flux.iter().zip(model).map(|(f, m)| if *m > 0.0 { (f - m) / m + 1.0 } else { 0.0 + 1.0 }).collect();
        let sm = self.sigma_mean.map(|v| v.f()).unwrap_or(1.5);
        ratio_spline(&s.raw_wave, &ratio, 7.0, sm, true)
    }

    /// `SPS_subtract_continuum(model)`: `get_ratio` plus the in-place rescaling of `raw_flux` and `orig_flux`.
    fn sps_subtract_continuum(&mut self, model: &[f64]) -> Result<Vec<f64>, SynthError> {
        let y_ratio = self.get_ratio(model, false)?;
        if self.plot.unwrap_or(0) != 0 { return Err(SynthError::Unsupported("plotting".into())); }
        let s = self.spectra.as_mut().unwrap();
        let sel: Vec<f64> = (0..y_ratio.len()).filter(|&i| s.sel_norm_window[i] && model[i] > 0.0).map(|i| y_ratio[i]).collect();
        let st = pdl_stats(&sel);
        if st[0] > 1.0 - 0.2 && st[0] < 1.0 + 0.2 && st[1] > 0.02 {
            for i in 0..y_ratio.len() {
                let y = y_ratio[i];
                if y > st[3] - st[1] && y < st[3] + st[1] && y != 0.0 { s.raw_flux[i] /= y; s.orig_flux[i] /= y; }
            }
        }
        Ok(y_ratio)
    }

    /// `gas_fit_no_rsp(ratio)` (the `ratio` argument is unused by the reference).
    pub fn gas_fit_no_rsp(&mut self, rng: &mut LegacyRandomState) -> Result<(), SynthError> {
        pv("", self.verbose);
        pv("-----------------------------------------------------------------------", self.verbose);
        pv("--[ BEGIN EL fit ]-----------------------------------------------------", self.verbose);
        let model_min = self.spectra.as_ref().unwrap().model_min.clone();
        let y_ratio = if self.sn_norm_window.f() > 10.0 { self.sps_subtract_continuum(&model_min)? } else { vec![1.0; model_min.len()] };
        self.el_fit(rng, &model_min, 0, true)?;
        let s = self.spectra.as_mut().unwrap();
        s.raw_flux_no_gas = s.orig_flux.iter().zip(&s.raw_model_elines).map(|(a, b)| a - b).collect();
        s.orig_flux_ratio = s.orig_flux.iter().zip(&y_ratio).map(|(&x, &y)| if y > 0.0 { x / y } else { x }).collect();
        s.raw_flux_no_gas = s.raw_flux_no_gas.iter().zip(&y_ratio).map(|(&x, &y)| if y > 0.0 { x / y } else { x }).collect();
        Ok(())
    }

    /// `lvmdap.modelling.auto_rsp_tools.test_gas_fit_no_rsp(self, ratio)`, a module function taking a `StellarSynthesis`.
    /// - It prints `coeffs=` and `model_min=` arrays under the print options set by pyFIT3D gas.py (precision 4,
    ///   suppress, linewidth 200).
    /// - Then `_EL_fit(model_min)` with its defaults.
    /// - `raw_flux_no_gas = orig_flux - raw_model_elines`, and `orig_flux_ratio` becomes `orig_flux` itself (an alias
    ///   in Python; nothing modifies either array in place before the return).
    /// - Returns (model_min, raw_flux_no_gas, raw_model_elines, orig_flux_ratio). `ratio` is unused.
    pub fn test_gas_fit_no_rsp(&mut self, rng: &mut LegacyRandomState, _ratio: bool)
                               -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), SynthError> {
        use crate::np_arrayprint::array_str_f64_opts as astr;
        pv("", self.verbose);
        pv("-----------------------------------------------------------------------", self.verbose);
        pv("--[ BEGIN EL fit ]-----------------------------------------------------", self.verbose);
        let coeffs = self.get_last_coeffs_ssp();
        println!("coeffs= {}", astr(&coeffs, 4, true, 200));
        let model_min = self.get_best_model_from_coeffs(Lib::Models, &coeffs)?;
        println!("model_min= {}", astr(&model_min, 4, true, 200));
        let s = self.spectra.as_ref().unwrap();
        if s.raw_flux.len() != model_min.len() {
            return Err(SynthError::Value(format!("ValueError: operands could not be broadcast together with shapes ({},) ({},)", s.raw_flux.len(), model_min.len())));
        }
        self.el_fit(rng, &model_min, 0, true)?;
        let s = self.spectra.as_mut().unwrap();
        s.raw_flux_no_gas = s.orig_flux.iter().zip(&s.raw_model_elines).map(|(a, b)| a - b).collect();
        s.orig_flux_ratio = s.orig_flux.clone();
        Ok((model_min, s.raw_flux_no_gas.clone(), s.raw_model_elines.clone(), s.orig_flux_ratio.clone()))
    }

    /// The `else` branch of `auto_rsp_elines_single_main` (invalid or below-cut spectrum) without `SPS_master`.
    /// With `master`, `SPS_master` is `SPS`: `best_redshift`/`best_sigma` keep their values, and `best_Av` keeps an
    /// existing value (AttributeError otherwise, so `cf.AV`).
    pub fn driver_below_cut(&mut self, rng: &mut LegacyRandomState, verbose: i64, master: bool) -> Result<f64, SynthError> {
        pv("-> Single SSP fit ", verbose);
        if !master { self.best_redshift = self.cfk("redshift")?; }
        self.e_redshift = Some(PyNum::Float(0.0));
        pv(&format!("- Redshift: {} +- {}", fmt_f(self.best_redshift, 8), fmt_f(PyNum::Float(0.0), 8)), verbose);
        if !master { self.best_sigma = self.cfk("sigma")?; }
        self.e_sigma = Some(PyNum::Float(f64::NAN));
        pv(&format!("- Sigma:    {} +- nan", fmt_f(self.best_sigma, 8)), verbose);
        // SPS.best_Av / SPS.e_Av: new attributes (best_AV is unchanged)
        let best_av_typo = match (master, self.best_av_lc) { (true, Some(v)) => v, _ => self.cfk("AV")? };
        self.best_av_lc = Some(best_av_typo);
        self.e_av_lc = Some(PyNum::Float(0.0));
        pv(&format!("- Av:    {} +- {}", fmt_f(best_av_typo, 8), fmt_f(PyNum::Float(0.0), 8)), verbose);
        {
            let s = self.spectra.as_mut().unwrap();
            s.raw_flux_no_gas = s.orig_flux.clone();
        }
        let chi = self.rsp_single_fit()?;
        let msm = self.spectra.as_ref().unwrap().model_ssp_min.clone();
        let _ = self.get_ratio(&msm, true)?;
        self.gas_fit_no_rsp(rng)?;
        let s = self.spectra.as_ref().unwrap();
        let n = s.raw_wave.len();
        let model_joint: Vec<f64> = (0..n).map(|i| s.model_ssp_min[i] + s.raw_model_elines[i]).collect();
        let _ = self.get_ratio(&model_joint, true)?;
        let s = self.spectra.as_mut().unwrap();
        let res_ssp: Vec<f64> = (0..n).map(|i| s.raw_flux_no_gas[i] - s.model_ssp_min[i]).collect();
        s.res_joint = (0..n).map(|i| res_ssp[i] - s.raw_model_elines[i]).collect();
        s.model_joint = model_joint;
        s.res_ssp = res_ssp;
        s.res_ssp_no_corr = (0..n).map(|i| s.orig_flux[i] - s.model_ssp_min_uncorr[i]).collect();
        self.mc_averages();
        if verbose == 1 {
            self.resume_results()?;
            self.output_coeffs_mc_to_screen();
        }
        pv("-> median flux below cut: unable to perform analysis.", verbose);
        Ok(chi)
    }

    /// `calc_SN_norm_window()`.
    pub fn calc_sn_norm_window(&mut self) -> Result<(), SynthError> {
        let sel_av = self.spectra.as_ref().map(|s| s.sel_av.clone());
        let (coeffs, chi_sq, _) = self.fit_wls_invmat(Lib::Models, sel_av)?;
        self.update_ssp_parameters(coeffs.clone(), chi_sq);
        let model_min = self.get_best_model_from_coeffs(Lib::Models, &coeffs)?;
        let wn = self.models.wavenorm.clone();
        // ssp.wavenorm * (1 + self.best_redshift): int only when both are ints
        let corr = match (&wn, self.best_redshift) {
            (crate::pyfits::Value::Int(w) | crate::pyfits::Value::NpInt(w), PyNum::Int(z)) => PyNum::Int(w * (1 + z)),
            _ => PyNum::Float(value_f64(&wn)? * (1.0 + self.best_redshift.f())),
        };
        let (l, r) = match corr { PyNum::Int(c) => (PyNum::Int(c - 45), PyNum::Int(c + 45)), PyNum::Float(c) => (PyNum::Float(c - 45.0), PyNum::Float(c + 45.0)) };
        let s = self.spectra.as_mut().unwrap();
        s.sel_norm_window = s.raw_wave.iter().map(|&w| w >= l.f() && w <= r.f()).collect();
        let n = s.raw_wave.len();
        let keep: Vec<usize> = (0..n).filter(|&i| s.sel_norm_window[i] && model_min[i] > 0.0).collect();
        let res: Vec<f64> = keep.iter().map(|&i| s.raw_flux[i] - model_min[i]).collect();
        let mdl: Vec<f64> = keep.iter().map(|&i| model_min[i]).collect();
        let (sr, sm) = (pdl_stats(&res), pdl_stats(&mdl));
        let sn = if sr[1] > 0.0 { PyNum::Float(sm[0] / sr[1]) } else { PyNum::Int(0) };
        self.sn_norm_window = sn;
        pv(&format!("Normalization window = [{}, {}]", fmt_s(l), fmt_s(r)), self.verbose);
        pv(&format!("Signal-to-Noise inside normalization window = {}", fmt_s(sn)), self.verbose);
        Ok(())
    }
}

fn io_err(e: crate::pyio::PyIoError) -> SynthError {
    use crate::pyio::PyIoError as P;
    match e { P::Type(m) => SynthError::Type(format!("TypeError: {m}")), P::Value(m) => SynthError::Value(format!("ValueError: {m}")),
              o => SynthError::Io(format!("{o:?}")) }
}

fn models_err(e: ModelsError) -> SynthError {
    match e { ModelsError::Index => SynthError::Index("IndexError: index 0 is out of bounds for axis 0 with size 0".into()),
              ModelsError::Value(m) => SynthError::Value(m), o => SynthError::Models(format!("{o:?}")) }
}

pub fn value_f64(v: &crate::pyfits::Value) -> Result<f64, SynthError> {
    use crate::pyfits::Value;
    match v {
        Value::Int(i) | Value::NpInt(i) => Ok(*i as f64),
        Value::Float(x) | Value::NpFloat(x) => Ok(*x),
        _ => Err(SynthError::Type("TypeError: unsupported operand type(s)".into())),
    }
}

/// Rows of a mask table as a 2-D array for `np.append(..., axis=0)`: a 1-D table cannot be appended to
/// the (n, 2) emission masks (ValueError), so it is reported when combined.
fn table_rows(t: &Table) -> Result<Vec<Vec<f64>>, SynthError> {
    Ok(match t { Table::Rows(r) => r.clone(), Table::Row(r) => vec![r.clone()], Table::Empty => vec![] })
}

/// `np.sort(np.append(masks, e_masks, axis=0), axis=0)`: each column sorted independently.
fn sorted_append(masks: &[Vec<f64>], em: &[[f64; 2]], two_d: bool) -> Result<Vec<Vec<f64>>, SynthError> {
    if !two_d || masks.iter().any(|r| r.len() != 2) {
        return Err(SynthError::Value("ValueError: all the input array dimensions except for the concatenation axis must match exactly".into()));
    }
    let mut cols = [Vec::new(), Vec::new()];
    for r in masks { cols[0].push(r[0]); cols[1].push(r[1]); }
    for r in em { cols[0].push(r[0]); cols[1].push(r[1]); }
    for c in cols.iter_mut() {
        // NumPy sort: NaN last; ties are indistinguishable values
        c.sort_by(|a, b| match (a.is_nan(), b.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal, (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less, _ => a.partial_cmp(b).unwrap() });
    }
    Ok((0..cols[0].len()).map(|i| vec![cols[0][i], cols[1][i]]).collect())
}

/// Python `a + b` on numbers (int + int stays int).
fn py_add(a: PyNum, b: PyNum) -> PyNum {
    match (a, b) { (PyNum::Int(x), PyNum::Int(y)) => PyNum::Int(x + y), _ => PyNum::Float(a.f() + b.f()) }
}

/// pyFIT3D `hyperbolic_fit_par(x, y)` on the last three points: `par` is the int 0 when the denominator
/// vanishes and `error_par` stays None when the slope is zero.
pub fn hyperbolic_fit_par_py(x: &[f64], y: &[f64]) -> (PyNum, Option<f64>) {
    let n = x.len();
    let (a, b, c) = (x[n - 3], x[n - 2], x[n - 1]);
    let m = y.len();
    let (fa, fb, fc) = (y[m - 3], y[m - 2], y[m - 1]);
    let (dba, dfba, dbc, dfcb) = (b - a, fb - fa, c - b, fc - fb);
    let den = fa + fc - 2.0 * fb;
    let par = if den != 0.0 { PyNum::Float(c - dba * (dfcb / den + 0.5)) } else { PyNum::Int(0) };
    let slope = (0.5 * dfcb / dbc).abs() + (0.5 * dfba / dba).abs();
    let err = if slope != 0.0 { Some(0.01 * par.f() / slope) } else { None };
    (par, err)
}

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_dgelsd_64_"]
    fn dgelsd(m: *const i64, n: *const i64, nrhs: *const i64, a: *mut f64, lda: *const i64, b: *mut f64, ldb: *const i64,
              s: *mut f64, rcond: *const f64, rank: *mut i64, work: *mut f64, lwork: *const i64, iwork: *mut i64, info: *mut i64);
}

/// `np.linalg.lstsq(a, b, rcond)` for one right-hand side (`a` row-major m x n), as `_umath_linalg.lstsq` calls
/// LAPACK `dgelsd`: workspace query first, column-major copies, `ldb = max(m, n)`. Returns (x, rank) or None on
/// a LAPACK failure (NumPy raises LinAlgError).
pub fn np_lstsq(a: &[f64], m: usize, n: usize, b: &[f64], rcond: f64) -> Option<(Vec<f64>, i64)> { let _prof = crate::prof::scope("synthesis::np_lstsq");
    let (mi, ni, nrhs) = (m as i64, n as i64, 1i64);
    let lda = mi.max(1);
    let ldb = mi.max(ni).max(1);
    let mut af = vec![0.0; m * n];
    for j in 0..n { for i in 0..m { af[j * m + i] = a[i * n + j]; } }
    let mut bf = vec![0.0; ldb as usize];
    bf[..m].copy_from_slice(b);
    let mut sv = vec![0.0; m.min(n).max(1)];
    let (mut rank, mut info) = (0i64, 0i64);
    let mut wq = 0.0f64;
    let mut iwq = 0i64;
    let lw = -1i64;
    // SAFETY: buffers sized as LAPACK requires; workspace query writes one value each.
    unsafe { dgelsd(&mi, &ni, &nrhs, af.as_mut_ptr(), &lda, bf.as_mut_ptr(), &ldb, sv.as_mut_ptr(), &rcond, &mut rank,
                    &mut wq, &lw, &mut iwq, &mut info); }
    if info != 0 { return None; }
    let lwork = wq as i64;
    let mut work = vec![0.0; lwork.max(1) as usize];
    let mut iwork = vec![0i64; iwq.max(1) as usize];
    // SAFETY: as above with the queried workspace sizes.
    unsafe { dgelsd(&mi, &ni, &nrhs, af.as_mut_ptr(), &lda, bf.as_mut_ptr(), &ldb, sv.as_mut_ptr(), &rcond, &mut rank,
                    work.as_mut_ptr(), &lwork, iwork.as_mut_ptr(), &mut info); }
    if info != 0 { return None; }
    Some((bf[..n].to_vec(), rank))
}

/// `np.polynomial.polynomial.polyfit(x, y, deg, full=True)` -> (coefficients, rank).
pub fn np_polyfit(x: &[f64], y: &[f64], deg: usize) -> Option<(Vec<f64>, i64)> {
    let m = x.len();
    let order = deg + 1;
    // polyvander: v[0] = x*0 + 1, v[i] = v[i-1] * x
    let mut v = vec![vec![0.0; m]; order];
    for j in 0..m { v[0][j] = x[j] * 0.0 + 1.0; }
    for i in 1..order { for j in 0..m { v[i][j] = v[i - 1][j] * x[j]; } }
    let rcond = m as f64 * f64::EPSILON;
    let scl: Vec<f64> = v.iter().map(|row| {
        let sq: Vec<f64> = row.iter().map(|a| a * a).collect();
        let s = crate::npcompat::np_sum(&sq).sqrt();
        if s == 0.0 { 1.0 } else { s }
    }).collect();
    let mut a = vec![0.0; m * order];
    for j in 0..m { for i in 0..order { a[j * order + i] = v[i][j] / scl[i]; } }
    let (c, rank) = np_lstsq(&a, m, order, y, rcond)?;
    Some((c.iter().zip(&scl).map(|(c, s)| c / s).collect(), rank))
}

/// `_sigma_profile_error(profile, fit_curvature)`.
pub fn sigma_profile_error(profile: &[(f64, f64)], fit_curvature: bool) -> f64 {
    let nan = f64::NAN;
    if profile.is_empty() { return nan; }
    let sampled: Vec<f64> = profile.iter().map(|p| p.0).filter(|x| x.is_finite()).collect();
    if sampled.len() < 2 { return nan; }
    let (mn, mx) = (sampled.iter().copied().fold(f64::INFINITY, f64::min), sampled.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    if mn == mx { return nan; }
    let span = mx - mn;
    if !fit_curvature { return span; }
    let fin: Vec<(f64, f64)> = profile.iter().copied().filter(|p| p.0.is_finite() && p.1.is_finite()).collect();
    let mut uniq: Vec<f64> = fin.iter().map(|p| p.0).collect();
    uniq.sort_by(|a, b| a.partial_cmp(b).unwrap());
    uniq.dedup_by(|a, b| a == b);
    if uniq.len() < 2 { return span; }
    let mut scores = vec![f64::INFINITY; uniq.len()];
    for (sg, ch) in &fin {
        let k = uniq.partition_point(|u| u < sg);
        // np.minimum.at: NaN-propagating minimum (chi values here are finite)
        scores[k] = if *ch < scores[k] || ch.is_nan() { *ch } else { scores[k] };
    }
    let mut minimum = 0;
    for i in 1..scores.len() { if scores[i] < scores[minimum] { minimum = i; } }
    if minimum == 0 || minimum == uniq.len() - 1 { return span; }
    let delta: Vec<f64> = scores.iter().map(|s| s - scores[minimum]).collect();
    let local: Vec<usize> = (0..delta.len()).filter(|&i| delta[i] < 10.0).collect();
    let idx: Vec<usize> = if local.len() <= 3 || !(local[0] < minimum && minimum < *local.last().unwrap()) {
        (minimum - 1..minimum + 2).collect()
    } else { local };
    let offset: Vec<f64> = idx.iter().map(|&i| uniq[i] - uniq[minimum]).collect();
    let scale = offset.iter().map(|o| o.abs()).fold(f64::NEG_INFINITY, |a, b| if b > a || b.is_nan() { b } else { a });
    let xs: Vec<f64> = offset.iter().map(|o| o / scale).collect();
    let ys: Vec<f64> = idx.iter().map(|&i| delta[i]).collect();
    let Some((c, rank)) = np_polyfit(&xs, &ys, 2) else { return span };
    if rank != 3 || !c.iter().all(|x| x.is_finite()) || c[2] <= 0.0 { return span; }
    let err = scale / c[2].sqrt();
    if err.is_finite() { err } else { span }
}

/// `dap_tools.binArray(flux_models, 1, bin_AV, bin_AV, func=np.nanmean)` plus the wavelength and `n_wave`
/// reassignment of the driver: `crval + cdelt*bin*0.5 + cdelt*bin*(arange(nx) - 0)`.
pub fn bin_array_nanmean(m: &StellarModels, bin: usize) -> StellarModels {
    use crate::pyfits::Pixels;
    let mut out = m.clone();
    let nb = m.n_wave / bin;
    let nw = m.n_wave;
    match &m.flux_models {
        Pixels::F32(v) => {
            let mut res = vec![0f32; m.n_models * nb];
            for r in 0..m.n_models {
                for b in 0..nb {
                    // np.sum(axis=0) over the taken rows: sequential float32 accumulation from the first row
                    let mut tot = 0f32; let mut cnt = 0i64;
                    for k in 0..bin {
                        let x = v[r * nw + b * bin + k];
                        let y = if x.is_nan() { 0f32 } else { cnt += 1; x };
                        tot = if k == 0 { y } else { tot + y };
                    }
                    res[r * nb + b] = (tot as f64 / cnt as f64) as f32;
                }
            }
            out.flux_models = Pixels::F32(res);
        }
        Pixels::F64(v) => {
            let mut res = vec![0f64; m.n_models * nb];
            for r in 0..m.n_models {
                for b in 0..nb {
                    let mut tot = 0f64; let mut cnt = 0i64;
                    for k in 0..bin {
                        let x = v[r * nw + b * bin + k];
                        let y = if x.is_nan() { 0.0 } else { cnt += 1; x };
                        tot = if k == 0 { y } else { tot + y };
                    }
                    res[r * nb + b] = tot / cnt as f64;
                }
            }
            out.flux_models = Pixels::F64(res);
        }
        _ => panic!("integer template data"),
    }
    let crval = m.wavelength[0];
    let cdelt = m.wavelength[1] - crval;
    let b = bin as f64;
    out.wavelength = (0..nb).map(|k| crval + cdelt * b * 0.5 + cdelt * b * (k as f64)).collect();
    out.n_wave = nb;
    out
}

/// Python `a * b` on numbers (int * int stays int).
fn py_mul(a: PyNum, b: PyNum) -> PyNum {
    match (a, b) { (PyNum::Int(x), PyNum::Int(y)) => PyNum::Int(x * y), _ => PyNum::Float(a.f() * b.f()) }
}

/// Python `int(x)` of a float (truncation; NaN/inf raise).
fn py_int_f(x: f64) -> Result<i64, SynthError> {
    if x.is_nan() { return Err(SynthError::Value("ValueError: cannot convert float NaN to integer".into())); }
    if x.is_infinite() { return Err(SynthError::Value("OverflowError: cannot convert float infinity to integer".into())); }
    Ok(x.trunc() as i64)
}

/// The smoothing shared by `_subtract_continuum` (factor 7, extrapolating `interp1d`) and `_rescale`
/// (factor 5, `fill_value=0.0`): `median_filter(int(f*FWHM*sigma_mean))`, `median_box(max(int(1.5*sigma_mean), 3))` of
/// the ratio and of the wavelengths (truncated to the same size) and `interp1d` back onto the grid.
fn ratio_spline(wave: &[f64], ratio: &[f64], factor: f64, sigma_mean: f64, extrapolate: bool) -> Result<Vec<f64>, SynthError> { let _prof = crate::prof::scope("synthesis::ratio_spline");
    let fwhm = 2.0 * crate::redshift::np_scalar_pow(2.0 * 2f64.ln(), 0.5);
    let bx = py_int_f(factor * fwhm * sigma_mean)?;
    if bx < 0 { return Err(SynthError::Unsupported("negative median_filter box".into())); }
    let med = crate::redshift::st_median_filter(bx as usize, ratio);
    let mut ms = py_int_f(1.5 * sigma_mean)?;
    if ms < 3 { ms = 3; }
    let mut rb = crate::seg_tools::median_box_py(ms as f64, &med).map_err(|e| SynthError::Value(format!("{e:?}")))?;
    let mut wb = crate::seg_tools::median_box_py(ms as f64, wave).map_err(|e| SynthError::Value(format!("{e:?}")))?;
    if wb.len() > rb.len() { wb.truncate(rb.len()); } else if wb.len() < rb.len() { rb.truncate(wb.len()); }
    if extrapolate {
        crate::pyfit3d_stats::interp1d_linear_extrapolate(&wb, &rb, wave).map_err(SynthError::Value)
    } else {
        interp1d_linear_fill(&wb, &rb, wave, 0.0)
    }
}

/// `interp1d(x, y, bounds_error=False, fill_value=fill)(x_new)` (linear, sorted `x`).
pub fn interp1d_linear_fill(x: &[f64], y: &[f64], x_new: &[f64], fill: f64) -> Result<Vec<f64>, SynthError> { let _prof = crate::prof::scope("synthesis::interp1d_linear_fill");
    let mut out = crate::pyfit3d_stats::interp1d_linear_extrapolate(x, y, x_new).map_err(SynthError::Value)?;
    let (lo, hi) = (x[0], x[x.len() - 1]);
    for (o, &v) in out.iter_mut().zip(x_new) { if v < lo || v > hi { *o = fill; } }
    Ok(out)
}

/// `np.nanmean` of a 1-D array: NaN -> 0 copy, pairwise sum, divided by the non-NaN count.
fn nanmean_1d(v: &[f64]) -> f64 {
    let c: Vec<f64> = v.iter().map(|x| if x.is_nan() { 0.0 } else { *x }).collect();
    let cnt = v.iter().filter(|x| !x.is_nan()).count();
    np_sum(&c) / cnt as f64
}

/// `np.nansum` of a 1-D array.
fn nansum_1d(v: &[f64]) -> f64 {
    let c: Vec<f64> = v.iter().map(|x| if x.is_nan() { 0.0 } else { *x }).collect();
    np_sum(&c)
}

/// `np.std(x)` of a 1-D array (ddof 0): pairwise mean, squared deviations, pairwise sum.
pub fn np_std_1d(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    let m = np_sum(v) / n;
    let d: Vec<f64> = v.iter().map(|x| { let t = x - m; t * t }).collect();
    (np_sum(&d) / n.max(0.0)).sqrt()
}

/// `str.center` / format `^` alignment: extra space goes to the right.
/// Python f-string text of an int-or-float attribute.
fn pystr(x: PyNum) -> String { match x { PyNum::Int(i) => i.to_string(), PyNum::Float(v) => py_repr_f64(v) } }
fn pyostr(x: Option<PyNum>) -> String { x.map_or("None".to_string(), pystr) }

/// `open(filename, 'a')` + `print(..., file=f)`.
fn append_text(filename: &Path, text: &str) -> Result<(), SynthError> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(filename).map_err(|e| SynthError::Io(e.to_string()))?;
    f.write_all(text.as_bytes()).map_err(|e| SynthError::Io(e.to_string()))
}

pub(crate) fn center(s: &str, w: usize) -> String {
    let n = s.chars().count();
    if n >= w { return s.to_string(); }
    let tot = w - n;
    let left = tot / 2;
    format!("{}{}{}", " ".repeat(left), s, " ".repeat(tot - left))
}

/// Python `format(x, '=W.Pf')`: sign first, then space padding, then the digits.
pub(crate) fn feq(x: f64, w: usize, p: usize) -> String {
    let neg = x.is_sign_negative() && !x.is_nan();
    let body = crate::npcompat::py_format_f(x.abs(), p);
    let sign = if neg { "-" } else { "" };
    let n = body.chars().count() + sign.len();
    if n >= w { format!("{sign}{body}") } else { format!("{sign}{}{body}", " ".repeat(w - n)) }
}

/// `ndarray.argmin()` (first minimum; the first NaN wins).
fn np_argmin(v: &[f64]) -> usize {
    let mut k = 0;
    for i in 1..v.len() {
        if v[k].is_nan() { break; }
        if v[i].is_nan() || v[i] < v[k] { k = i; }
    }
    k
}

/// Keyword arguments of `auto_rsp_elines_single_main` (`sps_class=StellarSynthesis`, `SPS_master=None`).
#[derive(Clone, Debug)]
pub struct RspSingleArgs {
    pub ssp_file: PathBuf, pub config_file: PathBuf, pub out_file: String,
    pub ssp_nl_fit_file: Option<PathBuf>, pub sigma_inst: Option<f64>, pub mask_list: Option<MaskList>, pub elines_mask_file: Option<PathBuf>,
    pub min: Option<f64>, pub max: Option<f64>, pub w_min: Option<f64>, pub w_max: Option<f64>, pub nl_w_min: Option<f64>, pub nl_w_max: Option<f64>,
    /// `[input_redshift, delta_redshift, min_redshift, max_redshift]`, then sigma and AV.
    pub redshift_set: [Option<PyNum>; 4], pub sigma_set: [Option<PyNum>; 4], pub av_set: [Option<PyNum>; 4],
    pub r_v: Option<f64>, pub extlaw: Option<String>, pub plot: Option<i64>, pub single_ssp: bool, pub is_guided_sigma: bool,
    pub ratio: bool, pub spec_id: Option<i64>, pub y_ratio: Option<Vec<f64>>, pub guided_errors: Option<[f64; 3]>, pub fit_sigma_rnd: bool,
    pub fit_gas: bool, pub losvd_rnd_medres_merit: bool, pub verbose: i64, pub full_verbose: i64,
    pub bin_av: usize, pub sn_cut: f64, pub strict_redshift_bounds: bool, pub strict_sigma_bounds: bool,
    pub nl_ratio_smooth_dw: Option<f64>, pub lvmdap_dir: Option<String>, pub argv0: String,
    /// Supplied stellar weights for the simulator model driver.
    pub coeffs_input: Option<Vec<f64>>,
    /// See `SynthArgs::scalar_flux` (pyFIT3D RSS driver on a 1-D spectrum).
    pub scalar_flux: bool,
}

impl RspSingleArgs {
    /// The Python keyword defaults (`bin_AV=51`, `SN_CUT=2`, `ratio=True`, `fit_sigma_rnd=True`, `fit_gas=True`).
    pub fn new(ssp_file: PathBuf, config_file: PathBuf, out_file: &str) -> Self {
        Self { ssp_file, config_file, out_file: out_file.into(), ssp_nl_fit_file: None, sigma_inst: None, mask_list: None,
               elines_mask_file: None, min: None, max: None, w_min: None, w_max: None, nl_w_min: None, nl_w_max: None,
               redshift_set: [None; 4], sigma_set: [None; 4], av_set: [None; 4], r_v: None, extlaw: None, plot: None,
               single_ssp: false, is_guided_sigma: false, ratio: true, spec_id: None, y_ratio: None, guided_errors: None,
               fit_sigma_rnd: true, fit_gas: true, losvd_rnd_medres_merit: false, verbose: 0, full_verbose: 0, bin_av: 51,
               sn_cut: 2.0, strict_redshift_bounds: false, strict_sigma_bounds: false, nl_ratio_smooth_dw: None, lvmdap_dir: None,
               argv0: String::new(), coeffs_input: None, scalar_flux: false }
    }
}

/// Build a spectrum from supplied stellar coefficients. Verbosity controls diagnostic output.
pub fn model_rsp_elines_single_main(wavelength: &[f64], flux: &[f64], eflux: &[f64], a: &RspSingleArgs) -> Result<StellarSynthesis, SynthError> {
    if a.plot.unwrap_or(0) != 0 { return Err(SynthError::Unsupported("plotting".into())); }
    let sets = [Some(a.redshift_set), Some(a.sigma_set), Some(a.av_set)];
    let cf = ConfigAutoSsp::new(&a.config_file, sets, false, a.lvmdap_dir.as_deref()).map_err(|e| SynthError::Value(format!("{e:?}")))?;
    let fit_gas = if a.guided_errors.is_some() { false } else { a.fit_gas };
    let mut sa = SynthArgs::new(a.ssp_file.clone(), &a.out_file);
    sa.ssp_nl_fit_file = a.ssp_nl_fit_file.clone(); sa.sigma_inst = a.sigma_inst; sa.min = a.min; sa.max = a.max;
    sa.w_min = a.w_min; sa.w_max = a.w_max; sa.nl_w_min = a.nl_w_min; sa.nl_w_max = a.nl_w_max;
    sa.elines_mask_file = a.elines_mask_file.clone(); sa.mask_list = a.mask_list.clone(); sa.r_v = a.r_v; sa.extlaw = a.extlaw.clone();
    sa.ratio_master = a.y_ratio.clone(); sa.fit_gas = fit_gas; sa.verbose = a.verbose; sa.full_verbose = 0; sa.plot = a.plot;
    sa.guided_errors = a.guided_errors; sa.argv0 = a.argv0.clone();
    let mut s = StellarSynthesis::new(cf, wavelength, flux, eflux, &sa)?;
    simulator_model_driver(&mut s, wavelength, flux, eflux, a, fit_gas)?;
    Ok(s)
}

/// Refresh the simulator's reusable synthesis state for the next spectrum.
pub fn model_rsp_elines_single_main_master(
    master: &mut StellarSynthesis, wavelength: &[f64], flux: &[f64], eflux: &[f64], a: &RspSingleArgs,
) -> Result<(), SynthError> {
    if a.plot.unwrap_or(0) != 0 { return Err(SynthError::Unsupported("plotting".into())); }
    master.set_cfk("redshift", a.redshift_set[0]);
    master.set_cfk("sigma", a.sigma_set[0]);
    master.set_cfk("AV", a.av_set[0]);
    simulator_model_driver(master, wavelength, flux, eflux, a, a.guided_errors.is_none() && a.fit_gas)
}

fn simulator_model_driver(
    s: &mut StellarSynthesis, wavelength: &[f64], flux: &[f64], eflux: &[f64], a: &RspSingleArgs, fit_gas: bool,
) -> Result<(), SynthError> {
    s.cfx.redshift_set = Some(a.redshift_set);
    s.cfx.sigma_set = Some(a.sigma_set);
    s.cfx.av_set = Some(a.av_set);
    s.out_file = a.out_file.clone();
    s.spec_id = a.spec_id;
    s.full_verbose = a.full_verbose;
    let attrs = DriverAttrs {
        sigma_inst: a.sigma_inst, w_min: a.w_min, w_max: a.w_max, nl_w_min: a.nl_w_min, nl_w_max: a.nl_w_max,
        r_v: a.r_v, extlaw: a.extlaw.clone(), min: a.min, max: a.max, fit_gas, guided_errors: a.guided_errors,
        plot: a.plot, verbose: a.verbose,
    };
    if let Some(MaskList::Array(rows)) = &a.mask_list {
        let saved = s.masks.replace(rows.clone());
        let result = s.driver_assign(wavelength, flux, eflux, &attrs, a.y_ratio.clone());
        s.masks = saved;
        result?;
    } else {
        s.driver_assign(wavelength, flux, eflux, &attrs, a.y_ratio.clone())?;
    }

    let cut = s.config.cut_median_flux;
    let msg_cut = if cut.f() == 0.0 {
        " - Warning: no cut (CUT_MEDIAN_FLUX = 0)".to_string()
    } else {
        format!(" - cut value: {:>6}", fmt_f(cut, 4))
    };
    pv(&format!("-> median raw flux = {:>6}{}", fmt_f(PyNum::Float(s.median_flux), 4), msg_cut), a.verbose);
    s.fit3d_cut = Some(false);
    let nl_flux: Vec<f64> = wavelength.iter().zip(flux).filter(|(&w, _)| w > -1000.0).map(|(_, &f)| f).collect();
    s.mc.med_flux = PyNum::Float(np_median(&nl_flux));
    s.mc.rms = PyNum::Float(np_std_1d(&nl_flux));
    s.calc_sn_norm_window()?;
    println!("-> MED_FLUX: {} +- {} SN:{}", py_repr_f64(s.mc.med_flux.f()), py_repr_f64(s.mc.rms.f()), fmt_s(s.sn_norm_window));
    s.valid_flux = 1;
    s.best_redshift = s.cfk("redshift")?;
    s.best_sigma = s.cfk("sigma")?;
    // Python stores this reported value in best_Av. rsp_model uses best_AV.
    let av = s.cfk("AV")?;
    s.best_av_lc = Some(av);
    let zero = PyNum::Float(0.0);
    s.e_redshift = Some(zero);
    s.e_sigma = Some(zero);
    s.e_av_lc = Some(zero);
    for (label, value) in [("Redshift: ", s.best_redshift), ("Sigma:    ", s.best_sigma), ("Av:    ", av)] {
        pv(&format!("- {label}{} +- {}", fmt_f(value, 8), fmt_f(zero, 8)), a.verbose);
    }

    let spectra = s.spectra.as_mut().unwrap();
    spectra.raw_flux_no_gas = spectra.orig_flux.clone();
    let coeffs = a.coeffs_input.as_deref().ok_or_else(|| SynthError::Type("TypeError: 'NoneType' object is not iterable".into()))?;
    s.rsp_model(coeffs)?;
    let spectra = s.spectra.as_ref().unwrap();
    s.get_ratio(&spectra.model_ssp_min, true)?;
    let raw_model_elines: Vec<f64> = spectra.model_ssp_min.iter().map(|v| 0.0 * v).collect();
    let model_joint: Vec<f64> = spectra.model_ssp_min.iter().zip(&raw_model_elines).map(|(m, gas)| m + gas).collect();
    s.get_ratio(&model_joint, true)?;
    let spectra = s.spectra.as_mut().unwrap();
    spectra.res_ssp = spectra.raw_flux_no_gas.iter().zip(&spectra.model_ssp_min).map(|(f, m)| f - m).collect();
    spectra.res_joint = spectra.res_ssp.iter().zip(&raw_model_elines).map(|(r, gas)| r - gas).collect();
    spectra.res_ssp_no_corr = spectra.orig_flux.iter().zip(&spectra.model_ssp_min_uncorr).map(|(f, m)| f - m).collect();
    spectra.model_joint = model_joint;
    spectra.raw_model_elines = raw_model_elines;
    s.mc_averages();
    s.resume_results()
}

/// `auto_rsp_elines_single_main(..., sps_class=StellarSynthesis, SPS_master=None)`; returns `SPS` (`cf` is `SPS.config`).
pub fn auto_rsp_elines_single_main(rng: &mut LegacyRandomState, wavelength: &[f64], flux: &[f64], eflux: &[f64], a: &RspSingleArgs)
                                   -> Result<StellarSynthesis, SynthError> {
    let (verbose, full_verbose) = (a.verbose, a.full_verbose);
    if full_verbose != 0 { return Err(SynthError::Unsupported("full_verbose driver prints".into())); }
    if a.plot.unwrap_or(0) != 0 { return Err(SynthError::Unsupported("plotting".into())); }
    let sets = [Some(a.redshift_set), Some(a.sigma_set), Some(a.av_set)];
    let cf = ConfigAutoSsp::new(&a.config_file, sets, false, a.lvmdap_dir.as_deref()).map_err(|e| SynthError::Value(format!("{e:?}")))?;
    let fit_gas = if a.guided_errors.is_some() { false } else { a.fit_gas };
    let mut sa = SynthArgs::new(a.ssp_file.clone(), &a.out_file);
    sa.ssp_nl_fit_file = a.ssp_nl_fit_file.clone(); sa.sigma_inst = a.sigma_inst; sa.min = a.min; sa.max = a.max;
    sa.w_min = a.w_min; sa.w_max = a.w_max; sa.nl_w_min = a.nl_w_min; sa.nl_w_max = a.nl_w_max;
    sa.elines_mask_file = a.elines_mask_file.clone(); sa.mask_list = a.mask_list.clone(); sa.r_v = a.r_v; sa.extlaw = a.extlaw.clone();
    sa.ratio_master = a.y_ratio.clone(); sa.fit_gas = fit_gas; sa.verbose = verbose; sa.full_verbose = full_verbose; sa.plot = a.plot;
    sa.guided_errors = a.guided_errors; sa.argv0 = a.argv0.clone();
    let mut s = StellarSynthesis::new(cf, wavelength, flux, eflux, &sa)?;
    s.spec_id = a.spec_id;
    let at = DriverAttrs { sigma_inst: a.sigma_inst, w_min: a.w_min, w_max: a.w_max, nl_w_min: a.nl_w_min, nl_w_max: a.nl_w_max,
                           r_v: a.r_v, extlaw: a.extlaw.clone(), min: a.min, max: a.max, fit_gas, guided_errors: a.guided_errors,
                           plot: a.plot, verbose };
    s.driver_assign(wavelength, flux, eflux, &at, a.y_ratio.clone())?;
    s.cfx.redshift_set = Some(a.redshift_set); s.cfx.sigma_set = Some(a.sigma_set); s.cfx.av_set = Some(a.av_set);
    driver_tail(&mut s, rng, wavelength, flux, a, false)?;
    Ok(s)
}


/// The part of `auto_rsp_elines_single_main` shared by both branches. It starts at `cf.strict_redshift_bounds = ...`;
/// `master` selects the `SPS_master` behaviour of the below-cut branch.
fn driver_tail(s: &mut StellarSynthesis, rng: &mut LegacyRandomState, wavelength: &[f64], flux: &[f64], a: &RspSingleArgs,
               master: bool) -> Result<(), SynthError> {
    let verbose = a.verbose;
    let full_verbose = a.full_verbose;
    s.cfx.strict_redshift_bounds = a.strict_redshift_bounds; s.cfx.strict_sigma_bounds = a.strict_sigma_bounds;
    s.cfx.nl_ratio_smooth_dw = a.nl_ratio_smooth_dw;
    let cut = s.config.cut_median_flux;
    let msg_cut = if cut.f() == 0.0 { " - Warning: no cut (CUT_MEDIAN_FLUX = 0)".to_string() } else { format!(" - cut value: {:>6}", fmt_f(cut, 4)) };
    pv(&format!("-> median raw flux = {:>6}{}", fmt_f(PyNum::Float(s.median_flux), 4), msg_cut), verbose);
    let (lo, hi) = match (a.nl_w_min, a.nl_w_max) {
        (Some(l), Some(h)) => (l, h),
        _ => return Err(SynthError::Type("TypeError: '>' not supported between instances of 'numpy.ndarray' and 'NoneType'".into())),
    };
    let nl_flux: Vec<f64> = (0..wavelength.len()).filter(|&i| wavelength[i] > lo && wavelength[i] < hi).map(|i| flux[i]).collect();
    let med_flux = np_median(&nl_flux);
    let rms = np_std_1d(&nl_flux);
    s.mc.med_flux = PyNum::Float(med_flux);
    s.mc.rms = PyNum::Float(rms);
    s.calc_sn_norm_window()?;
    if s.sn_norm_window.f() == 0.0 && med_flux > 0.0 && rms > 0.0 { s.sn_norm_window = PyNum::Float(med_flux / rms); }
    pv(&format!("-> MED_FLUX : {} +- {} SN:{}", py_repr_f64(med_flux), py_repr_f64(rms), fmt_s(s.sn_norm_window)), verbose);
    s.apply_config_sets()?;
    if med_flux <= 0.0 || med_flux < 0.5 * rms || s.sn_norm_window.f() < a.sn_cut { s.valid_flux = 0; }
    if s.valid_flux > 0 && s.median_flux > cut.f() {
        s.driver_kin_av(rng, a.is_guided_sigma, a.fit_sigma_rnd, a.losvd_rnd_medres_merit, a.bin_av, verbose, full_verbose)?;
        s.driver_sfh(rng, a.ratio, a.single_ssp, verbose)?;
    } else {
        s.driver_below_cut(rng, verbose, master)?;
    }
    Ok(())
}

/// `auto_rsp_elines_single_main(..., sps_class=StellarSynthesis, SPS_master=master)`: the `else` branch reuses and
/// modifies `master`, which is `SPS`.
/// - `cf = SPS_master.config` gets the new `*_set` lists.
/// - The driver attributes are reassigned. `mask_list`, `elines_mask_file` and `out_file` are stored as attributes
///   only, so a file mask list does not replace the master's `masks`.
/// - An ndarray mask list replaces `SPS.masks` during `_create_spectra_dict` only. Then `_multi_AV`, `_fitting_init`,
///   `ssp_init` and the common driver tail run.
/// - Below the cut, `best_redshift` and `best_sigma` stay the master's own. `best_Av` stays too, if a previous
///   below-cut run created it; otherwise it is `cf.AV`.
pub fn auto_rsp_elines_single_main_master(rng: &mut LegacyRandomState, master: &mut StellarSynthesis, wavelength: &[f64],
                                          flux: &[f64], eflux: &[f64], a: &RspSingleArgs) -> Result<(), SynthError> { let _prof = crate::prof::scope("synthesis::auto_rsp_elines_single_main_master");
    if a.full_verbose != 0 { return Err(SynthError::Unsupported("full_verbose driver prints".into())); }
    if a.plot.unwrap_or(0) != 0 { return Err(SynthError::Unsupported("plotting".into())); }
    master.cfx.redshift_set = Some(a.redshift_set); master.cfx.sigma_set = Some(a.sigma_set); master.cfx.av_set = Some(a.av_set);
    let fit_gas = if a.guided_errors.is_some() { false } else { a.fit_gas };
    master.out_file = a.out_file.clone();
    master.spec_id = a.spec_id;
    master.full_verbose = a.full_verbose;
    let at = DriverAttrs { sigma_inst: a.sigma_inst, w_min: a.w_min, w_max: a.w_max, nl_w_min: a.nl_w_min, nl_w_max: a.nl_w_max,
                           r_v: a.r_v, extlaw: a.extlaw.clone(), min: a.min, max: a.max, fit_gas, guided_errors: a.guided_errors,
                           plot: a.plot, verbose: a.verbose };
    match &a.mask_list {
        Some(MaskList::Array(t)) => {
            let original = master.masks.take();
            master.masks = Some(t.clone());
            let r = master.driver_assign(wavelength, flux, eflux, &at, a.y_ratio.clone());
            master.masks = original;
            r?;
        }
        _ => master.driver_assign(wavelength, flux, eflux, &at, a.y_ratio.clone())?,
    }
    driver_tail(master, rng, wavelength, flux, a, true)
}


impl StellarSynthesis {
    /// The `stpopsynt::CoeffsMcView` of a pyFIT3D StPopSynt state.
    pub fn fit3d_coeffs_view(&self) -> Result<crate::stpopsynt::CoeffsMcView<'_>, SynthError> {
        let m = self.fit3d_models.as_ref().ok_or_else(|| SynthError::Unsupported("not a pyFIT3D StPopSynt".into()))?;
        let mc = &self.mc;
        Ok(crate::stpopsynt::CoeffsMcView {
            n_models: m.n_models, age_models: &m.age_models, metallicity_models: &m.metallicity_models, mass_to_light: &m.mass_to_light,
            coeffs_ssp_mc: Some(&mc.coeffs_ssp_mc), coeffs_norm: &mc.coeffs_norm, min_coeffs_norm: &mc.min_coeffs_norm,
            coeffs_ssp_mc_rms: &mc.coeffs_ssp_mc_rms, coeffs_input_mc: &mc.coeffs_input_mc, coeffs_input_mc_rms: &mc.coeffs_input_mc_rms,
            best_av: self.best_av.f(), verbose: crate::stpopsynt::Verbose::Int(self.verbose),
        })
    }

    /// The `stpopsynt::ResultsView` of an lvmdap StellarSynthesis for the inherited `StPopSynt.output_to_screen`:
    /// lvmdap `_MC_averages` never sets the age/metallicity attributes, so they keep the int 0 of `ssp_init`.
    pub fn lvm_results_view(&self) -> Result<crate::stpopsynt::ResultsView, SynthError> {
        let none = || SynthError::Type("TypeError: unsupported format string passed to NoneType.__format__".into());
        let i0 = PyNum::Int(0);
        let out: Vec<PyNum> = self.mc.output_results.iter().map(|v| v.ok_or_else(none)).collect::<Result<_, _>>()?;
        Ok(crate::stpopsynt::ResultsView {
            output_results: out, rms: self.mc.rms, med_flux: self.mc.med_flux,
            best_redshift: self.best_redshift, e_redshift: self.e_redshift.ok_or_else(none)?, best_sigma: self.best_sigma,
            e_sigma: self.e_sigma.ok_or_else(none)?, av_min: self.mc.av_min, e_av_min: self.mc.e_av_min,
            age_min: i0, e_age_min: i0, met_min: i0, e_met_min: i0,
            age_min_mass: i0, e_age_min_mass: i0, met_min_mass: i0, e_met_min_mass: i0,
            systemic_velocity: PyNum::Float(self.systemic_velocity), sigma_inst_is_none: self.sigma_inst.is_none(),
        })
    }

    /// The `stpopsynt::ResultsView` after `resume_results` (pyFIT3D attributes; int 0 before `_MC_averages`).
    pub fn fit3d_results_view(&self) -> Result<crate::stpopsynt::ResultsView, SynthError> {
        let none = || SynthError::Type("TypeError: unsupported format string passed to NoneType.__format__".into());
        let i0 = PyNum::Int(0);
        let fl = PyNum::Float;
        let f = self.fit3d_mc.as_ref();
        let g = |h: fn(&crate::stpopsynt::McAverages) -> f64| f.map(|m| fl(h(m))).unwrap_or(i0);
        let out: Vec<PyNum> = self.mc.output_results.iter().map(|v| v.ok_or_else(none)).collect::<Result<_, _>>()?;
        Ok(crate::stpopsynt::ResultsView {
            output_results: out, rms: self.mc.rms, med_flux: self.mc.med_flux,
            best_redshift: self.best_redshift, e_redshift: self.e_redshift.ok_or_else(none)?, best_sigma: self.best_sigma,
            e_sigma: self.e_sigma.ok_or_else(none)?, av_min: g(|m| m.av_min), e_av_min: g(|m| m.e_av_min),
            age_min: f.map(|m| m.age_min).unwrap_or(i0), e_age_min: g(|m| m.e_age_min),
            met_min: f.map(|m| m.met_min).unwrap_or(i0), e_met_min: g(|m| m.e_met_min),
            age_min_mass: g(|m| m.age_min_mass), e_age_min_mass: g(|m| m.e_age_min_mass),
            met_min_mass: g(|m| m.met_min_mass), e_met_min_mass: g(|m| m.e_met_min_mass),
            systemic_velocity: fl(self.systemic_velocity), sigma_inst_is_none: self.sigma_inst.is_none(),
        })
    }
}

/// pyFIT3D `auto_ssp_elines_single_main(..., sps_class=StPopSynt)` (same keyword set as `RspSingleArgs`; the
/// `bin_AV`, `SN_CUT`, strict-bounds, `nl_ratio_smooth_dw` and `full_verbose` fields do not exist in this driver and are ignored).
/// - Builds the config and `StPopSynt`, prints the median raw flux line.
/// - Above the cut: `non_linear_fit`, `calc_SN_norm_window`, then the SFH loop (`gas_fit`, `ssp_single_fit` or
///   `ssp_fit(n_MC=20)`, `resume_results`, and for the MC fit `output_coeffs_MC_to_screen` and `output_to_screen`).
/// - Below it, sets `cut` and prints the message.
/// Returns `SPS` (`cf` is `SPS.config`). Plotting is refused.
pub fn auto_ssp_elines_single_main(rng: &mut LegacyRandomState, wavelength: &[f64], flux: &[f64], eflux: &[f64], a: &RspSingleArgs)
                                   -> Result<StellarSynthesis, SynthError> {
    if a.plot.unwrap_or(0) != 0 { return Err(SynthError::Unsupported("plotting".into())); }
    let sets = [Some(a.redshift_set), Some(a.sigma_set), Some(a.av_set)];
    let cf = ConfigAutoSsp::new(&a.config_file, sets, false, a.lvmdap_dir.as_deref()).map_err(|e| SynthError::Value(format!("{e:?}")))?;
    let fit_gas = if a.guided_errors.is_some() { false } else { a.fit_gas };
    let mut sa = SynthArgs::new(a.ssp_file.clone(), &a.out_file);
    sa.ssp_nl_fit_file = a.ssp_nl_fit_file.clone(); sa.sigma_inst = a.sigma_inst; sa.min = a.min; sa.max = a.max;
    sa.w_min = a.w_min; sa.w_max = a.w_max; sa.nl_w_min = a.nl_w_min; sa.nl_w_max = a.nl_w_max;
    sa.elines_mask_file = a.elines_mask_file.clone(); sa.mask_list = a.mask_list.clone(); sa.r_v = a.r_v; sa.extlaw = a.extlaw.clone();
    sa.ratio_master = a.y_ratio.clone(); sa.fit_gas = fit_gas; sa.verbose = a.verbose; sa.full_verbose = 0; sa.plot = a.plot;
    sa.guided_errors = a.guided_errors; sa.argv0 = a.argv0.clone(); sa.scalar_flux = a.scalar_flux;
    let mut s = StellarSynthesis::new_stpopsynt(cf, wavelength, flux, eflux, &sa)?;
    s.spec_id = a.spec_id;
    let cut = s.config.cut_median_flux;
    let msg_cut = if cut.f() == 0.0 { " - Warning: no cut (CUT_MEDIAN_FLUX = 0)".to_string() } else { format!(" - cut value: {:>6}", fmt_f(cut, 4)) };
    println!("-> median raw flux = {:>6}{}", fmt_f(PyNum::Float(s.median_flux), 4), msg_cut);
    s.fit3d_cut = Some(false);
    if s.valid_flux > 0 && s.median_flux > cut.f() {
        s.non_linear_fit(rng, a.is_guided_sigma, a.fit_sigma_rnd, a.losvd_rnd_medres_merit, false)?;
        s.calc_sn_norm_window()?;
        let mut min_chi_sq = 1e12;
        let mut n_iter = 0i64;
        let (mdcs, mni) = (s.config.min_delta_chi_sq, s.config.max_n_iter);
        while min_chi_sq > mdcs.f() && (n_iter as f64) < mni.f() {
            println!("Deriving SFH... attempt {} of {}", n_iter + 1, fmt_s(mni));
            s.gas_fit(rng, a.ratio)?;
            let now = if a.single_ssp { s.ssp_single_fit()? } else { s.ssp_fit(rng, 20)? };
            s.resume_results()?;
            println!("Deriving SFH... attempt {} DONE!", n_iter + 1);
            if !a.single_ssp {
                print!("{}", crate::stpopsynt::output_coeffs_mc_to_screen_text(&s.fit3d_coeffs_view()?));
                let txt = crate::stpopsynt::output_to_screen_text(&s.fit3d_results_view()?).map_err(SynthError::Value)?;
                print!("{txt}");
            }
            if now < min_chi_sq { min_chi_sq = now; }
            n_iter += 1;
        }
    } else {
        s.fit3d_cut = Some(true);
        println!("-> median flux below cut: unable to perform analysis.");
    }
    Ok(s)
}

/// pyFIT3D `auto_ssp_elines_single_main(..., sps_class=StellarSynthesis)` (the dap.231118/dap.231124 legacy copies).
/// - The lvmdap constructor runs with the driver's keywords: `R_V`/`extlaw` None (3.1/'CCM'), `verbose` False and the
///   default `full_verbose`. No driver attributes are reassigned afterwards.
/// - The loop is the StPopSynt one. Inherited StPopSynt methods run on the lvmdap object, except `_MC_averages` (inside
///   `ssp_fit`) and `output_coeffs_MC_to_screen`, which lvmdap overrides. `output_to_screen` is StPopSynt's.
/// Plotting is refused.
pub fn auto_ssp_elines_single_main_stellar(rng: &mut LegacyRandomState, wavelength: &[f64], flux: &[f64], eflux: &[f64], a: &RspSingleArgs)
                                           -> Result<StellarSynthesis, SynthError> {
    if a.plot.unwrap_or(0) != 0 { return Err(SynthError::Unsupported("plotting".into())); }
    let sets = [Some(a.redshift_set), Some(a.sigma_set), Some(a.av_set)];
    let cf = ConfigAutoSsp::new(&a.config_file, sets, false, a.lvmdap_dir.as_deref()).map_err(|e| SynthError::Value(format!("{e:?}")))?;
    let fit_gas = if a.guided_errors.is_some() { false } else { a.fit_gas };
    let mut sa = SynthArgs::new(a.ssp_file.clone(), &a.out_file);
    sa.ssp_nl_fit_file = a.ssp_nl_fit_file.clone(); sa.sigma_inst = a.sigma_inst; sa.min = a.min; sa.max = a.max;
    sa.w_min = a.w_min; sa.w_max = a.w_max; sa.nl_w_min = a.nl_w_min; sa.nl_w_max = a.nl_w_max;
    sa.elines_mask_file = a.elines_mask_file.clone(); sa.mask_list = a.mask_list.clone(); sa.r_v = a.r_v; sa.extlaw = a.extlaw.clone();
    sa.ratio_master = a.y_ratio.clone(); sa.fit_gas = fit_gas; sa.verbose = a.verbose; sa.full_verbose = 0; sa.plot = a.plot;
    sa.guided_errors = a.guided_errors; sa.argv0 = a.argv0.clone();
    let mut s = StellarSynthesis::new(cf, wavelength, flux, eflux, &sa)?;
    s.spec_id = a.spec_id;
    let cut = s.config.cut_median_flux;
    let msg_cut = if cut.f() == 0.0 { " - Warning: no cut (CUT_MEDIAN_FLUX = 0)".to_string() } else { format!(" - cut value: {:>6}", fmt_f(cut, 4)) };
    println!("-> median raw flux = {:>6}{}", fmt_f(PyNum::Float(s.median_flux), 4), msg_cut);
    s.fit3d_cut = Some(false);
    if s.valid_flux > 0 && s.median_flux > cut.f() {
        s.non_linear_fit(rng, a.is_guided_sigma, a.fit_sigma_rnd, a.losvd_rnd_medres_merit, false)?;
        s.calc_sn_norm_window()?;
        let mut min_chi_sq = 1e12;
        let mut n_iter = 0i64;
        let (mdcs, mni) = (s.config.min_delta_chi_sq, s.config.max_n_iter);
        while min_chi_sq > mdcs.f() && (n_iter as f64) < mni.f() {
            println!("Deriving SFH... attempt {} of {}", n_iter + 1, fmt_s(mni));
            s.gas_fit(rng, a.ratio)?;
            let now = if a.single_ssp { s.ssp_single_fit()? } else { s.ssp_fit(rng, 20)? };
            s.resume_results()?;
            println!("Deriving SFH... attempt {} DONE!", n_iter + 1);
            if !a.single_ssp {
                s.output_coeffs_mc_to_screen();
                let txt = crate::stpopsynt::output_to_screen_text(&s.lvm_results_view()?).map_err(SynthError::Value)?;
                print!("{txt}");
            }
            if now < min_chi_sq { min_chi_sq = now; }
            n_iter += 1;
        }
    } else {
        s.fit3d_cut = Some(true);
        println!("-> median flux below cut: unable to perform analysis.");
    }
    Ok(s)
}

/// Keyword arguments of pyFIT3D `auto_ssp_spec` (`error_file` and `losvd_in_AA` are accepted but unused, as in the
/// reference).
#[derive(Clone, Debug)]
pub struct SspSpecArgs {
    pub spec_file: PathBuf, pub ssp_models_file: PathBuf, pub out_file: String, pub config_file: PathBuf,
    pub variance_error_column: bool, pub nl_ssp_models_file: Option<PathBuf>, pub instrumental_dispersion: Option<f64>,
    pub wl_range: Option<[Option<f64>; 2]>, pub nl_wl_range: Option<[Option<f64>; 2]>, pub mask_list: Option<MaskList>,
    pub elines_mask_file: Option<PathBuf>, pub redshift_set: Option<[Option<PyNum>; 4]>, pub losvd_set: Option<[Option<PyNum>; 4]>,
    pub av_set: Option<[Option<PyNum>; 4]>, pub fit_gas: bool, pub fit_sigma_rnd: bool, pub single_ssp: bool, pub plot: Option<i64>,
    pub min: Option<f64>, pub max: Option<f64>, pub seed: Option<i64>, pub ratio: Option<bool>, pub losvd_rnd_medres_merit: bool,
    pub verbose: i64, pub r_v: Option<f64>, pub extlaw: Option<String>, pub lvmdap_dir: Option<String>, pub argv0: String,
}

impl SspSpecArgs {
    pub fn new(spec_file: PathBuf, ssp_models_file: PathBuf, out_file: &str, config_file: PathBuf) -> Self {
        Self { spec_file, ssp_models_file, out_file: out_file.into(), config_file, variance_error_column: false, nl_ssp_models_file: None,
               instrumental_dispersion: None, wl_range: None, nl_wl_range: None, mask_list: None, elines_mask_file: None,
               redshift_set: None, losvd_set: None, av_set: None, fit_gas: true, fit_sigma_rnd: true, single_ssp: false, plot: None,
               min: None, max: None, seed: None, ratio: None, losvd_rnd_medres_merit: false, verbose: 0, r_v: None, extlaw: None,
               lvmdap_dir: None, argv0: String::new() }
    }
}

impl StellarSynthesis {
    /// pyFIT3D `StPopSynt.output_gas_emission(filename, spec_id, append)` on this state's systems.
    pub fn fit3d_output_gas_emission(&mut self, filename: &Path, spec_id: Option<crate::gas_output::SpecId>, append: bool)
                                     -> Result<(), SynthError> {
        use crate::fit_elines::ElinesFit;
        use crate::stpopsynt::GasSystem;
        let n = self.config.systems.len().min(self.config.systems_config.len());
        if self.systems_el.len() < n { self.systems_el.resize(n, None); }
        let cfgs = &self.config.systems_config;
        let mut sys: Vec<GasSystem> = self.systems_el.iter_mut().take(n).zip(cfgs).map(|(el, cf)| match el {
            Some(ElinesFit::Rnd(e)) => GasSystem::Rnd(e),
            Some(ElinesFit::Lm(e)) => GasSystem::Lm(e),
            None => GasSystem::Unfitted(cf),
        }).collect();
        crate::stpopsynt::output_gas_emission(self.fit_gas, &mut sys, filename, spec_id, append).map_err(|e| SynthError::Io(format!("{e:?}")))
    }
}

/// pyFIT3D `auto_ssp_spec(...)` with every `time.time()` read returning `now` (and `resolve_random_seed` outside a
/// run context).
/// - The seed is `seed`, or `int(now)` from the printed `print_time()`; `np.random.seed(seed)` re-initialises `rng`
///   (the caller's generator, so its state is observable after a reference error).
/// - `read_spectra` uses the 0.1*sqrt(|flux|) error function; `error_file` is never read, as in the reference.
/// - The previous results files are removed, `auto_ssp_elines_single_main` runs, then the outputs:
///   - elines (when `fit_gas`);
///   - for the MC fit: `output_fits`, then `output_coeffs_MC(write_header=True)`, which always raises the reference
///     TypeError (pyFIT3D `print_verbose` has no `file` argument), so `output` and the final time lines are never reached;
///   - for `single_ssp`: the chi_sq table, then '# TIME' and '# SECONDS = 0'.
/// - With `verbose`, the mean input S/N is printed. Where `ef == 0` it would read uninitialised `np.divide` output,
///   so such inputs are refused (D8).
pub fn auto_ssp_spec(rng: &mut LegacyRandomState, a: &SspSpecArgs, now: f64) -> Result<StellarSynthesis, SynthError> {
    auto_ssp_spec_impl(rng, a, now, false)
}

/// `lvmdap.modelling.auto_rsp_tools.auto_ssp_spec` (also behind its `auto_ssp_elines_single` and
/// `auto_ssp_elines_rnd`). It is the pyFIT3D body without `lvmdap_dir`, but `auto_rsp_tools` never defines or imports
/// `auto_ssp_elines_single_main`. After the seed, the file cleaning, `read_spectra` and the verbose S/N line, it
/// raises NameError.
pub fn auto_rsp_tools_auto_ssp_spec(rng: &mut LegacyRandomState, a: &SspSpecArgs, now: f64) -> Result<StellarSynthesis, SynthError> {
    auto_ssp_spec_impl(rng, a, now, true)
}

fn name_error_single_main() -> SynthError { SynthError::Name("NameError: name 'auto_ssp_elines_single_main' is not defined".into()) }

fn auto_ssp_spec_impl(rng: &mut LegacyRandomState, a: &SspSpecArgs, now: f64, lvmdap: bool) -> Result<StellarSynthesis, SynthError> {
    use crate::pyio::{clean_preview_results_files, print_time, read_spectra, FError};
    let time_ini_run = print_time(false, None, true, now);
    let seed = match a.seed { Some(s) => print_time(true, Some(s as f64), false, now), None => print_time(true, None, false, now) };
    if !(0..=u32::MAX as i64).contains(&seed) {
        return Err(SynthError::Value("ValueError: Seed must be between 0 and 2**32 - 1".into()));
    }
    *rng = LegacyRandomState::new(seed as u32);
    let ratio = a.ratio.unwrap_or(true);
    let nl_file = a.nl_ssp_models_file.clone().unwrap_or_else(|| a.ssp_models_file.clone());
    let out = &a.out_file;
    let (f_elines, f_single, f_coeffs, f_fit) = (format!("elines_{out}"), format!("single_{out}"), format!("coeffs_{out}"), format!("output.{out}.fits"));
    let (w_min, w_max) = a.wl_range.map(|r| (r[0], r[1])).unwrap_or((None, None));
    let (nl_w_min, nl_w_max) = a.nl_wl_range.map(|r| (r[0], r[1])).unwrap_or((None, None));
    clean_preview_results_files([Path::new(out), Path::new(&f_elines), Path::new(&f_single), Path::new(&f_coeffs), Path::new(&f_fit)])
        .map_err(|e| SynthError::Io(format!("{e:?}")))?;
    let ferr = |x: &[f64]| -> Vec<f64> { x.iter().map(|v| 0.1 * v.abs().sqrt()).collect() };
    let (wl, f, ef) = read_spectra(&a.spec_file, FError::Func(&ferr), a.variance_error_column).map_err(|e| SynthError::Io(format!("{e:?}")))?;
    if a.verbose != 0 {
        if ef.iter().any(|&e| e == 0.0) {
            return Err(SynthError::Unsupported("D8: np.divide(f, ef, where=ef != 0) without out= in auto_ssp_spec".into()));
        }
        let sn: Vec<f64> = f.iter().zip(&ef).map(|(x, e)| x / e).filter(|v| v.is_finite()).collect();
        pv(&format!("-> mean input S/N: {}", py_repr_f64(np_sum(&sn) / sn.len() as f64)), a.verbose);
    }
    let mut d = RspSingleArgs::new(a.ssp_models_file.clone(), a.config_file.clone(), out);
    d.ssp_nl_fit_file = Some(nl_file); d.sigma_inst = a.instrumental_dispersion; d.mask_list = a.mask_list.clone();
    d.elines_mask_file = a.elines_mask_file.clone(); d.min = a.min; d.max = a.max; d.w_min = w_min; d.w_max = w_max;
    d.nl_w_min = nl_w_min; d.nl_w_max = nl_w_max;
    d.redshift_set = a.redshift_set.unwrap_or([None; 4]); d.sigma_set = a.losvd_set.unwrap_or([None; 4]); d.av_set = a.av_set.unwrap_or([None; 4]);
    d.plot = a.plot; d.single_ssp = a.single_ssp; d.ratio = ratio; d.fit_sigma_rnd = a.fit_sigma_rnd; d.fit_gas = a.fit_gas;
    d.losvd_rnd_medres_merit = a.losvd_rnd_medres_merit; d.verbose = a.verbose; d.r_v = a.r_v; d.extlaw = a.extlaw.clone();
    d.lvmdap_dir = a.lvmdap_dir.clone(); d.argv0 = a.argv0.clone();
    if lvmdap { return Err(name_error_single_main()); }
    let mut s = auto_ssp_elines_single_main(rng, &wl, &f, &ef, &d)?;
    if a.fit_gas { s.fit3d_output_gas_emission(Path::new(&f_elines), None, true)?; }
    if !a.single_ssp {
        let sp = s.spectra.as_ref().unwrap();
        // self.output_spectra_list: built by ssp_init and rebuilt by resume_results with the same expressions; no
        // array it lists changes afterwards, so it equals the expressions on the final state (also below the cut)
        let (ofr, ms, mj) = (&sp.orig_flux_ratio, &sp.model_ssp_min, &sp.model_joint);
        let list = vec![ofr.clone(), ms.clone(), mj.clone(), sp.res_ssp_no_corr.clone(),
                        ofr.iter().zip(mj).map(|(a, b)| a - b).collect::<Vec<f64>>(),
                        (0..ofr.len()).map(|i| ofr[i] - (mj[i] - ms[i])).collect::<Vec<f64>>()];
        crate::stpopsynt::output_fits(Path::new(&f_fit), &list, &sp.raw_wave, &a.argv0, crate::gas_maps::VERSION, now, now)
            .map_err(SynthError::Io)?;
        crate::stpopsynt::output_coeffs_mc(&s.fit3d_coeffs_view()?, Path::new(&f_coeffs), true).map_err(SynthError::Type)?;
        unreachable!("output_coeffs_MC(write_header=True) always raises");
    }
    // without ssp_single_fit (below the cut) `self.output_table` does not exist: the header line is written first
    let table = s.fit3d_output_table.clone();
    crate::stpopsynt::output_single_ssp(Path::new(&f_coeffs.replace("coeffs", "chi_sq")), table.as_deref().unwrap_or(&[])).map_err(SynthError::Value)?;
    if table.is_none() { return Err(SynthError::Name("AttributeError: 'StPopSynt' object has no attribute 'output_table'".into())); }
    let time_end = print_time(false, None, false, now);
    println!("# SECONDS = {}", time_end - time_ini_run);
    Ok(s)
}

/// pyFIT3D `auto_ssp_elines_rnd_rss_main(wavelength, rss_flux, rss_eflux, output_files, ...)` with the three outputs
/// as files that are already open and truncated (written in append mode here). For each fibre `i`:
/// - optional verbose header and guided-parameter lines;
/// - the `is_guided_sigma` sigma window for `i > 0`;
/// - `auto_ssp_elines_single_main` (`single_ssp=False`, the driver's default verbose `False`);
/// - `y_ratio = SPS.ratio_master`, then the elines output (`spec_id=i`) when not guided;
/// - `output_coeffs_MC(write_header=i==0)`.
/// For the first fibre that call always raises the reference TypeError (pyFIT3D `print_verbose` has no `file`
/// argument), so nothing later is reachable. An empty RSS raises the ValueError of the final `transpose`.
/// Rows must be float64: the reference keeps float32 arithmetic for float32 rows, which is refused.
#[allow(clippy::too_many_arguments)]
pub fn auto_ssp_elines_rnd_rss_main(rng: &mut LegacyRandomState, wavelength: &[f64], rss_flux: &[Vec<f64>], rss_eflux: &[Vec<f64>],
                                    output_files: [&Path; 3], a: &RspSingleArgs,
                                    guided: Option<&([Vec<f64>; 3], [Vec<f64>; 3])>) -> Result<(), SynthError> {
    rss_main_impl(rng, wavelength, rss_flux, rss_eflux, output_files, a, guided, false)
}

/// `lvmdap.modelling.auto_rsp_tools.auto_ssp_elines_rnd_rss_main`. It is the pyFIT3D body (which also passes
/// `verbose` to the per-fibre driver), but `auto_ssp_elines_single_main` is undefined in that module. For the first
/// fibre it raises NameError, after the system parameters, the verbose header and the guided lines.
#[allow(clippy::too_many_arguments)]
pub fn auto_rsp_tools_auto_ssp_elines_rnd_rss_main(rng: &mut LegacyRandomState, wavelength: &[f64], rss_flux: &[Vec<f64>], rss_eflux: &[Vec<f64>],
                                                   output_files: [&Path; 3], a: &RspSingleArgs,
                                                   guided: Option<&([Vec<f64>; 3], [Vec<f64>; 3])>) -> Result<(), SynthError> {
    rss_main_impl(rng, wavelength, rss_flux, rss_eflux, output_files, a, guided, true)
}

#[allow(clippy::too_many_arguments)]
fn rss_main_impl(rng: &mut LegacyRandomState, wavelength: &[f64], rss_flux: &[Vec<f64>], rss_eflux: &[Vec<f64>],
                 output_files: [&Path; 3], a: &RspSingleArgs,
                 guided: Option<&([Vec<f64>; 3], [Vec<f64>; 3])>, lvmdap: bool) -> Result<(), SynthError> {
    let [elines_out, coeffs_out, _summary_out] = output_files;
    let guided_nl = guided.is_some();
    let ns = rss_flux.len();
    let (input_delta_sigma, input_max_sigma, input_min_sigma) = (a.sigma_set[1], a.sigma_set[3], a.sigma_set[2]);
    let mut d = a.clone();
    d.single_ssp = false;
    d.verbose = 0;
    d.y_ratio = None;
    let mut sigma_seq: Vec<f64> = vec![];
    if !guided_nl {
        let tmp = ConfigAutoSsp::new(&a.config_file, [None, None, None], false, a.lvmdap_dir.as_deref()).map_err(|e| SynthError::Value(format!("{e:?}")))?;
        for elcf in &tmp.systems_config { let _ = crate::gas_maps::create_emission_lines_parameters(elcf, &[ns]); }
    }
    let mut prev_best_sigma: Option<PyNum> = None;
    for i in 0..ns.min(rss_eflux.len()) {
        pv(&format!("\n# ID {i}/{} ===============================================\n", ns as i64 - 1), a.verbose);
        if let Some((g, ge)) = guided {
            let at = |v: &Vec<f64>| v.get(i).copied().ok_or_else(|| SynthError::Index(format!("IndexError: index {i} is out of bounds for axis 0 with size {}", v.len())));
            let (z, sg, av) = (at(&g[0])?, at(&g[1])?, at(&g[2])?);
            d.redshift_set[0] = Some(PyNum::Float(z)); d.redshift_set[1] = Some(PyNum::Int(0));
            d.sigma_set[0] = Some(PyNum::Float(sg)); d.sigma_set[1] = Some(PyNum::Int(0));
            d.av_set[0] = Some(PyNum::Float(av)); d.av_set[1] = Some(PyNum::Int(0));
            let e = [at(&ge[0])?, at(&ge[1])?, at(&ge[2])?];
            d.guided_errors = Some(e);
            pv("-> Forcing non-linear fit parameters (input guided):", a.verbose);
            pv(&format!("-> input_guided_redshift:{} e:{}", py_repr_f64(z), py_repr_f64(e[0])), a.verbose);
            pv(&format!("-> input_guided_sigma:{} e:{}", py_repr_f64(sg), py_repr_f64(e[1])), a.verbose);
            pv(&format!("-> input_guided_AV:{} e:{}", py_repr_f64(av), py_repr_f64(e[2])), a.verbose);
        }
        if i > 0 && !guided_nl && a.is_guided_sigma {
            let bs = prev_best_sigma.unwrap();
            if bs.f() > 0.0 { sigma_seq.push(bs.f()); }
            let mut guided_sigma = bs;
            let n_seq_last = ((0.2 * i as f64) as usize).max(10);
            if sigma_seq.len() > n_seq_last { guided_sigma = PyNum::Float(np_median(&sigma_seq[sigma_seq.len() - n_seq_last..])); }
            let none = || SynthError::Type("TypeError: unsupported operand type(s) for -: 'float' and 'NoneType'".into());
            let ids = input_delta_sigma.ok_or_else(none)?.f();
            d.sigma_set[0] = Some(guided_sigma);
            let mut mn = guided_sigma.f() - ids;
            let mut mx = guided_sigma.f() + ids;
            d.sigma_set[1] = Some(PyNum::Float(0.25 * ids));
            if mn < input_min_sigma.ok_or_else(none)?.f() { mn = input_min_sigma.unwrap().f(); }
            if mx > input_max_sigma.ok_or_else(none)?.f() { mx = input_max_sigma.unwrap().f(); }
            d.sigma_set[2] = Some(PyNum::Float(mn)); d.sigma_set[3] = Some(PyNum::Float(mx));
            return Err(SynthError::Unsupported("unreachable: fibres after the first (the reference raises at i == 0)".into()));
        }
        if lvmdap { return Err(name_error_single_main()); }
        let mut s = auto_ssp_elines_single_main(rng, wavelength, &rss_flux[i], &rss_eflux[i], &d)?;
        d.y_ratio = Some(s.ratio_master.clone());
        if !guided_nl { s.fit3d_output_gas_emission(elines_out, Some(crate::gas_output::SpecId::One(i as i64)), true)?; }
        crate::stpopsynt::output_coeffs_mc(&s.fit3d_coeffs_view()?, coeffs_out, i == 0).map_err(SynthError::Type)?;
        prev_best_sigma = Some(s.best_sigma);
        return Err(SynthError::Unsupported("unreachable: output_coeffs_MC(write_header=True) raises for the first fibre".into()));
    }
    Err(SynthError::Value("ValueError: axes don't match array".into()))
}

/// Keyword arguments of pyFIT3D `auto_ssp_elines_rnd_rss`.
#[derive(Clone, Debug)]
pub struct SspRssArgs {
    pub spec_file: PathBuf, pub ssp_file: PathBuf, pub out_file: String, pub config_file: PathBuf, pub plot: Option<i64>,
    pub error_file: Option<PathBuf>, pub ssp_nl_fit_file: Option<PathBuf>, pub sigma_inst: Option<f64>, pub mask_list: Option<MaskList>,
    pub min: Option<f64>, pub max: Option<f64>, pub w_min: Option<f64>, pub w_max: Option<f64>, pub nl_w_min: Option<f64>,
    pub nl_w_max: Option<f64>, pub elines_mask_file: Option<PathBuf>,
    pub redshift_set: [Option<PyNum>; 4], pub sigma_set: [Option<PyNum>; 4], pub av_set: [Option<PyNum>; 4],
    pub seed: Option<i64>, pub is_guided_sigma: bool, pub ratio: Option<bool>, pub guided_nl_file: Option<PathBuf>,
    pub lvmdap_dir: Option<String>, pub argv0: String,
    /// Only the lvmdap `auto_rsp_tools` copy has this parameter (passed to its `_rss_main`).
    pub verbose: i64,
}

/// pyFIT3D `auto_ssp_elines_rnd_rss(...)`, with every `time.time()` read returning `now`.
/// - Seeds `rng` as `auto_ssp_spec` does.
/// - Reads the guided CSV (columns 5..10: AV, e_AV, redshift, e_redshift, sigma, e_sigma).
/// - Removes the previous results, then `load_rss(spec_file, error_file, output_seds=guided)`.
/// - Truncates the elines, coeffs and summary files (`open(..., "w")`), then runs `auto_ssp_elines_rnd_rss_main`.
/// Its first-fibre TypeError ends the run, so `dump_rss_output` and the time lines are never reached.
pub fn auto_ssp_elines_rnd_rss(rng: &mut LegacyRandomState, a: &SspRssArgs, now: f64) -> Result<(), SynthError> {
    rss_impl(rng, a, now, false)
}

/// `lvmdap.modelling.auto_rsp_tools.auto_ssp_elines_rnd_rss`: the pyFIT3D body plus `verbose`, ending in the NameError
/// of its `_rss_main` for the first fibre.
pub fn auto_rsp_tools_auto_ssp_elines_rnd_rss(rng: &mut LegacyRandomState, a: &SspRssArgs, now: f64) -> Result<(), SynthError> {
    rss_impl(rng, a, now, true)
}

fn rss_impl(rng: &mut LegacyRandomState, a: &SspRssArgs, now: f64, lvmdap: bool) -> Result<(), SynthError> {
    use crate::auto_ssp::{load_rss, RssArray, RssWave};
    use crate::pyio::{clean_preview_results_files, print_time};
    let ratio = a.ratio.unwrap_or(true);
    let nl = a.ssp_nl_fit_file.clone().unwrap_or_else(|| a.ssp_file.clone());
    let out = &a.out_file;
    let (f_elines, f_single, f_coeffs, f_fit) = (format!("elines_{out}"), format!("single_{out}"), format!("coeffs_{out}"), format!("output.{out}.fits.gz"));
    let _time_ini_run = print_time(false, None, true, now);
    let seed = match a.seed { Some(s) => print_time(true, Some(s as f64), false, now), None => print_time(true, None, false, now) };
    if !(0..=u32::MAX as i64).contains(&seed) { return Err(SynthError::Value("ValueError: Seed must be between 0 and 2**32 - 1".into())); }
    *rng = LegacyRandomState::new(seed as u32);
    let guided = match &a.guided_nl_file {
        None => None,
        Some(p) => {
            let (v, nr, nc) = crate::fit3d_seg_files::genfromtxt_csv(p).map_err(SynthError::Value)?;
            if nc <= 10 { return Err(SynthError::Index(format!("IndexError: index 10 is out of bounds for axis 1 with size {nc}"))); }
            if nr == 1 { return Err(SynthError::Index("IndexError: invalid index to scalar variable.".into())); }
            let col = |j: usize| -> Vec<f64> { (0..nr).map(|r| v[r * nc + j]).collect() };
            Some(([col(7), col(9), col(5)], [col(8), col(10), col(6)]))
        }
    };
    clean_preview_results_files([Path::new(out), Path::new(&f_elines), Path::new(&f_single), Path::new(&f_coeffs), Path::new(&f_fit)])
        .map_err(|e| SynthError::Io(format!("{e:?}")))?;
    let (wl, fl, ef) = load_rss(&a.spec_file, a.error_file.as_deref(), guided.is_some()).map_err(SynthError::Value)?;
    let wl = match wl { RssWave::Float(w) => w, RssWave::Int(_) => return Err(SynthError::Unsupported("integer RSS wavelengths".into())) };
    let rows = |x: RssArray| -> Result<Vec<Vec<f64>>, SynthError> { match x {
        RssArray::F64(v, sh) if sh.len() == 2 => Ok(v.chunks(sh[1].max(1)).take(sh[0]).map(|c| c.to_vec()).collect()),
        // a 1-D spectrum (output_seds): the driver iterates over its scalars
        RssArray::F64(v, sh) if sh.len() == 1 => Ok(v.iter().map(|&x| vec![x]).collect()),
        RssArray::F64(..) => Err(SynthError::Unsupported("RSS with more than 2 dimensions".into())),
        RssArray::F32(..) => Err(SynthError::Unsupported("float32 RSS rows (the reference keeps float32 arithmetic)".into())),
    } };
    let (fr, er) = (rows(fl)?, rows(ef)?);
    for f in [&f_elines, &f_coeffs, out] { std::fs::File::create(f).map_err(|e| SynthError::Io(format!("OSError: {e}")))?; }
    let mut d = RspSingleArgs::new(a.ssp_file.clone(), a.config_file.clone(), out);
    d.ssp_nl_fit_file = Some(nl); d.sigma_inst = a.sigma_inst; d.mask_list = a.mask_list.clone(); d.elines_mask_file = a.elines_mask_file.clone();
    d.min = a.min; d.max = a.max; d.w_min = a.w_min; d.w_max = a.w_max; d.nl_w_min = a.nl_w_min; d.nl_w_max = a.nl_w_max;
    d.redshift_set = a.redshift_set; d.sigma_set = a.sigma_set; d.av_set = a.av_set; d.plot = a.plot; d.is_guided_sigma = a.is_guided_sigma;
    d.ratio = ratio; d.lvmdap_dir = a.lvmdap_dir.clone(); d.argv0 = a.argv0.clone();
    d.scalar_flux = fr.first().map(|r| r.len() == 1).unwrap_or(false) && wl.len() != 1;
    if lvmdap { d.verbose = a.verbose; }
    rss_main_impl(rng, &wl, &fr, &er, [Path::new(&f_elines), Path::new(&f_coeffs), Path::new(out)], &d, guided.as_ref(), lvmdap)
}

/// `lvmdap.modelling.auto_rsp_tools.auto_rsp_elines_rnd(wl__w, f__w, ef__w, ssp_file, spaxel_id, ...)`.
/// - Prints the verbose START banner, then calls `auto_rsp_elines_single_main` with `out_file="NOT_USED"`,
///   `single_ssp=False` and the driver defaults it does not forward (`spec_id`, `guided_errors`, `R_V`, `extlaw`,
///   `losvd_rnd_medres_merit`), then prints the END banner.
/// - `spaxel_id`, `refine_gas`, `sigma_gas` and `out_path` are unused, as in the reference. The nl file defaults to
///   `ssp_file`.
/// - `a` carries the forwarded keywords.
pub fn auto_rsp_elines_rnd(rng: &mut LegacyRandomState, wl: &[f64], f: &[f64], ef: &[f64], a: &RspSingleArgs)
                           -> Result<StellarSynthesis, SynthError> {
    let mut d = a.clone();
    if d.ssp_nl_fit_file.is_none() { d.ssp_nl_fit_file = Some(d.ssp_file.clone()); }
    d.out_file = "NOT_USED".into();
    d.single_ssp = false; d.spec_id = None; d.guided_errors = None; d.r_v = None; d.extlaw = None; d.losvd_rnd_medres_merit = false;
    let fg = if a.fit_gas { "True" } else { "False" };
    pv("# Using predefined configuration file for the emission lines", a.verbose);
    pv("##############################", a.verbose);
    pv(&format!("# START: fitting the continuum+emission lines, fit_gas:{fg} ..."), a.verbose);
    let s = auto_rsp_elines_single_main(rng, wl, f, ef, &d)?;
    pv(&format!("# END: fitting the continuum+emission lines, fit_gas:{fg} ..."), a.verbose);
    pv("##############################", a.verbose);
    pv("# END RSP fitting...", a.verbose);
    pv("########################################", a.verbose);
    Ok(s)
}

/// `auto_rsp_elines_rnd(..., SPS_master=master)`: the same banners around `auto_rsp_elines_single_main_master`.
pub fn auto_rsp_elines_rnd_master(rng: &mut LegacyRandomState, master: &mut StellarSynthesis, wl: &[f64], f: &[f64], ef: &[f64],
                                  a: &RspSingleArgs) -> Result<(), SynthError> {
    let mut d = a.clone();
    if d.ssp_nl_fit_file.is_none() { d.ssp_nl_fit_file = Some(d.ssp_file.clone()); }
    d.out_file = "NOT_USED".into();
    d.single_ssp = false; d.spec_id = None; d.guided_errors = None; d.r_v = None; d.extlaw = None; d.losvd_rnd_medres_merit = false;
    let fg = if a.fit_gas { "True" } else { "False" };
    pv("# Using predefined configuration file for the emission lines", a.verbose);
    pv("##############################", a.verbose);
    pv(&format!("# START: fitting the continuum+emission lines, fit_gas:{fg} ..."), a.verbose);
    auto_rsp_elines_single_main_master(rng, master, wl, f, ef, &d)?;
    pv(&format!("# END: fitting the continuum+emission lines, fit_gas:{fg} ..."), a.verbose);
    pv("##############################", a.verbose);
    pv("# END RSP fitting...", a.verbose);
    pv("########################################", a.verbose);
    Ok(())
}
