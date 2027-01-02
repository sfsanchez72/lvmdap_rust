//! `dap_core.fit_individual_rss_spectrum_or_adopt_result`: the production per-fibre fit of the LVM-DAP pipeline.
//!
//! The function runs the reference steps in the reference order:
//! - **Input checks**, then `args = copy(args_copy)`. dap_core's `copy` is `deepcopy`, so the caller's
//!   namespace is unchanged.
//! - **Stellar spectrum.**
//!   - When adopting, `interpolate_emission_line_regions` builds it.
//!   - Otherwise `decompose_spectrum_masked_iterative` builds it. `process_elines_spec(interpolate_stellar=False)`
//!     runs only for its side effects, and the Ca H+K `fit_emission_line_system` derives the absorption-line
//!     redshift (unless `fixed_stellar_redshift`).
//! - **Kinematics.**
//!   - With `z_gas_input`, `interpolate_emission_line_regions` runs at the gas redshift.
//!   - With direct kinematics, the steps are: `catalogue_prior_mask`, then `measure_stellar_ccf` seeded by
//!     `SeedSequence([run seed base, crc32(str(pt_id))])`, then the `_stellar_search_parameters` /
//!     `_stellar_sigma_fallback` ranges, or the free z search.
//!   - Then the `max_stellar_sigma` limit and the optional `nnls` / `grid` kinematics.
//! - **Stellar fit.** Either the adopted RSP model (`shift_convolve` and `spec_apply_dust` of the adopted
//!   coefficients) or `auto_rsp_elines_rnd`, with or without `SPS_master`.
//! - **Early return** for `stellar_redshift_only`, with the integrated CCF template.
//! - **Continuum and PM.**
//!   - `_weighted_continuum_mask` and `_residual_continuum` give the stellar model.
//!   - Then `estimate_gas_redshift` and `fit_rss_pm_clusters`, `create_elines_model_pm`, and the second
//!     `_residual_continuum`.
//! - **Tables and NP.** The RSP/COEFFS/ELINES tables, `flux_elines_RSS_EW_cl` (NP, `max(30, N_MC)`
//!   realisations, one seed taken from the run-seed counter) and `create_elines_model_el`.
//! - **Post-processing.**
//!   - The FIT3D bootstrap (`pm_fit_engine='both'`) and `reconstruct_pm_from_strong`.
//!   - Fixed-velocity error masking, `add_emission_fit_quality`, the `id` columns, then `output_fits_hdu`.
//!
//! Refused (documented in port/discrepancies.md):
//! - `verbose=True`, because `fit_emission_line_system` verbose output is not ported.
//! - Plotting: `plot=True` and a true `args.plot`. `_plot_stellar_ccf` (whenever a CCF exists and
//!   `fixed_stellar_redshift` is set) is not drawn: the reference "plot failed" line is printed and the fit continues.
//! - The `nnls`/`grid` summary print of a non-empty `lines_masked` array (NumPy array repr).
use std::path::PathBuf;

use crate::dap_models::{add_emission_fit_quality, stellar_sigma_fallback, ModelError, Setting, Tab, TabCol};
use crate::dap_tables::{create_coeffs_table, create_elines_model_el, create_elines_model_pm, create_elines_table, create_rsp_table};
use crate::emission_system::{fit_emission_line_system, SystemError, SystemOpts};
use crate::flux_elines::{flux_elines_rss_ew_cl, NpMetadata, TabOpts};
use crate::gas_output::PyNum;
use crate::gas_redshift::{estimate_gas_redshift, GasRedshiftOpts};
use crate::npcompat::{np_median, np_sum};
use crate::pm_clusters::{fit_rss_pm_clusters_log, PmClusterArgs, PmcError};
use crate::pm_reconstruct::{reconstruct_pm_from_strong, PmError};
use crate::pyio::Table;
use crate::residual_cont::{residual_continuum, weighted_continuum_mask, Legacy};
use crate::rng::LegacyRandomState;
use crate::rss_fiber_fit::{close_fit_diagnostic_figure, LineList, RssFitArgs, RssFitError};
use crate::strong_priority::{MData, MTable};
use crate::synthesis::{auto_rsp_elines_rnd, auto_rsp_elines_rnd_master, np_std_1d, MaskList, RspSingleArgs, StellarSynthesis, SynthError};

const C_KMS: f64 = 299792.458; // pyFIT3D constants __c__

/// `tab_PT['id'][i_fib]`: an integer or a string id.
#[derive(Clone, Debug, PartialEq)]
pub enum PtId { Int(i64), Str(String) }

impl PtId {
    fn py_str(&self) -> String { match self { PtId::Int(i) => i.to_string(), PtId::Str(s) => s.clone() } }
    fn column(&self, n: usize) -> MData {
        match self { PtId::Int(i) => MData::I64(vec![*i; n]), PtId::Str(s) => MData::Str(vec![s.clone(); n]) }
    }
    fn tab_column(&self, n: usize) -> TabCol {
        match self { PtId::Int(i) => TabCol::Int(vec![*i; n], None), PtId::Str(s) => TabCol::Text(vec![s.clone(); n]) }
    }
}

/// The `args` attributes read here beyond those of `fit_individual_rss_spectrum`. A `getattr(args, name,
/// default)` attribute is an `Option` holding it when present.
#[derive(Clone, Debug)]
pub struct AdoptArgs {
    pub fit: RssFitArgs,
    pub pm_fit_engine: Option<String>,
    pub bin_av: usize,
    /// `getattr(args, 'N_MC', 30)`.
    pub n_mc: Option<i64>,
    pub min_matches: Option<f64>,
    pub stellar_kinematics_method: Option<String>,
    pub stellar_ratio_smooth_dw: Option<f64>,
    pub stellar_grid_two_pass: Option<bool>,
    pub stellar_grid_detect_nsigma: Option<f64>,
    /// `getattr(args, 'stellar_grid_self_vel_range', None)` / `..._sigma_range` (raw; None: unset or null).
    pub stellar_grid_self_vel_range: Option<crate::pyyaml_dump::PyVal>,
    pub stellar_grid_self_sigma_range: Option<crate::pyyaml_dump::PyVal>,
    /// Rust only (3.2.5): YAML `stellar_fourier_mdegree`, degree of the multiplicative Legendre polynomial of the
    /// `fourier` method (None: 4).
    pub stellar_fourier_mdegree: Option<i64>,
    /// Rust only (3.2.5): YAML `stellar_hybrid_vel_range`, half width (km/s) of the velocity axis of the `fourier_grid`
    /// sigma* grid around the Fourier v* (None: 5).
    pub stellar_hybrid_vel_range: Option<f64>,
    /// Rust only (owner 2027-01-01, 3.2.5): YAML `stellar_velocity_tolerance` (km/s), half width of the stellar `grid`
    /// velocity search; None: `velocity_tolerance`. The LV refit of lvm-dap-clean-st-mw writes 500.
    pub stellar_velocity_tolerance: Option<f64>,
    /// Rust only (owner 2027-01-01, 3.2.5 test option): YAML `stellar_kinematics_mask_lines`, rest wavelengths (A) of
    /// extra lines masked in the grid_self/fourier/fourier_grid step, at the stellar and gas redshifts with the width of
    /// the catalogue prior mask. null (default) changes nothing.
    pub stellar_kinematics_mask_lines: Option<Vec<f64>>,
    pub n_leg: Option<i64>,
    /// `getattr(args, 'smooth_method', 'spline')` (also present in `fit.resid` when set).
    pub smooth_method: Option<String>,
    /// The attributes `fit_rss_pm_clusters` reads from `args`.
    pub pm: PmClusterArgs,
    /// `args.label` and `args.output_path` (the CCF figure of `_plot_stellar_ccf`); None: attribute missing.
    pub label: Option<String>,
    pub output_path: Option<String>,
}

/// `ccf_template_out` (a dict filled by the integrated `stellar_redshift_only` call).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CcfTemplateOut {
    pub template: Option<(Vec<f64>, Vec<f64>)>,
    pub sigma: Option<f64>,
    pub av: Option<f64>,
    pub redshift: Option<f64>,
}

/// Keyword arguments (reference defaults in `Default`).
#[derive(Clone, Debug)]
pub struct AdoptOpts {
    pub eline_spec: Option<Vec<f64>>,
    pub z_guess: Option<f64>,
    pub z_gas_input: Option<f64>,
    pub gas_velocity_fixed: bool,
    pub dap_fwhm: f64,
    pub plot: bool,
    pub list_abs_lines: Vec<f64>,
    pub adopt_st_z: bool,
    pub sn_cut_st_z: f64,
    pub fit_pm: bool,
    pub fit_np: bool,
    pub empirical_errors: bool,
    pub pm_strong_clusters: Option<Vec<LineList>>,
    pub bad_pixel_mask: Option<Vec<bool>>,
    pub gas_fit_halfwidth: Option<f64>,
    pub continuum_lines: Option<LineList>,
    pub gas_velocity_search_lines: Option<LineList>,
    pub continuum_mask: Option<Vec<bool>>,
    pub stellar_redshift_only: bool,
    pub fixed_stellar_redshift: bool,
    pub np_direct_names: bool,
    pub np_monte_carlo: bool,
    /// `stellar_kinematics = (template, integrated_gas_z)`: the template (wave, flux) or None.
    pub stellar_kinematics: Option<Option<(Vec<f64>, Vec<f64>)>>,
    pub max_stellar_sigma: Option<f64>,
    pub stellar_template_av: Option<f64>,
    /// `__version__` and `time.time()` for the `output_fits_hdu` HDU.
    pub version: String,
    pub now: f64,
}

impl Default for AdoptOpts {
    fn default() -> Self {
        Self { eline_spec: None, z_guess: None, z_gas_input: None, gas_velocity_fixed: false, dap_fwhm: 1.0, plot: false,
               list_abs_lines: vec![3968.469, 3933.663], adopt_st_z: true, sn_cut_st_z: 10.0, fit_pm: true, fit_np: true,
               empirical_errors: true, pm_strong_clusters: None, bad_pixel_mask: None, gas_fit_halfwidth: None,
               continuum_lines: None, gas_velocity_search_lines: None, continuum_mask: None, stellar_redshift_only: false,
               fixed_stellar_redshift: false, np_direct_names: false, np_monte_carlo: true, stellar_kinematics: None,
               max_stellar_sigma: None, stellar_template_av: None, version: String::new(), now: 0.0 }
    }
}

/// The caller's mutable inputs.
pub struct AdoptState<'a> {
    pub rng: &'a mut LegacyRandomState,
    /// The `run_random_seed` context value (base, count).
    pub run_seed: &'a mut Option<(u64, u64)>,
    pub sps_master: Option<&'a mut StellarSynthesis>,
    /// `tab_rsp_adopt` (updated in place: `med_flux`, `e_med_flux`, `flux`) and `tab_coeffs_adopt`.
    pub tab_rsp_adopt: Option<&'a mut Tab>,
    pub tab_coeffs_adopt: Option<&'a Tab>,
    pub ccf_template_out: Option<&'a mut CcfTemplateOut>,
}

/// The full return value `(tab_rsp, tab_coeffs, tab_elines, tab_PM, tab_fe, hdu_sps, SPS)`.
#[derive(Debug)]
pub struct AdoptResult {
    pub tab_rsp: Tab,
    pub tab_coeffs: Tab,
    pub tab_elines: Tab,
    pub tab_pm: Tab,
    pub tab_fe: Tab,
    /// `hdu_sps.writeto` bytes and the `output_spectra_list`.
    pub hdu: Vec<u8>,
    pub output_spectra: Vec<Vec<f64>>,
    /// The new `SPS` (None when `SPS_master` is `SPS` and was updated in place).
    pub sps: Option<Box<StellarSynthesis>>,
    /// `SPS._pm_fit3d_bootstrap`.
    pub pm_fit3d_bootstrap: Option<Tab>,
}

#[derive(Debug)]
pub enum AdoptOutput { Redshift(f64), Full(Box<AdoptResult>) }

fn py(m: impl Into<String>) -> RssFitError { RssFitError::Py(m.into()) }
fn refuse(m: impl Into<String>) -> RssFitError { RssFitError::Unsupported(m.into()) }
/// A Python exception string as an error; "Unsupported..." strings refuse.
fn pye(m: String) -> RssFitError { if m.starts_with("Unsupported") { refuse(m) } else { py(m) } }

fn synth(e: SynthError) -> RssFitError {
    match e { SynthError::Unsupported(m) => refuse(m), other => py(format!("{other:?}")) }
}
fn system(e: SystemError) -> RssFitError {
    match e { SystemError::Value(m) => py(format!("ValueError: {m}")), other => py(format!("{other:?}")) }
}
fn pmc(e: PmcError) -> RssFitError {
    match e {
        PmcError::Value(m) => py(format!("ValueError: {m}")),
        PmcError::Overflow(m) => py(format!("OverflowError: {m}")),
        PmcError::Key(m) => py(format!("KeyError: {m}")),
        PmcError::Unsupported(m) => refuse(m),
        other => py(format!("{other:?}")),
    }
}
fn pme(e: PmError) -> RssFitError {
    match e {
        PmError::Value(m) => py(format!("ValueError: {m}")),
        PmError::Key(m) => py(format!("KeyError: {m}")),
        PmError::Index(m) => py(format!("IndexError: {m}")),
        PmError::Overflow(m) => py(format!("OverflowError: {m}")),
        PmError::LinAlg(m) => py(format!("LinAlgError: {m}")),
        PmError::Unsupported(m) => refuse(m),
    }
}
fn me(e: ModelError) -> RssFitError {
    match e { ModelError::Value(m) => py(format!("ValueError: {m}")), ModelError::Key(m) => py(format!("KeyError: {m}")) }
}
/// A callee error string `"Class: message"`, or a refusal.
fn se(e: String) -> RssFitError { if e.starts_with("Unsupported") { refuse(e) } else { py(e) } }

/// Python `format(x, '.{p}f')`.
fn pf(x: f64, p: usize) -> String {
    if x.is_nan() { "nan".into() } else if x.is_infinite() { if x > 0.0 { "inf".into() } else { "-inf".into() } } else { format!("{x:.p$}") }
}

/// `' '.join(str(exc).splitlines())` of a `"Class: message"` error, as `"Class: message"`.
fn one_line(e: &str) -> String {
    match e.split_once(": ") {
        Some((c, m)) => format!("{c}: {}", m.lines().collect::<Vec<_>>().join(" ")),
        None => e.lines().collect::<Vec<_>>().join(" "),
    }
}

/// `np.random.SeedSequence` entropy words of a non-negative Python int (little-endian uint32, `[0]` for 0).
fn int_words(mut v: u64) -> Vec<u32> {
    if v == 0 { return vec![0]; }
    let mut w = Vec::new();
    while v > 0 { w.push(v as u32); v >>= 32; }
    w
}

/// `catalogue_prior_mask(wave, lsf, rest, redshift)` with float64 rest wavelengths.
fn catalogue_prior_mask(wave: &[f64], lsf: &[f64], rest: &[f64], z: f64) -> Vec<bool> {
    let mut sel = vec![false; wave.len()];
    if !z.is_finite() { return sel; }
    for &r in rest {
        let center = r * (1.0 + z);
        let width = crate::npcompat::np_interp(&[center], wave, lsf);
        // np.interp(..., left=nan, right=nan)
        let width = if wave.is_empty() || center < wave[0] || center > wave[wave.len() - 1] || center.is_nan() { f64::NAN } else { width[0] };
        if width.is_finite() && width > 0.0 {
            for (s, &w) in sel.iter_mut().zip(wave) { *s |= (w - center).abs() <= 3.0 * width; }
        }
    }
    sel
}

/// `multicomp_continuum.intervals(wave, selected)` as (k, 2) rows.
fn intervals(wave: &[f64], selected: &[bool]) -> Vec<Vec<f64>> {
    crate::local_candidates::intervals::intervals(wave, selected).chunks(2).map(|p| p.to_vec()).collect()
}

/// `np.vstack((np.loadtxt(mask_file, ndmin=2), rsp_mask))`.
fn stack_mask_file(path: &std::path::Path, rows: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>, RssFitError> {
    let t = crate::pyio::loadtxt(path, None).map_err(|e| py(format!("{e:?}")))?;
    let mut out = match t { Table::Empty => vec![], Table::Row(r) => vec![r], Table::Rows(r) => r };
    let ncol = out.first().map(|r| r.len()).unwrap_or(2);
    if !rows.is_empty() && ncol != 2 {
        return Err(py(format!("ValueError: all the input array dimensions except for the concatenation axis must match exactly, but along dimension 1, the array at index 0 has size {ncol} and the array at index 1 has size 2")));
    }
    out.extend(rows);
    Ok(out)
}

fn is_file(p: &Option<PathBuf>) -> Option<&PathBuf> {
    p.as_ref().filter(|p| !p.as_os_str().is_empty() && p.is_file())
}

fn mtable_cols(t: &MTable) -> (Vec<String>, Vec<Vec<f64>>) {
    let names = t.cols.iter().map(|c| c.name.clone()).collect();
    let cols = t.cols.iter().map(|c| match &c.data {
        MData::F64(v) => v.clone(),
        MData::F32(v) => v.iter().map(|&x| x as f64).collect(),
        MData::I64(v) => v.iter().map(|&x| x as f64).collect(),
        MData::Bool(v) => v.iter().map(|&b| b as i64 as f64).collect(),
        MData::Str(_) => vec![],
    }).collect();
    (names, cols)
}

/// MTable -> Tab (float32 widened, bool as 0/1 integers).
pub fn mtable_to_tab(t: &MTable) -> Tab {
    let cols = t.cols.iter().map(|c| match &c.data {
        MData::F64(v) => TabCol::Num(v.clone(), c.mask.clone()),
        MData::F32(v) => TabCol::Num(v.iter().map(|&x| x as f64).collect(), c.mask.clone()),
        MData::I64(v) => TabCol::Int(v.clone(), c.mask.clone()),
        MData::Bool(v) => TabCol::Int(v.iter().map(|&b| b as i64).collect(), c.mask.clone()),
        MData::Str(v) => TabCol::Text(v.clone()),
    }).collect();
    Tab { names: t.cols.iter().map(|c| c.name.clone()).collect(), cols, len: t.len }
}

fn tab_col_f64(t: &Tab, name: &str) -> Result<Vec<f64>, RssFitError> {
    let k = t.names.iter().position(|n| n == name).ok_or_else(|| py(format!("KeyError: '{name}'")))?;
    match &t.cols[k] {
        TabCol::Num(v, _) => Ok(v.clone()),
        TabCol::Int(v, _) => Ok(v.iter().map(|&x| x as f64).collect()),
        _ => Err(refuse(format!("non-numeric column {name}"))),
    }
}

fn tab_set_f64(t: &mut Tab, name: &str, i: usize, v: f64) -> Result<(), RssFitError> {
    let k = t.names.iter().position(|n| n == name).ok_or_else(|| py(format!("KeyError: '{name}'")))?;
    match &mut t.cols[k] {
        TabCol::Num(d, m) => { d[i] = v; if let Some(m) = m { m[i] = false; } Ok(()) }
        TabCol::Int(_, _) => Err(refuse(format!("float assignment into integer column {name}"))),
        _ => Err(refuse(format!("non-numeric column {name}"))),
    }
}

fn tab_slice(t: &Tab, a: usize, b: usize) -> Tab {
    let (a, b) = (a.min(t.len), b.min(t.len).max(a.min(t.len)));
    let sl = |m: &Option<Vec<bool>>| m.as_ref().map(|m| m[a..b].to_vec());
    let cols = t.cols.iter().map(|c| match c {
        TabCol::Num(v, m) => TabCol::Num(v[a..b].to_vec(), sl(m)),
        TabCol::Int(v, m) => TabCol::Int(v[a..b].to_vec(), sl(m)),
        TabCol::Text(v) => TabCol::Text(v[a..b].to_vec()),
        TabCol::Other => TabCol::Other,
    }).collect();
    Tab { names: t.names.clone(), cols, len: b - a }
}

fn insert_front(t: &mut Tab, name: &str, col: TabCol) {
    t.names.insert(0, name.to_string());
    t.cols.insert(0, col);
}

fn set_col(t: &mut Tab, name: &str, col: TabCol) {
    match t.names.iter().position(|n| n == name) {
        Some(k) => t.cols[k] = col,
        None => { t.names.push(name.to_string()); t.cols.push(col); }
    }
}

fn rsp_tab(id_fib: i64, sps: &StellarSynthesis, ccf: Option<&[PyNum; 6]>) -> Result<Tab, RssFitError> {
    let r = create_rsp_table(id_fib, sps, ccf).map_err(synth)?;
    let mut cols = vec![TabCol::Int(vec![r.id_fib], None)];
    cols.extend(r.values.iter().map(|&v| TabCol::Num(vec![v], None)));
    cols.extend(r.ccf.iter().map(|v| match v { PyNum::Int(i) => TabCol::Int(vec![*i], None), PyNum::Float(x) => TabCol::Num(vec![*x], None) }));
    Ok(Tab { names: r.names, cols, len: 1 })
}

fn coeffs_tab(id_fib: i64, sps: &StellarSynthesis) -> Result<Tab, RssFitError> {
    let c = create_coeffs_table(id_fib, sps).map_err(synth)?;
    let n = c.rsp.len();
    let mut cols = vec![TabCol::Int(vec![c.id_fib; n], None), TabCol::Int(c.rsp.clone(), None)];
    let nv = c.names.len().saturating_sub(2);
    for j in 0..nv { cols.push(TabCol::Num(c.rows.iter().map(|r| r[j]).collect(), None)); }
    Ok(Tab { names: c.names, cols, len: n })
}

fn elines_tab(id_fib: i64, sps: &StellarSynthesis) -> Result<Tab, RssFitError> {
    let e = create_elines_table(id_fib, sps).map_err(synth)?;
    let n = e.id_fib.len();
    let mut cols = vec![TabCol::Int(e.id_fib.clone(), None), TabCol::Text(e.model.clone())];
    for j in 0..7 { cols.push(TabCol::Num(e.values.iter().map(|r| r[j]).collect(), None)); }
    Ok(Tab { names: e.names, cols, len: n })
}

/// The CCF dict: the `CCF_COLUMNS` values, and whether `_curve` is a curve dict (`_plot_stellar_ccf` draws only then).
#[derive(Clone, Debug)]
struct Ccf { vals: [PyNum; 6], has_curve: bool, result: Option<Box<crate::stellar_ccf::CcfResult>> }

impl Ccf {
    fn nan() -> Self { Ccf { vals: [PyNum::Float(f64::NAN); 6], has_curve: false, result: None } }
    fn f(&self, k: usize) -> f64 { self.vals[k].f() }
}

fn settings(v: &[Option<PyNum>; 4]) -> Vec<Setting> {
    v.iter().map(|x| match x { Some(p) => Setting::Num(p.f()), None => Setting::None }).collect()
}

fn search(centre: f64, step: f64, low: f64, high: f64) -> Result<(f64, f64, f64, f64), String> {
    crate::local_candidates::_stellar_search_parameters::_stellar_search_parameters(centre, step, low, high)
        .ok_or_else(|| "ValueError: invalid stellar search range".to_string())
}

/// `fit_individual_rss_spectrum_or_adopt_result(wl, flux, eflux, lsf, tab_PT, i_fib, tab_el, el_clusters, hdr_flux,
/// args_copy, ...)`.
/// - `pt_ids` is the `tab_PT['id']` column (None: no 'id' column) and `n_pt` is `len(tab_PT)`.
/// - `hdr_crval1` / `hdr_cdelt1` are the header cards read by `flux_elines_RSS_EW_cl`.
#[allow(clippy::too_many_arguments)]
pub fn fit_individual_rss_spectrum_or_adopt_result(wl: &[f64], flux: &[f64], eflux: &[f64], lsf: &[f64], n_pt: usize,
                                                   pt_ids: Option<&[PtId]>, i_fib: i64, tab_el: &LineList,
                                                   el_clusters: &[LineList], hdr_crval1: Option<f64>, hdr_cdelt1: Option<f64>,
                                                   args_copy: &AdoptArgs, o: &AdoptOpts, st: AdoptState)
                                                   -> Result<AdoptOutput, RssFitError> { let _prof = crate::prof::scope("rss_adopt_fit::fit_individual_rss_spectrum_or_adopt_result");
    let AdoptState { rng, run_seed, mut sps_master, mut tab_rsp_adopt, tab_coeffs_adopt, ccf_template_out } = st;
    let master_given = sps_master.is_some();
    let n = wl.len();
    let bad: Vec<bool> = match &o.bad_pixel_mask {
        None => vec![false; n],
        Some(b) => {
            if b.len() != n { return Err(py("ValueError: bad_pixel_mask must have the same shape as wl")); }
            b.clone()
        }
    };
    let mut args = args_copy.clone(); // copy = deepcopy in dap_core
    if o.stellar_redshift_only { args.fit.plot = 0; }
    let engine = args.pm_fit_engine.clone().unwrap_or_else(|| "fit3d".into()).to_lowercase();
    if !matches!(engine.as_str(), "fit3d" | "scipy" | "both") {
        return Err(py("ValueError: pm_fit_engine must be fit3d, scipy or both"));
    }
    if [flux.len(), eflux.len(), lsf.len()].iter().any(|&m| m != n) {
        return Err(py("ValueError: wl, flux, eflux, and lsf must be 1D arrays of equal length"));
    }
    if !(0 <= i_fib && (i_fib as usize) < n_pt) {
        return Err(py(format!("IndexError: i_fib={i_fib} is outside tab_PT (n={n_pt})")));
    }
    let ids = pt_ids.ok_or_else(|| py("KeyError: \"tab_PT must contain an 'id' column\""))?;
    let pt_id = ids[i_fib as usize].clone();
    let ifu = i_fib as usize;
    let rs = |k: usize, a: &AdoptArgs| a.fit.redshift.get(k).copied().ok_or_else(|| py("IndexError: list index out of range"));
    let mut z = match o.z_guess { None => rs(0, &args)?.f(), Some(v) => v };
    let z_line_mask = z;
    let z_start = z;
    let mut z_fit_min = z + (rs(2, &args)?.f() - rs(0, &args)?.f());
    let mut z_fit_max = z + (rs(3, &args)?.f() - rs(0, &args)?.f());
    let mut z_fit_step = 0.0;
    let verbose = args.fit.verbose.unwrap_or(false);
    if verbose { return Err(refuse("fit_individual_rss_spectrum_or_adopt_result verbose=True")); }
    if o.plot || args.fit.plot != 0 { return Err(refuse("fit_individual_rss_spectrum_or_adopt_result plot (matplotlib)")); }
    let continuum_lines = o.continuum_lines.as_ref().unwrap_or(tab_el);
    let cmask = o.continuum_mask.as_deref();
    let vt = args.fit.velocity_tolerance.unwrap_or(100.0);
    let adopting = tab_rsp_adopt.is_some() && tab_coeffs_adopt.is_some();

    let mut spec_stellar: Vec<f64>;
    let mut stellar_emission_mask: Vec<bool>;
    if adopting {
        let r = crate::decompose::interpolate_emission_line_regions(wl, flux, lsf, &continuum_lines.wl, z, 3.0, Some(&bad), cmask).map_err(se)?;
        spec_stellar = r.0;
        stellar_emission_mask = r.1;
    } else {
        let d = crate::decompose::decompose_spectrum_masked_iterative(
            wl, flux, args.fit.n_narrow.unwrap_or(3) as f64, args.fit.n_medium.unwrap_or(5) as f64, args.fit.n_broad.unwrap_or(21) as f64,
            Some(&continuum_lines.wl), z, 3.0, lsf, Some(&bad), cmask, args.fit.n_iter.unwrap_or(5)).map_err(se)?;
        spec_stellar = d.stellar_interpolated;
        stellar_emission_mask = d.line_mask;
        let eline_spec = match &o.eline_spec {
            None => d.eline_residual,
            Some(e) => {
                if e.len() != n { return Err(py("ValueError: eline_spec and wl must have equal shapes")); }
                e.clone()
            }
        };
        let mut plog = Vec::new();
        let r = crate::elines::process_elines_spec(wl, flux, eflux, &eline_spec, lsf, &continuum_lines.wl, z,
                                                   args.fit.peak_threshold.unwrap_or(1.0), args.fit.n_cut_peaks.unwrap_or(2.0),
                                                   args.fit.n_medium.unwrap_or(5), vt, verbose, Some(&bad), false, &mut plog);
        for l in &plog { println!("{l}"); }
        r.map_err(se)?;
        if !o.fixed_stellar_redshift {
            let abs_bad: Vec<bool> = match cmask { None => bad.clone(), Some(_) => (0..n).map(|i| bad[i] || stellar_emission_mask[i]).collect() };
            let abs_opts = SystemOpts {
                redshift: z, fit_padding: 30.0, velocity_range: vt / 5.0, sigma_guess: 1.2, sigma_bounds: (0.5, 2.0), error_scale: 1.0,
                tie_kinematics: true, add_background: true, bg_order: 1, run_mode: "BOTH".into(), ..SystemOpts::default()
            };
            let out_abs = match fit_emission_line_system(wl, &spec_stellar, eflux, &o.list_abs_lines, &abs_opts, Some(&abs_bad), rng) {
                Ok(r) => Some(r),
                Err(SystemError::Insufficient(m)) => { println!("# No measurable stellar absorption-line fit: {m}"); None }
                Err(e) => return Err(system(e)),
            };
            if let Some(r) = &out_abs {
                args.fit.redshift[0] = PyNum::Float(z);
                close_fit_diagnostic_figure(Some(r));
                let mean = match &r.fit {
                    crate::fit_elines::ElinesFit::Rnd(x) => &x.final_fit_params_mean,
                    crate::fit_elines::ElinesFit::Lm(x) => &x.final_fit_params_mean,
                };
                let row0 = mean.first().ok_or_else(|| py("IndexError: index 0 is out of bounds for axis 0 with size 0"))?;
                let vel_map_st = *row0.get(3).ok_or_else(|| py("IndexError: index 3 is out of bounds"))?;
                let z_st = vel_map_st / C_KMS;
                let l = &o.list_abs_lines;
                if l.is_empty() { return Err(py("ValueError: zero-size array to reduction operation minimum which has no identity")); }
                let lmin = l[1..].iter().fold(l[0], |m, &b| if m.is_nan() || b.is_nan() { f64::NAN } else if b < m { b } else { m });
                let lmax = l[1..].iter().fold(l[0], |m, &b| if m.is_nan() || b.is_nan() { f64::NAN } else if b > m { b } else { m });
                let w_min_st_sn = lmin * (1.0 + z_st) - 20.0;
                let w_max_st_sn = lmax * (1.0 + z_st) + 20.0;
                let ratio: Vec<f64> = (0..n).filter(|&i| wl[i] > w_min_st_sn && wl[i] < w_max_st_sn).map(|i| spec_stellar[i] / eflux[i]).collect();
                let sn_obs = if ratio.is_empty() { f64::NAN } else { np_median(&ratio) };
                if (sn_obs > o.sn_cut_st_z) && o.adopt_st_z && z_st.is_finite() {
                    z = z_st;
                    args.fit.redshift[0] = PyNum::Float(z_st);
                    z_fit_min = z + (rs(2, &args)?.f() - rs(0, &args)?.f());
                    z_fit_max = z + (rs(3, &args)?.f() - rs(0, &args)?.f());
                    if o.stellar_redshift_only {
                        let half_width = vt / (5.0 * C_KMS);
                        z_fit_min = z - half_width;
                        z_fit_max = z + half_width;
                        z_fit_step = half_width / 10.0;
                    }
                }
            }
        }
    }
    if o.fixed_stellar_redshift { z_fit_min = z; z_fit_max = z; }
    if let Some(zg) = o.z_gas_input.filter(|v| v.is_finite()) {
        let r = crate::decompose::interpolate_emission_line_regions(wl, &spec_stellar, lsf, &continuum_lines.wl, zg, 3.0, Some(&bad), None).map_err(se)?;
        spec_stellar = r.0;
        for i in 0..n { stellar_emission_mask[i] |= r.1[i]; }
    }
    if cmask.is_some() { for i in 0..n { stellar_emission_mask[i] |= bad[i]; } }

    let mut ccf: Option<Ccf> = None;
    let direct_kinematics = o.stellar_kinematics.is_some() && !adopting && !o.stellar_redshift_only;
    let mut ccf_search = false;
    let mut free_z_search = false;
    let mut observed_line_mask: Option<Vec<bool>> = None;
    let mut z_centre = z;
    // 2.1.6 c5c79ca: `sigma_centre, ... = _stellar_sigma_settings(args)[:4]` (`stellar_sigma` for the stars)
    let sg = args.fit.stellar_sigma_settings().map_err(pye)?;
    let none_sigma = || py("TypeError: float() argument must be a string or a real number, not 'NoneType'");
    let (mut sigma_centre, mut sigma_step, mut sigma_min, mut sigma_max) = (sg[0], sg[1], sg[2], sg[3]);
    if direct_kinematics {
        observed_line_mask = Some(match cmask {
            Some(c) => c.to_vec(),
            None => {
                let mut m = catalogue_prior_mask(wl, lsf, &continuum_lines.wl, z_line_mask);
                if let Some(zg) = o.z_gas_input.filter(|v| v.is_finite()) {
                    let g = catalogue_prior_mask(wl, lsf, &continuum_lines.wl, zg);
                    for i in 0..n { m[i] |= g[i]; }
                }
                m
            }
        });
        let attempt = (|| -> Result<(Ccf, Option<((f64, f64, f64, f64), (f64, f64, f64, f64))>), String> {
            let z_lo = rs(2, &args).map_err(|_| "IndexError: list index out of range".to_string())?.f();
            let z_hi = rs(3, &args).map_err(|_| "IndexError: list index out of range".to_string())?.f();
            if !(z_lo.is_finite() && z_hi.is_finite() && -1.0 < z_lo && z_lo <= z_hi) {
                return Err("ValueError: invalid redshift bounds".into());
            }
            let prior = (z_lo, z_hi);
            let half_range_kms = 3.5 * vt;
            let template = o.stellar_kinematics.as_ref().unwrap();
            let Some((tw, tf)) = template else { return Err("ValueError: no integrated RSP template".into()) };
            let olm = observed_line_mask.as_ref().unwrap();
            let ccf_mask: Vec<bool> = (0..n).map(|i| bad[i] || olm[i] || cmask.is_some_and(|c| c[i])).collect();
            let mut words = match run_seed { Some((b, _)) => int_words(*b), None => vec![0] };
            words.extend(int_words(crate::gzip_read::crc32(pt_id.py_str().as_bytes()) as u64));
            let (w0, w1) = match args.fit.w_range_nl { (Some(a), Some(b)) => (a, b), _ => return Err("TypeError: unsupported operand type(s) for *: 'NoneType' and 'float'".into()) };
            let inp = crate::stellar_ccf::CcfInput {
                wave: wl, flux, error: eflux, lsf, excluded: &ccf_mask, template: Some((tw.as_slice(), tf.as_slice())), z_centre: z,
                redshift_bounds: prior, window: (w0, w1), continuum_width: args.fit.n_narrow.unwrap_or(3) as f64,
                seed_words: Some(words), half_range_kms,
            };
            let c = crate::stellar_ccf::measure_stellar_ccf(&inp)?;
            let cc = Ccf { vals: [PyNum::Float(c.ccf_vel), PyNum::Float(c.e_ccf_vel), PyNum::Float(c.ccf_disp), PyNum::Float(c.e_ccf_disp),
                                  PyNum::Float(c.ccf_peak), match c.ccf_valid { Some(v) => PyNum::Int(v), None => PyNum::Float(f64::NAN) }],
                           has_curve: matches!(&c.curve, crate::stellar_ccf::CurveEntry::Curve(k) if k.ccf.is_some()), result: Some(Box::new(c.clone())) };
            if !c.ccf_vel.is_finite() { return Ok((cc, None)); }
            let centre = c.ccf_vel / C_KMS;
            let error = c.e_ccf_vel;
            let half_width = (if error.is_finite() { let t = 3.0 * error; if t > 15.0 { t } else { 15.0 } } else { 15.0 }) / C_KMS;
            let low = { let a = centre - half_width; if prior.0 > a { prior.0 } else { a } };
            let high = { let a = centre + half_width; if prior.1 < a { prior.1 } else { a } };
            let vs = search(centre, half_width / 10.0, low, high).map_err(|e| format!("@@{e}"))?;
            let mut ss = stellar_sigma_fallback(&settings(&sg));
            let (centre, step, low, high) = ss;
            let unresolved = c.unresolved_sigma_limit;
            if unresolved.is_finite() {
                if low <= unresolved {
                    ss = search(centre, step, low, if unresolved < high { unresolved } else { high }).map_err(|e| format!("@@{e}"))?;
                }
            } else if c.ccf_disp.is_finite() && c.e_ccf_disp.is_finite() {
                let centre = c.ccf_disp;
                let hw = 3.0 * c.e_ccf_disp;
                if !hw.is_finite() { return Err("@@ValueError: non-finite CCF dispersion range".into()); }
                let lo = { let a = centre - hw; if a > low { a } else { low } };
                let hi = { let a = centre + hw; if a < high { a } else { high } };
                ss = search(centre, step, lo, hi).map_err(|e| format!("@@{e}"))?;
            }
            Ok((cc, Some((vs, ss))))
        })();
        let mut searches = None;
        match attempt {
            Ok((c, s)) => { ccf = Some(c); searches = s; }
            Err(e) => {
                let e = e.strip_prefix("@@").map(str::to_string).unwrap_or(e);
                if e.starts_with("Unsupported") { return Err(refuse(e)); }
                println!("# Stellar CCF fiber {i_fib}: failed ({}); previous method kept", one_line(&e));
                ccf = Some(Ccf::nan());
            }
        }
        if let Some((vs, ss)) = searches {
            ccf_search = true;
            (z_centre, z_fit_step, z_fit_min, z_fit_max) = vs;
            sigma_centre = Some(PyNum::Float(ss.0)); sigma_step = Some(PyNum::Float(ss.1));
            sigma_min = Some(PyNum::Float(ss.2)); sigma_max = Some(PyNum::Float(ss.3));
        } else {
            let half_width = vt / C_KMS;
            let z_lo = rs(2, &args)?.f();
            let z_hi = rs(3, &args)?.f();
            let low = if z_lo.is_finite() { let a = z_start - half_width; if z_lo > a { z_lo } else { a } } else { z_start - half_width };
            let high = if z_hi.is_finite() { let a = z_start + half_width; if z_hi < a { z_hi } else { a } } else { z_start + half_width };
            match search(z, half_width / 10.0, low, high) {
                Ok(v) => { (z_centre, z_fit_step, z_fit_min, z_fit_max) = v; free_z_search = true; }
                Err(e) => {
                    println!("# Stellar free z search fiber {i_fib}: failed ({e}); previous method kept");
                    z_centre = z;
                }
            }
        }
        if o.fixed_stellar_redshift || verbose {
            let kind = if o.fixed_stellar_redshift { "integrated".to_string() } else { format!("fiber {i_fib}") };
            let c = ccf.as_ref().unwrap();
            let status = if ccf_search { "valid" } else if free_z_search { "not valid, free z search" } else { "not valid, previous method" };
            println!("# Stellar CCF {kind}: {status}; v={}+-{} km/s, sigma={}+-{} km/s, peak={}",
                     pf(c.f(0), 1), pf(c.f(1), 1), pf(c.f(2), 1), pf(c.f(3), 1), pf(c.f(4), 3));
        }
    }
    if let Some(mss) = o.max_stellar_sigma.filter(|v| !adopting && v.is_finite() && *v > 0.0) {
        match (sigma_min, sigma_max, sigma_centre) {
            (Some(a), Some(b), Some(c)) => {
                let (smin, smax) = (a.f(), b.f());
                let smax = if mss < smax { mss } else { smax };
                let smin = if smax < smin { smax } else { smin };
                let c = c.f();
                let c = { let t = if smin > c { smin } else { c }; if smax < t { smax } else { t } };
                sigma_min = Some(PyNum::Float(smin)); sigma_max = Some(PyNum::Float(smax)); sigma_centre = Some(PyNum::Float(c));
            }
            _ => {
                println!("# Stellar sigma limit fiber {i_fib}: not applied (TypeError: float() argument must be a string or a real number, not 'NoneType')");
            }
        }
    }

    struct Kin { z: f64, e_z: f64, sigma: f64, e_sigma: f64 }
    let mut nnls_kin: Option<Kin> = None;
    // Owner 2027-01-01 (Python 2.1.7.270101): fourier when the entry is missing, null or empty.
    let method = args.stellar_kinematics_method.clone().filter(|m| !m.is_empty()).unwrap_or_else(|| "fourier".into()).to_lowercase();
    if matches!(method.as_str(), "nnls" | "grid") && direct_kinematics && !adopting {
        let attempt = (|| -> Result<(Kin, f64, bool, bool, Vec<f64>), String> {
            let (_, _, mut s_low, mut s_high) = stellar_sigma_fallback(&settings(&sg));
            if let Some(m) = o.max_stellar_sigma.filter(|v| method == "nnls" && v.is_finite() && *v > 0.0) {
                s_high = if m < s_high { m } else { s_high };
                s_low = if s_high < s_low { s_high } else { s_low };
            }
            let mut av_nnls = match sps_master.as_deref() { Some(m) => Some(m.best_av.f()), None => None };
            if av_nnls.is_none_or(|v| !v.is_finite()) {
                av_nnls = Some(args.fit.av[0].ok_or("TypeError: float() argument must be a string or a real number, not 'NoneType'")?.f());
            }
            let mut av_nnls = av_nnls.unwrap();
            let nb: Vec<bool> = (0..n).map(|i| bad[i] || cmask.is_some_and(|c| c[i]) || observed_line_mask.as_ref().is_some_and(|m| m[i])).collect();
            let z_range = if z_fit_step > 0.0 && z_fit_max > z_fit_min { (z_fit_min, z_fit_max) } else { (z_centre, z_centre) };
            let w_nl = match args.fit.w_range_nl { (Some(a), Some(b)) => (a, b), _ => return Err("TypeError: 'NoneType' object is not subscriptable".into()) };
            if method == "grid" {
                let half_width = args.stellar_velocity_tolerance.unwrap_or(vt) / C_KMS;
                let g_lo = rs(2, &args).map_err(|_| "IndexError: list index out of range".to_string())?.f();
                let g_hi = rs(3, &args).map_err(|_| "IndexError: list index out of range".to_string())?.f();
                let mut low = if g_lo.is_finite() { let a = z_start - half_width; if g_lo > a { g_lo } else { a } } else { z_start - half_width };
                let mut high = if g_hi.is_finite() { let a = z_start + half_width; if g_hi < a { g_hi } else { a } } else { z_start + half_width };
                if !(low < high) { low = z_start - half_width; high = z_start + half_width; }
                av_nnls = match o.stellar_template_av { Some(v) if v.is_finite() => v, _ => av_nnls };
                let tmpl = o.stellar_kinematics.as_ref().unwrap().as_ref().map(|(a, b)| (a.as_slice(), b.as_slice()));
                let dw = match args.stellar_ratio_smooth_dw { Some(v) if v != 0.0 => v, _ => 5.0 };
                let refine = if args.stellar_grid_two_pass.unwrap_or(false) { Some(bad.as_slice()) } else { None };
                let det = args.stellar_grid_detect_nsigma.unwrap_or(crate::stellar_grid::DETECT_NSIGMA);
                let g = crate::stellar_grid::fit_stellar_kinematics_grid(wl, flux, eflux, lsf, &nb, tmpl, w_nl, z_start, (low, high),
                                                                         (s_low, s_high), av_nnls, 5.0, dw, refine, det)?;
                Ok((Kin { z: g.z, e_z: g.e_z, sigma: g.sigma, e_sigma: g.e_sigma }, av_nnls, g.z_at_edge, g.sigma_at_edge, g.lines_masked))
            } else {
                let g = crate::stellar_nnls::fit_stellar_kinematics_nnls(wl, flux, eflux, lsf, &nb, args.fit.rsp_nl_file.as_deref().ok_or("TypeError: rsp_nl_file is None")?,
                                                                         w_nl, z_centre, z_range, (s_low, s_high), av_nnls, None, vt, 10.0, 10.0,
                                                                         args.stellar_ratio_smooth_dw)?;
                Ok((Kin { z: g.z, e_z: g.e_z, sigma: g.sigma, e_sigma: g.e_sigma }, av_nnls, g.z_at_edge, g.sigma_at_edge, g.lines_masked))
            }
        })();
        match attempt {
            Ok((k, av_nnls, z_edge, s_edge, lines)) => {
                z_centre = k.z; z_fit_min = k.z; z_fit_max = k.z; z_fit_step = 0.0;
                sigma_centre = Some(PyNum::Float(k.sigma)); sigma_min = sigma_centre; sigma_max = sigma_centre; sigma_step = Some(PyNum::Float(0.0));
                if o.fixed_stellar_redshift || verbose {
                    if !lines.is_empty() { return Err(refuse("stellar NNLS/grid summary print of a non-empty lines_masked array")); }
                    let kind = if o.fixed_stellar_redshift { "integrated".to_string() } else { format!("fiber {i_fib}") };
                    println!("# Stellar {} {kind}: v={}+-{} km/s{}, sigma={}+-{} km/s{}, AV={}, lines masked []", method.to_uppercase(),
                             pf(k.z * C_KMS, 1), pf(k.e_z * C_KMS, 1), if z_edge { " (edge)" } else { "" }, pf(k.sigma, 1), pf(k.e_sigma, 1),
                             if s_edge { " (edge)" } else { "" }, pf(av_nnls, 2));
                }
                nnls_kin = Some(k);
            }
            Err(e) => {
                if e.starts_with("Unsupported") { return Err(refuse(e)); }
                println!("# Stellar {} fiber {i_fib}: failed ({}); FIT3D search kept", method.to_uppercase(), one_line(&e));
            }
        }
    }

    let mut own_sps: Option<StellarSynthesis> = None;
    let mut n_rsp = 0usize;
    if adopting {
        let sps = sps_master.as_deref_mut().ok_or_else(|| py("AttributeError: 'NoneType' object has no attribute 'models'"))?;
        let models = &sps.models;
        n_rsp = models.n_models;
        let (i0, i1) = (ifu * n_rsp, (ifu + 1) * n_rsp);
        let tc = tab_coeffs_adopt.unwrap();
        let nc = tab_col_f64(tc, "N.Coeff")?;
        let seg = &nc[i0.min(nc.len())..i1.min(nc.len())];
        let tot = np_sum(seg);
        let coeffs_input: Vec<f64> = seg.iter().map(|&c| c / tot).collect();
        let tr = tab_rsp_adopt.as_deref_mut().unwrap();
        let get = |t: &Tab, k: &str| -> Result<f64, RssFitError> {
            tab_col_f64(t, k)?.get(ifu).copied().ok_or_else(|| py(format!("IndexError: index {ifu} is out of bounds for axis 0 with size {}", t.len)))
        };
        let redshift = get(tr, "redshift")?;
        let wavenorm = crate::synthesis::value_f64(&models.wavenorm).map_err(|e| py(format!("{e:?}")))?;
        let wavenorm_corr = wavenorm * (1.0 + redshift);
        let (w_norm_min, w_norm_max) = (wavenorm_corr - 45.0, wavenorm_corr + 45.0);
        let sigma = get(tr, "disp")?;
        let norm: Vec<bool> = (0..n).map(|i| wl[i] >= w_norm_min && wl[i] <= w_norm_max
            && (cmask.is_none() || (!stellar_emission_mask[i] && spec_stellar[i].is_finite()))).collect();
        let sel: Vec<f64> = (0..n).filter(|&i| norm[i]).map(|i| spec_stellar[i]).collect();
        let flux_st = if sel.is_empty() { f64::NAN } else { np_median(&sel) };
        let a_v = get(tr, "Av")?;
        if coeffs_input.len() != models.n_models {
            return Err(py(format!("ValueError: operands could not be broadcast together with shapes ({},{}) ({},) ", models.n_wave, models.n_models, coeffs_input.len())));
        }
        let fm: Vec<f64> = match &models.flux_models {
            crate::pyfits::Pixels::F64(v) => v.clone(),
            crate::pyfits::Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
            _ => return Err(refuse("integer RSP flux models")),
        };
        // np.nansum(flux_models.T * coeffs, axis=1): the F-ordered product is reduced sequentially per wavelength
        let nw = models.n_wave;
        let model_rsp: Vec<f64> = (0..nw).map(|j| {
            let mut acc = 0.0;
            for (k, &c) in coeffs_input.iter().enumerate() {
                let v = fm[k * nw + j] * c;
                acc += if v.is_nan() { 0.0 } else { v };
            }
            acc
        }).collect();
        let sigma_inst = args.fit.sigma_inst.unwrap_or(0.001);
        let model_rsp = crate::pyfit3d_stats::shift_convolve(wl, &models.wavelength, &model_rsp, redshift, sigma, Some(sigma_inst)).map_err(se)?;
        let dusty = crate::pyfit3d_stats::spec_apply_dust(wl, &model_rsp, a_v, Some(3.1), Some("CCM")).map_err(se)?;
        let spectra = sps.spectra.as_mut().ok_or_else(|| py("AttributeError: 'StellarSynthesis' object has no attribute 'spectra'"))?;
        // 3.1.2: renormalize the attenuated model in the med_flux pixels (src/stellar_level.rs); the 2.1.6
        // product `dusty * flux_st` is too low by the dust factor. `adopted_model_renorm: false` restores it.
        let scale = if crate::stellar_level::enabled() {
            let dwin: Vec<bool> = (0..n).map(|i| norm[i] && dusty[i].is_finite()).collect();
            flux_st / crate::stellar_level::renorm_factor(&dusty, &dwin).unwrap_or(1.0)
        } else { flux_st };
        let scaled: Vec<f64> = dusty.iter().map(|&v| v * scale).collect();
        // A negative flux_st would invert the absorption features: only the trend is kept then.
        spectra.model_ssp_min_uncorr = if crate::stellar_level::negative_trend_enabled() {
            crate::stellar_level::trend_for_negative_flux(wl, &scaled, flux_st, || crate::residual_cont::nspline_width(&args.fit.resid))
                .map_err(se)?.unwrap_or(scaled)
        } else { scaled };
        tab_set_f64(tr, "med_flux", ifu, flux_st)?;
        tab_set_f64(tr, "e_med_flux", ifu, if sel.is_empty() { f64::NAN } else { np_std_1d(&sel) })?;
        let (wr0, wr1) = match args.fit.w_range { (Some(a), Some(b)) => (a, b), _ => return Err(py("TypeError: '>=' not supported between instances of 'float' and 'NoneType'")) };
        let fsum: Vec<f64> = (0..n).filter(|&i| wl[i] >= wr0 && wl[i] <= wr1).map(|i| spec_stellar[i]).collect();
        tab_set_f64(tr, "flux", ifu, np_sum(&fsum))?;
    } else {
        let mut rsp_mask = args.fit.mask_file.clone().map(MaskList::File);
        let mut fit_flux: &[f64] = &spec_stellar;
        if let Some(olm) = &observed_line_mask {
            fit_flux = flux;
            let exclude: Vec<bool> = (0..n).map(|i| olm[i] || bad[i] || cmask.is_some_and(|c| c[i])).collect();
            let mut rows = intervals(wl, &exclude);
            if let Some(p) = is_file(&args.fit.mask_file) { rows = stack_mask_file(p, rows)?; }
            rsp_mask = Some(MaskList::Array(Table::Rows(rows)));
        } else if cmask.is_some() {
            let exclude: Vec<bool> = (0..n).map(|i| stellar_emission_mask[i] || bad[i]).collect();
            let mut rows = intervals(wl, &exclude);
            if let Some(p) = is_file(&args.fit.mask_file) { rows = stack_mask_file(p, rows)?; }
            rsp_mask = Some(MaskList::Array(Table::Rows(rows)));
        }
        let mut a = RspSingleArgs::new(args.fit.rsp_file.clone(), args.fit.config_file.clone(), "NOT_USED");
        a.ssp_nl_fit_file = args.fit.rsp_nl_file.clone();
        a.lvmdap_dir = args.fit.lvmdap_dir.clone();
        a.w_min = args.fit.w_range.0; a.w_max = args.fit.w_range.1;
        a.nl_w_min = args.fit.w_range_nl.0; a.nl_w_max = args.fit.w_range_nl.1;
        a.mask_list = rsp_mask;
        a.min = args.fit.flux_scale.0; a.max = args.fit.flux_scale.1;
        a.elines_mask_file = args.fit.emission_lines_file.clone();
        a.fit_gas = !(args.fit.ignore_gas || o.stellar_redshift_only);
        a.redshift_set = [Some(PyNum::Float(z_centre)), Some(PyNum::Float(z_fit_step)), Some(PyNum::Float(z_fit_min)), Some(PyNum::Float(z_fit_max))];
        a.sigma_set = [sigma_centre, sigma_step, sigma_min, sigma_max];
        a.av_set = args.fit.av;
        a.sigma_inst = args.fit.sigma_inst;
        a.plot = Some(o.plot as i64);
        a.verbose = verbose as i64;
        a.full_verbose = args.fit.full_verbose.unwrap_or(false) as i64;
        a.bin_av = args.bin_av;
        a.sn_cut = 2.0;
        a.strict_redshift_bounds = o.stellar_redshift_only || ccf_search || free_z_search;
        a.strict_sigma_bounds = ccf_search || nnls_kin.is_some();
        a.nl_ratio_smooth_dw = if direct_kinematics { args.stellar_ratio_smooth_dw } else { None };
        a.argv0 = args.fit.argv0.clone();
        let _ = none_sigma;
        match sps_master.as_deref_mut() {
            Some(m) => auto_rsp_elines_rnd_master(rng, m, wl, fit_flux, eflux, &a).map_err(synth)?,
            None => own_sps = Some(auto_rsp_elines_rnd(rng, wl, fit_flux, eflux, &a).map_err(synth)?),
        }
        // 2.1.6 c5c79ca (owner 2026-12-30): grid_self outside the Local Volume. The first loop above gives each
        // directly fitted (bright) spectrum its own template, A_V, v* and sigma*; a narrow (v*, sigma*) grid around
        // them follows, and FIT3D is repeated with both fixed, starting from a copy of the first-loop synthesis
        // (the random stream continues). Half widths: YAML stellar_grid_self_{vel,sigma}_range, by default
        // velocity_tolerance / 5. Any failure keeps the first loop.
        let grid_half = |v: &Option<crate::pyyaml_dump::PyVal>| -> Result<f64, RssFitError> {
            match v {
                None | Some(crate::pyyaml_dump::PyVal::None) => Ok(vt / 5.0),
                Some(x) => crate::py_ns::py_float(x).map_err(pye),
            }
        };
        let grid_self_range = grid_half(&args.stellar_grid_self_vel_range)?;
        let grid_self_sigma = grid_half(&args.stellar_grid_self_sigma_range)?;
        // Rust addition (owner 2027-01-01, 3.2.5): `fourier` measures (v*, sigma*) at the same point with the
        // Fourier-LOSVD fit of stellar_fourier.rs over the non-linear templates; the rest of the chain is that of
        // grid_self (FIT3D repeated with both fixed; any failure keeps the first loop).
        // `fourier_grid` (owner 2027-01-01): v* from the Fourier-LOSVD fit; sigma* from the grid_self grid with its
        // velocity axis centred on that v* (half width `stellar_hybrid_vel_range`, default 5 km/s, no shifts).
        if (method == "grid_self" || method == "fourier" || method == "fourier_grid") && direct_kinematics && !o.fixed_stellar_redshift {
            let first: &StellarSynthesis = match own_sps.as_ref() { Some(s) => s, None => sps_master.as_deref().unwrap() };
            let attempt = (|| -> Result<(crate::stellar_grid::GridResult, f64, f64), String> {
                let (_, _, s_low, s_high) = stellar_sigma_fallback(&settings(&sg));
                let mut grid_bad: Vec<bool> = (0..n).map(|i| bad[i] || cmask.is_some_and(|c| c[i])
                    || observed_line_mask.as_ref().is_some_and(|m| m[i])).collect();
                if let Some(lines) = args.stellar_kinematics_mask_lines.as_ref().filter(|l| !l.is_empty()) {
                    let mut extra = catalogue_prior_mask(wl, lsf, lines, z_line_mask);
                    if let Some(zg) = o.z_gas_input.filter(|v| v.is_finite()) {
                        let g = catalogue_prior_mask(wl, lsf, lines, zg);
                        for i in 0..n { extra[i] |= g[i]; }
                    }
                    for i in 0..n { grid_bad[i] |= extra[i]; }
                }
                let (first_v, first_s) = (first.best_redshift.f() * C_KMS, first.best_sigma.f());
                // template: the positive coeffs_ssp_MC times the flux models (as ccf_template_out)
                let coefficients = &first.mc.coeffs_ssp_mc;
                let positive: Vec<usize> = (0..coefficients.len()).filter(|&k| coefficients[k].is_finite() && coefficients[k] > 0.0).collect();
                let template = if positive.is_empty() { None } else {
                    let m = &first.models;
                    let nw = m.n_wave;
                    let fm: Vec<f64> = match &m.flux_models {
                        crate::pyfits::Pixels::F64(v) => v.clone(),
                        crate::pyfits::Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
                        _ => return Err("Unsupported: integer RSP flux models".into()),
                    };
                    let sub: Vec<f64> = positive.iter().flat_map(|&k| fm[k * nw..(k + 1) * nw].iter().copied()).collect();
                    let c: Vec<f64> = positive.iter().map(|&k| coefficients[k]).collect();
                    Some((m.wavelength.clone(), crate::stellar_grid::mm_vec_mat(&c, &sub, positive.len(), nw)))
                };
                let w_nl = match args.fit.w_range_nl { (Some(a), Some(b)) => (a, b), _ => return Err("TypeError: float() argument must be a string or a real number, not 'NoneType'".into()) };
                let z_lo = rs(2, &args).map_err(|_| "IndexError: tuple index out of range".to_string())?.f();
                let z_hi = rs(3, &args).map_err(|_| "IndexError: tuple index out of range".to_string())?.f();
                let dw = match args.stellar_ratio_smooth_dw { Some(v) if v != 0.0 => v, _ => 5.0 };
                if method == "fourier" || method == "fourier_grid" {
                    let m = &first.models_nl_fit;
                    let fm: Vec<f64> = match &m.flux_models {
                        crate::pyfits::Pixels::F64(v) => v.clone(),
                        crate::pyfits::Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
                        _ => return Err("Unsupported: integer RSP flux models".into()),
                    };
                    let f = crate::stellar_fourier::fit_stellar_kinematics_fourier(
                        wl, flux, eflux, &grid_bad, (&m.wavelength, &fm), w_nl, first.best_redshift.f(), first_s,
                        (z_lo, z_hi), (s_low, s_high), args.stellar_fourier_mdegree.unwrap_or(4).max(0) as usize)?;
                    if method == "fourier" {
                        let _ = (&template, lsf, dw, grid_self_range, grid_self_sigma);
                        return Ok((f.grid, first_v, first_s));
                    }
                    let half = args.stellar_hybrid_vel_range.unwrap_or(5.0);
                    let (g, _) = crate::stellar_grid::fit_stellar_kinematics_grid_self(
                        wl, flux, eflux, lsf, &grid_bad, template.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())),
                        f.grid.z, f.grid.sigma, first.best_av.f(), w_nl, half, Some(grid_self_sigma),
                        (z_lo, z_hi), (s_low, s_high), dw, 0)?;
                    let mut h = f.grid;
                    h.sigma = g.sigma;
                    h.e_sigma = g.e_sigma;
                    h.sigma_at_edge = g.sigma_at_edge;
                    return Ok((h, first_v, first_s));
                }
                let (g, _shifts) = crate::stellar_grid::fit_stellar_kinematics_grid_self(
                    wl, flux, eflux, lsf, &grid_bad, template.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())),
                    first.best_redshift.f(), first_s, first.best_av.f(), w_nl, grid_self_range, Some(grid_self_sigma),
                    (z_lo, z_hi), (s_low, s_high), dw, 3)?;
                Ok((g, first_v, first_s))
            })();
            let outcome = match attempt {
                Err(e) => Err(e),
                Ok((g, first_v, first_s)) => {
                    let (z_best, sigma_best) = (g.z, g.sigma);
                    let mut b = a.clone();
                    b.redshift_set = [Some(PyNum::Float(z_best)), Some(PyNum::Float(0.0)), Some(PyNum::Float(z_best)), Some(PyNum::Float(z_best))];
                    b.sigma_set = [Some(PyNum::Float(sigma_best)), Some(PyNum::Float(0.0)), Some(PyNum::Float(sigma_best)), Some(PyNum::Float(sigma_best))];
                    b.strict_sigma_bounds = true;
                    // `sigma_error_fallback` is never read in the reference (the fixed-sigma branch of
                    // non_linear_fit_kin raises on the missing cf.losvd_set first; e_sigma = nan), and the grid
                    // e_sigma replaces it below.
                    let mut second = crate::fiber_parallel::copy_stellar_fit(first);
                    match auto_rsp_elines_rnd_master(rng, &mut second, wl, fit_flux, eflux, &b) {
                        Ok(_) => Ok((g, first_v, first_s, second)),
                        Err(SynthError::Unsupported(m)) => return Err(refuse(m)),
                        Err(e) => Err(format!("{e:?}")),
                    }
                }
            };
            match outcome {
                Ok((g, first_v, first_s, second)) => {
                    match own_sps.as_mut() { Some(s) => *s = second, None => *sps_master.as_deref_mut().unwrap() = second }
                    println!("# Stellar {} fiber {i_fib}: v={}+-{} km/s{}, sigma={}+-{} km/s{}; first loop v={}, sigma={}",
                             match method.as_str() { "fourier" => "FOURIER", "fourier_grid" => "FOURIER_GRID", _ => "GRID_SELF" }, pf(g.z * C_KMS, 1), pf(g.e_z * C_KMS, 1), if g.z_at_edge { " (edge)" } else { "" },
                             pf(g.sigma, 1), pf(g.e_sigma, 1), if g.sigma_at_edge { " (edge)" } else { "" },
                             pf(first_v, 1), pf(first_s, 1));
                    nnls_kin = Some(Kin { z: g.z, e_z: g.e_z, sigma: g.sigma, e_sigma: g.e_sigma });
                    free_z_search = false;
                    crate::stellar_grid::GRID_SELF_DONE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Err(e) => {
                    if e.starts_with("Unsupported") { return Err(refuse(e)); }
                    println!("# Stellar {} fiber {i_fib}: failed ({}); first loop kept",
                             match method.as_str() { "fourier" => "FOURIER", "fourier_grid" => "FOURIER_GRID", _ => "GRID_SELF" }, one_line(&e));
                    crate::stellar_grid::GRID_SELF_FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let sps: &mut StellarSynthesis = match own_sps.as_mut() { Some(s) => s, None => sps_master.as_deref_mut().unwrap() };
        if let Some(k) = &nnls_kin {
            sps.e_redshift = Some(PyNum::Float(k.e_z));
            sps.e_sigma = Some(PyNum::Float(k.e_sigma));
        }
        if free_z_search && z_fit_step > 0.0 {
            let best_z = sps.best_redshift.f();
            let d1 = best_z - z_fit_min;
            let d2 = z_fit_max - best_z;
            if (if d2 < d1 { d2 } else { d1 }) <= z_fit_step {
                println!("# Stellar z fiber {i_fib}: at the search edge (v={} km/s, range {}..{})",
                         pf(best_z * C_KMS, 1), pf(z_fit_min * C_KMS, 1), pf(z_fit_max * C_KMS, 1));
            }
        }
    }
    let sps: &mut StellarSynthesis = match own_sps.as_mut() { Some(s) => s, None => sps_master.as_deref_mut().unwrap() };
    if let Some(cr) = ccf.as_ref().filter(|c| c.has_curve).and_then(|c| c.result.as_deref()) {
        if o.fixed_stellar_redshift || args.fit.plot != 0 {
            // dap_core.py 8092-8099: a plotting failure never stops the fit; the exception is printed and the fit
            // goes on. The figure is drawn with kuva (src/plot_stellar_ccf.rs) and written as SVG at the reference's
            // PNG path with the extension replaced; without the `plots` feature a stderr warning replaces it.
            let kind = if o.fixed_stellar_redshift { "integrated".to_string() } else { format!("fiber{i_fib}") };
            let show = args.fit.plot != 0;
            if show { return Err(refuse("plotting (_plot_stellar_ccf on screen, plot != 0)")); }
            let missing = |a: &str| println!("# Stellar CCF plot failed (AttributeError: 'Namespace' object has no attribute '{a}')");
            match (&args.label, &args.output_path) {
                (None, _) => missing("label"),
                (Some(_), None) => missing("output_path"),
                (Some(label), Some(out)) => {
                    if let Some(fig) = crate::plot_stellar_ccf::ccf_figure(cr, sps.best_redshift.f(), label, out, &kind, false) {
                        let png = fig.output.clone().unwrap_or_default();
                        #[cfg(feature = "plots")]
                        {
                            if let Err(e) = crate::plot_backend::write_figure(&png, &crate::plot_stellar_ccf::render(&fig)) {
                                let code = e.raw_os_error().unwrap_or(0);
                                let kind = if e.kind() == std::io::ErrorKind::NotFound { "FileNotFoundError" } else if e.kind() == std::io::ErrorKind::PermissionDenied { "PermissionError" } else { "OSError" };
                                let msg = match code { 2 => "No such file or directory".to_string(), 13 => "Permission denied".to_string(), _ => e.to_string() };
                                println!("# Stellar CCF plot failed ({kind}: [Errno {code}] {msg}: '{png}')");
                            }
                        }
                        #[cfg(not(feature = "plots"))]
                        eprintln!("WARNING: lvm-dap-conf (Rust): stellar CCF figure {png} not produced (built without the plots feature)");
                    }
                }
            }
        }
    }
    if o.stellar_redshift_only {
        if let Some(out) = ccf_template_out {
            let coefficients = sps.mc.coeffs_ssp_mc.clone();
            let positive: Vec<usize> = (0..coefficients.len()).filter(|&k| coefficients[k].is_finite() && coefficients[k] > 0.0).collect();
            if !positive.is_empty() {
                let m = &sps.models;
                let nw = m.n_wave;
                let fm: Vec<f64> = match &m.flux_models {
                    crate::pyfits::Pixels::F64(v) => v.clone(),
                    crate::pyfits::Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
                    _ => return Err(refuse("integer RSP flux models")),
                };
                let sub: Vec<f64> = positive.iter().flat_map(|&k| fm[k * nw..(k + 1) * nw].iter().copied()).collect();
                let c: Vec<f64> = positive.iter().map(|&k| coefficients[k]).collect();
                let t = crate::stellar_grid::mm_vec_mat(&c, &sub, positive.len(), nw);
                out.template = Some((m.wavelength.clone(), t));
            }
            out.sigma = Some(sps.best_sigma.f());
            out.av = Some(sps.best_av.f());
            out.redshift = Some(sps.best_redshift.f());
        }
        return Ok(AdoptOutput::Redshift(sps.best_redshift.f()));
    }

    let smooth_method = args.smooth_method.clone().unwrap_or_else(|| "spline".into());
    // `args.mask_file` and `args.w_range` are the same namespace attributes for the residual helpers
    let mut resid_args = args.fit.resid.clone();
    resid_args.attrs.push(("mask_file".into(), match &args.fit.mask_file {
        Some(p) => Setting::Text(p.to_string_lossy().into_owned()), None => Setting::None }));
    resid_args.w_range = match args.fit.w_range { (Some(a), Some(b)) => Some((a, b)), _ => None };
    resid_args.attrs.retain(|a| a.0 != "smooth_method");
    if let Some(m) = &args.smooth_method { resid_args.attrs.push(("smooth_method".into(), Setting::Text(m.clone()))); }
    let resid = &resid_args;
    let (model_uncorr, continuum_reference, sel_wl) = {
        let s = sps.spectra.as_ref().ok_or_else(|| py("AttributeError: 'StellarSynthesis' object has no attribute 'spectra'"))?;
        let mu = s.model_ssp_min_uncorr.clone();
        if mu.len() != n { return Err(py("KeyError: 'model_ssp_min_uncorr'")); }
        let cr = if adopting { mu.clone() } else { s.model_joint.clone() };
        if cr.len() != n { return Err(py("KeyError: 'model_joint'")); }
        (mu, cr, if s.sel_wl.len() == n { Some(s.sel_wl.clone()) } else { None })
    };
    let spline_mask = weighted_continuum_mask(resid, wl, flux, &stellar_emission_mask, Some(&bad),
                                              if adopting { None } else { sel_wl.as_deref() }).map_err(se)?;
    let diff: Vec<f64> = (0..n).map(|i| spec_stellar[i] - continuum_reference[i]).collect();
    let legacy1 = Legacy { method: smooth_method.clone(), degree: args.n_leg.unwrap_or(11), spline_k: 3, spline_s: 0.0, min_points_bin: 3 };
    let (res_smooth, _, _) = residual_continuum(resid, wl, &diff, &stellar_emission_mask, eflux, args.fit.n_medium.map(|v| v as f64).unwrap_or(11.0),
                                                spline_mask.as_deref(), false, &legacy1).map_err(se)?;
    {
        let s = sps.spectra.as_mut().unwrap();
        s.orig_flux = flux.to_vec();
        s.orig_flux_ratio = flux.to_vec();
        s.model_ssp_min = (0..n).map(|i| model_uncorr[i] + res_smooth[i]).collect();
        s.res_ssp = (0..n).map(|i| flux[i] - s.model_ssp_min[i]).collect();
        s.res_ssp_no_corr = (0..n).map(|i| flux[i] - model_uncorr[i]).collect();
    }
    let mut tab_pm = MTable { len: 1, cols: vec![] };
    tab_pm.set_column("id_fib", MData::I64(vec![i_fib]));
    let mut bootstrap: Option<MTable> = if o.fit_pm && !master_given && engine == "both" {
        let mut t = MTable { len: 1, cols: vec![] };
        t.set_column("id_fib", MData::I64(vec![i_fib]));
        t.set_column("id", pt_id.column(1));
        Some(t)
    } else { None };
    let pm_clusters: &[LineList] = o.pm_strong_clusters.as_deref().unwrap_or(el_clusters);
    let mut z = z;
    if o.fit_pm && !pm_clusters.is_empty() {
        tab_pm.set_column("id", pt_id.column(1));
        let (gas_spec, stellar_model) = {
            let s = sps.spectra.as_ref().unwrap();
            (s.res_ssp.clone(), s.model_ssp_min.clone())
        };
        let z_gas = match o.z_gas_input {
            Some(v) => v,
            None => {
                let go = GasRedshiftOpts {
                    z: rs(0, &args)?.f(), z_min: rs(2, &args)?.f(), z_max: rs(3, &args)?.f(), velocity_tolerance: vt,
                    min_matches: args.min_matches.unwrap_or(3.0), verbose, ..GasRedshiftOpts::default()
                };
                let rc = o.gas_velocity_search_lines.as_ref().map(|l| (l.ids.as_slice(), l.wl.as_slice()));
                estimate_gas_redshift(wl, &gas_spec, eflux, &go, Some(&bad), rc).map_err(se)?.z
            }
        };
        if !z_gas.is_finite() { return Err(py("ValueError: Supplied gas redshift is not finite")); }
        z = z_gas;
        let clusters: Vec<(Vec<String>, Vec<f64>)> = pm_clusters.iter().map(|c| (c.ids.clone(), c.wl.clone())).collect();
        let mut log = Vec::new();
        let r = fit_rss_pm_clusters_log(wl, &gas_spec, eflux, lsf, &stellar_model, &clusters, &mut tab_pm, z, &args.pm, o.gas_fit_halfwidth,
                                        o.gas_velocity_fixed, o.z_gas_input, Some(&bad), bootstrap.as_mut(), o.empirical_errors, rng, i_fib, &mut log);
        for l in &log { print!("{l}"); }
        r.map_err(pmc)?;
    }
    let (pm_names, pm_cols) = mtable_cols(&tab_pm);
    let raw_model_elines = create_elines_model_pm(wl, &pm_names, &pm_cols, 1, o.dap_fwhm, verbose).map_err(synth)?.swap_remove(0);
    let (smooth_scale, smooth_nclip, gas_spec, stellar_model) = {
        let s = sps.spectra.as_mut().unwrap();
        s.orig_flux = flux.to_vec();
        s.orig_flux_ratio = flux.to_vec();
        s.raw_model_elines = raw_model_elines.clone();
        s.res_joint_no_corr = (0..n).map(|i| s.orig_flux[i] - (s.model_ssp_min_uncorr[i] + s.raw_model_elines[i])).collect();
        let legacy2 = Legacy { method: smooth_method.clone(), degree: 11, spline_k: 3, spline_s: 0.0, min_points_bin: 3 };
        let (res_smooth, scale, nclip) = residual_continuum(resid, wl, &s.res_joint_no_corr, &stellar_emission_mask, eflux, 11.0,
                                                            spline_mask.as_deref(), false, &legacy2).map_err(se)?;
        s.model_ssp_min = (0..n).map(|i| s.model_ssp_min_uncorr[i] + res_smooth[i]).collect();
        s.res_ssp = (0..n).map(|i| s.orig_flux[i] - s.model_ssp_min[i]).collect();
        s.model_joint = (0..n).map(|i| s.model_ssp_min[i] + s.raw_model_elines[i]).collect();
        s.res_joint = (0..n).map(|i| s.orig_flux[i] - s.model_joint[i]).collect();
        (scale, nclip, s.res_ssp.clone(), s.model_ssp_min.clone())
    };
    let (mut tab_rsp, mut tab_coeffs) = if adopting {
        let tr = tab_rsp_adopt.as_deref().unwrap();
        (tab_slice(tr, ifu, ifu + 1), tab_slice(tab_coeffs_adopt.unwrap(), ifu * n_rsp, (ifu + 1) * n_rsp))
    } else {
        (rsp_tab(i_fib, sps, ccf.as_ref().map(|c| &c.vals))?, coeffs_tab(i_fib, sps)?)
    };
    let nr = tab_rsp.len;
    set_col(&mut tab_rsp, "res_smooth_scale", TabCol::Num(vec![smooth_scale; nr], None));
    set_col(&mut tab_rsp, "res_smooth_nclip", TabCol::Int(vec![smooth_nclip; nr], None));
    let mut tab_elines = elines_tab(i_fib, sps)?;

    let mut tab_fe: Tab;
    if o.fit_np && !tab_el.wl.is_empty() {
        let crval = hdr_crval1.ok_or_else(|| py("KeyError: \"Keyword 'CRVAL1' not found.\""))?;
        let cdelt = hdr_cdelt1.ok_or_else(|| py("KeyError: \"Keyword 'CDELT1' not found.\""))?;
        let n_mc = { let v = args.n_mc.unwrap_or(30); if v > 30 { v } else { 30 } } as f64;
        // rng = np.random.default_rng(resolve_random_seed(random_state=None)) inside flux_elines_RSS_EW_tab
        let seed = match run_seed {
            None => None,
            Some((base, count)) => { let s = (*base + *count) % (1u64 << 32); *count += 1; Some(s) }
        };
        let tvr = match o.gas_fit_halfwidth { Some(h) => if h < 60.0 { h } else { 60.0 }, None => 60.0 };
        let to = TabOpts { random_state: seed, template_velocity_range: tvr, fixed_velocity: o.gas_velocity_fixed && o.z_gas_input.is_some(),
                           direct_names: o.np_direct_names, mc_lines: vec![o.np_monte_carlo], ..TabOpts::default() };
        let (fe_data, meta) = flux_elines_rss_ew_cl(&gas_spec, 1, n, crval, cdelt, n_mc, &tab_el.wl, &tab_el.ids, tab_el.blended.as_deref(),
                                                    &[z * 299792.458], &[0.8], Some(eflux), Some(&stellar_model), None, Some(&bad),
                                                    o.plot as i64, &to).map_err(|e| match e {
                                                        crate::flux_elines::FluxElinesError::Value(m) => py(format!("ValueError: {m}")),
                                                        crate::flux_elines::FluxElinesError::LinAlg(m) => py(format!("LinAlgError: {m}")),
                                                        crate::flux_elines::FluxElinesError::Unsupported(m) => refuse(m),
                                                    })?;
        let names: Vec<String> = match meta {
            NpMetadata::Names(v) => v,
            NpMetadata::Cards(cards) => {
                let card = |k: &str| cards.iter().rev().find(|c| c.0 == k).map(|c| c.1.clone());
                let mut v = Vec::with_capacity(fe_data.len());
                for k in 0..fe_data.len() {
                    let nm = card(&format!("NAME{k}")).ok_or_else(|| py(format!("KeyError: \"Keyword 'NAME{k}' not found.\"")))?;
                    let wv = card(&format!("WAVE{k}")).ok_or_else(|| py(format!("KeyError: \"Keyword 'WAVE{k}' not found.\"")))?;
                    v.push(format!("{nm}_{wv}").replace(' ', "_"));
                }
                v
            }
        };
        if names.len() != fe_data.len() {
            return Err(py(format!("ValueError: Arguments \"names\" and \"dtype\" must match number of columns")));
        }
        let mut seen = std::collections::HashSet::new();
        if names.iter().any(|c| !seen.insert(c.clone())) || seen.contains("id_fib") {
            return Err(py("ValueError: Duplicate column names"));
        }
        tab_fe = Tab { names: names.clone(), cols: fe_data.iter().map(|&v| TabCol::Num(vec![v], None)).collect(), len: 1 };
        insert_front(&mut tab_fe, "id_fib", TabCol::Int(vec![i_fib], None));
        let mut cn = vec!["id_fib".to_string()];
        cn.extend(names);
        let mut cv: Vec<Vec<f64>> = vec![vec![i_fib as f64]];
        cv.extend(fe_data.iter().map(|&v| vec![v]));
        let model = create_elines_model_el(wl, &cn, &cv, 1, o.dap_fwhm, verbose).map_err(synth)?.swap_remove(0);
        sps.spectra.as_mut().unwrap().gas_model_np = Some(model);
    } else {
        tab_fe = Tab { names: vec!["id_fib".into()], cols: vec![TabCol::Int(vec![i_fib], None)], len: 1 };
    }
    let el_ids = &tab_el.ids;
    let el_wl = &tab_el.wl;
    let el_cl: Vec<(Vec<String>, Vec<f64>)> = el_clusters.iter().map(|c| (c.ids.clone(), c.wl.clone())).collect();
    let mut pm_fit3d_bootstrap = None;
    if let Some(bs) = &bootstrap {
        let (bn, bc) = mtable_cols(bs);
        let fit3d_model = create_elines_model_pm(wl, &bn, &bc, 1, o.dap_fwhm, verbose).map_err(synth)?.swap_remove(0);
        let s = sps.spectra.as_ref().unwrap();
        let r: Vec<f64> = (0..n).map(|i| s.orig_flux[i] - (s.model_ssp_min_uncorr[i] + fit3d_model[i])).collect();
        let legacy3 = Legacy { method: smooth_method.clone(), degree: 11, spline_k: 3, spline_s: 0.0, min_points_bin: 3 };
        let (fr, _, _) = residual_continuum(resid, wl, &r, &stellar_emission_mask, eflux, 11.0, spline_mask.as_deref(), false, &legacy3).map_err(se)?;
        let fit3d_stellar: Vec<f64> = (0..n).map(|i| s.model_ssp_min_uncorr[i] + fr[i]).collect();
        let g: Vec<f64> = (0..n).map(|i| s.orig_flux[i] - fit3d_stellar[i]).collect();
        let t = reconstruct_pm_from_strong(wl, &g, eflux, lsf, &bad, el_ids, el_wl, &el_cl, bs, &fit3d_stellar, 30.0, None).map_err(pme)?;
        pm_fit3d_bootstrap = Some(mtable_to_tab(&t));
    }
    if o.fit_pm && o.pm_strong_clusters.is_some() {
        tab_pm = reconstruct_pm_from_strong(wl, &gas_spec, eflux, lsf, &bad, el_ids, el_wl, &el_cl, &tab_pm, &stellar_model, 30.0, None).map_err(pme)?;
        let (pn, pc) = mtable_cols(&tab_pm);
        let rme = create_elines_model_pm(wl, &pn, &pc, 1, o.dap_fwhm, verbose).map_err(synth)?.swap_remove(0);
        let s = sps.spectra.as_mut().unwrap();
        s.raw_model_elines = rme;
        s.model_joint = (0..n).map(|i| s.model_ssp_min[i] + s.raw_model_elines[i]).collect();
        s.res_joint = (0..n).map(|i| s.orig_flux[i] - s.model_joint[i]).collect();
        s.res_joint_no_corr = (0..n).map(|i| s.orig_flux[i] - (s.model_ssp_min_uncorr[i] + s.raw_model_elines[i])).collect();
    }
    if o.gas_velocity_fixed && o.z_gas_input.is_some() {
        for c in tab_pm.cols.iter_mut().filter(|c| c.name.starts_with("e_vel_") && c.name.ends_with("_pm")) {
            match &mut c.data {
                MData::F64(v) => v.iter_mut().for_each(|x| *x = f64::NAN),
                MData::F32(v) => v.iter_mut().for_each(|x| *x = f32::NAN),
                _ => return Err(py("ValueError: cannot convert float NaN to integer")),
            }
        }
    }
    let mut tab_pm_t = mtable_to_tab(&tab_pm);
    let bad2 = vec![bad.clone()];
    if o.fit_pm && tab_pm_t.names.iter().any(|c| c.starts_with("flux_") && c.ends_with("_pm")) {
        let rme = sps.spectra.as_ref().unwrap().raw_model_elines.clone();
        add_emission_fit_quality(&mut tab_pm_t, wl, &[gas_spec.clone()], &[rme], &[eflux.to_vec()], Some(&bad2), "_pm").map_err(me)?;
    }
    if o.fit_np && tab_fe.names.iter().any(|c| c.starts_with("flux_")) {
        let gm = sps.spectra.as_ref().unwrap().gas_model_np.clone().ok_or_else(|| py("KeyError: 'gas_model_NP'"))?;
        add_emission_fit_quality(&mut tab_fe, wl, &[gas_spec.clone()], &[gm], &[eflux.to_vec()], Some(&bad2), "").map_err(me)?;
    }
    for t in [&mut tab_rsp, &mut tab_coeffs, &mut tab_elines, &mut tab_fe] {
        if !t.names.iter().any(|c| c == "id") {
            let len = t.len;
            insert_front(t, "id", pt_id.tab_column(len));
        }
    }
    let (hdu, output_spectra) = {
        let s = sps.spectra.as_ref().unwrap();
        let ofr = &s.orig_flux_ratio;
        let m = ofr.len();
        let take = |v: &Vec<f64>, k: &str| -> Result<Vec<f64>, RssFitError> {
            if v.len() == m { Ok(v.clone()) } else { Err(py(format!("KeyError: '{k}'"))) }
        };
        let mj = take(&s.model_joint, "model_joint")?;
        let ms = take(&s.model_ssp_min, "model_ssp_min")?;
        let base = [ofr.clone(), ms.clone(), mj.clone(), take(&s.res_ssp_no_corr, "res_ssp_no_corr")?,
                    (0..m).map(|i| ofr[i] - mj[i]).collect(), (0..m).map(|i| ofr[i] - (mj[i] - ms[i])).collect()];
        crate::stpopsynt::output_fits_hdu(&base, s.gas_model_np.as_deref(), Some(&s.raw_model_elines), o.fit_np, o.fit_pm, &s.raw_wave,
                                          &args.fit.argv0, &o.version, o.now).map_err(se)?
    };
    Ok(AdoptOutput::Full(Box::new(AdoptResult {
        tab_rsp, tab_coeffs, tab_elines, tab_pm: tab_pm_t, tab_fe, hdu, output_spectra,
        sps: own_sps.map(Box::new), pm_fit3d_bootstrap,
    })))
}
