//! The legacy `_cmdline` copies of `auto_rsp_elines_rnd` (`dap_v120.py`, `dap.251218.py`, `dap.back.py`,
//! `dap_joshua.py`, `sim_spec_rsp.py`, `dap.231118.py`, `dap.231124.py`). They differ from the verified
//! `modelling.auto_rsp_tools.auto_rsp_elines_rnd` (`synthesis::auto_rsp_elines_rnd`) and share one body, with three
//! call variants:
//! - [`LegacyRnd::V120`] (dap_v120, dap.251218, dap.back, dap_joshua): `auto_rsp_elines_single_main`. The first fit
//!   forwards `SPS_master` and `SN_CUT`; the refinement fit forwards neither (`SN_CUT=2`, no master).
//! - [`LegacyRnd::Sim`] (sim_spec_rsp): the same, plus `lvmdap_dir` in both calls.
//! - [`LegacyRnd::Old`] (dap.231118, dap.231124): the pyFIT3D `auto_ssp_elines_single_main(..., sps_class=StellarSynthesis)`
//!   in both calls. Refused: the ported pyFIT3D driver is the `sps_class=StPopSynt` one.
//!
//! The body, in order:
//! - `cc_redshift_boundaries` is None when `delta_redshift == 0`, else `[min_redshift, max_redshift]`.
//! - With `fit_gas` and no `config_file`, the emission lines are autodetected inside `[w_min, w_max]`
//!   (`detect_create_ConfigEmissionModel` with the fixed keywords below). The mask, line and config files are
//!   written to `out_path` (default '.') under `spaxel_id`. When `refine_gas` is false, the autodetected line file
//!   becomes `elines_mask_file`.
//! - One fit. Then, when `refine_gas` is true, a second detection runs on
//!   `SPS.output_spectra_list[0] - SPS.output_spectra_list[1]` (as last built: `ssp_init` or `resume_results`) and the fit is
//!   repeated with the new config and line files.
//! - Prints are unconditional (`print`, not `print_verbose`). Returns `(cf, SPS)`: `cf` is `SPS.config`.
//! - Other keywords take the callee defaults: `bin_AV=51` (the wrapper's `bin_AV` is unused), `verbose=False`,
//!   no strict bounds, no ratio smoothing.
//!
//! - `ssp_nl_fit_file` defaults to `ssp_file` before both calls.
//! - With `SPS_master`, the first fit is `auto_rsp_elines_single_main(..., SPS_master=SPS_master)`, which refits the
//!   master in place and returns it. The refinement fit never forwards it and builds a new object.
//!
//! Refused (Unsupported): None `w_min`/`w_max` or None redshift bounds in a detection branch, and a `config_file` of None without `fit_gas`.

use crate::gas_config::{detect_create_config_emission_model, Chunks, DetectOpts};
use crate::gas_output::PyNum;
use crate::rng::LegacyRandomState;
use crate::synthesis::{auto_rsp_elines_single_main, RspSingleArgs, StellarSynthesis, SynthError};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegacyRnd { V120, Sim, Old }

/// The wrapper arguments that the single-main `RspSingleArgs` does not carry.
#[derive(Clone, Debug)]
pub struct LegacyRndArgs {
    /// Forwarded keywords. `config_file` is replaced by [`LegacyRndArgs::config_file`].
    pub base: RspSingleArgs,
    pub config_file: Option<PathBuf>,
    pub spaxel_id: String,
    pub refine_gas: bool,
    pub sigma_gas: Option<f64>,
    pub out_path: Option<PathBuf>,
    /// `lvmdap_dir` (forwarded by `sim_spec_rsp` only).
    pub lvmdap_dir: Option<String>,
}

fn py_bool(b: bool) -> &'static str { if b { "True" } else { "False" } }

fn num(v: &Option<PyNum>) -> Option<f64> { v.as_ref().map(|x| match x { PyNum::Int(i) => *i as f64, PyNum::Float(f) => *f }) }

/// `os.path.join(out_path, name)`.
fn join(out: &Path, name: &str) -> PathBuf {
    crate::local_runner::pjoin(out, name)
}

/// One `detect_create_ConfigEmissionModel(..., chunks=4, ...)` and the three files; returns
/// (config file, emission-line file).
fn autodetect(wave: &[f64], flux: &[f64], a: &LegacyRndArgs, sigma_gas: f64, out_path: &Path, crossmatch: Option<&Path>,
              cc: Option<(f64, f64)>) -> Result<(PathBuf, PathBuf), SynthError> {
    let unsup = |m: &str| SynthError::Unsupported(m.into());
    let redshift = num(&a.base.redshift_set[0]).ok_or_else(|| unsup("input_redshift None in a detection branch"))?;
    let coeff_guess = [0.0, 0.001];
    let coeff_bounds = [[-10000000000000.0, 10000000000000.0], [-10000000000000.0, 10000000000000.0]];
    let o = DetectOpts {
        sigma_guess: sigma_gas, redshift, chunks: Chunks::N(4), flux_boundaries_fact: [0.001, 1000.0],
        sigma_boundaries_fact: [0.1, 1.5], v0_boundaries_add: [-1000.0, 1000.0], polynomial_order: Some(1),
        polynomial_coeff_guess: Some(&coeff_guess), polynomial_coeff_boundaries: Some(&coeff_bounds), peak_find_nsearch: 1,
        peak_find_threshold: 0.2, peak_find_dmin: 1, output_path: Some(out_path), label: Some(&a.spaxel_id),
        crossmatch_list_filename: crossmatch, crossmatch_absdmax_aa: 5.0, crossmatch_redshift_search_boundaries: cc,
        sort_by_flux: true, verbose: 0, ..DetectOpts::default()
    };
    let (config_filenames, wl_chunks, _, wave_peaks_tot_rf) = detect_create_config_emission_model(wave, flux, &o)
        .map_err(SynthError::Value)?
        .ok_or_else(|| SynthError::Value("TypeError: cannot unpack non-iterable NoneType object".into()))?;
    let io = |e: crate::pyio::PyIoError| SynthError::Value(format!("{e:?}"));
    crate::pyio::create_emission_lines_mask_file_from_list(&wave_peaks_tot_rf, 3.0 * sigma_gas, Some(out_path), Some(&a.spaxel_id)).map_err(io)?;
    crate::pyio::create_emission_lines_file_from_list(&wave_peaks_tot_rf, Some(out_path), Some(&a.spaxel_id)).map_err(io)?;
    let ch: Vec<&str> = wl_chunks.iter().map(|s| s.as_str()).collect();
    let cfg: Vec<&str> = config_filenames.iter().map(|s| s.as_str()).collect();
    crate::pyio::create_config_auto_ssp_from_lists(&ch, &cfg, Some(out_path), Some(&a.spaxel_id)).map_err(io)?;
    Ok((join(out_path, &format!("{}.autodetect.auto_ssp_several.config", a.spaxel_id)),
        join(out_path, &format!("{}.autodetect.emission_lines.txt", a.spaxel_id))))
}

/// `wl_mask = (w_min <= wl__w) & (wl__w <= w_max)`.
fn wl_mask(wl: &[f64], a: &RspSingleArgs) -> Result<Vec<bool>, SynthError> {
    let (lo, hi) = match (a.w_min, a.w_max) {
        (Some(lo), Some(hi)) => (lo, hi),
        _ => return Err(SynthError::Unsupported("w_min/w_max None in a detection branch".into())),
    };
    Ok(wl.iter().map(|&w| lo <= w && w <= hi).collect())
}

fn pick(v: &[f64], m: &[bool]) -> Vec<f64> { v.iter().zip(m).filter(|x| *x.1).map(|x| *x.0).collect() }

/// One fit with the variant's keyword set (`first`: the first call).
fn fit(rng: &mut LegacyRandomState, variant: LegacyRnd, first: bool, wl: &[f64], f: &[f64], ef: &[f64], a: &LegacyRndArgs,
       config_file: &Path, elines_mask_file: Option<&Path>, master: Option<&mut StellarSynthesis>)
       -> Result<Option<StellarSynthesis>, SynthError> {
    let b = &a.base;
    let mut d = RspSingleArgs::new(b.ssp_file.clone(), config_file.to_path_buf(), "NOT_USED");
    d.ssp_nl_fit_file = Some(b.ssp_nl_fit_file.clone().unwrap_or_else(|| b.ssp_file.clone())); d.sigma_inst = b.sigma_inst; d.mask_list = b.mask_list.clone();
    d.elines_mask_file = elines_mask_file.map(Path::to_path_buf); d.fit_gas = b.fit_gas;
    d.min = b.min; d.max = b.max; d.w_min = b.w_min; d.w_max = b.w_max; d.nl_w_min = b.nl_w_min; d.nl_w_max = b.nl_w_max;
    d.redshift_set = b.redshift_set; d.sigma_set = b.sigma_set; d.av_set = b.av_set; d.plot = b.plot; d.single_ssp = false;
    d.ratio = b.ratio; d.y_ratio = b.y_ratio.clone(); d.fit_sigma_rnd = b.fit_sigma_rnd; d.argv0 = b.argv0.clone();
    if first && variant != LegacyRnd::Old { d.sn_cut = b.sn_cut; }
    if variant == LegacyRnd::Sim { d.lvmdap_dir = a.lvmdap_dir.clone(); }
    match (variant, master) {
        // pyFIT3D auto_ssp_elines_single_main(..., sps_class=StellarSynthesis); these copies take no SPS_master
        (LegacyRnd::Old, _) => crate::synthesis::auto_ssp_elines_single_main_stellar(rng, wl, f, ef, &d).map(Some),
        (_, Some(m)) => crate::synthesis::auto_rsp_elines_single_main_master(rng, m, wl, f, ef, &d).map(|_| None),
        (_, None) => auto_rsp_elines_single_main(rng, wl, f, ef, &d).map(Some),
    }
}

/// The legacy `auto_rsp_elines_rnd(...)`. Returns the fitted object (`cf` is its `config`); `None` means the returned
/// object is `master` itself (refitted in place).
pub fn legacy_auto_rsp_elines_rnd(rng: &mut LegacyRandomState, variant: LegacyRnd, wl: &[f64], f: &[f64], ef: &[f64],
                                  a: &LegacyRndArgs, mut master: Option<&mut StellarSynthesis>)
                                  -> Result<Option<StellarSynthesis>, SynthError> {
    let b = &a.base;
    let cc = if num(&b.redshift_set[1]) == Some(0.0) { None } else {
        match (num(&b.redshift_set[2]), num(&b.redshift_set[3])) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        }
    };
    let cc_valid = num(&b.redshift_set[1]) == Some(0.0) || cc.is_some();
    let mut config_file = a.config_file.clone();
    let mut elines_mask_file = b.elines_mask_file.clone();
    let mut sigma_gas = a.sigma_gas;
    let mut out_path = a.out_path.clone();
    if b.fit_gas && config_file.is_none() {
        println!("##############################");
        println!("# START: Autodectecting emission lines...");
        let sg = *sigma_gas.get_or_insert(3.0);
        let op = out_path.get_or_insert_with(|| PathBuf::from(".")).clone();
        if !cc_valid { return Err(SynthError::Unsupported("None redshift bounds in a detection branch".into())); }
        let m = wl_mask(wl, b)?;
        let (cfg, lines) = autodetect(&pick(wl, &m), &pick(f, &m), a, sg, &op, elines_mask_file.as_deref(), cc)?;
        config_file = Some(cfg);
        if !a.refine_gas { elines_mask_file = Some(lines); }
        println!("# END: Autodectecting emission lines...");
    } else {
        println!("# Using predefined configuration file for the emission lines");
    }
    println!("##############################");
    println!("# START: fitting the continuum+emission lines, fit_gas:{} ...", py_bool(b.fit_gas));
    let cfg = config_file.clone().ok_or_else(|| SynthError::Unsupported("config_file None without fit_gas".into()))?;
    let mut sps = fit(rng, variant, true, wl, f, ef, a, &cfg, elines_mask_file.as_deref(), master.as_deref_mut())?;
    println!("# END: fitting the continuum+emission lines, fit_gas:{} ...", py_bool(b.fit_gas));
    println!("##############################");
    println!("# refine_gas: {}", py_bool(a.refine_gas));
    if a.refine_gas {
        println!("# START: refining gas fitting, refine_gas:{} ...", py_bool(a.refine_gas));
        let sg = *sigma_gas.get_or_insert(3.0);
        let op = out_path.get_or_insert_with(|| PathBuf::from(".")).clone();
        if !cc_valid { return Err(SynthError::Unsupported("None redshift bounds in a detection branch".into())); }
        let m = wl_mask(wl, b)?;
        let cur: &StellarSynthesis = match (&sps, master.as_deref()) { (Some(s), _) => s, (None, Some(m)) => m, _ => unreachable!() };
        let sp = cur.spectra.as_ref().ok_or_else(|| SynthError::Unsupported("no spectra".into()))?;
        // (SPS.output_spectra_list[0] - SPS.output_spectra_list[1]): the list of its last build (see
        // StellarSynthesis::output_spectra_list; below the cut without verbose these are the ssp_init arrays)
        let l = &cur.output_spectra_list;
        if l.len() < 2 { return Err(SynthError::Unsupported("output_spectra_list not built".into())); }
        let gas: Vec<f64> = l[0].iter().zip(&l[1]).map(|(x, y)| x - y).collect();
        let (cfg2, lines2) = autodetect(&pick(&sp.orig_wave, &m), &pick(&gas, &m), a, sg, &op, elines_mask_file.as_deref(), cc)?;
        sps = fit(rng, variant, false, wl, f, ef, a, &cfg2, Some(&lines2), None)?;
        println!("# END: refining gas fitting, refine_gas:{} ...", py_bool(a.refine_gas));
        println!("########################################");
    }
    println!("# END RSP fitting...");
    println!("########################################");
    Ok(sps)
}
