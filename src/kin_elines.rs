//! `pyFIT3D/common/gas_tools.py` RSS drivers: `kin_rss_elines_main`, `kin_rss_elines_main_return`
//! and `create_elines_table_EL` (float64 inputs; plot=0).
//!
//! Kept from the reference: the spectrum rows of `rss_flux`/`rss_eflux` are views, so their
//! non-finite values are zeroed in the caller's arrays; an all-zero first spectrum reaches the
//! `else` branch and fails on the unbound `EL` (UnboundLocalError); the `memo` branch prints
//! `update` and calls `EL.update_config()` on the previous fit without using the result (the
//! fit always starts from a fresh copy of `config`); `fine_search=True` and
//! `randomize_flux=False` are hard-coded in the `fit_elines_main` call.
use std::path::Path;

use crate::emission_model::EmissionModels;
use crate::fit3d_gas::{calc_chi_sq, pdl_stats};
use crate::fit_elines::{fit_elines_main, ElinesError, ElinesFit, FitElinesOpts};
use crate::gas_maps::{append_from_fit, create_emission_lines_parameters, ElParams, MapsError, Spaxel};
use crate::gas_output::{OutputError, SpecId};
use crate::redshift::np_scalar_pow;
use crate::rng::LegacyRandomState;

#[derive(Debug)]
pub enum KinError {
    /// UnboundLocalError: `EL` referenced before the first fit.
    UnboundEl,
    Fit(ElinesError),
    Output(OutputError),
    Maps(MapsError),
    Shape,
    /// astropy `vstack([])`.
    EmptyStack,
}

impl From<ElinesError> for KinError { fn from(e: ElinesError) -> Self { KinError::Fit(e) } }
impl From<MapsError> for KinError { fn from(e: MapsError) -> Self { KinError::Maps(e) } }
impl From<OutputError> for KinError { fn from(e: OutputError) -> Self { KinError::Output(e) } }

#[derive(Clone, Debug)]
pub struct KinRssOpts {
    pub run_mode: String,
    pub guided: bool,
    pub memo: bool,
    pub vel_fixed: Option<i64>,
    pub sigma_fixed: Option<i64>,
    pub n_mc: i64,
    pub n_loops: i64,
    pub scale_ini: f64,
    pub redefine_max: bool,
    pub max_factor: f64,
    pub redefine_min: bool,
    pub min_factor: f64,
    pub verbose: bool,
}

impl Default for KinRssOpts {
    fn default() -> Self {
        Self { run_mode: "RND".into(), guided: false, memo: false, vel_fixed: Some(2), sigma_fixed: Some(2), n_mc: 50,
               n_loops: 15, scale_ini: 0.15, redefine_max: false, max_factor: 2.0, redefine_min: false,
               min_factor: 0.012, verbose: false }
    }
}

/// Guide maps (one value per spectrum). A mask value is compared with `== 1`.
#[derive(Clone, Copy, Default)]
pub struct GuideMaps<'a> { pub vel: Option<&'a [f64]>, pub vel_mask: Option<&'a [f64]>, pub sigma: Option<&'a [f64]> }

fn fit_parts(f: &ElinesFit) -> (&[f64], &[f64], &[f64], &EmissionModels) {
    match f {
        ElinesFit::Rnd(e) => (&e.flux, &e.model, &e.sigma_flux, &e.config),
        ElinesFit::Lm(e) => (&e.flux, &e.model, &e.sigma_flux, &e.config),
    }
}

/// Shared loop of the two drivers; `each` receives every fit with its spectrum index.
#[allow(clippy::too_many_arguments)]
fn kin_rss_loop(
    wavelength: &[f64], rss_flux: &mut [f64], nw: usize, config: &EmissionModels, mut rss_eflux: Option<&mut [f64]>,
    maps: GuideMaps, o: &KinRssOpts, rng: &mut LegacyRandomState,
    each: &mut dyn FnMut(usize, &mut ElinesFit) -> Result<(), KinError>,
) -> Result<(), KinError> {
    if nw == 0 || rss_flux.len() % nw != 0 { return Err(KinError::Shape); }
    let ns = rss_flux.len() / nw;
    let mut el: Option<ElinesFit> = None;
    let (mut redefine_min, mut redefine_max) = (o.redefine_min, o.redefine_max);
    for i_s in 0..ns {
        if o.verbose { println!("# ID {i_s}/{}", ns as i64 - 1); }
        let pick = |m: Option<&[f64]>| -> Result<Option<f64>, KinError> {
            m.map(|m| m.get(i_s).copied().ok_or(KinError::Shape)).transpose()
        };
        let vel_guide = pick(maps.vel)?;
        let vel_mask = pick(maps.vel_mask)?.map(|m| if m == 1.0 { 1 } else { 0 });
        let sigma_guide = pick(maps.sigma)?;
        let flux = &mut rss_flux[i_s * nw..(i_s + 1) * nw];
        for v in flux.iter_mut() { if !v.is_finite() { *v = 0.0; } }
        let st = pdl_stats(flux);
        let (median, sigma) = (st[2], st[1]);
        let eflux: Vec<f64> = match rss_eflux.as_deref_mut() {
            Some(e) => {
                let row = e.get_mut(i_s * nw..(i_s + 1) * nw).ok_or(KinError::Shape)?;
                for v in row.iter_mut() { if !v.is_finite() { *v = 0.0; } }
                row.to_vec()
            }
            None => {
                let mut e = vec![0.1; nw];
                if median != 0.0 && sigma != 0.0 {
                    let f = median + np_scalar_pow(sigma, 2.0);
                    for v in e.iter_mut() { *v *= f; }
                }
                for v in e.iter_mut() { if *v == 0.0 { *v = f64::NAN; } }
                let fill = if median != 0.0 { median } else { 0.001 };
                for v in e.iter_mut() { if v.is_nan() { *v = fill; } }
                e
            }
        };
        if !(i_s == 0 && flux.iter().any(|&v| v != 0.0)) {
            let prev = el.as_mut().ok_or(KinError::UnboundEl)?;
            let (f, m, s, c) = fit_parts(prev);
            let (last_chi_sq, _) = calc_chi_sq(f, m, s, c.types.len() as i64 + 1);
            if o.memo && last_chi_sq < 2.0 * c.chi_goal {
                println!("update");
                match prev {
                    ElinesFit::Rnd(e) => { e.update_config(None, false, 0.2).map_err(ElinesError::Rnd)?; }
                    ElinesFit::Lm(e) => {
                        let lf = e.latest_fit.clone();
                        crate::emission_rnd_fit::update_config(&mut e.config, &lf, None, false, 0.2).map_err(ElinesError::Rnd)?;
                    }
                }
            }
        }
        let flux_max = (st[4] - st[2]).abs();
        if o.guided { redefine_min = true; redefine_max = true; }
        let fo = FitElinesOpts {
            run_mode: o.run_mode.clone(), n_mc: o.n_mc, n_loops: o.n_loops, scale_ini: o.scale_ini, fine_search: true,
            redefine_max, flux_max: Some(flux_max), max_factor: o.max_factor, redefine_min, min_factor: o.min_factor,
            plot: 0, randomize_flux: false, vel_guide, vel_mask, vel_fixed: o.vel_fixed, sigma_guide,
            sigma_fixed: o.sigma_fixed, ..FitElinesOpts::default()
        };
        let mut fit = fit_elines_main(wavelength, flux, &eflux, config, &fo, rng)?;
        each(i_s, &mut fit)?;
        el = Some(fit);
    }
    Ok(())
}

/// `kin_rss_elines_main(...)` -> (`[org, mod, res]` as a (3, ns, nw) array, output_el_models).
/// Each fit is appended to `out_file` with `EL.output(..., append_output=True, spec_id=i_s)`.
#[allow(clippy::too_many_arguments)]
pub fn kin_rss_elines_main(
    wavelength: &[f64], rss_flux: &mut [f64], nw: usize, config: &EmissionModels, out_file: &Path,
    rss_eflux: Option<&mut [f64]>, maps: GuideMaps, o: &KinRssOpts, rng: &mut LegacyRandomState,
) -> Result<(Vec<f64>, ElParams), KinError> {
    if nw == 0 || rss_flux.len() % nw != 0 { return Err(KinError::Shape); }
    let ns = rss_flux.len() / nw;
    let mut models = create_emission_lines_parameters(config, &[ns]);
    let mut spectra = vec![0.0; 3 * ns * nw];
    kin_rss_loop(wavelength, rss_flux, nw, config, rss_eflux, maps, o, rng, &mut |i_s, fit| {
        match fit {
            ElinesFit::Rnd(e) => e.output(out_file, None, None, true, Some(SpecId::One(i_s as i64)))?,
            ElinesFit::Lm(e) => e.output(out_file, None, None, true, Some(SpecId::One(i_s as i64)))?,
        }
        let (f, m, _, _) = fit_parts(fit);
        if f.len() != nw || m.len() != nw { return Err(KinError::Shape); }
        for j in 0..nw {
            spectra[i_s * nw + j] = f[j];
            spectra[(ns + i_s) * nw + j] = m[j];
            spectra[(2 * ns + i_s) * nw + j] = f[j] - m[j];
        }
        append_from_fit(fit, &mut models, Spaxel::One(i_s as i64))?;
        Ok(())
    })?;
    Ok((spectra, models))
}

/// A row of the table built by `create_elines_table_EL` (model names stored as 'U9').
#[derive(Clone, Debug, PartialEq)]
pub struct ElinesRow {
    pub id_fib: i64, pub model: String, pub wl: f64, pub flux: f64, pub e_flux: f64, pub disp: f64,
    pub e_disp: f64, pub vel: f64, pub e_vel: f64,
}

pub fn create_elines_table_el(id_fib: i64, fit: &ElinesFit) -> Result<Vec<ElinesRow>, KinError> {
    let (c, mean, std) = match fit {
        ElinesFit::Rnd(e) => (&e.config, &e.final_fit_params_mean, &e.final_fit_params_std),
        ElinesFit::Lm(e) => (&e.config, &e.final_fit_params_mean, &e.final_fit_params_std),
    };
    let mut rows = Vec::new();
    for ((t, p), e) in c.types.iter().zip(mean).zip(std) {
        if p.len() < 4 || e.len() < 4 { return Err(KinError::Shape); }
        rows.push(ElinesRow { id_fib, model: t.chars().take(9).collect(), wl: p[0], flux: p[1], e_flux: e[1],
                              disp: p[2], e_disp: e[2], vel: p[3], e_vel: e[3] });
    }
    Ok(rows)
}

/// `kin_rss_elines_main_return(...)` -> the vstacked elines table.
#[allow(clippy::too_many_arguments)]
pub fn kin_rss_elines_main_return(
    wavelength: &[f64], rss_flux: &mut [f64], nw: usize, config: &EmissionModels, rss_eflux: Option<&mut [f64]>,
    maps: GuideMaps, o: &KinRssOpts, rng: &mut LegacyRandomState,
) -> Result<Vec<ElinesRow>, KinError> {
    let mut rows = Vec::new();
    let mut n_tables = 0;
    kin_rss_loop(wavelength, rss_flux, nw, config, rss_eflux, maps, o, rng, &mut |i_s, fit| {
        rows.extend(create_elines_table_el(i_s as i64, fit)?);
        n_tables += 1;
        Ok(())
    })?;
    if n_tables == 0 { return Err(KinError::EmptyStack); }
    Ok(rows)
}

#[derive(Clone, Debug)]
pub struct KinCubeOpts {
    pub run_mode: String,
    pub vel_fixed: Option<i64>,
    pub sigma_fixed: Option<i64>,
    pub memo: bool,
    pub n_mc: i64,
    pub n_loops: i64,
    pub scale_ini: f64,
    pub redefine_max: bool,
    pub max_factor: f64,
    pub redefine_min: bool,
    pub min_factor: f64,
    pub oversize_chi: bool,
    pub verbose: bool,
}

impl Default for KinCubeOpts {
    fn default() -> Self {
        Self { run_mode: "RND".into(), vel_fixed: Some(2), sigma_fixed: Some(2), memo: false, n_mc: 50, n_loops: 15,
               scale_ini: 0.15, redefine_max: true, max_factor: 2.0, redefine_min: true, min_factor: 0.012,
               oversize_chi: false, verbose: false }
    }
}

/// `kin_cube_elines_main(wavelength, cube_flux (nw, ny, nx), config, out_file, cube_eflux, ...)`
/// -> (`[org, mod, res]` as (3, nw, ny, nx), output_el_models (ny, nx)). Spaxels run x-outer,
/// y-inner; the column views of `cube_flux`/`cube_eflux` are zeroed in place where non-finite.
/// Unlike the RSS driver, the first spaxel and all-zero spaxels start from a fresh `config`
/// (no unbound `EL`), median/pRMS are taken in absolute value, and the fit runs with
/// `randomize_flux=True` and `oversize_chi`.
#[allow(clippy::too_many_arguments)]
pub fn kin_cube_elines_main(
    wavelength: &[f64], cube_flux: &mut [f64], shape: (usize, usize, usize), config: &EmissionModels, out_file: &Path,
    mut cube_eflux: Option<&mut [f64]>, maps: GuideMaps, o: &KinCubeOpts, rng: &mut LegacyRandomState,
) -> Result<(Vec<f64>, ElParams), KinError> {
    let (nw, ny, nx) = shape;
    if cube_flux.len() != nw * ny * nx { return Err(KinError::Shape); }
    if cube_eflux.as_ref().is_some_and(|e| e.len() != cube_flux.len()) { return Err(KinError::Shape); }
    let plane = ny * nx;
    let mut models = create_emission_lines_parameters(config, &[ny, nx]);
    let mut spectra = vec![0.0; 3 * nw * plane];
    let mut el: Option<ElinesFit> = None;
    for ix in 0..nx {
        for iy in 0..ny {
            if o.verbose { println!("# ID {ix}/{},{iy}/{}", nx as i64 - 1, ny as i64 - 1); }
            let pick = |m: Option<&[f64]>| -> Result<Option<f64>, KinError> {
                m.map(|m| m.get(iy * nx + ix).copied().ok_or(KinError::Shape)).transpose()
            };
            let vel_guide = pick(maps.vel)?;
            let vel_mask = pick(maps.vel_mask)?.map(|m| if m == 1.0 { 1 } else { 0 });
            let sigma_guide = pick(maps.sigma)?;
            let off = iy * nx + ix;
            for w in 0..nw {
                let v = &mut cube_flux[w * plane + off];
                if !v.is_finite() { *v = 0.0; }
            }
            let flux: Vec<f64> = (0..nw).map(|w| cube_flux[w * plane + off]).collect();
            let st = pdl_stats(&flux);
            let (median, sigma) = (st[2].abs(), st[1].abs());
            let eflux: Vec<f64> = match cube_eflux.as_deref_mut() {
                Some(e) => (0..nw).map(|w| {
                    let v = &mut e[w * plane + off];
                    if !v.is_finite() { *v = 0.0; }
                    *v
                }).collect(),
                None => {
                    let mut e = vec![0.1; nw];
                    if median != 0.0 && sigma != 0.0 {
                        let f = median + np_scalar_pow(sigma, 2.0);
                        for v in e.iter_mut() { *v *= f; }
                    }
                    for v in e.iter_mut() { if *v == 0.0 { *v = f64::NAN; } }
                    let fill = if median != 0.0 { median } else { 0.001 };
                    for v in e.iter_mut() { if v.is_nan() { *v = fill; } }
                    e
                }
            };
            if (ix != 0 || iy != 0) && flux.iter().any(|&v| v != 0.0) {
                let prev = el.as_mut().ok_or(KinError::UnboundEl)?;
                let (f, m, s, c) = fit_parts(prev);
                let (last_chi_sq, _) = calc_chi_sq(f, m, s, c.types.len() as i64 + 1);
                if o.memo && last_chi_sq < 2.0 * c.chi_goal {
                    println!("update");
                    match prev {
                        ElinesFit::Rnd(e) => { e.update_config(None, false, 0.2).map_err(ElinesError::Rnd)?; }
                        ElinesFit::Lm(e) => {
                            let lf = e.latest_fit.clone();
                            crate::emission_rnd_fit::update_config(&mut e.config, &lf, None, false, 0.2).map_err(ElinesError::Rnd)?;
                        }
                    }
                }
            }
            let flux_max = (st[4] - st[2]).abs();
            let fo = FitElinesOpts {
                run_mode: o.run_mode.clone(), n_mc: o.n_mc, n_loops: o.n_loops, scale_ini: o.scale_ini, fine_search: true,
                redefine_max: o.redefine_max, flux_max: Some(flux_max), max_factor: o.max_factor,
                redefine_min: o.redefine_min, min_factor: o.min_factor, plot: 0, randomize_flux: true, vel_guide,
                vel_mask, vel_fixed: o.vel_fixed, sigma_guide, sigma_fixed: o.sigma_fixed, oversize_chi: o.oversize_chi,
                ..FitElinesOpts::default()
            };
            let mut fit = fit_elines_main(wavelength, &flux, &eflux, config, &fo, rng)?;
            let sid = Some(SpecId::Two(ix as i64, iy as i64));
            match &mut fit {
                ElinesFit::Rnd(e) => e.output(out_file, None, None, true, sid)?,
                ElinesFit::Lm(e) => e.output(out_file, None, None, true, sid)?,
            }
            let (f, m, _, _) = fit_parts(&fit);
            if f.len() != nw || m.len() != nw { return Err(KinError::Shape); }
            for w in 0..nw {
                spectra[w * plane + off] = f[w];
                spectra[(nw + w) * plane + off] = m[w];
                spectra[(2 * nw + w) * plane + off] = f[w] - m[w];
            }
            append_from_fit(&fit, &mut models, Spaxel::Two(ix as i64, iy as i64))?;
            el = Some(fit);
        }
    }
    Ok((spectra, models))
}

#[derive(Clone, Debug)]
pub struct FitElinesFileOpts {
    pub out_file: Option<String>,
    pub mask_file: Option<std::path::PathBuf>,
    pub run_mode: String,
    pub n_mc: i64,
    pub n_loops: i64,
    pub scale_ini: f64,
    pub fine_search: Option<bool>,
    pub redefine_max: bool,
    pub out_mod_res_final: Option<String>,
    pub seed: Option<u64>,
    pub check_stats: bool,
    pub verbose: bool,
}

impl Default for FitElinesFileOpts {
    fn default() -> Self {
        Self { out_file: None, mask_file: None, run_mode: "RND".into(), n_mc: 50, n_loops: 15, scale_ini: 0.15,
               fine_search: None, redefine_max: false, out_mod_res_final: None, seed: None, check_stats: true,
               verbose: false }
    }
}

#[derive(Debug)]
pub enum FitElinesFileError {
    Io(crate::pyio::PyIoError),
    Config,
    Fit(ElinesError),
    Output(OutputError),
    /// numpy: "Seed must be between 0 and 2**32 - 1".
    Seed,
    /// The reference ends with `print_verbose(..., verbose=self.verbose)` at module level:
    /// NameError ("name 'self' is not defined") after all outputs were written.
    NameErrorSelf,
}

/// `gas_tools.fit_elines(spec_file, config_file, w_min, w_max, ...)` writing into the current
/// directory as the reference does (`fit_spectra.input`, the output file, the spectra file and
/// `out_config.fit_spectra`). `argv0` is `sys.argv[0]`; `clock` supplies `time.time()`.
/// It always ends with `Err(NameErrorSelf)` once every output has been written.
#[allow(clippy::too_many_arguments)]
pub fn fit_elines(spec_file: &Path, config_file: &Path, w_min: f64, w_max: f64, o: &FitElinesFileOpts, argv0: &str,
                  run: &mut crate::rng::RunSeed, rng: &mut LegacyRandomState, clock: &mut dyn FnMut() -> f64)
                  -> Result<(), FitElinesFileError> {
    use crate::pyio::{print_time, read_masks_file, read_spectra, sel_waves, trim_waves, FError};
    let base = argv0.rsplit('/').next().unwrap_or(argv0);
    let out_file = o.out_file.clone().unwrap_or_else(|| base.replace(".py", ".out"));
    let out_mod = o.out_mod_res_final.clone().unwrap_or_else(|| "out.fit_spectra".into());
    let seed = run.resolve(o.seed);
    let seed = match seed {
        None => print_time(true, None, false, clock()),
        // time.time() is only evaluated when time_ini is None
        Some(s) => print_time(true, Some(s as f64), false, f64::NAN),
    };
    if !(0..=u32::MAX as i64).contains(&seed) { return Err(FitElinesFileError::Seed); }
    rng.seed(seed as u32);
    let time_ini_run = print_time(false, None, true, clock());
    let (masks, n_masks) = read_masks_file(o.mask_file.as_deref(), argv0).map_err(FitElinesFileError::Io)?;
    if o.verbose { println!("{n_masks} regions to mask"); }
    let cf = EmissionModels::new(Some(config_file), 0.5, 0.1, false).map_err(|_| FitElinesFileError::Config)?;
    let ferr = |f: &[f64]| -> Vec<f64> { f.iter().map(|x| 0.2 * x.abs().sqrt()).collect() };
    let (wave, flux, eflux) = read_spectra(spec_file, FError::Func(&ferr), false).map_err(FitElinesFileError::Io)?;
    let st = pdl_stats(&eflux);
    let eflux: Vec<f64> = eflux.iter().map(|e| 0.5 * (e + st[2])).collect();
    let r = trim_waves(&wave, Some((w_min, w_max)));
    let g = sel_waves(masks.as_ref(), &wave).map_err(FitElinesFileError::Io)?;
    let idx: Vec<usize> = (0..wave.len()).filter(|&i| r[i] && g[i]).collect();
    let w: Vec<f64> = idx.iter().map(|&i| wave[i]).collect();
    let f: Vec<f64> = idx.iter().map(|&i| flux[i]).collect();
    let e: Vec<f64> = idx.iter().map(|&i| eflux[i]).collect();
    crate::gas_output::output_spectra(&w, &[&f, &e], Path::new("fit_spectra.input")).map_err(FitElinesFileError::Output)?;
    let fo = FitElinesOpts {
        run_mode: o.run_mode.clone(), n_mc: o.n_mc, n_loops: o.n_loops, scale_ini: o.scale_ini,
        fine_search: o.fine_search.unwrap_or(false), redefine_max: o.redefine_max, max_factor: 1.2,
        redefine_min: false, plot: 0, check_stats: o.check_stats, ..FitElinesOpts::default()
    };
    let mut el = fit_elines_main(&w, &f, &e, &cf, &fo, rng).map_err(FitElinesFileError::Fit)?;
    let (spec, conf) = (Path::new(&out_mod).to_path_buf(), Path::new("out_config.fit_spectra"));
    match &mut el {
        ElinesFit::Rnd(x) => x.output(Path::new(&out_file), Some(&spec), Some(conf), false, None),
        ElinesFit::Lm(x) => x.output(Path::new(&out_file), Some(&spec), Some(conf), false, None),
    }.map_err(FitElinesFileError::Output)?;
    let time_end = print_time(false, None, false, clock());
    let _time_total = time_end - time_ini_run;
    Err(FitElinesFileError::NameErrorSelf)
}

#[derive(Debug, PartialEq)]
pub enum KinRssElinesError {
    /// numpy: "Seed must be between 0 and 2**32 - 1".
    Seed,
    Io(String),
    /// `if sigma_val is not None`: `sigma_val` is assigned later in the function body, so it is a local, and
    /// reading it before that assignment raises
    /// "UnboundLocalError: cannot access local variable 'sigma_val' where it is not associated with a value".
    UnboundSigmaVal,
}

/// `gas_tools.kin_rss_elines(spec_file, config_file, w_min, w_max, out_file=None, ..., seed=None)`.
///
/// The pinned body reads `sigma_val`, which is not a parameter but is assigned later in the function, before that
/// assignment. Every call therefore ends with UnboundLocalError. The observable effects before it are replicated in
/// order:
/// - `resolve_random_seed(seed)` and `print_time` (stdout; one clock read when no seed resolves);
/// - `np.random.seed(seed)`, including its range error, and seeding of the legacy global generator;
/// - `print_time(get_time_only=True)` (one clock read);
/// - the default `out_file` `basename(sys.argv[0]).replace('.py', '.out')`, and `remove_isfile(out_file)`.
/// The remaining statements before the error (option normalisation, `os.path.isfile` probes) have no effects.
/// `argv0` is `sys.argv[0]`; `clock` supplies `time.time()`.
pub fn kin_rss_elines(out_file: Option<&str>, seed: Option<u64>, argv0: &str, run: &mut crate::rng::RunSeed,
                      rng: &mut LegacyRandomState, clock: &mut dyn FnMut() -> f64) -> Result<(), KinRssElinesError> {
    use crate::pyio::{print_time, remove_isfile};
    let seed = match run.resolve(seed) {
        None => print_time(true, None, false, clock()),
        Some(s) => print_time(true, Some(s as f64), false, f64::NAN),
    };
    if !(0..=u32::MAX as i64).contains(&seed) { return Err(KinRssElinesError::Seed); }
    rng.seed(seed as u32);
    let _time_ini_run = print_time(false, None, true, clock());
    let base = argv0.rsplit('/').next().unwrap_or(argv0);
    let out_file = out_file.map(str::to_string).unwrap_or_else(|| base.replace(".py", ".out"));
    remove_isfile(Path::new(&out_file)).map_err(|e| KinRssElinesError::Io(format!("{e:?}")))?;
    Err(KinRssElinesError::UnboundSigmaVal)
}
