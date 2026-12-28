//! `pyFIT3D.common.gas_tools.kin_cube_elines(spec_file, config_file, w_min, w_max, ...)`: the cube driver around
//! the verified `kin_cube_elines_main`, `load_spec`, `output_emission_lines_spectra` and
//! `output_emission_lines_parameters`.
//!
//! Replicated, in order:
//! - seed resolution, the seed `print_time` line and `np.random.seed`; the run start time;
//! - argument normalisation: memo, vel_fixed and sigma_fixed None -> 2; out_file from argv[0]; prefix from
//!   out_file; `remove_isfile(out_file)`; run_mode outside ['RND', 'LM', 'both'] -> 'RND'; vel_fixed /
//!   sigma_fixed forced to 2 when their map file is missing;
//! - the masks file and its messages;
//! - the 'file[ext]' error-file syntax with the bare-except message;
//! - `load_spec` (wave_axis 3), the wavelength selection (range and masks), `ConfigEmissionModel`;
//! - fewer than two selected wavelengths: the message and empty parameter maps. Otherwise: the masked cube and
//!   error cube, the guide maps (sigma map times `__FWHM_to_sigma__` in the map's float type, then `sigma_val`),
//!   `kin_cube_elines_main` with its own defaults for max_factor, redefine_min, min_factor and oversize_chi, and
//!   the three spectra files;
//! - the parameter maps, the closing TIME line and `# SECONDS = {int}`.
//! Refused (Unsupported): cubes and error cubes that are not float64; velocity and sigma maps that are not float64
//! (float32 scalars keep guide_vel/guide_sigma in float32), except a sigma map replaced by sigma_val; velocity masks
//! that are not float32/float64; maps that are not (ny, nx); integer wavelengths, cubes that are not 3-D, a negative error extension, and plot != 0.

use std::path::Path;

use crate::emission_model::EmissionModels;
use crate::gas_maps::{create_emission_lines_parameters, load_spec, output_emission_lines_parameters, output_emission_lines_spectra};
use crate::kin_elines::{kin_cube_elines_main, GuideMaps, KinCubeOpts};
use crate::pyfits::{get_data_from_fits, Image, Pixels, Wave};
use crate::pyio::{print_time, read_masks_file, remove_isfile, sel_waves, trim_waves};
use crate::rng::{LegacyRandomState, RunSeed};

/// `kin_cube_elines` arguments (Python names; `None` where Python takes None).
#[derive(Clone, Debug)]
pub struct KinCubeElinesArgs {
    pub spec_file: String,
    pub config_file: String,
    pub w_min: f64,
    pub w_max: f64,
    pub out_file: Option<String>,
    pub mask_file: Option<String>,
    pub error_file: Option<String>,
    pub prefix: Option<String>,
    pub run_mode: Option<String>,
    pub memo: Option<bool>,
    pub vel_map_file: Option<String>,
    pub vel_mask_file: Option<String>,
    pub vel_fixed: Option<i64>,
    pub sigma_map_file: Option<String>,
    pub sigma_fixed: Option<i64>,
    pub sigma_val: Option<f64>,
    pub n_mc: i64,
    pub n_loops: i64,
    pub scale_ini: f64,
    pub redefine_max: bool,
    pub plot: i64,
    pub seed: Option<u64>,
    pub verbose: bool,
}

impl KinCubeElinesArgs {
    pub fn new(spec_file: &str, config_file: &str, w_min: f64, w_max: f64) -> Self {
        Self { spec_file: spec_file.into(), config_file: config_file.into(), w_min, w_max, out_file: None, mask_file: None,
               error_file: None, prefix: None, run_mode: Some("RND".into()), memo: Some(false), vel_map_file: None,
               vel_mask_file: None, vel_fixed: Some(2), sigma_map_file: None, sigma_fixed: Some(2), sigma_val: None,
               n_mc: 50, n_loops: 15, scale_ini: 0.15, redefine_max: true, plot: 0, seed: None, verbose: false }
    }
}

fn is_file(p: &Option<String>) -> bool { p.as_ref().is_some_and(|p| Path::new(p).is_file()) }

/// A guide map as float64. `allow_f32`: the reference only tests the value (velocity mask); for the velocity map a
/// float32 scalar would keep `guide_vel`'s range arithmetic in float32 (NumPy 2 promotion), so it is refused.
fn plane_f64(img: Option<Image>, what: &str, n: usize, allow_f32: bool) -> Result<Option<Vec<f64>>, String> {
    let Some(img) = img else { return Ok(None) };
    let v: Vec<f64> = match img.pixels {
        Pixels::F64(v) => v,
        Pixels::F32(v) if allow_f32 => v.into_iter().map(f64::from).collect(),
        _ => return Err(format!("Unsupported: {what} pixel type")),
    };
    if v.len() != n { return Err(format!("Unsupported: {what} shape")); }
    Ok(Some(v))
}

/// `kin_cube_elines(...)`; `argv0` is `sys.argv[0]`, `clock` gives `time.time()`. Errors are text
/// ("Unsupported: ..." for refusals).
pub fn kin_cube_elines(a: &KinCubeElinesArgs, argv0: &str, run: &mut RunSeed, rng: &mut LegacyRandomState,
                       clock: &mut dyn FnMut() -> f64) -> Result<(), String> {
    if a.plot != 0 { return Err("Unsupported: plot".into()); }
    let seed = match run.resolve(a.seed) {
        None => print_time(true, None, false, clock()),
        Some(s) => print_time(true, Some(s as f64), false, f64::NAN),
    };
    if !(0..=u32::MAX as i64).contains(&seed) { return Err("ValueError: Seed must be between 0 and 2**32 - 1".into()); }
    rng.seed(seed as u32);
    let time_ini_run = print_time(false, None, true, clock());
    let memo = a.memo.unwrap_or(false);
    let mut vel_fixed = a.vel_fixed.unwrap_or(2);
    let mut sigma_fixed = a.sigma_fixed.unwrap_or(2);
    let base = argv0.rsplit('/').next().unwrap_or(argv0);
    let out_file = a.out_file.clone().unwrap_or_else(|| base.replace(".py", ".out"));
    let prefix = match &a.prefix {
        Some(p) => p.clone(),
        None => {
            let s: Vec<&str> = out_file.split('.').collect();
            if s.len() > 1 { s[..s.len() - 1].join(".") } else { out_file.clone() }
        }
    };
    remove_isfile(Path::new(&out_file)).map_err(|e| format!("{e:?}"))?;
    let run_mode = match a.run_mode.as_deref() { Some(m) if ["RND", "LM", "both"].contains(&m) => m.to_string(), _ => "RND".into() };
    if !is_file(&a.vel_map_file) { vel_fixed = 2; }
    if !is_file(&a.sigma_map_file) { sigma_fixed = 2; }
    let (masks, n_masks) = read_masks_file(a.mask_file.as_deref().map(Path::new), argv0).map_err(|e| format!("{e:?}"))?;
    if a.verbose { println!("{n_masks} regions to mask"); }
    let mut error_file = a.error_file.clone();
    let mut error_extension = 0usize;
    if let Some(ef) = &a.error_file {
        let tmp: Vec<&str> = ef.split('[').collect();
        if tmp.len() > 1 {
            error_file = Some(tmp[0].to_string());
            let tok = tmp[tmp.len() - 1].split(']').next().unwrap_or("");
            match crate::py_textio::py_int(tok.trim_matches(crate::py_textio::py_isspace)) {
                Ok(v) if v >= 0 => error_extension = v as usize,
                Ok(_) => return Err("Unsupported: negative error extension".into()),
                Err(e) if e.starts_with("Unsupported") => return Err(e),
                Err(_) => println!("kin_cube_elines: error extension not found, using {error_extension}"),
            }
        }
    }
    let (wave, flux, mut header, eflux) = load_spec(Path::new(&a.spec_file), 3, error_file.as_deref().map(Path::new), error_extension)
        .map_err(|e| format!("{e:?}"))?;
    let wave = match wave { Wave::Float(v) => v, Wave::Int(_) => return Err("Unsupported: integer wavelengths".into()) };
    let flux = flux.ok_or("TypeError: 'NoneType' object has no attribute 'shape'")?;
    if flux.shape.len() != 3 { return Err("Unsupported: cube is not 3-D".into()); }
    let (nw_all, ny, nx) = (flux.shape[0], flux.shape[1], flux.shape[2]);
    let plane = ny * nx;
    let sel_range = trim_waves(&wave, Some((a.w_min, a.w_max)));
    let sel_goods = sel_waves(masks.as_ref(), &wave).map_err(|e| format!("{e:?}"))?;
    let sel: Vec<bool> = sel_range.iter().zip(&sel_goods).map(|(a, b)| *a && *b).collect();
    let text = std::fs::read_to_string(&a.config_file).map_err(|e| format!("FileNotFoundError: {e}"))?;
    let cfg = EmissionModels::from_text(&text).map_err(|e| format!("{e:?}"))?;
    let models = if sel.iter().filter(|&&s| s).count() < 2 {
        println!("[kin_cube_elines]: n_wavelength < 2: No avaible spectra to perform the configured analysis.");
        create_emission_lines_parameters(&cfg, &[ny, nx])
    } else {
        let cube = match flux.pixels { Pixels::F64(v) => v, _ => return Err("Unsupported: cube pixel type is not float64".into()) };
        if wave.len() != nw_all { return Err("Unsupported: wavelength/cube length mismatch".into()); }
        let rows: Vec<usize> = (0..nw_all).filter(|&i| sel[i]).collect();
        let take = |v: &[f64]| -> Vec<f64> { rows.iter().flat_map(|&i| v[i * plane..(i + 1) * plane].iter().copied()).collect() };
        let w: Vec<f64> = rows.iter().map(|&i| wave[i]).collect();
        let mut fm = take(&cube);
        let mut em = match eflux {
            None => None,
            Some(e) => match e.pixels {
                Pixels::F64(v) if v.len() == cube.len() => Some(take(&v)),
                _ => return Err("Unsupported: error cube pixel type or shape".into()),
            },
        };
        let nw = w.len();
        let vel = if is_file(&a.vel_map_file) {
            plane_f64(get_data_from_fits(Path::new(a.vel_map_file.as_ref().unwrap()), 0).map_err(|e| format!("{e:?}"))?.0, "velocity map", plane, false)?
        } else { None };
        let vel_mask = if is_file(&a.vel_mask_file) {
            plane_f64(get_data_from_fits(Path::new(a.vel_mask_file.as_ref().unwrap()), 0).map_err(|e| format!("{e:?}"))?.0, "velocity mask", plane, true)?
        } else { None };
        let mut sigma: Option<Vec<f64>> = None;
        if is_file(&a.sigma_map_file) {
            let img = get_data_from_fits(Path::new(a.sigma_map_file.as_ref().unwrap()), 0).map_err(|e| format!("{e:?}"))?.0;
            let c = 1.0 / (2.0 * (2.0 * 2f64.ln()).sqrt());
            sigma = match img.map(|i| i.pixels) {
                None => return Err("TypeError: unsupported operand type(s) for *: 'NoneType' and 'float'".into()),
                Some(Pixels::F64(v)) if v.len() == plane => Some(v.iter().map(|x| x * c).collect()),
                // float32 maps stay float32 through guide_sigma's range arithmetic: refused unless sigma_val replaces them
                Some(Pixels::F32(v)) if v.len() == plane && a.sigma_val.is_some() => Some(v.iter().map(|&x| f64::from(x * c as f32)).collect()),
                _ => return Err("Unsupported: sigma map pixel type or shape".into()),
            };
        }
        if let Some(sv) = a.sigma_val { sigma = Some(vec![sv; plane]); }
        let o = KinCubeOpts { run_mode, vel_fixed: Some(vel_fixed), sigma_fixed: Some(sigma_fixed), memo, n_mc: a.n_mc, n_loops: a.n_loops,
                              scale_ini: a.scale_ini, redefine_max: a.redefine_max, ..KinCubeOpts::default() };
        let maps = GuideMaps { vel: vel.as_deref(), vel_mask: vel_mask.as_deref(), sigma: sigma.as_deref() };
        let (spectra, models) = kin_cube_elines_main(&w, &mut fm, (nw, ny, nx), &cfg, Path::new(&out_file), em.as_deref_mut(), maps, &o, rng)
            .map_err(|e| format!("{e:?}"))?;
        let n = nw * plane;
        let img = |k: usize| Image { shape: vec![nw, ny, nx], pixels: Pixels::F64(spectra[k * n..(k + 1) * n].to_vec()) };
        let (s0, s1, s2) = (img(0), img(1), img(2));
        output_emission_lines_spectra(&w, [&s0, &s1, &s2], Some(&mut header), &prefix, 3, clock).map_err(|e| format!("{e:?}"))?;
        models
    };
    output_emission_lines_parameters(&prefix, &cfg, &models, clock).map_err(|e| format!("{e:?}"))?;
    let time_end = print_time(false, None, false, clock());
    println!("# SECONDS = {}", time_end - time_ini_run);
    Ok(())
}
