//! pyFIT3D `modelling/stellar.py::StPopSynt` (age/metallicity SSP libraries), ported method by method.
//! This is distinct from the lvmdap `StellarSynthesis` RSP port in `synthesis.rs`, which overrides these methods.

use crate::synthesis::{center, feq};

/// `print_verbose(text, verbose=v)` with level 1: `True` always prints; an int prints when `v >= 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verbose { True, Int(i64) }

impl Verbose {
    pub fn on(self) -> bool { match self { Verbose::True => true, Verbose::Int(v) => v >= 1 } }
}

/// The instance fields `output_coeffs_MC_to_screen` reads.
pub struct CoeffsMcView<'a> {
    pub n_models: usize,
    pub age_models: &'a [f64],
    pub metallicity_models: &'a [f64],
    pub mass_to_light: &'a [f64],
    /// `self.coeffs_ssp_MC`; `None` models a missing/None attribute value (TypeError -> C = 0).
    pub coeffs_ssp_mc: Option<&'a [f64]>,
    pub coeffs_norm: &'a [f64],
    pub min_coeffs_norm: &'a [f64],
    pub coeffs_ssp_mc_rms: &'a [f64],
    pub coeffs_input_mc: &'a [f64],
    pub coeffs_input_mc_rms: &'a [f64],
    pub best_av: f64,
    pub verbose: Verbose,
}

/// Text printed by `StPopSynt.output_coeffs_MC_to_screen()`.
/// - The three header lines always print; the rows and the closing border go through `print_verbose`.
/// - Rows with C = coeffs_ssp_MC[i] < 1e-5 (C = 0 when NaN, out of range or None) are skipped.
pub fn output_coeffs_mc_to_screen_text(v: &CoeffsMcView) -> String {
    let cols = ["ID", "AGE", "MET", "COEFF", "Min.Coeff", "log(M/L)", "AV", "N.Coeff", "Err.Coeff"];
    let w = [4usize, 7, 6, 6, 9, 8, 4, 7, 9];
    let title = format!("|{}|", cols.iter().zip(&w).map(|(c, w)| format!(" {} ", center(c, *w))).collect::<Vec<_>>().join("|"));
    let border = "-".repeat(title.chars().count());
    let mut out = format!("{border}\n{title}\n{border}\n");
    for i in 0..v.n_models {
        let mut c = v.coeffs_ssp_mc.and_then(|a| a.get(i).copied()).unwrap_or(0.0);
        if c.is_nan() { c = 0.0; }
        if c < 1e-5 { continue; }
        if v.verbose.on() {
            out += &format!("| {:04} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {}\n", i,
                            feq(v.age_models[i], 7, 4), feq(v.metallicity_models[i], 6, 4), feq(v.coeffs_norm[i], 6, 4),
                            feq(v.min_coeffs_norm[i], 9, 4), feq(v.mass_to_light[i].log10(), 8, 4), feq(v.best_av, 4, 2),
                            feq(c, 7, 4), feq(v.coeffs_ssp_mc_rms[i], 9, 4), feq(v.coeffs_input_mc[i], 6, 4),
                            feq(v.coeffs_input_mc_rms[i], 6, 4));
        }
    }
    if v.verbose.on() { out += &format!("{border}\n"); }
    out
}

fn append(path: &std::path::Path, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().append(true).create(true).open(path)?;
    f.write_all(text.as_bytes())
}

/// `StPopSynt.output_coeffs_MC(filename, write_header)`, for a file name.
/// - The file is opened in append mode first, so it is created if missing.
/// - With `write_header=True` (the default) the reference then calls `print_verbose(..., file=f)`. The
///   pyFIT3D `io.print_verbose` has no `file` parameter, so this raises
///   `TypeError: print_verbose() got an unexpected keyword argument 'file'` and nothing is written; this is replicated.
/// - Otherwise one tab-separated row per model is appended, with no 1e-5 cut.
pub fn output_coeffs_mc(v: &CoeffsMcView, filename: &std::path::Path, write_header: bool) -> Result<(), String> {
    std::fs::OpenOptions::new().append(true).create(true).open(filename).map_err(|e| format!("OSError: {e}"))?;
    if write_header {
        return Err("TypeError: print_verbose() got an unexpected keyword argument 'file'".into());
    }
    let mut out = String::new();
    for i in 0..v.n_models {
        let mut c = v.coeffs_ssp_mc.and_then(|a| a.get(i).copied()).unwrap_or(0.0);
        if c.is_nan() { c = 0.0; }
        out += &format!("{:04}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", i, feq(v.age_models[i], 7, 4), feq(v.metallicity_models[i], 6, 4),
                        feq(v.coeffs_norm[i], 6, 4), feq(v.min_coeffs_norm[i], 9, 4), feq(v.mass_to_light[i].log10(), 8, 4),
                        feq(v.best_av, 4, 2), feq(c, 7, 4), feq(v.coeffs_ssp_mc_rms[i], 9, 4));
    }
    append(filename, &out).map_err(|e| format!("OSError: {e}"))
}

/// Text appended by `StPopSynt._print_header(filename)`. The SSP file names and `ssp.wavenorm` are passed as their
/// Python `str()` forms.
pub fn print_header_text(filename_ssp: &str, filename_nl_fit: &str, wavenorm: &str) -> String {
    let cols = ["MIN_CHISQ", "LW Age (Gyr)", "LW Age error", "LW metallicity", "LW metallicity error", "Av", "AV error", "redshift",
                "redshift error", "velocity dispersion sigma, in AA", "velocity dispersion error", "median_FLUX", "redshift_ssp",
                "med_flux", "StdDev_residual", "MW Age (Gyr)", "MW Age error", "MW metallicity", "MW metallicity error",
                "Systemic Velocity km/s ", "Log10 Average Mass-to-Light Ratio", "Log10 Mass"];
    let mut s: String = cols.iter().enumerate().map(|(i, c)| format!("# ({}) {c}\n", i + 1)).collect();
    s += &format!("# SSP_SFH {filename_ssp} \n# SSP_KIN {filename_nl_fit} \n# WAVE_NORM {wavenorm} AA\n");
    s
}

/// `StPopSynt._print_header(filename)` for a file name (append mode).
pub fn print_header(filename: &std::path::Path, filename_ssp: &str, filename_nl_fit: &str, wavenorm: &str) -> Result<(), String> {
    append(filename, &print_header_text(filename_ssp, filename_nl_fit, wavenorm)).map_err(|e| format!("OSError: {e}"))
}

use crate::gas_output::PyNum;

/// Python `format(x, '.{p}')` for a float (no presentation type): like 'g', but a fixed-point result keeps at
/// least one digit after the decimal point.
pub fn py_format_none(x: f64, p: usize) -> String {
    let s = crate::npcompat::py_format_g(x, p);
    if x.is_finite() && !s.contains('e') && !s.contains('.') { format!("{s}.0") } else { s }
}

fn num_f(v: PyNum) -> f64 { match v { PyNum::Int(i) => i as f64, PyNum::Float(x) => x } }
/// f-string `{v}` (`format(v, '')` = `str(v)`) for a Python int/float or NumPy scalar.
fn num_s(v: PyNum) -> String { match v { PyNum::Int(i) => i.to_string(), PyNum::Float(x) => crate::npcompat::py_repr_f64(x) } }
fn fw(v: PyNum, w: usize, p: usize) -> String { format!("{:>w$}", crate::npcompat::py_format_f(num_f(v), p)) }

/// The attributes `output_to_screen` and `output` read (after `resume_results`).
pub struct ResultsView {
    /// `self.output_results` (22 entries).
    pub output_results: Vec<PyNum>,
    pub rms: PyNum, pub med_flux: PyNum,
    pub best_redshift: PyNum, pub e_redshift: PyNum, pub best_sigma: PyNum, pub e_sigma: PyNum,
    pub av_min: PyNum, pub e_av_min: PyNum,
    pub age_min: PyNum, pub e_age_min: PyNum, pub met_min: PyNum, pub e_met_min: PyNum,
    pub age_min_mass: PyNum, pub e_age_min_mass: PyNum, pub met_min_mass: PyNum, pub e_met_min_mass: PyNum,
    pub systemic_velocity: PyNum,
    pub sigma_inst_is_none: bool,
}

/// Text printed by `StPopSynt.output_to_screen()` with `plot` off (the plot branch is GUI and not ported).
pub fn output_to_screen_text(r: &ResultsView) -> Result<String, String> {
    let chi = r.output_results[0];
    let lml = r.output_results[r.output_results.len() - 2];
    let msg_ini = format!("| Chi^2 = {} RMS = {} median(no gas flux) = {}", fw(chi, 6, 4), fw(r.rms, 6, 4), fw(r.med_flux, 6, 4));
    let n = msg_ini.chars().count();
    let mut nl = "|---[ Non-linear analysis properties ]".to_string();
    nl += &("-".repeat(n.saturating_sub(nl.chars().count())) + "\n");
    nl += &format!("|     REDSHIFT = {} +/- {}\n", fw(r.best_redshift, 6, 4), fw(r.e_redshift, 0, 4));
    nl += &format!("|     SIGMA = {} +/- {} ", fw(r.best_sigma, 8, 4), fw(r.e_sigma, 0, 4));
    nl += if r.sigma_inst_is_none { "A\n" } else { "km/s\n" };
    let av = match r.av_min {
        PyNum::Int(_) => return Err("ValueError: Precision not allowed in integer format specifier".into()),
        PyNum::Float(x) => format!("{:>6}", py_format_none(x, 4)),
    };
    nl += &format!("|     AV = {av} +/- {}", fw(r.e_av_min, 0, 4));
    let mut ssp = "|---[ Resolved properties ]".to_string();
    ssp += &("-".repeat(n.saturating_sub(ssp.chars().count())) + "\n");
    ssp += &format!("|     <AGE>_L = {} +/- {} Gyr\n", fw(r.age_min, 6, 4), fw(r.e_age_min, 0, 4));
    ssp += &format!("|     <MET>_L = {} +/- {} Z/H\n", fw(r.met_min, 6, 4), fw(r.e_met_min, 0, 4));
    ssp += &format!("|     <AGE>_M = {} +/- {} Gyr\n", fw(r.age_min_mass, 6, 4), fw(r.e_age_min_mass, 0, 4));
    ssp += &format!("|     <MET>_M = {} +/- {} Z/H\n", fw(r.met_min_mass, 6, 4), fw(r.e_met_min_mass, 0, 4));
    ssp += &format!("|     log(M/L) = {}", fw(lml, 6, 4));
    let bar = "=".repeat(n);
    Ok(format!("\n{bar}\n{msg_ini}\n{bar}\n{nl}\n{ssp}\n{bar}\n\n"))
}

/// The CSV line `StPopSynt.output(filename)` appends.
pub fn output_line(r: &ResultsView) -> String {
    let o = &r.output_results;
    let f = [o[0], r.age_min, r.e_age_min, r.met_min, r.e_met_min, r.av_min, r.e_av_min, r.best_redshift, r.e_redshift,
             r.best_sigma, r.e_sigma, o[11], r.best_redshift, r.med_flux, r.rms, r.age_min_mass, r.e_age_min_mass,
             r.met_min_mass, r.e_met_min_mass, r.systemic_velocity, o[o.len() - 2], o[o.len() - 1]];
    f.iter().map(|v| num_s(*v)).collect::<Vec<_>>().join(",") + "\n"
}

/// `StPopSynt.output(filename, write_header, block_plot)` for a file name. The header goes first when the file does
/// not exist (`write_header` is only used for open streams), then the result line is appended.
pub fn output(r: &ResultsView, filename: &std::path::Path, filename_ssp: &str, filename_nl_fit: &str, wavenorm: &str) -> Result<(), String> {
    if !filename.exists() { print_header(filename, filename_ssp, filename_nl_fit, wavenorm)?; }
    append(filename, &output_line(r)).map_err(|e| format!("OSError: {e}"))
}

/// `StPopSynt.output_coeffs_MC_return_test()`: rows of 9 floats [i, age, met, coeffs_norm, min_coeffs_norm,
/// log10(M/L), best_AV, C, coeffs_ssp_MC_rms]. They are stacked with `np.vstack`, so a single model returns the
/// 1-D row (`shape` [9]); no models raise UnboundLocalError.
pub fn output_coeffs_mc_return_test(v: &CoeffsMcView) -> Result<(Vec<f64>, Vec<usize>), String> {
    if v.n_models == 0 {
        return Err("UnboundLocalError: cannot access local variable 'a_tbl' where it is not associated with a value".into());
    }
    let mut out = Vec::with_capacity(9 * v.n_models);
    for i in 0..v.n_models {
        let mut c = v.coeffs_ssp_mc.and_then(|a| a.get(i).copied()).unwrap_or(0.0);
        if c.is_nan() { c = 0.0; }
        out.extend_from_slice(&[i as f64, v.age_models[i], v.metallicity_models[i], v.coeffs_norm[i], v.min_coeffs_norm[i],
                                v.mass_to_light[i].log10(), v.best_av, c, v.coeffs_ssp_mc_rms[i]]);
    }
    let shape = if v.n_models == 1 { vec![9] } else { vec![v.n_models, 9] };
    Ok((out, shape))
}

/// `StPopSynt.output_fits(filename)`.
/// - Writes `np.array(self.output_spectra_list)` (float64) with `array_to_fits(overwrite=True)`.
/// - Then `write_img_header` adds CRPIX1=1, CRVAL1 / CDELT1 from `raw_wave` (np.float64), NAME0..NAME5 and
///   COMMENT "OUTPUT <basename(argv[0])> FITS".
/// - `now1` and `now2` are the `time.time()` values of the two `array_to_fits` calls.
#[allow(clippy::too_many_arguments)]
pub fn output_fits(filename: &std::path::Path, spectra: &[Vec<f64>], raw_wave: &[f64], argv0: &str, version: &str, now1: f64, now2: f64)
                   -> Result<(), String> {
    use crate::pyfits::{array_to_fits, write_img_header, HeaderArg, Image, Pixels, Value};
    let n = spectra.first().map(|s| s.len()).unwrap_or(0);
    if spectra.iter().any(|s| s.len() != n) {
        return Err("Unsupported: ragged output_spectra_list (NumPy object/inhomogeneous array)".into());
    }
    let img = Image { shape: vec![spectra.len(), n], pixels: Pixels::F64(spectra.concat()) };
    array_to_fits(filename, &img, false, HeaderArg::None, true, true, version, now1).map_err(|e| format!("{e:?}"))?;
    if raw_wave.is_empty() { return Err("IndexError: index 0 is out of bounds for axis 0 with size 0".into()); }
    if raw_wave.len() < 2 { return Err("IndexError: index 1 is out of bounds for axis 0 with size 1".into()); }
    let base = argv0.rsplit('/').next().unwrap_or(argv0);
    let keys = ["CRPIX1", "CRVAL1", "CDELT1", "NAME0", "NAME1", "NAME2", "NAME3", "NAME4", "NAME5", "COMMENT"];
    let s = |t: &str| Some(Value::Str(t.into()));
    let vals = vec![Some(Value::Int(1)), Some(Value::NpFloat(raw_wave[0])), Some(Value::NpFloat(raw_wave[1] - raw_wave[0])),
                    s("org_spec"), s("model_spec"), s("mod_joint_spec"), s("gas_spec"), s("res_joint_spec"), s("no_gas_spec"),
                    Some(Value::Str(format!("OUTPUT {base} FITS")))];
    write_img_header(filename, &keys, &vals, &[], None, version, now2).map_err(|e| format!("{e:?}"))
}

/// `StPopSynt.output_single_ssp(filename)`: removes an existing file, then writes the header and one row per
/// `self.output_table` entry [ID, AGE, MET, MEAN(CHISQ), MEDIAN(CHISQ)]. ID uses `{:=04d}`, so a float ID raises
/// the reference ValueError after the header line has been written.
pub fn output_single_ssp(filename: &std::path::Path, table: &[(PyNum, [f64; 4])]) -> Result<(), String> {
    if filename.is_file() { std::fs::remove_file(filename).map_err(|e| format!("OSError: {e}"))?; }
    let mut out = "#ID\tAGE\tMET\tMEAN(CHISQ)\tMEDIAN(CHISQ)\n".to_string();
    let mut err = None;
    for (id, r) in table {
        let PyNum::Int(i) = id else { err = Some("ValueError: Unknown format code 'd' for object of type 'float'".to_string()); break; };
        let ids = if *i < 0 { format!("-{:03}", -i) } else { format!("{i:04}") };
        out += &format!("{ids}\t{}\t{}\t{}\t{}\n", feq(r[0], 7, 4), feq(r[1], 6, 4), feq(r[2], 6, 4), feq(r[3], 6, 4));
    }
    append(filename, &out).map_err(|e| format!("OSError: {e}"))?;
    match err { Some(e) => Err(e), None => Ok(()) }
}

/// `StPopSynt.output_gas_emission_return()`.
/// - With `fit_gas`, it loops over the systems in order.
/// - A fitted system (`EL` not None) raises `NameError: name 'filename' is not defined`, because the reference
///   uses names it never defines.
/// - An unfitted system prints the 'No emission line system fitted' message through `print_verbose`.
/// - `el_fitted[i]` tells whether system i has an EL. Returns the printed text.
pub fn output_gas_emission_return(fit_gas: bool, el_fitted: &[bool], verbose: Verbose) -> Result<String, (String, String)> {
    let mut out = String::new();
    if fit_gas {
        for &f in el_fitted {
            if f { return Err(("NameError: name 'filename' is not defined".into(), out)); }
            if verbose.on() { out += "No emission line system fitted for this configuration.\n"; }
        }
    }
    Ok(out)
}

/// One `(system['EL'], elcf)` pair of `StPopSynt.output_gas_emission`.
pub enum GasSystem<'a> {
    Rnd(&'a mut crate::emission_rnd_fit::EmissionLinesRnd),
    Lm(&'a mut crate::emission_lm::EmissionLinesLm),
    /// `EL is None`: the system configuration `elcf`.
    Unfitted(&'a crate::emission_model::EmissionModels),
}

/// `StPopSynt.output_gas_emission(filename, spec_id, append)`. With `fit_gas`, each system in order:
/// - a fitted EL calls `EL.output(filename_output=filename, spec_id=spec_id, append_output=append)`;
/// - otherwise `output_config_final_fit(elcf, filename, chi_sq=nan, parameters=zeros_like(guess),
///   e_parameters=zeros_like(guess), spec_id, append_output=append)` is written.
pub fn output_gas_emission(fit_gas: bool, systems: &mut [GasSystem], filename: &std::path::Path,
                           spec_id: Option<crate::gas_output::SpecId>, append: bool) -> Result<(), crate::gas_output::OutputError> {
    if !fit_gas { return Ok(()); }
    for s in systems.iter_mut() {
        match s {
            GasSystem::Rnd(el) => el.output(filename, None, None, append, spec_id)?,
            GasSystem::Lm(el) => el.output(filename, None, None, append, spec_id)?,
            GasSystem::Unfitted(cf) => {
                let zeros: Vec<Vec<f64>> = cf.guess.iter().map(|g| vec![0.0; g.len()]).collect();
                crate::gas_output::output_config_final_fit(cf, filename, f64::NAN, Some(&zeros), Some(&zeros), append, spec_id)?;
            }
        }
    }
    Ok(())
}

/// `StPopSynt.output_fits_hdu(gas_model_NP, gas_model_PM)`.
/// - `self.output_spectra_list` gets the six base spectra, plus `gas_model_NP` and/or `raw_model_elines` per the
///   flags (exact `== True` / `== False` tests, so non-bool flags are not modelled).
/// - Returns the `array_to_hdu('output_spectra', table)` HDUList after `hdu[0].header.update(h)`, as the bytes of
///   its `writeto`, and the new spectra list.
/// - `h` holds CRPIX1, CRVAL1, CDELT1, NAME0..NAME7 and COMMENT.
#[allow(clippy::too_many_arguments)]
pub fn output_fits_hdu(base: &[Vec<f64>; 6], gas_model_np: Option<&[f64]>, raw_model_elines: Option<&[f64]>, flag_np: bool, flag_pm: bool,
                       raw_wave: &[f64], argv0: &str, version: &str, now: f64) -> Result<(Vec<u8>, Vec<Vec<f64>>), String> {
    use crate::pyfits::{array_to_hdu_updated, HeaderArg, Image, Pixels, Value};
    let mut list: Vec<Vec<f64>> = base.to_vec();
    let key = |k: &str| format!("KeyError: '{k}'");
    if flag_np { list.push(gas_model_np.ok_or_else(|| key("gas_model_NP"))?.to_vec()); }
    if flag_pm { list.push(raw_model_elines.ok_or_else(|| key("raw_model_elines"))?.to_vec()); }
    let n = list[0].len();
    if list.iter().any(|s| s.len() != n) {
        return Err("Unsupported: ragged output_spectra_list (NumPy inhomogeneous array)".into());
    }
    let img = Image { shape: vec![list.len(), n], pixels: Pixels::F64(list.concat()) };
    if raw_wave.is_empty() { return Err("IndexError: index 0 is out of bounds for axis 0 with size 0".into()); }
    if raw_wave.len() < 2 { return Err("IndexError: index 1 is out of bounds for axis 0 with size 1".into()); }
    let base_name = argv0.rsplit('/').next().unwrap_or(argv0);
    let s = |t: &str| Value::Str(t.into());
    let upd: Vec<(&str, Value)> = vec![("CRPIX1", Value::Int(1)), ("CRVAL1", Value::NpFloat(raw_wave[0])),
        ("CDELT1", Value::NpFloat(raw_wave[1] - raw_wave[0])), ("NAME0", s("org_spec")), ("NAME1", s("model_spec")),
        ("NAME2", s("mod_joint_spec")), ("NAME3", s("gas_spec")), ("NAME4", s("res_joint_spec")), ("NAME5", s("no_gas_spec")),
        ("NAME6", s("gas_model_NP")), ("NAME7", s("gas_model_PM")), ("COMMENT", Value::Str(format!("OUTPUT {base_name} FITS")))];
    let bytes = array_to_hdu_updated(&s("output_spectra"), &img, false, HeaderArg::None, true, version, now, &upd)
        .map_err(|e| format!("{e:?}"))?;
    Ok((bytes, list))
}

/// Attributes set by pyFIT3D `StPopSynt._MC_averages()`.
#[derive(Clone, Debug, PartialEq)]
pub struct McAverages {
    pub final_av: Vec<f64>,
    pub mass_to_light: PyNum,
    pub age_min: PyNum, pub met_min: PyNum, pub av_min: f64,
    pub age_min_mass: f64, pub met_min_mass: f64, pub av_min_mass: f64,
    pub e_age_min: f64, pub e_met_min: f64, pub e_av_min: f64,
    pub e_age_min_mass: f64, pub e_met_min_mass: f64, pub e_av_min_mass: f64,
}

/// `StPopSynt._MC_averages()`, using `ssp = self.models` (the age/metallicity library).
/// - norm = `_coeffs.sum()` (pairwise); `_sigma_norm` = sigma*cn/c where c > 0, else 0.
/// - Averages use NumPy dots (`0.+ddot`).
/// - `get_tZ_from_coeffs` returns int zeros for all-zero coefficients, so `10**0` stays an int 1.
/// - M/L == 0 becomes the int 1.
pub fn mc_averages(ssp: &crate::fit3d_ssp::Fit3dSspModels, coeffs: &[f64], sigma: &[f64], best_av: f64) -> McAverages {
    use crate::npcompat::np_sum;
    use crate::redshift::np_scalar_pow;
    use crate::ssp::np_dot_vec;
    let norm = np_sum(coeffs);
    let cn: Vec<f64> = coeffs.iter().map(|x| x / norm).collect();
    let sn: Vec<f64> = (0..coeffs.len()).map(|i| if coeffs[i] > 0.0 { sigma[i] * cn[i] / coeffs[i] } else { 0.0 }).collect();
    let fav = vec![best_av; coeffs.len()];
    let ml_av: Vec<f64> = ssp.mass_to_light.iter().zip(&fav).map(|(a, b)| a * b).collect();
    let l_av = np_dot_vec(coeffs, &fav);
    let l_av_m = np_dot_vec(&cn, &ml_av);
    let e_l_av = np_dot_vec(sigma, &fav);
    let _e_l_av_m = np_dot_vec(&sn, &ml_av);
    let tz = |c: &[f64]| ssp.get_tz_from_coeffs(c, true);
    let (lt, et) = (tz(coeffs), tz(sigma));
    let ml0 = np_dot_vec(&ssp.mass_to_light, &cn);
    let pw = |v: Option<f64>| match v { None => PyNum::Int(1), Some(x) => PyNum::Float(np_scalar_pow(10.0, x)) };
    let age_min = pw(lt.map(|t| t[0]));
    let met_min = pw(lt.map(|t| t[1]));
    let (ml, ml_n) = if ml0 == 0.0 { (1.0, PyNum::Int(1)) } else { (ml0, PyNum::Float(ml0)) };
    let (l_am, l_mm) = lt.map_or((0.0, 0.0), |t| (t[2], t[3]));
    let age_min_mass = np_scalar_pow(10.0, l_am / ml);
    let met_min_mass = np_scalar_pow(10.0, l_mm / ml);
    let av_min_mass = l_av_m / ml;
    let (e_la, e_lm) = et.map_or((0.0, 0.0), |t| (t[0], t[1]));
    let f = |v: PyNum| match v { PyNum::Int(i) => i as f64, PyNum::Float(x) => x };
    McAverages {
        final_av: fav, mass_to_light: ml_n, age_min, met_min, av_min: l_av, age_min_mass, met_min_mass, av_min_mass,
        e_age_min: (0.43 * e_la * f(age_min)).abs(), e_met_min: (0.43 * e_lm * f(met_min)).abs(), e_av_min: (0.43 * e_l_av * l_av).abs(),
        e_age_min_mass: (0.43 * e_la * age_min_mass).abs(), e_met_min_mass: (0.43 * e_lm * met_min_mass).abs(),
        e_av_min_mass: (0.43 * e_l_av * av_min_mass).abs(),
    }
}

/// The `self.spectra` entries `correct_elines_mask` reads and writes.
#[derive(Clone, Debug, PartialEq)]
pub struct ElinesMaskSpectra {
    pub raw_wave: Vec<f64>, pub raw_flux: Vec<f64>,
    pub sel_wl_masks: Vec<bool>, pub sel_wl_range: Vec<bool>, pub sel_nl_wl_range: Vec<bool>,
    pub sel_wl_emasks: Option<Vec<bool>>, pub sel_nl_wl: Option<Vec<bool>>, pub sel_av: Option<Vec<bool>>,
}

/// State touched by `StPopSynt.correct_elines_mask`.
#[derive(Clone, Debug, PartialEq)]
pub struct ElinesMaskState {
    pub has_elines_mask_file: bool,
    pub e_w: Vec<f64>,
    pub sigma_inst: Option<f64>,
    pub masks: Option<Vec<[f64; 2]>>,
    pub nl_wl_range: Option<(f64, f64)>,
    pub spectra: Option<ElinesMaskSpectra>,
    pub e_masks: Option<Vec<[f64; 2]>>,
    pub comp_masks: Option<Vec<[f64; 2]>>,
    pub verbose: Verbose, pub full_verbose: Verbose,
}

/// `np.sort(a, axis=0)` on an (n, 2) array: each column sorted ascending, NaN last.
fn sort_columns(a: &mut [[f64; 2]]) {
    for j in 0..2 {
        let mut col: Vec<f64> = a.iter().map(|r| r[j]).collect();
        col.sort_by(|x, y| match (x.is_nan(), y.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal, (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less, _ => x.partial_cmp(y).unwrap(),
        });
        for (r, v) in a.iter_mut().zip(col) { r[j] = v; }
    }
}

/// `StPopSynt.correct_elines_mask(redshift, window_size=None, update_nl_range=False)`.
/// - Without an elines mask file it only prints the 'no mask elines file' message. Otherwise:
///   - e_masks = e_w*(1+z) -/+ window, where window = window_size (default `__mask_elines_window__` = 4), times
///     sigma_inst when set;
///   - comp_masks = column-sorted (masks ++ e_masks);
///   - with spectra, it recomputes sel_wl_emasks, sel_nl_wl and sel_AV, rescaling nl_wl_range by (1+z) first when
///     `update_nl_range`.
/// - Returns the printed text.
pub fn correct_elines_mask(st: &mut ElinesMaskState, redshift: f64, window_size: Option<f64>, update_nl_range: bool) -> Result<String, String> {
    let mut out = String::new();
    if !st.has_elines_mask_file {
        if st.verbose.on() { out += "[correct_elines_mask]: no mask elines file\n"; }
        return Ok(out);
    }
    if st.full_verbose.on() { out += &format!("[correct_elines_mask]: input redshift: {}\n", crate::npcompat::py_format_f(redshift, 8)); }
    let z_fact = 1.0 + redshift;
    let mut window = window_size.unwrap_or(4.0);
    if let Some(s) = st.sigma_inst { window *= s; }
    let e_masks: Vec<[f64; 2]> = st.e_w.iter().map(|w| [w * z_fact - window, w * z_fact + window]).collect();
    if let Some(m) = &st.masks {
        let mut c: Vec<[f64; 2]> = m.iter().chain(&e_masks).copied().collect();
        sort_columns(&mut c);
        st.comp_masks = Some(c);
    }
    if let Some(s) = st.spectra.as_mut() {
        let mut sel_nl = s.sel_nl_wl_range.clone();
        if update_nl_range {
            let (a, b) = st.nl_wl_range.ok_or("TypeError: 'NoneType' object is not subscriptable")?;
            st.nl_wl_range = Some((a * z_fact, b * z_fact));
            sel_nl = crate::pyio::trim_waves(&s.raw_wave, st.nl_wl_range);
        }
        let rows: Vec<Vec<f64>> = e_masks.iter().map(|r| r.to_vec()).collect();
        let em = if rows.is_empty() { vec![true; s.raw_wave.len()] } else {
            crate::pyio::sel_waves(Some(&crate::pyio::Table::Rows(rows)), &s.raw_wave).map_err(|e| format!("{e:?}"))?
        };
        let n = s.raw_wave.len();
        s.sel_nl_wl = Some((0..n).map(|i| s.raw_flux[i] > 0.0 && s.sel_wl_masks[i] && sel_nl[i] && em[i]).collect());
        s.sel_av = Some((0..n).map(|i| s.raw_flux[i] > 0.0 && s.sel_wl_range[i] && s.sel_wl_masks[i] && em[i]).collect());
        s.sel_wl_emasks = Some(em);
    }
    st.e_masks = Some(e_masks);
    Ok(out)
}

/// The SSPModels library as the `StellarModels` the shared StPopSynt methods use. Header, flux rows (dtype kept),
/// wavelength, WAVENORM and M/L come from `SSPModels`. The RSP parameter columns are not attributes of SSPModels
/// and are left empty; the pyFIT3D code paths never read them.
pub fn stellar_models_from_ssp(m: &crate::fit3d_ssp::Fit3dSspModels) -> crate::ssp::StellarModels {
    crate::ssp::StellarModels {
        header: m.header.clone(), flux_models: m.flux_models.clone(), n_wave: m.n_wave, n_models: m.n_models,
        wavenorm: m.normalization_wavelength.clone(), wavelength: m.wavelength.clone(),
        teff_models: vec![], logg_models: vec![], meta_models: vec![], alph_models: vec![],
        mass_to_light: m.mass_to_light.clone(), mass_to_light_f32: false,
        flux_models_obsframe: vec![], msk_wavelength_obsframe: vec![], flux_models_obsframe_dust: vec![],
    }
}
