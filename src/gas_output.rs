//! Emission-line text outputs from `pyFIT3D/modelling/gas.py` and `pyFIT3D/common/gas_tools.py`:
//! `output_config_final_fit`, `ConfigEmissionModel.print`, `io.output_spectra` (np.savetxt with
//! `['%d'] + n*['%.18g']`) and `EmissionLinesRND/LM.output`.
use std::fmt::Write as _;
use std::io::Write;

use crate::emission_model::EmissionModels;
use crate::npcompat::{py_format_f, py_format_g, py_repr_f64};

#[derive(Debug)]
pub enum OutputError {
    Io(std::io::Error),
    /// IndexError (a model with more parameters than the first one).
    Index,
    /// np.savetxt ValueError ("fmt has wrong number of % formats") for an empty table.
    Value,
}

impl From<std::io::Error> for OutputError { fn from(e: std::io::Error) -> Self { OutputError::Io(e) } }

#[derive(Clone, Copy, Debug)]
pub enum SpecId { One(i64), Two(i64, i64) }

/// Text written by `output_config_final_fit(config, f, chi_sq, parameters, e_parameters, spec_id=...)`.
pub fn output_config_final_fit_text(
    config: &EmissionModels, chi_sq: f64, parameters: Option<&[Vec<f64>]>,
    e_parameters: Option<&[Vec<f64>]>, spec_id: Option<SpecId>,
) -> Result<String, OutputError> {
    let pars = parameters.unwrap_or(&config.guess);
    let zeros: Vec<Vec<f64>>;
    let epars = match e_parameters {
        Some(e) => e,
        None => { zeros = config.guess.iter().map(|g| vec![0.0; g.len()]).collect(); &zeros }
    };
    let n_models = config.types.len();
    let n_pars0 = pars.first().ok_or(OutputError::Index)?.len();
    let mut out = String::new();
    match spec_id {
        Some(SpecId::Two(ix, iy)) => writeln!(out, "#ID {ix},{iy}").unwrap(),
        Some(SpecId::One(ix)) => writeln!(out, "#ID {ix}").unwrap(),
        None => {}
    }
    writeln!(out, "{n_models} {}", py_repr_f64(chi_sq)).unwrap();
    for i_m in 0..n_models {
        out.push_str(&config.types[i_m]);
        out.push(' ');
        let row = pars.get(i_m).ok_or(OutputError::Index)?;
        let erow = epars.get(i_m).ok_or(OutputError::Index)?;
        for i_p in 0..row.len() {
            let e = *erow.get(i_p).ok_or(OutputError::Index)?;
            out.push_str(&py_format_f(row[i_p], 4));
            out.push(' ');
            out.push_str(&py_format_f(e, 4));
            if i_p >= n_pars0 { return Err(OutputError::Index); }
            out.push(if i_p + 1 == n_pars0 { '\n' } else { ' ' });
        }
    }
    Ok(out)
}

/// `output_config_final_fit(...)` writing to a filename (`append_output` selects mode 'a' or 'w').
pub fn output_config_final_fit(
    config: &EmissionModels, filename: &std::path::Path, chi_sq: f64, parameters: Option<&[Vec<f64>]>,
    e_parameters: Option<&[Vec<f64>]>, append_output: bool, spec_id: Option<SpecId>,
) -> Result<(), OutputError> {
    let text = output_config_final_fit_text(config, chi_sq, parameters, e_parameters, spec_id);
    let mut f = std::fs::OpenOptions::new().create(true).write(true).append(append_output)
        .truncate(!append_output).open(filename)?;
    // Python opens the file before formatting; a formatting IndexError leaves the partial text
    // written so far, which the caller never observes in production (all rows have 9 parameters).
    f.write_all(text?.as_bytes())?;
    Ok(())
}

/// Text of `ConfigEmissionModel.print(list_parameters)`.
pub fn config_print_text(config: &EmissionModels, list_parameters: Option<&[Vec<f64>]>) -> String {
    let pars = list_parameters.unwrap_or(&config.guess);
    let mut out = format!("0 {} {} {}\n", config.types.len(), py_repr_f64(config.chi_goal), py_repr_f64(config.chi_step));
    for i in 0..config.types.len() {
        out.push_str(&config.types[i]);
        out.push('\n');
        for j in 0..config.guess[i].len() {
            writeln!(out, "{:>7} {} {} {} {}", py_format_f(pars[i][j], 4), config.to_fit[i][j] as i32,
                     py_format_g(config.lower[i][j], 4), py_format_g(config.upper[i][j], 4), config.links[i][j]).unwrap();
        }
    }
    out
}

/// `ConfigEmissionModel.print(list_parameters, filename, verbose=1)`: prints `OUT_CONFIG=<name>` to
/// stdout, then writes the configuration to `filename` (or stdout, named `<stdout>`).
pub fn config_print(config: &EmissionModels, list_parameters: Option<&[Vec<f64>]>,
                    filename: Option<&std::path::Path>, verbose: i64) -> Result<(), OutputError> {
    let text = config_print_text(config, list_parameters);
    match filename {
        None => {
            let mut so = std::io::stdout().lock();
            if verbose >= 1 { writeln!(so, "OUT_CONFIG=<stdout>")?; }
            so.write_all(text.as_bytes())?;
        }
        Some(p) => {
            let mut f = std::fs::File::create(p)?;
            if verbose >= 1 { println!("OUT_CONFIG={}", p.display()); }
            f.write_all(text.as_bytes())?;
        }
    }
    Ok(())
}

/// Text of `io.output_spectra(w, v, filename)`.
pub fn output_spectra_text(w: &[f64], v: &[&[f64]]) -> Result<String, OutputError> {
    let n = v.iter().fold(w.len(), |n, c| n.min(c.len()));
    if n == 0 { return Err(OutputError::Value); }
    let mut out = String::new();
    for i in 0..n {
        write!(out, "{}", i + 1).unwrap();
        for c in std::iter::once(w).chain(v.iter().copied()) {
            out.push(' ');
            out.push_str(&py_format_g(c[i], 18));
        }
        out.push('\n');
    }
    Ok(out)
}

pub fn output_spectra(w: &[f64], v: &[&[f64]], filename: &std::path::Path) -> Result<(), OutputError> {
    let text = output_spectra_text(w, v)?;
    std::fs::write(filename, text)?;
    Ok(())
}

/// Shared body of `EmissionLinesRND.output` and `EmissionLinesLM.output` after
/// `self.update_config(self.final_fit_params_mean)` has been applied to `config`.
#[allow(clippy::too_many_arguments)]
pub fn emission_lines_output(
    config: &EmissionModels, final_chi_sq: f64, final_fit_params_std: &[Vec<f64>], wavelength: &[f64],
    flux: &[f64], model: &[f64], filename_output: &std::path::Path, filename_spectra: Option<&std::path::Path>,
    filename_config: Option<&std::path::Path>, append_output: bool, spec_id: Option<SpecId>,
) -> Result<(), OutputError> {
    output_config_final_fit(config, filename_output, final_chi_sq, None, Some(final_fit_params_std),
                            append_output, spec_id)?;
    if let Some(fs) = filename_spectra {
        let res: Vec<f64> = flux.iter().zip(model).map(|(a, b)| a - b).collect();
        output_spectra(wavelength, &[flux, model, &res], fs)?;
    }
    if let Some(fc) = filename_config {
        config_print(config, None, Some(fc), 1)?;
    }
    Ok(())
}

impl crate::emission_rnd_fit::EmissionLinesRnd {
    /// `EmissionLinesRND.output(filename_output, filename_spectra, filename_config, append_output, spec_id)`.
    pub fn output(&mut self, filename_output: &std::path::Path, filename_spectra: Option<&std::path::Path>,
                  filename_config: Option<&std::path::Path>, append_output: bool, spec_id: Option<SpecId>)
                  -> Result<(), OutputError> {
        let mean = self.final_fit_params_mean.clone();
        self.update_config(Some(&mean), false, 0.25).map_err(|_| OutputError::Index)?;
        emission_lines_output(&self.config, self.final_chi_sq, &self.final_fit_params_std, &self.wavelength,
                              &self.flux, &self.model, filename_output, filename_spectra, filename_config,
                              append_output, spec_id)
    }
}

impl crate::emission_lm::EmissionLinesLm {
    /// `EmissionLinesLM.output(filename_output, filename_spectra, filename_config, append_output, spec_id)`.
    pub fn output(&mut self, filename_output: &std::path::Path, filename_spectra: Option<&std::path::Path>,
                  filename_config: Option<&std::path::Path>, append_output: bool, spec_id: Option<SpecId>)
                  -> Result<(), OutputError> {
        let mean = self.final_fit_params_mean.clone();
        crate::emission_rnd_fit::update_config(&mut self.config, &self.latest_fit, Some(&mean), false, 0.25)
            .map_err(|_| OutputError::Index)?;
        emission_lines_output(&self.config, self.final_chi_sq, &self.final_fit_params_std, &self.wavelength,
                              &self.flux, &self.model, filename_output, filename_spectra, filename_config,
                              append_output, spec_id)
    }
}

/// Text printed by `EmissionLinesRND.output_to_screen(spec_id)` (identical in `EmissionLinesLM`).
/// Unknown model types raise KeyError (`_EL_MODELS[model]`), reported as `Index`.
pub fn output_to_screen_text(
    config: &EmissionModels, final_chi_sq: f64, mean: &[Vec<f64>], std: &[Vec<f64>], spec_id: Option<SpecId>,
) -> Result<String, OutputError> {
    let mut out = String::new();
    match spec_id {
        Some(SpecId::Two(ix, iy)) => writeln!(out, "-> ID {ix},{iy}").unwrap(),
        Some(SpecId::One(ix)) => writeln!(out, "-> ID {ix}").unwrap(),
        None => {}
    }
    writeln!(out, "-> number of models = {} | chi^2 = {}", config.types.len(), py_repr_f64(final_chi_sq)).unwrap();
    // np.max of an empty list raises ValueError
    let max_model_name = config.types.iter().map(|t| t.chars().count()).max().ok_or(OutputError::Value)?;
    let (mut bar, mut last_model) = (String::new(), String::new());
    for (i_m, model) in config.types.iter().enumerate() {
        let pars: Vec<(String, usize)> = match model.as_str() {
            "eline" => vec![("wave".into(), 0), ("flux".into(), 1), ("sigma".into(), 2), ("vel".into(), 3)],
            "poly1d" => {
                let n = config.to_fit[i_m].iter().filter(|&&b| b).count();
                (0..n).map(|i| (format!("coeff{i}"), i)).collect()
            }
            _ => return Err(OutputError::Index),
        };
        let mut msg = format!("| {:>w$} ", model, w = max_model_name);
        let space_after_model = " ".repeat(msg.chars().count());
        let mut msg_pars = String::new();
        for (name, i_p) in pars {
            let val = *mean.get(i_m).and_then(|r| r.get(i_p)).ok_or(OutputError::Index)?;
            let e_val = *std.get(i_m).and_then(|r| r.get(i_p)).ok_or(OutputError::Index)?;
            let m = format!("| {:>9} +/- {:>7} ", py_format_f(val, 4), py_format_f(e_val, 4));
            if i_p == 0 { msg_pars.push_str(&space_after_model); }
            let w = m.chars().count() - 3;
            msg_pars.push_str(&format!("| {name:^w$} "));
            msg.push_str(&m);
        }
        msg_pars.push('|');
        msg.push('|');
        let n_msg = msg.chars().count();
        if i_m == 0 {
            let n = msg_pars.chars().count().saturating_sub(space_after_model.chars().count());
            writeln!(out, "{}{}", space_after_model, "-".repeat(n)).unwrap();
            writeln!(out, "{msg_pars}").unwrap();
            bar = "-".repeat(n_msg);
            writeln!(out, "{bar}").unwrap();
        } else if last_model != *model {
            writeln!(out, "{bar}").unwrap();
            writeln!(out, "{msg_pars}").unwrap();
            bar = "-".repeat(n_msg);
            writeln!(out, "{bar}").unwrap();
        }
        writeln!(out, "{msg}").unwrap();
        bar = "-".repeat(n_msg);
        last_model = model.clone();
    }
    writeln!(out, "{bar}").unwrap();
    Ok(out)
}

impl crate::emission_rnd_fit::EmissionLinesRnd {
    /// `EmissionLinesRND.output_to_screen(spec_id)`.
    pub fn output_to_screen(&self, spec_id: Option<SpecId>) -> Result<(), OutputError> {
        let t = output_to_screen_text(&self.config, self.final_chi_sq, &self.final_fit_params_mean,
                                      &self.final_fit_params_std, spec_id)?;
        print!("{t}");
        Ok(())
    }
}

impl crate::emission_lm::EmissionLinesLm {
    /// `EmissionLinesLM.output_to_screen(spec_id)`.
    pub fn output_to_screen(&self, spec_id: Option<SpecId>) -> Result<(), OutputError> {
        let t = output_to_screen_text(&self.config, self.final_chi_sq, &self.final_fit_params_mean,
                                      &self.final_fit_params_std, spec_id)?;
        print!("{t}");
        Ok(())
    }
}

/// A Python int or float produced by `eval` of a numeric token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PyNum { Int(i64), Float(f64) }

impl Default for PyNum {
    /// Python `0`.
    fn default() -> Self { PyNum::Int(0) }
}

impl PyNum {
    pub fn f(self) -> f64 { match self { PyNum::Int(i) => i as f64, PyNum::Float(x) => x } }
}

#[derive(Debug, PartialEq)]
pub enum ReadElError {
    /// SyntaxError / NameError from `eval` of a non-numeric token (e.g. `#ID`, `nan`).
    Eval(String),
    /// IndexError (short or missing line).
    Index,
    /// TypeError (`range` of a float model count).
    Type,
    Io(String),
}

/// `eval` restricted to Python numeric literals with optional unary signs.
pub fn py_eval_num(tok: &str) -> Result<PyNum, ReadElError> {
    let err = || ReadElError::Eval(tok.to_string());
    let mut s = tok;
    let mut neg = false;
    while let Some(c) = s.chars().next() {
        if c == '-' { neg = !neg; s = &s[1..]; } else if c == '+' { s = &s[1..]; } else { break; }
    }
    if s.is_empty() || s.contains("__") || s.starts_with('_') || s.ends_with('_') { return Err(err()); }
    let clean = s.replace('_', "");
    let is_float = clean.contains(['.', 'e', 'E']);
    let v = if !is_float {
        if !clean.bytes().all(|b| b.is_ascii_digit()) { return Err(err()); }
        if clean.len() > 1 && clean.starts_with('0') && clean.bytes().any(|b| b != b'0') { return Err(err()); }
        let i: i64 = clean.parse().map_err(|_| err())?;
        PyNum::Int(if neg { -i } else { i })
    } else {
        if !clean.bytes().all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-')) { return Err(err()); }
        let x: f64 = clean.parse().map_err(|_| err())?;
        PyNum::Float(if neg { -x } else { x })
    };
    Ok(v)
}

/// One system of `read_fit_elines_output`: the eline keys (central_wavelength, e_central_wavelength,
/// flux, e_flux, sigma, e_sigma, v0, e_v0, disp, e_disp) and poly1d keys (cont, e_cont), in order.
pub type ElSystem = Vec<(String, Vec<f64>)>;

/// `read_fit_elines_output(filename, verbose)` -> (n_models, chi_sq, systems).
pub fn read_fit_elines_output(filename: &std::path::Path, verbose: i64)
                              -> Result<(Vec<PyNum>, Vec<PyNum>, Vec<ElSystem>), ReadElError> {
    let text = std::fs::read_to_string(filename).map_err(|e| ReadElError::Io(e.to_string()))?;
    let mut lines = text.split_inclusive('\n');
    let (mut n_models, mut chi_sq, mut raw) = (Vec::new(), Vec::new(), Vec::new());
    let s2f = crate::emission_rnd_fit::sigma_to_fwhm();
    while let Some(l) = lines.next() {
        let t: Vec<&str> = l.split_whitespace().collect();
        let n = py_eval_num(t.first().ok_or(ReadElError::Index)?)?;
        n_models.push(n);
        chi_sq.push(py_eval_num(t.get(1).ok_or(ReadElError::Index)?)?);
        let n = match n { PyNum::Int(i) => i, PyNum::Float(_) => return Err(ReadElError::Type) };
        let mut elines: Vec<Vec<f64>> = Vec::new();
        let mut polys: Vec<Vec<f64>> = Vec::new();
        for _ in 0..n.max(0) {
            let l = lines.next().unwrap_or("");
            let s: Vec<&str> = l.split_whitespace().collect();
            let model = *s.first().ok_or(ReadElError::Index)?;
            let g = |i: usize| -> Result<f64, ReadElError> { Ok(py_eval_num(s.get(i).ok_or(ReadElError::Index)?)?.f()) };
            if model == "eline" {
                let v: Vec<f64> = (1..=8).map(g).collect::<Result<_, _>>()?;
                elines.push(vec![v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], s2f * v[4], s2f * v[5]]);
            } else if model == "poly1d" {
                polys.push(vec![g(1)?, g(2)?]);
            }
        }
        raw.push((elines, polys));
    }
    let ek = ["central_wavelength", "e_central_wavelength", "flux", "e_flux", "sigma", "e_sigma", "v0", "e_v0", "disp", "e_disp"];
    let systems = raw.into_iter().map(|(el, po)| {
        if verbose >= 1 {
            println!("Number of eline models = {}", el.len());
            println!("Number of poly1d models = {}", po.len());
        }
        let mut out: ElSystem = Vec::new();
        if !el.is_empty() { for (j, k) in ek.iter().enumerate() { out.push((k.to_string(), el.iter().map(|r| r[j]).collect())); } }
        if !po.is_empty() { for (j, k) in ["cont", "e_cont"].iter().enumerate() { out.push((k.to_string(), po.iter().map(|r| r[j]).collect())); } }
        out
    }).collect();
    Ok((n_models, chi_sq, systems))
}
