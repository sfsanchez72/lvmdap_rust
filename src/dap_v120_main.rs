//! `lvmdap/_cmdline/dap_v120.py::_main(cmd_args)`, the `lvm-dap-outdate` entry point: the legacy single-spectrum
//! and RSS driver around the module's own `auto_rsp_elines_rnd` (`legacy_rsp_rnd`, variant `V120`).
//!
//! Replicated, in order:
//! - The argparse parser (CPython 3.12.16 through `py_argparse`). Covered: the help text at `columns`; the
//!   `np.float64`/`np.int64` conversions (positional `sigma-inst` included, converted when `consume_positionals`
//!   takes it); `choices` for `--ext-curve`; the uncaught `OverflowError` of `np.int64`.
//! - `--debug`: the two `pprint` calls (`"COMMAND LINE ARGUMENTS"` and `f"{args}\n"`, the Namespace repr). Without
//!   it, `sys.excepthook = _no_traceback` (`hooked`: an uncaught exception prints `str(value)`).
//! - The defaults: `rsp_nl_file = rsp_file`, `w_range_nl = copy(w_range)`.
//! - The five output names, built with `os.path.join(output_path, ...)`, and `--clear-outputs`
//!   (`clean_preview_results_files`).
//! - `seed = print_time(print_seed=False, get_time_only=True)` from `now`, then `np.random.seed(seed)`.
//! - `--input-fmt single`: `read_spectra` (default `variance_column=True`) with errors `0.1*sqrt(abs(f))`, `auto_rsp_elines_rnd`, then
//!   `output_gas_emission`, and either `output_single_ssp` (`--single-rsp`) or `output_fits`, `output_coeffs_MC`
//!   and `output`.
//! - `--input-fmt rss`: `load_rss`, then one fit per row of `zip(rss_flux, rss_eflux)`:
//!   - the `# ID` banner;
//!   - `y_ratio` carried from `SPS.ratio_master`;
//!   - `output_gas_emission(spec_id=i)` and `output_coeffs_MC(write_header=i==0)`;
//!   - `output(write_header=i==0)`. Its bare `except:` fallback sets the 22 summary attributes to NaN and calls
//!     `output` again; the second error propagates.
//! - The guided-sigma branch is dead code (`is_guided_sigma = False`). `model_spectra` is not used.
//! - Any other `--input-fmt` is a `NotImplementedError`.
//! - `--n-mc`, `--ext-curve`, `--RV` and `--verbose` are parsed but unused, as in the reference.
//!
//! Refused (Unsupported): float32, integer-wavelength and non-2-D RSS frames (the RSS driver precedent), plotting
//! (D8, `--plot` other than 0), and Rust refusals from the callees.

use crate::gas_output::PyNum;
use crate::info_yaml::Outcome;
use crate::legacy_rsp_rnd::{legacy_auto_rsp_elines_rnd, LegacyRnd, LegacyRndArgs};
use crate::py_argparse::{CheckErr, ParseErr, Parser};
use crate::py_help::{HAct, Nargs};
use crate::pyyaml_dump::PyVal;
use crate::rng::LegacyRandomState;
use crate::synthesis::{MaskList, RspSingleArgs, StellarSynthesis, SynthError};
use std::path::{Path, PathBuf};

/// Result of `_main`: the outcome and whether an exception goes through `_no_traceback`. stdout and stderr are
/// written as the reference writes them (the callees print directly).
pub struct V120MainResult {
    pub outcome: Outcome, pub hooked: bool,
    /// `np.random.random_sample()` after `_main` when it seeded the generator (None: not seeded).
    pub next_draw: Option<f64>,
}

const EXT_CHOICES: [&str; 2] = ["CCM", "CAL"];

#[derive(Clone, Copy, PartialEq)]
enum Conv { Str, F64, I64, Choice }

/// (option strings, dest, nargs, conversion)
const OPTS: [(&[&str], &str, usize, Conv); 25] = [
    (&["-h", "--help"], "help", 0, Conv::Str),
    (&["--input-fmt"], "input_fmt", 1, Conv::Str),
    (&["--error-file"], "error_file", 1, Conv::Str),
    (&["--config-file"], "config_file", 1, Conv::Str),
    (&["--emission-lines-file"], "emission_lines_file", 1, Conv::Str),
    (&["--mask-file"], "mask_file", 1, Conv::Str),
    (&["--sigma-gas"], "sigma_gas", 1, Conv::F64),
    (&["--single-gas-fit"], "single_gas_fit", 0, Conv::Str),
    (&["--ignore-gas"], "ignore_gas", 0, Conv::Str),
    (&["--rsp-nl-file"], "rsp_nl_file", 1, Conv::Str),
    (&["--plot"], "plot", 1, Conv::I64),
    (&["--flux-scale"], "flux_scale", 2, Conv::F64),
    (&["--w-range"], "w_range", 2, Conv::F64),
    (&["--w-range-nl"], "w_range_nl", 2, Conv::F64),
    (&["--redshift"], "redshift", 4, Conv::F64),
    (&["--sigma"], "sigma", 4, Conv::F64),
    (&["--AV"], "AV", 4, Conv::F64),
    (&["--ext-curve"], "ext_curve", 1, Conv::Choice),
    (&["--RV"], "RV", 1, Conv::F64),
    (&["--single-rsp"], "single_rsp", 0, Conv::Str),
    (&["--n-mc"], "n_mc", 1, Conv::I64),
    (&["-o", "--output-path"], "output_path", 1, Conv::Str),
    (&["-c", "--clear-outputs"], "clear_outputs", 0, Conv::Str),
    (&["-v", "--verbose"], "verbose", 0, Conv::Str),
    (&["-d", "--debug"], "debug", 0, Conv::Str),
];
const POSITIONALS: [&str; 4] = ["spectrum-file", "rsp-file", "sigma-inst", "label"];

fn acts(cwd: &str) -> Vec<HAct> {
    let p = |mv: &str, dest: &str, help: &str| HAct::opt(&[], dest, Nargs::One, Some(mv), None, Some(help));
    let o = |opts: &[&str], dest: &str, n: Nargs, help: &str| HAct::opt(opts, dest, n, None, None, Some(help));
    vec![
        HAct::help_action(),
        p("spectrum-file", "spec_file", "input spectrum to fit"),
        p("rsp-file", "rsp_file", "the resolved stellar population basis"),
        p("sigma-inst", "sigma_inst", "the standard deviation in wavelength of the Gaussian kernel to downgrade the resolution of the models to match the observed spectrum. This is: sigma_inst^2 = sigma_obs^2 - sigma_mod^2"),
        HAct::opt(&[], "label", Nargs::One, None, None, Some("string to label the current run")),
        o(&["--input-fmt"], "input_fmt", Nargs::One, "the format of the input file. It can be either 'single' or 'rss'. Defaults to 'single'"),
        o(&["--error-file"], "error_file", Nargs::One, "the error file"),
        o(&["--config-file"], "config_file", Nargs::One, "the configuration file used to set the parameters for the emission line fitting"),
        o(&["--emission-lines-file"], "emission_lines_file", Nargs::One, "file containing emission lines list"),
        o(&["--mask-file"], "mask_file", Nargs::One, "the file listing the wavelength ranges to exclude during the fitting"),
        o(&["--sigma-gas"], "sigma_gas", Nargs::One, "the guess velocity dispersion of the gas"),
        o(&["--single-gas-fit"], "single_gas_fit", Nargs::Zero, "whether to run a single fit of the gas or refine fitting. Defaults to False"),
        o(&["--ignore-gas"], "ignore_gas", Nargs::Zero, "whether to ignore gas during the fitting or not. Defaults to False"),
        o(&["--rsp-nl-file"], "rsp_nl_file", Nargs::One, "the resolved stellar population *reduced* basis, for non-linear fitting"),
        o(&["--plot"], "plot", Nargs::One, "whether to plot (1) or not (0, default) the fitting procedure. If 2, a plot of the result is store in a file without display on screen"),
        o(&["--flux-scale"], "flux_scale", Nargs::N(2), "scale of the flux in the input spectrum").with_metavar_tuple(&["min", "max"]),
        o(&["--w-range"], "w_range", Nargs::N(2), "the wavelength range for the fitting procedure").with_metavar_tuple(&["wmin", "wmax"]),
        o(&["--w-range-nl"], "w_range_nl", Nargs::N(2), "the wavelength range for the *non-linear* fitting procedure").with_metavar_tuple(&["wmin2", "wmax2"]),
        o(&["--redshift"], "redshift", Nargs::N(4), "the guess, step, minimum and maximum value for the redshift during the fitting")
            .with_metavar_tuple(&["input_redshift", "delta_redshift", "min_redshift", "max_redshift"]),
        o(&["--sigma"], "sigma", Nargs::N(4), "same as the redshift, but for the line-of-sight velocity dispersion")
            .with_metavar_tuple(&["input_sigma", "delta_sigma", "min_sigma", "max_sigma"]),
        o(&["--AV"], "AV", Nargs::N(4), "same as the redshift, but for the dust extinction in the V-band")
            .with_metavar_tuple(&["input_AV", "delta_AV", "min_AV", "max_AV"]),
        HAct::opt(&["--ext-curve"], "ext_curve", Nargs::One, None, Some(&EXT_CHOICES),
                  Some("the extinction model to choose for the dust effects modelling. Choices are: ['CCM', 'CAL']")),
        o(&["--RV"], "RV", Nargs::One, "total to selective extinction defined as: A_V / E(B-V). Default to 3.1"),
        o(&["--single-rsp"], "single_rsp", Nargs::Zero, "whether to fit a single stellar template to the target spectrum or not. Default to False"),
        o(&["--n-mc"], "n_mc", Nargs::One, "number of MC realisations for the spectral fitting"),
        HAct::opt(&["-o", "--output-path"], "output_path", Nargs::One, Some("path"), None, Some(&format!("path to the outputs. Defaults to '{cwd}'"))),
        o(&["-c", "--clear-outputs"], "clear_outputs", Nargs::Zero, "whether to remove or not a previous run with the same label (if present). Defaults to false"),
        o(&["-v", "--verbose"], "verbose", Nargs::Zero, "if given, shows information about the progress of the script. Defaults to false."),
        o(&["-d", "--debug"], "debug", Nargs::Zero, "debugging mode. Defaults to false."),
    ]
}

fn rs(s: &str) -> String { crate::dap_models::py_repr_str(s) }

fn conv_f64(s: &str) -> Result<f64, CheckErr> {
    let exc = |e: String| if e.starts_with("Unsupported") || e.starts_with("OverflowError") { CheckErr::Exc(e) } else { CheckErr::Arg(e) };
    crate::set_dap_redshift::str_float(s).map_err(exc)?.ok_or_else(|| CheckErr::Arg(format!("invalid float64 value: {}", rs(s))))
}

fn conv_i64(s: &str) -> Result<i64, CheckErr> {
    let exc = |e: String| if e.starts_with("Unsupported") || e.starts_with("OverflowError") { CheckErr::Exc(e) } else { CheckErr::Arg(e) };
    crate::set_dap_redshift::str_int64(s).map_err(exc)?.ok_or_else(|| CheckErr::Arg(format!("invalid int64 value: {}", rs(s))))
}

fn check(k: usize, args: &[String]) -> Result<(), CheckErr> {
    for a in args {
        match OPTS[k].3 {
            Conv::F64 => { conv_f64(a)?; }
            Conv::I64 => { conv_i64(a)?; }
            Conv::Choice => if !EXT_CHOICES.contains(&a.as_str()) {
                return Err(CheckErr::Arg(format!("invalid choice: {} (choose from {})", rs(a), EXT_CHOICES.join(", "))));
            },
            Conv::Str => {}
        }
    }
    Ok(())
}

/// `os.path.join(a, b)` for two str components.
fn pjoin(a: &str, b: &str) -> String {
    if b.starts_with('/') || a.is_empty() { b.to_string() } else if a.ends_with('/') { format!("{a}{b}") } else { format!("{a}/{b}") }
}

enum Fail { Exit(i32, String, String), Exc(String) }

fn io(e: crate::pyio::PyIoError) -> Fail {
    use crate::pyio::PyIoError as P;
    Fail::Exc(match e { P::Type(m) => format!("TypeError: {m}"), P::Value(m) => format!("ValueError: {m}"), o => format!("{o:?}") })
}

fn synth(e: SynthError) -> Fail {
    Fail::Exc(match e {
        SynthError::Unsupported(m) => format!("Unsupported: {m}"),
        SynthError::Io(m) | SynthError::Value(m) | SynthError::Type(m) | SynthError::Index(m) | SynthError::Models(m)
        | SynthError::Wls(m) | SynthError::Name(m) => m,
    })
}

/// `_main(cmd_args)` with `sys.argv[0] = argv0` (basename `prog`), the module's `CWD`, `time.time() = now`, for a
/// terminal of `columns` columns.
pub fn dap_v120_main(prog: &str, argv0: &str, argv: &[String], cwd: &str, now: f64, columns: usize) -> V120MainResult {
    let mut hooked = false;
    let mut rng: Option<LegacyRandomState> = None;
    let outcome = match run(prog, argv0, argv, cwd, now, columns, &mut hooked, &mut rng) {
        Ok(()) => Outcome::Exit(0),
        Err(Fail::Exit(code, out, err)) => { print!("{out}"); eprint!("{err}"); Outcome::Exit(code) }
        Err(Fail::Exc(e)) => Outcome::Exception(e),
    };
    V120MainResult { outcome, hooked, next_draw: rng.as_mut().map(|r| r.random_sample()) }
}

#[allow(clippy::too_many_arguments)]
fn run(prog: &str, argv0: &str, argv: &[String], cwd: &str, now: f64, columns: usize, hooked: &mut bool,
       rng_slot: &mut Option<LegacyRandomState>) -> Result<(), Fail> {
    let acts = acts(cwd);
    let help = crate::py_help::format_help(prog, Some("Run the spectral fitting procedure for the LVM"), &acts, columns).map_err(Fail::Exc)?;
    let usage = crate::py_help::usage(prog, &acts, columns - 2);
    let opt_refs: Vec<&[&str]> = OPTS.iter().map(|o| o.0).collect();
    let nargs: Vec<usize> = OPTS.iter().map(|o| o.2).collect();
    let chk: &dyn Fn(usize, &[String]) -> Result<(), CheckErr> = &check;
    let parser = Parser { prog, usage: &usage, help: &help, positionals: &POSITIONALS, options: &opt_refs, known: false, nargs: &nargs,
                          check: Some(chk), required: &[] };
    let pos_check = |k: usize, v: &str| -> Result<(), CheckErr> { if k == 2 { conv_f64(v)?; } Ok(()) };
    let p = match parser.parse_ex_with(argv, Some(&pos_check)) {
        Ok(p) => p,
        Err(ParseErr::Exit((c, o, e))) => return Err(Fail::Exit(c, o, e)),
        Err(ParseErr::Exception(e)) => return Err(Fail::Exc(e)),
    };
    let sv = |k: usize| p.values[k].as_ref().map(|v| v[0].clone());
    let fv = |k: usize| p.values[k].as_ref().map(|v| v.iter().map(|x| conv_f64(x).ok().unwrap()).collect::<Vec<f64>>());
    let iv = |k: usize| p.values[k].as_ref().map(|v| conv_i64(&v[0]).ok().unwrap());
    let (spec_file, rsp_file, label) = (p.positionals[0].clone(), p.positionals[1].clone(), p.positionals[3].clone());
    let sigma_inst = conv_f64(&p.positionals[2]).ok().unwrap();
    let input_fmt = sv(1).unwrap_or_else(|| "single".into());
    let (error_file, config_file, elines_file, mask_file) = (sv(2), sv(3), sv(4), sv(5));
    let sigma_gas = fv(6).map(|v| v[0]);
    let (single_gas_fit, ignore_gas) = (p.given[7], p.given[8]);
    let rsp_nl_given = sv(9);
    let plot = iv(10);
    let output_path = sv(21).unwrap_or_else(|| cwd.to_string());
    let (single_rsp, clear_outputs, verbose, debug) = (p.given[19], p.given[22], p.given[23], p.given[24]);
    // the values as the Namespace holds them (np.float64 from the command line, the Python defaults otherwise)
    let npf = |v: &[f64]| PyVal::List(v.iter().map(|&x| PyVal::NpFloat64(x)).collect());
    let tup = |v: &[PyVal]| PyVal::Tuple(v.to_vec());
    let (fl, i, f) = (PyVal::Float, PyVal::Int, PyVal::Float);
    let flux_scale = fv(11).map_or(PyVal::List(vec![i(-1), i(1)]), |v| npf(&v));
    let w_range = fv(12).map_or(PyVal::List(vec![fl(f64::NEG_INFINITY), fl(f64::INFINITY)]), |v| npf(&v));
    let w_range_nl = fv(13).map_or(PyVal::None, |v| npf(&v));
    let redshift = fv(14).map_or(tup(&[f(0.0), f(0.01), f(0.0), f(0.3)]), |v| npf(&v));
    let sigma = fv(15).map_or(tup(&[i(0), i(10), i(0), i(450)]), |v| npf(&v));
    let av = fv(16).map_or(tup(&[f(0.0), f(0.1), f(0.0), f(3.0)]), |v| npf(&v));
    if !debug {
        *hooked = true;
    } else {
        let s = |v: &Option<String>| v.as_ref().map_or(PyVal::None, |x| PyVal::Str(x.clone()));
        let b = PyVal::Bool;
        let ns: Vec<(String, PyVal)> = vec![
            ("spec_file".into(), PyVal::Str(spec_file.clone())), ("rsp_file".into(), PyVal::Str(rsp_file.clone())),
            ("sigma_inst".into(), PyVal::NpFloat64(sigma_inst)), ("label".into(), PyVal::Str(label.clone())),
            ("input_fmt".into(), PyVal::Str(input_fmt.clone())), ("error_file".into(), s(&error_file)), ("config_file".into(), s(&config_file)),
            ("emission_lines_file".into(), s(&elines_file)), ("mask_file".into(), s(&mask_file)),
            ("sigma_gas".into(), sigma_gas.map_or(PyVal::None, PyVal::NpFloat64)), ("single_gas_fit".into(), b(single_gas_fit)),
            ("ignore_gas".into(), b(ignore_gas)), ("rsp_nl_file".into(), s(&rsp_nl_given)),
            ("plot".into(), plot.map_or(PyVal::Int(0), PyVal::NpInt64)), ("flux_scale".into(), flux_scale.clone()),
            ("w_range".into(), w_range.clone()), ("w_range_nl".into(), w_range_nl.clone()), ("redshift".into(), redshift.clone()),
            ("sigma".into(), sigma.clone()), ("AV".into(), av.clone()),
            ("ext_curve".into(), PyVal::Str(sv(17).unwrap_or_else(|| "CCM".into()))),
            ("RV".into(), fv(18).map_or(PyVal::Float(3.1), |v| PyVal::NpFloat64(v[0]))), ("single_rsp".into(), b(single_rsp)),
            ("n_mc".into(), iv(20).map_or(PyVal::Int(20), PyVal::NpInt64)), ("output_path".into(), PyVal::Str(output_path.clone())),
            ("clear_outputs".into(), b(clear_outputs)), ("verbose".into(), b(verbose)), ("debug".into(), b(debug)),
        ];
        let repr = crate::dap_args::namespace_repr(&ns).map_err(Fail::Exc)?;
        print!("{}", crate::set_dap_redshift::pprint_str("COMMAND LINE ARGUMENTS").map_err(Fail::Exc)?);
        print!("{}", crate::set_dap_redshift::pprint_str(&format!("{repr}\n")).map_err(Fail::Exc)?);
    }
    let rsp_nl_file = rsp_nl_given.unwrap_or_else(|| rsp_file.clone());
    let num = |v: &PyVal| -> PyNum { match v { PyVal::Int(k) => PyNum::Int(*k), PyVal::Float(x) | PyVal::NpFloat64(x) => PyNum::Float(*x), _ => unreachable!() } };
    let items = |v: &PyVal| -> Vec<PyVal> { match v { PyVal::List(l) | PyVal::Tuple(l) => l.clone(), _ => vec![] } };
    let fnum = |v: &PyVal| -> f64 { match num(v) { PyNum::Int(k) => k as f64, PyNum::Float(x) => x } };
    let w_range_nl = if matches!(w_range_nl, PyVal::None) { w_range.clone() } else { w_range_nl };
    let out_file_elines = pjoin(&output_path, &format!("elines_{label}"));
    let out_file_single = pjoin(&output_path, &format!("single_{label}"));
    let out_file_coeffs = pjoin(&output_path, &format!("coeffs_{label}"));
    let out_file_fit = pjoin(&output_path, &format!("output.{label}.fits"));
    let out_file_ps = pjoin(&output_path, &label);
    if clear_outputs {
        crate::pyio::clean_preview_results_files([Path::new(&out_file_ps), Path::new(&out_file_elines), Path::new(&out_file_single),
                                                  Path::new(&out_file_coeffs), Path::new(&out_file_fit)])
            .map_err(io)?;
    }
    let seed = crate::pyio::print_time(false, None, true, now);
    let seed = u32::try_from(seed).map_err(|_| Fail::Exc("Unsupported: np.random.seed outside [0, 2**32)".into()))?;
    let rng = rng_slot.insert(LegacyRandomState::new(seed));
    if plot.unwrap_or(0) != 0 { return Err(Fail::Exc("Unsupported: plotting (--plot other than 0)".into())); }
    let mut base = RspSingleArgs::new(PathBuf::from(&rsp_file), PathBuf::new(), "NOT_USED");
    base.ssp_nl_fit_file = Some(PathBuf::from(&rsp_nl_file)); base.sigma_inst = Some(sigma_inst);
    base.mask_list = mask_file.as_ref().map(|m| MaskList::File(PathBuf::from(m)));
    let (fs, wr, wn) = (items(&flux_scale), items(&w_range), items(&w_range_nl));
    base.min = Some(fnum(&fs[0])); base.max = Some(fnum(&fs[1]));
    base.w_min = Some(fnum(&wr[0])); base.w_max = Some(fnum(&wr[1])); base.nl_w_min = Some(fnum(&wn[0])); base.nl_w_max = Some(fnum(&wn[1]));
    base.elines_mask_file = elines_file.as_ref().map(PathBuf::from); base.fit_gas = !ignore_gas;
    let set4 = |v: &PyVal| -> [Option<PyNum>; 4] { let l = items(v); [Some(num(&l[0])), Some(num(&l[1])), Some(num(&l[2])), Some(num(&l[3]))] };
    base.redshift_set = set4(&redshift); base.sigma_set = set4(&sigma); base.av_set = set4(&av);
    base.plot = Some(plot.unwrap_or(0)); base.argv0 = argv0.to_string();
    let mut la = LegacyRndArgs { base, config_file: config_file.as_ref().map(PathBuf::from), spaxel_id: label.clone(), refine_gas: !single_gas_fit,
                                 sigma_gas, out_path: Some(PathBuf::from(&output_path)), lvmdap_dir: None };
    let fit = |rng: &mut LegacyRandomState, la: &LegacyRndArgs, wl: &[f64], fr: &[f64], er: &[f64]| -> Result<StellarSynthesis, Fail> {
        legacy_auto_rsp_elines_rnd(rng, LegacyRnd::V120, wl, fr, er, la, None).map_err(synth)?
            .ok_or_else(|| Fail::Exc("Unsupported: master returned without a master".into()))
    };
    match input_fmt.as_str() {
        "single" => {
            let ferr = |x: &[f64]| -> Vec<f64> { x.iter().map(|v| 0.1 * v.abs().sqrt()).collect() };
            let (wl, fr, er) = crate::pyio::read_spectra(Path::new(&spec_file), crate::pyio::FError::Func(&ferr), true)
                .map_err(io)?;
            let mut sps = fit(rng, &la, &wl, &fr, &er)?;
            sps.fit3d_output_gas_emission(Path::new(&out_file_elines), None, true).map_err(synth)?;
            if single_rsp {
                let table = sps.fit3d_output_table.clone();
                crate::stpopsynt::output_single_ssp(Path::new(&out_file_single), table.as_deref().unwrap_or(&[]))
                    .map_err(Fail::Exc)?;
                if table.is_none() { return Err(Fail::Exc("AttributeError: 'StellarSynthesis' object has no attribute 'output_table'".into())); }
            } else {
                let sp = sps.spectra.as_ref().ok_or_else(|| Fail::Exc("Unsupported: no spectra".into()))?;
                crate::stpopsynt::output_fits(Path::new(&out_file_fit), &sps.output_spectra_list, &sp.raw_wave, argv0, crate::gas_maps::VERSION, now, now)
                    .map_err(Fail::Exc)?;
                sps.output_coeffs_mc(Path::new(&out_file_coeffs), true).map_err(synth)?;
                sps.output(Path::new(&out_file_ps), true).map_err(synth)?;
            }
        }
        "rss" => {
            use crate::auto_ssp::{load_rss, RssArray, RssWave};
            let (wl, fl, ef) = load_rss(Path::new(&spec_file), error_file.as_deref().map(Path::new), false).map_err(Fail::Exc)?;
            let wl = match wl { RssWave::Float(w) => w, RssWave::Int(_) => return Err(Fail::Exc("Unsupported: integer RSS wavelengths".into())) };
            let rows = |x: RssArray| -> Result<Vec<Vec<f64>>, Fail> { match x {
                RssArray::F64(v, sh) if sh.len() == 2 => Ok(v.chunks(sh[1].max(1)).take(sh[0]).map(|c| c.to_vec()).collect()),
                RssArray::F64(..) => Err(Fail::Exc("Unsupported: RSS that is not 2-D".into())),
                RssArray::F32(..) => Err(Fail::Exc("Unsupported: float32 RSS rows (the reference keeps float32 arithmetic)".into())),
            } };
            let (fr, er) = (rows(fl)?, rows(ef)?);
            let ns = fr.len() as i64;
            let mut y_ratio: Option<Vec<f64>> = None;
            for (i, (f_w, ef_w)) in fr.iter().zip(&er).enumerate() {
                println!("\n# ID {i}/{} ===============================================\n", ns - 1);
                la.base.y_ratio = y_ratio.clone();
                la.spaxel_id = format!("{label}_{i}");
                let mut sps = fit(rng, &la, &wl, f_w, ef_w)?;
                y_ratio = Some(sps.ratio_master.clone());
                let sid = crate::gas_output::SpecId::One(i as i64);
                sps.fit3d_output_gas_emission(Path::new(&out_file_elines), Some(sid), true).map_err(synth)?;
                sps.output_coeffs_mc(Path::new(&out_file_coeffs), i == 0).map_err(synth)?;
                match sps.output(Path::new(&out_file_ps), i == 0) {
                    Ok(()) => {}
                    Err(SynthError::Unsupported(m)) => return Err(Fail::Exc(format!("Unsupported: {m}"))),
                    Err(_) => {
                        // the bare except: the 22 attributes set to np.nan (mass_to_light twice), then output again
                        let mc = &mut sps.mc;
                        let nan = f64::NAN;
                        mc.mass_to_light = PyNum::Float(nan);
                        mc.teff_min = nan; mc.logg_min = nan; mc.meta_min = nan; mc.alph_min = nan; mc.av_min = PyNum::Float(nan);
                        mc.teff_min_mass = nan; mc.logg_min_mass = nan; mc.meta_min_mass = nan; mc.alph_min_mass = nan;
                        mc.av_min_mass = PyNum::Float(nan);
                        mc.e_teff_min = nan; mc.e_logg_min = nan; mc.e_meta_min = nan; mc.e_alph_min = nan; mc.e_av_min = PyNum::Float(nan);
                        mc.e_teff_min_mass = nan; mc.e_logg_min_mass = nan; mc.e_meta_min_mass = nan; mc.e_alph_min_mass = nan;
                        mc.e_av_min_mass = PyNum::Float(nan);
                        mc.averaged = true;
                        sps.output(Path::new(&out_file_ps), i == 0).map_err(synth)?;
                    }
                }
            }
        }
        other => return Err(Fail::Exc(format!("NotImplementedError: --input-fmt='{other}'"))),
    }
    let _ = verbose;
    Ok(())
}
