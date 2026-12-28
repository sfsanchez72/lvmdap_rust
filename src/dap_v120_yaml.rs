//! `lvmdap/_cmdline/dap_v120.py::_dap_yaml(cmd_args)` (the `lvm-dap-conf-v120` entry point), phase A: the
//! arguments, the configuration, the input frame, the integrated spectrum fit and its emission-line tables, up to
//! `only_integrated` (`quit()`, exit 0). The RSS stage after it (phase B) is refused (Unsupported) until ported.
//!
//! Replicated, in order:
//! - The first parser (CPython 3.12.16 through `py_argparse`): `lvm_file`, `label`, `config_yaml`, `-d/--debug`,
//!   `--lvmsim` and `--in_rss` (store, default False), `--plot` (`np.int64`, default 0), then
//!   `print(cmd_args)` and `print(args)`.
//! - Without `--debug`, `sys.excepthook = _no_traceback` (`hooked`); with it, the two `pprint` calls.
//! - `--plot 1` prints `# Visualize fitting...`, then the TkAgg import is refused (plotting, D8).
//! - `print(config_yaml)`, `yaml.safe_load`. Then for each item, in order:
//!   - a str value has every `..` replaced with `lvmdap_dir` (KeyError when that key is absent, TypeError when it
//!     is not a str);
//!   - `parser.add_argument('--' + k, default=v)`, with the TypeError, ValueError and ArgumentError of the 2311 port.
//! - `--flux-scale` (`np.float64`, nargs 2, metavar `(min, max)`, default `[-1, 1]`; a conflict is an
//!   ArgumentError), then the second `parse_args(cmd_args)` on the extended parser (help, usage and the ambiguous
//!   prefixes of the new options).
//! - `vars(args)` in action order, first default per dest. YAML options cannot be given on the command line: the
//!   first parse rejects them, a kept imperfection.
//! - The `try: X = args.X / except:` defaults (ny_range, nx_range, only_integrated, sky_hack, mask_to_val,
//!   auto_redshift, auto_z_min/max, SN_CUT, SN_CUT_INT, smooth_size, n_leg, ...), and `== True/False` with
//!   Python equality.
//! - `load_LVM_rss(..., m2a=1, get_lsf=True)` (its prints), the `m_wl < 1` rescale, `read_PT(file, 'none', ny_range)`,
//!   `# Mean wavelength`.
//! - `mask_to_val`: `replace_nan_inf_with_adjacent_avg` on flux and error (float64), zero errors set to the whole
//!   array's `nanmedian`.
//! - The `flux_scale` defaults from `flux_scale_org`; the PT mask selection; the S/N map in the Halpha window
//!   (`nanmax`); the weighted (`nanaverage`) or plain mean spectrum. The `m_flux <= 0` assignment, including NumPy's
//!   boolean-assignment ValueError when the `< 0` count differs (one value broadcasts).
//! - The median prints, the second `flux_scale` default (median and std of the mean spectrum).
//! - `os.makedirs` and its two prints; the seven `m_{label}` outputs; `clear_outputs`; the time seed.
//! - The line list, its `blended` flags (`find_closest_indices_different`, `4*sigma_gas`).
//! - `auto_rsp_elines_rnd` (legacy V120), `output_gas_emission`, `output_single_ssp` or
//!   `output_fits`/`output_coeffs_MC`/`output` (with the bare-except fallback), and the `read_coeffs_RSP`,
//!   `read_elines_RSP`, `read_rsp` reads.
//! - The gas residual median filter (`size=smooth_size`, reflect) and its Legendre fit (`n_leg`); the integrated
//!   gas and continuum spectra; the guess print.
//! - `flux_elines_RSS_EW_cl` (n_MC 5, sigma 0.8); its `NAME_WAVE` columns written to `m_{label}.fe.ecsv`.
//! - `Table_mean_rows(tab_PT)` with `fiberid = [label]`, written to `m_{label}.PT.ecsv` (astropy ECSV, ',').
//! - `only_integrated == True`: `# Only mean spectrum analyzed: END ALL`, `quit()` (exit 0).
//!
//! `random_state=None` in `flux_elines_RSS_EW_cl`: `resolve_random_seed` takes the run seed `(base, count)` when the
//! caller has set `run_random_seed`. Otherwise the Python draws come from operating-system entropy, and the Rust
//! port refuses them (`run_seed` None).
//!
//! Refused (Unsupported):
//! - plotting (`--plot` other than 0, `do_plots == 1`);
//! - `mask_to_val` false (float32 arithmetic on the raw frame);
//! - `auto_redshift`;
//! - non-numeric YAML values where numbers are needed, `ny_range`/`nx_range` that are not two ints;
//! - D8 (`np.divide(where=)` without `out=` in get_ratio, fibres whose model is not positive);
//! - pointing tables with int16/int32 ids or columns.
//!
//! The pointing table is kept as the reader leaves it (all columns, in order): read_PT, read_LVMSIM_PT, and for
//! `--in_rss` the `read_MaStar_PT` -> `read_RSS_PT` -> int-id `Table()` bare-except chain; ids are text or int64.

use std::path::{Path, PathBuf};

use crate::py_argparse::{CheckErr, ParseErr, Parser};
use crate::py_help::{HAct, Nargs};
use crate::pyyaml_dump::{py_repr_string, py_str, PyVal};
use crate::rng::LegacyRandomState;
use crate::gas_output::PyNum;
use crate::synthesis::{MaskList, RspSingleArgs, StellarSynthesis, SynthError};
use crate::legacy_rsp_rnd::{legacy_auto_rsp_elines_rnd, LegacyRnd, LegacyRndArgs};
use crate::info_yaml::Outcome;

/// Outcome, whether `sys.excepthook` is `_no_traceback`, and the next `np.random.random_sample()` after the call
/// (None before the seed).
#[derive(Debug)]
pub struct V120YamlResult { pub outcome: Outcome, pub hooked: bool, pub next_draw: Option<f64> }

const C_KMS: f64 = 299792.458;

enum Fail { Exit(i32, String, String), Exc(String) }
impl From<String> for Fail { fn from(s: String) -> Fail { Fail::Exc(s) } }

fn unsup(m: &str) -> Fail { Fail::Exc(format!("Unsupported: {m}")) }

fn base_acts() -> Vec<HAct> {
    let o = |opts: &[&str], dest: &str, n: Nargs, help: &str| HAct::opt(opts, dest, n, None, None, Some(help));
    vec![
        HAct::help_action(),
        HAct::opt(&[], "lvm_file", Nargs::One, Some("lvm_file"), None, Some("input LVM spectrum to fit")),
        HAct::opt(&[], "label", Nargs::One, None, None, Some("string to label the current run")),
        HAct::opt(&[], "config_yaml", Nargs::One, None, None, Some("config_yaml with the fitting parameters")),
        o(&["-d", "--debug"], "debug", Nargs::Zero, "debugging mode. Defaults to false."),
        o(&["--lvmsim"], "lvmsim", Nargs::One, "The format of the input file corresponds to the one created by the LVM Simulator. It can be True or False (default)"),
        o(&["--in_rss"], "in_rss", Nargs::One, "The format of the input file is just a RSS spectra and an extension with PT. It can be True or False (default)"),
        o(&["--plot"], "plot", Nargs::One, "whether to plot (1) or not (0, default) the fitting procedure. If 2, a plot of the result is store in a file without display on screen"),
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

/// The parser of `acts` (index 0 the help action), with `int64` options at `int_opts` and `float64` at
/// `float_opts` (option indices, help first), for `argv`.
fn parse(prog: &str, acts: &[HAct], columns: usize, argv: &[String], int_opts: &[usize], float_opts: &[usize])
         -> Result<crate::py_argparse::Parsed, Fail> {
    let help = crate::py_help::format_help(prog, Some("lvm-dap-yaml LVM_FILE OUTPUT_LABEL CONFIG.YAML"), acts, columns)?;
    let usage = crate::py_help::usage(prog, acts, columns - 2);
    let opts: Vec<Vec<&str>> = acts.iter().filter(|a| !a.opts.is_empty()).map(|a| a.opts.iter().map(|s| s.as_str()).collect()).collect();
    let opt_refs: Vec<&[&str]> = opts.iter().map(|v| v.as_slice()).collect();
    let nargs: Vec<usize> = acts.iter().filter(|a| !a.opts.is_empty())
        .map(|a| match a.nargs { Nargs::Zero => 0, Nargs::One => 1, Nargs::N(n) => n, _ => 1 }).collect();
    let chk = |k: usize, args: &[String]| -> Result<(), CheckErr> {
        for a in args {
            if int_opts.contains(&k) { conv_i64(a)?; }
            if float_opts.contains(&k) { conv_f64(a)?; }
        }
        Ok(())
    };
    let chk_ref: &dyn Fn(usize, &[String]) -> Result<(), CheckErr> = &chk;
    let positionals = ["lvm_file", "label", "config_yaml"];
    let parser = Parser { prog, usage: &usage, help: &help, positionals: &positionals, options: &opt_refs, known: false, nargs: &nargs,
                          check: Some(chk_ref), required: &[] };
    match parser.parse_ex(argv) {
        Ok(p) => Ok(p),
        Err(ParseErr::Exit((c, o, e))) => Err(Fail::Exit(c, o, e)),
        Err(ParseErr::Exception(e)) => Err(Fail::Exc(e)),
    }
}

fn type_name(v: &PyVal) -> Result<String, String> {
    Ok(match v { PyVal::None => "NoneType".into(), o => crate::yaml_edit::py_type_name(o)?.to_string() })
}

/// Python `v == b` for a bool `b`.
fn eq_bool(v: &PyVal, b: bool) -> bool {
    let t = if b { 1.0 } else { 0.0 };
    match v {
        PyVal::Bool(x) | PyVal::NpBool(x) => *x == b,
        PyVal::Int(i) | PyVal::NpInt64(i) => *i as f64 == t,
        PyVal::Float(f) | PyVal::NpFloat64(f) => *f == t,
        _ => false,
    }
}

/// Python `bool(v)`.
fn truthy(v: &PyVal) -> bool {
    match v {
        PyVal::None => false,
        PyVal::Bool(x) | PyVal::NpBool(x) => *x,
        PyVal::Int(i) | PyVal::NpInt64(i) => *i != 0,
        PyVal::Float(f) | PyVal::NpFloat64(f) => *f != 0.0,
        PyVal::Str(s) => !s.is_empty(),
        PyVal::List(l) | PyVal::Tuple(l) => !l.is_empty(),
        PyVal::Dict(d) => !d.is_empty(),
        PyVal::Other(_) => true,
    }
}

fn pynum(v: &PyVal, what: &str) -> Result<PyNum, Fail> {
    match v {
        PyVal::Int(i) | PyVal::NpInt64(i) => Ok(PyNum::Int(*i)),
        PyVal::Bool(b) | PyVal::NpBool(b) => Ok(PyNum::Int(*b as i64)),
        PyVal::Float(f) | PyVal::NpFloat64(f) => Ok(PyNum::Float(*f)),
        _ => Err(unsup(&format!("non-numeric value for {what}"))),
    }
}

fn fnum(v: &PyVal, what: &str) -> Result<f64, Fail> {
    Ok(match pynum(v, what)? { PyNum::Int(i) => i as f64, PyNum::Float(f) => f })
}

/// `v[i]` of a YAML list value.
fn item<'a>(v: &'a PyVal, i: usize) -> Result<&'a PyVal, Fail> {
    match v {
        PyVal::List(l) | PyVal::Tuple(l) => l.get(i).ok_or_else(|| Fail::Exc(format!("IndexError: {} index out of range",
                                                                                if matches!(v, PyVal::List(_)) { "list" } else { "tuple" }))),
        o => Err(Fail::Exc(format!("TypeError: '{}' object is not subscriptable", type_name(o)?))),
    }
}

fn range2(v: &PyVal, what: &str) -> Result<Option<(i64, i64)>, Fail> {
    match v {
        PyVal::None => Ok(None),
        PyVal::List(l) | PyVal::Tuple(l) if l.len() == 2 => match (&l[0], &l[1]) {
            (PyVal::Int(a), PyVal::Int(b)) => Ok(Some((*a, *b))),
            _ => Err(unsup(&format!("{what} that is not two ints"))),
        },
        _ => Err(unsup(&format!("{what} that is not two ints"))),
    }
}

/// `os.path.join(a, b)` for two str components.
fn pjoin(a: &str, b: &str) -> String {
    if b.starts_with('/') || a.is_empty() { b.to_string() } else if a.ends_with('/') { format!("{a}{b}") } else { format!("{a}/{b}") }
}

fn synth(e: SynthError) -> Fail {
    Fail::Exc(match e {
        SynthError::Unsupported(m) => format!("Unsupported: {m}"),
        SynthError::Io(m) | SynthError::Value(m) | SynthError::Type(m) | SynthError::Index(m) | SynthError::Models(m)
        | SynthError::Wls(m) | SynthError::Name(m) => m,
    })
}

/// `np.nanmedian` of a 1-D float64 array (`_nanmedian1d`: NaNs removed, then `np.median`; all NaN gives NaN).
fn nanmedian(a: &[f64]) -> f64 {
    let v: Vec<f64> = a.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() { f64::NAN } else { crate::npcompat::np_median(&v) }
}

/// Column sums of a C-contiguous (nrow, ncol) array: NumPy's axis-0 reduction adds the rows in order.
fn sum_axis0(a: &[f64], nrow: usize, ncol: usize) -> Vec<f64> {
    let mut s = vec![0.0; ncol];
    for r in 0..nrow {
        for c in 0..ncol { s[c] += a[r * ncol + c]; }
    }
    s
}

/// `nanaverage(A, W, axis=0)`: `np.nansum(A*W, axis=0) / ((~np.isnan(A))*W).sum(axis=0)`.
fn nanaverage(a: &[f64], w: &[f64], nrow: usize, ncol: usize) -> Vec<f64> {
    let aw: Vec<f64> = a.iter().zip(w).map(|(x, y)| { let v = x * y; if v.is_nan() { 0.0 } else { v } }).collect();
    let nw: Vec<f64> = a.iter().zip(w).map(|(x, y)| (if x.is_nan() { 0.0 } else { 1.0 }) * y).collect();
    let (n, d) = (sum_axis0(&aw, nrow, ncol), sum_axis0(&nw, nrow, ncol));
    n.iter().zip(&d).map(|(x, y)| x / y).collect()
}

/// `np.std` of a contiguous float64 array (population, pairwise sums).
fn np_std(a: &[f64]) -> f64 {
    let n = a.len() as f64;
    let mean = crate::npcompat::np_sum(a) / n;
    let d: Vec<f64> = a.iter().map(|x| (x - mean) * (x - mean)).collect();
    (crate::npcompat::np_sum(&d) / n).sqrt()
}

fn f2py(x: f64) -> String { crate::npcompat::py_repr_f64(x) }

/// `_dap_yaml(cmd_args)` with `sys.argv[0] = argv0` (basename `prog`), `time.time() = now`, a terminal of
/// `columns` columns and the run seed `run_seed = (base, count)` of `lvmdap.random_seed.run_random_seed`
/// (None: unset). Output goes to stdout/stderr.
pub fn dap_v120_yaml(prog: &str, argv0: &str, cmd_args: &[String], now: f64, columns: usize, run_seed: Option<(u64, u64)>)
                     -> V120YamlResult {
    dap_yaml_variant(Variant::V120, prog, argv0, cmd_args, now, columns, run_seed)
}

/// The `_dap_yaml` copies that share dap_v120's code path. dap.251218, dap.back and dap_joshua differ only in
/// parameters and in the final model and chi-square block, listed per item in `Variant`'s methods.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Variant { V120, V251218, Back, Joshua }

impl Variant {
    fn v120(self) -> bool { self == Variant::V120 }
    /// `n_leg` default when absent from the YAML (11 in dap_v120, 51 in the older copies).
    fn n_leg_default(self) -> i64 { if self.v120() { 11 } else { 51 } }
    /// The `w_Ha` patch of 25.12.02 (missing from dap.back).
    fn w_ha_patch(self) -> bool { self != Variant::Back }
    /// dap.back and dap_joshua: float64 output model, `np.abs` of the line fluxes, plain np.sum, the X_sq_st copies.
    fn old_chi(self) -> bool { matches!(self, Variant::Back | Variant::Joshua) }
    fn dap_ver(self) -> &'static str { if self.v120() { "1.2.0.260421" } else { "1.1.0.251027" } }
}

/// `_dap_yaml` of the given copy (see `dap_v120_yaml`).
pub fn dap_yaml_variant(variant: Variant, prog: &str, argv0: &str, cmd_args: &[String], now: f64, columns: usize,
                        run_seed: Option<(u64, u64)>) -> V120YamlResult {
    let mut hooked = false;
    let mut rng: Option<LegacyRandomState> = None;
    let mut seed = run_seed;
    let outcome = match run(variant, prog, argv0, cmd_args, now, columns, &mut hooked, &mut rng, &mut seed) {
        Ok(()) => Outcome::Exit(0),
        Err(Fail::Exit(code, out, err)) => { print!("{out}"); eprint!("{err}"); Outcome::Exit(code) }
        Err(Fail::Exc(e)) => Outcome::Exception(e),
    };
    V120YamlResult { outcome, hooked, next_draw: rng.as_mut().map(|r| r.random_sample()) }
}

#[allow(clippy::too_many_arguments)]
fn run(variant: Variant, prog: &str, argv0: &str, cmd_args: &[String], now: f64, columns: usize, hooked: &mut bool,
       rng_slot: &mut Option<LegacyRandomState>, run_seed: &mut Option<(u64, u64)>) -> Result<(), Fail> {
    let mut acts = base_acts();
    // option indices (help = 0): debug 1, lvmsim 2, in_rss 3, plot 4
    let p = parse(prog, &acts, columns, cmd_args, &[4], &[])?;
    let pos = p.positionals.clone();
    let sv = |k: usize| p.values[k].as_ref().map(|v| v[0].clone());
    let debug = p.given[1];
    let lvmsim = sv(2).map_or(PyVal::Bool(false), PyVal::Str);
    let in_rss = sv(3).map_or(PyVal::Bool(false), PyVal::Str);
    let plot = match sv(4) { Some(s) => PyVal::NpInt64(conv_i64(&s).ok().unwrap()), None => PyVal::Int(0) };
    let items: Vec<String> = cmd_args.iter().map(|a| py_repr_string(a)).collect::<Result<_, _>>()?;
    println!("[{}]", items.join(", "));
    let mut ns: Vec<(String, PyVal)> = vec![
        ("lvm_file".into(), PyVal::Str(pos[0].clone())), ("label".into(), PyVal::Str(pos[1].clone())),
        ("config_yaml".into(), PyVal::Str(pos[2].clone())), ("debug".into(), PyVal::Bool(debug)),
        ("lvmsim".into(), lvmsim.clone()), ("in_rss".into(), in_rss.clone()), ("plot".into(), plot.clone()),
    ];
    let repr = crate::dap_args::namespace_repr(&ns)?;
    println!("{repr}");
    if !debug {
        *hooked = true;
    } else {
        print!("{}", crate::set_dap_redshift::pprint_str("COMMAND LINE ARGUMENTS")?);
        print!("{}", crate::set_dap_redshift::pprint_str(&format!("{repr}\n"))?);
    }
    let plot_i = match plot { PyVal::NpInt64(i) | PyVal::Int(i) => i, _ => 0 };
    if plot_i == 1 {
        println!("# Visualize fitting...");
        return Err(unsup("plotting (--plot 1: matplotlib TkAgg)"));
    }
    println!("{}", pos[2]);
    let config = crate::pyyaml_load::safe_load_file(&pos[2])?;
    let PyVal::Dict(cfg) = &config else {
        return Err(Fail::Exc(format!("AttributeError: '{}' object has no attribute 'items'", type_name(&config)?)));
    };
    let mut existing: Vec<String> = acts.iter().flat_map(|a| a.opts.clone()).collect();
    for (k, v) in cfg {
        let mut v = v.clone();
        if let PyVal::Str(s) = &v {
            let dir = cfg.iter().find(|(kk, _)| matches!(kk, PyVal::Str(x) if x == "lvmdap_dir")).map(|(_, d)| d)
                .ok_or_else(|| Fail::Exc("KeyError: 'lvmdap_dir'".into()))?;
            let PyVal::Str(d) = dir else {
                return Err(Fail::Exc(format!("TypeError: replace() argument 2 must be str, not {}", type_name(dir)?)));
            };
            v = PyVal::Str(s.replace("..", d));
        }
        let PyVal::Str(key) = k else {
            return Err(Fail::Exc(format!("TypeError: can only concatenate str (not \"{}\") to str", type_name(k)?)));
        };
        let option = format!("--{key}");
        let dest = option.trim_start_matches('-').replace('-', "_");
        if dest.is_empty() {
            return Err(Fail::Exc(format!("ValueError: dest= is required for options like {}", py_repr_string(&option)?)));
        }
        if existing.contains(&option) {
            return Err(Fail::Exc(format!("ArgumentError: argument {option}: conflicting option string: {option}")));
        }
        existing.push(option.clone());
        acts.push(HAct::opt(&[&option], &dest, Nargs::One, None, None, None));
        // Namespace defaults: the first action of a dest sets it
        if !ns.iter().any(|(d, _)| *d == dest) { ns.push((dest, v)); }
    }
    if existing.iter().any(|o| o == "--flux-scale") {
        return Err(Fail::Exc("ArgumentError: argument --flux-scale: conflicting option string: --flux-scale".into()));
    }
    acts.push(HAct::opt(&["--flux-scale"], "flux_scale", Nargs::N(2), None, None, Some("scale of the flux in the input spectrum"))
        .with_metavar_tuple(&["min", "max"]));
    let flux_scale_idx = acts.iter().filter(|a| !a.opts.is_empty()).count() - 1;
    if !ns.iter().any(|(d, _)| d == "flux_scale") { ns.push(("flux_scale".into(), PyVal::List(vec![PyVal::Int(-1), PyVal::Int(1)]))); }
    // second parse: the same command line on the extended parser (its values equal the first parse's, since the
    // YAML options are unknown to the first parser; errors come from the new usage, help and prefixes)
    parse(prog, &acts, columns, cmd_args, &[4], &[flux_scale_idx])?;
    println!("**** adopted arguments****");
    for (_, v) in &ns { py_str(v)?; }
    let get = |name: &str| ns.iter().find(|(d, _)| d == name).map(|(_, v)| v.clone());
    let attr = |name: &str| get(name).ok_or_else(|| Fail::Exc(format!("AttributeError: 'Namespace' object has no attribute '{name}'")));
    let or = |name: &str, d: PyVal| get(name).unwrap_or(d);
    let ny_range = range2(&or("ny_range", PyVal::None), "ny_range")?;
    let nx_range = range2(&or("nx_range", PyVal::None), "nx_range")?;
    let only_integrated = or("only_integrated", PyVal::Bool(false));
    let sky_hack = or("sky_hack", PyVal::Bool(false));
    let mask_to_val = or("mask_to_val", PyVal::Bool(true));
    let auto_redshift = or("auto_redshift", PyVal::Bool(false));
    let auto_z_min = fnum(&or("auto_z_min", PyVal::Float(-0.003)), "auto_z_min")?;
    let auto_z_max = fnum(&or("auto_z_max", PyVal::Float(0.005)), "auto_z_max")?;
    let sn_cut = pynum(&or("SN_CUT", PyVal::Int(3)), "SN_CUT")?;
    let sn_cut_int = fnum(&or("SN_CUT_INT", PyVal::Int(3)), "SN_CUT_INT")?;
    let smooth_size = match or("smooth_size", PyVal::Int(21)) { PyVal::Int(i) if i > 0 => i as usize, _ => return Err(unsup("smooth_size that is not a positive int")) };
    let n_leg = match or("n_leg", PyVal::Int(variant.n_leg_default())) { PyVal::Int(i) => i, _ => return Err(unsup("n_leg that is not an int")) };
    let lvm_file = pos[0].clone();
    // the three readers of the input branches; the pointing table as the reader leaves it (astropy Table)
    let (rss, wl, tab_pt_org) = if !eq_bool(&lvmsim, false) {
        // any --lvmsim string is != False: load_LVMSIM_rss(lvm_file, ny_range=, nx_range=) (m2a=1, flux_scale=1e16)
        println!("# Reading data in the LVM Simulator format...");
        let sim = crate::lvmsim_rss::load_lvmsim_rss(Path::new(&lvm_file), crate::lvmsim_rss::PyNum::I(1),
                                                     crate::lvmsim_rss::PyNum::F(1e16), ny_range, nx_range).map_err(Fail::Exc)?;
        print!("{}", sim.log);
        let wl = match &sim.wl { crate::lvmsim_rss::Wl::F64(v) => v.clone(), _ => return Err(unsup("an integer LVMSIM wavelength grid")) };
        let (nrow, ncol) = sim.flux.shape();
        let arr = |a: &crate::lvmsim_rss::Arr2| match a {
            crate::lvmsim_rss::Arr2::F32 { data, .. } => crate::readers::Arr::F32(data.clone()),
            crate::lvmsim_rss::Arr2::F64 { data, .. } => crate::readers::Arr::F64(data.clone()),
        };
        // LSF_rss_org = 0.0*rss_flux_org (the flux dtype)
        let lsf = match &sim.flux {
            crate::lvmsim_rss::Arr2::F32 { data, .. } => crate::readers::Arr::F32(data.iter().map(|x| x * 0.0).collect()),
            crate::lvmsim_rss::Arr2::F64 { data, .. } => crate::readers::Arr::F64(data.iter().map(|x| x * 0.0).collect()),
        };
        let hv = |k: &str| -> Result<f64, Fail> { match sim.hdr.get(k) {
            Some(crate::pyfits::Value::Float(f)) | Some(crate::pyfits::Value::NpFloat(f)) => Ok(*f),
            Some(crate::pyfits::Value::Int(i)) => Ok(*i as f64),
            _ => Err(unsup("a non-numeric CRVAL1/CDELT1")) } };
        let hi = |k: &str| -> i64 { match sim.hdr.get(k) { Some(crate::pyfits::Value::Int(i)) => *i, _ => 0 } };
        let hdr = crate::readers::HeaderSubset { from_primary: false, crval1: hv("CRVAL1")?, cdelt1: hv("CDELT1")?,
                                                 naxis1: hi("NAXIS1"), naxis2: hi("NAXIS2") };
        let rss = crate::readers::LvmRss { wl: wl.clone(), flux: arr(&sim.flux), eflux: arr(&sim.eflux), hdr, lsf: Some(lsf),
                                           mask: None, nrow, ncol, log: vec![] };
        // read_LVMSIM_PT(lvm_file, 'none', ny_range=ny_range): exposure 666
        let pt = crate::lvmsim_pt::read_lvmsim_pt(Path::new(&lvm_file), 666, ny_range).map_err(Fail::Exc)?;
        if !matches!(pt.fiberid_dtype, ">i8" | "int64") { return Err(unsup("an LVMSIM FIBERID id column that is not int64")); }
        (rss, wl, pt_atable(&pt.table, pt.dec_f32))
    } else if !eq_bool(&in_rss, false) {
        // load_in_rss(lvm_file, ny_range=, nx_range=) with its defaults (nHDU=0)
        println!("# Reading data in a RSS format...");
        let lo = crate::readers::LoadOptions { ny_range, nx_range, ..Default::default() };
        let mut rss = crate::readers::load_in_rss(&pos[0], 0, &lo).map_err(|e| Fail::Exc(e.to_string()))?;
        for l in &rss.log { println!("{l}"); }
        // LSF_rss_org = 0.0*rss_flux_org (the flux dtype)
        rss.lsf = Some(match &rss.flux {
            crate::readers::Arr::F32(v) => crate::readers::Arr::F32(v.iter().map(|x| x * 0.0).collect()),
            crate::readers::Arr::F64(v) => crate::readers::Arr::F64(v.iter().map(|x| x * 0.0).collect()),
            _ => return Err(unsup("integer RSS flux")),
        });
        // try read_MaStar_PT, except: try read_RSS_PT, except: a Table of int ids (bare excepts: any Python
        // exception falls through; a Rust refusal does not)
        let p = Path::new(&lvm_file);
        let refused = |e: &String| e.starts_with("Unsupported");
        let pt = match crate::pt_tables::read_mastar_pt(p, 666, ny_range) {
            Ok(g) => pt_from_gtable(g)?,
            Err(e) if refused(&e) => return Err(Fail::Exc(e)),
            Err(_) => match crate::pt_tables::read_rss_pt(p, 666, ny_range) {
                Ok(g) => pt_from_gtable(g)?,
                Err(e) if refused(&e) => return Err(Fail::Exc(e)),
                Err(_) => {
                    // Table(): id = ID = np.arange(NL); ra = dec = 1.0*id; mask True; fiberid = id; exposure = 1.0*ones
                    let nl = rss.nrow;
                    let ids: Vec<i64> = (0..nl as i64).collect();
                    let fl: Vec<f64> = ids.iter().map(|&i| 1.0 * i as f64).collect();
                    vec![("id".into(), a_plain(GCol::Int(ids.clone(), "int64"))), ("ID".into(), a_plain(GCol::Int(ids.clone(), "int64"))),
                         ("ra".into(), a_plain(GCol::F64(fl.clone(), "float64"))), ("dec".into(), a_plain(GCol::F64(fl, "float64"))),
                         ("mask".into(), a_plain(GCol::Bool(vec![true; nl]))), ("fiberid".into(), a_plain(GCol::Int(ids, "int64"))),
                         ("exposure".into(), a_plain(GCol::F64(vec![1.0; nl], "float64")))]
                }
            },
        };
        let wl = rss.wl.clone();
        (rss, wl, pt)
    } else {
        println!("# Reading data in the LVMCFrame format...");
        // load_LVM_rss tests `sky_hack == True`
        let lo = crate::readers::LoadOptions { m2a: 1.0, ny_range, nx_range, sky_hack: eq_bool(&sky_hack, true), get_lsf: true,
                                               ..Default::default() };
        let rss = crate::readers::load_lvm_rss(&lvm_file, &lo).map_err(|e| Fail::Exc(e.to_string()))?;
        for l in &rss.log { println!("{l}"); }
        let mut wl = rss.wl.clone();
        if crate::npcompat::np_median(&wl) < 1.0 { wl = wl.iter().map(|w| w * 10000000000.0).collect(); }
        let tab_pt_org = crate::readers::read_pt(&lvm_file, "none", false, ny_range).map_err(|e| Fail::Exc(e.to_string()))?;
        println!("# Mean wavelength {}", f2py(crate::npcompat::np_median(&wl)));
        (rss, wl, pt_atable(&tab_pt_org, false))
    };
    let (nrow_org, ncol) = (rss.nrow, rss.ncol);
    let to64 = |a: &crate::readers::Arr| -> Result<Vec<f64>, Fail> { match a {
        crate::readers::Arr::F32(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        crate::readers::Arr::F64(v) => Ok(v.clone()),
        _ => Err(unsup("integer flux arrays")),
    } };
    if !eq_bool(&mask_to_val, true) { return Err(unsup("mask_to_val false (float32 arithmetic on the raw frame)")); }
    // LSF_mean (np.nanmedian of the file's LSF extension / 2.354, or sigma_gas * ones) only feeds tab_el['lsf'],
    // which no later step reads; the except branch needs args.sigma_gas. The older copies use rss_flux.shape[1]
    // there, before rss_flux is assigned
    // fits.open(lvm_file)['LSF'] (the LVM reader's lsf is that extension; the simulator and RSS readers' are zeros)
    let lsf_ext = if !eq_bool(&lvmsim, false) || !eq_bool(&in_rss, false) {
        crate::pyfits::read_hdus_raw(Path::new(&lvm_file)).map_err(|e| Fail::Exc(format!("{e:?}")))?.iter()
            .any(|(h, _)| matches!(h.get("EXTNAME"), Some(crate::pyfits::Value::Str(x)) if x.trim_end().eq_ignore_ascii_case("LSF")))
    } else { rss.lsf.is_some() };
    if !variant.v120() && !lsf_ext {
        return Err(Fail::Exc("UnboundLocalError: cannot access local variable 'rss_flux' where it is not associated with a value".into()));
    }
    println!("# Modifying masked regions with dummy values");
    let repl = crate::local_candidates::replace_nan_inf_with_adjacent_avg::replace_nan_inf_with_adjacent_avg;
    let flux_org = repl(&to64(&rss.flux)?, ncol);
    let mut eflux_org = repl(&to64(&rss.eflux)?, ncol);
    let med_e = nanmedian(&eflux_org);
    for e in eflux_org.iter_mut() { if *e == 0.0 { *e = med_e; } }
    println!("# Reading input fits file finished...");
    let mut flux_scale: Vec<PyVal> = match get("flux_scale").unwrap() { PyVal::List(l) => l, _ => return Err(unsup("non-list flux_scale")) };
    let is_default = |fs: &[PyVal]| -> Result<bool, Fail> { Ok(fs.len() >= 2 && fnum(&fs[0], "flux_scale")? == -1.0 && fnum(&fs[1], "flux_scale")? == 1.0) };
    if flux_scale.len() < 2 { return Err(Fail::Exc("IndexError: list index out of range".into())); }
    if is_default(&flux_scale)? {
        let org = attr("flux_scale_org")?;
        flux_scale[0] = item(&org, 0)?.clone();
        flux_scale[1] = item(&org, 1)?.clone();
    }
    let mask = &pt_mask(&tab_pt_org)?;
    if mask.len() != nrow_org {
        return Err(Fail::Exc(format!("IndexError: boolean index did not match indexed array along axis 0; size of axis is {nrow_org} but size of corresponding boolean axis is {}", mask.len())));
    }
    let rows: Vec<usize> = (0..nrow_org).filter(|&r| mask[r]).collect();
    let nrow = rows.len();
    let pick = |a: &[f64]| -> Vec<f64> { rows.iter().flat_map(|&r| a[r * ncol..(r + 1) * ncol].iter().copied()).collect() };
    let (rss_flux, rss_eflux) = (pick(&flux_org), pick(&eflux_org));
    println!("# Number of spectra to analyze : {nrow}");
    let w0 = 6530.0 * (1.0 + auto_z_min);
    let w1 = 6650.0 * (1.0 + auto_z_max);
    let mask_c: Vec<usize> = (0..ncol).filter(|&c| wl[c] > w0 && wl[c] < w1).collect();
    let mut sn_map = Vec::with_capacity(nrow);
    for r in 0..nrow {
        if mask_c.is_empty() { return Err(Fail::Exc("ValueError: zero-size array to reduction operation fmax which has no identity".into())); }
        let v: Vec<f64> = mask_c.iter().map(|&c| rss_flux[r * ncol + c] / rss_eflux[r * ncol + c]).collect();
        let m = v.iter().copied().filter(|x| !x.is_nan()).fold(f64::NAN, |a, b| if a.is_nan() || b > a { b } else { a });
        sn_map.push(m);
    }
    // dap_v120: SN_CUT/2; the older copies: the literal 3
    let sn_cut_spec = if !variant.v120() { 3.0 } else { match sn_cut { PyNum::Int(i) => i as f64 / 2.0, PyNum::Float(f) => f / 2.0 } };
    let mask_sn: Vec<bool> = sn_map.iter().map(|&s| s > sn_cut_spec).collect();
    let n_sn = mask_sn.iter().filter(|&&b| b).count();
    let sn_txt = if variant.v120() { f2py(sn_cut_spec) } else { "3".to_string() };
    println!("# N.fibers with SN>{sn_txt} [{},{}] : {n_sn}", f2py(w0), f2py(w1));
    let sel: Vec<usize> = if n_sn < 3 { (0..nrow).collect() } else { (0..nrow).filter(|&r| mask_sn[r]).collect() };
    let fsel: Vec<f64> = sel.iter().flat_map(|&r| rss_flux[r * ncol..(r + 1) * ncol].iter().copied()).collect();
    let esel: Vec<f64> = sel.iter().flat_map(|&r| rss_eflux[r * ncol..(r + 1) * ncol].iter().copied()).collect();
    let ns_sel = sel.len();
    let w: Vec<f64> = esel.iter().map(|e| 1.0 / (e * e)).collect();
    let mut m_flux = nanaverage(&fsel, &w, ns_sel, ncol);
    let e2: Vec<f64> = esel.iter().map(|e| e * e / ns_sel as f64).collect();
    let mut e_flux: Vec<f64> = crate::npcompat::nanmedian_axis0(&e2, ncol).iter().map(|x| x.sqrt()).collect();
    let mm = nanmedian(&m_flux);
    for x in m_flux.iter_mut() { if !x.is_finite() { *x = mm; } }
    let me = nanmedian(&e_flux);
    for x in e_flux.iter_mut() { if !x.is_finite() { *x = me; } }
    // m_flux[m_flux <= 0] = e_flux[m_flux < 0] / 1000000.0
    let le: Vec<usize> = (0..ncol).filter(|&c| m_flux[c] <= 0.0).collect();
    let lt: Vec<f64> = (0..ncol).filter(|&c| m_flux[c] < 0.0).map(|c| e_flux[c] / 1000000.0).collect();
    if lt.len() == le.len() {
        for (k, &c) in le.iter().enumerate() { m_flux[c] = lt[k]; }
    } else if lt.len() == 1 {
        for &c in &le { m_flux[c] = lt[0]; }
    } else {
        return Err(Fail::Exc(format!("ValueError: NumPy boolean array indexing assignment cannot assign {} input values to the {} output values where the mask is true", lt.len(), le.len())));
    }
    let (a0, a1) = ((0.25 * ncol as f64) as usize, (0.35 * ncol as f64) as usize);
    let m_flux_median = nanmedian(&m_flux[a0..a1.max(a0)]);
    let m_eflux_median = nanmedian(&e_flux[a0..a1.max(a0)]);
    println!("# m_flux: {}, m_eflux: {} => {}", f2py(m_flux_median), f2py(m_eflux_median), f2py(m_flux_median / m_eflux_median));
    println!("# Number of spectral pixels : {ncol}");
    if is_default(&flux_scale)? {
        let med = crate::npcompat::np_median(&m_flux);
        flux_scale[0] = PyVal::NpFloat64(-0.1 * med.abs());
        flux_scale[1] = PyVal::NpFloat64(3.0 * med.abs() + 10.0 * np_std(&m_flux));
    }
    if eq_bool(&auto_redshift, true) { return Err(unsup("auto_redshift")); }
    let output_path = match attr("output_path")? { PyVal::Str(s) => s, _ => return Err(unsup("non-str output_path")) };
    // os.makedirs(path): FileExistsError (or any OSError) goes to the bare except
    if !Path::new(&output_path).exists() && std::fs::create_dir_all(&output_path).is_ok() {
        println!("# dir {output_path} created");
    } else {
        println!("# dir {output_path} alrady exists");
    }
    let label = pos[1].clone();
    let out = |suffix: &str| pjoin(&output_path, &format!("m_{label}.{suffix}"));
    let (out_file_pt, out_file_fe, out_file_elines, out_file_single) = (out("PT.ecsv"), out("fe.ecsv"), out("elines.txt"), out("single.txt"));
    let (out_file_coeffs, out_file_fit, out_file_ps) = (out("coeffs.txt"), out("output.fits"), out("rsp.txt"));
    let io = |e: crate::pyio::PyIoError| Fail::Exc(format!("{e:?}"));
    if truthy(&attr("clear_outputs")?) {
        crate::pyio::clean_preview_results_files([Path::new(&out_file_ps), Path::new(&out_file_elines), Path::new(&out_file_single),
                                                  Path::new(&out_file_coeffs), Path::new(&out_file_fit)]).map_err(io)?;
        crate::pyio::clean_preview_results_files([Path::new(&out_file_fe), Path::new(&out_file_elines), Path::new(&out_file_single),
                                                  Path::new(&out_file_coeffs), Path::new(&out_file_fit)]).map_err(io)?;
    }
    let seed = crate::pyio::print_time(false, None, true, now);
    let seed = u32::try_from(seed).map_err(|_| unsup("np.random.seed outside [0, 2**32)"))?;
    let rng = rng_slot.insert(LegacyRandomState::new(seed));
    println!("### START RSP fitting the integrated spectrum...");
    let el_file = match attr("emission_lines_file_long")? { PyVal::Str(s) => s, _ => return Err(unsup("non-str emission_lines_file_long")) };
    let tab_el = crate::lines::read_tab_el(&el_file).map_err(|e| Fail::Exc(e.to_string()))?;
    let el_wl: Vec<f32> = tab_el.iter().map(|r| r.wl).collect();
    let mut blended = Vec::with_capacity(tab_el.len());
    for &w in &el_wl {
        // lsf_now = LSF_mean[find_closest_indices(wl__w, wl_el)[0]] (unused afterwards)
        if crate::lines::find_closest_indices(&wl, w as f64).is_empty() {
            return Err(Fail::Exc("IndexError: index 0 is out of bounds for axis 0 with size 0".into()));
        }
        let near = crate::lines::find_closest_indices_different(&el_wl, w);
        let Some(&k) = near.first() else { return Err(Fail::Exc("IndexError: index 0 is out of bounds for axis 0 with size 0".into())) };
        let dist = (w - el_wl[k]).abs();
        let sg = fnum(&attr("sigma_gas")?, "sigma_gas")?;
        blended.push((dist as f64) < 4.0 * sg);
    }
    // the auto_rsp_elines_rnd keyword arguments, in their evaluation order
    let path_of = |name: &str| -> Result<String, Fail> { match attr(name)? { PyVal::Str(s) => Ok(s), _ => Err(unsup(&format!("non-str {name}"))) } };
    let rsp_file = path_of("rsp_file")?;
    let rsp_nl_file = path_of("rsp_nl_file")?;
    let config_file = path_of("config_file")?;
    let w_range = attr("w_range")?;
    let (w_min, w_max) = (fnum(item(&w_range, 0)?, "w_range")?, fnum(item(&w_range, 1)?, "w_range")?);
    let w_range_nl = attr("w_range_nl")?;
    let (nl_min, nl_max) = (fnum(item(&w_range_nl, 0)?, "w_range_nl")?, fnum(item(&w_range_nl, 1)?, "w_range_nl")?);
    let mask_file = path_of("mask_file")?;
    let (fmin, fmax) = (fnum(&flux_scale[0], "flux_scale")?, fnum(&flux_scale[1], "flux_scale")?);
    let elines_file = path_of("emission_lines_file")?;
    let fit_gas = !truthy(&attr("ignore_gas")?);
    let refine_gas = !truthy(&attr("single_gas_fit")?);
    let sigma_gas = fnum(&attr("sigma_gas")?, "sigma_gas")?;
    let set4 = |name: &str| -> Result<[Option<PyNum>; 4], Fail> {
        let v = attr(name)?;
        Ok([Some(pynum(item(&v, 0)?, name)?), Some(pynum(item(&v, 1)?, name)?), Some(pynum(item(&v, 2)?, name)?), Some(pynum(item(&v, 3)?, name)?)])
    };
    let redshift = set4("redshift")?;
    let sigma = set4("sigma")?;
    let av = set4("AV")?;
    let sigma_inst = fnum(&attr("sigma_inst")?, "sigma_inst")?;
    if plot_i != 0 { return Err(unsup("plotting (--plot other than 0)")); }
    let mut base = RspSingleArgs::new(PathBuf::from(&rsp_file), PathBuf::new(), "NOT_USED");
    base.ssp_nl_fit_file = Some(PathBuf::from(&rsp_nl_file));
    base.sigma_inst = Some(sigma_inst);
    base.mask_list = Some(MaskList::File(PathBuf::from(&mask_file)));
    base.min = Some(fmin); base.max = Some(fmax);
    base.w_min = Some(w_min); base.w_max = Some(w_max); base.nl_w_min = Some(nl_min); base.nl_w_max = Some(nl_max);
    base.elines_mask_file = Some(PathBuf::from(&elines_file)); base.fit_gas = fit_gas;
    base.redshift_set = redshift.clone(); base.sigma_set = sigma; base.av_set = av;
    base.plot = Some(plot_i); base.argv0 = argv0.to_string(); base.sn_cut = sn_cut_int;
    let la = LegacyRndArgs { base, config_file: Some(PathBuf::from(&config_file)), spaxel_id: label.clone(), refine_gas,
                             sigma_gas: Some(sigma_gas), out_path: Some(PathBuf::from(&output_path)), lvmdap_dir: None };
    let mut sps: StellarSynthesis = legacy_auto_rsp_elines_rnd(rng, LegacyRnd::V120, &wl, &m_flux, &e_flux, &la, None).map_err(synth)?
        .ok_or_else(|| unsup("auto_rsp_elines_rnd returned without a master"))?;
    println!("#### END RSP fitting the integrated spectrum...");
    sps.fit3d_output_gas_emission(Path::new(&out_file_elines), None, true).map_err(synth)?;
    if truthy(&attr("single_rsp")?) {
        let table = sps.fit3d_output_table.clone();
        crate::stpopsynt::output_single_ssp(Path::new(&out_file_single), table.as_deref().unwrap_or(&[])).map_err(Fail::Exc)?;
        if table.is_none() { return Err(Fail::Exc("AttributeError: 'StellarSynthesis' object has no attribute 'output_table'".into())); }
    } else {
        let sp = sps.spectra.as_ref().ok_or_else(|| unsup("no spectra"))?;
        crate::stpopsynt::output_fits(Path::new(&out_file_fit), &sps.output_spectra_list, &sp.raw_wave, argv0, crate::gas_maps::VERSION, now, now)
            .map_err(Fail::Exc)?;
        sps.output_coeffs_mc(Path::new(&out_file_coeffs), true).map_err(synth)?;
        match sps.output(Path::new(&out_file_ps), true) {
            Ok(()) => {}
            Err(SynthError::Unsupported(m)) => return Err(unsup(&m)),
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
                sps.output(Path::new(&out_file_ps), true).map_err(synth)?;
            }
        }
    }
    crate::dap_tools_rsp::read_coeffs_rsp(&out_file_coeffs).map_err(Fail::Exc)?;
    crate::dap_tools_rsp::read_elines_rsp(&out_file_elines).map_err(Fail::Exc)?;
    crate::read_rsp::read_rsp(&out_file_ps).map_err(Fail::Exc)?;
    if eq_bool(&attr("do_plots")?, true) { return Err(unsup("plotting (do_plots == 1)")); }
    let om = &sps.output_spectra_list;
    if om.len() < 5 || om.iter().any(|r| r.len() != ncol) { return Err(unsup("output_spectra_list shape")); }
    let gas: Vec<f64> = (0..ncol).map(|c| om[0][c] - om[1][c]).collect();
    let smooth = crate::npcompat::median_filter_rows(&gas, ncol, smooth_size);
    let l_smooth = crate::dap_tools_rsp::fit_legendre_polynomial(&wl, &smooth, n_leg).map_err(Fail::Exc)?;
    let m_flux_rss: Vec<f64> = (0..ncol).map(|c| om[0][c] - om[1][c] + l_smooth[c]).collect();
    let m_s_flux_rss: Vec<f64> = (0..ncol).map(|c| om[1][c] + l_smooth[c]).collect();
    let z0 = fnum(item(&attr("redshift")?, 0)?, "redshift")?;
    let vel = vec![0.0 + z0 * C_KMS];
    println!("# Guess Kin param. for NP elines analysis: {} 0.8", crate::np_arrayprint::array_str_f64(&vel));
    let random_state = run_seed.as_mut().map(|(base, count)| { let s = (*base + *count) % (1u64 << 32); *count += 1; s });
    let to = crate::flux_elines::TabOpts { random_state, ..Default::default() };
    let waves: Vec<f64> = el_wl.iter().map(|&w| w as f64).collect();
    let names: Vec<String> = tab_el.iter().map(|r| r.id.clone()).collect();
    // tab_el['blended'] = the 0/1 flags computed above (4 * sigma_gas), replacing the file's
    let el_blended = blended.clone();
    let fe_err = |e: crate::flux_elines::FluxElinesError| match e {
        crate::flux_elines::FluxElinesError::Value(m) => Fail::Exc(format!("ValueError: {m}")),
        crate::flux_elines::FluxElinesError::LinAlg(m) => Fail::Exc(format!("LinAlgError: {m}")),
        crate::flux_elines::FluxElinesError::Unsupported(m) => unsup(&m),
    };
    let (fe_data, meta) = crate::flux_elines::flux_elines_rss_ew_cl(&m_flux_rss, 1, ncol, rss.hdr.crval1, rss.hdr.cdelt1, 5.0, &waves, &names,
                                                                    Some(&el_blended), &vel, &[0.8], Some(&e_flux), Some(&m_s_flux_rss),
                                                                    None, None, 0, &to).map_err(fe_err)?;
    let cards = match meta { crate::flux_elines::NpMetadata::Cards(c) => c, crate::flux_elines::NpMetadata::Names(_) => return Err(unsup("direct names")) };
    let card = |k: &str| cards.iter().rev().find(|c| c.0 == k).map(|c| c.1.clone());
    let mut fe_cols = Vec::with_capacity(fe_data.len());
    for (k, &v) in fe_data.iter().enumerate() {
        let nm = card(&format!("NAME{k}")).ok_or_else(|| Fail::Exc(format!("KeyError: \"Keyword 'NAME{k}' not found.\"")))?;
        let wv = card(&format!("WAVE{k}")).ok_or_else(|| Fail::Exc(format!("KeyError: \"Keyword 'WAVE{k}' not found.\"")))?;
        fe_cols.push((format!("{nm}_{wv}").replace(' ', "_"), crate::astropy_ecsv_write::EcsvCol::F64(vec![v])));
    }
    let mut seen = std::collections::HashSet::new();
    if fe_cols.iter().any(|c| !seen.insert(c.0.clone())) { return Err(Fail::Exc("ValueError: Duplicate column names".into())); }
    crate::astropy_ecsv_write::write_ecsv(Path::new(&out_file_fe), &fe_cols).map_err(Fail::Exc)?;
    // m_tab_PT = Table_mean_rows(tab_PT); m_tab_PT['fiberid'] = [label]
    use crate::strong_priority::{MCol, MData, MTable};
    let col = |name: &str, data: MData| MCol { name: name.into(), data, mask: None };
    let mut mcols = Vec::new();
    for (n, c) in pt_rows(&tab_pt_org, &rows) {
        if c.mask.is_some() { return Err(unsup("masked PT column")); }
        mcols.push(col(&n, match c.data {
            GCol::Int(v, "int64") => MData::I64(v), GCol::Int(_, d) => return Err(unsup(&format!("{d} PT column"))),
            GCol::F64(v, _) => MData::F64(v), GCol::F32(v, _) => MData::F32(v), GCol::Bool(v) => MData::Bool(v),
            GCol::Str(v, _) => MData::Str(v),
        }));
    }
    let t = MTable { len: nrow, cols: mcols };
    let mut m = crate::dap_tools::table_mean_rows(&t).map_err(Fail::Exc)?;
    m.set_column("fiberid", MData::Str(vec![label.clone()]));
    let mut pt_cols = Vec::new();
    for c in &m.cols {
        use crate::astropy_ecsv_write::EcsvCol as E;
        pt_cols.push((c.name.clone(), match &c.data {
            MData::F64(v) => E::F64(v.clone()), MData::I64(v) => E::I64(v.clone()), MData::Bool(v) => E::Bool(v.clone()),
            MData::Str(v) => E::Str(v.clone()), MData::F32(v) => E::F32(v.clone()),
        }));
    }
    crate::astropy_ecsv_write::write_ecsv(Path::new(&out_file_pt), &pt_cols).map_err(Fail::Exc)?;
    if eq_bool(&only_integrated, true) {
        println!("# Only mean spectrum analyzed: END ALL");
        return Ok(());
    }
    phase_b(PhaseB { variant, ns: &ns, rows: &rows, tab_pt_org: &tab_pt_org, rss: &rss, lvm_file: &lvm_file, wl: &wl,
                     rss_flux: &rss_flux, rss_eflux: &rss_eflux, nrow, ncol, output_path: &output_path, label: &label,
                     la, sps, sn_cut, smooth_size, n_leg, tab_el_waves: &waves, tab_el_names: &names, blended: &blended,
                     run_seed, now, rng })
}

/// `fits.PrimaryHDU(header=h)` without data, as written in an HDUList with extensions: SIMPLE, BITPIX = 8 and
/// NAXIS = 0 with astropy's standard comments, then `h` after `Header.strip()` (NAXISn up to the old NAXIS,
/// TFIELDS-dependent keys, SIMPLE, XTENSION, BITPIX, NAXIS, EXTEND, PCOUNT, GCOUNT, GROUPS, BSCALE, BZERO, TFIELDS,
/// first occurrences). EXTEND = True (no comment) goes back after NAXIS when the extensions are written.
fn primary_hdu_header(h: &crate::pyfits::Header) -> Result<crate::pyfits::Header, Fail> {
    use crate::pyfits::{Card, Value as V};
    let fe = |e: crate::pyfits::FitsError| Fail::Exc(format!("{e:?}"));
    let mut orig = h.clone();
    let num = |h: &crate::pyfits::Header, k: &str| match h.get(k) { Some(V::Int(i)) => *i, _ => 0 };
    let (naxis, tfields) = (num(&orig, "NAXIS"), num(&orig, "TFIELDS"));
    for i in 1..=naxis { orig.remove(&format!("NAXIS{i}"), true).map_err(fe)?; }
    for name in ["TFORM", "TSCAL", "TZERO", "TNULL", "TTYPE", "TUNIT", "TDISP", "TDIM", "THEAP", "TBCOL"] {
        for i in 1..=tfields { orig.remove(&format!("{name}{i}"), true).map_err(fe)?; }
    }
    for name in ["SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT", "GCOUNT", "GROUPS", "BSCALE", "BZERO", "TFIELDS"] {
        orig.remove(name, true).map_err(fe)?;
    }
    let mut cards = vec![Card::new("SIMPLE", V::Bool(true), "conforms to FITS standard"), Card::new("BITPIX", V::Int(8), "array data type"),
                         Card::new("NAXIS", V::Int(0), "number of array dimensions"), Card::new("EXTEND", V::Bool(true), "")];
    cards.extend(orig.cards);
    Ok(crate::pyfits::Header { cards })
}

/// A read_MaStar_PT / read_RSS_PT table as an astropy Table: every column in the reader's order. FITS
/// big-endian dtypes are named by kind and size (the values and the written tables do not depend on byte order).
fn pt_from_gtable(g: crate::pt_tables::GTable) -> Result<ATable, Fail> {
    g.into_iter().map(|(n, c)| {
        let d = |x: &str| x.trim_start_matches(['<', '>', '=', '|']).to_string();
        let c = match c {
            GCol::Int(v, t) => GCol::Int(v, match d(t).as_str() { "i8" | "int64" => "int64", "i4" | "int32" => "int32",
                                                                    "i2" | "int16" => "int16", o => return Err(unsup(&format!("PT column dtype {o}"))) }),
            GCol::F64(v, _) => GCol::F64(v, "float64"),
            GCol::F32(v, _) => GCol::F32(v, "float32"),
            o => o,
        };
        Ok((n, a_plain(c)))
    }).collect()
}

/// read_PT / read_LVMSIM_PT's table (id, ra, dec, mask, fiberid, exposure; dec float32 for the simulator).
fn pt_atable(pt: &crate::readers::PtTable, dec_f32: bool) -> ATable {
    vec![("id".into(), a_plain(GCol::Str(pt.id.clone(), pt.id_width))),
         ("ra".into(), a_plain(GCol::F64(pt.ra.clone(), "float64"))),
         ("dec".into(), a_plain(if dec_f32 { GCol::F32(pt.dec.iter().map(|&x| x as f32).collect(), "float32") }
                                else { GCol::F64(pt.dec.clone(), "float64") })),
         ("mask".into(), a_plain(GCol::Bool(pt.mask.clone()))),
         ("fiberid".into(), a_plain(GCol::Int(pt.fiberid.clone(), "int64"))),
         ("exposure".into(), a_plain(GCol::Int(pt.exposure.clone(), "int64")))]
}

/// `tab_PT_org['mask']` used as a boolean index.
fn pt_mask(t: &ATable) -> Result<Vec<bool>, Fail> {
    match &tcol(t, "mask")?.data { GCol::Bool(m) => Ok(m.clone()), c => Err(unsup(&format!("PT mask of dtype {}", c.dtype()))) }
}

/// `tab_PT_org[tab_PT_org['mask']]` (rows already selected).
fn pt_rows(t: &ATable, rows: &[usize]) -> ATable {
    let ix: Vec<isize> = rows.iter().map(|&r| r as isize).collect();
    t.iter().map(|(n, c)| (n.clone(), c.take(&ix))).collect()
}

/// The phase A state that `_dap_yaml` keeps using after `only_integrated`.
struct PhaseB<'a> {
    variant: Variant,
    ns: &'a [(String, PyVal)], rows: &'a [usize], tab_pt_org: &'a ATable, rss: &'a crate::readers::LvmRss,
    lvm_file: &'a str, wl: &'a [f64], rss_flux: &'a [f64], rss_eflux: &'a [f64], nrow: usize, ncol: usize,
    output_path: &'a str, label: &'a str, la: LegacyRndArgs, sps: StellarSynthesis, sn_cut: PyNum, smooth_size: usize,
    n_leg: i64, tab_el_waves: &'a [f64], tab_el_names: &'a [String], blended: &'a [bool],
    run_seed: &'a mut Option<(u64, u64)>, now: f64, rng: &'a mut LegacyRandomState,
}

use crate::pt_tables::GCol;
use crate::read_dap::{ACol, ATable};
use crate::fits_table::OutCol;

fn a_plain(data: GCol) -> ACol { ACol::plain(data) }

/// NumPy `<U{n}` width of a list of str (`np.array(list)`, minimum 1).
fn str_width(v: &[String]) -> usize { v.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1) }

/// A table read by read_coeffs_RSP / read_elines_RSP as an astropy Table (`str_w`: the `<U` width of text columns).
fn mtable_to_atable(t: &crate::strong_priority::MTable, str_w: usize) -> Result<ATable, Fail> {
    use crate::strong_priority::MData;
    t.cols.iter().map(|c| {
        if c.mask.is_some() { return Err(unsup("masked text-file column")); }
        Ok((c.name.clone(), a_plain(match &c.data {
            MData::F64(v) => GCol::F64(v.clone(), "float64"), MData::F32(v) => GCol::F32(v.clone(), "float32"),
            MData::I64(v) => GCol::Int(v.clone(), "int64"), MData::Bool(v) => GCol::Bool(v.clone()),
            MData::Str(v) => GCol::Str(v.clone(), str_w),
        })))
    }).collect()
}

/// `fits.BinTableHDU(table, name=...)` columns.
fn atable_out(t: &ATable) -> Result<Vec<(String, OutCol)>, Fail> {
    t.iter().map(|(n, c)| {
        let m = c.mask.clone();
        if c.unit.is_some() || c.description.is_some() { return Err(unsup("table column with unit/description")); }
        Ok((n.clone(), match &c.data {
            GCol::F64(v, _) => OutCol::F64(v.clone(), m),
            GCol::F32(v, _) => OutCol::F32(v.clone(), m),
            GCol::Bool(v) => OutCol::Bool(v.clone(), m),
            GCol::Int(v, "int64") => OutCol::I64(v.clone(), m),
            GCol::Int(v, "int32") => OutCol::I32(v.iter().map(|&x| x as i32).collect(), m),
            GCol::Int(v, "int16") => OutCol::I16(v.iter().map(|&x| x as i16).collect(), m),
            GCol::Int(_, d) => return Err(unsup(&format!("{d} table column"))),
            GCol::Str(v, w) => { if m.is_some() { return Err(unsup("masked text column")); } OutCol::TextW(v.clone(), *w) }
        }))
    }).collect()
}

fn gcol_f64(c: &ACol, what: &str) -> Result<Vec<f64>, Fail> {
    if c.mask.as_ref().is_some_and(|m| m.iter().any(|&x| x)) { return Err(unsup(&format!("masked values in {what}"))); }
    match &c.data {
        GCol::F64(v, _) => Ok(v.clone()), GCol::F32(v, _) => Ok(v.iter().map(|&x| x as f64).collect()),
        GCol::Int(v, _) => Ok(v.iter().map(|&x| x as f64).collect()),
        _ => Err(unsup(&format!("non-numeric {what}"))),
    }
}

fn tcol<'a>(t: &'a ATable, n: &str) -> Result<&'a ACol, Fail> { crate::read_dap::col(t, n).map_err(Fail::Exc) }

fn add_col0(t: &mut ATable, name: &str, data: GCol) -> Result<(), Fail> {
    let n = crate::read_dap::nrows(t);
    if !t.is_empty() && data.len() != n { return Err(Fail::Exc("ValueError: Inconsistent data column lengths".into())); }
    t.insert(0, (name.to_string(), a_plain(data)));
    Ok(())
}

/// `tab[name] = data` (replace or append).
fn set_col(t: &mut ATable, name: &str, data: GCol) {
    match t.iter_mut().find(|c| c.0 == name) { Some(c) => c.1 = a_plain(data), None => t.push((name.to_string(), a_plain(data))) }
}

/// `np.nansum(a, axis=1)` of a C-contiguous (nrow, ncol) array: NaN -> 0, pairwise row sums.
fn nansum_rows<T: crate::npcompat::Real>(a: &[T], ncol: usize) -> Vec<T> {
    a.chunks_exact(ncol).map(|r| {
        let v: Vec<T> = r.iter().map(|&x| if x.is_nan() { T::ZERO } else { x }).collect();
        crate::npcompat::pairwise_sum(&v)
    }).collect()
}

/// `np.nanmean` of a 1-D float64 array.
fn nanmean(a: &[f64]) -> f64 {
    let v: Vec<f64> = a.iter().map(|&x| if x.is_nan() { 0.0 } else { x }).collect();
    let cnt = a.iter().filter(|x| !x.is_nan()).count();
    crate::npcompat::pairwise_sum(&v) / cnt as f64
}

/// `np.nanmedian` of float32 values (the even-count mean in float32: `(a + b) / 2`).
fn nanmedian_f32(a: &[f32]) -> f32 {
    let mut v: Vec<f32> = a.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() { return f32::NAN; }
    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// `get_X_sq_out_mod(wave, data, wmin, wmax)` on the float32 (9, nw) average model: every operation in float32.
fn x_sq_out_mod_f32(wave: &[f64], d: &[f32], nw: usize, wmin: f64, wmax: f64) -> [f32; 3] {
    let sel: Vec<usize> = (0..nw).filter(|&i| wave[i] > wmin && wave[i] < wmax).collect();
    let row = |r: usize| &d[r * nw..(r + 1) * nw];
    let (d0, d1, d6, d8) = (row(0), row(1), row(6), row(8));
    let denom = sel.len() as i64 - 3 - 1;
    let term = |f: &dyn Fn(usize) -> f32| -> f32 {
        let t: Vec<f32> = sel.iter().map(|&i| { let v = f(i); (v * v) / d0[i].abs() }).collect();
        (crate::npcompat::pairwise_sum(&t) as f64 / denom as f64) as f32
    };
    [term(&|i| d0[i]), term(&|i| d0[i] - d8[i]), term(&|i| d0[i] - (d6[i] + d1[i]))]
}

/// Python `float(str)` for the wavelength suffixes of column names.
fn py_float(s: &str) -> Result<f64, Fail> {
    s.trim().parse::<f64>().map_err(|_| Fail::Exc(format!("ValueError: could not convert string to float: {}", py_repr_string(s).unwrap_or_default())))
}

fn output_with_fallback(sps: &mut StellarSynthesis, path: &Path, write_header: bool) -> Result<(), Fail> {
    match sps.output(path, write_header) {
        Ok(()) => Ok(()),
        Err(SynthError::Unsupported(m)) => Err(unsup(&m)),
        Err(_) => {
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
            sps.output(path, write_header).map_err(synth)
        }
    }
}

/// The token width of read_elines_RSP's string array: every token of every kept `id_fib + ' ' + line` row.
fn elines_token_width(path: &str) -> Result<usize, Fail> {
    let text = std::fs::read_to_string(path).map_err(|e| Fail::Exc(format!("OSError: {e}")))?;
    let mut id_fib = String::from("0");
    let mut w = 0;
    for line in text.split_inclusive('\n') {
        if line.starts_with('#') {
            id_fib = line.split_whitespace().nth(1).unwrap_or("").to_string();
            continue;
        }
        let first = line.split_whitespace().next().unwrap_or("");
        if first == "eline" || first == "poly1d" {
            let row = format!("{id_fib} {line}");
            w = w.max(row.split_whitespace().map(|t| t.chars().count()).max().unwrap_or(0));
        }
    }
    Ok(w.max(1))
}

fn kin_err(e: crate::kin_elines::KinError) -> Fail { Fail::Exc(format!("Unsupported: kin_rss_elines_main error {e:?}")) }

fn phase_b(mut b: PhaseB) -> Result<(), Fail> {
    let (nrow, ncol, wl) = (b.nrow, b.ncol, b.wl);
    let get = |name: &str| b.ns.iter().find(|(d, _)| d == name).map(|(_, v)| v.clone());
    let or = |name: &str, d: PyVal| get(name).unwrap_or(d);
    let int_opt = |name: &str, d: i64| -> Result<i64, Fail> {
        match or(name, PyVal::Int(d)) { PyVal::Int(i) => Ok(i), _ => Err(unsup(&format!("non-int {name}"))) } };
    let kin_fixed = int_opt("kin_fixed", 2)?;
    let n_mc = int_opt("N_MC", 20)?;
    let n_loops = int_opt("n_loops", 5)?;
    let dump_model = or("dump_model", PyVal::Bool(false));
    for l in ["##############################################", "# End fitting the integrated spectrum ########",
              "##############################################", "\n", "##############################################",
              "# Start fitting full RSS spectra  with RSPs ##", "##############################################"] { println!("{l}"); }
    let outb = |s: &str| pjoin(b.output_path, &format!("{}.{s}", b.label));
    let (o_fe, o_el, o_kel, o_single) = (outb("fe.txt"), outb("elines.txt"), outb("kel.txt"), outb("single.txt"));
    let (o_coeffs, o_fit, o_ps, o_dap) = (outb("coeffs.txt"), outb("output.fits.gz"), outb("rsp.txt"), outb("dap.fits.gz"));
    let io = |e: crate::pyio::PyIoError| Fail::Exc(format!("{e:?}"));
    if truthy(&get("clear_outputs").ok_or_else(|| Fail::Exc("AttributeError: 'Namespace' object has no attribute 'clear_outputs'".into()))?) {
        let (e, s, c, f) = (Path::new(&o_el), Path::new(&o_single), Path::new(&o_coeffs), Path::new(&o_fit));
        for first in [&o_ps, &o_fe, &o_dap, &o_kel] {
            crate::pyio::clean_preview_results_files([Path::new(first), e, s, c, f]).map_err(io)?;
        }
    }
    // the per-fibre loop (is_guided_sigma is False)
    let mut model_rows: Vec<Vec<Vec<f64>>> = Vec::with_capacity(nrow);
    let mut zz = PyNum::Float(0.0);
    let ns_m1 = nrow as i64 - 1;
    let mut sps = b.sps;
    let rng_ref: &mut LegacyRandomState = b.rng;
    for i in 0..nrow {
        println!("\n# ID {i}/{ns_m1} ===============================================\n");
        // args.redshift[0] / sigma[0] / AV[0] = SPS.best_*; cf.redshift/sigma/AV are overwritten from the sets
        // inside auto_rsp_elines_single_main before any read
        b.la.base.redshift_set[0] = Some(sps.best_redshift.clone());
        b.la.base.sigma_set[0] = Some(sps.best_sigma.clone());
        b.la.base.av_set[0] = Some(sps.best_av.clone());
        zz = sps.best_redshift.clone();
        b.la.base.sn_cut = b.sn_cut.f();
        b.la.base.y_ratio = None;
        b.la.spaxel_id = format!("{}_{i}", b.label);
        let (f, ef) = (&b.rss_flux[i * ncol..(i + 1) * ncol], &b.rss_eflux[i * ncol..(i + 1) * ncol]);
        if let Some(new) = legacy_auto_rsp_elines_rnd(rng_ref, LegacyRnd::V120, wl, f, ef, &b.la, Some(&mut sps)).map_err(synth)? {
            sps = new;
        }
        sps.fit3d_output_gas_emission(Path::new(&o_el), Some(crate::gas_output::SpecId::One(i as i64)), true).map_err(synth)?;
        sps.output_coeffs_mc(Path::new(&o_coeffs), i == 0).map_err(synth)?;
        output_with_fallback(&mut sps, Path::new(&o_ps), i == 0)?;
        model_rows.push(sps.output_spectra_list.clone());
    }
    let k = model_rows.first().map_or(0, |r| r.len());
    if k < 5 || model_rows.iter().any(|r| r.len() != k || r.iter().any(|x| x.len() != ncol)) {
        return Err(unsup("output_spectra_list shapes that do not stack to (n, ns, nw) with n >= 5"));
    }
    // model_spectra = np.array(model_spectra).transpose(1, 0, 2): plane p, fibre i
    let mut ms: Vec<Vec<f64>> = (0..k).map(|p| model_rows.iter().flat_map(|r| r[p].iter().copied()).collect()).collect();
    let gas: Vec<f64> = ms[0].iter().zip(&ms[1]).map(|(a, c)| a - c).collect();
    let mut l_smooth = vec![0.0; nrow * ncol];
    let mut ok = true;
    for r in 0..nrow {
        let sm = crate::npcompat::median_filter_rows(&gas[r * ncol..(r + 1) * ncol], ncol, b.smooth_size);
        match crate::dap_tools_rsp::fit_legendre_polynomial(wl, &sm, b.n_leg) {
            Ok(v) => l_smooth[r * ncol..(r + 1) * ncol].copy_from_slice(&v),
            Err(e) => {
                // the older copies have no try here: the exception propagates
                if !b.variant.v120() { return Err(unsup(&format!("an exception in the gas smoothing without try ({e})"))); }
                ok = false; break;
            }
        }
    }
    if !ok {
        println!("# Warning: something went wrong with the smoothing of the gas spectra, no smooth applied");
        l_smooth = gas.iter().map(|x| x * 0.0).collect();
    }
    for j in 0..nrow * ncol {
        ms[2][j] += l_smooth[j];
        ms[3][j] = ms[0][j] - (ms[1][j] + l_smooth[j]);
        ms[4][j] = ms[0][j] - ms[2][j];
    }
    let rsp = crate::read_rsp::read_rsp(&o_ps).map_err(Fail::Exc)?;
    let mut tab_rsp: ATable = rsp.cols.iter().map(|(n, c)| (n.clone(), a_plain(c.clone()))).collect();
    let mut tab_coeffs = mtable_to_atable(&crate::dap_tools_rsp::read_coeffs_rsp(&o_coeffs).map_err(Fail::Exc)?, 1)?;
    let mut tab_elines = mtable_to_atable(&crate::dap_tools_rsp::read_elines_rsp(&o_el).map_err(Fail::Exc)?, elines_token_width(&o_el)?)?;
    // tab_PT['id'].value: text (its <U width) or int64
    let tab_pt_rows = pt_rows(b.tab_pt_org, b.rows);
    let pt_id_col = tcol(&tab_pt_rows, "id")?.data.clone();
    let pt_ids: Vec<String> = match &pt_id_col {
        GCol::Str(v, _) => v.clone(), GCol::Int(v, "int64") => v.iter().map(|x| x.to_string()).collect(),
        c => return Err(unsup(&format!("PT id column of dtype {}", c.dtype()))),
    };
    // [tab_PT['id'].value[id_fib] for ...] added as a column: np.array of the picked scalars
    let ids_for = |t: &ATable| -> Result<GCol, Fail> {
        let GCol::Int(v, _) = &tcol(t, "id_fib")?.data else { return Err(unsup("non-int id_fib")) };
        let n = pt_ids.len() as i64;
        let idx: Vec<usize> = v.iter().map(|&k| {
            let j = if k < 0 { k + n } else { k };
            if j < 0 || j >= n { return Err(Fail::Exc(format!("IndexError: index {k} is out of bounds for axis 0 with size {n}"))); }
            Ok(j as usize)
        }).collect::<Result<_, _>>()?;
        if idx.is_empty() { return Err(unsup("no rows to label (np.array([]) is float64)")); }
        Ok(match &pt_id_col {
            GCol::Str(s, _) => { let p: Vec<String> = idx.iter().map(|&j| s[j].clone()).collect(); let w = str_width(&p); GCol::Str(p, w) }
            GCol::Int(s, d) => GCol::Int(idx.iter().map(|&j| s[j]).collect(), d),
            _ => unreachable!(),
        })
    };
    let id_el = ids_for(&tab_elines)?;
    add_col0(&mut tab_elines, "id", id_el)?;
    for l in ["##############################################", "# End fitting full RSS spectra with RSPs #####",
              "##############################################", "\n", "#####################################################",
              "# START: Flux_elines analysis on full RSS spectra ###", "#####################################################"] { println!("{l}"); }
    let GCol::Str(models, _) = &tcol(&tab_elines, "model")?.data else { return Err(unsup("non-text model column")) };
    let keep: Vec<bool> = models.iter().map(|m| m == "eline").collect();
    tab_elines = crate::read_dap::filter_rows(&tab_elines, &keep);
    let el_wl = gcol_f64(tcol(&tab_elines, "wl")?, "wl")?;
    let mut a_wl: Vec<f64> = el_wl.clone();
    a_wl.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    a_wl.dedup_by(|x, y| x == y || (x.is_nan() && y.is_nan()));
    if a_wl.iter().any(|x| x.is_nan()) { return Err(unsup("NaN emission-line wavelengths")); }
    for l in ["#####################", "# START: Ord. ELINES table ###", "#####################"] { println!("{l}"); }
    let mut tab_pe_ord: ATable = vec![("id".into(), a_plain(pt_id_col.clone()))];
    for &wl_now in &a_wl {
        if wl_now > 0.0 {
            let sel: Vec<bool> = el_wl.iter().map(|&x| x == wl_now).collect();
            let now = crate::read_dap::filter_rows(&tab_elines, &sel);
            let suffix = crate::npcompat::py_repr_f64(wl_now);
            let mut tmp: ATable = Vec::new();
            for c in ["id", "flux", "e_flux", "disp", "e_disp", "vel", "e_vel"] {
                let col = tcol(&now, c)?.clone();
                tmp.push((if c == "id" { c.to_string() } else { format!("{c}_{suffix}") }, col));
            }
            tab_pe_ord = crate::read_dap::join_left(&tab_pe_ord, &tmp, "id").map_err(Fail::Exc)?;
        }
    }
    // sort_table_by_id: a dict of the reference ids (int ids compare as their decimal text)
    let ord_ids: Vec<String> = match &tcol(&tab_pe_ord, "id")?.data {
        GCol::Str(v, _) => v.clone(), GCol::Int(v, _) => v.iter().map(|x| x.to_string()).collect(),
        _ => return Err(unsup("id column that is neither text nor int")),
    };
    let order = crate::dap_tools::sort_table_by_id(&ord_ids, &pt_ids).map_err(Fail::Exc)?;
    let ix: Vec<isize> = order.iter().map(|&i| i as isize).collect();
    tab_pe_ord = tab_pe_ord.iter().map(|(n, c)| (n.clone(), c.take(&ix))).collect();
    for l in ["####################", "# END:  Ord. ELINES table ###", "####################"] { println!("{l}"); }
    if a_wl.is_empty() { return Err(Fail::Exc("ValueError: attempt to get argmin of an empty sequence".into())); }
    let mut iha = 0;
    for (j, &x) in a_wl.iter().enumerate() { if (x - 6562.68).abs() < (a_wl[iha] - 6562.68).abs() { iha = j; } }
    let mut w_ha = a_wl[iha];
    if b.variant.w_ha_patch() && (w_ha - 6562.85).abs() > 3.0 { w_ha = 6562.85; }
    let wha_s = crate::npcompat::py_repr_f64(w_ha);
    println!("# WAVELENGTH Ha : {wha_s}");
    let key_err = |k: String| Fail::Exc(format!("KeyError: {}", py_repr_string(&k).unwrap_or_default()));
    let vel_ha = gcol_f64(tcol(&tab_pe_ord, &format!("vel_{wha_s}")).map_err(|_| key_err(format!("vel_{wha_s}")))?, "vel")?;
    let disp_ha = gcol_f64(tcol(&tab_pe_ord, &format!("disp_{wha_s}")).map_err(|_| key_err(format!("disp_{wha_s}")))?, "disp")?;
    let (vel_mean, disp_mean) = (nanmean(&vel_ha), nanmean(&disp_ha));
    let mut vel_yx = vec![0.0 + vel_mean; nrow];
    println!("# ELINES Ha kinematics parameters: #");
    println!("# vel_mean: {} #", crate::npcompat::py_repr_f64(vel_mean));
    println!("# disp_mean: {} #", crate::npcompat::py_repr_f64(disp_mean));
    for (ii, &v) in vel_ha.iter().enumerate() {
        if ii < nrow { vel_yx[ii] = if v.is_finite() { v } else { vel_mean }; }
        else if !v.is_finite() { return Err(Fail::Exc(format!("IndexError: index {ii} is out of bounds for axis 0 with size {nrow}"))); }
    }
    // the flux_elines analysis of the gas spectra of every fibre
    let gas_l: Vec<f64> = (0..nrow * ncol).map(|j| ms[0][j] - ms[1][j] - l_smooth[j]).collect();
    let random_state = b.run_seed.as_mut().map(|(base, count)| { let s = (*base + *count) % (1u64 << 32); *count += 1; s });
    let to = crate::flux_elines::TabOpts { random_state, ..Default::default() };
    let fe_err = |e: crate::flux_elines::FluxElinesError| match e {
        crate::flux_elines::FluxElinesError::Value(m) => Fail::Exc(format!("ValueError: {m}")),
        crate::flux_elines::FluxElinesError::LinAlg(m) => Fail::Exc(format!("LinAlgError: {m}")),
        crate::flux_elines::FluxElinesError::Unsupported(m) => unsup(&m),
    };
    let (fe_data, meta) = crate::flux_elines::flux_elines_rss_ew_cl(&gas_l, nrow, ncol, b.rss.hdr.crval1, b.rss.hdr.cdelt1, 5.0,
        b.tab_el_waves, b.tab_el_names, Some(b.blended), &vel_yx, &vec![disp_mean; nrow], Some(b.rss_eflux), Some(&ms[1]), None, None, 0, &to)
        .map_err(fe_err)?;
    let crate::flux_elines::NpMetadata::Cards(cards) = meta else { return Err(unsup("direct names")) };
    let card = |k: &str| cards.iter().rev().find(|c| c.0 == k).map(|c| c.1.clone());
    let nfe = fe_data.len() / nrow.max(1);
    let mut tab_fe: ATable = Vec::new();
    let (mut cb, mut cr, mut ci) = (Vec::new(), Vec::new(), Vec::new());
    for kk in 0..nfe {
        let nm = card(&format!("NAME{kk}")).ok_or_else(|| Fail::Exc(format!("KeyError: \"Keyword 'NAME{kk}' not found.\"")))?;
        let wv = card(&format!("WAVE{kk}")).ok_or_else(|| Fail::Exc(format!("KeyError: \"Keyword 'WAVE{kk}' not found.\"")))?;
        let name = format!("{nm}_{wv}").replace(' ', "_");
        let wave_now = py_float(&wv)?;
        if wave_now < 5755.0 { cb.push(name.clone()); }
        if wave_now >= 5755.0 && wave_now < 7545.0 { cr.push(name.clone()); }
        if wave_now >= 7545.0 { ci.push(name.clone()); }
        if tab_fe.iter().any(|c: &(String, ACol)| c.0 == name) { return Err(Fail::Exc("ValueError: Duplicate column names".into())); }
        tab_fe.push((name, a_plain(GCol::F64(fe_data[kk * nrow..(kk + 1) * nrow].to_vec(), "float64"))));
    }
    let pick = |names: &[String]| -> Result<ATable, Fail> { names.iter().map(|n| Ok((n.clone(), tcol(&tab_fe, n)?.clone()))).collect() };
    let (mut tab_fe_b, mut tab_fe_r, mut tab_fe_i) = (pick(&cb)?, pick(&cr)?, pick(&ci)?);
    for l in ["##################################################", "# END Flux_elines analysis on full RSS spectra ###",
              "##################################################", "#####################################################",
              "# START: KIN_ELINES analysis on full RSS spectra ###", "#####################################################"] { println!("{l}"); }
    let vel_map = gcol_f64(tcol(&tab_fe, &format!("vel_Halpha_{wha_s}")).map_err(|_| key_err(format!("vel_Halpha_{wha_s}")))?, "vel")?;
    let vel_hr = (if b.variant.v120() { 5.0 } else { 3.0 }) * crate::npcompat::nanstd_rows(&vel_map, vel_map.len().max(1))[0];
    let (vel_min, vel_max) = (vel_mean - vel_hr, vel_mean + vel_hr);
    let sigma_map = gcol_f64(tcol(&tab_fe, &format!("disp_Halpha_{wha_s}")).map_err(|_| key_err(format!("disp_Halpha_{wha_s}")))?, "disp")?;
    let disp_sigma = crate::npcompat::nanstd_rows(&sigma_map, sigma_map.len().max(1))[0];
    // sigma bounds: dap_v120 (mean - 0.5 sd, mean + 2.5 sd); the older copies (mean - 1.5 sd, mean + 1.5 sd)
    let (lo_k, hi_k) = if b.variant.v120() { (0.5, 2.5) } else { (1.5, 1.5) };
    let n_sys = match sps.config.n_systems { PyNum::Int(i) => i, PyNum::Float(_) => return Err(unsup("float n_systems")) };
    for i_s in 0..n_sys.max(0) as usize {
        let syst = sps.config.systems.get(i_s).ok_or_else(|| Fail::Exc("IndexError: list index out of range".into()))?.clone();
        let z_fact = 1.0 + vel_mean / C_KMS;
        let (w_min, w_max) = (syst.start_w.clone(), syst.end_w.clone());
        let w_min_corr = (w_min.f() * z_fact).trunc();
        let w_max_corr = (w_max.f() * z_fact).trunc();
        let mut elcf = sps.config.systems_config.get(i_s).ok_or_else(|| Fail::Exc("IndexError: list index out of range".into()))?.clone();
        for (pi, g, lo, hi) in [(3usize, vel_mean, vel_min, vel_max), (2, disp_mean, disp_mean - lo_k * disp_sigma, disp_mean + hi_k * disp_sigma)] {
            elcf.guess[0][pi] = g; elcf.to_fit[0][pi] = true; elcf.lower[0][pi] = lo; elcf.upper[0][pi] = hi; elcf.links[0][pi] = -1;
        }
        sps.config.systems_config[i_s] = elcf.clone();
        let sel = crate::pyio::trim_waves(wl, Some((w_min_corr, w_max_corr)));
        let cols: Vec<usize> = (0..ncol).filter(|&c| sel[c]).collect();
        let nsel = cols.len();
        let mut sec_flux: Vec<f64> = (0..nrow).flat_map(|r| cols.iter().map(move |&c| r * ncol + c)).map(|j| gas_l[j]).collect();
        let mut sec_eflux: Vec<f64> = (0..nrow).flat_map(|r| cols.iter().map(move |&c| r * ncol + c)).map(|j| b.rss_eflux[j]).collect();
        let wl_sel: Vec<f64> = cols.iter().map(|&c| wl[c]).collect();
        let prefix = format!("{}_{}", fmt_pynum(&w_min), fmt_pynum(&w_max));
        let m_str = if elcf.types.len() > 1 { "models" } else { "model" };
        println!("# analyzing {} {m_str} in {} wavelength range", elcf.types.len(), prefix.replace('_', "-"));
        let o = crate::kin_elines::KinRssOpts { run_mode: "BOTH".into(), guided: !b.variant.v120(), memo: false, vel_fixed: Some(kin_fixed),
            sigma_fixed: Some(kin_fixed), n_mc, n_loops, scale_ini: 0.15, redefine_max: false, max_factor: 2.0, redefine_min: false,
            min_factor: 0.012, verbose: false };
        let maps = crate::kin_elines::GuideMaps { vel: Some(&vel_map), vel_mask: None, sigma: Some(&sigma_map) };
        crate::kin_elines::kin_rss_elines_main(&wl_sel, &mut sec_flux, nsel, &elcf, Path::new(&o_kel), Some(&mut sec_eflux), maps, &o, rng_ref)
            .map_err(kin_err)?;
    }
    let mut tab_kel = mtable_to_atable(&crate::dap_tools_rsp::read_elines_rsp(&o_kel).map_err(Fail::Exc)?, elines_token_width(&o_kel)?)?;
    let id_kel = ids_for(&tab_kel)?;
    add_col0(&mut tab_kel, "id", id_kel)?;
    for l in ["#####################################################", "# END: KIN_ELINES analysis on full RSS spectra ###",
              "#####################################################", "##################################################",
              "# START: Storing the results in a single file  ###", "##################################################"] { println!("{l}"); }
    add_col0(&mut tab_rsp, "id", pt_id_col.clone())?;
    add_col0(&mut tab_fe, "id", pt_id_col.clone())?;
    add_col0(&mut tab_fe_b, "id", pt_id_col.clone())?;
    add_col0(&mut tab_fe_r, "id", pt_id_col.clone())?;
    add_col0(&mut tab_fe_i, "id", pt_id_col.clone())?;
    let id_coeffs = ids_for(&tab_coeffs)?;
    add_col0(&mut tab_coeffs, "id", id_coeffs)?;
    let tab_pt: ATable = tab_pt_rows.clone();
    let (mut tab_dap, txt) = crate::get_dap_tab::get_dap_tab(&tab_pt, &tab_rsp, &tab_coeffs, &tab_elines, &tab_fe_b, &tab_fe_r,
                                                             &tab_fe_i, Some(&tab_kel), 1, false).map_err(Fail::Exc)?;
    print!("{txt}");
    tab_dap.retain(|c| !c.0.contains("cor_"));
    // LSF_rss = LSF_rss_org[mask] (float32)
    let lsf_all: Vec<f32> = match &b.rss.lsf {
        Some(crate::readers::Arr::F32(v)) => v.clone(),
        _ => return Err(unsup("LSF extension that is not float32")),
    };
    let lsf: Vec<f32> = b.rows.iter().flat_map(|&r| lsf_all[r * ncol..(r + 1) * ncol].iter().copied()).collect();
    let (mut el_names, mut el_wave, mut el_inst): (Vec<String>, Vec<f64>, Vec<f32>) = (vec![], vec![], vec![]);
    let mut a_sig_name = vec!["id".to_string()];
    let names_now: Vec<String> = tab_dap.iter().map(|c| c.0.clone()).collect();
    for cols in &names_now {
        if cols.contains("disp_") && !cols.contains("_st") && !cols.contains("e_disp") {
            let name = cols.replace("disp_", "");
            let wave = py_float(cols.split('_').last().unwrap_or(""))?;
            el_names.push(name.clone());
            el_wave.push(wave);
            let iw = crate::lines::find_closest_indices(wl, wave);
            let i0 = *iw.first().ok_or_else(|| Fail::Exc("IndexError: index 0 is out of bounds for axis 0 with size 0".into()))?;
            let lsf_now: Vec<f32> = (0..nrow).map(|r| lsf[r * ncol + i0]).collect();
            el_inst.extend(&lsf_now);
            set_col(&mut tab_dap, &format!("lsf_{name}"), GCol::F32(lsf_now.clone(), "float32"));
            a_sig_name.push(format!("sigma_kms_{name}"));
            let d = gcol_f64(tcol(&tab_dap, cols)?, cols)?;
            let sigma_obs: Vec<f64> = d.iter().map(|x| (x / 1.0).abs()).collect();
            let nanmin = |v: &mut dyn Iterator<Item = f64>| v.filter(|x| !x.is_nan()).fold(f64::NAN, |m, x| if m.is_nan() || x < m { x } else { m });
            let min_sigma_obs = nanmin(&mut sigma_obs.iter().copied());
            let min_lsf = nanmin(&mut lsf_now.iter().map(|&x| x as f64)) as f32;
            // lsf_now**2: in float32 unless rescaled by the float64 (np.float64 / np.float32) factor
            let lsf2: Vec<f64> = if min_sigma_obs < min_lsf as f64 {
                let fct = min_sigma_obs / min_lsf as f64;
                lsf_now.iter().map(|&l| { let x = fct * l as f64; x * x }).collect()
            } else { lsf_now.iter().map(|&l| (l * l) as f64).collect() };
            let sk: Vec<f32> = d.iter().zip(&lsf2).map(|(x, l2)| (((x / 1.0) * (x / 1.0) - l2).abs().sqrt() * C_KMS / wave) as f32).collect();
            set_col(&mut tab_dap, &format!("sigma_kms_{name}"), GCol::F32(sk, "float32"));
        }
    }
    let n_el = el_names.len();
    if n_el == 0 { return Err(unsup("no emission-line dispersion columns (an empty inst_disp column)")); }
    let mut tab_sig_kms: ATable = a_sig_name.iter().map(|n| Ok((n.clone(), tcol(&tab_dap, n)?.clone()))).collect::<Result<_, Fail>>()?;
    // the final model, float32 (9, ny, nx)
    let f32v = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let mut m: Vec<Vec<f32>> = vec![vec![0f32; nrow * ncol]; 9];
    m[0] = f32v(b.rss_flux);
    let dap_names: Vec<String> = tab_dap.iter().map(|c| c.0.clone()).collect();
    // spec2D_elines (float64, from 0.0*rss_flux); dap.back/dap_joshua take np.abs of the line flux
    let eline_model = |pe: bool, abs_flux: bool| -> Result<Vec<f64>, Fail> {
        let mut pe_e = Vec::new();
        for c in &dap_names {
            let has_pe = c.contains("_pe_");
            if has_pe == pe && !c.contains("_pek_") && c.contains("e_flux_") {
                let l = c.replace("e_flux_", "");
                let wv = py_float(l.split('_').last().unwrap_or(""))?;
                pe_e.push((l, wv));
            }
        }
        println!("# Number of emission lines in the model: {}", pe_e.len());
        println!("##############################################");
        println!("{}", if pe { "# Creating the emission line models\n" } else { "# Creating NP the emission line models\n" });
        let mut cols = Vec::with_capacity(pe_e.len());
        for (l, wv) in &pe_e {
            let g = |p: &str| -> Result<Vec<f64>, Fail> { let n = format!("{p}_{l}"); gcol_f64(tcol(&tab_dap, &n).map_err(|_| key_err(n.clone()))?, &n) };
            cols.push((*wv, g("flux")?, g("disp")?, g("vel")?));
        }
        let mut out = vec![0f64; nrow * ncol];
        for i in 0..nrow {
            let mut acc = vec![0.0f64; ncol];
            for (wv, fl, di, ve) in &cols {
                let f = if abs_flux { fl[i].abs() } else { fl[i] };
                let e = crate::recipe_ports::eline(wl, *wv, f, di[i], ve[i], 1.0);
                for c in 0..ncol { acc[c] += e[c]; }
            }
            out[i * ncol..(i + 1) * ncol].copy_from_slice(&acc);
        }
        println!("# Done...");
        println!("##############################################");
        Ok(out)
    };
    let mut var_dump: Option<crate::pyfits::Pixels> = None;
    let tab_el_chi: ATable = if !b.variant.v120() {
        let (t, px) = variant_tail(&VCtx { variant: b.variant, ns: b.ns, nrow, ncol, wl, rss_eflux: b.rss_eflux }, &eline_model, &ms, &l_smooth, &gas_l, &tab_coeffs, &mut tab_sig_kms, &el_names, &el_wave)?;
        var_dump = Some(px);
        t
    } else {
    m[6] = f32v(&eline_model(false, false)?);
    m[7] = f32v(&eline_model(true, false)?);
    m[1] = f32v(&ms[1]);
    let res: Vec<f32> = (0..nrow * ncol).map(|j| m[0][j] - m[1][j] - m[6][j]).collect();
    let mut l2 = vec![0f32; nrow * ncol];
    println!("# smooth_size, n_legrendre : {},{}", b.smooth_size, b.n_leg);
    for r in 0..nrow {
        let sm = crate::npcompat::median_filter_rows(&res[r * ncol..(r + 1) * ncol], ncol, b.smooth_size);
        let sm64: Vec<f64> = sm.iter().map(|&x| x as f64).collect();
        match crate::dap_tools_rsp::fit_legendre_polynomial(wl, &sm64, b.n_leg) {
            Ok(v) => for c in 0..ncol { l2[r * ncol + c] = v[c] as f32; },
            Err(_) => println!("# Warning: something went wrong with the smoothing of the residual spectra, no smooth applied"),
        }
    }
    println!("# Done ...");
    println!("##############################################");
    for j in 0..nrow * ncol {
        m[2][j] = m[1][j] + m[6][j] + l2[j];
        m[3][j] = m[0][j] - (m[1][j] + l2[j]);
        m[4][j] = m[0][j] - m[2][j];
        m[5][j] = m[0][j] - m[6][j];
        m[8][j] = m[1][j] + m[7][j] + l2[j];
    }
    let gas_f: Vec<f32> = (0..nrow * ncol).map(|j| m[0][j] - m[1][j] - l2[j]).collect();
    for l in ["####################################################", "# Estimating the X_sq of the emission line models ###",
              "####################################################"] { println!("{l}"); }
    let rsp_vals = gcol_f64(tcol(&tab_coeffs, "rsp")?, "rsp")?;
    let mut u = rsp_vals.clone();
    u.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    u.dedup();
    let n_free_st = ncol as i64 - u.len() as i64 - 3 - 1;
    let n_free_el = ncol as i64 - 3 - 1;
    let abs_e: Vec<f64> = b.rss_eflux.iter().map(|x| x.abs()).collect();
    let med_e = nanmedian(&abs_e);
    let err2: Vec<f64> = abs_e.iter().map(|x| { let e = x + med_e; e * e }).collect();
    let zdiv = |n: i64| -> Result<f64, Fail> { if n == 0 { Err(Fail::Exc("ZeroDivisionError: division by zero".into())) } else { Ok(1.0 / n as f64) } };
    let chi = |num: &dyn Fn(usize) -> f32, n: i64| -> Result<Vec<f64>, Fail> {
        let q: Vec<f64> = (0..nrow * ncol).map(|j| { let v = num(j); (v * v) as f64 / err2[j] }).collect();
        let k = zdiv(n)?;
        Ok(nansum_rows(&q, ncol).iter().map(|s| k * s).collect())
    };
    let x_st = chi(&|j| m[0][j] - m[1][j], n_free_st)?;
    let x_np = chi(&|j| m[4][j], n_free_el)?;
    let x_pek = chi(&|j| m[8][j], n_free_el)?;
    set_col(&mut tab_sig_kms, "X_sq_st", GCol::F64(x_st.clone(), "float64"));
    set_col(&mut tab_sig_kms, "X_sq_st_np", GCol::F64(x_np.clone(), "float64"));
    set_col(&mut tab_sig_kms, "X_sq_st_pek", GCol::F64(x_pek.clone(), "float64"));
    let f2 = |x: f64| crate::npcompat::py_format_f(x, 2);
    println!("mean_X_sq_st = {} (n_free_st = {n_free_st})", f2(nanmean(&x_st)));
    println!("mean_X_sq_st_np = {} (n_free_el = {n_free_el})", f2(nanmean(&x_np)));
    println!("mean_X_sq_st_pek = {} (n_free_el = {n_free_el})", f2(nanmean(&x_pek)));
    let med_inst = nanmedian_f32(&el_inst);
    if !med_inst.is_finite() { return Err(Fail::Exc("ValueError: cannot convert float NaN to integer".into())); }
    let mut w_range_fe = 10.0 * (med_inst as f64).trunc();
    if w_range_fe < 6.0 { w_range_fe = 6.0; }
    let zz = zz.f();
    let (mut a_x_sq, mut a_fr) = (vec![], vec![]);
    for (li, name) in el_names.iter().enumerate() {
        let wave_now = el_wave[li];
        let mask_wl: Vec<bool> = wl.iter().map(|&x| x > wave_now * (1.0 + zz) - w_range_fe && x < wave_now * (1.0 + zz) + w_range_fe).collect();
        let wgt = |j: usize| -> f32 { if mask_wl[j % ncol] { 1.0 } else { 0.0 } };
        let fa: Vec<f32> = nansum_rows(&(0..nrow * ncol).map(|j| gas_f[j].abs() * wgt(j)).collect::<Vec<f32>>(), ncol);
        let other: &dyn Fn(usize) -> f32 = if name.contains("pe") {
            if name.contains("pek") { &|j| gas_f[j] - m[7][j] } else { &|j| m[4][j] }
        } else { &|j| gas_f[j] - m[6][j] };
        let rat: Vec<f64> = (0..nrow * ncol).map(|j| { let v = other(j); ((v * v) as f64 / err2[j]) * wgt(j) as f64 }).collect();
        let fr: Vec<f32> = (0..nrow * ncol).map(|j| (other(j).abs() * wgt(j)) / fa[j / ncol]).collect();
        let n_free = mask_wl.iter().filter(|&&x| x).count() as i64 - 3 - 1;
        let k = zdiv(n_free)?;
        let rw: Vec<f64> = (0..nrow * ncol).map(|j| rat[j] * wgt(j) as f64).collect();
        let x_now: Vec<f64> = nansum_rows(&rw, ncol).iter().map(|s| k * s).collect();
        let fr_now = nansum_rows(&fr, ncol);
        set_col(&mut tab_sig_kms, &format!("X_sq_{name}"), GCol::F64(x_now.clone(), "float64"));
        set_col(&mut tab_sig_kms, &format!("fr_{name}"), GCol::F32(fr_now.clone(), "float32"));
        a_x_sq.push(nanmedian(&x_now));
        a_fr.push(nanmedian_f32(&fr_now));
    }
    // avg_model_spectra = np.nanmean(model_spectra, axis=1): rows added in order in float32, divided in float64
    let mut avg = vec![0f32; 9 * ncol];
    for p in 0..9 {
        for c in 0..ncol {
            let (mut t, mut n) = (0f32, 0usize);
            for r in 0..nrow { let x = m[p][r * ncol + c]; if !x.is_nan() { t += x; n += 1; } else { t += 0.0; } }
            avg[p * ncol + c] = (t as f64 / n as f64) as f32;
        }
    }
    let (mut xo, mut xp, mut xn) = (vec![], vec![], vec![]);
    for (li, name) in el_names.iter().enumerate() {
        let wave_now = el_wave[li];
        let (wmin_x, wmax_x) = (wave_now * (1.0 + zz) - w_range_fe, wave_now * (1.0 + zz) + w_range_fe);
        let r = crate::npcompat::py_repr_f64;
        println!("# Analyzing line: {name} at {} A (wmin_X, wmax_X)=({},{})", r(wave_now), r(wmin_x), r(wmax_x));
        let a = x_sq_out_mod_f32(wl, &avg, ncol, wmin_x, wmax_x);
        println!("# X_sq_org: {}, X_sq_pek: {}, X_sq_np: {}", f2(a[0] as f64), f2(a[1] as f64), f2(a[2] as f64));
        xo.push(a[0]); xp.push(a[1]); xn.push(a[2]);
    }
    let w = str_width(&el_names);
    vec![
        ("name".into(), a_plain(GCol::Str(el_names.clone(), w))),
        ("wave".into(), a_plain(GCol::F64(el_wave.clone(), "float64"))),
        ("X_sq".into(), a_plain(GCol::F64(a_x_sq, "float64"))),
        ("fr".into(), a_plain(GCol::F32(a_fr, "float32"))),
        ("X_sq_avg_org".into(), a_plain(GCol::F32(xo, "float32"))),
        ("X_sq_avg_pek".into(), a_plain(GCol::F32(xp, "float32"))),
        ("X_sq_avg_np".into(), a_plain(GCol::F32(xn, "float32"))),
    ]
    };
    // storing the results: PrimaryHDU(hdr_0 + dap_ver) and the eleven tables
    let hdus = crate::pyfits::read_hdus_raw(Path::new(b.lvm_file)).map_err(|e| Fail::Exc(format!("{e:?}")))?;
    let mut hdr0 = primary_hdu_header(&hdus[0].0)?;
    hdr0.set("dap_ver", Some(crate::pyfits::Value::Str(b.variant.dap_ver().into())), None, None, None).map_err(|e| Fail::Exc(format!("{e:?}")))?;
    let mut el_chi_out = atable_out(&tab_el_chi)?;
    el_chi_out.insert(2, ("inst_disp".into(), OutCol::F32Vec(el_inst.clone(), nrow)));
    let info_names: Vec<String> = b.ns.iter().map(|(d, _)| d.clone()).collect();
    let info_vals: Vec<String> = b.ns.iter().map(|(_, v)| py_str(v)).collect::<Result<_, _>>()?;
    let (wn, wv) = (str_width(&info_names), str_width(&info_vals));
    let info = vec![("param".to_string(), OutCol::TextW(info_names, wn)), ("value".to_string(), OutCol::TextW(info_vals, wv))];
    let fe = |e: crate::pyfits::FitsError| Fail::Exc(format!("{e:?}"));
    // ascii.read(comment='\s*#') meta['comments']: every line matching ^\s*#, prefix removed, str.strip()
    let rsp_text = std::fs::read_to_string(&o_ps).map_err(|e| Fail::Exc(format!("OSError: {e}")))?;
    let rsp_comments: Vec<String> = crate::astropy_ecsv::splitlines(&rsp_text).iter()
        .filter_map(|l| crate::astropy_ecsv::comment_match(l).map(|i| crate::astropy_ecsv::py_strip(&l[i..]).to_string()))
        .collect();
    if rsp_comments.iter().any(|c| c.len() > 72 || !c.is_ascii()) {
        return Err(unsup("an RSP comment line longer than one COMMENT card"));
    }
    let mut out = crate::fits_table::hdu_bytes(&hdr0, &[]).map_err(fe)?;
    for (t, name) in [(atable_out(&tab_pt)?, "PT"), (atable_out(&tab_rsp)?, "RSP"), (atable_out(&tab_coeffs)?, "COEFFS"),
                      (atable_out(&tab_elines)?, "PM_ELINES"), (atable_out(&tab_fe_b)?, "NP_ELINES_B"), (atable_out(&tab_fe_r)?, "NP_ELINES_R"),
                      (atable_out(&tab_fe_i)?, "NP_ELINES_I"), (atable_out(&tab_kel)?, "PM_KEL"), (atable_out(&tab_sig_kms)?, "ELINES_SIGMA_CHI"),
                      (el_chi_out, "ELINES_CHI2_AVG"), (info, "INFO")] {
        let (mut h, d) = crate::fits_table::bintable_hdu(&t, Some(name)).map_err(fe)?;
        // table_to_hdu appends meta['comments'] as COMMENT cards. Of the tables written here only read_rsp's
        // ascii.read keeps comment lines; tab_DAP inherits them through its left joins (PT, NPE and PE tables carry
        // none) and tab_sig_kms = tab_DAP[cols] keeps that meta
        if name == "RSP" || name == "ELINES_SIGMA_CHI" {
            for c in &rsp_comments {
                h.append(crate::pyfits::Card::new("COMMENT", crate::pyfits::Value::Str(c.clone()), ""), false, false);
            }
        }
        out.extend(crate::fits_table::hdu_bytes(&h, &d).map_err(fe)?);
    }
    let base_name = Path::new(&o_dap).file_name().map(|s| s.to_string_lossy().trim_end_matches(".gz").to_string());
    std::fs::write(&o_dap, crate::gzip_read::gzip_stored(&out, base_name.as_deref(), b.now as u32))
        .map_err(|e| Fail::Exc(format!("OSError: {e}")))?;
    println!("# dap_file: {o_dap} written");
    for l in ["##################################################", "# END: Storing the results in a single file    ###",
              "##################################################"] { println!("{l}"); }
    if eq_bool(&dump_model, true) {
        println!("###################################################");
        println!("# Start: Dumping the final model: {o_fit}                                                      #");
        if let Some(px) = var_dump.take() {
            // the older copies write model_spectra_out / f_scale without the patch
            let img = crate::pyfits::Image { shape: vec![9, nrow, ncol], pixels: px };
            write_model(&img, &o_fit, wl, b.now)?;
            println!("# End: Dumping the final model                                                                               #");
            println!("#******   ALL DONE ******#");
            return Ok(());
        }
        // patch the model (float32 throughout): 21-pixel median of the residual against plane 8, negative NP part
        let n = nrow * ncol;
        let res: Vec<f32> = (0..n).map(|j| m[0][j] - m[8][j]).collect();
        let mut smooth = vec![0f32; n];
        for r in 0..nrow {
            let sm = crate::npcompat::median_filter_rows(&res[r * ncol..(r + 1) * ncol], ncol, 21);
            smooth[r * ncol..(r + 1) * ncol].copy_from_slice(&sm);
        }
        // mask_NP_neg = m6 < 0 (False for NaN)
        let np_neg: Vec<f32> = m[6].iter().map(|&v| if v < 0.0 { v } else { 0.0 }).collect();
        let np_pos: Vec<f32> = m[6].iter().map(|&v| if v < 0.0 { 0.0 } else { v }).collect();
        for j in 0..n {
            m[1][j] = m[8][j] - m[7][j] + smooth[j] + np_neg[j];
            m[2][j] = m[8][j] + smooth[j] + np_neg[j];
            m[3][j] = m[0][j] - m[1][j];
        }
        m[6] = np_pos;
        // model_spectra / f_scale: a float32 array over the Python float 1e16 (weak scalar, cast to float32)
        let fs = 1e16f64 as f32;
        let px: Vec<f32> = m.iter().flat_map(|pl| pl.iter().map(|&v| v / fs)).collect();
        let img = crate::pyfits::Image { shape: vec![9, nrow, ncol], pixels: crate::pyfits::Pixels::F32(px) };
        write_model(&img, &o_fit, wl, b.now)?;
        println!("# End: Dumping the final model                                                                               #");
    }
    let _ = (&o_fe, &o_single, &gas, &tab_fe);
    println!("#******   ALL DONE ******#");
    Ok(())
}

/// array_to_fits(out_file_fit, model / f_scale, overwrite=True) and write_img_header with the 13 keys of `h`
/// (CRVAL1/CDELT1 from wl__w; FILENAME is out_file_fit, which ends with .gz).
fn write_model(img: &crate::pyfits::Image, o_fit: &str, wl: &[f64], now: f64) -> Result<(), Fail> {
    let fe = |e: crate::pyfits::FitsError| Fail::Exc(format!("{e:?}"));
    {
        if wl.len() < 2 { return Err(Fail::Exc(format!("IndexError: index {} is out of bounds for axis 0 with size {}", wl.len(), wl.len()))); }
        use crate::pyfits::Value as V;
        let keys = ["CRPIX1", "CRVAL1", "CDELT1", "NAME0", "NAME1", "NAME2", "NAME3", "NAME4", "NAME5", "NAME6", "NAME7", "NAME8", "FILENAME"];
        let mut vals: Vec<Option<V>> = vec![Some(V::Int(1)), Some(V::NpFloat(wl[0])), Some(V::NpFloat(wl[1] - wl[0]))];
        for nm in ["org_spec", "model_spec", "mod_joint_spec", "gas_spec", "res_joint_spec", "no_gas_spec", "gas_model_NP",
                   "gas_model_PEK", "mod_joint_spec_PEK"] { vals.push(Some(V::Str(nm.into()))); }
        // fits_name: out_file_fit already ends with .gz
        vals.push(Some(V::Str(o_fit.to_string())));
        let p = Path::new(o_fit);
        let ver = crate::gas_maps::VERSION;
        crate::pyfits::array_to_fits(p, img, false, crate::pyfits::HeaderArg::None, true, true, ver, now).map_err(fe)?;
        crate::pyfits::write_img_header(p, &keys, &vals, &[], None, ver, now).map_err(fe)?;
    }
    Ok(())
}

fn fmt_pynum(v: &PyNum) -> String {
    match v { PyNum::Int(i) => i.to_string(), PyNum::Float(f) => crate::npcompat::py_repr_f64(*f) }
}

/// The final model and chi-square block of dap.251218 / dap.back / dap_joshua (see `Variant`).
///
/// model_spectra_out (float32 in dap.251218, float64 in the other two):
/// - planes 0-4 are copies of the stacked model, already including the gas smoothing;
/// - plane 6 is the NP line model and plane 7 the PE one;
/// - plane 5 = out0 - out6, and plane 8 = out1 + out7 + l_smooth_spectra (float64, cast on assignment).
/// gas_spectra: dap.251218 recomputes out0 - out1 - l_smooth (float64). dap.back and dap_joshua keep the KIN
/// loop's (model0 - model1 - l_smooth), which has the same float64 values.
/// The X_sq windows are wave +- 0.5*w_range_FE, without the redshift; there are no fr columns and no
/// averaged-model block.
#[allow(clippy::too_many_arguments)]
fn variant_tail(b: &VCtx, eline_model: &dyn Fn(bool, bool) -> Result<Vec<f64>, Fail>, ms: &[Vec<f64>], l_smooth: &[f64],
                gas_l: &[f64], tab_coeffs: &ATable, tab_sig_kms: &mut ATable, el_names: &[String], el_wave: &[f64])
                -> Result<(ATable, crate::pyfits::Pixels), Fail> {
    let old = b.variant.old_chi();
    let np_m = eline_model(false, old)?;
    let pe_m = eline_model(true, old)?;
    let w_range_fe_arg = match b.ns.iter().find(|(d, _)| d == "w_range_FE").map(|(_, v)| v.clone()) {
        None => 30.0,
        Some(PyVal::Int(i)) => i as f64,
        Some(PyVal::Float(f)) => f,
        Some(_) => return Err(unsup("w_range_FE that is not a number")),
    };
    if old {
        let (t, out) = variant_chi::<f64>(b, &np_m, &pe_m, ms, l_smooth, gas_l, tab_coeffs, tab_sig_kms, el_names, el_wave, w_range_fe_arg)?;
        Ok((t, crate::pyfits::Pixels::F64(out.iter().map(|v| v / 1e16).collect())))
    } else {
        let (t, out) = variant_chi::<f32>(b, &np_m, &pe_m, ms, l_smooth, gas_l, tab_coeffs, tab_sig_kms, el_names, el_wave, w_range_fe_arg)?;
        let fs = 1e16f64 as f32;
        Ok((t, crate::pyfits::Pixels::F32(out.iter().map(|v| v / fs).collect())))
    }
}

/// The PhaseB fields the variant block reads (PhaseB itself is partly moved by then).
struct VCtx<'a> { variant: Variant, ns: &'a [(String, PyVal)], nrow: usize, ncol: usize, wl: &'a [f64], rss_eflux: &'a [f64] }

/// `np.sum(a, axis=1)` of a C-contiguous (n, ncol) float64 array (pairwise, NaN propagates).
fn sum_rows(a: &[f64], ncol: usize) -> Vec<f64> { a.chunks_exact(ncol).map(crate::npcompat::pairwise_sum).collect() }

#[allow(clippy::too_many_arguments)]
fn variant_chi<T: crate::npcompat::Real>(b: &VCtx, np_m: &[f64], pe_m: &[f64], ms: &[Vec<f64>], l_smooth: &[f64], gas_l: &[f64],
                                         tab_coeffs: &ATable, tab_sig_kms: &mut ATable, el_names: &[String], el_wave: &[f64],
                                         w_range_fe_arg: f64) -> Result<(ATable, Vec<T>), Fail> {
    let (nrow, ncol, wl) = (b.nrow, b.ncol, b.wl);
    let n = nrow * ncol;
    let old = b.variant.old_chi();
    let cast = |v: &[f64]| -> Vec<T> { v.iter().map(|&x| T::from_f64(x)).collect() };
    let mut out: Vec<Vec<T>> = vec![vec![T::ZERO; n]; 9];
    for p in 0..5 { out[p] = cast(&ms[p]); }
    out[6] = cast(np_m);
    out[7] = cast(pe_m);
    for j in 0..n {
        out[5][j] = out[0][j] - out[6][j];
        out[8][j] = T::from_f64((out[1][j] + out[7][j]).to_f64() + l_smooth[j]);
    }
    let gas: Vec<f64> = if old { gas_l.to_vec() } else { (0..n).map(|j| (out[0][j] - out[1][j]).to_f64() - l_smooth[j]).collect() };
    for l in ["####################################################", "# Estimating the X_sq of the emission line models ###",
              "####################################################"] { println!("{l}"); }
    let rsp_vals = gcol_f64(tcol(tab_coeffs, "rsp")?, "rsp")?;
    let mut u = rsp_vals.clone();
    u.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    u.dedup();
    let n_free_st = ncol as i64 - u.len() as i64 - 3 - 1;
    let n_free_el = ncol as i64 - 3 - 1;
    let err2: Vec<f64> = (0..n).map(|j| {
        let e = b.rss_eflux[j].abs();
        let em = if old { e } else { ((e * e + out[0][j].to_f64().abs()) / 2.0).sqrt() };
        em * em
    }).collect();
    let zdiv = |k: i64| -> Result<f64, Fail> { if k == 0 { Err(Fail::Exc("ZeroDivisionError: division by zero".into())) } else { Ok(1.0 / k as f64) } };
    let rows = |q: &[f64]| -> Vec<f64> { if old { sum_rows(q, ncol) } else { nansum_rows(q, ncol) } };
    let chi = |num: &dyn Fn(usize) -> T, k: i64| -> Result<Vec<f64>, Fail> {
        let q: Vec<f64> = (0..n).map(|j| { let v = num(j); (v * v).to_f64() / err2[j] }).collect();
        let f = zdiv(k)?;
        Ok(rows(&q).iter().map(|s| f * s).collect())
    };
    let n_el = if old { n_free_st } else { n_free_el };
    let x_st = chi(&|j| out[0][j] - out[1][j], n_free_st)?;
    let x_np = chi(&|j| out[4][j], n_el)?;
    let x_pek = chi(&|j| out[8][j], n_el)?;
    set_col(tab_sig_kms, "X_sq_st", GCol::F64(x_st.clone(), "float64"));
    // dap.back / dap_joshua store X_sq_st in all three columns
    set_col(tab_sig_kms, "X_sq_st_np", GCol::F64(if old { x_st.clone() } else { x_np.clone() }, "float64"));
    set_col(tab_sig_kms, "X_sq_st_pek", GCol::F64(if old { x_st.clone() } else { x_pek.clone() }, "float64"));
    let f2 = |x: f64| crate::npcompat::py_format_f(x, 2);
    let lab = if old { "n_free_st" } else { "n_free_el" };
    println!("mean_X_sq_st = {} (n_free_st = {n_free_st})", f2(nanmean(&x_st)));
    println!("mean_X_sq_st_np = {} ({lab} = {n_el})", f2(nanmean(&x_np)));
    println!("mean_X_sq_st_pek = {} ({lab} = {n_el})", f2(nanmean(&x_pek)));
    let w_range_fe = 0.5 * w_range_fe_arg;
    let mut a_x_sq = vec![];
    for (li, name) in el_names.iter().enumerate() {
        let wave_now = el_wave[li];
        let mask_wl: Vec<bool> = wl.iter().map(|&x| x > wave_now - w_range_fe && x < wave_now + w_range_fe).collect();
        let wgt = |j: usize| -> f64 { if mask_wl[j % ncol] { 1.0 } else { 0.0 } };
        let rat: Vec<f64> = (0..n).map(|j| {
            let r = if name.contains("pe") {
                if name.contains("pek") { let d = gas[j] - out[7][j].to_f64(); d * d / err2[j] }
                else { let v = out[4][j]; (v * v).to_f64() / err2[j] }
            } else { let d = gas[j] - out[6][j].to_f64(); d * d / err2[j] };
            r * wgt(j)
        }).collect();
        let n_free = mask_wl.iter().filter(|&&x| x).count() as i64 - 3 - 1;
        let f = zdiv(n_free)?;
        let x_now: Vec<f64> = rows(&rat).iter().map(|s| f * s).collect();
        set_col(tab_sig_kms, &format!("X_sq_{name}"), GCol::F64(x_now.clone(), "float64"));
        a_x_sq.push(nanmedian(&x_now));
    }
    let w = str_width(el_names);
    let t: ATable = vec![
        ("name".into(), a_plain(GCol::Str(el_names.to_vec(), w))),
        ("wave".into(), a_plain(GCol::F64(el_wave.to_vec(), "float64"))),
        ("X_sq".into(), a_plain(GCol::F64(a_x_sq, "float64"))),
    ];
    Ok((t, out.into_iter().flatten().collect()))
}
