//! `lvmdap/dap_core.py::parse_dap_arguments(cmd_args)`: the two-pass argparse configuration of `lvm-dap-conf`.
//!
//! Replicated with CPython 3.12.16 argparse semantics (through `py_argparse`):
//! - first pass `parse_known_args` on the static parser (help verbatim at 80 columns);
//! - the YAML load with the `lvmdap_dir` substitution of `..` in string values and the `stellar_ccf` pops;
//! - the Gaia options with SUPPRESS defaults;
//! - `set_defaults` for YAML keys that name an existing option and `add_argument('--key', default=value)` for the
//!   others, then `--flux-scale`;
//! - the final `parse_args`: values converted at `take_action` time in command-line order, namespace insertion
//!   order (action defaults, then parser defaults, then new dests in first-action order), the conversion of unseen
//!   string defaults (`action.default is getattr(namespace, dest)`) before the "required" error, then the
//!   "unrecognized arguments" error;
//! - `resolve_pilot_fit`, `worker_count`, `print(cmd_args)`, `print(args)` (the Namespace repr with `**{...}` for
//!   non-identifier names), the debug `pprint` lines and the `plot == 1` message.
//!
//! Not representable, refused as Unsupported: two given actions that share a dest (their CLI order would decide the
//! value), non-ASCII attribute names (`str.isidentifier`), and an empty option dest.
//! `sys.excepthook = _no_traceback` is reported as `hooked`; the TkAgg backend switch has no Rust counterpart.

use crate::py_argparse::{CheckErr, ParseErr, Parser, OPTIONAL};
use crate::pyyaml_dump::{py_repr_string, py_repr_value, py_str, PyVal};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Conv { None, Bool, NpI64, Int, Float, NpF64, Str }

#[derive(Clone, Debug)]
enum Def { Suppress, Val(PyVal, usize) }

struct Act {
    opts: Vec<String>,
    dest: String,
    /// 0 = store_true (or help), 1, 2, OPTIONAL (`nargs='?'`, const True)
    nargs: usize,
    conv: Conv,
    choices: Option<&'static [&'static str]>,
    default: Def,
    metavar: Option<&'static str>,
}

/// Outcome of `parse_dap_arguments`.
#[derive(Debug)]
pub enum DapArgsOutcome {
    /// The namespace attributes in insertion order.
    Args(Vec<(String, PyVal)>),
    /// `SystemExit(code)` from argparse.
    Exit(i32),
    /// An uncaught exception `Type: message`.
    Exception(String),
}

/// Result: outcome, stdout, stderr, and whether `sys.excepthook` was set to `_no_traceback` (not debug).
#[derive(Debug)]
pub struct DapArgsResult { pub outcome: DapArgsOutcome, pub stdout: String, pub stderr: String, pub hooked: bool }

const STATIC_HELP_BODY: &str = "\nlvm-dap-yaml LVM_FILE OUTPUT_LABEL CONFIG.YAML

positional arguments:
  lvm_file              Input LVM spectrum to fit
  label                 String identifying the current run
  config_yaml           YAML file with fitting parameters

options:
  -h, --help            show this help message and exit
  -d, --debug           Enable debugging mode
  --lvmsim              Input spectra are in LVM Simulator format
  --in_rss              Input spectra are in generic RSS format
  --in_cube, --in-cube  Input is a 3DCubeGen (wavelength,y,x) FITS cube;
                        output spatial parameter cubes
  --create_cube_mask [CREATE_CUBE_MASK], --create-cube-mask [CREATE_CUBE_MASK]
                        Cube only: mask invalid flux/error samples and all
                        immediate x/y neighbors (3x3) (default: True)
  --gzip [GZIP]         Compress output FITS products with gzip (default:
                        False)
  --plot PLOT           Plot mode: 0=no plot, 1=interactive, 2=save to file
  --verbose [VERBOSE]   Enable verbose output (True/False)
  --remask [REMASK]     Add conservative LSF-aware supplemental masking
                        (True/False)
  --full_verbose [FULL_VERBOSE]
                        Enable full verbose output (True/False)
  --output-profile {full,compact}, --output_profile {full,compact}
                        FITS output profile (default: full with debug,
                        otherwise compact)
  --do-pilot-fit DO_PILOT_FIT, --do_pilot_fit DO_PILOT_FIT
                        Fit a secondary pilot before the primary in paired
                        sequential fits (true/false)
  --fiber-workers FIBER_WORKERS, --fiber_workers FIBER_WORKERS
                        RSS fit workers (default: SLURM_CPUS_PER_TASK or 1)
";

const POSITIONALS: [&str; 3] = ["lvm_file", "label", "config_yaml"];

struct Builder { acts: Vec<Act>, next_id: usize, defaults: Vec<(String, PyVal, usize)> }

impl Builder {
    fn val(&mut self, v: PyVal) -> Def { self.next_id += 1; Def::Val(v, self.next_id) }
    #[allow(clippy::too_many_arguments)]
    fn add(&mut self, opts: &[&str], dest: &str, nargs: usize, conv: Conv, choices: Option<&'static [&'static str]>, default: Def,
           metavar: Option<&'static str>) {
        self.acts.push(Act { opts: opts.iter().map(|s| s.to_string()).collect(), dest: dest.into(), nargs, conv, choices, default, metavar });
    }
    fn option_strings(&self) -> Vec<String> { self.acts.iter().flat_map(|a| a.opts.iter().cloned()).collect() }
}

fn rs(s: &str) -> String { py_repr_string(s).unwrap_or_default() }

/// argparse `_get_value` (type conversion) of one argument string.
fn convert(conv: Conv, s: &str) -> Result<PyVal, CheckErr> {
    let exc = |e: String| CheckErr::Exc(e);
    Ok(match conv {
        Conv::None | Conv::Str => PyVal::Str(s.to_string()),
        Conv::Bool => PyVal::Bool(crate::dap_models::str_to_bool(crate::dap_models::BoolArg::Text(s)).map_err(CheckErr::Arg)?),
        Conv::NpI64 => PyVal::NpInt64(crate::set_dap_redshift::str_int64(s).map_err(exc)?
            .ok_or_else(|| CheckErr::Arg(format!("invalid int64 value: {}", rs(s))))?),
        Conv::Int => PyVal::Int(crate::local_runner::cli_int(s).map_err(exc)?
            .ok_or_else(|| CheckErr::Arg(format!("invalid int value: {}", rs(s))))?),
        Conv::Float => PyVal::Float(crate::set_dap_redshift::str_float(s).map_err(exc)?
            .ok_or_else(|| CheckErr::Arg(format!("invalid float value: {}", rs(s))))?),
        Conv::NpF64 => PyVal::NpFloat64(crate::set_dap_redshift::str_float(s).map_err(exc)?
            .ok_or_else(|| CheckErr::Arg(format!("invalid float64 value: {}", rs(s))))?),
    })
}

/// `_get_values` for one occurrence: conversion, then `_check_value` against the choices.
fn get_values(a: &Act, args: &[String]) -> Result<PyVal, CheckErr> {
    let one = |s: &str| -> Result<PyVal, CheckErr> {
        let v = convert(a.conv, s)?;
        if let (Some(ch), PyVal::Str(x)) = (a.choices, &v) {
            if !ch.contains(&x.as_str()) {
                return Err(CheckErr::Arg(format!("invalid choice: {} (choose from {})", rs(x), ch.join(", "))));
            }
        }
        Ok(v)
    };
    match a.nargs {
        0 => Ok(PyVal::Bool(true)),
        OPTIONAL if args.is_empty() => Ok(PyVal::Bool(true)),
        1 | OPTIONAL => one(&args[0]),
        _ => Ok(PyVal::List(args.iter().map(|s| one(s)).collect::<Result<Vec<_>, _>>()?)),
    }
}

/// `HelpFormatter._format_actions_usage` parts of the optionals (in action order).
fn usage_parts(acts: &[Act]) -> Vec<String> {
    acts.iter().map(|a| {
        let o = &a.opts[0];
        if a.nargs == 0 { return format!("[{o}]"); }
        let mv = match (a.metavar, a.choices) {
            (Some(m), _) => m.to_string(),
            (None, Some(ch)) => format!("{{{}}}", ch.join(",")),
            (None, None) => a.dest.to_uppercase(),
        };
        let args = match a.nargs {
            OPTIONAL => format!("[{mv}]"),
            1 => mv,
            n => if let Some(m) = a.metavar { let _ = n; m.to_string() } else { vec![mv; n].join(" ") },
        };
        format!("[{o} {args}]")
    }).collect()
}

fn usage_of(prog: &str, acts: &[Act]) -> String {
    let parts = usage_parts(acts);
    let refs: Vec<&str> = parts.iter().map(|s| s.as_str()).collect();
    crate::py_argparse::wrap_usage(prog, &refs, &POSITIONALS, 78)
}

fn static_actions(b: &mut Builder) {
    let f = b.val(PyVal::Bool(false));
    b.add(&["-h", "--help"], "help", 0, Conv::None, None, Def::Suppress, None);
    b.add(&["-d", "--debug"], "debug", 0, Conv::None, None, f, None);
    let f = b.val(PyVal::Bool(false)); b.add(&["--lvmsim"], "lvmsim", 0, Conv::None, None, f, None);
    let f = b.val(PyVal::Bool(false)); b.add(&["--in_rss"], "in_rss", 0, Conv::None, None, f, None);
    let f = b.val(PyVal::Bool(false)); b.add(&["--in_cube", "--in-cube"], "in_cube", 0, Conv::None, None, f, None);
    let t = b.val(PyVal::Bool(true));
    b.add(&["--create_cube_mask", "--create-cube-mask"], "create_cube_mask", OPTIONAL, Conv::Bool, None, t, None);
    let f = b.val(PyVal::Bool(false)); b.add(&["--gzip"], "gzip", OPTIONAL, Conv::Bool, None, f, None);
    let z = b.val(PyVal::Int(0)); b.add(&["--plot"], "plot", 1, Conv::NpI64, None, z, None);
    let f = b.val(PyVal::Bool(false)); b.add(&["--verbose"], "verbose", OPTIONAL, Conv::Bool, None, f, None);
    let f = b.val(PyVal::Bool(false)); b.add(&["--remask"], "remask", OPTIONAL, Conv::Bool, None, f, None);
    let f = b.val(PyVal::Bool(false)); b.add(&["--full_verbose"], "full_verbose", OPTIONAL, Conv::Bool, None, f, None);
    let n = b.val(PyVal::None);
    b.add(&["--output-profile", "--output_profile"], "output_profile", 1, Conv::None, Some(&["full", "compact"]), n, None);
    let f = b.val(PyVal::Bool(false)); b.add(&["--do-pilot-fit", "--do_pilot_fit"], "do_pilot_fit", 1, Conv::None, None, f, None);
    let n = b.val(PyVal::None); b.add(&["--fiber-workers", "--fiber_workers"], "fiber_workers", 1, Conv::Int, None, n, None);
}

fn parser_for<'a>(prog: &'a str, usage: &'a str, help: &'a str, opts: &'a [&'a [&'a str]], nargs: &'a [usize],
                  check: &'a dyn Fn(usize, &[String]) -> Result<(), CheckErr>) -> Parser<'a> {
    Parser { prog, usage, help, positionals: &POSITIONALS, options: opts, known: true, nargs, check: Some(check), required: &[] }
}

/// `str.isidentifier()` for ASCII names; `None` for non-ASCII names.
fn is_identifier(s: &str) -> Option<bool> {
    if !s.is_ascii() { return None; }
    let mut c = s.chars();
    Some(matches!(c.next(), Some(x) if x.is_ascii_alphabetic() || x == '_') && c.all(|x| x.is_ascii_alphanumeric() || x == '_'))
}

/// `repr(namespace)`.
pub fn namespace_repr(ns: &[(String, PyVal)]) -> Result<String, String> {
    let mut parts = vec![];
    let mut star = vec![];
    for (k, v) in ns {
        match is_identifier(k) {
            Some(true) => parts.push(format!("{k}={}", py_repr_value(v)?)),
            Some(false) => star.push((PyVal::Str(k.clone()), v.clone())),
            None => return Err("Unsupported: non-ASCII namespace attribute name".into()),
        }
    }
    if !star.is_empty() { parts.push(format!("**{}", py_repr_value(&PyVal::Dict(star))?)); }
    Ok(format!("Namespace({})", parts.join(", ")))
}

fn truthy(v: &PyVal) -> bool {
    match v {
        PyVal::None => false, PyVal::Bool(b) | PyVal::NpBool(b) => *b, PyVal::Int(i) | PyVal::NpInt64(i) => *i != 0,
        PyVal::Float(f) | PyVal::NpFloat64(f) => *f != 0.0, PyVal::Str(s) => !s.is_empty(),
        PyVal::List(l) | PyVal::Tuple(l) => !l.is_empty(), PyVal::Dict(d) => !d.is_empty(), _ => true,
    }
}

fn type_name_for_replace(v: &PyVal) -> Result<String, String> {
    Ok(match v { PyVal::None => "None".into(), o => crate::yaml_edit::py_type_name(o)?.to_string() })
}

/// `parse_dap_arguments(cmd_args)` with `sys.argv[0]` basename `prog`; `slurm_cpus` is `SLURM_CPUS_PER_TASK`.
pub fn parse_dap_arguments(prog: &str, cmd_args: &[String], slurm_cpus: Option<&str>) -> DapArgsResult {
    let mut out = String::new();
    let mut hooked = false;
    let outcome = run(prog, cmd_args, slurm_cpus, &mut out, &mut hooked);
    let (outcome, stderr) = match outcome {
        Ok(ns) => (DapArgsOutcome::Args(ns), String::new()),
        Err(Fail::Exit(c, o, e)) => { out.push_str(&o); (DapArgsOutcome::Exit(c), e) }
        Err(Fail::Exc(e)) => (DapArgsOutcome::Exception(e), String::new()),
    };
    DapArgsResult { outcome, stdout: out, stderr, hooked }
}

enum Fail { Exit(i32, String, String), Exc(String) }

impl From<String> for Fail { fn from(e: String) -> Self { Fail::Exc(e) } }
impl From<&str> for Fail { fn from(e: &str) -> Self { Fail::Exc(e.to_string()) } }

/// One argparse pass: `parse_raw` with the given actions (index 0 = help).
fn pass(prog: &str, usage: &str, help: &str, acts: &[Act], argv: &[String]) -> Result<(crate::py_argparse::Parsed, Vec<String>), Fail> {
    let opts: Vec<Vec<&str>> = acts.iter().map(|a| a.opts.iter().map(|s| s.as_str()).collect()).collect();
    let opt_refs: Vec<&[&str]> = opts.iter().map(|v| v.as_slice()).collect();
    let nargs: Vec<usize> = acts.iter().map(|a| a.nargs).collect();
    let check = |k: usize, args: &[String]| -> Result<(), CheckErr> { get_values(&acts[k], args).map(|_| ()) };
    let parser = parser_for(prog, usage, help, &opt_refs, &nargs, &check);
    parser.parse_raw(argv).map_err(|e| match e {
        ParseErr::Exit((c, o, e)) => Fail::Exit(c, o, e),
        ParseErr::Exception(e) => Fail::Exc(e),
    })
}

fn run(prog: &str, cmd_args: &[String], slurm_cpus: Option<&str>, out: &mut String, hooked: &mut bool) -> Result<Vec<(String, PyVal)>, Fail> {
    let mut b = Builder { acts: vec![], next_id: 0, defaults: vec![] };
    static_actions(&mut b);
    let static_usage = usage_of(prog, &b.acts);
    let static_help = format!("{static_usage}{STATIC_HELP_BODY}");
    let perr = |usage: &str, msg: &str| Fail::Exit(2, String::new(), format!("{usage}{prog}: error: {msg}\n"));
    // 2. first pass (parse_known_args); the static defaults are not strings, so no conversion applies
    let (p0, missing0) = pass(prog, &static_usage, &static_help, &b.acts, cmd_args)?;
    if !missing0.is_empty() {
        return Err(perr(&static_usage, &format!("the following arguments are required: {}", missing0.join(", "))));
    }
    let config_yaml = p0.positionals[2].clone();
    out.push_str(&format!("# Reading configuration: {config_yaml}\n"));
    let config = crate::pyyaml_load::safe_load_file(&config_yaml)?;
    let PyVal::Dict(mut cfg) = config else { return Err(Fail::Exc("ValueError: DAP YAML configuration must contain a dictionary".into())) };
    // 3. YAML parameters
    let is_key = |k: &PyVal, name: &str| matches!(k, PyVal::Str(s) if s == name);
    let lvmdap_dir = cfg.iter().find(|(k, _)| is_key(k, "lvmdap_dir")).map(|(_, v)| v.clone()).unwrap_or(PyVal::Str(String::new()));
    cfg.retain(|(k, _)| !is_key(k, "stellar_ccf"));
    cfg.retain(|(k, _)| !is_key(k, "stellar-ccf"));
    for key in ["gaia_foreground", "gaia_refresh", "gaia_offline"] {
        let (a, h) = (format!("--{key}"), format!("--{}", key.replace('_', "-")));
        b.add(&[&a, &h], key, OPTIONAL, Conv::Bool, None, Def::Suppress, None);
    }
    for (key, conv) in [("gaia_star_gmax", Conv::Float), ("gaia_star_nmax", Conv::Int), ("gaia_star_seeing_arcsec", Conv::Float),
                        ("gaia_frac_dominated", Conv::Float), ("gaia_tap_url", Conv::Str), ("gaia_cache_dir", Conv::Str),
                        ("gaia_footprint", Conv::Str), ("gaia_radius", Conv::Float), ("gaia_timeout", Conv::Float)] {
        let (a, h) = (format!("--{key}"), format!("--{}", key.replace('_', "-")));
        b.add(&[&a, &h], key, 1, conv, None, Def::Suppress, None);
    }
    let sub = b.val(PyVal::Str("subtract".into()));
    b.add(&["--gaia-star-cleaning-method", "--gaia_star_cleaning_method"], "gaia_star_cleaning_method", 1, Conv::None,
          Some(&["interpolate", "subtract"]), sub, None);
    let existing = b.option_strings();
    for (key, value) in cfg {
        let PyVal::Str(key) = key else {
            return Err(Fail::Exc(format!("TypeError: can only concatenate str (not \"{}\") to str", crate::yaml_edit::py_type_name(&key)?)));
        };
        let value = match value {
            PyVal::Str(s) => match &lvmdap_dir {
                PyVal::Str(d) => PyVal::Str(s.replace("..", d)),
                o => return Err(Fail::Exc(format!("TypeError: replace() argument 2 must be str, not {}", type_name_for_replace(o)?))),
            },
            v => v,
        };
        let option = format!("--{key}");
        if existing.contains(&option) {
            // parser.set_defaults(**{key: value})
            let d = b.val(value.clone());
            let Def::Val(_, id) = d else { unreachable!() };
            match b.defaults.iter_mut().find(|(k, _, _)| *k == key) { Some(e) => { e.1 = value.clone(); e.2 = id; } None => b.defaults.push((key.clone(), value.clone(), id)) }
            for a in b.acts.iter_mut().filter(|a| a.dest == key) { a.default = Def::Val(value.clone(), id); }
        } else {
            let dest = option.trim_start_matches('-').replace('-', "_");
            if dest.is_empty() { return Err(Fail::Exc("Unsupported: an option with an empty dest".into())); }
            let d = b.val(value);
            b.add(&[&option], &dest, 1, Conv::None, None, d, None);
        }
    }
    // 4. --flux-scale
    if b.option_strings().iter().any(|s| s == "--flux-scale") {
        return Err(Fail::Exc("ArgumentError: argument --flux-scale: conflicting option string: --flux-scale".into()));
    }
    let fs = b.val(PyVal::List(vec![PyVal::Int(-1), PyVal::Int(1)]));
    b.add(&["--flux-scale"], "flux_scale", 2, Conv::NpF64, None, fs, Some("min max"));
    // 5. final parse_args
    let usage = usage_of(prog, &b.acts);
    let (p, missing) = pass(prog, &usage, "", &b.acts, cmd_args)?;
    // namespace: action defaults (positionals after the help action), then parser defaults
    let mut ns: Vec<(String, PyVal, Option<usize>)> = vec![];
    let has = |ns: &Vec<(String, PyVal, Option<usize>)>, d: &str| ns.iter().position(|e| e.0 == d);
    let mut order: Vec<Result<usize, usize>> = vec![Ok(0)];
    order.extend((0..POSITIONALS.len()).map(Err));
    order.extend((1..b.acts.len()).map(Ok));
    for o in &order {
        match o {
            Err(i) => if has(&ns, POSITIONALS[*i]).is_none() { ns.push((POSITIONALS[*i].into(), PyVal::None, None)); },
            Ok(k) => {
                let a = &b.acts[*k];
                if let Def::Val(v, id) = &a.default { if has(&ns, &a.dest).is_none() { ns.push((a.dest.clone(), v.clone(), Some(*id))); } }
            }
        }
    }
    for (k, v, id) in &b.defaults { if has(&ns, k).is_none() { ns.push((k.clone(), v.clone(), Some(*id))); } }
    // parsed values: positionals, then the options in first-action order
    let mut dests_given: Vec<&str> = vec![];
    for (i, v) in p.positionals.iter().enumerate() {
        let j = has(&ns, POSITIONALS[i]).unwrap();
        ns[j] = (POSITIONALS[i].into(), PyVal::Str(v.clone()), None);
        dests_given.push(POSITIONALS[i]);
    }
    for &k in &p.order {
        let a = &b.acts[k];
        if dests_given.contains(&a.dest.as_str()) { return Err(Fail::Exc("Unsupported: two given actions share a dest".into())); }
        dests_given.push(&a.dest);
        let args = p.values[k].clone().unwrap_or_default();
        let v = get_values(a, &args).map_err(|e| match e { CheckErr::Arg(m) | CheckErr::Exc(m) => Fail::Exc(format!("Unsupported: reconversion failed: {m}")) })?;
        match has(&ns, &a.dest) { Some(j) => ns[j] = (a.dest.clone(), v, None), None => ns.push((a.dest.clone(), v, None)) }
    }
    // unseen actions: convert string defaults that are still the namespace value
    for (k, a) in b.acts.iter().enumerate() {
        if p.given[k] { continue; }
        let Def::Val(PyVal::Str(s), id) = &a.default else { continue };
        let Some(j) = has(&ns, &a.dest) else { continue };
        if ns[j].2 != Some(*id) { continue; }
        let v = convert(a.conv, s).map_err(|e| match e {
            CheckErr::Arg(m) => perr(&usage, &format!("argument {}: {m}", a.opts.join("/"))),
            CheckErr::Exc(e) => Fail::Exc(e),
        })?;
        ns[j] = (a.dest.clone(), v, None);
    }
    if !missing.is_empty() { return Err(perr(&usage, &format!("the following arguments are required: {}", missing.join(", ")))); }
    if !p.extras.is_empty() { return Err(perr(&usage, &format!("unrecognized arguments: {}", p.extras.join(" ")))); }
    let mut ns: Vec<(String, PyVal)> = ns.into_iter().map(|(k, v, _)| (k, v)).collect();
    let get = |ns: &Vec<(String, PyVal)>, k: &str| ns.iter().position(|e| e.0 == k);
    // args.do_pilot_fit = resolve_pilot_fit(args.do_pilot_fit)
    let j = get(&ns, "do_pilot_fit").ok_or("AttributeError: 'Namespace' object has no attribute 'do_pilot_fit'")?;
    let text;
    let arg = match &ns[j].1 {
        PyVal::None => None,
        PyVal::Bool(x) | PyVal::NpBool(x) => Some(crate::dap_models::BoolArg::Bool(*x)),
        PyVal::Str(s) => Some(crate::dap_models::BoolArg::Text(s.as_str())),
        o => { text = py_str(o)?; Some(crate::dap_models::BoolArg::Text(text.as_str())) }
    };
    let pilot = crate::dap_models::resolve_pilot_fit(arg).map_err(|m| format!("ValueError: {m}"))?;
    ns[j].1 = PyVal::Bool(pilot);
    let j = get(&ns, "fiber_workers").ok_or("AttributeError: 'Namespace' object has no attribute 'fiber_workers'")?;
    let w = match &ns[j].1 {
        PyVal::None => crate::fiber_parallel::WorkerArg::None,
        PyVal::Int(i) | PyVal::NpInt64(i) => crate::fiber_parallel::WorkerArg::Int(*i),
        o => crate::fiber_parallel::WorkerArg::Text(py_str(o)?),
    };
    ns[j].1 = PyVal::Int(crate::fiber_parallel::worker_count(w, slurm_cpus)?);
    out.push_str(&format!("{}\n", py_repr_value(&PyVal::List(cmd_args.iter().map(|s| PyVal::Str(s.clone())).collect()))?));
    let repr = namespace_repr(&ns)?;
    out.push_str(&format!("{repr}\n"));
    let debug = get(&ns, "debug").map(|j| truthy(&ns[j].1)).ok_or("AttributeError: 'Namespace' object has no attribute 'debug'")?;
    if !debug {
        *hooked = true;
    } else {
        out.push_str(&crate::set_dap_redshift::pprint_str("COMMAND LINE ARGUMENTS")?);
        out.push_str(&crate::set_dap_redshift::pprint_str(&format!("{repr}\n"))?);
    }
    let plot = get(&ns, "plot").map(|j| ns[j].1.clone()).ok_or("AttributeError: 'Namespace' object has no attribute 'plot'")?;
    let is_one = match plot {
        PyVal::Bool(x) | PyVal::NpBool(x) => x, PyVal::Int(i) | PyVal::NpInt64(i) => i == 1,
        PyVal::Float(f) | PyVal::NpFloat64(f) => f == 1.0, _ => false,
    };
    if is_one { out.push_str("# Visualize fitting...\n"); }
    Ok(ns)
}
