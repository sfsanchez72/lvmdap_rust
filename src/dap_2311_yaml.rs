//! `lvmdap/_cmdline/dap.231118.py::_dap_yaml` and `dap.231124.py::_dap_yaml` (archival `lvm-dap-yaml` drivers).
//! The two bodies are identical up to the `--flux-scale` argument. Its `type=np.float` raises AttributeError
//! under the pinned NumPy 2.3.5: the alias was removed in 1.24. Neither function gets past that line, and
//! everything after it is unreachable in the reference environment.
//!
//! Replicated, in order:
//! - The first argparse parser (CPython 3.12.16 through `py_argparse`): positionals `lvm_file`, `label`,
//!   `config_yaml` and `-d/--debug`, with `parse_args` (help, missing positionals, unrecognized arguments).
//! - `print(cmd_args)` (list repr) and `print(args)` (Namespace repr).
//! - Without `--debug`, `sys.excepthook = _no_traceback` (`hooked`); with it, the two `pprint` calls.
//! - `print(args.config_yaml)`, then `yaml.safe_load(open(config_yaml))`. The verified `pyyaml_load` port gives
//!   the OSError and YAML errors.
//! - For each item of the loaded mapping, in order:
//!   - a string value is first replaced with `v.replace('..', dap_config_args['lvmdap_dir'])`, which raises
//!     KeyError when the key is absent and TypeError when its value is not a str;
//!   - then `parser.add_argument('--' + k, default=v)`, which raises TypeError for a non-str key, the argparse
//!     ValueError for an empty dest, and ArgumentError for `--help` / `--debug` conflicts.
//!   A non-mapping document raises AttributeError (`'list' object has no attribute 'items'`).
//! - Then the AttributeError of `np.float`, with NumPy 2.3.5's message.
//! Refused (Unsupported): YAML values the loader cannot represent (opaque objects as non-str keys).

use crate::py_help::{HAct, Nargs};
use crate::pyyaml_dump::{py_repr_string, PyVal};

/// Outcome of the call: an argparse exit (code) or the uncaught exception `Type: message`. The function never
/// returns normally under NumPy 2.
#[derive(Debug, PartialEq)]
pub enum Outcome { Exit(i32), Exception(String) }

#[derive(Debug)]
pub struct Dap2311Result { pub outcome: Outcome, pub stdout: String, pub stderr: String, pub hooked: bool }

/// NumPy 2.3.5 `numpy.__getattr__('float')` message.
pub const NP_FLOAT_ERROR: &str = "module 'numpy' has no attribute 'float'.\n`np.float` was a deprecated alias for the builtin `float`. To avoid this error in existing code, use `float` by itself. Doing this will not modify any behavior and is safe. If you specifically wanted the numpy scalar type, use `np.float64` here.\nThe aliases was originally deprecated in NumPy 1.20; for more details and guidance see the original release note at:\n    https://numpy.org/devdocs/release/1.20.0-notes.html#deprecations";

const POSITIONALS: [&str; 3] = ["lvm_file", "label", "config_yaml"];

fn acts() -> Vec<HAct> {
    vec![
        HAct::help_action(),
        HAct::opt(&[], "lvm_file", Nargs::One, Some("lvm_file"), None, Some("input LVM spectrum to fit")),
        HAct::opt(&[], "label", Nargs::One, None, None, Some("string to label the current run")),
        HAct::opt(&[], "config_yaml", Nargs::One, None, None, Some("config_yaml with the fitting parameters")),
        HAct::opt(&["-d", "--debug"], "debug", Nargs::Zero, None, None, Some("debugging mode. Defaults to false.")),
    ]
}

enum Fail { Exit(i32, String, String), Exc(String) }
impl From<String> for Fail { fn from(s: String) -> Fail { Fail::Exc(s) } }

/// `_dap_yaml(cmd_args)` with `sys.argv[0]` basename `prog`, for a terminal of `columns` columns.
pub fn dap_2311_yaml(prog: &str, cmd_args: &[String], columns: usize) -> Dap2311Result {
    let mut r = Dap2311Result { outcome: Outcome::Exception(String::new()), stdout: String::new(), stderr: String::new(), hooked: false };
    match run(prog, cmd_args, columns, &mut r) {
        Fail::Exit(c, o, e) => { r.stdout.push_str(&o); r.stderr.push_str(&e); r.outcome = Outcome::Exit(c); }
        Fail::Exc(e) => r.outcome = Outcome::Exception(e),
    }
    r
}

fn type_name(v: &PyVal) -> Result<String, String> {
    Ok(match v { PyVal::None => "None".into(), o => crate::yaml_edit::py_type_name(o)?.to_string() })
}

fn run(prog: &str, cmd_args: &[String], columns: usize, r: &mut Dap2311Result) -> Fail {
    match run_inner(prog, cmd_args, columns, r) { Ok(f) | Err(f) => f }
}

fn run_inner(prog: &str, cmd_args: &[String], columns: usize, r: &mut Dap2311Result) -> Result<Fail, Fail> {
    use crate::py_argparse::{ParseErr, Parser};
    let acts = acts();
    let help = crate::py_help::format_help(prog, Some("lvm-dap-yaml LVM_FILE OUTPUT_LABEL CONFIG.YAML"), &acts, columns)?;
    let usage = crate::py_help::usage(prog, &acts, columns - 2);
    let opts: Vec<Vec<&str>> = acts.iter().filter(|a| !a.opts.is_empty()).map(|a| a.opts.iter().map(|s| s.as_str()).collect()).collect();
    let opt_refs: Vec<&[&str]> = opts.iter().map(|v| v.as_slice()).collect();
    let nargs = [0usize, 0];
    let parser = Parser { prog, usage: &usage, help: &help, positionals: &POSITIONALS, options: &opt_refs, known: false, nargs: &nargs,
                          check: None, required: &[] };
    let p = match parser.parse_ex(cmd_args) {
        Ok(p) => p,
        Err(ParseErr::Exit((c, o, e))) => return Err(Fail::Exit(c, o, e)),
        Err(ParseErr::Exception(e)) => return Err(Fail::Exc(e)),
    };
    let pos: Vec<String> = p.positionals.clone();
    let debug = p.given[1];
    // print(cmd_args); print(args)
    let items: Vec<String> = cmd_args.iter().map(|a| py_repr_string(a)).collect::<Result<_, _>>()?;
    r.stdout.push_str(&format!("[{}]\n", items.join(", ")));
    let s = |v: &str| PyVal::Str(v.to_string());
    let ns: Vec<(String, PyVal)> = vec![("lvm_file".into(), s(&pos[0])), ("label".into(), s(&pos[1])),
                                        ("config_yaml".into(), s(&pos[2])), ("debug".into(), PyVal::Bool(debug))];
    let repr = crate::dap_args::namespace_repr(&ns)?;
    r.stdout.push_str(&format!("{repr}\n"));
    if !debug {
        r.hooked = true;
    } else {
        r.stdout.push_str(&crate::set_dap_redshift::pprint_str("COMMAND LINE ARGUMENTS")?);
        r.stdout.push_str(&crate::set_dap_redshift::pprint_str(&format!("{repr}\n"))?);
    }
    r.stdout.push_str(&format!("{}\n", pos[2]));
    let config = crate::pyyaml_load::safe_load_file(&pos[2])?;
    let PyVal::Dict(cfg) = &config else {
        return Err(Fail::Exc(format!("AttributeError: '{}' object has no attribute 'items'", type_name(&config)?.replace("None", "NoneType"))));
    };
    // option strings registered so far: -h/--help, -d/--debug
    let mut existing: Vec<String> = vec!["-h".into(), "--help".into(), "-d".into(), "--debug".into()];
    for (k, v) in cfg {
        if let PyVal::Str(_) = v {
            let dir = cfg.iter().find(|(kk, _)| matches!(kk, PyVal::Str(x) if x == "lvmdap_dir")).map(|(_, d)| d)
                .ok_or_else(|| Fail::Exc("KeyError: 'lvmdap_dir'".into()))?;
            if !matches!(dir, PyVal::Str(_)) {
                return Err(Fail::Exc(format!("TypeError: replace() argument 2 must be str, not {}", type_name(dir)?)));
            }
        }
        let PyVal::Str(key) = k else {
            return Err(Fail::Exc(format!("TypeError: can only concatenate str (not \"{}\") to str", type_name(k)?.replace("None", "NoneType"))));
        };
        let option = format!("--{key}");
        if option.trim_start_matches('-').is_empty() {
            return Err(Fail::Exc(format!("ValueError: dest= is required for options like {}", py_repr_string(&option)?)));
        }
        if existing.contains(&option) {
            return Err(Fail::Exc(format!("ArgumentError: argument {option}: conflicting option string: {option}")));
        }
        existing.push(option);
    }
    Err(Fail::Exc(format!("AttributeError: {NP_FLOAT_ERROR}")))
}

/// `dap.231118.py::_main(cmd_args)` / `dap.231124.py::_main(cmd_args)`. The third `parser.add_argument` passes
/// `type=np.float`, so building the parser raises NumPy 2.3.5's AttributeError before any argument is parsed or
/// anything is printed. `sys.excepthook` is not installed yet (`hooked` false). The result is the same for every
/// `cmd_args`.
pub fn dap_2311_main(_cmd_args: &[String]) -> Dap2311Result {
    Dap2311Result { outcome: Outcome::Exception(format!("AttributeError: {NP_FLOAT_ERROR}")), stdout: String::new(),
                    stderr: String::new(), hooked: false }
}
