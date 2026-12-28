//! `gas_cube_extractor._main(cmd_args)` (lvmdap/_cmdline/gas_cube_extractor.py:280).
//!
//! The pinned module cannot be imported: `from lvmdap._cmdline.dap import N_MC` fails because dap.py defines
//! `N_MC` only inside a function (and matplotlib is absent from the validation environment). The port is the
//! function as written, with `N_MC` and `CWD` (the import-time `os.getcwd()`) supplied by the caller. Relative
//! paths are resolved against the process working directory, as in Python.
//!
//! Every reachable run ends at `get_gas_cube`, which raises the NumPy 2 `np.int` AttributeError before using its
//! arguments (see `gas_elines_rss::get_gas_cube`). The steps before it are replicated with their prints and
//! errors:
//! - argparse, including the help text;
//! - the excepthook switch and the debug pprints;
//! - the emission-line list;
//! - `os.walk` with the sorted cube list;
//! - the per-cube file checks and messages;
//! - the cube and output-RSS reads with their `get_wave_from_header` calls;
//! - the good-pixel mask and `get_cs_map`.
//! The error cube's `gaussian_filter` result is never used before that exception, so only its input checks
//! (second HDU present, 3-D data) are evaluated.

use crate::py_help::{HAct, Nargs};
use crate::pyyaml_dump::PyVal;
use std::path::Path;

pub const CUBE_PATTERN: &str = ".cube.fits.gz";
pub const SLICE_CONFIG_PATH: &str = "../../_fitting-data/_configs/slice_V.conf";
pub const EMISSION_LINES_LIST: &str = "../../_fitting-data/_configs/MaNGA/emission_lines_momana.txt";
pub const RGB_ELINES: [&str; 3] = ["[NII]", "Halpha", "[OIII]"];
pub const KIND_CHOICES: [&str; 2] = ["manga", "muse"];
const MANGA_SCALE: f64 = 0.5;
const MUSE_SCALE: f64 = 0.2;
const MUSE_PSF: f64 = 1.0;

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome { Done, Exit(i32), Exception(String) }

#[derive(Debug, Clone)]
pub struct GasMainResult { pub outcome: Outcome, pub stdout: String, pub stderr: String, pub hooked: bool }

/// `posixpath.join(a, *p)`
pub fn pjoin(parts: &[&str]) -> String {
    let mut path = parts[0].to_string();
    for b in &parts[1..] {
        if b.starts_with('/') { path = b.to_string(); } else if path.is_empty() || path.ends_with('/') { path.push_str(b); } else { path.push('/'); path.push_str(b); }
    }
    path
}

/// `str(KeyError(msg))` is `repr(msg)`.
fn wave_err(e: crate::pyfits::FitsError) -> String {
    match e { crate::pyfits::FitsError::Key(m) => format!("KeyError: {}", crate::dap_models::py_repr_str(&m)), e => format!("Unsupported: {e:?}") }
}

fn isfile(p: &str) -> bool { std::fs::metadata(p).map(|m| m.is_file()).unwrap_or(false) }

/// `os.walk(top)` (topdown, onerror None, followlinks False): (root, nondir names) in visiting order.
fn walk(top: &str) -> Result<Vec<(String, Vec<String>)>, String> {
    let mut out = Vec::new();
    let mut stack = vec![top.to_string()];
    while let Some(t) = stack.pop() {
        if t.is_empty() { continue; } // os.scandir('') raises FileNotFoundError (ignored)
        let rd = match std::fs::read_dir(&t) { Ok(r) => r, Err(_) => continue };
        let (mut dirs, mut nondirs) = (Vec::new(), Vec::new());
        for e in rd {
            let e = match e { Ok(e) => e, Err(_) => break };
            let name = e.file_name().into_string().map_err(|_| "Unsupported: non-UTF-8 file name".to_string())?;
            // entry.is_dir() follows symlinks; OSError counts as not a directory
            let is_dir = std::fs::metadata(e.path()).map(|m| m.is_dir()).unwrap_or(false);
            if is_dir { dirs.push(name) } else { nondirs.push(name) }
        }
        for d in dirs.iter().rev() {
            let np = pjoin(&[&t, d]);
            let link = std::fs::symlink_metadata(&np).map(|m| m.file_type().is_symlink()).unwrap_or(false);
            if !link { stack.push(np); }
        }
        out.push((t, nondirs));
    }
    Ok(out)
}

fn acts(cwd: &str, n_mc: i64) -> Vec<HAct> {
    let kind_help = format!("survey name. This will define the path structure for Pipe3D dataproducts. Choices are: ['manga', 'muse'], defaults to 'manga'");
    vec![
        HAct::help_action(),
        HAct::opt(&["--pointing"], "pointing", Nargs::One, None, None, Some("optional pointing for which gas cube will be extracted. If not given, run analysis on all cubes found")),
        HAct::opt(&["-i", "--input-path"], "input_path", Nargs::One, Some("path"), None, Some(&format!("path to the inputs. Defaults to '{cwd}'"))),
        HAct::opt(&["-p", "--dataproducts-path"], "dataproducts_path", Nargs::One, Some("path"), None, Some(&format!("path where to find Pipe3D maps. Defatuls to '{cwd}'"))),
        HAct::opt(&["-o", "--output-path"], "output_path", Nargs::One, Some("path"), None, Some(&format!("path to the analyzed RSS spectra and where to save outputs of this script. Defaults to '{cwd}'"))),
        HAct::opt(&["--kind"], "kind", Nargs::One, Some("survey"), Some(&KIND_CHOICES), Some(&kind_help)),
        HAct::opt(&["--slice-config-file"], "slice_config_file", Nargs::One, Some("filename"), None, Some(&format!("filename of the slice configuration file. Defaults to '{SLICE_CONFIG_PATH}'"))),
        HAct::opt(&["--elines-list-file"], "elines_list_file", Nargs::One, Some("filename"), None, Some(&format!("filename of the emission lines list to use in moment analysis. Defaults to '{EMISSION_LINES_LIST}'"))),
        HAct::opt(&["-n", "--n-mc"], "n_mc", Nargs::One, None, None, Some(&format!("number of MC realisations for the moment analysis. Defaults to {n_mc}"))),
        HAct::opt(&["--rgb-elines"], "rgb_elines", Nargs::N(3), None, None, Some(&format!("name of the emission lines to use for RGB composed image of gas cube. Defaults to {}", RGB_ELINES.join(", ")))),
        HAct::opt(&["--overwrite"], "overwrite", Nargs::Zero, None, None, Some("whether to overwrite output files or not (default)")),
        HAct::opt(&["-v", "--verbose"], "verbose", Nargs::Zero, None, None, Some("if given, shows information about the progress of the script")),
        HAct::opt(&["-d", "--debug"], "debug", Nargs::Zero, None, None, Some("run in debugging mode")),
    ]
}

/// `_main(cmd_args)` run as `prog`, with the module's `CWD` and `N_MC`, for a terminal of `columns` columns.
pub fn gas_cube_extractor_main(prog: &str, argv: &[String], cwd: &str, n_mc: i64, columns: usize) -> GasMainResult {
    let mut r = GasMainResult { outcome: Outcome::Done, stdout: String::new(), stderr: String::new(), hooked: false };
    match run(prog, argv, cwd, n_mc, columns, &mut r) {
        Ok(()) => {}
        Err(Fail::Exit(code, out, err)) => { r.stdout.push_str(&out); r.stderr.push_str(&err); r.outcome = Outcome::Exit(code); }
        Err(Fail::Exc(e)) => r.outcome = Outcome::Exception(e),
    }
    r
}

enum Fail { Exit(i32, String, String), Exc(String) }
impl From<String> for Fail { fn from(s: String) -> Fail { Fail::Exc(s) } }
impl From<&str> for Fail { fn from(s: &str) -> Fail { Fail::Exc(s.to_string()) } }

fn run(prog: &str, argv: &[String], cwd: &str, n_mc: i64, columns: usize, r: &mut GasMainResult) -> Result<(), Fail> {
    use crate::py_argparse::{CheckErr, ParseErr, Parser};
    let acts = acts(cwd, n_mc);
    let help = crate::py_help::format_help(prog, Some("Run gas cube extraction from RSS analysis"), &acts, columns)?;
    let usage = crate::py_help::usage(prog, &acts, columns - 2);
    let opts: Vec<Vec<&str>> = acts.iter().map(|a| a.opts.iter().map(|s| s.as_str()).collect()).collect();
    let opt_refs: Vec<&[&str]> = opts.iter().map(|v| v.as_slice()).collect();
    let nargs: Vec<usize> = acts.iter().map(|a| match a.nargs { Nargs::Zero => 0, Nargs::One => 1, Nargs::N(k) => k, Nargs::Optional => crate::py_argparse::OPTIONAL }).collect();
    let check = |k: usize, args: &[String]| -> Result<(), CheckErr> {
        if k == 5 && !KIND_CHOICES.contains(&args[0].as_str()) {
            return Err(CheckErr::Arg(format!("invalid choice: {} (choose from manga, muse)", crate::dap_models::py_repr_str(&args[0]))));
        }
        if k == 8 {
            match crate::local_runner::cli_int(&args[0]) {
                Ok(Some(_)) => {}
                Ok(None) => return Err(CheckErr::Arg(format!("invalid int value: {}", crate::dap_models::py_repr_str(&args[0])))),
                Err(e) => return Err(CheckErr::Exc(e)),
            }
        }
        Ok(())
    };
    let parser = Parser { prog, usage: &usage, help: &help, positionals: &[], options: &opt_refs, known: false, nargs: &nargs,
                          check: Some(&check), required: &[] };
    let p = match parser.parse_ex(argv) {
        Ok(p) => p,
        Err(ParseErr::Exit((c, o, e))) => return Err(Fail::Exit(c, o, e)),
        Err(ParseErr::Exception(e)) => return Err(Fail::Exc(e)),
    };
    let sval = |k: usize| p.values[k].as_ref().map(|v| v[0].clone());
    let pointing = sval(1);
    let input_path = sval(2).unwrap_or_else(|| cwd.to_string());
    let dp_path = sval(3).unwrap_or_else(|| cwd.to_string());
    let out_path = sval(4).unwrap_or_else(|| cwd.to_string());
    let kind = sval(5).unwrap_or_else(|| "manga".to_string());
    let slice_conf = sval(6).unwrap_or_else(|| SLICE_CONFIG_PATH.to_string());
    let elines_file = sval(7).unwrap_or_else(|| EMISSION_LINES_LIST.to_string());
    let n_mc_v = match sval(8) { Some(s) => crate::local_runner::cli_int(&s)?.unwrap(), None => n_mc };
    let rgb: Vec<String> = p.values[9].clone().unwrap_or_else(|| RGB_ELINES.iter().map(|s| s.to_string()).collect());
    let (overwrite, verbose, debug) = (p.given[10], p.given[11], p.given[12]);
    let _ = verbose;
    if !debug {
        r.hooked = true;
    } else {
        let s = |v: &str| PyVal::Str(v.to_string());
        let ns: Vec<(String, PyVal)> = vec![
            ("pointing".into(), pointing.as_deref().map_or(PyVal::None, s)), ("input_path".into(), s(&input_path)),
            ("dataproducts_path".into(), s(&dp_path)), ("output_path".into(), s(&out_path)), ("kind".into(), s(&kind)),
            ("slice_config_file".into(), s(&slice_conf)), ("elines_list_file".into(), s(&elines_file)),
            ("n_mc".into(), PyVal::Int(n_mc_v)), ("rgb_elines".into(), PyVal::List(rgb.iter().map(|v| s(v)).collect())),
            ("overwrite".into(), PyVal::Bool(overwrite)), ("verbose".into(), PyVal::Bool(verbose)), ("debug".into(), PyVal::Bool(debug)),
        ];
        let repr = crate::dap_args::namespace_repr(&ns)?;
        r.stdout.push_str(&crate::set_dap_redshift::pprint_str("COMMAND LINE ARGUMENTS")?);
        r.stdout.push_str(&crate::set_dap_redshift::pprint_str(&format!("{repr}\n"))?);
    }
    // read moment analysis lines list
    let raw = std::fs::read(&elines_file).map_err(|e| crate::local_runner::os_err(&e, Path::new(&elines_file)))?;
    let text = String::from_utf8(raw).map_err(|_| "Unsupported: emission-line list is not UTF-8")?;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut rest = text.as_str();
    while !rest.is_empty() {
        let (rec, tail) = match rest.find('\n') { Some(i) => (&rest[..=i], &rest[i + 1..]), None => (rest, "") };
        rest = tail;
        if rec.starts_with('#') { continue; }
        let split: Vec<&str> = rec.split(|c: char| crate::py_textio::py_isspace(c)).filter(|t| !t.is_empty()).collect();
        let first = *split.first().ok_or("IndexError: list index out of range")?;
        if crate::set_dap_redshift::str_float(first)?.is_none() {
            return Err(format!("ValueError: could not convert string to float: {}", crate::dap_models::py_repr_str(first)).into());
        }
        if split.len() < 2 { return Err("IndexError: list index out of range".into()); }
    }
    let spatial_psf = if kind == "manga" { 2.4 / 2.355 / MANGA_SCALE } else { MUSE_PSF / MUSE_SCALE };
    let _ = (spatial_psf, slice_conf, rgb);
    let mut cubes: Vec<String> = Vec::new();
    for (root, files) in walk(&input_path)? {
        for f in files {
            let keep = f.ends_with(CUBE_PATTERN) && pointing.as_deref().is_none_or(|pt| f.starts_with(pt));
            if keep { cubes.push(pjoin(&[&root, &f])); }
        }
    }
    cubes.sort();
    for cube_path in &cubes {
        let base = cube_path.rsplit('/').next().unwrap();
        let label = match &pointing { None => base.replace(CUBE_PATTERN, ""), Some(p) => p.clone() };
        let cs_paths = [pjoin(&[&dp_path, &label, &format!("cont_seg.{label}.fits.gz")]), pjoin(&[&dp_path, &format!("cont_seg.{label}.fits.gz")])];
        let out_rss_path = pjoin(&[&out_path, &format!("output.{label}.fits.gz")]);
        let elines_path = pjoin(&[&out_path, &format!("elines_{label}")]);
        let cs_exists: Vec<&String> = cs_paths.iter().filter(|p| isfile(p)).collect();
        r.stdout.push_str(&format!("{out_rss_path}\n"));
        let cs_path = match cs_exists.first() {
            None => { r.stdout.push_str(&format!("CS map file for cube {label} is missing\n")); continue; }
            Some(p) => (*p).clone(),
        };
        if !isfile(&out_rss_path) { r.stdout.push_str(&format!("output RSS for cube {label} is missing\n")); continue; }
        if !isfile(&elines_path) { r.stdout.push_str(&format!("output elines for cube {label} is missing\n")); continue; }
        let outputs = ["-gas.cube.fits.gz", "-rsp.cube.fits.gz", "-moments.cube.fits.gz", "-dezonification.map.fits.gz"]
            .map(|s| pjoin(&[&out_path, &format!("{label}{s}")]));
        if outputs.iter().filter(|p| isfile(p)).count() == 4 && !overwrite { continue; }
        // read original cube
        let hdus = crate::pyfits::read_hdus(Path::new(cube_path)).map_err(|e| format!("Unsupported: {e:?}"))?;
        let h1 = hdus.get(1).ok_or("IndexError: list index out of range")?;
        let d1 = h1.data.as_ref().ok_or("Unsupported: cube error HDU without data")?;
        if d1.shape.len() != 3 { return Err("RuntimeError: sequence argument must have length equal to input rank".into()); }
        crate::pyfits::get_wave_from_header(&hdus[0].header, Some(3)).map_err(wave_err)?;
        let d0 = hdus[0].data.as_ref().ok_or("Unsupported: cube without primary data")?;
        if d0.shape.len() != 3 { return Err("Unsupported: cube data is not 3-D".into()); }
        let (nw, ny, nx) = (d0.shape[0], d0.shape[1], d0.shape[2]);
        let nonzero: Vec<bool> = match &d0.pixels {
            crate::pyfits::Pixels::F32(v) => v.iter().map(|&x| x != 0.0 && !x.is_nan()).collect(),
            crate::pyfits::Pixels::F64(v) => v.iter().map(|&x| x != 0.0 && !x.is_nan()).collect(),
            _ => return Err("Unsupported: integer cube".into()),
        };
        let mut mask = vec![false; ny * nx];
        for w in 0..nw { for k in 0..ny * nx { mask[k] |= nonzero[w * ny * nx + k]; } }
        // read RSS fitting output
        let rss = crate::pyfits::read_hdus(Path::new(&out_rss_path)).map_err(|e| format!("Unsupported: {e:?}"))?;
        crate::pyfits::get_wave_from_header(&rss[0].header, None).map_err(wave_err)?;
        crate::gas_elines_rss::get_cs_map(Path::new(&cs_path), &mask, &[ny, nx])?;
        crate::gas_elines_rss::get_gas_cube(&[], &[], &[], &[], &[], &[], &label, "", 0.0)?;
    }
    Ok(())
}
