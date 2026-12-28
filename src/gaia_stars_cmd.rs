//! `lvmdap/_cmdline/gaia_stars.py` (LVM-DAP 2.1.6): `prefetch_frame` and `prefetch`.
//!
//! - `prefetch_frame(frame, exposure, options)`: the manifest row of one frame. Fields are in FIELDS order with
//!   values as `csv.DictWriter` writes them (`str()`): `seconds` is `round(perf_counter() - start, 3)`, and any
//!   exception from `exposure_geometry`/`acquire`/the meta lookups gives `status='failed'` with `Type: message`.
//! - `prefetch(options)`:
//!   - the existing manifest (`csv.DictReader`) is read and keyed by (frame, gmax, radius, nmax);
//!   - the frames are each directory's `lvmSFrame*.fits*` (sorted) or the file itself, deduplicated by
//!     `Path.resolve()`;
//!   - rows that failed before are skipped (setting the return status) unless `retry_failed`/`gaia_refresh`;
//!   - repeated exposures are skipped;
//!   - the jobs run through the executor loop, and after each result the manifest is rewritten through
//!     `atomic_write` and `{expnum} {status} {stars}` is printed.
//! - The `ProcessPoolExecutor` is modelled as running each submitted job when `wait(FIRST_COMPLETED)` returns it,
//!   earliest submission first. Python's completion order with more than one worker depends on timing, so it is
//!   not reproducible; with `jobs=1` the order is the only one possible. The pause `sleep` calls and every
//!   `perf_counter` read keep Python's order under that model.
//! - Runtime services come in as `ParentIo` (the parent's `perf_counter`/`sleep`) and `gaia_live::QueryIo` (the
//!   worker's `perf_counter` for `prefetch_frame` and `acquire`, and the Gaia query services). A single worker
//!   keeps its services across jobs, as the one process of `ProcessPoolExecutor(max_workers=1)` does.
//!   The `warnings.warn` messages of `acquire` are returned (the worker processes print them to stderr).
//! - Refused (Unsupported): any refusal from `exposure_geometry`/`acquire` (it would otherwise become a "failed"
//!   row), non-UTF-8 paths or manifests, and several unknown manifest fields in one row (hash-ordered set).
use crate::gaia_live::{acquire_with, cache_directory, exposure_geometry, AcquireArgs, QueryIo};
use crate::local_runner::{py_mkdir_parents, py_path_str, py_resolve};
use crate::py_csv::{dict_reader, dict_to_list, format_record, split_lines_keepends, DictRow, RowVal};
use crate::pyyaml_dump::PyVal;
use std::path::Path;

/// `FIELDS`.
pub const FIELDS: [&str; 11] = ["expnum", "status", "archive", "query_date", "stars", "seconds", "error", "frame", "gmax", "radius", "nmax"];

/// The `prefetch` namespace: positional paths, `--manifest`, `--jobs`, `--pause`, `--retry-failed`, and the Gaia
/// settings `acquire` reads (`gaia_refresh`, `gaia_offline`, `gaia_cache_dir`, `gaia_tap_url`, `gaia_star_gmax`,
/// `gaia_star_nmax`, `gaia_radius`, `gaia_timeout`).
pub struct PrefetchOptions { pub paths: Vec<String>, pub manifest: Option<String>, pub jobs: i64, pub pause: f64, pub retry_failed: bool, pub gaia: AcquireArgs }

/// An exposure tuple: `(expnum, ra, dec)`, or `('', None, None)` when `exposure_geometry` failed.
pub type Exposure = Option<(i64, f64, f64)>;

fn refused(e: &str) -> bool { e.starts_with("Unsupported") }

/// `round(x, 3)` (correctly rounded, ties to even on the exact binary value).
fn py_round3(x: f64) -> f64 {
    if !x.is_finite() { return x; }
    let r: f64 = format!("{x:.3}").parse().unwrap_or(x);
    if r == 0.0 { 0.0f64.copysign(x) } else { r }
}

fn str_val(v: &PyVal) -> Result<String, String> { crate::pyyaml_dump::py_str(v) }

/// `prefetch_frame(frame, exposure, options)`.
pub fn prefetch_frame(frame: &str, exposure: Exposure, o: &PrefetchOptions, home: Option<&str>, io: &mut QueryIo,
                      warns: &mut Vec<String>) -> Result<DictRow, String> {
    let start = (io.perf_counter)();
    let mut row = DictRow { items: FIELDS.iter().map(|k| (Some(k.to_string()), RowVal::Str(String::new()))).collect() };
    let set = |row: &mut DictRow, k: &str, v: String| row.set(Some(k), RowVal::Str(v));
    set(&mut row, "frame", frame.to_string());
    set(&mut row, "expnum", exposure.map_or(String::new(), |e| e.0.to_string()));
    set(&mut row, "gmax", crate::npcompat::py_repr_f64(o.gaia.gaia_star_gmax));
    set(&mut row, "radius", crate::npcompat::py_repr_f64(o.gaia.gaia_radius));
    set(&mut row, "nmax", o.gaia.gaia_star_nmax.to_string());
    let res = (|| -> Result<(String, String, String, String), String> {
        let (expnum, ra, dec) = match exposure {
            Some(e) => e,
            None => { let (e, r, d, _) = exposure_geometry(frame)?; (e, r, d) }
        };
        set(&mut row, "expnum", expnum.to_string());
        let (stars, status, _, w) = acquire_with(&o.gaia, expnum, ra, dec, home, Some(&mut *io))?;
        warns.extend(w);
        let meta = |k: &str| -> Result<String, String> {
            let v = stars.meta.iter().find(|(kk, _)| matches!(kk, PyVal::Str(s) if s == k)).map(|(_, v)| v)
                .ok_or_else(|| format!("KeyError: '{k}'"))?;
            str_val(v)
        };
        Ok((status, meta("ARCHIVE")?, meta("DATE")?, stars.len().to_string()))
    })();
    match res {
        Err(e) if refused(&e) => return Err(e),
        Err(e) => { set(&mut row, "status", "failed".into()); set(&mut row, "error", e); }
        Ok((status, archive, date, n)) => {
            set(&mut row, "status", status);
            set(&mut row, "archive", archive);
            set(&mut row, "query_date", date);
            set(&mut row, "stars", n);
        }
    }
    let seconds = py_round3((io.perf_counter)() - start);
    set(&mut row, "seconds", crate::npcompat::py_repr_f64(seconds));
    Ok(row)
}

/// `str(row[name])` of a manifest row (`KeyError` for a missing field).
fn row_str(row: &DictRow, name: &str) -> Result<String, String> {
    match row.get(name) {
        None => Err(format!("KeyError: '{name}'")),
        Some(RowVal::Str(s)) => Ok(s.clone()),
        Some(RowVal::None) => Ok("None".into()),
        Some(RowVal::List(l)) => Ok(format!("[{}]", l.iter().map(|x| crate::pyyaml_dump::py_repr_string(x)).collect::<Result<Vec<_>, _>>()?.join(", "))),
    }
}

fn key(row: &DictRow) -> Result<[String; 4], String> {
    Ok([row_str(row, "frame")?, row_str(row, "gmax")?, row_str(row, "radius")?, row_str(row, "nmax")?])
}

/// `sorted(path.glob('lvmSFrame*.fits*'))` for a directory (names starting with `lvmSFrame` that contain `.fits`
/// after it), joined to `path`.
fn glob_frames(dir: &str) -> Result<Vec<String>, String> {
    let rd = std::fs::read_dir(dir).map_err(|e| crate::local_runner::os_err(&e, Path::new(dir)))?;
    let mut names = Vec::new();
    for ent in rd {
        let ent = ent.map_err(|e| format!("OSError: {e}"))?;
        let name = ent.file_name().into_string().map_err(|_| "Unsupported: non-UTF-8 file name".to_string())?;
        if let Some(rest) = name.strip_prefix("lvmSFrame") { if rest.contains(".fits") { names.push(name); } }
    }
    names.sort();
    let base = py_path_str(dir);
    Ok(names.into_iter().map(|n| if base == "." { n } else if base.ends_with('/') { format!("{base}{n}") } else { format!("{base}/{n}") }).collect())
}

/// The parent process's clock and `sleep` (the submission pause); the worker's services are the `QueryIo`.
pub struct ParentIo<'a> { pub perf_counter: &'a mut dyn FnMut() -> f64, pub sleep: &'a mut dyn FnMut(f64) }

/// `prefetch(options)` → (return status, warnings); the progress lines are printed.
pub fn prefetch(o: &PrefetchOptions, home: Option<&str>, parent: &mut ParentIo, io: &mut QueryIo) -> Result<(i64, Vec<String>), String> {
    let directory = cache_directory(&o.gaia.gaia_cache_dir, home)?;
    let manifest = match &o.manifest {
        Some(m) => py_path_str(m),
        None => crate::local_runner::pjoin(Path::new(&directory), "prefetch.csv").to_string_lossy().into_owned(),
    };
    py_mkdir_parents(&crate::pointing_type::py_parent(&manifest))?;
    let mut records: Vec<([String; 4], DictRow)> = Vec::new();
    let upsert = |records: &mut Vec<([String; 4], DictRow)>, k: [String; 4], row: DictRow| {
        match records.iter_mut().find(|(kk, _)| *kk == k) { Some(e) => e.1 = row, None => records.push((k, row)) }
    };
    if Path::new(&manifest).exists() {
        let bytes = std::fs::read(&manifest).map_err(|e| crate::local_runner::os_err(&e, Path::new(&manifest)))?;
        let text = String::from_utf8(bytes).map_err(|_| "Unsupported: non-UTF-8 manifest".to_string())?;
        let (_, rows) = dict_reader(&split_lines_keepends(&text))?;
        for row in rows { let k = key(&row)?; upsert(&mut records, k, row); }
    }
    let mut frames: Vec<String> = Vec::new();
    for path in &o.paths {
        if Path::new(path).is_dir() { frames.extend(glob_frames(path)?); } else { frames.push(py_path_str(path)); }
    }
    let mut resolved: Vec<String> = Vec::new();
    for f in &frames { let r = py_resolve(f)?; if !resolved.contains(&r) { resolved.push(r); } }
    let (mut seen, mut jobs, mut failed): (Vec<(i64, f64, f64)>, Vec<(String, Exposure)>, bool) = (vec![], vec![], false);
    let (gmax, radius, nmax) = (crate::npcompat::py_repr_f64(o.gaia.gaia_star_gmax), crate::npcompat::py_repr_f64(o.gaia.gaia_radius),
                                o.gaia.gaia_star_nmax.to_string());
    for frame in resolved {
        let request = [frame.clone(), gmax.clone(), radius.clone(), nmax.clone()];
        let prev_failed = records.iter().find(|(k, _)| *k == request)
            .is_some_and(|(_, r)| matches!(r.get("status"), Some(RowVal::Str(s)) if s == "failed"));
        if prev_failed && !(o.retry_failed || o.gaia.gaia_refresh) { failed = true; continue; }
        let exposure: Exposure = match exposure_geometry(&frame) {
            Ok((e, r, d, _)) => Some((e, r, d)),
            Err(e) if refused(&e) => return Err(e),
            Err(_) => None,
        };
        if let Some(e) = exposure {
            // tuple equality: NaN coordinates never match
            if seen.iter().any(|s| s.0 == e.0 && s.1 == e.1 && s.2 == e.2) { continue; }
            seen.push(e);
        }
        jobs.push((frame, exposure));
    }
    if frames.is_empty() { return Err("ValueError: No lvmSFrame files found".into()); }
    if o.jobs < 1 { return Err("ValueError: max_workers must be greater than 0".into()); }
    let fields: Vec<String> = FIELDS.iter().map(|s| s.to_string()).collect();
    let mut warns = Vec::new();
    let mut pending: std::collections::VecDeque<(String, Exposure)> = Default::default();
    let mut last_submit: Option<f64> = None;
    while !jobs.is_empty() || !pending.is_empty() {
        while !jobs.is_empty() && (pending.len() as i64) < o.jobs {
            if let Some(ls) = last_submit {
                // max(0, x): 0 (an int) unless x > 0; NaN compares false, so max returns 0
                let x = o.pause - ((parent.perf_counter)() - ls);
                (parent.sleep)(if x > 0.0 { x } else { 0.0 });
            }
            pending.push_back(jobs.remove(0));
            last_submit = Some((parent.perf_counter)());
        }
        let (frame, exposure) = pending.pop_front().unwrap();
        let row = prefetch_frame(&frame, exposure, o, home, io, &mut warns)?;
        let k = key(&row)?;
        let (expnum, status, stars) = (row_str(&row, "expnum")?, row_str(&row, "status")?, row_str(&row, "stars")?);
        upsert(&mut records, k, row);
        let mut text = format_record(&fields);
        for (_, r) in &records { text.push_str(&format_record(&dict_to_list(&fields, r)?)); }
        #[derive(Debug)]
        struct WErr(String);
        impl From<std::io::Error> for WErr { fn from(e: std::io::Error) -> Self { WErr(format!("OSError: {e}")) } }
        crate::gaia_live::atomic_write(Path::new(&manifest), |tmp| std::fs::write(tmp, text.as_bytes()).map_err(WErr::from))
            .map_err(|e| e.0)?;
        println!("{expnum} {status} {stars}");
        failed |= status == "failed";
    }
    Ok((failed as i64, warns))
}

// ---------------------------------------------------------------- main(argv)

/// The module docstring (the main parser's description).
pub const DESCRIPTION: &str = "Populate the shared Gaia DR4 cache without running a DAP fit.

The tools use the exposure footprint and the DAP cache to prefetch or report Gaia
catalogue status.
";

/// The `prefetch` options in registration order, with their `nargs` (0 = store_true).
const SUB_OPTIONS: [(&str, usize); 13] = [("-h", 0), ("--manifest", 1), ("--jobs", 1), ("--pause", 1), ("--retry-failed", 0),
    ("--gaia-refresh", 0), ("--gaia-offline", 0), ("--gaia-cache-dir", 1), ("--gaia-tap-url", 1), ("--gaia-star-gmax", 1),
    ("--gaia-star-nmax", 1), ("--gaia-radius", 1), ("--gaia-timeout", 1)];

/// What `main` did: exit status (help 0, argparse errors 2, `prefetch`'s return value) or an uncaught exception.
pub use crate::info_yaml::Outcome;

/// `float(s)` / `int(s)` as an argparse `type`: `Err(Arg)` is "invalid float value: 's'".
fn conv_float(s: &str) -> Result<f64, crate::py_argparse::CheckErr> {
    use crate::py_argparse::CheckErr;
    if !s.is_ascii() { return Err(CheckErr::Exc("Unsupported: non-ASCII float argument".into())); }
    crate::dap_models::py_float(s).ok_or_else(|| CheckErr::Arg(format!("invalid float value: {}", crate::dap_models::py_repr_str(s))))
}
fn conv_int(s: &str) -> Result<i64, crate::py_argparse::CheckErr> {
    use crate::py_argparse::CheckErr;
    if !s.is_ascii() { return Err(CheckErr::Exc("Unsupported: non-ASCII int argument".into())); }
    match crate::dap_models::py_int(s) {
        Some(v) => Ok(v),
        None => {
            // valid syntax (the same text with every digit 0 parses) but beyond i64
            let zeros: String = s.chars().map(|c| if c.is_ascii_digit() { '0' } else { c }).collect();
            if crate::dap_models::py_int(&zeros).is_some() {
                return Err(CheckErr::Exc("Unsupported: int argument beyond 64 bits".into()));
            }
            Err(CheckErr::Arg(format!("invalid int value: {}", crate::dap_models::py_repr_str(s))))
        }
    }
}

fn hact(opts: &[&str], dest: &str, n: usize, choices: Option<&[&str]>, help: Option<&str>) -> crate::py_help::HAct {
    use crate::py_help::{HAct, Nargs};
    HAct::opt(opts, dest, if n == 0 { Nargs::Zero } else { Nargs::One }, None, choices, help)
}

/// `format_help()` of a parser whose usage is `usage` (argparse's usage of a '+' or PARSER positional differs
/// from the `nargs=None` one `py_help` formats; the rest of the help is the same).
fn help_with_usage(prog: &str, description: Option<&str>, acts: &[crate::py_help::HAct], columns: usize, usage: &str) -> Result<String, String> {
    let h = crate::py_help::format_help(prog, description, acts, columns)?;
    let plain = crate::py_help::usage(prog, acts, columns - 2);
    let body = h.strip_prefix(plain.as_str()).ok_or("Unsupported: help layout")?;
    Ok(format!("{usage}{body}"))
}

/// `main(argv)` result: the outcome, argparse's stdout (help) and stderr (usage and error) texts, and the
/// `warnings.warn` messages of the worker. The progress and `# Gaia TAP` lines are printed as they happen.
pub struct MainResult { pub outcome: Outcome, pub stdout: String, pub stderr: String, pub warnings: Vec<String> }

/// `main(argv)` with `prog` (argparse's `basename(sys.argv[0])`) and a terminal of `columns` columns.
pub fn gaia_stars_main(prog: &str, argv: &[String], columns: usize, home: Option<&str>, parent: &mut ParentIo, io: &mut QueryIo) -> MainResult {
    use crate::py_argparse::{wrap_usage, CheckErr, ParseErr, Parser, PosNargs};
    let width = columns.max(2) - 2;
    let mut warnings = Vec::new();
    let mut run = || -> Result<Result<Outcome, crate::py_argparse::Exit>, String> {
        // main parser: -h, then the subparsers positional `command` (dest 'command', choices {prefetch})
        let main_acts = vec![crate::py_help::HAct::help_action(), hact(&[], "command", 1, Some(&["prefetch"]), None)];
        let main_usage = wrap_usage(prog, &["[-h]"], &["{prefetch}", "..."], width);
        let main_help = help_with_usage(prog, Some(DESCRIPTION), &main_acts, columns, &main_usage)?;
        let main_opts: [&[&str]; 1] = [&["-h", "--help"]];
        let main = Parser { prog, usage: &main_usage, help: &main_help, positionals: &["command"], options: &main_opts,
                            known: true, nargs: &[], check: None, required: &[] };
        let main_error = |msg: &str| -> crate::py_argparse::Exit { (2, String::new(), format!("{main_usage}{prog}: error: {msg}\n")) };
        let choice = |_k: usize, v: &str| -> Result<(), CheckErr> {
            if v == "prefetch" { Ok(()) } else { Err(CheckErr::Arg(format!("invalid choice: {} (choose from prefetch)", crate::dap_models::py_repr_str(v)))) }
        };
        let (mp, missing) = match main.parse_raw_pos(argv, &[PosNargs::Parser], Some(&choice)) {
            Ok(x) => x,
            Err(ParseErr::Exit(e)) => return Ok(Err(e)),
            Err(ParseErr::Exception(e)) => return Err(e),
        };
        if !missing.is_empty() { return Ok(Err(main_error(&format!("the following arguments are required: {}", missing.join(", "))))); }
        // the subparser `prefetch` (prog = main prog + ' prefetch'), parse_known_args of the remaining strings
        let sub_prog = format!("{prog} prefetch");
        let dests: Vec<String> = SUB_OPTIONS.iter().map(|(o, _)| o.trim_start_matches('-').replace('-', "_")).collect();
        let mut sub_acts = vec![crate::py_help::HAct::help_action(), hact(&[], "paths", 1, None, None)];
        for (k, (o, n)) in SUB_OPTIONS.iter().enumerate().skip(1) { sub_acts.push(hact(&[o], &dests[k], *n, None, None)); }
        let opt_parts: Vec<String> = SUB_OPTIONS.iter().enumerate().map(|(k, (o, n))| {
            if *n == 0 { format!("[{o}]") } else { format!("[{o} {}]", dests[k].to_uppercase()) }
        }).collect();
        let opt_refs: Vec<&str> = opt_parts.iter().map(|s| s.as_str()).collect();
        let sub_usage = wrap_usage(&sub_prog, &opt_refs, &["paths", "[paths ...]"], width);
        let sub_help = help_with_usage(&sub_prog, None, &sub_acts, columns, &sub_usage)?;
        let sub_opts: Vec<Vec<&str>> = SUB_OPTIONS.iter().map(|(o, _)| if *o == "-h" { vec!["-h", "--help"] } else { vec![*o] }).collect();
        let sub_opt_refs: Vec<&[&str]> = sub_opts.iter().map(|v| v.as_slice()).collect();
        let sub_nargs: Vec<usize> = SUB_OPTIONS.iter().map(|(_, n)| *n).collect();
        let check = |k: usize, a: &[String]| -> Result<(), CheckErr> {
            match SUB_OPTIONS[k].0 {
                "--jobs" | "--gaia-star-nmax" => conv_int(&a[0]).map(|_| ()),
                "--pause" | "--gaia-star-gmax" | "--gaia-radius" | "--gaia-timeout" => conv_float(&a[0]).map(|_| ()),
                _ => Ok(()),
            }
        };
        let sub = Parser { prog: &sub_prog, usage: &sub_usage, help: &sub_help, positionals: &["paths"], options: &sub_opt_refs,
                           known: true, nargs: &sub_nargs, check: Some(&check), required: &[] };
        let (sp, smissing) = match sub.parse_raw_pos(&mp.pos_values[0][1..], &[PosNargs::Plus], None) {
            Ok(x) => x,
            Err(ParseErr::Exit(e)) => return Ok(Err(e)),
            Err(ParseErr::Exception(e)) => return Err(e),
        };
        if !smissing.is_empty() {
            return Ok(Err((2, String::new(), format!("{sub_usage}{sub_prog}: error: the following arguments are required: {}\n", smissing.join(", ")))));
        }
        let mut extras = mp.extras.clone();
        extras.extend(sp.extras.iter().cloned());
        if !extras.is_empty() { return Ok(Err(main_error(&format!("unrecognized arguments: {}", extras.join(" "))))); }
        let val = |o: &str| -> Option<String> {
            let k = SUB_OPTIONS.iter().position(|x| x.0 == o).unwrap();
            sp.values[k].as_ref().map(|v| v[0].clone())
        };
        let flag = |o: &str| sp.given[SUB_OPTIONS.iter().position(|x| x.0 == o).unwrap()];
        let f = |o: &str, d: f64| -> f64 { val(o).map_or(d, |v| conv_float(&v).ok().unwrap()) };
        let i = |o: &str, d: i64| -> i64 { val(o).map_or(d, |v| conv_int(&v).ok().unwrap()) };
        let o = PrefetchOptions {
            paths: sp.pos_values[0].iter().map(|p| py_path_str(p)).collect(),
            manifest: val("--manifest").map(|m| py_path_str(&m)),
            jobs: i("--jobs", 2), pause: f("--pause", 2.0), retry_failed: flag("--retry-failed"),
            gaia: AcquireArgs { gaia_star_gmax: f("--gaia-star-gmax", 16.0), gaia_star_nmax: i("--gaia-star-nmax", 20000),
                gaia_radius: f("--gaia-radius", crate::gaia_live::RADIUS_DEG), gaia_refresh: flag("--gaia-refresh"),
                gaia_offline: flag("--gaia-offline"),
                gaia_cache_dir: val("--gaia-cache-dir").map_or(PyVal::None, |d| PyVal::Str(py_path_str(&d))),
                gaia_tap_url: val("--gaia-tap-url").unwrap_or_else(|| crate::gaia_live::ARCHIVE.to_string()),
                gaia_timeout: f("--gaia-timeout", 300.0) },
        };
        if o.jobs < 1 || !(0.0 <= o.pause && o.pause < f64::INFINITY) {
            return Ok(Err(main_error("jobs must be positive and pause must be finite and nonnegative")));
        }
        if o.gaia.gaia_offline && o.gaia.gaia_refresh { return Ok(Err(main_error("gaia-offline conflicts with gaia-refresh"))); }
        let (rc, warns) = prefetch(&o, home, parent, io)?;
        warnings = warns;
        Ok(Ok(Outcome::Exit(rc as i32)))
    };
    let r = run();
    let none = || (String::new(), String::new());
    let (outcome, (stdout, stderr)) = match r {
        Err(e) => (Outcome::Exception(e), none()),
        Ok(Ok(o)) => (o, none()),
        Ok(Err(e)) => (Outcome::Exit(e.0), (e.1, e.2)),
    };
    MainResult { outcome, stdout, stderr, warnings }
}
