//! `pyFIT3D/common/io.py` text/system helpers: `read_first_line`, `get_num_col_file`, `read_spectra`,
//! `trim_waves`, `sel_waves`, `read_masks_file`, `remove_isfile`, `print_time`, `print_done`,
//! `print_block_init`, `clean_preview_results_files`, the `create_*_from_list(s)` writers,
//! `readFileArgumentParser.convert_arg_line_to_args` and `call_cmnd`.
//!
//! `np.loadtxt` is replicated for the whitespace/`#`-comment float tables these helpers read,
//! including its dimensionality: one data row gives a 1-D array, an empty file a (0,) array.
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::npcompat::{py_format_f, py_repr_f64};
use crate::pyfits::py_local_datetime;

#[derive(Debug)]
pub enum PyIoError {
    Io(std::io::Error),
    /// OSError/IOError raised by the reference with this message.
    Os(String),
    /// ValueError from np.loadtxt or tuple unpacking.
    Value(String),
    /// TypeError (e.g. unpacking a float).
    Type(String),
    Timeout,
}

impl From<std::io::Error> for PyIoError { fn from(e: std::io::Error) -> Self { PyIoError::Io(e) } }

/// `read_first_line(filename)`: the first line not starting with `#` (including its newline;
/// `""` at end of file).
pub fn read_first_line(filename: &Path) -> Result<String, PyIoError> {
    let text = std::fs::read_to_string(filename)?;
    for l in text.split_inclusive('\n') {
        if !l.starts_with('#') { return Ok(l.to_string()); }
    }
    Ok(String::new())
}

/// `get_num_col_file(filename)` with `sep=None`.
pub fn get_num_col_file(filename: &Path) -> Result<usize, PyIoError> {
    Ok(read_first_line(filename)?.split_whitespace().count())
}

/// `np.loadtxt` result: `Rows` for 2-D, `Row` for a single data line (1-D), `Empty` for no data.
#[derive(Clone, Debug, PartialEq)]
pub enum Table { Empty, Row(Vec<f64>), Rows(Vec<Vec<f64>>) }

fn parse_float(tok: &str) -> Result<f64, PyIoError> {
    let t = tok.trim();
    let lower = t.to_ascii_lowercase();
    let body = lower.trim_start_matches(['+', '-']);
    if body.contains('_') || body.starts_with("0x") {
        return Err(PyIoError::Value(format!("could not convert string '{t}' to float64")));
    }
    t.parse::<f64>().map_err(|_| PyIoError::Value(format!("could not convert string '{t}' to float64")))
}

/// `np.loadtxt(filename, usecols=usecols)` with default comments ('#') and whitespace delimiter.
pub fn loadtxt(filename: &Path, usecols: Option<&[usize]>) -> Result<Table, PyIoError> {
    let text = std::fs::read_to_string(filename)?;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut ncols: Option<usize> = None;
    for line in text.lines() {
        let line = match line.find('#') { Some(i) => &line[..i], None => line };
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() { continue; }
        let row: Vec<f64> = match usecols {
            Some(uc) => uc.iter().map(|&c| toks.get(c).ok_or_else(|| PyIoError::Value(
                format!("invalid column index {c} at row {} with {} columns", rows.len() + 1, toks.len())))
                .and_then(|t| parse_float(t))).collect::<Result<_, _>>()?,
            None => {
                if let Some(n) = ncols {
                    if n != toks.len() {
                        return Err(PyIoError::Value(format!(
                            "the number of columns changed from {n} to {} at row {}; use `usecols` to select a subset and avoid this error",
                            toks.len(), rows.len() + 1)));
                    }
                }
                ncols = Some(toks.len());
                toks.iter().map(|t| parse_float(t)).collect::<Result<_, _>>()?
            }
        };
        rows.push(row);
    }
    Ok(match rows.len() {
        0 => Table::Empty,
        1 => Table::Row(rows.pop().unwrap()),
        _ => Table::Rows(rows),
    })
}

/// Error-spectrum function of `read_spectra`.
pub enum FError<'a> { Default, Func(&'a dyn Fn(&[f64]) -> Vec<f64>) }

/// `read_spectra(filename, f_error, variance_column)` -> (wave, flux, eflux). A file with a single
/// data row yields length-1 vectors (NumPy returns 0-d values there).
pub fn read_spectra(filename: &Path, f_error: FError, variance_column: bool)
                    -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), PyIoError> {
    let n = get_num_col_file(filename)?;
    if n < 2 {
        return Err(PyIoError::Os(format!(
            "read_spectra: the file \"{}\" has missing data (columns: {n}), expected at least 3", filename.display())));
    }
    let cols = |t: Table, k: usize| -> Result<Vec<Vec<f64>>, PyIoError> {
        let rows = match t {
            Table::Empty => vec![],
            Table::Row(r) => vec![r],
            Table::Rows(r) => r,
        };
        if rows.is_empty() {
            // unpacking an empty (0, k) result: np.loadtxt gives shape (0,) and `a, b = arr` fails
            return Err(PyIoError::Value(format!("not enough values to unpack (expected {k}, got 0)")));
        }
        Ok((0..k).map(|j| rows.iter().map(|r| r[j]).collect()).collect())
    };
    if n == 4 {
        let c = cols(loadtxt(filename, Some(&[1, 2, 3]))?, 3)?;
        let (wave, flux) = (c[0].clone(), c[1].clone());
        let mut eflux: Vec<f64> = c[2].iter().map(|v| v.abs()).collect();
        if variance_column { eflux = eflux.iter().map(|v| v.sqrt()).collect(); }
        return Ok((wave, flux, eflux));
    }
    let uc: [usize; 2] = if n == 2 { [0, 1] } else { [1, 2] };
    let c = cols(loadtxt(filename, Some(&uc))?, 2)?;
    let (wave, flux) = (c[0].clone(), c[1].clone());
    let eflux = match f_error {
        FError::Default => flux.iter().map(|f| 0.002 * f.abs()).collect(),
        FError::Func(f) => f(&flux),
    };
    Ok((wave, flux, eflux))
}

/// `trim_waves(wave, wave_range)`.
pub fn trim_waves(wave: &[f64], wave_range: Option<(f64, f64)>) -> Vec<bool> {
    match wave_range {
        Some((a, b)) if a != b => wave.iter().map(|&w| w >= a && w <= b).collect(),
        _ => vec![true; wave.len()],
    }
}

/// `sel_waves(masks, wave)`.
pub fn sel_waves(masks: Option<&Table>, wave: &[f64]) -> Result<Vec<bool>, PyIoError> {
    let mut sel = vec![true; wave.len()];
    let rows: Vec<&Vec<f64>> = match masks {
        None | Some(Table::Empty) => return Ok(sel),
        Some(Table::Row(r)) => {
            if r.is_empty() { return Ok(sel); }
            return Err(PyIoError::Type("cannot unpack non-iterable numpy.float64 object".into()));
        }
        Some(Table::Rows(r)) => r.iter().collect(),
    };
    for r in rows {
        if r.len() != 2 {
            return Err(PyIoError::Value(if r.len() > 2 {
                "too many values to unpack (expected 2)".into()
            } else {
                format!("not enough values to unpack (expected 2, got {})", r.len())
            }));
        }
        for (s, &w) in sel.iter_mut().zip(wave) {
            if w >= r[0] && w <= r[1] { *s = false; }
        }
    }
    Ok(sel)
}

fn basename(p: &str) -> &str { p.rsplit('/').next().unwrap_or(p) }

/// `read_masks_file(filename)` -> (masks, n_masks), printing the reference messages
/// (`argv0` is `sys.argv[0]`).
pub fn read_masks_file(filename: Option<&Path>, argv0: &str) -> Result<(Option<Table>, usize), PyIoError> {
    match filename {
        Some(f) if f.is_file() => {
            let t = loadtxt(f, None)?;
            let n = match &t { Table::Empty => 0, Table::Row(r) => r.len(), Table::Rows(r) => r.len() };
            Ok((Some(t), n))
        }
        Some(f) => {
            println!("{}: {}: mask list file not found", basename(argv0), f.display());
            Ok((None, 0))
        }
        None => {
            println!("{}: no mask list file", basename(argv0));
            Ok((None, 0))
        }
    }
}

/// `remove_isfile(filename)`.
pub fn remove_isfile(filename: &Path) -> Result<(), PyIoError> {
    if filename.is_file() { std::fs::remove_file(filename)?; }
    Ok(())
}

/// `print_time(print_seed, time_ini, get_time_only)`: `time_ini` defaults to `now`; returns `int(time_ini)`.
pub fn print_time(print_seed: bool, time_ini: Option<f64>, get_time_only: bool, now: f64) -> i64 {
    let tepoch = time_ini.unwrap_or(now).trunc() as i64;
    let seedstr = if print_seed { format!(" (random number generator seed: {tepoch})") } else { String::new() };
    if !get_time_only {
        println!("# TIME {}{seedstr}\n", py_local_datetime(tepoch as f64));
    }
    tepoch
}

/// A Python int or float (`time_ini` of `print_done`).
#[derive(Clone, Copy, Debug)]
pub enum PyNum { Int(i64), Float(f64) }

/// `print_done(time_ini, message)`.
pub fn print_done(time_ini: PyNum, message: Option<&str>, now: f64) {
    let message = message.unwrap_or("DONE!");
    let time_end = print_time(false, None, true, now);
    let spent = match time_ini {
        PyNum::Int(t) => (time_end - t).to_string(),
        PyNum::Float(t) => py_repr_f64(time_end as f64 - t),
    };
    println!("# {message} - time spent: {spent} s\n####\n");
    let _ = std::io::stdout().flush();
}

/// `print_block_init(message, print_seed)`.
pub fn print_block_init(message: &str, print_seed: bool, now: f64) -> i64 {
    println!("####\n# {message}\n#");
    let _ = std::io::stdout().flush();
    print_time(print_seed, None, false, now)
}

/// `clean_preview_results_files(...)`.
pub fn clean_preview_results_files(files: [&Path; 5]) -> Result<(), PyIoError> {
    for f in files { remove_isfile(f)?; }
    Ok(())
}

fn out_dir(output_path: Option<&Path>) -> Result<PathBuf, PyIoError> {
    Ok(match output_path {
        None => std::env::current_dir()?,
        Some(p) => std::path::absolute(p)?,
    })
}

/// `create_emission_lines_mask_file_from_list(wave_list, eline_half_range, output_path, label)`.
pub fn create_emission_lines_mask_file_from_list(wave_list: &[f64], eline_half_range: f64, output_path: Option<&Path>,
                                                 label: Option<&str>) -> Result<PathBuf, PyIoError> {
    let name = label.map_or("autodetect.mask_elines.txt".to_string(), |l| format!("{l}.autodetect.mask_elines.txt"));
    let path = out_dir(output_path)?.join(name);
    let mut s = String::new();
    for &w in wave_list {
        let a = (w - eline_half_range).trunc();
        let b = (w + eline_half_range).trunc();
        if !a.is_finite() || !b.is_finite() {
            return Err(PyIoError::Value("cannot convert float NaN/infinity to integer".into()));
        }
        s.push_str(&format!("{:5} {:5}\n", a as i64, b as i64));
    }
    std::fs::write(&path, s)?;
    Ok(path)
}

/// `create_emission_lines_file_from_list(wave_list, output_path, label)` (`np.savetxt(..., fmt='%5.2f')`).
pub fn create_emission_lines_file_from_list(wave_list: &[f64], output_path: Option<&Path>, label: Option<&str>)
                                            -> Result<PathBuf, PyIoError> {
    let name = label.map_or("autodetect.emission_lines.txt".to_string(), |l| format!("{l}.autodetect.emission_lines.txt"));
    let path = out_dir(output_path)?.join(name);
    let s: String = wave_list.iter().map(|&w| format!("{:>5}\n", py_format_f(w, 2))).collect();
    std::fs::write(&path, s)?;
    Ok(path)
}

/// `create_ConfigAutoSSP_from_lists(list_chunks, list_systems_config, output_path, label)`.
pub fn create_config_auto_ssp_from_lists(list_chunks: &[&str], list_systems_config: &[&str], output_path: Option<&Path>,
                                         label: Option<&str>) -> Result<PathBuf, PyIoError> {
    let name = label.map_or("autodetect.auto_ssp_several.config".to_string(),
                            |l| format!("{l}.autodetect.auto_ssp_several.config"));
    let path = out_dir(output_path)?.join(name);
    let mut s = String::from("0.017 0.002 0.0001 0.027 10 100 0.1 0.5 3800 5500\n3.2  0.0    1.9    6.5\n0.4  0.1    0.0   2.5\n");
    s.push_str(&format!("{}\n", list_systems_config.len()));
    for (c, f) in list_chunks.iter().zip(list_systems_config) {
        s.push_str(&format!("{c} none {f} 9 none 20 1950\n"));
    }
    s.push_str("0.0001  1 0.00\n6588 6760\n");
    std::fs::write(&path, s)?;
    Ok(path)
}

/// `readFileArgumentParser.convert_arg_line_to_args(line)`.
pub fn convert_arg_line_to_args(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    // str.split(): Python whitespace, which includes \x1c-\x1f (Rust's split_whitespace does not)
    for arg in line.split(crate::py_textio::py_isspace).filter(|w| !w.is_empty()) {
        if arg.starts_with('#') { break; }
        out.push(arg.to_string());
    }
    out
}

/// `call_cmnd(cmnd, logfile, verbose, logfilemode, timeout=None)` through `/bin/sh -c` with stderr
/// merged into stdout; writes to `log` (stdout when None).
pub fn call_cmnd(cmnd: &str, log: Option<(&Path, bool)>, verbose: bool) -> Result<(), PyIoError> {
    let (reader, writer) = std::io::pipe()?;
    let writer2 = writer.try_clone()?;
    let mut child = std::process::Command::new("/bin/sh").arg("-c").arg(cmnd)
        .stdin(std::process::Stdio::inherit()).stdout(writer).stderr(writer2).spawn()?;
    let mut buf = Vec::new();
    {
        use std::io::Read;
        let mut r = reader;
        r.read_to_end(&mut buf)?;
    }
    let status = child.wait()?;
    let output = String::from_utf8_lossy(&buf).replace("\r\n", "\n").replace('\r', "\n");
    let mut text = String::new();
    if verbose { text.push_str(&format!("{cmnd}\n")); }
    match status.code() {
        Some(0) => text.push_str(&format!("Output: \n{output}\n\n")),
        code => {
            // CalledProcessError.returncode is -signal for a killed process
            let rc = code.unwrap_or_else(|| {
                use std::os::unix::process::ExitStatusExt;
                -status.signal().unwrap_or(0)
            });
            text.push_str(&format!("Status : FAIL {rc} {output}\n"));
        }
    }
    match log {
        None => { print!("{text}"); }
        Some((p, append)) => {
            let mut f = std::fs::OpenOptions::new().create(true).write(true).append(append).truncate(!append).open(p)?;
            f.write_all(text.as_bytes())?;
        }
    }
    Ok(())
}


/// `clean_preview_results(args)` with `args.out_file`, `out_file_elines`, `out_file_single`, `out_file_coeffs` and
/// `out_file_fit` in that order: each tested with `os.path.isfile` and removed (the first failure stops the sequence).
pub fn clean_preview_results(files: [&Path; 5]) -> Result<(), PyIoError> {
    for f in files { if f.is_file() { std::fs::remove_file(f)?; } }
    Ok(())
}
