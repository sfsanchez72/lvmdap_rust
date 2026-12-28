//! `lvmdap/_cmdline/preprocess_muse.py::_main(cmd_args)` (lvm-dap-preprocess-muse), with the specutils 1.20
//! `gaussian_smooth` and astropy 7.2 `Gaussian1DKernel` / `convolve` it calls.
//!
//! Replicated, in order:
//! - The argparse parser (CPython 3.12.16 through `py_argparse`): `--sigma-inst` (np.float64), `-i`, `-o`,
//!   `-t` (choices cube/CS), `-v`, `-d`. With `--debug`, the two `pprint` calls; otherwise
//!   `sys.excepthook = _no_traceback` (an uncaught exception prints `str(value)`).
//! - `res_correction = sqrt(sigma_inst**2 - FWHM_MUSE**2) / 2.355`; the smoothing width in pixels is
//!   `res_correction / np.diff(wl)[0]`.
//! - `gaussian_smooth`: the stddev check, then the kernel:
//!   - size `ceil(8 stddev)` rounded up to odd;
//!   - `amplitude * exp(-0.5 * x**2 / stddev**2)` on the integer offsets;
//!   - normalised by its pairwise sum.
//! - `convolve` with the defaults (boundary 'fill' 0, nan_treatment 'interpolate', normalize_kernel), via the C
//!   1-D kernel: flipped kernel; `top / bot` over non-NaN pixels when the array sum is NaN; otherwise `top`
//!   divided by the kernel sum. The result is cast back to the input float dtype.
//! - 'CS': the sorted `os.walk` list of `CS.LMC*.RSS.fits.gz`, their `e_` error files, the per-row smoothing,
//!   the error rows `where(e > 0, e, 1e-7)`, and both HDU lists written to the output path. The reference
//!   imperfections are kept:
//!   - a missing error file reuses the previous pointing's error HDU list;
//!   - a first pointing without one ends in UnboundLocalError (`e`);
//!   - `no_error_file` is reset after each pointing.
//! - 'cube': the sorted `LMC_*.cube.fits.gz` list. For each spaxel in `product(range(nx), range(ny))` order:
//!   - the PT record (written for skipped spaxels too);
//!   - the 10 % NaN rule for flux and error, with dummy errors of 1;
//!   - smoothing of flux and error.
//!   Then the two RSS files with CDELT1/CRPIX1/CRVAL1 from the cube's axis 3, and the PT text file.
//!   The error RSS is float64 when any dummy error was used.
//! Not reproduced: the tqdm progress bars on stderr (wall-clock rates). Outputs are gzip-compressed with stored
//! blocks, so the files decompress to the same bytes as astropy's (compressed bytes carry a timestamp).
//! Refused (Unsupported): scaled (BSCALE/BZERO/BLANK) or table HDUs, flux rows whose length differs from the
//! wavelength axis, non-increasing wavelengths, non-2-D CS data or non-3-D cubes, and an empty spaxel list.

use crate::py_help::{HAct, Nargs};
use crate::pyfits::{get_wave_from_header, image_hdulist_bytes, primary_with_header_bytes, read_hdus, Hdu, Image, Pixels, Value, Wave};
use crate::pyyaml_dump::PyVal;

pub const FWHM_MUSE: f64 = 2.2;
pub const FWHM_NEW: f64 = 6.0;

/// Result of `_main`: the outcome, stdout text, and whether `_no_traceback` is installed.
#[derive(Debug)]
pub struct MuseResult { pub outcome: Outcome, pub stdout: String, pub stderr: String, pub hooked: bool }

#[derive(Debug, PartialEq)]
pub enum Outcome { Done, Exit(i32), Exception(String) }

enum Fail { Exit(i32, String, String), Exc(String) }
impl From<String> for Fail { fn from(s: String) -> Fail { Fail::Exc(s) } }
impl From<&str> for Fail { fn from(s: &str) -> Fail { Fail::Exc(s.to_string()) } }
fn fe(e: crate::pyfits::FitsError) -> Fail { Fail::Exc(format!("{e:?}")) }

/// `Gaussian1DKernel(stddev).array` (normalised).
pub fn gaussian1d_kernel(stddev: f64) -> Result<Vec<f64>, String> {
    let v = 8.0 * stddev;
    if v.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
    if v.is_infinite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
    let i = v.ceil() as i64;
    let n = if i % 2 == 0 { i + 1 } else { i };
    if n < 1 { return Err("Unsupported: kernel size below 1".into()); }
    let half = (n - 1) / 2;
    let amplitude = 1.0 / ((2.0 * std::f64::consts::PI).sqrt() * stddev);
    let s2 = stddev * stddev;
    let mut k: Vec<f64> = (-half..=half).map(|x| {
        let d = x as f64 - 0.0;
        amplitude * ((-0.5 * (d * d)) / s2).exp()
    }).collect();
    let norm = crate::npcompat::np_sum(&k);
    if norm != 0.0 { for x in k.iter_mut() { *x /= norm; } }
    Ok(k)
}

/// `astropy.convolution.convolve(array, kernel)` with the defaults, for a 1-D float64 array (before the dtype cast).
pub fn astropy_convolve(array: &[f64], kernel: &[f64]) -> Vec<f64> {
    let nk = kernel.len();
    let wk = nk / 2;
    let nx = array.len();
    let kernel_sum = crate::npcompat::np_sum(kernel);
    let nan_interpolate = crate::npcompat::np_sum(array).is_nan();
    let mut f = vec![0.0f64; nx + 2 * wk];
    f[wk..wk + nx].copy_from_slice(array);
    let mut result = vec![0.0f64; nx];
    for i in wk..(nx + 2 * wk - wk) {
        let i0 = i - wk;
        let (mut top, mut bot) = (0.0f64, 0.0f64);
        for ii in 0..nk {
            let val = f[i0 + ii];
            let ker = kernel[nk - 1 - ii];
            if nan_interpolate {
                if !val.is_nan() { top += val * ker; bot += ker; }
            } else {
                top += val * ker;
            }
        }
        result[i0] = if nan_interpolate { if bot == 0.0 { f[i] } else { top / bot } } else { top };
    }
    if !nan_interpolate { for r in result.iter_mut() { *r /= kernel_sum; } }
    result
}

/// A spectrum row with its NumPy dtype kind (`f32`, `f64`, or integer -> float64 Quantity).
#[derive(Clone, Debug)]
pub enum Row { F32(Vec<f32>), F64(Vec<f64>) }

impl Row {
    fn as_f64(&self) -> Vec<f64> { match self { Row::F32(v) => v.iter().map(|&x| x as f64).collect(), Row::F64(v) => v.clone() } }
}

/// `gaussian_smooth(Spectrum1D(spectral_axis=wl * u.AA, flux=row * unit), stddev=stddev).flux.value`.
pub fn gaussian_smooth(row: &Row, stddev: f64) -> Result<Row, String> {
    if stddev.is_nan() || stddev > 0.0 {
    } else {
        return Err(format!("ValueError: The stddev parameter, {}, must be a number greater than 0", crate::npcompat::py_repr_f64(stddev)));
    }
    let k = gaussian1d_kernel(stddev)?;
    let r = astropy_convolve(&row.as_f64(), &k);
    Ok(match row { Row::F32(_) => Row::F32(r.iter().map(|&x| x as f32).collect()), Row::F64(_) => Row::F64(r) })
}

fn acts(cwd: &str) -> Vec<HAct> {
    vec![
        HAct::help_action(),
        HAct::opt(&["--sigma-inst"], "sigma_inst", Nargs::One, None, None,
                  Some(&format!("the target instrumental dispersion to downgrade the input spectra to. Defaults to {}AA", crate::npcompat::py_repr_f64(FWHM_NEW)))),
        HAct::opt(&["-i", "--input-path"], "input_path", Nargs::One, Some("path"), None, Some(&format!("path to the inputs. Defaults to '{cwd}'"))),
        HAct::opt(&["-o", "--output-path"], "output_path", Nargs::One, Some("path"), None, Some(&format!("path to the outputs. Defaults to '{cwd}'"))),
        HAct::opt(&["-t", "--input-type"], "input_type", Nargs::One, Some("data format"), Some(&["cube", "CS"]),
                  Some("type of input file to preprocess, it can be either 'cube' or 'CS' (default)")),
        HAct::opt(&["-v", "--verbose"], "verbose", Nargs::Zero, None, None, Some("if given, shows information about the progress of the script. Defaults to false")),
        HAct::opt(&["-d", "--debug"], "debug", Nargs::Zero, None, None, Some("debugging mode. Defaults to false.")),
    ]
}

/// `os.walk(top)` (top-down, followlinks=False): (dirpath, filenames) in visiting order.
fn walk(top: &str) -> Result<Vec<(String, Vec<String>)>, String> {
    let mut out = Vec::new();
    let mut stack = vec![top.to_string()];
    while let Some(t) = stack.pop() {
        let rd = match std::fs::read_dir(if t.is_empty() { "." } else { &t }) { Ok(r) => r, Err(_) => continue };
        if t.is_empty() { continue; }
        let (mut dirs, mut nondirs) = (Vec::new(), Vec::new());
        for e in rd {
            let e = match e { Ok(e) => e, Err(_) => break };
            let name = e.file_name().into_string().map_err(|_| "Unsupported: non-UTF-8 file name".to_string())?;
            let is_dir = std::fs::metadata(e.path()).map(|m| m.is_dir()).unwrap_or(false);
            if is_dir { dirs.push(name) } else { nondirs.push(name) }
        }
        for d in dirs.iter().rev() {
            let np = pjoin(&t, d);
            let link = std::fs::symlink_metadata(&np).map(|m| m.file_type().is_symlink()).unwrap_or(false);
            if !link { stack.push(np); }
        }
        out.push((t, nondirs));
    }
    Ok(out)
}

/// `posixpath.join(a, b)`.
fn pjoin(a: &str, b: &str) -> String {
    if b.starts_with('/') { b.to_string() } else if a.is_empty() || a.ends_with('/') { format!("{a}{b}") } else { format!("{a}/{b}") }
}

fn basename(p: &str) -> &str { p.rsplit('/').next().unwrap_or(p) }
/// `posixpath.dirname(p)`.
fn dirname(p: &str) -> &str {
    let head = match p.rfind('/') { Some(i) => &p[..=i], None => "" };
    if !head.is_empty() && head.chars().any(|c| c != '/') { head.trim_end_matches('/') } else { head }
}

fn wave_of(h: &crate::pyfits::Header, axis: usize) -> Result<Vec<f64>, Fail> {
    let w = match get_wave_from_header(h, Some(axis)).map_err(fe)? {
        Wave::Float(v) => v, Wave::Int(v) => v.iter().map(|&x| x as f64).collect(),
    };
    if !w.windows(2).all(|p| p[1] > p[0]) { return Err("Unsupported: non-increasing wavelengths".into()); }
    Ok(w)
}

fn rows_of(img: &Image) -> Result<(Vec<usize>, Vec<Row>), Fail> {
    let shape = img.shape.clone();
    let last = *shape.last().ok_or("Unsupported: 0-D data")?;
    let flat: Row = match &img.pixels {
        Pixels::F32(v) => Row::F32(v.clone()),
        Pixels::F64(v) => Row::F64(v.clone()),
        Pixels::U8(v) => Row::F64(v.iter().map(|&x| x as f64).collect()),
        Pixels::I16(v) => Row::F64(v.iter().map(|&x| x as f64).collect()),
        Pixels::I32(v) => Row::F64(v.iter().map(|&x| x as f64).collect()),
        Pixels::I64(_) => return Err("Unsupported: int64 image".into()),
    };
    let n = if last == 0 { 0 } else { flat_len(&flat) / last };
    let rows = (0..n).map(|r| match &flat { Row::F32(v) => Row::F32(v[r * last..(r + 1) * last].to_vec()), Row::F64(v) => Row::F64(v[r * last..(r + 1) * last].to_vec()) }).collect();
    Ok((shape, rows))
}

fn flat_len(r: &Row) -> usize { match r { Row::F32(v) => v.len(), Row::F64(v) => v.len() } }

/// `np.asarray(list_of_rows)`: float64 when any row is float64.
fn stack(rows: &[Row]) -> Result<Image, Fail> {
    let n = rows.len();
    if n == 0 { return Err("Unsupported: empty spectrum list".into()); }
    let m = flat_len(&rows[0]);
    if rows.iter().any(|r| flat_len(r) != m) { return Err("Unsupported: ragged rows".into()); }
    let pixels = if rows.iter().all(|r| matches!(r, Row::F32(_))) {
        Pixels::F32(rows.iter().flat_map(|r| if let Row::F32(v) = r { v.clone() } else { unreachable!() }).collect())
    } else {
        Pixels::F64(rows.iter().flat_map(|r| r.as_f64()).collect())
    };
    Ok(Image { shape: vec![n, m], pixels })
}

/// `_main(cmd_args)` run as `prog` from `cwd` (the module's `CWD`), for a terminal of `columns` columns; `now`
/// stamps the gzip headers.
pub fn preprocess_muse_main(prog: &str, argv: &[String], cwd: &str, columns: usize, now: f64) -> MuseResult {
    let mut r = MuseResult { outcome: Outcome::Done, stdout: String::new(), stderr: String::new(), hooked: false };
    match run(prog, argv, cwd, columns, now, &mut r) {
        Ok(()) => {}
        Err(Fail::Exit(code, out, err)) => { r.stdout.push_str(&out); r.stderr.push_str(&err); r.outcome = Outcome::Exit(code); }
        Err(Fail::Exc(e)) => r.outcome = Outcome::Exception(e),
    }
    r
}

fn run(prog: &str, argv: &[String], cwd: &str, columns: usize, now: f64, r: &mut MuseResult) -> Result<(), Fail> {
    use crate::py_argparse::{CheckErr, ParseErr, Parser};
    let acts = acts(cwd);
    let help = crate::py_help::format_help(prog, Some("Run RSS preprocessing of MUSE data"), &acts, columns)?;
    let usage = crate::py_help::usage(prog, &acts, columns - 2);
    let opts: Vec<Vec<&str>> = acts.iter().map(|a| a.opts.iter().map(|s| s.as_str()).collect()).collect();
    let opt_refs: Vec<&[&str]> = opts.iter().map(|v| v.as_slice()).collect();
    let nargs: Vec<usize> = acts.iter().map(|a| match a.nargs { Nargs::Zero => 0, Nargs::One => 1, Nargs::N(k) => k, Nargs::Optional => crate::py_argparse::OPTIONAL }).collect();
    let rs = crate::dap_models::py_repr_str;
    let check = |k: usize, args: &[String]| -> Result<(), CheckErr> {
        if k == 1 {
            let exc = |e: String| if e.starts_with("Unsupported") || e.starts_with("OverflowError") { CheckErr::Exc(e) } else { CheckErr::Arg(e) };
            crate::set_dap_redshift::str_float(&args[0]).map_err(exc)?.ok_or_else(|| CheckErr::Arg(format!("invalid float64 value: {}", rs(&args[0]))))?;
        }
        if k == 4 && !["cube", "CS"].contains(&args[0].as_str()) {
            return Err(CheckErr::Arg(format!("invalid choice: {} (choose from cube, CS)", rs(&args[0]))));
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
    let sigma_given = sval(1);
    let sigma_inst = match &sigma_given { Some(s) => crate::set_dap_redshift::str_float(s)?.unwrap(), None => FWHM_NEW };
    let input_path = sval(2).unwrap_or_else(|| cwd.to_string());
    let output_path = sval(3).unwrap_or_else(|| cwd.to_string());
    let input_type = sval(4).unwrap_or_else(|| "CS".to_string());
    let (verbose, debug) = (p.given[5], p.given[6]);
    if !debug {
        r.hooked = true;
    } else {
        let s = |v: &str| PyVal::Str(v.to_string());
        let ns: Vec<(String, PyVal)> = vec![
            ("sigma_inst".into(), if sigma_given.is_some() { PyVal::NpFloat64(sigma_inst) } else { PyVal::Float(sigma_inst) }),
            ("input_path".into(), s(&input_path)), ("output_path".into(), s(&output_path)), ("input_type".into(), s(&input_type)),
            ("verbose".into(), PyVal::Bool(verbose)), ("debug".into(), PyVal::Bool(debug)),
        ];
        let repr = crate::dap_args::namespace_repr(&ns)?;
        r.stdout.push_str(&crate::set_dap_redshift::pprint_str("COMMAND LINE ARGUMENTS")?);
        r.stdout.push_str(&crate::set_dap_redshift::pprint_str(&format!("{repr}\n"))?);
    }
    let res_correction = (sigma_inst * sigma_inst - FWHM_MUSE * FWHM_MUSE).sqrt() / 2.355;
    let write = |path: &str, bytes: Vec<u8>| -> Result<(), Fail> {
        crate::gzip_read::write_fits_file(std::path::Path::new(path), bytes, now).map_err(|e| Fail::Exc(format!("OSError: {e}")))
    };
    if input_type == "CS" {
        let mut sed_rss: Vec<String> = Vec::new();
        for (root, files) in walk(&input_path)? {
            for f in files { if f.starts_with("CS.LMC") && f.ends_with(".RSS.fits.gz") { sed_rss.push(pjoin(&root, &f)); } }
        }
        sed_rss.sort();
        let err_rss: Vec<String> = sed_rss.iter().map(|f| pjoin(dirname(f), &format!("e_{}", basename(f)))).collect();
        let mut no_error_file = false;
        let mut e: Option<Vec<Hdu>> = None;
        for ip in 0..sed_rss.len() {
            let mut f = read_hdus(std::path::Path::new(&sed_rss[ip])).map_err(fe)?;
            if !std::path::Path::new(&err_rss[ip]).is_file() { no_error_file = true; } else {
                e = Some(read_hdus(std::path::Path::new(&err_rss[ip])).map_err(fe)?);
            }
            let wl = wave_of(&f[0].header, 1)?;
            let img = f[0].data.as_ref().ok_or("TypeError: 'NoneType' object is not subscriptable")?;
            if img.shape.len() != 2 { return Err("Unsupported: CS data is not 2-D".into()); }
            let (_, rows) = rows_of(img)?;
            let stddev = res_correction / (wl[1] - wl[0]);
            let err_rows: Option<Vec<Vec<f64>>> = match (&e, no_error_file) {
                (Some(eh), false) => {
                    let ei = eh[0].data.as_ref().ok_or("TypeError: 'NoneType' object is not subscriptable")?;
                    Some(rows_of(ei)?.1.iter().map(|q| q.as_f64()).collect())
                }
                _ => None,
            };
            let (mut sed_cor, mut err_cor) = (Vec::new(), Vec::new());
            for (ised, row) in rows.iter().enumerate() {
                if flat_len(row) != wl.len() { return Err("Unsupported: flux row length differs from the wavelength axis".into()); }
                sed_cor.push(gaussian_smooth(row, stddev)?);
                err_cor.push(Row::F64(match &err_rows {
                    None => vec![(1e-07f64 * 1.0).abs(); wl.len()],
                    Some(er) => {
                        let erow = er.get(ised).ok_or_else(|| format!("IndexError: index {ised} is out of bounds for axis 0 with size {}", er.len()))?;
                        if erow.len() != wl.len() { return Err("Unsupported: error row length".into()); }
                        erow.iter().map(|&x| if x > 0.0 { x } else { (1e-07f64 * 1.0).abs() }).collect()
                    }
                }));
            }
            no_error_file = false;
            f[0].data = Some(stack(&sed_cor)?);
            let eh = e.as_mut().ok_or("UnboundLocalError: cannot access local variable 'e' where it is not associated with a value")?;
            eh[0].data = Some(stack(&err_cor)?);
            write(&pjoin(&output_path, basename(&sed_rss[ip])), image_hdulist_bytes(&mut f).map_err(fe)?)?;
            write(&pjoin(&output_path, basename(&err_rss[ip])), image_hdulist_bytes(eh).map_err(fe)?)?;
        }
    } else {
        let mut cubes: Vec<String> = Vec::new();
        for (root, files) in walk(&input_path)? {
            for f in files { if f.starts_with("LMC_") && f.ends_with(".cube.fits.gz") { cubes.push(pjoin(&root, &f)); } }
        }
        cubes.sort();
        for cube_path in &cubes {
            let label = basename(cube_path).replace(".cube.fits.gz", "");
            let f = read_hdus(std::path::Path::new(cube_path)).map_err(fe)?;
            let wl = wave_of(&f[0].header, 3)?;
            let flux = f[0].data.as_ref().ok_or("TypeError: 'NoneType' object is not subscriptable")?;
            if flux.shape.len() != 3 { return Err("Unsupported: cube is not 3-D".into()); }
            let errc = f.get(1).ok_or("IndexError: list index out of range")?.data.as_ref().ok_or("TypeError: 'NoneType' object is not subscriptable")?;
            if errc.shape != flux.shape { return Err("Unsupported: error cube shape".into()); }
            let (nw, ny, nx) = (flux.shape[0], flux.shape[1], flux.shape[2]);
            if nw != wl.len() { return Err("Unsupported: flux row length differs from the wavelength axis".into()); }
            let stddev = res_correction / (wl[1] - wl[0]);
            let spax = |img: &Image, ix: usize, iy: usize| -> Result<Row, Fail> {
                let at = |k: usize| k * ny * nx + iy * nx + ix;
                Ok(match &img.pixels {
                    Pixels::F32(v) => Row::F32((0..nw).map(|k| v[at(k)]).collect()),
                    Pixels::F64(v) => Row::F64((0..nw).map(|k| v[at(k)]).collect()),
                    _ => return Err("Unsupported: integer cube".into()),
                })
            };
            let nan_bad = |row: &Row| -> bool {
                let v = row.as_f64();
                let n = v.iter().filter(|x| x.is_nan()).count();
                n == v.len() || n as f64 / v.len() as f64 > 0.1
            };
            let mut pt = vec!["C 1 1 0".to_string()];
            let (mut sed_cor, mut err_cor) = (Vec::new(), Vec::new());
            let mut ised = 0usize;
            for ix in 0..nx {
                for iy in 0..ny {
                    pt.push(format!("{ised} {ix} {iy} 1"));
                    ised += 1;
                    let sed = spax(flux, ix, iy)?;
                    let mut err = spax(errc, ix, iy)?;
                    if nan_bad(&sed) { continue; }
                    sed_cor.push(gaussian_smooth(&sed, stddev)?);
                    if nan_bad(&err) { err = Row::F64(vec![1.0; nw]); }
                    err_cor.push(gaussian_smooth(&err, stddev)?);
                }
            }
            let card = |k: &str| -> Result<Value, Fail> {
                f[0].header.get(k).cloned().ok_or_else(|| Fail::Exc(format!("KeyError: \"Keyword '{k}' not found.\"")))
            };
            let cards = [("CDELT1", card("CDELT3")?), ("CRPIX1", card("CRPIX3")?), ("CRVAL1", card("CRVAL3")?)];
            let cards_ref: Vec<(&str, Value)> = cards.iter().map(|(k, v)| (*k, v.clone())).collect();
            let fr = stack(&sed_cor)?;
            let er = stack(&err_cor)?;
            write(&pjoin(&output_path, &format!("CS.{label}.RSS.fits.gz")), primary_with_header_bytes(&fr, &cards_ref).map_err(fe)?)?;
            write(&pjoin(&output_path, &format!("e_CS.{label}.RSS.fits.gz")), primary_with_header_bytes(&er, &cards_ref).map_err(fe)?)?;
            let mut text = String::new();
            for rec in &pt { text.push_str(rec); text.push('\n'); }
            let pth = pjoin(&output_path, &format!("CS.{label}.RSS.pt.txt"));
            std::fs::write(&pth, text).map_err(|e| Fail::Exc(format!("OSError: {e}")))?;
        }
    }
    Ok(())
}
