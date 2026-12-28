//! `lvmdap/_cmdline/cube2map.py::_main(cmd_args)` (lvm-dap-cube2map), LVM-DAP 2.1.6 (8d55494).
//!
//! Replicated, in order:
//! - the argparse parser (CPython 3.12.16 through `py_argparse` / `py_help`): `cube-path`, `-w/--wl-range wli wlf`
//!   (two floats, default the int tuple (5450, 5550)), `-o/--output-path` (default the working directory), `-v`,
//!   `-d`. With `--debug`, the two `pprint` calls; otherwise `sys.excepthook = _no_traceback`, so an uncaught
//!   exception prints `str(value)` on stdout;
//! - `wavelength = CRVAL3 + CD3_3 * (arange(NAXIS3) + 1 - CRPIX3)` of HDU 1, with NumPy's int/float promotion
//!   per operation, and `mask = (wli <= wavelength) & (wavelength <= wlf)`;
//! - `np.nanmean(flux[mask], axis=0)`: NaN replaced by 0, the sum over the selected planes in order in the data
//!   dtype, the count of non-NaN samples, and the quotient taken in float64 (float32 / intp -> float64 loop) and
//!   cast back to the data dtype. "Mean of empty slice" when a count is 0;
//! - `np.sqrt(np.nansum(error[mask]**2, axis=0) / mask.sum())`: squares and NaN-free sums in the data dtype, then
//!   divided by the `np.int64` count in float64 (NumPy 2 promotion), sqrt in float64. "invalid value encountered
//!   in divide" when no plane is selected;
//! - `np.divide(flux_map, error_map, where=error_map > 0, out=zeros)` in float64;
//! - the header: `WCS(header=raw[1].header, naxis=2).to_header()` (`cube_write::wcs_naxis2_to_header`, WCSLIB rules
//!   of src/wcslib_cel.rs), then OBJECT from the primary header, CUBEPATH, WLINI and WLFIN;
//! - the HDUs as astropy builds them (PrimaryHDU with that header, ImageHDU ERROR_MAP and SNR_MAP), written to
//!   `{output}/{basename without '.fits'}_{int(wli)}-{int(wlf)}.map.fits.gz`. The gzip container holds stored
//!   blocks: the decompressed bytes equal astropy's (its compressed bytes carry a timestamp).
//!
//! Warnings are reported as `RuntimeWarning: message` lines on stderr (Python prefixes the source location).
//! Refused (Unsupported): scaled (BSCALE/BZERO/BLANK) images, non-float data, data that is not 3-D, flux and error
//! shapes that differ, NAXIS3 that differs from the data, and the traceback text of an exception under `--debug`.

use crate::py_help::{HAct, Nargs};
use crate::pyfits::{read_hdus, Card, Header, Hdu, Pixels, Value};
use crate::pyyaml_dump::PyVal;

pub const WL_RANGE: (i64, i64) = (5450, 5550);

/// Result of `_main`: the outcome, stdout and stderr text, and whether `_no_traceback` is installed.
#[derive(Debug)]
pub struct Cube2MapResult { pub outcome: Outcome, pub stdout: String, pub stderr: String, pub hooked: bool }

#[derive(Debug, PartialEq)]
pub enum Outcome { Done, Exit(i32), Exception(String) }

enum Fail { Exit(i32, String, String), Exc(String) }
impl From<String> for Fail { fn from(s: String) -> Fail { Fail::Exc(s) } }
impl From<&str> for Fail { fn from(s: &str) -> Fail { Fail::Exc(s.to_string()) } }
/// A `pyfits` error as the Python exception astropy raises; other kinds are refused.
fn fe(e: crate::pyfits::FitsError) -> Fail {
    use crate::pyfits::FitsError;
    Fail::Exc(match e {
        FitsError::Value(m) => format!("ValueError: {m}"),
        FitsError::Os(m) => format!("OSError: {m}"),
        e => format!("Unsupported: FITS error {e:?}"),
    })
}

fn acts(cwd: &str) -> Vec<HAct> {
    vec![
        HAct::help_action(),
        HAct::opt(&[], "cube_path", Nargs::One, Some("cube-path"), None, Some("path to input cube")),
        HAct::opt(&["-w", "--wl-range"], "wl_range", Nargs::N(2), None, None,
                  Some(&format!("wavelength range within which the resulting map should be computed. Defaults to ({}, {})", WL_RANGE.0, WL_RANGE.1)))
            .with_metavar_tuple(&["wli", "wlf"]),
        HAct::opt(&["-o", "--output-path"], "output_path", Nargs::One, Some("path"), None, Some(&format!("path to the outputs. Defaults to '{cwd}'"))),
        HAct::opt(&["-v", "--verbose"], "verbose", Nargs::Zero, None, None,
                  Some("if given, shows information about the progress of the script. Defaults to false.")),
        HAct::opt(&["-d", "--debug"], "debug", Nargs::Zero, None, None, Some("debugging mode. Defaults to false.")),
    ]
}

/// A header number as NumPy sees it in arithmetic with an int64 array.
#[derive(Clone, Copy)]
enum Num { I(i64), F(f64) }

impl Num {
    fn f(self) -> f64 { match self { Num::I(v) => v as f64, Num::F(v) => v } }
    fn add(self, o: Num) -> Num { match (self, o) { (Num::I(a), Num::I(b)) => Num::I(a.wrapping_add(b)), _ => Num::F(self.f() + o.f()) } }
    fn sub(self, o: Num) -> Num { match (self, o) { (Num::I(a), Num::I(b)) => Num::I(a.wrapping_sub(b)), _ => Num::F(self.f() - o.f()) } }
    fn mul(self, o: Num) -> Num { match (self, o) { (Num::I(a), Num::I(b)) => Num::I(a.wrapping_mul(b)), _ => Num::F(self.f() * o.f()) } }
}

fn num_of(h: &Header, k: &str) -> Result<Num, Fail> {
    match h.get(k) {
        None => Err(Fail::Exc(format!("KeyError: \"Keyword '{k}' not found.\""))),
        Some(Value::Int(v) | Value::NpInt(v)) => Ok(Num::I(*v)),
        Some(Value::Float(v) | Value::NpFloat(v)) => Ok(Num::F(*v)),
        Some(_) => Err(Fail::Exc(format!("Unsupported: non-numeric {k} in wavelength arithmetic"))),
    }
}

/// Planes of a float cube in its dtype.
enum Cube { F32(Vec<f32>), F64(Vec<f64>) }

fn cube_of(hdu: &Hdu) -> Result<(Vec<usize>, Cube), Fail> {
    if ["BSCALE", "BZERO", "BLANK"].iter().any(|c| hdu.header.contains(c)) {
        return Err("Unsupported: scaled image data (BSCALE/BZERO/BLANK)".into());
    }
    let d = hdu.data.as_ref().ok_or("TypeError: 'NoneType' object is not subscriptable")?;
    if d.shape.len() != 3 { return Err("Unsupported: cube data is not 3-D".into()); }
    Ok((d.shape.clone(), match &d.pixels {
        Pixels::F32(v) => Cube::F32(v.clone()),
        Pixels::F64(v) => Cube::F64(v.clone()),
        _ => return Err("Unsupported: non-float cube data".into()),
    }))
}

fn rt(msg: &str) -> String { format!("RuntimeWarning: {msg}\n") }

/// `np.nanmean(cube[mask], axis=0)` in the data dtype; also reports whether "Mean of empty slice" is warned.
fn nanmean(c: &Cube, planes: &[usize], npix: usize) -> (Pixels, bool) {
    let mut cnt = vec![0i64; npix];
    match c {
        Cube::F32(v) => {
            let mut tot = vec![0f32; npix];
            for &k in planes {
                let p = &v[k * npix..(k + 1) * npix];
                for j in 0..npix { if p[j].is_nan() { continue; } tot[j] += p[j]; cnt[j] += 1; }
            }
            let empty = cnt.iter().any(|&n| n == 0);
            (Pixels::F32(tot.iter().zip(&cnt).map(|(&t, &n)| (t as f64 / n as f64) as f32).collect()), empty)
        }
        Cube::F64(v) => {
            let mut tot = vec![0f64; npix];
            for &k in planes {
                let p = &v[k * npix..(k + 1) * npix];
                for j in 0..npix { if p[j].is_nan() { continue; } tot[j] += p[j]; cnt[j] += 1; }
            }
            let empty = cnt.iter().any(|&n| n == 0);
            (Pixels::F64(tot.iter().zip(&cnt).map(|(&t, &n)| t / n as f64).collect()), empty)
        }
    }
}

/// `np.nansum(cube[mask]**2, axis=0)` in the data dtype, as float64 values.
fn nansum_sq(c: &Cube, planes: &[usize], npix: usize) -> Vec<f64> {
    match c {
        Cube::F32(v) => {
            let mut s = vec![0f32; npix];
            for &k in planes {
                let p = &v[k * npix..(k + 1) * npix];
                for j in 0..npix { let q = p[j] * p[j]; if !q.is_nan() { s[j] += q; } }
            }
            s.iter().map(|&x| x as f64).collect()
        }
        Cube::F64(v) => {
            let mut s = vec![0f64; npix];
            for &k in planes {
                let p = &v[k * npix..(k + 1) * npix];
                for j in 0..npix { let q = p[j] * p[j]; if !q.is_nan() { s[j] += q; } }
            }
            s
        }
    }
}

/// `int(x)` of a Python float.
fn py_int(x: f64) -> Result<i64, String> {
    if x.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
    if x.is_infinite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
    if x.abs() >= 9.2e18 { return Err("Unsupported: int() beyond i64".into()); }
    Ok(x.trunc() as i64)
}

/// The Python exception class and `strerror` text of the errno values `open(path, 'wb')` commonly raises.
fn os_error(errno: i32) -> Option<(&'static str, &'static str)> {
    Some(match errno {
        2 => ("FileNotFoundError", "No such file or directory"),
        13 => ("PermissionError", "Permission denied"),
        20 => ("NotADirectoryError", "Not a directory"),
        21 => ("IsADirectoryError", "Is a directory"),
        28 => ("OSError", "No space left on device"),
        30 => ("OSError", "Read-only file system"),
        _ => return None,
    })
}

/// `os.path.join(a, b)` for a relative `b`.
fn pjoin(a: &str, b: &str) -> String {
    if a.is_empty() || a.ends_with('/') { format!("{a}{b}") } else { format!("{a}/{b}") }
}

/// The bytes of an image HDU: header cards, then the big-endian data padded to 2880.
fn hdu_bytes(h: &Header, px: &Pixels) -> Result<Vec<u8>, Fail> {
    let mut out = h.tostring().map_err(fe)?.into_bytes();
    let img = crate::pyfits::Image { shape: vec![], pixels: px.clone() };
    out.extend(crate::production_products::image_bytes(&img));
    let pad = (2880 - out.len() % 2880) % 2880;
    out.extend(std::iter::repeat_n(0u8, pad));
    Ok(out)
}

pub fn cube2map_main(prog: &str, argv: &[String], cwd: &str, columns: usize, now: f64) -> Cube2MapResult {
    let mut r = Cube2MapResult { outcome: Outcome::Done, stdout: String::new(), stderr: String::new(), hooked: false };
    match run(prog, argv, cwd, columns, now, &mut r) {
        Ok(()) => {}
        Err(Fail::Exit(code, out, err)) => { r.stdout.push_str(&out); r.stderr.push_str(&err); r.outcome = Outcome::Exit(code); }
        Err(Fail::Exc(e)) => {
            if !r.hooked && !e.starts_with("Unsupported") {
                r.outcome = Outcome::Exception("Unsupported: the --debug traceback of ".to_string() + &e);
            } else {
                r.outcome = Outcome::Exception(e);
            }
        }
    }
    r
}

fn run(prog: &str, argv: &[String], cwd: &str, columns: usize, now: f64, r: &mut Cube2MapResult) -> Result<(), Fail> {
    use crate::py_argparse::{CheckErr, ParseErr, Parser};
    let acts = acts(cwd);
    let help = crate::py_help::format_help(prog, Some("Convert a MUSE cube into a 2D map within a given spectral range"), &acts, columns)?;
    let usage = crate::py_help::usage(prog, &acts, columns - 2);
    let opt_acts: Vec<&HAct> = acts.iter().filter(|a| !a.opts.is_empty()).collect();
    let opts: Vec<Vec<&str>> = opt_acts.iter().map(|a| a.opts.iter().map(|s| s.as_str()).collect()).collect();
    let opt_refs: Vec<&[&str]> = opts.iter().map(|v| v.as_slice()).collect();
    let nargs: Vec<usize> = opt_acts.iter().map(|a| match a.nargs { Nargs::Zero => 0, Nargs::One => 1, Nargs::N(k) => k, Nargs::Optional => crate::py_argparse::OPTIONAL }).collect();
    let rs = crate::dap_models::py_repr_str;
    let check = |k: usize, args: &[String]| -> Result<(), CheckErr> {
        if k == 1 {
            for a in args {
                if crate::astropy_ecsv::py_float(a).is_err() { return Err(CheckErr::Arg(format!("invalid float value: {}", rs(a)))); }
            }
        }
        Ok(())
    };
    let parser = Parser { prog, usage: &usage, help: &help, positionals: &["cube-path"], options: &opt_refs, known: false,
                          nargs: &nargs, check: Some(&check), required: &[] };
    let p = match parser.parse_ex(argv) {
        Ok(p) => p,
        Err(ParseErr::Exit((c, o, e))) => return Err(Fail::Exit(c, o, e)),
        Err(ParseErr::Exception(e)) => return Err(Fail::Exc(e)),
    };
    let cube_path = p.positionals[0].clone();
    let wl_given: Option<(f64, f64)> = p.values[1].as_ref().map(|v| {
        (crate::astropy_ecsv::py_float(&v[0]).unwrap(), crate::astropy_ecsv::py_float(&v[1]).unwrap())
    });
    let output_path = p.values[2].as_ref().map(|v| v[0].clone()).unwrap_or_else(|| cwd.to_string());
    let (verbose, debug) = (p.given[3], p.given[4]);
    if !debug {
        r.hooked = true;
    } else {
        let wl = match wl_given {
            Some((a, b)) => PyVal::List(vec![PyVal::Float(a), PyVal::Float(b)]),
            None => PyVal::Tuple(vec![PyVal::Int(WL_RANGE.0), PyVal::Int(WL_RANGE.1)]),
        };
        let ns: Vec<(String, PyVal)> = vec![
            ("cube_path".into(), PyVal::Str(cube_path.clone())), ("wl_range".into(), wl),
            ("output_path".into(), PyVal::Str(output_path.clone())), ("verbose".into(), PyVal::Bool(verbose)),
            ("debug".into(), PyVal::Bool(debug)),
        ];
        let repr = crate::dap_args::namespace_repr(&ns)?;
        r.stdout.push_str(&crate::set_dap_redshift::pprint_str("COMMAND LINE ARGUMENTS")?);
        r.stdout.push_str(&crate::set_dap_redshift::pprint_str(&format!("{repr}\n"))?);
    }
    // raw = fits.open(args.cube_path)
    let path = std::path::Path::new(&cube_path);
    if !path.exists() {
        return Err(Fail::Exc(format!("FileNotFoundError: [Errno 2] No such file or directory: {}", rs(&cube_path))));
    }
    let raw = read_hdus(path).map_err(fe)?;
    let h1 = &raw.get(1).ok_or("IndexError: list index out of range")?.header;
    let (crval3, cd3, naxis3, crpix3) = (num_of(h1, "CRVAL3")?, num_of(h1, "CD3_3")?, num_of(h1, "NAXIS3")?, num_of(h1, "CRPIX3")?);
    let Num::I(n3) = naxis3 else { return Err("Unsupported: non-integer NAXIS3".into()) };
    let n3 = n3.max(0) as usize;
    let wavelength: Vec<f64> = (0..n3).map(|i| crval3.add(cd3.mul(Num::I(i as i64).add(Num::I(1)).sub(crpix3))).f()).collect();
    let (wli, wlf) = match wl_given { Some(w) => w, None => (WL_RANGE.0 as f64, WL_RANGE.1 as f64) };
    let planes: Vec<usize> = (0..n3).filter(|&i| wli <= wavelength[i] && wavelength[i] <= wlf).collect();
    let (shape, flux) = cube_of(&raw[1])?;
    if shape[0] != n3 {
        return Err("Unsupported: NAXIS3 differs from the data (boolean index mismatch)".into());
    }
    let e_hdu = raw.get(2).ok_or("IndexError: list index out of range")?;
    let (eshape, err) = cube_of(e_hdu)?;
    if eshape != shape { return Err("Unsupported: flux and error shapes differ".into()); }
    let npix = shape[1] * shape[2];
    let (flux_map, empty) = nanmean(&flux, &planes, npix);
    if empty { r.stderr.push_str(&rt("Mean of empty slice")); }
    let msum = planes.len() as f64;
    let sums = nansum_sq(&err, &planes, npix);
    if planes.is_empty() { r.stderr.push_str(&rt("invalid value encountered in divide")); }
    let error_map: Vec<f64> = sums.iter().map(|&s| (s / msum).sqrt()).collect();
    let fvals: Vec<f64> = match &flux_map { Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(), Pixels::F64(v) => v.clone(), _ => unreachable!() };
    let snr_map: Vec<f64> = fvals.iter().zip(&error_map).map(|(&f, &e)| if e > 0.0 { f / e } else { 0.0 }).collect();
    // new_header = WCS(header=raw[1].header, naxis=2).to_header()
    let mut nh = crate::cube_write::wcs_naxis2_to_header(h1)?;
    let object = raw[0].header.get("OBJECT").cloned().ok_or("KeyError: \"Keyword 'OBJECT' not found.\"")?;
    nh.setitem("OBJECT", object).map_err(fe)?;
    nh.setitem("CUBEPATH", Value::Str(cube_path.clone())).map_err(fe)?;
    let wl_value = |given: Option<f64>, default: i64| match given { Some(v) => Value::Float(v), None => Value::Int(default) };
    nh.set("WLINI", Some(wl_value(wl_given.map(|w| w.0), WL_RANGE.0)), Some("[AA] initial wavelength in window"), None, None).map_err(fe)?;
    nh.set("WLFIN", Some(wl_value(wl_given.map(|w| w.1), WL_RANGE.1)), Some("[AA] final wavelength in window"), None, None).map_err(fe)?;
    let label = cube_path.rsplit('/').next().unwrap_or("").replace(".fits", "");
    let (iwli, iwlf) = match wl_given { Some((a, b)) => (py_int(a)?, py_int(b)?), None => WL_RANGE };
    let output = pjoin(&output_path, &format!("{label}_{iwli}-{iwlf}.map.fits.gz"));
    // HDUs as astropy builds them
    let (ny, nx) = (shape[1] as i64, shape[2] as i64);
    let mut ph = Header::default();
    ph.cards.push(Card::new("SIMPLE", Value::Bool(true), "conforms to FITS standard"));
    ph.cards.push(Card::new("BITPIX", Value::Int(flux_map.bitpix()), "array data type"));
    ph.cards.push(Card::new("NAXIS", Value::Int(2), "number of array dimensions"));
    ph.cards.push(Card::new("NAXIS1", Value::Int(nx), ""));
    ph.cards.push(Card::new("NAXIS2", Value::Int(ny), ""));
    ph.cards.push(Card::new("EXTEND", Value::Bool(true), ""));
    ph.cards.extend(nh.cards);
    let ext = |name: &str| {
        let mut h = Header::default();
        h.cards.push(Card::new("XTENSION", Value::Str("IMAGE".into()), "Image extension"));
        h.cards.push(Card::new("BITPIX", Value::Int(-64), "array data type"));
        h.cards.push(Card::new("NAXIS", Value::Int(2), "number of array dimensions"));
        h.cards.push(Card::new("NAXIS1", Value::Int(nx), ""));
        h.cards.push(Card::new("NAXIS2", Value::Int(ny), ""));
        h.cards.push(Card::new("PCOUNT", Value::Int(0), "number of parameters"));
        h.cards.push(Card::new("GCOUNT", Value::Int(1), "number of groups"));
        h.cards.push(Card::new("EXTNAME", Value::Str(name.into()), "extension name"));
        h
    };
    let mut bytes = hdu_bytes(&ph, &flux_map)?;
    bytes.extend(hdu_bytes(&ext("ERROR_MAP"), &Pixels::F64(error_map))?);
    bytes.extend(hdu_bytes(&ext("SNR_MAP"), &Pixels::F64(snr_map))?);
    crate::gzip_read::write_fits_file(std::path::Path::new(&output), bytes, now).map_err(|e| {
        let errno = e.raw_os_error().unwrap_or(0);
        match os_error(errno) {
            Some((class, msg)) => Fail::Exc(format!("{class}: [Errno {errno}] {msg}: {}", rs(&output))),
            None => Fail::Exc(format!("Unsupported: OSError {e} (errno text not ported)")),
        }
    })?;
    Ok(())
}
