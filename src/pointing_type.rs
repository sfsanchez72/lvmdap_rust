//! `lvmdap/_cmdline/pointing_type.py`: `in_table`, `in_services`, `classify`, `main`.

/// One CSV row of the pointing catalogue (text fields as read by `csv.DictReader`). `is_lv` is None when the
/// column is absent (`row.get('is_lv', '')`).
#[derive(Clone, Debug)]
pub struct PointingRow { pub ra: String, pub dec: String, pub redshift: String, pub name: String, pub is_lv: Option<String> }

/// `number(value)` for catalogue text: Python `float(value)`, NaN when it raises.
fn number(s: &str) -> f64 { crate::dap_models::py_float(s).unwrap_or(f64::NAN) }

/// astropy `Angle._wrap_at(360 deg)` in degrees.
fn wrap360(x: f64) -> f64 {
    if !(x < 0.0 || x >= 360.0) { return x; }
    let floor = |a: f64, b: f64| -> f64 {
        let m = a % b;
        let mut div = (a - m) / b;
        if m != 0.0 && ((b < 0.0) != (m < 0.0)) { div -= 1.0; }
        if div != 0.0 { let f = div.floor(); if div - f > 0.5 { f + 1.0 } else { f } } else { 0.0f64.copysign(a / b) }
    };
    let mut y = x - floor(x, 360.0) * 360.0;
    if y >= 360.0 { y -= 360.0; }
    if y < 0.0 { y += 360.0; }
    y
}

/// astropy 7.2 `SkyCoord(ra1, dec1, unit=deg).separation(SkyCoord(ra2, dec2, unit=deg)).deg` (Vincenty formula on
/// degree Quantities: differences in degrees, sin/cos after the deg->rad scale, result scaled rad->deg).
pub fn separation_deg(ra1: f64, dec1: f64, ra2: f64, dec2: f64) -> f64 {
    const D2R: f64 = 0.017453292519943295;
    const R2D: f64 = 57.29577951308232;
    let (lon1, lon2) = (wrap360(ra1), wrap360(ra2));
    let dlon = (lon2 - lon1) * D2R;
    let (sdlon, cdlon) = (dlon.sin(), dlon.cos());
    let (slat1, slat2, clat1, clat2) = ((dec1 * D2R).sin(), (dec2 * D2R).sin(), (dec1 * D2R).cos(), (dec2 * D2R).cos());
    let num1 = clat2 * sdlon;
    let num2 = clat1 * slat2 - slat1 * clat2 * cdlon;
    let denominator = slat1 * slat2 + clat1 * clat2 * cdlon;
    num1.hypot(num2).atan2(denominator) * R2D
}

/// `in_table(rows, pointing, radius, z_max)`: the catalogue galaxy within `radius` degrees of the pointing with the
/// smallest |redshift| (first on ties) -> Some((name, redshift)) i.e. `lv_result(name, redshift, 'table')`.
/// Rows with is_lv 'false' (any case), |z| >= z_max or NaN, non-finite RA, |Dec| > 90 or NaN, or RA = Dec = 0 are
/// skipped. A short CSV row (is_lv None from DictReader, AttributeError in Python) is not representable.
pub fn in_table(rows: &[PointingRow], pointing: (f64, f64), radius: f64, z_max: f64) -> Option<(String, f64)> {
    let mut cand: Vec<(f64, f64, f64, &str)> = Vec::new();
    for row in rows {
        let (ra, dec, z) = (number(&row.ra), number(&row.dec), number(&row.redshift));
        let is_false = row.is_lv.as_deref().unwrap_or("").to_lowercase() == "false";
        if is_false || !(z.abs() < z_max) || !ra.is_finite() || !(dec.abs() <= 90.0) || (ra == 0.0 && dec == 0.0) { continue; }
        cand.push((ra, dec, z, &row.name));
    }
    if cand.is_empty() { return None; }
    let mut best: Option<usize> = None;
    for (i, c) in cand.iter().enumerate() {
        if !(separation_deg(pointing.0, pointing.1, c.0, c.1) <= radius) { continue; }
        if best.is_none_or(|b| c.2.abs() < cand[b].2.abs()) { best = Some(i); }
    }
    best.map(|b| (cand[b].3.to_string(), cand[b].2))
}

// ---------------------------------------------------------------- classify

use crate::local_runner::{os_err, pjoin, py_mkdir_parents, py_path_str, py_str as header_str, strip, MainResult};
use crate::py_csv::{dict_reader, dict_to_list, format_record, split_lines_keepends, DictRow, RowVal};
use crate::pyfits::{Header, Value};
use crate::pyyaml_dump::PyVal;
use std::path::Path;

/// A JSON-ready classification dict, keys in insertion order.
pub type JDict = Vec<(String, PyVal)>;

/// `in_services(pointing, radius, z_max)` (SIMBAD/NED, a separate item): `Ok(None)` without a match;
/// `Err("Network: <str(exc)>")` for the exceptions `main` catches, any other `Err` propagates.
pub type Services<'a> = dyn FnMut((f64, f64), f64, f64) -> Result<Option<JDict>, String> + 'a;

fn jd(pairs: Vec<(&str, PyVal)>) -> JDict { pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect() }

/// One SIMBAD row of `query_region(..., criteria="otype='G..'")` with the `rvz_redshift` votable field:
/// `str(main_id)` and the redshift (`None` when masked).
#[derive(Clone, Debug)]
pub struct SimbadGalaxy { pub main_id: String, pub rvz_redshift: Option<f64> }

/// `Ned.query_object(name)`: `None`, or the `Redshift` column of the result table (`None` entries are masked).
pub type NedResult = Option<Vec<Option<f64>>>;

/// An exception of `Ned.query_object`: `RemoteServiceError(str)`, another exception `main` catches
/// (`DALServiceError`, `RequestException`, astroquery `TimeoutError`) as `str`, or any other as `Type: message`.
#[derive(Clone, Debug)]
pub enum NedError { RemoteService(String), Network(String), Other(String) }

/// `in_services(pointing, radius, z_max)` with the clients injected:
/// - `simbad(pointing, radius)` is `simbad_redshift_query('query_region', pointing, radius=radius*u.deg,
///   criteria="otype='G..'")`: `Ok(None)` for a None result, `Err` already in the form of `Services`;
/// - galaxies without a finite SIMBAD redshift are looked up in NED; a RemoteServiceError whose casefolded text
///   contains 'no object found' or 'no objects found' skips the galaxy, any other one is re-raised;
/// - an empty or None NED result skips the galaxy, otherwise `Redshift[0]` is used (masked: NaN);
/// - the kept galaxy has the smallest |z| below `z_max` (the first one on ties).
/// Refused: non-ASCII RemoteServiceError texts (`str.casefold` beyond ASCII).
pub fn in_services(pointing: (f64, f64), radius: f64, z_max: f64,
                   simbad: &mut dyn FnMut((f64, f64), f64) -> Result<Option<Vec<SimbadGalaxy>>, String>,
                   ned: &mut dyn FnMut(&str) -> Result<NedResult, NedError>) -> Result<Option<JDict>, String> {
    let galaxies = simbad(pointing, radius)?;
    let mut best: Option<(String, f64, &'static str)> = None;
    for g in galaxies.iter().flatten() {
        let mut redshift = g.rvz_redshift.unwrap_or(f64::NAN);
        let mut source = "simbad";
        if !redshift.is_finite() {
            match ned(&g.main_id) {
                Err(NedError::RemoteService(m)) => {
                    if !m.is_ascii() { return Err("Unsupported: non-ASCII RemoteServiceError text (str.casefold)".into()); }
                    let l = m.to_ascii_lowercase();
                    if l.contains("no object found") || l.contains("no objects found") { continue; }
                    return Err(format!("Network: {m}"));
                }
                Err(NedError::Network(m)) => return Err(format!("Network: {m}")),
                Err(NedError::Other(e)) => return Err(e),
                Ok(None) => continue,
                Ok(Some(z)) => {
                    if z.is_empty() { continue; }
                    redshift = z[0].unwrap_or(f64::NAN);
                    source = "ned";
                }
            }
        }
        if redshift.abs() < z_max && best.as_ref().is_none_or(|b| redshift.abs() < b.1.abs()) {
            best = Some((g.main_id.clone(), redshift, source));
        }
    }
    Ok(best.map(|(n, z, s)| lv_dict(PyVal::Str(n), z, s)))
}

/// `lv_result(name, redshift, source)` as a dict.
pub fn lv_dict(name: PyVal, redshift: f64, source: &str) -> JDict {
    jd(vec![("type", PyVal::Str("lv".into())), ("name", name), ("redshift", PyVal::Float(redshift)), ("source", PyVal::Str(source.into()))])
}

/// `other_result(source)` as a dict.
pub fn other_dict(source: &str) -> JDict {
    jd(vec![("type", PyVal::Str("other".into())), ("name", PyVal::None), ("redshift", PyVal::None), ("source", PyVal::Str(source.into()))])
}

/// `number(header.get(key))`.
fn number_value(v: Option<&Value>) -> f64 {
    match v {
        None | Some(Value::Undefined) => f64::NAN,
        Some(Value::Bool(b)) => *b as i64 as f64,
        Some(Value::Int(i)) | Some(Value::NpInt(i)) => *i as f64,
        Some(Value::Float(f)) | Some(Value::NpFloat(f)) => *f,
        Some(Value::Str(s)) => number(s),
    }
}

/// `number(row[key])` of a DictReader value (None and lists: TypeError -> NaN).
fn number_row(v: &RowVal) -> f64 { match v { RowVal::Str(s) => number(s), _ => f64::NAN } }

fn key_err(k: &str) -> String { format!("KeyError: {}", crate::pyyaml_dump::py_repr_string(k).unwrap_or_default()) }

fn row_get<'a>(row: &'a DictRow, k: &str) -> Result<&'a RowVal, String> { row.get(k).ok_or_else(|| key_err(k)) }

/// `row.get('is_lv', '').lower()`.
fn is_lv_lower(row: &DictRow) -> Result<String, String> {
    match row.get("is_lv") {
        None => Ok(String::new()),
        Some(RowVal::Str(s)) => Ok(s.to_lowercase()),
        Some(RowVal::None) => Err("AttributeError: 'NoneType' object has no attribute 'lower'".into()),
        Some(RowVal::List(_)) => Err("AttributeError: 'list' object has no attribute 'lower'".into()),
    }
}

fn row_pyval(v: &RowVal) -> Result<PyVal, String> {
    match v { RowVal::Str(s) => Ok(PyVal::Str(s.clone())), RowVal::None => Ok(PyVal::None), RowVal::List(_) => Err("Unsupported: list-valued catalogue field".into()) }
}

/// `in_table(rows, ...)` on DictReader rows, with Python's per-row lookups and their errors in order.
fn in_table_rows(rows: &[DictRow], pointing: (f64, f64), radius: f64, z_max: f64) -> Result<Option<JDict>, String> {
    let mut prow = Vec::new();
    let text = |v: &RowVal| match v { RowVal::Str(s) => s.clone(), _ => String::new() };
    for row in rows {
        let (ra, dec, z) = (row_get(row, "ra")?, row_get(row, "dec")?, row_get(row, "redshift")?);
        let is_false = is_lv_lower(row)? == "false";
        let (fra, fdec, fz) = (number_row(ra), number_row(dec), number_row(z));
        if is_false || !(fz.abs() < z_max) || !fra.is_finite() || !(fdec.abs() <= 90.0) || (fra == 0.0 && fdec == 0.0) { continue; }
        let name = match row_get(row, "name")? { RowVal::Str(s) => s.clone(), _ => return Err("Unsupported: catalogue candidate without a name".into()) };
        prow.push(PointingRow { ra: text(ra), dec: text(dec), redshift: text(z), name, is_lv: None });
    }
    Ok(in_table(&prow, pointing, radius, z_max).map(|(name, z)| lv_dict(PyVal::Str(name), z, "table")))
}

/// `gaia_live.atomic_write(path, write)`, the same code as `crate::gaia_live::atomic_write` (that module is gated
/// behind the `openblas64` feature): `write` receives `path.with_name(f'.{uuid4().hex}.{path.name}')`, which then
/// replaces `path`; the temporary file is unlinked if it still exists, and the error is propagated.
pub(crate) fn atomic_write<E: From<std::io::Error>>(path: &Path, write: impl FnOnce(&Path) -> Result<(), E>) -> Result<(), E> {
    let mut b = [0u8; 16];
    use std::io::Read;
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).expect("urandom");
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = path.with_file_name(format!(".{hex}.{name}"));
    let r = write(&tmp).and_then(|_| std::fs::rename(&tmp, path).map_err(E::from));
    if tmp.exists() { std::fs::remove_file(&tmp)?; }
    r
}

/// `atomic_write` error: a Python exception text, or an I/O error from the replace/unlink step.
pub(crate) enum AwErr { S(String), Io(std::io::Error) }
impl From<std::io::Error> for AwErr { fn from(e: std::io::Error) -> Self { AwErr::Io(e) } }

/// csv writer text of a header value.
fn csv_value(v: &Value) -> Result<String, String> { header_str(v) }

/// `PurePath.parent` of a normalised path string.
pub(crate) fn py_parent(s: &str) -> String {
    let p = py_path_str(s);
    let root = if p.starts_with("//") && !p.starts_with("///") { "//" } else if p.starts_with('/') { "/" } else { "" };
    let rel = &p[root.len()..];
    if rel.is_empty() || rel == "." { return p; }
    match rel.rfind('/') { Some(i) => format!("{root}{}", &rel[..i]), None => if root.is_empty() { ".".into() } else { root.into() } }
}

/// `pointing_type.classify(header, cache, radius, z_max)`; `seed_catalog` is `SEED_CATALOG`.
pub fn classify(header: &Header, cache: &Path, radius: f64, z_max: f64, seed_catalog: &Path, services: &mut Services)
                -> Result<JDict, String> {
    let (ra, dec) = (number_value(header.get("POSCIRA")), number_value(header.get("POSCIDE")));
    if !ra.is_finite() || !(dec.abs() <= 90.0) {
        return Ok(jd(vec![("type", PyVal::Str("other".into())), ("reason", PyVal::Str("no pointing".into()))]));
    }
    let region = match crate::local_candidates::cloud_map_region::cloud_map_region(ra, dec) {
        1 => Some("LMC"), 2 => Some("SMC"), 5 => Some("MagBridge"), _ => None,
    };
    if let Some(r) = region {
        return Ok(jd(vec![("type", PyVal::Str("cloud".into())), ("name", PyVal::Str(r.into())), ("redshift", PyVal::None),
                          ("source", PyVal::Str("footprint".into()))]));
    }
    let pointing = (ra, dec);
    let expnum = match header.get("EXPOSURE") { None => String::new(), Some(v) => strip(&header_str(v)?).to_string() };
    let cache_s = py_path_str(&cache.to_string_lossy());
    py_mkdir_parents(&py_parent(&cache_s))?;
    let name = crate::local_runner::path_name(Path::new(&cache_s));
    if name.is_empty() {
        return Err(format!("ValueError: PosixPath({}) has an empty name", crate::pyyaml_dump::py_repr_string(&cache_s).unwrap_or_default()));
    }
    let lock_path = pjoin(Path::new(&py_parent(&cache_s)), &format!("{name}.lock"));
    let lock = std::fs::OpenOptions::new().append(true).create(true).open(&lock_path).map_err(|e| os_err(&e, &lock_path))?;
    lock.lock().map_err(|e| os_err(&e, &lock_path))?;
    let cache = Path::new(&cache_s);
    let source = if cache.is_file() { cache } else { seed_catalog };
    let bytes = std::fs::read(source).map_err(|e| os_err(&e, source))?;
    let text = String::from_utf8(bytes).map_err(|_| "Unsupported: non-UTF-8 catalogue (UnicodeDecodeError text not replicated)".to_string())?;
    let lines = split_lines_keepends(&text);
    let (fields, mut rows) = dict_reader(&lines)?;
    let mut fields = fields.ok_or("TypeError: 'NoneType' object is not iterable")?;
    for row in &rows {
        if expnum.is_empty() { break; }
        let e = match row_get(row, "expnum")? {
            RowVal::Str(s) => strip(s).to_string(),
            RowVal::None => return Err("AttributeError: 'NoneType' object has no attribute 'strip'".into()),
            RowVal::List(_) => return Err("AttributeError: 'list' object has no attribute 'strip'".into()),
        };
        if e == expnum {
            let redshift = number_row(row_get(row, "redshift")?);
            if is_lv_lower(row)? == "false" || !(redshift.abs() < z_max) { return Ok(other_dict("table")); }
            return Ok(lv_dict(row_pyval(row_get(row, "name")?)?, redshift, "table"));
        }
    }
    let mut found = in_table_rows(&rows, pointing, radius, z_max)?;
    if found.is_none() { found = services(pointing, radius, z_max)?; }
    let Some(m) = found else { return Ok(other_dict("simbad")) };
    if !fields.iter().any(|f| f == "is_lv") { fields.push("is_lv".into()); }
    let hv = |k: &str| -> Result<String, String> { match header.get(k) { None => Ok(String::new()), Some(v) => csv_value(v) } };
    let pa = match header.get("POSCIPA") { Some(v) => csv_value(v)?, None => hv("PA")? };
    let mget = |k: &str| -> Result<String, String> {
        let v = m.iter().find(|(kk, _)| kk == k).map(|(_, v)| v).ok_or_else(|| key_err(k))?;
        Ok(match v { PyVal::None => String::new(), PyVal::Float(f) => crate::npcompat::py_repr_f64(*f), o => crate::pyyaml_dump::py_str(o)? })
    };
    let new: Vec<(&str, String)> = vec![
        ("tileid", hv("TILE_ID")?), ("mjd", hv("MJD")?), ("expnum", expnum.clone()), ("exptime", hv("EXPTIME")?),
        ("dpos", hv("DPOS")?), ("target", match header.get("OBJECT") { None => String::new(), Some(v) => strip(&header_str(v)?).to_string() }),
        ("ra", crate::npcompat::py_repr_f64(ra)), ("dec", crate::npcompat::py_repr_f64(dec)), ("pa", pa),
        ("redshift", mget("redshift")?), ("e_redshift", String::new()), ("name", mget("name")?), ("is_lv", "true".into()),
    ];
    rows.push(DictRow { items: new.into_iter().map(|(k, v)| (Some(k.to_string()), RowVal::Str(v))).collect() });
    atomic_write(cache, |tmp: &Path| -> Result<(), AwErr> {
        let mut out = format_record(&fields);
        let mut err = None;
        for row in &rows {
            match dict_to_list(&fields, row) { Ok(v) => out.push_str(&format_record(&v)), Err(e) => { err = Some(e); break; } }
        }
        std::fs::write(tmp, out.as_bytes()).map_err(|e| AwErr::S(os_err(&e, tmp)))?;
        err.map_or(Ok(()), |e| Err(AwErr::S(e)))
    }).map_err(|e| match e { AwErr::S(s) => s, AwErr::Io(e) => format!("Unsupported: os.replace/unlink failed: {e}") })?;
    drop(lock);
    Ok(m)
}

// ---------------------------------------------------------------- main

const MAIN_OPT_PARTS: [&str; 4] = ["[-h]", "--catalog-cache CATALOG_CACHE", "[--z-max Z_MAX]", "[--radius-deg RADIUS_DEG]"];
const MAIN_POS_PARTS: [&str; 1] = ["lvm_file"];
const MAIN_OPTIONS: [&[&str]; 4] = [&["-h", "--help"], &["--catalog-cache"], &["--z-max"], &["--radius-deg"]];
const MAIN_NARGS: [usize; 4] = [0, 1, 1, 1];
const MAIN_HELP_BODY: &str = "\nIdentify a Local Volume galaxy in an LVM exposure. The command provides the
runner and scheduler with Cloud and Local Volume classifications and lookup
provenance.

positional arguments:
  lvm_file

options:
  -h, --help            show this help message and exit
  --catalog-cache CATALOG_CACHE
  --z-max Z_MAX
  --radius-deg RADIUS_DEG
";

/// argparse `type=float`.
fn cli_float(s: &str) -> Option<f64> { crate::dap_models::py_float(s) }

/// `float(value)` of a YAML value.
fn py_float_val(v: &PyVal) -> Result<f64, String> {
    match v {
        PyVal::Float(f) | PyVal::NpFloat64(f) => Ok(*f),
        PyVal::Int(i) | PyVal::NpInt64(i) => Ok(*i as f64),
        PyVal::Bool(b) | PyVal::NpBool(b) => Ok(*b as i64 as f64),
        PyVal::Str(s) => cli_float(s).ok_or_else(|| format!("ValueError: could not convert string to float: {}", crate::pyyaml_dump::py_repr_string(s).unwrap_or_default())),
        o => Err(format!("TypeError: float() argument must be a string or a real number, not '{}'", crate::yaml_edit::py_type_name(o)?)),
    }
}

/// `pointing_type.main(argv)` with `sys.argv[0]` basename `prog`; `legacy` is `LEGACY` (the `_legacy` directory),
/// `environ` supplies HOME for `expanduser`. The JSON result goes to stdout and the lookup-failure line to stderr;
/// argparse exits return their texts.
pub fn pointing_type_main(prog: &str, argv: &[String], legacy: &Path, environ: &[(String, String)], services: &mut Services)
                          -> MainResult {
    use crate::py_argparse::{CheckErr, ParseErr, Parser};
    let usage = crate::py_argparse::wrap_usage(prog, &MAIN_OPT_PARTS, &MAIN_POS_PARTS, 78);
    let help = format!("{usage}{MAIN_HELP_BODY}");
    let rsq = |s: &str| crate::pyyaml_dump::py_repr_string(s).unwrap_or_default();
    let check = |k: usize, args: &[String]| -> Result<(), CheckErr> {
        if (k == 2 || k == 3) && cli_float(&args[0]).is_none() { return Err(CheckErr::Arg(format!("invalid float value: {}", rsq(&args[0])))); }
        Ok(())
    };
    let parser = Parser { prog, usage: &usage, help: &help, positionals: &MAIN_POS_PARTS, options: &MAIN_OPTIONS,
                          known: false, nargs: &MAIN_NARGS, check: Some(&check), required: &[1] };
    let a = match parser.parse_ex(argv) {
        Ok(a) => a,
        Err(ParseErr::Exit((c, o, e))) => return MainResult::Exit(c, o, e),
        Err(ParseErr::Exception(e)) => return MainResult::Exception(e),
    };
    let perr = |msg: &str| MainResult::Exit(2, String::new(), format!("{usage}{prog}: error: {msg}\n"));
    let fval = |k: usize| a.values[k].as_ref().map(|v| cli_float(&v[0]).expect("checked by the parser"));
    let mut body = || -> Result<Result<i64, MainResult>, String> {
        let radius = match fval(3) {
            Some(r) => r,
            None => {
                let y = crate::pyyaml_load::safe_load_file(&pjoin(legacy, "lvm-dap_SN5_general_2.1.6.yaml").to_string_lossy())?;
                let v = match &y {
                    PyVal::Dict(d) => d.iter().find(|(k, _)| matches!(k, PyVal::Str(s) if s == "gaia_radius")).map(|(_, v)| v).ok_or("KeyError: 'gaia_radius'")?,
                    o => return Err(format!("Unsupported: subscript of a YAML {}", crate::yaml_edit::py_type_name(o)?)),
                };
                py_float_val(v)?
            }
        };
        let z_max = fval(2).unwrap_or(0.0129);
        if !radius.is_finite() || radius <= 0.0 { return Ok(Err(perr("The search radius must be positive and finite"))); }
        if !z_max.is_finite() || z_max <= 0.0 { return Ok(Err(perr("--z-max must be positive and finite"))); }
        let lvm = crate::local_runner::py_expanduser(&py_path_str(&a.positionals[0]), environ)?;
        let header = crate::pyfits::read_hdus_raw(Path::new(&lvm)).map_err(|e| match e {
            crate::pyfits::FitsError::Io(e) => os_err(&e, Path::new(&lvm)),
            e => format!("Unsupported: fits.getheader: {e:?}"),
        })?.into_iter().next().ok_or("IndexError: list index out of range")?.0;
        let cache = crate::local_runner::py_expanduser(&py_path_str(&a.values[1].as_ref().unwrap()[0]), environ)?;
        let seed = pjoin(legacy, "lvm_LV_galaxies.csv");
        let result = match classify(&header, Path::new(&cache), radius, z_max, &seed, services) {
            Ok(r) => r,
            Err(e) => match e.strip_prefix("Network: ") {
                Some(msg) => {
                    eprintln!("lvm-dap-pointing-type: SIMBAD/NED lookup failed: {msg}");
                    let mut r = other_dict("none");
                    r.push(("note".into(), PyVal::Str("No LV table match; SIMBAD/NED unavailable; run as MW".into())));
                    r
                }
                None => return Err(e),
            },
        };
        let d = PyVal::Dict(result.into_iter().map(|(k, v)| (PyVal::Str(k), v)).collect());
        println!("{}", crate::py_json::dumps(&d, false)?);
        Ok(Ok(0))
    };
    match body() {
        Ok(Ok(c)) => MainResult::Return(c),
        Ok(Err(x)) => x,
        Err(e) => MainResult::Exception(e),
    }
}
