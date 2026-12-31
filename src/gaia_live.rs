//! `lvmdap/gaia_live.py`: `cache_paths` (Claude port; the local workers could not replicate the float repr/path
//! formatting), the ADQL builders `query`/`parameters_query`, `cache_directory`, `cache_provenance`,
//! `exposure_geometry` and `write_header`.

/// `gaia_live.RELEASE`.
pub const RELEASE: &str = "gaiadr4";

/// Python `repr(float)`.
pub fn py_repr(x: f64) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    let a = x.abs();
    if x == 0.0 || (1e-4..1e16).contains(&a) {
        let s = format!("{}", x);
        if s.contains('.') { s } else { s + ".0" }
    } else {
        let s = format!("{:e}", x);
        let (m, e) = s.split_once('e').unwrap();
        let ev: i32 = e.parse().unwrap();
        format!("{m}e{}{:02}", if ev < 0 { '-' } else { '+' }, ev.abs())
    }
}
fn fixed10(x: f64) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    format!("{:.10}", x)
}
/// `cache_paths(Path(directory), expnum, gmax, radius, nmax)` → `str(path)`: `{expnum:08d}_g{gmax!r}_r{radius:.10f}_n{nmax}_{RELEASE}_gaia.ecsv`
/// joined under `PurePosixPath(directory)` (empty and `.` components dropped; `//` kept, `///+` collapsed).
pub fn cache_paths(directory: &str, expnum: i64, gmax: f64, radius: f64, nmax: i64) -> String {
    let name = format!("{:08}_g{}_r{}_n{}_{}_gaia.ecsv", expnum, py_repr(gmax), fixed10(radius), nmax, RELEASE);
    if directory.is_empty() || directory == "." { return name; }
    let lead = if directory.starts_with("//") && !directory.starts_with("///") { "//" } else if directory.starts_with('/') { "/" } else { "" };
    let parts: Vec<&str> = directory.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    let body = parts.join("/");
    if body.is_empty() { return format!("{lead}{name}"); }
    format!("{lead}{body}/{name}")
}

use crate::pyyaml_dump::{py_repr_string, PyVal};

/// `gaia_stars.SOURCE_COLUMNS` without `has_xp_continuous` and `non_single_star` (`gaia_live.CONE_COLUMNS`).
pub const CONE_COLUMNS: [&str; 15] = ["source_id", "ra", "dec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp",
    "parallax", "parallax_error", "pmra", "pmdec", "ruwe", "radial_velocity", "radial_velocity_error", "phot_variable_flag"];

/// A Python number formatted with `str()` (`f'{x}'`): int, float (repr) or bool.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PyNum { Int(i64), Float(f64), Bool(bool) }

fn py_num_str(x: PyNum) -> String {
    match x { PyNum::Int(i) => i.to_string(), PyNum::Float(f) => py_repr(f), PyNum::Bool(b) => if b { "True".into() } else { "False".into() } }
}

/// `query(ra, dec, gmax=16.0, nmax=20000, radius=gs.RADIUS_DEG)`: the cone-search ADQL (`{ra:.10f}`, `{dec:.10f}`,
/// `{radius:.10f}`, `{gmax}` and `{nmax}` through `str()`).
pub fn query(ra: f64, dec: f64, gmax: PyNum, nmax: PyNum, radius: f64) -> String {
    let fields = CONE_COLUMNS.iter().map(|k| format!("g.{k} AS {k}")).collect::<Vec<_>>().join(", ");
    format!("SELECT TOP {} {fields} FROM {RELEASE}.gaia_source AS g WHERE 1=CONTAINS(POINT('ICRS',g.ra,g.dec),CIRCLE('ICRS',{},{},{})) \
             AND g.phot_g_mean_mag < {} ORDER BY phot_g_mean_mag ASC", py_num_str(nmax), fixed10(ra), fixed10(dec), fixed10(radius), py_num_str(gmax))
}

/// `parameters_query(table, columns, ids=None)`: `TOP 0` schema probe for `None`, else the `source_id IN (...)`
/// selection (`DISTINCT` for `nss_multiplicity`; ids through `str()`).
pub fn parameters_query(table: &str, columns: &[&str], ids: Option<&[i64]>) -> String {
    let fields = std::iter::once("source_id").chain(columns.iter().copied()).collect::<Vec<_>>().join(", ");
    match ids {
        None => format!("SELECT TOP 0 {fields} FROM {RELEASE}.{table}"),
        Some(ids) => {
            let selected = ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",");
            let distinct = if table == "nss_multiplicity" { "DISTINCT " } else { "" };
            format!("SELECT {distinct}{fields} FROM {RELEASE}.{table} WHERE source_id IN ({selected})")
        }
    }
}

/// `gaia_stars.RADIUS_DEG = 15.1/60 + 1/60`.
pub const RADIUS_DEG: f64 = 15.1 / 60.0 + 1.0 / 60.0;
/// `gaia_live.ARCHIVE`.
pub const ARCHIVE: &str = "https://gea.esac.esa.int/tap-server/tap";

/// `gaia_live.PARAMETERS`: ap_xp (the `_gspphot` AP columns), ap_rvs (the `_gspspec` ones, `flags_gspspec`
/// included), xp_summary and nss_multiplicity (no columns), in dict order.
pub fn parameters() -> Vec<(&'static str, Vec<String>)> {
    let ap = crate::gaia_stars::ap_columns();
    vec![("ap_xp", ap.iter().filter(|k| k.contains("_gspphot")).cloned().collect()),
         ("ap_rvs", ap.iter().filter(|k| k.contains("_gspspec")).cloned().collect()),
         ("xp_summary", vec![]), ("nss_multiplicity", vec![])]
}

/// `probe_schema(archive=ARCHIVE, timeout=300)` with `tap(archive, adql, timeout)` injected (it returns the
/// lower-cased `colnames`; its errors propagate). The queries are the `TOP 0` cone (`query(0., 0., nmax=0)`) and the
/// `TOP 0` parameter probe of each PARAMETERS table, in that order; the first one with missing columns raises
/// `ValueError: Gaia DR4 query missing columns: [<sorted names>]`.
pub fn probe_schema(archive: &str, timeout: f64,
                    tap: &mut dyn FnMut(&str, &str, f64) -> Result<Vec<String>, String>) -> Result<(), String> {
    let mut queries: Vec<(String, Vec<String>)> =
        vec![(query(0.0, 0.0, PyNum::Float(16.0), PyNum::Int(0), RADIUS_DEG), CONE_COLUMNS.iter().map(|s| s.to_string()).collect())];
    for (table, columns) in parameters() {
        let cols: Vec<&str> = columns.iter().map(|s| s.as_str()).collect();
        let mut wanted = vec!["source_id".to_string()];
        wanted.extend(columns.iter().cloned());
        queries.push((parameters_query(table, &cols, None), wanted));
    }
    for (adql, columns) in queries {
        let got = tap(archive, &adql, timeout)?;
        let mut missing: Vec<&String> = columns.iter().filter(|c| !got.contains(c)).collect();
        missing.sort();
        missing.dedup();
        if !missing.is_empty() {
            let items: Vec<String> = missing.iter().map(|m| py_repr_string(m)).collect::<Result<_, _>>()?;
            return Err(format!("ValueError: Gaia DR4 query missing columns: [{}]", items.join(", ")));
        }
    }
    Ok(())
}

/// `str(PurePosixPath(s))`: one leading `/` (exactly two kept as `//`), empty and `.` components dropped, `.`
/// for an empty result.
pub fn posix_path_str(s: &str) -> String {
    let lead = if s.starts_with("//") && !s.starts_with("///") { "//" } else if s.starts_with('/') { "/" } else { "" };
    let body = s.split('/').filter(|p| !p.is_empty() && *p != ".").collect::<Vec<_>>().join("/");
    if lead.is_empty() && body.is_empty() { ".".into() } else { format!("{lead}{body}") }
}

fn py_truthy(v: &PyVal) -> Result<bool, String> {
    Ok(match v {
        PyVal::None => false, PyVal::Bool(b) | PyVal::NpBool(b) => *b, PyVal::Int(i) | PyVal::NpInt64(i) => *i != 0,
        PyVal::Float(f) | PyVal::NpFloat64(f) => *f != 0.0, PyVal::Str(s) => !s.is_empty(),
        PyVal::List(l) | PyVal::Tuple(l) => !l.is_empty(), PyVal::Dict(d) => !d.is_empty(),
        PyVal::Other(_) => return Err("Unsupported: truth value of an opaque object".into()),
    })
}

/// `cache_directory(args)`: `str(Path(args.gaia_cache_dir or '~/.cache/lvmdap/gaia/gaiadr4').expanduser())` with the
/// `HOME` environment value passed as `home` (`os.path.expanduser('~')` → `HOME.rstrip('/') or '/'`). `~user`
/// forms and an unset `HOME` (password-database lookups) are refused; a truthy non-str value raises Path's TypeError.
pub fn cache_directory(gaia_cache_dir: &PyVal, home: Option<&str>) -> Result<String, String> {
    let raw = if py_truthy(gaia_cache_dir)? {
        match gaia_cache_dir {
            PyVal::Str(s) => s.clone(),
            v => return Err(format!("TypeError: argument should be a str or an os.PathLike object where __fspath__ returns a str, not '{}'",
                                    crate::yaml_edit::py_type_name(v)?)),
        }
    } else { "~/.cache/lvmdap/gaia/gaiadr4".into() };
    let norm = posix_path_str(&raw);
    if norm.starts_with('~') {
        let (first, rest) = match norm.split_once('/') { Some((a, b)) => (a, Some(b)), None => (norm.as_str(), None) };
        if first != "~" { return Err("Unsupported: ~user expansion (password database)".into()); }
        let home = home.ok_or_else(|| "Unsupported: HOME unset (password database lookup)".to_string())?;
        let h = home.trim_end_matches('/');
        let h = if h.is_empty() { "/" } else { h };
        if h.starts_with('~') { return Err("RuntimeError: Could not determine home directory.".into()); }
        // pathlib parses the home directory first, then appends the remaining components.
        let hn = posix_path_str(h);
        return Ok(match rest {
            Some(r) if hn.ends_with('/') => format!("{hn}{r}"),
            Some(r) if hn == "." => r.to_string(),
            Some(r) => format!("{hn}/{r}"),
            None => hn,
        });
    }
    Ok(norm)
}

/// SHA-256 digest (FIPS 180-4), lower-case hex as `hashlib.sha256(...).hexdigest()`.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 { msg.push(0); }
    msg.extend_from_slice(&bits.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for t in 0..16 { w[t] = u32::from_be_bytes(block[4 * t..4 * t + 4].try_into().unwrap()); }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16].wrapping_add(s0).wrapping_add(w[t - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[t]).wrapping_add(w[t]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1); d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) { *x = x.wrapping_add(y); }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// `cache_provenance(cat)` for `cat = Path(path)`: `(cat.name, sha256(cat.read_bytes()).hexdigest(), cat.stat().st_size)`.
/// OSError texts follow `read_bytes` (`[Errno n] ...: 'path'` with `str(cat)`).
pub fn cache_provenance(path: &str) -> Result<(String, String, u64), String> {
    let p = posix_path_str(path);
    let name = if p == "." || p == "/" || p == "//" { String::new() } else { p.rsplit('/').next().unwrap().to_string() };
    let bytes = std::fs::read(&p).map_err(|e| {
        let q = py_repr_string(&p).unwrap_or_default();
        match e.raw_os_error() {
            Some(2) => format!("FileNotFoundError: [Errno 2] No such file or directory: {q}"),
            Some(13) => format!("PermissionError: [Errno 13] Permission denied: {q}"),
            Some(21) => format!("IsADirectoryError: [Errno 21] Is a directory: {q}"),
            Some(20) => format!("NotADirectoryError: [Errno 20] Not a directory: {q}"),
            _ => format!("Unsupported: OSError {e}"),
        }
    })?;
    let size = std::fs::metadata(&p).map_err(|e| format!("Unsupported: stat after read failed: {e}"))?.len();
    Ok((name, sha256_hex(&bytes), size))
}

/// NumPy `np.mod` for float64 (npy_divmod remainder).
fn np_mod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 { if (b < 0.0) != (m < 0.0) { m + b } else { m } } else { 0.0f64.copysign(b) }
}

/// `np.rad2deg` (`x * (180.0/NPY_PI)`).
fn rad2deg(x: f64) -> f64 { x * (180.0 / std::f64::consts::PI) }

/// An `nA` BINTABLE column as `np.asarray(col, 'U')` sees it: numpy `S` items (trailing NULs dropped), decoded
/// as ASCII (non-ASCII bytes refused).
fn string_column(header: &crate::pyfits::Header, raw: &[u8], name: &str) -> Result<Option<Vec<String>>, String> {
    use crate::pyfits::Value;
    let int = |k: &str| match header.get(k) { Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v as usize), _ => Err(format!("Unsupported: {k}")) };
    let (row, nrows, nf) = (int("NAXIS1")?, int("NAXIS2")?, int("TFIELDS")?);
    let mut off = 0usize;
    for k in 1..=nf {
        let ttype = match header.get(&format!("TTYPE{k}")) { Some(Value::Str(s)) => s.trim_end().to_string(), _ => format!("col{}", k - 1) };
        let form = match header.get(&format!("TFORM{k}")) { Some(Value::Str(s)) => s.trim().to_string(), _ => return Err("Unsupported: TFORM".into()) };
        let split = form.find(|c: char| c.is_ascii_alphabetic()).ok_or("Unsupported: TFORM")?;
        let repeat: usize = if split == 0 { 1 } else { form[..split].parse().map_err(|_| "Unsupported: TFORM")? };
        let code = form.as_bytes()[split];
        let size = match code { b'L' | b'B' | b'A' => 1, b'I' => 2, b'J' | b'E' => 4, b'K' | b'D' => 8, _ => return Err(format!("Unsupported: TFORM {form}")) };
        if ttype == name {
            if code != b'A' { return Err(format!("Unsupported: column {name} is not a string column")); }
            let mut out = Vec::with_capacity(nrows);
            for r in 0..nrows {
                let cell = raw.get(r * row + off..r * row + off + repeat).ok_or("Unsupported: truncated table")?;
                let end = cell.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
                let cell = &cell[..end];
                if !cell.is_ascii() { return Err("Unsupported: non-ASCII string column".into()); }
                out.push(String::from_utf8(cell.to_vec()).unwrap());
            }
            return Ok(Some(out));
        }
        off += repeat * size;
    }
    Ok(None)
}

/// `int(header.get('EXPOSURE', header.get('EXPNUM')))`.
fn header_int(v: Option<&crate::pyfits::Value>) -> Result<i64, String> {
    use crate::pyfits::Value;
    match v {
        Some(Value::Int(i) | Value::NpInt(i)) => Ok(*i),
        Some(Value::Bool(b)) => Ok(*b as i64),
        Some(Value::Float(f) | Value::NpFloat(f)) => {
            if f.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
            if f.is_infinite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
            if f.abs() >= 9.2e18 { return Err("Unsupported: integer beyond int64".into()); }
            Ok(f.trunc() as i64)
        }
        Some(Value::Str(s)) => {
            let t = s.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r'));
            crate::py_textio::py_int(t)
        }
        None => Err("TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType'".into()),
        Some(Value::Undefined) => Err("Unsupported: int() of an astropy Undefined header value".into()),
    }
}

/// `exposure_geometry(path)`: `(expnum, ra, dec, primary header)`. `expnum = int(EXPOSURE or EXPNUM)` (negative →
/// ValueError); science fibres have finite `ra`/`dec` and, when a `telescope` column exists, `strip().lower() ==
/// 'sci'`. A finite numeric (bool included) `BINRA`/`BINDEC` pair is returned as given; otherwise the direction of the
/// mean of the science-fibre unit vectors (`np.mean(axis=0)`: sequential row sum from the first row, then `/ n`),
/// `ra = rad2deg(arctan2(y, x)) % 360`, `dec = rad2deg(arctan2(z, hypot(x, y)))`.
pub fn exposure_geometry(path: &str) -> Result<(i64, f64, f64, crate::pyfits::Header), String> {
    let hdus = open_fits(path)?;
    let header = hdus[0].0.clone();
    exposure_geometry_hdus(hdus, header)
}

/// `fits.open(path)` as the HDU list (header, raw data), with astropy's own errors for a missing, unreadable,
/// empty or non-FITS file (signature checks of astropy 7.2 `HDUList._readfrom`).
pub fn open_fits(path: &str) -> Result<Vec<(crate::pyfits::Header, Vec<u8>)>, String> {
    use crate::pyfits::read_hdus_raw;
    // fits.open's signature checks (astropy 7.2 HDUList._readfrom): an empty file, then the first 80 bytes
    let raw = crate::gzip_read::read_maybe_gzip(std::path::Path::new(path)).map_err(|e| match e.raw_os_error() {
        // open(path, 'rb') errors as Python words them
        Some(2 | 13 | 20 | 21) => crate::local_runner::os_err(&e, std::path::Path::new(path)),
        _ => format!("Unsupported: FITS read: {e:?}"),
    })?;
    if raw.is_empty() { return Err("OSError: Empty or corrupt FITS file".into()); }
    let card = &raw[..raw.len().min(80)];
    if !(card.len() >= 30 && &card[..29] == b"SIMPLE  =                    " && matches!(card[29], b'T' | b'F')) {
        // re.match(rb"SIMPLE\s*=\s*[T|F]", card); \s is [ \t\n\r\f\v] for bytes
        let ws = |r: &[u8]| -> usize { r.iter().take_while(|c| b" \t\n\r\x0b\x0c".contains(c)).count() };
        let relaxed = card.strip_prefix(b"SIMPLE").map(|r| {
            let r = &r[ws(r)..];
            r.strip_prefix(b"=").map(|r| matches!(r[ws(r)..].first(), Some(b'T' | b'|' | b'F'))).unwrap_or(false)
        }).unwrap_or(false);
        if relaxed { return Err("Unsupported: nonstandard SIMPLE card (astropy VerifyWarning)".into()); }
        return Err("OSError: No SIMPLE card found, this file does not appear to be a valid FITS file. If this is really a FITS file, \
                    try with ignore_missing_simple=True".into());
    }
    drop(raw);
    let hdus = read_hdus_raw(std::path::Path::new(path)).map_err(|e| format!("Unsupported: FITS read: {e:?}"))?;
    if hdus.is_empty() { return Err("Unsupported: no HDU read".into()); }
    Ok(hdus)
}

fn exposure_geometry_hdus(hdus: Vec<(crate::pyfits::Header, Vec<u8>)>, header: crate::pyfits::Header)
                          -> Result<(i64, f64, f64, crate::pyfits::Header), String> {
    use crate::pyfits::{bintable_columns, Column, Value};
    let (sh, sraw) = hdus.iter().skip(1).find(|(h, _)| matches!(h.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case("SLITMAP")))
        .ok_or("Unsupported: no SLITMAP extension")?;
    let cols = bintable_columns(sh, sraw).map_err(|e| format!("Unsupported: SLITMAP columns: {e:?}"))?;
    let f64col = |n: &str| -> Result<Vec<f64>, String> {
        match cols.iter().find(|(c, _)| c == n) { Some((_, Column::F64(v))) => Ok(v.clone()), _ => Err(format!("Unsupported: SLITMAP {n} is not a float64 column")) }
    };
    let ev = header.get("EXPOSURE").or(header.get("EXPNUM"));
    // header.get('EXPNUM') is evaluated first as the default argument; it has no side effects.
    let expnum = header_int(ev)?;
    if expnum < 0 { return Err("ValueError: Missing valid exposure number".into()); }
    let (ra, dec) = (f64col("ra")?, f64col("dec")?);
    let mut science: Vec<bool> = ra.iter().zip(&dec).map(|(a, b)| a.is_finite() && b.is_finite()).collect();
    if let Some(tel) = string_column(sh, sraw, "telescope")? {
        for (s, t) in science.iter_mut().zip(&tel) { *s &= t.trim_matches(crate::py_textio::py_isspace).to_lowercase() == "sci"; }
    }
    if !science.iter().any(|&b| b) { return Err("ValueError: No science SLITMAP positions".into()); }
    let num = |v: Option<&Value>| match v { Some(Value::Int(i) | Value::NpInt(i)) => Some(*i as f64), Some(Value::Bool(b)) => Some(*b as i64 as f64),
                                            Some(Value::Float(f) | Value::NpFloat(f)) => Some(*f), _ => None };
    if let (Some(a), Some(b)) = (num(header.get("BINRA")), num(header.get("BINDEC"))) {
        if a.is_finite() && b.is_finite() { return Ok((expnum, a, b, header)); }
    }
    let (sra, sdec): (Vec<f64>, Vec<f64>) = ra.iter().zip(&dec).zip(&science).filter(|x| *x.1).map(|((a, b), _)| (*a, *b)).unzip();
    let uv = crate::local_candidates::unit_vectors::unit_vectors(&sra, &sdec);
    let mut acc = [uv[0], uv[1], uv[2]];
    for r in 1..sra.len() { for j in 0..3 { acc[j] += uv[3 * r + j]; } }
    let n = sra.len() as f64;
    let (x, y, z) = (acc[0] / n, acc[1] / n, acc[2] / n);
    let ra_c = np_mod(rad2deg(y.atan2(x)), 360.0);
    let dec_c = rad2deg(z.atan2(x.hypot(y)));
    Ok((expnum, ra_c, dec_c, header))
}

/// `gaia_live.HEADER_KEYS` (info key → header keyword), in insertion order.
pub const HEADER_KEYS: [(&str, &str); 12] = [("gaia_status", "GAIASTAT"), ("gaia_incomplete", "GAIAINC"), ("gaia_truncated", "GAIATRNC"),
    ("G_lim_stat", "GLIMSTAT"), ("G_lim_scat", "GLIMSCAT"), ("gaia_seeing", "GAIASEE"), ("gaia_seeing_source", "GAIASEES"),
    ("gaia_archive", "GAIATAP"), ("gaia_release", "GAIAREL"), ("gaia_query_date", "GAIADATE"), ("gaia_catalog_cache", "GAIACAT"),
    ("gaia_catalog_sha256", "GAIACSHA")];

/// `write_header(header, info)`: `header[card] = info[key]` for every `HEADER_KEYS` entry in order, a non-finite
/// Python float (np.float64 included) written as the string `'NaN'`; `None` sets an undefined value. A missing key
/// raises KeyError after the earlier cards were written; astropy's ValueErrors (non-printable strings) propagate.
pub fn write_header(header: &mut crate::pyfits::Header, info: &[(String, PyVal)]) -> Result<(), String> {
    use crate::pyfits::{FitsError, Value};
    for (key, card) in HEADER_KEYS {
        let v = info.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v).ok_or_else(|| format!("KeyError: {}", py_repr_string(key).unwrap()))?;
        let value = match v {
            PyVal::Float(f) | PyVal::NpFloat64(f) if !f.is_finite() => Value::Str("NaN".into()),
            PyVal::Float(f) => Value::Float(*f),
            PyVal::NpFloat64(f) => Value::NpFloat(*f),
            PyVal::Bool(b) | PyVal::NpBool(b) => Value::Bool(*b),
            PyVal::Int(i) => Value::Int(*i),
            PyVal::NpInt64(i) => Value::NpInt(*i),
            PyVal::Str(t) => Value::Str(t.clone()),
            PyVal::None => Value::Undefined,
            _ => return Err("Unsupported: header value of a container or opaque type".into()),
        };
        header.setitem(card, value).map_err(|e| match e {
            FitsError::Value(m) => format!("ValueError: {m}"),
            e => format!("Unsupported: header assignment: {e:?}"),
        })?;
    }
    Ok(())
}

/// An astropy Table column as `normalize` sees it: numeric (`pyfits::Column`), NumPy bytes (`S`, values without
/// trailing NULs) or unicode (`U`); `mask` is `Some` for a MaskedColumn (`np.ma.asarray` keeps its mask array) and
/// `None` for a plain Column (`nomask`).
#[derive(Clone, Debug)]
pub enum GData { Num(crate::pyfits::Column), Bytes(Vec<Vec<u8>>), Text(Vec<String>) }
#[derive(Clone, Debug)]
pub struct GCol { pub name: String, pub data: GData, pub mask: Option<Vec<bool>>,
                  /// `Column.info.description` (the VOTable FIELD DESCRIPTION).
                  pub description: Option<String> }
/// A `normalize` output column: int64 `source_id`, float64 values, bool `has_xp_continuous`, or bytes `S41`/`S16`.
#[derive(Clone, Debug, PartialEq)]
pub enum NCol { I64(Vec<i64>), F64(Vec<f64>), Bool(Vec<bool>), S(Vec<Vec<u8>>, usize) }

impl GCol {
    pub fn len(&self) -> usize { match &self.data { GData::Num(c) => num_len(c), GData::Bytes(v) => v.len(), GData::Text(v) => v.len() } }
    fn masked(&self, k: usize) -> bool { self.mask.as_ref().is_some_and(|m| m[k]) }
}

fn num_len(c: &crate::pyfits::Column) -> usize {
    use crate::pyfits::Column::*;
    match c { Bool(v) => v.len(), U8(v) => v.len(), I16(v) => v.len(), I32(v) => v.len(), I64(v) => v.len(), F32(v) => v.len(), F64(v) => v.len() }
}

fn num_dtype(c: &crate::pyfits::Column) -> &'static str {
    use crate::pyfits::Column::*;
    match c { Bool(_) => "bool", U8(_) => "uint8", I16(_) => "int16", I32(_) => "int32", I64(_) => "int64", F32(_) => "float32", F64(_) => "float64" }
}

/// Python `str(UnicodeDecodeError)` of the strict ASCII decode of `b`, if it fails.
fn ascii_decode_error(b: &[u8]) -> Option<String> {
    let p = b.iter().position(|&c| c >= 0x80)?;
    Some(format!("UnicodeDecodeError: 'ascii' codec can't decode byte 0x{:02x} in position {p}: ordinal not in range(128)", b[p]))
}

/// `np.asarray(np.ma.asarray(col).filled(''), dtype=f'S{width}')` for `flags_gspspec` (41) / `phot_variable_flag` (16).
fn to_bytes_col(c: &GCol, width: usize) -> Result<NCol, String> {
    let n = c.len();
    let cut = |mut b: Vec<u8>| { b.truncate(width); while b.last() == Some(&0) { b.pop(); } b };
    let out = match &c.data {
        GData::Bytes(v) => (0..n).map(|k| if c.masked(k) { vec![] } else { cut(v[k].clone()) }).collect(),
        GData::Text(v) => {
            let mut o = Vec::with_capacity(n);
            for k in 0..n {
                let s = if c.masked(k) { "" } else { v[k].as_str() };
                if let Some(e) = crate::dap_core_params::ascii_encode_error(s) { return Err(e); }
                o.push(cut(s.as_bytes().to_vec()));
            }
            o
        }
        GData::Num(x) => {
            if c.mask.is_some() { return Err(format!("TypeError: Cannot set fill value of string with array of dtype {}", num_dtype(x))); }
            return Err("Unsupported: numeric Gaia flag column cast to bytes".into());
        }
    };
    Ok(NCol::S(out, width))
}

/// `has_xp_continuous`: for `S`/`U` columns `np.isin(np.char.lower(np.asarray(col.filled(''), dtype='U8')), ['true',
/// '1', 't'])` (a bytes value is ASCII-decoded first), otherwise `np.asarray(col.filled(False), dtype=bool)`.
fn has_xp(c: &GCol) -> Result<NCol, String> {
    let n = c.len();
    let hit = |s: &str| { let t: String = s.chars().take(8).collect(); let t = t.trim_end_matches('\0'); t.is_ascii() && matches!(t.to_ascii_lowercase().as_str(), "true" | "1" | "t") };
    Ok(NCol::Bool(match &c.data {
        GData::Bytes(v) => {
            let mut o = Vec::with_capacity(n);
            for k in 0..n {
                if c.masked(k) { o.push(false); continue; }
                if let Some(e) = ascii_decode_error(&v[k]) { return Err(e); }
                o.push(hit(std::str::from_utf8(&v[k]).unwrap()));
            }
            o
        }
        GData::Text(v) => (0..n).map(|k| !c.masked(k) && hit(&v[k])).collect(),
        GData::Num(x) => {
            let f = crate::gaia_stars::values(Some((x, None)), n);
            (0..n).map(|k| !c.masked(k) && f[k] != 0.0).collect()
        }
    }))
}

/// `gaia_live.normalize(rows)` (the `keep_meta` metadata is not part of the column data): column names lowered in
/// order (astropy `rename_columns`: `KeyError: 'Column x already exists'` on the first collision), missing
/// `SOURCE_COLUMNS + AP_COLUMNS` reported sorted, `validate_ids(source_id)`, then each remaining key in
/// `SOURCE_COLUMNS[1:] + AP_COLUMNS` order: bytes `S41`/`S16` for the two flag columns, the boolean
/// `has_xp_continuous`, and `gaia_stars.values` (float64, masked → NaN) for the rest. Numeric values from text
/// columns (Python `float()` parsing) are refused as Unsupported.
/// The column descriptions of `normalize(rows)`, in its column order. `rows.copy()` followed by
/// `np.ma.asarray(col, dtype=float).filled(np.nan)` keeps `info.description` (not the unit or meta), so the
/// `gs.values` columns carry their input description; `source_id`, the byte-string flags and `has_xp_continuous`
/// (plain `np.asarray`) carry none.
pub fn normalize_descriptions(rows: &[GCol]) -> Vec<Option<String>> {
    let ap = crate::gaia_stars::ap_columns();
    crate::gaia_stars::SOURCE_COLUMNS.iter().map(|s| s.to_string()).chain(ap).map(|k| {
        if matches!(k.as_str(), "source_id" | "flags_gspspec" | "phot_variable_flag" | "has_xp_continuous") { return None; }
        rows.iter().find(|c| c.name.to_ascii_lowercase() == k).and_then(|c| c.description.clone())
    }).collect()
}

pub fn normalize(rows: &[GCol]) -> Result<Vec<(String, NCol)>, String> {
    let mut names: Vec<String> = rows.iter().map(|c| c.name.clone()).collect();
    if names.iter().any(|s| !s.is_ascii()) { return Err("Unsupported: non-ASCII Gaia column name".into()); }
    for k in 0..names.len() {
        let new = names[k].to_ascii_lowercase();
        if new == names[k] { continue; }
        if names.contains(&new) { return Err(format!("KeyError: {}", crate::dap_models::py_repr_str(&format!("Column {new} already exists")))); }
        names[k] = new;
    }
    let ap = crate::gaia_stars::ap_columns();
    let keys: Vec<&str> = crate::gaia_stars::SOURCE_COLUMNS.iter().copied().chain(ap.iter().map(|s| s.as_str())).collect();
    let mut missing: Vec<&str> = keys.iter().copied().filter(|k| !names.iter().any(|n| n == k)).collect();
    missing.sort(); missing.dedup();
    if !missing.is_empty() { return Err(format!("ValueError: Gaia query missing columns: {}", missing.join(", "))); }
    let col = |k: &str| &rows[names.iter().position(|n| n == k).unwrap()];
    let sid = col("source_id");
    let bad = "ValueError: Gaia source_id must be an unmasked integer column".to_string();
    let ids: Vec<i64> = match &sid.data {
        GData::Num(c) => {
            use crate::pyfits::Column::*;
            match c { U8(v) => v.iter().map(|&x| x as i64).collect(), I16(v) => v.iter().map(|&x| x as i64).collect(),
                      I32(v) => v.iter().map(|&x| x as i64).collect(), I64(v) => v.clone(), _ => return Err(bad) }
        }
        _ => return Err(bad),
    };
    let mask = sid.mask.clone().unwrap_or_else(|| vec![false; ids.len()]);
    if mask.iter().any(|&m| m) { return Err(bad); }
    let ids = crate::local_candidates::validate_ids::validate_ids(&ids, &mask)
        .ok_or_else(|| "ValueError: Gaia source_id values must be positive and unique".to_string())?;
    let mut out = vec![("source_id".to_string(), NCol::I64(ids))];
    for &k in &keys[1..] {
        let c = col(k);
        let v = match k {
            "flags_gspspec" => to_bytes_col(c, 41)?,
            "phot_variable_flag" => to_bytes_col(c, 16)?,
            "has_xp_continuous" => has_xp(c)?,
            _ => match &c.data {
                GData::Num(x) => NCol::F64(crate::gaia_stars::values(Some((x, c.mask.as_deref())), c.len())),
                _ => return Err(format!("Unsupported: float() of text Gaia column {k}")),
            },
        };
        out.push((k.to_string(), v));
    }
    Ok(out)
}

/// `validate_ids(column)` of a Gaia table column: integer dtype and no masked entry, then positive and unique.
fn validate_gcol(c: &GCol) -> Result<Vec<i64>, String> {
    use crate::pyfits::Column::*;
    let bad = || "ValueError: Gaia source_id must be an unmasked integer column".to_string();
    let ids: Vec<i64> = match &c.data {
        GData::Num(U8(v)) => v.iter().map(|&x| x as i64).collect(),
        GData::Num(I16(v)) => v.iter().map(|&x| x as i64).collect(),
        GData::Num(I32(v)) => v.iter().map(|&x| x as i64).collect(),
        GData::Num(I64(v)) => v.clone(),
        _ => return Err(bad()),
    };
    let mask = c.mask.clone().unwrap_or_else(|| vec![false; ids.len()]);
    if mask.iter().any(|&m| m) { return Err(bad()); }
    crate::local_candidates::validate_ids::validate_ids(&ids, &mask)
        .ok_or_else(|| "ValueError: Gaia source_id values must be positive and unique".to_string())
}

/// `table[name]` of a Gaia table (astropy's KeyError for a missing column).
fn gcol<'a>(t: &'a [GCol], name: &str) -> Result<&'a GCol, String> {
    t.iter().find(|c| c.name == name).ok_or_else(|| format!("KeyError: {}", crate::dap_models::py_repr_str(name)))
}

/// `table[name] = array`: astropy 7.2 replaces an existing column (a plain Column) or appends a new one.
fn set_gcol(t: &mut Vec<GCol>, name: &str, data: GData) {
    let c = GCol { name: name.to_string(), data, mask: None, description: None };
    match t.iter_mut().find(|c| c.name == name) { Some(x) => *x = c, None => t.push(c) }
}

/// `split_catalog(archive, adql, timeout)` with `tap` and `time.sleep` injected (`tap` returns the table with
/// lower-cased names; `retry` gives each call three attempts with 1 s and 2 s pauses):
/// - the cone rows, then every AP column reset (b'' `S41` for flags_gspspec, NaN for the rest) and
///   `has_xp_continuous`/`non_single_star` set to False;
/// - for each batch of 1000 source ids and each PARAMETERS table, the `source_id IN (...)` query: membership
///   tables set their flag to True at the returned rows, and the AP values are copied there (masked: NaN, b'');
/// - a returned id outside the batch raises `KeyError: np.int64(<id>)`;
/// - the result is `normalize(rows)`.
pub fn split_catalog(archive: &str, adql: &str, timeout: f64,
                     tap: &mut dyn FnMut(&str, &str, f64) -> Result<Vec<GCol>, String>,
                     sleep: &mut dyn FnMut(f64)) -> Result<Vec<(String, NCol)>, String> {
    split_catalog_described(archive, adql, timeout, tap, sleep).map(|r| r.0)
}

/// `split_catalog` with the column descriptions of its `normalize` result ([`normalize_descriptions`]).
pub fn split_catalog_described(archive: &str, adql: &str, timeout: f64,
                     tap: &mut dyn FnMut(&str, &str, f64) -> Result<Vec<GCol>, String>,
                     sleep: &mut dyn FnMut(f64)) -> Result<(Vec<(String, NCol)>, Vec<Option<String>>), String> {
    use crate::pyfits::Column;
    let mut rows = retry_with(|| tap(archive, adql, timeout), Some(timeout), &mut *sleep)?;
    let ids = validate_gcol(gcol(&rows, "source_id")?)?;
    let n = ids.len();
    for key in crate::gaia_stars::ap_columns() {
        let data = if key == "flags_gspspec" { GData::Bytes(vec![vec![]; n]) } else { GData::Num(Column::F64(vec![f64::NAN; n])) };
        set_gcol(&mut rows, &key, data);
    }
    set_gcol(&mut rows, "has_xp_continuous", GData::Num(Column::Bool(vec![false; n])));
    set_gcol(&mut rows, "non_single_star", GData::Num(Column::Bool(vec![false; n])));
    let memberships = [("xp_summary", "has_xp_continuous"), ("nss_multiplicity", "non_single_star")];
    let params = parameters();
    for start in (0..n).step_by(1000) {
        let batch = &ids[start..(start + 1000).min(n)];
        let index: std::collections::HashMap<i64, usize> = batch.iter().enumerate().map(|(p, &s)| (s, start + p)).collect();
        for (table, columns) in &params {
            let cols: Vec<&str> = columns.iter().map(|c| c.as_str()).collect();
            let statement = parameters_query(table, &cols, Some(batch));
            let part = retry_with(|| tap(archive, &statement, timeout), Some(timeout), &mut *sleep)?;
            let returned = validate_gcol(gcol(&part, "source_id")?)?;
            let position: Vec<usize> = returned.iter()
                .map(|s| index.get(s).copied().ok_or_else(|| format!("KeyError: np.int64({s})"))).collect::<Result<_, _>>()?;
            if let Some((_, flag)) = memberships.iter().find(|(t, _)| t == table) {
                if let Some(GCol { data: GData::Num(Column::Bool(v)), .. }) = rows.iter_mut().find(|c| c.name == *flag) {
                    for &p in &position { v[p] = true; }
                }
            }
            for key in columns {
                let target = rows.iter().position(|c| c.name == *key).unwrap();
                if key == "flags_gspspec" {
                    let NCol::S(vals, _) = to_bytes_col(gcol(&part, key)?, 41)? else { unreachable!() };
                    if let GData::Bytes(v) = &mut rows[target].data { for (&p, b) in position.iter().zip(vals) { v[p] = b; } }
                } else {
                    let vals = match part.iter().find(|c| c.name == *key) {
                        None => vec![f64::NAN; returned.len()],
                        Some(c) => match &c.data {
                            GData::Num(x) => crate::gaia_stars::values(Some((x, c.mask.as_deref())), c.len()),
                            _ => return Err(format!("Unsupported: float() of text Gaia column {key}")),
                        },
                    };
                    if let GData::Num(Column::F64(v)) = &mut rows[target].data { for (&p, x) in position.iter().zip(vals) { v[p] = x; } }
                }
            }
        }
    }
    Ok((normalize(&rows)?, normalize_descriptions(&rows)))
}

/// `gaia_live.empty_rows()`: `normalize` of a zero-row table with int64 `source_id`, `S41` flag columns and float64
/// for every other `SOURCE_COLUMNS + AP_COLUMNS` key.
pub fn empty_rows() -> Vec<(String, NCol)> {
    use crate::pyfits::Column;
    let ap = crate::gaia_stars::ap_columns();
    let cols: Vec<GCol> = crate::gaia_stars::SOURCE_COLUMNS.iter().map(|s| s.to_string()).chain(ap).map(|k| {
        let data = match k.as_str() { "source_id" => GData::Num(Column::I64(vec![])), "flags_gspspec" | "phot_variable_flag" => GData::Bytes(vec![]), _ => GData::Num(Column::F64(vec![])) };
        GCol { name: k, data, mask: None, description: None }
    }).collect();
    normalize(&cols).expect("empty_rows normalises")
}

/// `gaia_live.FLAGS`.
pub const FLAGS: [&str; 3] = ["gaia_star", "gaia_star_scat", "gaia_fg_dominated"];

/// `status_table(table, name='PT')` = `step3_refine.status_hdu(table, name, extra_signed=FLAGS)`.
#[cfg(feature = "openblas64")]
pub fn status_table(cols: &[(String, crate::fits_table::OutCol)], name: &str) -> Result<(crate::pyfits::Header, Vec<u8>), String> {
    crate::step3_refine::status_hdu(cols, name, &FLAGS)
}

thread_local! {
    /// `socket.getdefaulttimeout()` as seen by the Rust TAP client (`None` = blocking, Python's default).
    static DEFAULT_TIMEOUT: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}
/// `socket.getdefaulttimeout()`.
pub fn default_timeout() -> Option<f64> { DEFAULT_TIMEOUT.with(|c| c.get()) }
/// `socket.setdefaulttimeout(t)`.
pub fn set_default_timeout(t: Option<f64>) { DEFAULT_TIMEOUT.with(|c| c.set(t)) }

/// `retry(func, timeout=300)` with the sleep injected: the default socket timeout is set to `timeout` for the
/// duration (restored afterwards, also on failure); up to three attempts, sleeping `2 ** attempt` seconds (1, 2)
/// after the first two failures; the third failure is returned.
pub fn retry_with<T, E>(mut func: impl FnMut() -> Result<T, E>, timeout: Option<f64>, mut sleep: impl FnMut(f64)) -> Result<T, E> {
    let previous = default_timeout();
    set_default_timeout(timeout);
    let mut out = None;
    for attempt in 0..3 {
        match func() {
            Ok(v) => { out = Some(Ok(v)); break; }
            Err(e) => {
                if attempt == 2 { out = Some(Err(e)); break; }
                sleep(2f64.powi(attempt));
            }
        }
    }
    set_default_timeout(previous);
    out.unwrap()
}

/// `retry(func, timeout)` with `time.sleep`.
pub fn retry<T, E>(func: impl FnMut() -> Result<T, E>, timeout: Option<f64>) -> Result<T, E> {
    retry_with(func, timeout, |s| std::thread::sleep(std::time::Duration::from_secs_f64(s)))
}

/// `uuid4().hex`: 32 lowercase hex digits of a random version-4 UUID.
fn uuid4_hex() -> String {
    let mut b = [0u8; 16];
    use std::io::Read;
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).expect("urandom");
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// `atomic_write(path, write)`: `write` receives `path.with_name(f'.{uuid4().hex}.{path.name}')`, which then
/// replaces `path` (`os.replace`); the temporary file is unlinked if it still exists (write or replace failure),
/// and the error is propagated.
pub fn atomic_write<E: From<std::io::Error>>(path: &std::path::Path, write: impl FnOnce(&std::path::Path) -> Result<(), E>) -> Result<(), E> {
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = path.with_file_name(format!(".{}.{name}", uuid4_hex()));
    let r = write(&tmp).and_then(|_| std::fs::rename(&tmp, path).map_err(E::from));
    if tmp.exists() { std::fs::remove_file(&tmp)?; }
    r
}

/// `gaia_live.CACHE_KEYS`.
pub const CACHE_KEYS: [&str; 6] = ["QUERY", "DATE", "ARCHIVE", "GAIAREL", "CODEVER", "CACHEID"];

/// A normalised catalogue with the table meta kept (`normalize(rows, keep_meta=True)`).
#[derive(Clone, Debug)]
pub struct Rows { pub cols: Vec<(String, NCol)>, pub meta: Vec<(PyVal, PyVal)> }

impl Rows {
    pub fn len(&self) -> usize {
        match self.cols.first().map(|c| &c.1) { Some(NCol::I64(v)) => v.len(), Some(NCol::F64(v)) => v.len(), Some(NCol::Bool(v)) => v.len(), Some(NCol::S(v, _)) => v.len(), None => 0 }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    fn f64col(&self, k: &str) -> Vec<f64> {
        match self.cols.iter().find(|c| c.0 == k).map(|c| &c.1) { Some(NCol::F64(v)) => v.clone(), _ => vec![] }
    }
    /// `rows[idx]` (meta kept).
    fn take(&self, idx: &[usize]) -> Rows {
        let cols = self.cols.iter().map(|(k, c)| (k.clone(), match c {
            NCol::I64(v) => NCol::I64(idx.iter().map(|&i| v[i]).collect()),
            NCol::F64(v) => NCol::F64(idx.iter().map(|&i| v[i]).collect()),
            NCol::Bool(v) => NCol::Bool(idx.iter().map(|&i| v[i]).collect()),
            NCol::S(v, w) => NCol::S(idx.iter().map(|&i| v[i].clone()).collect(), *w),
        })).collect();
        Rows { cols, meta: self.meta.clone() }
    }
}

/// `Path(p).is_file()` (stat follows links; any stat error is False).
fn is_file(p: &str) -> bool { std::fs::metadata(p).map(|m| m.is_file()).unwrap_or(false) }

/// `gaia_live.CENTER_TOLERANCE_ARCSEC` (Python 2c1ccd2): a cached cone whose centre is this close is reused.
pub const CENTER_TOLERANCE_ARCSEC: f64 = 5.0;

/// Matches of `CIRCLE = re.compile(r"CIRCLE\('ICRS',([-+.\d]+),([-+.\d]+),([-+.\d]+)\)")` in `s`, left to right and
/// non-overlapping as `re.finditer`: (start, end, [ra, dec, radius]).
fn circle_matches(s: &str) -> Vec<(usize, usize, [&str; 3])> {
    const HEAD: &str = "CIRCLE('ICRS',";
    let b = s.as_bytes();
    let tok = |i: usize| -> usize { let mut j = i; while j < b.len() && (b[j].is_ascii_digit() || b[j] == b'-' || b[j] == b'+' || b[j] == b'.') { j += 1; } j };
    let (mut out, mut i) = (Vec::new(), 0usize);
    while let Some(k) = s[i..].find(HEAD) {
        let start = i + k;
        let mut j = start + HEAD.len();
        let mut groups = [""; 3];
        let mut ok = true;
        for (g, sep) in [(0usize, b','), (1, b','), (2, b')')] {
            let e = tok(j);
            if e == j || e >= b.len() || b[e] != sep { ok = false; break; }
            groups[g] = &s[j..e];
            j = e + 1;
        }
        if ok { out.push((start, j, groups)); i = j; } else { i = start + 1; }
    }
    out
}

/// `CIRCLE.sub('', s)`.
fn circle_removed(s: &str) -> String {
    let (mut out, mut last) = (String::new(), 0usize);
    for (a, e, _) in circle_matches(s) { out.push_str(&s[last..a]); last = e; }
    out.push_str(&s[last..]);
    out
}

/// `same_query(stored, adql, tolerance=0.0)` (Python 2c1ccd2): identical statements, or the same statement apart from
/// a cone centre within `tolerance` arcsec (radius strings equal; `|u_old - u_new| <= chord(tolerance / 3600)`).
/// `float(token)` for the regex groups (`[-+.\d]+`): Python's ValueError text when it cannot be parsed.
fn py_float_token(t: &str) -> Result<f64, String> {
    // The token alphabet has no letters, so Rust's parser and Python's float() accept the same strings.
    t.parse::<f64>().map_err(|_| format!("ValueError: could not convert string to float: '{t}'"))
}

pub fn same_query(stored: Option<&str>, adql: &str, tolerance: f64) -> Result<bool, String> {
    if stored == Some(adql) { return Ok(true); }
    let st = stored.unwrap_or("");
    let (old, new) = (circle_matches(st).into_iter().next(), circle_matches(adql).into_iter().next());
    if tolerance <= 0.0 { return Ok(false); }
    let (Some(old), Some(new)) = (old, new) else { return Ok(false) };
    if old.2[2] != new.2[2] { return Ok(false); }
    if circle_removed(st) != circle_removed(adql) { return Ok(false); }
    // (gs.unit_vectors([float(m[1])], [float(m[2])]) for m in (old, new)), old first
    let (oa, od) = (py_float_token(old.2[0])?, py_float_token(old.2[1])?);
    let a = crate::local_candidates::unit_vectors::unit_vectors(&[oa], &[od]);
    let (na, nd) = (py_float_token(new.2[0])?, py_float_token(new.2[1])?);
    let b = crate::local_candidates::unit_vectors::unit_vectors(&[na], &[nd]);
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    Ok((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() <= crate::gaia_stars::chord1(tolerance / 3600.0))
}

/// `cached(cat, adql, tolerance=0.0)`: `None` unless `cat` is a file whose ECSV meta has a `QUERY` that `same_query`
/// accepts, `GAIAREL == RELEASE` and every `CACHE_KEYS` value truthy; then `normalize(rows, keep_meta=True)`.
/// Errors carry the Python class name.
pub fn cached(cat: &str, adql: &str, tolerance: f64) -> Result<Option<Rows>, String> {
    if !is_file(cat) { return Ok(None); }
    let t = crate::astropy_ecsv::read_ecsv(cat)?;
    let get = |k: &str| t.meta.iter().find(|(kk, _)| matches!(kk, PyVal::Str(s) if s == k)).map(|(_, v)| v);
    let is_str = |k: &str, want: &str| matches!(get(k), Some(PyVal::Str(s)) if s == want);
    let stored = match get("QUERY") { Some(PyVal::Str(s)) => Some(s.as_str()), _ => None };
    if !same_query(stored, adql, tolerance)? || !is_str("GAIAREL", RELEASE) || CACHE_KEYS.iter().any(|k| !get(k).is_some_and(|v| py_truthy(v).unwrap_or(true))) {
        return Ok(None);
    }
    use crate::astropy_ecsv::EData;
    use crate::pyfits::Column;
    let cols: Vec<GCol> = t.cols.iter().map(|c| GCol {
        name: c.name.clone(),
        data: match &c.data {
            EData::Bool(v) => GData::Num(Column::Bool(v.clone())),
            EData::I64(v) => GData::Num(Column::I64(v.clone())),
            EData::F64(v) => GData::Num(Column::F64(v.clone())),
            EData::F32(v) => GData::Num(Column::F32(v.clone())),
            EData::Str(v) => GData::Text(v.clone()),
        },
        mask: c.mask.clone(),
        description: None,
    }).collect();
    Ok(Some(Rows { cols: normalize(&cols)?, meta: t.meta }))
}

/// Python exception class of an error string, and `str(exc)` (a KeyError shows its key's repr).
fn exc_parts(e: &str) -> (&str, &str) {
    match e.split_once(": ") { Some((t, m)) if !t.contains(' ') => (t, m), _ => ("", e) }
}

/// `except (OSError, KeyError, ValueError)` of `cache_hit`.
fn caught_by_cache_hit(class: &str) -> bool {
    matches!(class, "OSError" | "FileNotFoundError" | "PermissionError" | "IsADirectoryError" | "NotADirectoryError"
        | "KeyError" | "ValueError" | "InconsistentTableError")
}

/// The `re.fullmatch(rf'.+_g([^_]+)_r([^_]+)_n(\d+)_{RELEASE}_gaia', stem)` groups.
fn cache_stem_groups(stem: &str) -> Result<Option<(String, String, String)>, String> {
    let rest = match stem.strip_suffix(&format!("_{RELEASE}_gaia")) { Some(r) => r, None => return Ok(None) };
    let parts: Vec<&str> = rest.rsplitn(4, '_').collect();
    if parts.len() != 4 { return Ok(None); }
    let (n, r, g, x) = (parts[0], parts[1], parts[2], parts[3]);
    let (Some(n), Some(r), Some(g)) = (n.strip_prefix('n'), r.strip_prefix('r'), g.strip_prefix('g')) else { return Ok(None) };
    if x.is_empty() || x.contains('\n') || r.is_empty() || g.is_empty() || n.is_empty() { return Ok(None); }
    if n.chars().any(|c| !c.is_ascii_digit()) {
        if n.chars().all(|c| c.is_numeric()) { return Err("Unsupported: non-ASCII digits in Gaia cache name".into()); }
        return Ok(None);
    }
    Ok(Some((g.to_string(), r.to_string(), n.to_string())))
}

/// `sorted(directory.glob(f'{expnum:08d}_g*_r*_n*_{RELEASE}_gaia.ecsv'))` as names.
fn cache_glob(directory: &str, expnum: i64) -> Vec<String> {
    let pre = format!("{}_g", if expnum < 0 { format!("-{:07}", -expnum) } else { format!("{expnum:08}") });
    let suf = format!("_{RELEASE}_gaia.ecsv");
    let mut out: Vec<String> = match std::fs::read_dir(if directory.is_empty() { "." } else { directory }) {
        Ok(rd) => rd.filter_map(|e| e.ok()).filter_map(|e| e.file_name().into_string().ok()).filter(|name| {
            if name.len() < pre.len() + suf.len() || !name.starts_with(&pre) || !name.ends_with(&suf) { return false; }
            let mid = &name[pre.len()..name.len() - suf.len()];
            match mid.find("_r") { Some(i) => mid[i + 2..].contains("_n"), None => false }
        }).collect(),
        Err(_) => vec![],
    };
    out.sort();
    out
}

/// `cache_hit(directory, expnum, ra, dec, gmax, radius, nmax)` -> (`(rows, str(cat))` or None, warning messages).
/// Candidates: the exact cache path, then larger-magnitude/larger-radius caches of the same exposure (sorted), each
/// checked by `cached` with its own query and `CENTER_TOLERANCE_ARCSEC`; invalid caches (OSError, KeyError, ValueError) are skipped with
/// `Ignoring invalid Gaia cache: {exc}`. A larger cache that hit its TOP cap is only used when `gmax` does not
/// exceed its faintest magnitude; its rows are cut to `mags < gmax`, `|u - u0| <= chord(radius)`, `[:nmax]`.
pub fn cache_hit(directory: &str, expnum: i64, ra: f64, dec: f64, gmax: f64, radius: f64, nmax: i64)
                 -> Result<(Option<(Rows, String)>, Vec<String>), String> {
    let exact = cache_paths(directory, expnum, gmax, radius, nmax);
    let mut candidates: Vec<(String, f64, f64, i64)> = vec![(exact.clone(), gmax, radius, nmax)];
    let base = posix_path_str(directory);
    let join = |name: &str| if base == "." { name.to_string() } else if base.ends_with('/') { format!("{base}{name}") } else { format!("{base}/{name}") };
    for name in cache_glob(directory, expnum) {
        let cat = join(&name);
        let stem = &name[..name.len() - ".ecsv".len()];
        let Some((g, r, n)) = cache_stem_groups(stem)? else { continue };
        if cat == exact { continue; }
        let (Ok(lg), Ok(lr)) = (crate::astropy_ecsv::py_float(&g), crate::astropy_ecsv::py_float(&r)) else { continue };
        let cap: i64 = n.parse().map_err(|_| "Unsupported: Gaia cache row cap beyond i64".to_string())?;
        if lg >= gmax && lr >= radius { candidates.push((cat, lg, lr, cap)); }
    }
    let mut warns = Vec::new();
    for (cat, ug, ur, cap) in candidates {
        let hit = match cached(&cat, &query(ra, dec, PyNum::Float(ug), PyNum::Int(cap), ur), CENTER_TOLERANCE_ARCSEC) {
            Ok(h) => h,
            Err(e) => {
                let (class, msg) = exc_parts(&e);
                if caught_by_cache_hit(class) { warns.push(format!("Ignoring invalid Gaia cache: {msg}")); continue; }
                return Err(e);
            }
        };
        let Some(mut rows) = hit else { continue };
        if cat != exact {
            let mags = rows.f64col("phot_g_mean_mag");
            if rows.len() as i64 >= cap {
                if mags.is_empty() { return Err("ValueError: zero-size array to reduction operation maximum which has no identity".into()); }
                let mx = mags.iter().fold(mags[0], |m, &x| if m.is_nan() || x.is_nan() { f64::NAN } else if x > m { x } else { m });
                if gmax > mx { continue; }
            }
            let (ras, decs) = (rows.f64col("ra"), rows.f64col("dec"));
            let u0 = crate::gaia_stars::unit_vector(ra, dec);
            let lim = crate::gaia_stars::chord1(radius);
            let keep: Vec<usize> = (0..rows.len()).filter(|&i| {
                let u = crate::gaia_stars::unit_vector(ras[i], decs[i]);
                let (d0, d1, d2) = (u[0] - u0[0], u[1] - u0[1], u[2] - u0[2]);
                mags[i] < gmax && ((d0 * d0 + d1 * d1) + d2 * d2).sqrt() <= lim
            }).collect();
            let keep: Vec<usize> = if nmax >= 0 { keep.into_iter().take(nmax as usize).collect() } else {
                let k = keep.len().saturating_sub((-nmax) as usize); keep.into_iter().take(k).collect()
            };
            rows = rows.take(&keep);
        }
        return Ok((Some((rows, cat)), warns));
    }
    Ok((None, warns))
}

/// The `args` fields `acquire` reads (already `float()`/`int()`/`bool` as Python evaluates them).
#[derive(Clone, Debug)]
pub struct AcquireArgs { pub gaia_star_gmax: f64, pub gaia_star_nmax: i64, pub gaia_radius: f64, pub gaia_refresh: bool,
                         pub gaia_offline: bool, pub gaia_cache_dir: PyVal, pub gaia_tap_url: String, pub gaia_timeout: f64 }

extern "C" { fn flock(fd: i32, op: i32) -> i32; }

/// `acquire(args, expnum, ra, dec, code_version)` -> (rows, status, provenance `(name, sha256, size)`, warnings).
/// Checks, the cache directory, the lock (`LOCK_SH` on an existing lock file in offline mode, otherwise
/// `mkdir(parents=True)` and `LOCK_EX` on `{expnum:08d}.lock` opened for append) and `acquire_locked`: a cache hit
/// returns `'cache'`; offline without a hit raises RuntimeError; otherwise the archive is queried with the live
/// services of [`with_live_io`] (feature `tap`; without it the query is refused as Unsupported after the
/// reference's own checks).
pub fn acquire(args: &AcquireArgs, expnum: i64, ra: f64, dec: f64, home: Option<&str>, code_version: &str)
               -> Result<(Rows, String, (String, String, u64), Vec<String>), String> {
    #[cfg(feature = "tap")]
    { with_live_io(code_version, |io| acquire_with(args, expnum, ra, dec, home, Some(io))) }
    #[cfg(not(feature = "tap"))]
    { let _ = code_version; acquire_with(args, expnum, ra, dec, home, None) }
}

/// `datetime.now(timezone.utc).isoformat()` (microseconds omitted when zero).
pub fn utc_now_isoformat() -> String {
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let (secs, micros) = (d.as_secs() as i64, d.subsec_micros());
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // civil_from_days (Howard Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let (h, m, sec) = (rem / 3600, rem % 3600 / 60, rem % 60);
    let frac = if micros == 0 { String::new() } else { format!(".{micros:06}") };
    format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{sec:02}{frac}+00:00")
}

/// The live services of `acquire_locked`: `gaia_tap::tap`, `time.sleep`, a monotonic `perf_counter`,
/// `datetime.now(timezone.utc).isoformat()` and `uuid4().hex`.
#[cfg(feature = "tap")]
pub fn with_live_io<R>(code_version: &str, f: impl FnOnce(&mut QueryIo) -> R) -> R {
    let t0 = std::time::Instant::now();
    let mut tap = |a: &str, q: &str, t: f64| crate::gaia_tap::tap(a, q, t);
    let mut sleep = |s: f64| std::thread::sleep(std::time::Duration::from_secs_f64(s.max(0.0)));
    let mut pc = move || t0.elapsed().as_secs_f64();
    let mut now = utc_now_isoformat;
    let mut uuid = uuid4_hex;
    let mut io = QueryIo { tap: &mut tap, sleep: &mut sleep, perf_counter: &mut pc, now_iso: &mut now, uuid_hex: &mut uuid,
                           code_version: code_version.to_string() };
    f(&mut io)
}

/// The run-time services of the archive query in `acquire_locked`: `tap` and `time.sleep` (through
/// `split_catalog`), `perf_counter`, `datetime.now(timezone.utc).isoformat()`, `uuid4().hex` (CACHEID) and the
/// code version string.
pub struct QueryIo<'a> {
    pub tap: &'a mut dyn FnMut(&str, &str, f64) -> Result<Vec<GCol>, String>,
    pub sleep: &'a mut dyn FnMut(f64),
    pub perf_counter: &'a mut dyn FnMut() -> f64,
    pub now_iso: &'a mut dyn FnMut() -> String,
    pub uuid_hex: &'a mut dyn FnMut() -> String,
    pub code_version: String,
}

/// `acquire(args, expnum, ra, dec, code_version)` with the query services injected (`None`: the query is refused,
/// as `acquire`). The query path prints `# Gaia TAP {archive}: query {seconds:.2f} s`.
pub fn acquire_with(args: &AcquireArgs, expnum: i64, ra: f64, dec: f64, home: Option<&str>, mut io: Option<&mut QueryIo>)
                    -> Result<(Rows, String, (String, String, u64), Vec<String>), String> {
    use std::os::unix::io::AsRawFd;
    let (gmax, nmax) = (args.gaia_star_gmax, args.gaia_star_nmax);
    let radius: f64 = format!("{:.10}", args.gaia_radius).parse().unwrap_or(args.gaia_radius);
    if !gmax.is_finite() || !(0.0 < radius && radius < 180.0) || nmax < 1 {
        return Err("ValueError: Invalid Gaia magnitude, radius or row limit".into());
    }
    if args.gaia_refresh && args.gaia_offline { return Err("ValueError: gaia_refresh and gaia_offline are mutually exclusive".into()); }
    let directory = cache_directory(&args.gaia_cache_dir, home)?;
    let base = posix_path_str(&directory);
    let lock_path = if base.ends_with('/') { format!("{base}{}", format_args!("{:08}.lock", expnum)) } else { format!("{base}/{:08}.lock", expnum) };
    let lock_path = if expnum < 0 { lock_path.replace(&format!("{expnum:08}"), &format!("-{:07}", -expnum)) } else { lock_path };
    let mut run = || acquire_locked(args, &directory, expnum, ra, dec, gmax, radius, nmax, io.as_deref_mut());
    if args.gaia_offline {
        if !is_file(&lock_path) { return run(); }
        let f = std::fs::File::open(&lock_path).map_err(|e| format!("Unsupported: lock open failed: {e}"))?;
        if unsafe { flock(f.as_raw_fd(), 1) } != 0 { return Err("Unsupported: flock failed".into()); }
        return run();
    }
    std::fs::create_dir_all(&base).map_err(|e| format!("Unsupported: mkdir failed: {e}"))?;
    let f = std::fs::OpenOptions::new().append(true).create(true).open(&lock_path).map_err(|e| format!("Unsupported: lock open failed: {e}"))?;
    if unsafe { flock(f.as_raw_fd(), 2) } != 0 { return Err("Unsupported: flock failed".into()); }
    run()
}

#[allow(clippy::too_many_arguments)]
fn acquire_locked(args: &AcquireArgs, directory: &str, expnum: i64, ra: f64, dec: f64, gmax: f64, radius: f64, nmax: i64,
                  io: Option<&mut QueryIo>) -> Result<(Rows, String, (String, String, u64), Vec<String>), String> {
    let mut warns = Vec::new();
    if !args.gaia_refresh {
        let (hit, w) = cache_hit(directory, expnum, ra, dec, gmax, radius, nmax)?;
        warns = w;
        if let Some((rows, cat)) = hit {
            let prov = cache_provenance(&cat)?;
            return Ok((rows, "cache".into(), prov, warns));
        }
    }
    if args.gaia_offline { return Err("RuntimeError: No matching Gaia cache in offline mode".into()); }
    let cat = cache_paths(directory, expnum, gmax, radius, nmax);
    let adql = query(ra, dec, PyNum::Float(gmax), PyNum::Int(nmax), radius);
    let archive = args.gaia_tap_url.clone();
    let timeout = args.gaia_timeout;
    if !timeout.is_finite() || timeout <= 0.0 { return Err("ValueError: gaia_timeout must be positive and finite".into()); }
    let Some(io) = io else {
        return Err("Unsupported: Gaia DR4 TAP query (split_catalog over HTTPS with VOTable parsing) is not ported".into());
    };
    let start = (io.perf_counter)();
    let (cols, descriptions) = split_catalog_described(&archive, &adql, timeout, &mut *io.tap, &mut *io.sleep)?;
    let query_s = (io.perf_counter)() - start;
    let meta_s: Vec<(String, String)> = vec![("QUERY".into(), adql), ("DATE".into(), (io.now_iso)()), ("ARCHIVE".into(), archive.clone()),
        ("GAIAREL".into(), RELEASE.into()), ("CODEVER".into(), io.code_version.clone()), ("CACHEID".into(), (io.uuid_hex)())];
    let ecols: Vec<(String, crate::astropy_ecsv_write::EcsvCol)> = cols.iter().map(|(k, c)| {
        use crate::astropy_ecsv_write::EcsvCol as E;
        Ok((k.clone(), match c {
            NCol::I64(v) => E::I64(v.clone()), NCol::F64(v) => E::F64(v.clone()), NCol::Bool(v) => E::Bool(v.clone()),
            NCol::S(v, _) => E::Str(v.iter().map(|b| String::from_utf8(b.clone()).ok().filter(|t| t.is_ascii())
                .ok_or_else(|| "Unsupported: non-ASCII bytes in a Gaia string column".to_string())).collect::<Result<_, _>>()?),
        }))
    }).collect::<Result<_, String>>()?;
    let text = crate::astropy_ecsv_write::ecsv_text_meta_described(&ecols, ' ', &meta_s, &descriptions)?;
    #[derive(Debug)]
    struct WErr(String);
    impl From<std::io::Error> for WErr { fn from(e: std::io::Error) -> Self { WErr(format!("OSError: {e}")) } }
    atomic_write(std::path::Path::new(&cat), |tmp| std::fs::write(tmp, text.as_bytes()).map_err(WErr::from)).map_err(|e| e.0)?;
    println!("# Gaia TAP {archive}: query {} s", crate::npcompat::py_format_f(query_s, 2));
    let prov = cache_provenance(&cat)?;
    let meta = meta_s.into_iter().map(|(k, v)| (PyVal::Str(k), PyVal::Str(v))).collect();
    Ok((Rows { cols, meta }, "query".into(), prov, warns))
}

// ---------------------------------------------------------------- annotate

/// An `info` value of `annotate` (the Python types it holds).
#[derive(Clone, Debug, PartialEq)]
pub enum InfoVal { Str(String), Bool(bool), Int(i64), Float(f64) }

/// The `args` attributes `annotate` reads besides the `acquire` ones.
pub struct AnnotateArgs<'a> {
    pub gaia: &'a AcquireArgs,
    pub lvm_file: String,
    /// `args.gaia_footprint` (None and '' are falsy).
    pub gaia_footprint: Option<String>,
    pub gaia_star_seeing_arcsec: f64,
    pub gaia_frac_dominated: f64,
}

/// `annotate(...)` result: `flags` (`gaia_star`, `gaia_star_scat`, `gaia_fg_dominated` as int8, then `gaia_frac`),
/// the two HDUs (`GAIA_STARS`, `GAIA_FIBER`), `info` in dict order, and the `warnings.warn` messages.
pub struct Annotation {
    pub flags_i8: Vec<(String, Vec<i8>)>,
    pub gaia_frac: Vec<f64>,
    pub hdus: Vec<(crate::pyfits::Header, Vec<u8>)>,
    pub info: Vec<(String, InfoVal)>,
    pub warnings: Vec<String>,
}

fn info_set(info: &mut Vec<(String, InfoVal)>, k: &str, v: InfoVal) {
    match info.iter_mut().find(|(n, _)| n == k) { Some(e) => e.1 = v, None => info.push((k.to_string(), v)) }
}

/// `str.encode('ascii', 'backslashreplace').decode('ascii')`.
fn ascii_backslashreplace(s: &str) -> String {
    let mut o = String::new();
    for c in s.chars() {
        let u = c as u32;
        if u < 128 { o.push(c) } else if u < 0x100 { o.push_str(&format!("\\x{u:02x}")) }
        else if u < 0x10000 { o.push_str(&format!("\\u{u:04x}")) } else { o.push_str(&format!("\\U{u:08x}")) }
    }
    o
}

/// `np.asarray(col)` of a normalised Gaia column as a `match` table column.
fn ncol_mcol(c: &NCol) -> crate::gaia_stars::MCol {
    use crate::gaia_stars::MCol;
    match c { NCol::I64(v) => MCol::I64(v.clone()), NCol::F64(v) => MCol::F64(v.clone()), NCol::Bool(v) => MCol::Bool(v.clone()),
              NCol::S(v, w) => MCol::S(v.clone(), *w) }
}

/// A `match` table column as written by `fits.BinTableHDU`.
fn mcol_out(c: &crate::gaia_stars::MCol) -> crate::fits_table::OutCol {
    use crate::fits_table::OutCol;
    use crate::gaia_stars::MCol;
    match c { MCol::I64(v) => OutCol::I64(v.clone(), None), MCol::F64(v) => OutCol::F64(v.clone(), None),
              MCol::Bool(v) => OutCol::Bool(v.clone(), None), MCol::S(v, w) => OutCol::Bytes(v.clone(), *w),
              MCol::U(v, w) => OutCol::TextW(v.clone(), *w) }
}

/// `gs.values(rows, name)` of a normalised table (absent → NaN).
fn rows_values(rows: &Rows, name: &str) -> Result<Vec<f64>, String> {
    let n = rows.len();
    Ok(match rows.cols.iter().find(|(k, _)| k == name).map(|(_, c)| c) {
        None => vec![f64::NAN; n],
        Some(NCol::F64(v)) => v.clone(),
        Some(NCol::I64(v)) => v.iter().map(|&x| x as f64).collect(),
        Some(NCol::Bool(v)) => v.iter().map(|&x| x as i64 as f64).collect(),
        Some(NCol::S(..)) => return Err(format!("Unsupported: gs.values of bytes column {name}")),
    })
}

/// `gaia_live.annotate(args, pt, wave, flux, error, bad, flux_scaling, code_version, stellar=, rsp_file=)`.
/// `pt` holds at least `id`, `fiberid`, `ra`, `dec`; `flux`, `error`, `bad` and `stellar` are (len(pt), len(wave))
/// in C order. `etc` is the package `etc` directory (`gaia_photometry.passbands`/`extinction_curve`). The
/// `acquire` services come in `io` (None: a needed archive query is refused) and `perf_counter` times the run.
/// The `# Gaia ...` lines are printed. Err is a refusal or an exception of the failure path itself.
#[allow(clippy::too_many_arguments)]
pub fn annotate(args: &AnnotateArgs, pt: &[(String, crate::gaia_stars::MCol)], wave: &[f64], flux: &[f64], error: &[f64], bad: &[bool],
                flux_scaling: f64, code_version: &str, stellar: Option<&[f64]>, rsp_file: &str, etc: &std::path::Path,
                home: Option<&str>, io: Option<&mut QueryIo>, perf_counter: &mut dyn FnMut() -> f64) -> Result<Annotation, String> {
    annotate_typed(args, pt, wave, flux, error, bad, flux_scaling, code_version, stellar, None, rsp_file, etc, home, io, perf_counter)
}

/// `annotate` with the stellar model given as float32 (`stellar32`, as `output_model[1]` is in `_run_dap_yaml`):
/// `stellar[:, band] * scale` is then a float32 product (NEP 50) and its continuum and line-free mean are float32.
#[allow(clippy::too_many_arguments)]
pub fn annotate_typed(args: &AnnotateArgs, pt: &[(String, crate::gaia_stars::MCol)], wave: &[f64], flux: &[f64], error: &[f64], bad: &[bool],
                flux_scaling: f64, code_version: &str, stellar: Option<&[f64]>, stellar32: Option<&[f32]>, rsp_file: &str, etc: &std::path::Path,
                home: Option<&str>, mut io: Option<&mut QueryIo>, perf_counter: &mut dyn FnMut() -> f64) -> Result<Annotation, String> {
    use crate::gaia_stars::{match_stars, MCol};
    let start = perf_counter();
    let mut info: Vec<(String, InfoVal)> = vec![
        ("gaia_status".into(), InfoVal::Str("failed".into())), ("gaia_error".into(), InfoVal::Str(String::new())),
        ("gaia_incomplete".into(), InfoVal::Bool(false)), ("gaia_truncated".into(), InfoVal::Bool(false)),
        ("G_lim_stat".into(), InfoVal::Float(f64::NAN)), ("G_lim_scat".into(), InfoVal::Float(f64::NAN)),
        ("gaia_seeing".into(), InfoVal::Float(f64::NAN)), ("gaia_seeing_source".into(), InfoVal::Str(String::new())),
        ("gaia_archive".into(), InfoVal::Str(String::new())), ("gaia_release".into(), InfoVal::Str(RELEASE.into())),
        ("gaia_query_date".into(), InfoVal::Str(String::new())), ("gaia_query".into(), InfoVal::Str(String::new())),
        ("gaia_catalog_cache".into(), InfoVal::Str(String::new())), ("gaia_catalog_sha256".into(), InfoVal::Str(String::new())),
        ("gaia_n_stars".into(), InfoVal::Int(0)), ("gaia_spec_nonzero_flags".into(), InfoVal::Int(0))];
    let npt = pt.first().map_or(0, |c| c.1.len());
    let nw = wave.len();
    let mut continuum = vec![f64::NAN; npt];
    let mut warnings = Vec::new();
    let refused = |e: &str| e.starts_with("Unsupported");
    let res = (|| -> Result<(Vec<(String, MCol)>, Vec<(String, MCol)>), String> {
        let g = args.gaia;
        if g.gaia_refresh && g.gaia_offline { return Err("ValueError: gaia_refresh and gaia_offline are mutually exclusive".into()); }
        let footprint = args.gaia_footprint.as_deref().filter(|f| !f.is_empty());
        let (expnum, ra, dec, header) = exposure_geometry(footprint.unwrap_or(&args.lvm_file))?;
        if footprint.is_some() {
            let hdus = open_fits(&args.lvm_file)?;
            let h = &hdus[0].0;
            let ev = h.get("EXPOSURE").or(h.get("EXPNUM"));
            let differs = match ev { None => true, Some(v) => header_int(Some(v))? != expnum };
            if differs { return Err("ValueError: Gaia footprint exposure differs from input exposure".into()); }
        }
        use crate::pyfits::Value;
        // isinstance(seeing, (int, float)) and np.isfinite(seeing) and seeing > 0 (bool is an int)
        let (seeing_val, seeing) = match header.get("GDRCOADD FWHMMED") {
            Some(Value::Bool(b)) if *b => (Some(InfoVal::Bool(true)), 1.0),
            Some(Value::Int(i)) if *i > 0 => (Some(InfoVal::Int(*i)), *i as f64),
            Some(Value::Float(f)) if f.is_finite() && *f > 0.0 => (Some(InfoVal::Float(*f)), *f),
            _ => (None, args.gaia_star_seeing_arcsec),
        };
        let valid_seeing = seeing_val.is_some();
        info_set(&mut info, "gaia_seeing", seeing_val.unwrap_or(InfoVal::Float(seeing)));
        info_set(&mut info, "gaia_seeing_source", InfoVal::Str(if valid_seeing { "GDRCOADD FWHMMED" } else { "gaia_star_seeing_arcsec" }.into()));
        let (gmax, nmax) = (g.gaia_star_gmax, g.gaia_star_nmax);
        if !gmax.is_finite() || nmax < 1 { return Err("ValueError: Invalid Gaia magnitude or row limit".into()); }
        let band: Vec<usize> = (0..nw).filter(|&j| wave[j] >= 6000.0 && wave[j] <= 6800.0).collect();
        let scale = 1e16 / flux_scaling;
        let nb = band.len();
        let cut = |a: &[f64]| -> Vec<f64> { (0..npt).flat_map(|i| band.iter().map(move |&j| (i, j))).map(|(i, j)| a[i * nw + j] * scale).collect() };
        let bad_b: Vec<bool> = (0..npt).flat_map(|i| band.iter().map(move |&j| bad[i * nw + j])).collect();
        let err_b = cut(error);
        // gs.limits; with no band pixel every row has n = 0 (all NaN)
        let lim = |vals: &[f64]| -> (Vec<f64>, [f64; 4]) {
            if nb == 0 { return (vec![f64::NAN; npt], [f64::NAN; 4]); }
            let (c, a, b, x, y) = crate::recipe_ports::gaia_limits(vals, &err_b, &bad_b, nb);
            (c, [a, b, x, y])
        };
        let (_, limits) = lim(&cut(flux));
        if let Some(st) = stellar { continuum = lim(&cut(st)).0; }
        if let Some(st) = stellar32 {
            let sc = scale as f32;
            let vals: Vec<f32> = (0..npt).flat_map(|i| band.iter().map(move |&j| (i, j))).map(|(i, j)| st[i * nw + j] * sc).collect();
            continuum = if nb == 0 { vec![f64::NAN; npt] } else { crate::recipe_ports::gaia_continuum_f32(&vals, &err_b, &bad_b, nb) };
        }
        for (k, v) in ["F_stat", "F_scat", "G_lim_stat", "G_lim_scat"].iter().zip(limits) { info_set(&mut info, k, InfoVal::Float(v)); }
        info_set(&mut info, "gaia_incomplete", InfoVal::Bool(limits[2] > gmax));
        let (rows, status, provenance, w) = match io.as_deref_mut() {
            Some(q) => acquire_with(g, expnum, ra, dec, home, Some(q))?,
            None => acquire(g, expnum, ra, dec, home, code_version)?,
        };
        warnings.extend(w);
        let truncated = rows.len() as i64 >= nmax;
        if truncated { warnings.push(format!("Gaia DR4 query reached TOP {nmax} for exposure {expnum}")); }
        let library = crate::gaia_photometry::load_rsp(std::path::Path::new(rsp_file))?;
        let tables = crate::gaia_photometry::GaiaTables::load(etc)?;
        let stars = crate::gaia_photometry::StarColumns { bp_mag: rows_values(&rows, "phot_bp_mean_mag")?, rp_mag: rows_values(&rows, "phot_rp_mean_mag")?,
            teff: rows_values(&rows, "teff_gspphot")?, azero: rows_values(&rows, "azero_gspphot")?, logg: rows_values(&rows, "logg_gspphot")? };
        let mut predict = |fi: &[i64], si: &[i64]| crate::gaia_photometry::predict_pairs_typed(&stars, wave, stellar, stellar32, bad, fi, si, &library, &tables);
        let fiberid: Vec<i64> = match pt.iter().find(|(k, _)| k == "fiberid").map(|(_, c)| c) {
            Some(MCol::I64(v)) => v.clone(), Some(_) => return Err("Unsupported: non-int64 fiberid".into()), None => return Err("KeyError: 'fiberid'".into()) };
        let radius = crate::gaia_stars::fiber_radii(&args.lvm_file, &fiberid, crate::gaia_stars::FIBER_RADIUS)?;
        if radius.iter().any(|&r| r > crate::gaia_stars::FIBER_RADIUS) {
            let mn = radius.iter().copied().fold(f64::INFINITY, f64::min);
            let mx = radius.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            println!("# Gaia match: binned apertures, radius {}-{} arcsec", crate::npcompat::py_format_f(mn, 1), crate::npcompat::py_format_f(mx, 1));
        }
        let star_t: Vec<(String, MCol)> = rows.cols.iter().map(|(k, c)| (k.clone(), ncol_mcol(c))).collect();
        let (pairs, fibers) = match_stars(pt, &star_t, &continuum, limits[0], limits[1], &radius, seeing, args.gaia_frac_dominated, Some(&mut predict))?;
        let meta = |k: &str| -> Result<String, String> {
            let v = rows.meta.iter().find(|(kk, _)| matches!(kk, PyVal::Str(s) if s == k)).map(|(_, v)| v).ok_or_else(|| format!("KeyError: '{k}'"))?;
            match v { PyVal::Str(s) => Ok(s.clone()), _ => Err(format!("Unsupported: non-str Gaia cache meta {k}")) }
        };
        let (archive, date, query) = (meta("ARCHIVE")?, meta("DATE")?, meta("QUERY")?);
        let flags = match rows.cols.iter().find(|(k, _)| k == "flags_gspspec").map(|(_, c)| c) {
            Some(NCol::S(v, _)) => v.iter().filter(|q| q.iter().take(13).any(|b| *b != b'0' && *b != b' ')).count() as i64,
            Some(_) => return Err("Unsupported: flags_gspspec is not a bytes column".into()),
            None => return Err("KeyError: 'flags_gspspec'".into()),
        };
        info_set(&mut info, "gaia_status", InfoVal::Str(status.clone()));
        info_set(&mut info, "gaia_truncated", InfoVal::Bool(truncated));
        info_set(&mut info, "gaia_archive", InfoVal::Str(archive));
        info_set(&mut info, "gaia_query_date", InfoVal::Str(date));
        info_set(&mut info, "gaia_query", InfoVal::Str(query));
        info_set(&mut info, "gaia_catalog_cache", InfoVal::Str(provenance.0.clone()));
        info_set(&mut info, "gaia_catalog_sha256", InfoVal::Str(provenance.1.clone()));
        info_set(&mut info, "gaia_cache_bytes", InfoVal::Int(provenance.2 as i64));
        info_set(&mut info, "gaia_n_stars", InfoVal::Int(rows.len() as i64));
        info_set(&mut info, "gaia_spec_nonzero_flags", InfoVal::Int(flags));
        println!("# Gaia {status}: {} stars, {} cache bytes", rows.len(), provenance.2);
        Ok((pairs, fibers))
    })();
    let (pairs, mut fibers) = match res {
        Ok(x) => x,
        Err(e) if refused(&e) => return Err(e),
        Err(e) => {
            let msg = ascii_backslashreplace(&e);
            info_set(&mut info, "gaia_status", InfoVal::Str("failed".into()));
            info_set(&mut info, "gaia_error", InfoVal::Str(msg.clone()));
            warnings.push(format!("Gaia annotation unavailable: {msg}"));
            let empty: Vec<(String, MCol)> = empty_rows().iter().map(|(k, c)| (k.clone(), ncol_mcol(c))).collect();
            let (p, mut f) = match_stars(pt, &empty, &continuum, f64::NAN, f64::NAN, &[crate::gaia_stars::FIBER_RADIUS], 2.0, 0.5, None)?;
            for (k, c) in f.iter_mut() {
                match (k.as_str(), c) {
                    ("gaia_frac", MCol::F64(v)) => v.iter_mut().for_each(|x| *x = f64::NAN),
                    ("n_gaia" | "n_gaia_scat", MCol::I64(v)) => v.iter_mut().for_each(|x| *x = -1),
                    _ => {}
                }
            }
            (p, f)
        }
    };
    let failed = matches!(info.iter().find(|(k, _)| k == "gaia_status"), Some((_, InfoVal::Str(s))) if s == "failed");
    let mut flags_i8 = Vec::new();
    for key in FLAGS {
        let v: Vec<i8> = if failed { vec![-1; npt] } else {
            match fibers.iter().find(|(k, _)| k == key).map(|(_, c)| c) {
                Some(MCol::Bool(v)) => v.iter().map(|&b| b as i8).collect(),
                _ => return Err(format!("Unsupported: fibre flag {key} is not boolean")),
            }
        };
        flags_i8.push((key.to_string(), v));
    }
    fibers.retain(|(k, _)| k != FLAGS[0] && k != FLAGS[1]);
    let mut out_f: Vec<(String, crate::fits_table::OutCol)> = fibers.iter().map(|(k, c)| {
        if k == FLAGS[2] { (k.clone(), crate::fits_table::OutCol::I8(flags_i8[2].1.clone())) } else { (k.clone(), mcol_out(c)) }
    }).collect();
    out_f.push(("continuum_6000_6800".into(), crate::fits_table::OutCol::F64(continuum.clone(), None)));
    let gaia_frac = match fibers.iter().find(|(k, _)| k == "gaia_frac").map(|(_, c)| c) { Some(MCol::F64(v)) => v.clone(), _ => return Err("KeyError: 'gaia_frac'".into()) };
    let status = match &info[0].1 { InfoVal::Str(s) => s.clone(), _ => unreachable!() };
    println!("# Gaia annotation completed in {} s ({status})", crate::npcompat::py_format_f(perf_counter() - start, 2));
    let out_p: Vec<(String, crate::fits_table::OutCol)> = pairs.iter().map(|(k, c)| (k.clone(), mcol_out(c))).collect();
    let stars_hdu = crate::fits_table::bintable_hdu(&out_p, Some("GAIA_STARS")).map_err(|e| format!("Unsupported: GAIA_STARS HDU: {e:?}"))?;
    let fiber_hdu = status_table(&out_f, "GAIA_FIBER")?;
    Ok(Annotation { flags_i8, gaia_frac, hdus: vec![stars_hdu, fiber_hdu], info, warnings })
}

#[cfg(test)]
mod same_query_tests {
    use super::*;

    /// `gaia.query(ra, dec, gmax=16., nmax=20000, radius=gs.RADIUS_DEG)`.
    fn q(ra: f64, dec: f64, gmax: f64, radius: f64) -> String { query(ra, dec, PyNum::Float(gmax), PyNum::Int(20000), radius) }

    /// tests/test_gaia_dr4.py::test_cached_cone_accepts_only_a_small_centre_offset (Python 2c1ccd2).
    #[test]
    fn cached_cone_accepts_only_a_small_centre_offset() {
        let r = RADIUS_DEG;
        let near = q(359.9999, 60. + 1. / 3600., 16., r);
        let wanted = q(0.0001, 60., 16., r);
        assert!(same_query(Some(&near), &wanted, 5.).unwrap());
        assert!(!same_query(Some(&near), &wanted, 0.).unwrap());
        assert!(!same_query(Some(&q(0.0001, 60. + 6. / 3600., 16., r)), &wanted, 5.).unwrap());
        assert!(!same_query(Some(&q(0.0001, 60., 15., r)), &wanted, 5.).unwrap());
        assert!(!same_query(Some(&q(0.0001, 60., 16., 0.2)), &wanted, 5.).unwrap());
        assert!(!same_query(None, &wanted, 5.).unwrap());
    }

    #[test]
    fn unparsable_centre_is_a_value_error() {
        let wanted = q(10.0, 20.0, 16., 0.2683333333);
        let bad = wanted.replace("CIRCLE('ICRS',10.0000000000,", "CIRCLE('ICRS',1.0.0,");
        assert_ne!(bad, wanted);
        assert_eq!(same_query(Some(&bad), &wanted, 5.), Err("ValueError: could not convert string to float: '1.0.0'".into()));
    }
}
