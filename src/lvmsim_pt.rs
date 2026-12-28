//! `lvmdap.dap_tools.read_LVMSIM_PT` (pinned reference): the fibre table of an LVM simulator RSS.
use crate::pyfits::{read_hdus_raw, Header, Value};
use crate::readers::{py_slice, PtTable};
use std::path::Path;

/// `read_LVMSIM_PT` result: the table plus the NumPy dtypes that differ from `PtTable`'s defaults.
#[derive(Debug, Clone)]
pub struct LvmsimPt {
    pub table: PtTable,
    /// `dec` is float32: `deccen - tab['y'] / 3600.0` with a float32 `y` and a Python-scalar `deccen` (NEP 50).
    pub dec_f32: bool,
    /// NumPy dtype of the `fiberid` column: the FIBERID table's `id` column kept as is, so big-endian (`>i8`, `>i4`, `>i2`, `uint8`).
    pub fiberid_dtype: &'static str,
}

/// A FIBERID-table column as `Table(hdu.data)` exposes it.
enum Col { Int(Vec<i64>, &'static str), Bool(Vec<bool>), F32(Vec<f32>), F64(Vec<f64>), Text }

fn hint(h: &Header, key: &str) -> Option<i64> {
    match h.get(key) { Some(Value::Int(v)) | Some(Value::NpInt(v)) => Some(*v), _ => None }
}

fn read_table(h: &Header, raw: &[u8]) -> Result<Vec<(String, Col)>, String> {
    if !matches!(h.get("XTENSION"), Some(Value::Str(s)) if s.trim_end() == "BINTABLE") {
        return Err("Unsupported: FIBERID extension is not a binary table".into());
    }
    let width = hint(h, "NAXIS1").ok_or("Unsupported: FIBERID without NAXIS1")? as usize;
    let nrows = hint(h, "NAXIS2").ok_or("Unsupported: FIBERID without NAXIS2")? as usize;
    let nf = hint(h, "TFIELDS").ok_or("Unsupported: FIBERID without TFIELDS")?;
    if raw.len() < width * nrows { return Err("Unsupported: truncated FIBERID data".into()); }
    let mut cols: Vec<(String, Col)> = Vec::new();
    let mut off = 0usize;
    for j in 1..=nf {
        let name = match h.get(&format!("TTYPE{j}")) { Some(Value::Str(s)) => s.trim_end().to_string(), _ => return Err("Unsupported: column without TTYPE".into()) };
        let tform = match h.get(&format!("TFORM{j}")) { Some(Value::Str(s)) => s.trim().to_string(), _ => return Err("Unsupported: column without TFORM".into()) };
        if h.contains(&format!("TSCAL{j}")) || h.contains(&format!("TZERO{j}")) { return Err(format!("Unsupported: scaled column {name}")); }
        if cols.iter().any(|c| c.0 == name) { return Err(format!("Unsupported: duplicate column {name}")); }
        let split = tform.find(|c: char| !c.is_ascii_digit()).ok_or("Unsupported: TFORM")?;
        let repeat: usize = if split == 0 { 1 } else { tform[..split].parse().map_err(|_| "Unsupported: TFORM")? };
        let code = &tform[split..split + 1];
        let size = match code { "K" | "D" => 8, "J" | "E" => 4, "I" => 2, "B" | "L" | "A" => 1, _ => return Err(format!("Unsupported: TFORM {tform}")) };
        if code != "A" && repeat != 1 { return Err(format!("Unsupported: vector column {name}")); }
        let at = |i: usize, k: usize| -> &[u8] { &raw[i * width + off..i * width + off + k] };
        let col = match code {
            "K" => Col::Int((0..nrows).map(|i| i64::from_be_bytes(at(i, 8).try_into().unwrap())).collect(), ">i8"),
            "J" => Col::Int((0..nrows).map(|i| i32::from_be_bytes(at(i, 4).try_into().unwrap()) as i64).collect(), ">i4"),
            "I" => Col::Int((0..nrows).map(|i| i16::from_be_bytes(at(i, 2).try_into().unwrap()) as i64).collect(), ">i2"),
            "B" => Col::Int((0..nrows).map(|i| at(i, 1)[0] as i64).collect(), "uint8"),
            "L" => Col::Bool((0..nrows).map(|i| at(i, 1)[0] == b'T').collect()),
            "E" => Col::F32((0..nrows).map(|i| f32::from_be_bytes(at(i, 4).try_into().unwrap())).collect()),
            "D" => Col::F64((0..nrows).map(|i| f64::from_be_bytes(at(i, 8).try_into().unwrap())).collect()),
            _ => Col::Text,
        };
        cols.push((name, col));
        off += size * repeat;
    }
    if off != width { return Err("Unsupported: FIBERID row width mismatch".into()); }
    Ok(cols)
}

/// A primary-header scalar in arithmetic with a NumPy array: Python scalars are weak (they take the array's
/// float dtype), NumPy scalars strong.
#[derive(Clone, Copy)]
struct Scalar { v: f64, weak: bool, int: bool }

fn scalar(v: &Value) -> Option<Scalar> {
    Some(match v {
        Value::Int(i) => Scalar { v: *i as f64, weak: true, int: true },
        Value::Bool(b) => Scalar { v: *b as i64 as f64, weak: true, int: true },
        Value::Float(f) => Scalar { v: *f, weak: true, int: false },
        Value::NpInt(i) => Scalar { v: *i as f64, weak: false, int: true },
        Value::NpFloat(f) => Scalar { v: *f, weak: false, int: false },
        _ => return None,
    })
}

/// `col / 3600.0` (a Python float): float32 stays float32, everything else numeric is float64.
enum Quot { F32(Vec<f32>), F64(Vec<f64>) }
fn div3600(c: &Col, name: &str) -> Result<Quot, String> {
    Ok(match c {
        Col::F32(v) => Quot::F32(v.iter().map(|x| x / 3600f32).collect()),
        Col::F64(v) => Quot::F64(v.iter().map(|x| x / 3600.0).collect()),
        Col::Int(v, _) => Quot::F64(v.iter().map(|x| *x as f64 / 3600.0).collect()),
        Col::Bool(v) => Quot::F64(v.iter().map(|x| *x as i64 as f64 / 3600.0).collect()),
        Col::Text => return Err(format!("TypeError: ufunc 'divide' not supported for the input types ({name})")),
    })
}

/// Exact translation of `read_LVMSIM_PT(fitsfile, agcam_coadd, nobad=False, ny_range=None, exposure=666)`.
///
/// `agcam_coadd` and `nobad` are unused by the reference. Replicated:
/// - `fits.open`, the case-insensitive `FIBERID` extension lookup and `hdr['RA']` / `hdr['DEC']`, with their
///   KeyErrors in evaluation order;
/// - `ra = racen + x / 3600.0 / np.cos(deccen * np.pi / 180.0)` and `dec = deccen - y / 3600.0` with NumPy 2
///   promotion (a float32 column divides in float32; the NumPy-scalar cosine makes `ra` float64; a Python-scalar
///   `deccen` keeps `dec` float32), float64 `np.cos` = libm;
/// - `str(exposure) + '.' + str(id)`, the `<U` width of `np.array(exp_fib)` before slicing, the all-True mask,
///   the int64 exposure column and the Python slice `tab[ny_range[0]:ny_range[1]]`.
/// Refused (`Unsupported`): non-integer `id` columns, empty tables, scaled or vector columns, and an integer
/// `deccen` beyond 2**24 in float32 arithmetic.
pub fn read_lvmsim_pt(fitsfile: &Path, exposure: i64, ny_range: Option<(i64, i64)>) -> Result<LvmsimPt, String> {
    let hdus = read_hdus_raw(fitsfile).map_err(|e| match e {
        crate::pyfits::FitsError::Io(e) if e.kind() == std::io::ErrorKind::NotFound =>
            format!("FileNotFoundError: [Errno 2] No such file or directory: '{}'", fitsfile.display()),
        crate::pyfits::FitsError::Unsupported(m) => format!("Unsupported: {m}"),
        e => format!("OSError: {e:?}"),
    })?;
    let (hdr, _) = hdus.first().ok_or("OSError: Empty or corrupt FITS file")?;
    let k = hdus.iter().skip(1).position(|(h, _)| matches!(h.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case("FIBERID")))
        .map(|k| k + 1).ok_or("KeyError: \"Extension 'FIBERID' not found.\"")?;
    let cols = read_table(&hdus[k].0, &hdus[k].1)?;
    let racen_v = hdr.get("RA").ok_or("KeyError: \"Keyword 'RA' not found.\"")?;
    let deccen_v = hdr.get("DEC").ok_or("KeyError: \"Keyword 'DEC' not found.\"")?;
    let col = |n: &str| cols.iter().find(|c| c.0 == n).map(|c| &c.1).ok_or(format!("KeyError: '{n}'"));
    // ra_fib = racen + tab['x'] / 3600.0 / np.cos(deccen * np.pi / 180.0)
    let qx = div3600(col("x")?, "x")?;
    let deccen = scalar(deccen_v).ok_or("TypeError: unsupported operand type(s) for *: 'str' and 'float'")?;
    let c = (deccen.v * std::f64::consts::PI / 180.0).cos();
    let racen = scalar(racen_v).ok_or("TypeError: unsupported operand type(s) for +")?;
    let ra: Vec<f64> = match qx { Quot::F32(v) => v.iter().map(|q| racen.v + *q as f64 / c).collect(), Quot::F64(v) => v.iter().map(|q| racen.v + q / c).collect() };
    // dec_fib = deccen - tab['y'] / 3600.0
    let (dec, dec_f32) = match div3600(col("y")?, "y")? {
        Quot::F32(v) if deccen.weak => {
            if deccen.int && deccen.v.abs() > 16777216.0 { return Err("Unsupported: integer DEC beyond 2**24 in float32 arithmetic".into()); }
            let d = deccen.v as f32;
            (v.iter().map(|q| (d - q) as f64).collect::<Vec<f64>>(), true)
        }
        Quot::F32(v) => (v.iter().map(|q| deccen.v - *q as f64).collect(), false),
        Quot::F64(v) => (v.iter().map(|q| deccen.v - q).collect(), false),
    };
    let (fiberid, fiberid_dtype) = match col("id")? {
        Col::Int(v, d) => (v.clone(), *d),
        _ => return Err("Unsupported: non-integer FIBERID id column".into()),
    };
    if fiberid.is_empty() { return Err("Unsupported: empty FIBERID table".into()); }
    let id: Vec<String> = fiberid.iter().map(|f| format!("{exposure}.{f}")).collect();
    let id_width = id.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    let n = id.len();
    let mut table = PtTable { id, id_width, ra, dec, mask: vec![true; n], fiberid, exposure: vec![exposure; n] };
    if let Some((lo, hi)) = ny_range {
        let (a, b) = py_slice(lo, hi, n);
        table = PtTable {
            id: table.id[a..b].to_vec(), id_width, ra: table.ra[a..b].to_vec(), dec: table.dec[a..b].to_vec(),
            mask: table.mask[a..b].to_vec(), fiberid: table.fiberid[a..b].to_vec(), exposure: table.exposure[a..b].to_vec(),
        };
    }
    Ok(LvmsimPt { table, dec_f32, fiberid_dtype })
}
