//! `lvmdap.dap_tools.read_RSS_PT` and `read_MaStar_PT` (pinned reference): the position table of an RSS (`PT`
//! extension) or a MaStar catalogue (`CATALOGUE` extension), returned as the whole astropy Table with the
//! reference's replaced and appended columns.
use crate::pyfits::{read_hdus_raw, Header, Value};
use crate::readers::py_slice;
use std::path::Path;

/// One astropy Table column, with its NumPy dtype as `str(col.dtype)` prints it.
#[derive(Debug, Clone, PartialEq)]
pub enum GCol {
    Int(Vec<i64>, &'static str),
    Bool(Vec<bool>),
    F32(Vec<f32>, &'static str),
    F64(Vec<f64>, &'static str),
    /// `<U{width}` text.
    Str(Vec<String>, usize),
}

impl GCol {
    pub fn len(&self) -> usize {
        match self { GCol::Int(v, _) => v.len(), GCol::Bool(v) => v.len(), GCol::F32(v, _) => v.len(), GCol::F64(v, _) => v.len(), GCol::Str(v, _) => v.len() }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn dtype(&self) -> String {
        match self { GCol::Int(_, d) | GCol::F32(_, d) | GCol::F64(_, d) => d.to_string(), GCol::Bool(_) => "bool".into(), GCol::Str(_, w) => format!("<U{w}") }
    }
    /// `str(element)` of a NumPy scalar of this column.
    pub fn elem_str(&self, i: usize) -> String {
        match self {
            GCol::Int(v, _) => v[i].to_string(),
            GCol::Bool(v) => if v[i] { "True".into() } else { "False".into() },
            GCol::F32(v, _) => crate::readers::np_str_f32(v[i]),
            GCol::F64(v, _) => crate::npcompat::py_repr_f64(v[i]),
            GCol::Str(v, _) => v[i].clone(),
        }
    }
    fn slice(&self, a: usize, b: usize) -> GCol {
        match self {
            GCol::Int(v, d) => GCol::Int(v[a..b].to_vec(), d), GCol::Bool(v) => GCol::Bool(v[a..b].to_vec()),
            GCol::F32(v, d) => GCol::F32(v[a..b].to_vec(), d), GCol::F64(v, d) => GCol::F64(v[a..b].to_vec(), d),
            GCol::Str(v, w) => GCol::Str(v[a..b].to_vec(), *w),
        }
    }
}

/// An astropy Table: columns in order.
pub type GTable = Vec<(String, GCol)>;

fn hint(h: &Header, key: &str) -> Option<i64> {
    match h.get(key) { Some(Value::Int(v)) | Some(Value::NpInt(v)) => Some(*v), _ => None }
}

/// `Table(hdu.data)` of a BINTABLE with scalar numeric/logical and character columns (character columns become
/// `<U{repeat}` with trailing blanks and NULs stripped).
pub fn read_bintable(h: &Header, raw: &[u8], ext: &str) -> Result<GTable, String> {
    if !matches!(h.get("XTENSION"), Some(Value::Str(s)) if s.trim_end() == "BINTABLE") {
        return Err(format!("Unsupported: {ext} extension is not a binary table"));
    }
    let width = hint(h, "NAXIS1").ok_or("Unsupported: table without NAXIS1")? as usize;
    let nrows = hint(h, "NAXIS2").ok_or("Unsupported: table without NAXIS2")? as usize;
    let nf = hint(h, "TFIELDS").ok_or("Unsupported: table without TFIELDS")?;
    if raw.len() < width * nrows { return Err("Unsupported: truncated table data".into()); }
    let mut cols: GTable = Vec::new();
    let mut off = 0usize;
    for j in 1..=nf {
        let name = match h.get(&format!("TTYPE{j}")) { Some(Value::Str(s)) => s.trim_end().to_string(), _ => return Err("Unsupported: column without TTYPE".into()) };
        let tform = match h.get(&format!("TFORM{j}")) { Some(Value::Str(s)) => s.trim().to_string(), _ => return Err("Unsupported: column without TFORM".into()) };
        // astropy 7.2 Column scaling: `_scale = bscale not in ('', None, 1)`, `_zero = bzero not in ('', None, 0)`
        let card = |k: String| -> Result<Option<f64>, String> {
            match h.get(&k) {
                None => Ok(None),
                Some(Value::Int(v)) => Ok(Some(*v as f64)),
                Some(Value::Float(v)) | Some(Value::NpFloat(v)) => Ok(Some(*v)),
                Some(o) => Err(format!("Unsupported: {k} = {o:?}")),
            }
        };
        let tscal = card(format!("TSCAL{j}"))?.filter(|&v| v != 1.0);
        let tzero = card(format!("TZERO{j}"))?.filter(|&v| v != 0.0);
        if cols.iter().any(|c| c.0 == name) { return Err(format!("Unsupported: duplicate column {name}")); }
        let split = tform.find(|c: char| !c.is_ascii_digit()).ok_or("Unsupported: TFORM")?;
        let repeat: usize = if split == 0 { 1 } else { tform[..split].parse().map_err(|_| "Unsupported: TFORM")? };
        let code = &tform[split..split + 1];
        let size = match code { "K" | "D" => 8, "J" | "E" => 4, "I" => 2, "B" | "L" | "A" => 1, _ => return Err(format!("Unsupported: TFORM {tform}")) };
        if code != "A" && repeat != 1 { return Err(format!("Unsupported: vector column {name}")); }
        if code == "A" && repeat == 0 { return Err(format!("Unsupported: zero-width text column {name}")); }
        let at = |i: usize, k: usize| -> &[u8] { &raw[i * width + off..i * width + off + k] };
        let col = match code {
            "K" => GCol::Int((0..nrows).map(|i| i64::from_be_bytes(at(i, 8).try_into().unwrap())).collect(), ">i8"),
            "J" => GCol::Int((0..nrows).map(|i| i32::from_be_bytes(at(i, 4).try_into().unwrap()) as i64).collect(), ">i4"),
            "I" => GCol::Int((0..nrows).map(|i| i16::from_be_bytes(at(i, 2).try_into().unwrap()) as i64).collect(), ">i2"),
            "B" => GCol::Int((0..nrows).map(|i| at(i, 1)[0] as i64).collect(), "uint8"),
            "L" => GCol::Bool((0..nrows).map(|i| at(i, 1)[0] == b'T').collect()),
            "E" => GCol::F32((0..nrows).map(|i| f32::from_be_bytes(at(i, 4).try_into().unwrap())).collect(), ">f4"),
            "D" => GCol::F64((0..nrows).map(|i| f64::from_be_bytes(at(i, 8).try_into().unwrap())).collect(), ">f8"),
            _ => {
                let mut v = Vec::with_capacity(nrows);
                for i in 0..nrows {
                    let b = at(i, repeat);
                    let end = b.iter().rposition(|&c| c != b' ' && c != 0).map_or(0, |p| p + 1);
                    if !b[..end].is_ascii() { return Err(format!("Unsupported: non-ASCII text in {name}")); }
                    v.push(String::from_utf8(b[..end].to_vec()).unwrap());
                }
                GCol::Str(v, repeat)
            }
        };
        let col = if tscal.is_none() && tzero.is_none() { col } else {
            // pseudo-unsigned integers (bzero = 2**(bits-1), no scale) become uint dtypes: not ported
            let unsigned = tscal.is_none() && matches!((code, tzero), ("I", Some(z)) if z == 32768.0)
                || tscal.is_none() && matches!((code, tzero), ("J", Some(z)) if z == 2147483648.0)
                || tscal.is_none() && matches!((code, tzero), ("K", Some(z)) if z == 9223372036854775808.0);
            match col {
                GCol::Int(v, _) if !unsigned => {
                    // field.astype(float64); field *= bscale; field += bzero
                    GCol::F64(v.iter().map(|&x| {
                        let mut f = x as f64;
                        if let Some(sc) = tscal { f *= sc; }
                        if let Some(z) = tzero { f += z; }
                        f
                    }).collect(), "float64")
                }
                _ => return Err(format!("Unsupported: scaled column {name} (TFORM {tform})")),
            }
        };
        cols.push((name, col));
        off += size * repeat;
    }
    if off != width { return Err("Unsupported: table row width mismatch".into()); }
    Ok(cols)
}

fn open_ext(fitsfile: &Path, ext: &str) -> Result<GTable, String> {
    let hdus = read_hdus_raw(fitsfile).map_err(|e| match e {
        crate::pyfits::FitsError::Io(e) if e.kind() == std::io::ErrorKind::NotFound =>
            format!("FileNotFoundError: [Errno 2] No such file or directory: '{}'", fitsfile.display()),
        crate::pyfits::FitsError::Unsupported(m) => format!("Unsupported: {m}"),
        e => format!("OSError: {e:?}"),
    })?;
    if hdus.is_empty() { return Err("OSError: Empty or corrupt FITS file".into()); }
    let k = hdus.iter().skip(1).position(|(h, _)| matches!(h.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case(ext)))
        .map(|k| k + 1).ok_or(format!("KeyError: \"Extension '{ext}' not found.\""))?;
    let t = read_bintable(&hdus[k].0, &hdus[k].1, ext)?;
    if t.first().is_none_or(|c| c.1.is_empty()) { return Err("Unsupported: empty table".into()); }
    Ok(t)
}

fn get<'a>(t: &'a GTable, name: &str) -> Result<&'a GCol, String> {
    t.iter().find(|c| c.0 == name).map(|c| &c.1).ok_or(format!("KeyError: '{name}'"))
}

/// `tab[name] = col`: replace in place (new dtype allowed), or append.
fn set(t: &mut GTable, name: &str, col: GCol) {
    match t.iter_mut().find(|c| c.0 == name) { Some(c) => c.1 = col, None => t.push((name.to_string(), col)) }
}

/// `np.array(list_of_str)`.
fn str_col(v: Vec<String>) -> GCol {
    let w = v.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    GCol::Str(v, w)
}

fn finish(mut t: GTable, exposure: i64, ny_range: Option<(i64, i64)>) -> GTable {
    let n = t[0].1.len();
    set(&mut t, "exposure", GCol::Int(vec![exposure; n], "int64"));
    if let Some((lo, hi)) = ny_range {
        let (a, b) = py_slice(lo, hi, n);
        t = t.into_iter().map(|(k, c)| (k, c.slice(a, b))).collect();
    }
    t
}

/// Exact translation of `read_RSS_PT(fitsfile, nobad=False, ny_range=None, exposure=666)` (`nobad` unused).
///
/// Replicated: `fits.open`, `rsshdu['PT']` (case-insensitive EXTNAME), `fiberid = tab['id']` (KeyError), the ids
/// `str(exposure) + '.' + str(row index)`, the bare `try: tab['id'] = tab['fiberid'] except: tab['id'] =
/// np.array(exp_fib)`, `tab['mask']` (all True), `tab['fiberid'] = fiberid` (the original `id` column), the int64
/// `exposure` column, astropy's in-place column replacement (position kept, dtype replaced) and the slice.
/// Refused: empty tables, scaled/vector columns, non-ASCII text.
pub fn read_rss_pt(fitsfile: &Path, exposure: i64, ny_range: Option<(i64, i64)>) -> Result<GTable, String> {
    let mut t = open_ext(fitsfile, "PT")?;
    let fiberid = get(&t, "id")?.clone();
    let n = fiberid.len();
    let exp_fib: Vec<String> = (0..n).map(|i| format!("{exposure}.{i}")).collect();
    let new_id = match get(&t, "fiberid") { Ok(c) => c.clone(), Err(_) => str_col(exp_fib) };
    set(&mut t, "id", new_id);
    set(&mut t, "mask", GCol::Bool(vec![true; n]));
    set(&mut t, "fiberid", fiberid);
    Ok(finish(t, exposure, ny_range))
}

/// Exact translation of `read_MaStar_PT(fitsfile, agcam_coadd, nobad=False, ny_range=None, exposure=666)`
/// (`agcam_coadd`, `nobad` unused).
///
/// Replicated: `rsshdu['CATALOGUE']`, `fiberid = tab['ID']`, ids `str(exposure) + '.' + str(element)` (NumPy
/// scalar `str`), `tab['id'] = np.array(exp_fib)`, `tab['ra'] = tab['RA']` and `tab['dec'] = tab['DEC']` (copies,
/// KeyErrors in that order), the mask, `tab['fiberid'] = fiberid`, the int64 exposure column and the slice.
pub fn read_mastar_pt(fitsfile: &Path, exposure: i64, ny_range: Option<(i64, i64)>) -> Result<GTable, String> {
    let mut t = open_ext(fitsfile, "CATALOGUE")?;
    let fiberid = get(&t, "ID")?.clone();
    let n = fiberid.len();
    let exp_fib: Vec<String> = (0..n).map(|i| format!("{exposure}.{}", fiberid.elem_str(i))).collect();
    set(&mut t, "id", str_col(exp_fib));
    let ra = get(&t, "RA")?.clone();
    set(&mut t, "ra", ra);
    let dec = get(&t, "DEC")?.clone();
    set(&mut t, "dec", dec);
    set(&mut t, "mask", GCol::Bool(vec![true; n]));
    set(&mut t, "fiberid", fiberid);
    Ok(finish(t, exposure, ny_range))
}
