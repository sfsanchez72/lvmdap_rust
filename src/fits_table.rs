//! astropy 7.2 `fits.BinTableHDU(table, name=...)` and `HDUList.writeto` for the column types LVM-DAP writes.
//!
//! Replicated from the pinned astropy behaviour: header order (EXTNAME right after TFIELDS), unicode columns
//! stored as NUL-padded ASCII `nA` with n the NumPy `U` width (minimum 1), int8 stored as logical `L`
//! (non-zero → 'T'), masked floats filled with NaN, masked integers with 999999 wrapped to the column width plus a
//! `TNULLn` card, masked text with '' and masked bools with True. Data are big-endian rows padded with NUL bytes
//! to 2880.
use crate::pyfits::{Card, FitsError, Header, Value};
use std::path::Path;

/// A table column with its NumPy dtype and optional mask.
#[derive(Clone, Debug)]
pub enum OutCol {
    Text(Vec<String>, Option<Vec<bool>>),
    Bool(Vec<bool>, Option<Vec<bool>>),
    I8(Vec<i8>),
    U8(Vec<u8>, Option<Vec<bool>>),
    I16(Vec<i16>, Option<Vec<bool>>),
    I32(Vec<i32>, Option<Vec<bool>>),
    I64(Vec<i64>, Option<Vec<bool>>),
    F32(Vec<f32>, Option<Vec<bool>>),
    F64(Vec<f64>, Option<Vec<bool>>),
    /// Fixed-length float64 vectors (row-major, `width` values per row).
    F64Vec(Vec<f64>, usize),
    /// Fixed-length float32 vectors (row-major, `width` values per row).
    F32Vec(Vec<f32>, usize),
    /// Unicode column with an explicit NumPy `U` width (e.g. after `astype('<U8')`).
    TextW(Vec<String>, usize),
    /// NumPy bytes column `S<n>` (cells without their trailing NULs): `nA` with n the itemsize (minimum 1), raw bytes,
    /// NUL padded, with the same `_rstrip_inplace` pass as text.
    Bytes(Vec<Vec<u8>>, usize),
}

const FILL: i64 = 999999;

fn masked(m: &Option<Vec<bool>>, i: usize) -> bool { m.as_ref().is_some_and(|m| m[i]) }

impl OutCol {
    pub(crate) fn len(&self) -> usize {
        match self {
            OutCol::Text(v, _) => v.len(), OutCol::Bool(v, _) => v.len(), OutCol::I8(v) => v.len(), OutCol::U8(v, _) => v.len(),
            OutCol::I16(v, _) => v.len(), OutCol::I32(v, _) => v.len(), OutCol::I64(v, _) => v.len(),
            OutCol::F32(v, _) => v.len(), OutCol::F64(v, _) => v.len(), OutCol::F64Vec(v, w) => if *w == 0 { 0 } else { v.len() / w },
            OutCol::F32Vec(v, w) => if *w == 0 { 0 } else { v.len() / w },
            OutCol::TextW(v, _) => v.len(),
            OutCol::Bytes(v, _) => v.len(),
        }
    }
    fn mask(&self) -> Option<&Vec<bool>> {
        match self {
            OutCol::Text(_, m) | OutCol::Bool(_, m) | OutCol::U8(_, m) | OutCol::I16(_, m) | OutCol::I32(_, m) | OutCol::I64(_, m)
            | OutCol::F32(_, m) | OutCol::F64(_, m) => m.as_ref(),
            _ => None,
        }
    }
    fn text_width(v: &[String]) -> usize { v.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1) }
    /// (TFORM, row width in bytes, TDIM)
    fn format(&self) -> (String, usize, Option<String>) {
        match self {
            OutCol::Text(v, _) => { let w = Self::text_width(v); (format!("{w}A"), w, None) }
            OutCol::TextW(_, w) | OutCol::Bytes(_, w) => { let w = (*w).max(1); (format!("{w}A"), w, None) }
            OutCol::Bool(..) | OutCol::I8(_) => ("L".into(), 1, None),
            OutCol::U8(..) => ("B".into(), 1, None),
            OutCol::I16(..) => ("I".into(), 2, None),
            OutCol::I32(..) => ("J".into(), 4, None),
            OutCol::I64(..) => ("K".into(), 8, None),
            OutCol::F32(..) => ("E".into(), 4, None),
            OutCol::F64(..) => ("D".into(), 8, None),
            OutCol::F64Vec(_, w) => (format!("{w}D"), 8 * w, Some(format!("({w})"))),
            OutCol::F32Vec(_, w) => (format!("{w}E"), 4 * w, Some(format!("({w})"))),
        }
    }
    /// TNULL for masked integer columns (only when the column carries a mask).
    fn tnull(&self) -> Option<i64> {
        self.mask()?;
        match self {
            OutCol::U8(..) => Some(FILL as u8 as i64),
            OutCol::I16(..) => Some(FILL as i16 as i64),
            OutCol::I32(..) => Some(FILL as i32 as i64),
            OutCol::I64(..) => Some(FILL),
            _ => None,
        }
    }
    pub(crate) fn put(&self, i: usize, out: &mut Vec<u8>) -> Result<(), FitsError> {
        match self {
            OutCol::Text(v, m) => {
                let w = Self::text_width(v);
                let s = if masked(m, i) { "" } else { v[i].as_str() };
                if !s.is_ascii() {
                    return Err(FitsError::Value(format!("UnicodeEncodeError: 'ascii' codec can't encode {s:?}")));
                }
                let b = s.as_bytes();
                let at = out.len();
                out.extend_from_slice(b);
                out.extend(std::iter::repeat(0u8).take(w - b.len()));
                rstrip_inplace(&mut out[at..]);
            }
            OutCol::Bool(v, m) => out.push(if masked(m, i) || v[i] { b'T' } else { b'F' }),
            OutCol::I8(v) => out.push(if v[i] != 0 { b'T' } else { b'F' }),
            OutCol::U8(v, m) => out.push(if masked(m, i) { FILL as u8 } else { v[i] }),
            OutCol::I16(v, m) => out.extend((if masked(m, i) { FILL as i16 } else { v[i] }).to_be_bytes()),
            OutCol::I32(v, m) => out.extend((if masked(m, i) { FILL as i32 } else { v[i] }).to_be_bytes()),
            OutCol::I64(v, m) => out.extend((if masked(m, i) { FILL } else { v[i] }).to_be_bytes()),
            OutCol::F32(v, m) => out.extend((if masked(m, i) { f32::NAN } else { v[i] }).to_be_bytes()),
            OutCol::F64(v, m) => out.extend((if masked(m, i) { f64::NAN } else { v[i] }).to_be_bytes()),
            OutCol::F64Vec(v, w) => for x in &v[i * w..(i + 1) * w] { out.extend(x.to_be_bytes()); },
            OutCol::F32Vec(v, w) => for x in &v[i * w..(i + 1) * w] { out.extend(x.to_be_bytes()); },
            OutCol::TextW(v, w) => {
                let w = (*w).max(1);
                let s = v[i].as_str();
                if !s.is_ascii() {
                    return Err(FitsError::Value(format!("UnicodeEncodeError: 'ascii' codec can't encode {s:?}")));
                }
                if s.chars().count() > w { return Err(FitsError::Unsupported(format!("text {s:?} wider than U{w}"))); }
                let at = out.len();
                out.extend_from_slice(s.as_bytes());
                out.extend(std::iter::repeat(0u8).take(w - s.len()));
                rstrip_inplace(&mut out[at..]);
            }
            OutCol::Bytes(v, w) => {
                let w = (*w).max(1);
                let b = &v[i];
                if b.len() > w { return Err(FitsError::Unsupported(format!("bytes {b:?} wider than S{w}"))); }
                let at = out.len();
                out.extend_from_slice(b);
                out.extend(std::iter::repeat(0u8).take(w - b.len()));
                rstrip_inplace(&mut out[at..]);
            }
        }
        Ok(())
    }
}

/// astropy `fits.util._rstrip_inplace` on one fixed-width cell (`_scale_back_strings`, every BinTableHDU string
/// write): from the last character down to index 1 (index 0 is never touched), a space is turned into NUL while
/// every later character is NUL; the run test restarts at each position from `c[i] == 0` after the replacement.
fn rstrip_inplace(c: &mut [u8]) {
    let mut mask = true;
    for i in (1..c.len()).rev() {
        mask &= c[i] == b' ';
        if mask { c[i] = 0; }
        mask = c[i] == 0;
    }
}

fn card(k: &str, v: Value, c: &str) -> Card { Card::new(k, v, c) }

/// `fits.BinTableHDU(Table(cols), name=name)`: header and unpadded data bytes.
pub fn bintable_hdu(cols: &[(String, OutCol)], name: Option<&str>) -> Result<(Header, Vec<u8>), FitsError> {
    let nrows = cols.first().map_or(0, |c| c.1.len());
    if cols.iter().any(|c| c.1.len() != nrows) { return Err(FitsError::Value("Inconsistent data column lengths".into())); }
    let formats: Vec<(String, usize, Option<String>)> = cols.iter().map(|c| c.1.format()).collect();
    let naxis1: usize = formats.iter().map(|f| f.1).sum();
    let mut cards = vec![
        card("XTENSION", Value::Str("BINTABLE".into()), "binary table extension"),
        card("BITPIX", Value::Int(8), "array data type"),
        card("NAXIS", Value::Int(2), "number of array dimensions"),
        card("NAXIS1", Value::Int(naxis1 as i64), "length of dimension 1"),
        card("NAXIS2", Value::Int(nrows as i64), "length of dimension 2"),
        card("PCOUNT", Value::Int(0), "number of group parameters"),
        card("GCOUNT", Value::Int(1), "number of groups"),
        card("TFIELDS", Value::Int(cols.len() as i64), "number of table fields"),
    ];
    if let Some(n) = name { cards.push(card("EXTNAME", Value::Str(n.to_string()), "extension name")); }
    for (k, ((cname, col), (tform, _, tdim))) in cols.iter().zip(&formats).enumerate() {
        let j = k + 1;
        cards.push(card(&format!("TTYPE{j}"), Value::Str(cname.clone()), ""));
        cards.push(card(&format!("TFORM{j}"), Value::Str(tform.clone()), ""));
        if let Some(t) = col.tnull() { cards.push(card(&format!("TNULL{j}"), Value::Int(t), "")); }
        if let Some(d) = tdim { cards.push(card(&format!("TDIM{j}"), Value::Str(d.clone()), "")); }
    }
    let mut data = Vec::with_capacity(naxis1 * nrows);
    for i in 0..nrows { for (_, c) in cols { c.put(i, &mut data)?; } }
    Ok((Header { cards }, data))
}

/// The header of `fits.PrimaryHDU()` without data.
pub fn empty_primary_header() -> Header {
    Header { cards: vec![
        card("SIMPLE", Value::Bool(true), "conforms to FITS standard"),
        card("BITPIX", Value::Int(8), "array data type"),
        card("NAXIS", Value::Int(0), "number of array dimensions"),
        card("EXTEND", Value::Bool(true), ""),
    ] }
}

/// One HDU as written by `HDUList.writeto`: header blocks then data padded with NUL bytes.
pub fn hdu_bytes(header: &Header, data: &[u8]) -> Result<Vec<u8>, FitsError> {
    let mut out = header.tostring()?.into_bytes();
    out.extend_from_slice(data);
    let pad = (2880 - data.len() % 2880) % 2880;
    out.extend(std::iter::repeat(0u8).take(pad));
    Ok(out)
}

/// `fits.HDUList([PrimaryHDU(), *tables]).writeto(path, overwrite)`.
pub fn write_tables(path: &Path, tables: &[(Header, Vec<u8>)], overwrite: bool) -> Result<(), FitsError> {
    let mut out = hdu_bytes(&empty_primary_header(), &[])?;
    for (h, d) in tables { out.extend(hdu_bytes(h, d)?); }
    if path.exists() && !overwrite {
        return Err(FitsError::Os(format!("File {path:?} already exists. If you mean to replace it then use the argument \"overwrite=True\".")));
    }
    std::fs::write(path, out)?;
    Ok(())
}

/// `dap_core.split_fits_emission_hdus(table, ext_name, max_columns)`: one BinTableHDU per chunk of at most
/// `max_columns` columns (identifier columns repeated), int8 `fbound_*` and `degen_*` columns widened to int16, with the
/// NCHUNKS/CHUNK cards. Errors carry the Python exception text.
pub fn split_fits_emission_hdus(cols: &[(String, OutCol)], ext_name: &str, max_columns: i64)
                                -> Result<Vec<(Header, Vec<u8>)>, String> {
    if !(1..=999).contains(&max_columns) { return Err("ValueError: max_columns must be in 1..999".into()); }
    let names: Vec<&str> = cols.iter().map(|c| c.0.as_str()).collect();
    let ids: Vec<&str> = ["id", "id_fib", "fiberid", "ID"].into_iter().filter(|n| names.contains(n)).collect();
    if !ids.contains(&"id") { return Err(format!("KeyError: '{ext_name}: missing id column'")); }
    let capacity = max_columns - ids.len() as i64;
    if capacity < 1 { return Err("ValueError: No room for emission-line columns".into()); }
    let values: Vec<&str> = names.iter().copied().filter(|n| !ids.contains(n)).collect();
    let mut parts: Vec<Vec<&str>> = values.chunks(capacity as usize).map(|c| c.to_vec()).collect();
    if parts.is_empty() { parts.push(vec![]); }
    let get = |n: &str| cols.iter().find(|c| c.0 == n).unwrap().1.clone();
    let mut out = Vec::new();
    for (k, vc) in parts.iter().enumerate() {
        let idx = k + 1;
        let name = if idx == 1 { ext_name.to_string() } else { format!("{ext_name}{idx}") };
        let mut chunk: Vec<(String, OutCol)> = ids.iter().map(|n| (n.to_string(), get(n))).collect();
        for n in vc {
            let c = match get(n) {
                // dap_core split_fits_emission_hdus: fbound_ and (Python e6ffeb2) degen_ int8 columns are written as int16
                OutCol::I8(v) if n.starts_with("fbound_") || n.starts_with("degen_") => OutCol::I16(v.iter().map(|&x| x as i16).collect(), None),
                c => c,
            };
            chunk.push((n.to_string(), c));
        }
        let (mut h, d) = bintable_hdu(&chunk, Some(&name)).map_err(|e| format!("{e:?}"))?;
        h.set("NCHUNKS", Some(Value::Int(parts.len() as i64)), Some("Number of chunks for this emission table"), None, None).map_err(|e| format!("{e:?}"))?;
        h.set("CHUNK", Some(Value::Int(idx as i64)), Some("One-based emission-table chunk index"), None, None).map_err(|e| format!("{e:?}"))?;
        out.push((h, d));
    }
    Ok(out)
}

#[cfg(test)]
mod degen_flag_tests {
    use super::*;

    /// tests/test_degenerate_masked_core.py::test_flag_is_written_as_an_integer (Python e6ffeb2).
    #[test]
    fn flag_is_written_as_an_integer() {
        let cols = vec![("id".to_string(), OutCol::Text(vec!["a".into(); 5], None)),
                        ("degen_Hbeta_4861.36_best".to_string(), OutCol::I8(vec![0, 1, 2, 3, 4]))];
        let hdus = split_fits_emission_hdus(&cols, "BEST_ELINES_B", 999).unwrap();
        let (h, raw) = &hdus[0];
        let got = crate::pyfits::bintable_columns(h, raw).unwrap();
        let col = &got.iter().find(|c| c.0 == "degen_Hbeta_4861.36_best").unwrap().1;
        match col {
            crate::pyfits::Column::I16(v) => assert_eq!(v, &vec![0i16, 1, 2, 3, 4]),
            other => panic!("not int16: {other:?}"),
        }
    }
}
