//! `lvmdap/cube_io.py`: `_numeric_and_code`, `_make_parameter_hdu`.
use crate::strong_priority::{MCol, MData};

/// `_numeric_and_code(values)`: numeric/bool columns -> (float64 values with masked entries NaN, None); text
/// columns -> (1-based codes of the sorted distinct unmasked strings, NaN for masked rows; the sorted names).
pub fn numeric_and_code(col: &MCol) -> (Vec<f64>, Option<Vec<String>>) {
    let masked = |i: usize| col.mask.as_ref().is_some_and(|m| m[i]);
    let fill = |v: Vec<f64>| -> Vec<f64> { v.into_iter().enumerate().map(|(i, x)| if masked(i) { f64::NAN } else { x }).collect() };
    match &col.data {
        MData::F64(v) => (fill(v.clone()), None),
        MData::F32(v) => (fill(v.iter().map(|&x| x as f64).collect()), None),
        MData::I64(v) => (fill(v.iter().map(|&x| x as f64).collect()), None),
        MData::Bool(v) => (fill(v.iter().map(|&x| x as i32 as f64).collect()), None),
        MData::Str(v) => {
            let mut names: Vec<String> = v.iter().enumerate().filter(|(i, _)| !masked(*i)).map(|(_, s)| s.clone()).collect();
            names.sort();
            names.dedup();
            let codes = v.iter().enumerate().map(|(i, s)| {
                if masked(i) { f64::NAN } else { (names.iter().position(|n| n == s).unwrap() + 1) as f64 }
            }).collect();
            (codes, Some(names))
        }
    }
}

use crate::pyfits::{Card, Header, Image, Pixels, Value};
use crate::strong_priority::MTable;

/// One PLANE_INDEX row: (HDU, PLANE, PARAMETER, UNIT, ENCODING).
pub type PlaneRow = (String, usize, String, String, &'static str);
/// One CATEGORIES row: (HDU, PLANE, CODE, VALUE).
pub type CategoryRow = (String, usize, usize, String);

fn int_values(col: &crate::strong_priority::MCol) -> Result<Vec<i64>, String> {
    match &col.data {
        MData::I64(v) => Ok(v.clone()),
        MData::Bool(v) => Ok(v.iter().map(|&b| b as i64).collect()),
        MData::F64(v) => v.iter().map(|&x| if x.is_finite() { Ok(x.trunc() as i64) } else { Err("Unsupported: non-finite value cast to int".to_string()) }).collect(),
        MData::F32(v) => v.iter().map(|&x| if x.is_finite() { Ok(x.trunc() as i64) } else { Err("Unsupported: non-finite value cast to int".to_string()) }).collect(),
        MData::Str(_) => Err("Unsupported: text column cast to int".into()),
    }
}

fn subset(col: &crate::strong_priority::MCol, idx: &[usize]) -> crate::strong_priority::MCol {
    let data = match &col.data {
        MData::F64(v) => MData::F64(idx.iter().map(|&i| v[i]).collect()),
        MData::F32(v) => MData::F32(idx.iter().map(|&i| v[i]).collect()),
        MData::I64(v) => MData::I64(idx.iter().map(|&i| v[i]).collect()),
        MData::Bool(v) => MData::Bool(idx.iter().map(|&i| v[i]).collect()),
        MData::Str(v) => MData::Str(idx.iter().map(|&i| v[i].clone()).collect()),
    };
    crate::strong_priority::MCol { name: col.name.clone(), data, mask: col.mask.as_ref().map(|m| idx.iter().map(|&i| m[i]).collect()) }
}

/// `_make_parameter_hdu(name, table, xpix, ypix, full_nx, full_ny, celestial, coeffs=...)`.
/// `units[i]` is `str(table.columns[i].unit)` or None. Returns the ImageHDU (header and big-endian float64 data
/// as written in an HDUList) when there is one, with the PLANE_INDEX and CATEGORIES rows. Pixel coordinates must
/// lie inside the map (Python would wrap negative ones or raise IndexError).
pub fn make_parameter_hdu(name: &str, table: Option<&MTable>, units: &[Option<String>], xpix: &[i64], ypix: &[i64], full_nx: usize,
                          full_ny: usize, celestial: &Header, coeffs: bool)
                          -> Result<(Option<(Header, Vec<u8>)>, Vec<PlaneRow>, Vec<CategoryRow>), String> {
    let table = match table { Some(t) if t.len > 0 => t, _ => return Ok((None, vec![], vec![])) };
    let columns = table.colnames();
    let col = |c: &str| table.get(c).ok_or_else(|| format!("KeyError: '{c}'"));
    let mut fields: Vec<(usize, Option<i64>)> = Vec::new();
    if coeffs {
        for key in ["id_fib", "rsp"] {
            if !columns.contains(&key) { return Err(format!("KeyError: 'COEFFS requires {key} to map template rows'")); }
        }
        let mut ids = int_values(col("rsp")?)?;
        ids.sort();
        ids.dedup();
        for t in ids {
            for (j, c) in columns.iter().enumerate() {
                if !["id_fib", "rsp", "id", "ID", "fiberid"].contains(c) { fields.push((j, Some(t))); }
            }
        }
    } else {
        if table.len != xpix.len() { return Err(format!("ValueError: {name}: {} rows, expected {}", table.len, xpix.len())); }
        fields = (0..columns.len()).map(|j| (j, None)).collect();
    }
    if fields.is_empty() { return Ok((None, vec![], vec![])); }
    let plane = full_ny * full_nx;
    let mut result = vec![f64::NAN; fields.len() * plane];
    let (mut catalogue, mut categories) = (Vec::new(), Vec::new());
    let (mut fiber_indices, mut rss_template) = (Vec::new(), Vec::new());
    if coeffs {
        fiber_indices = int_values(col("id_fib")?)?;
        if fiber_indices.iter().any(|&f| f < 0 || f as usize >= xpix.len()) {
            return Err("ValueError: COEFFS id_fib contains out-of-range RSS row index".into());
        }
        rss_template = int_values(col("rsp")?)?;
    }
    let pixel = |x: i64, y: i64| -> Result<usize, String> {
        if x < 0 || y < 0 || x as usize >= full_nx || y as usize >= full_ny { return Err("Unsupported: spaxel outside the map".into()); }
        Ok(y as usize * full_nx + x as usize)
    };
    for (k, &(j, template)) in fields.iter().enumerate() {
        let c = &table.cols[j];
        let codes = match template {
            None => {
                let (values, codes) = numeric_and_code(c);
                for (i, v) in values.into_iter().enumerate() { result[k * plane + pixel(xpix[i], ypix[i])?] = v; }
                codes
            }
            Some(t) => {
                let indices: Vec<usize> = (0..table.len).filter(|&i| rss_template[i] == t).collect();
                let fi: Vec<usize> = indices.iter().map(|&i| fiber_indices[i] as usize).collect();
                let mut seen = fi.clone();
                seen.sort();
                seen.dedup();
                if seen.len() != fi.len() { return Err(format!("ValueError: Duplicate COEFFS fiber/template pair: {t}")); }
                let (values, codes) = numeric_and_code(&subset(c, &indices));
                for (v, &f) in values.into_iter().zip(&fi) { result[k * plane + pixel(xpix[f], ypix[f])?] = v; }
                codes
            }
        };
        let label = match template { None => c.name.clone(), Some(t) => format!("{}@rsp={t}", c.name) };
        catalogue.push((name.to_string(), k, label, units[j].clone().unwrap_or_default(), if codes.is_some() { "CATEGORY" } else { "NUMERIC" }));
        if let Some(codes) = codes {
            categories.extend(codes.into_iter().enumerate().map(|(i, v)| (name.to_string(), k, i + 1, v)));
        }
    }
    let fe = |e: crate::pyfits::FitsError| format!("{e:?}");
    let mut h = celestial.clone();
    h.setitem("WCSAXES", Value::Int(3)).map_err(fe)?;
    h.setitem("CTYPE3", Value::Str("PARAM".into())).map_err(fe)?;
    h.setitem("CRVAL3", Value::Float(0.0)).map_err(fe)?;
    h.setitem("CRPIX3", Value::Float(1.0)).map_err(fe)?;
    h.setitem("CDELT3", Value::Float(1.0)).map_err(fe)?;
    h.setitem("NPLANE", Value::Int(fields.len() as i64)).map_err(fe)?;
    for (k, &(j, template)) in fields.iter().enumerate() {
        h.set(&format!("NAME_{k}"), Some(Value::Str(table.cols[j].name.clone())), Some("Original DAP table column"), None, None).map_err(fe)?;
        if let Some(t) = template { h.set(&format!("RSP_{k}"), Some(Value::Int(t)), Some("RSP template index"), None, None).map_err(fe)?; }
    }
    h.append(Card::new("COMMENT", Value::Str("Axis 3 is parameter index; see PLANE_INDEX extension".into()), ""), false, false);
    let img = Image { shape: vec![fields.len(), full_ny, full_nx], pixels: Pixels::F64(result) };
    let header = crate::production_products::new_hdu_header(false, Some(&h), &img, Some(&name.to_uppercase()))?;
    Ok((Some((header, crate::production_products::image_bytes(&img))), catalogue, categories))
}
