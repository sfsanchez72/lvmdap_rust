//! `dap_clean_st_mw.write_clean_frame`: write a copy of the original lvmSFrame with the cleaned flux and errors in
//! the DAP-selected rows (science fibres with `fibstatus == 0`, inside `ny_range`) and columns (`nx_range`).
//!
//! The reference opens the file with astropy (`memmap=False`), assigns `image[np.ix_(rows, columns)] = flux`, and
//! the IVAR / ERROR / ERR cells in the same way, then calls `writeto(overwrite=True)`. astropy writes the unmodified
//! headers and data back unchanged. The modified float images are written big-endian in their own dtype (the
//! float64 values are cast as NumPy does). This port therefore copies the original bytes and patches the selected
//! cells; the replay checks the whole output file byte for byte.
use crate::pyfits::{bintable_columns, read_hdus_raw, Column, Header, Value};

/// A Python `slice(start, stop[, step])` given as `ny_range` / `nx_range`.
#[derive(Clone, Copy, Debug)]
pub struct PySlice { pub start: Option<i64>, pub stop: Option<i64>, pub step: Option<i64> }

impl PySlice {
    /// `np.arange(n)[slice]`.
    fn indices(&self, n: usize) -> Result<Vec<usize>, String> {
        let n = n as i64;
        let step = self.step.unwrap_or(1);
        if step == 0 { return Err("ValueError: slice step cannot be zero".into()); }
        let clamp = |v: i64, lo: i64, hi: i64| v.max(lo).min(hi);
        let norm = |v: Option<i64>, default: i64, lo: i64, hi: i64| match v { None => default, Some(x) => clamp(if x < 0 { x + n } else { x }, lo, hi) };
        let (start, stop) = if step > 0 { (norm(self.start, 0, 0, n), norm(self.stop, n, 0, n)) } else { (norm(self.start, n - 1, -1, n - 1), norm(self.stop, -1, -1, n - 1)) };
        let mut out = Vec::new();
        let mut i = start;
        while (step > 0 && i < stop) || (step < 0 && i > stop) { out.push(i as usize); i += step; }
        Ok(out)
    }
}

/// Byte offsets of each HDU's data in the file: (data start, data length without padding).
fn data_spans(bytes: &[u8]) -> Result<Vec<(usize, usize)>, String> {
    let mut spans = Vec::new();
    let mut pos = 0usize;
    while pos + 2880 <= bytes.len() {
        let mut cards: Vec<&[u8]> = Vec::new();
        let mut end = None;
        let mut p = pos;
        while p + 2880 <= bytes.len() && end.is_none() {
            for c in bytes[p..p + 2880].chunks(80) {
                if c.starts_with(b"END") && c[3..].iter().all(|&b| b == b' ') { end = Some(()); break; }
                cards.push(c);
            }
            p += 2880;
        }
        if end.is_none() { return Err("Unsupported: header without END".into()); }
        let int = |k: &str| -> Option<i64> {
            cards.iter().find(|c| c.len() >= 10 && std::str::from_utf8(&c[..8]).map(|s| s.trim_end() == k).unwrap_or(false) && &c[8..10] == b"= ")
                .and_then(|c| std::str::from_utf8(&c[10..]).ok()).and_then(|v| v.split('/').next()).and_then(|v| v.trim().parse().ok())
        };
        let bitpix = int("BITPIX").ok_or("Unsupported: no BITPIX")?;
        let naxis = int("NAXIS").ok_or("Unsupported: no NAXIS")?;
        let mut n: i64 = if naxis == 0 { 0 } else { 1 };
        for k in 1..=naxis { n *= int(&format!("NAXIS{k}")).ok_or("Unsupported: no NAXISn")?; }
        let (pc, gc) = (int("PCOUNT").unwrap_or(0), int("GCOUNT").unwrap_or(1));
        let len = (bitpix.unsigned_abs() as i64 / 8 * gc * (pc + n)) as usize;
        spans.push((p, len));
        pos = p + len.div_ceil(2880) * 2880;
    }
    Ok(spans)
}

fn extname(h: &Header, k: usize) -> String {
    match h.get("EXTNAME") { Some(Value::Str(s)) => s.trim_end().to_uppercase(), _ => if k == 0 { "PRIMARY".into() } else { String::new() } }
}

fn text_col(h: &Header, raw: &[u8], name: &str) -> Result<Vec<String>, String> {
    let int = |k: &str| match h.get(k) { Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v as usize), _ => Err(format!("Unsupported: {k}")) };
    let (row, nrows, nf) = (int("NAXIS1")?, int("NAXIS2")?, int("TFIELDS")?);
    let mut off = 0usize;
    for k in 1..=nf {
        let ttype = match h.get(&format!("TTYPE{k}")) { Some(Value::Str(s)) => s.trim_end().to_string(), _ => String::new() };
        let form = match h.get(&format!("TFORM{k}")) { Some(Value::Str(s)) => s.trim().to_string(), _ => return Err("Unsupported: TFORM".into()) };
        let split = form.find(|c: char| c.is_ascii_alphabetic()).ok_or("Unsupported: TFORM")?;
        let repeat: usize = if split == 0 { 1 } else { form[..split].parse().map_err(|_| "Unsupported: TFORM")? };
        let code = form.as_bytes()[split];
        let size = match code { b'L' | b'B' | b'A' => 1, b'I' => 2, b'J' | b'E' => 4, b'K' | b'D' => 8, _ => return Err(format!("Unsupported: TFORM {form}")) };
        if ttype == name {
            if code != b'A' { return Err(format!("Unsupported: {name} is not a string column")); }
            return Ok((0..nrows).map(|r| String::from_utf8_lossy(&raw[r * row + off..r * row + off + repeat])
                .trim_end_matches(|c: char| c == '\0' || c.is_ascii_whitespace()).to_string()).collect());
        }
        off += repeat * size;
    }
    Err(format!("KeyError: \"Key '{name}' does not exist.\""))
}

fn int_col(cols: &[(String, Column)], name: &str) -> Result<Vec<i64>, String> {
    match cols.iter().find(|c| c.0 == name).map(|c| &c.1) {
        Some(Column::I64(v)) => Ok(v.clone()),
        Some(Column::I32(v)) => Ok(v.iter().map(|&x| x as i64).collect()),
        Some(Column::I16(v)) => Ok(v.iter().map(|&x| x as i64).collect()),
        Some(Column::U8(v)) => Ok(v.iter().map(|&x| x as i64).collect()),
        Some(_) => Err(format!("Unsupported: non-integer column {name}")),
        None => Err(format!("KeyError: \"Key '{name}' does not exist.\"")),
    }
}

fn num(v: Option<&Value>) -> Option<(f64, bool)> {
    match v {
        Some(Value::Int(i) | Value::NpInt(i)) => Some((*i as f64, true)),
        Some(Value::Bool(b)) => Some((*b as i64 as f64, true)),
        Some(Value::Float(f) | Value::NpFloat(f)) => Some((*f, false)),
        _ => None,
    }
}

/// `write_clean_frame(original, destination, pt, flux, error, wave, nx_range, ny_range)`.
/// - `pt_exposure`/`pt_fiberid` are `pt['exposure']` / `pt['fiberid']`.
/// - `flux`/`error` are (rows, columns) of the selection.
#[allow(clippy::too_many_arguments)]
pub fn write_clean_frame(original: &str, destination: &str, pt_exposure: &[f64], pt_fiberid: &[i64], flux: &[Vec<f64>],
                         error: &[Vec<f64>], wave: &[f64], nx_range: Option<PySlice>, ny_range: Option<PySlice>) -> Result<(), String> {
    let bytes = std::fs::read(original).map_err(|e| format!("FileNotFoundError: {e}"))?;
    let hdus = read_hdus_raw(std::path::Path::new(original)).map_err(|e| format!("Unsupported: FITS read: {e:?}"))?;
    let spans = data_spans(&bytes)?;
    if spans.len() != hdus.len() { return Err("Unsupported: HDU scan mismatch".into()); }
    let names: Vec<String> = hdus.iter().enumerate().map(|(k, (h, _))| extname(h, k)).collect();
    let find = |n: &str| names.iter().position(|x| x == n).ok_or_else(|| format!("KeyError: \"Extension '{n}' not found.\""));
    let ks = find("SLITMAP")?;
    let kf = find("FLUX")?;
    let (sh, sraw) = &hdus[ks];
    let fh = &hdus[kf].0;
    let dim = |h: &Header, k: &str| match h.get(k) { Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v as usize), _ => Err(format!("Unsupported: {k}")) };
    let nslit = dim(sh, "NAXIS2")?;
    let (ncol, nrow) = (dim(fh, "NAXIS1")?, dim(fh, "NAXIS2")?);
    if nslit != nrow { return Err("ValueError: Original FLUX and SLITMAP have different row counts".into()); }
    let h0 = &hdus[0].0;
    let exposure = h0.get("EXPOSURE").or_else(|| h0.get("EXPNUM"));
    let exposure = match exposure {
        None => None,
        Some(Value::Int(i) | Value::NpInt(i)) => Some(*i as f64),
        Some(Value::Bool(b)) => Some(*b as i64 as f64),
        Some(Value::Float(f) | Value::NpFloat(f)) => {
            if !f.is_finite() { return Err("ValueError: cannot convert float NaN to integer".into()); }
            Some(f.trunc())
        }
        Some(_) => return Err("Unsupported: non-numeric EXPOSURE".into()),
    };
    if exposure.is_none() || !pt_exposure.iter().all(|&e| Some(e) == exposure) {
        return Err("ValueError: Original lvmSFrame exposure does not match the DAP pointing table".into());
    }
    let mut candidates: Vec<usize> = (0..nslit).collect();
    if let Some(s) = ny_range { candidates = s.indices(nslit)?.into_iter().map(|k| candidates[k]).collect(); }
    let cols = bintable_columns(sh, sraw).map_err(|e| format!("Unsupported: SLITMAP: {e:?}"))?;
    let tt = text_col(sh, sraw, "targettype")?;
    let fstat = int_col(&cols, "fibstatus")?;
    let fid = int_col(&cols, "fiberid")?;
    let rows: Vec<usize> = candidates.into_iter().filter(|&r| tt[r] == "science" && fstat[r] == 0).collect();
    if rows.len() != pt_fiberid.len() || rows.iter().zip(pt_fiberid).any(|(&r, &f)| fid[r] != f) {
        return Err("ValueError: Original lvmSFrame fiber order does not match the DAP pointing table".into());
    }
    let mut columns: Vec<usize> = (0..ncol).collect();
    if let Some(s) = nx_range { columns = s.indices(ncol)?; }
    let wh = if fh.contains("CRVAL1") { fh } else { h0 };
    let (c0, i0) = num(wh.get("CRVAL1")).ok_or("KeyError: \"Keyword 'CRVAL1' not found.\"")?;
    let (cd, i1) = num(wh.get("CDELT1")).ok_or("KeyError: \"Keyword 'CDELT1' not found.\"")?;
    let mut full: Vec<f64> = (0..ncol).map(|k| c0 + k as f64 * cd).collect();
    let sel: Vec<f64> = columns.iter().map(|&k| full[k]).collect();
    if crate::npcompat::np_median(&sel) < 1.0 {
        if i0 && i1 { return Err("UFuncTypeError: Cannot cast ufunc 'multiply' output from dtype('float64') to dtype('int64') with casting rule 'same_kind'".into()); }
        for v in full.iter_mut() { *v *= 10e9; }
    }
    if ncol < 2 { return Err("IndexError: index 1 is out of bounds for axis 0 with size 1".into()); }
    let atol = (full[1] - full[0]).abs() * 1e-4;
    let close = |a: f64, b: f64| if a.is_infinite() || b.is_infinite() { a == b } else { (a - b).abs() <= atol };
    if columns.len() != wave.len() || !columns.iter().zip(wave).all(|(&k, &w)| close(full[k], w)) {
        return Err("ValueError: Original lvmSFrame wavelength selection does not match the DAP MODEL".into());
    }
    let kiv = names.iter().position(|n| n == "IVAR");
    let kerr: Vec<usize> = ["ERROR", "ERR"].iter().filter_map(|n| names.iter().position(|x| x == n)).collect();
    if kiv.is_none() && !names.iter().any(|n| n == "ERROR") {
        return Err("ValueError: Original lvmSFrame has no IVAR or ERROR extension used by the DAP".into());
    }
    let shape_ok = |a: &[Vec<f64>]| a.len() == rows.len() && a.iter().all(|r| r.len() == columns.len());
    if !shape_ok(flux) || !shape_ok(error) { return Err("Unsupported: broadcast assignment shape".into()); }
    let mut out = bytes.clone();
    let mut patch = |k: usize, vals: &dyn Fn(usize, usize) -> f64| -> Result<(), String> {
        let h = &hdus[k].0;
        if h.contains("BZERO") || h.contains("BSCALE") { return Err("Unsupported: scaled image".into()); }
        let bitpix = match h.get("BITPIX") { Some(Value::Int(v) | Value::NpInt(v)) => *v, _ => 0 };
        let (w, nc) = (dim(h, "NAXIS1")?, dim(h, "NAXIS1")?);
        let _ = w;
        if dim(h, "NAXIS2")? != nrow || nc != ncol { return Err("Unsupported: extension shape differs from FLUX".into()); }
        let start = spans[k].0;
        for (a, &r) in rows.iter().enumerate() {
            for (b, &c) in columns.iter().enumerate() {
                let v = vals(a, b);
                match bitpix {
                    -32 => { let o = start + (r * ncol + c) * 4; out[o..o + 4].copy_from_slice(&(v as f32).to_be_bytes()); }
                    -64 => { let o = start + (r * ncol + c) * 8; out[o..o + 8].copy_from_slice(&v.to_be_bytes()); }
                    _ => return Err(format!("Unsupported: BITPIX {bitpix} image")),
                }
            }
        }
        Ok(())
    };
    patch(kf, &|a, b| flux[a][b])?;
    if let Some(k) = kiv {
        patch(k, &|a, b| { let e = error[a][b]; if e.is_finite() && e > 0.0 { 1.0 / (e * e) } else { 0.0 } })?;
    }
    for k in kerr { patch(k, &|a, b| error[a][b])?; }
    std::fs::write(destination, out).map_err(|e| format!("OSError: {e}"))
}
