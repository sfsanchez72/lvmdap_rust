//! `_cmdline/cube_gen.py::read_frame(path)`: the SFrame checks and the `Frame` fields (header copy, usable science
//! rows, ICRS positions, rest wavelength grid, heliocentric factor, flux unit, wavelength type).
//!
//! astropy pieces replicated:
//! - HDU lookup by EXTNAME (case-insensitive) and image shapes from NAXISn.
//! - SLITMAP columns as `Table` exposes them (`bin_frame::read_slitmap`).
//! - `SkyCoord(ra, dec, unit=deg)`: RA is a `Longitude` wrapped at 360 deg. If any value is outside [0, 360),
//!   every value becomes `ra - (ra // 360) * 360`, followed by the two rounding fix-ups of `Longitude._wrap_at`.
//! - Units: only the unit strings for which astropy conversion is the identity are accepted. The grid and WAVE
//!   unit is `Angstrom` (or absent). The FLUX `BUNIT` is `erg / (Angstrom s cm2)`, whose `str(u.Unit(...))` is
//!   itself. Any other unit is refused (`Unsupported`), because astropy.units parsing and scaling are not ported.
//! - The WAVE tolerance is `np.spacing` in the stored dtype (float32 for LVM).
//!
//! Errors are the reference ValueError texts, prefixed with the path as `f'{path}'` prints it.

use crate::bin_frame::{read_slitmap, scol_f64, SCol};
use crate::pyfits::{read_hdus_raw, Header, Value};
use std::path::Path;

pub const C_KMS: f64 = 299792.458;
const SPECTRAL_IMAGES: [&str; 5] = ["FLUX", "IVAR", "MASK", "LSF", "SKY"];
const FLUX_UNITS: [&str; 1] = ["erg / (Angstrom s cm2)"];

#[derive(Clone, Debug)]
pub struct Frame {
    pub path: String,
    pub header: Header,
    pub rows: Vec<usize>,
    pub ra: Vec<f64>,
    pub dec: Vec<f64>,
    pub wave: Vec<f64>,
    pub shift: f64,
    pub flux_unit: String,
    pub wave_type: String,
}

impl Frame {
    pub fn cube_frame(&self) -> crate::cube_resample::CubeFrame {
        crate::cube_resample::CubeFrame { path: self.path.clone(), rows: self.rows.clone(), wave: self.wave.clone(),
                                          shift: self.shift, flux_unit: self.flux_unit.clone() }
    }
}

fn int_key(h: &Header, k: &str) -> Option<i64> { match h.get(k) { Some(Value::Int(v) | Value::NpInt(v)) => Some(*v), _ => None } }

fn num(h: &Header, k: &str) -> Result<Option<f64>, String> {
    match h.get(k) {
        None => Ok(None),
        Some(Value::Int(v) | Value::NpInt(v)) => Ok(Some(*v as f64)),
        Some(Value::Float(v) | Value::NpFloat(v)) => Ok(Some(*v)),
        Some(v) => Err(format!("Unsupported: non-numeric {k} = {v:?}")),
    }
}

/// `str` header value, `None` when absent.
fn text(h: &Header, k: &str) -> Result<Option<String>, String> {
    match h.get(k) {
        None => Ok(None),
        // astropy strips the trailing blanks of a string value
        Some(Value::Str(s)) => Ok(Some(s.trim_end_matches(' ').to_string())),
        Some(v) => Err(format!("Unsupported: non-string {k} = {v:?}")),
    }
}

/// Shape as astropy reports it (NAXISn reversed).
fn shape(h: &Header) -> Vec<usize> {
    let n = int_key(h, "NAXIS").unwrap_or(0);
    (1..=n).rev().map(|i| int_key(h, &format!("NAXIS{i}")).unwrap_or(0) as usize).collect()
}

/// `np.spacing(np.float32(x))` for x >= 0, as float64.
fn spacing_f32(x: f32) -> f64 {
    if !x.is_finite() { return f64::NAN; }
    let next = f32::from_bits(x.to_bits() + 1);
    (next - x) as f64
}

fn spacing_f64(x: f64) -> f64 {
    if !x.is_finite() { return f64::NAN; }
    f64::from_bits(x.to_bits() + 1) - x
}

/// NumPy float64 `floor_divide` (npy_divmod's quotient).
pub(crate) fn np_floor_divide(a: f64, b: f64) -> f64 {
    let m = a % b;
    if b == 0.0 { return a / b; }
    let mut div = (a - m) / b;
    if m != 0.0 && ((b < 0.0) != (m < 0.0)) { div -= 1.0; }
    if div != 0.0 {
        let mut f = div.floor();
        if div - f > 0.5 { f += 1.0; }
        f
    } else {
        0.0f64.copysign(a / b)
    }
}

/// `read_frame(path)`.
pub fn read_frame(path: &Path) -> Result<Frame, String> {
    let p = path.to_string_lossy().into_owned();
    if !path.exists() {
        return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: {}", crate::dap_models::py_repr_str(&p)));
    }
    let hdus = read_hdus_raw(path).map_err(|e| format!("Unsupported: {e:?}"))?;
    let name_of = |i: usize| -> String {
        if i == 0 { return "PRIMARY".into(); }
        match hdus[i].0.get("EXTNAME") { Some(Value::Str(s)) => s.trim().to_uppercase(), _ => String::new() }
    };
    let find = |n: &str| (0..hdus.len()).find(|&i| name_of(i) == n);
    let names = ["FLUX", "IVAR", "MASK", "LSF", "SKY", "WAVE", "SLITMAP"];
    let missing: Vec<&str> = names.iter().copied().filter(|n| find(n).is_none()).collect();
    if !missing.is_empty() { return Err(format!("ValueError: {p}: missing HDUs {}", missing.join(", "))); }
    let ix = |n: &str| find(n).unwrap();
    let shp = shape(&hdus[ix("FLUX")].0);
    if shp.len() != 2 || SPECTRAL_IMAGES.iter().any(|n| shape(&hdus[ix(n)].0) != shp) {
        return Err(format!("ValueError: {p}: expected equally shaped two-dimensional SFrame images"));
    }
    let (sh, sraw) = &hdus[ix("SLITMAP")];
    if !matches!(sh.get("XTENSION"), Some(Value::Str(s)) if s.trim() == "BINTABLE") { return Err("Unsupported: SLITMAP is not a BINTABLE".into()); }
    let slit = read_slitmap(sh, sraw)?;
    let col = |n: &str| slit.iter().find(|(k, _)| k == n).map(|(_, c)| c).ok_or_else(|| format!("Unsupported: SLITMAP column {n} missing"));
    let nrows = int_key(sh, "NAXIS2").unwrap_or(0) as usize;
    if nrows != shp[0] { return Err(format!("ValueError: {p}: FLUX rows and SLITMAP rows differ")); }
    let (rc, dc) = (col("ra")?, col("dec")?);
    let ra: Vec<f64> = (0..nrows).map(|i| scol_f64(rc, i)).collect::<Option<_>>().ok_or("Unsupported: text ra column")?;
    let dec: Vec<f64> = (0..nrows).map(|i| scol_f64(dc, i)).collect::<Option<_>>().ok_or("Unsupported: text dec column")?;
    let tt = match col("targettype")? { SCol::Text(v, _) => v.clone(), _ => return Err("Unsupported: non-text targettype".into()) };
    if tt.iter().any(|s| !s.is_ascii()) { return Err("Unsupported: non-ASCII targettype".into()); }
    let fs = col("fibstatus")?;
    let mut rows = Vec::new();
    for i in 0..nrows {
        let science = tt[i].trim_matches(|c: char| crate::py_textio::py_isspace(c)).to_lowercase() == "science";
        let st = scol_f64(fs, i).ok_or("Unsupported: text fibstatus")?;
        if science && st == 0.0 && ra[i].is_finite() && dec[i].is_finite() && dec[i].abs() <= 90.0 { rows.push(i); }
    }
    if rows.is_empty() { return Err(format!("ValueError: {p}: no usable science fibers")); }
    let header = hdus[0].0.clone();
    let fh = &hdus[ix("FLUX")].0;
    let (wh, wraw) = &hdus[ix("WAVE")];
    let wshape = shape(wh);
    let n = shp[1];
    if wshape != [n] || n < 2 { return Err(format!("ValueError: {p}: WAVE must have one sample per spectral column")); }
    if wh.contains("BZERO") || wh.contains("BSCALE") { return Err("Unsupported: scaled WAVE".into()); }
    let stored: Vec<(f64, f64)> = match int_key(wh, "BITPIX") {
        Some(-32) => wraw.chunks_exact(4).take(n).map(|b| { let v = f32::from_be_bytes(b.try_into().unwrap()); (v as f64, spacing_f32(v.abs())) }).collect(),
        Some(-64) => wraw.chunks_exact(8).take(n).map(|b| { let v = f64::from_be_bytes(b.try_into().unwrap()); (v, spacing_f64(v.abs())) }).collect(),
        Some(32) => wraw.chunks_exact(4).take(n).map(|b| (i32::from_be_bytes(b.try_into().unwrap()) as f64, 0.0)).collect(),
        _ => return Err("Unsupported: WAVE dtype".into()),
    };
    let spec = if fh.contains("CRVAL1") { fh } else { &header };
    if !spec.contains("CRVAL1") || !spec.contains("CDELT1") {
        return Err(format!("ValueError: {p}: wavelength header needs CRVAL1 and CDELT1"));
    }
    let grid_unit = text(spec, "CUNIT1")?.filter(|s| !s.is_empty()).unwrap_or_else(|| "Angstrom".into());
    if grid_unit != "Angstrom" { return Err(format!("Unsupported: CUNIT1 {grid_unit:?} (astropy.units conversion not ported)")); }
    let wave_unit = text(wh, "BUNIT")?.filter(|s| !s.is_empty()).unwrap_or_else(|| grid_unit.clone());
    if wave_unit != "Angstrom" { return Err(format!("Unsupported: WAVE BUNIT {wave_unit:?} (astropy.units conversion not ported)")); }
    let crval = num(spec, "CRVAL1")?.unwrap();
    let cdelt = num(spec, "CDELT1")?.unwrap();
    let crpix = num(spec, "CRPIX1")?.unwrap_or(1.0);
    let wave: Vec<f64> = (1..=n).map(|i| crval + (i as f64 - crpix) * cdelt).collect();
    if !wave.iter().all(|v| v.is_finite()) || !wave.windows(2).all(|w| w[1] - w[0] > 0.0) {
        return Err(format!("ValueError: {p}: the wavelength grid must be finite, increasing and linear"));
    }
    if !stored.iter().zip(&wave).all(|(&(s, tol), &g)| (s - g).abs() <= tol) {
        return Err(format!("ValueError: {p}: WAVE disagrees with the wavelength header beyond its stored precision"));
    }
    let wave_type = text(fh, "CTYPE1")?.unwrap_or_else(|| "WAVE".into());
    let wave_type = wave_type.trim_matches(|c: char| crate::py_textio::py_isspace(c)).to_uppercase();
    if wave_type != "WAVE" && wave_type != "AWAV" { return Err(format!("ValueError: {p}: unsupported wavelength type {wave_type}")); }
    let correction = header.get("WAVE HELIORV_SCI").or_else(|| header.get("HELIORV_SCI")).or_else(|| header.get("HVCOR"));
    let specsys = match text(fh, "SPECSYS")? { Some(s) => s, None => text(&header, "SPECSYS")?.unwrap_or_default() };
    let specsys = specsys.trim_matches(|c: char| crate::py_textio::py_isspace(c)).to_uppercase();
    let shift = if specsys == "HELIOCEN" {
        1.0
    } else {
        let c = match correction {
            None => None,
            Some(Value::Int(v) | Value::NpInt(v)) => Some(*v as f64),
            Some(Value::Float(v) | Value::NpFloat(v)) => Some(*v),
            Some(Value::Bool(b)) => Some(*b as i64 as f64),
            Some(Value::Str(s)) => { let s = s.trim_end_matches(' '); Some(crate::set_dap_redshift::str_float(s)?
                .ok_or_else(|| format!("ValueError: could not convert string to float: {}", crate::dap_models::py_repr_str(s)))?) }
            Some(Value::Undefined) => return Err("TypeError: float() argument must be a string or a real number, not 'Undefined'".into()),
        };
        match c {
            Some(v) if v.is_finite() => 1.0 + v / C_KMS,
            _ => return Err(format!("ValueError: {p}: no finite heliocentric velocity correction")),
        }
    };
    if shift <= 0.0 { return Err(format!("ValueError: {p}: invalid heliocentric velocity correction")); }
    let bunit = match fh.get("BUNIT") {
        None | Some(Value::Undefined) => None,
        Some(Value::Str(s)) if s.trim_end_matches(' ').is_empty() => None,
        Some(Value::Bool(false)) | Some(Value::Int(0)) | Some(Value::NpInt(0)) => None,
        Some(Value::Float(v) | Value::NpFloat(v)) if *v == 0.0 => None,
        Some(Value::Str(s)) => Some(s.trim_end_matches(' ').to_string()),
        Some(v) => return Err(format!("Unsupported: BUNIT {v:?}")),
    };
    let bunit = bunit.ok_or_else(|| format!("ValueError: {p}: missing FLUX BUNIT"))?;
    if !FLUX_UNITS.contains(&bunit.as_str()) { return Err(format!("Unsupported: FLUX BUNIT {bunit:?} (astropy.units parsing not ported)")); }
    let mut ra_r: Vec<f64> = rows.iter().map(|&i| ra[i]).collect();
    let dec_r: Vec<f64> = rows.iter().map(|&i| dec[i]).collect();
    // Longitude._wrap_at(360 deg): wrap_angle_floor = 0, a360 = 360
    if ra_r.iter().any(|&v| v < 0.0 || v >= 360.0) {
        for v in ra_r.iter_mut() { let wraps = np_floor_divide(*v - 0.0, 360.0); *v -= wraps * 360.0; }
        for v in ra_r.iter_mut() { if *v >= 360.0 { *v -= 360.0; } }
        for v in ra_r.iter_mut() { if *v < 0.0 { *v += 360.0; } }
    }
    Ok(Frame { path: p, header, rows, ra: ra_r, dec: dec_r, wave, shift, flux_unit: bunit, wave_type })
}
