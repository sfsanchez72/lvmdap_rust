//! Exact translation of `lvmdap.cube_io.load_3dcubegen_cube` (LVM-DAP 2.1.6, 8d55494, `lvmdap/cube_io.py:172-436`).
//!
//! Statement order, error messages, dtypes and printed lines follow the reference. The printed lines are returned in
//! `log`, in print order.
//!
//! Plain (non-`LVMCUBE`) cubes: `wcs.celestial.all_pix2world` through fits-well (feature `wcs`, owner decision of
//! 24 Dec 2026; within 1e-8 arcsec of astropy), with the WCSLIB `wcssub` axis order and status-13 error and the
//! `celset` latp error of `WCS(header)`. CUNIT3/BUNIT: a fixed list of astropy units with their `_to(u.AA)` scales and
//! the WCSLIB `wcs_units` errors probed for a WAVE axis.
//!
//! Refused (`Unsupported`), each logged in port/discrepancies.md:
//! * unit spellings outside that list, CTYPE3 other than WAVE/AWAV/absent;
//! * CTYPE forms whose WCSLIB `has_celestial` result is not decided by the celestial pair rule below;
//! * scaled images (BSCALE/BZERO/BLANK), and header values whose Python `float()`/`int()` would parse a string.
use crate::pyfits::{read_hdus, Card, Header, Hdu, Pixels, Value};
use crate::pt_tables::{GCol, GTable};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub enum PtCol { I64(Vec<i64>), I32(Vec<i32>), F64(Vec<f64>), Bool(Vec<bool>) }

#[derive(Clone, Debug)]
pub struct CubeRss {
    pub wave: Vec<f64>,
    /// (n_spaxel, n_wave), C order.
    pub rss_flux: Vec<f64>,
    pub rss_error: Vec<f64>,
    pub rss_header: Header,
    pub primary: Header,
    pub lsf: Vec<f32>,
    pub pt: Vec<(String, PtCol)>,
    pub input_mask: Vec<u8>,
    pub log: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct CubeOptions {
    pub flux_scaling: f64,
    pub cube_input_scale: Option<f64>,
    pub cube_lsf_sigma: Option<f64>,
    pub cube_x_range: Option<Vec<i64>>,
    pub cube_y_range: Option<Vec<i64>>,
    pub create_cube_mask: bool,
}

impl CubeOptions {
    /// The reference keyword defaults.
    pub fn defaults() -> Self {
        CubeOptions { flux_scaling: 1e16, cube_input_scale: None, cube_lsf_sigma: None, cube_x_range: None, cube_y_range: None,
                      create_cube_mask: true }
    }
}

fn hdu_by_name<'a>(hdus: &'a [Hdu], name: &str) -> Result<&'a Hdu, String> {
    hdus.iter()
        .find(|h| matches!(h.header.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().to_uppercase() == name))
        .ok_or_else(|| format!("KeyError: \"Extension '{name}' not found.\""))
}

fn shape(h: &Hdu) -> Vec<usize> { h.data.as_ref().map(|d| d.shape.clone()).unwrap_or_default() }

/// Python truthiness of a header value (`bool(hdr.get(k, False))`); an undefined value reads as None.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Undefined) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Int(i) | Value::NpInt(i)) => *i != 0,
        Some(Value::Float(f) | Value::NpFloat(f)) => *f != 0.0,
        Some(Value::Str(s)) => !s.is_empty(),
    }
}

/// `float(value)` for a numeric header value.
fn float_of(v: &Value, key: &str) -> Result<f64, String> {
    match v {
        Value::Int(i) | Value::NpInt(i) => Ok(*i as f64),
        Value::Float(f) | Value::NpFloat(f) => Ok(*f),
        Value::Bool(b) => Ok(*b as i64 as f64),
        Value::Undefined => Err("TypeError: float() argument must be a string or a real number, not 'NoneType'".into()),
        Value::Str(_) => Err(format!("Unsupported: float() of the string header value {key}")),
    }
}

/// `str(value)` of a header value inside an f-string.
fn str_of(v: &Value) -> String {
    match v {
        Value::Int(i) | Value::NpInt(i) => i.to_string(),
        Value::Float(f) | Value::NpFloat(f) => crate::npcompat::py_repr_f64(*f),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        // astropy strips the trailing blanks of FITS string values
        Value::Str(s) => s.trim_end_matches(' ').to_string(),
        Value::Undefined => "None".into(),
    }
}

/// `u.Unit(text)` for the spellings ported: `(str(unit), Some(unit._to(u.AA)))` for lengths (astropy 7.2 scales,
/// decomposed scale ratios as astropy computes them), `None` for units not equivalent to Angstrom.
fn astropy_unit(text: &str) -> Result<(&'static str, Option<f64>), String> {
    Ok(match text.trim() {
        "Angstrom" | "AA" | "angstrom" => ("Angstrom", Some(1.0)),
        "nm" | "nanometer" => ("nm", Some(9.999999999999998)),
        "um" => ("um", Some(9999.999999999998)),
        "micron" => ("micron", Some(9999.999999999998)),
        "mm" => ("mm", Some(9999999.999999998)),
        "cm" => ("cm", Some(99999999.99999999)),
        "m" => ("m", Some(9999999999.999998)),
        "pm" => ("pm", Some(0.009999999999999998)),
        "Hz" => ("Hz", None),
        "A" => ("A", None),
        "deg" => ("deg", None),
        "s" => ("s", None),
        other => return Err(format!("Unsupported: unit {other:?} (astropy unit parsing ported for a fixed list)")),
    })
}

/// WCSLIB `wcs_units` inside `WCS(header)` for the spectral axis 3: with CTYPE3 WAVE or AWAV, CUNIT3 must be a WCSLIB
/// length (messages probed on astropy 7.2 / its bundled WCSLIB). An absent or empty CTYPE3 is a linear axis, unchecked.
fn wcslib_cunit3(h: &Header) -> Result<(), String> {
    let ctype = match h.get("CTYPE3") {
        None | Some(Value::Undefined) => String::new(),
        Some(Value::Str(s)) => s.trim_end_matches(' ').to_string(),
        Some(_) => return Err("Unsupported: non-string CTYPE3".into()),
    };
    if ctype.is_empty() {
        return Ok(());
    }
    if ctype != "WAVE" && ctype != "AWAV" {
        return Err(format!("Unsupported: CTYPE3 {ctype:?} (WCSLIB spectral unit rules ported for WAVE/AWAV only)"));
    }
    let cunit = match h.get("CUNIT3") {
        Some(Value::Str(s)) => s.trim_end_matches(' ').to_string(),
        _ => String::new(),
    };
    let msg = |m: &str| Err(format!("InvalidTransformError: ERROR 6 in wcs_units() at line 3322 of file cextern/wcslib/C/wcs.c:\nIn CUNIT3 : {m}\n"));
    match cunit.as_str() {
        "" | "Angstrom" | "angstrom" | "nm" | "um" | "mm" | "cm" | "m" => Ok(()),
        "AA" | "micron" => msg(&format!("Invalid symbol in EXPON context in '{cunit}'.")),
        "Hz" => msg("Mismatched units type 'length': have 'Hz', want 'm'."),
        "A" => msg("Mismatched units type 'charge': have 'A', want 'm'."),
        other => Err(format!("Unsupported: CUNIT3 {other:?} with CTYPE3 {ctype:?} (WCSLIB unit parser)")),
    }
}

/// `wcs.celestial.all_pix2world(xx, yy, 0)` through fits-well (owner decision of 24 Dec 2026), on the sub-WCS of
/// `wcslib_cel::celestial_sub` (WCSLIB `wcssub` order, linear form and status-13 error). Pixels where the projection
/// fails give NaN (WCSLIB status 8, astropy sets NaN).
#[cfg(feature = "wcs")]
fn celestial_all_pix2world(h: &Header, axes: (usize, usize), xx: &[usize], yy: &[usize]) -> Result<(Vec<f64>, Vec<f64>), String> {
    let wcs = crate::wcslib_cel::fits_well_wcs(&crate::wcslib_cel::celestial_sub(h, axes)?)?;
    let (mut ra, mut dec) = (Vec::with_capacity(xx.len()), Vec::with_capacity(xx.len()));
    for (&x, &y) in xx.iter().zip(yy) {
        let mut s = [0.0; 2];
        match wcs.pixel_to_world(&[x as f64 + 1.0, y as f64 + 1.0], &mut s) {
            Ok(()) => { ra.push(s[0]); dec.push(s[1]); }
            Err(_) => { ra.push(f64::NAN); dec.push(f64::NAN); }
        }
    }
    Ok((ra, dec))
}

fn int_header(h: &Header, k: &str) -> Option<i64> {
    match h.get(k) { Some(Value::Int(v) | Value::NpInt(v)) => Some(*v), _ => None }
}

/// `_spatial_range(value, length, label)` with a YAML/list `value`.
fn spatial_range(value: &Option<Vec<i64>>, length: usize, label: &str) -> Result<(usize, usize), String> {
    let Some(v) = value else { return Ok((0, length)) };
    if v.len() != 2 {
        return Err(format!("ValueError: {label} must be [first, stop], zero-based and stop-exclusive"));
    }
    let (a, b) = (v[0], v[1]);
    if !(0 <= a && a < b && b <= length as i64) {
        return Err(format!("ValueError: {label}=[{a}, {b}] outside valid [0,{length}) interval"));
    }
    Ok((a as usize, b as usize))
}

fn f64_pixels(p: &Pixels) -> Vec<f64> {
    match p {
        Pixels::U8(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I16(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I32(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I64(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::F64(v) => v.clone(),
    }
}

fn col<'a>(t: &'a GTable, name: &str) -> Result<&'a GCol, String> {
    t.iter().find(|(n, _)| n == name).map(|(_, c)| c).ok_or_else(|| format!("KeyError: '{name}'"))
}

fn int_col(c: &GCol, name: &str) -> Result<Vec<i64>, String> {
    match c { GCol::Int(v, _) => Ok(v.clone()), _ => Err(format!("Unsupported: non-integer SLITMAP {name}")) }
}

/// `header[key] = (value, comment)`: update in place, or append like astropy.
fn set_c(h: &mut Header, key: &str, value: Value, comment: &str) -> Result<(), String> {
    h.set(key, Some(value), Some(comment), None, None).map_err(|e| format!("{e:?}"))
}

fn set_v(h: &mut Header, key: &str, value: Value) -> Result<(), String> {
    h.setitem(key, value).map_err(|e| format!("{e:?}"))
}

pub fn load_3dcubegen_cube(path: &Path, o: &CubeOptions) -> Result<CubeRss, String> {
    let mut log = Vec::new();
    if !path.exists() {
        return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: '{}'", path.display()));
    }
    let hdus = read_hdus(path).map_err(|e| match e {
        crate::pyfits::FitsError::Unsupported(m) => format!("Unsupported: {m}"),
        other => format!("OSError: {other:?}"),
    })?;
    let mut create_cube_mask = o.create_cube_mask;
    let named = truthy(hdus[0].header.get("LVMCUBE"));
    let flux_hdu = if named { hdu_by_name(&hdus, "FLUX")? } else { &hdus[0] };
    let fshape = shape(flux_hdu);
    if flux_hdu.data.is_none() || fshape.len() != 3 {
        return Err("ValueError: Input cube FLUX must have shape (n_wave, n_y, n_x)".into());
    }
    let error_hdu;
    if named {
        for name in ["IVAR", "MASK", "LSF"] {
            if shape(hdu_by_name(&hdus, name)?) != fshape {
                return Err(format!("ValueError: Cube {name} must match FLUX shape"));
            }
        }
        create_cube_mask = false;
        error_hdu = None;
    } else {
        let e = hdus.get(1).filter(|h| h.data.is_some());
        if e.map(shape) != Some(fshape.clone()) {
            return Err("ValueError: Input cube HDU 1 must contain matching 1-sigma ERROR".into());
        }
        error_hdu = e;
    }
    let header = flux_hdu.header.clone();
    let (nw, ny, nx) = (fshape[0], fshape[1], fshape[2]);
    let (x0, x1) = spatial_range(&o.cube_x_range, nx, "cube_x_range")?;
    let (y0, y1) = spatial_range(&o.cube_y_range, ny, "cube_y_range")?;
    // wcs = WCS(header): only has_celestial is used for LVMCUBE input; parsed here, tested below
    let celestial = crate::wcslib_cel::celestial_axes(&header, 3);
    // wcsset checks the axis types first (InconsistentAxisTypesError), then the units, then the pole
    if let Err(m) = &celestial { if !m.starts_with("Unsupported") { return Err(m.clone()); } }
    // WCS(header) runs wcsset: CUNIT3 of a WAVE axis must be a WCSLIB length, and a celestial pole WCSLIB cannot solve
    // raises here, before the spectral checks
    wcslib_cunit3(&header)?;
    #[cfg(feature = "wcs")]
    if let Ok(Some(axes)) = &celestial {
        // the wcssub coupling error belongs to `.celestial`, later; the pole is checked on the sub-WCS otherwise
        if let Ok(sub) = crate::wcslib_cel::celestial_sub(&header, *axes) {
            if let Err(m) = crate::wcslib_cel::fits_well_wcs(&sub) {
                if m.starts_with("InvalidTransformError") { return Err(m); }
            }
        }
    }
    if !header.contains("CRVAL3") || !header.contains("CRPIX3") {
        return Err("ValueError: Cube wavelength needs CRVAL3 and CRPIX3".into());
    }
    let spectral_step = if let Some(v) = header.get("CDELT3") {
        float_of(v, "CDELT3")?
    } else if let Some(v) = header.get("CD3_3") {
        float_of(v, "CD3_3")?
    } else {
        return Err("ValueError: Cube wavelength needs CDELT3 or CD3_3".into());
    };
    // spect_unit = u.Unit(header.get('CUNIT3', 'Angstrom') or 'Angstrom'); not is_equivalent(u.AA) -> ValueError
    let cunit = match header.get("CUNIT3") {
        None | Some(Value::Undefined) => "Angstrom".to_string(),
        Some(Value::Str(s)) if s.trim_end_matches(' ').is_empty() => "Angstrom".to_string(),
        Some(Value::Str(s)) => s.trim_end_matches(' ').to_string(),
        Some(_) => return Err("Unsupported: non-string CUNIT3".into()),
    };
    let (unit_str, unit_scale) = astropy_unit(&cunit)?;
    let Some(unit_scale) = unit_scale else {
        return Err("ValueError: Cube axis 3 must be a wavelength axis".into());
    };
    let crval3 = float_of(header.get("CRVAL3").unwrap(), "CRVAL3")?;
    let crpix3 = float_of(header.get("CRPIX3").unwrap(), "CRPIX3")?;
    // ((crval + (arange + 1.0 - crpix) * step) * unit).to_value(AA): element-wise times unit._to(u.AA)
    let mut wave: Vec<f64> = (0..nw).map(|i| (crval3 + (i as f64 + 1.0 - crpix3) * spectral_step) * unit_scale).collect();
    if named {
        let wave_hdu = hdu_by_name(&hdus, "WAVE")?;
        // wave_unit = u.Unit(wave_hdu.header.get('BUNIT') or spect_unit)
        let wave_scale = match wave_hdu.header.get("BUNIT") {
            Some(Value::Str(s)) if !s.trim_end_matches(' ').is_empty() => match astropy_unit(s)? {
                (_, Some(f)) => f,
                (u, None) => return Err(format!("Unsupported: WAVE BUNIT {u:?} not convertible to Angstrom (astropy \
                                                 UnitConversionError text not ported)")),
            },
            None | Some(Value::Undefined) | Some(Value::Str(_)) => unit_scale,
            Some(_) => return Err("Unsupported: non-string WAVE BUNIT".into()),
        };
        let stored: Vec<f64> = wave_hdu.data.as_ref().map(|d| f64_pixels(&d.pixels)).unwrap_or_default();
        let stored: Vec<f64> = stored.into_iter().map(|v| v * wave_scale).collect();
        let wshape = shape(wave_hdu);
        // np.allclose(stored, wave, rtol=0, atol=1e-5): |a - b| <= 1e-5, NaN never close
        if wshape != vec![nw] || !stored.iter().zip(&wave).all(|(a, b)| (a - b).abs() <= 1e-5) {
            return Err("ValueError: Cube WAVE must match the linear spectral WCS".into());
        }
        wave = stored;
    }
    let idx_err = |i: usize| format!("IndexError: index {i} is out of bounds for axis 0 with size {nw}");
    if nw < 2 {
        return Err(idx_err(nw));
    }
    log.push(format!("# Cube wavelength from FITS axis 3: CRVAL3={}, CRPIX3={}, CDELT3/CD3_3 used={} {}; first={:.3} A, \
                      last={:.3} A, delta={:.6} A/pixel", str_of(header.get("CRVAL3").unwrap()), str_of(header.get("CRPIX3").unwrap()),
                     crate::npcompat::py_format_g(spectral_step, 6), unit_str, wave[0], wave[nw - 1], wave[1] - wave[0]));
    let diff: Vec<f64> = wave.windows(2).map(|w| w[1] - w[0]).collect();
    if !wave.iter().all(|x| x.is_finite()) || diff.iter().any(|&d| d <= 0.0) {
        return Err("ValueError: Cube wavelength must be finite and increasing".into());
    }
    let d0 = wave[1] - wave[0];
    if !diff.iter().all(|&d| (d - d0).abs() <= 1e-8 + 1e-8 * d0.abs()) {
        return Err("ValueError: Cube has nonlinear spectral WCS, unsupported by DAP RSS routines".into());
    }
    let celestial = celestial?;
    if celestial.is_none() {
        return Err("ValueError: Cube must have celestial WCS for the spaxel PT".into());
    }
    let bunit = match header.get("BUNIT") { None => String::new(), Some(v) => str_of(v) };
    let factor = match o.cube_input_scale {
        Some(f) if !f.is_finite() || f <= 0.0 => return Err("ValueError: cube_input_scale must be a finite positive multiplier".into()),
        _ => crate::local_candidates::_cube_flux_factor::_cube_flux_factor(&bunit, o.cube_input_scale, o.flux_scaling)
            .ok_or_else(|| format!("ValueError: Unrecognized cube BUNIT={}. Specify cube_input_scale (1.0 if values are already in \
                                    10^-16 flux units, or flux_scaling if values are in physical erg units).",
                                   crate::dap_models::py_repr_str(&bunit)))?,
    };
    let flux = f64_pixels(&flux_hdu.data.as_ref().unwrap().pixels);
    let (wy, wx) = (y1 - y0, x1 - x0);
    let at = |w: usize, y: usize, x: usize| (w * ny + y) * nx + x;
    let (ivar, mask, err): (Option<Vec<f64>>, Option<&Pixels>, Option<Vec<f64>>);
    let mut valid = vec![false; nw * wy * wx];
    let mut cube_bad: Option<Vec<bool>> = None;
    if named {
        let iv = f64_pixels(&hdu_by_name(&hdus, "IVAR")?.data.as_ref().unwrap().pixels);
        let mk = &hdu_by_name(&hdus, "MASK")?.data.as_ref().unwrap().pixels;
        let mkv = f64_pixels(mk);
        for w in 0..nw { for y in 0..wy { for x in 0..wx {
            let i = at(w, y + y0, x + x0);
            valid[(w * wy + y) * wx + x] = mkv[i] == 0.0 && flux[i].is_finite() && iv[i].is_finite() && iv[i] > 0.0;
        }}}
        ivar = Some(iv); mask = Some(mk); err = None;
    } else {
        let e = f64_pixels(&error_hdu.unwrap().data.as_ref().unwrap().pixels);
        if create_cube_mask {
            let (bad, n0) = crate::recipe_ports::spatial_cube_invalid_mask(&flux, &e, nw, ny, nx, x0 as i64, x1 as i64, y0 as i64,
                                                                          y1 as i64, 1, 64)?;
            log.push(format!("# Cube spatial mask: 1-pixel radius (3x3), {n0} originally invalid voxels, {} masked after dilation \
                              in ROI; no wavelength-axis dilation", bad.iter().filter(|&&b| b).count()));
            valid = bad.iter().map(|&b| !b).collect();
            cube_bad = Some(bad);
        } else {
            for w in 0..nw { for y in 0..wy { for x in 0..wx {
                let i = at(w, y + y0, x + x0);
                valid[(w * wy + y) * wx + x] = flux[i].is_finite() && e[i].is_finite() && flux[i] != 0.0 && e[i] > 0.0;
            }}}
        }
        ivar = None; mask = None; err = Some(e);
    }
    // in_spatial = np.any(valid, axis=0); yy, xx = np.nonzero(in_spatial) (row-major)
    let mut yy = Vec::new();
    let mut xx = Vec::new();
    for y in 0..wy { for x in 0..wx {
        if (0..nw).any(|w| valid[(w * wy + y) * wx + x]) { yy.push(y); xx.push(x); }
    }}
    if xx.is_empty() {
        return Err("ValueError: No valid spaxels in the requested cube footprint".into());
    }
    let (yy, xx): (Vec<usize>, Vec<usize>) = (yy.iter().map(|&y| y + y0).collect(), xx.iter().map(|&x| x + x0).collect());
    let ns = xx.len();
    let gather = |cube: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(ns * nw);
        for s in 0..ns { for w in 0..nw { out.push(cube[at(w, yy[s], xx[s])]); } }
        out
    };
    let mut rss_flux = gather(&flux);
    let mut rss_error = if let Some(iv) = &ivar {
        gather(iv).into_iter().map(|v| if v.is_finite() && v > 0.0 { (1.0 / v).sqrt() } else { f64::NAN }).collect::<Vec<_>>()
    } else {
        gather(err.as_ref().unwrap())
    };
    if factor != 1.0 {
        rss_flux.iter_mut().for_each(|v| *v *= factor);
        rss_error.iter_mut().for_each(|v| *v *= factor);
    }
    let input_mask: Vec<u8> = if let Some(mk) = mask {
        let Pixels::U8(m) = mk else { return Err("Unsupported: non-uint8 MASK".into()) };
        let mut out = Vec::with_capacity(ns * nw);
        for s in 0..ns { for w in 0..nw { out.push(m[at(w, yy[s], xx[s])]); } }
        out
    } else if let Some(bad) = &cube_bad {
        let mut out = Vec::with_capacity(ns * nw);
        for s in 0..ns { for w in 0..nw { out.push(bad[(w * wy + yy[s] - y0) * wx + xx[s] - x0] as u8); } }
        out
    } else {
        rss_flux.iter().zip(&rss_error).map(|(&f, &e)| (!f.is_finite() || f == 0.0 || !e.is_finite() || e <= 0.0) as u8).collect()
    };
    let (ra, dec, fiberid): (Vec<f64>, Vec<f64>, Option<Vec<i64>>);
    if named {
        let sh = hdu_by_name(&hdus, "SLITMAP")?;
        let raw = crate::pyfits::read_hdus_raw(path).map_err(|e| format!("OSError: {e:?}"))?;
        let k = hdus.iter().position(|h| std::ptr::eq(h, sh)).unwrap();
        let slit: GTable = crate::pt_tables::read_bintable(&raw[k].0, &raw[k].1, "SLITMAP")?;
        let sx = int_col(col(&slit, "xpix")?, "xpix")?;
        let sy = int_col(col(&slit, "ypix")?, "ypix")?;
        if sx.iter().zip(&sy).any(|(&x, &y)| x < 0 || x >= nx as i64 || y < 0 || y >= ny as i64) {
            return Err("ValueError: Cube SLITMAP contains invalid spaxel coordinates".into());
        }
        let keys: Vec<i64> = sx.iter().zip(&sy).map(|(&x, &y)| y * nx as i64 + x).collect();
        // argsort(keys); keys[order] == arange(nx*ny) makes keys a permutation, so order is unique
        let mut order = vec![usize::MAX; nx * ny];
        let mut perm = keys.len() == nx * ny;
        for (r, &k) in keys.iter().enumerate() {
            if !perm { break; }
            if order[k as usize] != usize::MAX { perm = false; } else { order[k as usize] = r; }
        }
        if !perm {
            return Err("ValueError: Cube SLITMAP must contain one row per spatial pixel".into());
        }
        let rows: Vec<usize> = (0..ns).map(|s| order[yy[s] * nx + xx[s]]).collect();
        let fcol = |name: &str| -> Result<Vec<f64>, String> {
            match col(&slit, name)? {
                GCol::F64(v, _) => Ok(rows.iter().map(|&r| v[r]).collect()),
                GCol::F32(v, _) => Ok(rows.iter().map(|&r| v[r] as f64).collect()),
                _ => Err(format!("Unsupported: non-float SLITMAP {name}")),
            }
        };
        ra = fcol("ra")?;
        dec = fcol("dec")?;
        let fid = int_col(col(&slit, "fiberid")?, "fiberid")?;
        fiberid = Some(rows.iter().map(|&r| fid[r]).collect());
    } else {
        #[cfg(feature = "wcs")]
        {
            (ra, dec) = celestial_all_pix2world(&header, celestial.unwrap(), &xx, &yy)?;
            fiberid = None;
        }
        #[cfg(not(feature = "wcs"))]
        return Err("Unsupported: plain cube RA/Dec need the wcs feature (fits-well)".into());
    }
    let id: Vec<i64> = (0..ns).map(|s| yy[s] as i64 * nx as i64 + xx[s] as i64).collect();
    let mut pt = vec![
        ("id".to_string(), PtCol::I64(id.clone())),
        ("ID".to_string(), PtCol::I64(id.clone())),
        ("fiberid".to_string(), PtCol::I64(fiberid.unwrap_or(id))),
        ("xpix".to_string(), PtCol::I32(xx.iter().map(|&x| x as i32).collect())),
        ("ypix".to_string(), PtCol::I32(yy.iter().map(|&y| y as i32).collect())),
        ("ra".to_string(), PtCol::F64(ra.clone())),
        ("dec".to_string(), PtCol::F64(dec.clone())),
        ("mask".to_string(), PtCol::Bool(vec![true; ns])),
    ];
    let lsf: Vec<f32> = if named && o.cube_lsf_sigma.is_none() {
        let l = &hdu_by_name(&hdus, "LSF")?.data.as_ref().unwrap().pixels;
        let l32: Vec<f32> = match l { Pixels::F32(v) => v.clone(), other => f64_pixels(other).iter().map(|&x| x as f32).collect() };
        let d = 2.354f64 as f32;
        let mut out = Vec::with_capacity(ns * nw);
        for s in 0..ns { for w in 0..nw { out.push(l32[at(w, yy[s], xx[s])] / d); } }
        out
    } else if let Some(sigma) = o.cube_lsf_sigma {
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err("ValueError: cube_lsf_sigma must be finite and >0 Angstrom".into());
        }
        log.push(format!("# Cube LSF explicitly supplied: Gaussian sigma={} Angstrom", crate::npcompat::py_repr_f64(sigma)));
        vec![sigma as f32; ns * nw]
    } else {
        log.push("# WARNING: reconstructed cube has no LSF. Per-pixel LSF is unavailable. Set cube_lsf_sigma to an explicitly justified \
                  instrumental Gaussian sigma in Angstrom before scientific use.".into());
        vec![0f32; ns * nw]
    };
    let mut primary = hdus[0].header.clone();
    if named {
        let exposure = primary.get("EXPNUM").or_else(|| primary.get("EXPOSURE")).cloned();
        match exposure {
            None | Some(Value::Undefined) => {}
            Some(Value::Int(v) | Value::NpInt(v)) => pt.push(("exposure".into(), PtCol::I64(vec![v; ns]))),
            Some(Value::Bool(b)) => pt.push(("exposure".into(), PtCol::I64(vec![b as i64; ns]))),
            Some(Value::Float(f) | Value::NpFloat(f)) if f.is_finite() => pt.push(("exposure".into(), PtCol::I64(vec![f.trunc() as i64; ns]))),
            Some(_) => return Err("Unsupported: int() of a non-finite or string EXPNUM/EXPOSURE".into()),
        }
    }
    let mut rh = Header::default();
    set_v(&mut rh, "NAXIS", Value::Int(2))?;
    set_v(&mut rh, "NAXIS1", Value::Int(nw as i64))?;
    set_v(&mut rh, "NAXIS2", Value::Int(ns as i64))?;
    set_v(&mut rh, "CRPIX1", Value::Float(1.0))?;
    set_v(&mut rh, "CRVAL1", Value::Float(wave[0]))?;
    set_v(&mut rh, "CDELT1", Value::Float(wave[1] - wave[0]))?;
    log.push(format!("# Cube->RSS wavelength: CRVAL1={:.3} A, CRPIX1={:.0}, CDELT1={:.6} A/pixel", wave[0], 1.0, wave[1] - wave[0]));
    let trim = |v: Value| match v { Value::Str(s) => Value::Str(s.trim_end_matches(' ').to_string()), o => o };
    let ctype = if named { header.get("CTYPE3").cloned().map(trim).ok_or("KeyError: \"Keyword 'CTYPE3' not found.\"")? } else { Value::Str("WAVE".into()) };
    set_v(&mut rh, "CTYPE1", ctype)?;
    if named {
        let s = header.get("SPECSYS").cloned().map(trim).ok_or("KeyError: \"Keyword 'SPECSYS' not found.\"")?;
        set_v(&mut rh, "SPECSYS", s)?;
    }
    set_v(&mut rh, "CUNIT1", Value::Str("Angstrom".into()))?;
    set_v(&mut rh, "BUNIT", Value::Str("scaled DAP fit flux".into()))?;
    let geometry = |h: &mut Header| -> Result<(), String> {
        set_c(h, "CUBEMASK", Value::Bool(create_cube_mask), "Spatial dilation of cube invalid samples")?;
        if create_cube_mask {
            set_c(h, "CMBRAD", Value::Int(1), "Spatial dilation radius, pixels (x/y only)")?;
        }
        for (k, v) in [("CUBENX", nx), ("CUBENY", ny), ("CUBEX0", x0), ("CUBEX1", x1), ("CUBEY0", y0), ("CUBEY1", y1)] {
            set_v(h, k, Value::Int(v as i64))?;
        }
        Ok(())
    };
    geometry(&mut rh)?;
    set_c(&mut primary, "CUBEMODE", Value::Bool(true), "Input is a spatial cube")?;
    geometry(&mut primary)?;
    // float(header.get('CRVAL1', np.median(ra))): the default is evaluated first
    let med_ra = crate::npcompat::np_median(&ra);
    let med_dec = crate::npcompat::np_median(&dec);
    let pra = match header.get("CRVAL1") { Some(v) => float_of(v, "CRVAL1")?, None => med_ra };
    set_v(&mut primary, "POSCIRA", Value::Float(pra))?;
    let pde = match header.get("CRVAL2") { Some(v) => float_of(v, "CRVAL2")?, None => med_dec };
    set_v(&mut primary, "POSCIDE", Value::Float(pde))?;
    log.push(format!("# Cube (wave,y,x)=({nw}, {ny}, {nx}); ROI x=[{x0},{x1}), y=[{y0},{y1}); selected {ns} nonempty spaxels; \
                      fit-flux input factor={}", crate::npcompat::py_format_g(factor, 6)));
    let _ = Card::new; // header cards are built through Header::set/setitem
    Ok(CubeRss { wave, rss_flux, rss_error, rss_header: rh, primary, lsf, pt, input_mask, log })
}
