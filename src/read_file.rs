//! Exact translation of `lvmdap.dap_tools.read_file(file_ID, mjd, whichone='ha', wl_shift_vel=0., nobad=False)`
//! (LVM-DAP 2.1.6, 8d55494, `lvmdap/dap_tools.py:2424-2502`), an old diagnostic helper not called within lvmdap.
//!
//! Replicated behaviour, including the reference's imperfections:
//! * `DIR_redux` and `DIR_agcam` are module globals that the module never defines. They are inputs here: `None`
//!   raises `NameError` at the statement that reads them (`DIR_agcam` only after the CFrame has been read);
//! * the HDUs are taken by position: FLUX = 1, error = 2 (unused), WAVE = 4, the fibre table = 6. In current
//!   SFrames HDU 6 is the SKY image, so `Table(...)['targettype']` raises `KeyError`;
//! * `pa`: a missing POSCIPA, or one whose value is undefined (None), becomes 0.0;
//! * `fib_ra`/`fib_dec` are used when both columns exist, otherwise `make_radec(xpmm, ypmm, POSCIRA, POSCIDE, pa)`;
//! * `make_line` runs on the FLUX plane as stored and on the WAVE plane in its own dtype (float32 band bounds for a
//!   float32 WAVE), with the boolean science selection; an unknown `whichone` gives `None`.
//!
//! Refused (`Unsupported`): the guider-coadd branch (astropy WCS `pixel_to_world`), scaled images (BSCALE/BZERO/BLANK),
//! non-numeric header coordinates, non-float64 `xpmm`/`ypmm` and non-text `targettype`.
use crate::pt_tables::{GCol, GTable};
use crate::pyfits::{read_hdus_raw, Header, Pixels, Value};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub enum Plane {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

#[derive(Clone, Debug)]
pub struct ReadFile {
    /// `ra_fib.data` and `dec_fib.data` as float64 values, with the NumPy dtype name of the array.
    pub ra: Vec<f64>,
    pub dec: Vec<f64>,
    pub coord_dtype: &'static str,
    /// `make_line(...)`, `None` for an unknown `whichone`.
    pub line_flux: Option<Plane>,
}

fn image(h: &Header, raw: &[u8]) -> Result<Option<(Vec<usize>, Pixels)>, String> {
    for k in ["BSCALE", "BZERO", "BLANK"] {
        if h.contains(k) {
            return Err(format!("Unsupported: scaled image ({k})"));
        }
    }
    let int = |k: &str| match h.get(k) { Some(Value::Int(v) | Value::NpInt(v)) => Some(*v), _ => None };
    let naxis = int("NAXIS").unwrap_or(0);
    if naxis == 0 {
        return Ok(None);
    }
    let mut shape: Vec<usize> = (1..=naxis).map(|i| int(&format!("NAXIS{i}")).unwrap_or(0) as usize).collect();
    shape.reverse(); // NumPy (C) order
    let bitpix = int("BITPIX").ok_or("BITPIX")?;
    let n: usize = shape.iter().product();
    let nb = n * (bitpix.unsigned_abs() as usize / 8);
    let px = Pixels::from_be_bytes(bitpix, raw.get(..nb).ok_or("OSError: truncated data")?).map_err(|e| format!("{e:?}"))?;
    Ok(Some((shape, px)))
}

/// A header value read with `hdr[key]`: `Ok(None)` for an undefined value, KeyError when missing.
fn header_number(h: &Header, key: &str) -> Result<Option<f64>, String> {
    match h.get(key) {
        None => Err(format!("KeyError: \"Keyword '{key}' not found.\"")),
        Some(Value::Undefined) => Ok(None),
        Some(Value::Int(v) | Value::NpInt(v)) => Ok(Some(*v as f64)),
        Some(Value::Float(v) | Value::NpFloat(v)) => Ok(Some(*v)),
        Some(other) => Err(format!("Unsupported: non-numeric {key} = {other:?}")),
    }
}

fn column<'a>(t: &'a GTable, name: &str) -> Option<&'a GCol> {
    t.iter().find(|(n, _)| n == name).map(|(_, c)| c)
}

/// `read_file(file_ID, mjd, whichone, wl_shift_vel, nobad)` with the module globals `DIR_redux` and `DIR_agcam`.
#[allow(clippy::too_many_arguments)]
pub fn read_file(dir_redux: Option<&str>, dir_agcam: Option<&str>, file_id: &str, mjd: &str, whichone: &str,
                 wl_shift_vel: f64, nobad: bool) -> Result<ReadFile, String> {
    let dir_redux = dir_redux.ok_or("NameError: name 'DIR_redux' is not defined")?;
    let pref = format!("{dir_redux}{mjd}/");
    let path = format!("{pref}lvmCFrame-{file_id}.fits");
    if !Path::new(&path).exists() {
        return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: '{path}'"));
    }
    let hdus = read_hdus_raw(Path::new(&path)).map_err(|e| format!("OSError: {e:?}"))?;
    // rsshdu[0], [1], [2], [4], [6] in statement order
    for k in [1usize, 2, 4, 6] {
        if hdus.len() <= k {
            return Err("IndexError: list index out of range".into());
        }
    }
    let hdr = &hdus[0].0;
    let r1 = image(&hdus[1].0, &hdus[1].1)?;
    let wave = image(&hdus[4].0, &hdus[4].1)?;
    let (h6, raw6) = (&hdus[6].0, &hdus[6].1);
    let is_table = matches!(h6.get("XTENSION"), Some(Value::Str(s)) if s.trim_end() == "BINTABLE");
    let tab: GTable = if is_table {
        crate::pt_tables::read_bintable(h6, raw6, "6")?
    } else {
        match image(h6, raw6)? {
            // Table(None) is empty; Table(2-D ndarray) has columns col0..; neither has 'targettype'
            None => Vec::new(),
            Some((s, _)) if s.len() == 2 => Vec::new(),
            Some(_) => return Err("Unsupported: Table() of a non-2-D image HDU".into()),
        }
    };
    let tt = column(&tab, "targettype").ok_or("KeyError: 'targettype'")?;
    let GCol::Str(tt, _) = tt else { return Err("Unsupported: non-text targettype".into()) };
    let mut sci: Vec<bool> = tt.iter().map(|s| s == "science").collect();
    if nobad {
        let fs = column(&tab, "fibstatus").ok_or("KeyError: 'fibstatus'")?;
        let zero: Vec<bool> = match fs {
            GCol::Int(v, _) => v.iter().map(|&x| x == 0).collect(),
            GCol::F32(v, _) => v.iter().map(|&x| x == 0.0).collect(),
            GCol::F64(v, _) => v.iter().map(|&x| x == 0.0).collect(),
            GCol::Bool(v) => v.iter().map(|&x| !x).collect(),
            GCol::Str(..) => return Err("Unsupported: text fibstatus".into()),
        };
        sci = sci.iter().zip(&zero).map(|(&a, &b)| a && b).collect();
    }
    // rsshdu.close(); guider coadd
    let dir_agcam = dir_agcam.ok_or("NameError: name 'DIR_agcam' is not defined")?;
    let agcam = format!("{dir_agcam}{mjd}/lvm.sci.coadd_s{file_id}.fits");
    if Path::new(&agcam).is_file() {
        return Err("Unsupported: read_file guider-coadd branch (astropy WCS pixel_to_world)".into());
    }
    let racen = header_number(hdr, "POSCIRA")?;
    let deccen = header_number(hdr, "POSCIDE")?;
    // try: pa = hdr['POSCIPA'] except: pa = 0.0;  if pa == None: pa = 0.0
    let pa = match hdr.get("POSCIPA") {
        None | Some(Value::Undefined) => 0.0,
        Some(Value::Int(v) | Value::NpInt(v)) => *v as f64,
        Some(Value::Float(v) | Value::NpFloat(v)) => *v,
        Some(other) => return Err(format!("Unsupported: non-numeric POSCIPA = {other:?}")),
    };
    let pick = |v: &[f64]| -> Vec<f64> { v.iter().zip(&sci).filter(|p| *p.1).map(|p| *p.0).collect() };
    let n = tab.first().map(|(_, c)| c.len()).unwrap_or(0);
    if sci.len() != n {
        return Err("Unsupported: ragged table".into());
    }
    let (ra, dec, coord_dtype) = match (column(&tab, "fib_ra"), column(&tab, "fib_dec")) {
        (Some(a), Some(b)) => {
            let vals = |c: &GCol| -> Result<(Vec<f64>, &'static str), String> {
                match c {
                    GCol::F64(v, _) => Ok((pick(v), "float64")),
                    GCol::F32(v, _) => Ok((pick(&v.iter().map(|&x| x as f64).collect::<Vec<_>>()), "float32")),
                    _ => Err("Unsupported: non-float fib_ra/fib_dec".into()),
                }
            };
            let ((ra, ta), (dec, tb)) = (vals(a)?, vals(b)?);
            if ta != tb {
                return Err("Unsupported: fib_ra and fib_dec of different dtypes".into());
            }
            (ra, dec, ta)
        }
        _ => {
            let f64col = |name: &str| -> Result<Vec<f64>, String> {
                match column(&tab, name) {
                    None => Err(format!("KeyError: '{name}'")),
                    Some(GCol::F64(v, _)) => Ok(pick(v)),
                    Some(_) => Err(format!("Unsupported: non-float64 {name}")),
                }
            };
            let (x, y) = (f64col("xpmm")?, f64col("ypmm")?);
            let (ra, dec) = crate::local_candidates::make_radec::make_radec(&x, &y, racen, deccen, Some(pa));
            (ra, dec, "float64")
        }
    };
    // make_line(wave, r1, sci, wl_shift_vel, whichone)
    let (rshape, r1) = r1.ok_or("TypeError: 'NoneType' object is not subscriptable")?;
    let (wshape, wave) = wave.ok_or("TypeError: '>' not supported between instances of 'NoneType' and 'float'")?;
    if rshape.len() != 2 || wshape.len() != 1 || wshape[0] != rshape[1] {
        return Err("Unsupported: FLUX/WAVE shapes".into());
    }
    let nfib = rshape[0];
    if sci.len() != nfib {
        return Err(format!("IndexError: boolean index did not match indexed array along axis 0; size of axis is {nfib} but \
                            size of corresponding boolean axis is {}", sci.len()));
    }
    let idx: Vec<i64> = sci.iter().enumerate().filter(|p| *p.1).map(|p| p.0 as i64).collect();
    use crate::recipe_ports::{make_line, make_line_wave_f32};
    let line_flux = match (&wave, r1) {
        (Pixels::F32(w), Pixels::F32(r)) => make_line_wave_f32(w, &r, &idx, wl_shift_vel, whichone)?.map(Plane::F32),
        (Pixels::F32(w), Pixels::F64(r)) => make_line_wave_f32(w, &r, &idx, wl_shift_vel, whichone)?.map(Plane::F64),
        (Pixels::F64(w), Pixels::F32(r)) => make_line(w, &r, &idx, wl_shift_vel, whichone)?.map(Plane::F32),
        (Pixels::F64(w), Pixels::F64(r)) => make_line(w, &r, &idx, wl_shift_vel, whichone)?.map(Plane::F64),
        _ => return Err("Unsupported: integer FLUX or WAVE".into()),
    };
    Ok(ReadFile { ra, dec, coord_dtype, line_flux })
}
