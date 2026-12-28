use base64::{engine::general_purpose::STANDARD, Engine};
use fitsio::{hdu::HduInfo, sys, FitsFile};
use std::{ffi::CStr, path::Path, ptr};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Extract the complete long-string REPLAY keyword, including CONTINUE cards.
pub fn replay(path: impl AsRef<Path>) -> Result<String> {
    let mut file = FitsFile::open(path)?;
    file.hdu("INFO").map_err(|_| "missing INFO extension")?;
    let mut value = ptr::null_mut();
    let mut status = 0;
    // SAFETY: the file remains exclusively borrowed while CFITSIO reads its current
    // HDU. ffgkls allocates a terminated string. Copy it before releasing it once.
    let bytes = unsafe {
        sys::ffgkls(
            file.as_raw(),
            c"REPLAY".as_ptr(),
            &mut value,
            ptr::null_mut(),
            &mut status,
        );
        if value.is_null() {
            return Err("missing REPLAY in INFO".into());
        }
        let buf = CStr::from_ptr(value).to_bytes().to_vec();
        let mut release = 0;
        sys::fffree(value.cast(), &mut release);
        if status != 0 || release != 0 {
            return Err(format!("CFITSIO read {status}, free {release}").into());
        }
        buf
    };
    let encoded: Vec<_> = bytes
        .into_iter()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    Ok(String::from_utf8(STANDARD.decode(encoded)?)?)
}

pub struct Rss {
    pub flux: Vec<f64>,
    pub columns: usize,
    pub start: f64,
    pub step: f64,
}
impl Rss {
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let mut f = FitsFile::open(path)?;
        let h = f.primary_hdu()?;
        let columns = match &h.info {
            HduInfo::ImageInfo { shape, .. }
                if shape.len() == 2 && shape[1] > 1 && shape[0] > 0 =>
            {
                shape[1]
            }
            _ => return Err("expected 2D primary RSS".into()),
        };
        let step: f64 = h.read_key(&mut f, "CDELT1")?;
        let refpix = h.read_key::<f64>(&mut f, "CRPIX1").unwrap_or(1.);
        let start = h.read_key::<f64>(&mut f, "CRVAL1")? + (1. - refpix) * step;
        if !start.is_finite() || !step.is_finite() || step <= 0. {
            return Err("invalid RSS wavelength axis".into());
        }
        Ok(Self {
            flux: h.read_image(&mut f)?,
            columns,
            start,
            step,
        })
    }
    pub fn aligned(&self, r: &Self) -> bool {
        self.columns == r.columns
            && self.flux.len() == r.flux.len()
            && self.start == r.start
            && self.step == r.step
    }
    pub fn wavelengths(&self) -> Vec<f64> {
        (0..self.columns)
            .map(|i| self.start + self.step * i as f64)
            .collect()
    }
}
