//! Exact translation of `lvmdap.dap_tools.load_LVM_rss` and `sky_hack_f` (LVM-DAP 2.1.6, 8d55494,
//! `lvmdap/dap_tools.py` lines 1624-1712 and 1714-1853).
//!
//! Replicated behaviour, including known imperfections (see `docs/replication/stage1-readers.md`):
//! * the wavelength grid is `CRVAL1 + i*CDELT1` from the FLUX header; CRPIX1 is ignored;
//! * if FLUX has no CRVAL1 the primary header is used for every later header access;
//! * errors: an IVAR extension is turned into an appended `ERROR` HDU (`1/sqrt(IVAR)` in the IVAR
//!   dtype); an `ERR` extension is read but never appended, so it is ignored; `hdu['ERROR']` then
//!   returns the first HDU named ERROR, i.e. a file ERROR extension wins over the IVAR-derived one;
//! * `flux_scale` is reset to 1 when the NaN-median of `flux[:, 5000:6000]` exceeds 1e-3, compared in
//!   the flux dtype (NumPy 2 weak-scalar rules), and the scale is applied in the array dtype;
//! * `sky_hack_f` dereferences an undefined global `hdu` and always raises `NameError`, which the caller
//!   swallows, so the sky correction never changes the data;
//! * after trimming, NAXIS1/NAXIS2 are set to `hi - lo + 1` (one more than the sliced length);
//! * the LSF is divided by 2.354 once, in the LSF dtype, then cast to float32.
use fitsio::{hdu::FitsHdu, hdu::HduInfo, FitsFile};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// A 2-D or 1-D numeric array in its NumPy dtype.
#[derive(Clone, Debug, PartialEq)]
pub enum Arr {
    F32(Vec<f32>),
    F64(Vec<f64>),
    U8(Vec<u8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

impl Arr {
    pub fn dtype(&self) -> &'static str {
        match self {
            Arr::F32(_) => "float32",
            Arr::F64(_) => "float64",
            Arr::U8(_) => "uint8",
            Arr::I16(_) => "int16",
            Arr::I32(_) => "int32",
            Arr::I64(_) => "int64",
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Arr::F32(v) => v.len(),
            Arr::F64(v) => v.len(),
            Arr::U8(v) => v.len(),
            Arr::I16(v) => v.len(),
            Arr::I32(v) => v.len(),
            Arr::I64(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Little-endian bytes, for the replay comparison format.
    pub fn le_bytes(&self) -> Vec<u8> {
        match self {
            Arr::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Arr::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Arr::U8(v) => v.clone(),
            Arr::I16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Arr::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Arr::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }
    fn slice2(&self, ncol: usize, rows: (usize, usize), cols: (usize, usize)) -> Arr {
        fn s<T: Copy>(v: &[T], ncol: usize, r: (usize, usize), c: (usize, usize)) -> Vec<T> {
            (r.0..r.1).flat_map(|i| v[i * ncol + c.0..i * ncol + c.1].iter().copied()).collect()
        }
        match self {
            Arr::F32(v) => Arr::F32(s(v, ncol, rows, cols)),
            Arr::F64(v) => Arr::F64(s(v, ncol, rows, cols)),
            Arr::U8(v) => Arr::U8(s(v, ncol, rows, cols)),
            Arr::I16(v) => Arr::I16(s(v, ncol, rows, cols)),
            Arr::I32(v) => Arr::I32(s(v, ncol, rows, cols)),
            Arr::I64(v) => Arr::I64(s(v, ncol, rows, cols)),
        }
    }
}

/// Header values touched by `load_LVM_rss`; Python returns the (mutated) astropy header object.
#[derive(Clone, Debug, PartialEq)]
pub struct HeaderSubset {
    pub from_primary: bool,
    pub crval1: f64,
    pub cdelt1: f64,
    pub naxis1: i64,
    pub naxis2: i64,
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub m2a: f64,
    pub flux_scale: f64,
    pub ny_range: Option<(i64, i64)>,
    pub nx_range: Option<(i64, i64)>,
    pub sky_hack: bool,
    pub get_lsf: bool,
    pub get_mask: bool,
}

impl Default for LoadOptions {
    /// Python defaults of the signature.
    fn default() -> Self {
        Self { m2a: 1.0, flux_scale: 1e16, ny_range: None, nx_range: None, sky_hack: true, get_lsf: false, get_mask: false }
    }
}

#[derive(Clone, Debug)]
pub struct LvmRss {
    pub wl: Vec<f64>,
    pub flux: Arr,
    pub eflux: Arr,
    pub hdr: HeaderSubset,
    pub lsf: Option<Arr>,
    pub mask: Option<Arr>,
    pub nrow: usize,
    pub ncol: usize,
    /// Lines Python prints, in order.
    pub log: Vec<String>,
}

/// Python slice bounds for `a[lo:hi]` on a sequence of length n (step 1).
pub fn py_slice(lo: i64, hi: i64, n: usize) -> (usize, usize) {
    let n = n as i64;
    let norm = |x: i64| if x < 0 { (x + n).max(0) } else { x.min(n) };
    let (a, b) = (norm(lo), norm(hi));
    (a as usize, b.max(a) as usize)
}

fn hdu_names(f: &mut FitsFile) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for i in 0.. {
        let Ok(h) = f.hdu(i) else { break };
        let n = if i == 0 { "PRIMARY".to_string() } else { h.read_key::<String>(f, "EXTNAME").unwrap_or_default() };
        names.push(n.trim().to_uppercase());
    }
    Ok(names)
}

pub(crate) fn read_any(f: &mut FitsFile, h: &FitsHdu) -> Result<(Arr, Vec<usize>)> {
    let shape = match &h.info {
        HduInfo::ImageInfo { shape, .. } => shape.clone(),
        _ => return Err("not an image HDU".into()),
    };
    // astropy `ImageHDU.data` (`_scale_data`, fits.open(uint=True)): the scale keywords are read as stored, BLANK
    // only counts for integer BITPIX and must be an integer (`_verify_blank`).
    let bitpix = h.read_key::<i64>(f, "BITPIX")?;
    let bzero = match h.read_key::<String>(f, "BZERO") { Ok(_) => h.read_key::<f64>(f, "BZERO").map_err(|_| "Unsupported: non-numeric BZERO")?, Err(_) => 0.0 };
    let bscale = match h.read_key::<String>(f, "BSCALE") { Ok(_) => h.read_key::<f64>(f, "BSCALE").map_err(|_| "Unsupported: non-numeric BSCALE")?, Err(_) => 1.0 };
    let blank = match h.read_key::<String>(f, "BLANK") {
        Ok(_) => match h.read_key::<i64>(f, "BLANK") {
            Ok(b) if bitpix > 0 => Some(b),
            // astropy ignores it with a VerifyWarning (not replicated: warnings are not part of the outputs).
            _ => None,
        },
        Err(_) => None,
    };
    for k in ["BZERO", "BSCALE"] {
        // An integer card beyond 2**53 would be rounded by f64 (e.g. compared with 1 << 63 for uint64).
        if let Ok(t) = h.read_key::<String>(f, k) {
            if let Ok(i) = t.trim().parse::<i128>() {
                if i.unsigned_abs() > 1u128 << 53 { return Err(format!("Unsupported: integer {k} beyond 2**53").into()); }
            }
        }
    }
    let scaled = !(bzero == 0.0 && bscale == 1.0);
    // The stored values: CFITSIO's own scaling (double precision, equivalent image type) is switched off.
    let mut status = 0;
    // SAFETY: read_key made this HDU current; ffpscl only changes CFITSIO's in-memory scaling of it.
    unsafe { fitsio::sys::ffpscl(f.as_raw(), 1.0, 0.0, &mut status) };
    if status != 0 {
        return Err(format!("CFITSIO ffpscl status {status}").into());
    }
    let raw = match bitpix {
        -32 => Arr::F32(h.read_image(f)?),
        -64 => Arr::F64(h.read_image(f)?),
        8 => Arr::U8(h.read_image(f)?),
        16 => Arr::I16(h.read_image(f)?),
        32 => Arr::I32(h.read_image(f)?),
        64 => Arr::I64(h.read_image(f)?),
        other => return Err(format!("image BITPIX {other} not yet replicated").into()),
    };
    // SAFETY: as above; restore the header scaling for any later reader of this HDU.
    unsafe { fitsio::sys::ffpscl(f.as_raw(), bscale, bzero, &mut status) };
    if status != 0 {
        return Err(format!("CFITSIO ffpscl status {status}").into());
    }
    if !scaled && blank.is_none() {
        return Ok((raw, shape));
    }
    if scaled && bscale == 1.0 {
        let pseudo = (bitpix == 8 && bzero == -128.0)
            || [16i64, 32, 64].iter().any(|&b| bitpix == b && bzero == 2f64.powi(b as i32 - 1));
        if pseudo {
            return Err(format!("Unsupported: pseudo-integer image (BITPIX={bitpix}, BZERO={bzero}) gives int8/uint dtypes").into());
        }
    }
    // Integers become float64 (BITPIX > 16) or float32; float images are scaled in their own dtype. In-place
    // `np.multiply(data, bscale, data)` then `data += bzero`: weak Python scalars, so both run in the array dtype.
    // `if self._blank:` -- BLANK = 0 is falsy and leaves the blanks as numbers.
    fn ints<T: Copy + Into<i64>>(v: &[T], blank: Option<i64>) -> (Vec<i64>, Vec<bool>) {
        let x: Vec<i64> = v.iter().map(|&a| a.into()).collect();
        let m = x.iter().map(|&a| matches!(blank, Some(b) if b != 0 && a == b)).collect();
        (x, m)
    }
    let as_f32 = |x: Vec<i64>, m: Vec<bool>| -> Arr {
        let (k, z) = (bscale as f32, bzero as f32);
        Arr::F32(x.iter().zip(&m).map(|(&a, &bl)| {
            let mut d = a as f32;
            if bscale != 1.0 { d *= k }
            if bzero != 0.0 { d += z }
            if bl { f32::NAN } else { d }
        }).collect())
    };
    let as_f64 = |x: Vec<i64>, m: Vec<bool>| -> Arr {
        Arr::F64(x.iter().zip(&m).map(|(&a, &bl)| {
            let mut d = a as f64;
            if bscale != 1.0 { d *= bscale }
            if bzero != 0.0 { d += bzero }
            if bl { f64::NAN } else { d }
        }).collect())
    };
    let out = match raw {
        Arr::U8(v) => { let (x, m) = ints(&v, blank); as_f32(x, m) }
        Arr::I16(v) => { let (x, m) = ints(&v, blank); as_f32(x, m) }
        Arr::I32(v) => { let (x, m) = ints(&v, blank); as_f64(x, m) }
        Arr::I64(v) => { let (x, m) = ints(&v, blank); as_f64(x, m) }
        Arr::F32(mut v) => {
            let (k, z) = (bscale as f32, bzero as f32);
            for d in &mut v { if bscale != 1.0 { *d *= k } if bzero != 0.0 { *d += z } }
            Arr::F32(v)
        }
        Arr::F64(mut v) => {
            for d in &mut v { if bscale != 1.0 { *d *= bscale } if bzero != 0.0 { *d += bzero } }
            Arr::F64(v)
        }
    };
    Ok((out, shape))
}

/// NumPy 2.x `str(np.float32)` (Dragon4 unique digits; positional iff 1e-4 <= |x| < 1e6). Note that f-strings
/// format `float(x)` instead (see the mean_flux log line).
pub fn np_str_f32(x: f32) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // Dragon4 unique digits: the shortest digit count, re-rendered correctly rounded at that precision
    // (round-half-even), so exact ties are broken as NumPy does.
    let short = format!("{x:e}");
    let n = short.split_once('e').unwrap().0.bytes().filter(|b| b.is_ascii_digit()).count();
    let exact = format!("{:.*e}", n - 1, x);
    let s = if exact.parse::<f32>().ok() == Some(x) { exact } else { short };
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    let sign = if m.starts_with('-') { "-" } else { "" };
    let digits: String = m.chars().filter(|c| c.is_ascii_digit()).collect();
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    // NumPy 2.x float32 scalar str: positional iff 1e-4 <= |x| < 1e6, compared in double.
    let ax = (x as f64).abs();
    if (1e-4..1e6).contains(&ax) {
        if e >= 0 {
            let k = e as usize + 1;
            let (ip, fp) = if digits.len() > k { (digits[..k].to_string(), &digits[k..]) }
                           else { (format!("{digits:0<k$}"), "") };
            format!("{sign}{ip}.{}", if fp.is_empty() { "0" } else { fp })
        } else {
            format!("{sign}0.{}{digits}", "0".repeat((-e - 1) as usize))
        }
    } else {
        let rest = &digits[1..];
        format!("{sign}{}{}{}e{}{:02}", &digits[..1], if rest.is_empty() { "" } else { "." }, rest,
                if e < 0 { '-' } else { '+' }, e.abs())
    }
}

/// `np.nanmedian(a)` over a flattened float32 selection, in float32 as NumPy computes it.
pub fn nanmedian_f32(vals: &[f32]) -> f32 {
    let mut v: Vec<f32> = vals.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

pub fn nanmedian_f64(vals: &[f64]) -> f64 {
    let mut v: Vec<f64> = vals.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// The no-error branch shared by `load_LVM_rss` and `load_in_rss`:
/// `e = np.ones(shape)` (float64); `std = 0.1*np.nanstd(flux - median_filter(flux, size=(1,51)), axis=1)` in
/// the flux dtype; `e[I,:] = std_now*e[I,:]`, where the NumPy scalar times a float64 row gives float64.
pub fn fallback_error(flux: &Arr, nrow: usize, ncol: usize) -> Result<Arr> {
    use crate::npcompat::{median_filter_rows, nanstd_rows};
    let _ = nrow;
    Ok(match flux {
        Arr::F64(v) => {
            let mf = median_filter_rows(v, ncol, 51);
            let d: Vec<f64> = v.iter().zip(&mf).map(|(a, b)| a - b).collect();
            let sd = nanstd_rows(&d, ncol);
            Arr::F64(sd.iter().flat_map(|s| std::iter::repeat(0.1 * s * 1.0).take(ncol)).collect())
        }
        Arr::F32(v) => {
            let mf = median_filter_rows(v, ncol, 51);
            let d: Vec<f32> = v.iter().zip(&mf).map(|(a, b)| a - b).collect();
            let sd = nanstd_rows(&d, ncol);
            Arr::F64(sd.iter().flat_map(|s| std::iter::repeat((0.1_f32 * s) as f64 * 1.0).take(ncol)).collect())
        }
        other => {
            // Integer FLUX. median_filter keeps the dtype (a selection, exact through doubles below 2**53); the
            // subtraction wraps in the dtype; np.nanstd of an integer array is np.var with float64 accumulation.
            let x = int_values(other).ok_or("fallback error: unknown dtype")?;
            if x.iter().any(|v| v.unsigned_abs() > 1u64 << 53) {
                return Err("Unsupported: integer FLUX beyond 2**53 in the median_filter fallback".into());
            }
            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let mf = median_filter_rows(&xf, ncol, 51);
            let d: Vec<i64> = x.iter().zip(&mf).map(|(&a, &b)| wrap_like(other, a.wrapping_sub(b as i64))).collect();
            // Below 2**53 the float64 sum of a row is exact in any order, so NumPy's buffered summation is
            // reproduced exactly; beyond it the buffer layout would matter and is not verified.
            if d.chunks_exact(ncol).any(|row| row.iter().map(|v| v.unsigned_abs() as u128).sum::<u128>() > 1u128 << 53) {
                return Err("Unsupported: integer fallback-error row sum beyond 2**53".into());
            }
            Arr::F64(d.chunks_exact(ncol).flat_map(|row| {
                let s = int_std(row);
                std::iter::repeat(0.1 * s * 1.0).take(ncol)
            }).collect())
        }
    })
}

/// The values of an integer array as i64 (None for float arrays).
fn int_values(a: &Arr) -> Option<Vec<i64>> {
    Some(match a {
        Arr::U8(v) => v.iter().map(|&x| x as i64).collect(),
        Arr::I16(v) => v.iter().map(|&x| x as i64).collect(),
        Arr::I32(v) => v.iter().map(|&x| x as i64).collect(),
        Arr::I64(v) => v.clone(),
        _ => return None,
    })
}

/// Reduce an i64 to the integer dtype of `like` with NumPy's wrap-around.
fn wrap_like(like: &Arr, v: i64) -> i64 {
    match like {
        Arr::U8(_) => v as u8 as i64,
        Arr::I16(_) => v as i16 as i64,
        Arr::I32(_) => v as i32 as i64,
        _ => v,
    }
}

/// Rebuild an integer array of the dtype of `like` from i64 values already in range.
fn int_arr_like(like: &Arr, v: Vec<i64>) -> Arr {
    match like {
        Arr::U8(_) => Arr::U8(v.into_iter().map(|x| x as u8).collect()),
        Arr::I16(_) => Arr::I16(v.into_iter().map(|x| x as i16).collect()),
        Arr::I32(_) => Arr::I32(v.into_iter().map(|x| x as i32).collect()),
        _ => Arr::I64(v),
    }
}

/// NumPy's buffered `add.reduce(int_row, dtype=float64)`: the cast runs through 8192-element buffers, each summed
/// pairwise and added to the accumulator (identity 0).
fn int_sum_f64(row: &[i64]) -> f64 {
    let mut acc = 0.0f64;
    for chunk in row.chunks(8192) {
        let c: Vec<f64> = chunk.iter().map(|&v| v as f64).collect();
        acc += crate::npcompat::pairwise_sum(&c);
    }
    acc
}

/// `np.std(int_row)` (ddof 0): mean with float64 accumulation, `arr - mean` in float64, squared, summed, divided.
fn int_std(row: &[i64]) -> f64 {
    let n = row.len();
    if n == 0 { return f64::NAN; }
    let mean = int_sum_f64(row) / n as f64;
    let sq: Vec<f64> = row.iter().map(|&v| { let x = v as f64 - mean; x * x }).collect();
    (crate::npcompat::np_sum(&sq) / n as f64).sqrt()
}

/// `np.median` of integer values (float64: the middle value, or the float64 mean of the middle pair).
fn int_median(mut v: Vec<i64>) -> f64 {
    let n = v.len();
    if n == 0 { return f64::NAN; }
    v.sort_unstable();
    if n % 2 == 1 { v[n / 2] as f64 } else { (v[n / 2 - 1] as f64 + v[n / 2] as f64) / 2.0 }
}

/// Python tuple repr of a shape: `(342, 100)`, `(5,)`.
fn py_shape(s: &[usize]) -> String {
    match s {
        [a] => format!("({a},)"),
        _ => format!("({})", s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")),
    }
}

/// Exact translation of `load_in_rss` (`dap_tools.py:2057-2153`), the generic RSS reader.
///
/// Differences from `load_LVM_rss` that are preserved: flux comes from HDU `n_hdu` (production: 0); ERR is
/// preferred over ERROR; there is no `mean_flux` check (always `*flux_scale`), no sky step and **no abs()** on
/// the errors; the wavelength count is the header NAXIS1; LSF is `lsf/2.354` in its own dtype (no float32
/// cast) and is `None` when absent; the default mask is uint8 zeros of the trimmed shape.
pub fn load_in_rss(path: impl AsRef<Path>, n_hdu: usize, o: &LoadOptions) -> Result<LvmRss> {
    if !path.as_ref().exists() {
        return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: '{}'", path.as_ref().display()).into());
    }
    let mut f = FitsFile::open(path.as_ref())?;
    let names = hdu_names(&mut f)?;
    let find = |n: &str| names.iter().position(|x| x == n);
    let mut log = Vec::new();
    let h = f.hdu(n_hdu)?;
    let empty = matches!(&h.info, HduInfo::ImageInfo { shape, .. } if shape.is_empty());
    if empty {
        // hdu[nHDU].data is None: follow Python's statement order to the first failure
        if find("ERR").is_none() && find("ERROR").is_none() {
            return Err("AttributeError: 'NoneType' object has no attribute 'shape'".into());
        }
        if (o.get_lsf && find("LSF").is_some()) || (o.get_mask && find("MASK").is_some()) {
            return Err("AttributeError: 'NoneType' object has no attribute 'shape'".into());
        }
        for k in ["CRVAL1", "CDELT1", "NAXIS1"] {
            if h.read_key::<f64>(&mut f, k).is_err() {
                return Err(format!("KeyError: \"Keyword '{k}' not found.\"").into());
            }
        }
        return Err("TypeError: unsupported operand type(s) for *: 'NoneType' and 'float'".into());
    }
    let (flux0, shape) = read_any(&mut f, &h)?;
    if shape.len() != 2 {
        return Err("flux HDU is not 2-D".into());
    }
    let (nrow, ncol) = (shape[0], shape[1]);
    let eflux0 = if let Some(i) = find("ERR") {
        let hh = f.hdu(i)?;
        read_any(&mut f, &hh)?.0
    } else if let Some(i) = find("ERROR") {
        let hh = f.hdu(i)?;
        read_any(&mut f, &hh)?.0
    } else {
        fallback_error(&flux0, nrow, ncol)?
    };
    let lsf = match (o.get_lsf, find("LSF")) {
        (true, Some(i)) => { let hh = f.hdu(i)?; Some(read_any(&mut f, &hh)?) }
        _ => None,
    };
    let mask = match (o.get_mask, find("MASK")) {
        (true, Some(i)) => { let hh = f.hdu(i)?; Some(read_any(&mut f, &hh)?) }
        _ => None,
    };
    for (name, a) in [("LSF", &lsf), ("MASK", &mask)] {
        if let Some((_, s)) = a {
            if s != &shape {
                return Err(format!("ValueError: {name} shape {} != FLUX shape {}", py_shape(s), py_shape(&shape)).into());
            }
        }
    }
    let crval1: f64 = h.read_key(&mut f, "CRVAL1").map_err(|_| "KeyError: \"Keyword 'CRVAL1' not found.\"")?;
    let cdelt1: f64 = h.read_key(&mut f, "CDELT1").map_err(|_| "KeyError: \"Keyword 'CDELT1' not found.\"")?;
    let naxis1: i64 = h.read_key(&mut f, "NAXIS1")?;
    let wl: Vec<f64> = (0..naxis1.max(0) as usize).map(|i| (crval1 + i as f64 * cdelt1) * o.m2a).collect();
    let scale = |a: Arr| -> Result<Arr> {
        Ok(match a {
            Arr::F32(v) => { let s = o.flux_scale as f32; Arr::F32(v.into_iter().map(|x| x * s).collect()) }
            Arr::F64(v) => Arr::F64(v.into_iter().map(|x| x * o.flux_scale).collect()),
            // integer times the Python float flux_scale: float64
            other => Arr::F64(int_values(&other).ok_or("dtype")?.into_iter().map(|x| x as f64 * o.flux_scale).collect()),
        })
    };
    let mut flux = scale(flux0)?;
    let mut eflux = scale(eflux0)?;
    let mut hdr = HeaderSubset { from_primary: n_hdu == 0, crval1: crval1 * o.m2a, cdelt1: cdelt1 * o.m2a,
                                 naxis1, naxis2: h.read_key::<i64>(&mut f, "NAXIS2")? };
    let mut wl = wl;
    let (mut rows, mut cols) = ((0usize, nrow), (0usize, ncol));
    if let Some((lo, hi)) = o.nx_range {
        log.push(format!("# X-axis trimmed: [{lo}, {hi}]"));
        cols = py_slice(lo, hi, ncol);
        let wc = py_slice(lo, hi, wl.len());
        wl = wl[wc.0..wc.1].to_vec();
        hdr.naxis1 = hi - lo + 1;
        hdr.crval1 += lo as f64 * hdr.cdelt1;
    }
    if let Some((lo, hi)) = o.ny_range {
        log.push(format!("# Y-axis trimmed: [{lo}, {hi}]"));
        rows = py_slice(lo, hi, nrow);
        hdr.naxis2 = hi - lo + 1;
    }
    flux = flux.slice2(ncol, rows, cols);
    eflux = eflux.slice2(ncol, rows, cols);
    let (tr, tc) = (rows.1 - rows.0, cols.1 - cols.0);
    let lsf = if o.get_lsf {
        Some(match lsf {
            None => None,
            Some((a, _)) => Some(match a.slice2(ncol, rows, cols) {
                Arr::F32(v) => Arr::F32(v.into_iter().map(|x| x / 2.354_f32).collect()),
                Arr::F64(v) => Arr::F64(v.into_iter().map(|x| x / 2.354).collect()),
                // integer LSF / Python float: float64 (load_in_rss has no float32 cast)
                other => Arr::F64(int_values(&other).ok_or("LSF dtype")?.into_iter().map(|x| x as f64 / 2.354).collect()),
            }),
        })
    } else {
        None
    };
    let mask = if o.get_mask {
        Some(match mask {
            None => Arr::U8(vec![0; tr * tc]),
            Some((a, _)) => a.slice2(ncol, rows, cols),
        })
    } else {
        None
    };
    Ok(LvmRss { wl, flux, eflux, hdr, lsf: lsf.flatten(), mask, nrow: tr, ncol: tc, log })
}

/// `sky_hack_f(data, sdata, hdr)`: in 2.1.6 the first statement reads the undefined global `hdu` and
/// raises `NameError`. The translation keeps that outcome.
pub fn sky_hack_f() -> Result<()> {
    Err("NameError: name 'hdu' is not defined".into())
}

/// `dap_tools.load_LVM_rss_old(lvm_file, m2a, flux_scale, ny_range, sky_hack, nx_range)`: the earlier body of
/// `load_LVM_rss`, which differs only in that it
/// - reads `hdu['MASK'].data` unguarded (a missing MASK is astropy's KeyError, raised after FLUX is read);
/// - never reads ERR, so there is no '# No ERR extension' line;
/// - has no LSF or mask outputs (`get_lsf` and `get_mask` are ignored and always off).
/// The other statements are the same, in the same order, so they run through [`load_lvm_rss`].
pub fn load_lvm_rss_old(path: impl AsRef<Path>, o: &LoadOptions) -> Result<LvmRss> {
    let path = path.as_ref();
    {
        let mut f = FitsFile::open(path)?;
        let names = hdu_names(&mut f)?;
        if names.iter().any(|x| x == "FLUX") && !names.iter().any(|x| x == "MASK") {
            // FLUX data and header are read first; a FLUX read failure surfaces from load_lvm_rss below.
            let i = names.iter().position(|x| x == "FLUX").unwrap();
            let h = f.hdu(i)?;
            let (_, shape) = read_any(&mut f, &h)?;
            if shape.len() == 2 {
                return Err("KeyError: \"Extension 'MASK' not found.\"".into());
            }
        }
    }
    let o = LoadOptions { get_lsf: false, get_mask: false, ..o.clone() };
    let mut r = load_lvm_rss(path, &o)?;
    r.log.retain(|l| l != "# No ERR extension");
    Ok(r)
}

pub fn load_lvm_rss(path: impl AsRef<Path>, o: &LoadOptions) -> Result<LvmRss> {
    let mut f = FitsFile::open(path.as_ref())?;
    let names = hdu_names(&mut f)?;
    let find = |n: &str| names.iter().position(|x| x == n);
    let mut log = Vec::new();

    let iflux = find("FLUX").ok_or("KeyError: \"Extension 'FLUX' not found.\"")?;
    let hflux = f.hdu(iflux)?;
    let (flux0, fshape) = read_any(&mut f, &hflux)?;
    if fshape.len() != 2 {
        return Err("FLUX is not 2-D".into());
    }
    let (nrow, ncol) = (fshape[0], fshape[1]);

    let mask = match find("MASK") {
        Some(i) => {
            let h = f.hdu(i)?;
            read_any(&mut f, &h)?.0
        }
        None => Arr::U8(vec![0; nrow * ncol]),
    };
    let lsf = if o.get_lsf {
        let i = find("LSF").ok_or("KeyError: \"Extension 'LSF' not found.\"")?;
        let h = f.hdu(i)?;
        Some(match read_any(&mut f, &h)?.0 {
            Arr::F32(v) => Arr::F32(v.iter().map(|x| x / 2.354_f32).collect()),
            Arr::F64(v) => Arr::F32(v.iter().map(|x| (x / 2.354) as f32).collect()),
            // integer LSF: int / Python float is float64, then np.float32()
            other => Arr::F32(int_values(&other).ok_or("LSF dtype")?.iter().map(|&x| (x as f64 / 2.354) as f32).collect()),
        })
    } else {
        None // Python builds float32(flux*0.0) but only returns it when get_lsf is set
    };

    // try: crval1 = FLUX['CRVAL1'] except: header <- primary header
    let from_primary = hflux.read_key::<f64>(&mut f, "CRVAL1").is_err();
    let hhdr = if from_primary { f.primary_hdu()? } else { f.hdu(iflux)? };
    let crval1: f64 = hhdr.read_key(&mut f, "CRVAL1").map_err(|_| "KeyError: \"Keyword 'CRVAL1' not found.\"")?;
    let cdelt1: f64 = hhdr.read_key(&mut f, "CDELT1").map_err(|_| "KeyError: \"Keyword 'CDELT1' not found.\"")?;

    // IVAR -> appended ERROR HDU; ERR is read but never appended
    let ivar_error = match find("IVAR") {
        Some(i) => {
            let h = f.hdu(i)?;
            Some(match read_any(&mut f, &h)?.0 {
                Arr::F32(v) => Arr::F32(v.iter().map(|x| 1.0_f32 / x.sqrt()).collect()),
                Arr::F64(v) => Arr::F64(v.iter().map(|x| 1.0 / x.sqrt()).collect()),
                // np.sqrt of an integer array is float16 (uint8), float32 (int16) or float64: not replicated.
                other => return Err(format!("Unsupported: integer IVAR ({})", other.dtype()).into()),
            })
        }
        None => None,
    };
    if find("ERR").is_none() {
        log.push("# No ERR extension".to_string());
    }
    let eflux0 = match (find("ERROR"), ivar_error) {
        (Some(i), _) => {
            let h = f.hdu(i)?;
            read_any(&mut f, &h)?.0
        }
        (None, Some(e)) => e,
        (None, None) => fallback_error(&flux0, nrow, ncol)?,
    };
    if eflux0.len() != nrow * ncol {
        return Err("ERROR shape differs from FLUX".into());
    }

    let wl: Vec<f64> = (0..ncol).map(|i| (crval1 + i as f64 * cdelt1) * o.m2a).collect();

    // mean_flux = np.nanmedian(flux[:, 5000:6000]); flux_scale reset when > 1e-3
    let (c0, c1) = py_slice(5000, 6000, ncol);
    let mut flux_scale = o.flux_scale;
    let mut reset = false;
    match &flux0 {
        Arr::F32(v) => {
            let sel: Vec<f32> = (0..nrow).flat_map(|r| v[r * ncol + c0..r * ncol + c1].iter().copied()).collect();
            let m = nanmedian_f32(&sel);
            if m > 1e-3_f32 {
                flux_scale = 1.0;
                reset = true;
                // f"{np.float32}" formats float(x): the repr of the widened float64, not str(np.float32).
                log.push(format!("# mean_flux = {} does not seem to be in 10^-16 cgs", crate::npcompat::py_repr_f64(m as f64)));
            }
        }
        Arr::F64(v) => {
            let sel: Vec<f64> = (0..nrow).flat_map(|r| v[r * ncol + c0..r * ncol + c1].iter().copied()).collect();
            let m = nanmedian_f64(&sel);
            if m > 1e-3 {
                flux_scale = 1.0;
                reset = true;
                // str(np.float64): Python repr, scientific notation at exponents < -4 or >= 16.
                log.push(format!("# mean_flux = {} does not seem to be in 10^-16 cgs", crate::npcompat::py_repr_f64(m)));
            }
        }
        other => {
            // np.nanmedian of an integer array is np.median (float64).
            let v = int_values(other).ok_or("FLUX dtype")?;
            let sel: Vec<i64> = (0..nrow).flat_map(|r| v[r * ncol + c0..r * ncol + c1].iter().copied()).collect();
            let m = int_median(sel);
            if m > 1e-3 {
                flux_scale = 1.0;
                reset = true;
                log.push(format!("# mean_flux = {} does not seem to be in 10^-16 cgs", crate::npcompat::py_repr_f64(m)));
            }
        }
    }
    // After the reset flux_scale is the Python int 1: an integer array times 1 keeps its dtype and values.
    let int_one = reset;
    let scale = |a: Arr| -> Result<Arr> {
        Ok(match a {
            Arr::F32(v) => {
                let s = flux_scale as f32;
                Arr::F32(v.into_iter().map(|x| x * s).collect())
            }
            Arr::F64(v) => Arr::F64(v.into_iter().map(|x| x * flux_scale).collect()),
            other if int_one => other,
            // integer times a Python float: float64
            other => Arr::F64(int_values(&other).ok_or("dtype")?.into_iter().map(|x| x as f64 * flux_scale).collect()),
        })
    };
    let mut flux = scale(flux0)?;
    let mut eflux = scale(eflux0)?;
    let mut hdr = HeaderSubset {
        from_primary,
        crval1: crval1 * o.m2a,
        cdelt1: cdelt1 * o.m2a,
        naxis1: ncol as i64,
        naxis2: nrow as i64,
    };

    if o.sky_hack {
        log.push("# sky re-evaluated".to_string());
        // try: rss_sky = hdu['SKY'].data; sky_hack_f(...)  except: ...
        let attempt: Result<()> = match find("SKY") {
            Some(_) => sky_hack_f(),
            None => Err("KeyError: \"Extension 'SKY' not found.\"".into()),
        };
        if attempt.is_err() {
            log.push("# sky-hack did not work".to_string());
        }
    }

    let mut wl = wl;
    let mut mask = mask;
    let mut lsf = lsf;
    let (mut rows, mut cols) = ((0usize, nrow), (0usize, ncol));
    if let Some((lo, hi)) = o.nx_range {
        log.push(format!("# X-axis trimmed: [{lo}, {hi}]"));
        cols = py_slice(lo, hi, ncol);
        wl = wl[cols.0..cols.1].to_vec();
        hdr.naxis1 = hi - lo + 1;
        hdr.crval1 += lo as f64 * hdr.cdelt1;
    }
    if let Some((lo, hi)) = o.ny_range {
        log.push(format!("# Y-axis trimmed: [{lo}, {hi}]"));
        rows = py_slice(lo, hi, nrow);
        hdr.naxis2 = hi - lo + 1;
    }
    if rows != (0, nrow) || cols != (0, ncol) {
        flux = flux.slice2(ncol, rows, cols);
        eflux = eflux.slice2(ncol, rows, cols);
        mask = mask.slice2(ncol, rows, cols);
        lsf = lsf.map(|a| a.slice2(ncol, rows, cols));
    }
    eflux = match eflux {
        Arr::F32(v) => Arr::F32(v.into_iter().map(f32::abs).collect()),
        Arr::F64(v) => Arr::F64(v.into_iter().map(f64::abs).collect()),
        // np.abs wraps at the minimum of a signed dtype; uint8 is unchanged
        Arr::I16(v) => Arr::I16(v.into_iter().map(i16::wrapping_abs).collect()),
        Arr::I32(v) => Arr::I32(v.into_iter().map(i32::wrapping_abs).collect()),
        Arr::I64(v) => Arr::I64(v.into_iter().map(i64::wrapping_abs).collect()),
        other => other,
    };
    Ok(LvmRss {
        wl,
        flux,
        eflux,
        hdr,
        lsf,
        mask: if o.get_mask { Some(mask) } else { None },
        nrow: rows.1 - rows.0,
        ncol: cols.1 - cols.0,
        log,
    })
}

/// Output of `read_PT` (`dap_tools.py:2695-2764`): an astropy Table with these columns in this order.
#[derive(Clone, Debug, PartialEq)]
pub struct PtTable {
    pub id: Vec<String>,
    /// NumPy `<U{n}` width of the `id` column, fixed by `np.array(exp_fib)` before any row slicing.
    pub id_width: usize,
    pub ra: Vec<f64>,
    pub dec: Vec<f64>,
    pub mask: Vec<bool>,
    pub fiberid: Vec<i64>,
    pub exposure: Vec<i64>,
}

/// Exact translation of `read_PT(fitsfile, agcam_coadd, nobad=False, ny_range=None)`.
///
/// Preserved behaviour: `agcam_coadd` is tested with `os.path.isfile` relative to the working directory
/// (production passes the literal `'none'`); `POSCIRA`/`POSCIDE` are read, and raise `KeyError` when
/// absent, even though they are only used by the `make_radec` branch; when the SLITMAP has `ra`/`dec`
/// those columns are taken without the `nobad` selection, so `nobad=True` with flagged fibres fails on
/// a length mismatch, as in Python; `mask` is always `targettype=='science' & fibstatus==0`.
pub fn read_pt(path: impl AsRef<Path>, agcam_coadd: &str, nobad: bool, ny_range: Option<(i64, i64)>) -> Result<PtTable> {
    let mut f = FitsFile::open(path.as_ref())?;
    let p = f.primary_hdu()?;
    let names = hdu_names(&mut f)?;
    let i = names.iter().position(|x| x == "SLITMAP").ok_or("KeyError: \"Extension 'SLITMAP' not found.\"")?;
    let t = f.hdu(i)?;
    let targettype: Vec<String> = t.read_col(&mut f, "targettype")?;
    let fibstatus: Vec<i64> = t.read_col(&mut f, "fibstatus")?;
    let fiberid_all: Vec<i64> = t.read_col(&mut f, "fiberid")?;
    let n = targettype.len();
    let mask_bad: Vec<bool> = (0..n).map(|k| targettype[k].trim_end() == "science" && fibstatus[k] == 0).collect();
    let sci: Vec<bool> = if nobad { mask_bad.clone() } else { vec![true; n] };
    if Path::new(agcam_coadd).is_file() {
        return Err("read_PT guider-coadd branch (astropy WCS pixel_to_world) not yet replicated".into());
    }
    p.read_key::<f64>(&mut f, "POSCIRA").map_err(|_| "KeyError: \"Keyword 'POSCIRA' not found.\"")?;
    p.read_key::<f64>(&mut f, "POSCIDE").map_err(|_| "KeyError: \"Keyword 'POSCIDE' not found.\"")?;
    let colnames: Vec<String> = match &t.info {
        HduInfo::TableInfo { column_descriptions, .. } => column_descriptions.iter().map(|c| c.name.clone()).collect(),
        _ => return Err("SLITMAP is not a table".into()),
    };
    let has = |c: &str| colnames.iter().any(|x| x == c);
    let (ra, dec): (Vec<f64>, Vec<f64>) = if has("ra") && has("dec") {
        (t.read_col(&mut f, "ra")?, t.read_col(&mut f, "dec")?)
    } else if has("fib_ra") && has("fib_dec") {
        let a: Vec<f64> = t.read_col(&mut f, "fib_ra")?;
        let b: Vec<f64> = t.read_col(&mut f, "fib_dec")?;
        (a.into_iter().zip(&sci).filter(|x| *x.1).map(|x| x.0).collect(),
         b.into_iter().zip(&sci).filter(|x| *x.1).map(|x| x.0).collect())
    } else {
        return Err("read_PT make_radec branch not yet replicated".into());
    };
    let fiberid: Vec<i64> = fiberid_all.into_iter().zip(&sci).filter(|x| *x.1).map(|x| x.0).collect();
    let exposure: i64 = p.read_key(&mut f, "EXPOSURE").map_err(|_| "KeyError: \"Keyword 'exposure' not found.\"")?;
    let id: Vec<String> = fiberid.iter().map(|x| format!("{exposure}.{x}")).collect();
    // Table() then tab['ra']=...: astropy requires equal column lengths
    if ra.len() != id.len() || dec.len() != id.len() || mask_bad.len() != id.len() {
        return Err("ValueError: Inconsistent data column lengths".into());
    }
    let id_width = id.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    let mut out = PtTable { exposure: vec![exposure; id.len()], id, id_width, ra, dec, mask: mask_bad, fiberid };
    if let Some((lo, hi)) = ny_range {
        let (a, b) = py_slice(lo, hi, out.id.len());
        out = PtTable {
            id: out.id[a..b].to_vec(), id_width: out.id_width, ra: out.ra[a..b].to_vec(), dec: out.dec[a..b].to_vec(),
            mask: out.mask[a..b].to_vec(), fiberid: out.fiberid[a..b].to_vec(), exposure: out.exposure[a..b].to_vec(),
        };
    }
    Ok(out)
}

/// `hdr_0.get(key, False)` truthiness for the primary header of `path` (logical keywords; absent is false).
pub fn primary_flag(path: impl AsRef<Path>, key: &str) -> Result<bool> {
    let mut f = FitsFile::open(path.as_ref())?;
    let h = f.primary_hdu()?;
    match h.read_key::<String>(&mut f, key) {
        Ok(v) => {
            let v = v.trim().trim_matches('\'').trim().to_string();
            Ok(!(v.is_empty() || v == "F" || v == "0" || v == "0.0"))
        }
        Err(_) => Ok(false),
    }
}
