//! `lvmdap.dap_tools.load_LVMSIM_rss` (pinned reference): the RSS of the LVM simulator.
use crate::npcompat::np_sum;
use crate::pyfits::{read_hdus, Header, Hdu, Pixels, Value};
use crate::readers::py_slice;
use std::path::Path;

/// A Python `int` or `float` (header values and the `m2a` / `flux_scale` arguments).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PyNum { I(i64), F(f64) }

impl PyNum {
    fn f(self) -> f64 { match self { PyNum::I(i) => i as f64, PyNum::F(f) => f } }
    fn mul(self, o: PyNum) -> Result<PyNum, String> {
        Ok(match (self, o) {
            (PyNum::I(a), PyNum::I(b)) => PyNum::I(a.checked_mul(b).ok_or("Unsupported: int product beyond int64")?),
            (a, b) => PyNum::F(a.f() * b.f()),
        })
    }
    fn add(self, o: PyNum) -> Result<PyNum, String> {
        Ok(match (self, o) {
            (PyNum::I(a), PyNum::I(b)) => PyNum::I(a.checked_add(b).ok_or("Unsupported: int sum beyond int64")?),
            (a, b) => PyNum::F(a.f() + b.f()),
        })
    }
    fn value(self) -> Value { match self { PyNum::I(i) => Value::Int(i), PyNum::F(f) => Value::Float(f) } }
}

/// A C-order 2-D array (float32 or float64).
#[derive(Clone, Debug, PartialEq)]
pub enum Arr2 { F32 { shape: (usize, usize), data: Vec<f32> }, F64 { shape: (usize, usize), data: Vec<f64> } }

impl Arr2 {
    pub fn shape(&self) -> (usize, usize) { match self { Arr2::F32 { shape, .. } | Arr2::F64 { shape, .. } => *shape } }
    /// `a[r0:r1, c0:c1]` with normalised bounds.
    fn sub(&self, (r0, r1): (usize, usize), (c0, c1): (usize, usize)) -> Arr2 {
        fn take<T: Copy>(d: &[T], ncol: usize, r: (usize, usize), c: (usize, usize)) -> Vec<T> {
            (r.0..r.1).flat_map(|i| d[i * ncol + c.0..i * ncol + c.1].iter().copied()).collect()
        }
        let shape = (r1 - r0, c1 - c0);
        match self {
            Arr2::F32 { shape: s, data } => Arr2::F32 { shape, data: take(data, s.1, (r0, r1), (c0, c1)) },
            Arr2::F64 { shape: s, data } => Arr2::F64 { shape, data: take(data, s.1, (r0, r1), (c0, c1)) },
        }
    }
    /// `a * flux_scale` (a Python scalar: weak, so float32 stays float32).
    fn scale(&self, s: PyNum) -> Arr2 {
        match self {
            Arr2::F32 { shape, data } => { let k = s.f() as f32; Arr2::F32 { shape: *shape, data: data.iter().map(|x| x * k).collect() } }
            Arr2::F64 { shape, data } => { let k = s.f(); Arr2::F64 { shape: *shape, data: data.iter().map(|x| x * k).collect() } }
        }
    }
}

/// The wavelength array: int64 when CRVAL1, CDELT1 and `m2a` are all Python ints, float64 otherwise.
#[derive(Clone, Debug, PartialEq)]
pub enum Wl { I64(Vec<i64>), F64(Vec<f64>) }

#[derive(Clone, Debug)]
pub struct LvmsimRss { pub wl: Wl, pub flux: Arr2, pub eflux: Arr2, pub hdr: Header, pub hdr0: Header, pub log: String }

fn image(h: &Hdu, name: &str) -> Result<Arr2, String> {
    let img = h.data.as_ref().ok_or(format!("Unsupported: {name} has no image data"))?;
    if img.shape.len() != 2 { return Err(format!("Unsupported: {name} is not 2-D")); }
    let shape = (img.shape[0], img.shape[1]);
    match &img.pixels {
        Pixels::F32(v) => Ok(Arr2::F32 { shape, data: v.clone() }),
        Pixels::F64(v) => Ok(Arr2::F64 { shape, data: v.clone() }),
        _ => Err(format!("Unsupported: integer {name} image")),
    }
}

/// `np.nanstd(np.abs(a))` over the whole (C-contiguous) array, NumPy 2.3 `_nanvar`: the pairwise sums in the
/// array dtype, both divisions by the count in float64 cast back to the dtype (`_divide_by_count`), then sqrt.
fn nanstd_abs_f32(a: &[f32]) -> f32 {
    let arr0: Vec<f32> = a.iter().map(|x| x.abs()).collect();
    let cnt = arr0.iter().filter(|x| !x.is_nan()).count();
    let mut arr: Vec<f32> = arr0.iter().map(|&x| if x.is_nan() { 0.0 } else { x }).collect();
    let avg = (np_sum(&arr) as f64 / cnt as f64) as f32;
    for (v, &x) in arr.iter_mut().zip(&arr0) { *v = if x.is_nan() { 0.0 } else { *v - avg }; }
    for v in arr.iter_mut() { *v *= *v; }
    if cnt == 0 { return f32::NAN; }
    ((np_sum(&arr) as f64 / cnt as f64) as f32).sqrt()
}
fn nanstd_abs_f64(a: &[f64]) -> f64 {
    let arr0: Vec<f64> = a.iter().map(|x| x.abs()).collect();
    let cnt = arr0.iter().filter(|x| !x.is_nan()).count();
    let mut arr: Vec<f64> = arr0.iter().map(|&x| if x.is_nan() { 0.0 } else { x }).collect();
    let avg = np_sum(&arr) / cnt as f64;
    for (v, &x) in arr.iter_mut().zip(&arr0) { *v = if x.is_nan() { 0.0 } else { *v - avg }; }
    for v in arr.iter_mut() { *v *= *v; }
    if cnt == 0 { return f64::NAN; }
    (np_sum(&arr) / cnt as f64).sqrt()
}

fn num(h: &Header, key: &str) -> Result<PyNum, String> {
    match h.get(key) {
        None => Err(format!("KeyError: \"Keyword '{key}' not found.\"")),
        Some(Value::Int(i)) => Ok(PyNum::I(*i)),
        Some(Value::Float(f)) => Ok(PyNum::F(*f)),
        Some(v) => Err(format!("Unsupported: {key} = {v:?}")),
    }
}

/// Exact translation of `load_LVMSIM_rss(lvm_file, m2a=1, flux_scale=1e16, ny_range=None, nx_range=None)`.
///
/// Replicated:
/// - `hdu['TARGET']`, `hdu['SKY']` (read, unused; KeyError when absent), and the bare `try` around `hdu['ERR']`,
///   whose fallback is `3 * np.nanstd(np.abs(flux)) * np.ones(shape)` (float32 scalar times float64 ones: float64);
/// - the wavelength list `CRVAL1 + i * CDELT1` in Python arithmetic (int or float), `np.array`, `* m2a`;
/// - `* flux_scale` with NumPy 2 weak-scalar promotion;
/// - the header updates (CRVAL1, CDELT1, then NAXIS1/CRVAL1 for `nx_range`, NAXIS2 for `ny_range`) through astropy's
///   value setter, the two `print` lines, and Python slicing.
/// Refused: integer or scaled images, non-2-D TARGET/ERR, non-numeric CRVAL1/CDELT1.
pub fn load_lvmsim_rss(lvm_file: &Path, m2a: PyNum, flux_scale: PyNum, ny_range: Option<(i64, i64)>, nx_range: Option<(i64, i64)>)
    -> Result<LvmsimRss, String> {
    let hdus = read_hdus(lvm_file).map_err(|e| match e {
        crate::pyfits::FitsError::Io(e) if e.kind() == std::io::ErrorKind::NotFound =>
            format!("FileNotFoundError: [Errno 2] No such file or directory: '{}'", lvm_file.display()),
        crate::pyfits::FitsError::Unsupported(m) => format!("Unsupported: {m}"),
        e => format!("OSError: {e:?}"),
    })?;
    let find = |name: &str| hdus.iter().skip(1).find(|h| matches!(h.header.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case(name)))
        .ok_or(format!("KeyError: \"Extension '{name}' not found.\""));
    let hdr0 = hdus.first().ok_or("OSError: Empty or corrupt FITS file")?.header.clone();
    let target = find("TARGET")?;
    let flux0 = image(target, "TARGET")?;
    let mut hdr = target.header.clone();
    find("SKY")?;
    let eflux0 = match find("ERR") {
        Ok(h) => image(h, "ERR")?,
        Err(_) => {
            let shape = flux0.shape();
            let v = match &flux0 { Arr2::F32 { data, .. } => (3f32 * nanstd_abs_f32(data)) as f64, Arr2::F64 { data, .. } => 3.0 * nanstd_abs_f64(data) };
            Arr2::F64 { shape, data: vec![v; shape.0 * shape.1] }
        }
    };
    let naxis1 = match hdr.get("NAXIS1") { Some(Value::Int(i)) => *i, _ => return Err("Unsupported: NAXIS1".into()) };
    let mut wl_py = Vec::with_capacity(naxis1.max(0) as usize);
    for i in 0..naxis1 {
        let crval = num(&hdr, "CRVAL1")?;
        let cdelt = num(&hdr, "CDELT1")?;
        wl_py.push(crval.add(PyNum::I(i).mul(cdelt)?)?);
    }
    if wl_py.is_empty() { return Err("Unsupported: empty wavelength axis".into()); }
    // np.array(list) then * m2a
    let mut wl = if wl_py.iter().all(|x| matches!(x, PyNum::I(_))) {
        let v: Vec<i64> = wl_py.iter().map(|x| match x { PyNum::I(i) => *i, _ => unreachable!() }).collect();
        match m2a {
            PyNum::I(m) => Wl::I64(v.iter().map(|x| x.checked_mul(m).ok_or("Unsupported: int64 overflow")).collect::<Result<_, _>>()?),
            PyNum::F(m) => Wl::F64(v.iter().map(|x| *x as f64 * m).collect()),
        }
    } else {
        let m = m2a.f();
        Wl::F64(wl_py.iter().map(|x| x.f() * m).collect())
    };
    let mut flux = flux0.scale(flux_scale);
    let mut eflux = eflux0.scale(flux_scale);
    let crval = num(&hdr, "CRVAL1")?.mul(m2a)?;
    hdr.setitem("CRVAL1", crval.value()).map_err(|e| format!("Unsupported: {e:?}"))?;
    let cdelt = num(&hdr, "CDELT1")?.mul(m2a)?;
    hdr.setitem("CDELT1", cdelt.value()).map_err(|e| format!("Unsupported: {e:?}"))?;
    let mut log = String::new();
    if let Some((a, b)) = nx_range {
        log.push_str(&format!("# X-axis trimmed: [{a}, {b}]\n"));
        let c = py_slice(a, b, flux.shape().1);
        flux = flux.sub((0, flux.shape().0), c);
        let ce = py_slice(a, b, eflux.shape().1);
        eflux = eflux.sub((0, eflux.shape().0), ce);
        wl = match wl {
            Wl::I64(v) => { let (p, q) = py_slice(a, b, v.len()); Wl::I64(v[p..q].to_vec()) }
            Wl::F64(v) => { let (p, q) = py_slice(a, b, v.len()); Wl::F64(v[p..q].to_vec()) }
        };
        hdr.setitem("NAXIS1", Value::Int(b - a + 1)).map_err(|e| format!("Unsupported: {e:?}"))?;
        let crval = num(&hdr, "CRVAL1")?.add(PyNum::I(a).mul(num(&hdr, "CDELT1")?)?)?;
        hdr.setitem("CRVAL1", crval.value()).map_err(|e| format!("Unsupported: {e:?}"))?;
    }
    if let Some((a, b)) = ny_range {
        log.push_str(&format!("# Y-axis trimmed: [{a}, {b}]\n"));
        let r = py_slice(a, b, flux.shape().0);
        flux = flux.sub(r, (0, flux.shape().1));
        let re = py_slice(a, b, eflux.shape().0);
        eflux = eflux.sub(re, (0, eflux.shape().1));
        hdr.setitem("NAXIS2", Value::Int(b - a + 1)).map_err(|e| format!("Unsupported: {e:?}"))?;
    }
    Ok(LvmsimRss { wl, flux, eflux, hdr, hdr0, log })
}
