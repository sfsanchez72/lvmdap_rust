//! `lvmdap.gaia_photometry` (LVM-DAP 2.1.6): Gaia DR4 BP/RP passbands, RSP template shapes and the per-pair band
//! predictions of `predict_pairs`.
//!
//! NumPy layout details replicated (they decide summation order and the BLAS call):
//! - `passbands()` returns the response as a transposed view, so `weight` in `synthetic_bands` is F-ordered
//!   (2, n): `weight.sum(axis=1)` adds column by column from +0.0, and `weight @ s` is
//!   `cblas_dgemv(RowMajor, Trans, n, 2, A, lda=2)` on that memory;
//! - `np.polyfit`: `vander`, the column norms summed row by row from +0.0, LAPACK `dgelsd` with
//!   `rcond = len(x)*eps`, and the coefficients unscaled;
//! - `np.average(axis=0)`: weights summed, products summed row by row from +0.0, then divided.
//!
//! The pinned etc tables (`gaia_dr4_bp_rp.dat`, `gaia_dr4_g23_r31.dat`) are read from the given directory.
use crate::local_candidates::{mean_bands::mean_bands, nearest_templates::nearest_templates, redden::redden};
use crate::npcompat::{np_interp, np_sum};
use crate::pyfits::{bintable_columns, read_hdus_raw, Column, Header, Pixels, Value};
use std::collections::HashMap;
use std::os::raw::c_int;
use std::path::Path;

const ROW: c_int = 101;
const TRANS: c_int = 112;

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_dgemv64_"]
    fn gemv(layout: c_int, trans: c_int, m: i64, n: i64, alpha: f64, a: *const f64, lda: i64, x: *const f64, incx: i64,
            beta: f64, y: *mut f64, incy: i64);
    #[link_name = "scipy_dgesv_64_"]
    fn dgesv(n: *const i64, nrhs: *const i64, a: *mut f64, lda: *const i64, ipiv: *mut i64, b: *mut f64, ldb: *const i64,
             info: *mut i64);
}

/// `ZERO` (DR4 v3.4 archive zero points).
pub const ZERO: [f64; 2] = [25.3313, 24.7747];

/// `TO_DAP = np.array([3.08514e-21, 1.59466e-21]) * 1e18`.
pub fn to_dap() -> [f64; 2] {
    [3.08514e-21 * 1e18, 1.59466e-21 * 1e18]
}

/// `np.loadtxt(path)` for a whitespace-separated numeric table with `#` comments: rows of floats.
fn loadtxt(path: &Path) -> Result<Vec<Vec<f64>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("OSError: {e}"))?;
    let mut rows = Vec::new();
    for line in text.lines() {
        let body = line.split('#').next().unwrap_or("");
        let fields: Vec<&str> = body.split_whitespace().collect();
        if fields.is_empty() { continue; }
        let row: Result<Vec<f64>, _> = fields.iter().map(|f| f.parse::<f64>()).collect();
        rows.push(row.map_err(|_| format!("ValueError: could not convert string to float in {line:?}"))?);
    }
    if let Some(w) = rows.first().map(|r| r.len()) {
        if rows.iter().any(|r| r.len() != w) { return Err("ValueError: the number of columns changed".into()); }
    }
    Ok(rows)
}

/// `passbands()`: (wavelength in A, [BP, RP] responses with 99.99 -> 0).
#[derive(Clone, Debug)]
pub struct Passbands { pub wave: Vec<f64>, pub response: [Vec<f64>; 2] }

pub fn passbands(etc: &Path) -> Result<Passbands, String> {
    let rows = loadtxt(&etc.join("gaia_dr4_bp_rp.dat"))?;
    let wave = rows.iter().map(|r| r[0] * 10.0).collect();
    let band = |c: usize| rows.iter().map(|r| if r[c] == 99.99 { 0.0 } else { r[c] }).collect();
    Ok(Passbands { wave, response: [band(1), band(2)] })
}

/// `extinction_curve()`: (wavelength, relative extinction).
pub fn extinction_curve(etc: &Path) -> Result<(Vec<f64>, Vec<f64>), String> {
    let rows = loadtxt(&etc.join("gaia_dr4_g23_r31.dat"))?;
    if rows.first().map(|r| r.len()) != Some(2) { return Err("ValueError: expected two columns".into()); }
    Ok((rows.iter().map(|r| r[0]).collect(), rows.iter().map(|r| r[1]).collect()))
}

/// `np.gradient(wave)` (unit spacing, edge_order 1).
fn np_gradient(f: &[f64]) -> Result<Vec<f64>, String> {
    let n = f.len();
    if n < 2 { return Err("ValueError: Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.".into()); }
    let mut out = vec![0.0; n];
    for i in 1..n - 1 { out[i] = (f[i + 1] - f[i - 1]) / 2.0; }
    out[0] = (f[1] - f[0]) / 1.0;
    out[n - 1] = (f[n - 1] - f[n - 2]) / 1.0;
    Ok(out)
}

/// `synthetic_bands(wave, spectrum, valid, response)` with `response` as `passbands()` returns it (the transposed,
/// F-ordered view).
pub fn synthetic_bands(wave: &[f64], spectrum: &[f64], valid: &[bool], response: &[Vec<f64>; 2]) -> Result<[f64; 2], String> {
    let n = wave.len();
    let grad = np_gradient(wave)?;
    // F-ordered weight: element (r, j) at j*2 + r
    let mut weight = vec![0.0; 2 * n];
    for j in 0..n {
        for r in 0..2 {
            weight[j * 2 + r] = if valid[j] { response[r][j] * wave[j] * grad[j] } else { 0.0 };
        }
    }
    let mut total = [0.0f64; 2];
    for j in 0..n {
        for r in 0..2 { total[r] += weight[j * 2 + r]; }
    }
    let s: Vec<f64> = (0..n).map(|j| if valid[j] { spectrum[j] } else { 0.0 }).collect();
    let mut num = [0.0f64; 2];
    // SAFETY: weight is n x 2 row-major (lda 2), s has n values, num has 2.
    unsafe { gemv(ROW, TRANS, n as i64, 2, 1.0, weight.as_ptr(), 2, s.as_ptr(), 1, 0.0, num.as_mut_ptr(), 1) };
    Ok([0, 1].map(|r| if total[r] > 0.0 { num[r] / total[r] } else { f64::NAN }))
}

/// `np.linalg.solve(A, b)` for a 2x2 row-major A.
fn solve2(a: [f64; 4], b: [f64; 2]) -> Result<[f64; 2], String> {
    let mut af = [a[0], a[2], a[1], a[3]];
    let mut bf = b;
    let (n, nrhs) = (2i64, 1i64);
    let mut ipiv = [0i64; 2];
    let mut info = 0i64;
    // SAFETY: 2 x 2 column-major A, 2-vector b.
    unsafe { dgesv(&n, &nrhs, af.as_mut_ptr(), &n, ipiv.as_mut_ptr(), bf.as_mut_ptr(), &n, &mut info) };
    if info > 0 { return Err("LinAlgError: Singular matrix".into()); }
    Ok(bf)
}

/// `match_bp_rp(wave, spectrum, response, observed)` -> (a, b).
pub fn match_bp_rp(wave: &[f64], spectrum: &[f64], response: &[Vec<f64>; 2], observed: [f64; 2]) -> Result<[f64; 2], String> {
    let valid: Vec<bool> = spectrum.iter().map(|v| v.is_finite()).collect();
    let sx: Vec<f64> = spectrum.iter().zip(wave).map(|(s, w)| s * ((w - 6500.0) / 1000.0)).collect();
    let m0 = synthetic_bands(wave, spectrum, &valid, response)?;
    let m1 = synthetic_bands(wave, &sx, &valid, response)?;
    solve2([m0[0], m1[0], m0[1], m1[1]], observed)
}

/// `load_rsp(filename)`: (wave, spectra row-major (n_models, n_wave), grid (n_models, 2) of TEFF, LOGG).
#[derive(Clone, Debug)]
pub struct RspLibrary { pub native: Vec<f64>, pub spectra: Vec<f64>, pub n_wave: usize, pub grid: Vec<f64> }

fn card(h: &Header, k: &str) -> Option<f64> {
    match h.get(k) { Some(Value::Int(v) | Value::NpInt(v)) => Some(*v as f64), Some(v) => v.as_f64(), None => None }
}

fn col_f64(c: &Column) -> Vec<f64> {
    match c {
        Column::F32(v) => v.iter().map(|&x| x as f64).collect(),
        Column::F64(v) => v.clone(),
        Column::I16(v) => v.iter().map(|&x| x as f64).collect(),
        Column::I32(v) => v.iter().map(|&x| x as f64).collect(),
        Column::I64(v) => v.iter().map(|&x| x as f64).collect(),
        Column::U8(v) => v.iter().map(|&x| x as f64).collect(),
        Column::Bool(v) => v.iter().map(|&x| x as u8 as f64).collect(),
    }
}

pub fn load_rsp(filename: &Path) -> Result<RspLibrary, String> {
    let hdus = read_hdus_raw(filename).map_err(|e| format!("OSError: {e:?}"))?;
    let (h0, raw0) = hdus.first().cloned().ok_or("IndexError: no HDU")?;
    let nw = card(&h0, "NAXIS1").ok_or("KeyError: NAXIS1")? as usize;
    let nm = card(&h0, "NAXIS2").ok_or("KeyError: NAXIS2")? as usize;
    let bitpix = card(&h0, "BITPIX").ok_or("KeyError: BITPIX")? as i64;
    if h0.contains("BZERO") || h0.contains("BSCALE") { return Err("Unsupported: scaled template data".into()); }
    let nb = nw * nm * (bitpix.unsigned_abs() as usize / 8);
    let pix = Pixels::from_be_bytes(bitpix, raw0.get(..nb).ok_or("OSError: truncated data")?).map_err(|e| format!("{e:?}"))?;
    let spectra: Vec<f64> = match pix {
        Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::F64(v) => v,
        Pixels::I16(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I32(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I64(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::U8(v) => v.iter().map(|&x| x as f64).collect(),
    };
    let crval = card(&h0, "CRVAL1").ok_or("KeyError: \"Keyword 'CRVAL1' not found.\"")?;
    let cdelt = card(&h0, "CDELT1").ok_or("KeyError: \"Keyword 'CDELT1' not found.\"")?;
    let crpix_int = matches!(h0.get("CRPIX1"), None | Some(Value::Int(_) | Value::NpInt(_)));
    let crpix = card(&h0, "CRPIX1").unwrap_or(1.0);
    let native = (0..nw).map(|i| {
        let t = if crpix_int { ((i as i64 + 1) - crpix as i64) as f64 } else { (i as i64 + 1) as f64 - crpix };
        crval + cdelt * t
    }).collect();
    let (hp, rawp) = hdus.iter().find(|(h, _)| matches!(h.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case("PARAMETERS")))
        .cloned().ok_or("KeyError: \"Extension 'PARAMETERS' not found.\"")?;
    let cols = bintable_columns(&hp, &rawp).map_err(|e| format!("{e:?}"))?;
    let find = |name: &str| cols.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, c)| col_f64(c)).ok_or(format!("KeyError: {name}"));
    let (teff, logg) = (find("TEFF")?, find("LOGG")?);
    let grid = teff.iter().zip(&logg).flat_map(|(t, g)| [*t, *g]).collect();
    Ok(RspLibrary { native, spectra, n_wave: nw, grid })
}

/// `np.polyfit(x, y, deg)` (rcond None, no weights): coefficients, highest power first.
pub fn np_polyfit(x: &[f64], y: &[f64], deg: usize) -> Result<Vec<f64>, String> {
    if x.is_empty() { return Err("TypeError: expected non-empty vector for x".into()); }
    if x.len() != y.len() { return Err("TypeError: expected x and y to have same length".into()); }
    let order = deg + 1;
    let m = x.len();
    let x: Vec<f64> = x.iter().map(|v| v + 0.0).collect();
    let y: Vec<f64> = y.iter().map(|v| v + 0.0).collect();
    let rcond = m as f64 * f64::EPSILON;
    // vander(x, order): column order - 1 - k holds x**k by multiply.accumulate
    let mut lhs = vec![0.0; m * order];
    for r in 0..m {
        let mut p = 1.0;
        lhs[r * order + order - 1] = 1.0;
        for k in 1..order {
            p = if k == 1 { x[r] } else { p * x[r] };
            lhs[r * order + order - 1 - k] = p;
        }
    }
    let mut scale = vec![0.0f64; order];
    for r in 0..m {
        for c in 0..order { scale[c] += lhs[r * order + c] * lhs[r * order + c]; }
    }
    for s in scale.iter_mut() { *s = s.sqrt(); }
    for r in 0..m {
        for c in 0..order { lhs[r * order + c] /= scale[c]; }
    }
    let (c, _rank) = crate::synthesis::np_lstsq(&lhs, m, order, &y, rcond)
        .ok_or("LinAlgError: SVD did not converge in Linear Least Squares")?;
    Ok(c.iter().zip(&scale).map(|(a, s)| a / s).collect())
}

/// `linear_extrapolate(wave, native, spectrum)`.
pub fn linear_extrapolate(wave: &[f64], native: &[f64], spectrum: &[f64]) -> Result<Vec<f64>, String> {
    let mut result = np_interp(wave, native, spectrum);
    let nn = native.len();
    for (left, end) in [(true, 0usize), (false, nn - 1)] {
        let outside: Vec<bool> = wave.iter().map(|&w| if left { w < native[end] } else { w > native[end] }).collect();
        if !outside.iter().any(|&o| o) { continue; }
        let offset: Vec<f64> = native.iter().map(|v| v - native[end]).collect();
        let edge: Vec<usize> = (0..nn).filter(|&k| offset[k].abs() <= 200.0).collect();
        let ox: Vec<f64> = edge.iter().map(|&k| offset[k]).collect();
        let oy: Vec<f64> = edge.iter().map(|&k| spectrum[k]).collect();
        let slope = np_polyfit(&ox, &oy, 1)?[0];
        for (k, &o) in outside.iter().enumerate() {
            if o { result[k] = spectrum[end] + slope * (wave[k] - native[end]); }
        }
    }
    Ok(result)
}

/// `rsp_template_shape(library, temperature, gravity)` -> (shape, indices); the native grid is `library.native`.
pub fn rsp_template_shape(lib: &RspLibrary, temperature: f64, gravity: f64) -> Result<(Vec<f64>, Vec<i64>), String> {
    let (indices, distance) = nearest_templates(&lib.grid, temperature, gravity);
    let exact: Vec<bool> = distance.iter().map(|&d| d == 0.0).collect();
    let weights: Vec<f64> = if exact.iter().any(|&e| e) {
        exact.iter().map(|&e| if e { 1.0 } else { 0.0 }).collect()
    } else {
        distance.iter().map(|d| 1.0 / d).collect()
    };
    let scl = np_sum(&weights);
    if scl == 0.0 { return Err("ZeroDivisionError: Weights sum to zero, can't be normalized".into()); }
    let nw = lib.n_wave;
    let mut acc = vec![0.0f64; nw];
    for (q, &ix) in indices.iter().enumerate() {
        let row = &lib.spectra[ix as usize * nw..(ix as usize + 1) * nw];
        for c in 0..nw { acc[c] += row[c] * weights[q]; }
    }
    Ok((acc.iter().map(|v| v / scl).collect(), indices))
}

/// The model tuple of `fit_rsp_spectrum`: (native, shape, a0, (a, b)).
#[derive(Clone, Debug)]
pub struct RspModel { pub native: Vec<f64>, pub shape: Vec<f64>, pub a0: f64, pub ab: [f64; 2] }

#[derive(Clone, Debug)]
pub struct GaiaTables { pub passbands: Passbands, pub extinction: (Vec<f64>, Vec<f64>) }

impl GaiaTables {
    pub fn load(etc: &Path) -> Result<Self, String> {
        Ok(Self { passbands: passbands(etc)?, extinction: extinction_curve(etc)? })
    }
    fn redden(&self, wave: &[f64], spectrum: &[f64], a0: f64) -> Vec<f64> {
        redden(wave, spectrum, a0, &self.extinction.0, &self.extinction.1)
    }
}

/// `fit_rsp_spectrum(library, temperature, gravity, a0, observed)`.
pub fn fit_rsp_spectrum(lib: &RspLibrary, temperature: f64, gravity: f64, a0: f64, observed: [f64; 2], t: &GaiaTables)
                        -> Result<RspModel, String> {
    let (shape, _) = rsp_template_shape(lib, temperature, gravity)?;
    let pb = &t.passbands;
    let reddened = t.redden(&pb.wave, &linear_extrapolate(&pb.wave, &lib.native, &shape)?, a0);
    let ab = match_bp_rp(&pb.wave, &reddened, &pb.response, observed)?;
    Ok(RspModel { native: lib.native.clone(), shape, a0, ab })
}

/// `evaluate_rsp(wave, model)`.
pub fn evaluate_rsp(wave: &[f64], model: &RspModel, t: &GaiaTables) -> Result<Vec<f64>, String> {
    let shape = linear_extrapolate(wave, &model.native, &model.shape)?;
    let red = t.redden(wave, &shape, model.a0);
    let [a, b] = model.ab;
    Ok(red.iter().zip(wave).map(|(r, w)| r * (a + b * (w - 6500.0) / 1000.0)).collect())
}

/// The star-table columns `predict_pairs` reads through `gs.values` (masked entries and absent columns as NaN).
#[derive(Clone, Debug)]
pub struct StarColumns { pub bp_mag: Vec<f64>, pub rp_mag: Vec<f64>, pub teff: Vec<f64>, pub azero: Vec<f64>, pub logg: Vec<f64> }

/// `predict_pairs(stars, wave, spectra, errors, bad, continuum, fi, si, library=)` -> (result rows of the four
/// `gs.BANDS` means, methods). `spectra` is (nrow, len(wave)) C order or None; `errors` and `continuum` are unused by
/// the reference and therefore omitted.
#[allow(clippy::too_many_arguments)]
pub fn predict_pairs(stars: &StarColumns, wave: &[f64], spectra: Option<&[f64]>, bad: &[bool], fi: &[i64], si: &[i64],
                     lib: &RspLibrary, t: &GaiaTables) -> Result<(Vec<[f64; 4]>, Vec<String>), String> {
    predict_pairs_typed(stars, wave, spectra, None, bad, fi, si, lib, t)
}

/// `predict_pairs` with the stellar spectra given as float32 (`spectra32`, e.g. `output_model[1]`) or float64.
#[allow(clippy::too_many_arguments)]
pub fn predict_pairs_typed(stars: &StarColumns, wave: &[f64], spectra: Option<&[f64]>, spectra32: Option<&[f32]>, bad: &[bool], fi: &[i64], si: &[i64],
                           lib: &RspLibrary, t: &GaiaTables) -> Result<(Vec<[f64; 4]>, Vec<String>), String> {
    let np_ = fi.len();
    let mut result = vec![[f64::NAN; 4]; np_];
    let mut methods = vec!["missing_bp_rp".to_string(); np_];
    if np_ == 0 { return Ok((result, methods)); }
    let to = to_dap();
    let observed: Vec<[f64; 2]> = (0..stars.bp_mag.len()).map(|s| {
        let m = [stars.bp_mag[s], stars.rp_mag[s]];
        [0, 1].map(|b| 10f64.powf(0.4 * (ZERO[b] - m[b])) * to[b])
    }).collect();
    let (temps, ext, grav) = (&stars.teff, &stars.azero, &stars.logg);
    let known: Vec<usize> = (0..temps.len()).filter(|&s| temps[s].is_finite() && temps[s] > 0.0 && grav[s].is_finite() && ext[s].is_finite()).collect();
    let mean = |v: &Vec<f64>| np_sum(&known.iter().map(|&s| v[s]).collect::<Vec<_>>()) / known.len() as f64;
    let field = if known.is_empty() { None } else { Some((mean(temps), mean(grav), mean(ext))) };
    let mut rsp: HashMap<i64, [f64; 4]> = HashMap::new();
    let mut average: Option<Option<Vec<f64>>> = None;
    let bands = |shape: &[f64]| -> [f64; 4] {
        let valid: Vec<bool> = shape.iter().map(|v| v.is_finite()).collect();
        let m = mean_bands(wave, shape, &valid);
        [m[0], m[1], m[2], m[3]]
    };
    for pair in 0..np_ {
        let star = si[pair];
        let s = star as usize;
        if !observed[s].iter().all(|o| o.is_finite() && *o > 0.0) { continue; }
        let temperature = temps[s];
        if temperature.is_finite() && temperature > 0.0 && grav[s].is_finite() {
            if !ext[s].is_finite() {
                methods[pair] = "missing_a0".into();
                continue;
            }
            if !rsp.contains_key(&star) {
                let fitted = fit_rsp_spectrum(lib, temperature, grav[s], ext[s], observed[s], t)?;
                rsp.insert(star, bands(&evaluate_rsp(wave, &fitted, t)?));
            }
            result[pair] = rsp[&star];
            methods[pair] = "RSP template".into();
        } else if let Some((ft, fg, fe)) = field {
            if !rsp.contains_key(&star) {
                let fitted = fit_rsp_spectrum(lib, ft, fg, fe, observed[s], t)?;
                rsp.insert(star, bands(&evaluate_rsp(wave, &fitted, t)?));
            }
            result[pair] = rsp[&star];
            methods[pair] = "RSP field mean".into();
        } else {
            if spectra.is_none() && spectra32.is_none() {
                methods[pair] = "no_fiber_stellar_model".into();
                continue;
            }
            if average.is_none() {
                average = Some(match (spectra32, spectra) {
                    (Some(s32), _) => crate::recipe_ports::mean_line_free_f32(wave, s32, bad, wave.len()),
                    (None, Some(sp)) => crate::recipe_ports::mean_line_free(wave, sp, bad, wave.len()),
                    (None, None) => unreachable!(),
                });
            }
            let Some(Some(shape)) = average.as_ref() else {
                methods[pair] = "no_line_free_spectrum".into();
                continue;
            };
            if !rsp.contains_key(&star) {
                let pb = &t.passbands;
                let extended = linear_extrapolate(&pb.wave, wave, shape)?;
                let [a, b] = match_bp_rp(&pb.wave, &extended, &pb.response, observed[s])?;
                let model: Vec<f64> = shape.iter().zip(wave).map(|(v, w)| v * (a + b * (w - 6500.0) / 1000.0)).collect();
                rsp.insert(star, bands(&model));
            }
            result[pair] = rsp[&star];
            methods[pair] = "mean line-free spectrum".into();
        }
        if !result[pair][2].is_finite() { methods[pair] = "invalid_synthetic_bp_rp".into(); }
    }
    Ok((result, methods))
}
