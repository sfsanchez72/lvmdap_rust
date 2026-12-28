//! Legacy non-parametric emission-line moments (pinned reference 8d55494):
//! `pyFIT3D.common.tools.momana_spec_wave`, `momana_spec_wave_250427`, `flux_elines_cube_EW` and
//! `flux_elines_tools.flux_elines_RSS_EW`, `flux_elines_RSS_EW_tab_250427`, `flux_elines_RSS_EW_cl_250427`.
//!
//! Replicated as written, including their imperfections: the Monte Carlo noise is drawn from the global legacy
//! `np.random` stream (`uniform`, MT19937) in loop order; the second moment loop reuses the last wavelength `w` of
//! the first loop and the third reuses its last `e_val`; continuum windows are Python slices (negative ends wrap);
//! `astype(int)` turns NaN/overflow into INT64_MIN; `int()` raises on NaN/inf; the RSS A_corr mask uses fibre 0's
//! window for every fibre; inputs are modified in place (NaN flux -> 0, clipped errors, NaN continuum -> mean);
//! `flux_elines_RSS_EW` raises NameError (`tmp_oline`) as soon as a catalogue line falls in range.
//! Console prints and matplotlib figures are not reproduced (`plot=1` is refused where it would draw).
use crate::flux_elines::{flux_elines_rss_ew_tab, FluxElinesError, NpMetadata, TabOpts};
use crate::npcompat::{np_median, np_sum, py_repr_f64};
use crate::rng::LegacyRandomState;

pub const C: f64 = 299792.458;
const NAN: f64 = f64::NAN;

#[derive(Debug, Clone, PartialEq)]
pub enum LegacyError {
    Value(String),
    Overflow(String),
    Index(String),
    Type(String),
    Key(String),
    Name(String),
    FileNotFound(String),
    Unsupported(String),
}
use LegacyError::*;

impl From<FluxElinesError> for LegacyError {
    fn from(e: FluxElinesError) -> Self {
        match e {
            FluxElinesError::Value(s) => Value(s),
            FluxElinesError::LinAlg(s) => Value(format!("LinAlgError: {s}")),
            FluxElinesError::Unsupported(s) => Unsupported(s),
        }
    }
}

/// `__sigma_to_FWHM__ = 2*(2*np.log(2))**0.5`.
pub fn sigma_to_fwhm() -> f64 { 2.0 * (2.0 * 2.0f64.ln()).powf(0.5) }

fn sqrt2pi() -> f64 { (2.0 * std::f64::consts::PI).sqrt() }

extern "C" {
    fn pow(x: f64, y: f64) -> f64;
}

/// `x ** 2` on a NumPy float64 scalar (`npy_pow`, i.e. glibc `pow`; kept opaque so it is not folded to `x*x`).
fn sq(x: f64) -> f64 {
    // SAFETY: glibc pow is a pure function of two doubles.
    unsafe { pow(x, std::hint::black_box(2.0)) }
}

/// Python `int(x)` for a float.
fn py_int(x: f64) -> Result<i64, LegacyError> {
    if x.is_nan() { return Err(Value("cannot convert float NaN to integer".into())); }
    if x.is_infinite() { return Err(Overflow("cannot convert float infinity to integer".into())); }
    let t = x.trunc();
    if t.abs() >= 9.2e18 { return Err(Unsupported("integer beyond int64".into())); }
    Ok(t as i64)
}

/// NumPy `astype(int)` on x86-64 (cvttsd2si): NaN and out-of-range values become INT64_MIN.
fn astype_int(x: f64) -> i64 {
    if x.is_nan() || x >= 9223372036854775808.0 || x < -9223372036854775808.0 { i64::MIN } else { x.trunc() as i64 }
}

/// Python slice `a[start:stop]` bounds (step 1).
fn py_slice(n: usize, start: i64, stop: i64) -> (usize, usize) {
    let n = n as i64;
    let fix = |v: i64| if v < 0 { (v + n).max(0) } else { v.min(n) };
    let (a, b) = (fix(start), fix(stop));
    if a >= b { (a as usize, a as usize) } else { (a as usize, b as usize) }
}

fn mean(a: &[f64]) -> f64 { np_sum(a) / a.len() as f64 }

/// `np.std(a, ddof=1)`.
fn std1(a: &[f64]) -> f64 {
    let m = mean(a);
    let sq: Vec<f64> = a.iter().map(|x| { let d = x - m; d * d }).collect();
    let div = (a.len() as i64 - 1).max(0) as f64;
    (np_sum(&sq) / div).sqrt()
}

/// `pyFIT3D.common.stats.std_m`.
fn std_m(a: &[f64]) -> f64 {
    if a.is_empty() { return 0.0; }
    let m = np_median(a);
    let mut s = 0.0;
    for &x in a { s += sq(x - m); }
    s /= (a.len() as i64 - 1) as f64;
    s.sqrt()
}

/// `str(np.float32(x))`: shortest round-trip float32 digits; NumPy 2.3 prints float32 positionally only for
/// `1e-4 <= |x| < 1e6` (compared in double precision, so float32(1e-4) = 9.99999975e-05 prints as `1e-04`, and
/// 1e6 as `1e+06`), unlike the [1e-4, 1e16) range of float64. Established empirically against NumPy 2.3.5.
pub fn py_str_f32(x: f32) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    if x == 0.0 { return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() }; }
    let s = format!("{x:e}");
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    let a = (x as f64).abs();
    if (1e-4..1e6).contains(&a) {
        let s = format!("{x}");
        if s.contains('.') { s } else { format!("{s}.0") }
    } else {
        format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Variant { Classic { sigma_we: f64 }, V250427 }

/// `momana_spec_wave(gas, wave, vel, sigma, crval, cdelt, n_MC, egas, flux_ssp, sigma_we, f_width)`.
#[allow(clippy::too_many_arguments)]
pub fn momana_spec_wave(gas: &[f64], wave: f64, vel: f64, sigma: f64, crval: f64, cdelt: f64, n_mc: i64,
                        egas: Option<&[f64]>, ssp: Option<&[f64]>, sigma_we: f64, f_width: f64,
                        rng: &mut LegacyRandomState) -> Result<[f64; 8], LegacyError> {
    momana_core(gas, wave, vel, sigma, crval, cdelt, n_mc, egas, ssp, f_width, Variant::Classic { sigma_we }, rng)
}

/// `momana_spec_wave_250427(gas, wave, vel, sigma, crval, cdelt, n_MC, egas, flux_ssp, f_width)`.
#[allow(clippy::too_many_arguments)]
pub fn momana_spec_wave_250427(gas: &[f64], wave: f64, vel: f64, sigma: f64, crval: f64, cdelt: f64, n_mc: i64,
                               egas: Option<&[f64]>, ssp: Option<&[f64]>, f_width: f64,
                               rng: &mut LegacyRandomState) -> Result<[f64; 8], LegacyError> {
    momana_core(gas, wave, vel, sigma, crval, cdelt, n_mc, egas, ssp, f_width, Variant::V250427, rng)
}

// `n_I0 += 1` in the S_now loop is a dead store in the reference too; kept for line-by-line correspondence.
#[allow(clippy::too_many_arguments, unused_assignments)]
fn momana_core(gas: &[f64], wave: f64, vel: f64, sigma: f64, crval: f64, cdelt: f64, n_mc: i64,
               egas: Option<&[f64]>, ssp: Option<&[f64]>, f_width: f64, var: Variant, rng: &mut LegacyRandomState)
               -> Result<[f64; 8], LegacyError> {
    let nw = gas.len();
    let zeros = vec![0.0; nw];
    let ssp = ssp.unwrap_or(&zeros);
    let egas = egas.unwrap_or(&zeros);
    if n_mc < 0 { return Err(Value("negative dimensions are not allowed".into())); }
    let nmc = n_mc as usize;
    let s2p = sqrt2pi();
    let sfw = sigma_to_fwhm();
    let (mut a_i0, mut a_i1, mut a_i2, mut a_i2n, mut a_v) = (vec![0.0; nmc], vec![0.0; nmc], vec![0.0; nmc], vec![0.0; nmc], vec![0.0; nmc]);
    let (mut start_w, mut end_w) = (NAN, NAN);
    // Python function-scope variables that survive loop iterations
    let mut w = NAN;
    let mut e_val = NAN;
    let mut f1 = NAN;
    for i_mc in 0..nmc {
        let (mut i0, mut i1, mut i2, mut i2_new, mut vel_i1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let f = 1.0 + vel / C;
        start_w = wave * f - f_width * sfw * sigma;
        end_w = wave * f + f_width * sfw * sigma;
        let mut start_i = py_int((start_w - crval) / cdelt)?;
        let mut end_i = py_int((end_w - crval) / cdelt)?;
        let n = nw as i64;
        if start_i < 0 { start_i = 0; }
        if start_i >= n { start_i = n - 1; }
        if end_i < 0 { end_i = 0; }
        if end_i >= n { end_i = n - 1; }
        let len = end_i - start_i + 1;
        if len < 0 { return Err(Value("negative dimensions are not allowed".into())); }
        let rnd_a: Vec<f64> = if i_mc == 0 { vec![0.0; len as usize] }
                              else { (0..len).map(|_| 0.5 - (0.0 + 1.0 * rng.random_sample())).collect() };
        let mut n_i0: i64 = 0;
        let mut s_we = 0.0f64;
        let mut sum_val_abs = 0.0f64;
        for iz in start_i..end_i {
            let mut val = gas[iz as usize];
            e_val = egas[iz as usize];
            val += rnd_a[n_i0 as usize] * e_val;
            w = crval + iz as f64 * cdelt;
            let we = match var {
                Variant::Classic { sigma_we } => {
                    if sigma_we > 0.0 {
                        sigma_we * s2p * (-0.5 * sq((w - wave * f) / sigma_we)).exp()
                    } else { cdelt }
                }
                Variant::V250427 => {
                    sq((-0.5 * sq((w - wave * f) / sigma)).exp())
                }
            };
            val *= we;
            i0 += val * s2p;
            i1 += val.abs() * w;
            s_we += we;
            sum_val_abs += val.abs();
            n_i0 += 1;
        }
        if n_i0 != 0 {
            s_we /= n_i0 as f64;
            i0 = match var {
                Variant::Classic { sigma_we } if sigma_we <= 0.0 => i0 / s2p,
                _ => i0 / n_i0 as f64 / s_we,
            };
            if sum_val_abs != 0.0 {
                i1 /= sum_val_abs;
                if i1 != 0.0 && i0 != 0.0 { vel_i1 = (i1 / wave - 1.0) * C; }
                s_we = 0.0;
                for iz in start_i..end_i {
                    let mut val = gas[iz as usize];
                    val = val * sigma.abs() * s2p;
                    f1 = 1.0 + vel_i1 / C;
                    if i0 > 0.0 && val > 0.0 && i0 > val {
                        let s_now = (w - wave * f1) / (2.0 * (i0.ln() - val.ln())).sqrt();
                        if s_now > 0.0 {
                            let we = val / i0;
                            i2 += s_now * we;
                            s_we += we;
                            n_i0 += 1;
                        }
                    }
                }
                i2 = if s_we > 0.0 { i2 / s_we / sfw } else { sigma };
                n_i0 = 0;
                i2_new = 0.0;
                sum_val_abs = 0.0;
                for iz in start_i..end_i {
                    w = crval + iz as f64 * cdelt;
                    let mut val = gas[iz as usize];
                    val += rnd_a[n_i0 as usize] * e_val * 0.5;
                    let we1 = match var {
                        Variant::Classic { sigma_we } => {
                            if sigma_we > 0.0 {
                                1.0 / (sigma_we * s2p) * (-0.5 * sq((w - wave * f1) / sigma_we)).exp()
                            } else { 1.0 / (end_i - start_i).abs() as f64 }
                        }
                        Variant::V250427 => (-0.5 * sq((w - wave * f1) / sigma)).exp(),
                    };
                    if i0 > 0.0 && val > 0.0 {
                        i2_new += val.abs() * sq(w - wave * f1) * we1;
                        sum_val_abs += val.abs() * we1;
                    }
                    n_i0 += 1;
                }
                i2_new = if sum_val_abs > 0.0 { i2_new / sum_val_abs } else { sigma };
            }
        }
        a_i0[i_mc] = i0;
        a_i1[i_mc] = i1;
        a_i2[i_mc] = i2;
        a_i2n[i_mc] = i2_new;
        a_v[i_mc] = vel_i1;
    }
    let (i0, i2, vel_i1, mut s_i0, mut s_i2, mut s_vel);
    if nmc > 1 {
        i0 = mean(&a_i0);
        let root = np_median(&a_i2n).abs().sqrt();
        i2 = match var { Variant::Classic { .. } => sfw * root, Variant::V250427 => 2.0f64.sqrt() * sfw * root };
        vel_i1 = mean(&a_v);
        s_i0 = sfw * std1(&a_i0);
        s_i2 = std_m(&a_i2n).sqrt();
        s_vel = std1(&a_v);
    } else {
        if nmc == 0 { return Err(Index("index 0 is out of bounds for axis 0 with size 0".into())); }
        i0 = a_i0[0];
        i2 = a_i2[0];
        vel_i1 = a_v[0];
        s_i0 = 0.0;
        s_i2 = 0.0;
        s_vel = 0.0;
    }
    let _ = &a_i1;
    s_i0 = s_i0.abs();
    s_i2 = s_i2.abs();
    s_vel = s_vel.abs();
    let window_stats = |arr: &[f64], s0: i64, e0: i64, s1: i64, e1: i64| {
        let (a, b) = py_slice(nw, s0, e0);
        let (c, d) = py_slice(nw, s1, e1);
        let (c0, c1) = (&arr[a..b], &arr[c..d]);
        let val_cont = 0.5 * (mean(c0) + mean(c1));
        let (sd0, sd1) = (std1(c0), std1(c1));
        (val_cont, ((sq(sd0) + sq(sd1)) / 2.0).sqrt())
    };
    let n = nw as i64;
    let idx = || -> Result<(i64, i64, i64, i64), LegacyError> {
        Ok((py_int((start_w - 60.0 - crval) / cdelt)?, py_int((start_w - 30.0 - crval) / cdelt)?,
            py_int((end_w + 30.0 - crval) / cdelt)?, py_int((end_w + 60.0 - crval) / cdelt)?))
    };
    let (mut s0, mut e0, mut s1, mut e1) = idx()?;
    if s0 < 0 { s0 = 0; }
    if s1 < 0 { s1 = 0; }
    if e0 >= n { e0 = n - 4; }
    if e1 >= n { e1 = n - 1; }
    let (_, e_val_cont) = window_stats(gas, s0, e0, s1, e1);
    s_i0 = (sq(s_i0) + sq(e_val_cont * i2)).sqrt();
    s_i2 = (sq(s_i2) + sq(e_val_cont / i2) + sq(0.1 * i2)).sqrt();
    s_vel = (sq(s_vel) + sq(e_val_cont * (s_i2 / 5500.0) * C) + sq(0.02 * i2 / wave * C)).sqrt();
    let (mut s0, mut e0, mut s1, mut e1) = idx()?;
    if s0 < 0 { s0 = 0; }
    if s1 < 0 { s1 = 0; }
    if e0 > n - 1 { e0 = n - 1; }
    if e1 > n - 1 { e1 = n - 1; }
    let (val_cont, e_val_cont) = window_stats(ssp, s0, e0, s1, e1);
    let (mut ew, e_ew);
    if val_cont != 0.0 || val_cont.is_nan() {
        ew = -1.0 * i0 / val_cont.abs();
        e_ew = s_i0.abs() / val_cont.abs() + i0 * e_val_cont.abs() / sq(val_cont);
        if ew.abs() < e_ew { ew = 0.0; }
        if ew > 0.0 { ew = 0.0; }
    } else {
        ew = NAN;
        e_ew = NAN;
    }
    let _ = f1;
    Ok([i0, vel_i1, i2, ew, s_i0, s_vel, s_i2, e_ew])
}

/// Header values read by the legacy functions (`None` when the keyword is absent).
#[derive(Clone, Copy, Debug)]
pub struct Axis { pub crpix: Option<f64>, pub crval: Option<f64>, pub cdelt: Option<f64> }

fn key(v: Option<f64>, name: &str) -> Result<f64, LegacyError> {
    v.ok_or_else(|| Key(format!("Keyword '{name}' not found.")))
}

/// The in-place preprocessing shared by the legacy RSS/cube functions. Returns the error array used.
fn preprocess(flux: &mut [f64], eflux: Option<&mut [f64]>, ssp: Option<&mut [f64]>) -> Vec<f64> {
    for v in flux.iter_mut() { if v.is_nan() { *v = 0.0; } }
    let e = match eflux {
        Some(e) => {
            // np.nanmedian over the whole array
            let vals: Vec<f64> = e.iter().copied().filter(|x| !x.is_nan()).collect();
            let m = if vals.is_empty() { NAN } else { np_median(&vals) };
            let (lo, hi) = (-5.0 * m, 5.0 * m);
            for v in e.iter_mut() {
                // np.clip: _NPY_MIN(_NPY_MAX(x, lo), hi) with NaN-propagating max/min
                let x = *v;
                let a = if x.is_nan() { x } else if x > lo { x } else { lo };
                *v = if a.is_nan() { a } else if a < hi { a } else { hi };
            }
            for v in e.iter_mut() { if v.is_nan() { *v = 5.0 * m; } }
            e.to_vec()
        }
        None => vec![0.0; flux.len()],
    };
    if let Some(s) = ssp {
        let repl: Vec<f64> = s.iter().map(|x| if x.is_nan() { 0.0 } else { *x }).collect();
        let cnt = s.iter().filter(|x| !x.is_nan()).count();
        let m = np_sum(&repl) / cnt as f64;
        for v in s.iter_mut() { if v.is_nan() { *v = m; } }
    }
    e
}

fn units(label: &str) -> &'static str {
    match label {
        "vel" | "e_vel" | "disp" | "e_disp" => "km/s",
        "flux" | "e_flux" => "10^-16 erg/s/cm^2",
        _ => "Angstrom",
    }
}
const LABELS: [&str; 8] = ["flux", "vel", "disp", "EW", "e_flux", "e_vel", "e_disp", "e_EW"];

fn header_cards(names: &[String], wave_str: &[String]) -> Vec<(String, String)> {
    let ne = names.len();
    let mut cards = vec![];
    for (i, name) in names.iter().enumerate() {
        for (j, label) in LABELS.iter().enumerate() {
            let q = i + j * ne;
            cards.push((format!("NAME{q}"), format!("{label} {name}")));
            cards.push((format!("WAVE{q}"), wave_str[i].clone()));
            cards.push((format!("UNIT{q}"), units(label).to_string()));
        }
    }
    cards
}

/// Catalogue lines as read by `open()` + `readline()` (universal newlines).
fn read_lines(path: &str) -> Result<Vec<String>, LegacyError> {
    let bytes = std::fs::read(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => FileNotFound(format!("[Errno 2] No such file or directory: '{path}'")),
        _ => Unsupported(format!("cannot read {path}: {e}")),
    })?;
    let text = String::from_utf8(bytes).map_err(|_| Unsupported("catalogue is not valid UTF-8".into()))?;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    Ok(text.split_inclusive('\n').map(|s| s.to_string()).collect())
}

/// Python `str.split()` tokens (ASCII control separators that Python also treats as whitespace are refused).
fn py_split(s: &str) -> Result<Vec<String>, LegacyError> {
    if s.chars().any(|c| ('\x1c'..='\x1f').contains(&c)) {
        return Err(Unsupported("catalogue line contains \\x1c-\\x1f separators".into()));
    }
    Ok(s.split_whitespace().map(|t| t.to_string()).collect())
}

/// Python `float(str)`.
fn py_float(t: &str) -> Result<f64, LegacyError> {
    if t.contains('_') { return Err(Unsupported("float literal with underscores".into())); }
    t.parse::<f64>().map_err(|_| Value(format!("could not convert string to float: {}", crate::dap_models::py_repr_str(t))))
}

/// `flux_elines_RSS_EW(flux, header, n_MC, elines_list, vel, sigma, eflux, flux_ssp, w_range, plot)`.
/// `flux` is row-major (nx, nw) and modified in place, as are `eflux` and `ssp`. `vel`/`sigma` are the
/// per-fibre arrays (scalars broadcast to nx by the caller, as `vel*np.ones([nx])`). Returns (out (0 × nx'),
/// nx') when no catalogue line falls in range; otherwise the reference raises NameError.
#[allow(clippy::too_many_arguments)]
pub fn flux_elines_rss_ew(flux: &mut [f64], nx: usize, nw: usize, axis: Axis, elines_list: &str, vel: &[f64],
                          sigma: &[f64], eflux: Option<&mut [f64]>, ssp: Option<&mut [f64]>)
                          -> Result<(Vec<f64>, usize), LegacyError> {
    let crpix = key(axis.crpix, "CRPIX1")?;
    let crval = key(axis.crval, "CRVAL1")?;
    let cdelt = key(axis.cdelt, "CDELT1")?;
    let w_min = crval + cdelt * (0.0 - crpix);
    let w_max = crval + cdelt * (nw as f64 - crpix);
    preprocess(flux, eflux, ssp);
    let nx1 = vel.len();
    if sigma.len() != nx1 { return Err(Unsupported("sigma__yx length differs from vel__yx".into())); }
    let nx_out = if nx1 < nx { nx1 } else { nx };
    for line in read_lines(elines_list)? {
        if line.starts_with('#') { continue; }
        let tok = py_split(&line)?;
        if tok.len() > 1 {
            let wave_now = py_float(&tok[0])?;
            if wave_now > w_min && wave_now < w_max {
                return Err(Name("name 'tmp_oline' is not defined".into()));
            }
        }
    }
    Ok((vec![], nx_out))
}

/// `flux_elines_RSS_EW_tab_250427(flux, header, n_MC, tab_elines, vel, sigma, eflux, flux_ssp, w_range, plot)`.
/// `waves` are the table `wl` values (`waves_f32`: float32 column, as `read_tab_EL` builds it); `names` the `id`
/// strings. Returns (out row-major (8*ne, nx'), nx', header cards in assignment order).
#[allow(clippy::too_many_arguments)]
pub fn flux_elines_rss_ew_tab_250427(flux: &mut [f64], nx: usize, nw: usize, axis: Axis, n_mc: i64, waves: &[f64],
                                     waves_f32: bool, names: &[String], vel: &[f64], sigma: &[f64],
                                     eflux: Option<&mut [f64]>, ssp: Option<&mut [f64]>, w_range: f64, plot: i64,
                                     rng: &mut LegacyRandomState)
                                     -> Result<(Vec<f64>, usize, Vec<(String, String)>), LegacyError> {
    let _crpix = key(axis.crpix, "CRPIX1")?;
    let crval = key(axis.crval, "CRVAL1")?;
    let cdelt = key(axis.cdelt, "CDELT1")?;
    let has_ssp = ssp.is_some();
    let mut ssp = ssp;
    let e = preprocess(flux, eflux, ssp.as_deref_mut());
    let nx1 = vel.len();
    if sigma.len() != nx1 { return Err(Unsupported("sigma__yx length differs from vel__yx".into())); }
    let nx_out = if nx1 < nx { nx1 } else { nx };
    let ne = waves.len();
    let mut out = vec![0.0; 8 * ne * nx_out];
    let wave_str: Vec<String> = waves.iter().map(|&w| if waves_f32 { py_str_f32(w as f32) } else { py_repr_f64(w) }).collect();
    let cards = header_cards(names, &wave_str);
    let sfw = sigma_to_fwhm();
    let s2p = sqrt2pi();
    let n = nw as i64;
    for k in 0..ne {
        let wk = waves[k];
        let mut start_w_m = vec![0.0; nx1];
        let mut end_w_m = vec![0.0; nx1];
        let mut mask = vec![false; nx1];
        for i in 0..nx1 {
            let f_m = 1.0 + vel[i] / C;
            start_w_m[i] = wk * f_m - 1.5 * sfw * sigma[i];
            end_w_m[i] = wk * f_m + 1.5 * sfw * sigma[i];
            let si = astype_int((start_w_m[i] - crval) / cdelt);
            let ei = astype_int((end_w_m[i] - crval) / cdelt);
            let sl = astype_int((start_w_m[i] - crval - w_range) / cdelt);
            let el = astype_int((end_w_m[i] - crval + w_range) / cdelt);
            let m1 = si < 0 || ei < 0;
            let m2 = si >= n - 1 || ei >= n - 1;
            let m3 = sl >= n - 1 || el >= n - 1;
            mask[i] = !(m1 || m2 || m3) && sigma[i] > 0.0;
        }
        for i in (0..nx1).filter(|&i| mask[i]) {
            if i >= nx { return Err(Index(format!("index {i} is out of bounds for axis 0 with size {nx}"))); }
            if !has_ssp { return Err(Type("'NoneType' object is not subscriptable".into())); }
            let s = ssp.as_deref().unwrap();
            let r = momana_spec_wave(&flux[i * nw..(i + 1) * nw], wk, vel[i], sigma[i], crval, cdelt, n_mc,
                                     Some(&e[i * nw..(i + 1) * nw]), Some(&s[i * nw..(i + 1) * nw]), 0.8, 2.0, rng)?;
            let (mut i0, vel_i1, i2m, ew, s_i0, s_vel, s_i2, e_ew) = (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
            let i2 = 1.217 * sq(i2m / 2.354);
            let sig_i2 = i2;
            let (lo, hi) = (start_w_m[0], end_w_m[0]);
            let centre = wk * (1.0 + vel_i1 / C);
            let mut sel = vec![];
            for q in 0..nw {
                let wp = crval + q as f64 * cdelt;
                if wp > lo && wp < hi {
                    let d = (wp - centre) / sig_i2;
                    sel.push((-0.5 * (d * d)).exp() * cdelt);
                }
            }
            let sum_g = sig_i2 * s2p;
            let a_corr = sum_g / np_sum(&sel);
            if a_corr.is_finite() { i0 *= a_corr; }
            if plot == 1 { return Err(Unsupported("flux_elines_RSS_EW_tab_250427 plot=1 (interactive figure)".into())); }
            let vals = [i0, vel_i1, i2, ew, s_i0, s_vel, s_i2, e_ew];
            for (m, v) in vals.iter().enumerate() { out[(m * ne + k) * nx_out + i] = *v; }
        }
    }
    Ok((out, nx_out, cards))
}

/// `flux_elines_RSS_EW_cl_250427(...)`: header checks, then `flux_elines_RSS_EW_tab` with its defaults and the
/// generator seeded by `random_state` (the value `resolve_random_seed(None)` yields; `None`: entropy, refused at
/// the first draw). `plot=1` is refused after the measurement, where the reference draws.
#[allow(clippy::too_many_arguments)]
pub fn flux_elines_rss_ew_cl_250427(flux: &[f64], nx: usize, nw: usize, axis: Axis, n_mc: f64, waves: &[f64],
                                    names: &[String], blended: Option<&[bool]>, vel: &[f64], sigma: &[f64],
                                    eflux: Option<&[f64]>, ssp: Option<&[f64]>, plot: i64, random_state: Option<u64>)
                                    -> Result<(Vec<f64>, NpMetadata), LegacyError> {
    let _crpix = key(axis.crpix, "CRPIX1")?;
    let crval = key(axis.crval, "CRVAL1")?;
    let cdelt = key(axis.cdelt, "CDELT1")?;
    if nx == 0 { return Err(Index("index 0 is out of bounds for axis 0 with size 0".into())); }
    let o = TabOpts { random_state, ..Default::default() };
    let r = flux_elines_rss_ew_tab(flux, nx, nw, crval, cdelt, n_mc, waves, names, blended, vel, sigma, eflux, ssp,
                                   None, None, &o)?;
    if plot == 1 { return Err(Unsupported("flux_elines_RSS_EW_cl_250427 plot=1 (interactive figure)".into())); }
    Ok(r)
}

/// `flux_elines_cube_EW(flux, header, n_MC, elines_list, vel, sigma, eflux, flux_ssp)`: `flux` row-major
/// (nw, ny, nx) modified in place (as `eflux`/`ssp`); `vel`/`sigma` row-major (ny1, nx1). Returns
/// (out row-major (8*ne, ny', nx'), ny', nx', header cards).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn flux_elines_cube_ew(flux: &mut [f64], nw: usize, ny: usize, nx: usize, axis: Axis, n_mc: i64, elines_list: &str,
                           vel: &[f64], ny1: usize, nx1: usize, sigma: &[f64], eflux: Option<&mut [f64]>,
                           ssp: Option<&mut [f64]>, rng: &mut LegacyRandomState)
                           -> Result<(Vec<f64>, usize, usize, Vec<(String, String)>), LegacyError> {
    let _crpix = axis.crpix.ok_or_else(|| Key("Keyword 'CRPIX3' not found.".into()))?;
    let crval = axis.crval.ok_or_else(|| Key("Keyword 'CRVAL3' not found.".into()))?;
    let cdelt = axis.cdelt.ok_or_else(|| Key("Keyword 'CDELT3' not found.".into()))?;
    let has_ssp = ssp.is_some();
    let mut ssp = ssp;
    let e = preprocess(flux, eflux, ssp.as_deref_mut());
    if vel.len() != ny1 * nx1 || sigma.len() != ny1 * nx1 {
        return Err(Unsupported("vel__yx/sigma__yx shapes".into()));
    }
    let nx_o = if nx1 < nx { nx1 } else { nx };
    let ny_o = if ny1 < ny { ny1 } else { ny };
    let (mut waves, mut names) = (vec![], vec![]);
    for line in read_lines(elines_list)? {
        if line.starts_with('#') { continue; }
        let tok = py_split(&line)?;
        if tok.len() > 1 {
            waves.push(py_float(&tok[0])?);
            names.push(tok[1].clone());
        } else {
            waves.push(0.0);
            names.push(" ".to_string());
        }
    }
    let ne = waves.len();
    let mut out = vec![0.0; 8 * ne * ny_o * nx_o];
    let wave_str: Vec<String> = waves.iter().map(|&w| py_repr_f64(w)).collect();
    let cards = header_cards(&names, &wave_str);
    let sfw = sigma_to_fwhm();
    let n = nw as i64;
    for k in 0..ne {
        let wk = waves[k];
        for q in 0..ny1 * nx1 {
            let f_m = 1.0 + vel[q] / C;
            let sw = wk * f_m - 1.5 * sfw * sigma[q];
            let ew_ = wk * f_m + 1.5 * sfw * sigma[q];
            let si = astype_int((sw - crval) / cdelt);
            let ei = astype_int((ew_ - crval) / cdelt);
            let sl = astype_int((sw - crval - 60.0) / cdelt);
            let el = astype_int((ew_ - crval + 60.0) / cdelt);
            let m1 = si < 0 || ei < 0;
            let m2 = si >= n - 1 || ei >= n - 1;
            let m3 = sl >= n - 1 || el >= n - 1;
            if (m1 || m2 || m3) || !(sigma[q] > 0.0) { continue; }
            let (j, i) = (q / nx1, q % nx1);
            if j >= ny { return Err(Index(format!("index {j} is out of bounds for axis 1 with size {ny}"))); }
            if i >= nx { return Err(Index(format!("index {i} is out of bounds for axis 2 with size {nx}"))); }
            if !has_ssp { return Err(Type("'NoneType' object is not subscriptable".into())); }
            let col = |a: &[f64]| -> Vec<f64> { (0..nw).map(|w| a[w * ny * nx + j * nx + i]).collect() };
            let s = ssp.as_deref().unwrap();
            let r = momana_spec_wave(&col(flux), wk, vel[q], sigma[q], crval, cdelt, n_mc, Some(&col(&e)), Some(&col(s)),
                                     0.8, 1.5, rng)?;
            if j >= ny_o || i >= nx_o {
                return Err(Index(format!("index {} is out of bounds for axis {} with size {}",
                                         if j >= ny_o { j } else { i }, if j >= ny_o { 1 } else { 2 },
                                         if j >= ny_o { ny_o } else { nx_o })));
            }
            for (m, v) in r.iter().enumerate() { out[((m * ne + k) * ny_o + j) * nx_o + i] = *v; }
        }
    }
    Ok((out, ny_o, nx_o, cards))
}
