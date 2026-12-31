//! `dap_tools.plot_spec_art(dir, file, ...)` and `plot_spec_art_hdu(dir, hdu, ...)` (LVM-DAP 2.1.6; the `_hdu` form
//! draws the integrated and average spectra of `dap.py` with `do_plots == 1`). [`art_figure`] returns what the routine
//! hands to matplotlib; [`render`] draws the main panel with kuva (owner decision of 24 Dec 2026).
//!
//! Replicated from the Python, in order, for float64 and float32 data (NumPy 2 promotion: the average-spectrum HDU
//! of dap.py is float32, so scaling, statistics and gamma powers run in float32):
//! - `plot_spec_art`: `file = dir + '/' + file`, primary HDU. `plot_spec_art_hdu`: `hdu == None` returns 0 (no figure).
//! - `i0, i1 = int(nx*0.15), int(nx*0.25)`; `wave = crval + cdelt*(arange(nx) - (crpix - 1))`;
//!   `med_sc = abs(nanmedian(data[0, i0:i1]))`, `std_sc = nanstd(...)`, `SN_sc = med_sc/std_sc`, printed as
//!   `# S/N: {SN_sc} {med_sc} {std_sc}` (NumPy scalar str); `data /= med_sc + 0.05*std_sc`.
//! - `ny == 7`: `ssp_model = data[6]` and the later `res = ... + smooth` raises UnboundLocalError. Otherwise
//!   `gas = data[0] - data[5]`, `smooth = data[3] - data[4] - gas` (`_hdu`: `zeros_like(data[3])`),
//!   `ssp_model = data[1] - smooth`, `# mean_val_ssp : {nanmean}` printed; `mean(ssp_model) < 1e-5` resets it to
//!   `data[1]`; with `n_ord > 2 and SN_sc > 3` the ratio polyfit (no `try`: errors propagate); `show_scale` resets
//!   `ssp_model = data[1]`.
//! - Figure (19, 11) (`_hdu`: (21, 11)), gridspec 10 x 6; ax2 spans the grid without ticks; ax0 rows 0-2;
//!   `ax0.set_ylim(sign*abs(y_min**gamma), y_max**gamma)` with Python float powers (a negative `y_min` with a
//!   non-integer gamma gives CPython's complex power `c_pow`, whose `abs` is `hypot`).
//! - ax0 lines in order: gamma-scaled residual, gas model, final residual (`plot_res`), observed (alpha 1), stellar
//!   model; `gamma_scale(f, g) = (f/abs(f))*abs(f)**g` with NumPy's fast scalar powers (0.5 -> sqrt, ...).
//! - Minor locator 100, legend (loc (0.03, 1.01), frameon, handlelength 1.5, ncol 5, columnspacing 0.15, size 22).
//! - Insets (no zoom indicator): y label `Flux$_\lambda$` (23) for insets 0 and 9, raw-scale lines, the `plot_el`
//!   ticks (float32 comparison of `tab_el['wl']`), the label `\bf {inst[8]}` at `inst[4] + 0.1 dx` with the `props`
//!   box (facecolor lightgrey, alpha 0.5, edgecolor darkgrey).
//! - ax0 text (fontsize 21) at `(x_min + 0.05 dx, y_min + 0.85 dy)`, ax2 x label (rest-frame / `_hdu`
//!   observed-frame, 23) and ylim `(y0_d, y1_d)`, the `plot_el` ticks on ax0 between
//!   `y_max**g - 0.02|y_max**g - y_min**g|` and `... 0.10 ...`, log scale, the two grey spans on ax0 (alpha 0.7,
//!   zorder 10), ax0 y label `Norm. Flux$^{0.5}_\lambda$` (23); `savefig(output, transparent=False, facecolor='white',
//!   edgecolor='white')`.
//! `plot_spec_art_working(dir, file, file_ssp, ...)` ([`ArtArgs::working`] = Some(file_ssp), file form only) differs:
//! `read_rsp(file_ssp)` first (unused table, errors propagate); `i0, i1 = int(nx*0.45), int(nx*0.55)` and
//! `data /= np.median(data[0, i0:i1])` with no prints; no `mean < 1e-5` reset; with `n_ord > 2` the polyfit of
//! `ssp_model/data[0]` (no abs) inside a bare `try` (any error sets `show_scale = False`); the ax0 lines are, in order,
//! observed `data[0]**g` and model `ssp_model**g` (both under `no_st == False`, alpha 1), the residual
//! `(data[0] + smooth)**g - data[1]**g`, the gas model `data[2]**g - data[1]**g` and the final residual (their
//! difference), all with raw NumPy powers (negative values give NaN) and alpha 1.0; ax0 y label `Flux$^{0.5}_\lambda$`.
//! Refused: `id_lines`; the ratio polyfit on float32 data (it mixes float64 polynomial values into float32 rows; no
//! caller reaches it: dap.py passes n_ord=2); a negative `y_max` with a non-integer gamma; `alpha`/`props` other than
//! the defaults.

use crate::npcompat::{np_sum, Real};
use crate::plot_spec::{InsetArg, PLine, PText};
use std::path::Path;

/// The float operations of the routine in the data dtype.
pub trait ArtFloat: Real + std::fmt::Debug {
    fn abs(self) -> Self;
    fn powf(self, g: Self) -> Self;
    fn is_finite(self) -> bool;
    /// `f'{x}'` of a NumPy float scalar: `np.floating.__format__` with an empty spec formats `float(x)`, so float32
    /// values print with the float64 repr (`f'{np.float32(0.1)}'` is '0.10000000149011612'; checked on NumPy 2.3.5).
    fn fstr(self) -> String { crate::npcompat::py_repr_f64(self.to_f64()) }
    fn nanmedian(v: &[Self]) -> Self;
}

impl ArtFloat for f64 {
    fn abs(self) -> Self { f64::abs(self) }
    fn powf(self, g: Self) -> Self { f64::powf(self, g) }
    fn is_finite(self) -> bool { f64::is_finite(self) }
    fn nanmedian(v: &[Self]) -> Self { crate::readers::nanmedian_f64(v) }
}

impl ArtFloat for f32 {
    fn abs(self) -> Self { f32::abs(self) }
    fn powf(self, g: Self) -> Self { f32::powf(self, g) }
    fn is_finite(self) -> bool { f32::is_finite(self) }
    fn nanmedian(v: &[Self]) -> Self { crate::readers::nanmedian_f32(v) }
}

/// NumPy 2 elementwise `a + b` / `a * b` of two contiguous float arrays (AVX2 dispatch on this host), including the
/// NaN it returns when both operands are NaN: the first operand's, except in the final partial block of the unrolled
/// SIMD loop (blocks of 8 float64 / 16 float32; only when `n` exceeds and is not a multiple of the block), where it is
/// the second operand's. Measured on NumPy 2.3.5 and 2.4.6 for n = 5 ... 12401 (subtract and divide always return
/// the first operand's NaN, as plain Rust `-` and `/` do). Rust's own `+`/`*` leave the operand order to LLVM.
pub fn np_pair<T: ArtFloat>(a: &[T], b: &[T], mul: bool) -> Vec<T> {
    let n = a.len().min(b.len());
    let blk = if std::mem::size_of::<T>() == 4 { 16 } else { 8 };
    let tail = if n > blk && n % blk != 0 { blk * (n / blk) } else { n };
    (0..n).map(|i| {
        let (x, y) = (a[i], b[i]);
        match (x.is_nan(), y.is_nan()) {
            (true, true) => if i >= tail { y } else { x },
            (true, false) => x,
            (false, true) => y,
            _ => if mul { x * y } else { x + y },
        }
    }).collect()
}

/// NumPy `arr ** g` for a Python float exponent (`fast_scalar_power`: 1, -1, 0, 0.5, 2).
fn scalar_pow<T: ArtFloat>(x: T, g: f64) -> T {
    let one = T::from_f64(1.0);
    if g == 1.0 { x } else if g == -1.0 { one / x } else if g == 0.0 { one } else if g == 0.5 { x.sqrt() }
    else if g == 2.0 { x * x } else { x.powf(T::from_f64(g)) }
}

/// `gamma_scale(flux, gamma) = (flux/np.abs(flux))*(np.abs(flux))**gamma`.
fn gamma_scale<T: ArtFloat>(f: &[T], g: f64) -> Vec<T> {
    let sgn: Vec<T> = f.iter().map(|&x| x / x.abs()).collect();
    let mag: Vec<T> = f.iter().map(|&x| scalar_pow(x.abs(), g)).collect();
    np_pair(&sgn, &mag, true)
}

/// A Python value `x ** g` for float `x` and `g`: a float, or CPython's complex `c_pow` result (re, im) for a negative
/// base and a non-integer exponent.
#[derive(Clone, Copy, Debug, PartialEq)]
enum PyNum { F(f64), C(f64, f64) }

fn py_pow(x: f64, g: f64) -> PyNum {
    if x < 0.0 && g != g.floor() && g.is_finite() {
        // complex_pow -> c_pow(a, b) with a = (x, 0), b = (g, 0) (|g| non-integer, so not c_powi)
        let vabs = x.hypot(0.0);
        let len = vabs.powf(g);
        let at = 0.0f64.atan2(x);
        let phase = at * g;
        PyNum::C(len * phase.cos(), len * phase.sin())
    } else {
        PyNum::F(x.powf(g))
    }
}

/// Python `abs(v)`: `fabs`, or `complex_abs` = libm `hypot` for a complex.
fn py_abs(v: PyNum) -> f64 { match v { PyNum::F(x) => x.abs(), PyNum::C(a, b) => a.hypot(b) } }

/// `np.abs(v)`: for a complex, NumPy 2's SIMD `cabs` (FMA on this AVX2 host): `larger * sqrt(fma(r, r, 1))` with
/// `r = smaller / larger` (0 when both are 0); inf in either part gives inf, NaN gives NaN. Matches np.abs on 200,000
/// random complex values under NumPy 2.3.5 and 2.4.6 (libm `hypot` differs in ~38% of them).
fn np_abs(v: PyNum) -> f64 {
    match v {
        PyNum::F(x) => x.abs(),
        PyNum::C(a, b) => {
            let (a, b) = (a.abs(), b.abs());
            if a.is_infinite() || b.is_infinite() { return f64::INFINITY; }
            if a.is_nan() || b.is_nan() { return f64::NAN; }
            let (l, sm) = if a >= b { (a, b) } else { (b, a) };
            if l == 0.0 { return 0.0; }
            let r = sm / l;
            r.mul_add(r, 1.0).sqrt() * l
        }
    }
}

/// `a - b` for a float `a`.
fn py_sub(a: f64, b: PyNum) -> PyNum { match b { PyNum::F(x) => PyNum::F(a - x), PyNum::C(r, i) => PyNum::C(a - r, 0.0 - i) } }

/// The input HDU data, in its dtype.
#[derive(Clone, Debug)]
pub enum ArtData { F64(Vec<f64>), F32(Vec<f32>) }

/// `plot_spec_art(dir, file)` or `plot_spec_art_hdu(dir, hdu)`.
#[derive(Clone, Debug)]
pub enum ArtSource {
    File { dir: String, file: String },
    /// The primary HDU data `(ny, nx)` and its CRVAL1/CDELT1/CRPIX1; None is `hdu=None`.
    Hdu(Option<(ArtData, usize, usize, f64, f64, f64)>),
}

#[derive(Clone, Debug)]
pub struct ArtArgs {
    pub source: ArtSource, pub x_min: f64, pub x_max: f64, pub y_min: f64, pub y_max: f64, pub text: String, pub no_st: bool,
    pub no_model: bool, pub log: bool, pub output: String, pub do_legend: bool, pub insets: Option<Vec<InsetArg>>, pub y0_d: f64,
    pub y1_d: f64, pub plot_el: bool, pub tab_el_wl: Option<Vec<f32>>, pub colors: Vec<String>, pub plot_res: bool,
    pub show_scale: bool, pub n_ord: i64, pub gamma: f64,
    /// `Some(file_ssp)`: `plot_spec_art_working` (file source only).
    pub working: Option<String>,
}

impl ArtArgs {
    pub fn new(source: ArtSource) -> Self {
        Self { source, x_min: 3600.0, x_max: 9600.0, y_min: -0.2, y_max: 2.0, text: String::new(), no_st: false, no_model: false,
               log: false, output: "junk.pdf".into(), do_legend: true, insets: None, y0_d: 0.5, y1_d: 2.5, plot_el: false,
               tab_el_wl: None, colors: ["black", "red", "deepskyblue", "blue", "gold", "forestgreen"].map(String::from).to_vec(),
               plot_res: false, show_scale: true, n_ord: 11, gamma: 0.3, working: None }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArtInset {
    pub rect: [f64; 4], pub xlim: (f64, f64), pub ylim: (f64, f64), pub ylabel: Option<String>, pub lines: Vec<PLine>, pub texts: Vec<PText>,
    /// The `props` box of the label texts: facecolor, edgecolor and the alpha applied to both.
    pub label_box: (String, String, f64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArtFigure {
    pub output: String,
    pub figsize: (f64, f64),
    pub xlim: (f64, f64),
    pub ylim0: (f64, f64),
    pub ylim2: (f64, f64),
    pub lines: Vec<PLine>,
    pub spans: Vec<(f64, f64)>,
    pub legend: Option<Vec<String>>,
    pub insets: Vec<ArtInset>,
    pub text: PText,
    pub ylabel: String,
    pub xlabel: String,
    pub log: bool,
}

/// What the call prints, the figure it saves (None: `hdu=None` returned 0, or an error) and the Python exception
/// raised after the prints, if any.
#[derive(Clone, Debug, PartialEq)]
pub struct ArtOutcome { pub printed: Vec<String>, pub fig: Option<ArtFigure>, pub error: Option<String> }

/// The figure of `plot_spec_art` / `plot_spec_art_hdu`.
pub fn art_figure(a: &ArtArgs) -> Result<ArtOutcome, String> {
    let hdu_form = matches!(a.source, ArtSource::Hdu(_));
    if let Some(fs) = &a.working {
        if hdu_form { return Err("Unsupported: plot_spec_art_working takes a file".into()); }
        if let Err(e) = crate::read_rsp::read_rsp(fs) {
            if e.starts_with("Unsupported") { return Err(e); }
            return Ok(ArtOutcome { printed: vec![], fig: None, error: Some(e) });
        }
    }
    let (data, ny, nx, crval, cdelt, crpix) = match &a.source {
        ArtSource::Hdu(None) => return Ok(ArtOutcome { printed: vec![], fig: None, error: None }),
        ArtSource::Hdu(Some((d, ny, nx, c1, c2, c3))) => (d.clone(), *ny, *nx, *c1, *c2, *c3),
        ArtSource::File { dir, file } => {
            let file = format!("{dir}/{file}");
            if !Path::new(&file).exists() {
                let e = format!("FileNotFoundError: [Errno 2] No such file or directory: '{file}'");
                return if a.working.is_some() { Ok(ArtOutcome { printed: vec![], fig: None, error: Some(e) }) } else { Err(e) };
            }
            let hdus = crate::pyfits::read_hdus(Path::new(&file)).map_err(|e| format!("Unsupported: FITS read {e:?}"))?;
            let h0 = &hdus[0];
            let img = h0.data.as_ref().ok_or("Unsupported: empty primary HDU")?;
            if img.shape.len() != 2 { return Err("Unsupported: data not 2-D".into()); }
            let d = match &img.pixels {
                crate::pyfits::Pixels::F64(v) => ArtData::F64(v.clone()),
                crate::pyfits::Pixels::F32(v) => ArtData::F32(v.clone()),
                _ => return Err("Unsupported: integer data".into()),
            };
            let num = |k: &str| -> Result<f64, String> {
                use crate::pyfits::Value;
                match h0.header.get(k) {
                    Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v as f64),
                    Some(Value::Float(v)) => Ok(*v),
                    other => Err(format!("Unsupported: {k} = {other:?}")),
                }
            };
            (d, img.shape[0], img.shape[1], num("CRVAL1")?, num("CDELT1")?, num("CRPIX1")?)
        }
    };
    let mut printed = Vec::new();
    let r = match data {
        ArtData::F64(v) => art_typed(a, hdu_form, &v, ny, nx, crval, cdelt, crpix, &mut printed),
        ArtData::F32(v) => art_typed(a, hdu_form, &v, ny, nx, crval, cdelt, crpix, &mut printed),
    };
    match r {
        Ok(fig) => Ok(ArtOutcome { printed, fig: Some(fig), error: None }),
        Err(e) if e.starts_with("Unsupported") => Err(e),
        Err(e) => Ok(ArtOutcome { printed, fig: None, error: Some(e) }),
    }
}

#[allow(clippy::too_many_arguments)]
fn art_typed<T: ArtFloat>(a: &ArtArgs, hdu_form: bool, px: &[T], ny: usize, nx: usize, crval: f64, cdelt: f64, crpix: f64,
                          printed: &mut Vec<String>) -> Result<ArtFigure, String> {
    let is_f32 = std::mem::size_of::<T>() == 4;
    let working = a.working.is_some();
    let (f0, f1) = if working { (0.45, 0.55) } else { (0.15, 0.25) };
    let i0 = (nx as f64 * f0) as usize;
    let i1 = (nx as f64 * f1) as usize;
    let wave: Vec<f64> = (0..nx).map(|k| crval + cdelt * (k as f64 - (crpix - 1.0))).collect();
    let seg = &px[i0.min(nx)..i1.min(nx)];
    let (scale, sn_sc) = if working {
        (crate::npcompat::np_median(seg), T::NAN)
    } else {
        let med_sc = T::nanmedian(seg).abs();
        let std_sc = crate::npcompat::nanstd_rows(seg, seg.len().max(1)).first().copied().unwrap_or(T::NAN);
        let sn_sc = med_sc / std_sc;
        printed.push(format!("# S/N: {} {} {}", sn_sc.fstr(), med_sc.fstr(), std_sc.fstr()));
        (med_sc + T::from_f64(0.05) * std_sc, sn_sc)
    };
    let mut data: Vec<Vec<T>> = (0..ny).map(|r| px[r * nx..(r + 1) * nx].iter().map(|&v| v / scale).collect()).collect();
    let row = |d: &Vec<Vec<T>>, r: usize| -> Result<Vec<T>, String> {
        d.get(r).cloned().ok_or(format!("IndexError: index {r} is out of bounds for axis 0 with size {ny}"))
    };
    let sub = |p: &[T], q: &[T]| -> Vec<T> { p.iter().zip(q).map(|(&x, &y)| x - y).collect() };
    let add = |p: &[T], q: &[T]| -> Vec<T> { np_pair(p, q, false) };
    let mut smooth: Option<Vec<T>> = None;
    let ssp_model: Vec<T>;
    if ny == 7 {
        ssp_model = row(&data, 6)?;
    } else {
        let gas = sub(&row(&data, 0)?, &row(&data, 5)?);
        let sm: Vec<T> = if hdu_form { vec![T::ZERO; row(&data, 3)?.len()] } else { sub(&sub(&row(&data, 3)?, &row(&data, 4)?), &gas) };
        let mut ssp = sub(&row(&data, 1)?, &sm);
        if working {
            let mut show_scale = a.show_scale;
            if a.n_ord > 2 {
                if is_f32 { return Err("Unsupported: ratio polyfit on float32 data".into()); }
                let f_rat: Vec<f64> = ssp.iter().zip(&data[0]).map(|(s, d)| s.to_f64() / d.to_f64()).collect();
                match crate::gaia_photometry::np_polyfit(&wave, &f_rat, a.n_ord as usize) {
                    Ok(c) => {
                        let first = c.iter().position(|&v| v != 0.0);
                        let c: Vec<f64> = match first { Some(i) => c[i..].to_vec(), None => vec![0.0] };
                        let p: Vec<f64> = wave.iter().map(|&xv| { let mut y = 0.0; for &pv in &c { y = y * xv + pv; } y }).collect();
                        let fac: Vec<f64> = p.iter().map(|pv| 1.0 + 1.0 / pv).collect();
                        let s64: Vec<f64> = ssp.iter().map(|v| v.to_f64()).collect();
                        ssp = np_pair(&s64, &fac, true).iter().map(|v| T::from_f64(v * 0.5)).collect();
                        let dm: Vec<f64> = data[0].iter().zip(&sm).map(|(d, s)| d.to_f64() - s.to_f64()).collect();
                        data[0] = np_pair(&dm, &fac, true).iter().map(|v| T::from_f64(v * 0.5)).collect();
                    }
                    Err(e) if e.starts_with("Unsupported") => return Err(e),
                    Err(_) => show_scale = false,
                }
            }
            if show_scale { ssp = data[1].clone(); }
            ssp_model = ssp;
            smooth = Some(sm);
        } else {
        let cnt = ssp.iter().filter(|x| !x.is_nan()).count();
        let nanmean = np_sum(&ssp.iter().map(|&x| if x.is_nan() { T::ZERO } else { x }).collect::<Vec<_>>()) / T::from_usize(cnt);
        printed.push(format!("# mean_val_ssp : {}", nanmean.fstr()));
        let mean = np_sum(&ssp) / T::from_usize(ssp.len());
        if mean < T::from_f64(1e-5) { ssp = data[1].clone(); }
        if a.n_ord > 2 && sn_sc > T::from_f64(3.0) {
            if is_f32 { return Err("Unsupported: ratio polyfit on float32 data".into()); }
            let base: Vec<f64> = data[0].iter().map(|x| x.abs().to_f64()).collect();
            let f_rat: Vec<f64> = ssp.iter().zip(&base).map(|(s, b)| s.to_f64() / b).collect();
            let c = crate::gaia_photometry::np_polyfit(&wave, &f_rat, a.n_ord as usize)?;
            let first = c.iter().position(|&v| v != 0.0);
            let c: Vec<f64> = match first { Some(i) => c[i..].to_vec(), None => vec![0.0] };
            let p: Vec<f64> = wave.iter().map(|&xv| { let mut y = 0.0; for &pv in &c { y = y * xv + pv; } y }).collect();
            let fac: Vec<f64> = p.iter().map(|pv| 1.0 + 1.0 / pv).collect();
            let s64: Vec<f64> = ssp.iter().map(|v| v.to_f64()).collect();
            ssp = np_pair(&s64, &fac, true).iter().map(|v| T::from_f64(v * 0.5)).collect();
            let dm: Vec<f64> = data[0].iter().zip(&sm).map(|(d, s)| d.to_f64() - s.to_f64()).collect();
            data[0] = np_pair(&dm, &fac, true).iter().map(|v| T::from_f64(v * 0.5)).collect();
        }
        if a.show_scale { ssp = data[1].clone(); }
        ssp_model = ssp;
        smooth = Some(sm);
        }
    }
    let g = a.gamma;
    let ymin_g = py_pow(a.y_min, g);
    let ymax_g = match py_pow(a.y_max, g) { PyNum::F(v) => v, PyNum::C(..) => return Err("Unsupported: complex y_max**gamma".into()) };
    let sign = if a.y_min >= 0.0 { 1.0 } else { -1.0 };
    let ylim0 = (sign * np_abs(ymin_g), ymax_g);
    let smooth = smooth.ok_or("UnboundLocalError: cannot access local variable 'smooth' where it is not associated with a value")?;
    let f = |v: &[T]| -> Vec<f64> { v.iter().map(|x| x.to_f64()).collect() };
    let res = add(&sub(&data[0], &data[1]), &smooth);
    let gas_model = sub(&row(&data, 2)?, &data[1]);
    let c = |i: usize| -> Result<String, String> { a.colors.get(i).cloned().ok_or("IndexError: list index out of range".into()) };
    let line = |y: Vec<f64>, color: String, lw: Option<f64>, alpha: Option<f64>, solid: bool, label: Option<&str>| PLine {
        x: wave.clone(), y, color, lw, alpha, solid, label: label.map(String::from) };
    let pw = |v: &[T]| -> Vec<T> { v.iter().map(|&x| scalar_pow(x, g)).collect() };
    let mut lines = Vec::new();
    if working && !a.no_st {
        lines.push(line(f(&pw(&data[0])), c(0)?, Some(3.0), Some(1.0), false, Some(r"Obs. Spectrum (O$_\lambda$)")));
        if !a.no_model { lines.push(line(f(&pw(&ssp_model)), c(1)?, Some(1.5), Some(1.0), true, Some(r"St. Model (M$_\lambda$)"))); }
    }
    let gsc = |v: &[T]| if working { pw(v) } else { gamma_scale(v, g) };
    let gs_d1 = gsc(&data[1]);
    let gs_obs_res = sub(&gsc(&add(&data[0], &smooth)), &gs_d1);
    let gs_gas = sub(&gsc(&data[2]), &gs_d1);
    lines.push(line(f(&gs_obs_res), c(2)?, Some(3.0), Some(1.0), false, Some(r"St. Residual (O$_\lambda$-M$_\lambda$)")));
    if !a.no_model { lines.push(line(f(&gs_gas), c(3)?, Some(1.5), Some(1.0), true, Some(r"Em. Lines model (E$_\lambda$)"))); }
    if a.plot_res { lines.push(line(f(&sub(&gs_obs_res, &gs_gas)), c(4)?, Some(1.5), Some(1.0), true, Some(r"Final residual (R$_\lambda$)"))); }
    if !working && !a.no_st {
        lines.push(line(f(&gamma_scale(&data[0], g)), c(0)?, Some(3.0), Some(1.0), false, Some(r"Obs. Spectrum (O$_\lambda$)")));
        if !a.no_model { lines.push(line(f(&gamma_scale(&ssp_model, g)), c(1)?, Some(1.5), Some(1.0), true, Some(r"St. Model (M$_\lambda$)"))); }
    }
    let legend = if a.do_legend { Some(lines.iter().filter_map(|l| l.label.clone()).collect()) } else { None };
    let mut insets = Vec::new();
    for (k, inst) in a.insets.iter().flatten().enumerate() {
        let mut il = Vec::new();
        if !a.no_st { il.push(line(f(&data[0]), c(0)?, Some(3.0), Some(1.0), false, Some(r"Observed (O$_\lambda$)"))); }
        if !a.no_model { il.push(line(f(&ssp_model), c(1)?, Some(1.5), Some(1.0), true, Some(r"Model (M$_\lambda$)"))); }
        il.push(line(f(&res), c(2)?, Some(3.0), Some(1.0), false, Some(r"Residual (O$_\lambda$-M$_\lambda$)")));
        if !a.no_model { il.push(line(f(&gas_model), c(3)?, Some(1.5), Some(1.0), true, Some("E. lines model"))); }
        if a.plot_res { il.push(line(f(&row(&data, 4)?), c(4)?, Some(1.5), Some(1.0), true, Some(r"Em. lines model (E$_\lambda$)"))); }
        let mut texts = Vec::new();
        if a.plot_el {
            let wl = a.tab_el_wl.as_ref().ok_or("TypeError: 'NoneType' object is not subscriptable")?;
            let (lo, hi) = (inst.xlim.0 as f32, inst.xlim.1 as f32);
            let (y6, y7) = inst.ylim;
            for &w in wl.iter().filter(|&&w| w > lo && w < hi) {
                il.push(PLine { x: vec![w as f64; 2], y: vec![y7 - 0.05 * (y7 - y6).abs(), y7 - 0.15 * (y7 - y6).abs()],
                                color: "darkorange".into(), lw: Some(2.0), alpha: None, solid: false, label: None });
            }
            let (x4, x5) = inst.xlim;
            texts.push(PText { x: x4 + 0.1 * (x5 - x4).abs(), y: y7 - 0.15 * (y7 - y6).abs(), text: format!(r"\bf {}", inst.label),
                               fontsize: None, color: None });
        }
        insets.push(ArtInset { rect: inst.rect, xlim: inst.xlim, ylim: inst.ylim,
                               ylabel: if k == 0 || k == 9 { Some(r"Flux$_\lambda$".into()) } else { None }, lines: il, texts,
                               label_box: ("lightgrey".into(), "darkgrey".into(), 0.5) });
    }
    let text = PText { x: a.x_min + 0.05 * (a.x_max - a.x_min), y: a.y_min + 0.85 * (a.y_max - a.y_min), text: a.text.clone(),
                       fontsize: Some(21.0), color: None };
    if a.plot_el {
        let wl = a.tab_el_wl.as_ref().ok_or("TypeError: 'NoneType' object is not iterable")?;
        let d = py_abs(py_sub(ymax_g, ymin_g));
        for &w in wl {
            lines.push(PLine { x: vec![w as f64; 2], y: vec![ymax_g - 0.02 * d, ymax_g - 0.10 * d], color: "darkorange".into(),
                               lw: None, alpha: None, solid: false, label: None });
        }
    }
    Ok(ArtFigure {
        output: a.output.clone(), figsize: if hdu_form { (21.0, 11.0) } else { (19.0, 11.0) }, xlim: (a.x_min, a.x_max), ylim0,
        ylim2: (a.y0_d, a.y1_d), lines, spans: vec![(5600.0, 5850.0), (7400.0, 7800.0)], legend, insets, text,
        ylabel: if working { r"Flux$^{0.5}_\lambda$" } else { r"Norm. Flux$^{0.5}_\lambda$" }.into(),
        xlabel: if hdu_form { r"observed-frame wavelength [\AA]" } else { r"rest-frame wavelength [\AA]" }.into(), log: a.log,
    })
}

/// kuva SVG of the main panel of an [`ArtFigure`].
#[cfg(feature = "plots")]
pub fn render_kuva(f: &ArtFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::plot::line::LinePlot;
    use kuva::render::layout::Layout;
    use kuva::render::plots::Plot;
    use kuva::render::render::render_multiple;
    let plots: Vec<Plot> = f.lines.iter().map(|l| {
        let pts: Vec<(f64, f64)> = l.x.iter().zip(&l.y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(&a, &b)| (a, b)).collect();
        let mut p = LinePlot::new().with_data(pts).with_color(l.color.clone()).with_stroke_width(l.lw.unwrap_or(1.5));
        if let Some(lab) = &l.label { p = p.with_legend(lab.clone()); }
        Plot::Line(p)
    }).collect();
    let layout = Layout::auto_from_plots(&plots).with_title(f.text.text.clone()).with_x_label(f.xlabel.clone())
        .with_y_label(f.ylabel.clone()).with_x_axis_min(f.xlim.0).with_x_axis_max(f.xlim.1)
        .with_y_axis_min(f.ylim0.0).with_y_axis_max(f.ylim0.1);
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

#[cfg(feature = "plots")]
pub fn render(f: &ArtFigure) -> String {
    crate::plot_dispatch!(render_kuva(f), render_rizzma(f))
}

/// rizzma SVG of an [`ArtFigure`] (`rizzma`).
#[cfg(feature = "rizzma")]
pub fn render_rizzma(f: &ArtFigure) -> String {
    use rizzma::{core::color::Rgba, Figure};

    let rgba = |name: &str, alpha: f64| -> Rgba {
        let hex: &str = match name {
            "black" | "k" => "#000000",
            "red" | "r" => "#ff0000",
            "deepskyblue" => "#00bfff",
            "blue" | "b" => "#0000ff",
            "gold" => "#ffd700",
            "forestgreen" => "#228b22",
            "darkorange" => "#ff8c00",
            "lightgrey" | "lightgray" => "#d3d3d3",
            "darkgrey" | "darkgray" => "#a9a9a9",
            "grey" | "gray" => "#808080",
            "white" | "w" => "#ffffff",
            "green" | "g" => "#008000",
            "orange" => "#ffa500",
            "purple" => "#800080",
            "cyan" | "c" => "#00ffff",
            "magenta" | "m" => "#ff00ff",
            "yellow" | "y" => "#ffff00",
            "brown" => "#a52a2a",
            "pink" => "#ffc0cb",
            "navy" => "#000080",
            "teal" => "#008080",
            "lime" => "#00ff00",
            "maroon" => "#800000",
            "olive" => "#808000",
            "silver" => "#c0c0c0",
            s if s.starts_with('#') => s,
            _ => "#000000",
        };
        let mut color = Rgba::from_hex(hex).expect("constant hexadecimal color");
        color.a = alpha;
        color
    };

    let dash_pattern = |solid: bool, lw: f64| -> Option<(f64, Vec<f64>)> {
        if solid {
            None
        } else {
            Some((0.0, vec![3.7 * lw, 1.6 * lw]))
        }
    };

    let mut figure = Figure::new(f.figsize.0, f.figsize.1);
    let (main_l, main_b, main_w, main_h) = (0.12, 0.12, 0.82, 0.78);

    {
        let ax = figure.add_axes(main_l, main_b, main_w, main_h);
        ax.set_title(f.text.text.clone());
        ax.set_xlabel(f.xlabel.as_str()).set_ylabel(f.ylabel.as_str());
        if f.log { ax.set_yscale_log(10.0); }
        ax.set_xlim(f.xlim.0, f.xlim.1);
        ax.set_ylim(f.ylim0.0, f.ylim0.1);

        for &(x0, x1) in &f.spans {
            let y0 = f.ylim0.0;
            let y1 = f.ylim0.1;
            ax.fill_between_with_color(&[x0, x1], &[y0, y0], &[y1, y1], rgba("grey", 0.7));
            // NOTE(rizzma): fill_between_with_color returns () and no shown zorder setter is available on the filled region; bands are drawn in their existing order without zorder 10.
        }

        for line_spec in &f.lines {
            let alpha = line_spec.alpha.unwrap_or(1.0);
            let lw = line_spec.lw.unwrap_or(1.5);
            let n = line_spec.x.len().min(line_spec.y.len());
            let mut start: Option<usize> = None;
            let mut labelled = false;
            let mut i = 0;
            while i < n {
                if line_spec.x[i].is_finite() && line_spec.y[i].is_finite() {
                    if start.is_none() { start = Some(i); }
                } else if let Some(s) = start {
                    let plot = ax.plot(&line_spec.x[s..i], &line_spec.y[s..i]);
                    plot.set_color(rgba(&line_spec.color, alpha)).set_linewidth(lw).set_dashes(dash_pattern(line_spec.solid, lw));
                    if !labelled {
                        if let Some(label) = &line_spec.label {
                            plot.set_label(label.as_str());
                            labelled = true;
                        }
                    }
                    start = None;
                }
                i += 1;
            }
            if let Some(s) = start {
                let plot = ax.plot(&line_spec.x[s..n], &line_spec.y[s..n]);
                plot.set_color(rgba(&line_spec.color, alpha)).set_linewidth(lw).set_dashes(dash_pattern(line_spec.solid, lw));
                if !labelled {
                    if let Some(label) = &line_spec.label { plot.set_label(label.as_str()); }
                }
            }
        }

        if f.legend.is_some() {
            ax.legend_auto();
        }

        if !f.text.text.is_empty() {
            ax.set_text_size(f.text.fontsize.unwrap_or(21.0));
            ax.text(f.text.x, f.text.y, f.text.text.clone());
        }
    }

    for inset in &f.insets {
        let [rx, ry, rw, rh] = inset.rect;
        let l = main_l + rx * main_w;
        let b = main_b + ry * main_h;
        let w = rw * main_w;
        let h = rh * main_h;
        {
            let iax = figure.add_axes(l, b, w, h);
            iax.set_xlim(inset.xlim.0, inset.xlim.1);
            iax.set_ylim(inset.ylim.0, inset.ylim.1);
            if let Some(ylabel) = &inset.ylabel { iax.set_ylabel(ylabel.as_str()); }

            for line_spec in &inset.lines {
                let alpha = line_spec.alpha.unwrap_or(1.0);
                let lw = line_spec.lw.unwrap_or(1.5);
                let n = line_spec.x.len().min(line_spec.y.len());
                let mut start: Option<usize> = None;
                let mut labelled = false;
                let mut i = 0;
                while i < n {
                    if line_spec.x[i].is_finite() && line_spec.y[i].is_finite() {
                        if start.is_none() { start = Some(i); }
                    } else if let Some(s) = start {
                        let plot = iax.plot(&line_spec.x[s..i], &line_spec.y[s..i]);
                        plot.set_color(rgba(&line_spec.color, alpha)).set_linewidth(lw).set_dashes(dash_pattern(line_spec.solid, lw));
                        if !labelled {
                            if let Some(label) = &line_spec.label {
                                plot.set_label(label.as_str());
                                labelled = true;
                            }
                        }
                        start = None;
                    }
                    i += 1;
                }
                if let Some(s) = start {
                    let plot = iax.plot(&line_spec.x[s..n], &line_spec.y[s..n]);
                    plot.set_color(rgba(&line_spec.color, alpha)).set_linewidth(lw).set_dashes(dash_pattern(line_spec.solid, lw));
                    if !labelled {
                        if let Some(label) = &line_spec.label { plot.set_label(label.as_str()); }
                    }
                }
            }

            for text in &inset.texts {
                iax.set_text_size(text.fontsize.unwrap_or(10.0));
                iax.text(text.x, text.y, text.text.clone());
                // NOTE(rizzma): no shown bbox API; label box is omitted.
            }
        }
    }

    crate::plot_backend::rizzma_svg(&figure)
}
