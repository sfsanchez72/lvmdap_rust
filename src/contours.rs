//! `lvmdap.analysis.plotting.contours_from_pdf` and the SciPy 1.17 `optimize.brenth` it uses.
//!
//! `brenth(f, a, b, args, xtol=2e-12, rtol=4*eps, maxiter=100, full_output=False, disp=True)`:
//! - the Python checks `xtol <= 0` / `rtol < 4*eps` (ValueError) and the `_wrap_nan_raise` NaN guard
//!   ("The function value at x={x} is NaN; solver cannot continue.");
//! - the C solver (`Zeros/brenth.c`): sign test with `signbit`, the bracket update, hyperbolic extrapolation or
//!   secant interpolation, the step acceptance rule, the minimum step `delta`;
//! - the errors "f(a) and f(b) must have different signs" (ValueError) and
//!   "Failed to converge after {n} iterations." (RuntimeError, `disp=True`).
//!
//! `contours_from_pdf(pdf_func, range_x, range_y, deltas=0.1, percentiles=[68, 95, 99], return_grid=False)`:
//! - `np.arange` grids (`decompose::np_arange`) and the `np.meshgrid` ravel order;
//! - `prob = Z * dx * dy`, divided by its pairwise sum;
//! - percentiles sorted in descending order and divided by 100;
//! - one `brenth(find_confidence_interval, 0, prob.max(), args=(prob, p))` per percentile, then `/ dx / dy`.
//! `deltas` is a number or a sequence. A string (no branch assigns `delta_x`) is the reference
//! UnboundLocalError.

use crate::local_candidates::find_confidence_interval::find_confidence_interval;

pub const XTOL: f64 = 2e-12;
pub const RTOL: f64 = 4.0 * f64::EPSILON;

/// `scipy.optimize.brenth(f, a, b, xtol=xtol, rtol=rtol, maxiter=maxiter)` with `disp=True`. `f` errors propagate.
pub fn brenth(f: &mut dyn FnMut(f64) -> Result<f64, String>, xa: f64, xb: f64, xtol: f64, rtol: f64, maxiter: i64) -> Result<f64, String> {
    if xtol <= 0.0 { return Err(format!("ValueError: xtol too small ({} <= 0)", py_g(xtol))); }
    if rtol < RTOL { return Err(format!("ValueError: rtol too small ({} < {})", py_g(rtol), py_g(RTOL))); }
    if maxiter < 0 { return Err("ValueError: maxiter must be >= 0".into()); }
    let mut call = |x: f64| -> Result<f64, String> {
        let fx = f(x)?;
        if fx.is_nan() {
            return Err(format!("ValueError: The function value at x={} is NaN; solver cannot continue.", crate::npcompat::py_repr_f64(x)));
        }
        Ok(fx)
    };
    let (mut xpre, mut xcur) = (xa, xb);
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut fpre = call(xpre)?;
    let mut fcur = call(xcur)?;
    if fpre == 0.0 { return Ok(xpre); }
    if fcur == 0.0 { return Ok(xcur); }
    if fpre.is_sign_negative() == fcur.is_sign_negative() { return Err("ValueError: f(a) and f(b) must have different signs".into()); }
    let mut iterations = 0i64;
    for _ in 0..maxiter {
        iterations += 1;
        if fpre != 0.0 && fcur != 0.0 && fpre.is_sign_negative() != fcur.is_sign_negative() {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (xtol + rtol * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta { return Ok(xcur); }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk - fpre) / (fblk * dpre - fpre * dblk)
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta { xcur += scur; } else { xcur += if sbis > 0.0 { delta } else { -delta }; }
        fcur = call(xcur)?;
    }
    Err(format!("RuntimeError: Failed to converge after {iterations} iterations."))
}

/// `'%g' % x` for the tolerance messages (6 significant digits, shortest of %e/%f, trailing zeros removed).
fn py_g(x: f64) -> String {
    if x == 0.0 { return if x.is_sign_negative() { "-0".into() } else { "0".into() }; }
    let e = format!("{:.5e}", x);
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() };
    if !(-4..6).contains(&exp) {
        format!("{}e{}{:02}", strip(mant), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        strip(&format!("{:.*}", (5 - exp).max(0) as usize, x))
    }
}

/// `deltas` of `contours_from_pdf`.
#[derive(Clone, Debug)]
pub enum Deltas { Scalar(f64), Seq(Vec<f64>), Str }

/// Result: the levels, and with `return_grid` the meshgrid X, Y and the evaluated Z (row-major, ny x nx).
#[derive(Clone, Debug)]
pub struct Contours { pub levels: Vec<f64>, pub grid: Option<(usize, usize, Vec<f64>, Vec<f64>, Vec<f64>)> }

/// `contours_from_pdf(pdf_func, range_x, range_y, deltas, percentiles, return_grid)`; `pdf_func(x, y)` maps the
/// raveled grid to the raveled density.
pub fn contours_from_pdf(pdf_func: &dyn Fn(&[f64], &[f64]) -> Result<Vec<f64>, String>, range_x: (f64, f64), range_y: (f64, f64),
                         deltas: &Deltas, percentiles: &[f64], return_grid: bool) -> Result<Contours, String> {
    let (dx, dy) = match deltas {
        Deltas::Seq(v) => match v.len() {
            0 | 1 => return Err(format!("ValueError: not enough values to unpack (expected 2, got {})", v.len())),
            _ => (v[0], v[1]),
        },
        Deltas::Scalar(d) => (*d, *d),
        Deltas::Str => return Err("UnboundLocalError: cannot access local variable 'delta_x' where it is not associated with a value".into()),
    };
    let xg = crate::decompose::np_arange(range_x.0, range_x.1, dx);
    let yg = crate::decompose::np_arange(range_y.0, range_y.1, dy);
    let (nx, ny) = (xg.len(), yg.len());
    let mut xs = Vec::with_capacity(nx * ny);
    let mut ys = Vec::with_capacity(nx * ny);
    for &y in &yg { for &x in &xg { xs.push(x); ys.push(y); } }
    let z = pdf_func(&xs, &ys)?;
    if z.len() != nx * ny { return Err(format!("ValueError: cannot reshape array of size {} into shape ({ny},{nx})", z.len())); }
    let mut prob: Vec<f64> = z.iter().map(|v| v * dx * dy).collect();
    let s = crate::npcompat::pairwise_sum(&prob);
    for p in prob.iter_mut() { *p /= s; }
    let mut pc = percentiles.to_vec();
    pc.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    // np.max propagates NaN; of an empty array it raises
    if prob.is_empty() { return Err("ValueError: zero-size array to reduction operation maximum which has no identity".into()); }
    let pmax = prob.iter().copied().fold(f64::NEG_INFINITY, |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v) });
    let mut levels = Vec::new();
    for p in pc {
        let p = p / 100.0;
        let l = brenth(&mut |x| Ok(find_confidence_interval(x, &prob, p)), 0.0, pmax, XTOL, RTOL, 100)?;
        levels.push(l / dx / dy);
    }
    Ok(Contours { levels, grid: if return_grid { Some((ny, nx, xs, ys, z)) } else { None } })
}
