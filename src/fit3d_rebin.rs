//! pyFIT3D `tools.gen_rebin` / `tools.gen_frac_radius` on a replication of NumPy 2.3.5 `np.histogram`
//! (array-bins path) and SciPy 1.17 `interp1d(kind='linear')` (which delegates to `np.interp`).

use crate::np_argsort::np_argsort_f64;
use crate::npcompat::{np_interp, py_repr_f64};

const BLOCK: usize = 65536;

/// NumPy's NaN-aware `less` for float64 (NaN sorts last).
fn npy_less(a: f64, b: f64) -> bool { a < b || (b.is_nan() && !a.is_nan()) }

/// `_search_sorted_inclusive(sa, edges)`: left search for all but the last edge, right search for the last.
fn search_sorted_inclusive(sa: &[f64], edges: &[f64]) -> Vec<usize> {
    let n = edges.len();
    edges.iter().enumerate().map(|(k, &v)| if k + 1 < n { sa.partition_point(|&x| npy_less(x, v)) }
                                         else { sa.partition_point(|&x| !npy_less(v, x)) }).collect()
}

/// `np.histogram(a, bins, weights)` with a 1-D array of bin edges; float64 data and weights.
/// Unweighted counts are returned as exact f64 integers.
pub fn np_histogram(a: &[f64], bins: &[f64], weights: Option<&[f64]>) -> Result<Vec<f64>, String> {
    if let Some(w) = weights {
        if w.len() != a.len() { return Err("ValueError: weights should have the same shape as a.".into()); }
    }
    if bins.windows(2).any(|p| p[0] > p[1]) { return Err("ValueError: `bins` must increase monotonically, when an array".into()); }
    let mut cum_n = vec![0.0f64; bins.len()];
    let mut cum_i = vec![0i64; bins.len()];
    for start in (0..a.len()).step_by(BLOCK) {
        let chunk = &a[start..(start + BLOCK).min(a.len())];
        match weights {
            None => {
                let mut sa = chunk.to_vec();
                sa.sort_by(|x, y| if npy_less(*x, *y) { std::cmp::Ordering::Less } else if npy_less(*y, *x) { std::cmp::Ordering::Greater }
                                  else { std::cmp::Ordering::Equal });
                for (c, i) in cum_i.iter_mut().zip(search_sorted_inclusive(&sa, bins)) { *c += i as i64; }
            }
            Some(w) => {
                let tw = &w[start..start + chunk.len()];
                let idx = np_argsort_f64(chunk);
                let sa: Vec<f64> = idx.iter().map(|&i| chunk[i]).collect();
                let mut cw = Vec::with_capacity(chunk.len() + 1);
                cw.push(0.0);
                let mut acc = 0.0;
                for (k, &i) in idx.iter().enumerate() { acc = if k == 0 { tw[i] } else { acc + tw[i] }; cw.push(acc); }
                for (c, i) in cum_n.iter_mut().zip(search_sorted_inclusive(&sa, bins)) { *c += cw[i]; }
            }
        }
    }
    Ok(if weights.is_some() { cum_n.windows(2).map(|p| p[1] - p[0]).collect() }
       else { cum_i.windows(2).map(|p| (p[1] - p[0]) as f64).collect() })
}

/// `gen_rebin(a, e, bin_e, mean)` for flattened float64 `a` and `e` (the Python ravels both).
pub fn gen_rebin(a: &[f64], e: &[f64], bin_e: &[f64], mean: bool) -> Result<Vec<f64>, String> {
    let mut a_e = np_histogram(e, bin_e, Some(a))?;
    if mean {
        let n = np_histogram(e, bin_e, None)?;
        for (v, &c) in a_e.iter_mut().zip(&n) { if c > 0.0 { *v /= c; } }
    }
    Ok(a_e)
}

/// `gen_frac_radius(X, r, r_max, frac)` for flattened float64 `X` and `r`.
pub fn gen_frac_radius(x: &[f64], r: &[f64], r_max: Option<f64>, frac: f64) -> Result<f64, String> {
    let r_max = match r_max {
        Some(v) => v,
        None => {
            if r.is_empty() { return Err("ValueError: zero-size array to reduction operation maximum which has no identity".into()); }
            if r.iter().any(|v| v.is_nan()) { f64::NAN } else { r.iter().cloned().fold(f64::NEG_INFINITY, f64::max) }
        }
    };
    if r_max.is_nan() { return Err("ValueError: arange: cannot compute length".into()); }
    if r_max.is_infinite() && r_max > 0.0 { return Err("ValueError: Maximum allowed size exceeded".into()); }
    let nbin = if r_max > 0.0 { r_max.ceil() as usize } else { 0 };
    let bin_r: Vec<f64> = (0..nbin).map(|i| i as f64).collect();
    let hist = gen_rebin(x, r, &bin_r, false)?;
    let mut cumsum = Vec::with_capacity(hist.len());
    let mut acc = 0.0;
    for (k, &h) in hist.iter().enumerate() { acc = if k == 0 { h } else { acc + h }; cumsum.push(acc); }
    // interp1d(cumsum_X, bin_r[1:]): stable (mergesort) argsort of x, NaN last
    let mut ind: Vec<usize> = (0..cumsum.len()).collect();
    ind.sort_by(|&i, &j| { let (a, b) = (cumsum[i], cumsum[j]);
        if npy_less(a, b) { std::cmp::Ordering::Less } else if npy_less(b, a) { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal } });
    let xs: Vec<f64> = ind.iter().map(|&i| cumsum[i]).collect();
    let ys: Vec<f64> = ind.iter().map(|&i| bin_r[i + 1]).collect();
    // interp1d.__init__ calls _reshape_yi (reshape((0, -1))) before its minval check, so an empty x fails there.
    if xs.is_empty() { return Err("ValueError: cannot reshape array of size 0 into shape (0,newaxis)".into()); }
    let xmax = if cumsum.iter().any(|v| v.is_nan()) { f64::NAN } else { cumsum.iter().cloned().fold(f64::NEG_INFINITY, f64::max) };
    let x_new = frac * xmax;
    let y = np_interp(&[x_new], &xs, &ys)[0];
    if x_new < xs[0] {
        return Err(format!("ValueError: A value ({}) in x_new is below the interpolation range's minimum value ({}).", py_repr_f64(x_new), py_repr_f64(xs[0])));
    }
    if x_new > xs[xs.len() - 1] {
        return Err(format!("ValueError: A value ({}) in x_new is above the interpolation range's maximum value ({}).", py_repr_f64(x_new),
                           py_repr_f64(xs[xs.len() - 1])));
    }
    Ok(y)
}

/// `str(np.float32(x))`: shortest float32 round-trip digits, Python repr layout. (Not used for f-string
/// interpolation: `f"{np.float32(v)}"` goes through `float.__format__` and prints the widened float64 repr.)
pub fn py_repr_f32(x: f32) -> String { crate::readers::np_str_f32(x) }

fn npy_less32(a: f32, b: f32) -> bool { a < b || (b.is_nan() && !a.is_nan()) }

/// `np.histogram(a, bins, weights)` with float64 positions and float32 weights (ntype float32: float32 cumsum,
/// float32 `cum_n` accumulation and `np.diff`).
pub fn np_histogram_w32(a: &[f64], bins: &[f64], weights: &[f32]) -> Result<Vec<f32>, String> {
    if weights.len() != a.len() { return Err("ValueError: weights should have the same shape as a.".into()); }
    if bins.windows(2).any(|p| p[0] > p[1]) { return Err("ValueError: `bins` must increase monotonically, when an array".into()); }
    let mut cum_n = vec![0.0f32; bins.len()];
    for start in (0..a.len()).step_by(BLOCK) {
        let chunk = &a[start..(start + BLOCK).min(a.len())];
        let tw = &weights[start..start + chunk.len()];
        let idx = np_argsort_f64(chunk);
        let sa: Vec<f64> = idx.iter().map(|&i| chunk[i]).collect();
        let mut cw = Vec::with_capacity(chunk.len() + 1);
        cw.push(0.0f32);
        let mut acc = 0.0f32;
        for (k, &i) in idx.iter().enumerate() { acc = if k == 0 { tw[i] } else { acc + tw[i] }; cw.push(acc); }
        for (c, i) in cum_n.iter_mut().zip(search_sorted_inclusive(&sa, bins)) { *c += cw[i]; }
    }
    Ok(cum_n.windows(2).map(|p| p[1] - p[0]).collect())
}

/// `gen_frac_radius(X, r, r_max, frac)` for float32 `X` (e.g. a float32 map) and float64 `r`. The histogram and
/// cumsum are float32, `frac * cumsum_X.max()` is float32 (NEP 50 weak Python float), and `interp1d` takes its
/// `_call_linear` branch (float32 x is not delegated to `np.interp`): left searchsorted, `clip(1, n-1)` (n = 1 gives
/// index 0 and lo = -1, wrapping), float32 `x_hi - x_lo` and `x_new - x_lo`, float64 slope. Bounds messages
/// interpolate float32 values in f-strings, which prints the widened float64 repr.
pub fn gen_frac_radius_x32(x: &[f32], r: &[f64], r_max: Option<f64>, frac: f64) -> Result<f64, String> {
    let r_max = match r_max {
        Some(v) => v,
        None => {
            if r.is_empty() { return Err("ValueError: zero-size array to reduction operation maximum which has no identity".into()); }
            if r.iter().any(|v| v.is_nan()) { f64::NAN } else { r.iter().cloned().fold(f64::NEG_INFINITY, f64::max) }
        }
    };
    if r_max.is_nan() { return Err("ValueError: arange: cannot compute length".into()); }
    if r_max.is_infinite() && r_max > 0.0 { return Err("ValueError: Maximum allowed size exceeded".into()); }
    let nbin = if r_max > 0.0 { r_max.ceil() as usize } else { 0 };
    let bin_r: Vec<f64> = (0..nbin).map(|i| i as f64).collect();
    let hist = np_histogram_w32(r, &bin_r, x)?;
    let mut cumsum = Vec::with_capacity(hist.len());
    let mut acc = 0.0f32;
    for (k, &h) in hist.iter().enumerate() { acc = if k == 0 { h } else { acc + h }; cumsum.push(acc); }
    let mut ind: Vec<usize> = (0..cumsum.len()).collect();
    ind.sort_by(|&i, &j| { let (a, b) = (cumsum[i], cumsum[j]);
        if npy_less32(a, b) { std::cmp::Ordering::Less } else if npy_less32(b, a) { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal } });
    let xs: Vec<f32> = ind.iter().map(|&i| cumsum[i]).collect();
    let ys: Vec<f64> = ind.iter().map(|&i| bin_r[i + 1]).collect();
    if xs.is_empty() { return Err("ValueError: cannot reshape array of size 0 into shape (0,newaxis)".into()); }
    let xmax = if cumsum.iter().any(|v| v.is_nan()) { f32::NAN } else { cumsum.iter().cloned().fold(f32::NEG_INFINITY, f32::max) };
    let x_new: f32 = (frac as f32) * xmax;
    let n = xs.len() as i64;
    let pos = xs.partition_point(|&v| npy_less32(v, x_new)) as i64;
    let hi = pos.max(1).min(n - 1);
    let lo = hi - 1;
    let wrap = |k: i64| if k < 0 { (k + n) as usize } else { k as usize };
    let (xl, xh, yl, yh) = (xs[wrap(lo)], xs[wrap(hi)], ys[wrap(lo)], ys[wrap(hi)]);
    let slope = (yh - yl) / ((xh - xl) as f64);
    let y = slope * ((x_new - xl) as f64) + yl;
    if x_new < xs[0] {
        return Err(format!("ValueError: A value ({}) in x_new is below the interpolation range's minimum value ({}).", py_repr_f64(x_new as f64), py_repr_f64(xs[0] as f64)));
    }
    if x_new > xs[xs.len() - 1] {
        return Err(format!("ValueError: A value ({}) in x_new is above the interpolation range's maximum value ({}).", py_repr_f64(x_new as f64),
                           py_repr_f64(xs[xs.len() - 1] as f64)));
    }
    Ok(y)
}
