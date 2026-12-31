//! Small dap_tools.py / pyFIT3D tools.py routines ported by Claude (local workers BLOCKED):
//! `my_medfilt`, `my_meanfilt`, `_map_display_limits`, `_map_marker_diameter`, `get_X_sq_out_mod`, `get_cosmo`.
use crate::npcompat::{np_sum, Real};
use crate::redshift::np_scalar_pow as pw;

#[derive(Debug, PartialEq, Eq)]
pub enum PyError {
    Assertion(&'static str),
    Index,
    /// UnboundLocalError (no cosmology branch for NaN om + ol).
    UnboundLocal,
}

/// Edge-replicated (n, k) window matrix of `my_medfilt`/`my_meanfilt`, row-major.
fn windows<T: Real>(x: &[T], k: usize) -> Result<Vec<T>, PyError> {
    if k % 2 != 1 { return Err(PyError::Assertion("Median filter length must be odd.")); }
    let n = x.len();
    let k2 = (k - 1) / 2;
    if n == 0 && k2 > 0 { return Err(PyError::Index); }
    let mut y = vec![T::ZERO; n * k];
    for r in 0..n {
        for c in 0..k {
            let o = c as i64 - k2 as i64;
            let idx = (r as i64 + o).clamp(0, n as i64 - 1) as usize;
            y[r * k + c] = x[idx];
        }
    }
    Ok(y)
}

/// `my_medfilt(x, k)`: `np.median(y, axis=1)` of the edge-replicated windows.
pub fn my_medfilt<T: Real>(x: &[T], k: usize) -> Result<Vec<T>, PyError> {
    let y = windows(x, k)?;
    Ok(y.chunks(k).map(|row| {
        if row.iter().any(|v| v.is_nan()) { return T::NAN; }
        let mut s = row.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // odd count: mean of one element, (0 + (-0.0 + m)) / 1
        (T::ZERO + (T::from_f64(-0.0) + s[k / 2])) / T::from_usize(1)
    }).collect())
}

/// `my_meanfilt(x, k)`: `np.mean(y, axis=1)` (pairwise row sums divided by k).
pub fn my_meanfilt<T: Real>(x: &[T], k: usize) -> Result<Vec<T>, PyError> {
    let y = windows(x, k)?;
    Ok(y.chunks(k).map(|row| np_sum(row) / T::from_usize(k)).collect())
}

/// `np.percentile(values, q)` with the default linear method for flattened float input.
pub fn np_percentile_linear<T: Real>(values: &[T], q: &[f64]) -> Result<Vec<f64>, PyError> {
    let n = values.len();
    if n == 0 { return Err(PyError::Index); }
    let mut s = values.to_vec();
    // NaNs sort to the end, as after NumPy's partition with kth=-1
    s.sort_by(|a, b| match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        _ => a.partial_cmp(b).unwrap(),
    });
    let has_nan = s[n - 1].is_nan();
    Ok(q.iter().map(|&qq| {
        let qf = qq / 100.0;
        let v = (n as f64 - 1.0) * qf;
        let (mut prev, mut next) = (v.floor(), v.floor() + 1.0);
        if v >= n as f64 - 1.0 { prev = -1.0; next = -1.0; }
        if v < 0.0 { prev = 0.0; next = 0.0; }
        if v.is_nan() { prev = -1.0; next = -1.0; }
        let gamma = v - v.floor();
        let gamma = if v >= n as f64 - 1.0 || v < 0.0 || v.is_nan() { v - prev } else { gamma };
        let at = |i: f64| -> T { if i < 0.0 { s[n - 1] } else { s[i as usize] } };
        let (a, b) = (at(prev), at(next));
        let diff = (b - a).to_f64();
        let mut r = a.to_f64() + diff * gamma;
        if gamma >= 0.5 { r = b.to_f64() - diff * (1.0 - gamma); }
        if has_nan { s[n - 1].to_f64() } else { r }
    }).collect())
}

/// `_map_display_limits(values)`, with the percentiles of [`crate::plot_backend::map_percentiles`]
/// (Python: 2 and 98; Rust default 1 and 99, owner decision of 2026-12-31).
pub fn map_display_limits<T: Real>(values: &[T]) -> Result<(f64, f64), PyError> {
    let (plo, phi) = crate::plot_backend::map_percentiles();
    let p = np_percentile_linear(values, &[plo, phi])?;
    let (mut lo, mut hi) = (p[0], p[1]);
    if lo == hi {
        let a = lo.abs();
        let padding = (if a == 0.0 { 1.0 } else { a }) * 0.01;
        lo -= padding;
        hi += padding;
    }
    Ok((lo, hi))
}

/// Result of `_map_marker_diameter`: the returned diameter and the two corners given to `ax.update_datalim`
/// (`None` when `bin_size <= 1` returns early).
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerDiameter { pub diameter: f64, pub datalim: Option<[[f64; 2]; 2]> }

/// `_map_marker_diameter(ax, ra, dec, bin_size, sf)` for float64 `ra`/`dec` and a numeric `bin_size`/`sf`.
/// - `positions = np.unique(np.column_stack((ra / aspect, dec)), axis=0)`: rows sorted and deduplicated by value;
/// - `cKDTree(positions).query(positions, k=2)` distances: the exact second-nearest distances
///   (`bin_frame::knn2_distances`), whose median does not depend on the row order;
/// - fewer than two distinct positions: `35.6/3600 * np.sqrt(bin_size)`;
/// - `ra.min()` on an empty selection raises numpy's ValueError.
/// Refused: non-finite coordinates (NaN rows in np.unique and cKDTree) and `ra`/`dec` of different lengths.
#[cfg(feature = "openblas64")]
pub fn map_marker_diameter(ra: &[f64], dec: &[f64], bin_size: f64, sf: f64) -> Result<MarkerDiameter, String> {
    let mut diameter = 35.6 / 3600.0;
    if bin_size <= 1.0 {
        return Ok(MarkerDiameter { diameter: sf * diameter, datalim: None });
    }
    let aspect = crate::local_candidates::_sky_map_aspect::_sky_map_aspect(dec);
    if ra.len() != dec.len() { return Err("Unsupported: ra and dec of different lengths".into()); }
    if ra.iter().chain(dec).any(|x| !x.is_finite()) { return Err("Unsupported: non-finite map coordinates".into()); }
    let mut pos: Vec<[f64; 2]> = ra.iter().zip(dec).map(|(&r, &d)| [r / aspect, d]).collect();
    pos.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap().then(a[1].partial_cmp(&b[1]).unwrap()));
    pos.dedup_by(|b, a| a[0] == b[0] && a[1] == b[1]);
    if pos.len() > 1 {
        diameter = np_median(&crate::bin_frame::knn2_distances(&pos));
    } else {
        diameter *= bin_size.sqrt();
    }
    let radius = sf * diameter / 2.0;
    if ra.is_empty() {
        return Err("ValueError: zero-size array to reduction operation minimum which has no identity".into());
    }
    let mn = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let mx = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let datalim = [[mn(ra) - radius * aspect, mn(dec) - radius], [mx(ra) + radius * aspect, mx(dec) + radius]];
    Ok(MarkerDiameter { diameter: sf * diameter, datalim: Some(datalim) })
}

/// `np.median` of finite values: the middle element, or `np.mean` of the two middle elements.
#[cfg(feature = "openblas64")]
fn np_median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { (0.0 + ((-0.0 + s[n / 2 - 1]) + s[n / 2])) / 2.0 }
}

/// `get_X_sq_out_mod(wave, data, wmin, wmax)` for a C-ordered (nrow >= 9, ncol) `data`.
pub fn get_x_sq_out_mod(wave: &[f64], data: &[f64], ncol: usize, wmin: f64, wmax: f64) -> Result<[f64; 3], PyError> {
    if data.len() < 9 * ncol || wave.len() != ncol { return Err(PyError::Index); }
    let row = |r: usize| &data[r * ncol..(r + 1) * ncol];
    let sel: Vec<usize> = (0..ncol).filter(|&i| wave[i] > wmin && wave[i] < wmax).collect();
    let n_p = sel.len() as i64;
    let d0 = row(0);
    let denom = (n_p - 3 - 1) as f64;
    let term = |num: &dyn Fn(usize) -> f64| -> f64 {
        let t: Vec<f64> = sel.iter().map(|&i| { let v = num(i); (v * v) / d0[i].abs() }).collect();
        np_sum(&t) / denom
    };
    let (d1, d6, d8) = (row(1), row(6), row(8));
    Ok([term(&|i| d0[i]), term(&|i| d0[i] - d8[i]), term(&|i| d0[i] - (d6[i] + d1[i]))])
}

#[derive(Debug, Clone, PartialEq)]
pub struct Cosmo {
    pub ludis: f64,
    pub angsize: f64,
    pub propmo: f64,
    pub lbtime: f64,
    pub dm: f64,
    pub scale: f64,
}

/// `get_cosmo(z, h, om, ol)` with `__c__ = 299792.458`.
pub fn get_cosmo(z: f64, h: f64, om: f64, ol: f64) -> Result<Cosmo, PyError> {
    const C: f64 = 299792.458;
    let zdot = |z: f64| pw(1.0 + z, 2.0) * (1.0 + om * z + ol * (-1.0 + pw(1.0 + z, -2.0))).sqrt();
    let invzdot = |z: f64| 1.0 / zdot(z);
    let chi = |z: f64| {
        let k = if om + ol == 1.0 { 1.0 } else { (1.0 - om - ol).abs().sqrt() };
        k / ((1.0 + z) * (om * z + 1.0 + ol * (pw(1.0 + z, -2.0) - 1.0)).sqrt())
    };
    let integrate = |f: &dyn Fn(f64) -> f64, zmax: f64| {
        let dz = 0.001;
        let (mut sum, mut zi) = (0.0, 0.0);
        while zi <= zmax - dz {
            let inc = (f(zi) + f(zi + dz)) / 2.0;
            sum += dz * inc;
            zi += dz;
        }
        sum
    };
    let th = 978.0 / h;
    let ch = integrate(&chi, z);
    let zfact = 1.0 + z;
    let s = om + ol;
    let (sigma, r0) = if s == 1.0 {
        (ch, C / h)
    } else if s > 1.0 {
        (ch.sin(), C / (h * (om + ol - 1.0).sqrt()))
    } else if s < 1.0 {
        ((ch.exp() - (-ch).exp()) / 2.0, C / (h * (1.0 - om - ol).sqrt()))
    } else {
        return Err(PyError::UnboundLocal);
    };
    let mut r = sigma * r0 / zfact;
    if r < 1.0 { r = 1.0; }
    Ok(Cosmo {
        ludis: r * pw(zfact, 2.0),
        angsize: r,
        propmo: r * zfact,
        lbtime: th * integrate(&invzdot, z),
        dm: 5.0 * 0.4343 * (r * pw(zfact, 2.0)).ln() + 25.0,
        scale: r / 206.264806,
    })
}

/// Value passed as `verbose` to `pyFIT3D.common.io.print_verbose`.
#[derive(Clone, Copy, Debug)]
pub enum Verbose { None, Bool(bool), Int(i64), Float(f64) }

/// `print_verbose(text, verbose, level, end)`: prints when
/// `(level if (0 if verbose is None else verbose) is True else verbose) >= level`.
/// `verbose=None` therefore raises TypeError (`None >= int`), kept from the reference.
pub fn print_verbose_should(verbose: Verbose, level: i64) -> Result<bool, &'static str> {
    match verbose {
        Verbose::None => Err("TypeError: '>=' not supported between instances of 'NoneType' and 'int'"),
        Verbose::Bool(true) => Ok(true),
        Verbose::Bool(false) => Ok(0 >= level),
        Verbose::Int(v) => Ok(v >= level),
        Verbose::Float(v) => Ok(v >= level as f64),
    }
}

pub fn print_verbose(text: &str, verbose: Verbose, level: i64, end: &str) -> Result<(), &'static str> {
    if print_verbose_should(verbose, level)? {
        print!("{text}{end}");
    }
    Ok(())
}
