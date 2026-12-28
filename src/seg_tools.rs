//! Small helpers the local workers could not port exactly (ledger BLOCKED → Claude):
//! `pyFIT3D/common/tools.py::check_max`, `pyFIT3D/common/stats.py::median_box`
//! (Python `round_up_to_odd` front end) and `dap_tools.py::bin1D`.
//!
//! Generic over float32/float64 because segmentation maps keep the FITS dtype.
use crate::npcompat::{np_median, np_sum, Real};

#[derive(Debug, PartialEq, Eq)]
pub enum PyError {
    /// IndexError from NumPy indexing.
    Index,
    /// ValueError/OverflowError from `int(np.ceil(nan|inf))`.
    Value,
    /// ZeroDivisionError (`data.size // 0`).
    ZeroDivision,
}

/// Python/NumPy integer indexing along one axis: negatives wrap once, otherwise IndexError.
fn py_index(i: i64, n: usize) -> Result<usize, PyError> {
    let j = if i < 0 { i + n as i64 } else { i };
    if j < 0 || j >= n as i64 { Err(PyError::Index) } else { Ok(j as usize) }
}

/// `np.std(a)` (ddof=0) of a contiguous 1-D array in the array dtype (`numpy._core._methods._var`).
fn np_std<T: Real>(a: &[T]) -> T {
    let n = T::from_usize(a.len());
    let mean = np_sum(a) / n;
    let x: Vec<T> = a.iter().map(|&v| { let d = v - mean; d * d }).collect();
    (np_sum(&x) / n).sqrt()
}

/// `check_max(ix, iy, ixp, iyp, Ha_map__yx, seg_map__yx, frac_peak)` for C-contiguous (ny, nx)
/// maps. `frac_peak` is a Python float, so under NEP 50 `frac_peak * Ha_peak` is evaluated in the
/// map dtype. `Ha_map__yx[iyp, ixp]` wraps negative peak indices (the first scan uses -1, -1).
#[allow(clippy::too_many_arguments)]
pub fn check_max<T: Real>(
    ix: i64, iy: i64, ixp: i64, iyp: i64, ha: &[T], seg: &[T], nx: usize, ny: usize, frac_peak: f64,
) -> Result<i64, PyError> {
    let mut is_max = -3;
    let (nxi, nyi) = (nx as i64, ny as i64);
    let (mut ix1, mut ix2, mut iy1, mut iy2) = (ix - 1, ix + 2, iy - 1, iy + 2);
    if ix1 < 0 { ix1 = 0; ix2 = ix1 + 3; }
    if ix2 > nxi - 1 { ix2 = nxi - 1; ix1 = ix2 - 3; }
    if iy1 < 0 { iy1 = 0; iy2 = iy1 + 3; }
    if iy2 > nyi - 1 { iy2 = nyi - 1; iy1 = iy2 - 3; }
    let mut flux = Vec::new();
    for iix in ix1..ix2 {
        for iiy in iy1..iy2 {
            if iix != ix && iiy != iy && iix > 0 && iix < nxi && iiy > 0 && iiy < nyi {
                let k = iiy as usize * nx + iix as usize;
                if seg[k] == T::ZERO { flux.push(ha[k]); }
            }
        }
    }
    let (median_flux, sigma_flux) = if flux.is_empty() {
        (T::ZERO, T::ZERO)
    } else {
        (np_median(&flux), np_std(&flux))
    };
    if ix > 0 && ix < nxi && iy > 0 && iy < nyi {
        let h = ha[iy as usize * nx + ix as usize];
        let peak = ha[py_index(iyp, ny)? * nx + py_index(ixp, nx)?];
        if h > T::from_f64(frac_peak) * peak {
            let ncut = T::from_f64(2.0);
            if h - median_flux < T::ZERO { is_max = -1; }
            let d = median_flux - h;
            let ad = if d < T::ZERO { T::ZERO - d } else { d }; // np.abs keeps NaN
            if ad <= ncut * sigma_flux { is_max = 0; }
            if h > median_flux { is_max = 1; }
        }
    }
    Ok(is_max)
}

/// `median_box(box_init, x)` with Python `round_up_to_odd`: `int(np.ceil(n))`, +1 when even.
/// A negative odd box gives an empty `range`, hence an empty result.
pub fn median_box_py(box_init: f64, x: &[f64]) -> Result<Vec<f64>, PyError> {
    if !box_init.is_finite() { return Err(PyError::Value); }
    let n = box_init.ceil() as i64;
    let b = if n.rem_euclid(2) == 0 { n + 1 } else { n };
    if b <= 0 { return Ok(vec![]); }
    Ok(crate::spectra::median_box(b as usize, x))
}

/// `bin1D(data, width)`: `data[:(size//width)*width].reshape(-1, width).mean(axis=1)`.
/// Each row is reduced over the contiguous axis (identity + pairwise kernel) and divided by width.
pub fn bin1d<T: Real>(data: &[T], width: i64) -> Result<Vec<T>, PyError> {
    if width == 0 { return Err(PyError::ZeroDivision); }
    if width < 0 {
        // size // negative <= 0 → empty slice (or an error from reshape(-1, w<0)); NumPy raises
        return Err(PyError::Value);
    }
    let w = width as usize;
    let rows = data.len() / w;
    Ok((0..rows).map(|r| np_sum(&data[r * w..(r + 1) * w]) / T::from_usize(w)).collect())
}

/// `get_distance(x, y, x0, y0, pa, ba)` for flattened float coordinates. The three scalar squares
/// (`cos_th ** 2`, `sin_th ** 2`, `a_b ** 2`) are scalar powers (libm `pow`), unlike `x ** 2` on
/// arrays (square). `np.cos`/`np.sin` of a float64 scalar use libm on generic x86-64.
pub fn get_distance(x: &[f64], y: &[f64], x0: f64, y0: f64, pa: f64, ba: f64) -> Vec<f64> {
    use crate::redshift::np_scalar_pow as pw;
    assert_eq!(x.len(), y.len(), "operands could not be broadcast together");
    let a_b = 1.0 / ba;
    let (cos_th, sin_th) = (pa.cos(), pa.sin());
    let ab2 = pw(a_b, 2.0);
    let a1 = pw(cos_th, 2.0) + ab2 * pw(sin_th, 2.0);
    let a2 = -2.0 * cos_th * sin_th * (ab2 - 1.0);
    let a3 = pw(sin_th, 2.0) + ab2 * pw(cos_th, 2.0);
    x.iter().zip(y).map(|(&xi, &yi)| {
        let (xx, yy) = (xi - x0, yi - y0);
        (a1 * (xx * xx) + a2 * (xx * yy) + a3 * (yy * yy)).sqrt()
    }).collect()
}

/// `np.unique(v, return_counts=True)` for floats: ascending, NaNs collapsed into one last entry.
fn unique_counts<T: Real>(v: &[T]) -> Vec<(T, usize)> {
    let mut s: Vec<T> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut out: Vec<(T, usize)> = Vec::new();
    for x in s {
        match out.last_mut() {
            Some((u, c)) if *u == x => *c += 1,
            _ => out.push((x, 1)),
        }
    }
    let nans = v.iter().filter(|x| x.is_nan()).count();
    if nans > 0 { out.push((T::NAN, nans)); }
    out
}

/// `SN_map_seg(SN__s, seg_map__yx)` for a float segmentation map (the production dtype): map and
/// area keep the map dtype, values are cast to it, and `norm = map / area` (0/0 → NaN outside
/// the regions). A NaN label consumes its SN entry but matches no pixel.
pub fn sn_map_seg<T: Real>(sn: &[f64], seg: &[T]) -> Result<(Vec<T>, Vec<T>, Vec<T>), PyError> {
    let ids: Vec<(T, usize)> = unique_counts(&seg.iter().copied().filter(|&v| v != T::ZERO).collect::<Vec<_>>());
    let mut map = vec![T::ZERO; seg.len()];
    let mut area = vec![T::ZERO; seg.len()];
    for (i, &(region, count)) in ids.iter().enumerate() {
        let val = T::from_f64(*sn.get(i).ok_or(PyError::Index)?);
        let cnt = T::from_usize(count);
        for k in 0..seg.len() {
            if seg[k] == region { map[k] = val; area[k] = cnt; }
        }
    }
    let norm = map.iter().zip(&area).map(|(&m, &a)| m / a).collect();
    Ok((map, norm, area))
}

/// NumPy float → int64 cast on x86-64: truncation, INT64_MIN for NaN/inf/out of range.
fn np_f64_to_i64(v: f64) -> i64 {
    if v.is_finite() && v >= -9.223372036854775808e18 && v < 9.223372036854775808e18 { v as i64 } else { i64::MIN }
}

/// `SN_map_seg` for an integer segmentation map: map/area are int64, `norm` is float64.
pub fn sn_map_seg_int(sn: &[f64], seg: &[i64]) -> Result<(Vec<i64>, Vec<f64>, Vec<i64>), PyError> {
    let mut ids: Vec<i64> = seg.iter().copied().filter(|&v| v != 0).collect();
    ids.sort_unstable();
    let mut uc: Vec<(i64, i64)> = Vec::new();
    for x in ids {
        match uc.last_mut() { Some((u, c)) if *u == x => *c += 1, _ => uc.push((x, 1)) }
    }
    let mut map = vec![0i64; seg.len()];
    let mut area = vec![0i64; seg.len()];
    for (i, &(region, count)) in uc.iter().enumerate() {
        let val = np_f64_to_i64(*sn.get(i).ok_or(PyError::Index)?);
        for k in 0..seg.len() {
            if seg[k] == region { map[k] = val; area[k] = count; }
        }
    }
    let norm = map.iter().zip(&area).map(|(&m, &a)| m as f64 / a as f64).collect();
    Ok((map, norm, area))
}

/// `pyFIT3D/common/tools.py::clean_map(map__yx, vel_map__yx, max_vel, min_vel)`, in place on a C-ordered
/// (ny, nx) map. Non-finite map values become 0; then two passes over the interior spaxels (row-major, as
/// `itertools.product`) replace each spaxel flagged by the velocity mask (non-positive/non-finite, then outside
/// [min_vel, max_vel]) with the median (`pdl_stats`: finite values, `np.median`) of the flagged-good values in its
/// 3×3 box, when more than five of the nine are good. Updates are sequential, as in Python. The velocity
/// comparisons follow NumPy 2 weak Python scalars (in the map's velocity dtype). Progress prints are not reproduced.
pub fn clean_map<T: Real, V: Real>(map: &mut [T], vel: &[V], nx: usize, max_vel: f64, min_vel: f64) {
    for x in map.iter_mut() {
        let f = x.to_f64();
        if !f.is_finite() { *x = T::ZERO; }
    }
    if nx == 0 { return; }
    let ny = map.len() / nx;
    let (vmax, vmin) = (V::from_f64(max_vel), V::from_f64(min_vel));
    let masks: [Vec<bool>; 2] = [
        vel.iter().map(|&v| !(v <= V::ZERO || !v.to_f64().is_finite())).collect(),
        vel.iter().map(|&v| !(v > vmax || v < vmin)).collect(),
    ];
    for mask in &masks {
        for iy in 1..ny.saturating_sub(1) {
            for ix in 1..nx.saturating_sub(1) {
                if mask[iy * nx + ix] { continue; }
                let mut good = 0usize;
                let mut vals: Vec<T> = Vec::with_capacity(9);
                for yy in iy - 1..iy + 2 {
                    for xx in ix - 1..ix + 2 {
                        if mask[yy * nx + xx] {
                            good += 1;
                            let v = map[yy * nx + xx];
                            if v.to_f64().is_finite() { vals.push(v); }
                        }
                    }
                }
                if good > 5 {
                    map[iy * nx + ix] = if vals.is_empty() { T::NAN } else { np_median(&vals) };
                }
            }
        }
    }
}

/// In-place `check_point_SN` (the discarded `check_max` call and the unused `frac_dist` have no effect).
#[allow(clippy::too_many_arguments)]
fn check_point_sn_mut(ix: i64, iy: i64, ixp: i64, iyp: i64, area: &mut i64, ha: &[f64], seg: &mut [f64], mask: &mut [f64],
                      sn: &[f64], nx: usize, ny: usize, nr: i64, max_dist: f64, min_sn: f64, min_flux: f64, frac_peak: f64) -> i64 {
    let dist = (((ix - ixp) * (ix - ixp) + (iy - iyp) * (iy - iyp)) as f64).sqrt();
    if ix > 0 && ix < nx as i64 && iy > 0 && iy < ny as i64 {
        let k = iy as usize * nx + ix as usize;
        let h = ha[k];
        let peak = ha[iyp as usize * nx + ixp as usize];
        let s = sn[k];
        if s < min_sn {
            mask[k] = 0.0;
            seg[k] = 0.0;
        } else if dist < max_dist && h > min_flux && s > min_sn && h > frac_peak * peak && seg[k] == 0.0 {
            seg[k] = nr as f64;
            *area += 1;
            mask[k] = 0.0;
            return 1;
        }
    }
    0
}

/// In-place `proceed_loop_SN`; returns (area, is_point). Maps are float64 C-ordered (ny, nx).
#[allow(clippy::too_many_arguments)]
pub fn proceed_loop_sn_mut(ixp: i64, iyp: i64, area: i64, is_point: i64, tmp_ha: &[f64], ha: &[f64], seg: &mut [f64],
                           mask: &mut [f64], sn: &[f64], nx: usize, nr: i64, flux_limit_peak: f64, max_dist: f64,
                           min_sn: f64, min_flux: f64, frac_peak: f64) -> (i64, i64) {
    let ny = ha.len() / nx;
    let (nxi, nyi) = (nx as i64, ny as i64);
    let (mut area, mut is_point) = (area, is_point);
    let (mut delta, mut sig) = (2i64, 0);
    let (mut ix, mut iy, mut ixp_, mut iyp_) = (ixp, iyp, ixp, iyp);
    let k0 = iyp as usize * nx + ixp as usize;
    seg[k0] = nr as f64;
    mask[k0] = 0.0;
    macro_rules! step {
        () => {
            is_point = check_point_sn_mut(ix, iy, ixp, iyp, &mut area, ha, seg, mask, sn, nx, ny, nr, max_dist, min_sn, min_flux, frac_peak)
        };
    }
    loop {
        if sig == 0 {
            for y in iyp_ + 1..iyp_ + delta { iy = y; step!(); }
            for x in ixp_ + 1..ixp_ + delta { ix = x; step!(); }
            sig = 1;
        } else {
            for y in (iyp_ - delta + 1..iyp_).rev() { iy = y; step!(); }
            for x in (ixp_ - delta + 1..ixp_).rev() { ix = x; step!(); }
            sig = 0;
        }
        delta += 1;
        ixp_ = ix;
        iyp_ = iy;
        let dist = (((ix - ixp) * (ix - ixp) + (iy - iyp) * (iy - iyp)) as f64).sqrt();
        let ha_now = if ix > 0 && ix < nxi && iy > 0 && iy < nyi { tmp_ha[iy as usize * nx + ix as usize] } else { 0.0 };
        if dist > 1.5 * max_dist || ha_now > 10.0 * flux_limit_peak {
            break;
        }
    }
    (area, is_point)
}

/// `proceed_loop_SN(...)` by value: returns (area, is_point, seg, mask). `Ha_peaks` only feeds unused values.
#[allow(clippy::too_many_arguments)]
pub fn proceed_loop_sn(ixp: i64, iyp: i64, area: i64, is_point: i64, tmp_ha: &[f64], ha: &[f64], seg: &[f64], mask: &[f64],
                       sn: &[f64], nx: usize, nr: i64, flux_limit_peak: f64, max_dist: f64, min_sn: f64, min_flux: f64,
                       frac_peak: f64) -> (i64, i64, Vec<f64>, Vec<f64>) {
    let (mut s, mut m) = (seg.to_vec(), mask.to_vec());
    let (a, p) = proceed_loop_sn_mut(ixp, iyp, area, is_point, tmp_ha, ha, &mut s, &mut m, sn, nx, nr, flux_limit_peak,
                                     max_dist, min_sn, min_flux, frac_peak);
    (a, p, s, m)
}

/// `cont_seg_all_SN(map, e_map, flux_limit_peak, target_SN, min_SN, frac_peak, min_flux)` for float64 (ny, nx)
/// maps. Returns (seg_map, mask_map, map, e_map), the last two with Python's in-place sanitising (non-finite map
/// -> -1e12, non-finite error -> 1e20). The diagnostic prints (pdl_stats lines, peak trace) are omitted; they have
/// no side effects. Pinned behaviours:
/// - `nearest` scans regions 0..NR-1, including the unset peak 0 at (0, 0);
/// - the `Ha_max_dist**2` scalar power is C pow;
/// - check_near's result is unused.
#[allow(clippy::too_many_arguments)]
pub fn cont_seg_all_sn(map: &[f64], e_map: &[f64], nx: usize, flux_limit_peak: f64, target_sn: f64, min_sn: f64,
                       frac_peak: f64, min_flux: f64) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), PyError> {
    extern "C" { fn pow(x: f64, y: f64) -> f64; }
    let ny = map.len() / nx;
    let map: Vec<f64> = map.iter().map(|&v| if v.is_finite() { v } else { -1e12 }).collect();
    let e_map: Vec<f64> = e_map.iter().map(|&v| if v.is_finite() { v } else { 1e20 }).collect();
    let sn: Vec<f64> = map.iter().zip(&e_map).map(|(a, b)| a / b).collect();
    let max_dist_map: Vec<f64> = sn.iter().map(|s| { let d = target_sn / s; if d.is_finite() { d } else { 0.0 } }).collect();
    let mut seg = vec![0.0f64; map.len()];
    let mut mask = vec![1.0f64; map.len()];
    let r_max_abs = 0.15 * (((nx * nx + ny * ny) as f64).sqrt());
    let mut ix_peaks = vec![0.0f64; nx * ny];
    let mut iy_peaks = vec![0.0f64; nx * ny];
    let mut tmp = map.clone();
    let mut is_point = 0i64;
    let mut nr: i64 = 1;
    loop {
        let mut lower = flux_limit_peak;
        let (mut ixp, mut iyp) = (-1i64, -1i64);
        for ix in 0..nx as i64 {
            for iy in 0..ny as i64 {
                let h = tmp[iy as usize * nx + ix as usize];
                if h > lower {
                    let is_max = check_max(ix, iy, ixp, iyp, &map, &seg, nx, ny, frac_peak)?;
                    if h < 1e30 && h > lower && is_max == 1 {
                        lower = h;
                        ixp = ix;
                        iyp = iy;
                    }
                }
            }
        }
        let slot = nr as usize;
        if slot >= ix_peaks.len() {
            return Err(PyError::Index);
        }
        ix_peaks[slot] = ixp as f64;
        iy_peaks[slot] = iyp as f64;
        if ixp == -1 && iyp == -1 {
            break;
        }
        let ha_max_dist = max_dist_map[iyp as usize * nx + ixp as usize];
        let m = 15.0;
        let pi_r_sqr = std::f64::consts::PI * unsafe { pow(ha_max_dist, std::hint::black_box(2.0)) };
        let a = m * pi_r_sqr;
        let b = m + pi_r_sqr - 1.0;
        let area_factor = (a / b).sqrt();
        let mut max_dist = (ha_max_dist * area_factor / std::f64::consts::PI.sqrt()).ceil();
        if max_dist < 1.0 {
            max_dist = 1.0;
        }
        if max_dist > r_max_abs {
            max_dist = r_max_abs.trunc();
        }
        let (_area, p) = proceed_loop_sn_mut(ixp, iyp, 1, is_point, &tmp, &map, &mut seg, &mut mask, &sn, nx, nr,
                                             flux_limit_peak, max_dist, min_sn, min_flux, frac_peak);
        is_point = p;
        for (t, mk) in tmp.iter_mut().zip(&mask) {
            *t *= *mk;
        }
        nr += 1;
    }
    for ix in 0..nx {
        for iy in 0..ny {
            let k = iy * nx + ix;
            let h = map[k];
            if h >= min_flux {
                mask[k] = 0.0;
            }
            if seg[k] == 0.0 && h != -1e12 {
                let mut min_dist = 1e12;
                for ii in 0..nr as usize {
                    let (dx, dy) = (ix_peaks[ii] - ix as f64, iy_peaks[ii] - iy as f64);
                    let dist = (unsafe { pow(dx, std::hint::black_box(2.0)) } + unsafe { pow(dy, std::hint::black_box(2.0)) }).sqrt();
                    if dist < min_dist {
                        min_dist = dist;
                        seg[k] = ii as f64;
                    }
                }
            }
            if h == 0.0 || h < 0.0 {
                seg[k] = 0.0;
            }
        }
    }
    Ok((seg, mask, map, e_map))
}

/// Core of `cont_seg_all` after reading the signal map: returns (seg_map, mask_map) in the map dtype T.
/// The map is sanitised in place in Python (non-finite -> -1e12). NumPy 2 (NEP 50) semantics for Python-float
/// parameters: comparisons and products with a float32 map cast the Python float to float32 (`T::from_f64`).
/// The pdl_stats diagnostic prints and the peak trace are omitted (no side effects). check_near's result is
/// unused, and nearest scans regions 0..NR-1, including the unset peak 0 at (0, 0).
pub fn cont_seg_all_core<T: Real>(ha_in: &[T], nx: usize, flux_limit_peak: f64, max_dist_peak: f64, frac_peak: f64,
                                  min_flux: f64) -> Result<(Vec<T>, Vec<T>), PyError> {
    extern "C" { fn pow(x: f64, y: f64) -> f64; }
    let ny = ha_in.len() / nx;
    let (nxi, nyi) = (nx as i64, ny as i64);
    let sentinel = T::from_f64(-1e12);
    let ha: Vec<T> = ha_in.iter().map(|&v| { let f = v.to_f64(); if f.is_finite() { v } else { sentinel } }).collect();
    let mut seg = vec![T::ZERO; ha.len()];
    let mut mask = vec![T::from_f64(1.0); ha.len()];
    let mut ix_peaks = vec![0.0f64; nx * ny];
    let mut iy_peaks = vec![0.0f64; nx * ny];
    let mut tmp = ha.clone();
    let (min_flux_t, upper, fp_t) = (T::from_f64(min_flux), T::from_f64(1e30), T::from_f64(frac_peak));
    let stop_t = T::from_f64(10.0 * flux_limit_peak);
    let mut nr: i64 = 1;
    loop {
        let mut lower = T::from_f64(flux_limit_peak);
        let (mut ixp, mut iyp) = (-1i64, -1i64);
        for ix in 0..nxi {
            for iy in 0..nyi {
                let h = tmp[iy as usize * nx + ix as usize];
                if h > lower {
                    let is_max = check_max(ix, iy, ixp, iyp, &ha, &seg, nx, ny, frac_peak)?;
                    if h < upper && h > lower && is_max == 1 {
                        lower = h;
                        ixp = ix;
                        iyp = iy;
                    }
                }
            }
        }
        let slot = nr as usize;
        if slot >= ix_peaks.len() {
            return Err(PyError::Index);
        }
        ix_peaks[slot] = ixp as f64;
        iy_peaks[slot] = iyp as f64;
        if ixp == -1 && iyp == -1 {
            break;
        }
        // proceed_loop (in place)
        let peak = ha[iyp as usize * nx + ixp as usize];
        let k0 = iyp as usize * nx + ixp as usize;
        seg[k0] = T::from_f64(nr as f64);
        mask[k0] = T::ZERO;
        let (mut delta, mut sig) = (2i64, 0);
        let (mut ix, mut iy, mut ixp_, mut iyp_) = (ixp, iyp, ixp, iyp);
        let mut point = |ix: i64, iy: i64, seg: &mut Vec<T>, mask: &mut Vec<T>| {
            let dist = (((ix - ixp) * (ix - ixp) + (iy - iyp) * (iy - iyp)) as f64).sqrt();
            if ix > 0 && ix < nxi && iy > 0 && iy < nyi {
                let k = iy as usize * nx + ix as usize;
                let v = ha[k];
                if dist < max_dist_peak && v > min_flux_t && v > fp_t * peak && seg[k] == T::ZERO {
                    seg[k] = T::from_f64(nr as f64);
                    mask[k] = T::ZERO;
                }
            }
        };
        loop {
            if sig == 0 {
                for y in iyp_ + 1..iyp_ + delta { iy = y; point(ix, iy, &mut seg, &mut mask); }
                for x in ixp_ + 1..ixp_ + delta { ix = x; point(ix, iy, &mut seg, &mut mask); }
                sig = 1;
            } else {
                for y in (iyp_ - delta + 1..iyp_).rev() { iy = y; point(ix, iy, &mut seg, &mut mask); }
                for x in (ixp_ - delta + 1..ixp_).rev() { ix = x; point(ix, iy, &mut seg, &mut mask); }
                sig = 0;
            }
            delta += 1;
            ixp_ = ix;
            iyp_ = iy;
            let dist = (((ix - ixp) * (ix - ixp) + (iy - iyp) * (iy - iyp)) as f64).sqrt();
            let stop_now = if ix > 0 && ix < nxi && iy > 0 && iy < nyi {
                tmp[iy as usize * nx + ix as usize] > stop_t
            } else {
                0.0 > 10.0 * flux_limit_peak
            };
            if dist > 1.5 * max_dist_peak || stop_now {
                break;
            }
        }
        for (t, mk) in tmp.iter_mut().zip(&mask) {
            *t = *t * *mk;
        }
        nr += 1;
    }
    for ix in 0..nx {
        for iy in 0..ny {
            let k = iy * nx + ix;
            let h = ha[k];
            if h >= min_flux_t {
                mask[k] = T::ZERO;
            }
            if seg[k] == T::ZERO && h != sentinel {
                let mut min_dist = 1e12;
                for ii in 0..nr as usize {
                    let (dx, dy) = (ix_peaks[ii] - ix as f64, iy_peaks[ii] - iy as f64);
                    let dist = (unsafe { pow(dx, std::hint::black_box(2.0)) } + unsafe { pow(dy, std::hint::black_box(2.0)) }).sqrt();
                    if dist < min_dist {
                        min_dist = dist;
                        seg[k] = T::from_f64(ii as f64);
                    }
                }
            }
        }
    }
    Ok((seg, mask))
}

/// `cont_seg_all(signal_fits, flux_limit_peak, max_dist_peak, frac_peak, min_flux, segmentation_fits,
/// diffuse_mask_fits)`: reads the primary image (float32 or float64), segments it, and writes both maps with
/// `array_to_fits(..., overwrite=True)`. `now` is the `time.time()` stamp written as UNIXTIME.
#[allow(clippy::too_many_arguments)]
pub fn cont_seg_all(signal_fits: &std::path::Path, flux_limit_peak: f64, max_dist_peak: f64, frac_peak: f64, min_flux: f64,
                    segmentation_fits: &std::path::Path, diffuse_mask_fits: &std::path::Path, version: &str, now: f64)
                    -> Result<(), String> {
    use crate::pyfits::{array_to_fits, get_data_from_fits, HeaderArg, Image, Pixels};
    let (img, _h, _) = get_data_from_fits(signal_fits, 0).map_err(|e| format!("{e:?}"))?;
    let img = img.ok_or("no primary data")?;
    if img.shape.len() != 2 {
        return Err("ValueError: too many values to unpack (expected 2)".into());
    }
    let nx = img.shape[1];
    let (seg, mask) = match &img.pixels {
        Pixels::F32(v) => { let (s, m) = cont_seg_all_core(v, nx, flux_limit_peak, max_dist_peak, frac_peak, min_flux).map_err(|e| format!("{e:?}"))?; (Pixels::F32(s), Pixels::F32(m)) }
        Pixels::F64(v) => { let (s, m) = cont_seg_all_core(v, nx, flux_limit_peak, max_dist_peak, frac_peak, min_flux).map_err(|e| format!("{e:?}"))?; (Pixels::F64(s), Pixels::F64(m)) }
        _ => return Err("integer signal maps are outside the replicated domain".into()),
    };
    for (path, pixels) in [(segmentation_fits, seg), (diffuse_mask_fits, mask)] {
        let im = Image { shape: img.shape.clone(), pixels };
        array_to_fits(path, &im, false, HeaderArg::None, true, false, version, now).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}
