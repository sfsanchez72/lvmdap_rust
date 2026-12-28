//! `pyFIT3D/common/tools.py`: `radial_profile`, `radial_sum_cube_e` and `get_slice`.
use crate::local_candidates::get_image_distance::get_image_distance;
use crate::npcompat::{np_median, np_sum};
use crate::pyfit3d_stats::py_int;
use crate::redshift::np_scalar_pow;

/// NumPy `LT` for float sorting (NaN sorts last).
fn lt(a: f64, b: f64) -> bool { a < b || (b.is_nan() && !a.is_nan()) }

/// `np.digitize(x, bins)` (right=False) for monotonic bins without NaN.
pub fn digitize(x: &[f64], bins: &[f64]) -> Result<Vec<usize>, String> {
    if bins.iter().any(|b| b.is_nan()) { return Err("Unsupported: NaN in bins".into()); }
    let inc = bins.windows(2).all(|w| w[1] >= w[0]);
    let dec = bins.windows(2).all(|w| w[1] <= w[0]);
    if !inc && !dec { return Err("ValueError: bins must be monotonically increasing or decreasing".into()); }
    Ok(x.iter().map(|&v| {
        if inc { bins.partition_point(|&a| !lt(v, a)) }
        else { let rev: Vec<f64> = bins.iter().rev().copied().collect(); bins.len() - rev.partition_point(|&a| lt(a, v)) }
    }).collect())
}

fn mean(x: &[f64]) -> f64 { np_sum(x) / x.len() as f64 }
fn var(x: &[f64]) -> f64 {
    let m = mean(x);
    let d: Vec<f64> = x.iter().map(|&v| { let t = v - m; t * t }).collect();
    np_sum(&d) / x.len() as f64
}

/// `radial_profile(prop, bin_r, x0, y0, pa, ba, rad_scale, mask, mode, return_npts=True)` for a plain (not
/// masked) array `prop` of shape (nlead, ny, nx) (nlead = 1 for a 2-D map). Returns (profile (nlead, nbins), npts).
/// When no pixel is selected Python returns `np.empty` memory; here those arrays are NaN.
#[allow(clippy::too_many_arguments)]
pub fn radial_profile(prop: &[f64], nlead: usize, ny: usize, nx: usize, bin_r: &[f64], x0: f64, y0: f64, pa: f64, ba: f64,
                      rad_scale: f64, mask: Option<&[bool]>, mode: &str) -> Result<(Vec<f64>, Vec<f64>), String> {
    if bin_r.is_empty() { return Err("ValueError: negative dimensions are not allowed".into()); }
    let nbins = bin_r.len() - 1;
    let r: Vec<f64> = get_image_distance(ny, nx, x0, y0, pa, ba).into_iter().map(|d| d / rad_scale).collect();
    let mask: Vec<bool> = mask.map_or_else(|| vec![true; ny * nx], |m| m.to_vec());
    let func: fn(&[f64]) -> f64 = match mode {
        "mean" => mean, "median" => np_median::<f64>, "sum" => np_sum::<f64>, "var" => var, "std" => |x| var(x).sqrt(),
        _ => return Err(format!("ValueError: Invalid mode: {mode}")),
    };
    let mut profile = vec![f64::NAN; nlead * nbins];
    let mut npts = vec![f64::NAN; nbins];
    if mask.iter().any(|&m| m) {
        let pix: Vec<usize> = (0..ny * nx).filter(|&p| mask[p]).collect();
        let dist: Vec<f64> = pix.iter().map(|&p| r[p]).collect();
        let idx = digitize(&dist, bin_r)?;
        for i in 0..nbins {
            let sel: Vec<usize> = (0..pix.len()).filter(|&k| idx[k] == i + 1).collect();
            if sel.is_empty() { continue; }
            for l in 0..nlead {
                let x: Vec<f64> = sel.iter().map(|&k| prop[l * ny * nx + pix[k]]).collect();
                profile[l * nbins + i] = func(&x);
            }
            npts[i] = sel.len() as f64;
        }
    }
    Ok((profile, npts))
}

/// Python slice bounds `[a:b]` (step 1) for a sequence of length n.
fn py_slice(a: i64, b: i64, n: usize) -> (usize, usize) {
    let n = n as i64;
    let norm = |v: i64| if v < 0 { (v + n).max(0) } else { v.min(n) };
    let (s, e) = (norm(a), norm(b));
    (s as usize, e.max(s) as usize)
}

/// `radial_sum_cube_e(cube__wyx, delta_R, x0, y0, input_mask, input_error)` (plot=False) for float64 cubes.
/// Like Python, `cube` is multiplied in place by `1 - input_mask`. Spaxel radii are indexed by scan order while
/// spectra use the y-flipped index, as in the reference. Returns (output, e_output, mask_output), each (nr, nw).
pub fn radial_sum_cube_e(cube: &mut [f64], nw: usize, ny: usize, nx: usize, delta_r: f64, x0: f64, y0: f64, input_mask: Option<&[f64]>,
                         input_error: Option<&[f64]>) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let y0 = ny as f64 - y0;
    let plane = ny * nx;
    let mut maskc = vec![1.0; cube.len()];
    if let Some(m) = input_mask { for (a, b) in maskc.iter_mut().zip(m) { *a -= b; } }
    let zeros = vec![0.0; cube.len()];
    let ecube: &[f64] = input_error.unwrap_or(&zeros);
    for (c, m) in cube.iter_mut().zip(&maskc) { *c *= m; }
    let nw_med = py_int(nw as f64 / 2.0)?;
    let (s, e) = py_slice(nw_med - 50, nw_med + 50 + 1, nw);
    let k = (e - s) as f64;
    let mut weight = vec![0.0; plane];
    for p in 0..plane {
        let (mut a, mut b) = (0.0, 0.0);
        for w in s..e { a += cube[w * plane + p]; b += maskc[w * plane + p]; }
        weight[p] = (a / k) / (b / k);
    }
    let ns = plane;
    let mut cube_sw = vec![0.0; ns * nw];
    let mut e_sw = vec![0.0; ns * nw];
    let mut mask_sw = vec![0.0; ns * nw];
    let mut weight_s = vec![0.0; ns];
    let mut r_s = vec![0.0; ns];
    let mut rmax: Option<f64> = None; // None: still the Python int 0
    let mut n = 0;
    for iy in 0..ny {
        for ix in 0..nx {
            let i_s = ix + (ny - 1 - iy) * nx;
            for w in 0..nw {
                cube_sw[i_s * nw + w] = cube[w * plane + iy * nx + ix];
                e_sw[i_s * nw + w] = ecube[w * plane + iy * nx + ix];
                mask_sw[i_s * nw + w] = maskc[w * plane + iy * nx + ix];
            }
            weight_s[i_s] = weight[iy * nx + ix];
            r_s[n] = (np_scalar_pow(ix as f64 - x0, 2.0) + np_scalar_pow(iy as f64 - y0, 2.0)).sqrt();
            if r_s[n] > rmax.unwrap_or(0.0) { rmax = Some(r_s[n]); }
            n += 1;
        }
    }
    let nr = match rmax {
        None if delta_r == 0.0 => return Err("ZeroDivisionError: division by zero".into()),
        None => py_int(0.0 / delta_r)? + 1,
        Some(r) => py_int(r / delta_r)? + 1,
    };
    if nr < 0 { return Err("ValueError: negative dimensions are not allowed".into()); }
    let nr = nr as usize;
    let nw1 = py_int(0.25 * nw as f64)?;
    let nw2 = py_int(0.6 * nw as f64)?;
    let (a, b) = py_slice(nw1, nw2 + 1, nw);
    let flux_s: Vec<f64> = (0..ns).map(|i| {
        let row: Vec<f64> = cube_sw[i * nw + a..i * nw + b].iter().map(|&v| if v.is_nan() { 0.0 } else { v }).collect();
        let f = np_sum(&row);
        if f.is_nan() { 0.0 } else { f }
    }).collect();
    let mut out = vec![0.0; nr * nw];
    let mut e_out = vec![0.0; nr * nw];
    let mut m_out = vec![0.0; nr * nw];
    for ir in 0..nr {
        let rmax = delta_r * (ir + 1) as f64;
        let mut nsum = 0.0;
        for i_s in 0..ns {
            if r_s[i_s] < rmax && flux_s[i_s] > 0.0 {
                for w in 0..nw {
                    out[ir * nw + w] += cube_sw[i_s * nw + w];
                    e_out[ir * nw + w] += e_sw[i_s * nw + w];
                    m_out[ir * nw + w] += mask_sw[i_s * nw + w] * weight_s[i_s];
                }
                nsum += weight_s[i_s];
            }
        }
        if nsum > 0.0 {
            for w in 0..nw {
                let j = ir * nw + w;
                out[j] = nsum * (out[j] / m_out[j]);
                e_out[j] = nsum.abs().sqrt() * (e_out[j] / m_out[j]);
                m_out[j] /= nsum;
            }
        }
    }
    Ok((out, e_out, m_out))
}

/// `get_slice(data__wyx, wave__w, prefix, config_file)`: under the pinned NumPy 2.x the `np.int` in its dtype
/// raises before the file is read, so every call fails with this AttributeError.
pub fn get_slice() -> Result<(), String> {
    Err("AttributeError: module 'numpy' has no attribute 'int'.\n`np.int` was a deprecated alias for the builtin `int`. To avoid this error in existing code, use `int` by itself. Doing this will not modify any behavior and is safe. When replacing `np.int`, you may wish to use e.g. `np.int64` or `np.int32` to specify the precision. If you wish to review your current use, check the release note link for additional information.\nThe aliases was originally deprecated in NumPy 1.20; for more details and guidance see the original release note at:\n    https://numpy.org/devdocs/release/1.20.0-notes.html#deprecations".into())
}
