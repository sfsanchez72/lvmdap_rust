//! LVM-DAP 2.1.6 stellar-field interpolation used by `lvm-dap-conf` to carry the bright-fibre stellar fits to every
//! fibre:
//! - `dap_tools.interp2d_scattered(X, Y, val, X_new, Y_new, method, smoothing)`: `nearest`
//!   (`NearestNDInterpolator`), `linear` (`LinearNDInterpolator`, NaN outside, then nearest), `spline`/`rbf`
//!   (`RBFInterpolator(kernel='thin_plate_spline', smoothing)`).
//! - `dap_core.interpolate_stellar_field`: local projection `((ra - ra0 + 180) % 360 - 180) * cos(deg2rad(median
//!   dec))`, duplicate positions merged by `np.unique(axis=0)` + `bincount` means, inverse-distance weights over the
//!   `k` nearest, the spline inside the Delaunay hull when there are at least `min_spline_points` positions of rank 2
//!   (ValueError/RuntimeError/LinAlgError/QhullError fall back to IDW), exact recovery at source positions.
//! - `dap_core.propagate_stellar_field_errors`: the same weights as an explicit matrix (IDW, then the RBF basis from
//!   an identity right-hand side inside the hull), `sqrt(max((w**2) @ var, 0))`, NaN where a non-negligible weight
//!   meets a missing error; the three-entry FIFO weight cache keyed by the valid-source pattern.
//! - `dap_core.interpolate_rsp_coeffs`: the RSP and COEFFS tables for every target fibre (CCF columns NaN, `e_X`
//!   columns propagated, coefficients rounded with `np.around(decimals)`).
//! Unused nested helpers of `interpolate_rsp_coeffs` (`interpolate_many`, `interpolate_only_good`) are never called
//! by the reference and are not reproduced.

use crate::dap_models::{Tab, TabCol};
use crate::npcompat::{np_median, np_sum};
use crate::rbf_interp::{matrix_rank, matvec, Rbf, RbfError, Smoothing};

fn rbf_err(e: RbfError) -> String {
    match e {
        RbfError::Value(m) => format!("ValueError: {m}"),
        RbfError::LinAlg(m) => format!("LinAlgError: {m}"),
        RbfError::Unsupported(m) => format!("Unsupported: {m}"),
    }
}

/// The exceptions `interpolate_stellar_field` / `propagate_stellar_field_errors` catch.
fn caught(e: &str) -> bool {
    ["ValueError", "RuntimeError", "LinAlgError", "QhullError"].iter().any(|p| e.starts_with(p))
}

/// NumPy `np.remainder` for float64.
fn np_rem(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 { if (b < 0.0) != (m < 0.0) { m + b } else { m } } else { 0.0f64.copysign(b) }
}

/// `x ** power` for a float64 array and a Python-float exponent (NumPy `fast_scalar_power`).
fn fast_pow(x: f64, p: f64) -> f64 {
    if p == 2.0 { x * x } else if p == 1.0 { x } else if p == 0.5 { x.sqrt() } else if p == -1.0 { 1.0 / x }
    else if p == 0.0 { 1.0 } else { x.powf(p) }
}

/// `np.unique(xy, axis=0, return_inverse=True)` for finite rows: sorted distinct rows and the inverse indices.
fn unique_rows(xy: &[[f64; 2]]) -> (Vec<[f64; 2]>, Vec<usize>) {
    let mut order: Vec<usize> = (0..xy.len()).collect();
    order.sort_by(|&a, &b| xy[a][0].partial_cmp(&xy[b][0]).unwrap().then(xy[a][1].partial_cmp(&xy[b][1]).unwrap()));
    let mut uniq: Vec<[f64; 2]> = Vec::new();
    let mut inv = vec![0usize; xy.len()];
    for &i in &order {
        let p = xy[i];
        if uniq.last().is_none_or(|q| q[0] != p[0] || q[1] != p[1]) { uniq.push(p); }
        inv[i] = uniq.len() - 1;
    }
    (uniq, inv)
}

/// `np.bincount(inv, weights=w)` (sequential sums in input order) for `n` bins.
fn bincount(inv: &[usize], w: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (&i, &v) in inv.iter().zip(w) { out[i] += v; }
    out
}

/// `matrix_rank(xy - xy.mean(axis=0)) == 2` (column means summed pairwise as NumPy's axis-0 mean of a C array).
fn rank_is_two(xy: &[[f64; 2]]) -> bool {
    let n = xy.len();
    let c0: Vec<f64> = xy.iter().map(|p| p[0]).collect();
    let c1: Vec<f64> = xy.iter().map(|p| p[1]).collect();
    let (m0, m1) = (mean_axis0(&c0), mean_axis0(&c1));
    let centred: Vec<f64> = xy.iter().flat_map(|p| [p[0] - m0, p[1] - m1]).collect();
    matrix_rank(&centred, n, 2) == 2
}

/// `a.mean(axis=0)` of one column of a C-ordered `(n, 2)` array: NumPy reduces axis 0 of a C array row by row
/// (sequential accumulation), then divides by `n`.
fn mean_axis0(col: &[f64]) -> f64 {
    let mut s = 0.0;
    for &v in col { s += v; }
    s / col.len() as f64
}

/// `dap_tools.interp2d_scattered(X, Y, val, X_new, Y_new, method, smoothing)` (1-D targets).
pub fn interp2d_scattered(x: &[f64], y: &[f64], val: &[f64], x_new: &[f64], y_new: &[f64], method: &str, smoothing: f64)
    -> Result<Vec<f64>, String> {
    if !(x.len() == y.len() && y.len() == val.len()) { return Err("ValueError: X, Y and val must have the same length".into()); }
    if x_new.len() != y_new.len() { return Err("ValueError: X_new and Y_new must have the same shape".into()); }
    let good: Vec<usize> = (0..x.len()).filter(|&i| x[i].is_finite() && y[i].is_finite() && val[i].is_finite()).collect();
    let points: Vec<f64> = good.iter().flat_map(|&i| [x[i], y[i]]).collect();
    let values: Vec<f64> = good.iter().map(|&i| val[i]).collect();
    let np = values.len();
    let new_points: Vec<f64> = x_new.iter().zip(y_new).flat_map(|(&a, &b)| [a, b]).collect();
    match method {
        "nearest" => crate::qhull::nearest_nd(&points, np, 2, &values, &new_points),
        "linear" => {
            let tri = crate::qhull::Delaunay::new(&points, np, 2)?;
            let mut result = crate::qhull::linear_nd(&tri, &values, &new_points, f64::NAN);
            let outside: Vec<usize> = (0..result.len()).filter(|&i| !result[i].is_finite()).collect();
            if !outside.is_empty() {
                let q: Vec<f64> = outside.iter().flat_map(|&i| [new_points[2 * i], new_points[2 * i + 1]]).collect();
                let near = crate::qhull::nearest_nd(&points, np, 2, &values, &q)?;
                for (&i, v) in outside.iter().zip(near) { result[i] = v; }
            }
            Ok(result)
        }
        "spline" | "rbf" => {
            let rbf = Rbf::new(&points, np, 2, &values, np, &Smoothing::Scalar(smoothing), "thin_plate_spline", None, None, None)
                .map_err(rbf_err)?;
            rbf.call(&new_points, x_new.len(), 2).map_err(rbf_err)
        }
        _ => Err("ValueError: method must be 'nearest', 'linear', 'spline', or 'rbf'".into()),
    }
}

/// `dap_tools.interp2d_scattered_linear(X, Y, val, X_new, Y_new, method)` (1-D inputs; the caller keeps the shapes):
/// anchors where X, Y and val are finite; `nearest`, or `linear` (NaN outside the hull, then nearest for every
/// non-finite result). Unlike `interp2d_scattered` there is no spline method.
pub fn interp2d_scattered_linear(x: &[f64], y: &[f64], val: &[f64], x_new: &[f64], y_new: &[f64], method: &str)
    -> Result<Vec<f64>, String> {
    if !(x.len() == y.len() && y.len() == val.len()) { return Err("ValueError: X, Y and val must have the same shape".into()); }
    if x_new.len() != y_new.len() { return Err("ValueError: X_new and Y_new must have the same shape".into()); }
    let good: Vec<usize> = (0..x.len()).filter(|&i| x[i].is_finite() && y[i].is_finite() && val[i].is_finite()).collect();
    let points: Vec<f64> = good.iter().flat_map(|&i| [x[i], y[i]]).collect();
    let values: Vec<f64> = good.iter().map(|&i| val[i]).collect();
    let new_points: Vec<f64> = x_new.iter().zip(y_new).flat_map(|(&a, &b)| [a, b]).collect();
    nearest_then_linear(&points, &values, 1, &new_points, method, "method must be 'linear' or 'nearest'")
}

/// `dap_tools.interp2d_scattered_array(X, Y, val, X_new, Y_new, method)` for `val` of shape `(N, m)` (row-major,
/// `m = 1` for a 1-D `val`): anchors where X and Y are finite (values may be NaN); the result has shape
/// `(len(X_new), m)`. A target row is `outside` when any of its values is not finite, and the whole row is then taken
/// from the nearest anchor. Values are float64 (NumPy keeps an integer dtype for `nearest`, with the same values).
pub fn interp2d_scattered_array(x: &[f64], y: &[f64], val: &[f64], m: usize, x_new: &[f64], y_new: &[f64], method: &str)
    -> Result<Vec<f64>, String> {
    if x.len() != y.len() { return Err("ValueError: X and Y must have the same length".into()); }
    if m == 0 || val.len() / m != x.len() || val.len() % m != 0 {
        return Err("ValueError: The first dimension of val must match len(X) and len(Y)".into());
    }
    if x_new.len() != y_new.len() { return Err("ValueError: X_new and Y_new must have the same shape".into()); }
    let good: Vec<usize> = (0..x.len()).filter(|&i| x[i].is_finite() && y[i].is_finite()).collect();
    let points: Vec<f64> = good.iter().flat_map(|&i| [x[i], y[i]]).collect();
    let values: Vec<f64> = good.iter().flat_map(|&i| val[i * m..(i + 1) * m].iter().copied()).collect();
    let new_points: Vec<f64> = x_new.iter().zip(y_new).flat_map(|(&a, &b)| [a, b]).collect();
    nearest_then_linear(&points, &values, m, &new_points, method, "method must be 'linear' or 'nearest'")
}

/// The shared body of the two variants: `NearestNDInterpolator` built first (cKDTree), then `nearest` everywhere, or
/// `LinearNDInterpolator(fill_value=nan)` (Delaunay; each of the `m` value columns with the same simplex and
/// barycentric weights, summed in vertex order as SciPy's `_do_evaluate`) with nearest rows where a row is not finite.
fn nearest_then_linear(points: &[f64], values: &[f64], m: usize, new_points: &[f64], method: &str, bad_method: &str)
    -> Result<Vec<f64>, String> {
    let np = points.len() / 2;
    let tree = crate::ckdtree::CKDTree::new(points.to_vec(), np, 2, 16, true, true)?;
    let nearest = |q: &[f64]| -> Result<Vec<f64>, String> {
        let (dist, idx) = tree.query(q, &[1], 0.0, f64::INFINITY)?;
        Ok(dist.iter().zip(&idx).flat_map(|(d, &i)| (0..m).map(move |k| if d.is_finite() { values[i * m + k] } else { f64::NAN }))
            .collect())
    };
    match method {
        "nearest" => nearest(new_points),
        "linear" => {
            let tri = crate::qhull::Delaunay::new(points, np, 2)?;
            let mut result: Vec<f64> = vec![0.0; new_points.len() / 2 * m];
            for k in 0..m {
                let col: Vec<f64> = (0..np).map(|i| values[i * m + k]).collect();
                for (r, v) in crate::qhull::linear_nd(&tri, &col, new_points, f64::NAN).into_iter().enumerate() { result[r * m + k] = v; }
            }
            let outside: Vec<usize> = (0..new_points.len() / 2).filter(|&r| result[r * m..(r + 1) * m].iter().any(|v| !v.is_finite())).collect();
            if !outside.is_empty() {
                let q: Vec<f64> = outside.iter().flat_map(|&r| [new_points[2 * r], new_points[2 * r + 1]]).collect();
                let near = nearest(&q)?;
                for (j, &r) in outside.iter().enumerate() { result[r * m..(r + 1) * m].copy_from_slice(&near[j * m..(j + 1) * m]); }
            }
            Ok(result)
        }
        _ => Err(format!("ValueError: {bad_method}")),
    }
}

/// The local projection shared by both routines.
struct Projection { ra0: f64, dec0: f64, cosine: f64 }

impl Projection {
    fn new(ra_valid: &[f64], dec_valid: &[f64]) -> Self {
        let dec0 = np_median(dec_valid);
        Projection { ra0: ra_valid[0], dec0, cosine: (dec0 * (std::f64::consts::PI / 180.0)).cos() }
    }
    fn project(&self, ra: f64, dec: f64) -> [f64; 2] {
        let dra = np_rem(ra - self.ra0 + 180.0, 360.0) - 180.0;
        [dra * self.cosine, dec - self.dec0]
    }
}

/// `cKDTree(src).query(dst, k=min(k, n))` reshaped to `(-1, n_near)`.
fn knn(src: &[[f64; 2]], dst: &[[f64; 2]], k: usize) -> Result<(Vec<f64>, Vec<usize>, usize), String> {
    let n_near = k.min(src.len());
    let tree = crate::ckdtree::CKDTree::new(src.iter().flatten().copied().collect(), src.len(), 2, 16, true, true)?;
    let ks: Vec<usize> = (1..=n_near).collect();
    let q: Vec<f64> = dst.iter().flatten().copied().collect();
    let (d, i) = tree.query(&q, &ks, 0.0, f64::INFINITY)?;
    Ok((d, i, n_near))
}

/// `Delaunay(xy).find_simplex(targets) >= 0`.
fn inside_hull(xy: &[[f64; 2]], targets: &[[f64; 2]]) -> Result<Vec<bool>, String> {
    let pts: Vec<f64> = xy.iter().flatten().copied().collect();
    let tri = crate::qhull::Delaunay::new(&pts, xy.len(), 2)?;
    let q: Vec<f64> = targets.iter().flatten().copied().collect();
    Ok(tri.find_simplex(&q).into_iter().map(|s| s >= 0).collect())
}

fn check_args(k: usize, power: f64) -> Result<(), String> {
    if k < 1 || power <= 0.0 || power.is_nan() { return Err("ValueError: k must be positive and power must be > 0".into()); }
    Ok(())
}

/// `dap_core.interpolate_stellar_field(ra_st, dec_st, values, ra_target, dec_target, min_spline_points, k, power,
/// method, smoothing, verbose)`. `values` is already `np.ma.asarray(values, float).filled(nan)`. The verbose message
/// is printed to stdout as the reference prints it.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_stellar_field(ra_st: &[f64], dec_st: &[f64], values: &[f64], ra_target: &[f64], dec_target: &[f64],
                                 min_spline_points: usize, k: usize, power: f64, method: &str, smoothing: f64, verbose: bool)
    -> Result<Vec<f64>, String> {
    if !(ra_st.len() == dec_st.len() && dec_st.len() == values.len()) {
        return Err("ValueError: Source coordinates and values must be 1D, equal-length".into());
    }
    if ra_target.len() != dec_target.len() { return Err("ValueError: Target RA and Dec must be 1D, equal-length".into()); }
    check_args(k, power)?;
    let mut result = vec![f64::NAN; ra_target.len()];
    let valid: Vec<usize> = (0..ra_st.len()).filter(|&i| ra_st[i].is_finite() && dec_st[i].is_finite() && values[i].is_finite()).collect();
    if valid.is_empty() { return Ok(result); }
    let pr = Projection::new(&valid.iter().map(|&i| ra_st[i]).collect::<Vec<_>>(), &valid.iter().map(|&i| dec_st[i]).collect::<Vec<_>>());
    let xy0: Vec<[f64; 2]> = valid.iter().map(|&i| pr.project(ra_st[i], dec_st[i])).collect();
    let z0: Vec<f64> = valid.iter().map(|&i| values[i]).collect();
    let (xy, inv) = unique_rows(&xy0);
    let n_source = xy.len();
    let sums = bincount(&inv, &z0, n_source);
    let counts = bincount(&inv, &vec![1.0; inv.len()], n_source);
    let z: Vec<f64> = sums.iter().zip(&counts).map(|(s, c)| s / c).collect();
    let vt: Vec<usize> = (0..ra_target.len()).filter(|&i| ra_target[i].is_finite() && dec_target[i].is_finite()).collect();
    if vt.is_empty() { return Ok(result); }
    let xt: Vec<[f64; 2]> = vt.iter().map(|&i| pr.project(ra_target[i], dec_target[i])).collect();
    let (dist, idx, nn) = knn(&xy, &xt, k)?;
    let mut interp = Vec::with_capacity(xt.len());
    let mut exact = Vec::with_capacity(xt.len());
    for r in 0..xt.len() {
        let w: Vec<f64> = (0..nn).map(|j| 1.0 / fast_pow(dist[r * nn + j].max(1e-12), power)).collect();
        let wz: Vec<f64> = (0..nn).map(|j| w[j] * z[idx[r * nn + j]]).collect();
        interp.push(np_sum(&wz) / np_sum(&w));
        exact.push(dist[r * nn] < 1e-10);
    }
    for r in 0..xt.len() { if exact[r] { interp[r] = z[idx[r * nn]]; } }
    if method == "spline" && n_source >= min_spline_points && rank_is_two(&xy) {
        let attempt = (|| -> Result<(), String> {
            let inside = inside_hull(&xy, &xt)?;
            let ii: Vec<usize> = (0..xt.len()).filter(|&r| inside[r]).collect();
            if !ii.is_empty() {
                let sx: Vec<f64> = xy.iter().map(|p| p[0]).collect();
                let sy: Vec<f64> = xy.iter().map(|p| p[1]).collect();
                let tx: Vec<f64> = ii.iter().map(|&r| xt[r][0]).collect();
                let ty: Vec<f64> = ii.iter().map(|&r| xt[r][1]).collect();
                let smooth = interp2d_scattered(&sx, &sy, &z, &tx, &ty, method, smoothing)?;
                if smooth.len() != ii.len() { return Err("ValueError: Unexpected spline output length".into()); }
                for (&r, v) in ii.iter().zip(smooth) { if v.is_finite() { interp[r] = v; } }
            }
            Ok(())
        })();
        if let Err(e) = attempt {
            if !caught(&e) { return Err(e); }
            if verbose { println!("# 2D spline unavailable; using IDW: {}", exc_text(&e)); }
        }
    }
    for r in 0..xt.len() { if exact[r] { interp[r] = z[idx[r * nn]]; } }
    for (&i, v) in vt.iter().zip(interp) { result[i] = v; }
    Ok(result)
}

/// `str(exc)`: the message without the exception class prefix.
fn exc_text(e: &str) -> &str { e.split_once(": ").map(|(_, m)| m).unwrap_or(e) }

/// The `weight_cache` dict of `propagate_stellar_field_errors`: insertion-ordered, at most three entries.
#[derive(Default, Debug, Clone)]
pub struct WeightCache { entries: Vec<(Vec<bool>, Vec<f64>)> }

/// `dap_core.propagate_stellar_field_errors(ra_st, dec_st, values, errors, ra_target, dec_target,
/// min_spline_points, k, power, method, smoothing, verbose, weight_cache)`. `values` and `errors` are already
/// `np.ma.asarray(.., float).filled(nan)`.
#[allow(clippy::too_many_arguments)]
pub fn propagate_stellar_field_errors(ra_st: &[f64], dec_st: &[f64], values: &[f64], errors: &[f64], ra_target: &[f64],
                                      dec_target: &[f64], min_spline_points: usize, k: usize, power: f64, method: &str,
                                      smoothing: f64, verbose: bool, weight_cache: Option<&mut WeightCache>)
    -> Result<Vec<f64>, String> {
    let n = ra_st.len();
    if !(dec_st.len() == n && values.len() == n && errors.len() == n) {
        return Err("ValueError: Source arrays must be aligned one-dimensional arrays".into());
    }
    if ra_target.len() != dec_target.len() {
        return Err("ValueError: Target coordinates must be aligned one-dimensional arrays".into());
    }
    check_args(k, power)?;
    let mut result = vec![f64::NAN; ra_target.len()];
    let valid: Vec<bool> = (0..n).map(|i| ra_st[i].is_finite() && dec_st[i].is_finite() && values[i].is_finite()).collect();
    let tvalid: Vec<bool> = (0..ra_target.len()).map(|i| ra_target[i].is_finite() && dec_target[i].is_finite()).collect();
    if !valid.iter().any(|&v| v) || !tvalid.iter().any(|&v| v) { return Ok(result); }
    let vi: Vec<usize> = (0..n).filter(|&i| valid[i]).collect();
    let pr = Projection::new(&vi.iter().map(|&i| ra_st[i]).collect::<Vec<_>>(), &vi.iter().map(|&i| dec_st[i]).collect::<Vec<_>>());
    let sxy: Vec<[f64; 2]> = vi.iter().map(|&i| pr.project(ra_st[i], dec_st[i])).collect();
    let serr: Vec<f64> = vi.iter().map(|&i| errors[i]).collect();
    let (uxy, inv) = unique_rows(&sxy);
    let nu = uxy.len();
    let counts = bincount(&inv, &vec![1.0; inv.len()], nu);
    let var_w: Vec<f64> = serr.iter().map(|&e| if e.is_finite() && e > 0.0 { e * e } else { 0.0 }).collect();
    let uvar: Vec<f64> = bincount(&inv, &var_w, nu).iter().zip(&counts).map(|(s, c)| s / (c * c)).collect();
    let miss_w: Vec<f64> = serr.iter().map(|&e| if !e.is_finite() || e <= 0.0 { 1.0 } else { 0.0 }).collect();
    let missing: Vec<bool> = bincount(&inv, &miss_w, nu).iter().map(|&c| c > 0.0).collect();

    let ti: Vec<usize> = (0..ra_target.len()).filter(|&i| tvalid[i]).collect();
    let cached = weight_cache.as_ref().and_then(|c| c.entries.iter().find(|(key, _)| *key == valid).map(|(_, w)| w.clone()));
    let weights = match cached {
        Some(w) => w,
        None => {
            let txy: Vec<[f64; 2]> = ti.iter().map(|&i| pr.project(ra_target[i], dec_target[i])).collect();
            let nt = txy.len();
            let (dist, idx, nn) = knn(&uxy, &txy, k)?;
            let mut w = vec![0.0; nt * nu];
            let mut exact = vec![false; nt];
            for r in 0..nt {
                let idw: Vec<f64> = (0..nn).map(|j| 1.0 / fast_pow(dist[r * nn + j].max(1e-12), power)).collect();
                let s = np_sum(&idw);
                for j in 0..nn { w[r * nu + idx[r * nn + j]] = idw[j] / s; }
                exact[r] = dist[r * nn] < 1e-10;
            }
            let set_exact = |w: &mut Vec<f64>| for r in 0..nt {
                if exact[r] { for c in 0..nu { w[r * nu + c] = 0.0; } w[r * nu + idx[r * nn]] = 1.0; }
            };
            set_exact(&mut w);
            if method == "spline" && nu >= min_spline_points && rank_is_two(&uxy) {
                let attempt = (|| -> Result<(), String> {
                    let inside = inside_hull(&uxy, &txy)?;
                    let ii: Vec<usize> = (0..nt).filter(|&r| inside[r]).collect();
                    if !ii.is_empty() {
                        let pts: Vec<f64> = uxy.iter().flatten().copied().collect();
                        let mut eye = vec![0.0; nu * nu];
                        for c in 0..nu { eye[c * nu + c] = 1.0; }
                        let basis = Rbf::new(&pts, nu, 2, &eye, nu, &Smoothing::Scalar(smoothing), "thin_plate_spline", None, None, None)
                            .map_err(rbf_err)?;
                        let q: Vec<f64> = ii.iter().flat_map(|&r| txy[r]).collect();
                        let fitted = basis.call(&q, ii.len(), 2).map_err(rbf_err)?;
                        for (a, &r) in ii.iter().enumerate() {
                            let row = &fitted[a * nu..(a + 1) * nu];
                            if row.iter().all(|v| v.is_finite()) { w[r * nu..(r + 1) * nu].copy_from_slice(row); }
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = attempt {
                    if !caught(&e) { return Err(e); }
                    if verbose { println!("# RSP uncertainty RBF unavailable; IDW used: {}", exc_text(&e)); }
                }
            }
            set_exact(&mut w);
            if let Some(c) = weight_cache {
                if c.entries.len() >= 3 { c.entries.remove(0); }
                c.entries.push((valid.clone(), w.clone()));
            }
            w
        }
    };
    let nt = ti.len();
    let required: Vec<bool> = (0..nt).map(|r| (0..nu).any(|c| weights[r * nu + c].abs() > 1e-12 && missing[c])).collect();
    let w2: Vec<f64> = weights.iter().map(|w| w * w).collect();
    let prod = matvec(&w2, nt, nu, &uvar);
    for (r, &i) in ti.iter().enumerate() {
        result[i] = if required[r] { f64::NAN } else { prod[r].max(0.0).sqrt() };
    }
    Ok(result)
}

/// `np.around(x, decimals)` for float64 and `decimals >= 0`: `rint(x * 10**d) / 10**d`.
fn np_around(x: f64, decimals: i32) -> f64 {
    let f = 10f64.powi(decimals);
    (x * f).round_ties_even() / f
}

fn float_col(t: &Tab, name: &str) -> Result<Vec<f64>, String> {
    let c = t.col(name).ok_or_else(|| format!("KeyError: '{name}'"))?;
    c.as_float().ok_or_else(|| format!("Unsupported: non-numeric column {name}"))
}

fn int_col(t: &Tab, name: &str) -> Result<Vec<i64>, String> {
    match t.col(name).ok_or_else(|| format!("KeyError: '{name}'"))? {
        TabCol::Int(v, _) => Ok(v.clone()),
        TabCol::Num(v, _) => Ok(v.iter().map(|&x| x as i64).collect()),
        _ => Err(format!("Unsupported: non-integer column {name}")),
    }
}

/// `np.repeat(col, n)` for a table column.
fn repeat_col(c: &TabCol, n: usize) -> TabCol {
    let rep_mask = |m: &Option<Vec<bool>>| m.as_ref().map(|m| m.iter().flat_map(|&b| std::iter::repeat_n(b, n)).collect());
    match c {
        TabCol::Int(v, m) => TabCol::Int(v.iter().flat_map(|&x| std::iter::repeat_n(x, n)).collect(), rep_mask(m)),
        TabCol::Num(v, m) => TabCol::Num(v.iter().flat_map(|&x| std::iter::repeat_n(x, n)).collect(), rep_mask(m)),
        TabCol::Text(v) => TabCol::Text(v.iter().flat_map(|x| std::iter::repeat_n(x.clone(), n)).collect()),
        TabCol::Other => TabCol::Other,
    }
}

/// Keyword arguments of `interpolate_rsp_coeffs` (reference defaults in `Default`).
#[derive(Clone, Debug)]
pub struct RspInterpOpts { pub method: String, pub smoothing: f64, pub decimals: i32, pub verbose: bool,
                           pub min_spline_points: usize, pub k: usize, pub power: f64 }

impl Default for RspInterpOpts {
    fn default() -> Self {
        RspInterpOpts { method: "spline".into(), smoothing: 0.0, decimals: 4, verbose: false, min_spline_points: 10, k: 4, power: 2.0 }
    }
}

/// `dap_core.interpolate_rsp_coeffs(tab_PT_st, tab_rsp_st, tab_coeffs_st, tab_PT, ...)` -> (tab_rsp_interp,
/// tab_coeffs_interp).
pub fn interpolate_rsp_coeffs(pt_st: &Tab, rsp_st: &Tab, coeffs_st: &Tab, pt: &Tab, o: &RspInterpOpts) -> Result<(Tab, Tab), String> {
    let n_fibers = pt.len;
    let n_st = rsp_st.len;
    if n_fibers == 0 || n_st == 0 { return Err("ValueError: Source and target tables must not be empty".into()); }
    if pt_st.len != n_st { return Err("ValueError: tab_PT_st and tab_rsp_st must describe the same fibers".into()); }
    let source_ids = int_col(rsp_st, "id_fib")?;
    let mut s = source_ids.clone();
    s.sort();
    s.dedup();
    if s.len() != n_st { return Err("ValueError: Duplicate id_fib values in tab_rsp_st".into()); }
    let has = |t: &Tab, n: &str| t.names.iter().any(|c| c == n);
    let source_order: Vec<usize> = if has(pt_st, "id") && has(rsp_st, "id") {
        let (a, b) = (pt_st.col("id").unwrap(), rsp_st.col("id").unwrap());
        let mut lookup = std::collections::HashMap::new();
        for i in 0..pt_st.len { lookup.insert(a.cell_str(i).ok_or("Unsupported: multi-dimensional id")?, i); }
        (0..rsp_st.len).map(|i| {
            let key = b.cell_str(i).ok_or("Unsupported: multi-dimensional id")?;
            lookup.get(&key).copied().ok_or_else(|| format!("KeyError: '{key}'"))
        }).collect::<Result<_, String>>()?
    } else if has(pt_st, "id_fib") {
        let a = int_col(pt_st, "id_fib")?;
        let mut lookup = std::collections::HashMap::new();
        for (i, &v) in a.iter().enumerate() { lookup.insert(v, i); }
        source_ids.iter().map(|v| lookup.get(v).copied().ok_or_else(|| format!("KeyError: {v}"))).collect::<Result<_, String>>()?
    } else {
        (0..n_st).collect()
    };
    let (ra_all, dec_all) = (float_col(pt_st, "ra")?, float_col(pt_st, "dec")?);
    let ra_st: Vec<f64> = source_order.iter().map(|&i| ra_all[i]).collect();
    let dec_st: Vec<f64> = source_order.iter().map(|&i| dec_all[i]).collect();
    let ra_t = float_col(pt, "ra")?;
    let dec_t = float_col(pt, "dec")?;
    let interpolate = |v: &[f64]| interpolate_stellar_field(&ra_st, &dec_st, v, &ra_t, &dec_t, o.min_spline_points, o.k, o.power,
                                                             &o.method, o.smoothing, o.verbose);
    let mut cache = WeightCache::default();
    let mut rsp = Tab { names: vec![], cols: vec![], len: n_fibers };
    rsp.set("id_fib", TabCol::Int((0..n_fibers as i64).collect(), None));
    if has(pt, "id") { rsp.set("id", pt.col("id").unwrap().clone()); }
    for col in &rsp_st.names {
        if ["id_fib", "id", "ID", "fiberid"].contains(&col.as_str()) { continue; }
        if crate::dap_tables::CCF_COLUMNS.contains(&col.as_str()) {
            rsp.set(col, TabCol::Num(vec![f64::NAN; n_fibers], None));
            continue;
        }
        if o.verbose { println!("# Interpolating RSP: {col}"); }
        let v = if let Some(base) = col.strip_prefix("e_").filter(|b| has(rsp_st, b)) {
            propagate_stellar_field_errors(&ra_st, &dec_st, &float_col(rsp_st, base)?, &float_col(rsp_st, col)?, &ra_t, &dec_t,
                                           o.min_spline_points, o.k, o.power, &o.method, o.smoothing, o.verbose, Some(&mut cache))?
        } else {
            interpolate(&float_col(rsp_st, col)?)?
        };
        rsp.set(col, TabCol::Num(v, None));
    }
    let input_rsp = int_col(coeffs_st, "rsp")?;
    let input_fib = int_col(coeffs_st, "id_fib")?;
    let mut templates = input_rsp.clone();
    templates.sort();
    templates.dedup();
    let nt = templates.len();
    if o.verbose {
        println!("# Stellar fibers: {n_st}");
        println!("# Target fibers: {n_fibers}");
        println!("# RSP templates: {nt}");
    }
    let mut co = Tab { names: vec![], cols: vec![], len: n_fibers * nt };
    co.set("id_fib", TabCol::Int((0..n_fibers as i64).flat_map(|i| std::iter::repeat_n(i, nt)).collect(), None));
    co.set("rsp", TabCol::Int((0..n_fibers).flat_map(|_| templates.iter().copied()).collect(), None));
    if has(pt, "id") { co.set("id", repeat_col(pt.col("id").unwrap(), nt)); }
    let coeff_cols: Vec<String> = coeffs_st.names.iter().filter(|c| !["id_fib", "rsp", "id", "ID", "fiberid"].contains(&c.as_str())).cloned().collect();
    let mut data: Vec<Vec<f64>> = coeff_cols.iter().map(|_| vec![f64::NAN; n_fibers * nt]).collect();
    let floats: Vec<Vec<f64>> = coeff_cols.iter().map(|c| float_col(coeffs_st, c)).collect::<Result<_, _>>()?;
    for (j, &i_rsp) in templates.iter().enumerate() {
        let indices: Vec<usize> = (0..input_rsp.len()).filter(|&r| input_rsp[r] == i_rsp).collect();
        let coeff_ids: Vec<i64> = indices.iter().map(|&r| input_fib[r]).collect();
        let mut u = coeff_ids.clone();
        u.sort();
        u.dedup();
        if coeff_ids.len() != n_st || u.len() != n_st {
            return Err(format!("ValueError: Incomplete or duplicate coefficients for RSP {i_rsp}"));
        }
        let lookup: std::collections::HashMap<i64, usize> = coeff_ids.iter().copied().zip(indices.iter().copied()).collect();
        let ordered: Vec<usize> = source_ids.iter().map(|f| lookup.get(f).copied().ok_or_else(|| format!("KeyError: {f}"))).collect::<Result<_, String>>()?;
        for (c, col) in coeff_cols.iter().enumerate() {
            let pick = |k: usize| -> Vec<f64> { ordered.iter().map(|&r| floats[k][r]).collect() };
            let base = col.strip_prefix("e_").and_then(|b| coeff_cols.iter().position(|x| x == b));
            let values = if let Some(b) = base {
                propagate_stellar_field_errors(&ra_st, &dec_st, &pick(b), &pick(c), &ra_t, &dec_t, o.min_spline_points, o.k,
                                               o.power, &o.method, o.smoothing, o.verbose, Some(&mut cache))?
            } else {
                interpolate(&pick(c))?.into_iter().map(|v| np_around(v, o.decimals)).collect()
            };
            for (i, v) in values.into_iter().enumerate() { data[c][i * nt + j] = v; }
        }
        if o.verbose { println!("# Interpolated template {}/{}: RSP {}", j + 1, nt, i_rsp); }
    }
    for (col, d) in coeff_cols.iter().zip(data) { co.set(col, TabCol::Num(d, None)); }
    Ok((rsp, co))
}
