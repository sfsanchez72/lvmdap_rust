//! `scipy.spatial.Delaunay` (2-D and higher, default options), `Delaunay.find_simplex`, `LinearNDInterpolator`,
//! `NearestNDInterpolator` and `griddata(method='linear'|'nearest')` of SciPy 1.17.0, as LVM-DAP 2.1.6 calls them.
//!
//! Owner decision of 25 Dec 2026 (docs/OPEN_DECISIONS.md, Qhull): the triangulation is computed by Qhull 8.0.2
//! (qhull_r 2020.2.r, the version bundled with the pinned SciPy), vendored in `vendor/qhull-8.0.2`, through the C shim
//! `src/qhull_shim.c`, a transcription of SciPy's `_Qhull.__init__` / `triangulate` / `get_paraboloid_shift_scale` /
//! `get_simplex_facet_array`. Everything after the triangulation is ported to Rust from `scipy/spatial/_qhull.pyx`
//! and `scipy/interpolate/_interpnd.pyx` (v1.17.0), in the same operation order:
//! - `_get_barycentric_transforms`: `T` laid out as NumPy C order and handed to SciPy's own LP64 OpenBLAS LAPACK
//!   (`scipy_dgetrf_`, `scipy_dgecon_` with the column-sum 1-norm, `scipy_dgetrs_`), rcond limit `1000*eps`, NaN rows
//!   for singular simplices;
//! - `_find_simplex` (bounding-box test, paraboloid lift, positive-distance walk with `eps*(1+|best|)`), then the
//!   directed walk (at most `1 + nsimplex/4` hops) and the brute-force fallback with the `eps_broad` neighbour check;
//! - `LinearNDInterpolator._do_evaluate`: `eps = 100*DBL_EPSILON`, `eps_broad = sqrt(DBL_EPSILON)`, one `start`
//!   carried across query points, `out = 0; out += c[j]*values[simplex[j]]`;
//! - `NearestNDInterpolator`: `cKDTree` with default options, k = 1, NaN where the distance is not finite.
//! Feature `qhull`.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_int};

#[repr(C)]
struct QhOut {
    nsimplex: c_int,
    ndim_facet: c_int,
    ncoplanar: c_int,
    exitcode: c_int,
    simplices: *mut c_int,
    neighbors: *mut c_int,
    coplanar: *mut c_int,
    good: *mut c_int,
    equations: *mut c_double,
    paraboloid_scale: c_double,
    paraboloid_shift: c_double,
    message: *mut c_char,
}

extern "C" {
    fn lvmdap_qhull_delaunay(ndim: c_int, numpoints: c_int, points: *mut c_double, options: *const c_char, o: *mut QhOut) -> c_int;
    fn lvmdap_qhull_free(o: *mut QhOut);
}

#[link(name = "scipy_openblas")]
extern "C" {
    #[link_name = "scipy_dgetrf_"]
    fn dgetrf(m: *const c_int, n: *const c_int, a: *mut f64, lda: *const c_int, ipiv: *mut c_int, info: *mut c_int);
    #[link_name = "scipy_dgecon_"]
    fn dgecon(norm: *const c_char, n: *const c_int, a: *const f64, lda: *const c_int, anorm: *const f64, rcond: *mut f64,
              work: *mut f64, iwork: *mut c_int, info: *mut c_int, norm_len: usize);
    #[link_name = "scipy_dgetrs_"]
    fn dgetrs(trans: *const c_char, n: *const c_int, nrhs: *const c_int, a: *const f64, lda: *const c_int,
              ipiv: *const c_int, b: *mut f64, ldb: *const c_int, info: *mut c_int, trans_len: usize);
}

/// A `scipy.spatial.Delaunay` triangulation (default options `Qbb Qc Qz Q12`, plus `Qx` from 5-D, required `Qt`).
#[derive(Debug, Clone)]
pub struct Delaunay {
    pub ndim: usize,
    pub npoints: usize,
    pub points: Vec<f64>,
    pub simplices: Vec<i32>,
    pub neighbors: Vec<i32>,
    pub equations: Vec<f64>,
    pub coplanar: Vec<[i32; 3]>,
    pub good: Vec<i32>,
    pub nsimplex: usize,
    pub paraboloid_scale: f64,
    pub paraboloid_shift: f64,
    pub min_bound: Vec<f64>,
    pub max_bound: Vec<f64>,
    pub transform: Vec<f64>,
}

impl Delaunay {
    /// `Delaunay(points)`; `points` row-major (npoints, ndim). Errors are the Python texts (`QhullError: ...`).
    pub fn new(points: &[f64], npoints: usize, ndim: usize) -> Result<Delaunay, String> {
        if npoints == 0 { return Err("ValueError: No points given".into()); }
        if ndim < 2 { return Err("ValueError: Need at least 2-D data".into()); }
        if points.iter().any(|v| v.is_nan()) { return Err("ValueError: Points cannot contain NaN".into()); }
        let mut opts = String::from("qhull d Qbb Qc Qz Q12 Qt");
        if ndim >= 5 { opts.push_str(" Qx"); }
        let copts = CString::new(opts).unwrap();
        let mut pts = points.to_vec();
        let mut o: QhOut = unsafe { std::mem::zeroed() };
        let rc = unsafe { lvmdap_qhull_delaunay(ndim as c_int, npoints as c_int, pts.as_mut_ptr(), copts.as_ptr(), &mut o) };
        let msg = if o.message.is_null() { String::new() } else { unsafe { CStr::from_ptr(o.message) }.to_string_lossy().into_owned() };
        if rc != 0 {
            unsafe { lvmdap_qhull_free(&mut o) };
            return Err(format!("QhullError: {msg}"));
        }
        let ns = o.nsimplex as usize;
        let nf = o.ndim_facet as usize;
        let take_i = |p: *mut c_int, n: usize| -> Vec<i32> { if n == 0 { vec![] } else { unsafe { std::slice::from_raw_parts(p, n) }.to_vec() } };
        let simplices = take_i(o.simplices, ns * nf);
        let neighbors = take_i(o.neighbors, ns * nf);
        let good = take_i(o.good, ns);
        let cop = take_i(o.coplanar, o.ncoplanar as usize * 3);
        let equations = if ns == 0 { vec![] } else { unsafe { std::slice::from_raw_parts(o.equations, ns * (nf + 1)) }.to_vec() };
        let (scale, shift) = (o.paraboloid_scale, o.paraboloid_shift);
        unsafe { lvmdap_qhull_free(&mut o) };
        let mut min_bound = vec![f64::INFINITY; ndim];
        let mut max_bound = vec![f64::NEG_INFINITY; ndim];
        // np.min/np.max along axis 0 (NaN excluded above)
        for p in 0..npoints {
            for k in 0..ndim {
                let v = points[p * ndim + k];
                if p == 0 || v < min_bound[k] { min_bound[k] = v; }
                if p == 0 || v > max_bound[k] { max_bound[k] = v; }
            }
        }
        let mut d = Delaunay {
            ndim, npoints, points: points.to_vec(), simplices, neighbors, equations,
            coplanar: cop.chunks(3).map(|c| [c[0], c[1], c[2]]).collect(), good, nsimplex: ns,
            paraboloid_scale: scale, paraboloid_shift: shift, min_bound, max_bound, transform: vec![],
        };
        d.transform = barycentric_transforms(&d.points, d.ndim, &d.simplices, d.nsimplex, f64::EPSILON);
        Ok(d)
    }

    /// `Delaunay.find_simplex(xi)` (bruteforce False, tol None); `xi` row-major (n, ndim).
    pub fn find_simplex(&self, xi: &[f64]) -> Vec<i32> {
        let eps = 100.0 * f64::EPSILON;
        let eps_broad = eps.sqrt();
        let mut start: i32 = 0;
        let mut c = vec![0.0; self.ndim + 1];
        xi.chunks(self.ndim).map(|x| find_simplex(self, &mut c, x, &mut start, eps, eps_broad)).collect()
    }
}

/// `_get_barycentric_transforms(points, simplices, eps)`: (nsimplex, ndim+1, ndim) flattened.
pub fn barycentric_transforms(points: &[f64], ndim: usize, simplices: &[i32], nsimplex: usize, eps: f64) -> Vec<f64> {
    let stride = ndim * (ndim + 1);
    let mut tinvs = vec![0.0; nsimplex * stride];
    let mut t = vec![0.0; ndim * ndim];
    let rcond_limit = 1000.0 * eps;
    let n = ndim as c_int;
    let mut ipiv = vec![0 as c_int; ndim + 1];
    let mut work = vec![0.0; 4 * ndim.max(1)];
    let mut iwork = vec![0 as c_int; ndim.max(1)];
    for s in 0..nsimplex {
        let base = s * stride;
        let sim = &simplices[s * (ndim + 1)..(s + 1) * (ndim + 1)];
        for i in 0..ndim {
            tinvs[base + ndim * ndim + i] = points[sim[ndim] as usize * ndim + i];
            for j in 0..ndim {
                t[i * ndim + j] = points[sim[j] as usize * ndim + i] - tinvs[base + ndim * ndim + i];
            }
            tinvs[base + i * ndim + i] = 1.0;
        }
        // _matrix_norm1 over the buffer read in Fortran order
        let mut anorm = 0.0f64;
        for j in 0..ndim {
            let mut colsum = 0.0;
            for i in 0..ndim { colsum += t[j * ndim + i].abs(); }
            if anorm < colsum { anorm = colsum; }
        }
        let mut info: c_int = 0;
        let mut rcond = 0.0f64;
        unsafe { dgetrf(&n, &n, t.as_mut_ptr(), &n, ipiv.as_mut_ptr(), &mut info) };
        if info == 0 {
            unsafe { dgecon(b"1".as_ptr() as *const c_char, &n, t.as_ptr(), &n, &anorm, &mut rcond, work.as_mut_ptr(),
                            iwork.as_mut_ptr(), &mut info, 1) };
            if rcond < rcond_limit { info = 1; }
        }
        if info == 0 {
            unsafe { dgetrs(b"N".as_ptr() as *const c_char, &n, &n, t.as_ptr(), &n, ipiv.as_ptr(),
                            tinvs[base..].as_mut_ptr(), &n, &mut info, 1) };
        }
        if info != 0 {
            for v in &mut tinvs[base..base + stride] { *v = f64::NAN; }
        }
    }
    tinvs
}

fn barycentric_inside(ndim: usize, tr: &[f64], x: &[f64], c: &mut [f64], eps: f64) -> bool {
    c[ndim] = 1.0;
    for i in 0..ndim {
        c[i] = 0.0;
        for j in 0..ndim { c[i] += tr[ndim * i + j] * (x[j] - tr[ndim * ndim + j]); }
        c[ndim] -= c[i];
        if !(-eps <= c[i] && c[i] <= 1.0 + eps) { return false; }
    }
    -eps <= c[ndim] && c[ndim] <= 1.0 + eps
}

fn barycentric_coordinate_single(ndim: usize, tr: &[f64], x: &[f64], c: &mut [f64], i: usize) {
    if i == ndim {
        c[ndim] = 1.0;
        for j in 0..ndim { c[ndim] -= c[j]; }
    } else {
        c[i] = 0.0;
        for j in 0..ndim { c[i] += tr[ndim * i + j] * (x[j] - tr[ndim * ndim + j]); }
    }
}

fn barycentric_coordinates(ndim: usize, tr: &[f64], x: &[f64], c: &mut [f64]) {
    c[ndim] = 1.0;
    for i in 0..ndim {
        c[i] = 0.0;
        for j in 0..ndim { c[i] += tr[ndim * i + j] * (x[j] - tr[ndim * ndim + j]); }
        c[ndim] -= c[i];
    }
}

fn tr(d: &Delaunay, s: usize) -> &[f64] {
    let st = d.ndim * (d.ndim + 1);
    &d.transform[s * st..(s + 1) * st]
}

fn nb(d: &Delaunay, s: usize, k: usize) -> i32 { d.neighbors[(d.ndim + 1) * s + k] }

fn fully_outside(d: &Delaunay, x: &[f64], eps: f64) -> bool {
    (0..d.ndim).any(|i| x[i] < d.min_bound[i] - eps || x[i] > d.max_bound[i] + eps)
}

fn find_simplex_bruteforce(d: &Delaunay, c: &mut [f64], x: &[f64], eps: f64, eps_broad: f64) -> i32 {
    let ndim = d.ndim;
    if fully_outside(d, x, eps) { return -1; }
    for s in 0..d.nsimplex {
        let t = tr(d, s);
        if t[0] == t[0] {
            if barycentric_inside(ndim, t, x, c, eps) { return s as i32; }
        } else {
            for k in 0..ndim + 1 {
                let ineighbor = nb(d, s, k);
                if ineighbor == -1 { continue; }
                let tn = tr(d, ineighbor as usize);
                if tn[0] != tn[0] { continue; }
                barycentric_coordinates(ndim, tn, x, c);
                let mut inside = true;
                for m in 0..ndim + 1 {
                    if nb(d, ineighbor as usize, m) == s as i32 {
                        if !(-eps_broad <= c[m] && c[m] <= 1.0 + eps) { inside = false; break; }
                    } else if !(-eps <= c[m] && c[m] <= 1.0 + eps) { inside = false; break; }
                }
                if inside { return ineighbor; }
            }
        }
    }
    -1
}

fn find_simplex_directed(d: &Delaunay, c: &mut [f64], x: &[f64], start: &mut i32, eps: f64, eps_broad: f64) -> i32 {
    let ndim = d.ndim;
    let mut isimplex = *start;
    if isimplex < 0 || isimplex as usize >= d.nsimplex { isimplex = 0; }
    let mut converged = false;
    for _ in 0..(1 + d.nsimplex / 4) {
        if isimplex == -1 { converged = true; break; }
        let t = tr(d, isimplex as usize);
        let mut inside = 1;
        for k in 0..ndim + 1 {
            barycentric_coordinate_single(ndim, t, x, c, k);
            if c[k] < -eps {
                let m = nb(d, isimplex as usize, k);
                if m == -1 { *start = isimplex; return -1; }
                isimplex = m;
                inside = -1;
                break;
            } else if c[k] <= 1.0 + eps {
            } else {
                inside = 0;
            }
        }
        if inside == -1 { continue; }
        if inside == 0 { isimplex = find_simplex_bruteforce(d, c, x, eps, eps_broad); }
        converged = true;
        break;
    }
    if !converged { isimplex = find_simplex_bruteforce(d, c, x, eps, eps_broad); }
    *start = isimplex;
    isimplex
}

fn distplane(d: &Delaunay, s: usize, z: &[f64]) -> f64 {
    let w = d.ndim + 2;
    let mut dist = d.equations[s * w + d.ndim + 1];
    for k in 0..d.ndim + 1 { dist += d.equations[s * w + k] * z[k]; }
    dist
}

/// `_find_simplex(d, c, x, &start, eps, eps_broad)`.
pub fn find_simplex(d: &Delaunay, c: &mut [f64], x: &[f64], start: &mut i32, eps: f64, eps_broad: f64) -> i32 {
    if fully_outside(d, x, eps) { return -1; }
    if d.nsimplex == 0 { return -1; }
    let ndim = d.ndim;
    let mut isimplex = *start;
    if isimplex < 0 || isimplex as usize >= d.nsimplex { isimplex = 0; }
    let mut z = vec![0.0; ndim + 1];
    for i in 0..ndim { z[i] = x[i]; z[ndim] += x[i] * x[i]; }
    z[ndim] *= d.paraboloid_scale;
    z[ndim] += d.paraboloid_shift;
    let mut best = distplane(d, isimplex as usize, &z);
    let mut changed = true;
    while changed {
        if best > 0.0 { break; }
        changed = false;
        for k in 0..ndim + 1 {
            let ineigh = nb(d, isimplex as usize, k);
            if ineigh == -1 { continue; }
            let dist = distplane(d, ineigh as usize, &z);
            if dist > best + eps * (1.0 + best.abs()) {
                isimplex = ineigh;
                best = dist;
                changed = true;
            }
        }
    }
    *start = isimplex;
    find_simplex_directed(d, c, x, start, eps, eps_broad)
}

/// `LinearNDInterpolator(points, values, fill_value)(xi)` for real values with one value per point.
pub fn linear_nd(tri: &Delaunay, values: &[f64], xi: &[f64], fill_value: f64) -> Vec<f64> {
    let ndim = tri.ndim;
    let eps = 100.0 * f64::EPSILON;
    let eps_broad = f64::EPSILON.sqrt();
    let mut start: i32 = 0;
    let mut c = vec![0.0; ndim + 1];
    xi.chunks(ndim).map(|x| {
        let s = find_simplex(tri, &mut c, x, &mut start, eps, eps_broad);
        if s == -1 { return fill_value; }
        let mut out = 0.0;
        for j in 0..ndim + 1 {
            let m = tri.simplices[s as usize * (ndim + 1) + j] as usize;
            out += c[j] * values[m];
        }
        out
    }).collect()
}

/// `NearestNDInterpolator(points, values)(xi)`.
pub fn nearest_nd(points: &[f64], npoints: usize, ndim: usize, values: &[f64], xi: &[f64]) -> Result<Vec<f64>, String> {
    let tree = crate::ckdtree::CKDTree::new(points.to_vec(), npoints, ndim, 16, true, true)?;
    let (dist, idx) = tree.query(xi, &[1], 0.0, f64::INFINITY)?;
    Ok(dist.iter().zip(&idx).map(|(d, &i)| if d.is_finite() { values[i] } else { f64::NAN }).collect())
}

/// `griddata(points, values, xi, method)` for 2-D and higher points, methods 'linear' (fill NaN) and 'nearest'.
pub fn griddata(points: &[f64], npoints: usize, ndim: usize, values: &[f64], xi: &[f64], method: &str) -> Result<Vec<f64>, String> {
    if values.len() != npoints { return Err("ValueError: different number of values and points".into()); }
    match method {
        "nearest" => nearest_nd(points, npoints, ndim, values, xi),
        "linear" => {
            let tri = Delaunay::new(points, npoints, ndim)?;
            Ok(linear_nd(&tri, values, xi, f64::NAN))
        }
        m => Err(format!("Unsupported: griddata method {m:?}")),
    }
}
