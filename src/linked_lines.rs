//! `lvmdap.linked_line_fitter` (pinned reference 8d55494): `_flux_mapping` and `fit_linked_lines`.
//!
//! Replicated NumPy/SciPy pieces:
//! - matmul dispatch of NumPy 2.3.5 (`DOUBLE_matmul`): scalar output via `DOUBLE_dot` (0 + ddot), the
//!   no-BLAS inner loop for 1-length core dimensions, `cblas_dgemv` (ColMajor/RowMajor + Trans exactly as NumPy
//!   calls it) and `cblas_dgemm`, including the Trans flag that `vt.T * w` (an F-ordered temporary) produces;
//! - `np.linalg.lstsq(rcond=None)` (dgelsd, `crate::synthesis::np_lstsq`), `np.linalg.svd(full_matrices=False)`
//!   (dgesdd 'S');
//! - `np.einsum('ik,kl,il->i', ...)`: the summation order of NumPy's buffered nditer (axis ordering by strides,
//!   coalescing, `npyiter_find_buffering_setup`, buffer chunking) and the `outstride0` / generic three-operand
//!   sum-of-products kernels (see [`einsum_ik_kl_il`]);
//! - `np.errstate(over='raise', invalid='raise')` around the coefficient/residual evaluation: elementwise
//!   operations are checked from their operands and results, BLAS calls through the FPU status flags.
//!
//! `scipy.optimize.least_squares(method='trf', x_scale='jac', max_nfev=...)` is `crate::lsq_trf`.
//! The `flux_lower_nsigma` path: BVLS amplitudes (`flux_lower_bound`), `fbound` flags and the conditional
//! covariance on the F-ordered `x[variable][:, free]` selections (strided einsum).
use crate::lsq_trf::{least_squares_opts, termination_message, LsqError, LsqOptions};
use crate::npcompat::{np_interp, np_sum};
use crate::synthesis::np_lstsq;
use std::collections::HashMap;
use std::os::raw::{c_char, c_int};

const C_KMS: f64 = 299792.458;
const ROW: c_int = 101;
const COL: c_int = 102;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;
const FE_INVALID: c_int = 0x01;
const FE_OVERFLOW: c_int = 0x08;
const FE_ALL: c_int = 0x3d;

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_dgemm64_"]
    fn gemm(layout: c_int, ta: c_int, tb: c_int, m: i64, n: i64, k: i64, alpha: f64, a: *const f64, lda: i64,
            b: *const f64, ldb: i64, beta: f64, c: *mut f64, ldc: i64);
    #[link_name = "scipy_cblas_dgemv64_"]
    fn gemv(layout: c_int, trans: c_int, m: i64, n: i64, alpha: f64, a: *const f64, lda: i64, x: *const f64, incx: i64,
            beta: f64, y: *mut f64, incy: i64);
    #[link_name = "scipy_cblas_ddot64_"]
    fn ddot(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
    #[link_name = "scipy_LAPACKE_dgesdd64_"]
    fn gesdd(layout: c_int, job: c_char, m: i64, n: i64, a: *mut f64, lda: i64, s: *mut f64, u: *mut f64, ldu: i64,
             vt: *mut f64, ldvt: i64) -> i64;
}
extern "C" {
    fn feclearexcept(excepts: c_int) -> c_int;
    fn fetestexcept(excepts: c_int) -> c_int;
}

#[derive(Debug, Clone, PartialEq)]
pub enum LinkedError {
    /// ValueError raised by the reference (message as in Python).
    Value(String),
    /// IndexError raised by the reference.
    Index(String),
    /// A reference code path that is not ported (explicit, never silently approximated).
    Unsupported(String),
}

// ---------------------------------------------------------------------------------------------------------------
// NumPy matmul for C-contiguous float64 operands
// ---------------------------------------------------------------------------------------------------------------

/// `DOUBLE_dot` on two contiguous vectors: `sum = 0.; sum += cblas_ddot(...)`.
pub(crate) fn dot0(x: &[f64], y: &[f64]) -> f64 {
    let mut sum = 0.0;
    if !x.is_empty() {
        // SAFETY: two contiguous vectors of equal length.
        sum += unsafe { ddot(x.len() as i64, x.as_ptr(), 1, y.as_ptr(), 1) };
    }
    sum
}

/// `a @ b` with `a` (m, k) and `b` (k, n) both C-contiguous (n == 1 also covers a 1-D `b`).
/// Returns the C-ordered (m, n) product.
pub fn matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    let mut out = vec![0.0; m * n];
    let special = m == 1 || k == 1 || n == 1;
    let any_zero = m == 0 || k == 0 || n == 0;
    let noblas = |out: &mut Vec<f64>| {
        for i in 0..m {
            for j in 0..n {
                let mut o = 0.0;
                for q in 0..k { o += a[i * k + q] * b[q * n + j]; }
                out[i * n + j] = o;
            }
        }
    };
    if any_zero {
        noblas(&mut out);
    } else if special {
        if m == 1 && n == 1 {
            out[0] = dot0(a, b);
        } else if k == 1 && (n == 1 || m == 1) {
            noblas(&mut out);
        } else if m == 1 {
            // vector @ matrix: gemv(ip2, is2_p, is2_n, ...) -> RowMajor (is2_n != itemsize), lda = n
            // SAFETY: b is k×n row-major, a has k values, out has n values.
            unsafe { gemv(ROW, TRANS, k as i64, n as i64, 1.0, b.as_ptr(), n as i64, a.as_ptr(), 1, 0.0,
                          out.as_mut_ptr(), 1) };
        } else if n == 1 {
            // matrix @ vector: a is C-blasable -> ColMajor, Trans, (k, m), lda = k
            // SAFETY: a is m×k row-major (k×m column-major), b has k values, out has m values.
            unsafe { gemv(COL, TRANS, k as i64, m as i64, 1.0, a.as_ptr(), k as i64, b.as_ptr(), 1, 0.0,
                          out.as_mut_ptr(), 1) };
        } else {
            noblas(&mut out);
        }
    } else {
        // SAFETY: contiguous row-major operands and a disjoint m×n destination.
        unsafe { gemm(ROW, NO_TRANS, NO_TRANS, m as i64, n as i64, k as i64, 1.0, a.as_ptr(), k as i64, b.as_ptr(),
                      n as i64, 0.0, out.as_mut_ptr(), n as i64) };
    }
    out
}

/// `(vt.T * w) @ vt` for a C-contiguous square `vt` (p×p): the left operand is the F-ordered temporary NumPy
/// allocates for `vt.T * w`, so matmul calls `cblas_dgemm(RowMajor, Trans, NoTrans, ...)` on its memory.
pub(crate) fn cov_from_svd(vt: &[f64], s: &[f64], p: usize) -> Vec<f64> {
    let w: Vec<f64> = s.iter().map(|x| 1.0 / (x * x)).collect();
    cov_from_svd_weights(vt, &w, p)
}

/// `(vt.T * w) @ vt` for given weights `w` (as [`cov_from_svd`], whose weights are `1.0 / sval**2`).
pub(crate) fn cov_from_svd_weights(vt: &[f64], w: &[f64], p: usize) -> Vec<f64> {
    if p == 1 {
        // all core dimensions 1: DOUBLE_dot of single elements
        return vec![dot0(&[vt[0] * w[0]], &vt[..1])];
    }
    // F-ordered (p×p) array T[i][k] = vt[k][i] * w[k]; memory index i + k*p.
    let mut tmem = vec![0.0; p * p];
    for i in 0..p { for kk in 0..p { tmem[i + kk * p] = vt[kk * p + i] * w[kk]; } }
    let mut out = vec![0.0; p * p];
    // SAFETY: tmem is the row-major transpose of T (lda = p), vt is row-major p×p.
    unsafe { gemm(ROW, TRANS, NO_TRANS, p as i64, p as i64, p as i64, 1.0, tmem.as_ptr(), p as i64, vt.as_ptr(),
                  p as i64, 0.0, out.as_mut_ptr(), p as i64) };
    out
}

/// `np.linalg.svd(J, full_matrices=False)` for a C-ordered (m, n) J with m >= n: (s, vt row-major n×n).
pub(crate) fn np_svd(j: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut a = vec![0.0; m * n];
    for r in 0..m { for c in 0..n { a[c * m + r] = j[r * n + c]; } }
    let kmin = m.min(n);
    let mut s = vec![0.0; kmin.max(1)];
    let mut u = vec![0.0; (m * kmin).max(1)];
    let mut vt = vec![0.0; (kmin * n).max(1)];
    // SAFETY: column-major m×n input; reduced U (m×k) and VT (k×n) column-major.
    let info = unsafe { gesdd(COL, b'S' as c_char, m as i64, n as i64, a.as_mut_ptr(), m.max(1) as i64, s.as_mut_ptr(),
                              u.as_mut_ptr(), m.max(1) as i64, vt.as_mut_ptr(), kmin.max(1) as i64) };
    if info > 0 { return Err("SVD did not converge".into()); }
    if info < 0 { return Err(format!("dgesdd argument {}", -info)); }
    let vtr: Vec<f64> = (0..kmin * n).map(|q| { let (r, c) = (q / n, q % n); vt[c * kmin + r] }).collect();
    s.truncate(kmin);
    Ok((s, vtr))
}

// ---------------------------------------------------------------------------------------------------------------
// np.einsum('ik,kl,il->i', A, C, A)
// ---------------------------------------------------------------------------------------------------------------

const NPY_BUFSIZE: usize = 8192;

/// `npyiter_find_best_axis_ordering` on per-axis stride lists (innermost axis first).
fn best_axis_ordering(strides: &[[i64; 4]]) -> Vec<usize> {
    let nd = strides.len();
    let mut perm: Vec<usize> = (0..nd).collect();
    for i0 in 1..nd {
        let mut ipos = i0;
        let j0 = perm[i0];
        let s0 = strides[j0];
        for i1 in (0..i0).rev() {
            let (mut ambig, mut swap) = (true, false);
            let s1 = strides[perm[i1]];
            for op in 0..4 {
                if s0[op] != 0 && s1[op] != 0 {
                    if s1[op].abs() <= s0[op].abs() { swap = false; } else if ambig { swap = true; }
                    ambig = false;
                }
            }
            if !ambig {
                if swap { ipos = i1; } else { break; }
            }
        }
        if ipos != i0 {
            for q in (ipos + 1..=i0).rev() { perm[q] = perm[q - 1]; }
            perm[ipos] = j0;
        }
    }
    perm
}

/// The inner-loop structure NumPy's buffered iterator produces for `einsum('ik,kl,il->i')`:
/// (axis labels innermost first, as 0=i 1=k 2=l; chunk sizes along the iteration; output inner stride == 0).
fn einsum_plan(n: usize, k: usize, sa: (i64, i64), sc: (i64, i64)) -> (Vec<usize>, Vec<usize>, bool) {
    let shape = [n, k, k];
    // per axis: operand strides [A(ik), C(kl), A(il), out]
    let mut raw = [[sa.0, 0, sa.0, 0], [sa.1, sc.0, 0, 0], [0, sc.1, sa.1, 0]];
    for ax in 0..3 { if shape[ax] == 1 { raw[ax] = [0; 4]; } }
    let labels = [2usize, 1, 0]; // innermost first: l, k, i
    let st: Vec<[i64; 4]> = labels.iter().map(|&a| raw[a]).collect();
    let perm = best_axis_ordering(&st);
    let labs: Vec<usize> = perm.iter().map(|&p| labels[p]).collect();
    let mut ad: Vec<(usize, [i64; 4])> = labs.iter().map(|&a| (shape[a], raw[a])).collect();
    for (q, &a) in labs.iter().enumerate() { if a == 0 && n != 1 { ad[q].1[3] = 8; } }
    // npyiter_coalesce_axes
    let mut newad: Vec<(usize, [i64; 4])> = vec![];
    let mut cur = ad[0];
    for nxt in ad.iter().skip(1) {
        let (sh0, st0) = cur;
        let (sh1, st1) = *nxt;
        let ok = (0..4).all(|o| (sh0 == 1 && st0[o] == 0) || (sh1 == 1 && st1[o] == 0) || st0[o] * sh0 as i64 == st1[o]);
        if ok {
            let mut s = st0;
            for o in 0..4 { if s[o] == 0 { s[o] = st1[o]; } }
            cur = (sh0 * sh1, s);
        } else {
            newad.push(cur);
            cur = *nxt;
        }
    }
    newad.push(cur);
    let nd = newad.len();
    // npyiter_find_buffering_setup (no casts, no GROWINNER, only the output is a reduce operand)
    let reduce_flag = [false, false, false, true];
    let mut single = [1usize; 4];
    let mut red_outer = [0usize; 4];
    let mut cost = 1usize;
    let mut outer_reduce_dim = 0usize;
    let mut size = newad[0].0;
    let (mut best_dim, mut best_cost, mut best_size, mut best_core) = (0usize, cost, size, 1usize);
    for idim in 1..nd {
        if outer_reduce_dim != 0 { break; }
        if size >= NPY_BUFSIZE { break; }
        let (psh, pst) = newad[idim - 1];
        let st = newad[idim].1;
        for o in 0..4 {
            if single[o] == idim {
                if pst[o] * psh as i64 == st[o] { single[o] += 1; continue; }
                cost += 1;
            }
            if reduce_flag[o] && (st[o] == 0 || pst[o] == 0) {
                red_outer[o] = idim;
                outer_reduce_dim = idim;
            }
        }
        let core = size;
        size *= newad[idim].0;
        if size == 0 { break; }
        let bufsize = size.min(NPY_BUFSIZE);
        if (cost as f64) * (best_size as f64) <= (best_cost as f64) * (bufsize as f64) {
            best_cost = cost;
            best_core = core;
            best_size = size;
            best_dim = idim;
        }
    }
    let using_reduce = outer_reduce_dim != 0 && best_dim == outer_reduce_dim;
    let red_ad = newad[outer_reduce_dim].1;
    let mut out_inner = 0i64;
    for o in 0..4 {
        let is_red = if !using_reduce { false } else if red_outer[o] == best_dim { true }
            else if single[o] == best_dim { true }
            else { red_ad[o] == 0 && single[o] <= best_dim };
        let singlestride = single[o] + is_red as usize > best_dim;
        let inner = if !singlestride {
            if is_red { if red_ad[o] == 0 { 8 } else { 0 } } else { 8 }
        } else {
            newad[0].1[o]
        };
        if o == 3 { out_inner = inner; }
    }
    if best_size > NPY_BUFSIZE { best_size = best_core * (NPY_BUFSIZE / best_core); }
    let total = n * k * k;
    let outer_shape = newad[best_dim].0;
    let inner_prod: usize = newad[..best_dim].iter().map(|a| a.0).product();
    let mut chunks = vec![];
    let mut idx = 0usize;
    while idx < total {
        let outer_index = (idx / inner_prod) % outer_shape;
        let ts = best_size.min(best_core * (outer_shape - outer_index)).min(total - idx);
        if using_reduce && ts / best_core > 1 {
            for _ in 0..ts / best_core { chunks.push(best_core); }
        } else {
            chunks.push(ts);
        }
        idx += ts;
    }
    (labs, chunks, out_inner == 0)
}

/// `np.einsum('ik,kl,il->i', A, C, A)` (default `optimize=False`) for float64 operands with unit column
/// strides: A(i, q) = `a[i*a_rs + q]` (n × k), C(q, l) = `c[c_off + q*c_rs + l]` (k × k).
pub fn einsum_ik_kl_il(a: &[f64], n: usize, k: usize, a_rs: usize, c: &[f64], c_off: usize, c_rs: usize) -> Vec<f64> {
    einsum_ik_kl_il_strided(a, n, k, a_rs, 1, c, c_off, c_rs)
}

/// As [`einsum_ik_kl_il`] with A(i, q) = `a[i*a_si + q*a_sq]` (e.g. the F-ordered result of `x[rows][:, mask]`).
#[allow(clippy::too_many_arguments)]
pub fn einsum_ik_kl_il_strided(a: &[f64], n: usize, k: usize, a_si: usize, a_sq: usize, c: &[f64], c_off: usize, c_rs: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    if n == 0 || k == 0 { return out; }
    let (labs, chunks, zero) = einsum_plan(n, k, (8 * a_si as i64, 8 * a_sq as i64), (8 * c_rs as i64, 8));
    let shape = [n, k, k];
    let (o0, o1, o2) = (labs[0], labs[1], labs[2]);
    let mut seq: Vec<[usize; 3]> = Vec::with_capacity(n * k * k);
    for x2 in 0..shape[o2] {
        for x1 in 0..shape[o1] {
            for x0 in 0..shape[o0] {
                let mut d = [0usize; 3];
                d[o2] = x2;
                d[o1] = x1;
                d[o0] = x0;
                seq.push(d);
            }
        }
    }
    let term = |d: &[usize; 3]| {
        let (i, q, l) = (d[0], d[1], d[2]);
        a[i * a_si + q * a_sq] * c[c_off + q * c_rs + l] * a[i * a_si + l * a_sq]
    };
    let mut p = 0usize;
    for &ch in &chunks {
        let part = &seq[p..p + ch];
        p += ch;
        if zero {
            let mut acc = 0.0;
            for d in part { acc += term(d); }
            let i = part[0][0];
            out[i] = acc + out[i];
        } else {
            for d in part { let i = d[0]; out[i] = term(d) + out[i]; }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// _flux_mapping
// ---------------------------------------------------------------------------------------------------------------

/// `_flux_mapping(n, links, fixed)` -> (M row-major n×nroots, b). `links`/`fixed` are dicts in insertion order.
pub fn flux_mapping(n: usize, links: &[(i64, (i64, f64))], fixed: &[(i64, f64)])
                    -> Result<(Vec<f64>, usize, Vec<f64>), LinkedError> {
    for &i in links.iter().map(|(i, _)| i).chain(fixed.iter().map(|(i, _)| i)) {
        if i < 0 || i as usize >= n { return Err(LinkedError::Index(format!("Invalid line index {i}"))); }
    }
    if links.iter().any(|(i, _)| fixed.iter().any(|(j, _)| j == i)) {
        return Err(LinkedError::Value("A line cannot be both fixed and ratio-linked".into()));
    }
    let lmap: HashMap<i64, (i64, f64)> = links.iter().cloned().collect();
    let fmap: HashMap<i64, f64> = fixed.iter().cloned().collect();
    type Res = (Option<i64>, f64, f64);
    fn resolve(i: i64, active: &mut Vec<i64>, memo: &mut HashMap<i64, Res>, n: usize,
               lmap: &HashMap<i64, (i64, f64)>, fmap: &HashMap<i64, f64>) -> Result<Res, LinkedError> {
        if active.contains(&i) { return Err(LinkedError::Value("Cycle in flux_links".into())); }
        if let Some(r) = memo.get(&i) { return Ok(*r); }
        let result = if let Some(&value) = fmap.get(&i) {
            if !value.is_finite() { return Err(LinkedError::Value("Fixed flux must be finite".into())); }
            (None, 0.0, value)
        } else if let Some(&(j, ratio)) = lmap.get(&i) {
            if j < 0 || j as usize >= n {
                return Err(LinkedError::Index("Flux link references nonexistent line".into()));
            }
            if !ratio.is_finite() { return Err(LinkedError::Value("Flux link ratio must be finite".into())); }
            active.push(i);
            let r = resolve(j, active, memo, n, lmap, fmap);
            active.pop();
            let (root, scale, constant) = r?;
            (root, ratio * scale, ratio * constant)
        } else {
            (Some(i), 1.0, 0.0)
        };
        memo.insert(i, result);
        Ok(result)
    }
    let mut memo = HashMap::new();
    let mut resolved = Vec::with_capacity(n);
    for i in 0..n as i64 {
        let mut active = vec![];
        resolved.push(resolve(i, &mut active, &mut memo, n, &lmap, &fmap)?);
    }
    let mut roots: Vec<i64> = resolved.iter().filter_map(|r| r.0).collect();
    roots.sort_unstable();
    roots.dedup();
    let nr = roots.len();
    let mut m = vec![0.0; n * nr];
    let mut b = vec![0.0; n];
    for (i, &(root, scale, constant)) in resolved.iter().enumerate() {
        if let Some(r) = root {
            let c = roots.iter().position(|&x| x == r).unwrap();
            m[i * nr + c] = scale;
        }
        b[i] = constant;
    }
    Ok((m, nr, b))
}

// ---------------------------------------------------------------------------------------------------------------
// fit_linked_lines
// ---------------------------------------------------------------------------------------------------------------

/// Keyword arguments of `fit_linked_lines` (dicts as insertion-ordered vectors; group labels are integers).
#[derive(Clone, Debug)]
pub struct LinkedOptions {
    pub initial_velocity: f64,
    pub initial_sigma_kms: f64,
    pub velocity_groups: Option<Vec<i64>>,
    pub dispersion_groups: Option<Vec<i64>>,
    pub fixed_velocities: Vec<(i64, f64)>,
    pub fixed_sigmas_kms: Vec<(i64, f64)>,
    pub velocity_bounds: Option<(f64, f64)>,
    pub sigma_kms_bounds: Option<(f64, f64)>,
    pub flux_links: Vec<(i64, (i64, f64))>,
    pub fixed_fluxes: Vec<(i64, f64)>,
    pub bounded_ratios: Vec<(i64, (i64, f64, f64))>,
    pub background_degree: i64,
    pub fit_padding: f64,
    pub bad_pixel_mask: Option<Vec<bool>>,
    pub max_nfev: i64,
    pub fit_window_velocity: Option<f64>,
    pub component_velocity_starts: Vec<(i64, f64)>,
    pub component_velocity_bounds: Vec<(i64, (f64, f64))>,
    pub flux_lower_nsigma: Option<f64>,
}

impl LinkedOptions {
    pub fn new(initial_velocity: f64) -> Self {
        LinkedOptions {
            initial_velocity, initial_sigma_kms: 30.0, velocity_groups: None, dispersion_groups: None,
            fixed_velocities: vec![], fixed_sigmas_kms: vec![], velocity_bounds: None, sigma_kms_bounds: None,
            flux_links: vec![], fixed_fluxes: vec![], bounded_ratios: vec![], background_degree: 0, fit_padding: 30.0,
            bad_pixel_mask: None, max_nfev: 150, fit_window_velocity: None, component_velocity_starts: vec![],
            component_velocity_bounds: vec![], flux_lower_nsigma: None,
        }
    }
}

/// The result dict of `fit_linked_lines` (`rbound` only when bounded ratios are used).
#[derive(Clone, Debug)]
pub struct LinkedResult {
    pub flux: Vec<f64>,
    pub e_flux: Vec<f64>,
    pub vel: Vec<f64>,
    pub e_vel: Vec<f64>,
    pub disp: Vec<f64>,
    pub e_disp: Vec<f64>,
    pub model: Vec<f64>,
    pub model_full: Vec<f64>,
    pub success: bool,
    pub chi2: f64,
    pub chi2_red: f64,
    pub dof: i64,
    pub n_pixels: usize,
    pub message: String,
    pub rbound: Option<Vec<i8>>,
    /// `result['fbound']` (present when `flux_lower_nsigma` is given).
    pub fbound: Option<Vec<i8>>,
}

fn get<K: PartialEq + Copy, V: Copy>(d: &[(K, V)], key: K) -> Option<V> {
    d.iter().rev().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// Python `max(a, b)` / `min(a, b)` on floats.
fn py_max(a: f64, b: f64) -> f64 { if b > a { b } else { a } }
fn py_min(a: f64, b: f64) -> f64 { if b < a { b } else { a } }

/// NaN-propagating maximum reduction (`np.max`).
fn np_max(v: impl Iterator<Item = f64>) -> f64 {
    let mut m = f64::NEG_INFINITY;
    let mut first = true;
    for x in v {
        if first { m = x; first = false; continue; }
        if m.is_nan() { continue; }
        if x.is_nan() || x > m { m = x; }
    }
    m
}
fn np_min(v: impl Iterator<Item = f64>) -> f64 {
    let mut m = f64::INFINITY;
    let mut first = true;
    for x in v {
        if first { m = x; first = false; continue; }
        if m.is_nan() { continue; }
        if x.is_nan() || x < m { m = x; }
    }
    m
}

/// Elementwise ufunc FP-status check for `np.errstate(over='raise', invalid='raise')`.
fn fpe_check(name: &str, r: &[f64], a: impl Fn(usize) -> f64, b: impl Fn(usize) -> f64, divide: bool) -> Result<(), String> {
    let (mut over, mut invalid) = (false, false);
    for (i, &x) in r.iter().enumerate() {
        let (p, q) = (a(i), b(i));
        if x.is_infinite() && p.is_finite() && q.is_finite() && !(divide && q == 0.0) { over = true; }
        if x.is_nan() && !p.is_nan() && !q.is_nan() { invalid = true; }
    }
    if over { return Err(format!("overflow encountered in {name}")); }
    if invalid { return Err(format!("invalid value encountered in {name}")); }
    Ok(())
}

struct Problem<'a> {
    wave: &'a [f64],
    lsf: &'a [f64],
    rest: Vec<f64>,
    n: usize,
    vg: Vec<i64>,
    sg: Vec<i64>,
    vfix: Vec<(i64, f64)>,
    sfix: Vec<(i64, f64)>,
    vfree: Vec<i64>,
    sfree: Vec<i64>,
    mapping: Vec<f64>,
    nf: usize,
    offset: Vec<f64>,
    ratio_rows: Vec<usize>,
    ratio_columns: Vec<usize>,
    nratios: usize,
    nb: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    ey: Vec<f64>,
    xscale: f64,
    flux_lower_nsigma: Option<f64>,
    roots: Vec<usize>,
    pixel_step: f64,
}

/// `bound_info` of `linear_solution`: (lower_flux, upper_flag, active).
type BoundInfo = (Vec<f64>, Vec<f64>, Vec<bool>);

fn flb_message(e: crate::flux_lower_bound::FlbError) -> String {
    use crate::flux_lower_bound::FlbError::*;
    match e { Value(s) | FloatingPoint(s) | LinAlg(s) => s }
}

impl Problem<'_> {
    fn flux_map(&self, pars: &[f64]) -> Vec<f64> {
        let mut m = self.mapping.clone();
        if self.nratios == 0 { return m; }
        let tail = &pars[pars.len() - self.nratios..];
        for (q, (&r, &c)) in self.ratio_rows.iter().zip(&self.ratio_columns).enumerate() {
            m[r * self.nf + c] = tail[q];
        }
        m
    }

    fn kinematics(&self, pars: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let nv = self.vfree.len();
        let mut vs: Vec<(i64, f64)> = self.vfix.clone();
        vs.extend(self.vfree.iter().copied().zip(pars[..nv].iter().copied()));
        let mut ss: Vec<(i64, f64)> = self.sfix.clone();
        ss.extend(self.sfree.iter().copied().zip(pars[nv..nv + self.sfree.len()].iter().copied()));
        (self.vg.iter().map(|&g| get(&vs, g).unwrap()).collect(), self.sg.iter().map(|&g| get(&ss, g).unwrap()).collect())
    }

    /// (profiles row-major len(grid)×n, observed sigma)
    fn profiles(&self, grid: &[f64], pars: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (v, s) = self.kinematics(pars);
        let cen: Vec<f64> = self.rest.iter().zip(&v).map(|(r, vv)| r * (1.0 + vv / C_KMS)).collect();
        let instrumental = np_interp(&cen, self.wave, self.lsf);
        let observed: Vec<f64> = (0..self.n).map(|j| {
            let t = cen[j] * s[j] / C_KMS;
            (instrumental[j] * instrumental[j] + t * t).sqrt()
        }).collect();
        let root2pi = (2.0 * std::f64::consts::PI).sqrt();
        let mut p = vec![0.0; grid.len() * self.n];
        for (r, &g) in grid.iter().enumerate() {
            for j in 0..self.n {
                let dx = (g - cen[j]) / observed[j];
                p[r * self.n + j] = (-0.5 * dx * dx).exp() / (root2pi * observed[j]);
            }
        }
        (p, observed)
    }

    /// (A row-major m×(nf+nb), constant)
    fn local_matrices(&self, pars: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let m = self.x.len();
        let (p, _) = self.profiles(&self.x, pars);
        let pm = matmul(&p, m, self.n, &self.flux_map(pars), self.nf);
        let ncol = self.nf + self.nb;
        let mut a = vec![0.0; m * ncol];
        let mean = if self.nb == 2 { np_sum(&self.x) / m as f64 } else { 0.0 };
        for r in 0..m {
            a[r * ncol..r * ncol + self.nf].copy_from_slice(&pm[r * self.nf..(r + 1) * self.nf]);
            if self.nb >= 1 { a[r * ncol + self.nf] = 1.0; }
            if self.nb == 2 { a[r * ncol + self.nf + 1] = (self.x[r] - mean) / self.xscale; }
        }
        let constant = matmul(&p, m, self.n, &self.offset, 1);
        (a, constant)
    }

    /// (coefs, resid, rank, bound_info); Err(message) for ValueError / FloatingPointError / LinAlgError.
    fn linear_solution(&self, pars: &[f64]) -> Result<(Vec<f64>, Vec<f64>, i64, Option<BoundInfo>), String> {
        let m = self.x.len();
        let (a, constant) = self.local_matrices(pars);
        let ncol = self.nf + self.nb;
        let (y, ey) = (&self.y, &self.ey);
        if ncol == 0 {
            return Ok((vec![], (0..m).map(|r| (constant[r] - y[r]) / ey[r]).collect(), 0, None));
        }
        let wa: Vec<f64> = (0..m * ncol).map(|q| a[q] / ey[q / ncol]).collect();
        let rhs: Vec<f64> = (0..m).map(|r| (y[r] - constant[r]) / ey[r]).collect();
        let col_scale: Vec<f64> = (0..ncol).map(|c| np_max((0..m).map(|r| wa[r * ncol + c].abs()))).collect();
        if col_scale.iter().any(|v| !v.is_finite() || *v == 0.0) {
            return Err("Nonfinite or zero weighted design column".into());
        }
        let rhs_scale = py_max(np_max(rhs.iter().map(|v| v.abs())), 1.0);
        if !rhs_scale.is_finite() { return Err("Nonfinite weighted data".into()); }
        let normalized: Vec<f64> = (0..m * ncol).map(|q| wa[q] / col_scale[q % ncol]).collect();
        let b: Vec<f64> = rhs.iter().map(|v| v / rhs_scale).collect();
        let rcond = f64::EPSILON * (m.max(ncol) as f64);
        let (coeff_norm, rank) = np_lstsq(&normalized, m, ncol, &b, rcond)
            .ok_or_else(|| "SVD did not converge in Linear Least Squares".to_string())?;
        let (coeff_norm, bound_info) = match self.flux_lower_nsigma {
            Some(nsig) if self.nf > 0 => {
                let (vel, _) = self.kinematics(pars);
                let (_, widths) = self.profiles(&self.x, pars);
                let centers: Vec<f64> = self.rest.iter().zip(&vel).map(|(r, v)| r * (1.0 + v / C_KMS)).collect();
                let (lower_flux, upper_flag) = crate::flux_lower_bound::line_limits(&self.x, y, ey, &centers, &widths, self.pixel_step, nsig)
                    .map_err(flb_message)?;
                let mut la: Vec<f64> = self.roots.iter().map(|&r| lower_flux[r]).collect();
                if self.nratios > 0 {
                    let tail = &pars[pars.len() - self.nratios..];
                    let npmax = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else if a >= b { a } else { b };
                    let vals: Vec<f64> = (0..self.nratios)
                        .map(|q| npmax(la[self.ratio_columns[q]], lower_flux[self.ratio_rows[q]] / tail[q])).collect();
                    for q in 0..self.nratios { la[self.ratio_columns[q]] = vals[q]; }
                }
                la.extend(std::iter::repeat_n(f64::NEG_INFINITY, self.nb));
                let lb: Vec<f64> = (0..ncol).map(|c| la[c] * col_scale[c] / rhs_scale).collect();
                let (cn, active) = crate::flux_lower_bound::bounded_coefficients(&normalized, m, ncol, &b, &lb).map_err(flb_message)?;
                (cn, Some((lower_flux, upper_flag, active)))
            }
            _ => (coeff_norm, None),
        };
        // with np.errstate(over='raise', invalid='raise')
        let t: Vec<f64> = coeff_norm.iter().map(|v| v * rhs_scale).collect();
        fpe_check("multiply", &t, |i| coeff_norm[i], |_| rhs_scale, false)?;
        let coefs: Vec<f64> = t.iter().zip(&col_scale).map(|(v, s)| v / s).collect();
        fpe_check("divide", &coefs, |i| t[i], |i| col_scale[i], true)?;
        // SAFETY: only reads/clears the FPU status flags around the BLAS call.
        unsafe { feclearexcept(FE_ALL); }
        let am = matmul(&a, m, ncol, &coefs, 1);
        // SAFETY: as above.
        let flags = unsafe { fetestexcept(FE_OVERFLOW | FE_INVALID) };
        if flags & FE_OVERFLOW != 0 { return Err("overflow encountered in matmul".into()); }
        if flags & FE_INVALID != 0 { return Err("invalid value encountered in matmul".into()); }
        let s1: Vec<f64> = am.iter().zip(&constant).map(|(p, q)| p + q).collect();
        fpe_check("add", &s1, |i| am[i], |i| constant[i], false)?;
        let s2: Vec<f64> = s1.iter().zip(y).map(|(p, q)| p - q).collect();
        fpe_check("subtract", &s2, |i| s1[i], |i| y[i], false)?;
        let resid: Vec<f64> = s2.iter().zip(ey).map(|(p, q)| p / q).collect();
        fpe_check("divide", &resid, |i| s2[i], |i| ey[i], true)?;
        if !resid.iter().all(|v| v.is_finite()) { return Err("Nonfinite weighted model residual".into()); }
        Ok((coefs, resid, rank, bound_info))
    }
}

/// `fit_linked_lines(wl, flux, eflux, rest_waves, lsf_spectrum, **options)`.
pub fn fit_linked_lines(wl: &[f64], flux: &[f64], eflux: &[f64], rest_waves: &[f64], lsf_spectrum: &[f64],
                        o: &LinkedOptions) -> Result<LinkedResult, LinkedError> {
    let verr = |s: &str| Err(LinkedError::Value(s.into()));
    let wave = wl;
    let rest = rest_waves.to_vec();
    let n = rest.len();
    if n == 0 || !rest.iter().all(|v| v.is_finite()) || rest.iter().any(|&v| v <= 0.0) {
        return verr("rest_waves must be a nonempty 1D array of positive wavelengths");
    }
    if flux.len() != wave.len() || eflux.len() != wave.len() || lsf_spectrum.len() != wave.len() {
        return verr("wl, flux, eflux, lsf_spectrum must be same-length 1D arrays");
    }
    if !wave.iter().all(|v| v.is_finite()) || !wave.windows(2).all(|w| w[1] - w[0] > 0.0) {
        return verr("wl must be finite and strictly increasing");
    }
    let bad = o.bad_pixel_mask.clone().unwrap_or_else(|| vec![false; wave.len()]);
    if bad.len() != wave.len() { return verr("bad_pixel_mask shape mismatch"); }
    if !(-1..=1).contains(&o.background_degree) { return verr("background_degree must be -1, 0 or 1"); }
    if !o.fit_padding.is_finite() || o.fit_padding <= 0.0 { return verr("fit_padding must be positive"); }
    let vg = o.velocity_groups.clone().unwrap_or_else(|| vec![0; n]);
    let sg = o.dispersion_groups.clone().unwrap_or_else(|| vec![0; n]);
    if vg.len() != n || sg.len() != n { return verr("Group arrays must have one entry per line"); }
    let uniq = |g: &[i64]| { let mut u: Vec<i64> = vec![]; for &x in g { if !u.contains(&x) { u.push(x); } } u };
    let (vnames, snames) = (uniq(&vg), uniq(&sg));
    let dict = |d: &[(i64, f64)]| { let mut u: Vec<(i64, f64)> = vec![];
        for &(k, v) in d { if let Some(e) = u.iter_mut().find(|e| e.0 == k) { e.1 = v; } else { u.push((k, v)); } } u };
    let (vfix, sfix) = (dict(&o.fixed_velocities), dict(&o.fixed_sigmas_kms));
    if vfix.iter().any(|(g, _)| !vnames.contains(g)) || sfix.iter().any(|(g, _)| !snames.contains(g)) {
        return verr("Fixed parameter references an unknown group");
    }
    for &(_, v) in &sfix {
        if !v.is_finite() || v < 0.0 { return verr("Fixed intrinsic velocity dispersion must be finite and nonnegative"); }
    }
    for &(_, v) in &vfix { if !v.is_finite() { return verr("Fixed velocity must be finite"); } }
    let mut links: Vec<(i64, (i64, f64))> = vec![];
    for &(k, v) in &o.flux_links {
        if let Some(e) = links.iter_mut().find(|e| e.0 == k) { e.1 = v; } else { links.push((k, v)); }
    }
    let fixed_fluxes = dict(&o.fixed_fluxes);
    let mut occupied: Vec<i64> = links.iter().map(|e| e.0).collect();
    occupied.extend(links.iter().map(|e| e.1 .0));
    occupied.extend(fixed_fluxes.iter().map(|e| e.0));
    let mut pairs: Vec<(i64, i64, f64, f64)> = vec![];
    let mut ratios: Vec<(i64, (i64, f64, f64))> = vec![];
    for &(k, v) in &o.bounded_ratios {
        if let Some(e) = ratios.iter_mut().find(|e| e.0 == k) { e.1 = v; } else { ratios.push((k, v)); }
    }
    for &(num, (den, low, high)) in &ratios {
        if num == den || occupied.contains(&num) || occupied.contains(&den)
            || !(low.is_finite() && high.is_finite() && 0.0 < low && low < high) {
            return verr("Bounded ratios require disjoint free pairs and finite positive bounds");
        }
        let mid = (low + high) / 2.0;
        if let Some(e) = links.iter_mut().find(|e| e.0 == num) { e.1 = (den, mid); } else { links.push((num, (den, mid))); }
        occupied.push(num);
        occupied.push(den);
        pairs.push((num, den, low, high));
    }
    let (mapping, nf, offset) = flux_mapping(n, &links, &fixed_fluxes)?;
    let nratios = pairs.len();
    let ratio_rows: Vec<usize> = pairs.iter().map(|p| p.0 as usize).collect();
    let denominators: Vec<usize> = pairs.iter().map(|p| p.1 as usize).collect();
    let ratio_columns: Vec<usize> = denominators.iter().map(|&d| {
        let row = &mapping[d * nf..(d + 1) * nf];
        let mut best = 0usize;
        for c in 1..nf { if row[c] > row[best] { best = c; } }
        best
    }).collect();
    let ratio_lower: Vec<f64> = pairs.iter().map(|p| p.2).collect();
    let ratio_upper: Vec<f64> = pairs.iter().map(|p| p.3).collect();
    let vfree: Vec<i64> = vnames.iter().copied().filter(|g| !vfix.iter().any(|e| e.0 == *g)).collect();
    let sfree: Vec<i64> = snames.iter().copied().filter(|g| !sfix.iter().any(|e| e.0 == *g)).collect();
    let nb = (o.background_degree + 1) as usize;
    let v0 = o.initial_velocity;
    let s0 = o.initial_sigma_kms;
    if !v0.is_finite() || !s0.is_finite() || s0 < 0.0 { return verr("Initial kinematics must be finite, sigma >= 0"); }
    let window_velocity = o.fit_window_velocity.unwrap_or(v0);
    let starts = dict(&o.component_velocity_starts);
    let bounds_by_component = &o.component_velocity_bounds;
    let centers_initial: Vec<f64> = (0..n).map(|j| {
        let g = vg[j];
        let v = get(&vfix, g).unwrap_or_else(|| get(&starts, g).unwrap_or(window_velocity));
        rest[j] * (1.0 + v / C_KMS)
    }).collect();
    let (cmin, cmax) = (np_min(centers_initial.iter().copied()), np_max(centers_initial.iter().copied()));
    let usable: Vec<bool> = (0..wave.len()).map(|q| {
        wave[q] >= cmin - o.fit_padding && wave[q] <= cmax + o.fit_padding && !bad[q] && flux[q].is_finite()
            && eflux[q].is_finite() && eflux[q] > 0.0 && lsf_spectrum[q].is_finite() && lsf_spectrum[q] > 0.0
    }).collect();
    let sel = |a: &[f64]| -> Vec<f64> { a.iter().zip(&usable).filter(|(_, &u)| u).map(|(v, _)| *v).collect() };
    let (x, y, ey) = (sel(wave), sel(flux), sel(eflux));
    let mut res = LinkedResult {
        flux: vec![f64::NAN; n], e_flux: vec![f64::NAN; n], vel: vec![f64::NAN; n], e_vel: vec![f64::NAN; n],
        disp: vec![f64::NAN; n], e_disp: vec![f64::NAN; n], model: vec![0.0; wave.len()],
        model_full: vec![0.0; wave.len()], success: false, chi2: f64::NAN, chi2_red: f64::NAN, dof: 0,
        n_pixels: x.len(), message: String::new(), rbound: if pairs.is_empty() { None } else { Some(vec![-1; n]) },
        fbound: None,
    };
    let (roots, pixel_step) = if o.flux_lower_nsigma.is_some() {
        res.fbound = Some(vec![-1; n]);
        let roots: Vec<usize> = (0..n).filter(|&i| !links.iter().any(|e| e.0 == i as i64)
                                              && mapping[i * nf..(i + 1) * nf].iter().any(|&v| v != 0.0)).collect();
        let diffs: Vec<f64> = wave.windows(2).map(|p| p[1] - p[0]).collect();
        (roots, crate::npcompat::np_median(&diffs))
    } else { (vec![], f64::NAN) };
    let npar = vfree.len() + sfree.len() + nf + nb + nratios;
    if x.len() <= npar {
        res.message = "Insufficient valid pixels".into();
        return Ok(res);
    }
    let (vlow, vhigh) = o.velocity_bounds.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    let (slow, shigh) = o.sigma_kms_bounds.unwrap_or((0.0, f64::INFINITY));
    let slow = py_max(0.0, slow);
    if slow >= shigh || vlow >= vhigh { return verr("Invalid kinematic bounds"); }
    let (mut lower, mut upper) = (vec![], vec![]);
    for &group in &vfree {
        let selected: Vec<f64> = (0..n).filter(|&j| vg[j] == group).map(|j| rest[j]).collect();
        let (lg, ug) = get(bounds_by_component, group).unwrap_or((vlow, vhigh));
        let lo_grid = np_max(selected.iter().map(|s| C_KMS * (wave[0] / s - 1.0)));
        let hi_grid = np_min(selected.iter().map(|s| C_KMS * (wave[wave.len() - 1] / s - 1.0)));
        let bound_lo = py_max(lg, lo_grid);
        let bound_hi = py_min(ug, hi_grid);
        if bound_lo >= bound_hi {
            res.message = "No velocity interval within wavelength grid".into();
            return Ok(res);
        }
        lower.push(bound_lo);
        upper.push(bound_hi);
    }
    lower.extend(std::iter::repeat_n(slow, sfree.len()));
    upper.extend(std::iter::repeat_n(shigh, sfree.len()));
    lower.extend(&ratio_lower);
    upper.extend(&ratio_upper);
    let mut start: Vec<f64> = vfree.iter().map(|&g| get(&starts, g).unwrap_or(v0)).collect();
    start.extend(std::iter::repeat_n(s0, sfree.len()));
    for (&r, &c) in ratio_rows.iter().zip(&ratio_columns) { start.push(mapping[r * nf + c]); }
    // np.minimum(np.maximum(start, lower + 1e-08), upper - 1e-08)
    let npmax = |a: f64, b: f64| if a.is_nan() || a >= b { a } else { b };
    let npmin = |a: f64, b: f64| if a.is_nan() || a <= b { a } else { b };
    let start: Vec<f64> = (0..start.len()).map(|q| npmin(npmax(start[q], lower[q] + 1e-08), upper[q] - 1e-08)).collect();
    let xscale = py_max(np_max(x.iter().copied()) - np_min(x.iter().copied()), 1.0);
    let pb = Problem {
        wave, lsf: lsf_spectrum, rest: rest.clone(), n, vg: vg.clone(), sg: sg.clone(), vfix: vfix.clone(),
        sfix: sfix.clone(), vfree, sfree, mapping, nf, offset, ratio_rows, ratio_columns, nratios, nb, x, y, ey, xscale,
        flux_lower_nsigma: o.flux_lower_nsigma, roots, pixel_step,
    };
    if let Err(msg) = fit_body(&pb, &mut res, &start, &lower, &upper, o.max_nfev, &denominators, npar) {
        res.message = format!("Fit failed: {msg}");
        res.success = false;
    }
    Ok(res)
}

#[allow(clippy::too_many_arguments)]
fn fit_body(pb: &Problem, res: &mut LinkedResult, start: &[f64], lower: &[f64], upper: &[f64], max_nfev: i64,
            denominators: &[usize], npar: usize) -> Result<(), String> {
    let (n, nf, nb, nratios) = (pb.n, pb.nf, pb.nb, pb.nratios);
    let m = pb.x.len();
    let solution: Vec<f64> = if !start.is_empty() {
        if max_nfev <= 0 { return Err("`max_nfev` must be None or positive integer.".into()); }
        let opts = LsqOptions { x_scale_jac: true, max_nfev: Some(max_nfev as usize), ..Default::default() };
        let r = least_squares_opts(|p: &[f64]| pb.linear_solution(p).map(|t| t.1).map_err(LsqError::Fun),
                                   start, lower, upper, &opts)
            .map_err(|e| match e { LsqError::Value(s) | LsqError::LinAlg(s) | LsqError::Fun(s) => s })?;
        res.message = termination_message(r.status).to_string();
        res.success = r.success;
        r.x
    } else {
        res.success = true;
        res.message = "All kinematics fixed".into();
        start.to_vec()
    };
    let (coeffs, residuals, rank, bound_info) = pb.linear_solution(&solution)?;
    if rank != (nf + nb) as i64 {
        res.success = false;
        res.message = "Linearly dependent flux/background columns".into();
        return Ok(());
    }
    let amps = &coeffs[..nf];
    let effective_mapping = pb.flux_map(&solution);
    let fm = matmul(&effective_mapping, n, nf, amps, 1);
    let f: Vec<f64> = fm.iter().zip(&pb.offset).map(|(a, b)| a + b).collect();
    if nratios > 0 {
        let fitted = &solution[solution.len() - nratios..];
        let nsol = solution.len();
        let hit: Vec<i8> = (0..nratios).map(|q| {
            let (lo, hi) = (lower[nsol - nratios + q], upper[nsol - nratios + q]);
            if (fitted[q] - lo).abs() <= 1e-06 { 1 } else if (fitted[q] - hi).abs() <= 1e-06 { 2 } else { 0 }
        }).collect();
        let rb = res.rbound.as_mut().unwrap();
        for (q, &r) in pb.ratio_rows.iter().enumerate() { rb[r] = hit[q]; }
        for (q, &d) in denominators.iter().enumerate() { rb[d] = hit[q]; }
    }
    let (vel, _sig_v) = pb.kinematics(&solution);
    let (prof_all, obs_sigma) = pb.profiles(pb.wave, &solution);
    let gas_model = matmul(&prof_all, pb.wave.len(), n, &f, 1);
    let mut background = vec![0.0; pb.wave.len()];
    if nb >= 1 { for b in background.iter_mut() { *b += coeffs[nf]; } }
    if nb == 2 {
        let mean = np_sum(&pb.x) / m as f64;
        for (b, w) in background.iter_mut().zip(pb.wave) { *b += coeffs[nf + 1] * (w - mean) / pb.xscale; }
    }
    res.model_full = gas_model.iter().zip(&background).map(|(a, b)| a + b).collect();
    res.flux = f.clone();
    res.vel = vel;
    res.disp = obs_sigma;
    res.model = gas_model;
    res.chi2 = if residuals.len() == 1 { residuals[0] * residuals[0] } else { dot0(&residuals, &residuals) };
    res.dof = m as i64 - npar as i64;
    let line_active_of = |active: &[bool]| -> Vec<bool> {
        (0..n).map(|i| (0..nf).any(|c| active[c] && pb.mapping[i * nf + c] != 0.0)).collect()
    };
    let unmapped = |i: usize| pb.mapping[i * nf..(i + 1) * nf].iter().all(|&v| v == 0.0);
    if pb.flux_lower_nsigma.is_some() {
        let mut fb = vec![0i8; n];
        if let Some((lf, uf, active)) = &bound_info {
            let la = line_active_of(active);
            fb = crate::local_candidates::flags_for_flux::flags_for_flux(&f, lf, uf, &la).iter().map(|&v| v as i8).collect();
            for (i, x) in fb.iter_mut().enumerate() { if unmapped(i) { *x = 0; } }
        }
        res.fbound = Some(fb);
    }
    if res.dof > 0 { res.chi2_red = res.chi2 / res.dof as f64; }
    if npar == 0 { return Ok(()); }
    let (a, _) = pb.local_matrices(&solution);
    let ncol = nf + nb;
    let nsol = solution.len();
    let mut derivs: Vec<Vec<f64>> = vec![];
    let step_bounds = |j: usize| {
        let step = 0.0001 * py_max(solution[j].abs(), 1.0);
        let mut hi = solution.clone();
        let mut lo = solution.clone();
        hi[j] = py_min(hi[j] + step, upper[j]);
        lo[j] = py_max(lo[j] - step, lower[j]);
        let delta = hi[j] - lo[j];
        (hi, lo, delta)
    };
    for j in 0..nsol {
        let (hi, lo, delta) = step_bounds(j);
        if delta == 0.0 { derivs.push(vec![0.0; m]); continue; }
        let (ph, _) = pb.profiles(&pb.x, &hi);
        let (pl, _) = pb.profiles(&pb.x, &lo);
        if nratios > 0 && j >= nsol - nratios {
            let (mh, ml) = (pb.flux_map(&hi), pb.flux_map(&lo));
            let dm: Vec<f64> = mh.iter().zip(&ml).map(|(a, b)| a - b).collect();
            let df: Vec<f64> = matmul(&dm, n, nf, amps, 1).iter().map(|v| v / delta).collect();
            let col = matmul(&ph, m, n, &df, 1);
            derivs.push(col.iter().zip(&pb.ey).map(|(v, e)| v / e).collect());
        } else {
            let dp: Vec<f64> = ph.iter().zip(&pl).map(|(a, b)| a - b).collect();
            let col = matmul(&dp, m, n, &f, 1);
            derivs.push(col.iter().zip(&pb.ey).map(|(v, e)| v / delta / e).collect());
        }
    }
    let mut jm = vec![0.0; m * npar];
    for r in 0..m {
        for c in 0..ncol { jm[r * npar + c] = a[r * ncol + c] / pb.ey[r]; }
        for (j, d) in derivs.iter().enumerate() { jm[r * npar + ncol + j] = d[r]; }
    }
    let (sval, vt) = np_svd(&jm, m, npar)?;
    if sval.len() == npar && sval[npar - 1] > sval[0] * 1e-10 {
        let cov = cov_from_svd(&vt, &sval, npar);
        let var_f = if nratios > 0 {
            let mut fj = vec![0.0; n * npar];
            for i in 0..n { fj[i * npar..i * npar + nf].copy_from_slice(&effective_mapping[i * nf..(i + 1) * nf]); }
            for (q, &r) in pb.ratio_rows.iter().enumerate() { fj[r * npar + npar - nratios + q] = amps[pb.ratio_columns[q]]; }
            einsum_ik_kl_il(&fj, n, npar, npar, &cov, 0, npar)
        } else {
            einsum_ik_kl_il(&pb.mapping, n, nf, nf, &cov, 0, npar)
        };
        let clip = |v: f64| if v.is_nan() || v >= 0.0 { v } else { 0.0 };
        res.e_flux = var_f.iter().map(|&v| clip(v).sqrt()).collect();
        for i in 0..n { if pb.mapping[i * nf..(i + 1) * nf].iter().all(|&v| v == 0.0) { res.e_flux[i] = f64::NAN; } }
        let mut dv = vec![0.0; n * nsol];
        let mut ds = vec![0.0; n * nsol];
        for j in 0..nsol {
            let (hi, lo, delta) = step_bounds(j);
            if delta != 0.0 {
                let (vh, _) = pb.kinematics(&hi);
                let (vl, _) = pb.kinematics(&lo);
                let (_, sh) = pb.profiles(&pb.x[..1], &hi);
                let (_, sl) = pb.profiles(&pb.x[..1], &lo);
                for i in 0..n {
                    dv[i * nsol + j] = (vh[i] - vl[i]) / delta;
                    ds[i * nsol + j] = (sh[i] - sl[i]) / delta;
                }
            }
        }
        if nsol > 0 {
            let off = ncol * npar + ncol;
            let ev = einsum_ik_kl_il(&dv, n, nsol, nsol, &cov, off, npar);
            let ed = einsum_ik_kl_il(&ds, n, nsol, nsol, &cov, off, npar);
            res.e_vel = ev.iter().map(|&v| clip(v).sqrt()).collect();
            res.e_disp = ed.iter().map(|&v| clip(v).sqrt()).collect();
            for i in 0..n {
                if pb.vfix.iter().any(|e| e.0 == pb.vg[i]) { res.e_vel[i] = f64::NAN; }
                if pb.sfix.iter().any(|e| e.0 == pb.sg[i]) { res.e_disp[i] = f64::NAN; }
            }
        } else {
            res.e_vel = vec![f64::NAN; n];
            res.e_disp = vec![f64::NAN; n];
        }
    } else {
        res.message.push_str("; joint covariance rank deficient");
    }
    if let Some((_, _, active)) = &bound_info {
        if active.iter().any(|&a| a) {
            let cols: Vec<usize> = (0..npar).filter(|&c| c >= ncol || !active[c]).collect();
            let kc = cols.len();
            let jsub: Vec<f64> = (0..m).flat_map(|r| cols.iter().map(move |&c| (r, c))).map(|(r, c)| jm[r * npar + c]).collect();
            let conditional = crate::flux_lower_bound::coefficient_covariance(&jsub, m, kc).map_err(flb_message)?;
            let la = line_active_of(active);
            let variable: Vec<usize> = (0..n).filter(|&i| !unmapped(i) && !la[i]).collect();
            for &i in &variable { res.e_flux[i] = f64::NAN; }
            if let Some(cond) = conditional {
                let ni = variable.len();
                let clip = |v: f64| if v.is_nan() || v >= 0.0 { v } else { 0.0 };
                // `x[variable][:, mask]` is F-ordered: element (i, q) at i + q*ni
                let var = if nratios > 0 {
                    let mut fj = vec![0.0; n * npar];
                    for i in 0..n { fj[i * npar..i * npar + nf].copy_from_slice(&effective_mapping[i * nf..(i + 1) * nf]); }
                    for (q, &r) in pb.ratio_rows.iter().enumerate() { fj[r * npar + npar - nratios + q] = amps[pb.ratio_columns[q]]; }
                    let mut mf = vec![0.0; ni * kc];
                    for (q, &c) in cols.iter().enumerate() { for (t, &i) in variable.iter().enumerate() { mf[t + q * ni] = fj[i * npar + c]; } }
                    einsum_ik_kl_il_strided(&mf, ni, kc, 1, ni, &cond, 0, kc)
                } else {
                    let fcols: Vec<usize> = (0..nf).filter(|&c| !active[c]).collect();
                    let kf = fcols.len();
                    let mut mf = vec![0.0; ni * kf];
                    for (q, &c) in fcols.iter().enumerate() { for (t, &i) in variable.iter().enumerate() { mf[t + q * ni] = pb.mapping[i * nf + c]; } }
                    einsum_ik_kl_il_strided(&mf, ni, kf, 1, ni.max(1), &cond, 0, kc)
                };
                for (t, &i) in variable.iter().enumerate() { res.e_flux[i] = clip(var[t]).sqrt(); }
            }
        }
    }
    Ok(())
}
