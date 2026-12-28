//! NumPy 2.3 `Legendre.fit(x, y, deg).convert()` and its evaluation, plus the Legendre branch of
//! `dap_tools.median_fit_spectrum`.
//!
//! `convert()` evaluates the fitted series on the mapped identity *series* with `legval`'s Clenshaw recurrence,
//! so the arithmetic is NumPy's series arithmetic (`legadd`, `legsub`, `legmul`, `legmulx`, each trimming its
//! inputs with `trimseq`). This module replays each of those operations in the same order and with the same
//! scalar/series dispatch Python uses: `np.float64 (op) Legendre` defers to `Legendre.__r*__`.
use crate::synthesis::np_lstsq;

fn trimseq(mut v: Vec<f64>) -> Vec<f64> {
    if v.is_empty() || *v.last().unwrap() != 0.0 { return v; }
    let mut i = v.len() - 1;
    loop { if v[i] != 0.0 || i == 0 { break; } i -= 1; }
    v.truncate(i + 1);
    v
}

/// `legadd(c1, c2)` (`pu._add`).
fn legadd(c1: &[f64], c2: &[f64]) -> Vec<f64> {
    let (mut a, mut b) = (trimseq(c1.to_vec()), trimseq(c2.to_vec()));
    if a.len() > b.len() { for k in 0..b.len() { a[k] += b[k]; } trimseq(a) } else { for k in 0..a.len() { b[k] += a[k]; } trimseq(b) }
}

/// `legsub(c1, c2)` (`pu._sub`).
fn legsub(c1: &[f64], c2: &[f64]) -> Vec<f64> {
    let (mut a, b) = (trimseq(c1.to_vec()), trimseq(c2.to_vec()));
    if a.len() > b.len() { for k in 0..b.len() { a[k] -= b[k]; } trimseq(a) } else {
        let mut nb: Vec<f64> = b.iter().map(|x| -x).collect();
        for k in 0..a.len() { nb[k] += a[k]; }
        trimseq(nb)
    }
}

/// `legmulx(c)`.
fn legmulx(c: &[f64]) -> Vec<f64> {
    let c = trimseq(c.to_vec());
    if c.len() == 1 && c[0] == 0.0 { return c; }
    let mut prd = vec![0.0; c.len() + 1];
    prd[0] = c[0] * 0.0;
    prd[1] = c[0];
    for i in 1..c.len() {
        let (j, k) = (i + 1, i - 1);
        let s = (i + j) as f64;
        prd[j] = (c[i] * j as f64) / s;
        prd[k] += (c[i] * i as f64) / s;
    }
    prd
}

fn scal(v: &[f64], k: f64) -> Vec<f64> { v.iter().map(|x| x * k).collect() }

/// `legmul(c1, c2)`.
fn legmul(c1: &[f64], c2: &[f64]) -> Vec<f64> {
    let (a, b) = (trimseq(c1.to_vec()), trimseq(c2.to_vec()));
    let (c, xs) = if a.len() > b.len() { (b, a) } else { (a, b) };
    let (c0, c1) = if c.len() == 1 {
        (scal(&xs, c[0]), vec![0.0])
    } else if c.len() == 2 {
        (scal(&xs, c[0]), scal(&xs, c[1]))
    } else {
        let mut nd = c.len();
        let mut c0 = scal(&xs, c[c.len() - 2]);
        let mut c1 = scal(&xs, c[c.len() - 1]);
        for i in 3..=c.len() {
            let tmp = c0;
            nd -= 1;
            let t: Vec<f64> = c1.iter().map(|x| (x * (nd - 1) as f64) / nd as f64).collect();
            c0 = legsub(&scal(&xs, c[c.len() - i]), &t);
            let m: Vec<f64> = legmulx(&c1).iter().map(|x| (x * (2 * nd - 1) as f64) / nd as f64).collect();
            c1 = legadd(&tmp, &m);
        }
        (c0, c1)
    };
    legadd(&c0, &legmulx(&c1))
}

/// A value in `legval`'s recurrence when `x` is a Legendre series: a float64 scalar or a series.
#[derive(Clone)]
enum V { S(f64), P(Vec<f64>) }

fn vmul(a: &V, b: &V) -> V {
    match (a, b) {
        (V::S(x), V::S(y)) => V::S(x * y),
        (V::S(x), V::P(p)) => V::P(legmul(&[*x], p)),
        (V::P(p), V::S(y)) => V::P(legmul(p, &[*y])),
        (V::P(p), V::P(q)) => V::P(legmul(p, q)),
    }
}
fn vadd(a: &V, b: &V) -> V {
    match (a, b) {
        (V::S(x), V::S(y)) => V::S(x + y),
        (V::S(x), V::P(p)) => V::P(legadd(&[*x], p)),
        (V::P(p), V::S(y)) => V::P(legadd(p, &[*y])),
        (V::P(p), V::P(q)) => V::P(legadd(p, q)),
    }
}
fn vsub(a: &V, b: &V) -> V {
    match (a, b) {
        (V::S(x), V::S(y)) => V::S(x - y),
        (V::S(x), V::P(p)) => V::P(legsub(&[*x], p)),
        (V::P(p), V::S(y)) => V::P(legsub(p, &[*y])),
        (V::P(p), V::P(q)) => V::P(legsub(p, q)),
    }
}

/// `legval(x, c)` for a series argument `x`.
fn legval_series(x: &[f64], c: &[f64]) -> Vec<f64> {
    let xv = V::P(x.to_vec());
    let (c0, c1) = if c.len() == 1 {
        (V::S(c[0]), V::S(0.0))
    } else if c.len() == 2 {
        (V::S(c[0]), V::S(c[1]))
    } else {
        let mut nd = c.len();
        let mut c0 = V::S(c[c.len() - 2]);
        let mut c1 = V::S(c[c.len() - 1]);
        for i in 3..=c.len() {
            let tmp = c0;
            nd -= 1;
            c0 = vsub(&V::S(c[c.len() - i]), &vmul(&c1, &V::S((nd - 1) as f64 / nd as f64)));
            c1 = vadd(&tmp, &vmul(&vmul(&c1, &xv), &V::S((2 * nd - 1) as f64 / nd as f64)));
        }
        (c0, c1)
    };
    match vadd(&c0, &vmul(&c1, &xv)) { V::P(p) => p, V::S(s) => vec![s] }
}

/// `legval(x, c)` for an array argument (elementwise Clenshaw).
pub fn legval(x: &[f64], c: &[f64]) -> Vec<f64> {
    x.iter().map(|&xv| {
        if c.len() == 1 { return c[0] + 0.0 * xv; }
        if c.len() == 2 { return c[0] + c[1] * xv; }
        let mut nd = c.len();
        let (mut c0, mut c1) = (c[c.len() - 2], c[c.len() - 1]);
        for i in 3..=c.len() {
            let tmp = c0;
            nd -= 1;
            c0 = c[c.len() - i] - c1 * ((nd - 1) as f64 / nd as f64);
            c1 = tmp + c1 * xv * ((2 * nd - 1) as f64 / nd as f64);
        }
        c0 + c1 * xv
    }).collect()
}

fn mapparms(old: (f64, f64), new: (f64, f64)) -> (f64, f64) {
    let oldlen = old.1 - old.0;
    let newlen = new.1 - new.0;
    ((old.1 * new.0 - old.0 * new.1) / oldlen, newlen / oldlen)
}

/// `mapparms(domain, [-1, 1])` when the domain is a float32 array (`Legendre.fit` on float32 `x`): `oldlen` is a
/// float32 difference; the products with the float64 window and the quotients are float64.
fn mapparms_dom32(old: (f32, f32)) -> (f64, f64) {
    let oldlen = (old.1 - old.0) as f64;
    ((old.1 as f64 * -1.0 - old.0 as f64 * 1.0) / oldlen, 2.0 / oldlen)
}

/// `Legendre.fit(x, y, deg)` for float32 `x` and `y` → (coefficients, float32 domain). `getdomain` keeps float32
/// (`np.common_type`); `mapdomain` with float64 `off`/`scl` promotes `x` to float64, so the Vandermonde matrix and
/// `lstsq` are float64 (rcond from float64 eps), as in `legendre_fit`.
pub fn legendre_fit_f32(x: &[f32], y: &[f32], deg: i64) -> Result<(Vec<f64>, (f32, f32)), String> {
    if x.is_empty() { return Err("TypeError: expected non-empty vector for x".into()); }
    let nan = x.iter().any(|v| v.is_nan());
    let mut d0 = if nan { f32::NAN } else { x.iter().copied().fold(f32::INFINITY, f32::min) };
    let mut d1 = if nan { f32::NAN } else { x.iter().copied().fold(f32::NEG_INFINITY, f32::max) };
    if d0 == d1 { d0 -= 1.0; d1 += 1.0; }
    let (off, scl) = mapparms_dom32((d0, d1));
    let xn: Vec<f64> = x.iter().map(|&v| off + scl * v as f64 + 0.0).collect();
    let y64: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    let (c, _) = legendre_fit_mapped(&xn, &y64, deg)?;
    Ok((c, (d0, d1)))
}

/// `Legendre(coef, domain32, [-1, 1]).convert()` for a float32 domain.
pub fn legendre_convert_dom32(coef: &[f64], domain: (f32, f32)) -> Vec<f64> {
    let (ioff, iscl) = mapparms((-1.0, 1.0), (-1.0, 1.0));
    let ident = if iscl != 0.0 { vec![ioff, iscl] } else { vec![ioff] };
    let (off, scl) = mapparms_dom32(domain);
    let arg = legadd(&[off], &legmul(&[scl], &ident));
    legval_series(&arg, coef)
}

/// `Legendre.fit(x, y, deg)` → (coefficients, domain); window [-1, 1].
pub fn legendre_fit(x: &[f64], y: &[f64], deg: i64) -> Result<(Vec<f64>, (f64, f64)), String> {
    if x.is_empty() { return Err("TypeError: expected non-empty vector for x".into()); }
    // pu.getdomain: (x.min(), x.max()), NaN-propagating
    let nan = x.iter().any(|v| v.is_nan());
    let mut d0 = if nan { f64::NAN } else { x.iter().copied().fold(f64::INFINITY, f64::min) };
    let mut d1 = if nan { f64::NAN } else { x.iter().copied().fold(f64::NEG_INFINITY, f64::max) };
    if d0 == d1 { d0 -= 1.0; d1 += 1.0; }
    let (off, scl) = mapparms((d0, d1), (-1.0, 1.0));
    let xn: Vec<f64> = x.iter().map(|&v| off + scl * v + 0.0).collect();
    let (c, _) = legendre_fit_mapped(&xn, y, deg)?;
    Ok((c, (d0, d1)))
}

/// `polyutils._fit` on the window-mapped `x` (float64): Legendre Vandermonde, column scaling, `lstsq`.
fn legendre_fit_mapped(xn: &[f64], y: &[f64], deg: i64) -> Result<(Vec<f64>, ()), String> {
    if deg < 0 { return Err("ValueError: expected deg >= 0".into()); }
    if xn.len() != y.len() { return Err("TypeError: expected x and y to have same length".into()); }
    let deg = deg as usize;
    let m = xn.len();
    let order = deg + 1;
    let mut v = vec![vec![0.0; m]; order];
    for j in 0..m { v[0][j] = xn[j] * 0.0 + 1.0; }
    if deg > 0 {
        v[1] = xn.to_vec();
        for i in 2..=deg { for j in 0..m {
            v[i][j] = (v[i - 1][j] * xn[j] * (2 * i - 1) as f64 - v[i - 2][j] * (i - 1) as f64) / i as f64;
        } }
    }
    let rcond = m as f64 * f64::EPSILON;
    let scl: Vec<f64> = v.iter().map(|row| {
        let sq: Vec<f64> = row.iter().map(|a| a * a).collect();
        let s = crate::npcompat::np_sum(&sq).sqrt();
        if s == 0.0 { 1.0 } else { s }
    }).collect();
    let mut a = vec![0.0; m * order];
    for j in 0..m { for i in 0..order { a[j * order + i] = v[i][j] / scl[i]; } }
    let yy: Vec<f64> = y.iter().map(|v| v + 0.0).collect();
    let (c, _rank) = np_lstsq(&a, m, order, &yy, rcond).ok_or("LinAlgError: SVD did not converge in Linear Least Squares")?;
    Ok((c.iter().zip(&scl).map(|(c, s)| c / s).collect(), ()))
}

/// `Legendre(coef, domain, [-1, 1]).convert()` → coefficients on domain = window = [-1, 1].
pub fn legendre_convert(coef: &[f64], domain: (f64, f64)) -> Vec<f64> {
    // identity(domain=[-1,1], window=[-1,1]) = legline(off, scl)
    let (ioff, iscl) = mapparms((-1.0, 1.0), (-1.0, 1.0));
    let ident = if iscl != 0.0 { vec![ioff, iscl] } else { vec![ioff] };
    // __call__: mapdomain(identity, domain, window) = off + scl * identity (series arithmetic)
    let (off, scl) = mapparms(domain, (-1.0, 1.0));
    let arg = legadd(&[off], &legmul(&[scl], &ident));
    legval_series(&arg, coef)
}

/// Evaluate a converted Legendre series (domain = window = [-1, 1]) at `x`.
pub fn legendre_call_unit(coef: &[f64], x: &[f64]) -> Vec<f64> {
    let (off, scl) = mapparms((-1.0, 1.0), (-1.0, 1.0));
    let arg: Vec<f64> = x.iter().map(|&v| off + scl * v).collect();
    legval(&arg, coef)
}

/// `dap_tools.median_fit_spectrum(wave, spec, dw, method, degree, spline_k, spline_s=0, min_points_bin)`.
#[allow(clippy::too_many_arguments)]
pub fn median_fit_spectrum(wave: &[f64], spec: &[f64], dw: f64, method: &str, degree: i64, spline_k: usize, spline_s: f64,
                           min_points_bin: usize) -> Result<Vec<f64>, String> {
    if wave.len() != spec.len() { return Err("ValueError: `wave` and `spec` must be 1D arrays with the same length.".into()); }
    let m = method.to_lowercase();
    if m == "spline" {
        if spline_s != 0.0 { return Err("Unsupported: UnivariateSpline smoothing (s > 0) not ported".into()); }
        return crate::decompose::median_fit_spectrum_spline(wave, spec, dw, spline_k, min_points_bin);
    }
    let (xn, yn) = match crate::decompose::median_nodes(wave, spec, dw, min_points_bin)? {
        Some(v) => v,
        None => return Ok(vec![f64::NAN; wave.len()]),
    };
    if m != "legendre" { return Err("ValueError: `method` must be 'legendre' or 'spline'.".into()); }
    let deg = degree.min(xn.len() as i64 - 1);
    let x0 = xn.iter().copied().fold(f64::INFINITY, f64::min);
    let x1 = xn.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let xnn: Vec<f64> = xn.iter().map(|&v| 2.0 * (v - x0) / (x1 - x0) - 1.0).collect();
    let wn: Vec<f64> = wave.iter().map(|&v| 2.0 * (v - x0) / (x1 - x0) - 1.0).collect();
    let (coef, dom) = legendre_fit(&xnn, &yn, deg)?;
    let poly = legendre_convert(&coef, dom);
    Ok(legendre_call_unit(&poly, &wn))
}

/// `dap_tools.stddev_fit_spectrum(wave, spec, dw, method, degree, spline_k, spline_s, min_points_bin,
/// return_nodes)`: `median_fit_spectrum` with `np.nanstd` of `w[m]` and `s[m]` in place of the medians.
/// Returns `(trend, x_nodes, y_nodes)`. Non-increasing nodes give the UnivariateSpline ValueErrors, as in Python.
pub fn stddev_fit_spectrum(wave: &[f64], spec: &[f64], dw: f64, method: &str, degree: i64, spline_k: i64, spline_s: f64,
                           min_points_bin: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    if wave.len() != spec.len() { return Err("ValueError: `wave` and `spec` must be 1D arrays with the same length.".into()); }
    if dw <= 0.0 { return Err("ValueError: `dw` must be > 0.".into()); }
    let nan = || vec![f64::NAN; wave.len()];
    let finite: Vec<usize> = (0..wave.len()).filter(|&i| wave[i].is_finite() && spec[i].is_finite()).collect();
    if finite.len() < 2 { return Ok((nan(), vec![], vec![])); }
    let wf: Vec<f64> = finite.iter().map(|&i| wave[i]).collect();
    let idx: Vec<usize> = crate::np_argsort::np_argsort_f64(&wf).into_iter().map(|k| finite[k]).collect();
    let w: Vec<f64> = idx.iter().map(|&i| wave[i]).collect();
    let s: Vec<f64> = idx.iter().map(|&i| spec[i]).collect();
    let wmin = w.iter().copied().fold(f64::INFINITY, f64::min);
    let wmax = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut bins = crate::decompose::np_arange(wmin, wmax + dw, dw);
    if bins.len() < 2 { bins = vec![wmin, wmax + 1e-06]; }
    let (mut xn, mut yn) = (Vec::new(), Vec::new());
    for i in 0..bins.len() - 1 {
        let sel: Vec<usize> = (0..w.len()).filter(|&q| w[q] >= bins[i] && w[q] < bins[i + 1]).collect();
        if sel.len() >= min_points_bin {
            // np.nanstd of an empty selection (min_points_bin = 0) is NaN (RuntimeWarning)
            xn.push(crate::elines::nanstd_ddof(&sel.iter().map(|&q| w[q]).collect::<Vec<_>>(), 0));
            yn.push(crate::elines::nanstd_ddof(&sel.iter().map(|&q| s[q]).collect::<Vec<_>>(), 0));
        }
    }
    if xn.len() < 2 { return Ok((nan(), xn, yn)); }
    let m = method.to_lowercase();
    let trend = if m == "legendre" {
        let deg = degree.min(xn.len() as i64 - 1);
        let x0 = xn.iter().copied().fold(f64::INFINITY, |a, b| if b < a || b.is_nan() { b } else { a });
        let x1 = xn.iter().copied().fold(f64::NEG_INFINITY, |a, b| if b > a || b.is_nan() { b } else { a });
        let xnn: Vec<f64> = xn.iter().map(|&v| 2.0 * (v - x0) / (x1 - x0) - 1.0).collect();
        let wn: Vec<f64> = wave.iter().map(|&v| 2.0 * (v - x0) / (x1 - x0) - 1.0).collect();
        let (coef, dom) = legendre_fit(&xnn, &yn, deg)?;
        let poly = legendre_convert(&coef, dom);
        legendre_call_unit(&poly, &wn)
    } else if m == "spline" {
        let k = spline_k.min(xn.len() as i64 - 1).max(1) as usize;
        if spline_s != 0.0 { return Err("Unsupported: UnivariateSpline smoothing (s > 0) not ported".into()); }
        // UnivariateSpline.validate_input with s = 0: only the strict test
        if xn.windows(2).any(|p| !(p[1] - p[0] > 0.0)) { return Err("ValueError: x must be strictly increasing if s = 0".into()); }
        let spl = crate::fitpack::curfit_interpolating(&xn, &yn, k);
        crate::fitpack::splev(&spl, wave)
    } else {
        return Err("ValueError: `method` must be 'legendre' or 'spline'.".into());
    };
    Ok((trend, xn, yn))
}
