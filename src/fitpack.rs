//! Exact translation of the FITPACK routines that SciPy 1.17 `UnivariateSpline(x, y, k, s=0)` and its
//! evaluation reach: `fpcurf` (iopt = 0, s = 0, interpolating branch), `fpbspl`, `fpgivs`, `fprota`, `fpback` and
//! `splev` (ext = 0). Arrays use 1-based indices (element 0 unused) to mirror the Fortran.

/// `fpbspl(t, n, k, x, l, h)`: the k+1 non-zero B-splines at `x` with `t(l) <= x < t(l+1)`.
fn fpbspl(t: &[f64], k: usize, x: f64, l: usize, h: &mut [f64; 21]) {
    let mut hh = [0.0f64; 20];
    h[1] = 1.0;
    for j in 1..=k {
        for i in 1..=j {
            hh[i] = h[i];
        }
        h[1] = 0.0;
        for i in 1..=j {
            let li = l + i;
            let lj = li - j;
            if t[li] == t[lj] {
                h[i + 1] = 0.0;
                continue;
            }
            let f = hh[i] / (t[li] - t[lj]);
            h[i] = h[i] + f * (t[li] - x);
            h[i + 1] = f * (x - t[lj]);
        }
    }
}

/// `fpgivs(piv, ww, cos, sin)`; returns (cos, sin) and updates `ww`.
fn fpgivs(piv: f64, ww: &mut f64) -> (f64, f64) {
    let store = piv.abs();
    let mut dd = f64::NAN; // Fortran leaves dd undefined when neither branch applies (NaN input)
    if store >= *ww {
        let r = *ww / piv;
        dd = store * (1.0 + r * r).sqrt();
    }
    if store < *ww {
        let r = piv / *ww;
        dd = *ww * (1.0 + r * r).sqrt();
    }
    let cos = *ww / dd;
    let sin = piv / dd;
    *ww = dd;
    (cos, sin)
}

/// `fprota(cos, sin, a, b)`.
fn fprota(cos: f64, sin: f64, a: &mut f64, b: &mut f64) {
    let stor1 = *a;
    let stor2 = *b;
    *b = cos * stor2 + sin * stor1;
    *a = cos * stor1 - sin * stor2;
}

/// Result of `fpcurf0` (SciPy's wrapper of `fpcurf` with iopt = 0).
#[derive(Clone, Debug)]
pub struct Spline {
    pub t: Vec<f64>, // 0-based copy of t(1..n)
    pub c: Vec<f64>, // 0-based copy of c(1..n)
    pub k: usize,
    pub fp: f64,
    pub ier: i32,
}

/// `fpcurf` for iopt = 0, s = 0, unit weights, xb = x[0], xe = x[m-1], nest = m + k + 1.
pub fn curfit_interpolating(x: &[f64], y: &[f64], k: usize) -> Spline {
    let m = x.len();
    let k1 = k + 1;
    let k2 = k1 + 1;
    let nest = m + k + 1;
    let nmin = 2 * k1;
    let nmax = m + k1;
    let n = nmax;
    let (xb, xe) = (x[0], x[m - 1]);
    let xx = |i: usize| x[i - 1];
    let yy = |i: usize| y[i - 1];
    let mut t = vec![0.0f64; nest + 1];
    let mut c = vec![0.0f64; nest + 1];
    let mut z = vec![0.0f64; nest + 1];
    let mut a = vec![vec![0.0f64; k1 + 1]; nest + 1];
    let mut ier = 0i32;
    // interior knots
    let mk1 = m - k1;
    if mk1 != 0 {
        let k3 = k / 2;
        let mut i = k2;
        let mut j = k3 + 2;
        if k3 * 2 == k {
            for _ in 0..mk1 {
                t[i] = (xx(j) + xx(j - 1)) * 0.5;
                i += 1;
                j += 1;
            }
        } else {
            for _ in 0..mk1 {
                t[i] = xx(j);
                i += 1;
                j += 1;
            }
        }
    }
    // first (and only) pass of the iteration loop
    if n == nmin {
        ier = -2;
    }
    let nk1 = n - k1;
    let mut i = n;
    for _ in 1..=k1 {
        t[i] = xe;
        i -= 1;
    }
    for j in 1..=k1 {
        t[j] = xb;
    }
    let mut fp = 0.0f64;
    let mut l = k1;
    let mut h = [0.0f64; 21];
    for it in 1..=m {
        let xi = xx(it);
        let wi = 1.0f64;
        let mut yi = yy(it) * wi;
        while !(xi < t[l + 1] || l == nk1) {
            l += 1;
        }
        fpbspl(&t, k, xi, l, &mut h);
        for v in h.iter_mut().take(k1 + 1).skip(1) {
            *v = *v * wi;
        }
        let mut j = l - k1;
        for i in 1..=k1 {
            j += 1;
            let piv = h[i];
            if piv == 0.0 {
                continue;
            }
            let (cos, sin) = fpgivs(piv, &mut a[j][1]);
            fprota(cos, sin, &mut yi, &mut z[j]);
            if i == k1 {
                break;
            }
            let mut i2 = 1;
            for i1 in i + 1..=k1 {
                i2 += 1;
                let mut hv = h[i1];
                fprota(cos, sin, &mut hv, &mut a[j][i2]);
                h[i1] = hv;
            }
        }
        fp = fp + yi * yi;
    }
    // fpback(a, z, nk1, k1, c, nest)
    let nb = nk1;
    let kb1 = k1 - 1;
    c[nb] = z[nb] / a[nb][1];
    let mut i = nb as isize - 1;
    if i != 0 {
        for j in 2..=nb {
            let iu = i as usize;
            let mut store = z[iu];
            let i1 = if j <= kb1 { j - 1 } else { kb1 };
            let mut mm = iu;
            for l in 1..=i1 {
                mm += 1;
                store = store - c[mm] * a[iu][l + 1];
            }
            c[iu] = store / a[iu][1];
            i -= 1;
        }
    }
    // fpms = fp - s with s = 0 and acc = tol*s = 0: |fpms| < acc and fpms < 0 cannot hold, and n == nmax,
    // so fpcurf exits through label 430 with ier = -1 (an interpolating spline)
    let _ = ier;
    ier = -1;
    Spline { t: t[1..=n].to_vec(), c: c[1..=n].to_vec(), k, fp, ier }
}

/// `splev(t, n, c, k, x, m, e=0)`.
pub fn splev(s: &Spline, x: &[f64]) -> Vec<f64> {
    let n = s.t.len();
    let k = s.k;
    let mut t = vec![0.0f64; n + 1];
    t[1..].copy_from_slice(&s.t);
    let mut c = vec![0.0f64; n + 1];
    c[1..].copy_from_slice(&s.c);
    let k1 = k + 1;
    let k2 = k1 + 1;
    let nk1 = n - k1;
    let mut l = k1;
    let mut l1 = l + 1;
    let mut h = [0.0f64; 21];
    x.iter()
        .map(|&arg| {
            // e = 0: extrapolate with the end polynomials
            while !(arg >= t[l] || l1 == k2) {
                l1 = l;
                l -= 1;
            }
            while !(arg < t[l1] || l == nk1) {
                l = l1;
                l1 = l + 1;
            }
            fpbspl(&t, k, arg, l, &mut h);
            let mut sp = 0.0f64;
            let mut ll = l - k1;
            for j in 1..=k1 {
                ll += 1;
                sp = sp + c[ll] * h[j];
            }
            sp
        })
        .collect()
}
