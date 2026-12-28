"""Replay scipy.optimize.least_squares (trf, 2-point, bounds) against src/lsq_trf.rs.

Problems are Gaussian+line fits to real segments of the LVM frame
tests/reference/_examples/data/m_lvmSCFrame-00006109.fits, with varied starts, tight/loose and
half-infinite bounds, starts on the bounds, a rank-deficient parameter, n=1, m=1, and residual
functions that return non-finite values in parts of parameter space. The complete sequence of
evaluated points (VectorFunction caching included), x, cost, residuals, status, nfev and njev
are compared bit for bit, as are error messages.
"""
import math
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.optimize import least_squares

from check_wls import native_driver

ROOT = Path(__file__).resolve().parents[2]


def _exp(a):
    # libm exp elementwise (the residual function is test scaffolding, not the code under test)
    return np.array([math.exp(v) for v in a])


def model(kind, p, w):
    if kind == 0:   # gaussian + linear continuum
        z = (w - p[1]) / p[2]
        return p[0] * _exp(-0.5 * (z * z)) + p[3] + p[4] * (w - w[0])
    if kind == 1:   # same with an extra parameter that has no effect (rank deficient)
        z = (w - p[1]) / p[2]
        return p[0] * _exp(-0.5 * (z * z)) + p[3] + 0.0 * p[4]
    if kind == 2:   # single scale
        return p[0] * np.ones_like(w)
    if kind == 3:   # sqrt makes residuals NaN for negative p[2]
        z = (w - p[1]) / np.sqrt(p[2])
        return p[0] * _exp(-0.5 * (z * z)) + p[3]
    if kind == 4:   # rugged 1-parameter landscape (drives max_nfev)
        return np.array([math.sin(40.0 * p[0]) * 3.0 + p[0] for _ in w]) + 0.01 * w
    raise ValueError


def main():
    with fits.open(ROOT / "tests/reference/_examples/data/m_lvmSCFrame-00006109.fits") as h:
        frame = np.asarray(h[0].data, dtype=np.float64)
    gen = np.random.default_rng(2212)
    stream, want, texts, cases = [], [], [], 0
    statuses, nonfinite = {}, [0]
    # (x_scale='jac', max_nfev or 0 = None, common ftol=xtol=gtol or 0 = defaults)
    configs = [(0, 0, 0), (1, 0, 0), (1, 7, 0), (0, 5, 0), (1, 90, 1e-6), (1, 65, 1e-5)]
    for cfg_i, trial in [(c, t) for c in range(len(configs)) for t in range(60)]:
        xsj, mnf, tol = configs[cfg_i]
        if cfg_i:
            gen = np.random.default_rng(2212 + 1000 * cfg_i + trial)
        kind = [0, 0, 1, 2, 3, 0][trial % 6] if trial < 48 else (4 if trial % 2 else 3)
        m = 1 if trial == 11 else int(gen.integers(12, 90))
        c0 = int(gen.integers(0, frame.shape[1] - m))
        w = 3600.0 + 0.5 * np.arange(c0, c0 + m)
        y = frame[trial % 2, c0:c0 + m].copy()
        e = np.abs(y) * 0.05 + 0.3
        amp = float(np.max(y) - np.median(y))
        cen = float(w[np.argmax(y)])
        if kind in (2, 4):
            x0 = np.array([gen.uniform(-3, 3)]); lb = np.array([-10.0]); ub = np.array([10.0])
        else:
            x0 = np.array([amp * gen.uniform(0.3, 1.5), cen + gen.uniform(-1, 1), gen.uniform(0.6, 3.0),
                           float(np.median(y)), 0.0][: 5 if kind != 3 else 4])
            lb = np.array([0.0, cen - 4, 0.3, -np.inf, -1.0][: x0.size])
            ub = np.array([max(amp, 1.0) * 3, cen + 4, 6.0, np.inf, 1.0][: x0.size])
            if trial % 5 == 1: x0[0] = lb[0]
            if trial % 5 == 2: x0[2] = ub[2]
            if kind == 3: lb[2] = -1.0
            if kind == 3 and trial >= 48: x0[2] = -0.5      # non-finite initial residuals
            if trial % 7 == 3: lb, ub = lb + 0.0, np.where(np.isinf(ub), ub, ub * 1.0001)
            if trial == 17: x0[1] = ub[1] + 1.0          # infeasible start
            if trial == 23: lb[2] = ub[2]                # lb >= ub
        hist = []

        def fun(p, kind=kind, w=w, y=y, e=e):
            hist.append(np.array(p, float))
            with np.errstate(all="ignore"):
                r = (model(kind, p, w) - y) / e
            nonfinite[0] += not np.all(np.isfinite(r))
            return r
        try:
            with np.errstate(all="ignore"):
                kw = dict(ftol=tol, xtol=tol, gtol=tol) if tol else {}
                r = least_squares(fun, x0, bounds=(lb, ub), verbose=0, x_scale=("jac" if xsj else None),
                                  max_nfev=(mnf or None), **kw)
            statuses[int(r.status)] = statuses.get(int(r.status), 0) + 1
            res = [0.0, *r.x, r.cost, *r.fun, r.status, r.nfev, r.njev, float(r.success), *np.asarray(r.jac).ravel()]
        except ValueError as ex:
            texts.append(str(ex)); res = [1.0]
        except np.linalg.LinAlgError as ex:
            texts.append(str(ex)); res = [2.0]
        cases += 1
        n = x0.size
        stream += [kind, m, n, xsj, mnf, tol, *w, *y, *e, *x0, *lb, *ub]
        want += [len(hist), *np.ravel(hist), *res]
    with native_driver(None, DRIVER) as run:
        raw = run(np.array(stream, float).tobytes())
    nb = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nb].decode().split("\x00")[:-1] if nb else []
    got = np.frombuffer(raw[8 + nb:], dtype=float)
    want = np.array(want, float)
    assert got_texts == texts, (got_texts, texts)
    if got.size != want.size or (bad := np.flatnonzero((got.view("u8") != want.view("u8"))
                                                       & ~(np.isnan(got) & np.isnan(want)))).size:
        k = min(got.size, want.size)
        b = np.flatnonzero(got[:k].view("u8") != want[:k].view("u8"))
        print("size", got.size, want.size, "first mismatch", b[:1], want[b[:1]], got[b[:1]])
        sys.exit(1)
    print(f"{cases} least_squares(trf) problems on real spectra (x_scale None/'jac', max_nfev None/7/5/90/65, tolerances 1e-8/1e-6/1e-5, incl. result.jac) matched bit-exactly "
          f"({want.size} values incl. every evaluated point; {len(texts)} error messages; "
          f"status counts {dict(sorted(statuses.items()))}; {nonfinite[0]} non-finite residual evaluations)")


DRIVER = r"""
use lvmdap_rs::lsq_trf::*; use std::io::{Read, Write};
fn model(kind: i64, p: &[f64], w: &[f64]) -> Vec<f64> {
    w.iter().map(|&x| match kind {
        0 => { let z = (x - p[1]) / p[2]; p[0] * (-0.5 * (z * z)).exp() + p[3] + p[4] * (x - w[0]) }
        1 => { let z = (x - p[1]) / p[2]; p[0] * (-0.5 * (z * z)).exp() + p[3] + 0.0 * p[4] }
        2 => p[0] * 1.0,
        4 => (40.0 * p[0]).sin() * 3.0 + p[0] + 0.01 * x,
        _ => { let z = (x - p[1]) / p[2].sqrt(); p[0] * (-0.5 * (z * z)).exp() + p[3] }
    }).collect()
}
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o, mut t) = (0usize, Vec::<f64>::new(), String::new());
    let take = |n: usize, i: &mut usize| { let s = v[*i..*i + n].to_vec(); *i += n; s };
    while i < v.len() {
        let h = take(6, &mut i); let (kind, m, n) = (h[0] as i64, h[1] as usize, h[2] as usize);
        let mut opts = LsqOptions { x_scale_jac: h[3] != 0.0, max_nfev: if h[4] != 0.0 { Some(h[4] as usize) } else { None }, ..Default::default() };
        if h[5] != 0.0 { opts.ftol = h[5]; opts.xtol = h[5]; opts.gtol = h[5]; }
        let w = take(m, &mut i); let y = take(m, &mut i); let e = take(m, &mut i);
        let x0 = take(n, &mut i); let lb = take(n, &mut i); let ub = take(n, &mut i);
        let mut hist: Vec<Vec<f64>> = vec![];
        let r = least_squares_opts(|p: &[f64]| { hist.push(p.to_vec());
            Ok(model(kind, p, &w).iter().zip(&y).zip(&e).map(|((a, b), c)| (a - b) / c).collect()) }, &x0, &lb, &ub, &opts);
        o.push(hist.len() as f64); for h in &hist { o.extend(h); }
        match r {
            Ok(r) => { o.push(0.0); o.extend(&r.x); o.push(r.cost); o.extend(&r.fun);
                       o.extend([r.status as f64, r.nfev as f64, r.njev as f64, r.success as i32 as f64]); o.extend(&r.jac); }
            Err(LsqError::Value(s)) => { t.push_str(&s); t.push('\0'); o.push(1.0) }
            Err(LsqError::LinAlg(s)) => { t.push_str(&s); t.push('\0'); o.push(2.0) }
            Err(LsqError::Fun(_)) => o.push(3.0),
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
