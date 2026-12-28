"""Direct replay of lvmdap.flux_lower_bound and scipy.optimize.lsq_linear(method='bvls') on real LVM spectra.

Design matrices are error-weighted Gaussian line profiles (strong-line clusters, close blends and empty windows)
on real binned-SFrame fibres in DAP units, as reconstruct_pm_from_strong and the linked fitters build them; the
right-hand sides are the real (continuum-subtracted) spectra. Lower bounds come from line_limits for several
nsigma; lsq_linear is also called directly with two-sided bounds and small max_iter so that every termination
status, the unconstrained shortcut and the BVLS phase-2 loop are exercised. Compared bit for bit: x, fun, cost,
optimality, active_mask, nit, status, message, success, plus coefficient_covariance and all error messages.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames

CLUSTERS = [[6548.05, 6562.85, 6583.45], [6716.44, 6730.82], [3726.03, 3728.82], [4958.91, 5006.84], [4861.36],
            [5200.0, 5203.0, 5207.0], [7135.8, 7136.5]]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np, "lsq_linear": lsq_linear}
    reference(ref, "lvmdap/flux_lower_bound.py", {"line_limits", "bounded_coefficients", "coefficient_covariance"}, g)
    gen = np.random.default_rng(2212)
    stream, want, texts = [], [], []
    counts = dict(limits=0, bounded=0, lsq=0, cov=0, errors=0, active=0)
    status_seen = {}

    def call(fn, record, code_map=(("ValueError", 1), ("FloatingPointError", 2), ("LinAlgError", 3))):
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                res = fn()
        except Exception as ex:  # noqa: BLE001 - class and message compared
            code = dict(code_map)[type(ex).__name__]
            want.append(float(code)); texts.append(str(ex)); counts["errors"] += 1
            return None
        want.append(0.0); record(res); return res

    def rec_lsq(r):
        want.extend([*r.x, *r.fun, r.cost, r.optimality, *r.active_mask, float(r.nit), float(r.status), float(r.success)])
        texts.append(r.message)
        status_seen[r.status] = status_seen.get(r.status, 0) + 1

    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        gas_all = flux - median_filter(clean, size=(1, 101), mode="nearest")
        step = float(np.median(np.diff(wave)))
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(gas_all[:, core]), gas_all[:, core], 0), axis=1)
        fibs = list(np.argsort(-score)[:3]) + list(gen.choice(flux.shape[0], 3, replace=False))
        for fib in fibs:
            gas, er, ls = gas_all[fib], err[fib], lsf[fib]
            for rest in CLUSTERS:
                v = float(gen.uniform(-40, 40))
                centers = np.array(rest) * (1 + v / 299792.458)
                widths = np.hypot(np.interp(centers, wave, ls), centers * gen.uniform(5, 30) / 299792.458)
                sel = (wave > centers.min() - 25) & (wave < centers.max() + 25) & np.isfinite(gas) & np.isfinite(er) & (er > 0)
                x, y, ey = wave[sel], gas[sel], er[sel]
                if x.size < len(rest):
                    continue
                prof = np.column_stack([np.exp(-0.5 * ((x - c) / w) ** 2) / (np.sqrt(2 * np.pi) * w) for c, w in zip(centers, widths)])
                a = prof / ey[:, None]
                b = y / ey
                for nsig in (1.0, 3.0, 8.0):
                    stream += [1, len(x), len(rest), *x, *y, *ey, *centers, *widths, step, nsig]
                    lim = call(lambda: g["line_limits"](x, y, ey, centers, widths, step, nsig),
                               lambda r: want.extend([*r[0], *r[1]]))
                    counts["limits"] += 1
                    if lim is None:
                        continue
                    lower = lim[0]
                    stream += [2, len(x), len(rest), *a.ravel(), *b, *lower]
                    res = call(lambda: g["bounded_coefficients"](a, b, lower),
                               lambda r: want.extend([*r[0], *r[1].astype(float)]))
                    counts["bounded"] += 1
                    if res is not None:
                        counts["active"] += int(res[1].sum())
                        sub = a[:, ~res[1]]
                        stream += [3, sub.shape[0], sub.shape[1], *sub.ravel()]
                        call(lambda: g["coefficient_covariance"](sub),
                             lambda c: want.extend([-1.0] if c is None else [1.0, *np.asarray(c).ravel()]))
                        counts["cov"] += 1
                # direct lsq_linear with two-sided bounds and small max_iter
                xu = np.linalg.lstsq(a, b, rcond=-1)[0]
                for k in range(8):
                    lb = xu - np.abs(xu) * gen.uniform(-0.5, 1.5, xu.size) - gen.uniform(0, 1, xu.size)
                    ub = lb + np.abs(xu) * gen.uniform(0.1, 2.5, xu.size) + gen.uniform(0.01, 1, xu.size)
                    if k == 3:
                        lb, ub = np.full(xu.size, -np.inf), np.full(xu.size, np.inf)
                    mi = [None, 1, 2, None, None, None, None, None][k]
                    tol = [1e-10, 1e-10, 1e-3, 1e-10, 0.05, 0.3, 0.05, 0.5][k]
                    sc = 1e3 if k >= 6 else 1.0
                    a_, b_, lb_, ub_ = a * sc, b * sc * sc, lb * sc, ub * sc
                    stream += [4, len(x), len(rest), *a_.ravel(), *b_, *lb_, *ub_, tol, 0 if mi is None else mi]
                    call(lambda: lsq_linear(a_, b_, bounds=(lb_, ub_), method="bvls", tol=tol, max_iter=mi), rec_lsq)
                    counts["lsq"] += 1
    # validation errors
    a = np.ones((4, 2)); b = np.ones(4)
    for lb, ub, mi in [(np.array([0.0, 1.0]), np.array([1.0, 1.0]), None), (np.zeros(2), np.ones(2), 0)]:
        stream += [4, 4, 2, *a.ravel(), *b, *lb, *ub, 1e-10, -1 if mi == 0 else 0]
        call(lambda: lsq_linear(a, b, bounds=(lb, ub), method="bvls", max_iter=mi), rec_lsq)
        counts["lsq"] += 1
    for nsig in (0.0, np.nan, -1.0):
        stream += [1, 4, 1, 1.0, 2.0, 3.0, 4.0, *np.ones(4), *np.ones(4), 2.5, 0.5, 1.0, nsig]
        call(lambda: g["line_limits"](np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4), np.ones(4), np.array([2.5]),
                                      np.array([0.5]), 1.0, nsig), lambda r: want.extend([*r[0], *r[1]]))
        counts["limits"] += 1

    payload = np.array(stream, float)
    with native_driver(None, DRIVER) as run:
        raw = run(payload.tobytes())
    nt = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nt].decode().split("\x00")[:-1] if nt else []
    got = np.frombuffer(raw[8 + nt:], dtype=float)
    want = np.array(want, float)
    if got_texts != texts:
        bad_ = [(i, a_, b_) for i, (a_, b_) in enumerate(zip(got_texts, texts)) if a_ != b_][:3]
        print("texts", len(got_texts), len(texts), bad_); sys.exit(1)
    if got.size != want.size or np.any((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))):
        k = min(got.size, want.size)
        b_ = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
        print("size", got.size, want.size, "mismatches", b_.size, b_[:5], want[b_[:5]], got[b_[:5]]); sys.exit(1)
    print(f"flux_lower_bound on real LVM spectra matched bit-exactly: {counts['limits']} line_limits, "
          f"{counts['bounded']} bounded_coefficients ({counts['active']} active lower bounds), {counts['cov']} "
          f"coefficient_covariance, {counts['lsq']} direct lsq_linear(bvls) (status counts {dict(sorted(status_seen.items()))}), "
          f"{counts['errors']} raised errors ({want.size} values, {len(texts)} texts)")


DRIVER = r"""
use lvmdap_rs::flux_lower_bound::*; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize;
    let (mut o, mut t) = (Vec::<f64>::new(), String::new());
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    let one = |i: &mut usize| { let s = v[*i]; *i += 1; s };
    let err = |e: FlbError, o: &mut Vec<f64>, t: &mut String| {
        let (c, s) = match e { FlbError::Value(s) => (1.0, s), FlbError::FloatingPoint(s) => (2.0, s), FlbError::LinAlg(s) => (3.0, s) };
        o.push(c); t.push_str(&s); t.push('\0');
    };
    while i < v.len() {
        let kind = one(&mut i);
        let m = one(&mut i) as usize; let n = one(&mut i) as usize;
        if kind == 1.0 {
            let x = take(m, &mut i); let y = take(m, &mut i); let ey = take(m, &mut i);
            let c = take(n, &mut i); let w = take(n, &mut i); let p = take(2, &mut i);
            match line_limits(&x, &y, &ey, &c, &w, p[0], p[1]) { Ok((l, u)) => { o.push(0.0); o.extend(l); o.extend(u); } Err(e) => err(e, &mut o, &mut t) }
        } else if kind == 2.0 {
            let a = take(m * n, &mut i); let bb = take(m, &mut i); let lo = take(n, &mut i);
            match bounded_coefficients(&a, m, n, &bb, &lo) { Ok((x, act)) => { o.push(0.0); o.extend(x); o.extend(act.iter().map(|q| *q as i32 as f64)); } Err(e) => err(e, &mut o, &mut t) }
        } else if kind == 3.0 {
            let a = take(m * n, &mut i);
            match coefficient_covariance(&a, m, n) { Ok(None) => { o.push(0.0); o.push(-1.0); } Ok(Some(c)) => { o.push(0.0); o.push(1.0); o.extend(c); } Err(e) => err(e, &mut o, &mut t) }
        } else {
            let a = take(m * n, &mut i); let bb = take(m, &mut i); let lb = take(n, &mut i); let ub = take(n, &mut i);
            let p = take(2, &mut i);
            let mi = if p[1] > 0.0 { Some(p[1] as usize) } else if p[1] < 0.0 { Some(0) } else { None };
            match lsq_linear_bvls(&a, m, n, &bb, &lb, &ub, p[0], mi) {
                Ok(r) => { o.push(0.0); o.extend(&r.x); o.extend(&r.fun); o.push(r.cost); o.push(r.optimality); o.extend(&r.active_mask);
                           o.push(r.nit as f64); o.push(r.status as f64); o.push(r.success as i32 as f64); t.push_str(r.message); t.push('\0'); }
                Err(e) => err(e, &mut o, &mut t),
            }
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
