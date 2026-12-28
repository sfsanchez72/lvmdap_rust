"""Direct replay of dap_core.fit_pm_cluster_scipy on real LVM fibres.

fit_linked_lines (verified by check_linked_lines.py) is the hash-checked reference function. Inputs: binned
SFrame fibres in DAP units (gas = flux - 101-pixel running median), errors, per-fibre LSF and bad pixels, strong
clusters (Halpha+[NII], [SII], [OIII]+Hbeta, Hbeta, [OII], [OI]); args variants (initial sigma, explicit velocity
and sigma bounds, tolerance, max_nfev), FIT3D seeds (valid, NaN, non-positive sigma, short, 1-D, 3-column),
FIT3D observed-sigma bounds (valid, invalid, LSF above maximum, empty intrinsic interval), fixed velocity and
velocity half-widths. Compared bit for bit: pars, errs, and every raised error's class and message.
"""
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares, lsq_linear
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames

CLUSTERS = [[6548.05, 6562.85, 6583.45], [6716.44, 6730.82], [4958.91, 5006.84], [4861.36], [3726.03, 3728.82],
            [6300.3]]


def namespace(ref):
    g = {"np": np, "least_squares": least_squares, "lsq_linear": lsq_linear}
    reference(ref, "lvmdap/flux_lower_bound.py", {"line_limits", "bounded_coefficients", "flags_for_flux",
                                                   "coefficient_covariance"}, g)
    src = (Path(ref) / "lvmdap/linked_line_fitter.py").read_text()
    assert "_C = 299792.458\n" in src and "_ROOT2PI = np.sqrt(2.0 * np.pi)\n" in src
    g["_C"], g["_ROOT2PI"] = 299792.458, np.sqrt(2.0 * np.pi)
    reference(ref, "lvmdap/linked_line_fitter.py", {"_flux_mapping", "fit_linked_lines"}, g)
    reference(ref, "lvmdap/dap_core.py", {"fit_pm_cluster_scipy"}, g)
    return g


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    gen = np.random.default_rng(2214)
    stream, want, texts = [], [], []
    counts = dict(calls=0, ok=0, errors={}, seeded=0)
    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        cont = median_filter(clean, size=(1, 101), mode="nearest")
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(flux[:, core]), flux[:, core] - cont[:, core], 0), axis=1)
        fibs = list(np.argsort(-score)[:5]) + list(gen.choice(flux.shape[0], 3, replace=False))
        for fib in fibs:
            for rest in CLUSTERS:
                sel = (wave > min(rest) - 200) & (wave < max(rest) + 200)
                wl, gas, ef, ls = wave[sel], (flux[fib] - cont[fib])[sel], err[fib][sel], lsf[fib][sel]
                bad = ~np.isfinite(flux[fib][sel]) | ~np.isfinite(ef)
                n = len(rest)
                v = float(gen.uniform(-40, 40))
                z = v / 299792.458
                a = {}
                if gen.random() < 0.3: a["pm_scipy_initial_sigma_kms"] = float(gen.choice([10.0, 60.0]))
                if gen.random() < 0.2: a["pm_scipy_velocity_bounds"] = (v - 70.0, v + 50.0)
                if gen.random() < 0.2: a["velocity_tolerance"] = float(gen.choice([15.0, 80.0]))
                if gen.random() < 0.15: a["pm_scipy_sigma_kms_bounds"] = (2.0, 150.0)
                if gen.random() < 0.2: a["pm_scipy_max_nfev"] = int(gen.choice([5, 40]))
                args = SimpleNamespace(**a)
                inst = np.interp(np.array(rest) * (1 + v / 299792.458), wl, ls)
                obs = np.hypot(inst, np.array(rest) * gen.uniform(5, 40) / 299792.458)
                seed, shape = None, []
                q = gen.random()
                if q < 0.55:
                    s = np.column_stack((rest, np.ones(n), obs, v + gen.normal(0, 5, n)))
                    r2 = gen.random()
                    if r2 < 0.1: s[0, 3] = np.nan
                    elif r2 < 0.2: s[-1, 2] = -1.0
                    elif r2 < 0.3: s = np.column_stack((s, np.zeros(n)))
                    elif r2 < 0.4: s = np.vstack((s, s[:1]))
                    elif r2 < 0.45: s = s[:-1]
                    elif r2 < 0.5: s = s[:, :3]
                    elif r2 < 0.55: s = s[:, 3].copy()
                    seed = s
                    counts["seeded"] += 1
                sb = None
                q = gen.random()
                if q < 0.35: sb = (0.3, 4.0)
                elif q < 0.4: sb = (0.3, float(np.min(ls)) * 0.9)
                elif q < 0.45: sb = (3.5, 3.6)
                elif q < 0.48: sb = (2.0, 1.0)
                elif q < 0.56:
                    mx = float(np.max(ls[np.abs(wl - np.mean(rest)) < 60]))
                    sb = (mx + 0.05, mx + 0.0505)
                elif q < 0.6:
                    sb = (0.3, 4.0)
                    ls = ls.copy(); ls[np.argmin(np.abs(wl - rest[0]))] = 0.0 if gen.random() < 0.5 else np.nan
                fixed = bool(gen.random() < 0.2)
                hw = float(gen.choice([20.0, 60.0])) if gen.random() < 0.3 else None
                stream += [len(wl), *wl, *gas, *ef, *ls, *bad.astype(float), n, *rest, z]
                stream += [a.get("pm_scipy_initial_sigma_kms", 30.0), *(a.get("pm_scipy_velocity_bounds") or (np.nan, np.nan)),
                           a.get("velocity_tolerance", 30.0), *(a.get("pm_scipy_sigma_kms_bounds") or (np.nan, np.nan)),
                           a.get("pm_scipy_max_nfev", 150)]
                if seed is None:
                    stream += [0]
                else:
                    stream += [seed.ndim, *seed.shape, *seed.ravel()]
                stream += [*(sb or (np.nan, np.nan)), float(fixed), np.nan if hw is None else hw]
                counts["calls"] += 1
                try:
                    with warnings.catch_warnings(), np.errstate(all="ignore"):
                        warnings.simplefilter("ignore")
                        pars, errs = g["fit_pm_cluster_scipy"](wl, gas, ef, ls, {"wl": np.array(rest)}, z, args,
                                                               bad_pixel_mask=bad, sigma_bounds=sb,
                                                               fit3d_initial_params=seed, fixed_velocity=fixed,
                                                               velocity_halfwidth=hw)
                except (ValueError, RuntimeError, IndexError, OverflowError) as ex:
                    cname = type(ex).__name__
                    want.append({"ValueError": 1.0, "RuntimeError": 2.0, "IndexError": 3.0, "OverflowError": 4.0}[cname])
                    texts.append(str(ex)); counts["errors"][str(ex)[:40]] = counts["errors"].get(str(ex)[:40], 0) + 1
                    continue
                want.append(0.0); want.extend(pars.ravel()); want.extend(errs.ravel())
                counts["ok"] += 1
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
    print(f"{counts['calls']} fit_pm_cluster_scipy calls on real LVM fibres ({counts['ok']} fits, {counts['seeded']} "
          f"FIT3D seeds, errors {counts['errors']}) matched bit-exactly ({want.size} values, {len(texts)} texts)")


DRIVER = r"""
use lvmdap_rs::pm_reconstruct::*; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize;
    let (mut o, mut t) = (Vec::<f64>::new(), String::new());
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    let one = |i: &mut usize| { let s = v[*i]; *i += 1; s };
    let pair = |p: &[f64]| if p[0].is_nan() { None } else { Some((p[0], p[1])) };
    while i < v.len() {
        let n = one(&mut i) as usize;
        let wl = take(n, &mut i); let gas = take(n, &mut i); let ef = take(n, &mut i); let ls = take(n, &mut i);
        let bad: Vec<bool> = take(n, &mut i).iter().map(|x| *x != 0.0).collect();
        let nl = one(&mut i) as usize; let rest = take(nl, &mut i); let z = one(&mut i);
        let a = take(7, &mut i);
        let args = PmScipyArgs { initial_sigma_kms: a[0], velocity_bounds: pair(&a[1..3]), velocity_tolerance: a[3],
                                 sigma_kms_bounds: pair(&a[4..6]), max_nfev: a[6] as i64 };
        let nd = one(&mut i) as usize;
        let shape: Vec<usize> = take(nd, &mut i).iter().map(|x| *x as usize).collect();
        let seed = if nd == 0 { None } else { Some(take(shape.iter().product(), &mut i)) };
        let p = take(4, &mut i);
        let res = fit_pm_cluster_scipy(&wl, &gas, &ef, &ls, &rest, z, &args, Some(&bad), pair(&p[0..2]),
                                       seed.as_deref().map(|s| (s, shape.as_slice())), p[2] != 0.0,
                                       if p[3].is_nan() { None } else { Some(p[3]) });
        match res {
            Ok((pa, er)) => { o.push(0.0); o.extend(pa); o.extend(er); }
            Err(e) => {
                let (c, s) = match e { PmScipyError::Value(s) => (1.0, s), PmScipyError::Runtime(s) => (2.0, s),
                    PmScipyError::Index(s) => (3.0, s), PmScipyError::Overflow(s) => (4.0, s), PmScipyError::Unsupported(s) => (9.0, s) };
                o.push(c); t.push_str(&s); t.push('\0');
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
