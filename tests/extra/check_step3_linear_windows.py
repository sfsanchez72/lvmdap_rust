"""Replay of Claude's port of lvmdap.step3_refine.linear and windows on real LVM data.

linear: designs of unit-area Gaussian profiles (Halpha, [NII] at real-fibre centroid velocities with the real LSF
width) plus constant/linear background, against real FLUX/IVAR windows; variants with a duplicated column (rank
deficient -> None), a single column, too few pixels (-> None) and NaN-contaminated targets (None or LinAlgError).
windows: fibre unit vectors from real SLITMAP ra/dec (and copies contracted about their centroid by 0.3 to 0.02 so
both the >=30-pair and fallback branches run), Halpha / [NII] velocities, errors and fluxes measured on the real
spectra, NaN and negative errors injected; auto and fixed windows, several S/N cuts and quantiles. Every output
(coefficients, covariance, chi2, outcome, windows, capped flags, record) bit for bit."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
import check_batch8_audit as B

C = 299792.458


def measure(wl, fl, ef, rest, half=8.0):
    sel = np.abs(wl - rest) < half
    f, e, w = fl[:, sel], ef[:, sel], wl[sel]
    with np.errstate(invalid="ignore", divide="ignore"):
        tot = np.nansum(f, axis=1)
        cen = np.nansum(f * w, axis=1) / tot
        v = (cen - rest) / rest * C
        etot = np.sqrt(np.nansum(e ** 2, axis=1))
        ev = C * etot / np.abs(tot) * half / rest
        disp = np.sqrt(np.abs(np.nansum(f * (w - cen[:, None]) ** 2, axis=1) / tot)) / rest * C
    return np.array([v, ev, tot, etot, disp])


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np}
    reference(ref, "lvmdap/step3_refine.py", {"linear", "windows", "chord", "profiles", "coordinates"}, g)
    from scipy.spatial import cKDTree
    g["cKDTree"] = cKDTree
    linear, windows, profiles, coordinates = g["linear"], g["windows"], g["profiles"], g["coordinates"]
    inp, want, nl, nw, outcomes = [], [], 0, 0, {}
    rng = np.random.default_rng(7)
    for fr in B.frames(root):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float); iv = h["IVAR"].data.astype(float)
            lsf = h["LSF"].data.astype(float); sm = h["SLITMAP"].data
            pt = {"ra": np.asarray(sm["ra"], float), "dec": np.asarray(sm["dec"], float)}
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(iv), np.nan)
        p = measure(wl, fl, ef, 6562.85); s = measure(wl, fl, ef, 6583.45)
        # linear on real fibre windows
        for fib in range(0, fl.shape[0], 6):
            sel = (wl > 6530) & (wl < 6610) & np.isfinite(fl[fib]) & np.isfinite(ef[fib]) & (ef[fib] > 0)
            x, y, e = wl[sel], fl[fib][sel], ef[fib][sel]
            if len(x) < 4:
                continue
            vv = p[0][fib] if np.isfinite(p[0][fib]) else 0.0
            sd = np.nanmedian(lsf[fib][sel]) / 2.355 if np.isfinite(np.nanmedian(lsf[fib][sel])) else 1.0
            prof = profiles(x, np.array([6548.05, 6562.85, 6583.45]) * (1 + vv / C), sd)
            bg = np.column_stack((np.ones_like(x), x - x.mean()))
            for variant in range(5):
                D, yy, ee = np.concatenate((prof, bg), axis=1), y.copy(), e
                if variant == 1:
                    D = np.concatenate((D, D[:, 1:2]), axis=1)
                elif variant == 2:
                    D = D[:, 1:2].copy()
                elif variant == 3:
                    D, yy, ee = D[:5], yy[:5], ee[:5]
                elif variant == 4:
                    yy[rng.integers(0, len(yy), 2)] = np.nan
                D = np.ascontiguousarray(D)
                try:
                    r = linear(D, yy, ee)
                    code = 0.0 if r is None else 1.0
                except np.linalg.LinAlgError:
                    r, code = None, 2.0
                outcomes[code] = outcomes.get(code, 0) + 1
                m, n = D.shape
                inp += [0.0, float(m), float(n)] + list(D.ravel()) + list(yy) + list(ee)
                want.append(code)
                if r is not None:
                    want += list(r[0]) + list(r[1].ravel()) + [r[2]]
                nl += 1
        # windows
        xyz0 = coordinates(pt)
        cen = xyz0.mean(axis=0)
        for scale in (1.0, 0.3, 0.1, 0.05, 0.02):
            xyz = cen + (xyz0 - cen) * scale
            xyz = xyz / np.linalg.norm(xyz, axis=1)[:, None]
            xyz[3] = np.nan
            pp, ss = p.copy(), s.copy()
            pp[1][::17] = -1.0; ss[0][::23] = np.nan; pp[3][::29] = 0.0
            sparse = ss.copy(); sparse[0][8:] = np.nan
            for vwin, sn, q, swap in (("auto", 3.0, 90.0, 0), ("auto", 0.0, 50.0, 0), ("auto", 10.0, 75.0, 0), (120.0, 3.0, 90.0, 0),
                                      ("auto", 0.0, 90.0, 1), ("auto", 0.0, 90.0, 2)):
              if True:
                pp_, ss_ = (pp, ss) if swap == 0 else ((pp, sparse) if swap == 1 else (sparse, pp))
                win, capped, rec = windows(xyz, pp_, ss_, type("A", (), dict(multicomp_refine_vwin=vwin, multicomp_refine_vwin_sn=sn, multicomp_refine_vwin_q=q))())
                n = len(xyz)
                inp += [1.0, float(n), -1.0 if vwin == "auto" else vwin, sn, q] + list(xyz.ravel()) + list(pp_.ravel()) + list(ss_.ravel())
                srcs = {"own": 0.0, "other": 1.0, "10 km/s": 2.0}
                want += list(win.ravel()) + list(capped.astype(float))
                for k in ("primary", "secondary"):
                    want += [float(rec[f"refine_{k}_pairs"]), rec[f"refine_{k}_quantile_kms"], rec[f"refine_{k}_adopted_kms"],
                             srcs[rec[f"refine_{k}_window_source"]]]
                nw += 1
                key = f"src {rec['refine_primary_window_source']}/{rec['refine_secondary_window_source']}"; outcomes[key] = outcomes.get(key, 0) + 1
                outcomes['max pairs'] = max(outcomes.get('max pairs', 0), rec['refine_primary_pairs'])
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:6]]}"); sys.exit(1)
    print(f"step3_refine: linear {nl} systems and windows {nw} calls, outcomes {outcomes}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::step3_refine::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut p = 0usize; let mut o: Vec<f64> = Vec::new();
    let mut take = |p: &mut usize, k: usize| -> Vec<f64> { let r = v[*p..*p + k].to_vec(); *p += k; r };
    while p < v.len() {
        let kind = v[p]; p += 1;
        if kind == 0.0 {
            let (m, n) = (v[p] as usize, v[p + 1] as usize); p += 2;
            let d = take(&mut p, m * n); let y = take(&mut p, m); let e = take(&mut p, m);
            match linear(&d, m, n, &y, &e) {
                Ok(None) => o.push(0.0),
                Ok(Some((a, c, chi))) => { o.push(1.0); o.extend(a); o.extend(c); o.push(chi); }
                Err(_) => o.push(2.0),
            }
        } else {
            let n = v[p] as usize; let vw = v[p + 1]; let (sn, q) = (v[p + 2], v[p + 3]); p += 4;
            let xyz = take(&mut p, 3 * n);
            let pr: Vec<Vec<f64>> = (0..5).map(|_| take(&mut p, n)).collect();
            let sr: Vec<Vec<f64>> = (0..5).map(|_| take(&mut p, n)).collect();
            let pa: [Vec<f64>; 5] = pr.try_into().unwrap(); let sa: [Vec<f64>; 5] = sr.try_into().unwrap();
            let (win, capped, rec) = windows(&xyz, &pa, &sa, WindowArgs { vwin: if vw < 0.0 { None } else { Some(vw) }, vwin_sn: sn, vwin_q: q }).unwrap();
            o.extend(win); o.extend(capped.iter().map(|&c| c as i64 as f64));
            for c in 0..2 {
                o.extend([rec.pairs[c] as f64, rec.quantile_kms[c], rec.adopted_kms[c],
                          match rec.source[c] { "own" => 0.0, "other" => 1.0, _ => 2.0 }]);
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
