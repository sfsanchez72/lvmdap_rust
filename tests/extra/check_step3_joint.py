"""Replay of Claude's port of lvmdap.step3_refine._scan_velocity_pairs and joint_fit (unbounded path) on real data.

Real LVM fibres (FLUX/IVAR/MASK/LSF) around Halpha + [NII]: two components with the lines of each, primary velocity
from the measured Halpha centroid and the secondary offset by -150..+150 km/s, observed sigma from the real LSF,
several half-windows, coarse-to-fine (full_grid False) and full-grid scans, and the flux_lower_nsigma path
(_bounded_joint: grid search and scipy_velocity least_squares, BVLS amplitudes, conditional covariance, flags). Direct scans include single-point
grids and grids whose QR rank check fails (duplicated components), and 6/7/8/9-column designs (einsum block and padded tail). Coefficients, covariance, chi2, velocities and
the edge flag bit for bit."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
import check_batch8_audit as B

C = 299792.458
LINES = np.array([6548.05, 6562.85, 6583.45])


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    g = {"np": np, "C": C, "warnings": __import__("warnings")}
    reference(ref, "lvmdap/step3_refine.py", {"linear", "profiles", "velocity_grid", "joint_pixels", "_scan_velocity_pairs", "joint_fit", "_bounded_joint"}, g)
    joint_fit, scan = g["joint_fit"], g["_scan_velocity_pairs"]
    inp, want, stats = [], [], {}
    def bump(k):
        stats[k] = stats.get(k, 0) + 1
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float); iv = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float)
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(iv), np.nan)
        for fib in range(fi % 3, fl.shape[0], 9):
            sel = np.abs(wl - 6562.85) < 8
            with np.errstate(invalid="ignore", divide="ignore"):
                v0 = (np.nansum(fl[fib][sel] * wl[sel]) / np.nansum(fl[fib][sel]) - 6562.85) / 6562.85 * C
            if not np.isfinite(v0) or abs(v0) > 400:
                v0 = 0.0
            v0 = round(v0, 1)
            sd = float(np.nanmedian(lsf[fib][np.abs(wl - 6563) < 30])) / 2.355
            if not np.isfinite(sd) or sd <= 0:
                sd = 1.0
            sig = [np.full(3, sd), np.full(3, sd * 1.4)]
            for k, (dv, win, full, nsig, sv) in enumerate([(-150.0, (20.0, 30.0), False, None, False), (120.0, (10.0, 10.0), False, None, False),
                                                           (60.0, (6.0, 4.0), True, None, False), (0.0, (0.0, 15.0), False, None, False),
                                                           (-80.0, (25.0, 0.0), True, None, False), (-150.0, (12.0, 16.0), False, 3.0, False),
                                                           (100.0, (4.0, 6.0), True, 1.5, False), (-120.0, (20.0, 20.0), False, 3.0, True),
                                                           (90.0, (0.0, 10.0), False, 3.0, True)]):
                if nsig is not None and fib % 18 >= 9:
                    continue
                v = (v0, v0 + dv)
                try:
                    r = joint_fit(wl, fl[fib], ef[fib], mask[fib], [LINES, LINES], sig, v, win, 12.0, full_grid=full,
                                  flux_lower_nsigma=nsig, scipy_velocity=sv)
                except Exception as exc:
                    r = exc
                inp += [0.0, float(fi), float(fib), sd, v[0], v[1], win[0], win[1], float(full), -1.0 if nsig is None else nsig, float(sv)]
                if isinstance(r, Exception):
                    want.append(2.0); bump(f"joint {type(r).__name__}")
                elif r is None:
                    want.append(0.0); bump("joint None")
                else:
                    want += [1.0] + list(r[0]) + list(np.asarray(r[1]).ravel()) + [r[2]] + list(r[3]) + [float(r[4])]
                    if nsig is not None:
                        want += list(map(float, r[5]))
                    bump(f"joint {'bounded' if nsig else 'scan'}{' scipy_v' if sv else ''} edge={r[4]}")
            # direct scans: duplicated component (QR rank failure) and single-point grids
            selp = (wl > 6520) & (wl < 6610) & ~mask[fib] & np.isfinite(fl[fib]) & np.isfinite(ef[fib]) & (ef[fib] > 0)
            x, y, e = wl[selp], fl[fib][selp], ef[fib][selp]
            bg = np.column_stack((np.ones(len(x)), (x - x.mean()) / max(np.ptp(x), 1)))
            for grids in ([np.linspace(v0 - 10, v0 + 10, 5), np.linspace(v0 - 10, v0 + 10, 5)], [np.array([v0]), np.array([v0 + 90.0])],
                          [np.linspace(v0 - 30, v0 + 30, 7), np.array([v0 + 200.0])]):
              for ra, rb in ((LINES, LINES), (LINES, LINES[1:2]), (LINES, LINES[1:]), (np.r_[LINES, 6578.05], LINES)):
                rr = scan(x, y, e, [ra, rb], [np.full(len(ra), sd), np.full(len(rb), sd)], grids, bg)
                inp += [1.0, float(fi), float(fib), sd, float(len(grids[0])), float(len(grids[1]))] + list(grids[0]) + list(grids[1])
                inp += [float(len(ra)), float(len(rb))] + list(ra) + list(rb)
                if rr is None:
                    want.append(0.0); bump("scan None")
                else:
                    want += [1.0] + list(rr[0]) + list(rr[1].ravel()) + [rr[2]] + list(rr[3]); bump(f"scan ok ncol={len(ra) + len(rb) + 2}")
    import os
    os.environ["FRAMES"] = "|".join(map(str, B.frames(root)))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:6]]}"); sys.exit(1)
    print(f"step3_refine: joint_fit / _scan_velocity_pairs {stats}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::step3_refine::*; use lvmdap_rs::pyfits::*; use std::io::{Read, Write}; use std::path::Path;
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let frames: Vec<String> = std::env::var("FRAMES").unwrap().split('|').map(String::from).collect();
    let load = |p: &str| {
        let h = read_hdus(Path::new(p)).unwrap();
        let get = |name: &str| -> Vec<f64> { let x = h.iter().find(|x| matches!(x.header.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end() == name)).unwrap();
            match &x.data.as_ref().unwrap().pixels { Pixels::F32(v) => v.iter().map(|&a| a as f64).collect(), Pixels::F64(v) => v.clone(),
                Pixels::U8(v) => v.iter().map(|&a| a as f64).collect(), Pixels::I16(v) => v.iter().map(|&a| a as f64).collect(),
                Pixels::I32(v) => v.iter().map(|&a| a as f64).collect(), Pixels::I64(v) => v.iter().map(|&a| a as f64).collect() } };
        let wave = get("WAVE"); let n = wave.len();
        let rows = |a: Vec<f64>| a.chunks(n).map(|c| c.to_vec()).collect::<Vec<_>>();
        let flux = rows(get("FLUX"));
        let ef: Vec<Vec<f64>> = rows(get("IVAR")).iter().map(|r| r.iter().map(|&i| if i > 0.0 { 1.0 / i.sqrt() } else { f64::NAN }).collect()).collect();
        let mask: Vec<Vec<bool>> = rows(get("MASK")).iter().map(|r| r.iter().map(|&m| m > 0.0).collect()).collect();
        (wave, flux, ef, mask)
    };
    let data: Vec<_> = frames.iter().map(|f| load(f)).collect();
    let lines = [6548.05, 6562.85, 6583.45];
    let mut p = 0usize; let mut o: Vec<f64> = Vec::new();
    while p < v.len() {
        let kind = v[p]; let (fi, fib, sd) = (v[p + 1] as usize, v[p + 2] as usize, v[p + 3]); p += 4;
        let (wl, flux, ef, mask) = &data[fi];
        if kind == 0.0 {
            let (v0, v1, w0, w1, full) = (v[p], v[p + 1], v[p + 2], v[p + 3], v[p + 4] != 0.0);
            let (nsig, sv) = (if v[p + 5] < 0.0 { None } else { Some(v[p + 5]) }, v[p + 6] != 0.0); p += 7;
            let s0 = [sd; 3]; let s1 = [sd * 1.4; 3];
            match joint_fit(wl, &flux[fib], &ef[fib], &mask[fib], [&lines, &lines], [&s0, &s1], [v0, v1], [w0, w1], 12.0, full, nsig, sv) {
                Err(_) => o.push(2.0),
                Ok(None) => o.push(0.0),
                Ok(Some((f, c, chi, vel, edge, fb))) => { o.push(1.0); o.extend(f); o.extend(c); o.push(chi); o.extend(vel); o.push(edge as i64 as f64);
                    if let Some(fb) = fb { o.extend(fb.iter().map(|&x| x as f64)); } }
            }
        } else {
            let (n0, n1) = (v[p] as usize, v[p + 1] as usize); p += 2;
            let g0 = v[p..p + n0].to_vec(); p += n0; let g1 = v[p..p + n1].to_vec(); p += n1;
            let (na, nb) = (v[p] as usize, v[p + 1] as usize); p += 2;
            let ra = v[p..p + na].to_vec(); p += na; let rb = v[p..p + nb].to_vec(); p += nb;
            let idx: Vec<usize> = (0..wl.len()).filter(|&k| wl[k] > 6520.0 && wl[k] < 6610.0 && !mask[fib][k] && flux[fib][k].is_finite() && ef[fib][k].is_finite() && ef[fib][k] > 0.0).collect();
            let x: Vec<f64> = idx.iter().map(|&k| wl[k]).collect(); let y: Vec<f64> = idx.iter().map(|&k| flux[fib][k]).collect();
            let e: Vec<f64> = idx.iter().map(|&k| ef[fib][k]).collect();
            let mean = lvmdap_rs::npcompat::np_sum(&x) / x.len() as f64;
            let ptp = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - x.iter().cloned().fold(f64::INFINITY, f64::min);
            let sc = if 1.0 > ptp { 1.0 } else { ptp };
            let bg: Vec<f64> = x.iter().flat_map(|&t| [1.0, (t - mean) / sc]).collect();
            let (sa, sb) = (vec![sd; na], vec![sd; nb]);
            match scan_velocity_pairs(&x, &y, &e, [&ra, &rb], [&sa, &sb], [&g0, &g1], &bg, 2).unwrap() {
                None => o.push(0.0),
                Some((f, c, chi, vel)) => { o.push(1.0); o.extend(f); o.extend(c); o.push(chi); o.extend(vel); }
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
