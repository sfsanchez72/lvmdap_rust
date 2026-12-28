"""Replay of Claude's port of lvmdap.joint_uncertainty.joint_errors and step3_refine.refinement_errors.

Real LVM fibres around Halpha + [NII]: joint fits from the pinned joint_fit (two components) provide flux,
velocities and chi2; at_floor patterns (none, one, several lines), zero half-windows (fixed velocities) and a
sequential (flux, per-line velocity) solution perturbed from the joint one. e_new, e_linear, e_seq and dof bit for
bit."""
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
    g = {"np": np, "C": C}
    reference(ref, "lvmdap/step3_refine.py", {"linear", "profiles", "velocity_grid", "joint_pixels", "_scan_velocity_pairs", "joint_fit",
                                              "refinement_errors"}, g)
    joint_fit, refinement_errors = g["joint_fit"], g["refinement_errors"]
    inp, want, stats = [], [], {}
    def bump(k):
        stats[k] = stats.get(k, 0) + 1
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float); iv = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float)
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(iv), np.nan)
        for fib in range(fi % 3, fl.shape[0], 5):
            sel = np.abs(wl - 6562.85) < 8
            with np.errstate(invalid="ignore", divide="ignore"):
                v0 = (np.nansum(fl[fib][sel] * wl[sel]) / np.nansum(fl[fib][sel]) - 6562.85) / 6562.85 * C
            v0 = 0.0 if not np.isfinite(v0) or abs(v0) > 400 else round(v0, 1)
            sd = float(np.nanmedian(lsf[fib][np.abs(wl - 6563) < 30])) / 2.355
            sd = 1.0 if not np.isfinite(sd) or sd <= 0 else sd
            widths = [np.full(3, sd), np.full(3, sd * 1.3)]
            for k, (dv, win) in enumerate([(-120.0, (15.0, 20.0)), (80.0, (0.0, 12.0)), (60.0, (10.0, 0.0)), (-40.0, (0.0, 0.0))]):
                starts = np.array([v0, v0 + dv]); windows = np.array(win)
                r = joint_fit(wl, fl[fib], ef[fib], mask[fib], [LINES, LINES], widths, starts, windows, 12.0, full_grid=True)
                if r is None:
                    bump("joint None"); continue
                flux, cov, chi, vel, edge = r
                for af in (np.zeros(6, bool), np.r_[True, np.zeros(5, bool)], np.array([False, True, False, True, True, False])):
                    seq = (flux * (1 + 0.05 * np.arange(6)), vel[np.repeat([0, 1], 3)] + np.array([3.0, -2.0, 1.0, 4.0, 0.0, -5.0]))
                    e_new, e_lin, e_seq, dof = refinement_errors(wl, fl[fib], ef[fib], mask[fib], [LINES, LINES], widths, starts, windows,
                                                                 12.0, flux, vel, af, chi, seq)
                    inp += [float(fi), float(fib), sd, starts[0], starts[1], windows[0], windows[1], chi] + list(flux) + list(vel) + list(af.astype(float)) + list(seq[0]) + list(seq[1])
                    want += list(np.ravel(e_new)) + list(np.ravel(e_lin)) + list(np.ravel(e_seq)) + [float(dof)]
                    bump(f"win {win} floor {int(af.sum())}")
    import os
    os.environ["FRAMES"] = "|".join(map(str, B.frames(root)))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:6]]}"); sys.exit(1)
    print(f"step3_refine: refinement_errors/joint_errors {sum(stats.values())} cases {stats}: {want.size} values bit-exact")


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
        let h = &v[p..p + 8]; p += 8;
        let (fi, fib, sd) = (h[0] as usize, h[1] as usize, h[2]);
        let flux = v[p..p + 6].to_vec(); p += 6; let vel = [v[p], v[p + 1]]; p += 2;
        let af: Vec<bool> = v[p..p + 6].iter().map(|&x| x != 0.0).collect(); p += 6;
        let sf = v[p..p + 6].to_vec(); p += 6; let svv = v[p..p + 6].to_vec(); p += 6;
        let (wl, fl, ef, mask) = &data[fi];
        let w0 = [sd; 3]; let w1 = [sd * 1.3; 3];
        let (a, bb, c, dof) = refinement_errors(wl, &fl[fib], &ef[fib], &mask[fib], [&lines, &lines], [&w0, &w1], [h[3], h[4]], [h[5], h[6]], 12.0,
                                                &flux, &vel, &af, h[7], (&sf, &svv)).unwrap();
        o.extend(a); o.extend(bb); o.extend(c); o.push(dof as f64);
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
