"""Replay of Claude's port of lvmdap.step3_refine.doublet_ratios and overlapping_pair on real LVM fibres.

Real FLUX (1e16 units), IVAR errors, MASK and LSF (sigma) around [SII] and Halpha + [NII]; a catalogue with the
[SII] and [OII] doublets; groups containing the doublet with/without neighbours, measured subsets per component
(both, one, none of the doublet), measured widths from the real LSF, component velocity offsets that make the
doublet members of the two components overlap or not, free and fixed (window 0) components, unbounded and
flux_lower_nsigma fits, custom and invalid ratio bounds. Candidates, widths, fluxes, covariance, chi2, speeds,
edge flags, fbound, rbound, e_vel, e_disp and the missing-secondary flag bit for bit; None outcomes and errors
compared. Half the fibres carry an injected secondary [SII] doublet at +642 km/s (half the primary peak) so the
union / missing-line significance paths are exercised."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
import check_batch8_audit as B

C = 299792.458
REST = np.array([3726.03, 3728.82, 4861.36, 5006.84, 6548.05, 6562.85, 6583.45, 6716.44, 6730.82])


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.step3_refine as S3
    g = {"np": np, "C": C, "DOUBLET_RATIOS": S3.DOUBLET_RATIOS}
    reference(ref, "lvmdap/step3_refine.py", {"doublet_ratios", "overlapping_pair"}, g)
    op = g["overlapping_pair"]
    inp, want, stats = [], [], {}
    def bump(k):
        stats[k] = stats.get(k, 0) + 1
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float) * 1e16; iv = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float) / 2.355
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(iv), np.nan) * 1e16
        core = (wl > 6710) & (wl < 6740)
        order = np.argsort(-np.nan_to_num(np.nansum(np.where(mask[:, core], 0, fl[:, core]), axis=1)))
        for fib in list(order[:5]) + [int(order[40]), int(order[80])]:
            sd = float(np.nanmedian(lsf[fib][core]))
            sel = np.abs(wl - 6562.85) < 8
            with np.errstate(invalid="ignore", divide="ignore"):
                v0 = (np.nansum(fl[fib][sel] * wl[sel]) / np.nansum(fl[fib][sel]) - 6562.85) / 6562.85 * C
            v0 = 0.0 if not np.isfinite(v0) or abs(v0) > 400 else round(float(v0), 1)
            gas = fl[fib].copy()
            if fib % 2 == 0:
                # injected secondary [SII] doublet at +642 km/s, half the primary peak
                peak = float(np.nanmax(np.where(core & ~mask[fib], gas, np.nan)))
                for line in (6716.44, 6730.82):
                    cen = line * (1 + (v0 + 642.0) / C)
                    gas = gas + 0.5 * peak * np.exp(-0.5 * ((wl - cen) / (1.2 * sd)) ** 2)
            configs = [
                ([7, 8], [[7, 8], [7, 8]], (0.0, 60.0), (20.0, 20.0), None, {}),
                ([5, 6, 7, 8], [[5, 7], [5]], (0.0, 642.0), (15.0, 25.0), None, {}),
                ([7, 8], [[7], []], (0.0, 642.0), (10.0, 0.0), None, {}),
                ([7, 8], [[], []], (0.0, 640.0), (20.0, 20.0), None, {}),
                ([7, 8], [[7, 8], [8]], (0.0, 640.0), (0.0, 30.0), 1.0, {}),
                ([4, 5, 6], [[5], [5]], (0.0, 100.0), (20.0, 20.0), None, {}),
                ([7, 8], [[7, 8], [7, 8]], (0.0, 90.0), (25.0, 25.0), None, {"sii_doublet_ratio": (0.5, 1.2)}),
                ([0, 1, 7, 8], [[7, 8], [7]], (0.0, 642.0), (20.0, 20.0), 2.0, {}),
                ([7, 8], [[7, 8], [7, 8]], (0.0, 60.0), (20.0, 20.0), None, {"sii_doublet_ratio": (1.2, 0.5)}),
            ]
            for k, (group, subset, starts, windows, nsig, extra) in enumerate(configs):
                group = np.array(group); subset = [np.array(s, int) for s in subset]
                widths = [np.full(len(s), sd * (1.1 + 0.2 * c)) for c, s in enumerate(subset)]
                starts_a = np.array(starts) + v0; windows_a = np.array(windows)
                args = type("A", (), dict(pek_fit_padding=30.0, pek_flux_lower_nsigma=nsig, **extra))()
                inp += [float(fi), float(fib), float(k), sd, starts_a[0], starts_a[1]] + list(gas)
                try:
                    with np.errstate(all="ignore"):
                        r = op(wl, gas, ef[fib], mask[fib], lsf[fib], REST, group, subset, widths, starts_a, windows_a, args)
                except ValueError as exc:
                    want += [2.0, float(len(str(exc)))]; bump("ValueError"); continue
                if r is None:
                    want.append(0.0); bump(f"cfg{k} None"); continue
                cands, fw, res, miss = r
                flux, cov, chi2, speed, edge, fb, rb, ev, ed = res
                want += [1.0, float(len(cands[0])), float(len(cands[1]))] + list(map(float, cands[0])) + list(map(float, cands[1]))
                want += list(fw[0]) + list(fw[1]) + list(flux) + list(np.ravel(cov)) + [chi2] + list(speed) + [float(edge)]
                want += list(np.asarray(fb, float)) + list(np.asarray(rb, float)) + list(ev) + list(ed) + [float(miss)]
                bump(f"cfg{k} ok edge={edge} miss={miss}")
    import os
    os.environ["FRAMES"] = "|".join(map(str, B.frames(root)))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:6]]}"); sys.exit(1)
    print(f"step3_refine: overlapping_pair {sum(stats.values())} calls {stats}: {want.size} values bit-exact")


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
        let flux: Vec<Vec<f64>> = rows(get("FLUX")).iter().map(|r| r.iter().map(|&x| (x as f32 as f64) * 1e16).collect()).collect();
        let ef: Vec<Vec<f64>> = rows(get("IVAR")).iter().map(|r| r.iter().map(|&i| (if i > 0.0 { 1.0 / i.sqrt() } else { f64::NAN }) * 1e16).collect()).collect();
        let mask: Vec<Vec<bool>> = rows(get("MASK")).iter().map(|r| r.iter().map(|&m| m > 0.0).collect()).collect();
        let lsf: Vec<Vec<f64>> = rows(get("LSF")).iter().map(|r| r.iter().map(|&x| x / 2.355).collect()).collect();
        (wave, flux, ef, mask, lsf)
    };
    let data: Vec<_> = frames.iter().map(|f| load(f)).collect();
    let rest = [3726.03, 3728.82, 4861.36, 5006.84, 6548.05, 6562.85, 6583.45, 6716.44, 6730.82];
    let cfg: Vec<(Vec<usize>, [Vec<usize>; 2], [f64; 2], Option<f64>, DoubletArgs)> = vec![
        (vec![7, 8], [vec![7, 8], vec![7, 8]], [20.0, 20.0], None, DoubletArgs::default()),
        (vec![5, 6, 7, 8], [vec![5, 7], vec![5]], [15.0, 25.0], None, DoubletArgs::default()),
        (vec![7, 8], [vec![7], vec![]], [10.0, 0.0], None, DoubletArgs::default()),
        (vec![7, 8], [vec![], vec![]], [20.0, 20.0], None, DoubletArgs::default()),
        (vec![7, 8], [vec![7, 8], vec![8]], [0.0, 30.0], Some(1.0), DoubletArgs::default()),
        (vec![4, 5, 6], [vec![5], vec![5]], [20.0, 20.0], None, DoubletArgs::default()),
        (vec![7, 8], [vec![7, 8], vec![7, 8]], [25.0, 25.0], None, DoubletArgs { oii: None, sii: Some((0.5, 1.2)) }),
        (vec![0, 1, 7, 8], [vec![7, 8], vec![7]], [20.0, 20.0], Some(2.0), DoubletArgs::default()),
        (vec![7, 8], [vec![7, 8], vec![7, 8]], [20.0, 20.0], None, DoubletArgs { oii: None, sii: Some((1.2, 0.5)) }),
    ];
    let mut p = 0usize; let mut o: Vec<f64> = Vec::new();
    while p < v.len() {
        let h = v[p..p + 6].to_vec(); p += 6;
        let (fi, fib, k, sd) = (h[0] as usize, h[1] as usize, h[2] as usize, h[3]);
        let (wl, _fl, ef, mask, lsf) = &data[fi];
        let gas = v[p..p + wl.len()].to_vec(); p += wl.len();
        let (group, subset, windows, nsig, dargs) = &cfg[k];
        let widths: Vec<Vec<f64>> = (0..2).map(|c| vec![sd * (1.1 + 0.2 * c as f64); subset[c].len()]).collect();
        let args = OverlapArgs { doublets: *dargs, pek_fit_padding: 30.0, pek_flux_lower_nsigma: *nsig };
        match overlapping_pair(wl, &gas, &ef[fib], &mask[fib], &lsf[fib], &rest, group, [&subset[0], &subset[1]], [&widths[0], &widths[1]],
                               [h[4], h[5]], *windows, &args) {
            Err(e) => { o.push(2.0); o.push(e.trim_start_matches("ValueError: ").chars().count() as f64); }
            Ok(None) => o.push(0.0),
            Ok(Some(r)) => {
                o.extend([1.0, r.candidates[0].len() as f64, r.candidates[1].len() as f64]);
                o.extend(r.candidates[0].iter().map(|&x| x as f64)); o.extend(r.candidates[1].iter().map(|&x| x as f64));
                o.extend(&r.fitted_widths[0]); o.extend(&r.fitted_widths[1]); o.extend(&r.flux); o.extend(&r.covariance); o.push(r.chi2);
                o.extend(r.speed); o.push(r.edge as i64 as f64);
                o.extend(r.fbound.iter().map(|&x| x as f64)); o.extend(r.rbound.iter().map(|&x| x as f64)); o.extend(&r.e_vel); o.extend(&r.e_disp);
                o.push(r.missing_secondary as i64 as f64);
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
