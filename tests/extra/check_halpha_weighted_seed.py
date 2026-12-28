"""Replay of spatial_gas_seed.measure_halpha_weighted_seed (src/spatial_gas_seed.rs) against the pinned function on
real LVM gas spectra, bit for bit (z, centre, peak, S/N, flux, and the errors).

gas = real binned fibre flux (x1e16) minus a 101-pixel running median, over Halpha-only windows and the full
spectrum (so [NII], [SII], Hbeta and [OIII] peaks can support the Halpha candidates). good = finite pixels with random
masked windows; error = 1/sqrt(IVAR); lsf = LSF/FWHM. weights are integrated_seed_weights-style dicts: real line
identities and flux ratios, plus ties, zero and negative weights and lines that are not separate from Halpha.
Also covered: sn_cut, peak_threshold, redshift windows (empty grid, NaN bounds), and malformed identities."""
import sys, io, contextlib
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
LINES = [("Halpha", 6562.85), ("[NII]", 6583.45), ("[NII]", 6548.05), ("[SII]", 6716.44), ("[SII]", 6730.82), ("Hbeta", 4861.36),
         ("[OIII]", 5006.84), ("[OIII]", 4958.91), ("[OI]", 6300.3), ("HeI", 5875.62), ("[SIII]", 9068.6), ("[OII]", 3727.4)]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from copy import deepcopy
    g = {"np": np, "copy": deepcopy, "sys": sys, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_filter", "hyperbolic_fit_par"}, g)
    g["st_median_filter"] = g["median_filter"]
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"peak_finder"}, g)
    g["C_KMS"] = 299792.458
    reference(ref, "lvmdap/spatial_gas_seed.py", {"_measured_peaks", "guess_halpha_flux", "_separate_from_halpha",
                                                  "measure_halpha_weighted_seed"}, g)
    fn = g["measure_halpha_weighted_seed"]
    gen = np.random.default_rng(5150)
    blob, want, cases, nseed = [], [], 0, 0
    for name, wave, flux, err, lsf in frames(root):
        cont = median_filter(np.where(np.isfinite(flux), flux, 0.0), size=(1, 101), mode="nearest")
        for _ in range(45):
            fib = int(gen.integers(flux.shape[0]))
            lo, hi = [(6450, 6800), (3600, 9800), (4800, 6800), (6540, 6600)][int(gen.integers(4))]
            sel = (wave > lo) & (wave < hi)
            w, gas = wave[sel], (flux[fib] - cont[fib])[sel]
            e, l = err[fib][sel], lsf[fib][sel]
            good = np.isfinite(gas) & (gen.random(w.size) > 0.01)
            if gen.random() < 0.3:
                c = int(gen.integers(w.size)); good[max(0, c - 4):c + 4] = False
            thr = float(gen.choice([1.5, 2.0, 3.0]))
            zmin, zmax = [(-0.002, 0.002), (-0.001, 0.0015), (0.0, 0.01), (-0.0005, 0.0), (0.001, 0.001), (np.nan, 0.001)][int(gen.choice(6, p=[.3, .3, .15, .15, .05, .05]))]
            sn_cut = float(gen.choice([0.0, 3.0, 5.0, 10.0]))
            ws = {"Halpha_6562.85": 1.0}
            for nm, rw in LINES[1:]:
                if gen.random() < 0.7:
                    ws[f"{nm}_{rw:.2f}"] = float(gen.choice([gen.uniform(0.01, 1.5), 0.3, 0.0, -0.2], p=[.7, .15, .1, .05]))
            if gen.random() < 0.03: ws["bad"] = 0.5
            if gen.random() < 0.03: ws["x_abc"] = 0.5
            items = list(ws.items())
            try:
                with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
                    r = fn(w, gas, e, l, good, zmin, zmax, 6562.85, ws, sn_cut, thr)
                want.append(" ".join("%016x" % np.float64(x).view(np.uint64) for x in r)); nseed += np.isfinite(r[0])
            except Exception as ex:
                want.append(f"{type(ex).__name__}: {ex}")
            head = [w.size, zmin, zmax, 6562.85, sn_cut, thr, len(items)]
            names = "\x1f".join(k for k, _ in items).encode()
            blob.append(np.r_[head, [v for _, v in items], w, gas, e, l, good.astype(float), len(names)].astype("<f8").tobytes() + names)
            cases += 1
    with native_driver(None, DRIVER) as run:
        got = run(b"".join(blob)).decode().splitlines()
    if len(got) != len(want): print("MISMATCH count", len(got), len(want)); sys.exit(1)
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b: print("MISMATCH", i, "\n rust:", a, "\n py:  ", b); sys.exit(1)
    nerr = sum(w.split(":")[0].endswith("Error") for w in want)
    print(f"measure_halpha_weighted_seed: {cases} calls on real gas spectra of 4 SFrames ({nseed} seeds, {nerr} errors), bitwise identical")


DRIVER = r"""
use std::io::{Read, Write};
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let f = |k: usize| f64::from_le_bytes(b[k..k+8].try_into().unwrap());
 let mut o = String::new(); let mut p = 0usize;
 while p < b.len() {
  let n = f(p) as usize; let (zmin, zmax, ha, snc, thr) = (f(p+8), f(p+16), f(p+24), f(p+32), f(p+40)); let nw = f(p+48) as usize; p += 56;
  let vals: Vec<f64> = (0..nw).map(|k| f(p + 8*k)).collect(); p += 8*nw;
  let rd = |p: &mut usize| -> Vec<f64> { let v = (0..n).map(|k| f(*p + 8*k)).collect(); *p += 8*n; v };
  let w = rd(&mut p); let gas = rd(&mut p); let e = rd(&mut p); let l = rd(&mut p);
  let good: Vec<bool> = rd(&mut p).iter().map(|&x| x != 0.0).collect();
  let ln = f(p) as usize; p += 8; let names = std::str::from_utf8(&b[p..p+ln]).unwrap(); p += ln;
  let ws: Vec<(String, f64)> = names.split('\x1f').map(|s| s.to_string()).zip(vals).collect();
  let r = lvmdap_rs::spatial_gas_seed::measure_halpha_weighted_seed(&w, &gas, &e, &l, &good, zmin, zmax, ha, &ws, snc, thr);
  o.push_str(&match r { Ok(t) => [t.0, t.1, t.2, t.3, t.4].iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(" "), Err(e) => e });
  o.push('\n');
 }
 std::io::stdout().write_all(o.as_bytes()).unwrap(); }
"""

if __name__ == "__main__":
    main()
