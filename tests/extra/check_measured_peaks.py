"""Replay of Claude's ports of spatial_gas_seed._measured_peaks and measure_peak_seed on real LVM gas spectra.

gas = real binned fibre flux minus a 101-pixel running median (scipy median_filter of the NaN-filled flux), over
spectral windows around Halpha/[NII]/[SII]/Hbeta/[OIII] and the full spectrum. good = finite pixels, with random
masked line windows; peak_threshold 1.5/2/3/5. The pinned functions are loaded from the reference sources (stats/io helpers, tools.peak_finder)."""
import sys
import io
import contextlib
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from copy import deepcopy
    g = {"np": np, "copy": deepcopy, "sys": sys, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_filter", "hyperbolic_fit_par"}, g)
    g["st_median_filter"] = g["median_filter"]
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"peak_finder"}, g)
    reference(ref, "lvmdap/dap_tools.py", {"find_redshift"}, g)
    g["C_KMS"] = 299792.458
    reference(ref, "lvmdap/spatial_gas_seed.py", {"_measured_peaks", "measure_peak_seed"}, g)
    _measured_peaks = g["_measured_peaks"]
    gen = np.random.default_rng(2238)
    stream, want, n, npk, nseed = [], [], 0, 0, 0
    for name, wave, flux, err, lsf in frames(root):
        cont = median_filter(np.where(np.isfinite(flux), flux, 0.0), size=(1, 101), mode="nearest")
        for _ in range(40):
            fib = int(gen.integers(flux.shape[0]))
            lo, hi = [(6450, 6800), (4800, 5050), (3600, 9800), (6650, 6800)][int(gen.integers(4))]
            sel = (wave > lo) & (wave < hi)
            w, gas = wave[sel], (flux[fib] - cont[fib])[sel]
            good = np.isfinite(gas)
            if gen.random() < 0.4:
                c = int(gen.integers(w.size)); good[max(0, c - 4):c + 4] = False
            if gen.random() < 0.05:
                good[5:] = False
            thr = float(gen.choice([1.5, 2.0, 3.0, 5.0]))
            with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
                px, cs = _measured_peaks(w, gas, good, thr)
            rest = np.array([[6548.05, 6562.85, 6583.45, 6716.44, 6730.82], [4861.36, 4958.91, 5006.84], [6562.85]][int(gen.integers(3))])
            zmin, zmax = [(-0.002, 0.002), (-0.001, 0.0015), (0.0, 0.01), (-0.0005, 0.0)][int(gen.integers(4))]
            halpha = None if gen.random() < 0.3 else 6562.85
            e = np.abs(err[fib][sel]) + 1e-3
            with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
                seed = g["measure_peak_seed"](w, gas, e, good, rest, zmin, zmax, halpha, thr)
            stream += [w.size, *w, *gas, *good.astype(float), thr, *e, rest.size, *rest, zmin, zmax, 0.0 if halpha is None else halpha]
            want += [px.size, *px.astype(float), *cs, *map(float, seed)]; n += 1; npk += px.size; nseed += np.isfinite(seed[0])
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"_measured_peaks and measure_peak_seed: {n} calls each on real gas spectra ({npk} peaks, {nseed} seeds) matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::{measured_peaks, measure_peak_seed}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let n = v[i] as usize; i += 1; let w = &v[i..i + n]; i += n; let g = &v[i..i + n]; i += n;
        let good: Vec<bool> = v[i..i + n].iter().map(|x| *x != 0.0).collect(); i += n; let thr = v[i]; i += 1;
        let e = &v[i..i + n]; i += n; let nr = v[i] as usize; i += 1; let rest = &v[i..i + nr]; i += nr;
        let (zmin, zmax, ha) = (v[i], v[i + 1], v[i + 2]); i += 3;
        let (p, c) = measured_peaks(w, g, &good, thr);
        o.push(p.len() as f64); o.extend(p.iter().map(|x| *x as f64)); o.extend(c);
        let s = measure_peak_seed(w, g, e, &good, rest, zmin, zmax, if ha != 0.0 { Some(ha) } else { None }, thr);
        o.extend([s.0, s.1, s.2, s.3]);
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
