"""Replay of Claude's port of spatial_gas_seed.guess_halpha_flux on real LVM fibres.

gas = real flux minus a 101-pixel running median, error = real error, lsf = real LSF. Centres: the Halpha peak
wavelength of each fibre plus fractional pixel offsets, exact pixel wavelengths (the one-pixel branch), the first
and last pixels, values outside the grid, NaN and inf. good = finite, with random masks. Bit-for-bit comparison
(this also pins the small np.dot/np.linalg.norm arithmetic)."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np}
    reference(ref, "lvmdap/spatial_gas_seed.py", {"guess_halpha_flux"}, g)
    gen = np.random.default_rng(2239)
    stream, want, n, ok = [], [], 0, 0
    for name, wave, flux, err, lsf in frames(root):
        cont = median_filter(np.where(np.isfinite(flux), flux, 0.0), size=(1, 101), mode="nearest")
        sel = (wave > 6500) & (wave < 6650)
        for fib in range(flux.shape[0]):
            w = wave[sel]; gas = (flux[fib] - cont[fib])[sel]; e = err[fib][sel]; l = lsf[fib][sel]
            good = np.isfinite(gas) & np.isfinite(e)
            if gen.random() < 0.2:
                good[gen.integers(w.size, size=3)] = False
            pk = w[np.nanargmax(np.where(np.isfinite(gas), gas, -np.inf))]
            for c in (pk, pk + gen.uniform(-0.5, 0.5), float(w[int(gen.integers(w.size))]), w[0], w[-1], w[0] - 1, w[-1] + 1, np.nan, np.inf,
                      pk + gen.uniform(-3, 3)):
                r = g["guess_halpha_flux"](w, gas, e, l, good, float(c))
                stream += [w.size, *w, *gas, *e, *l, *good.astype(float), float(c)]; want += [float(r[0]), float(r[1])]
                n += 1; ok += np.isfinite(r[0])
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size, None if bad is None else np.flatnonzero(bad)[:5]); sys.exit(1)
    print(f"guess_halpha_flux: {n} calls on real fibres ({ok} measured) matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::guess_halpha_flux; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        let w = &v[i..i + n]; let g = &v[i + n..i + 2 * n]; let e = &v[i + 2 * n..i + 3 * n]; let l = &v[i + 3 * n..i + 4 * n];
        let good: Vec<bool> = v[i + 4 * n..i + 5 * n].iter().map(|x| *x != 0.0).collect(); i += 5 * n;
        let r = guess_halpha_flux(w, g, e, l, &good, v[i]); i += 1; o.extend([r.0, r.1]);
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
