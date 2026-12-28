"""Independent replay of gaia_photometry.mean_bands (DeepSeek candidate) on real LVM fibre spectra.

Full real wavelength grids and fibre fluxes; valid = isfinite(flux) as in production, plus random masks and fully
masked bands; band edges are exercised by the real grid. Compared bit for bit."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    src = (Path(ref) / "lvmdap/gaia_stars.py").read_text()
    assert "BANDS = ((3700, 4500), (4500, 5500), (6000, 6800), (8000, 9000))\n" in src
    g = {"np": np, "gs": SimpleNamespace(BANDS=((3700, 4500), (4500, 5500), (6000, 6800), (8000, 9000)))}
    reference(ref, "lvmdap/gaia_photometry.py", {"mean_bands"}, g)
    gen = np.random.default_rng(2228)
    stream, want, n = [], [], 0
    for name, wave, flux, err, lsf in frames(root):
        for fib in range(flux.shape[0]):
            f = flux[fib]
            valid = np.isfinite(f)
            if gen.random() < 0.3:
                valid &= gen.random(f.size) < 0.7
            if gen.random() < 0.1:
                valid &= ~((wave >= 4500) & (wave <= 5500))
            r = g["mean_bands"](wave, f, valid)
            stream += [wave.size, *wave, *f, *valid.astype(float)]; want += list(r); n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"{n} mean_bands calls on real LVM fibre spectra matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::local_candidates::mean_bands::mean_bands; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        let w = v[i..i + n].to_vec(); i += n; let f = v[i..i + n].to_vec(); i += n;
        let ok: Vec<bool> = v[i..i + n].iter().map(|x| *x != 0.0).collect(); i += n;
        o.extend(mean_bands(&w, &f, &ok));
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
