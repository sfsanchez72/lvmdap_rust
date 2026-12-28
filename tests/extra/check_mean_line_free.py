"""Replay of Claude's port of gaia_photometry.mean_line_free on real LVM fibre spectra (rows = fibres in a
spectral window, NaN/inf kept; bad = real mask columns plus random line windows), plus the pinned recipe cases."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "controller"))
from check_wls import native_driver
from check_linked_lines import frames
from lvmctl import local_recipes as R


def main():
    ref, root = sys.argv[1], sys.argv[2]
    proj = str(Path(__file__).resolve().parents[2])
    oracle = R.reference(proj, Path(ref), "mean_line_free")[1]
    gen = np.random.default_rng(2231)
    stream, want, n, none = [], [], 0, 0
    def add(w, sp, bad, nc):
        nonlocal n, none
        try:
            r = oracle(w, sp, bad, nc); res = [1.0, *r]
        except ValueError:
            res = [0.0]; none += 1
        stream.extend([nc, sp.size // nc, *w, *sp, *bad.astype(float)]); want.extend(res); n += 1
    for ra, pa in R.cases("mean_line_free"):
        add(*ra)
    for name, wave, flux, err, lsf in frames(root):
        for _ in range(60):
            a = int(gen.integers(0, wave.size - 200)); nc = int(gen.choice([1, 2, 9, 64, 200]))
            rows = gen.choice(flux.shape[0], int(gen.integers(1, 40)), replace=False)
            sp = flux[rows, a:a + nc]
            w = wave[a:a + nc]
            bad = gen.random(nc) < 0.1
            if gen.random() < 0.3:
                c = int(gen.integers(nc)); bad[max(0, c - 5):c + 5] = True
            add(w, np.ascontiguousarray(sp).ravel(), bad, nc)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    b = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if b is None or b.any():
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"{n} mean_line_free calls ({none} None) on recipe cases and real LVM spectra matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::mean_line_free; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let (nc, nr) = (v[i] as usize, v[i + 1] as usize); i += 2;
        let w = v[i..i + nc].to_vec(); i += nc; let sp = v[i..i + nc * nr].to_vec(); i += nc * nr;
        let bad: Vec<bool> = v[i..i + nc].iter().map(|x| *x != 0.0).collect(); i += nc;
        match mean_line_free(&w, &sp, &bad, nc) { Some(r) => { o.push(1.0); o.extend(r); } None => o.push(0.0) }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
