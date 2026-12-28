"""Replay of Claude's port of lvmdap.bin_frame.aperture_layout.

Slits: the science rows (targettype == 'science') of the binned handoff SFrames (no hexagonal lattice, no X/Y:
ValueError) and of unbinned real lvmSFrames passed as extra arguments (hexagonal), radii 1-3 and 0 (assign's
error); synthetic square X/Y grids (full, holed, shuffled, negative offsets) and rejected grids (unequal pitch,
duplicates, NaN, single column), alone and alongside unusable xpmm/ypmm. Kind, nominal count, coordinates,
groups, centres and error messages compared exactly."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    g = {"np": np, "DEFAULT_HEX_RADIUS": 2}
    reference(ref, "lvmdap/bin_frame.py", {"axial", "hexdist", "assign", "square_coordinates", "aperture_layout"}, g)
    al = g["aperture_layout"]
    gen = np.random.default_rng(2312)
    slits = []
    for f in list(map(str, frames(root))) + sys.argv[3:]:
        sm = Table(fits.getdata(f, "SLITMAP"))
        sci = sm[np.char.strip(np.asarray(sm["targettype"]).astype(str)) == "science"]
        slits.append(Table({"xpmm": np.asarray(sci["xpmm"], float), "ypmm": np.asarray(sci["ypmm"], float)}))
    for k in range(10):
        nx, ny = gen.integers(2, 25, 2); step = gen.uniform(0.5, 3)
        X, Y = np.meshgrid(np.arange(nx) * step + gen.uniform(-30, 30), np.arange(ny) * step + gen.uniform(-30, 30))
        X, Y = X.ravel(), Y.ravel()
        keep = gen.random(len(X)) < (1.0 if k < 3 else 0.8); keep[:2] = True
        X, Y = X[keep], Y[keep]; p = gen.permutation(len(X)); X, Y = X[p], Y[p]
        if k == 6: X = X.copy(); X[0] = X[0] + 0.3 * step
        if k == 7: X = np.append(X, X[0]); Y = np.append(Y, Y[0])
        if k == 8: X = X.copy(); X[1] = np.nan
        if k == 9: X = np.full(len(X), 1.0)
        t = Table({"X": X, "Y": Y})
        if k % 2: t["xpmm"] = X; t["ypmm"] = Y
        slits.append(t)
    stream, want, n = [], [], 0
    for t in slits:
        for radius in (1, 2, 3, 0):
            def col(c): return np.asarray(t[c], float) if c in t.colnames else None
            for a, b in (("xpmm", "ypmm"), ("X", "Y")):
                if col(a) is None: stream += [0.0]
                else: stream += [1.0, len(t), *col(a), *col(b)]
            stream += [radius]
            try:
                kind, nominal, coords, group, centres = al(t, radius)
                b = kind.encode()
                want += [0.0, len(b), *b, nominal, len(coords), *np.asarray(coords, float).ravel(), *np.asarray(group, float),
                         len(centres), *np.asarray(centres, float).ravel()]
            except ValueError as e:
                b = f"ValueError: {e}".encode(); want += [1.0, len(b), *b]
            n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got != want).any():
        k = np.flatnonzero(got[:min(got.size, want.size)] != want[:min(got.size, want.size)])
        print("mismatch", got.size, want.size, k[:5]); sys.exit(1)
    print(f"bin_frame: aperture_layout {n} calls ({len(slits) - 10} real slits, 10 square grids): {want.size} values exact")


DRIVER = r"""
use lvmdap_rs::bin_frame::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let mut pairs: Vec<Option<(Vec<f64>, Vec<f64>)>> = vec![];
        for _ in 0..2 {
            if v[i] == 0.0 { i += 1; pairs.push(None); continue; }
            let n = v[i + 1] as usize; i += 2;
            pairs.push(Some((v[i..i + n].to_vec(), v[i + n..i + 2 * n].to_vec()))); i += 2 * n;
        }
        let radius = v[i] as i64; i += 1;
        let p0 = pairs[0].as_ref().map(|(a, b)| (a.as_slice(), b.as_slice()));
        let p1 = pairs[1].as_ref().map(|(a, b)| (a.as_slice(), b.as_slice()));
        match aperture_layout(p0, p1, radius) {
            Ok((kind, nominal, coords, group, centres)) => {
                o.extend([0.0, kind.len() as f64]); o.extend(kind.bytes().map(|x| x as f64));
                o.extend([nominal as f64, coords.len() as f64]);
                for c in &coords { o.extend([c[0] as f64, c[1] as f64]); }
                o.extend(group.iter().map(|&x| x as f64));
                o.push(centres.len() as f64); for c in &centres { o.extend([c[0] as f64, c[1] as f64]); }
            }
            Err(e) => { o.extend([1.0, e.len() as f64]); o.extend(e.bytes().map(|x| x as f64)); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
