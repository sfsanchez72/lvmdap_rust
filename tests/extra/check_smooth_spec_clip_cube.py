"""Replay of Claude's port of pyFIT3D tools.smooth_spec_clip_cube (BLOCKED after the worker attempts).

Cubes (nw, ny, nx) are built from real binned fibre spectra (real NaN/inf kept) arranged on spatial grids;
wavebox widths 75 (the pinned gas_cube_extractor call), 1, 3, 4, 5, 31 and 200 (> nw, periodic wrap); wavepix
ranges (10, 1860) as pinned, plus negative and inverted bounds (the slice acts on the spatial y axis, a pinned
quirk); an all-zero column and an all-NaN column exercise the finite.any() skip. Compared bit for bit with SciPy
1.17 median_filter(mode='wrap')."""
import sys
from copy import copy
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    import ast
    st = ast.parse((Path(ref) / "lvmdap/pyFIT3D/common/stats.py").read_text())
    g = {"np": np, "copy": copy, "median_filter": median_filter}
    g["_STATS_POS"] = ast.literal_eval(next(n for n in st.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_STATS_POS").value)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"pdl_stats"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"smooth_spec_clip_cube"}, g)
    gen = np.random.default_rng(2236)
    stream, want, calls = [], [], 0
    for name, wave, flux, err, lsf in frames(root):
        for _ in range(9):
            nw = int(gen.choice([120, 300, 64])); ny, nx = int(gen.integers(2, 8)), int(gen.integers(2, 7))
            a = int(gen.integers(0, wave.size - nw))
            fib = gen.choice(flux.shape[0], ny * nx)
            cube = np.ascontiguousarray(flux[fib, a:a + nw].T.reshape(nw, ny, nx)).astype(float)
            if calls % 5 == 0:
                cube[:, :, 0] = 0.0
            if calls % 7 == 0:
                cube[:, :, -1] = np.nan
            for w, lo, hi in ((75, 10, 1860), (1, 10, 1860), (3, 0, 4), (4, 2, -1), (5, -3, 100), (31, 1, 1), (200, 5, 2)):
                r = g["smooth_spec_clip_cube"](copy(cube), wavebox_width=w, sigma=1.5, wavepix_min=lo, wavepix_max=hi)
                stream += [nw, ny, nx, w, lo, hi, *cube.ravel()]; want += list(r.ravel()); calls += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size, None if bad is None else (np.flatnonzero(bad)[:5], bad.sum())); sys.exit(1)
    print(f"smooth_spec_clip_cube: {calls} calls on real fibre cubes (widths 75/1/3/4/5/31/200, pinned and edge wavepix bounds) "
          f"matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::smooth_spec_clip_cube; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let (nw, ny, nx, w) = (v[i] as usize, v[i + 1] as usize, v[i + 2] as usize, v[i + 3] as usize);
        let (lo, hi) = (v[i + 4] as i64, v[i + 5] as i64); i += 6;
        let m = nw * ny * nx; let cube = &v[i..i + m]; i += m;
        o.extend(smooth_spec_clip_cube(cube, nw, ny, nx, w, 1.5, lo, hi).unwrap());
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
