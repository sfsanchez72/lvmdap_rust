"""Replay of Claude's ports of pyFIT3D tools.get_SN_rss and get_SN_cube on real LVM binned SFrames.

RSS: the full real FLUX arrays (109 x 12401) of 4 SFrames with the real WAVE, for every wmin/wmax branch (defaults,
explicit windows, wmin == wmax, wmin only -> TypeError quirk, wmax only), and copies with injected +-inf values that
exercise the masked mean/std. Cubes: the same fibres arranged on (ny, nx) grids (and a single spaxel, where the
axis-0 reduction is pairwise). Python runs the pinned functions (scipy median_filter, numpy.ma). Outputs and error
status are compared bit for bit. NaN windows are outside the port's modelled domain (see port/discrepancies.md)."""
import itertools
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
import check_batch8_audit as B

WINDOWS = ((None, None), (5000.0, 5300.0), (6550.0, 6600.0), (5589.0, 5589.0), (6500.0, None), (None, 3700.0), (7000.0, 7003.0))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np, "itertools": itertools, "median_filter": median_filter}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"trim_waves"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"get_SN_rss", "get_SN_cube"}, g)
    rng = np.random.default_rng(97)
    want, stream, ncalls, nerr = [], [], 0, 0
    for p in B.frames(root):
        with fits.open(p) as h:
            wave = np.asarray(h["WAVE"].data, dtype=np.float64); flux = h["FLUX"].data.astype(np.float64)
        f2 = flux.copy(); f2[rng.random(f2.shape) < 0.01] = np.inf; f2[rng.random(f2.shape) < 0.005] = -np.inf
        for (wmin, wmax), (kind, data) in itertools.product(WINDOWS, (("rss", flux), ("rss", f2), ("rss", flux[:1]), ("cube", flux[:108]), ("cube", flux[:1]), ("cube", f2[:54]))):
            if kind == "rss":
                args, fn, shape = (data, wave, wmin, wmax), "get_SN_rss", (data.shape[0], 1, data.shape[1])
            else:
                ny, nx = {108: (9, 12), 1: (1, 1), 54: (6, 9)}[data.shape[0]]
                cube = np.ascontiguousarray(data.T.reshape(-1, ny, nx))
                args, fn, shape = (cube, wave, wmin, wmax), "get_SN_cube", (ny, nx, data.shape[1])
            ncalls += 1
            try:
                with np.errstate(all="ignore"):
                    r = g[fn](*args)
                want += [1.0] + [x for a in r for x in np.asarray(a, float).ravel()]
            except (TypeError, RuntimeError):
                want.append(0.0); nerr += 1
            body = args[0].ravel()
            stream += [[1.0 if kind == "cube" else 0.0, *shape, 0.0 if wmin is None else 1.0, wmin or 0.0, 0.0 if wmax is None else 1.0, wmax or 0.0], wave, body]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(B.enc(stream)), dtype=float)
    want = np.array(want)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(got[i], want[i]) for i in d[:3]]}"); sys.exit(1)
    print(f"get_SN_rss/get_SN_cube: {ncalls} calls on 4 real SFrames (full RSS, single-spectrum RSS, +-inf-injected copies, 9x12/6x9/1x1 cubes; "
          f"{len(WINDOWS)} wmin/wmax branches, {nerr} TypeError-quirk or zero-kernel RuntimeError paths) matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::fit3d_file_tools::{get_sn_cube, get_sn_rss}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut out = std::io::stdout().lock(); let mut p = 0; let mut w = |x: f64| out.write_all(&x.to_ne_bytes()).unwrap();
    while p < v.len() {
        let h = &v[p..p + 8]; p += 8;
        let (cube, a, bb, nw) = (h[0] != 0.0, h[1] as usize, h[2] as usize, h[3] as usize);
        let wmin = if h[4] != 0.0 { Some(h[5]) } else { None }; let wmax = if h[6] != 0.0 { Some(h[7]) } else { None };
        let wave = &v[p..p + nw]; p += nw;
        let n = a * bb * nw; let data = &v[p..p + n]; p += n;
        let r = if cube { get_sn_cube(data, nw, a, bb, wave, wmin, wmax) } else { get_sn_rss(data, nw, wave, wmin, wmax) };
        match r { Ok((s, m, g)) => { w(1.0); for x in s.into_iter().chain(m).chain(g) { w(x); } }, Err(_) => w(0.0) }
    }
}
"""

if __name__ == "__main__":
    main()
