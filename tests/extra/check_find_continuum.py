"""Replay of Claude's port of dap_tools.find_continuum on real LVM binned SFrame spectra.

Rows of the real FLUX arrays (12401 pixels; float64) of 4 SFrames, with the default arguments and variations of niter,
thresh, median_box_max (including a box larger than the spectrum) and median_box_min (<= 3, > 3); plus sub-windows
with injected NaN and an all-negative spectrum. Python runs the pinned function with its pinned helpers
(pyFIT3D stats.median_filter, adaptive_smooth, scipy median_filter). Outputs and ValueError status bit for bit."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
import check_batch8_audit as B

ARGS = ((15, 0.8, 100, 1), (3, 0.5, 30, 5), (15, 0.95, 100, 11), (6, 0.8, 7000, 1), (15, 0.8, 40, 3), (2, 0.9, 12, 4))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np, "median_filter": median_filter, "copy": __import__("copy").copy, "print_verbose": lambda *a, **k: None}
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"median_filter", "round_up_to_odd"}, g)
    g["st_median_filter"] = g.pop("median_filter")
    g["median_filter"] = median_filter
    reference(ref, "lvmdap/dap_tools.py", {"adaptive_smooth", "find_continuum"}, g)
    rng = np.random.default_rng(4933)
    calls = []
    for p in B.frames(root):
        flux = fits.getdata(p, "FLUX").astype(np.float64)
        for k, a in enumerate(ARGS):
            calls.append((flux[int(rng.integers(0, flux.shape[0]))].copy(), a))
        w = flux[5, 3000:3600].copy(); w[[10, 200, 201]] = np.nan
        calls.append((w, (15, 0.8, 50, 5)))
        calls.append((-np.abs(flux[7, 100:400]) - 1.0, (5, 0.8, 20, 1)))
    want, stream, nerr = [], [], 0
    for s, (ni, th, mx, mn) in calls:
        try:
            with np.errstate(all="ignore"):
                out = g["find_continuum"](s.copy(), niter=ni, thresh=th, median_box_max=mx, median_box_min=mn)
            want += [1.0] + list(np.asarray(out, float))
        except ValueError:
            want.append(0.0); nerr += 1
        stream += [[s.size, ni, th, mx, mn], s]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(B.enc(stream)), dtype=float)
    want = np.array(want)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(got[i], want[i]) for i in d[:3]]}"); sys.exit(1)
    print(f"find_continuum: {len(calls)} calls on real SFrame spectra (12401-pixel rows, {len(ARGS)} argument sets incl. a box larger "
          f"than the spectrum, NaN-injected windows, an all-negative spectrum; {nerr} ValueError) matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::find_continuum; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut out = std::io::stdout().lock(); let mut p = 0; let mut w = |x: f64| out.write_all(&x.to_ne_bytes()).unwrap();
    while p < v.len() {
        let h = &v[p..p + 5]; p += 5; let n = h[0] as usize;
        let s = &v[p..p + n]; p += n;
        match find_continuum(s, h[1] as usize, h[2], h[3] as i64, h[4] as i64) { Ok(r) => { w(1.0); for x in r { w(x); } }, Err(_) => w(0.0) }
    }
}
"""

if __name__ == "__main__":
    main()
