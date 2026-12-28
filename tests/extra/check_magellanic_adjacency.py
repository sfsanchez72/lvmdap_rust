"""Replay of magellanic_star_cleaning.fiber_adjacency (src/magellanic.rs) against the pinned Python (scipy cKDTree)
on the SLITMAPs of the four real binned SFrames and the real unbinned SFrame 3595 (read-only input), plus written
copies: without xpmm/ypmm (ra/dec unit vectors), with ra/dec renamed fib_ra/fib_dec, without any coordinates,
non-science fibres, a duplicated fiberid, a NaN position, a duplicated position and a single science fibre.
Compared: the adjacency dict (fiber -> sorted neighbour ids, in order) or the exception text."""
import glob, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_local_batch12 import consts
import types

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
EXTRA = Path.home() / "sda2/articulos/LVM/AMRITA/analysis/data/60179/lvmSFrame-00003595.fits"


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    gsn = {"np": np}; reference(str(ref), "lvmdap/gaia_stars.py", {"unit_vectors"}, gsn)
    g = {"np": np, "fits": fits, "cKDTree": cKDTree, "gaia_stars": types.SimpleNamespace(unit_vectors=gsn["unit_vectors"])}
    reference(str(ref), "lvmdap/magellanic_star_cleaning.py", {"fiber_adjacency"}, g)
    sources = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))) + ([str(EXTRA)] if EXTRA.exists() else [])
    want, paths = [], []
    tmp = tempfile.mkdtemp()
    def variant(src, k, mod):
        with fits.open(src) as h:
            prim = fits.PrimaryHDU(header=h[0].header)
            slit = h["SLITMAP"].data
            cols = [c for c in h["SLITMAP"].columns]
            names = [c.name for c in cols]
            data = {c.name: np.array(slit[c.name]) for c in cols}
        sci = np.flatnonzero(np.char.strip(data["targettype"].astype(str)) == "science")
        if mod == "noxy": names = [n for n in names if n not in ("xpmm", "ypmm")]
        if mod == "fib": names = [n for n in names if n not in ("xpmm", "ypmm")]; data["fib_ra"] = data.pop("ra"); data["fib_dec"] = data.pop("dec"); names = [("fib_ra" if n == "ra" else "fib_dec" if n == "dec" else n) for n in names]
        if mod == "nocoord": names = [n for n in names if n not in ("xpmm", "ypmm", "ra", "dec")]
        if mod == "nonsci": data["targettype"] = data["targettype"].copy(); data["targettype"][sci[::3]] = "SKY"
        if mod == "dupid": data["fiberid"] = data["fiberid"].copy(); data["fiberid"][sci[1]] = data["fiberid"][sci[0]]
        if mod == "nan": data["xpmm"] = data["xpmm"].copy(); data["xpmm"][sci[2]] = np.nan
        if mod == "duppos": data["xpmm"] = data["xpmm"].copy(); data["ypmm"] = data["ypmm"].copy(); data["xpmm"][sci[1]] = data["xpmm"][sci[0]]; data["ypmm"][sci[1]] = data["ypmm"][sci[0]]
        if mod == "one": data["targettype"] = data["targettype"].copy(); data["targettype"][sci[1:]] = "sky"
        fmt = {c.name: c.format for c in cols}; fmt["fib_ra"] = fmt.get("ra", "D"); fmt["fib_dec"] = fmt.get("dec", "D")
        t = fits.BinTableHDU.from_columns([fits.Column(name=n, format=fmt[n], array=data[n]) for n in names], name="SLITMAP")
        p = f"{tmp}/v{k}_{mod}.fits"; fits.HDUList([prim, t]).writeto(p); return p
    k = 0
    for src in sources:
        paths.append(src)
        for mod in ("noxy", "fib", "nocoord", "nonsci", "dupid", "nan", "duppos", "one"):
            paths.append(variant(src, k, mod)); k += 1
    nfib = 0
    for p in paths:
        try:
            r = g["fiber_adjacency"](p)
            want += [1, len(r)]
            for f, nb in r.items(): want += [int(f), len(nb), *sorted(int(x) for x in nb)]; nfib += 1
        except Exception as e:
            want += [2] + text(f"{type(e).__name__}: {e}")
    stream = []
    for p in paths: stream += text(p)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"magellanic.fiber_adjacency: {len(paths)} SLITMAPs ({len(sources)} real frames + variants), {nfib} fibre neighbourhoods identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let n = v[i] as usize; let p: String = v[i + 1..i + 1 + n].iter().map(|&c| c as u8 as char).collect(); i += 1 + n;
        match lvmdap_rs::magellanic::fiber_adjacency(&p) {
            Ok(r) => { o.extend([1.0, r.len() as f64]); for (f, nb) in r { o.extend([f as f64, nb.len() as f64]); o.extend(nb.iter().map(|&x| x as f64)); } }
            Err(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e) }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
