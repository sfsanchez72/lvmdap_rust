"""Replay of Claude's port of lvmdap.bin_frame.axial (and the cKDTree k=2 distances it uses).

Positions: SLITMAP xpmm/ypmm science rows of the binned handoff SFrames (axial refuses them) and of unbinned real
lvmSFrames passed as extra arguments (read-only), plus rotated/scaled/shifted copies of the real lattices and a
jittered copy (refused). Compared bit for bit: every cKDTree(xy).query(xy, k=2) distance, and axial's rounded
coordinates, centred positions, a1, a2 or the error message."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    g = {"np": np}
    reference(ref, "lvmdap/bin_frame.py", {"axial"}, g)
    ax = g["axial"]
    gen = np.random.default_rng(2312)
    sets, real = [], 0
    for f in list(map(str, frames(root))) + sys.argv[3:]:
        sm = Table(fits.getdata(f, "SLITMAP"))
        sci = np.char.strip(np.asarray(sm["telescope"]).astype(str)) == "Sci"
        xy = np.column_stack((sm["xpmm"][sci], sm["ypmm"][sci])).astype(float)
        sets.append(xy); real += 1
        if len(xy) > 200:
            for _ in range(3):
                a = gen.uniform(0, 2 * np.pi); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                sets.append((xy @ R.T) * gen.uniform(0.5, 3) + gen.uniform(-50, 50, 2))
            sets.append(xy + gen.normal(0, 0.05 * np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]), xy.shape))
    stream, want = [], []
    for xy in sets:
        stream += [len(xy), *xy.ravel()]
        want += list(cKDTree(xy).query(xy, k=2)[0][:, 1])
        try:
            rounded, centred, a1, a2 = ax(xy)
            want += [0.0, *rounded.astype(float).ravel(), *centred.ravel(), *a1, *a2]
        except (ValueError, np.linalg.LinAlgError) as e:
            b = f"{type(e).__name__}: {e}".encode(); want += [1.0, len(b), *b]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero(got[:k].view("u8") != want[:k].view("u8"))
    if got.size != want.size or badw.size:
        print("mismatch", got.size, want.size, badw.size, [(int(i), got[i], want[i]) for i in badw[:5]]); sys.exit(1)
    ok = sum(1 for xy in sets if not _refused(ax, xy))
    print(f"bin_frame: axial {len(sets)} position sets ({real} real frames, {ok} accepted lattices) incl. cKDTree k=2 distances: {want.size} values bit-exact")


def _refused(ax, xy):
    try: ax(xy); return False
    except (ValueError, np.linalg.LinAlgError): return True


DRIVER = r"""
use lvmdap_rs::bin_frame::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        let xy: Vec<[f64; 2]> = (0..n).map(|k| [v[i + 2 * k], v[i + 2 * k + 1]]).collect(); i += 2 * n;
        o.extend(knn2_distances(&xy));
        match axial(&xy) {
            Ok((r, c, a1, a2)) => { o.push(0.0); for p in &r { o.extend([p[0] as f64, p[1] as f64]); }
                for p in &c { o.extend(p); } o.extend(a1); o.extend(a2); }
            Err(e) => { o.extend([1.0, e.len() as f64]); o.extend(e.bytes().map(|x| x as f64)); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
