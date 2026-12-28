"""scipy.spatial.Delaunay / find_simplex / LinearNDInterpolator / griddata (SciPy 1.17.0) vs src/qhull.rs.

Owner decision of 25 Dec 2026: Qhull 8.0.2 (the version bundled with the pinned SciPy), vendored and called through
src/qhull_shim.c; SciPy's triangle search and linear interpolation ported to Rust. This replay confirms on the real
binned frames that the triangles and their order are identical, then compares exactly (bit for bit):
simplices, neighbors, equations, coplanar, good, paraboloid scale/shift, the barycentric transforms,
Delaunay.find_simplex, LinearNDInterpolator (fill NaN) and griddata(method='linear'|'nearest').

Point sets per frame (SLITMAP of lvmSFrame-bin-{3489,6101,6109,9379}): (ra, dec) of all rows, (xpmm, ypmm) of all
rows, science rows only, every other science row and the rows whose index is not a multiple of 3 (anchor-like
subsets). Values: the dec coordinate scaled, and a value from the fibre ids. Queries: every point of the full set
plus a 40x40 grid over the bounding box widened by 10 %.

Usage: check_qhull.py REF BIN_ROOT [UNBINNED_SFRAME ...]
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_wls import native_driver  # noqa: E402

REF, BIN_ROOT = sys.argv[1], Path(sys.argv[2])
EXTRA = [Path(a) for a in sys.argv[3:]]  # optional real unbinned frames (hexagonal grid, cocircular points)
from astropy.io import fits  # noqa: E402
from scipy.spatial import Delaunay  # noqa: E402
from scipy.interpolate import LinearNDInterpolator, griddata  # noqa: E402

DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::qhull::{Delaunay, linear_nd, griddata};
fn rd(b: &[u8], o: &mut usize) -> f64 { let v = f64::from_le_bytes(b[*o..*o+8].try_into().unwrap()); *o += 8; v }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let mut o = 0;
    let n = rd(&b, &mut o) as usize; let pts: Vec<f64> = (0..2*n).map(|_| rd(&b, &mut o)).collect();
    let vals: Vec<f64> = (0..n).map(|_| rd(&b, &mut o)).collect();
    let m = rd(&b, &mut o) as usize; let q: Vec<f64> = (0..2*m).map(|_| rd(&b, &mut o)).collect();
    let mut out = String::new();
    match Delaunay::new(&pts, n, 2) {
        Err(e) => out.push_str(&format!("{{\"err\":{:?}}}", e)),
        Ok(t) => {
            let h = |v: &[f64]| v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join("");
            let cop: Vec<i32> = t.coplanar.iter().flat_map(|c| c.to_vec()).collect();
            let lin = linear_nd(&t, &vals, &q, f64::NAN);
            let gl = griddata(&pts, n, 2, &vals, &q, "linear").unwrap();
            let gn = griddata(&pts, n, 2, &vals, &q, "nearest").unwrap();
            out.push_str(&format!("{{\"simplices\":{:?},\"neighbors\":{:?},\"coplanar\":{:?},\"good\":{:?},\"equations\":\"{}\",\"scale\":\"{}\",\"transform\":\"{}\",\"find\":{:?},\"linear\":\"{}\",\"gl\":\"{}\",\"gn\":\"{}\"}}",
                t.simplices, t.neighbors, cop, t.good, h(&t.equations), h(&[t.paraboloid_scale, t.paraboloid_shift]),
                h(&t.transform), t.find_simplex(&q), h(&lin), h(&gl), h(&gn)));
        }
    }
    std::io::stdout().write_all(out.as_bytes()).unwrap();
}
"""


def hexs(a):
    return "".join(f"{struct.unpack('<Q', struct.pack('<d', float(x)))[0]:016x}" for x in np.ravel(a))


def py_side(pts, vals, q):
    try:
        t = Delaunay(pts)
    except Exception as e:  # QhullError text
        return {"err": f"{type(e).__name__}: {e}"}
    return {
        "simplices": t.simplices.ravel().tolist(), "neighbors": t.neighbors.ravel().tolist(),
        "coplanar": t.coplanar.ravel().tolist(), "good": t.good.ravel().tolist(),
        "equations": hexs(t.equations), "scale": hexs([t.paraboloid_scale, t.paraboloid_shift]),
        "transform": hexs(t.transform), "find": t.find_simplex(q).ravel().tolist(),
        "linear": hexs(LinearNDInterpolator(pts, vals, fill_value=np.nan)(q)),
        "gl": hexs(griddata(pts, vals, q, method="linear")), "gn": hexs(griddata(pts, vals, q, method="nearest")),
    }


def cases():
    for f in sorted(BIN_ROOT.rglob("lvmSFrame-bin-*.fits")) + EXTRA:
        t = fits.getdata(f, "SLITMAP")
        sci = np.asarray(t["targettype"]).astype(str) == "science"
        idx = np.arange(len(t))
        for cname in (("ra", "dec"), ("xpmm", "ypmm")):
            full = np.column_stack([np.asarray(t[c], float) for c in cname])
            ok = np.all(np.isfinite(full), axis=1)
            lo, hi = full[ok].min(0), full[ok].max(0)
            pad = 0.1 * (hi - lo)
            g = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], 40), np.linspace(lo[1] - pad[1], hi[1] + pad[1], 40))
            q = np.vstack([full[ok], np.column_stack([g[0].ravel(), g[1].ravel()])])
            for sname, sel in (("all", ok), ("science", ok & sci), ("science_every_other", ok & sci & (idx % 2 == 0)),
                               ("not_mult3", ok & (idx % 3 != 0))):
                pts = full[sel]
                vals = 1e3 * pts[:, 1] + np.asarray(t["fiberid"], float)[sel] * 1e-3
                yield f"{f.stem}:{'/'.join(cname)}:{sname}", np.ascontiguousarray(pts), vals, np.ascontiguousarray(q)


def main():
    import json
    n_ok = n = 0
    ntri = 0
    with native_driver(None, DRIVER, features="openblas64 qhull") as run:
        for name, pts, vals, q in cases():
            payload = struct.pack("<d", len(pts)) + pts.astype("<f8").tobytes() + vals.astype("<f8").tobytes() \
                + struct.pack("<d", len(q)) + q.astype("<f8").tobytes()
            rs = json.loads(run(payload))
            py = py_side(pts, vals, q)
            n += 1
            bad = [k for k in py if py[k] != rs.get(k)]
            if bad:
                print(f"{name}: MISMATCH {bad}")
            else:
                n_ok += 1
                ntri += len(py.get("simplices", [])) // 3
                print(f"{name}: ok ({len(pts)} points, {len(py.get('simplices', []))//3} triangles, {len(q)} queries)")
    print(f"qhull/Delaunay/find_simplex/LinearND/griddata: {n_ok}/{n} cases identical, {ntri} triangles")
    sys.exit(0 if n_ok == n else 1)


main()
