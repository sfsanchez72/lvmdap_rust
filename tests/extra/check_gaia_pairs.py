"""Replay of gaia_stars.pairs (src/gaia_stars.rs) against the pinned Python (cKDTree.query_ball_point, light_fraction).
Fibres: the science fibres of the four real binned SFrames (SLITMAP ra/dec, real `fiber_radii` apertures); stars:
the fibre centres of the other frames plus seeded random positions over each field (a few with NaN coordinates).
Seeing 0.8-3 arcsec, scalar and per-fibre radii, empty inputs, no neighbours, and the ValueErrors. Outputs (fibre and
star indices exactly, separations and fractions bitwise). The smallest relative distance of any candidate's squared
chord to the ball radius is reported to show that no boundary case occurs (the tree's node shortcuts are not
modelled)."""
import ast, glob, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from scipy.stats import ncx2
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def load(ref):
    src = (ref / "lvmdap/gaia_stars.py").read_text()
    g = {"np": np, "ncx2": ncx2, "RegularGridInterpolator": RegularGridInterpolator, "lru_cache": lru_cache,
         "fits": fits, "cKDTree": cKDTree, "Table": Table}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.Assign)):
            try: exec(compile(ast.Module([node], []), "gaia_stars", "exec"), g)
            except Exception: pass
    return g


def main():
    ref = Path(sys.argv[1]); g = load(ref)
    from check_wls import native_driver
    rng = np.random.default_rng(1223)
    frames = []
    for f in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        slit = fits.getdata(f, "SLITMAP")
        sci = np.flatnonzero(np.char.strip(np.asarray(slit["targettype"], str)) == "science")
        frames.append((np.asarray(slit["ra"][sci], float), np.asarray(slit["dec"][sci], float),
                       np.asarray(g["fiber_radii"](f, np.asarray(slit["fiberid"])[sci]), float)))
    cases = []
    for k, (ra, dec, rad) in enumerate(frames):
        sra = np.concatenate([frames[(k + 1) % 4][0], np.median(ra) + rng.uniform(-0.25, 0.25, 3000) / np.cos(np.deg2rad(np.median(dec)))])
        sdec = np.concatenate([frames[(k + 1) % 4][1], np.median(dec) + rng.uniform(-0.25, 0.25, 3000)])
        sra[:3] = np.nan
        for seeing in (0.8, 1.6, 3.0):
            cases.append((ra, dec, sra, sdec, rad, seeing))
        cases.append((ra, dec, sra, sdec, np.array([17.65]), 2.0))
        # stars exactly on the fibre centres (zero separations)
        cases.append((ra[:20], dec[:20], ra[:20].copy(), dec[:20].copy(), np.array([17.65]), 1.5))
    ra, dec, rad = frames[0]
    cases += [(ra, dec, np.array([]), np.array([]), rad, 2.0), (np.array([]), np.array([]), ra, dec, np.array([17.65]), 2.0),
              (ra[:5], dec[:5], ra[:5] + 10, dec[:5], np.array([17.65]), 2.0),
              (ra, dec, ra, dec, rad, 0.0), (ra, dec, ra, dec, np.array([-1.0]), 2.0), (ra, dec, ra, dec, np.array([np.nan]), 2.0),
              (ra, dec, ra, dec, rad[:3], 2.0), (np.array([np.nan, ra[0]]), np.array([dec[0], dec[0]]), ra[:4], dec[:4], np.array([17.65]), 2.0)]
    want = []; gap = np.inf
    for fra, fdec, sra, sdec, rad, seeing in cases:
        fibers = Table({"ra": fra, "dec": fdec}); stars = Table({"ra": sra, "dec": sdec})
        try:
            r = g["pairs"](fibers, stars, rad if rad.size > 1 else float(rad[0]), seeing)
            want.append(("ok", r))
            f = g["unit_vectors"](fra, fdec); s = g["unit_vectors"](sra, sdec)
            fi = np.flatnonzero(np.isfinite(f).all(axis=1)); si = np.flatnonzero(np.isfinite(s).all(axis=1))
            if fi.size and si.size:
                radb = np.broadcast_to(np.asarray(rad if rad.size > 1 else rad[0], float), (len(fra),))
                ub = g["chord"]((radb + 3 * seeing) / 3600)[fi] ** 2
                d = ((s[si][None, :, :] - f[fi][:, None, :]) ** 2).sum(axis=2)
                gap = min(gap, float(np.min(np.abs(d - ub[:, None]) / ub[:, None])))
        except ValueError as e:
            want.append(("err", str(e)))
    blob = bytearray()
    for fra, fdec, sra, sdec, rad, seeing in cases:
        blob += np.asarray([fra.size, sra.size, rad.size, seeing], "<f8").tobytes()
        for a in (fra, fdec, sra, sdec, rad): blob += np.asarray(a, "<f8").tobytes()
    code = """use std::io::{Read, Write};
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
 let mut out = std::io::stdout().lock(); let mut i = 0;
 while i < v.len() { let (nf, ns, nr, see) = (v[i] as usize, v[i+1] as usize, v[i+2] as usize, v[i+3]); i += 4;
  let fra = &v[i..i+nf]; i += nf; let fdec = &v[i..i+nf]; i += nf; let sra = &v[i..i+ns]; i += ns; let sdec = &v[i..i+ns]; i += ns; let rad = &v[i..i+nr]; i += nr;
  match lvmdap_rs::gaia_stars::pairs(fra, fdec, sra, sdec, rad, see) {
   Ok((a, b2, c, d)) => { out.write_all(b"O").unwrap(); out.write_all(&(a.len() as u64).to_le_bytes()).unwrap();
     for x in a { out.write_all(&(x as f64).to_le_bytes()).unwrap(); } for x in b2 { out.write_all(&(x as f64).to_le_bytes()).unwrap(); }
     for x in c { out.write_all(&x.to_le_bytes()).unwrap(); } for x in d { out.write_all(&x.to_le_bytes()).unwrap(); } }
   Err(e) => { out.write_all(b"E").unwrap(); out.write_all(&(e.len() as u64).to_le_bytes()).unwrap(); out.write_all(e.as_bytes()).unwrap(); } } } }"""
    with native_driver(None, code) as run:
        raw = run(bytes(blob))
    pos = 0; npairs = 0
    for k, (kind, w) in enumerate(want):
        tag = raw[pos:pos + 1]; ln = int.from_bytes(raw[pos + 1:pos + 9], "little"); pos += 9
        if tag == b"O":
            arr = np.frombuffer(raw[pos:pos + 32 * ln], "<f8").reshape(4, ln); pos += 32 * ln
            ok = kind == "ok" and all(np.asarray(w[0]).size == ln for _ in [0])
            if ok:
                ok = (np.array_equal(arr[0].astype(np.int64), np.asarray(w[0], np.int64)) and np.array_equal(arr[1].astype(np.int64), np.asarray(w[1], np.int64))
                      and np.array_equal(arr[2].view(np.uint64), np.asarray(w[2], float).view(np.uint64)) and np.array_equal(arr[3].view(np.uint64), np.asarray(w[3], float).view(np.uint64)))
            if not ok:
                print("MISMATCH case", k, kind, (len(w[0]) if kind == "ok" else w), ln); sys.exit(1)
            npairs += ln
        else:
            e = raw[pos:pos + ln].decode(); pos += ln
            if kind != "err" or e != w:
                print("MISMATCH case", k, kind, w, e); sys.exit(1)
    print(f"gaia_stars.pairs: {len(cases)} calls on the four real SFrames' fibres ({npairs} kept pairs) and error paths, identical; min relative |d^2 - r^2| / r^2 = {gap:.3g}")


if __name__ == "__main__":
    main()
