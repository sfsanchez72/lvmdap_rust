"""Replay of gaia_stars.aperture_lookup and light_fraction (src/gaia_stars.rs) against the pinned Python.
1. The complete 2001 x 2001 float32 aperture table (scipy.stats.ncx2.cdf through Boost chndtr / cephes chdtr),
   compared bitwise.
2. light_fraction on real fibre geometry: for each of the four real binned SFrames, separations from every fibre to
   every other fibre centre (SLITMAP ra/dec, the separation formula of `pairs`), with the real per-fibre aperture radii
   (`fiber_radii`), seeing 0.6-4 arcsec, plus scalar radii, one-element and empty arrays and the out-of-bounds
   ValueError (NaN separation, negative radius, NaN seeing).
Values are compared bitwise; error messages exactly."""
import ast, glob, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import ncx2
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def load(ref):
    src = (ref / "lvmdap/gaia_stars.py").read_text()
    g = {"np": np, "ncx2": ncx2, "RegularGridInterpolator": RegularGridInterpolator, "lru_cache": lru_cache,
         "fits": fits}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in ("aperture_lookup", "light_fraction", "unit_vectors", "fiber_radii"):
            exec(compile(ast.Module([node], []), "gaia_stars", "exec"), g)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") in ("FIBER_RADIUS",) for t in node.targets):
            exec(compile(ast.Module([node], []), "gaia_stars", "exec"), g)
    return g


def main():
    ref = Path(sys.argv[1])
    g = load(ref)
    from check_wls import native_driver
    table = g["aperture_lookup"]().values
    assert table.dtype == np.float32 and table.shape == (2001, 2001)
    cases = []   # (sep array, radius array, seeing)
    for f in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        slit = fits.getdata(f, "SLITMAP")
        sci = np.flatnonzero(np.char.strip(np.asarray(slit["targettype"], str)) == "science")
        ids = np.asarray(slit["fiberid"])[sci]
        rad = np.asarray(g["fiber_radii"](f, ids), dtype=float)
        u = g["unit_vectors"](slit["ra"][sci], slit["dec"][sci])
        ok = np.isfinite(u).all(axis=1)
        u, rad = u[ok], rad[ok]
        d = np.linalg.norm(u[:, None, :] - u[None, :, :], axis=2)
        sep = np.rad2deg(2 * np.arcsin(d / 2)) * 3600
        fib = np.repeat(np.arange(len(u)), len(u))
        for seeing in (0.6, 1.1, 2.0, 3.7):
            cases.append((sep.ravel(), rad[fib], seeing))
        cases.append((sep.ravel()[:500], np.array([17.65]), 1.5))
    cases += [(np.array([3.0]), np.array([17.65]), 2.0), (np.array([], dtype=float), np.array([17.65]), 2.0),
              (np.array([np.nan, 1.0]), np.array([17.65]), 2.0), (np.array([1.0]), np.array([-3.0]), 2.0),
              (np.array([1.0]), np.array([17.65]), np.nan), (np.array([0.0, 1e6]), np.array([1e-3, 5e4]), 0.0)]
    want = []
    for sep, rad, seeing in cases:
        try:
            r = g["light_fraction"](sep, rad if rad.size > 1 else float(rad[0]), seeing)
            want.append(("ok", np.asarray(r, dtype=float)))
        except ValueError as e:
            want.append(("err", str(e)))
    blob = bytearray()
    for sep, rad, seeing in cases:
        blob += np.asarray([sep.size, rad.size, seeing], "<f8").tobytes() + sep.astype("<f8").tobytes() + rad.astype("<f8").tobytes()
    code = """use std::io::{Read, Write};
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
 let mut out = std::io::stdout().lock();
 let t = lvmdap_rs::gaia_stars::aperture_lookup();
 for x in &t.values { out.write_all(&x.to_le_bytes()).unwrap(); }
 let mut i = 0; while i < v.len() { let n = v[i] as usize; let m = v[i+1] as usize; let s = v[i+2]; i += 3;
  let sep = &v[i..i+n]; i += n; let rad = &v[i..i+m]; i += m;
  match lvmdap_rs::gaia_stars::light_fraction(sep, rad, s) {
   Ok(r) => { out.write_all(b"O").unwrap(); out.write_all(&(r.len() as u64).to_le_bytes()).unwrap(); for x in r { out.write_all(&x.to_le_bytes()).unwrap(); } }
   Err(e) => { out.write_all(b"E").unwrap(); out.write_all(&(e.len() as u64).to_le_bytes()).unwrap(); out.write_all(e.as_bytes()).unwrap(); } } } }"""
    with native_driver(None, code) as run:
        raw = run(bytes(blob))
    got_table = np.frombuffer(raw[:table.size * 4], "<f4").reshape(table.shape)
    tbad = np.sum(got_table.view(np.uint32) != table.view(np.uint32))
    if tbad:
        print("TABLE MISMATCH", tbad); sys.exit(1)
    pos = table.size * 4; nvals = 0
    for k, (kind, w) in enumerate(want):
        tag = raw[pos:pos + 1]; ln = int.from_bytes(raw[pos + 1:pos + 9], "little"); pos += 9
        if tag == b"O":
            r = np.frombuffer(raw[pos:pos + 8 * ln], "<f8"); pos += 8 * ln
            if kind != "ok" or r.size != w.size or not np.all((r.view(np.uint64) == w.view(np.uint64)) | (np.isnan(r) & np.isnan(w))):
                print("MISMATCH case", k, kind, w[:5] if kind == "ok" else w, r[:5]); sys.exit(1)
            nvals += r.size
        else:
            e = raw[pos:pos + ln].decode(); pos += ln
            if kind != "err" or e != w:
                print("MISMATCH case", k, kind, w, e); sys.exit(1)
    print(f"gaia_stars.aperture_lookup: 2001x2001 float32 table bitwise identical; light_fraction: {len(cases)} calls on the four real SFrames' fibre geometry ({nvals} values) and error paths, identical")


if __name__ == "__main__":
    main()
