"""Replay of gaia_stars.fiber_radii (src/gaia_stars.rs) against the pinned Python: the four real binned SFrames
(SLITMAP nmember 3..19), the real unbinned AMRITA frame (opened read-only; its SLITMAP has no nmember column), and
written variants of the real SLITMAP (nmember zero / negative / float with NaN, duplicate fiberids, no nmember, no
fiberid, upper-case column names, SLITMAP missing, not a FITS file, missing file), with fiberid lists containing
present, absent and repeated ids and three radii. Compared bit for bit."""
import ast, glob, os, sys, tempfile, shutil
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
AMRITA = Path.home() / "sda2/articulos/LVM/AMRITA/analysis/data/60179/lvmSFrame-00003595.fits"


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver
    src = (ref / "lvmdap/gaia_stars.py").read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "fiber_radii")
    g = dict(np=np, FIBER_RADIUS=17.65)
    exec(compile(ast.get_source_segment(src, node), "gaia_stars.py:fiber_radii", "exec"), g)
    fiber_radii = g["fiber_radii"]
    tmp = Path(tempfile.mkdtemp())
    frames = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    with fits.open(frames[0]) as h:
        prim = fits.PrimaryHDU(header=h[0].header); slit = h["SLITMAP"].copy()
    def variant(name, mod):
        cols = [c for c in slit.columns]
        t = fits.BinTableHDU.from_columns(slit.columns, header=slit.header.copy(), name="SLITMAP")
        d = t.data
        if mod == "zero": d["nmember"][::3] = 0; d["nmember"][1::5] = -2
        if mod == "dup": d["fiberid"][5] = d["fiberid"][6]; d["fiberid"][10] = d["fiberid"][40]
        hdus = [prim.copy(), t]
        if mod == "float":
            nm = np.asarray(d["nmember"], float); nm[::4] = np.nan; nm[2::7] = 0.5; nm[3::9] = np.inf
            c = [fits.Column(name=x.name, format=x.format, array=d[x.name]) for x in t.columns if x.name != "nmember"]
            c.append(fits.Column(name="nmember", format="D", array=nm))
            hdus = [prim.copy(), fits.BinTableHDU.from_columns(c, name="SLITMAP")]
        if mod in ("nonmember", "nofiberid", "upper"):
            c = []
            for x in t.columns:
                if mod == "nonmember" and x.name == "nmember": continue
                if mod == "nofiberid" and x.name == "fiberid": continue
                c.append(fits.Column(name=x.name.upper() if mod == "upper" else x.name, format=x.format, array=d[x.name]))
            hdus = [prim.copy(), fits.BinTableHDU.from_columns(c, name="SLITMAP")]
        if mod == "noslit": hdus = [prim.copy(), fits.BinTableHDU.from_columns(slit.columns, name="OTHER")]
        p = tmp / f"{name}.fits"; fits.HDUList(hdus).writeto(p); return str(p)
    files = frames + [str(AMRITA)] + [variant(m, m) for m in ("zero", "dup", "float", "nonmember", "nofiberid", "upper", "noslit")]
    junk = tmp / "junk.fits"; junk.write_text("not fits"); files += [str(junk), str(tmp / "missing.fits")]
    rng = np.random.default_rng(29)
    want, stream, ncalls = [], [], 0
    for f in files:
        try:
            with fits.open(f) as h: ids = np.asarray(h["SLITMAP"].data["fiberid"]) if "SLITMAP" in h else np.arange(1, 50)
        except Exception: ids = np.arange(1, 50)
        lists = [ids, ids[::-1][:30], np.concatenate([ids[:5], [0, -1, 10**6], ids[:5]]), rng.choice(ids, 40), np.array([], int)]
        for fid in lists:
            for radius in (17.65, 1.0, 35.3):
                r = fiber_radii(f, [int(x) for x in fid], radius=radius)
                want += [len(r), *r]
                stream += [len(f), *f.encode(), len(fid), *fid, radius]; ncalls += 1
    stream += [0]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    shutil.rmtree(tmp)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    scaled = int(np.sum(want.view(np.float64) % 1 != 0))
    print(f"gaia_stars.fiber_radii: {ncalls} calls on {len(files)} files (4 real binned, real AMRITA, 7 variants, 2 unreadable) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    loop {
        let n = v[i] as usize; if n == 0 { break; }
        let f = String::from_utf8(v[i + 1..i + 1 + n].iter().map(|&c| c as u8).collect()).unwrap(); i += 1 + n;
        let m = v[i] as usize; let ids: Vec<i64> = v[i + 1..i + 1 + m].iter().map(|&x| x as i64).collect(); i += 1 + m;
        let radius = v[i]; i += 1;
        let r = lvmdap_rs::gaia_stars::fiber_radii(&f, &ids, radius).unwrap();
        o.push(r.len() as f64); o.extend(&r);
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
