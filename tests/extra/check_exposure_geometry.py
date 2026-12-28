"""Replay of gaia_live.exposure_geometry (src/gaia_live.rs) against the pinned Python on the four real SFrames
(primary header + SLITMAP, mean-of-unit-vectors pointing from the real science fibres) and on derived files that keep
the real primary header and SLITMAP but vary: BINRA/BINDEC (float, int, bool, NaN, string, one missing), EXPOSURE
(missing -> EXPNUM, both missing, negative, float, string), telescope values (case/whitespace/NULs, column dropped,
no science fibre left), NaN fibre coordinates and fibre subsets (including a single fibre and RA wrapping near 0/360).
Compared: expnum, ra, dec (float bits), the primary-header logical keyword list (pyfits keeps the physical CONTINUE
cards of long strings, which astropy merges into one logical card), or the exception text."""
import glob, os, random, shutil, sys, tempfile, types
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_local_batch12 import consts

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    gsn = {"np": np}; reference(ref, "lvmdap/gaia_stars.py", {"unit_vectors"}, gsn)
    g = {"np": np, "fits": fits, "Table": Table, "gs": types.SimpleNamespace(unit_vectors=gsn["unit_vectors"])}
    reference(ref, "lvmdap/gaia_live.py", {"exposure_geometry"}, g)
    rng = random.Random(613)
    paths = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    tmp = Path(tempfile.mkdtemp(prefix="expgeom-", dir=os.environ.get("TMPDIR")))
    files = list(paths)
    for i in range(80):
        src = paths[i % len(paths)]
        with fits.open(src) as h:
            hdr = h[0].header.copy(); sm = Table(h["SLITMAP"].data)
        k = i % 16
        if k == 1: hdr["BINRA"] = rng.uniform(0, 360); hdr["BINDEC"] = rng.uniform(-90, 90)
        if k == 2: hdr["BINRA"] = 12; hdr["BINDEC"] = -3
        if k == 3: hdr["BINRA"] = True; hdr["BINDEC"] = 5.5
        if k == 4: hdr["BINRA"] = "12.0"; hdr["BINDEC"] = 1.0
        if k == 5: hdr["BINRA"] = 10.0
        if k == 6: del hdr["EXPOSURE"]; hdr["EXPNUM"] = 777
        if k == 7: del hdr["EXPOSURE"]
        if k == 8: hdr["EXPOSURE"] = -5
        if k == 9: hdr["EXPOSURE"] = 6109.9
        if k == 10: hdr["EXPOSURE"] = " 42 "
        if k == 11: sm["telescope"] = np.array([rng.choice(["SCI", " sci ", "Sci", "skye", "spec", "sci\x00", "s ci"]) for _ in range(len(sm))], "S6")
        if k == 12: sm.remove_column("telescope")
        if k == 13: sm["telescope"] = np.array(["SkyE"] * len(sm), "S4")
        if k == 14:
            idx = sorted(rng.sample(range(len(sm)), rng.choice([1, 2, 7, 50])))
            sm = sm[idx]
        if k == 15:
            ra = np.array(sm["ra"], float); ra[:] = np.where(np.arange(len(ra)) % 2, rng.uniform(359.5, 360), rng.uniform(0, 0.5)); sm["ra"] = ra
        if k in (0, 14) and i % 3 == 0:
            ra = np.array(sm["ra"], float); ra[rng.randrange(len(ra))] = np.nan; sm["ra"] = ra
        f = tmp / f"g{i}.fits"
        fits.HDUList([fits.PrimaryHDU(header=hdr), fits.BinTableHDU(sm, name="SLITMAP")]).writeto(f)
        files.append(str(f))
    want, stream = [], []
    for f in files:
        try:
            e, ra, dec, hdr = g["exposure_geometry"](f)
            want += [1, e, float(ra), float(dec), len(hdr)] + [x for k in hdr.keys() for x in text(k)]
        except Exception as ex:
            want += [2] + text(f"{type(ex).__name__}: {ex}")
        stream += text(f)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    shutil.rmtree(tmp)
    if got.size != want.size or not np.array_equal(got, want):
        n = min(got.size, want.size); bad = np.flatnonzero(got[:n] != want[:n]); print("MISMATCH", got.size, want.size, bad[:5])
        dec = lambda a: "".join(chr(int(x)) if 9 <= x < 0x110000 and float(x).is_integer() else f"[{x}]" for x in a)
        j = int(bad[0]) if bad.size else n; print("PY:", dec(want[max(0, j - 80):j + 120].view(np.float64))); print("RS:", dec(got[max(0, j - 80):j + 120].view(np.float64)))
        sys.exit(1)
    print(f"exposure_geometry: {len(files)} files ({len(paths)} real SFrames + {len(files) - len(paths)} derived) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn rd(v: &[f64], i: &mut usize) -> String { let n = v[*i] as usize; let s = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect()).unwrap(); *i += 1 + n; s }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let f = rd(&v, &mut i);
        match lvmdap_rs::gaia_live::exposure_geometry(&f) {
            Ok((e, ra, dec, h)) => {
                o.extend([1.0, e as f64, ra, dec]);
                let keys: Vec<&str> = h.cards.iter().map(|c| c.keyword.as_str()).filter(|k| *k != "END" && *k != "CONTINUE").collect();
                o.push(keys.len() as f64); for k in keys { txt(&mut o, k); }
            }
            Err(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e) }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
