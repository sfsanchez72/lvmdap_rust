"""Replay of modelling/auto_rsp_tools.load_rss (src/auto_ssp.rs) against the pinned function, bit for bit (dtype,
shape and values of wl__w, spectra and errors, plus errors).

Inputs:
- the shipped _examples/data m_/e_m_lvmSCFrame-00006109 RSS frames (float32);
- primaries written from real binned SFrame FLUX/IVAR rows: float32 and float64, three or more rows (for the
  output_seds combination), 1-D, NaN/inf errors, and int / float CRVAL1 and CDELT1."""
import glob, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def ser(a):
    a = np.asarray(a)
    a = a.astype(a.dtype.newbyteorder("="))  # FITS data are big-endian; byte order is storage only
    k = "i" if a.dtype.kind == "i" else ("f4" if a.dtype.itemsize == 4 else "f8")
    vals = a.ravel().view(np.uint32 if k == "f4" else np.uint64) if k != "i" else a.ravel()
    return f"{k}{list(a.shape)}:" + ",".join(("%x" % v) if k != "i" else str(v) for v in vals)


def main():
    ref = sys.argv[1]
    g = {"np": np, "fits": fits}
    reference(ref, "lvmdap/modelling/auto_rsp_tools.py", {"load_rss"}, g)
    fn = g["load_rss"]
    g2 = {"np": np, "fits": fits}
    reference(ref, "lvmdap/pyFIT3D/common/auto_ssp_tools.py", {"load_rss"}, g2)
    fns = [fn, g2["load_rss"]]
    tmp = Path(tempfile.mkdtemp(dir=__import__("os").environ.get("TMPDIR")))
    ex = Path(ref) / "_examples/data"
    f = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))[0]
    with fits.open(f) as h:
        F = np.asarray(h["FLUX"].data)[:5, :3000] * 1e16; IV = np.asarray(h["IVAR"].data)[:5, :3000]
    with np.errstate(divide="ignore", invalid="ignore"):
        E = 1 / np.sqrt(IV) * 1e16
    def wr(name, data, crval, cdelt):
        hd = fits.PrimaryHDU(data); hd.header["CRVAL1"] = crval; hd.header["CDELT1"] = cdelt
        p = tmp / name; hd.writeto(p, overwrite=True); return str(p)
    files = {
        "ex": str(ex / "m_lvmSCFrame-00006109.fits"), "exe": str(ex / "e_m_lvmSCFrame-00006109.fits"),
        "f4": wr("f4.fits", F.astype(np.float32), 3600, 0.5), "f8": wr("f8.fits", F.astype(np.float64), 3600.25, 0.5),
        "e4": wr("e4.fits", E.astype(np.float32), 3600, 0.5), "e8": wr("e8.fits", np.where(np.arange(3000) % 97 == 0, np.inf, E), 3600, 0.5),
        "int": wr("int.fits", F[:3].astype(np.float32), 3600, 1), "fint": wr("fint.fits", F[:3].astype(np.float64), 3600.5, 2),
        "one": wr("one.fits", F[0].astype(np.float32), 3600.0, 0.5), "two": wr("two.fits", F[:2].astype(np.float32), 3600, 0.5),
    }
    cases = [("ex", "exe", False), ("ex", None, False), ("ex", "exe", True), ("f4", "e4", False), ("f4", None, True), ("f4", "e4", True),
             ("f8", "e8", False), ("f8", None, False), ("f8", "e8", True), ("int", None, True), ("fint", None, False), ("fint", "e8", True),
             ("one", None, False), ("one", None, True), ("two", None, True), ("f4", "e8", False), ("f8", "e4", True)]
    want, blob = [], []
    for fn in fns:
      for s, e, o in cases:
        try:
            w, sp, er = fn(files[s], None if e is None else files[e], output_seds=o)
            want.append("|".join([ser(w), ser(sp), ser(er)]))
        except Exception as ex_:
            want.append(f"{type(ex_).__name__}: {ex_}")
        blob.append(f"{files[s]}\t{files[e] if e else ''}\t{int(o)}")
    cases = cases + cases
    with native_driver(None, DRIVER) as run:
        got = run("\n".join(blob).encode()).decode().split("\0")[:-1]
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b:
            k = next(j for j in range(min(len(a), len(b))) if a[j] != b[j]) if a[:min(len(a), len(b))] != b[:min(len(a), len(b))] else min(len(a), len(b))
            print("MISMATCH", cases[i], len(a), len(b), "\n rust:", a[max(0, k - 80):k + 120], "\n py:  ", b[max(0, k - 80):k + 120]); sys.exit(1)
    if len(got) != len(want): print("MISMATCH count"); sys.exit(1)
    nerr = sum(w.split(":")[0].endswith("Error") for w in want)
    print(f"auto_rsp_tools.load_rss and pyFIT3D auto_ssp_tools.load_rss (same code): {len(want)} loads (shipped RSS example frames, real SFrame rows as f4/f8 primaries; {nerr} errors), "
          f"dtypes, shapes and values bitwise identical")


DRIVER = r"""
use std::io::{Read, Write}; use std::path::Path;
use lvmdap_rs::auto_ssp::*;
fn ser(a: &RssArray) -> String { match a {
  RssArray::F32(v, s) => format!("f4{:?}:{}", s, v.iter().map(|x| format!("{:x}", x.to_bits())).collect::<Vec<_>>().join(",")),
  RssArray::F64(v, s) => format!("f8{:?}:{}", s, v.iter().map(|x| format!("{:x}", x.to_bits())).collect::<Vec<_>>().join(",")) } }
fn main(){ let mut b = String::new(); std::io::stdin().read_to_string(&mut b).unwrap(); let mut o = String::new();
 for line in b.lines() { let p: Vec<&str> = line.split('\t').collect();
  let r = load_rss(Path::new(p[0]), if p[1].is_empty() { None } else { Some(Path::new(p[1])) }, p[2] == "1");
  o.push_str(&match r { Ok((w, s, e)) => { let ws = match &w {
      RssWave::Int(v) => format!("i[{}]:{}", v.len(), v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")),
      RssWave::Float(v) => format!("f8[{}]:{}", v.len(), v.iter().map(|x| format!("{:x}", x.to_bits())).collect::<Vec<_>>().join(",")) };
    format!("{}|{}|{}", ws, ser(&s), ser(&e)) } Err(e) => e }); o.push('\0'); }
 std::io::stdout().write_all(o.as_bytes()).unwrap(); }
"""

if __name__ == "__main__":
    main()
