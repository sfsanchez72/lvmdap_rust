"""Replay of Claude's port of pyFIT3D tools.get_CS_slice.

Flux maps are real LVM SFrame fibre fluxes (108 fibres at fixed wavelengths) reshaped to 12x9, stored as
float32 and float64 `<name>.V.fits.gz` files. Some pixels are set to exactly 0 to exercise the `Ha = 1` path.
Segmentations (`cont_seg.<name>.fits.gz`, int32 and float32) are flux-ranked labels with 0/negative
background. Python and Rust run in separate working directories and the CS.<name>.slice texts are compared
byte for byte. The case with a single-label maximum (np.savetxt fmt error, empty file) is also compared."""
import gzip, os, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools
    from check_wls import native_driver
    from check_batch8_audit import frames
    f = list(map(str, frames(root)))[1]
    with fits.open(f) as hd: flux = np.asarray(hd["FLUX"].data, float)
    ny, nx = 12, 9
    cases = []
    for k, (w, dt, sdt) in enumerate(((3000, np.float32, np.int32), (6500, np.float64, np.float32), (9000, np.float32, np.float32), (2000, np.float64, np.int32))):
        m = np.nan_to_num(flux[: ny * nx, w], nan=0.0).reshape(ny, nx).astype(dt)
        m[0, 0] = 0; m[3, 4] = 0
        order = np.argsort(-m.ravel(), kind="stable")
        seg = np.zeros(ny * nx)
        nlab = 7 if k < 3 else 1
        for r, idx in enumerate(order[:60]): seg[idx] = 1 + r % nlab
        seg[order[60:65]] = -1
        if k == 2: seg = seg + 0.6
        cases.append((f"m{k}", m, seg.reshape(ny, nx).astype(sdt)))
    stream, want = [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("py", "rs"): (tmp / d).mkdir()
        for name, m, seg in cases:
            for d in ("py", "rs"):
                for fn, arr in ((f"cont_seg.{name}.fits.gz", seg), (f"{name}.V.fits.gz", m)):
                    fits.PrimaryHDU(arr).writeto(tmp / d / fn)
        cwd = os.getcwd(); os.chdir(tmp / "py")
        try:
            for name, _, _ in cases:
                try: tools.get_CS_slice(name); want += [1]
                except Exception as e: want += [2] + text(f"{type(e).__name__}: {e}")
                want += text((tmp / "py" / f"CS.{name}.slice").read_text())
                stream += text(name)
        finally:
            os.chdir(cwd)
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(text(str(tmp / "rs")) + stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or not np.array_equal(got, want):
        n = min(got.size, want.size); k = np.flatnonzero(got[:n] != want[:n])
        print("mismatch", got.size, want.size, bytes(got[max(0, k[0] - 60):k[0] + 60].astype(np.uint8)), bytes(want[max(0, k[0] - 60):k[0] + 60].astype(np.uint8))); sys.exit(1)
    print(f"tools: get_CS_slice on {len(cases)} gzipped real-flux maps (float32/float64, int32/float32 segmentations, savetxt fmt error): slice files byte-identical")


DRIVER = r"""
use lvmdap_rs::fit3d_seg_files::get_cs_slice; use std::io::{Read, Write};
fn text(o: &mut Vec<f64>, s: &str) { let b = s.as_bytes(); o.push(b.len() as f64); o.extend(b.iter().map(|&x| x as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0;
    let s = |i: &mut usize| { let n = v[*i] as usize; let t = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&x| x as u8).collect()).unwrap(); *i += 1 + n; t };
    let dir = s(&mut i); std::env::set_current_dir(&dir).unwrap();
    let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let name = s(&mut i);
        match get_cs_slice(&name) { Ok(()) => o.push(1.0), Err(e) => { o.push(2.0); text(&mut o, &e); } }
        text(&mut o, &std::fs::read_to_string(format!("CS.{name}.slice")).unwrap());
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
