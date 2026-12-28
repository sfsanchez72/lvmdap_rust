"""Replay of Claude's ports of pyFIT3D tools.spec_extract_cube and spec_extract_diffuse.

Cubes are real LVM SFrame spectra (nw x 6 x 5 from FLUX rows, NaNs included) in float32 and float64.
Segmentations are int32/float32 labels with 0 background. Label-0 spaxels wrap into the last RSS spectrum
through NumPy indexing. Flux maps are real fibre fluxes (float32/float64).
- spec_extract_cube: normal cases, a larger segmentation, ns == 1 (IndexError), an all-zero segmentation
  (inf size, UnboundLocalError) and a smaller segmentation (SystemExit).
- spec_extract_diffuse: float32 x float32/int16/int32 and float64 products, lower_limit None/0.3.
time.time is pinned. Every file both sides write (RSS, diffuse map, .pt.txt, .spec, test.int.fits, seg.*) must
be byte-identical (gzip outputs compared after decompression), and statuses/error texts must match."""
import os, sys, tempfile, types
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text

NOW = 1766482500.0


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools, io as fio
    fio.time = types.SimpleNamespace(time=lambda: NOW)
    from check_wls import native_driver
    from check_batch8_audit import frames
    f = list(map(str, frames(root)))[1]
    with fits.open(f) as hd: flux = np.asarray(hd["FLUX"].data, float)
    ny, nx, nw = 6, 5, 200
    gen = np.random.default_rng(1815)
    jobs, stream, want = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("py", "rs"): (tmp / d).mkdir()
        def put(name, arr, cards=()):
            for d in ("py", "rs"): fits.PrimaryHDU(arr, header=fits.Header(list(cards))).writeto(tmp / d / name, overwrite=True)
        for k, dt in enumerate((np.float32, np.float64)):
            cube = flux[: ny * nx, 3000 + 400 * k:3000 + 400 * k + nw].T.reshape(nw, ny, nx).astype(dt)
            put(f"cube{k}.fits", cube, [("CRVAL3", 3650.25 + 100 * k), ("CDELT3", 0.5), ("CRPIX3", 1.0)])
        segs = {"segA.fits": gen.integers(0, 7, (ny, nx)).astype(np.int32), "segB.fits": gen.integers(0, 4, (ny + 1, nx + 2)).astype(np.float32),
                "segC.fits": (gen.random((ny, nx)) < 0.5).astype(np.int32), "segD.fits": np.zeros((ny, nx), np.int32), "segE.fits": np.ones((ny - 1, nx), np.int32) * 2,
                "dseg32.fits": (gen.random((ny, nx)) < 0.8).astype(np.float32), "dseg16.fits": (gen.random((ny, nx)) < 0.8).astype(np.int16) * 3,
                "dsegi32.fits": (gen.random((ny, nx)) < 0.8).astype(np.int32), "dseg64.fits": (gen.random((ny, nx)) < 0.8).astype(np.float64)}
        for n, a in segs.items(): put(n, a)
        for k, dt in enumerate((np.float32, np.float64)):
            put(f"ha{k}.fits", np.abs(np.nan_to_num(flux[: ny * nx, 6000 + k])).reshape(ny, nx).astype(dt))
        jobs = [("cube", "cube0.fits", "segA.fits", "rssA.fits", None), ("cube", "cube1.fits", "segB.fits", "fits_dir_rssB.fits", "diffB.fits"),
                ("cube", "cube0.fits", "segC.fits", "rssC.fits", None), ("cube", "cube1.fits", "segD.fits", "rssD.fits", None), ("cube", "cube0.fits", "segE.fits", "rssE.fits", None),
                ("diff", "cube0.fits", "ha0.fits", "dseg32.fits", "drss1.fits", None), ("diff", "cube1.fits", "ha0.fits", "dseg16.fits", "drss2.fits", 0.3),
                ("diff", "cube0.fits", "ha0.fits", "dsegi32.fits", "drss3.fits", None), ("diff", "cube1.fits", "ha1.fits", "dseg64.fits", "drss4.fits.gz", 0.3)]
        cwd = os.getcwd(); os.chdir(tmp / "py")
        try:
            for j in jobs:
                try:
                    if j[0] == "cube": tools.spec_extract_cube(j[1], j[2], j[3], diffuse_output=j[4])
                    else: tools.spec_extract_diffuse(j[1], j[2], j[3], j[4], lower_limit=j[5])
                    want += [1]
                except SystemExit: want += [2] + text("SystemExit")
                except Exception as e: want += [2] + text(f"{type(e).__name__}: {e}")
        finally:
            os.chdir(cwd)
        for j in jobs:
            if j[0] == "cube": stream += [0] + text(j[1]) + text(j[2]) + text(j[3]) + text(j[4] or "")
            else: stream += [1] + text(j[1]) + text(j[2]) + text(j[3]) + text(j[4]) + [-1e300 if j[5] is None else j[5]]
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(text(str(tmp / "rs")) + text(fio.__version__) + [NOW] + stream, float).tobytes()), float)
        want = np.asarray(want, float)
        if got.size != want.size or not np.array_equal(got, want):
            print("status mismatch", bytes(np.clip(got, 0, 255).astype(np.uint8)), bytes(np.clip(want, 0, 255).astype(np.uint8))); sys.exit(1)
        py = sorted(p.name for p in (tmp / "py").iterdir()); rs = sorted(p.name for p in (tmp / "rs").iterdir())
        if py != rs: print("file sets differ", set(py) ^ set(rs)); sys.exit(1)
        import gzip as _gz
        rd = lambda q: _gz.decompress(q.read_bytes()) if q.name.endswith(".gz") else q.read_bytes()
        diff = [n for n in py if rd(tmp / "py" / n) != rd(tmp / "rs" / n)]
        if diff:
            for n in diff:
                a, b = (tmp / "py" / n).read_bytes(), (tmp / "rs" / n).read_bytes()
                k = next((q for q in range(min(len(a), len(b))) if a[q] != b[q]), None); print(n, len(a), len(b), k, a[max(0, (k or 0) - 60):(k or 0) + 60], b[max(0, (k or 0) - 60):(k or 0) + 60])
            sys.exit(1)
        written = [n for n in py if n not in segs and not n.startswith(("cube", "ha"))]
    print(f"tools: spec_extract_cube/spec_extract_diffuse {len(jobs)} calls on real spectra ({int((want == 2).sum())} error paths): "
          f"{len(written)} written files byte-identical, gzip by content ({', '.join(written)})")


DRIVER = r"""
use lvmdap_rs::fit3d_cube_tools::*; use std::io::{Read, Write}; use std::path::Path;
fn text(o: &mut Vec<f64>, s: &str) { let b = s.as_bytes(); o.push(b.len() as f64); o.extend(b.iter().map(|&x| x as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0;
    let s = |i: &mut usize| { let n = v[*i] as usize; let t = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&x| x as u8).collect()).unwrap(); *i += 1 + n; t };
    let dir = s(&mut i); let ver = s(&mut i); let now = v[i]; i += 1;
    std::env::set_current_dir(&dir).unwrap();
    let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let kind = v[i]; i += 1;
        let r = if kind == 0.0 {
            let c = s(&mut i); let sg = s(&mut i); let out = s(&mut i); let dfo = s(&mut i);
            spec_extract_cube(Path::new(&c), Path::new(&sg), &out, if dfo.is_empty() { None } else { Some(&dfo) }, &ver, now)
        } else {
            let c = s(&mut i); let ha = s(&mut i); let sg = s(&mut i); let out = s(&mut i); let ll = v[i]; i += 1;
            spec_extract_diffuse(Path::new(&c), Path::new(&ha), &sg, &out, if ll == -1e300 { None } else { Some(ll) }, &ver, now)
        };
        match r { Ok(()) => o.push(1.0), Err(e) => { o.push(2.0); text(&mut o, &e); } }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
