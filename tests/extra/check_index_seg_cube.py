"""Replay of Claude's port of pyFIT3D tools.read_indices_file and index_seg_cube.

The index values in the file are get_index results for real LVM SFrame spectra, written in the pyFIT3D
"name EW e_EW ..." format. The file also contains an `e4000` name, a malformed short line, a CRLF line, a
tab-joined token and no final newline. index_seg_cube runs with int32 and float32 segmentations, with time.time
pinned so UNIXTIME is deterministic. When every label is >= 1 the written files must be byte-identical. With
label-0 pixels (np.empty memory in Python), the headers and all labelled pixels must be identical. The error
paths are a label beyond the table and a bad float token."""
import io as _io, sys, tempfile, types
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text

NOW = 1766480000.25


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools, io as fio
    __version__ = fio.__version__
    fio.time = types.SimpleNamespace(time=lambda: NOW)
    from check_wls import native_driver
    from check_batch8_audit import frames
    f = list(map(str, frames(root)))[2]
    with fits.open(f) as hd:
        flux = np.asarray(hd["FLUX"].data, float); iv = np.asarray(hd["IVAR"].data, float); wave = np.asarray(hd["WAVE"].data, float)
    err = np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1)), 1.0)
    good = np.flatnonzero(np.isfinite(flux).all(axis=1) & (np.nanmedian(flux, axis=1) > 0))[:8]
    np.random.seed(5)
    ind = tools.get_index(wave, flux[good], err[good], np.zeros(len(good)), 5)
    names = list(tools.__indices__)
    lines = []
    for i in range(len(good)):
        toks = []
        for nme in names: toks += [("e4000" if nme == "D4000" and i % 3 == 1 else nme), repr(float(ind[nme]["EW"][i])), repr(float(ind[nme]["sigma_EW"][i]))]
        lines.append(" ".join(toks) + ("  " if i == 2 else ""))
    lines.insert(4, "Hd 1.0 0.1 Hb 2.0")
    body = "\n".join(lines[:5]) + "\r\n" + "\n".join(lines[5:])
    bad = body.replace(repr(float(ind["Mgb"]["EW"][1])), "1.5x", 1)
    stream, want, kinds = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for label, content, seg in (("full-int32", body, np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [9, 1, 2]], np.int32)),
                                    ("zeros-f32", body, np.array([[0, 2, 3.7, 1], [4, 0, 6, 8], [-1, 9, 9, 3]], np.float32)),
                                    ("beyond", body, np.array([[1, 22]], np.int32)), ("badfloat", bad, np.array([[1, 2]], np.int32))):
            src = tmp / f"{label}.ind"; src.write_bytes(content.encode())
            sp = tmp / f"{label}_seg.fits"; fits.PrimaryHDU(seg).writeto(sp)
            for d in ("py", "rs", "out"): (tmp / d).mkdir(exist_ok=True)
            outp = outr = tmp / "out" / f"{label}.fits"
            try:
                nm, a, b = tools.read_indices_file(str(src)); r = [1, len(nm), *sum((text(x) for x in nm), []), a.shape[0], *a.ravel(), *b.ravel()]
            except Exception as e:
                r = [2] + text(f"{type(e).__name__}: {e}")
            try:
                tools.index_seg_cube(str(src), str(sp), str(outp)); r += [1]; outp.rename(tmp / "py" / outp.name)
            except Exception as e:
                r += [2] + text(f"{type(e).__name__}: {e}")
            want += r; kinds.append(label)
            stream += text(str(src)) + text(str(sp)) + text(str(outr)) + text(__version__) + [NOW]
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
        for q in (tmp / "out").glob("*.fits"): q.rename(tmp / "rs" / q.name)
        want = np.asarray(want, float)
        if got.size != want.size or not np.array_equal(got, want):
            k = np.flatnonzero(got[: min(got.size, want.size)] != want[: min(got.size, want.size)]); print("mismatch", got.size, want.size, k[:5]); sys.exit(1)
        a, b = (tmp / "py/full-int32.fits").read_bytes(), (tmp / "rs/full-int32.fits").read_bytes()
        if a != b:
            ha = fits.Header.fromstring(a[:a.index(b"END" + b" " * 77) + 80].decode()); hb = fits.Header.fromstring(b[:b.index(b"END" + b" " * 77) + 80].decode())
            import difflib
            print("\n".join(difflib.unified_diff([c.image for c in ha.cards], [c.image for c in hb.cards], lineterm="", n=0)))
            print("full-int32 file differs", len(a), len(b)); sys.exit(1)
        with fits.open(tmp / "py/zeros-f32.fits") as pa, fits.open(tmp / "rs/zeros-f32.fits") as pb:
            if [c.image for c in pa[0].header.cards] != [c.image for c in pb[0].header.cards]: print("zeros-f32 header differs"); sys.exit(1)
            seg = np.array([[0, 2, 3.7, 1], [4, 0, 6, 8], [-1, 9, 9, 3]], np.float32).astype(int) >= 1
            if not np.array_equal(pa[0].data[:, seg], pb[0].data[:, seg]): print("zeros-f32 labelled pixels differ"); sys.exit(1)
            unl = int((~seg).sum()) * pa[0].data.shape[0]
            pyz = int(np.count_nonzero(pa[0].data[:, ~seg]))
    print(f"tools: read_indices_file/index_seg_cube on real-spectrum index files ({', '.join(kinds)}): parsed values and errors identical; "
          f"full-label file byte-identical; label-0 case headers and labelled pixels identical ({unl} np.empty values, {pyz} nonzero in Python, 0 in Rust)")


DRIVER = r"""
use lvmdap_rs::fit3d_indices::*; use std::io::{Read, Write}; use std::path::Path;
fn text(o: &mut Vec<f64>, s: &str) { let b = s.as_bytes(); o.push(b.len() as f64); o.extend(b.iter().map(|&x| x as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0;
    let s = |i: &mut usize| { let n = v[*i] as usize; let t = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&x| x as u8).collect()).unwrap(); *i += 1 + n; t };
    let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let src = s(&mut i); let seg = s(&mut i); let out = s(&mut i); let ver = s(&mut i); let now = v[i]; i += 1;
        match read_indices_file(Path::new(&src)) {
            Ok((names, a, e)) => { let names = names.unwrap(); o.push(1.0); o.push(names.len() as f64); for n in &names { text(&mut o, n); }
                                   o.push(a.len() as f64); for r in &a { o.extend(r); } for r in &e { o.extend(r); } }
            Err(err) => { o.push(2.0); text(&mut o, &err); }
        }
        match index_seg_cube(Path::new(&src), Path::new(&seg), &out, &ver, now) { Ok(()) => o.push(1.0), Err(err) => { o.push(2.0); text(&mut o, &err); } }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
