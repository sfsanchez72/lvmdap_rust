"""Replay of Claude's ports of pyFIT3D tools.imarith and csv_to_map_seg (written FITS bytes).

Images are real LVM SFrame flux maps (108 fibres reshaped to 12x9) in float32 and float64.
- imarith: operand files in float32/float64, Python float/int scalars, all four operators and an unknown one.
- csv_to_map_seg: the CSV values are real fibre fluxes, with comment lines, blank lines, trailing comments and
  invalid/empty fields (NaN). Segmentations are float32, float64, int32 and int64 with negative labels. Columns
  include -1. Error paths: ragged rows, a single-row file and too few values.
time.time is pinned. Python and Rust write into separate working directories, and every written file
(including the norm_/area_ siblings) must be byte-identical."""
import os, sys, tempfile, types
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text

NOW = 1766481234.5


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools, io as fio
    fio.time = types.SimpleNamespace(time=lambda: NOW)
    from check_wls import native_driver
    from check_batch8_audit import frames
    f = list(map(str, frames(root)))[3]
    with fits.open(f) as hd: flux = np.asarray(hd["FLUX"].data, float)
    ny, nx = 12, 9
    m = lambda w: np.nan_to_num(flux[: ny * nx, w], nan=0.0).reshape(ny, nx)
    gen = np.random.default_rng(623)
    files = {"a32.fits": m(3000).astype(np.float32), "a64.fits": m(5000), "b32.fits": m(7000).astype(np.float32) + 1, "b64.fits": m(8000) + 0.5}
    segs = {}
    for k, dt in enumerate((np.float32, np.float64, np.int32, np.int64)):
        s = gen.integers(-1, 6, (ny, nx)).astype(dt); segs[f"seg{k}.fits"] = s
    rows = [f"{flux[i, 4000]!r},{flux[i, 4100]!r},{flux[i, 4200]!r}" for i in range(9)]
    rows[2] = rows[2].split(",")[0] + ",abc," + rows[2].split(",")[2]; rows[5] = rows[5].split(",")[0] + ",," + rows[5].split(",")[2]
    csv_ok = "# fluxes\n" + "\n".join(rows[:4]) + "\n\n" + "\n".join(rows[4:]) + " # tail\n"
    csvs = {"ok.csv": csv_ok, "ragged.csv": "1,2,3\n4,5\n", "onerow.csv": "1,2,3\n", "short.csv": "1,2\n3,4\n"}
    jobs = []
    for a in ("a32.fits", "a64.fits"):
        for op, b in (("+", "b32.fits"), ("-", "b64.fits"), ("/", 2.5), ("*", 3), ("%", 1.0), ("/", "b64.fits"), ("*", "b32.fits")):
            jobs.append(("imarith", a, op, b, f"out_{len(jobs)}.fits"))
    for c, col, sg in (("ok.csv", 0, "seg0.fits"), ("ok.csv", -1, "seg1.fits"), ("ok.csv", 1, "seg2.fits"), ("ok.csv", 2, "seg3.fits"),
                       ("ragged.csv", 0, "seg0.fits"), ("onerow.csv", 0, "seg0.fits"), ("short.csv", 1, "seg2.fits")):
        jobs.append(("csv", c, col, sg, f"map_{len(jobs)}.fits"))
    stream, want = [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("py", "rs"):
            (tmp / d).mkdir()
            for n, a in {**files, **segs}.items(): fits.PrimaryHDU(a).writeto(tmp / d / n)
            for n, t in csvs.items(): (tmp / d / n).write_text(t)
        cwd = os.getcwd(); os.chdir(tmp / "py")
        try:
            for j in jobs:
                try:
                    if j[0] == "imarith": tools.imarith(j[1], j[2], j[3], j[4])
                    else: tools.csv_to_map_seg(j[1], j[2], j[3], j[4])
                    want += [1]
                except Exception as e:
                    want += [2] + text(f"{type(e).__name__}: {e}")
        finally:
            os.chdir(cwd)
        for j in jobs:
            if j[0] == "imarith": stream += [0] + text(j[1]) + text(j[2]) + ([1] + text(j[3]) if isinstance(j[3], str) else [2 if isinstance(j[3], float) else 3, float(j[3])]) + text(j[4])
            else: stream += [1] + text(j[1]) + [float(j[2])] + text(j[3]) + text(j[4])
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(text(str(tmp / "rs")) + text(fio.__version__) + [NOW] + stream, float).tobytes()), float)
        want = np.asarray(want, float)
        if got.size != want.size or not np.array_equal(got, want):
            print("status mismatch", got, want); sys.exit(1)
        py = sorted(p.name for p in (tmp / "py").iterdir()); rs = sorted(p.name for p in (tmp / "rs").iterdir())
        if py != rs: print("file sets differ", set(py) ^ set(rs)); sys.exit(1)
        diff = [n for n in py if (tmp / "py" / n).read_bytes() != (tmp / "rs" / n).read_bytes()]
        if diff: print("files differ", diff); sys.exit(1)
        nout = len([n for n in py if n.startswith(("out_", "map_", "norm_", "area_"))])
    errs = int((want == 2).sum())
    print(f"tools: imarith/csv_to_map_seg {len(jobs)} calls on real flux maps ({errs} error paths): statuses identical, {nout} written FITS files byte-identical")


DRIVER = r"""
use lvmdap_rs::fit3d_seg_files::*; use std::io::{Read, Write}; use std::path::Path;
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
            let a = s(&mut i); let op = s(&mut i); let t = v[i]; i += 1;
            let bf; let operand = if t == 1.0 { bf = s(&mut i); ImarithOperand::File(Path::new(&bf)) } else { let x = v[i]; i += 1; if t == 2.0 { ImarithOperand::Float(x) } else { ImarithOperand::Int(x as i64) } };
            let out = s(&mut i);
            imarith(Path::new(&a), &op, operand, Path::new(&out), &ver, now)
        } else {
            let c = s(&mut i); let col = v[i] as i64; i += 1; let sg = s(&mut i); let out = s(&mut i);
            csv_to_map_seg(Path::new(&c), col, Path::new(&sg), &out, &ver, now)
        };
        match r { Ok(()) => o.push(1.0), Err(e) => { o.push(2.0); text(&mut o, &e); } }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
