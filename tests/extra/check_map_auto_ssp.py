"""Replay of Claude's ports of pyFIT3D tools.map_auto_ssp_AGE_MET_rnd_seg and map_auto_ssp_rnd_seg.

Inputs are built from real LVM SFrame fluxes:
- a coefficient table (12 SSPs x 4 regions, whitespace, comments) and a comma-separated auto_ssp table
  (16 columns, mixed ', ' spacing);
- an elines file with two model sets per region (elines + poly1d, comment lines);
- int32 and float32 segmentations on a 6x5 grid with background 0.
Values are mapped into physical ranges (ages, metallicities around solar, sigma around inst_disp, real
velocities).

Error paths: a model set without 'eline' (KeyError, after the SSP maps are written), a one-row auto_ssp table
(scalar index), a segmentation label beyond the table, and an elines blank line (unpack ValueError).
time.time is pinned. Every written FITS file (25 + 24 NORM/eNORM SSP maps per call, plus 5 maps per emission
line) must be byte-identical, and statuses/error texts must match."""
import os, sys, tempfile, types
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text

NOW = 1766483000.0


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools, io as fio
    fio.time = types.SimpleNamespace(time=lambda: NOW)
    from check_wls import native_driver
    from check_batch8_audit import frames
    f = list(map(str, frames(root)))[0]
    with fits.open(f) as hd: flux = np.nan_to_num(np.asarray(hd["FLUX"].data, float))
    ny, nx, ns, nc = 6, 5, 4, 12
    gen = np.random.default_rng(2183)
    def r(i, j): return float(flux[20 + i, 2500 + j])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("py", "rs"): (tmp / d).mkdir()
        def put_text(name, s):
            for d in ("py", "rs"): (tmp / d / name).write_text(s)
        def put_fits(name, a):
            for d in ("py", "rs"): fits.PrimaryHDU(a).writeto(tmp / d / name)
        ages = np.geomspace(0.003, 13.0, 6); mets = (0.004, 0.019)
        co = ["# ID AGE MET COEFF NORM ML AV x e_NORM"]
        for s in range(ns):
            w = np.abs([r(s, 3 * c) for c in range(nc)]) + 1e-3; w = [float(x) for x in w / w.sum()]
            for c in range(nc):
                co.append(f"{c} {ages[c % 6]:.4f} {mets[c // 6]:.4f} {w[c]!r} {w[c] * 1.1!r} {(r(s, 3 * c + 1) % 2) - 1!r} {abs(r(s, 3 * c + 2)) % 2!r} 0 {abs(r(s + 5, c)) * 1e-3!r}")
        if ns:
            co.append("# trailing comment")
        rows = []
        for s in range(ns):
            v = [abs(r(s + 10, k)) for k in range(16)]
            vals = [1 + v[0] % 3, v[1] % 13, v[2] % 0.5, 0.004 + v[3] % 0.02, v[4] % 0.003, v[5] % 1.5, v[6] % 0.2, 0.0035 + (v[7] % 30) * 1e-4,
                    (v[8] % 9) * 1e-5, 1 + v[9] % 4, -(v[10] % 0.4), v[11], v[12], v[13] % 100, v[14] % 5, v[15]]
            rows.append((", " if s % 2 else ",").join(repr(float(x)) for x in vals))
        good_csv = "# chi age e_age met e_met Av e_Av z e_z disp e_disp x y flux e_flux z\n" + "\n".join(rows) + "\n"
        el = ["# elines output", "# second comment"]
        for s in range(ns):
            for st in range(2):
                lines = []
                for q, cw in enumerate((6562.68, 6583.41) if st == 0 else (4861.32, 0)):
                    v = [r(s + 30, 10 * st + 3 * q + k) for k in range(3)]
                    lines.append(f"eline {cw} 0.01 {abs(v[0])!r} {abs(v[1]) * 0.1!r} {1.5 + abs(v[2]) % 2.5!r} 0.05 {3000 + v[0] % 200!r} 4.5")
                lines.append(f"poly1d {r(s, 40)!r} 0.1")
                el.append(f"{len(lines)} {abs(r(s, 41))!r}")
                el += lines
        good_el = "\n".join(el) + "\n"
        put_text("coeffs_ssp_A.csv", "\n".join(co) + "\n"); put_text("ssp_A.csv", good_csv); put_text("elines_ssp_A.csv", good_el)
        put_text("coeffs_ssp_B.csv", "\n".join(co) + "\n"); put_text("ssp_B.csv", good_csv)
        noel = good_el.replace("eline 4861.32", "poly1d 4861.32", 1).replace("eline 0 ", "poly1d 0 ", 1)
        put_text("elines_ssp_B.csv", noel)
        put_text("coeffs_ssp_C.csv", "\n".join(co) + "\n"); put_text("ssp_C.csv", good_csv.split("\n")[0] + "\n" + rows[0] + "\n")
        put_text("coeffs_ssp_D.csv", "\n".join(co) + "\n"); put_text("ssp_D.csv", good_csv); put_text("elines_ssp_D.csv", good_el.replace("# second comment\n", "# second comment\n\n"))
        seg = np.zeros((ny, nx), np.int32); seg.flat[gen.permutation(ny * nx)[:22]] = gen.integers(1, ns + 1, 22); seg[0, 0] = ns
        put_fits("seg.fits", seg); put_fits("segf.fits", (seg + 0.25).astype(np.float32) * (seg > 0))
        big = seg.copy(); big[2, 3] = ns + 1; put_fits("segbig.fits", big)
        jobs = [("rnd", "elines_ssp_A.csv", "seg.fits", "pA", None, None), ("rnd", "elines_ssp_A.csv", "segf.fits", "pAf", 1.9, 4300),
                ("age", "ssp_A.csv", "seg.fits", "qA", 6563, 2.45), ("rnd", "elines_ssp_B.csv", "seg.fits", "pB", None, None),
                ("age", "ssp_C.csv", "seg.fits", "qC", 5000.0, 2.0), ("age", "ssp_A.csv", "segbig.fits", "qBig", 4275, 2.45),
                ("rnd", "elines_ssp_D.csv", "seg.fits", "pD", None, None)]
        want = []
        cwd = os.getcwd(); os.chdir(tmp / "py")
        try:
            for j in jobs:
                try:
                    if j[0] == "rnd": tools.map_auto_ssp_rnd_seg(j[1], j[2], j[3], inst_disp=j[4], wave_norm=j[5])
                    else: tools.map_auto_ssp_AGE_MET_rnd_seg(j[1], j[2], j[3], j[4], j[5])
                    want += [1]
                except Exception as e: want += [2] + text(f"{type(e).__name__}: {e}")
        finally:
            os.chdir(cwd)
        stream = []
        for j in jobs:
            stream += [0 if j[0] == "rnd" else 1] + text(j[1]) + text(j[2]) + text(j[3]) + [-1e300 if j[4] is None else float(j[4]), -1e300 if j[5] is None else float(j[5])]
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(text(str(tmp / "rs")) + text(fio.__version__) + [NOW] + stream, float).tobytes()), float)
        want = np.asarray(want, float)
        if got.size != want.size or not np.array_equal(got, want):
            print("status mismatch", bytes(np.clip(got, 0, 255).astype(np.uint8)), bytes(np.clip(want, 0, 255).astype(np.uint8))); sys.exit(1)
        py = sorted(p.name for p in (tmp / "py").iterdir()); rs = sorted(p.name for p in (tmp / "rs").iterdir())
        if py != rs: print("file sets differ", sorted(set(py) ^ set(rs))[:10]); sys.exit(1)
        diff = [n for n in py if (tmp / "py" / n).read_bytes() != (tmp / "rs" / n).read_bytes()]
        if diff:
            for n in diff[:6]:
                a = fits.getdata(tmp / "py" / n); b = fits.getdata(tmp / "rs" / n)
                print(n, "max|diff|", np.nanmax(np.abs(a - b)), (a != b).sum(), repr(fits.getheader(tmp / "py" / n)) == repr(fits.getheader(tmp / "rs" / n)))
            print(len(diff), "files differ"); sys.exit(1)
        written = [n for n in py if n.endswith(".fits") and n[:1] in "pq"]
    print(f"tools: map_auto_ssp_rnd_seg/map_auto_ssp_AGE_MET_rnd_seg {len(jobs)} calls on real-flux tables ({int((want == 2).sum())} error paths): "
          f"statuses identical, {len(written)} written FITS maps byte-identical")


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
        let a = s(&mut i); let sg = s(&mut i); let p = s(&mut i); let x = v[i]; let y = v[i + 1]; i += 2;
        let opt = |z: f64| if z == -1e300 { None } else { Some(z) };
        let r = if kind == 0.0 { map_auto_ssp_rnd_seg(&a, Path::new(&sg), &p, opt(x), opt(y), &ver, now) }
                else { map_auto_ssp_age_met_rnd_seg(&a, Path::new(&sg), &p, x, y, &ver, now) };
        match r { Ok(()) => o.push(1.0), Err(e) => { o.push(2.0); text(&mut o, &e); } }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
