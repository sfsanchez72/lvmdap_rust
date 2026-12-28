"""Replay of Claude's ports of pyFIT3D tools.correct_vel_map_cube_rot and read_coeffs_CS.

correct_vel_map_cube_rot: the cubes are real LVM SFrame spectra (nw x 6 x 5, from FLUX rows, NaNs included)
in float32 and float64. The linear wavelength header has positive or negative CDELT3. The velocity maps (float32
or float64) are derived from real fibre fluxes, scaled to +/-400 km/s. Cases cover final_velocity 0, 35.5 and
-12, the larger-map case and the SystemExit dimension check. time.time is pinned and the written files must be
byte-identical.

read_coeffs_CS: pyFIT3D coefficient tables (ID AGE MET COEFF NORM ML AV x e_NORM) built from real fluxes,
with comments. Error paths: a bad float, a short row and a reshape mismatch. All returned arrays are compared."""
import os, sys, tempfile, types
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text

NOW = 1766482000.0


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools, io as fio
    fio.time = types.SimpleNamespace(time=lambda: NOW)
    from check_wls import native_driver
    from check_batch8_audit import frames
    f = list(map(str, frames(root)))[2]
    with fits.open(f) as hd: flux = np.asarray(hd["FLUX"].data, float)
    ny, nx, nw = 6, 5, 300
    jobs, stream, want = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("py", "rs"): (tmp / d).mkdir()
        def put(name, arr, cards=()):
            for d in ("py", "rs"): fits.PrimaryHDU(arr, header=fits.Header(list(cards))).writeto(tmp / d / name, overwrite=True)
        for k, (dt, cd, vdt, fv, vshape) in enumerate(((np.float32, 0.5, np.float32, None, (ny, nx)), (np.float64, -0.5, np.float64, 35.5, (ny, nx)),
                                                    (np.float32, 0.5, np.float64, -12, (ny + 2, nx + 1)), (np.float64, 0.5, np.float32, 0, (ny, nx)), (np.float32, 0.5, np.float32, None, (ny - 1, nx)))):
            cube = flux[: ny * nx, 2000 + 500 * k:2000 + 500 * k + nw].T.reshape(nw, ny, nx).astype(dt)
            vsrc = np.nan_to_num(flux[: vshape[0] * vshape[1], 5000 + k])
            vel = (400 * (vsrc - vsrc.mean()) / (np.abs(vsrc - vsrc.mean()).max() + 1e-30)).reshape(vshape).astype(vdt)
            put(f"cube{k}.fits", cube, [("CRVAL3", 3600.0 + 250 * k), ("CDELT3", cd), ("CRPIX3", 1.0)]); put(f"vel{k}.fits", vel)
            jobs.append((k, fv))
        cwd = os.getcwd(); os.chdir(tmp / "py")
        try:
            for k, fv in jobs:
                try: tools.correct_vel_map_cube_rot(f"cube{k}.fits", f"vel{k}.fits", f"out{k}.fits", final_velocity=fv); want += [1]
                except SystemExit: want += [2] + text("SystemExit")
                except Exception as e: want += [2] + text(f"{type(e).__name__}: {e}")
        finally:
            os.chdir(cwd)
        for k, fv in jobs: stream += [0, k, -1e300 if fv is None else float(fv)]
        # read_coeffs_CS
        ns_, nc_ = 4, 5
        lines = ["# ID AGE MET COEFF NORM ML AV x e_NORM"]
        for s in range(ns_):
            for c in range(nc_):
                r = flux[10 + s, 3000 + 7 * c: 3000 + 7 * c + 9]
                lines.append(f"{c} {abs(r[1]) % 13:.4f} {abs(r[2]) % 0.03:.4f} {r[3]!r} {r[4]!r} {(r[5] % 2) - 1!r} {abs(r[6]) % 3!r} {r[7]!r} {abs(r[8])!r}")
        good = "\n".join(lines) + "\n"
        (tmp / "co_good.txt").write_text(good)
        (tmp / "co_badfloat.txt").write_text(good.replace(lines[3].split()[3], "abc", 1))
        (tmp / "co_short.txt").write_text(good + "0 1 2 3\n")
        (tmp / "co_reshape.txt").write_text(good + lines[2] + "\n")
        for nm in ("co_good.txt", "co_badfloat.txt", "co_short.txt", "co_reshape.txt"):
            try:
                r = tools.read_coeffs_CS(str(tmp / nm))
                want += [1, *r["shape"]]
                for key in ("age__cs", "met__cs", "coeff__cs", "norm__cs", "e_norm__cs", "ml__cs", "Av__cs", "coeff_mass__cs"): want += list(np.ravel(r[key]))
            except Exception as e:
                want += [2] + text(f"{type(e).__name__}: {e}")
            stream += [1] + text(str(tmp / nm))
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(text(str(tmp / "rs")) + text(fio.__version__) + [NOW] + stream, float).tobytes()), float)
        want = np.asarray(want, float)
        if got.size != want.size or not np.array_equal(got, want, equal_nan=True):
            n = min(got.size, want.size); k = np.flatnonzero(~((got[:n] == want[:n]) | (np.isnan(got[:n]) & np.isnan(want[:n]))))
            print("mismatch", got.size, want.size, k[:4], bytes(np.clip(got[max(0, k[0] - 60):k[0] + 60], 0, 255).astype(np.uint8)) if k.size else "",
                  bytes(np.clip(want[max(0, k[0] - 60):k[0] + 60], 0, 255).astype(np.uint8)) if k.size else ""); sys.exit(1)
        outs = sorted(p.name for p in (tmp / "py").glob("out*.fits"))
        if outs != sorted(p.name for p in (tmp / "rs").glob("out*.fits")): print("output sets differ"); sys.exit(1)
        diff = [n for n in outs if (tmp / "py" / n).read_bytes() != (tmp / "rs" / n).read_bytes()]
        if diff:
            for n in diff:
                a = fits.getdata(tmp / "py" / n); b = fits.getdata(tmp / "rs" / n); print(n, "max|diff|", np.nanmax(np.abs(a.astype(float) - b)), (a != b).sum())
            sys.exit(1)
    print(f"tools: correct_vel_map_cube_rot {len(jobs)} real-spectrum cubes ({len(outs)} written files byte-identical, SystemExit path) and "
          f"read_coeffs_CS 4 files (3 error paths): identical")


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
        if kind == 0.0 {
            let k = v[i] as usize; let fv = v[i + 1]; i += 2;
            let fv = if fv == -1e300 { None } else { Some(fv) };
            match correct_vel_map_cube_rot(Path::new(&format!("cube{k}.fits")), Path::new(&format!("vel{k}.fits")), Path::new(&format!("out{k}.fits")), fv, &ver, now) {
                Ok(()) => o.push(1.0), Err(e) => { o.push(2.0); text(&mut o, &e); }
            }
        } else {
            let p = s(&mut i);
            match read_coeffs_cs(Path::new(&p)) {
                Ok(r) => { o.push(1.0); o.push(r.shape.0 as f64); o.push(r.shape.1 as f64);
                           for a in [&r.age, &r.met, &r.coeff, &r.norm, &r.e_norm, &r.ml, &r.av, &r.coeff_mass] { o.extend(a.iter()); } }
                Err(e) => { o.push(2.0); text(&mut o, &e); }
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
