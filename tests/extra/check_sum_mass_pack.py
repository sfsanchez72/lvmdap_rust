"""Replay of Claude's ports of pyFIT3D tools.sum_mass_age, pack_results_name and pack_NAME.

Inputs are pyPipe3D CS products made from real LVM SFrame fluxes:
- float64 flux, Av and NORM/eNORM maps (.fits.gz), some with NaNs and zeros;
- an int16 V mask;
- an auto_ssp table whose column 7 holds redshifts;
- a coefficient table with 10 SSPs (5 ages x 2 metallicities, with duplicate IDs across regions);
- pyPipe3D-style pack files (comments, spaces after commas, NAME placeholders, float32 and float64 maps).

sum_mass_age runs with stdout and file output, plus a case without the mask file. pack_NAME runs end to end.
One pack file has a 70-character description; Python writes a CONTINUE card, and the Rust header writer refuses
it explicitly (checked as an expected refusal). Error paths: a bad ID and a short row in the pack file, and a missing listed map (the reference's
get_data_from_fits returns the file name, which then fails on assignment).
time.time is pinned. All written files (FITS by decompressed bytes, CSV/text exactly) and stdout must be identical."""
import contextlib, gzip, io, os, sys, tempfile, types
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text

NOW = 1766484000.0


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools, io as fio
    fio.time = types.SimpleNamespace(time=lambda: NOW)
    from check_wls import native_driver
    from check_batch8_audit import frames
    f = list(map(str, frames(root)))[3]
    with fits.open(f) as hd: flux = np.asarray(hd["FLUX"].data, float)
    ny, nx, nc, ns = 7, 6, 10, 3
    n = ny * nx
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("py", "rs"): (tmp / d).mkdir()
        def put_gz(name, a):
            buf = io.BytesIO(); fits.PrimaryHDU(a).writeto(buf)
            for d in ("py", "rs"): (tmp / d / name).write_bytes(gzip.compress(buf.getvalue(), mtime=0))
        def put_text(name, s):
            for d in ("py", "rs"): (tmp / d / name).write_text(s)
        for nm, with_mask in (("GALA", True), ("GALB", False)):
            fl = np.abs(flux[:n, 4000]).reshape(ny, nx) * 1e2; fl[0, 0] = 0.0; fl[1, 2] = np.nan
            put_gz(f"map.CS.{nm}_flux_ssp.fits.gz", fl)
            put_gz(f"map.CS.{nm}_Av_ssp.fits.gz", (np.abs(flux[:n, 4100]) % 1.5).reshape(ny, nx))
            if with_mask:
                put_gz(f"mask.{nm}.V.fits.gz", (np.nan_to_num(flux[:n, 4200]) > np.nanmedian(flux[:n, 4200]) * 0.3).astype(np.int16).reshape(ny, nx))
            for im in range(nc):
                a = np.abs(flux[:n, 4300 + 11 * im]).reshape(ny, nx) % 1.0
                if im == 3: a[2, 2] = np.nan
                put_gz(f"map.CS.{nm}_NORM_{im}_ssp.fits.gz", a)
                put_gz(f"map.CS.{nm}_eNORM_{im}_ssp.fits.gz", a * 0.05 + (np.inf if im == 5 else 0) * (np.arange(n).reshape(ny, nx) == 7))
            rows = []
            for s in range(ns):
                v = [abs(float(flux[40 + s, 3000 + k])) for k in range(16)]
                rows.append(",".join(repr(x) for x in [1.1, 1.0, 0.1, 0.02, 0.001, 0.3, 0.02, 0.0040 + (v[7] % 30) * 1e-4, 1e-5, 2.5, 0.1, 0, 0, v[13], v[14], 0]))
            put_text(f"auto_ssp.CS.{nm}.rss.out", "# header\n" + "\n".join(rows) + "\n")
            ages = np.geomspace(0.0063, 12.6, 5); mets = (0.0080, 0.0190)
            co = ["# ID AGE MET COEFF NORM ML AV x e_NORM"]
            for s in range(ns):
                for c in range(nc):
                    r = flux[60 + s, 3500 + 5 * c: 3505 + 5 * c]
                    co.append(f"{c}\t{ages[c % 5]:.4f} {mets[c // 5]:.4f} {abs(r[0])!r}  {abs(r[1])!r} {(r[2] % 2) - 0.5!r} 0.1 0 0.01")
            put_text(f"coeffs_auto_ssp.CS.{nm}.rss.out", "\n".join(co) + "\n")
        put_gz("map.CS.GALA_vel_ssp.fits.gz", flux[:n, 5000].reshape(ny, nx).astype(np.float32))
        pk_ssp = "# (1) ID\n# (2) File\n1,map.CS.NAME_flux_ssp.fits.gz,flux of the SSP model, flux, 10^-16 erg/s/cm^2\n2,map.CS.NAME_vel_ssp.fits.gz,velocity, kin, km/s  # trailing\n" \
                 "3,map.CS.NAME_Av_ssp.fits.gz,dust attenuation,Av,mag\n"
        put_text("pack_ssp.csv", pk_ssp)
        put_text("pack_el.csv", "1,map.CS.NAME_NORM_0_ssp.fits.gz,norm0,a,b\n2,map.CS.NAME_NORM_1_ssp.fits.gz,norm1,a,b\n")
        put_text("pack_sfh.csv", "".join(f"{i + 1},map.CS.NAME_{a:0>7.4f}_NORM_age.fits.gz,age {a:.4f}, flux, fraction\n" for i, a in enumerate(np.geomspace(0.0063, 12.6, 5))))
        put_text("pack_long.csv", "1,map.CS.NAME_flux_ssp.fits.gz," + "x" * 70 + ",a,b\n2,map.CS.NAME_Av_ssp.fits.gz,d,a,b\n")
        put_text("pack_badid.csv", "1,map.CS.NAME_flux_ssp.fits.gz,a,b,c\nX,map.CS.NAME_Av_ssp.fits.gz,a,b,c\n")
        put_text("pack_short.csv", "1,map.CS.NAME_flux_ssp.fits.gz,a,b,c\n2,map.CS.NAME_Av_ssp.fits.gz,a,b\n")
        jobs = [("sum", "GALA", ""), ("sum", "GALB", "Mass.GALB.csv"), ("packname", "GALA", ""), ("pack", "GALB", "pack_ssp.csv"),
                ("pack", "GALA", "pack_badid.csv"), ("pack", "GALA", "pack_short.csv"), ("pack", "GALA", "pack_long.csv")]
        want, refusals = [], []
        cwd = os.getcwd(); os.chdir(tmp / "py")
        try:
            for j in jobs:
                out = type("Stdout", (io.StringIO,), {"name": "<stdout>"})()
                try:
                    with contextlib.redirect_stdout(out):
                        if j[0] == "sum": tools.sum_mass_age(j[1], j[2] or None)
                        elif j[0] == "packname": tools.pack_NAME(j[1], "pack_ssp.csv", "pack_el.csv", "pack_sfh.csv", None)
                        else: tools.pack_results_name(j[1], j[2], "T" + j[2][:4])
                    want += [1] + (text(out.getvalue()) if j[0] == "sum" and not j[2] else [])
                except Exception as e: want += [2] + text(f"{type(e).__name__}: {e}")
        finally:
            os.chdir(cwd)
        stream = []
        for j in jobs: stream += [["sum", "packname", "pack"].index(j[0])] + text(j[1]) + text(j[2])
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(text(str(tmp / "rs")) + text(fio.__version__) + [NOW] + stream, float).tobytes()), float)
        # the last job is the CONTINUE-card refusal: Python succeeds (1), Rust refuses explicitly
        want = np.asarray(want, float)
        k_last = int(np.flatnonzero(want == 1)[-1])
        if not (np.array_equal(got[:k_last], want[:k_last]) and got[k_last] == 2 and "long string value" in bytes(got[k_last + 2:].astype(np.uint8)).decode()):
            print("status mismatch", bytes(np.clip(got, 0, 255).astype(np.uint8))[-300:], bytes(np.clip(want, 0, 255).astype(np.uint8))[-300:]); sys.exit(1)
        for d in ("py", "rs"): (tmp / d / "GALA.Tpack.cube.fits.gz").unlink()  # refused case: Rust stops at the header keywords
        py = sorted(p.name for p in (tmp / "py").iterdir()); rs = sorted(p.name for p in (tmp / "rs").iterdir())
        if py != rs: print("file sets differ", sorted(set(py) ^ set(rs))[:10]); sys.exit(1)
        rd = lambda q: gzip.decompress(q.read_bytes()) if q.name.endswith(".gz") else q.read_bytes()
        diff = [n for n in py if rd(tmp / "py" / n) != rd(tmp / "rs" / n)]
        if diff:
            for nn in diff[:6]:
                a, b = rd(tmp / "py" / nn), rd(tmp / "rs" / nn)
                k = next((q for q in range(min(len(a), len(b))) if a[q] != b[q]), None); print(nn, len(a), len(b), k, a[max(0, (k or 0) - 80):(k or 0) + 40], b[max(0, (k or 0) - 80):(k or 0) + 40])
            print(len(diff), "files differ"); sys.exit(1)
    print(f"tools: sum_mass_age/pack_results_name/pack_NAME {len(jobs)} calls on real-flux CS products (3 error paths, 1 explicit CONTINUE refusal): "
          f"stdout identical, {len(py)} files in the tree identical (gzip FITS by content)")


DRIVER = r"""
use lvmdap_rs::fit3d_cube_tools::*; use std::io::{Read, Write};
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
        let kind = v[i] as usize; i += 1;
        let name = s(&mut i); let a = s(&mut i);
        let r = match kind {
            0 => sum_mass_age(&name, if a.is_empty() { None } else { Some(&a) }, &ver, now).map(|x| x.unwrap_or_default()),
            1 => pack_name(&name, Some("pack_ssp.csv"), Some("pack_el.csv"), Some("pack_sfh.csv"), None, &ver, now).map(|_| String::new()),
            _ => pack_results_name(&name, &a, &format!("T{}", &a[..4]), &ver, now).map(|_| String::new()),
        };
        match r { Ok(t) => { o.push(1.0); if kind == 0 && a.is_empty() { text(&mut o, &t); } } Err(e) => { o.push(2.0); text(&mut o, &e); } }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
