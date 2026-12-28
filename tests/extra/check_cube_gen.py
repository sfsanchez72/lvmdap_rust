"""_cmdline/cube_gen.py `make_spatial_grid`, `generate_cube` and `main` (lvm-dap-3dcube-gen) vs src/cube_gen.rs.

Owner decision (24 Dec 2026): WCS through the fits-well crate; WCS-computed coordinates within 1e-8 arcsec of astropy;
every routine also run with the coordinates Python computed, and then bit-identical; the change of the products with
fits-well's own coordinates reported.

For each case the pinned `main(argv)` runs in-process with `cube_gen.WCS` wrapped so that the values of
`wcs.world_to_pixel(positions)` (1-arcsec grid) and `wcs.all_pix2world(xx, yy, 0)` (SLITMAP) are recorded. Then:
1. injected: `lvmdap_rs::cube_gen::generate_cube_with(..., Some((projected, sky)))` must write a byte-identical cube
   and print the same text (or fail with the same exception text);
2. fits-well: the `lvm-dap-3dcube-gen` binary (same argv) must give the same exit status, stdout and stderr (warnings
   compared by message: Python prefixes the source location), its projected positions and SLITMAP coordinates must be
   within 1e-8 arcsec, and the cube differences are reported (HDU, header cards, values).
Usage: check_cube_gen.py REF WORKDIR FRAME [FRAME ...]
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_wls import native_driver  # noqa: E402

REF, WORK = sys.argv[1], Path(sys.argv[2])
FRAMES = sys.argv[3:]
sys.path.insert(0, REF)
from astropy.io import fits  # noqa: E402
import lvmdap._cmdline.cube_gen as cg  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "target" / "release" / "lvm-dap-3dcube-gen"
TOL_ARCSEC = 1e-8
WORK.mkdir(parents=True, exist_ok=True)

RECORD = {}


class RecWCS(cg.WCS):
    def world_to_pixel(self, *a, **k):
        r = super().world_to_pixel(*a, **k)
        RECORD["projected"] = np.column_stack(r).astype(float)
        return r

    def all_pix2world(self, *a, **k):
        r = super().all_pix2world(*a, **k)
        RECORD["sky"] = np.column_stack([np.ravel(r[0]), np.ravel(r[1])]).astype(float)
        return r


cg.WCS = RecWCS

DRIVER = r'''
use std::io::BufRead;
fn rd(p: &str) -> Vec<[f64; 2]> {
    std::fs::read(p).unwrap().chunks(16).map(|c| [f64::from_le_bytes(c[..8].try_into().unwrap()), f64::from_le_bytes(c[8..].try_into().unwrap())]).collect()
}
fn hx(s: &str) -> String { s.bytes().map(|b| format!("{b:02x}")).collect() }
fn main() {
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        if let Some(rest) = line.strip_prefix("PROJ\t") {
            // fits-well world_to_pixel on the 1-arcsec grid of make_spatial_grid
            let frames: Vec<_> = rest.split('\x1f').map(|p| lvmdap_rs::cube_frame::read_frame(std::path::Path::new(p)).unwrap()).collect();
            let ra: Vec<f64> = frames.iter().flat_map(|f| f.ra.iter().copied()).collect();
            let dec: Vec<f64> = frames.iter().flat_map(|f| f.dec.iter().copied()).collect();
            let c = lvmdap_rs::cube_gen::reference_direction(&ra, &dec);
            let p = lvmdap_rs::cube_gen::tan_world_to_pixel(c, [1.0, 1.0], [-1.0 / 3600.0, 1.0 / 3600.0], &ra, &dec).unwrap();
            println!("{}", p.iter().map(|q| format!("{:?},{:?}", q[0], q[1])).collect::<Vec<_>>().join(";"));
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let inputs: Vec<String> = f[0].split('\x1f').map(String::from).collect();
        let pix = if f[2] == "None" { None } else { Some(f[2].parse::<f64>().unwrap()) };
        let workers: usize = f[3].parse().unwrap();
        let r = lvmdap_rs::cube_gen::generate_cube_with(&inputs, f[1], pix, workers, Some((rd(f[4]), rd(f[5]))));
        match r {
            Ok((p, w)) => println!("OK\t{}\t{}", hx(&p), hx(&w.join("\x1f"))),
            Err(e) => println!("ERR\t{}", hx(&e)),
        }
    }
}
'''


def run_python(argv):
    RECORD.clear()
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cg.main(argv)
            except SystemExit as e:
                code = e.code
    msgs = [str(w.message) for w in wlist if issubclass(w.category, UserWarning)]
    return code or 0, out.getvalue(), err.getvalue(), msgs


def hdu_diff(a, b):
    """Differences between two cube files: header cards and data (max |diff|, count)."""
    rep = []
    with fits.open(a) as ha, fits.open(b) as hb:
        if [h.name for h in ha] != [h.name for h in hb]:
            return [f"HDU list {[h.name for h in ha]} vs {[h.name for h in hb]}"]
        for x, y in zip(ha, hb):
            ca = [(c.keyword, c.value) for c in x.header.cards]
            cb = [(c.keyword, c.value) for c in y.header.cards]
            if [k for k, _ in ca] != [k for k, _ in cb]:
                rep.append(f"{x.name}: header keywords differ")
            for (k, va), (_, vb) in zip(ca, cb):
                if va != vb:
                    rep.append(f"{x.name}: {k} {va!r} vs {vb!r}")
            if x.data is None:
                continue
            if isinstance(x, fits.BinTableHDU):
                for n in x.columns.names:
                    da, db = np.asarray(x.data[n]), np.asarray(y.data[n])
                    if da.dtype.kind == "f":
                        d = np.abs(da - db)
                        if np.any(d > 0):
                            rep.append(f"{x.name}.{n}: {np.count_nonzero(d)} values differ, max |diff| {d.max():.3e}")
                    elif not np.array_equal(da, db):
                        rep.append(f"{x.name}.{n}: values differ")
            else:
                da, db = np.asarray(x.data, float), np.asarray(y.data, float)
                same = (da == db) | (np.isnan(da) & np.isnan(db))
                if not same.all():
                    rel = np.abs(da - db)[~same] / np.maximum(np.abs(da[~same]), 1e-300)
                    rep.append(f"{x.name}: {np.count_nonzero(~same)} of {da.size} values differ, max rel {rel.max():.3e}")
    return rep


def main():
    f = [str(Path(p)) for p in FRAMES]
    by = {Path(p).name: p for p in f}
    k9379 = next(p for p in f if "00009379" in p)
    cases = [([p], [], 1) for p in f]
    cases += [([f[0]], ["--spaxel-size", "40"], 1), ([f[2]], ["--fiber-workers", "2"], 2),
              ([k9379, k9379], [], 1), ([f[1]], ["--spaxel-size", "-1"], 1),
              ([f[0]], ["--spaxel-size", "nan"], 1), (["/nonexistent/lvmSFrame-x.fits"], [], 1)]
    n_ok = n_all = 0
    report = []
    with native_driver(None, DRIVER, features="openblas64 qhull tap wcs") as rust:
        for ci, (inputs, extra, workers) in enumerate(cases):
            d = WORK / f"case{ci}"
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            out_py, out_inj, out_rs = d / "py" / "cube.fits", d / "inj" / "cube.fits", d / "rs" / "cube.fits"
            code, so, se, msgs = run_python([*inputs, "--output", str(out_py), *extra])
            n_all += 1
            # 1. injected coordinates
            ok_inj = True
            if "projected" in RECORD:
                proj, sky = RECORD["projected"], RECORD.get("sky", np.zeros((0, 2)))
                np.ascontiguousarray(proj, "<f8").tofile(d / "proj.bin")
                np.ascontiguousarray(sky, "<f8").tofile(d / "sky.bin")
                ps = "None"
                if "--spaxel-size" in extra:
                    ps = repr(float(extra[extra.index("--spaxel-size") + 1]))
                line = "\t".join(["\x1f".join(inputs), str(out_inj), ps, str(workers), str(d / "proj.bin"), str(d / "sky.bin")])
                r = rust((line + "\n").encode()).decode().rstrip("\n").split("\t")
                if code == 0:
                    printed = so[: -len(str(out_py)) - 1]
                    ok_inj = (r[0] == "OK" and bytes.fromhex(r[1]).decode() == printed
                              and out_inj.read_bytes() == out_py.read_bytes())
                    ok_inj &= (bytes.fromhex(r[2]).decode().split("\x1f") if r[2] else []) == msgs
                else:
                    ok_inj = r[0] == "ERR" and bytes.fromhex(r[1]).decode().split(": ", 1)[-1] + "\n" == se
            # 2. fits-well coordinates through the binary
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
            libs = [str(p) for p in (Path(np.__file__).resolve().parents[1] / "numpy.libs",
                                     Path(np.__file__).resolve().parents[1] / "scipy.libs")]
            env["LD_LIBRARY_PATH"] = ":".join(libs)
            p = subprocess.run([str(BIN), *inputs, "--output", str(out_rs), *extra], capture_output=True, text=True, env=env)
            rs_msgs = [ln[len("UserWarning: "):] for ln in p.stderr.splitlines() if ln.startswith("UserWarning: ")]
            rs_err = "".join(ln + "\n" for ln in p.stderr.splitlines() if not ln.startswith("UserWarning: "))
            py_err = se
            ok_cli = (p.returncode == code and p.stdout == so.replace(str(out_py), str(out_rs)) and rs_msgs == msgs
                      and rs_err == py_err.replace(str(out_py), str(out_rs)))
            diffs, wcs_ok, wcs_max = [], True, (0.0, 0.0)
            if code == 0 and out_rs.exists():
                diffs = hdu_diff(out_py, out_rs)
                with fits.open(out_py) as a, fits.open(out_rs) as b:
                    sa, sb = a["SLITMAP"].data, b["SLITMAP"].data
                    dec_r = np.radians(sa["dec"])
                    dra = np.abs(sa["ra"] - sb["ra"]) * np.cos(dec_r) * 3600.0
                    ddec = np.abs(sa["dec"] - sb["dec"]) * 3600.0
                    sky_max = float(max(dra.max(), ddec.max()))
                # world_to_pixel on the 1-arcsec grid (pixel = arcsec): fits-well vs the recorded astropy values
                fw = rust(("PROJ\t" + "\x1f".join(inputs) + "\n").encode()).decode().strip()
                fw = np.array([[float(v) for v in q.split(",")] for q in fw.split(";")])
                pdiff = np.abs(fw - RECORD["projected"])
                proj_max = float(pdiff.max())
                wcs_max = (sky_max, proj_max)
                wcs_ok = sky_max <= TOL_ARCSEC and proj_max <= TOL_ARCSEC
            ok = ok_inj and ok_cli and wcs_ok
            n_ok += ok
            report.append({"case": ci, "inputs": [Path(x).name for x in inputs], "extra": extra, "exit": code,
                           "injected_identical": ok_inj, "cli_identical": ok_cli,
                           "slitmap_max_arcsec": wcs_max[0], "projected_max_arcsec": wcs_max[1],
                           "fits_well_cube_diffs": diffs})
            print(json.dumps(report[-1]), flush=True)
            for sub in ("py", "inj", "rs"):
                shutil.rmtree(d / sub, ignore_errors=True)
    print(f"cube_gen (generate_cube/main, injected bit-identical + fits-well within {TOL_ARCSEC} arcsec): {n_ok}/{n_all}")


main()
