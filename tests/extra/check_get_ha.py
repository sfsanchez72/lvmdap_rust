"""Replay of Claude's port of pyFIT3D tools.get_Ha on cubes built from real LVM spectra.

Cubes have real binned SFrame fibre spectra (6300-6800 A, NaN pixels kept) placed on (ny, nx) grids, including 1x1
(pairwise-sum mean path). They are float32 and float64 with CRVAL3/CDELT3/CRPIX3 from the real WAVE vector.
Redshifts are real LV-galaxy catalogue values plus 0 and small offsets. The pinned Python (with its own io) and the
Rust port write the H-alpha, continuum and EW maps (relative names with prefixes). Data are compared bit for bit
and headers card by card except UNIXTIME. Redshifts whose boxes leave the cube (uninitialised np.ndarray planes in
Python) are checked to return Err in Rust."""
import contextlib
import csv
import io
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.pyFIT3D.common.io as pio
    g = {"np": np, "get_data_from_fits": pio.get_data_from_fits, "get_wave_from_header": pio.get_wave_from_header, "array_to_fits": pio.array_to_fits}
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"get_Ha"}, g)
    zs = []
    for r in list(csv.DictReader(open(Path(ref) / "_legacy/lvm_LV_galaxies.csv")))[:6]:
        try:
            zs.append(float(r["redshift"]))
        except ValueError:
            pass
    zs += [0.0, 0.0012, -0.0004]
    tmp = Path(tempfile.mkdtemp(prefix="getha-", dir="/tmp/claude-1000/s/913557857182/scratchpad"))
    os.chdir(tmp)
    jobs, okc, n = [], [], 0
    for k, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        sel = (wave > 6300) & (wave < 6800)
        w = wave[sel]; f = flux[:, sel]
        for (ny, nx) in ((6, 8), (1, 1), (3, 5)):
            cube = np.stack([f[(np.arange(ny * nx) * 7 + k) % f.shape[0]][:, j].reshape(ny, nx) for j in range(w.size)])
            for dt in (np.float32, np.float64):
                h = fits.Header(); h["CRVAL3"], h["CDELT3"], h["CRPIX3"] = float(w[0]), float(w[1] - w[0]), 1.0
                src = f"cube{n}.fits"; fits.PrimaryHDU(cube.astype(dt), header=h).writeto(src, overwrite=True)
                for zi, z in enumerate(zs + [0.2]):
                    out = f"{n}_{zi}.fits"
                    if zi < len(zs):
                        with contextlib.redirect_stdout(io.StringIO()):
                            g["get_Ha"](src, z, f"py{out}")
                        okc.append(out)
                    jobs.append(f"{src} {z!r} rs{out}")
                n += 1
    with native_driver(None, DRIVER) as run:
        st = run("\n".join(jobs).encode()).decode().split()
    exp = (["ok"] * len(zs) + ["err"]) * n
    if st != exp:
        print("status mismatch", st[:12]); sys.exit(1)
    pix = 0
    for out in okc:
        for pre in ("", "cont.", "EW."):
            with fits.open(f"{pre}py{out}") as a, fits.open(f"{pre}rs{out}") as b:
                da, db = a[0].data, b[0].data
                if da.dtype != db.dtype or da.shape != db.shape or not np.array_equal(da.view(np.uint8), db.view(np.uint8)):
                    print("data mismatch", pre, out); sys.exit(1)
                ha_ = [(c.keyword, c.value, c.comment) for c in a[0].header.cards if c.keyword != "UNIXTIME"]
                hb = [(c.keyword, c.value, c.comment) for c in b[0].header.cards if c.keyword != "UNIXTIME"]
                if repr(ha_) != repr(hb):
                    print("header mismatch", pre, out, [(x, y) for x, y in zip(ha_, hb) if repr(x) != repr(y)][:3]); sys.exit(1)
                pix += da.size
    print(f"get_Ha: {len(okc)} real-spectrum cube runs ({n} cubes: float32/float64, grids 6x8/1x1/3x5; {len(zs)} redshifts) matched bit-exactly "
          f"in all three maps ({pix} pixels; headers equal apart from UNIXTIME); {n} out-of-cube runs return Err")


DRIVER = r"""
use lvmdap_rs::fit3d_file_tools::get_ha; use std::io::Read; use std::path::Path;
fn main() {
    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
    for line in s.lines() {
        let p: Vec<&str> = line.split(' ').collect();
        let r = get_ha(Path::new(p[0]), p[1].parse().unwrap(), p[2], lvmdap_rs::gas_maps::VERSION, now);
        println!("{}", if r.is_ok() { "ok" } else { "err" });
    }
}
"""

if __name__ == "__main__":
    main()
