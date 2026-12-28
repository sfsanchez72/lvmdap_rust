"""Replay of Claude's port of pyFIT3D tools.img2spec_e on real LVM spectra.

RSS images are real binned SFrame FLUX/ERROR arrays (float32 with NaN pixels; float64 copies), written as primary
images with a linear wavelength header taken from the real WAVE vector (float and integer CRVAL/CDELT variants),
and the error image as e_<name> in the same directory (relative paths, as the Python prefix requires). Rows include
negative indices. The output text files are compared byte for byte, and IndexError status is checked."""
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
    g = {"np": np, "get_data_from_fits": pio.get_data_from_fits, "get_wave_from_header": pio.get_wave_from_header, "output_spectra": pio.output_spectra}
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"img2spec_e"}, g)
    tmp = Path(tempfile.mkdtemp(prefix="img2spec-", dir="/tmp/claude-1000/s/913557857182/scratchpad"))
    os.chdir(tmp)
    jobs, want, n = [], [], 0
    for k, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        f = flux[::25, ::3]; e = err[::25, ::3]
        for variant in range(3):
            ff, ee = (f.astype(np.float32), e.astype(np.float32)) if variant != 1 else (f.astype(np.float64), e.astype(np.float64))
            h = fits.Header()
            if variant == 2:
                h["CRVAL1"], h["CDELT1"], h["CRPIX1"] = int(round(wave[0])), 3, 1
            else:
                h["CRVAL1"], h["CDELT1"], h["CRPIX1"] = float(wave[0]), float(wave[3] - wave[0]), 1.0
            nm = f"rss{k}_{variant}.fits"
            fits.PrimaryHDU(ff, header=h).writeto(nm, overwrite=True); fits.PrimaryHDU(ee).writeto(f"e_{nm}", overwrite=True)
            for idx in (0, 1, ff.shape[0] // 2, ff.shape[0] - 1, -1, -ff.shape[0], ff.shape[0], -ff.shape[0] - 1):
                try:
                    g["img2spec_e"](nm, idx, f"py{n}.txt"); st = "ok"
                except IndexError:
                    st = "IndexError"
                want.append(st); jobs.append(f"{nm} {idx} rs{n}.txt"); n += 1
    with native_driver(None, DRIVER) as run:
        got = run("\n".join(jobs).encode()).decode().split()
    if got != want:
        print("status mismatch", [(i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b][:4]); sys.exit(1)
    lines = 0
    for i in range(n):
        if want[i] == "ok":
            a, b = Path(f"py{i}.txt").read_bytes(), Path(f"rs{i}.txt").read_bytes()
            if a != b:
                print("text mismatch", i); sys.exit(1)
            lines += a.count(b"\n")
    print(f"img2spec_e: {want.count('ok')} real-spectrum extractions ({lines} output lines; float32/float64, float/int wavelength headers, "
          f"negative rows) byte-identical; {want.count('IndexError')} out-of-range rows raise in both")


DRIVER = r"""
use lvmdap_rs::fit3d_file_tools::img2spec_e; use std::io::Read; use std::path::Path;
fn main() {
    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
    for line in s.lines() {
        let p: Vec<&str> = line.split(' ').collect();
        match img2spec_e(p[0], p[1].parse().unwrap(), Path::new(p[2])) {
            Ok(()) => println!("ok"),
            Err(e) if e.starts_with("IndexError") => println!("IndexError"),
            Err(e) => panic!("{e}"),
        }
    }
}
"""

if __name__ == "__main__":
    main()
