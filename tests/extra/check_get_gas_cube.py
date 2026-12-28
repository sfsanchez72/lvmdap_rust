"""Replay gas_cube_extractor.get_gas_cube against the pinned reference.

Under the pinned NumPy 2.x, the first get_slice call raises AttributeError (np.int) before reading its config.
Every call therefore ends there. This replay feeds cubes cut from the four binned SFrames (small fibre and
wavelength subsets, rss_seg2cube layout) plus synthetic cubes, and checks:
- the reference raises exactly that error (class and message);
- the inputs are left unmodified;
- Rust returns the identical message.

Usage: python3 check_get_gas_cube.py <pinned reference checkout>
"""
import copy
import glob
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference  # noqa: E402

ROOT = Path.home() / "sda2/code/python/lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
DRIVER = r'''
fn main() {
    let r = lvmdap_rs::gas_elines_rss::get_gas_cube(&[1.0], &[1.0], &[1.0], &[1.0], &[1.0], &[1], "x", "c", 1.0);
    print!("{}", r.unwrap_err());
}
'''


def main():
    ref = sys.argv[1]
    ns = dict(np=np, copy=copy.deepcopy)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"get_slice"}, ns)
    reference(ref, "lvmdap/_cmdline/gas_cube_extractor.py", {"get_gas_cube"}, ns)
    cases = []
    for p in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p, memmap=True) as h:
            flux = np.array(h["FLUX"].data[:12, 4000:4400], dtype=float)   # 12 fibres x 400 waves
            ivar = np.array(h["IVAR"].data[:12, 4000:4400], dtype=float)
            wave = np.array(h["WAVE"].data[4000:4400], dtype=float)
        seg = np.arange(12).reshape(3, 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            err = 1 / np.sqrt(ivar)
        cube = flux.T[:, seg]
        cases.append((Path(p).name, cube, err.T[:, seg], wave, np.stack([flux, flux * 0.5]), wave, seg))
    rng = np.random.default_rng(20261224)
    for i in range(4):
        nw, ny, nx = 50 + 10 * i, 3 + i, 4 + i
        cube = rng.normal(size=(nw, ny, nx))
        seg = rng.integers(0, 3, size=(ny, nx))
        cases.append((f"synthetic{i}", cube, np.abs(cube) + 0.1, np.linspace(6000, 7000, nw),
                      rng.normal(size=(2, 3, nw)), np.linspace(6000, 7000, nw), seg))
    with native_driver(None, DRIVER) as run:
        rust = run(b"").decode()
    bad = 0
    for name, cube, err, wave, rss, wrss, seg in cases:
        before = [a.copy() for a in (cube, err, wave, rss, wrss, seg)]
        try:
            ns["get_gas_cube"](cube, err, wave, rss, wrss, seg, "test", "/nonexistent/slice_V.conf", 1.0)
            got = None
        except Exception as e:  # noqa: BLE001
            got = f"{type(e).__name__}: {e}"
        unchanged = all(np.array_equal(a, b, equal_nan=True) for a, b in zip(before, (cube, err, wave, rss, wrss, seg)))
        ok = got == rust and unchanged
        bad += not ok
        print(f"{name}: {'ok' if ok else 'MISMATCH'} ({cube.shape})")
    print(f"gas_cube_extractor.get_gas_cube: {len(cases)} cases (4 binned-frame cubes + 4 synthetic); reference and "
          f"Rust raise the identical AttributeError (np.int in get_slice); inputs unmodified; mismatches {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
