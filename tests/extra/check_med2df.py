"""Replay of Claude's port of pyFIT3D tools.med2df (scipy.ndimage.median_filter on a 2-D image, mode 'reflect').

Images are real binned SFrame FLUX arrays (float32 with NaN fibres, cropped) and Halpha maps (float64 with NaN
cells), plus int16/int32 versions. Footprints run from 1x1 to 11x3, covering odd, even and asymmetric sizes and
ones larger than the image (reflection wraps). The pinned Python (with its own io) and the Rust port write the
output. Data are compared bit for bit, and headers card by card except UNIXTIME. Two-element footprints
(SciPy's maximum_filter1d path) are checked to return Err in Rust."""
import sys
import shutil
import tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.pyFIT3D.common.io as pio
    g = {"np": np, "get_data_from_fits": pio.get_data_from_fits, "array_to_fits": pio.array_to_fits, "median_filter": median_filter}
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"med2df"}, g)
    tmp = Path(tempfile.mkdtemp(prefix="med2df-", dir="/tmp/claude-1000/s/913557857182/scratchpad"))
    imgs = []
    for name, wave, flux, err, lsf in frames(root):
        on = (wave > 6555) & (wave < 6572)
        sub = flux[::9, 2000:2300:3].astype(np.float32)
        ha = np.nansum(flux[:, on], axis=1); ha[::6] = np.nan
        ha = ha[: (ha.size // 16) * 16].reshape(-1, 16).astype(np.float64)
        imgs += [sub, ha, np.nan_to_num(sub).astype(np.int16), np.nan_to_num(ha, nan=-3).astype(np.int32), ha[:3, :4]]
    sizes = [(1, 1), (3, 3), (5, 1), (1, 7), (4, 4), (2, 3), (3, 2), (11, 3), (6, 5), (25, 25)]
    jobs, n, expect, okc = [], 0, [], []
    ub = lambda a, xw, yw: (a.shape[0] > 1 and yw // 2 >= 4 * a.shape[0]) or (a.shape[1] > 1 and xw // 2 >= 4 * a.shape[1])
    for arr in imgs:
        src = tmp / f"in{n}.fits"; fits.PrimaryHDU(arr).writeto(src, overwrite=True)
        for xw, yw in sizes:
            g["med2df"](str(src), str(tmp / f"py{n}_{xw}_{yw}.fits"), xw, yw)
            jobs.append(f"{src} {tmp}/rs{n}_{xw}_{yw}.fits {xw} {yw}")
            expect.append("err" if ub(arr, xw, yw) else "ok")
            if not ub(arr, xw, yw):
                okc.append((n, xw, yw))
        jobs.append(f"{src} {tmp}/two{n}.fits 2 1"); jobs.append(f"{src} {tmp}/two{n}b.fits 1 2"); expect += ["err", "err"]
        n += 1
    with native_driver(None, DRIVER) as run:
        st = run("\n".join(jobs).encode()).decode().split()
    if st != expect:
        print("status mismatch", st.count("ok"), st.count("err")); sys.exit(1)
    pix = 0
    for i, xw, yw in okc:
        if True:
            with fits.open(tmp / f"py{i}_{xw}_{yw}.fits") as a, fits.open(tmp / f"rs{i}_{xw}_{yw}.fits") as b:
                da, db = a[0].data, b[0].data
                if da.dtype != db.dtype or da.shape != db.shape or not np.array_equal(da.view(np.uint8), db.view(np.uint8)):
                    print("data mismatch", i, xw, yw, da.dtype, db.dtype); sys.exit(1)
                ha_ = [(c.keyword, c.value, c.comment) for c in a[0].header.cards if c.keyword != "UNIXTIME"]
                hb = [(c.keyword, c.value, c.comment) for c in b[0].header.cards if c.keyword != "UNIXTIME"]
                if repr(ha_) != repr(hb):
                    print("header mismatch", i, xw, yw); sys.exit(1)
                pix += da.size
    shutil.rmtree(tmp)
    print(f"med2df: {len(okc)} real-image runs ({n} images: float32/float64/int16/int32, NaN included; {len(sizes)} footprints) matched "
          f"bit-exactly ({pix} pixels; headers equal apart from UNIXTIME); Err as expected for {2 * n} two-element footprints "
          f"(maximum_filter1d path) and {len(sizes) * n - len(okc)} footprints in SciPy's out-of-bounds reflect domain")


DRIVER = r"""
use lvmdap_rs::fit3d_file_tools::med2df; use std::io::Read; use std::path::Path;
fn main() {
    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
    for line in s.lines() {
        let p: Vec<&str> = line.split(' ').collect();
        let r = med2df(Path::new(p[0]), Path::new(p[1]), p[2].parse().unwrap(), p[3].parse().unwrap(), lvmdap_rs::gas_maps::VERSION, now);
        println!("{}", if r.is_ok() { "ok" } else { "err" });
    }
}
"""

if __name__ == "__main__":
    main()
