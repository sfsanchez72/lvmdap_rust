"""Replay of Claude's ports of pyFIT3D tools.clean_nan and create_mask_map on real LVM images.

Inputs are real binned SFrame FLUX images (float32 with NaN fibres, cropped) and Halpha maps from the SLITMAP
layout (float64 with NaN cells), plus float32, float64, int16 and int32 versions. Each is written as a primary image
carrying the real SFrame primary header cards. The pinned Python (with its own io.get_data_from_fits /
array_to_fits) and the Rust port process copies. Data are compared bit for bit, and headers card by card except
UNIXTIME. Bad values and cuts include 0, -1, NaN, large and float32-unrepresentable values and data percentiles."""
import sys
import shutil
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
    g = {"np": np, "get_data_from_fits": pio.get_data_from_fits, "array_to_fits": pio.array_to_fits}
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"clean_nan", "create_mask_map"}, g)
    tmp = Path(tempfile.mkdtemp(prefix="masktools-", dir="/tmp/claude-1000/s/913557857182/scratchpad"))
    paths = sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))
    imgs = []
    for k, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        hdr = fits.getheader(paths[k % len(paths)])
        cards = [c for c in hdr.cards if c.keyword not in ("SIMPLE", "BITPIX", "EXTEND", "") and not c.keyword.startswith("NAXIS")][:60]
        on = (wave > 6555) & (wave < 6572)
        sub = flux[::7, ::40].astype(np.float32)
        ha = np.nansum(flux[:, on], axis=1); ha[::5] = np.nan
        ha = ha[: (ha.size // 20) * 20].reshape(-1, 20).astype(np.float64)
        for arr in (sub, ha, ha.astype(np.float32), np.nan_to_num(sub).astype(np.int16), np.nan_to_num(ha, nan=-7).astype(np.int32)):
            imgs.append((arr, cards))
    jobs, cases, n = [], [], 0
    for arr, cards in imgs:
        fin = arr[np.isfinite(arr)] if arr.dtype.kind == "f" else arr.ravel()
        vals = [0.0, -1.0, float("nan"), 1e39, 0.1, float(np.percentile(fin, 50)), float(np.percentile(fin, 90)), -1e300]
        for v in vals:
            src = tmp / f"in{n}.fits"
            h = fits.Header(); [h.append(c) for c in cards]
            fits.PrimaryHDU(arr, header=h).writeto(src, overwrite=True)
            shutil.copy(src, tmp / f"py_c{n}.fits"); shutil.copy(src, tmp / f"rs_c{n}.fits")
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        g["clean_nan"](str(tmp / f"py_c{n}.fits"), v); cerr = "ok"
                    except (ValueError, OverflowError) as e:
                        cerr = type(e).__name__
                    g["create_mask_map"](str(src), v, str(tmp / f"py_m{n}.fits"))
            jobs.append(f"{tmp}/rs_c{n}.fits {v!r} {src} {tmp}/rs_m{n}.fits")
            cases.append(cerr)
            n += 1
    with native_driver(None, DRIVER) as run:
        got = run("\n".join(jobs).encode()).decode().split()
    if got != cases:
        print("error status mismatch", [(i, a, b) for i, (a, b) in enumerate(zip(got, cases)) if a != b][:5]); sys.exit(1)
    pix = 0
    for i in range(n):
        for kind in ("c", "m"):
            with fits.open(tmp / f"py_{kind}{i}.fits") as a, fits.open(tmp / f"rs_{kind}{i}.fits") as b:
                da, db = a[0].data, b[0].data
                if da.dtype != db.dtype or da.shape != db.shape or not np.array_equal(da.view(np.uint8), db.view(np.uint8)):
                    print("data mismatch", i, kind, da.dtype, db.dtype); sys.exit(1)
                ha_ = [(c.keyword, c.value, c.comment) for c in a[0].header.cards if c.keyword != "UNIXTIME"]
                hb = [(c.keyword, c.value, c.comment) for c in b[0].header.cards if c.keyword != "UNIXTIME"]
                if repr(ha_) != repr(hb):
                    print("header mismatch", i, kind, [(x, y) for x, y in zip(ha_, hb) if repr(x) != repr(y)][:3], len(ha_), len(hb)); sys.exit(1)
                pix += da.size
    shutil.rmtree(tmp)
    print(f"clean_nan error status (ValueError/OverflowError on integer images): {cases.count('ok')} ok, {n - cases.count('ok')} raised, all matched")
    print(f"clean_nan and create_mask_map: {n} real-image cases each (float32/float64/int16/int32 with real SFrame headers) "
          f"matched bit-exactly ({pix} pixels; headers equal apart from UNIXTIME)")


DRIVER = r"""
use lvmdap_rs::fit3d_file_tools::{clean_nan, create_mask_map}; use std::io::Read; use std::path::Path;
fn main() {
    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
    for line in s.lines() {
        let p: Vec<&str> = line.split(' ').collect();
        let v: f64 = match p[1] { "nan" => f64::NAN, x => x.parse().unwrap() };
        let r = match clean_nan(Path::new(p[0]), v, lvmdap_rs::gas_maps::VERSION, now) {
            Ok(()) => "ok".to_string(), Err(e) => e.split(':').next().unwrap().to_string() };
        println!("{r}");
        create_mask_map(Path::new(p[2]), v, Path::new(p[3]), lvmdap_rs::gas_maps::VERSION, now).unwrap();
    }
}
"""

if __name__ == "__main__":
    main()
