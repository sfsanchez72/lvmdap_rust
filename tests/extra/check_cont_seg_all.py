"""Replay of Claude's port of pyFIT3D tools.cont_seg_all (FITS in, two FITS out) on real LVM Halpha maps.

Signal maps are continuum-subtracted integrated Halpha fluxes of the real binned fibres on 2-D grids from the
SLITMAP layout at several cell sizes. Empty cells are NaN (sanitised to -1e12). Maps are written as float32 and
float64 primary images. The pinned Python (with its own io.get_data_from_fits / array_to_fits) and the Rust port
write the segmentation and diffuse-mask files. Data are compared bit for bit, and headers card by card except
the UNIXTIME stamp."""
import sys
import io
import contextlib
import itertools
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
    import ast
    st = ast.parse((Path(ref) / "lvmdap/pyFIT3D/common/stats.py").read_text())
    g = {"np": np, "itertools": itertools, "get_data_from_fits": pio.get_data_from_fits, "array_to_fits": pio.array_to_fits}
    g["_STATS_POS"] = ast.literal_eval(next(n for n in st.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_STATS_POS").value)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"pdl_stats"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"check_max", "check_near", "nearest", "check_point", "proceed_loop", "cont_seg_all"}, g)
    xy = []
    for path in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(path) as h:
            xy.append((np.asarray(h["SLITMAP"].data["xpmm"], float), np.asarray(h["SLITMAP"].data["ypmm"], float)))
    tmp = Path(tempfile.mkdtemp(prefix="contseg-", dir="/tmp/claude-1000/s/913557857182/scratchpad"))
    jobs, n = [], 0
    for k, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        on = (wave > 6555) & (wave < 6572); off = (wave > 6600) & (wave < 6620)
        ha = np.nansum(flux[:, on], axis=1) - on.sum() * np.nanmedian(flux[:, off], axis=1)
        xp, yp = xy[k % len(xy)]
        m_ = min(len(ha), len(xp))
        for cell in (0.9, 1.4, 2.2):
            ok = np.isfinite(xp[:m_]) & np.isfinite(yp[:m_])
            ix = np.round((xp[:m_] - np.nanmin(xp[:m_])) / cell).astype(int); iy = np.round((yp[:m_] - np.nanmin(yp[:m_])) / cell).astype(int)
            nx, ny = ix[ok].max() + 3, iy[ok].max() + 3
            m = np.full((ny, nx), np.nan)
            for a, b, v in zip(ix[ok] + 1, iy[ok] + 1, ha[:m_][ok]):
                m[b, a] = v
            pos = m[np.isfinite(m) & (m > 0)]
            if pos.size < 3:
                continue
            for dt in (np.float32, np.float64):
                for flp, mdp, fp, mf in ((np.percentile(pos, 80), 3.0, 0.1, np.percentile(pos, 30)), (np.percentile(pos, 60), 2.0, 0.05, 0.0),
                                         (np.percentile(pos, 90), 5.0, 0.3, np.percentile(pos, 50))):
                    flp, mf = float(flp), float(mf)
                    src = tmp / f"sig{n}.fits"; fits.PrimaryHDU(m.astype(dt)).writeto(src, overwrite=True)
                    with contextlib.redirect_stdout(io.StringIO()):
                        g["cont_seg_all"](str(src), flp, mdp, fp, mf, str(tmp / f"py_seg{n}.fits"), str(tmp / f"py_mask{n}.fits"))
                    jobs.append(f"{src} {flp!r} {mdp!r} {fp!r} {mf!r} {tmp}/rs_seg{n}.fits {tmp}/rs_mask{n}.fits")
                    n += 1
    with native_driver(None, DRIVER) as run:
        run("\n".join(jobs).encode())
    values = 0
    for i in range(n):
        for kind in ("seg", "mask"):
            with fits.open(tmp / f"py_{kind}{i}.fits") as a, fits.open(tmp / f"rs_{kind}{i}.fits") as b:
                da, db = a[0].data, b[0].data
                if da.dtype != db.dtype or da.shape != db.shape or not np.array_equal(da.view(np.uint8), db.view(np.uint8)):
                    print("data mismatch", i, kind); sys.exit(1)
                ha_, hb = [(c.keyword, c.value) for c in a[0].header.cards if c.keyword != "UNIXTIME"], [(c.keyword, c.value) for c in b[0].header.cards if c.keyword != "UNIXTIME"]
                if ha_ != hb:
                    print("header mismatch", i, kind, ha_, hb); sys.exit(1)
                values += da.size
    print(f"cont_seg_all: {n} FITS segmentations (float32 and float64 real Halpha maps) matched bit-exactly "
          f"(segmentation + diffuse mask, {values} pixels; headers equal apart from UNIXTIME)")


DRIVER = r"""
use lvmdap_rs::{gas_maps::VERSION, seg_tools::cont_seg_all}; use std::io::Read; use std::path::Path;
fn main() {
    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
    for line in s.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let p = |i: usize| f[i].parse::<f64>().unwrap();
        cont_seg_all(Path::new(f[0]), p(1), p(2), p(3), p(4), Path::new(f[5]), Path::new(f[6]), VERSION, 0.0).unwrap();
    }
}
"""

if __name__ == "__main__":
    main()
