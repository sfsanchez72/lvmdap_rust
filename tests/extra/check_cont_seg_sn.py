"""Replay of Claude's ports of pyFIT3D tools.cont_seg_all_SN and proceed_loop_SN on real LVM maps.

Halpha flux maps (continuum-subtracted integrated flux of each real binned fibre) and their propagated error maps
(sqrt of summed error**2), placed on 2-D grids from the real SLITMAP layout at several cell sizes. Empty cells are
NaN (sanitised to -1e12 by the function), with some zero errors and NaN errors. Several flux_limit_peak /
target_SN / min_SN / frac_peak / min_flux sets. The whole cont_seg_all_SN output (seg, mask, and the in-place
sanitised map/e_map) is compared bit for bit, and each proceed_loop_SN call made by the pinned driver is replayed
separately."""
import sys
import io
import contextlib
import itertools
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    import ast
    st = ast.parse((Path(ref) / "lvmdap/pyFIT3D/common/stats.py").read_text())
    g = {"np": np, "itertools": itertools}
    g["_STATS_POS"] = ast.literal_eval(next(n for n in st.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_STATS_POS").value)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"pdl_stats"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"check_max", "check_near", "nearest", "check_point_SN", "proceed_loop_SN", "cont_seg_all_SN"}, g)
    calls_pl = []
    orig = g["proceed_loop_SN"]

    def spy(*a):
        snap = [x.copy() if isinstance(x, np.ndarray) else x for x in a]
        r = orig(*a)
        calls_pl.append((snap, r, a[6].copy(), a[7].copy()))
        return r
    xy = []
    for path in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(path) as h:
            xy.append((np.asarray(h["SLITMAP"].data["xpmm"], float), np.asarray(h["SLITMAP"].data["ypmm"], float)))
    gen = np.random.default_rng(2237)
    stream, want, ncalls, nseg = [], [], 0, 0
    for k, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        on = (wave > 6555) & (wave < 6572); off = (wave > 6600) & (wave < 6620)
        ha = np.nansum(flux[:, on], axis=1) - on.sum() * np.nanmedian(flux[:, off], axis=1)
        eha = np.sqrt(np.nansum(err[:, on] ** 2, axis=1))
        xp, yp = xy[k % len(xy)]
        n = min(len(ha), len(xp))
        for cell in (0.9, 1.4, 2.2):
            ok = np.isfinite(xp[:n]) & np.isfinite(yp[:n])
            ix = np.round((xp[:n] - np.nanmin(xp[:n])) / cell).astype(int); iy = np.round((yp[:n] - np.nanmin(yp[:n])) / cell).astype(int)
            nx, ny = ix[ok].max() + 3, iy[ok].max() + 3
            m = np.full((ny, nx), np.nan); e = np.full((ny, nx), np.nan)
            for a, b, v, ev in zip(ix[ok] + 1, iy[ok] + 1, ha[:n][ok], eha[:n][ok]):
                m[b, a] = v; e[b, a] = ev
            if gen.random() < 0.5:
                e[gen.random(e.shape) < 0.03] = 0.0
            pos = m[np.isfinite(m) & (m > 0)]
            if pos.size < 3:
                continue
            for flp, tsn, msn, fp, mf in ((np.percentile(pos, 80), 50.0, 3.0, 0.1, np.percentile(pos, 20)), (np.percentile(pos, 60), 20.0, 1.0, 0.05, 0.0),
                                          (np.percentile(pos, 90), 100.0, 5.0, 0.3, np.percentile(pos, 50))):
                calls_pl.clear()
                g["proceed_loop_SN"] = spy
                mm, ee = m.copy(), e.copy()
                with contextlib.redirect_stdout(io.StringIO()):
                    seg, mask = g["cont_seg_all_SN"](mm, ee, flp, tsn, msn, fp, mf)
                g["proceed_loop_SN"] = orig
                stream += [1, nx, ny, float(flp), tsn, msn, fp, float(mf), *m.ravel(), *e.ravel()]
                want += [*seg.ravel(), *mask.ravel(), *mm.ravel(), *ee.ravel()]
                nseg += 1
                for snap, r, s_after, m_after in calls_pl:
                    (ixp, iyp, area, isp, tmp, hm, s0, m0, sn, peaks, NR, flp_, md, msn_, mf_, fp_) = snap
                    stream += [2, nx, ny, ixp, iyp, area, isp, NR, float(flp_), float(md), msn_, float(mf_), fp_, *tmp.ravel(), *hm.ravel(), *s0.ravel(), *m0.ravel(), *sn.ravel()]
                    want += [float(r[0]), float(r[1]), *s_after.ravel(), *m_after.ravel()]
                    ncalls += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size, None if bad is None else (np.flatnonzero(bad)[:5], bad.sum())); sys.exit(1)
    print(f"cont_seg_all_SN ({nseg} segmentations) and proceed_loop_SN ({ncalls} calls) on real LVM Halpha flux/error maps "
          f"matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::seg_tools::{cont_seg_all_sn, proceed_loop_sn}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let kind = v[i] as i32; let (nx, ny) = (v[i + 1] as usize, v[i + 2] as usize); let m = nx * ny; i += 3;
        if kind == 1 {
            let (flp, tsn, msn, fp, mf) = (v[i], v[i + 1], v[i + 2], v[i + 3], v[i + 4]); i += 5;
            let map = &v[i..i + m]; i += m; let e = &v[i..i + m]; i += m;
            let (s, k, mm, ee) = cont_seg_all_sn(map, e, nx, flp, tsn, msn, fp, mf).unwrap();
            o.extend(s); o.extend(k); o.extend(mm); o.extend(ee);
        } else {
            let (ixp, iyp, area, isp, nr) = (v[i] as i64, v[i + 1] as i64, v[i + 2] as i64, v[i + 3] as i64, v[i + 4] as i64);
            let (flp, md, msn, mf, fp) = (v[i + 5], v[i + 6], v[i + 7], v[i + 8], v[i + 9]); i += 10;
            let tmp = &v[i..i + m]; i += m; let hm = &v[i..i + m]; i += m; let s0 = &v[i..i + m]; i += m; let m0 = &v[i..i + m]; i += m;
            let sn = &v[i..i + m]; i += m;
            let (a, p, s, k) = proceed_loop_sn(ixp, iyp, area, isp, tmp, hm, s0, m0, sn, nx, nr, flp, md, msn, mf, fp);
            o.push(a as f64); o.push(p as f64); o.extend(s); o.extend(k);
        }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
