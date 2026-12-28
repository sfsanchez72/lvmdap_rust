"""Replay of Claude's port of pyFIT3D tools.proceed_loop (BLOCKED after the worker attempts).

Real Halpha maps: integrated Halpha flux (6555-6572 A minus a 6600-6620 A continuum) of each real binned fibre,
placed on 2-D grids from the real SLITMAP xpmm/ypmm hexagonal layout quantised at several cell sizes (empty
cells 0). The cont_seg_all peak search (pinned check_max/check_near loop) drives proceed_loop exactly as the
caller does, with flux_limit_peak / max_dist_peak / min_flux / frac_peak sets; every call's inputs (including the
masked tmp map) and the in-place seg/mask results are compared bit for bit."""
import sys
import itertools
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np, "itertools": itertools}
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"check_max", "check_point", "proceed_loop", "check_near"}, g)
    xy = []
    for path in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(path) as h:
            xy.append((np.asarray(h["SLITMAP"].data["xpmm"], float), np.asarray(h["SLITMAP"].data["ypmm"], float)))
    stream, want, calls = [], [], 0
    for k, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        on = (wave > 6555) & (wave < 6572); off = (wave > 6600) & (wave < 6620)
        ha = np.nansum(flux[:, on], axis=1) - on.sum() * np.nanmedian(flux[:, off], axis=1)
        xp, yp = xy[k % len(xy)]
        n = min(len(ha), len(xp))
        for cell in (0.9, 1.4, 2.2):
            ok = np.isfinite(xp[:n]) & np.isfinite(yp[:n])
            ix = np.round((xp[:n] - np.nanmin(xp[:n])) / cell).astype(int); iy = np.round((yp[:n] - np.nanmin(yp[:n])) / cell).astype(int)
            nx, ny = ix[ok].max() + 3, iy[ok].max() + 3
            m = np.zeros((ny, nx))
            for a, b, v in zip(ix[ok] + 1, iy[ok] + 1, ha[:n][ok]):
                m[b, a] = v if np.isfinite(v) else 0.0
            pos = m[m > 0]
            if pos.size < 3:
                continue
            for flp, mdp, mf, fp in ((np.percentile(pos, 80), 3.0, np.percentile(pos, 30), 0.1), (np.percentile(pos, 60), 2.0, 0.0, 0.05),
                                     (np.percentile(pos, 90), 5.0, np.percentile(pos, 50), 0.3)):
                seg = np.zeros((ny, nx)); mask = np.ones_like(m); tmp = m
                peaks = np.zeros(nx * ny); NR = 1; is_point = 0
                while NR < 40:
                    lower, ixp, iyp = flp, -1, -1
                    for a, b in itertools.product(range(nx), range(ny)):
                        v = tmp[b, a]
                        if v > lower and g["check_max"](a, b, ixp, iyp, m, seg, fp) == 1 and v < 1e30:
                            lower, ixp, iyp = v, a, b
                    if ixp == -1 and iyp == -1:
                        break
                    peaks[NR] = m[iyp, ixp]
                    args = (ixp, iyp, is_point, tmp.copy(), m.copy(), seg.copy(), mask.copy(), peaks.copy(), NR, float(flp), mdp, float(mf), fp)
                    is_point = g["proceed_loop"](ixp, iyp, is_point, tmp, m, seg, mask, peaks, NR, flp, mdp, mf, fp)
                    stream += [ixp, iyp, args[2], nx, ny, *args[3].ravel(), *args[4].ravel(), *args[5].ravel(), *args[6].ravel(), NR, float(flp), mdp, float(mf), fp]
                    want += [float(is_point), *seg.ravel(), *mask.ravel()]
                    calls += 1
                    tmp = tmp * mask
                    NR += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want)
    bad = (got.view("u8") != want.view("u8")) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size, None if bad is None else np.flatnonzero(bad)[:5]); sys.exit(1)
    print(f"proceed_loop: {calls} spiral calls driven by the cont_seg_all peak search on real Halpha maps matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::proceed_loop; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let (ixp, iyp, isp, nx, ny) = (v[i] as i64, v[i + 1] as i64, v[i + 2] as i64, v[i + 3] as usize, v[i + 4] as usize); i += 5;
        let m = nx * ny;
        let tmp = &v[i..i + m]; i += m; let ha = &v[i..i + m]; i += m;
        let seg: Vec<i64> = v[i..i + m].iter().map(|x| *x as i64).collect(); i += m;
        let mask: Vec<i64> = v[i..i + m].iter().map(|x| *x as i64).collect(); i += m;
        let (nr, flp, mdp, mf, fp) = (v[i] as i64, v[i + 1], v[i + 2], v[i + 3], v[i + 4]); i += 5;
        let (p, s, k) = proceed_loop(ixp, iyp, isp, tmp, ha, nx, &seg, &mask, &[], nr, flp, mdp, mf, fp);
        o.push(p as f64); o.extend(s.iter().map(|x| *x as f64)); o.extend(k.iter().map(|x| *x as f64));
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
