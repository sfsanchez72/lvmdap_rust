"""Replay of Claude's ports of scipy.spatial.cKDTree (src/ckdtree.rs) and gas_cube_extractor.get_cs_map.

Part 1, the cKDTree (scipy 1.17.0) on real fibre positions (SLITMAP xpmm/ypmm of the binned SFrames), integer pixel
grids, hexagonal lattices (many equidistant neighbours), duplicated points, and 3-D/5-D random sets. It covers
every leafsize/compact/balanced combination, k lists, eps and finite distance bounds. The tree's index permutation
must be identical, the query distances bit-identical and the neighbour indices identical.

Part 2, get_cs_map: segmentation maps made by the pinned pyFIT3D cont_seg_all from real Halpha maps of the four
binned SFrames, with real, all-true and all-false masks. Variants: gzip, uint8/int16/int32/float32 copies, a
>= 9999 pixel (reshape error), an empty map (all NaN), 1-D and 3-D data, a header-only file, a missing file and
a mismatched mask shape. The float64 outputs are compared bit for bit, and the errors by text.
"""
import sys
import io
import gzip
import shutil
import struct
import contextlib
import itertools
import tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree
from scipy.interpolate import griddata
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames

KD_DRIVER = r"""
use std::io::{Read, Write};
fn main() {
    let mut data = Vec::new();
    std::io::stdin().read_to_end(&mut data).unwrap();
    let mut v = data.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap()));
    let mut out = std::io::stdout().lock();
    while let Some(n) = v.next() {
        let (n, m) = (n as usize, v.next().unwrap() as usize);
        let (leaf, compact, balanced) = (v.next().unwrap() as i64, v.next().unwrap() == 1.0, v.next().unwrap() == 1.0);
        let (nq, nk, eps, dub) = (v.next().unwrap() as usize, v.next().unwrap() as usize, v.next().unwrap(), v.next().unwrap());
        let ks: Vec<usize> = v.by_ref().take(nk).map(|x| x as usize).collect();
        let pts: Vec<f64> = v.by_ref().take(n * m).collect();
        let q: Vec<f64> = v.by_ref().take(nq * m).collect();
        let t = lvmdap_rs::ckdtree::CKDTree::new(pts, n, m, leaf, compact, balanced).unwrap();
        let (dd, ii) = t.query(&q, &ks, eps, dub).unwrap();
        for &i in &t.indices { out.write_all(&(i as f64).to_le_bytes()).unwrap(); }
        for &d in &dd { out.write_all(&d.to_le_bytes()).unwrap(); }
        for &i in &ii { out.write_all(&(i as f64).to_le_bytes()).unwrap(); }
    }
}
"""

CS_DRIVER = r"""
use std::io::{Read, Write};
fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let mut out = std::io::stdout().lock();
    for line in s.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let shape: Vec<usize> = f[2].split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
        let mask: Vec<bool> = std::fs::read(f[1]).unwrap().iter().map(|&b| b != 0).collect();
        match lvmdap_rs::gas_elines_rss::get_cs_map(std::path::Path::new(f[0]), &mask, &shape) {
            Ok((v, sh)) => {
                let hex: Vec<String> = v.iter().map(|x| format!("{:016x}", x.to_bits())).collect();
                writeln!(out, "OK {} {} {}", sh[0], sh[1], hex.join(",")).unwrap();
            }
            Err(e) => writeln!(out, "ERR {e}").unwrap(),
        }
    }
}
"""


def kd_cases(xy_sets, rng):
    lattice = []
    hx = np.array([(i + 0.5 * (j % 2), j * np.sqrt(3) / 2) for i in range(30) for j in range(26)])
    lattice.append(hx)
    g = np.array([(x, y) for y in range(37) for x in range(41)], float)
    lattice.append(g[rng.random(len(g)) < 0.6])
    lattice.append(np.repeat(g[:50], 3, axis=0))
    sets = [*xy_sets, *(s[: n] for s in xy_sets[:1] for n in (1, 2, 3, 4, 5, 16, 17, 33, 100)), *lattice,
            rng.normal(size=(500, 3)), np.round(rng.normal(size=(300, 3)), 1), rng.random((400, 5)),
            np.zeros((20, 2)), np.column_stack((np.arange(40.0), np.zeros(40)))]
    opts = [(16, True, True), (1, True, True), (4, False, True), (8, True, False), (16, False, False), (3, False, False)]
    for si, pts in enumerate(sets):
        pts = np.ascontiguousarray(pts, float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        q = np.concatenate([pts[:: max(1, len(pts) // 150)], lo + span * rng.uniform(-0.2, 1.2, size=(150, pts.shape[1])),
                            np.round(lo + span * rng.uniform(0, 1, size=(100, pts.shape[1])))])
        for oi, (leaf, comp, bal) in enumerate(opts):
            if si % 2 and oi in (3, 5) and len(pts) > 600:
                continue
            for ks, eps, dub in (([1], 0.0, np.inf), ([1, 2, 3, 4], 0.0, np.inf), ([3, 7], 0.3, np.inf),
                                 ([1, 2], 0.0, float(np.median(span)) / 7)):
                yield pts, q, leaf, comp, bal, ks, eps, dub


def part_kd(xy_sets):
    rng = np.random.default_rng(20261224)
    cases, blob = [], []
    for pts, q, leaf, comp, bal, ks, eps, dub in kd_cases(xy_sets, rng):
        t = cKDTree(pts, leafsize=leaf, compact_nodes=comp, balanced_tree=bal)
        d, i = t.query(q, k=1 if ks == [1] else ks, eps=eps, distance_upper_bound=dub)
        cases.append((t.indices.copy(), np.asarray(d, float).ravel(), np.asarray(i).ravel()))
        blob.append(np.array([len(pts), pts.shape[1], leaf, comp, bal, len(q), len(ks), eps, dub, *ks], "<f8").tobytes())
        blob.append(pts.astype("<f8").tobytes() + q.astype("<f8").tobytes())
    with native_driver(None, KD_DRIVER) as run:
        out = np.frombuffer(run(b"".join(blob)), "<f8")
    pos, bad, ties = 0, 0, 0
    for idx, d, i in cases:
        ri = out[pos: pos + len(idx)]; pos += len(idx)
        rd = out[pos: pos + len(d)]; pos += len(d)
        rr = out[pos: pos + len(i)]; pos += len(i)
        ok = np.array_equal(ri, idx) and np.array_equal(rd.view("<u8"), d.astype("<f8").view("<u8")) and np.array_equal(rr, i)
        bad += not ok
        ties += int(np.sum(np.diff(np.sort(d[np.isfinite(d)])) == 0))
    assert pos == len(out)
    print(f"cKDTree: {len(cases)} tree/query cases, {sum(len(c[1]) for c in cases)} neighbours; mismatches {bad}")
    return bad


def part_cs(ref, root, tmp):
    import lvmdap.pyFIT3D.common.io as pio
    import ast
    st = ast.parse((Path(ref) / "lvmdap/pyFIT3D/common/stats.py").read_text())
    g = {"np": np, "itertools": itertools, "get_data_from_fits": pio.get_data_from_fits, "array_to_fits": pio.array_to_fits}
    g["_STATS_POS"] = ast.literal_eval(next(n for n in st.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_STATS_POS").value)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"pdl_stats"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"check_max", "check_near", "nearest", "check_point", "proceed_loop", "cont_seg_all"}, g)
    h = {"fits": fits, "np": np, "griddata": griddata}
    reference(ref, "lvmdap/_cmdline/gas_cube_extractor.py", {"get_cs_map"}, h)
    xy = []
    for path in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(path) as f:
            xy.append((np.asarray(f["SLITMAP"].data["xpmm"], float), np.asarray(f["SLITMAP"].data["ypmm"], float)))
    jobs, n = [], 0

    def add(path, mask, shape=None):
        nonlocal n
        shape = mask.shape if shape is None else shape
        mf = tmp / f"mask{n}.bin"; mf.write_bytes(np.ascontiguousarray(mask, np.uint8).tobytes())
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                r = h["get_cs_map"](str(path), good_pix_mask=mask.reshape(shape))
            exp = f"OK {r.shape[0]} {r.shape[1]} " + ",".join(f"{b:016x}" for b in np.asarray(r, "<f8").ravel().view("<u8"))
        except Exception as e:
            exp = f"ERR {type(e).__name__}: {e}"
        jobs.append((f"{path}\t{mf}\t{','.join(map(str, shape))}", exp))
        n += 1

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
            src = tmp / f"sig{n}.fits"; fits.PrimaryHDU(m).writeto(src, overwrite=True)
            seg = tmp / f"cont_seg.{n}.fits"
            with contextlib.redirect_stdout(io.StringIO()):
                g["cont_seg_all"](str(src), float(np.percentile(pos, 80)), 3.0, 0.1, float(np.percentile(pos, 30)), str(seg), str(tmp / f"dmask{n}.fits"))
            data = fits.getdata(seg)
            real = np.isfinite(m) & (m != 0)
            for mask in (real, np.ones_like(real), np.zeros_like(real)):
                add(seg, mask)
            gz = seg.with_name(seg.name + ".gz")
            with open(seg, "rb") as a, gzip.open(gz, "wb") as b:
                shutil.copyfileobj(a, b)
            add(gz, real)
            for dt in (np.uint8, np.int16, np.int32, np.float32):
                p = tmp / f"seg{n}_{np.dtype(dt).name}.fits"; fits.PrimaryHDU(np.asarray(data).astype(dt)).writeto(p); add(p, real)
            hot = np.array(data, float); hot.flat[hot.size // 2] = 9999.0
            p = tmp / f"hot{n}.fits"; fits.PrimaryHDU(hot).writeto(p); add(p, real)
            p = tmp / f"sparse{n}.fits"; sp = np.where(np.asarray(data) == np.nanmax(data), data, 0).astype(float); fits.PrimaryHDU(sp).writeto(p); add(p, real)
            add(seg, real.T.copy())
    p = tmp / "empty.fits"; fits.PrimaryHDU(np.zeros((7, 9))).writeto(p); add(p, np.ones((7, 9), bool))
    p = tmp / "one_d.fits"; fits.PrimaryHDU(np.arange(5.0)).writeto(p); add(p, np.ones(5, bool))
    p = tmp / "cube.fits"; fits.PrimaryHDU(np.ones((2, 3, 4))).writeto(p); add(p, np.ones((3, 4), bool))
    p = tmp / "nodata.fits"; fits.PrimaryHDU().writeto(p); add(p, np.ones((3, 4), bool))
    add(tmp / "missing.fits", np.ones((3, 4), bool))
    with native_driver(None, CS_DRIVER) as run:
        got = run("\n".join(j for j, _ in jobs).encode()).decode().splitlines()
    bad = [(j, e[:160], r[:160]) for (j, e), r in zip(jobs, got) if e != r]
    for b in bad[:5]:
        print("MISMATCH", *b, sep="\n  ")
    errs = sorted({e.split(":")[0] for _, e in jobs if e.startswith("ERR")})
    print(f"get_cs_map: {len(jobs)} calls ({sum(e.startswith('OK') for _, e in jobs)} maps, errors {errs}); mismatches {len(bad)}")
    return len(bad) + (len(got) != len(jobs))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    xy_sets = []
    for path in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(path) as f:
            s = np.column_stack((np.asarray(f["SLITMAP"].data["xpmm"], float), np.asarray(f["SLITMAP"].data["ypmm"], float)))
        xy_sets.append(s[np.isfinite(s).all(axis=1)])
    tmp = Path(tempfile.mkdtemp(prefix="csmap-", dir="/tmp/claude-1000/s/913557857182/scratchpad"))
    bad = part_kd(xy_sets) + part_cs(ref, root, tmp)
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
