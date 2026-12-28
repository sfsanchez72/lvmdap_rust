"""Replay check_max, median_box (with round_up_to_odd), std_m and bin1D against the pinned sources.

Inputs come from the real LVM frame tests/reference/_examples/data/m_lvmSCFrame-00006109.fits
(real spectral segments, tiled into float32/float64 maps and used as spectra), plus edge cases:
borders, negative wrapped peak indices, NaN/inf, empty neighbourhoods, tiny maps and
non-integer/negative box sizes. Every result is compared bit for bit, errors by kind.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver, reference

ROOT = Path(__file__).resolve().parents[2]


def main():
    ref = sys.argv[1]
    g = {"np": np, "itertools": itertools}
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_box", "std_m"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"check_max", "get_distance", "SN_map_seg"}, g)
    reference(ref, "lvmdap/dap_tools.py", {"bin1D"}, g)
    with fits.open(ROOT / "tests/reference/_examples/data/m_lvmSCFrame-00006109.fits") as h:
        frame = np.asarray(h[0].data, dtype=np.float32)
    gen = np.random.default_rng(2212)
    stream, want = [], []   # stdin protocol: f64 opcode then operands; see DRIVER
    n_cm = 0
    for (ny, nx), dt in itertools.product([(1, 1), (2, 3), (3, 3), (5, 4), (9, 12)], (np.float32, np.float64)):
        for trial in range(6):
            # the example frame has 2 fibers: tile a real spectral segment into an (ny, nx) map
            r0 = gen.integers(0, frame.shape[0]); c0 = gen.integers(0, frame.shape[1] - ny * nx)
            m = frame[r0, c0:c0 + ny * nx].reshape(ny, nx).astype(dt).copy()
            if trial == 1: m[gen.random(m.shape) < 0.2] = np.nan
            if trial == 2: m[~np.isfinite(m)] = -1e12
            if trial == 3: m.flat[gen.integers(0, m.size)] = np.inf
            seg = (gen.random(m.shape) < [0, 0.3, 0.6, 1.0, 0.2, 0][trial]).astype(dt) * 2
            calls = list(itertools.product(range(-1, nx + 1), range(-1, ny + 1),
                                           (-1, 0, nx - 1), (-1, ny - 1), (0.1, 0.5)))
            stream += [1 if dt == np.float32 else 2, ny, nx, *m.astype(float).ravel(),
                       *seg.astype(float).ravel(), len(calls)]
            for ix, iy, ixp, iyp, fp in calls:
                try:
                    with np.errstate(all="ignore"):
                        r = float(g["check_max"](ix, iy, ixp, iyp, m, seg, fp))
                except IndexError:
                    r = 99.0
                stream += [ix, iy, ixp, iyp, fp]
                want.append(r); n_cm += 1

    n_1d = 0
    rows = [frame[i % frame.shape[0], 1500 * i:1500 * i + 1400].astype(np.float64) for i in range(6)]
    rows[1][::37] = np.nan; rows[2][5] = np.inf; rows[3] = rows[3][:40]; rows[4] = rows[4][:3]; rows[5] = rows[5][:0]
    for x in rows:
        for b in (3, 4, 3.2, 7, 2.0, 0, -0.5, -2, -3, 15, 25):
            with np.errstate(all="ignore"):
                r = g["median_box"](b, x)
            stream += [3, x.size, *x, b]; want += [float(r.size), *np.asarray(r, float)]; n_1d += 1
        with np.errstate(all="ignore"):
            s = g["std_m"](x)
        stream += [4, x.size, *x]; want.append(float(s)); n_1d += 1
        for w in (1, 2, 3, 7, 8, 9, 16, 129, 300):
            for op, dt in ((5, np.float64), (6, np.float32)):
                with np.errstate(all="ignore"):
                    r = g["bin1D"](x.astype(dt), w)
                stream += [op, x.size, *x, w]; want += [float(r.size), *np.asarray(r, np.float64)]; n_1d += 1
    # get_distance on pixel grids and real-frame coordinates; SN_map_seg on float/int maps
    for k in range(40):
        ny, nx = int(gen.integers(1, 9)), int(gen.integers(1, 11))
        yy, xx = np.indices((ny, nx)).astype(float)
        if k % 3 == 1: xx = xx + frame[0, :ny * nx].reshape(ny, nx) * 1e-3
        x0, y0 = float(gen.uniform(-2, nx + 2)), float(gen.uniform(-2, ny + 2))
        pa, ba = float(gen.uniform(-7, 7)), float(gen.choice([1.0, 0.7, gen.uniform(0.05, 1.5)]))
        r = g["get_distance"](xx, yy, x0, y0, pa, ba)
        stream += [7, xx.size, *xx.ravel(), *yy.ravel(), x0, y0, pa, ba]; want += list(np.ravel(r)); n_1d += 1
        nreg = int(gen.integers(0, 6))
        seg = gen.integers(-2, nreg + 1, (ny, nx)).astype(float) * 1.5
        if k % 4 == 1: seg.flat[gen.integers(0, seg.size)] = np.nan
        nsn = len(np.unique(seg[seg != 0])) + (0 if k % 9 != 4 else -1)
        sn = frame[1, 100 + k:100 + k + max(nsn, 0)].astype(float).copy()
        if k % 5 == 2 and sn.size: sn[0] = np.nan
        for op, dt in ((8, np.float32), (9, np.float64), (10, np.int64)):
            sg = seg.astype(dt) if dt != np.int64 else np.nan_to_num(seg, nan=7.0).astype(np.int64)
            try:
                with np.errstate(all="ignore"):
                    m_, nm_, ar_ = g["SN_map_seg"](sn, sg)
                res = [0.0, *np.ravel(m_).astype(float), *np.ravel(nm_).astype(float), *np.ravel(ar_).astype(float)]
            except IndexError:
                res = [1.0]
            stream += [op, sg.size, *sg.ravel().astype(float), sn.size, *sn]; want += res; n_1d += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, dtype=float)
    assert got.size == want.size, (got.size, want.size)
    bad = np.flatnonzero((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)))
    if bad.size:
        print("mismatches", bad.size, "first at", bad[0], want[bad[0]], got[bad[0]]); sys.exit(1)
    print(f"{n_cm} check_max calls (f32/f64, real-frame maps) and {n_1d} median_box/std_m/bin1D/get_distance/SN_map_seg "
          f"calls matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::seg_tools::*; use lvmdap_rs::spectra::std_m; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = vec![];
    let mut take = |n: usize, i: &mut usize| { let s = v[*i..*i + n].to_vec(); *i += n; s };
    while i < v.len() {
        let op = take(1, &mut i)[0] as i64;
        match op {
            1 | 2 => {
                let h = take(2, &mut i); let (ny, nx) = (h[0] as usize, h[1] as usize);
                let m = take(ny * nx, &mut i); let s = take(ny * nx, &mut i);
                let nc = take(1, &mut i)[0] as usize;
                let m32: Vec<f32> = m.iter().map(|&x| x as f32).collect();
                let s32: Vec<f32> = s.iter().map(|&x| x as f32).collect();
                for _ in 0..nc {
                    let c = take(5, &mut i);
                    let (ix, iy, ixp, iyp) = (c[0] as i64, c[1] as i64, c[2] as i64, c[3] as i64);
                    let r = if op == 1 { check_max(ix, iy, ixp, iyp, &m32, &s32, nx, ny, c[4]) }
                            else { check_max(ix, iy, ixp, iyp, &m, &s, nx, ny, c[4]) };
                    o.push(match r { Ok(k) => k as f64, Err(PyError::Index) => 99.0, Err(_) => -99.0 });
                }
            }
            3 => { let n = take(1, &mut i)[0] as usize; let x = take(n, &mut i); let bx = take(1, &mut i)[0];
                   let r = median_box_py(bx, &x).unwrap(); o.push(r.len() as f64); o.extend(r); }
            4 => { let n = take(1, &mut i)[0] as usize; let x = take(n, &mut i); o.push(std_m(&x)); }
            5 | 6 => { let n = take(1, &mut i)[0] as usize; let x = take(n, &mut i); let w = take(1, &mut i)[0] as i64;
                       if op == 5 { let r = bin1d(&x, w).unwrap(); o.push(r.len() as f64); o.extend(r); }
                       else { let x32: Vec<f32> = x.iter().map(|&q| q as f32).collect();
                              let r = bin1d(&x32, w).unwrap(); o.push(r.len() as f64); o.extend(r.iter().map(|&q| q as f64)); } }
            7 => { let n = take(1, &mut i)[0] as usize; let x = take(n, &mut i); let y = take(n, &mut i);
                   let c = take(4, &mut i); o.extend(get_distance(&x, &y, c[0], c[1], c[2], c[3])); }
            8 | 9 | 10 => {
                let n = take(1, &mut i)[0] as usize; let sg = take(n, &mut i);
                let k = take(1, &mut i)[0] as usize; let sn = take(k, &mut i);
                let r: Result<(Vec<f64>, Vec<f64>, Vec<f64>), PyError> = match op {
                    8 => { let s32: Vec<f32> = sg.iter().map(|&v| v as f32).collect();
                           sn_map_seg(&sn, &s32).map(|(a, b, c)| (a.iter().map(|&v| v as f64).collect(), b.iter().map(|&v| v as f64).collect(), c.iter().map(|&v| v as f64).collect())) }
                    9 => sn_map_seg(&sn, &sg),
                    _ => { let si: Vec<i64> = sg.iter().map(|&v| v as i64).collect();
                           sn_map_seg_int(&sn, &si).map(|(a, b, c)| (a.iter().map(|&v| v as f64).collect(), b, c.iter().map(|&v| v as f64).collect())) }
                };
                match r { Ok((a, b, c)) => { o.push(0.0); o.extend(a); o.extend(b); o.extend(c); } Err(_) => o.push(1.0) }
            }
            _ => panic!("bad op"),
        }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""


if __name__ == "__main__":
    main()
