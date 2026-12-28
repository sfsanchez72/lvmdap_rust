"""Replay my_medfilt, my_meanfilt, _map_display_limits, get_X_sq_out_mod and get_cosmo.

Spectra and maps are real LVM frame segments (tests/reference/_examples/data), in float32 and
float64, with NaN/inf and edge window sizes; cosmologies cover flat, closed, open and NaN cases.
Bit-for-bit comparison including error kinds.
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
    g = {"np": np, "__c__": 299792.458}
    reference(ref, "lvmdap/dap_tools.py", {"my_medfilt", "my_meanfilt", "_map_display_limits", "get_X_sq_out_mod"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"get_cosmo"}, g)
    with fits.open(ROOT / "tests/reference/_examples/data/m_lvmSCFrame-00006109.fits") as h:
        frame = np.asarray(h[0].data, dtype=np.float64)
    gen = np.random.default_rng(2212)
    stream, want, n = [], [], 0

    def call(f, *a):
        try:
            with np.errstate(all="ignore"):
                return [0.0, *np.ravel(np.asarray(f(*a), dtype=float))]
        except AssertionError:
            return [1.0]
        except IndexError:
            return [2.0]

    for trial in range(30):
        m = [0, 1, 2, 5, 40, 300][trial % 6]
        x = frame[trial % 2, 500 + 37 * trial:500 + 37 * trial + m].copy()
        if trial % 4 == 1 and m: x[gen.integers(0, m)] = np.nan
        if trial % 7 == 2 and m: x[gen.integers(0, m)] = -np.inf
        if trial % 5 == 3 and m: x[0] = -0.0
        for k, (op, dt) in itertools.product((1, 3, 4, 5, 9, 17, 41), ((1, np.float64), (2, np.float32))):
            xx = x.astype(dt)
            stream += [op, k, m, *xx.astype(float)]
            want += call(g["my_medfilt"], xx, k) + call(g["my_meanfilt"], xx, k); n += 2
        for op, dt in ((3, np.float64), (4, np.float32)):
            v = x.astype(dt)
            if trial % 6 == 4: v = np.full(max(m, 1), x[0] if m else 2.5, dtype=dt)
            if trial % 9 == 5: v = np.zeros(max(m, 1), dtype=dt)
            stream += [op, v.size, *v.astype(float)]
            want += call(lambda a: np.array(g["_map_display_limits"](a), float), v); n += 1
    for trial in range(30):
        ncol = int(gen.integers(5, 200))
        c0 = int(gen.integers(0, frame.shape[1] - ncol))
        wave = 3600.0 + 0.5 * np.arange(c0, c0 + ncol)
        data = np.vstack([frame[r % 2, c0:c0 + ncol] * gen.uniform(0.8, 1.2) for r in range(9 + trial % 3)])
        if trial % 4 == 0: data[0, gen.integers(0, ncol)] = 0.0
        wmin, wmax = float(wave[gen.integers(0, ncol)]), float(wave[gen.integers(0, ncol)]) + [0, 3.0, -1.0][trial % 3]
        stream += [5, data.shape[0], ncol, *wave, *data.ravel(), wmin, wmax]
        want += call(g["get_X_sq_out_mod"], wave, data, wmin, wmax); n += 1
    for z, h0, (om_, ol_) in itertools.product((0.0, 0.0005, 0.0123, 0.05, 0.31), (70.0, 73.0),
                                           ((0.3, 0.7), (0.27, 0.73), (0.3, 0.8), (0.2, 0.5), (np.nan, 0.7))):
        try:
            with np.errstate(all="ignore"):
                c = g["get_cosmo"](z, h0, om_, ol_)
            res = [0.0] + [float(c[k]) for k in ("ludis", "angsize", "propmo", "lbtime", "dm", "scale")]
        except UnboundLocalError:
            res = [3.0]
        stream += [6, z, h0, om_, ol_]; want += res; n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    assert got.size == want.size, (got.size, want.size)
    bad = np.flatnonzero((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)))
    if bad.size:
        print("mismatches", bad.size, "first at", bad[0], want[bad[0]], got[bad[0]]); sys.exit(1)
    print(f"{n} my_medfilt/my_meanfilt/_map_display_limits/get_X_sq_out_mod/get_cosmo calls on real "
          f"LVM data matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::dap_misc::*; use std::io::{Read, Write};
fn res<T: Into<f64> + Copy>(o: &mut Vec<f64>, r: Result<Vec<T>, PyError>) {
    match r { Ok(v) => { o.push(0.0); o.extend(v.iter().map(|&x| x.into())); }
              Err(PyError::Assertion(_)) => o.push(1.0), Err(PyError::Index) => o.push(2.0),
              Err(PyError::UnboundLocal) => o.push(3.0) }
}
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    let take = |n: usize, i: &mut usize| { let s = v[*i..*i + n].to_vec(); *i += n; s };
    while i < v.len() {
        let op = take(1, &mut i)[0] as i64;
        match op {
            1 | 2 => { let h = take(2, &mut i); let (k, m) = (h[0] as usize, h[1] as usize); let x = take(m, &mut i);
                if op == 1 { res(&mut o, my_medfilt(&x, k)); res(&mut o, my_meanfilt(&x, k)); }
                else { let x: Vec<f32> = x.iter().map(|&q| q as f32).collect();
                       res(&mut o, my_medfilt(&x, k)); res(&mut o, my_meanfilt(&x, k)); } }
            3 | 4 => { let m = take(1, &mut i)[0] as usize; let x = take(m, &mut i);
                let r = if op == 3 { map_display_limits(&x) } else {
                    let x: Vec<f32> = x.iter().map(|&q| q as f32).collect(); map_display_limits(&x) };
                res(&mut o, r.map(|(a, b)| vec![a, b])); }
            5 => { let h = take(2, &mut i); let (nr, nc) = (h[0] as usize, h[1] as usize);
                let w = take(nc, &mut i); let d = take(nr * nc, &mut i); let lim = take(2, &mut i);
                res(&mut o, get_x_sq_out_mod(&w, &d, nc, lim[0], lim[1]).map(|a| a.to_vec())); }
            6 => { let a = take(4, &mut i);
                res(&mut o, get_cosmo(a[0], a[1], a[2], a[3]).map(|c| vec![c.ludis, c.angsize, c.propmo, c.lbtime, c.dm, c.scale])); }
            _ => panic!(),
        }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
