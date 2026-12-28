"""Replay of pyFIT3D/common/tools.py::clean_map on maps measured from real LVM fibres.

Flux maps are integrated Halpha fluxes of real binned-SFrame fibres; velocity maps are the Halpha
centroid velocities of the same fibres, arranged on 2-D grids of several shapes. NaN, +-inf and -0.0 entries,
float32/float64 dtypes and several velocity windows are included. The in-place result is compared bit for bit.
"""
import sys
import io
import contextlib
from pathlib import Path
import numpy as np
import itertools
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames


def main():
    ref, root = sys.argv[1], sys.argv[2]
    st = {"np": np}
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"pdl_stats"}, st)
    src = (Path(ref) / "lvmdap/pyFIT3D/common/stats.py").read_text()
    assert "_STATS_POS = {" in src and "'median': 2," in src
    g = {"np": np, "itertools": itertools, "pdl_stats": st["pdl_stats"], "_STATS_POS": {"median": 2}}
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"clean_map"}, g)
    gen = np.random.default_rng(2218)
    fl, vel = [], []
    for name, wave, flux, err, lsf in frames(root):
        w = (wave > 6555) & (wave < 6575)
        f = np.where(np.isfinite(flux[:, w]), flux[:, w], 0.0)
        c = np.nanmedian(flux[:, (wave > 6600) & (wave < 6650)], axis=1)
        g_ = np.clip(f - c[:, None], 0, None)
        tot = g_.sum(axis=1)
        cen = (g_ * wave[w]).sum(axis=1) / tot
        fl.append(tot * 0.5); vel.append((cen / 6562.85 - 1) * 299792.458)
    fl, vel = np.concatenate(fl), np.concatenate(vel)
    stream, want, n, changed = [], [], 0, 0
    for _ in range(400):
        ny, nx = int(gen.integers(1, 14)), int(gen.integers(1, 14))
        sel = gen.choice(fl.size, ny * nx, replace=ny * nx > fl.size)
        m = fl[sel].reshape(ny, nx).copy(); v = vel[sel].reshape(ny, nx).copy()
        for arr in (m, v):
            for bad in (np.nan, np.inf, -np.inf, -0.0, 0.0):
                arr.flat[gen.random(arr.size) < 0.04] = bad
        if gen.random() < 0.2:
            m[...] = -0.0 * (gen.random(m.shape) < 0.7) + m * (gen.random(m.shape) < 0.3)
        f32 = gen.random() < 0.3
        if f32:
            m = m.astype(np.float32); v = v.astype(np.float32)
        lo = float(gen.uniform(-60, 10)); hi = lo + float(gen.uniform(5, 120))
        stream += [ny, nx, float(f32), *m.astype(float).ravel(), *v.astype(float).ravel(), hi, lo]
        before = m.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            out = g["clean_map"](m, v, hi, lo)
        assert out is m
        changed += int(np.sum(before.view(np.uint8) != m.view(np.uint8)) > 0)
        want += list(m.astype(float).ravel()); n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        print("mismatch", got.size, want.size, None if bad is None else np.flatnonzero(bad)[:5]); sys.exit(1)
    print(f"{n} clean_map calls on real LVM Halpha maps ({changed} modified) matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::seg_tools::clean_map; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let (ny, nx, f32_) = (v[i] as usize, v[i + 1] as usize, v[i + 2] != 0.0); i += 3;
        let m = v[i..i + ny * nx].to_vec(); i += ny * nx; let ve = v[i..i + ny * nx].to_vec(); i += ny * nx;
        let (hi, lo) = (v[i], v[i + 1]); i += 2;
        if f32_ {
            let mut m32: Vec<f32> = m.iter().map(|x| *x as f32).collect(); let v32: Vec<f32> = ve.iter().map(|x| *x as f32).collect();
            clean_map(&mut m32, &v32, nx, hi, lo); o.extend(m32.iter().map(|x| *x as f64));
        } else { let mut mm = m; clean_map(&mut mm, &ve, nx, hi, lo); o.extend(mm); }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
