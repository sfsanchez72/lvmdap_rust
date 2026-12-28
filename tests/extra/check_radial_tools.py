"""Replay of Claude's port of pyFIT3D tools.radial_profile, radial_sum_cube_e and get_slice.

Real LVM SFrame data is reshaped into cubes: FLUX rows become (nw, ny, nx) spaxels, errors are 1/sqrt(IVAR)
and masks come from MASK.
- radial_profile: 2-D maps and 3-D cubes; all five modes; increasing and decreasing bins; partial masks;
  pa/ba/rad_scale variants; the invalid-mode and non-monotonic-bins errors.
- radial_sum_cube_e: nw 400 and nw 60 (the 60 case uses Python's negative slice start); with and without
  mask and error; several centres and delta_R. The cube Python mutates in place is compared too.
- get_slice: the NumPy-2 AttributeError text.
All values are compared bit for bit (NaN positions included)."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools
    from check_wls import native_driver
    from check_batch8_audit import frames
    f = list(map(str, frames(root)))[0]
    with fits.open(f) as hd:
        flux = np.asarray(hd["FLUX"].data, float); iv = np.asarray(hd["IVAR"].data, float); msk = np.asarray(hd["MASK"].data)
    err = np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1)), np.nan)
    ny, nx = 5, 6
    def cube(arr, w0, nw): return np.ascontiguousarray(arr[:ny * nx, w0:w0 + nw].T.reshape(nw, ny, nx))
    stream, want, labels = [], [], []
    gen = np.random.default_rng(195)
    # radial_profile
    mapA = cube(flux, 3000, 1)[0]; cubeB = cube(flux, 5000, 7)
    pmask = gen.random((ny, nx)) < 0.75
    rp_cases = [(mapA, np.array([0, 1, 2, 3.5, 6]), 2.3, 1.7, 0, 1, 1, None, "mean"), (mapA, np.array([6, 3.5, 2, 1, 0.0]), 2.3, 1.7, 0.4, 0.6, 1.5, pmask, "median"),
                (cubeB, np.array([0, 0.5, 1.5, 2.5, 4, 8]), 3.0, 2.0, 1.1, 0.8, 1, pmask, "sum"), (cubeB, np.array([0, 2, 4, 6.0]), 0.0, 0.0, 0, 1, 2, None, "var"),
                (cubeB, np.array([0, 1, 2, 3, 4, 5.0]), 4.5, 3.2, 2.0, 0.5, 1, None, "std"), (mapA, np.array([0, 1, 2.0]), 1, 1, 0, 1, 1, None, "mode?"),
                (mapA, np.array([0, 2, 1.0]), 1, 1, 0, 1, 1, None, "mean")]
    for prop, bins, x0, y0, pa, ba, rs, m, mode in rp_cases:
        try:
            pr, npts = tools.radial_profile(prop, bins, x0, y0, pa=pa, ba=ba, rad_scale=rs, mask=m, mode=mode, return_npts=True)
            want += [1, *np.ravel(pr), *npts]
        except Exception as e:
            want += [2] + text(f"{type(e).__name__}: {e}")
        nl = 1 if prop.ndim == 2 else prop.shape[0]
        stream += [0, nl, len(bins), *bins, x0, y0, pa, ba, rs, float(m is not None)] + (list(m.ravel().astype(float)) if m is not None else []) + text(mode) + list(np.ravel(prop))
        labels.append(f"rp:{mode}")
    # radial_sum_cube_e
    for nw, w0, dR, x0, y0, use_m, use_e in ((400, 2000, 1.0, 2.5, 2.0, True, True), (60, 6000, 0.7, 0, 0, False, True), (400, 9000, 2.0, 5, 4, True, False), (60, 100, 1.5, 3.3, 1.2, False, False)):
        c = cube(flux, w0, nw).copy(); mm = (cube(msk.astype(float), w0, nw) > 0).astype(float); ee = cube(err, w0, nw)
        c0 = c.copy()
        o, eo, mo = tools.radial_sum_cube_e(c, dR, x0, y0, input_mask=mm if use_m else None, input_error=ee if use_e else None)
        want += [1, o.shape[0], *o.ravel(), *eo.ravel(), *mo.ravel(), *c.ravel()]
        stream += [1, nw, dR, x0, y0, float(use_m), float(use_e), *c0.ravel()] + (list(mm.ravel()) if use_m else []) + (list(ee.ravel()) if use_e else [])
        labels.append(f"rsum:nw{nw}")
    try:
        tools.get_slice(np.zeros((3, 2, 2)), np.arange(3.0), "p", "/nonexistent.conf")
    except Exception as e:
        want += [2] + text(f"{type(e).__name__}: {e}")
    stream += [2]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    n = min(got.size, want.size)
    bad = np.flatnonzero(~((got[:n] == want[:n]) | (np.isnan(got[:n]) & np.isnan(want[:n]))) | (np.signbit(got[:n]) != np.signbit(want[:n])))
    if got.size != want.size or bad.size:
        print("mismatch", got.size, want.size, bad[:5], got[bad[:3]], want[bad[:3]]); sys.exit(1)
    print(f"tools: radial_profile/radial_sum_cube_e/get_slice on real SFrame cubes ({', '.join(labels)}, get_slice): {want.size} values bit-identical")


DRIVER = r"""
use lvmdap_rs::fit3d_radial::*; use std::io::{Read, Write};
fn text(o: &mut Vec<f64>, s: &str) { let b = s.as_bytes(); o.push(b.len() as f64); o.extend(b.iter().map(|&x| x as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (ny, nx) = (5usize, 6usize);
    let mut i = 0;
    let take = |n: usize, i: &mut usize| { let s = v[*i..*i + n].to_vec(); *i += n; s };
    let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let kind = take(1, &mut i)[0];
        if kind == 0.0 {
            let nl = take(1, &mut i)[0] as usize; let nb = take(1, &mut i)[0] as usize; let bins = take(nb, &mut i);
            let p = take(6, &mut i); let hm = p[5] != 0.0;
            let m: Option<Vec<bool>> = if hm { Some(take(ny * nx, &mut i).iter().map(|&x| x != 0.0).collect()) } else { None };
            let k = take(1, &mut i)[0] as usize; let mode = String::from_utf8(take(k, &mut i).iter().map(|&x| x as u8).collect()).unwrap();
            let prop = take(nl * ny * nx, &mut i);
            match radial_profile(&prop, nl, ny, nx, &bins, p[0], p[1], p[2], p[3], p[4], m.as_deref(), &mode) {
                Ok((pr, npts)) => { o.push(1.0); o.extend(pr); o.extend(npts); }
                Err(e) => { o.push(2.0); text(&mut o, &e); }
            }
        } else if kind == 1.0 {
            let p = take(6, &mut i); let nw = p[0] as usize;
            let mut c = take(nw * ny * nx, &mut i);
            let m = if p[4] != 0.0 { Some(take(nw * ny * nx, &mut i)) } else { None };
            let e = if p[5] != 0.0 { Some(take(nw * ny * nx, &mut i)) } else { None };
            let (out, eo, mo) = radial_sum_cube_e(&mut c, nw, ny, nx, p[1], p[2], p[3], m.as_deref(), e.as_deref()).unwrap();
            o.push(1.0); o.push((out.len() / nw) as f64); o.extend(out); o.extend(eo); o.extend(mo); o.extend(c);
        } else {
            o.push(2.0); text(&mut o, &get_slice().unwrap_err());
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
