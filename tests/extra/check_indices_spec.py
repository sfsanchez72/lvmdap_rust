"""Replay of Claude's port of pyFIT3D tools.indices_spec and get_index (plot=0).

The inputs are real LVM SFrame spectra (FLUX rows, errors 1/sqrt(IVAR), with the wavelength grid). Cases:
- get_index on 6 fibres with mixed redshifts and a segmentation map (labels 0..6, NaN-free), and without one;
- indices_spec on an all-zero spectrum (unit-flux replacement), a spectrum with NaN pixels, and a grid cropped
  at 4000 A, where negative band indices wrap as in NumPy;
- a grid too short for the red bands (IndexError).
np.random.seed(...) and LegacyRandomState::new(...) start from the same state. The EW arrays, means, stds,
SN, e_SN, the cube and one extra RNG draw after each call are compared exactly."""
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
    f = list(map(str, frames(root)))[1]
    with fits.open(f) as hd:
        flux = np.asarray(hd["FLUX"].data, float); iv = np.asarray(hd["IVAR"].data, float); err = np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1)), np.nan)
        wave = np.asarray(hd["WAVE"].data, float) if "WAVE" in hd else hd["FLUX"].header["CRVAL1"] + hd["FLUX"].header["CDELT1"] * np.arange(flux.shape[1])
    good = np.flatnonzero(np.isfinite(flux).all(axis=1) & (np.nanmedian(flux, axis=1) > 0))[:6]
    F, E = flux[good], np.nan_to_num(err[good], nan=1.0)
    z = np.array([0.0, 0.001, 0.0035, -0.0005, 0.01, 0.002])
    seg = np.array([[0, 1, 2, 3], [4, 5, 6, 0], [6, 6, 1, 2]], float)
    stream, want, n_sim = [len(wave), *wave], [], 7
    cases = []
    # get_index with and without seg
    for s, sg in ((11, seg), (12, None)):
        np.random.seed(s)
        out = tools.get_index(wave, F, E, z, n_sim, seg__yx=sg)
        ind, cube = (out if sg is not None else (out, None))
        w = []
        for name in tools.__indices__: w += list(ind[name]["EW"]) + list(ind[name]["sigma_EW"])
        w += list(ind["SN"]) + list(ind["e_SN"])
        if cube is not None: w += list(cube.ravel())
        w += [np.random.normal()]
        want += w
        stream += [0, s, F.shape[0], *F.ravel(), *E.ravel(), *z, n_sim, float(sg is not None)] + ([*sg.shape, *sg.ravel()] if sg is not None else [])
        cases.append("get_index" + ("+seg" if sg is not None else ""))
    # indices_spec variants
    nanflux = F[2].copy(); nanflux[[100, 2000, 2001]] = np.nan
    crop = wave >= 4000.0
    for s, wv, fl, rs, zz, label in ((21, wave, np.zeros_like(wave), E[0], 0.0, "zero"), (22, wave, nanflux, E[2], 0.003, "nan"),
                                    (23, wave[crop], F[1][crop], E[1][crop], 0.0, "crop4000"), (24, wave[:3000], F[0][:3000], E[0][:3000], 0.0, "short")):
        np.random.seed(s)
        try:
            ew, med, std = tools.indices_spec(wv, fl, rs, zz, n_sim)
            want += [1, *ew.ravel(), med, std, np.random.normal()]
        except Exception as e:
            want += [2] + text(f"{type(e).__name__}: {e}")
        stream += [1, s, len(wv), *wv, *fl, *rs, zz, n_sim]
        cases.append(label)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    same = got.size == want.size and np.array_equal(got, want, equal_nan=True) and np.array_equal(np.signbit(got), np.signbit(want))
    if not same:
        k = np.flatnonzero(~((got[: min(got.size, want.size)] == want[: min(got.size, want.size)]) | (np.isnan(got[: min(got.size, want.size)]) & np.isnan(want[: min(got.size, want.size)]))))
        print("mismatch", got.size, want.size, k[:5], got[k[:3]] if k.size else "", want[k[:3]] if k.size else ""); sys.exit(1)
    print(f"tools: indices_spec/get_index on real SFrame spectra ({', '.join(cases)}): {want.size} values bit-identical incl. RNG state")


DRIVER = r"""
use lvmdap_rs::fit3d_indices::*; use lvmdap_rs::rng::LegacyRandomState; use std::io::{Read, Write};
fn text(o: &mut Vec<f64>, s: &str) { let b = s.as_bytes(); o.push(b.len() as f64); o.extend(b.iter().map(|&x| x as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let take = |n: usize, i: &mut usize| { let s = v[*i..*i + n].to_vec(); *i += n; s };
    let nw = take(1, &mut i)[0] as usize; let wave = take(nw, &mut i);
    let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let kind = take(1, &mut i)[0]; let seed = take(1, &mut i)[0] as u32;
        let mut rng = LegacyRandomState::new(seed);
        if kind == 0.0 {
            let ns = take(1, &mut i)[0] as usize; let f = take(ns * nw, &mut i); let e = take(ns * nw, &mut i); let z = take(ns, &mut i);
            let n_sim = take(1, &mut i)[0] as usize; let has = take(1, &mut i)[0] != 0.0;
            let seg = if has { let d = take(2, &mut i); let (ny, nx) = (d[0] as usize, d[1] as usize); Some((take(ny * nx, &mut i), ny, nx)) } else { None };
            let r = get_index(&wave, &f, &e, nw, &z, n_sim, seg.as_ref().map(|(s, ny, nx)| (s.as_slice(), *ny, *nx)), &mut rng).unwrap();
            for k in 0..INDEX_NAMES.len() { o.extend(&r.ew[k]); o.extend(&r.sigma_ew[k]); }
            o.extend(&r.sn); o.extend(&r.e_sn);
            if let Some(c) = &r.cube { o.extend(c); }
            o.push(rng.gauss());
        } else {
            let n = take(1, &mut i)[0] as usize; let wv = take(n, &mut i); let fl = take(n, &mut i); let rs = take(n, &mut i);
            let z = take(1, &mut i)[0]; let n_sim = take(1, &mut i)[0] as usize;
            match indices_spec(&wv, &fl, &rs, z, n_sim, &mut rng) {
                Ok((ew, med, std)) => { o.push(1.0); o.extend(ew); o.push(med); o.push(std); o.push(rng.gauss()); }
                Err(e) => { o.push(2.0); text(&mut o, &e); }
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
