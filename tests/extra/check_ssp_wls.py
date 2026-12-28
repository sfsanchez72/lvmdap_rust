"""Replay stellar._fit_WLS_invmat / _fit_WLS_invmat_default / _fit_WLS_invmat_alternative.

Real LVM spectra (example frame, both fibers, errors from its error frame) in several windows are
fitted with the shipped RSP templates (rsp-4, rsp-36) interpolated onto the observed grid, plus
degenerate bases (duplicated, sign-flipped and all-negative templates, a single template) that force
the negative-coefficient loops, the empty-selection path and the reference's never-incremented
`ic` in the alternative. Coefficients, chi_sq and models must be bit-identical.
"""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver, reference
from check_lm_fit import namespace

DRIVER = r"""
use lvmdap_rs::ssp::*; use std::io::Read;
fn main(){let mut b=Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
let v:Vec<f64>=b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
let mut out:Vec<u8>=Vec::new(); let mut p=0;
while p<v.len(){ let (kind,m,n)=(v[p] as i64, v[p+1] as usize, v[p+2] as usize); p+=3;
 let flux=&v[p..p+n]; p+=n; let ef=&v[p..p+n]; p+=n;
 let models:Vec<Vec<f64>>=(0..m).map(|i| v[p+i*n..p+(i+1)*n].to_vec()).collect(); p+=m*n;
 let r= if kind==0 {fit_wls_invmat_default(flux,ef,&models)} else {fit_wls_invmat_alternative(flux,ef,&models)};
 let (c,chi,model)=r.unwrap();
 for x in c.iter().chain([chi].iter()).chain(model.iter()) {out.extend_from_slice(&x.to_ne_bytes());}}
use std::io::Write; std::io::stdout().write_all(&out).unwrap();}
"""


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"WLS_invmat", "calc_chi_sq"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/stellar.py", {"_fit_WLS_invmat", "_fit_WLS_invmat_default",
                                                           "_fit_WLS_invmat_alternative"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    f = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    e = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(f.shape[1])
    bases = []
    for name in ("rsp-4.fits", "rsp-36.fits"):
        with fits.open(Path(ref) / "_rsp" / name) as h:
            t, hd = np.asarray(h[0].data, float), h[0].header
        tw = hd["CRVAL1"] + hd["CDELT1"] * (np.arange(t.shape[1]) + 1 - hd.get("CRPIX1", 1))
        bases.append((tw, t))
    inputs, want, n = [], [], 0
    gen = np.random.default_rng(9)
    for fib in (0, 1):
        for a, b in ((3800, 4400), (4700, 5400), (6000, 7000), (3650, 9600)):
            m = (wl > a) & (wl < b) & np.isfinite(f[fib]) & np.isfinite(e[fib]) & (e[fib] > 0)
            flux, ef = f[fib, m], e[fib, m]
            for tw, t in bases:
                M = np.array([np.interp(wl[m], tw, row) for row in t])
                M = M / np.median(M, axis=1)[:, None] * np.median(flux)
                variants = [M, np.vstack([M, M[:1]]), np.vstack([M, -M[-1:]]), -M[:2], M[:1],
                            np.vstack([M, M[0] - M[-1], gen.normal(size=M.shape[1]) * np.std(flux)])]
                for V in variants:
                    for kind, fn in ((0, "_fit_WLS_invmat"), (1, "_fit_WLS_invmat_alternative")):
                        with np.errstate(all="ignore"):
                            c, chi, model = g[fn](flux, ef, V)
                        want.append(np.r_[np.asarray(c, float), chi, model])
                        inputs.append(np.r_[kind, V.shape[0], flux.size, flux, ef, V.ravel()])
                        n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.concatenate(inputs).astype(float).tobytes()), dtype=float)
    want = np.concatenate(want)
    assert got.size == want.size, (got.size, want.size)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))
    assert not bad.any(), (np.flatnonzero(bad)[:5], got[bad][:5], want[bad][:5])
    print(f"_fit_WLS_invmat default/alternative: {n} fits on real spectra x RSP templates ({want.size} values) bit-identical")


if __name__ == "__main__":
    main()
