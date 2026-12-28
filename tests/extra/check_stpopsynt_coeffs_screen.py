"""Replay of pyFIT3D StPopSynt.output_coeffs_MC_to_screen (src/stpopsynt.rs) against the pinned method.

Inputs:
- the ages, metallicities and mass-to-light of the three real pyFIT3D SSP libraries (SSPModels from the
  reference checkout);
- Monte-Carlo coefficient sets: sparse Dirichlet draws, NaN entries, values around the 1e-5 cut, arrays shorter
  than n_models (IndexError -> 0) and None (TypeError -> 0);
- NaN/negative rms values and AV, with verbose 0, 1, 2 and True.

The printed text must be identical."""
import os
import contextlib, io, sys, types
import numpy as np
from check_wls import native_driver
LIBS = [os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/gsd01_156.fits",
        os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/gsd01_3.fits",
        os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/miles_3_solar.fits"]

DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::stpopsynt::*;
fn main(){ let mut b=Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(); let mut o=0usize;
 let mut take = |n: usize| { let s = v[o..o+n].to_vec(); o += n; s };
 let mut out = String::new();
 loop { let h = take(1); if h[0] < 0.0 { break; }
  let n = h[0] as usize; let ages = take(n); let mets = take(n); let ml = take(n);
  let nc = take(1)[0]; let cmc = if nc < 0.0 { None } else { Some(take(nc as usize)) };
  let cn = take(n); let mcn = take(n); let rms = take(n); let cin = take(n); let cinr = take(n);
  let tail = take(2); let verbose = if tail[1] < 0.0 { Verbose::True } else { Verbose::Int(tail[1] as i64) };
  let view = CoeffsMcView { n_models: n, age_models: &ages, metallicity_models: &mets, mass_to_light: &ml, coeffs_ssp_mc: cmc.as_deref(),
    coeffs_norm: &cn, min_coeffs_norm: &mcn, coeffs_ssp_mc_rms: &rms, coeffs_input_mc: &cin, coeffs_input_mc_rms: &cinr,
    best_av: tail[0], verbose };
  out += &output_coeffs_mc_to_screen_text(&view); out.push('\0'); }
 std::io::stdout().write_all(out.as_bytes()).unwrap(); }
"""


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.modelling.stellar import SSPModels, StPopSynt
    rng = np.random.default_rng(3443)
    stream, want = [], []
    for lib in LIBS:
        m = SSPModels(lib)
        n = m.n_models
        for case in range(8):
            c = rng.dirichlet(np.full(n, 0.3))
            c[rng.random(n) < 0.4] = 0.0
            if case == 1: c[rng.integers(0, n, 3)] = np.nan
            if case == 2: c[: n // 2] = rng.choice([9.9e-6, 1e-5, 1.00001e-5, -0.2], n // 2)
            cmc = None if case == 3 else (c[: n - 2] if case == 4 and n > 3 else c)
            cn = c / np.nansum(c) if np.nansum(c) else c
            mcn = cn * rng.uniform(0.5, 1, n); rms = rng.uniform(0, 0.05, n); cin = rng.uniform(0, 1, n); cinr = rng.uniform(0, 0.1, n)
            if case == 5: rms[::4] = np.nan; cin[1::5] = -0.0
            av = [0.37, -0.05, np.nan, 1.23456, 0.0, 12.5, 0.999, 0.004][case]
            verbose = [1, 0, True, 2, 1, True, 1, 2][case]
            ssp = types.SimpleNamespace(n_models=n, age_models=m.age_models, metallicity_models=m.metallicity_models, mass_to_light=m.mass_to_light)
            ns = types.SimpleNamespace(ssp=ssp, coeffs_ssp_MC=cmc, coeffs_norm=cn, min_coeffs_norm=mcn, coeffs_ssp_MC_rms=rms,
                                       coeffs_input_MC=cin, coeffs_input_MC_rms=cinr, best_AV=av, verbose=verbose)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                StPopSynt.output_coeffs_MC_to_screen(ns)
            want.append(buf.getvalue())
            stream += [n, *np.asarray(m.age_models, float), *np.asarray(m.metallicity_models, float), *np.asarray(m.mass_to_light, float)]
            stream += [-1.0] if cmc is None else [len(cmc), *cmc]
            stream += [*cn, *mcn, *rms, *cin, *cinr, av, -1.0 if verbose is True else float(verbose)]
    stream.append(-1.0)
    with native_driver(None, DRIVER) as run:
        got = run(np.array(stream, "<f8").tobytes()).decode().split("\0")[:-1]
    assert len(got) == len(want), (len(got), len(want))
    for i, (a, b) in enumerate(zip(want, got)):
        if a != b:
            al, bl = a.splitlines(), b.splitlines()
            k = next((j for j in range(min(len(al), len(bl))) if al[j] != bl[j]), None)
            print("MISMATCH", i, len(al), len(bl), "\n py:", al[k] if k is not None else al[-3:], "\n rs:", bl[k] if k is not None else bl[-3:]); sys.exit(1)
    rows = sum(s.count("\n") for s in want)
    print(f"StPopSynt.output_coeffs_MC_to_screen: {len(want)} calls on 3 real pyFIT3D SSP libraries, {rows} printed lines identical")


if __name__ == "__main__":
    main()
