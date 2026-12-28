"""Replay lvmdap.modelling.ingredients.StellarModels on the production DESI RSP libraries.

desi-d48ts-obs-cl-4 and -36 (float32 primary image + float32 BINTABLE parameters): wavelength
grid, parameter columns, 1/FNORM in float32, moments_from_coeffs (random, NaN/inf, single
nonzero, all-zero), get_model_from_coeffs on the LVM grid (sigma 0/40/120 km/s, z 0/0.0035/0.02,
AV 0/0.4/1.3, sigma_inst None/1.0/2.6, CCM and CAL, one/several/all positive coefficients) and
to_observed with coeffs=None and all-nonpositive coeffs (reference IndexError). Bit-identical.
"""
import json
import os
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.interpolate import interp1d

from check_wls import native_driver, reference

LIBS = ["/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits", "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"]

DRIVER = r"""
use lvmdap_rs::ssp::*; use std::io::Read; use std::path::Path;
fn main(){let mut b=Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
let v:Vec<f64>=b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
let libs:Vec<String>=serde_paths(); let mut out:Vec<f64>=Vec::new(); let mut p=0;
let mut models:Vec<StellarModels>=libs.iter().map(|l| StellarModels::new(Path::new(l)).unwrap()).collect();
for m in &models { out.extend(m.wavelength.iter()); for c in [&m.teff_models,&m.logg_models,&m.meta_models,&m.alph_models,&m.mass_to_light] {out.extend(c.iter());} }
while p<v.len(){ let kind=v[p] as i64; let li=v[p+1] as usize; p+=2; let m=&mut models[li];
 let nc=v[p] as usize; p+=1; let c=v[p..p+nc].to_vec(); p+=nc;
 match kind {
  0=>{ match m.moments_from_coeffs(&c) {None=>out.push(1.0), Some(x)=>{out.push(0.0); out.extend(x);}} }
  1=>{ let nw=v[p] as usize; p+=1; let w=v[p..p+nw].to_vec(); p+=nw; let (s,z,av,hi,si,law)=(v[p],v[p+1],v[p+2],v[p+3],v[p+4],v[p+5]); p+=6;
       let r=m.get_model_from_coeffs(&c,&w,s,z,av, if hi!=0.0 {Some(si)} else {None}, None, Some(if law==0.0 {"CCM"} else {"CAL"}));
       match r {Err(ModelsError::Index)=>out.push(2.0), Err(e)=>panic!("{e:?}"), Ok((model,mom))=>{out.push(0.0); out.extend(model);
         match mom {None=>out.push(1.0), Some(x)=>{out.push(0.0); out.extend(x);}} out.extend(m.msk_wavelength_obsframe.iter()); out.push(m.msk_wavelength_obsframe.len() as f64);}} }
  2=>{ let nw=v[p] as usize; p+=1; let w=v[p..p+nw].to_vec(); p+=nw; let (s,z)=(v[p],v[p+1]); p+=2;
       m.to_observed(&w,Some(1.0),s,z,None).unwrap(); for r in &m.flux_models_obsframe {out.extend(r.iter());} }
  3=>{ let (z,av)=(v[p],v[p+1]); p+=2; let rest:Vec<f64>=m.wavelength.iter().map(|w| w/(1.0+z)).collect();
       out.extend(m.apply_dust_to_flux_models(&rest,av,Some(3.1),Some("CCM")).unwrap()); }
  _=>panic!()}}
std::fs::write(std::env::var("OUT_BIN").unwrap(), out.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}
fn serde_paths()->Vec<String>{ std::env::var("LIBS").unwrap().split('|').map(String::from).collect() }
"""


def main():
    ref = sys.argv[1]
    g = {"np": np, "copy": deepcopy, "interp1d": interp1d, "__c__": 299792.458, "__shift_convolve_lnwl_frac__": 5,
         "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5, "sys": sys, "fits": fits}
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"convolve_sigma", "shift_convolve"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/dust.py", {"Cardelli_extlaw", "Calzetti_extlaw", "calc_extlaw", "spec_apply_dust"}, g)
    reference(ref, "lvmdap/modelling/ingredients.py", {"StellarModels"}, g)
    SM = g["StellarModels"]
    models = [SM(l) for l in LIBS]
    want = []
    for m in models:
        want += list(m.wavelength) + [float(x) for x in np.r_[m.teff_models, m.logg_models, m.meta_models, m.alph_models, m.mass_to_light]]
    wl = 3600.0 + 0.5 * np.arange(12401)
    gen = np.random.default_rng(21)
    inp = []
    for li, m in enumerate(models):
        k = m.n_models
        cs = [gen.uniform(0, 1, k), np.r_[gen.uniform(0, 1, k - 1), np.nan], np.where(np.arange(k) == k // 2, 0.7, 0.0),
              np.zeros(k), np.r_[np.inf, gen.normal(size=k - 1)], -np.abs(gen.uniform(0.1, 1, k))]
        for c in cs:
            r = m.moments_from_coeffs(c)
            want += [1.0] if r[0] == 0 and isinstance(r[0], int) else [0.0, *map(float, r)]
            inp += [0, li, k, *c]
        for c in cs[:3] + [cs[5]]:
            for s, z, av, inst, law in ((0.0, 0.0, 0.0, None, "CCM"), (40.0, 0.0035, 0.4, 1.0, "CCM"), (120.0, 0.02, 1.3, 2.6, "CAL")):
                sel = slice(200, 12200, 3 if li else 1)
                w = wl[sel]
                try:
                    with np.errstate(all="ignore"):
                        model, mom = m.get_model_from_coeffs(c, w, sigma=s, redshift=z, AV=av, sigma_inst=inst, extlaw=law, return_tZ=True)
                    want += [0.0, *model]
                    want += [1.0] if isinstance(mom[0], int) else [0.0, *map(float, mom)]
                    want += list(m._msk_wavelength_obsframe) + [len(m._msk_wavelength_obsframe)]
                except IndexError:
                    want.append(2.0)
                inp += [1, li, k, *c, w.size, *w, s, z, av, 0.0 if inst is None else 1.0, 0.0 if inst is None else inst, 0.0 if law == "CCM" else 1.0]
        w = wl[1000:4000:2]
        m.to_observed(w, sigma_inst=1.0, sigma=55.0, redshift=0.001)
        want += list(np.asarray(m.flux_models_obsframe).ravel())
        inp += [2, li, 0, w.size, *w, 55.0, 0.001]
        m.apply_dust_to_flux_models(m.wavelength / (1 + 0.004), 0.9)
        want += list(np.asarray(m.flux_models_dust, float).ravel())
        inp += [3, li, 0, 0.004, 0.9]
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["OUT_BIN"] = os.path.join(tmp, "o"); os.environ["LIBS"] = "|".join(LIBS)
        with native_driver(None, DRIVER) as run:
            run(np.asarray(inp, float).tobytes())
        got = np.frombuffer(Path(tmp, "o").read_bytes(), dtype=float)
    want = np.asarray(want, float)
    assert got.size == want.size, (got.size, want.size)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))
    assert not bad.any(), (np.flatnonzero(bad)[:5], got[bad][:5], want[bad][:5])
    print(f"StellarModels: DESI obs-cl-4/36, {want.size} values (grids, parameters, moments, models, masks, obs-frame "
          f"templates, IndexError) bit-identical")


if __name__ == "__main__":
    main()
