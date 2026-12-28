"""Replay pyFIT3D stats.round_up_to_odd/smooth_ratio/convolve_sigma/shift_convolve and dust.py.

Inputs: the shipped RSP templates (rsp-4, rsp-36) shifted and convolved onto the LVM wavelength grid
(redshifts 0/0.001/0.012, sigma 0/35/150 km/s, sigma_inst None/0.4/1.2/2.6 A, plus the Angstrom
branch), rows of the real LVM example frame for convolve_sigma (kernels 7..161 wide: the
small_correlate and BLAS ddot paths, sigma 0 NaN kernels) and smooth_ratio (NaN/inf/-0.0 entries,
in-place replacement), np.convolve/interp1d kernels directly, and all extinction laws over
900-40000 A including every region boundary and NaN. Values, error classes and stdout identical.
"""
import contextlib
import io
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.interpolate import interp1d

from check_wls import native_driver, reference

DRIVER = r"""
use lvmdap_rs::pyfit3d_stats::*; use std::io::{Read, Write};
struct R<'a>{v:&'a [f64], p:usize}
impl<'a> R<'a>{ fn s(&mut self)->f64{self.p+=1; self.v[self.p-1]} fn a(&mut self)->&'a [f64]{let n=self.s() as usize; self.p+=n; &self.v[self.p-n..self.p]} }
fn tag(e:&str)->f64{ if e.starts_with("ValueError"){1.0} else if e.starts_with("OverflowError"){2.0} else {3.0} }
fn main(){let mut b=Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
let v:Vec<f64>=b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
let mut r=R{v:&v,p:0}; let mut out:Vec<f64>=Vec::new();
let mut emit=|o:&mut Vec<f64>, res:Result<Vec<f64>,String>| match res {Ok(x)=>{o.push(0.0); o.extend(x);} Err(e)=>o.push(tag(&e))};
while r.p<v.len(){ let k=r.s() as i64; match k {
 1=>{let a=r.a(); let w=r.a(); emit(&mut out, np_convolve_same(a,w));}
 2=>{let x=r.a(); let y=r.a(); let n=r.a(); emit(&mut out, interp1d_linear_extrapolate(x,y,n));}
 3=>{let f=r.a(); let s=r.s(); let bx=r.s() as i64; emit(&mut out, convolve_sigma(f,s,bx));}
 4=>{let o=r.a(); let wi=r.a(); let fi=r.a(); let z=r.s(); let s=r.s(); let h=r.s(); let i=r.s();
     emit(&mut out, shift_convolve(o,wi,fi,z,s, if h!=0.0 {Some(i)} else {None}));}
 5=>{let mut f=r.a().to_vec(); let s=r.s(); let h=r.s(); let kf=r.s();
     let res=smooth_ratio(&mut f,s, if h!=0.0 {Some(kf)} else {None}); emit(&mut out, res.map(|mut x| {x.extend(f.iter()); x}));}
 6=>{let l=r.a(); let rv=r.s(); emit(&mut out, Ok(cardelli_extlaw(l,rv)));}
 7=>{let l=r.a(); let mu=r.s(); let (a,b)=charlot_extlaw(l,mu); emit(&mut out, Ok(a.into_iter().chain(b).collect()));}
 8=>{let l=r.a(); let rv=r.s(); emit(&mut out, Ok(calzetti_extlaw(l,rv)));}
 9=>{let w=r.a(); let f=r.a(); let av=r.s(); let rv=r.s(); let law=r.s();
     let law= match law as i64 {0=>Some("CCM"),1=>Some("CAL"),2=>None,_=>Some("XYZ")}; emit(&mut out, spec_apply_dust(w,f,av,Some(rv),law));}
 10=>{let x=r.s(); emit(&mut out, round_up_to_odd(x).map(|n| vec![n as f64]));}
 _=>panic!("kind")}}
std::fs::write(std::env::var("OUT_BIN").unwrap(), out.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}
"""


def main():
    ref = sys.argv[1]
    g = {"np": np, "copy": deepcopy, "interp1d": interp1d, "__c__": 299792.458, "__shift_convolve_lnwl_frac__": 5,
         "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5, "sys": sys}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_filter", "smooth_ratio",
                                                      "convolve_sigma", "shift_convolve"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/dust.py", {"Cardelli_extlaw", "Charlot_extlaw", "Calzetti_extlaw",
                                                        "calc_extlaw", "spec_apply_dust"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    f = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(f.shape[1])
    temps = []
    for name in ("rsp-4.fits", "rsp-36.fits"):
        with fits.open(Path(ref) / "_rsp" / name) as h:
            t, hd = np.asarray(h[0].data, float), h[0].header
        temps.append((hd["CRVAL1"] + hd["CDELT1"] * (np.arange(t.shape[1]) + 1 - hd.get("CRPIX1", 1)), t))
    gen = np.random.default_rng(12)
    inp, want, out = [], [], io.StringIO()
    A = lambda x: [np.asarray(x).size, *np.asarray(x, float).ravel()]

    def run(kind, args, fn):
        inp.extend([kind, *args])
        try:
            with contextlib.redirect_stdout(out), np.errstate(all="ignore"):
                res = fn()
            want.extend([0.0, *np.asarray(res, float).ravel()])
        except ValueError:
            want.append(1.0)
        except OverflowError:
            want.append(2.0)

    for n in (3.2, 2.0, -2.0, -0.5, 0.0, 7.0, 7.0001, 1e6 + 0.5, float("nan"), float("inf")):
        run(10, [n], lambda n=n: [g["round_up_to_odd"](n)])
    for na, nv in ((50, 1), (50, 3), (50, 11), (50, 12), (300, 15), (300, 16), (300, 17), (300, 33), (5, 9), (1000, 161)):
        a, v = gen.normal(size=na), gen.normal(size=nv)
        run(1, [*A(a), *A(v)], lambda a=a, v=v: np.convolve(a, v, mode="same"))
    x = np.sort(gen.uniform(0, 10, 40)); y = gen.normal(size=40); xn = np.r_[gen.uniform(-3, 13, 60), x[:5], np.nan]
    run(2, [*A(x), *A(y), *A(xn)], lambda: interp1d(x, y, assume_sorted=True, kind="linear", bounds_error=False, fill_value="extrapolate")(xn))
    for fib in (0, 1):
        row = f[fib, 2000:3200]
        for s, bx in ((0.3, 3), (1.0, 4), (2.5, 7), (2.5, 8), (7.0, 21), (12.0, 80), (0.0, 3), (1.5, 0)):
            run(3, [*A(row), s, bx], lambda row=row, s=s, bx=bx: g["convolve_sigma"](row, s, bx))
    for tw, t in temps:
        for i in (0, t.shape[0] // 2, t.shape[0] - 1):
            for z, s, inst in ((0.0, 0.0, 1.2), (0.001, 35.0, 0.4), (0.012, 150.0, 2.6), (0.001, 35.0, None),
                               (0.0, 0.0, None), (0.003, 80.0, 1.2)):
                obs = wl[(wl > 3700) & (wl < 9500)]
                run(4, [*A(obs), *A(tw), *A(t[i]), z, s, 0.0 if inst is None else 1.0, 0.0 if inst is None else inst],
                    lambda obs=obs, tw=tw, ti=t[i], z=z, s=s, inst=inst: g["shift_convolve"](obs, tw, ti, z, s, sigma_inst=inst))
    for fib in (0, 1):
        ratio = f[fib, 1000:2500] / np.median(f[fib, 1000:2500])
        ratio[[5, 17, 400]] = [np.nan, np.inf, -0.0]
        ratio[600:603] = -0.0
        for s, kf in ((0.5, None), (2.0, None), (5.0, 3.0), (1.0, 0.5)):
            r0 = ratio.copy()
            def sm(r0=r0, s=s, kf=kf):
                res = g["smooth_ratio"](r0, s, kernel_size_factor=kf)
                return np.r_[res, r0]
            run(5, [*A(ratio), s, 0.0 if kf is None else 1.0, 0.0 if kf is None else kf], sm)
    lam = np.r_[np.geomspace(900, 40000, 3000), 10000 / np.array([10, 8, 5.9, 3.3, 1.1, 0.3]), np.nan, 1200, 6300, 22000]
    for rv in (3.1, 4.05, 2.0):
        run(6, [*A(lam), rv], lambda rv=rv: g["Cardelli_extlaw"](lam, rv))
        run(8, [*A(lam), rv], lambda rv=rv: g["Calzetti_extlaw"](lam, rv))
        run(8, [*A(lam[(lam > 1300) & (lam < 20000)]), rv], lambda rv=rv: g["Calzetti_extlaw"](lam[(lam > 1300) & (lam < 20000)], rv))
    run(7, [*A(lam), 0.3], lambda: np.r_[g["Charlot_extlaw"](lam, 0.3)])
    tw, t = temps[1]
    for av, rv, law, lab in ((0.0, 3.1, 0, "CCM"), (0.8, 3.1, 0, "CCM"), (1.7, 4.05, 1, "CAL"), (0.3, 3.1, 2, None), (0.3, 3.1, 3, "XYZ")):
        for flux in (t[3], t[:5]):
            run(9, [*A(tw), *A(flux), av, rv, law], lambda flux=flux, av=av, rv=rv, lab=lab: g["spec_apply_dust"](tw, flux, av, R_V=rv, extlaw=lab))
    import os, tempfile
    with tempfile.TemporaryDirectory() as tmp:
      os.environ["OUT_BIN"] = os.path.join(tmp, "o")
      with native_driver(None, DRIVER) as runner:
        sout = runner(np.asarray(inp, float).tobytes()).decode()
      got = np.frombuffer(Path(tmp, "o").read_bytes(), dtype=float)
    want = np.asarray(want, float)
    assert got.size == want.size, (got.size, want.size)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))
    assert not bad.any(), (np.flatnonzero(bad)[:5], got[bad][:5], want[bad][:5])
    assert sout == out.getvalue(), (sout, out.getvalue())
    print(f"pyFIT3D stats/dust: {want.size} values incl. shift_convolve on {len(temps)} RSP sets, error classes and "
          f"stdout ({len(sout)} chars) bit-identical")


if __name__ == "__main__":
    main()
