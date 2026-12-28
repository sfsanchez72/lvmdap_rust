"""Replay of magellanic_star_cleaning.fit_star_residual (src/star_residual_fit.rs) against the pinned function.

Inputs:
- RSP library: real DESI desi-d48ts-obs-cl-36, plus cl-4 for low template counts.
- Stellar parameters: real Gaia DR4 teff/logg/azero rows from the LVM gaia_cache tables, one to four stars per
  fit, including exact grid points.
- Residuals: the real SCFrame 6109 fibre fluxes plus scaled template contributions, with the real errors.
- Usable masks: random, including too few pixels (None), and NaN/zero errors.

Edge cases:
- duplicated stars (rank-deficient design);
- an empty parameter list (ValueError);
- all-NaN residuals (None).

Compared bitwise: the model, model error, template pairs and reduced chi^2, or the None/exception outcome.
"""
import glob
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver

LIBS = ["/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits", "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits"]

DRIVER = r"""
use lvmdap_rs::gaia_photometry::{extinction_curve, load_rsp, RspLibrary};
use lvmdap_rs::star_residual_fit::fit_star_residual;
use std::path::Path;
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn fb(x:f64)->String{ format!("{:016x}", x.to_bits()) }
fn main(){
  let ext = extinction_curve(Path::new(&std::env::var("ETC").unwrap())).unwrap();
  let libs: Vec<RspLibrary> = std::env::var("LIBS").unwrap().split('|').map(|p| load_rsp(Path::new(p)).unwrap()).collect();
  let v = rd(&std::env::var("CASES").unwrap());
  let mut p = 0usize;
  let mut take = |n:usize| { let s = v[p..p+n].to_vec(); p += n; s };
  let ncase = take(1)[0] as usize; let nw = take(1)[0] as usize; let wave = take(nw);
  for _ in 0..ncase {
    let li = take(1)[0] as usize; let ns = take(1)[0] as usize;
    let par: Vec<[f64;3]> = take(3*ns).chunks(3).map(|c| [c[0],c[1],c[2]]).collect();
    let res = take(nw); let err = take(nw); let us: Vec<bool> = take(nw).iter().map(|&x| x != 0.0).collect();
    match fit_star_residual(&wave, &res, &err, &us, &par, &libs[li], &ext) {
      Ok(None) => println!("@@NONE"),
      Ok(Some((m, me, pairs, chi))) => println!("@@FIT {} {} {:?} {}", m.iter().map(|&x| fb(x)).collect::<String>(),
          me.iter().map(|&x| fb(x)).collect::<String>(), pairs, fb(chi)),
      Err(e) => println!("@@ERR {e}"),
    }
  }
}
"""


def fb(a):
    return "".join(f"{np.float64(x).view(np.uint64):016x}" for x in np.ravel(a))


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import lvmdap.gaia_photometry as G
    import lvmdap.gaia_stars as gs
    from lvmdap.magellanic_star_cleaning import fit_star_residual as ref_fn
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wave = 3600.0 + 0.5 * np.arange(F.shape[1])
    libs = [G.load_rsp(p) for p in LIBS]
    stars = []
    for tp in sorted(glob.glob("/storage/LVM/lvmdap/gaia_cache/*_gaia.ecsv"))[::4000][:5]:
        t = Table.read(tp)
        T, Gr, A = (gs.values(t, c) for c in ("teff_gspphot", "logg_gspphot", "azero_gspphot"))
        ok = np.flatnonzero(np.isfinite(T) & (T > 0) & np.isfinite(Gr) & np.isfinite(A))[:6]
        stars += [(float(T[s]), float(Gr[s]), float(A[s])) for s in ok]
    grid0 = libs[0][2]
    stars.append((float(grid0[0, 0]), float(grid0[0, 1]), 0.2))  # exact grid point
    gen = np.random.default_rng(20261227)
    cases = []
    for ci in range(26):
        li = 1 if ci % 7 == 3 else 0
        ns = [1, 2, 3, 4][ci % 4]
        par = np.array([stars[k] for k in gen.choice(len(stars), ns, replace=False)])
        if ci == 9:
            par = np.vstack([par[:1], par[:1]])  # duplicated star: rank-deficient design
        if ci == 10:
            par = np.zeros((0, 3))
        fib = ci % F.shape[0]
        res = np.nan_to_num(F[fib], nan=np.nan) * gen.uniform(0.02, 0.3)
        if len(par):
            sh = G.rsp_template_shape(libs[li], par[0, 0], par[0, 1])[1]
            res = res + gen.uniform(0.5, 5) * G.redden(wave, G.linear_extrapolate(wave, libs[li][0], sh), par[0, 2]) / np.nanmedian(sh)
        err = np.where(np.isfinite(E[fib]), E[fib], np.nan) * gen.uniform(0.5, 2)
        if ci % 5 == 2:
            err[gen.random(err.size) < 0.05] = 0.0
        usable = gen.random(wave.size) < [0.9, 0.5, 0.001][0 if ci % 6 else (1 if ci else 2)]
        if ci == 13:
            res[:] = np.nan
        if ci == 17:
            usable[:] = False; usable[:2 * ns] = True  # exactly ncols usable pixels
        try:
            r = ref_fn(wave, res, err, usable, par, libs[li])
            want = "@@NONE" if r is None else f"@@FIT {fb(r[0])} {fb(r[1])} {json.dumps(r[2]).replace(' ', '').replace(',', ', ')} {fb(r[3])}"
        except Exception as ex:
            want = f"@@ERR {type(ex).__name__}: {ex}"
        cases.append((li, par, res, err, usable, want))
    with tempfile.TemporaryDirectory() as tmp:
        blob = [float(len(cases)), float(wave.size)] + list(wave)
        for li, par, res, err, usable, _ in cases:
            blob += [float(li), float(len(par))] + list(np.ravel(par)) + list(res) + list(err) + list(usable.astype(float))
        path = Path(tmp) / "cases.bin"
        np.asarray(blob, float).tofile(path)
        os.environ.update(CASES=str(path), LIBS="|".join(LIBS), ETC=str(Path(ref) / "lvmdap/etc"))
        with native_driver(None, DRIVER) as run:
            out = run(b"").decode()
    got = [l for l in out.splitlines() if l.startswith("@@")]
    assert len(got) == len(cases), (len(got), out[-2000:])
    bad = 0
    kinds = {}
    for ci, (g, c) in enumerate(zip(got, cases)):
        w = c[5]
        k = w.split()[0] if not w.startswith("@@ERR") else w[:60]
        kinds[k] = kinds.get(k, 0) + 1
        if g != w:
            bad += 1
            ga, wa = g.split(" "), w.split(" ")
            print(f"case {ci}: differs; rs {g[:100]}\n py {w[:100]}")
            if ga[0] == wa[0] == "@@FIT":
                for name, x, y in (("model", ga[1], wa[1]), ("model_error", ga[2], wa[2]), ("chi", ga[-1], wa[-1])):
                    d = [i for i in range(0, min(len(x), len(y)), 16) if x[i:i + 16] != y[i:i + 16]]
                    print(f"  {name}: {len(d)} values differ")
    print(f"cases by outcome: {kinds}")
    assert bad == 0, f"{bad} mismatches"
    n_fit = kinds.get("@@FIT", 0)
    print(f"magellanic_star_cleaning.fit_star_residual: {len(cases)} cases ({n_fit} fits on real Gaia DR4 stars), bit-identical")


if __name__ == "__main__":
    main()
