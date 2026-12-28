"""Replay of Claude's port of pyFIT3D modelling.stellar.SSPModels on real pyFIT3D SSP libraries (read only).

Libraries: gsd01_156 (156 models), gsd01_3 and miles_3_solar (different NAME conventions, CDELT, WAVENORM). The pinned
class is imported from the reference checkout. Checked: wavelength, WAVENORM, ages, metallicities, mass-to-light,
AGE{i}/MET{i} header cards; get_tZ_from_coeffs (random, NaN/inf, single, all-zero; mean_log False/True);
get_model_from_coeffs(return_tZ) on a real LVM wavelength grid (sigma 0/80/250 km/s, z 0/0.004/0.03, AV 0/0.6/2.1,
sigma_inst None/1.0/2.5, CCM/CAL), to_observed(coeffs=None) frames and mask, apply_dust_to_flux_models, and error
paths: all-negative coefficients (IndexError), a copy without WAVENORM (AttributeError: self.verbose), a 'kyr' age
(KeyError). Bit for bit."""
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver
import check_batch8_audit as B

LIBS = [os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/gsd01_156.fits",
        os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/gsd01_3.fits",
        os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/miles_3_solar.fits"]
KIN = [(0.0, 0.0, 0.0, None, "CCM"), (80.0, 0.004, 0.6, 1.0, "CCM"), (250.0, 0.03, 2.1, 2.5, "CAL"), (80.0, 0.0, 0.6, None, "CAL")]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.modelling.stellar import SSPModels
    wave_full = np.asarray(fits.getdata(B.frames(root)[0], "WAVE"), dtype=np.float64)
    grid = wave_full[(wave_full > 3700) & (wave_full < 6900)][::3].copy()
    tmp = Path(tempfile.mkdtemp(dir="/tmp/claude-1000/s/913557857182/scratchpad"))
    with fits.open(LIBS[1]) as h:
        h0 = h[0].copy(); del h0.header["WAVENORM"]; h0.writeto(tmp / "nowavenorm.fits", output_verify="ignore")
        h1 = h[0].copy(); h1.header["NAME1"] = "spec_ssp_5kyr_z019.dat"; h1.writeto(tmp / "kyr.fits", output_verify="ignore")
    paths = LIBS + [str(tmp / "nowavenorm.fits"), str(tmp / "kyr.fits")]
    rng = np.random.default_rng(375)
    want, plan = [], []
    for p in paths:
        try:
            m = SSPModels(p)
        except (AttributeError, KeyError) as ex:
            want.append(-1.0 if isinstance(ex, AttributeError) else -2.0); plan.append(dict(path=p, err=True)); continue
        n = m.n_models
        want += [1.0, float(m.wavenorm)] + list(np.asarray(m.wavelength, float)) + list(m.age_models) + list(m.metallicity_models) + list(m.mass_to_light)
        want += [float(m._header[f"AGE{i}"]) for i in range(n)] + [float(m._header[f"MET{i}"]) for i in range(n)]
        sets = [rng.random(n), np.where(rng.random(n) < 0.3, rng.random(n), 0.0), np.zeros(n), np.eye(n)[n // 2]]
        s = rng.random(n); s[0] = np.nan; s[-1] = np.inf; sets.append(s)
        sets.append(-rng.random(n))
        for c in sets:
            for ml in (False, True):
                with np.errstate(all="ignore"):
                    r = m.get_tZ_from_coeffs(c, mean_log=ml)
                want += [float(x) for x in r]
        for c in sets:
            for sg, z, av, si, law in KIN:
                try:
                    with np.errstate(all="ignore"):
                        r = m.get_model_from_coeffs(c, grid, sg, z, av, si, R_V=3.1, extlaw=law, return_tZ=True)
                    if isinstance(r, tuple):
                        want += [1.0, 1.0] + list(r[0]) + [float(x) for x in r[1]]
                    else:
                        want += [1.0, 0.0] + list(np.asarray(r, float))
                except IndexError:
                    want.append(0.0)
        m.to_observed(grid, sigma_inst=1.0, sigma=120.0, redshift=0.01)
        want += [float(m.flux_models_obsframe.shape[0])] + list(m.flux_models_obsframe.ravel()) + [float(m._msk_wavelength_obsframe.size)] + list(m._msk_wavelength_obsframe)
        m.apply_dust_to_flux_models(m.wavelength / 1.01, 0.9, R_V=3.1, extlaw="CCM")
        want += list(np.asarray(m.flux_models_dust, float).ravel())
        plan.append(dict(path=p, err=False, sets=[list(map(float, c)) for c in sets]))
    inp = [float(len(grid))] + list(map(float, grid)) + [float(len(KIN))]
    for sg, z, av, si, law in KIN:
        inp += [sg, z, av, 0.0 if si is None else 1.0, 0.0 if si is None else si, 0.0 if law == "CCM" else 1.0]
    for p in plan:
        if not p["err"]:
            inp += [float(len(p["sets"])), float(len(p["sets"][0]))] + [x for c in p["sets"] for x in c]
    os.environ["LIBS"] = "|".join(paths)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.array(want)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:3]]}"); sys.exit(1)
    print(f"SSPModels: 3 real pyFIT3D libraries + 2 crafted error copies; construction, tZ cards, get_tZ_from_coeffs, "
          f"get_model_from_coeffs ({len(KIN)} kinematic/dust settings x 6 coefficient sets), to_observed, apply_dust_to_flux_models "
          f"matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::fit3d_ssp::Fit3dSspModels; use lvmdap_rs::pyfits::Value; use std::io::{Read, Write}; use std::path::Path;
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut p = 0usize;
    let mut take = |n: usize| { let r = v[p..p + n].to_vec(); p += n; r };
    let ng = take(1)[0] as usize; let grid = take(ng);
    let nk = take(1)[0] as usize; let kin: Vec<Vec<f64>> = (0..nk).map(|_| take(6)).collect();
    let mut o: Vec<f64> = Vec::new();
    for path in std::env::var("LIBS").unwrap().split('|') {
        let mut m = match Fit3dSspModels::new(Path::new(path)) { Err(e) => { o.push(match e { lvmdap_rs::fit3d_ssp::SspError::Attribute(_) => -1.0, lvmdap_rs::fit3d_ssp::SspError::Key(_) => -2.0, _ => -9.0 }); continue; } Ok(m) => m };
        let n = m.n_models;
        o.push(1.0); o.push(m.normalization_wavelength.as_f64().unwrap());
        o.extend(m.wavelength.iter()); o.extend(m.age_models.iter()); o.extend(m.metallicity_models.iter()); o.extend(m.mass_to_light.iter());
        for k in ["AGE", "MET"] { for i in 0..n { match m.header.get(&format!("{k}{i}")) { Some(Value::NpFloat(x)) => o.push(*x), _ => o.push(f64::NAN) } } }
        let ns = take(1)[0] as usize; let nm = take(1)[0] as usize; assert_eq!(nm, n);
        let sets: Vec<Vec<f64>> = (0..ns).map(|_| take(nm)).collect();
        for c in &sets { for ml in [false, true] { match m.get_tz_from_coeffs(c, ml) { Some(r) => o.extend(r), None => o.extend([0.0; 4]) } } }
        for c in &sets { for k in &kin {
            let si = if k[3] != 0.0 { Some(k[4]) } else { None };
            match m.get_model_from_coeffs(c, &grid, k[0], k[1], k[2], si, Some(3.1), Some(if k[5] == 0.0 { "CCM" } else { "CAL" }), true) {
                Ok((model, Some(tz))) => { o.extend([1.0, 1.0]); o.extend(model); o.extend(tz); }
                Ok((model, None)) => { o.extend([1.0, 0.0]); o.extend(model); }
                Err(_) => o.push(0.0),
            }
        } }
        m.to_observed(&grid, Some(1.0), 120.0, 0.01, None).unwrap();
        o.push(m.flux_models_obsframe.len() as f64); for r in &m.flux_models_obsframe { o.extend(r.iter()); }
        o.push(m.msk_wavelength_obsframe.len() as f64); o.extend(m.msk_wavelength_obsframe.iter());
        let rest: Vec<f64> = m.wavelength.iter().map(|x| x / 1.01).collect();
        m.apply_dust_to_flux_models(&rest, 0.9, Some(3.1), Some("CCM")).unwrap();
        o.extend(m.flux_models_dust.iter());
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
