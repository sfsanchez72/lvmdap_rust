"""Replay of Claude's port of lvmdap.gaia_photometry (passbands .. predict_pairs) on real data.

Real inputs: the pinned Gaia DR4 passband/extinction tables, DESI RSP libraries (desi-d48ts-obs-cl-4/-36, plain
FITS), Gaia DR4 cache tables of LVM fields (gaia_cache/*.ecsv, real teff/logg/azero/BP/RP), and LVM binned SFrame
wavelengths and fibre spectra. Covered: passbands, extinction_curve, load_rsp, linear_extrapolate (both edges,
polyfit through dgelsd), synthetic_bands/match_bp_rp, rsp_template_shape (np.average), fit_rsp_spectrum,
evaluate_rsp and predict_pairs with every method branch (RSP template, missing_a0, RSP field mean, mean line-free
spectrum, no_fiber_stellar_model, missing_bp_rp, invalid). Bit for bit."""
import glob
import os
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver
import check_batch8_audit as B

LIBS = ["/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits", "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"]
METHODS = ["missing_bp_rp", "missing_a0", "RSP template", "RSP field mean", "no_fiber_stellar_model", "no_line_free_spectrum",
           "mean line-free spectrum", "invalid_synthetic_bp_rp"]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.gaia_photometry as G
    import lvmdap.gaia_stars as gs
    inp, want = [], []
    pw, resp = G.passbands(); ew, ex = G.extinction_curve()
    want += list(pw) + list(resp.ravel()) + list(ew) + list(ex)
    libs = [G.load_rsp(p) for p in LIBS]
    for native, spectra, grid in libs:
        want += list(native) + list(spectra.ravel()) + list(grid.ravel())
    frame = B.frames(root)[0]
    with fits.open(frame) as h:
        wave = np.asarray(h["WAVE"].data, float); flux = h["FLUX"].data.astype(float); mask = h["MASK"].data > 0
    tables = sorted(glob.glob("/storage/LVM/lvmdap/gaia_cache/*_gaia.ecsv"))[::5000][:6]
    nmeth = {}
    # 2: linear_extrapolate; 3: match_bp_rp; 4: rsp_template_shape; 5: fit+evaluate
    for li, (native, spectra, grid) in enumerate(libs):
        for k in range(0, spectra.shape[0], 7):
            for w in (pw, wave):
                inp += [2.0, float(li), float(k), float(w.size)] + list(w)
                want += list(G.linear_extrapolate(w, native, spectra[k]))
            red = G.redden(pw, G.linear_extrapolate(pw, native, spectra[k]), 0.3 * (k % 4))
            obs = np.array([1.5 + 0.1 * k, 2.0])
            inp += [3.0, float(li), float(k), 0.3 * (k % 4), obs[0], obs[1]]
            want += list(G.match_bp_rp(pw, red, resp, obs))
    for ti, tp in enumerate(tables):
        t = Table.read(tp)
        T, Gr, A = gs.values(t, "teff_gspphot"), gs.values(t, "logg_gspphot"), gs.values(t, "azero_gspphot")
        bp, rp = gs.values(t, "phot_bp_mean_mag"), gs.values(t, "phot_rp_mean_mag")
        good = np.flatnonzero(np.isfinite(T) & (T > 0) & np.isfinite(Gr) & np.isfinite(A))[:4]
        for li, lib in enumerate(libs):
            for s in good:
                sh, idx = G.rsp_template_shape(lib, T[s], Gr[s])[1:]
                inp += [4.0, float(li), T[s], Gr[s]]
                want += list(sh) + list(map(float, idx))
                obs = 10 ** (0.4 * (G.ZERO - np.array([bp[s], rp[s]]))) * G.TO_DAP
                fitted = G.fit_rsp_spectrum(lib, T[s], Gr[s], A[s], obs)
                inp += [5.0, float(li), T[s], Gr[s], A[s], obs[0], obs[1]]
                want += list(fitted[3]) + list(G.evaluate_rsp(wave, fitted))
        # predict_pairs scenarios on this table: as is; teff removed for half; all teff removed (line-free); spectra None
        rows = t[:60]
        nst = len(rows)
        cols = {c: gs.values(rows, c) for c in ("phot_bp_mean_mag", "phot_rp_mean_mag", "teff_gspphot", "azero_gspphot", "logg_gspphot")}
        fib = np.flatnonzero(np.isfinite(flux).sum(1) > 5000)[:6]
        spectra_f = flux[fib]
        bad = mask[fib].any(0)
        for sc in range(6):
            c = {k: v.copy() for k, v in cols.items()}
            wv, sp_all, bd = (wave, spectra_f, bad)
            if sc == 4:
                sp_all = np.full_like(spectra_f, np.nan)  # no line-free spectrum
            if sc == 5:
                cut = wave < 5900.0  # band 3 (6000-6800 A) not covered: invalid synthetic BP/RP
                wv, sp_all, bd = wave[cut], spectra_f[:, cut], bad[cut]
            if sc == 1:
                c["teff_gspphot"][::2] = np.nan; c["azero_gspphot"][1::5] = np.nan; c["phot_bp_mean_mag"][3::11] = np.nan
            if sc in (2, 3, 4):
                c["teff_gspphot"][:] = np.nan
            stars = Table({k: v for k, v in c.items()})
            si = np.r_[np.arange(nst), np.arange(0, nst, 3)]
            fi = np.arange(si.size) % max(1, len(fib))
            spec = None if sc == 3 else sp_all
            li = (ti + sc) % 2
            res, meth = G.predict_pairs(stars, wv, spec, None, bd, None, fi, si, library=libs[li])
            for m in meth:
                nmeth[m] = nmeth.get(m, 0) + 1
            inp += [6.0, float(li), float(nst), float(si.size), float(spec is not None), float(wv.size)] + list(wv)
            for k in ("phot_bp_mean_mag", "phot_rp_mean_mag", "teff_gspphot", "azero_gspphot", "logg_gspphot"):
                inp += list(c[k])
            inp += list(map(float, si)) + list(map(float, fi))
            if spec is not None:
                inp += [float(spec.shape[0])] + list(spec.ravel())
            inp += list(map(float, bd))
            want += list(res.ravel()) + [float(METHODS.index(m)) for m in meth]
    os.environ["LIBS"] = "|".join(LIBS)
    os.environ["ETC"] = str(Path(ref) / "lvmdap/etc")
    inp = [float(wave.size)] + list(wave) + inp
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:6]]}"); sys.exit(1)
    print(f"gaia_photometry: passbands, extinction_curve, load_rsp (2 DESI libraries), linear_extrapolate, match_bp_rp, "
          f"rsp_template_shape, fit_rsp_spectrum/evaluate_rsp on {len(tables)} real Gaia DR4 cache tables, predict_pairs "
          f"methods {nmeth}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::gaia_photometry::*; use std::io::{Read, Write}; use std::path::Path;
const METHODS: [&str; 8] = ["missing_bp_rp", "missing_a0", "RSP template", "RSP field mean", "no_fiber_stellar_model", "no_line_free_spectrum", "mean line-free spectrum", "invalid_synthetic_bp_rp"];
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let etc = std::env::var("ETC").unwrap();
    let t = GaiaTables::load(Path::new(&etc)).unwrap();
    let mut o: Vec<f64> = Vec::new();
    o.extend(t.passbands.wave.iter()); o.extend(t.passbands.response[0].iter()); o.extend(t.passbands.response[1].iter());
    o.extend(t.extinction.0.iter()); o.extend(t.extinction.1.iter());
    let libs: Vec<RspLibrary> = std::env::var("LIBS").unwrap().split('|').map(|p| load_rsp(Path::new(p)).unwrap()).collect();
    for l in &libs { o.extend(l.native.iter()); o.extend(l.spectra.iter()); o.extend(l.grid.iter()); }
    let mut p = 0usize;
    let nw = v[p] as usize; p += 1; let wave = v[p..p + nw].to_vec(); p += nw;
    while p < v.len() {
        let kind = v[p] as i64; p += 1;
        match kind {
            2 => { let (li, k, n) = (v[p] as usize, v[p + 1] as usize, v[p + 2] as usize); p += 3; let w = v[p..p + n].to_vec(); p += n;
                   let l = &libs[li]; o.extend(linear_extrapolate(&w, &l.native, &l.spectra[k * l.n_wave..(k + 1) * l.n_wave]).unwrap()); }
            3 => { let (li, k, a0) = (v[p] as usize, v[p + 1] as usize, v[p + 2]); let obs = [v[p + 3], v[p + 4]]; p += 5;
                   let l = &libs[li]; let pb = &t.passbands;
                   let ext = linear_extrapolate(&pb.wave, &l.native, &l.spectra[k * l.n_wave..(k + 1) * l.n_wave]).unwrap();
                   let red = lvmdap_rs::local_candidates::redden::redden(&pb.wave, &ext, a0, &t.extinction.0, &t.extinction.1);
                   o.extend(match_bp_rp(&pb.wave, &red, &pb.response, obs).unwrap()); }
            4 => { let (li, tt, g) = (v[p] as usize, v[p + 1], v[p + 2]); p += 3; let (sh, idx) = rsp_template_shape(&libs[li], tt, g).unwrap();
                   o.extend(sh); o.extend(idx.iter().map(|&i| i as f64)); }
            5 => { let (li, tt, g, a0) = (v[p] as usize, v[p + 1], v[p + 2], v[p + 3]); let obs = [v[p + 4], v[p + 5]]; p += 6;
                   let m = fit_rsp_spectrum(&libs[li], tt, g, a0, obs, &t).unwrap(); o.extend(m.ab); o.extend(evaluate_rsp(&wave, &m, &t).unwrap()); }
            6 => { let (li, nst, npair, has) = (v[p] as usize, v[p + 1] as usize, v[p + 2] as usize, v[p + 3] != 0.0); p += 4;
                   let nw = v[p] as usize; p += 1; let wave = v[p..p + nw].to_vec(); p += nw;
                   let mut col = || { let r = v[p..p + nst].to_vec(); p += nst; r };
                   let stars = StarColumns { bp_mag: col(), rp_mag: col(), teff: col(), azero: col(), logg: col() };
                   let si: Vec<i64> = v[p..p + npair].iter().map(|&x| x as i64).collect(); p += npair;
                   let fi: Vec<i64> = v[p..p + npair].iter().map(|&x| x as i64).collect(); p += npair;
                   let spec = if has { let nr = v[p] as usize; p += 1; let s = v[p..p + nr * nw].to_vec(); p += nr * nw; Some(s) } else { None };
                   let bad: Vec<bool> = v[p..p + nw].iter().map(|&x| x != 0.0).collect(); p += nw;
                   let (res, meth) = predict_pairs(&stars, &wave, spec.as_deref(), &bad, &fi, &si, &libs[li], &t).unwrap();
                   for r in &res { o.extend(r.iter()); }
                   o.extend(meth.iter().map(|m| METHODS.iter().position(|x| x == m).unwrap() as f64)); }
            _ => panic!("kind"),
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
