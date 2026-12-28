"""End-to-end replay of Claude's port of lvmdap.stellar_grid.fit_stellar_kinematics_grid on real LVM data.

Real SFrame fibres (1.4.0-alpha-bin, FLUX/IVAR/MASK/LSF) and real DESI RSP templates (desi-d48ts-obs-cl-4 rows,
rest frame), called as dap_core calls it: z over z0 +- the velocity tolerance (or fixed), sigma ranges (or fixed),
A_V, dw 5 or 7.5, and one- or two-pass (refine_bad = bad-pixel mask, detect_nsigma 5 or 3). Error paths: no
template, too few window pixels, template outside the window. Every returned field, pass1 included, is compared
bit for bit (lines_masked lists included); exceptions by class and message."""
import sys
from pathlib import Path
import zlib
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver
import check_batch8_audit as B

TEMPLATE = "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits"
FIELDS = ["z", "e_z", "z_at_edge", "sigma", "e_sigma", "sigma_at_edge", "chi2", "n_pixels", "av"]


def flat(r):
    out = [float(r[k]) for k in FIELDS] + [float(r["n_grid"][0]), float(r["n_grid"][1]), float(len(r["lines_masked"]))] + list(map(float, r["lines_masked"]))
    if "pass1" in r:
        out += [1.0] + flat(r["pass1"])
    else:
        out += [0.0]
    return out


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    # dap_tools imports matplotlib at module level (absent here): expose the pinned median_fit_spectrum source
    # as lvmdap.dap_tools, as check_legendre.py does
    import types
    from numpy.polynomial import Legendre
    from scipy.interpolate import UnivariateSpline
    from check_wls import reference
    import lvmdap
    g = {"np": np, "UnivariateSpline": UnivariateSpline, "Legendre": Legendre}
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum"}, g)
    stub = types.ModuleType("lvmdap.dap_tools"); stub.median_fit_spectrum = g["median_fit_spectrum"]
    sys.modules["lvmdap.dap_tools"] = stub; lvmdap.dap_tools = stub
    from lvmdap.stellar_grid import fit_stellar_kinematics_grid
    import lvmdap.stellar_grid as G
    refined = [0, 0]
    q2 = G._quadratic_2d
    def counted(*a):
        r = q2(*a)
        refined[r is None] += 1
        return r
    G._quadratic_2d = counted
    with fits.open(TEMPLATE) as h:
        hd = h[0].header
        tw = hd["CRVAL1"] + hd["CDELT1"] * (np.arange(hd["NAXIS1"]) + 1 - hd["CRPIX1"])
        tfl = np.asarray(h[0].data, dtype=float)
    inp, want, ncall, nerr, npass2, nlines = [], [], 0, 0, 0, 0
    configs = [  # (w_range, dz_kms, sigma_range, av, dw, two_pass, nsigma)
        ((4800.0, 5400.0), 60.0, (20.0, 150.0), 0.2, 5.0, False, 5.0),
        ((4800.0, 5400.0), 60.0, (20.0, 150.0), 0.0, 5.0, True, 3.0),
        ((6100.0, 6800.0), 40.0, (60.0, 60.0), 0.5, 7.5, True, 5.0),
        ((4300.0, 4700.0), 0.0, (10.0, 120.0), 1.1, 5.0, False, 5.0),
        ((5000.0, 5005.0), 60.0, (20.0, 150.0), 0.2, 5.0, False, 5.0),   # < 20 pixels
        ((9900.0, 10500.0), 60.0, (20.0, 150.0), 0.2, 5.0, False, 5.0),  # outside the template
    ]
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, dtype=float)
            flux = np.asarray(h["FLUX"].data, dtype=float)
            ivar = np.asarray(h["IVAR"].data, dtype=float)
            mask = np.asarray(h["MASK"].data) > 0
            lsf = np.asarray(h["LSF"].data, dtype=float)
        with np.errstate(divide="ignore"):
            eflux = np.where(ivar > 0, 1 / np.sqrt(ivar), np.nan)
        med = np.nanmedian(np.where(mask, np.nan, flux), axis=1)
        fibres = [int(k) for k in np.argsort(-np.nan_to_num(med, nan=-np.inf))[:3]]
        for q, fib in enumerate(fibres):
            for ci, (wr, dzk, sr, av, dw, two, nsig) in enumerate(configs):
                if ci >= 4 and q > 0:
                    continue
                z0 = 1e-4 * ((fib + ci) % 4)
                zr = (z0 - dzk / 299792.458, z0 + dzk / 299792.458) if dzk > 0 else (z0, z0)
                ti = (fib + ci + fi) % tfl.shape[0]
                tmpl = None if (ci == 4 and fi == 0) else (tw, tfl[ti])
                if ci == 4 and fi == 0:
                    wr = (4800.0, 5400.0)
                bad = mask[fib].copy()
                # an observed-line style mask, as dap_core adds continuum/line masks for pass 1
                nnls_bad = bad | ((wl > 4955 * (1 + z0)) & (wl < 4965 * (1 + z0))) | ((wl > 5003 * (1 + z0)) & (wl < 5011 * (1 + z0)))
                inp += [float(wl.size), wr[0], wr[1], z0, zr[0], zr[1], sr[0], sr[1], av, dw, 1.0 if two else 0.0, nsig,
                        0.0 if tmpl is None else float(tw.size)]
                inp += list(wl) + list(flux[fib]) + list(eflux[fib]) + list(lsf[fib]) + list(map(float, nnls_bad)) + list(map(float, bad))
                if tmpl is not None:
                    inp += list(tmpl[0]) + list(tmpl[1])
                try:
                    r = fit_stellar_kinematics_grid(wl, flux[fib], eflux[fib], lsf[fib], nnls_bad, template=tmpl, w_range_nl=wr,
                                                    z0=z0, z_range=zr, sigma_range=sr, av=av, dw=dw,
                                                    refine_bad=bad if two else None, detect_nsigma=nsig)
                    want += [0.0] + flat(r)
                    npass2 += "pass1" in r
                    nlines += len(r["lines_masked"])
                except ValueError as ex:
                    want += [1.0, float(zlib.crc32(str(ex).encode()) % 1000003)]
                    nerr += 1
                ncall += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:6]]}"); sys.exit(1)
    print(f"fit_stellar_kinematics_grid: {ncall} calls on real LVM fibres x DESI RSP templates ({npass2} two-pass, "
          f"{nlines} lines masked, {nerr} ValueError paths; _quadratic_2d refined {refined[0]}, declined {refined[1]}; other grid passes used _parabola): {want.size} values bit-exact")
    if ncall == 0 or want.size == 0:
        # An empty run (no frames under the root, or nothing compared) is a failure, not a pass.
        raise SystemExit(f"FAIL: empty replay ({len(B.frames(root))} frames under {root}); nothing was compared")


DRIVER = r"""
use lvmdap_rs::stellar_grid::*; use std::io::{Read, Write};
fn flat(r: &GridResult, o: &mut Vec<f64>) {
    o.extend([r.z, r.e_z, r.z_at_edge as i64 as f64, r.sigma, r.e_sigma, r.sigma_at_edge as i64 as f64, r.chi2, r.n_pixels as f64, r.av,
              r.n_grid.0 as f64, r.n_grid.1 as f64, r.lines_masked.len() as f64]);
    o.extend(r.lines_masked.iter());
    match &r.pass1 { Some(p) => { o.push(1.0); flat(p, o); } None => o.push(0.0) }
}
fn crc(s: &str) -> f64 { let mut c: u32 = 0xffff_ffff; for b in s.bytes() { c ^= b as u32; for _ in 0..8 { c = if c & 1 != 0 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 }; } } (!c % 1_000_003) as f64 }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut p = 0usize; let mut o: Vec<f64> = Vec::new();
    while p < v.len() {
        let h = v[p..p + 13].to_vec(); p += 13;
        let n = h[0] as usize; let nt = h[12] as usize;
        let mut take = |k: usize| { let r = v[p..p + k].to_vec(); p += k; r };
        let (wl, fl, ef, lsf) = (take(n), take(n), take(n), take(n));
        let nb: Vec<bool> = take(n).iter().map(|&x| x != 0.0).collect();
        let bad: Vec<bool> = take(n).iter().map(|&x| x != 0.0).collect();
        let (tw, tf) = (take(nt), take(nt));
        let tmpl = if nt > 0 { Some((&tw[..], &tf[..])) } else { None };
        let r = fit_stellar_kinematics_grid(&wl, &fl, &ef, &lsf, &nb, tmpl, (h[1], h[2]), h[3], (h[4], h[5]), (h[6], h[7]), h[8], 5.0, h[9],
                                            if h[10] != 0.0 { Some(&bad[..]) } else { None }, h[11]);
        match r {
            Ok(r) => { o.push(0.0); flat(&r, &mut o); }
            Err(e) => { o.push(1.0); o.push(crc(e.strip_prefix("ValueError: ").unwrap_or(&("?".to_string() + &e)))); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
