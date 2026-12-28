"""Replay of stellar_ccf._correlation, _main_lobe and measure_stellar_ccf (src/stellar_ccf.rs) against the pinned
Python, on real data: binned SFrame fibres (WAVE, FLUX, 1/sqrt(IVAR), LSF, MASK) of the four frames, DESI RSP
templates (desi-d48ts-obs-cl-4/-36 mixtures, rest frame) and synthetic stellar spectra built from those templates
(shifted, broadened, on the real LVM grid with the real fibre errors as noise). Parameters span redshifts, search
windows, continuum widths, half ranges and SeedSequence([base, crc32]) seeds; every early-return branch is
included. Every output (six CCF columns, unresolved limit, the `_curve` diagnostic incl. the CCF curve and
calibration lists) is compared bitwise; the module constants _LSF_NODES/_LSF_WEIGHTS are checked too."""
import glob, sys, types, zlib
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.interpolate import UnivariateSpline
from numpy.polynomial import Legendre
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
LIBS = ["/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits", "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"]


def hx(x): return "%016x" % np.float64(x).view(np.uint64)


def ser(r):
    out = []
    for k in ("ccf_vel", "e_ccf_vel", "ccf_disp", "e_ccf_disp", "ccf_peak"):
        out.append(hx(r[k]))
    v = r["ccf_valid"]; out.append("nan" if isinstance(v, float) and np.isnan(v) else str(int(v)))
    out.append(hx(r["unresolved_sigma_limit"]))
    c = r.get("_curve", "absent")
    if isinstance(c, str): out.append("absent")
    elif isinstance(c, float): out.append("nan")
    else:
        parts = [",".join(hx(x) for x in c["velocity"]), hx(c["z_centre"]), hx(c["search_kms"][0]), hx(c["search_kms"][1]),
                 ",".join(hx(x) for x in c["ccf"]) if "ccf" in c else "-", hx(c["centre"]), hx(c["width"])]
        parts.append(";".join(",".join(hx(x) for x in c[k]) for k in ("calibration_sigma", "calibration_width")) if "calibration_sigma" in c else "-")
        out.append("|".join(parts))
    return " ".join(out)


def main():
    ref = sys.argv[1]
    g = {"np": np, "UnivariateSpline": UnivariateSpline, "Legendre": Legendre, "warnings": __import__("warnings")}
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum"}, g)
    sys.path.insert(0, ref)
    stub = types.ModuleType("lvmdap.dap_tools"); stub.median_fit_spectrum = g["median_fit_spectrum"]
    import lvmdap; sys.modules["lvmdap.dap_tools"] = stub
    import lvmdap.stellar_ccf as S
    rng = np.random.default_rng(777)
    temps = []
    for lib in LIBS:
        with fits.open(lib) as h:
            spec = np.asarray(h[0].data, float); hd = h[0].header
            tw = hd["CRVAL1"] + hd["CDELT1"] * (np.arange(spec.shape[1]) + 1 - hd["CRPIX1"])
            for _ in range(3):
                w = rng.dirichlet(np.ones(spec.shape[0])); temps.append((tw, w @ spec))
    frames = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    cases = []
    for fi, f in enumerate(frames):
        with fits.open(f) as h:
            wave = np.asarray(h["WAVE"].data, float); F = np.asarray(h["FLUX"].data, float); IV = np.asarray(h["IVAR"].data, float)
            L = np.asarray(h["LSF"].data, float); M = np.asarray(h["MASK"].data)
        rows = [r for r in rng.permutation(F.shape[0]) if np.isfinite(F[r]).sum() > 0.8 * F.shape[1]][:5]
        for j, r in enumerate(rows):
            with np.errstate(divide="ignore"):
                err = 1.0 / np.sqrt(IV[r])
            lsf = L[r] / 2.354; excl = M[r] != 0
            tw, tf = temps[(fi * 5 + j) % len(temps)]
            z = [0.0, 0.0009, 0.00027, -0.0001, 0.0012][j % 5]
            win = [(3850., 4700.), (4000., 5500.), (3600., 9800.), (4800., 6500.)][(fi + j) % 4]
            cw = [3.0, 30.0, 10.0][j % 3]; hr = [350.0, 500.0, 150.0][(fi + j) % 3]
            base = int(rng.integers(0, 2**40)); pt = f"{fi}.{r}"
            # real fibre
            cases.append((wave, F[r], err, lsf, excl, (tw, tf), z, (z - 0.002, z + 0.002), win, cw, [base, zlib.crc32(pt.encode())], hr))
            # synthetic stellar fibre at a nearby velocity with intrinsic broadening
            zt = z + rng.normal(0, 0.00015); sig = rng.choice([0.0, 30.0, 80.0, 150.0])
            tb = gaussian_filter1d(tf, sig / 299792.458 * 5000 / 0.5) if sig else tf
            model = np.interp(wave / (1 + zt), tw, tb); model *= np.nanmedian(np.abs(F[r])) / np.nanmedian(model) * rng.uniform(0.5, 5)
            ee = np.where(np.isfinite(err), err, np.nan) * rng.uniform(0.2, 1.0)
            obs = model + rng.normal(0, 1, wave.size) * np.where(np.isfinite(ee), ee, 0)
            cases.append((wave, obs, ee, lsf, excl & (rng.random(wave.size) < 0.5), (tw, tf), z, (z - 0.002, z + 0.002), win, cw,
                          [base + 1, zlib.crc32((pt + "s").encode())], hr))
    # branch cases on the first frame's first synthetic spectrum
    b = list(cases[1])
    def var(**kw):
        c = list(b); keys = ["wave", "flux", "error", "lsf", "excluded", "template", "z", "bounds", "window", "cw", "seed", "hr"]
        for k, v in kw.items(): c[keys.index(k)] = v
        cases.append(tuple(c))
    var(template=None); var(wave=b[0][:1], flux=b[1][:1], error=b[2][:1], lsf=b[3][:1], excluded=b[4][:1]); var(excluded=np.ones(b[0].size, bool))
    var(z=np.nan); var(z=-1.0); var(window=(100., 200.)); var(hr=2.0); var(hr=7.0); var(hr=-1.0); var(lsf=np.full(b[0].size, np.nan))
    var(excluded=np.arange(b[0].size) % 7 != 0); var(bounds=(0.01, 0.02)); var(cw=5000.0); var(flux=np.zeros(b[0].size))
    var(window=(3600., 3610.)); var(seed=[0, 0]); var(seed=[2**33 + 5, 17])
    want = []
    for c in cases:
        wave, flux, err, lsf, excl, tpl, z, bounds, win, cw, seed, hr = c
        r = S.measure_stellar_ccf(wave, flux, err, lsf, excl, tpl, z, bounds, win, cw, seed=np.random.SeedSequence(seed), half_range_kms=hr)
        want.append(ser(r))
    consts_ok = np.array_equal(S._LSF_NODES.view(np.uint64), np.array([int(x, 16) for x in CONSTS[0]], np.uint64)) and \
        np.array_equal(S._LSF_WEIGHTS.view(np.uint64), np.array([int(x, 16) for x in CONSTS[1]], np.uint64))
    if not consts_ok: print("MISMATCH constants"); sys.exit(1)
    blob = []
    for c in cases:
        wave, flux, err, lsf, excl, tpl, z, bounds, win, cw, seed, hr = c
        n = wave.size; tw, tf = tpl if tpl is not None else (np.zeros(0), np.zeros(0))
        head = [n, -1 if tpl is None else tw.size, z, bounds[0], bounds[1], win[0], win[1], cw, hr, len(seed)]
        words = []
        for s in seed:
            s = int(s); ws = [0] if s == 0 else []
            while s: ws.append(s & 0xffffffff); s >>= 32
            words += ws
        head[-1] = len(words)
        blob.append(np.r_[head, words, wave, flux, err, lsf, excl.astype(float), tw, tf].astype("<f8").tobytes())
    with native_driver(None, DRIVER) as run:
        got = run(b"".join(blob)).decode().splitlines()
    full = sum(1 for w in want if w.split()[5] in ("1", "3"))
    for k, (g_, w) in enumerate(zip(got, want)):
        if g_ != w:
            print("MISMATCH case", k)
            for a, bb, name in zip(g_.split(" "), w.split(" "), ["vel", "evel", "disp", "edisp", "peak", "valid", "unres", "curve"]):
                if a != bb: print(" ", name, a[:200], "| py:", bb[:200])
            sys.exit(1)
    if len(got) != len(want): print("MISMATCH count", len(got), len(want)); sys.exit(1)
    print(f"stellar_ccf.measure_stellar_ccf: {len(cases)} calls (real fibres of 4 SFrames, synthetic DESI-template stars, "
          f"{full} with calibrated velocities and noisy mocks), all outputs bitwise identical")


CONSTS = (["c00f1e2816564d1d", "c0082a43be9fd8fd", "c0023c6e354e051a", "bff9901baab5e16f", "bfee544851fcf567", "bfd41c83aac617e1",
           "3fd41c83aac617e1", "3fee544851fcf567", "3ff9901baab5e16f", "40023c6e354e051a", "40082a43be9fd8fd", "400f1e2816564d1d"],
          ["3e8421b5e3a9a587", "3f095c5c157281bd", "3f620cd2ffcb83b7", "3f9dd0c3d967e096", "3fc2cfd0f478e08f", "3fd496261e3f1ff7",
           "3fd496261e3f1ff7", "3fc2cfd0f478e08f", "3f9dd0c3d967e096", "3f620cd2ffcb83b7", "3f095c5c157281bd", "3e8421b5e3a9a587"])

DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::stellar_ccf::*;
fn hx(x: f64) -> String { format!("{:016x}", x.to_bits()) }
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
 let mut o = String::new(); let mut i = 0;
 while i < v.len() {
  let n = v[i] as usize; let nt = v[i+1]; let (z, b0, b1, w0, w1, cw, hr) = (v[i+2], v[i+3], v[i+4], v[i+5], v[i+6], v[i+7], v[i+8]);
  let nw = v[i+9] as usize; i += 10;
  let words: Vec<u32> = v[i..i+nw].iter().map(|&x| x as u32).collect(); i += nw;
  let wave = &v[i..i+n]; i += n; let flux = &v[i..i+n]; i += n; let err = &v[i..i+n]; i += n; let lsf = &v[i..i+n]; i += n;
  let excl: Vec<bool> = v[i..i+n].iter().map(|&x| x != 0.0).collect(); i += n;
  let tpl = if nt < 0.0 { None } else { let m = nt as usize; let t = (&v[i..i+m], &v[i+m..i+2*m]); i += 2*m; Some(t) };
  let inp = CcfInput { wave, flux, error: err, lsf, excluded: &excl, template: tpl, z_centre: z, redshift_bounds: (b0, b1), window: (w0, w1),
                       continuum_width: cw, seed_words: Some(words), half_range_kms: hr };
  let r = measure_stellar_ccf(&inp).unwrap();
  let mut parts = vec![hx(r.ccf_vel), hx(r.e_ccf_vel), hx(r.ccf_disp), hx(r.e_ccf_disp), hx(r.ccf_peak),
                       r.ccf_valid.map_or("nan".to_string(), |x| x.to_string()), hx(r.unresolved_sigma_limit)];
  parts.push(match &r.curve { CurveEntry::Absent => "absent".into(), CurveEntry::Nan => "nan".into(), CurveEntry::Curve(c) => {
    let j = |a: &[f64]| a.iter().map(|&x| hx(x)).collect::<Vec<_>>().join(",");
    let mut p = vec![j(&c.velocity), hx(c.z_centre), hx(c.search_kms.0), hx(c.search_kms.1), c.ccf.as_ref().map_or("-".into(), |x| j(x)), hx(c.centre), hx(c.width)];
    p.push(c.calibration.as_ref().map_or("-".into(), |(s, w)| format!("{};{}", j(s), j(w))));
    p.join("|") } });
  o.push_str(&parts.join(" ")); o.push('\n');
 }
 std::io::stdout().write_all(o.as_bytes()).unwrap(); }
"""

if __name__ == "__main__":
    main()
