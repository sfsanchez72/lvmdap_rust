"""Replay of dap_tools.stddev_fit_spectrum (legendre/spline/invalid method, return_nodes) and analysis/stats
downgrade_resolution (scalar and per-pixel sigma, fft 'same' convolution with gaussian_kernel) against the
unchanged reference functions, bit for bit including errors and the fft NaN warning count. Real inputs: binned
SFrame fibres (WAVE/FLUX of the four frames, with their NaNs) and DESI RSP templates (desi-d48ts-obs-cl-4/-36)."""
import glob, sys, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from numpy.polynomial import Legendre
from scipy.interpolate import UnivariateSpline
from scipy.signal import convolve
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
LIBS = ["/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits", "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"]
METHODS = ["legendre", "spline", "Spline", "cubic"]


def hx(a): return ",".join("%016x" % v for v in np.asarray(a, np.float64).ravel().view(np.uint64))


def main():
    ref = sys.argv[1]
    g = {"np": np, "Legendre": Legendre, "UnivariateSpline": UnivariateSpline}
    reference(ref, "lvmdap/dap_tools.py", {"stddev_fit_spectrum"}, g)
    h = {"np": np, "convolve": convolve, "tqdm": None}
    reference(ref, "lvmdap/analysis/stats.py", {"gaussian_kernel", "downgrade_resolution"}, h)
    sfs, dgr = g["stddev_fit_spectrum"], h["downgrade_resolution"]
    rng = np.random.default_rng(99)
    cases = []
    for f in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(f) as hd:
            wave = np.asarray(hd["WAVE"].data, float); F = np.asarray(hd["FLUX"].data, float)
        for r in rng.choice(F.shape[0], 6, replace=False):
            for dw, meth, deg, k, mpb in [(100., "legendre", 11, 3, 1), (250., "spline", 11, 3, 1), (37.5, "legendre", 5, 3, 20),
                                          (500., "spline", 11, 1, 1), (3000., "legendre", 11, 3, 1), (40., "Spline", 11, 5, 1),
                                          (100., "cubic", 11, 3, 1), (1e5, "legendre", 11, 3, 1), (0.5, "legendre", 3, 3, 2)]:
                cases.append(("sfs", wave, F[r], dw, meth, deg, k, mpb))
            cases.append(("sfs", wave[:40], F[r][:40], 2.0, "spline", 11, 3, 0))
            cases.append(("sfs", wave, F[r], -1.0, "legendre", 11, 3, 1))
            cases.append(("sfs", wave[:3], np.r_[np.nan, F[r][1:3]], 1.0, "legendre", 11, 3, 1))
            cases.append(("sfs", wave[:9], F[r][:10], 1.0, "legendre", 11, 3, 1))
            sub = slice(int(rng.integers(0, 9000)), None)
            x = np.nan_to_num(F[r][sub][:2500])
            for sig in [0.3, 0.85, 1.2, 4.0, 11.0]:
                cases.append(("dgr", wave[sub][:2500], x, np.array([sig]), True))
            cases.append(("dgr", wave[sub][:600], F[r][sub][:600], np.array([2.0]), True))
            cases.append(("dgr", wave[sub][:300], x[:300], np.abs(rng.normal(1.2, 0.8, 300)), False))
    for lib in LIBS:
        with fits.open(lib) as hd:
            spec = np.asarray(hd[0].data, float); hh = hd[0].header
        wl = hh["CRVAL1"] + hh["CDELT1"] * (np.arange(spec.shape[1]) + 1 - hh["CRPIX1"])
        for j in range(spec.shape[0]):
            cases.append(("dgr", wl, spec[j], np.array([rng.uniform(0.6, 5.0)]), True))
            cases.append(("dgr", wl[4000:4200], spec[j][4000:4200], np.linspace(0.2, 3.0, 200), False))
            cases.append(("sfs", wl, spec[j], 200.0, "legendre", 11, 3, 1))
    cases.append(("dgr", np.r_[1.0], np.r_[2.0], np.array([3.0]), True))
    cases.append(("dgr", np.arange(30.), np.arange(30.), np.array([2.0]) * np.ones(20), False))
    cases.append(("dgr", np.arange(5.), np.arange(5.), np.array([20.0]), True))
    want, blob = [], []
    for c in cases:
        try:
            with warnings.catch_warnings(record=True) as wr:
                warnings.simplefilter("always")
                if c[0] == "sfs":
                    _, wv, sp, dw, meth, deg, k, mpb = c
                    t, xn, yn = sfs(wv, sp, dw, method=meth, degree=deg, spline_k=k, min_points_bin=mpb, return_nodes=True)
                    want.append(f"{hx(t)} {hx(xn)} {hx(yn)}")
                else:
                    _, wv, sp, sig, scal = c
                    out = dgr(wv, sp, float(sig[0]) if scal else sig, verbose=False)
                    nw = sum(1 for x in wr if "fft convolution" in str(x.message))
                    want.append(f"{hx(out)} {nw}")
        except Exception as e:
            want.append(f"{type(e).__name__}: {e}")
        if c[0] == "sfs":
            _, wv, sp, dw, meth, deg, k, mpb = c
            blob.append(np.r_[0, wv.size, sp.size, dw, METHODS.index(meth), deg, k, mpb, wv, sp].astype("<f8").tobytes())
        else:
            _, wv, sp, sig, scal = c
            blob.append(np.r_[1, wv.size, sp.size, sig.size, float(scal), wv, sp, sig].astype("<f8").tobytes())
    with native_driver(None, DRIVER) as run:
        got = run(b"".join(blob)).decode().splitlines()
    if len(got) != len(want): print("MISMATCH count", len(got), len(want)); sys.exit(1)
    for i, (gg, w) in enumerate(zip(got, want)):
        if gg != w:
            print("MISMATCH", i, cases[i][0], [x for x in cases[i][3:] if np.isscalar(x)], "\n rust:", gg[:300], "\n py:  ", w[:300]); sys.exit(1)
    ns = sum(c[0] == "sfs" for c in cases); errs = sum(w.split(":")[0].endswith("Error") for w in want)
    ok_s = sum(1 for c, w in zip(cases, want) if c[0] == "sfs" and not w.split(":")[0].endswith("Error"))
    ok_d = sum(1 for c, w in zip(cases, want) if c[0] == "dgr" and not w.split(":")[0].endswith("Error"))
    print(f"stddev_fit_spectrum {ns} calls ({ok_s} fits), downgrade_resolution {len(cases) - ns} calls ({ok_d} convolutions) (real SFrame fibres, DESI templates); "
          f"all outputs, nodes, warning counts and {errs} errors bitwise identical")


DRIVER = r"""
use std::io::{Read, Write};
fn hx(a: &[f64]) -> String { a.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
 let methods = ["legendre", "spline", "Spline", "cubic"]; let mut o = String::new(); let mut i = 0;
 while i < v.len() {
  let line = if v[i] == 0.0 {
   let (nw, ns, dw, m, deg, k, mpb) = (v[i+1] as usize, v[i+2] as usize, v[i+3], methods[v[i+4] as usize], v[i+5] as i64, v[i+6] as i64, v[i+7] as usize); i += 8;
   let wv = &v[i..i+nw]; i += nw; let sp = &v[i..i+ns]; i += ns;
   lvmdap_rs::legendre::stddev_fit_spectrum(wv, sp, dw, m, deg, k, 0.0, mpb).map(|(t, x, y)| format!("{} {} {}", hx(&t), hx(&x), hx(&y)))
  } else {
   let (nw, ns, ng, scal) = (v[i+1] as usize, v[i+2] as usize, v[i+3] as usize, v[i+4] != 0.0); i += 5;
   let wv = &v[i..i+nw]; i += nw; let sp = &v[i..i+ns]; i += ns; let sg = &v[i..i+ng]; i += ng;
   lvmdap_rs::signal_conv::downgrade_resolution(wv, sp, sg, scal).map(|(x, w)| format!("{} {}", hx(&x), w))
  };
  o.push_str(&line.unwrap_or_else(|e| e)); o.push('\n');
 }
 std::io::stdout().write_all(o.as_bytes()).unwrap(); }
"""

if __name__ == "__main__":
    main()
