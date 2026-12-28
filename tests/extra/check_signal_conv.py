"""Replay of np.convolve, scipy.signal.convolve(method='auto') (choose_conv_method/_fftconv_faster, fftconvolve,
np.convolve direct branch) and pyFIT3D stellar.convolve (src/signal_conv.rs) against NumPy 2.3.5 / scipy 1.17.0
and the pinned reference function, bit for bit. Real inputs: DESI RSP templates (desi-d48ts-obs-cl-4/-36) on their
native grid convolved with the norm.pdf kernels StPopSynt builds (sigma_inst values, kernel length = wavelength size,
as in _fit_sigma/non_linear_fit) and binned SFrame fibre spectra; plus kernels of every small_correlate size
(1..11), BLAS-dot sizes, all modes, swaps, length-1 inputs and the error branches."""
import glob, sys, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy import signal
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
LIBS = ["/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits", "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"]
MODES = ["full", "same", "valid"]


def hx(a): return ",".join("%016x" % v for v in np.asarray(a, np.float64).ravel().view(np.uint64))


def main():
    ref = sys.argv[1]
    g = {"np": np}
    reference(ref, "lvmdap/pyFIT3D/modelling/stellar.py", {"convolve"}, g)
    st_convolve = g["convolve"]
    rng = np.random.default_rng(4242)
    cases = []  # (kind, mode, a, b)
    for lib in LIBS:
        with fits.open(lib) as h:
            spec = np.asarray(h[0].data, float); hd = h[0].header
        wl = hd["CRVAL1"] + hd["CDELT1"] * (np.arange(spec.shape[1]) + 1 - hd["CRPIX1"])
        for j in range(spec.shape[0]):
            for sig in rng.choice([0.02, 0.5, 1.3, 2.7, 6.0], 2, replace=False):
                k = norm.pdf(wl, loc=wl[wl.size // 2], scale=sig)
                cases.append(("stellar", "same", spec[j], k))
            sub = spec[j][3000:3600]
            k = norm.pdf(wl[3000:3600], loc=wl[3300], scale=1.7)
            cases.append(("stellar", "same", sub, k))
    frames = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    for f in frames:
        with fits.open(f) as h:
            F = np.asarray(h["FLUX"].data, float)
        for r in rng.choice(F.shape[0], 3, replace=False):
            x = np.nan_to_num(F[r][::7][:1500])
            for nk in [1, 2, 3, 5, 8, 11, 12, 17, 40, 200]:
                k = np.exp(-0.5 * ((np.arange(nk) - (nk - 1) / 2) / max(nk / 5, 0.3)) ** 2)
                for m in MODES:
                    cases.append(("np", m, x, k)); cases.append(("np", m, k, x))
                    cases.append(("sig", m, x, k)); cases.append(("sig", m, k, x) if m != "same" or nk >= x.size else ("sig", m, x[:nk + 3], k))
            for n1, n2 in [(1, 1), (1, 9), (2, 2), (30, 30), (700, 650), (4000, 3), (2500, 1300), (6, 1)]:
                a = np.nan_to_num(F[r][:n1]); b = rng.normal(size=n2)
                for m in MODES:
                    cases.append(("np", m, a, b)); cases.append(("sig", m, a, b))
    with fits.open(frames[0]) as h:
        x = np.asarray(h["FLUX"].data, float)[5][:900]
    cases.append(("sig", "full", x, np.r_[np.nan, np.ones(600)]))
    with fits.open(frames[1]) as h:
        big = np.nan_to_num(np.asarray(h["FLUX"].data, float)[7])
    for n1, n2 in [(12401, 12401), (12401, 3000), (3000, 12401), (12401, 1), (8000, 7999), (12401, 640)]:
        for m in MODES:
            cases.append(("sig", m, big[:n1], rng.normal(size=n2)))
    cases.append(("sig", "same", np.r_[np.inf, big], rng.normal(size=9000)))
    cases.append(("sig", "full", big, np.r_[np.nan, rng.normal(size=9000)]))
    cases.append(("stellar", "same", x[:50], np.zeros(50)))
    want, blob, nfft = [], [], 0
    for kind, m, a, b in cases:
        a = np.ascontiguousarray(a, float); b = np.ascontiguousarray(b, float)
        with warnings.catch_warnings(record=True) as wr:
            warnings.simplefilter("always")
            try:
                if kind == "np": out = np.convolve(a, b, m); extra = ""
                elif kind == "sig":
                    meth = signal.choose_conv_method(*((b, a) if m == "valid" and a.size < b.size else (a, b)), mode=m)
                    nfft += meth == "fft"
                    out = signal.convolve(a, b, mode=m, method="auto"); extra = meth
                else: out = st_convolve(np.arange(a.size, dtype=float), a, b); extra = ""
                w = int(any(issubclass(x.category, RuntimeWarning) and "fft convolution" in str(x.message) for x in wr))
                want.append(f"{hx(out)} {extra} {w}" if kind == "sig" else hx(out))
            except Exception as e:
                want.append(f"{type(e).__name__}: {e}")
        blob.append(np.r_[{"np": 0, "sig": 1, "stellar": 2}[kind], MODES.index(m), a.size, b.size, a, b].astype("<f8").tobytes())
    with native_driver(None, DRIVER) as run:
        got = run(b"".join(blob)).decode().splitlines()
    if len(got) != len(want): print("MISMATCH count", len(got), len(want)); sys.exit(1)
    refused = 0
    for k, (gg, w) in enumerate(zip(got, want)):
        c = cases[k]
        if gg.startswith("Unsupported: scipy _sigtools._correlateND") and c[0] == "sig" and c[1] == "same" and c[2].size < c[3].size \
                and w.split()[1] == "direct":
            refused += 1; continue
        if gg != w:
            print("MISMATCH", k, cases[k][0], cases[k][1], cases[k][2].size, cases[k][3].size, "\n rust:", gg[:300], "\n py:  ", w[:300]); sys.exit(1)
    kinds = {kk: sum(1 for c in cases if c[0] == kk) for kk in ("np", "sig", "stellar")}
    print(f"signal_conv: {len(cases)} calls (np.convolve {kinds['np']}, signal.convolve auto {kinds['sig']} with {nfft} fft choices, "
          f"stellar.convolve {kinds['stellar']} on DESI templates), outputs, method choices, warnings and errors bitwise identical; "
          f"{refused} documented refusals (direct 'same' with volume shorter than kernel -> scipy _correlateND, not ported)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::signal_conv::*;
fn hx(a: &[f64]) -> String { a.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
 let modes = ["full", "same", "valid"]; let mut o = String::new(); let mut i = 0;
 while i < v.len() {
  let (kind, m, na, nb) = (v[i] as u8, modes[v[i+1] as usize], v[i+2] as usize, v[i+3] as usize); i += 4;
  let a = &v[i..i+na]; i += na; let k = &v[i..i+nb]; i += nb;
  let line = match kind {
   0 => np_convolve(a, k, m).map(|x| hx(&x)),
   1 => { let (vol, ker) = if m == "valid" && a.len() < k.len() { (k, a) } else { (a, k) };
          let meth = if fftconv_faster(vol.len(), ker.len(), m) { "fft" } else { "direct" };
          signal_convolve_auto(a, k, m).map(|(x, w)| format!("{} {} {}", hx(&x), meth, w as u8)) }
   _ => stellar_convolve(na, a, Some(k), 100).map(|x| hx(&x)),
  };
  o.push_str(&line.unwrap_or_else(|e| e)); o.push('\n');
 }
 std::io::stdout().write_all(o.as_bytes()).unwrap(); }
"""

if __name__ == "__main__":
    main()
