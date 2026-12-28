"""Replay of the Rust port of lvmdap.dap_tools.load_LVMSIM_rss against the pinned reference.

Inputs are simulator-style RSS files (TARGET, SKY and optional ERR images) built from a real binned SFrame:
- TARGET is the frame's FLUX, SKY its SKY, and ERR is 1/sqrt(IVAR) (inf where IVAR = 0), as float32 or float64;
- the wavelength axis is a 400-column subset or the full 12401 columns, with CRVAL1/CDELT1 in metres (m2a=1e10),
  in Angstrom, or as integers.
Python and Rust read the same files. Cases cover:
- the ERR fallback 3*nanstd(|flux|), with and without injected NaNs (every 97th pixel);
- nx_range/ny_range trimming (negative, reversed and over-long bounds);
- m2a and flux_scale as int or float;
- errors: missing TARGET/SKY extensions, a missing CRVAL1 keyword and a missing file.
Compared: the wavelength, flux and error arrays (dtype, shape, bits), the TARGET and primary headers
(Header.tostring()), stdout, and the exception class.

usage: python3 check_load_lvmsim_rss.py REF BINNED_SFRAME.fits
"""
import contextlib
import hashlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference  # noqa: E402

DRIVER = r'''
use std::io::BufRead;
use lvmdap_rs::lvmsim_rss::{load_lvmsim_rss, Arr2, PyNum, Wl};
fn num(s: &str) -> PyNum { if s.contains('.') || s.contains('e') { PyNum::F(s.parse().unwrap()) } else { PyNum::I(s.parse().unwrap()) } }
fn rng(a: &str, b: &str) -> Option<(i64, i64)> { if a == "-" { None } else { Some((a.parse().unwrap(), b.parse().unwrap())) } }
fn arr(a: &Arr2) -> String {
    match a {
        Arr2::F32 { shape, data } => format!("float32|{}x{}|{}", shape.0, shape.1, data.iter().map(|x| format!("{:08x}", x.to_bits())).collect::<String>()),
        Arr2::F64 { shape, data } => format!("float64|{}x{}|{}", shape.0, shape.1, data.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<String>()),
    }
}
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        match load_lvmsim_rss(std::path::Path::new(a[0]), num(a[1]), num(a[2]), rng(a[3], a[4]), rng(a[5], a[6])) {
            Ok(r) => {
                let wl = match &r.wl { Wl::I64(v) => format!("int64|{}", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")),
                                       Wl::F64(v) => format!("float64|{}", v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<String>()) };
                println!("OK\x1e{}\x1e{}\x1e{}\x1e{}\x1e{}\x1e{}", wl, arr(&r.flux), arr(&r.eflux), r.hdr.tostring().unwrap(), r.hdr0.tostring().unwrap(), r.log.replace('\n', "\\n"));
            }
            Err(e) => println!("ERR\x1e{}", e.split(':').next().unwrap()),
        }
    }
}
'''


def arr(a):
    a = np.asarray(a)
    dt = str(a.dtype)
    if a.dtype.kind == "f":
        a = a.astype(a.dtype.newbyteorder("="))
        bits = "".join(f"{v:08x}" if a.dtype.itemsize == 4 else f"{v:016x}" for v in a.ravel().view(np.uint32 if a.dtype.itemsize == 4 else np.uint64))
        return f"{dt}|{'x'.join(map(str, a.shape))}|{bits}"
    return f"{dt}|{','.join(str(int(v)) for v in a)}"


def wlrepr(a):
    a = np.asarray(a)
    if a.dtype.kind == "f":
        return f"{a.dtype}|" + "".join(f"{v:016x}" for v in a.astype("<f8").view(np.uint64))
    return f"{a.dtype}|{','.join(str(int(v)) for v in a)}"


def main():
    ref, frame = sys.argv[1], sys.argv[2]
    ns = reference(ref, "lvmdap/dap_tools.py", {"load_LVMSIM_rss"}, {"np": np, "fits": fits, "print": print})
    with fits.open(frame) as h:
        sci = np.asarray(h["SLITMAP"].data["targettype"]) == "science"
        flux = np.array(h["FLUX"].data, dtype=np.float32)
        ivar = np.array(h["IVAR"].data, dtype=np.float32)
        sky = np.array(h["SKY"].data, dtype=np.float32)
        wave = np.array(h["WAVE"].data, dtype=np.float64)
        hdr0 = h[0].header.copy()
    with np.errstate(divide="ignore"):
        err = (1 / np.sqrt(ivar)).astype(np.float32)
    print(f"frame {Path(frame).name}: FLUX {flux.shape}, NaN {int(np.isnan(flux).sum())}, wave {wave[0]}..{wave[-1]}")
    c0 = 6000
    with tempfile.TemporaryDirectory() as tmp:
        def make(name, cols=slice(c0, c0 + 400), dtype=np.float32, with_err=True, with_sky=True, with_target=True,
                 crval=None, cdelt=None, drop_crval=False, nan=False):
            p = Path(tmp) / f"{name}.fits"
            w = wave[cols]
            h1 = fits.Header()
            h1["CRVAL1"] = (w[0] * 1e-10 if crval is None else crval, "first wavelength")
            h1["CDELT1"] = ((w[1] - w[0]) * 1e-10 if cdelt is None else cdelt, "step")
            if drop_crval:
                del h1["CRVAL1"]
            h0 = fits.Header()
            for k in ("TELESCOP", "EXPOSURE", "OBJECT", "MJD"):
                if k in hdr0:
                    h0[k] = hdr0[k]
            hdus = [fits.PrimaryHDU(header=h0)]
            if with_target:
                t = flux[sci][:, cols].astype(dtype)
                if nan:
                    t.ravel()[::97] = np.nan
                hdus.append(fits.ImageHDU(t, header=h1, name="TARGET"))
            if with_sky:
                hdus.append(fits.ImageHDU(sky[sci][:, cols], name="SKY"))
            if with_err:
                hdus.append(fits.ImageHDU(err[sci][:, cols].astype(dtype), name="ERR"))
            fits.HDUList(hdus).writeto(p)
            return str(p)

        F = {
            "f32_err": make("f32_err"), "f32_noerr": make("f32_noerr", with_err=False),
            "f64_err": make("f64_err", dtype=np.float64), "f64_noerr": make("f64_noerr", dtype=np.float64, with_err=False),
            "full_noerr": make("full_noerr", cols=slice(None), with_err=False), "full_err": make("full_err", cols=slice(None)),
            "angstrom": make("angstrom", crval=float(wave[c0]), cdelt=0.5), "intwcs": make("intwcs", crval=3600, cdelt=2),
            "nosky": make("nosky", with_sky=False),
            "f32_nan": make("f32_nan", with_err=False, nan=True), "f64_nan": make("f64_nan", dtype=np.float64, with_err=False, nan=True),
            "full_nan": make("full_nan", cols=slice(None), with_err=False, nan=True), "notarget": make("notarget", with_target=False),
            "nocrval": make("nocrval", drop_crval=True), "missing": str(Path(tmp) / "missing.fits"),
        }
        D = (None, None)
        cases = [(k, "1e10", "1e16", None, None) for k in F]
        cases += [("angstrom", "1", "1e16", None, None), ("intwcs", "1", "1e16", None, None), ("intwcs", "10", "1", None, None),
                  ("intwcs", "1.5", "1e16", None, None), ("f32_err", "1e10", "1", None, None), ("f32_noerr", "1e10", "1e20", None, None)]
        for nx, ny in (((10, 50), None), (None, (5, 20)), ((10, 50), (5, 20)), ((-30, -2), (-10, 200)), ((50, 10), (3, 1)), ((0, 9999), None)):
            cases += [("f32_err", "1e10", "1e16", nx, ny), ("intwcs", "1", "1e16", nx, ny), ("f64_noerr", "1e10", "1e16", nx, ny)]
        want = []
        for name, m2a, fs, nx, ny in cases:
            out = io.StringIO()
            pn = lambda s: float(s) if ("." in s or "e" in s) else int(s)  # noqa: E731
            try:
                with contextlib.redirect_stdout(out):
                    r = ns["load_LVMSIM_rss"](F[name], m2a=pn(m2a), flux_scale=pn(fs), ny_range=list(ny) if ny else None,
                                              nx_range=list(nx) if nx else None)
                want.append("\x1e".join(["OK", wlrepr(r[0]), arr(r[1]), arr(r[2]), r[3].tostring(), r[4].tostring(),
                                         out.getvalue().replace("\n", "\\n")]))
            except Exception as e:  # noqa: BLE001
                want.append(f"ERR\x1e{type(e).__name__}")
        dash = lambda r: ("-", "-") if r is None else r  # noqa: E731
        lines = [f"{F[n]}\t{m}\t{f}\t{dash(ny)[0]}\t{dash(ny)[1]}\t{dash(nx)[0]}\t{dash(nx)[1]}" for n, m, f, nx, ny in cases]
        with native_driver(None, DRIVER) as run:
            got = run(("\n".join(lines) + "\n").encode()).decode().split("\n")[:-1]
    bad = 0
    labels = ["status", "wl", "flux", "eflux", "hdr", "hdr0", "stdout"]
    for (name, m2a, fs, nx, ny), w, g in zip(cases, want, got):
        ok = g == w
        bad += not ok
        f = w.split("\x1e")
        desc = f[1] if f[0] == "ERR" else (f"wl {f[1].split('|')[0]} flux {f[2].split('|')[0]} {f[2].split('|')[1]} "
                                           f"eflux {f[3].split('|')[0]} sha {hashlib.sha256(w.encode()).hexdigest()[:12]}")
        print(f"  {name} m2a={m2a} scale={fs} nx={nx} ny={ny}: {'ok' if ok else 'MISMATCH'} {desc}")
        if not ok:
            for lab, a, b in zip(labels, w.split("\x1e"), g.split("\x1e")):
                if a != b:
                    print(f"    {lab}: py {a[:200]!r}\n    {lab}: rs {b[:200]!r}")
                    break
    print(f"load_LVMSIM_rss: {len(cases)} cases on real binned-frame spectra; arrays bit-identical, headers and stdout "
          f"identical; mismatches {bad}")
    sys.exit(1 if bad or len(got) != len(cases) else 0)


if __name__ == "__main__":
    main()
