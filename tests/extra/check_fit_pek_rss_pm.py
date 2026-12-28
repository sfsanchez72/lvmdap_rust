"""Replay of pek_tools_PM_dependent.fit_pek_rss (src/pek_pm_fit.rs) on real LVM fibres.

The inputs are built as in check_fit_pek_rss.py. Per binned SFrame: a batch of eight fibres (bright to faint
Halpha) with real FLUX, IVAR errors, MASK and LSF (sigma). The PM and NP tables come from the spectra (integrated
fluxes, centroid velocities, LSF-based widths, EW from the real continuum) and include NaN entries and a missing PM
line. Option sets:
- spectrum and catalogue LSF;
- default and wide tolerances; verbose output;
- max_nfev 3 (unconverged fits) and 0 (the caught ValueError);
- a large min_valid_pixels, a small fit_padding, no bad-pixel mask;
- validation errors (a negative tolerance, a missing catalogue LSF).
Compared bit for bit: every PEK column, the model and the printed text.

usage: python3 check_fit_pek_rss_pm.py REF BINNED_ROOT
"""
import collections
import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402
from check_step3_refine import enc_table, enc_s  # noqa: E402
import check_batch8_audit as B  # noqa: E402
import check_fit_pek_rss as F  # noqa: E402

C = 299792.458
IDS, WL = F.IDS, F.WL
OPTS = [
    dict(lsf="spec"),
    dict(lsf="cat", verbose=True, velocity_tolerance=40.0, dispersion_tolerance=0.6),
    dict(lsf="spec", max_nfev=3, min_valid_pixels=30, verbose=True),
    dict(lsf="spec", fit_padding=8.0, nobad=True, velocity_tolerance=15.0),
    dict(lsf="spec", velocity_tolerance=-1.0),
    dict(lsf="none"),
    dict(lsf="spec", max_nfev=0),
]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.pek_tools as P
    import lvmdap.pek_tools_PM_dependent as PM
    stream, want, stats = [], [], collections.Counter()
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float) * 1e16; iv = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float) / 2.355
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1)), np.nan) * 1e16
        core = np.abs(wl - 6565) < 25
        order = np.argsort(-np.nan_to_num(np.nansum(np.where(mask[:, core], 0, fl[:, core]), axis=1)))
        fibs = [int(order[k]) for k in (0, 1, 2, 4, 8, 16, 40, 90)]
        n = len(fibs)
        keys = [P._line_key(dict(id=i, wl=w)) for i, w in zip(IDS, WL)]

        def table(suffix, shift, scale, drop):
            t = Table()
            t["id"] = np.array([f"{fi}.{f}" for f in fibs])
            for k, key in enumerate(keys):
                if (k, suffix) in drop:
                    continue
                cols = {f: [] for f in ("flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW")}
                for q, fib in enumerate(fibs):
                    sel = np.abs(wl - WL[k]) < 4
                    w8 = np.where(mask[fib][sel], 0, fl[fib][sel])
                    flux = float(np.nansum(w8)) * scale
                    with np.errstate(invalid="ignore", divide="ignore"):
                        v = (np.nansum(w8 * wl[sel]) / np.nansum(w8) - WL[k]) / WL[k] * C
                    v = float(np.clip(v, -150, 150)) + shift if np.isfinite(v) else np.nan
                    d = float(np.interp(WL[k], wl, lsf[fib])) * (1.2 + 0.05 * shift / 10)
                    cont = float(np.nanmedian(np.where(mask[fib], np.nan, fl[fib])[np.abs(wl - WL[k]) < 60]))
                    vals = dict(flux=flux, e_flux=float(np.sqrt(np.nansum(ef[fib][sel] ** 2))), vel=v, e_vel=8.0 + q, disp=d,
                                e_disp=0.08 * d, EW=-flux / cont if cont else np.nan, e_EW=0.1)
                    if (q + k) % 7 == 3: vals["flux"] = np.nan  # noqa: E701
                    if (q + 2 * k) % 9 == 5: vals["EW"] = np.nan  # noqa: E701
                    for f in cols: cols[f].append(vals[f])  # noqa: E701
                for f, v in cols.items():
                    t[f"{f}_{key}{suffix}"] = v
            return t
        tab_pm = table("_pm", 3.0, 0.97, {(6, "_pm")})
        tab_fe = table("", -2.0, 1.02, set())
        vel_interp = np.where(np.arange(n) % 3 == 0, np.nan, 10.0 * np.arange(n) - 20)
        vel_interp[0] = 4.0
        disp_interp = np.full(n, 1.3); disp_interp[5] = np.nan; disp_interp[2] = 2.1
        for oi, o in enumerate(OPTS):
            cat = Table({"id": np.array(IDS), "wl": np.array(WL)})
            if o["lsf"] == "cat":
                cat["lsf"] = np.array([float(np.interp(w, wl, lsf[fibs[0]])) for w in WL])
            kw = {k: o[k] for k in ("velocity_tolerance", "dispersion_tolerance", "fit_padding", "max_nfev", "min_valid_pixels", "verbose") if k in o}
            if o["lsf"] == "spec":
                kw["lsf_spectrum"] = lsf[fibs]
            if not o.get("nobad"):
                kw["bad_pixel_mask"] = mask[fibs]
            stream += [fi, oi] + fibs + list(vel_interp) + list(disp_interp) + enc_table(cat) + enc_table(tab_pm) + enc_table(tab_fe)
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    res, model = PM.fit_pek_rss(fl[fibs], ef[fibs], vel_interp, disp_interp, cat, tab_pm, tab_fe, wl=wl, **kw)
            except ValueError as exc:
                want += [1.0] + enc_s(str(exc)); stats["ValueError"] += 1; continue  # noqa: E702
            want += [0.0] + enc_table(res) + list(np.ravel(model)) + enc_s(buf.getvalue())
            stats[f"opt{oi}"] += 1
            stats["filled line values"] += sum(int(np.isfinite(res[f"flux_{k}_pek"]).sum()) for k in keys)
            stats["finite uncertainties"] += sum(int(np.isfinite(res[f"e_flux_{k}_pek"]).sum()) for k in keys)
    os.environ["FRAMES"] = "|".join(map(str, B.frames(root)))
    driver = F.DRIVER.split("    let strong = vec!")[0].replace("use lvmdap_rs::pek_tools::*;", "use lvmdap_rs::pek_tools::*; use lvmdap_rs::pek_pm_fit::*;") + DRIVER_TAIL
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        os.environ["OUT"] = f"{d}/out.bin"
        with native_driver(None, driver) as run:
            run(np.asarray(stream, float).tobytes())
        got = np.frombuffer(Path(f"{d}/out.bin").read_bytes(), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch: sizes", got.size, want.size, "words", badw.size, [(int(i), got[i], want[i]) for i in badw[:6]])
        print("FAIL"); sys.exit(1)
    print(f"pek_tools_PM_dependent.fit_pek_rss {dict(stats)}: {want.size} values bit-exact")
    print("PASS")


DRIVER_TAIL = r"""
    let mut r = R { v, i: 0 }; let mut out: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let fi = r.n(); let oi = r.n();
        let fibs: Vec<usize> = (0..8).map(|_| r.n()).collect(); let n = fibs.len();
        let vi = r.vec(n); let di = r.vec(n);
        let cat = r.table(); let tab_pm = r.table(); let tab_fe = r.table();
        let (wl, fl, ef, mask, lsf) = &data[fi];
        let mut o = PekPmOptions::default();
        match oi {
            1 => { o.verbose = true; o.velocity_tolerance = 40.0; o.dispersion_tolerance = 0.6; }
            2 => { o.max_nfev = 3; o.min_valid_pixels = 30; o.verbose = true; }
            3 => { o.fit_padding = 8.0; o.velocity_tolerance = 15.0; }
            4 => { o.velocity_tolerance = -1.0; }
            6 => { o.max_nfev = 0; }
            _ => {}
        }
        if oi != 1 && oi != 5 { o.lsf_spectrum = Some(fibs.iter().map(|&f| lsf[f].clone()).collect()); }
        if oi != 3 { o.bad_pixel_mask = Some(fibs.iter().map(|&f| mask[f].clone()).collect()); }
        let gas: Vec<Vec<f64>> = fibs.iter().map(|&f| fl[f].clone()).collect();
        let err: Vec<Vec<f64>> = fibs.iter().map(|&f| ef[f].clone()).collect();
        let _ = n;
        // the printed text goes to stdout in the port; capture it through a pipe-free buffer: rerun with gag
        let printed = capture(|| fit_pek_rss_pm(&gas, &err, &vi, &di, &cat, &tab_pm, &tab_fe, wl, &o));
        match printed.0 {
            Err(PekError::Value(m)) => { out.push(1.0); put_s(&mut out, &m); }
            Err(e) => panic!("{e:?}"),
            Ok((res, model)) => {
                out.push(0.0); put_table(&mut out, &res);
                for row in &model { out.extend(row); }
                put_s(&mut out, &printed.1);
            }
        }
    }
    std::fs::write(std::env::var("OUT").unwrap(), out.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
/// Run `f` with fd 1 redirected to a temporary file; returns its result and the text it printed.
fn capture<T>(f: impl FnOnce() -> T) -> (T, String) {
    use std::os::unix::io::AsRawFd;
    std::io::stdout().flush().unwrap();
    let path = format!("{}.cap", std::env::var("OUT").unwrap());
    let file = std::fs::File::create(&path).unwrap();
    extern "C" { fn dup(fd: i32) -> i32; fn dup2(a: i32, b: i32) -> i32; fn close(fd: i32) -> i32; }
    let saved = unsafe { dup(1) };
    unsafe { dup2(file.as_raw_fd(), 1) };
    let r = f();
    std::io::stdout().flush().unwrap();
    unsafe { dup2(saved, 1); close(saved); }
    (r, std::fs::read_to_string(&path).unwrap())
}
"""

if __name__ == "__main__":
    main()
