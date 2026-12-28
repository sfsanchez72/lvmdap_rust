"""Replay of dap_tools.plot_rss_spectrum_colored (src/plot_rss_colored.rs) against the pinned function.

The pinned module is imported with the matplotlib stub (mpl_stub), as in the other dap_tools replays. The function
never draws: `Normalize` and `LineCollection` are not imported by dap_tools, so every call that passes the argument
checks ends with NameError. Inputs: the FLUX and WAVE of the four real binned SFrames (whole RSS, fibre and
wavelength subsets, NaN-masked pixels), with both mean methods and several percentiles. Error paths: 1-D and 3-D
rss, wave length mismatch, unknown mean_method, percentiles outside [0, 100] or NaN, one or three percentiles,
all-NaN and empty RSS.
Compared: the exception type and text.
"""
import glob, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import mpl_stub; mpl_stub.install()
    from lvmdap import dap_tools
    assert Path(dap_tools.__file__).resolve().is_relative_to(Path(ref).resolve())
    f = dap_tools.plot_rss_spectrum_colored
    mpl_stub.arm()
    cases = []
    for p in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            flux = np.asarray(h["FLUX"].data, float); wave = np.asarray(h["WAVE"].data, float)
        flux = np.where(np.asarray(fits.getdata(p, "MASK")) > 0, np.nan, flux)
        cases += [(wave, flux, (2, 99.5), "median"), (wave, flux[:10, 2000:3000], (5, 95), "mean"), (wave[2000:3000], flux[:10, 2000:3000], (5, 95), "mean"),
                  (wave[:500], flux[:, :500], (0, 100), "median"), (wave, flux, (2, 150), "median"), (wave, flux, (np.nan, 50), "mean"),
                  (wave, flux, (50,), "median"), (wave, flux, (1, 2, 3), "median"), (wave, flux, (2, 99.5), "max"),
                  (wave, flux[0], (2, 99.5), "median"), (wave, flux[None, :3], (2, 99.5), "median"), (wave[:-1], flux, (2, 99.5), "median"),
                  (wave, np.full_like(flux[:4], np.nan), (2, 99.5), "median"), (wave, flux[:0], (2, 99.5), "mean"),
                  (wave[:0], flux[:, :0], (2, 99.5), "median"), (wave[:0], flux[:, :0], (2, 150), "median")]
    want, code = [], ["use lvmdap_rs::plot_rss_colored::plot_rss_spectrum_colored as f;\nfn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }\nfn main(){\n"]
    import tempfile, os, shutil
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    for k, (w, r, pc, mm) in enumerate(cases):
        try:
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    f(w, r, percentile=pc, mean_method=mm)
            want.append("no exception")
        except Exception as e:
            want.append(f"{type(e).__name__}: {e}")
        np.ascontiguousarray(r, float).tofile(tmp / f"r{k}.bin")
        code.append(f'println!("{{}}", f({np.size(w)}, &[{",".join(str(s) for s in np.shape(r))}], &rd("{tmp}/r{k}.bin"), &[{",".join(repr(float(x)) + "_f64" if np.isfinite(x) else "f64::NAN" for x in pc)}], "{mm}"));\n')
    code.append("}\n")
    with native_driver(None, "".join(code)) as run:
        got = run(b"").decode().splitlines()
    shutil.rmtree(tmp, ignore_errors=True)
    bad = [(k, g, w) for k, (g, w) in enumerate(zip(got, want)) if g != w]
    for k, g, w in bad:
        print(f"case {k}: rs {g!r} py {w!r}")
    kinds = sorted(set(want))
    assert len(got) == len(want) and not bad, f"{len(bad)} mismatches"
    print(f"dap_tools.plot_rss_spectrum_colored: {len(cases)} calls on the 4 real binned SFrames identical; outcomes: " + "; ".join(kinds))


if __name__ == "__main__":
    main()
