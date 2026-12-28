"""Replay of dap_clean_st_mw.write_clean_frame (src/clean_frame_write.rs) against the pinned function.

The pinned function is extracted by AST. The inputs are the four real binned SFrames (read-only), with:
- the DAP pointing tables from their SLITMAP (science, fibstatus 0) and the header EXPOSURE;
- cleaned flux and errors (scaled real flux; NaN, zero and negative errors, which give IVAR 0);
- ny_range / nx_range slices (None, start/stop, negative, stepped);
- a copy with an ERROR extension added;
- the error paths: exposure mismatch, fibre-order mismatch, wavelength mismatch, missing IVAR/ERROR.

Compared: the output files byte for byte, or the exception text.
"""
import glob, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def lit(s):
    if s is None:
        return "None"
    o = lambda v: "None" if v is None else f"Some({int(v)})"
    s = tuple(s) + (None,) * (3 - len(s))
    return f"Some(PySlice{{start:{o(s[0])},stop:{o(s[1])},step:{o(s[2])}}})"


def main():
    ref = sys.argv[1]
    g = {"np": np, "fits": fits}
    reference(ref, "lvmdap/_cmdline/dap_clean_st_mw.py", {"write_clean_frame"}, g)
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    frames = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    # a copy with ERROR and without IVAR, and one without both
    with fits.open(frames[0]) as h:
        err = np.where(h["IVAR"].data > 0, 1 / np.sqrt(np.where(h["IVAR"].data > 0, h["IVAR"].data, 1)), np.nan).astype(np.float32)
        hl = fits.HDUList([x.copy() for x in h if x.name != "IVAR"]); hl.append(fits.ImageHDU(err, name="ERROR")); hl.writeto(tmp / "err.fits")
        fits.HDUList([x.copy() for x in h if x.name != "IVAR"]).writeto(tmp / "noerr.fits")
    sources = frames + [str(tmp / "err.fits"), str(tmp / "noerr.fits")]
    gen = np.random.default_rng(20261229)
    cases = []
    for si, src in enumerate(sources):
        with fits.open(src) as h:
            slit = h["SLITMAP"].data; img = h["FLUX"].data.astype(float); ncol = img.shape[1]
            hdr = h["FLUX"].header if "CRVAL1" in h["FLUX"].header else h[0].header
            full = hdr["CRVAL1"] + np.arange(ncol) * hdr["CDELT1"]
            expo = h[0].header.get("EXPOSURE", h[0].header.get("EXPNUM"))
        variants = [(None, None, None), ((0, 60), (100, 9000), None), ((-50, None), (None, None, 2), None), (None, (5000, -10), "expo"),
                    (None, None, "order"), (None, (100, 9000), "wave")] if si < 4 else [(None, (2000, 2600), None)]
        for ny, nx, bad in variants:
            cand = np.arange(len(slit))
            if ny is not None:
                cand = cand[slice(*ny)]
            rows = cand[(slit["targettype"][cand] == "science") & (slit["fibstatus"][cand] == 0)]
            cols = np.arange(ncol)
            if nx is not None:
                cols = cols[slice(*nx)]
            fid = np.asarray(slit["fiberid"][rows], dtype=np.int64)
            ex = np.full(len(rows), float(expo))
            if bad == "expo":
                ex[0] += 1
            if bad == "order":
                fid = fid[::-1].copy()
            wave = full[cols] + gen.uniform(-1e-6, 1e-6, len(cols)) * abs(full[1] - full[0])
            if bad == "wave":
                wave = wave[:-1]
            fl = img[np.ix_(rows, cols)] * gen.uniform(0.8, 1.2) - 0.01 * gen.random((len(rows), len(cols)))
            er = np.abs(fl) * 0.05 + 0.01
            er[gen.random(er.shape) < 0.01] = np.nan; er[gen.random(er.shape) < 0.01] = 0.0; er[gen.random(er.shape) < 0.005] = -1.0
            fl[gen.random(fl.shape) < 0.005] = np.nan
            k = len(cases)
            dst = tmp / f"py{k}.fits"
            import astropy.table as at
            pt = at.Table({"exposure": ex, "fiberid": fid})
            try:
                g["write_clean_frame"](src, dst, pt, fl, er, wave, nx, ny)
                want = "@@OK"
            except Exception as e:
                want = f"@@E {type(e).__name__}: {e}"
            if fl.size:
                fl.tofile(tmp / f"f{k}.bin"); er.tofile(tmp / f"e{k}.bin")
            np.asarray(wave).tofile(tmp / f"w{k}.bin")
            cases.append(dict(src=src, ny=ny, nx=nx, ex=ex, fid=fid, nr=fl.shape[0], nc=fl.shape[1], want=want))
    code = [r"""
use lvmdap_rs::clean_frame_write::{write_clean_frame, PySlice};
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).map(|b| b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()).unwrap_or_default() }
fn rows(v:&[f64], nf:usize, nw:usize)->Vec<Vec<f64>>{ (0..nf).map(|r| v[r*nw..(r+1)*nw].to_vec()).collect() }
fn main(){
"""]
    for k, c in enumerate(cases):
        code.append(f"""{{ println!("@@CASE"); let f = rows(&rd("{tmp}/f{k}.bin"),{c['nr']},{c['nc']}); let e = rows(&rd("{tmp}/e{k}.bin"),{c['nr']},{c['nc']}); let w = rd("{tmp}/w{k}.bin");
 match write_clean_frame("{c['src']}", "{tmp}/rs{k}.fits", &[{",".join(repr(float(x)) for x in c['ex'])}], &[{",".join(str(int(x)) for x in c['fid'])}], &f, &e, &w, {lit(c['nx'])}, {lit(c['ny'])}) {{
   Ok(()) => println!("@@OK"), Err(x) => println!("@@E {{x}}") }} }}
""")
    code.append('println!("@@END"); }')
    with native_driver(None, "".join(code)) as run:
        out = run(b"").decode()
    blocks = out.split("@@CASE")[1:]
    assert len(blocks) == len(cases)
    nbad = 0; nfile = 0
    for k, (blk, c) in enumerate(zip(blocks, cases)):
        got = [l for l in blk.split("@@END")[0].splitlines() if l.startswith("@@")][0]
        ok = got == c["want"]
        if ok and got == "@@OK":
            a, b = (tmp / f"rs{k}.fits").read_bytes(), (tmp / f"py{k}.fits").read_bytes()
            ok = a == b
            if not ok:
                d = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
                print(f"   files differ: sizes {len(a)}/{len(b)}, first byte {d}")
            nfile += ok
        print(f"case {k} {Path(c['src']).name} ny={c['ny']} nx={c['nx']}: {'ok' if ok else 'DIFF'} {c['want']}")
        if not ok:
            print(f"   rs {got}\n   py {c['want']}")
        nbad += not ok
    shutil.rmtree(tmp, ignore_errors=True)
    assert nbad == 0, f"{nbad} mismatches"
    print(f"dap_clean_st_mw.write_clean_frame: {len(cases)} cases on the 4 real binned SFrames and 2 extension variants "
          f"({nfile} output files byte-identical); exceptions identical")


if __name__ == "__main__":
    main()
