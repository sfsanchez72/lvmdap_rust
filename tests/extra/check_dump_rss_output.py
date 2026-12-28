"""Replay of pyFIT3D auto_ssp_tools.dump_rss_output and the identical modelling/auto_rsp_tools copy
(src/auto_ssp.rs) with the pinned pyFIT3D io.array_to_fits / write_img_header (astropy 7.2). Every FITS payload
is compared byte for byte after gunzip, with time.time() pinned in the reference namespace; the gzip container
holds the real-clock mtime of Python's gzip module.

Inputs are model arrays built from real binned SFrame fibres (org/model/joint/gas/residual/no-gas stacks, in
float64 and float32, 2-D and 3-D), the real wavelength grid as an ndarray and as a list, names with and without
'.gz', and two argv[0] values. A one-sample wavelength gives the reference IndexError."""
import glob, gzip, json, sys, tempfile, types
from copy import deepcopy
from datetime import datetime
from os.path import basename
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    ref = sys.argv[1]
    clock = types.SimpleNamespace(now=0.0)
    argv = types.SimpleNamespace(argv=["lvm-dap"])
    base = {"np": np, "fits": fits, "copy": deepcopy, "datetime": datetime, "sys": argv, "os": __import__("os"), "basename": basename,
            "time": types.SimpleNamespace(time=lambda: clock.now), "__n_models_params__": 9, "__FWHM_to_sigma__": 0,
            "__version__": "pyPipe3D v1.1.5"}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"get_data_from_fits", "array_to_fits", "write_img_header"}, base)
    fns = []
    for src in ("lvmdap/pyFIT3D/common/auto_ssp_tools.py", "lvmdap/modelling/auto_rsp_tools.py"):
        g = dict(base); reference(ref, src, {"dump_rss_output"}, g); fns.append(g["dump_rss_output"])
    f = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))[2]
    with fits.open(f) as h:
        F = np.nan_to_num(np.asarray(h["FLUX"].data, float))[:4, :2000] * 1e16; wave = np.asarray(h["WAVE"].data, float)[:2000]
    gen = np.random.default_rng(77)
    model = F[0] * gen.uniform(0.9, 1.1, F.shape[1])
    st2 = np.array([F[0], model, model + 0.1, F[0] - model, F[0] - model - 0.1, F[0] - 0.1])
    st3 = np.stack([st2, st2[::-1] * 0.5], axis=1)
    arrays = {"f8_2d": st2, "f4_2d": st2.astype(np.float32), "f8_3d": st3}
    tmp = Path(tempfile.mkdtemp(dir=__import__("os").environ.get("TMPDIR")))
    (tmp / "py").mkdir(); (tmp / "rs").mkdir()
    import os; os.chdir(tmp / "py")  # relative output names: FILENAME fits one card (no CONTINUE)
    code = ["use lvmdap_rs::{auto_ssp::dump_rss_output, pyfits::*}; use std::io::Read;",
            "fn main(){let mut b=Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();",
            f"std::env::set_current_dir({json.dumps(str(tmp / 'rs'))}).unwrap();",
            "let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(); let mut o=0usize;"]
    stream, want, k = [], [], 0
    for fi, fn in enumerate(fns):
        for an, arr in arrays.items():
            for wl_kind in ("nd", "list", "short"):
                for name in ("out_rss.fits", "out_rss.fits.gz"):
                    k += 1
                    argv.argv = [["lvm-dap"], ["/usr/bin/auto_ssp_elines_rnd_rss.py"]][k % 2]
                    now = [1766400000.25, 1766403600.0][k % 2]
                    clock.now = now
                    wl = wave if wl_kind == "nd" else (wave.tolist() if wl_kind == "list" else wave[:1])
                    target = f"{k}_{name}"
                    try:
                        fn(target, wl, arr)
                        p = target if target.endswith(".gz") else target + ".gz"
                        want.append(("ok", p))
                    except Exception as e:
                        want.append(("err", f"{type(e).__name__}: {e}"))
                    rs_t = f"{k}_{name}"
                    w = wave if wl_kind != "short" else wave[:1]
                    pix = "F32" if arr.dtype == np.float32 else "F64"
                    cast = ".iter().map(|&x| x as f32).collect()" if pix == "F32" else ".to_vec()"
                    stream += [w.size, *w, arr.size, *arr.ravel().astype(float)]
                    code.append(f"{{let nw=v[o] as usize; o+=1; let w=&v[o..o+nw]; o+=nw; let na=v[o] as usize; o+=1; let a=&v[o..o+na]; o+=na;"
                                f"let img=Image{{shape:vec!{list(arr.shape)},pixels:Pixels::{pix}(a{cast})}};"
                                f"match dump_rss_output({json.dumps(rs_t)}, w, {str(wl_kind == 'nd').lower()}, &img, {json.dumps(argv.argv[0])}, \"pyPipe3D v1.1.5\", {now!r}, {now!r}) {{"
                                f"Ok(p)=>println!(\"ok {{p}}\"), Err(e)=>println!(\"err {{e}}\")}}}}")
    longname = "x" * 70 + ".fits"
    code.append(f"{{let img=Image{{shape:vec![2,2],pixels:Pixels::F64(vec![1.0,2.0,3.0,4.0])}}; match dump_rss_output({json.dumps(longname)}, &[1.0,2.0], true, &img, \"lvm-dap\", \"v\", 0.0, 0.0) {{"
                "Ok(p)=>println!(\"ok {p}\"), Err(e)=>println!(\"err {e}\")}}")
    code.append("}")
    with native_driver(None, "\n".join(code)) as run:
        got = run(np.array(stream, "<f8").tobytes()).decode().splitlines()
    # documented refusal: a FILENAME value longer than one card (astropy writes CONTINUE cards)
    assert got[-1] == 'err Unsupported("long string value (CONTINUE cards)")', got[-1]
    got = got[:-1]
    if len(got) != len(want): print("MISMATCH count", len(got), len(want)); sys.exit(1)
    nok = 0
    for (kind, val), g_ in zip(want, got):
        if kind == "err":
            if g_ != f"err {val}": print("MISMATCH error", g_, "| py:", val); sys.exit(1)
            continue
        if g_ != f"ok {val}": print("MISMATCH", g_, val); sys.exit(1)
        a, b = gzip.open(tmp / "py" / val).read(), gzip.open(tmp / "rs" / g_[3:]).read()
        if a != b:
            i = next(j for j in range(min(len(a), len(b))) if a[j] != b[j]) if a[:min(len(a), len(b))] != b[:min(len(a), len(b))] else min(len(a), len(b))
            print("MISMATCH bytes", val, len(a), len(b), "\n py:", a[i - 80:i + 80], "\n rs:", b[i - 80:i + 80]); sys.exit(1)
        nok += 1
    print(f"dump_rss_output (pyFIT3D and auto_rsp_tools copies): {len(want)} calls on real-fibre model stacks, {nok} gunzipped FITS "
          f"files byte-identical, {len(want) - nok} identical errors; CONTINUE-card FILENAME refused as documented")


if __name__ == "__main__":
    main()
