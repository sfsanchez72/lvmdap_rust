"""Replay gas_tools.kin_cube_elines (cube file driver, src/kin_cube_driver.rs) against the pinned reference.

Input: a (nw, 2, 3) float64 cube of real LVM spectra (both fibres of the 6109 example frame, scaled copies, a
NaN-contaminated spaxel and an all-zero spaxel) on the frame's full wavelength grid (CRVAL3/CDELT3). Also its
error cube (HDU 1), a masks file, velocity / velocity-mask / sigma maps (float32 and float64). Both sides run
in their own working directory with a pinned clock and share the legacy RandomState. Cases:
- explicit seed, 'e.fits[1]' error syntax, masks, verbose;
- run_mode 'BOTH' (not in the accepted list, so 'RND'), memo, a run-seed context, a prefix, no error file;
- 'both' with guide maps (float64 velocity and sigma maps, float32 velocity mask), vel_fixed 1 / sigma_fixed 0, an
  unparsable extension ('[x]');
- sigma_val over a float32 sigma map; a missing velocity map (vel_fixed forced to 2);
- a wavelength range selecting fewer than two pixels;
- refusals (Unsupported in Rust; the reference result is not compared): a float32 cube, a float32 sigma map
  without sigma_val, and a float32 velocity map. Float32 guide values keep guide_vel/guide_sigma in float32.
Compared: stdout, the out_file text, every output FITS file byte for byte, the exception, the next RNG draws.

usage: python3 check_kin_cube_driver.py REF
"""
import contextlib
import io
import itertools
import os
import sys
import tempfile
import types
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

from check_kin_rss import CFG
from check_lm_fit import namespace, TOOLS
from check_wls import native_driver, reference

sys.path.insert(0, sys.argv[1])
from lvmdap import random_seed as rsm  # noqa: E402


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    clock = types.SimpleNamespace(n=0)

    def tick():
        clock.n += 1
        return 1766400000.0 + 0.37 * clock.n

    class _Sys:
        argv = ["/opt/bin/kin_cube_elines.py"]

        @property
        def stdout(self):
            return sys.stdout
    consts = __import__("runpy").run_path(str(Path(ref) / "lvmdap/pyFIT3D/common/constants.py"))
    g.update({"io": io, "itertools": itertools, "os": os, "basename": os.path.basename, "isfile": os.path.isfile,
              "sys": _Sys(), "datetime": datetime, "time": types.SimpleNamespace(time=tick), "fits": fits,
              "Table": Table, "tab_vstack": vstack, "resolve_random_seed": rsm.resolve_random_seed,
              "__FWHM_to_sigma__": consts["__FWHM_to_sigma__"], "__version__": "pyPipe3D v1.1.5"})
    reference(ref, "lvmdap/pyFIT3D/common/io.py",
              {"print_time", "remove_isfile", "print_verbose", "output_spectra", "trim_waves", "sel_waves", "read_masks_file",
               "get_data_from_fits", "get_wave_from_header", "array_to_fits", "write_img_header"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/gas.py", {"output_config_final_fit"}, g)
    reference(ref, TOOLS, {"guide_vel", "guide_sigma", "fit_elines_main", "create_emission_lines_parameters",
                           "append_emission_lines_parameters", "kin_cube_elines_main", "load_spec",
                           "output_emission_lines_parameters", "output_emission_lines_spectra", "kin_cube_elines"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    with fits.open(data / "m_lvmSCFrame-00006109.fits") as f, fits.open(data / "e_m_lvmSCFrame-00006109.fits") as e:
        rf, re_ = np.asarray(f[0].data, float), np.asarray(e[0].data, float)
    nw = rf.shape[1]
    sp = [rf[0], rf[1], 0.6 * rf[0], np.zeros(nw), 1.3 * rf[1], 0.9 * rf[0]]
    ep = [re_[0], re_[1], re_[0], re_[1], re_[1], re_[0]]
    cube = np.stack(sp, axis=1).reshape(nw, 2, 3)
    ecube = np.stack(ep, axis=1).reshape(nw, 2, 3)
    cube[6560 * 2 - 7200 + 20:6560 * 2 - 7200 + 23, 1, 2] = np.nan
    hdr = fits.Header({"CRVAL3": 3600.0, "CDELT3": 0.5, "CRPIX3": 1.0, "OBJECT": "kin cube replay"})
    cases = [
        dict(seed=12345, out_file="kin.out", error_file="IN/e.fits[1]", mask_file="IN/mask.txt", verbose=True, n_MC=4, n_loops=2),
        dict(seed=None, run=(777, 3), run_mode="BOTH", memo=True, prefix="pre", n_MC=3, n_loops=2, out_file="k2.out"),
        dict(seed=99, run_mode="both", error_file="IN/e.fits[x]", vel_map_file="IN/vel.fits", vel_mask_file="IN/vmask.fits",
             vel_fixed=1, sigma_map_file="IN/sig64.fits", sigma_fixed=0, n_MC=3, n_loops=2, out_file="k3.out"),
        dict(seed=7, sigma_map_file="IN/sig32.fits", sigma_val=1.3, vel_map_file="IN/missing.fits", vel_fixed=1,
             error_file="IN/e.fits[1]", n_MC=3, n_loops=1),
        dict(seed=8, w_min=6500.0, w_max=6500.2, out_file="k5.out"),
        dict(seed=9, spec="cube32.fits", out_file="k6.out", n_MC=2, n_loops=1, refuse="cube pixel type"),
        dict(seed=10, sigma_map_file="IN/sig32.fits", out_file="k7.out", n_MC=2, n_loops=1, refuse="sigma map pixel type"),
        dict(seed=11, vel_map_file="IN/vmask.fits", out_file="k8.out", n_MC=2, n_loops=1, refuse="velocity map pixel type"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        inp = tmp / "IN"
        inp.mkdir()
        fits.PrimaryHDU(cube, header=hdr).writeto(inp / "cube.fits")
        fits.PrimaryHDU(cube.astype(np.float32), header=hdr).writeto(inp / "cube32.fits")
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(ecube)]).writeto(inp / "e.fits")
        (inp / "mask.txt").write_text("6600.0 6604.0\n6700 6710\n")
        (inp / "c.cfg").write_text(CFG)
        fits.PrimaryHDU(np.array([[10.0, -20.0, 5.0], [0.0, 3.0, 8.0]])).writeto(inp / "vel.fits")
        fits.PrimaryHDU(np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)).writeto(inp / "vmask.fits")
        fits.PrimaryHDU(np.array([[3.5, 2.9, 2.4], [4.7, 3.3, 2.6]], dtype=np.float32)).writeto(inp / "sig32.fits")
        fits.PrimaryHDU(np.array([[3.1, 2.2, 2.7], [4.1, 3.9, 2.8]])).writeto(inp / "sig64.fits")
        for d in ("py", "rs"):
            (tmp / d).mkdir()
            os.symlink(inp, tmp / d / "IN")
        want = []
        np.random.seed(5)
        for i, c in enumerate(cases):
            d = tmp / "py" / f"c{i}"
            d.mkdir()
            os.symlink(inp, d / "IN")
            clock.n = 0
            buf = io.StringIO()
            cwd = os.getcwd()
            os.chdir(d)
            token = rsm.run_random_seed.set(c.get("run"))
            kw = {k: c[k] for k in ("out_file", "error_file", "mask_file", "prefix", "run_mode", "memo", "vel_map_file",
                                   "vel_mask_file", "vel_fixed", "sigma_map_file", "sigma_fixed", "sigma_val", "n_MC",
                                   "n_loops", "seed", "verbose") if k in c}
            try:
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    g["kin_cube_elines"]("IN/" + c.get("spec", "cube.fits"), "IN/c.cfg", c.get("w_min", 6500.0),
                                         c.get("w_max", 6620.0), **kw)
                exc = None
            except Exception as e:  # noqa: BLE001
                exc = f"{type(e).__name__}: {e}"
            finally:
                rsm.run_random_seed.reset(token)
                os.chdir(cwd)
            draws = np.array([np.random.rand(), np.random.randn()]).view("u8").tolist()
            want.append((buf.getvalue(), exc, draws))
            np.random.seed(5)
        q = lambda v: "None" if v is None else f'Some("{v}".into())'  # noqa: E731
        code = ["use lvmdap_rs::{kin_cube_driver::*, rng::*}; use std::path::Path; use std::io::Write;",
                "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=Path::new(d.trim()).to_path_buf();",
                "let mut rng=LegacyRandomState::new(5);"]
        for i, c in enumerate(cases):
            code.append(f'{{let c=d.join("rs/c{i}"); std::fs::create_dir(&c).unwrap(); std::os::unix::fs::symlink(d.join("IN"), c.join("IN")).unwrap();')
            code.append("std::env::set_current_dir(&c).unwrap();")
            code.append("let mut n=0u32; let mut tick=move || {n+=1; 1766400000.0 + 0.37*n as f64};")
            run = c.get("run")
            code.append(f'let mut run=RunSeed({"None" if run is None else f"Some(({run[0]},{run[1]}))"}); println!("@@CASE {i}");')
            code.append(f'let mut a=KinCubeElinesArgs::new("IN/{c.get("spec", "cube.fits")}","IN/c.cfg",{c.get("w_min", 6500.0)!r},{c.get("w_max", 6620.0)!r});')
            for k, rk in (("out_file", "out_file"), ("error_file", "error_file"), ("mask_file", "mask_file"), ("prefix", "prefix"),
                          ("run_mode", "run_mode"), ("vel_map_file", "vel_map_file"), ("vel_mask_file", "vel_mask_file"),
                          ("sigma_map_file", "sigma_map_file")):
                if k in c:
                    code.append(f"a.{rk}={q(c[k])};")
            for k, rk in (("vel_fixed", "vel_fixed"), ("sigma_fixed", "sigma_fixed")):
                if k in c:
                    code.append(f"a.{rk}=Some({c[k]});")
            if "memo" in c:
                code.append(f"a.memo=Some({str(c['memo']).lower()});")
            if "sigma_val" in c:
                code.append(f"a.sigma_val=Some({c['sigma_val']!r});")
            for k, rk in (("n_MC", "n_mc"), ("n_loops", "n_loops")):
                if k in c:
                    code.append(f"a.{rk}={c[k]};")
            if c.get("seed") is not None:
                code.append(f"a.seed=Some({c['seed']});")
            if c.get("verbose"):
                code.append("a.verbose=true;")
            code.append('let r=kin_cube_elines(&a,"/opt/bin/kin_cube_elines.py",&mut run,&mut rng,&mut tick);')
            code.append('std::io::stdout().flush().unwrap(); println!("@@END {:?}", r.err());')
            code.append('let mut b:Vec<u8>=Vec::new(); for v in [rng.random_sample(),rng.gauss()] {b.extend_from_slice(&v.to_ne_bytes());}')
            code.append('println!("@@DRAWS {:?}", b.chunks(8).map(|c| u64::from_ne_bytes(c.try_into().unwrap())).collect::<Vec<_>>());')
            code.append("std::env::set_current_dir(&d).unwrap(); rng.seed(5);}")
        code.append("}")
        with native_driver(None, "\n".join(code)) as runner:
            out = runner(f"{tmp}\n".encode()).decode()
        blocks = out.split("@@CASE ")[1:]
        bad = 0
        nbytes = nfiles = 0
        for i, (blk, (stdout, exc, draws)) in enumerate(zip(blocks, want)):
            lines = blk.split("\n", 1)[1]
            rs_stdout, rest = lines.split("@@END ", 1)
            err = rest.split("\n", 1)[0]
            rs_draws = eval(rest.split("@@DRAWS ", 1)[1].split("\n", 1)[0])
            pyd, rsd = tmp / "py" / f"c{i}", tmp / "rs" / f"c{i}"
            if "refuse" in cases[i]:
                ok = err.startswith('Some("Unsupported: ' + cases[i]["refuse"])
                print(f"case {i}: {'refused as documented' if ok else 'MISMATCH'} (Rust {err[:80]}; Python exc={exc!r})")
                bad += not ok
                continue
            pf = sorted(p.name for p in pyd.iterdir() if p.name != "IN")
            rf_ = sorted(p.name for p in rsd.iterdir() if p.name != "IN")
            same_files = pf == rf_ and all((pyd / p).read_bytes() == (rsd / p).read_bytes() for p in pf)
            nbytes += sum((pyd / p).stat().st_size for p in pf)
            nfiles += len(pf)
            ok_exc = (exc is None and err == "None") or (exc is not None and err != "None")
            ok = rs_stdout == stdout and ok_exc and rs_draws == draws and same_files
            bad += not ok
            print(f"case {i}: {'identical' if ok else 'MISMATCH'}; files {pf}; stdout {len(stdout)} chars; exc={exc!r}")
            if not ok:
                print("  py stdout", repr(stdout[-600:]), "\n  rs stdout", repr(rs_stdout[-600:]), "\n  rs err", err[:300],
                      "\n  files", pf, rf_, [p for p in pf if p in rf_ and (pyd / p).read_bytes() != (rsd / p).read_bytes()],
                      "\n  draws", draws, rs_draws)
    bad += len(blocks) != len(cases)
    print(f"gas_tools.kin_cube_elines: {len(cases)} cases; {nfiles} output files ({nbytes} bytes) compared byte for byte; "
          f"mismatches {bad}")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
