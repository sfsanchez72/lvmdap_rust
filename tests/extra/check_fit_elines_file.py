"""Replay gas_tools.fit_elines (text-spectrum file driver) end to end.

A real LVM Halpha+[NII] spectrum (example frame, fiber 0) is written as an 'id wave flux' text
file; the pinned driver runs in its own working directory with a pinned clock and the run seed
context (explicit seed, run-level seed, clock seed), with/without a mask file, RND/LM/BOTH. Every
file it writes (fit_spectra.input, output, model/residual spectra, out_config.fit_spectra),
stdout, the final NameError and the next RNG draws are compared with the Rust port.
"""
import contextlib
import io
import itertools
import json
import os
import sys
import tempfile
import types
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy.io import fits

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
        return 1766400000.0 + 1.5 * clock.n

    class _Sys:
        argv = ["/opt/bin/fit_elines.py"]
        @property
        def stdout(self):
            return sys.stdout
    g.update({"io": io, "itertools": itertools, "os": os, "basename": os.path.basename, "isfile": os.path.isfile,
              "sys": _Sys(), "datetime": datetime, "time": types.SimpleNamespace(time=tick),
              "resolve_random_seed": rsm.resolve_random_seed})
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose", "output_spectra", "print_time", "read_masks_file",
                                                   "read_spectra", "get_num_col_file", "read_first_line",
                                                   "trim_waves", "sel_waves"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/gas.py", {"output_config_final_fit"}, g)
    reference(ref, TOOLS, {"guide_vel", "guide_sigma", "fit_elines_main", "fit_elines"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    flux = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)[0]
    wl = 3600.0 + 0.5 * np.arange(flux.size)
    sel = (wl > 6480) & (wl < 6640)
    cases = [dict(mode="RND", seed=12345, run=None, mask=False), dict(mode="LM", seed=None, run=777, mask=True),
             dict(mode="BOTH", seed=None, run=None, mask=True)]
    code = ["use lvmdap_rs::{kin_elines::*, rng::*}; use std::path::Path;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=Path::new(d.trim()).to_path_buf();",
            "let mut n=0u32; let mut tick=move || {n+=1; 1766400000.0 + 1.5*n as f64};",
            "let mut rng=LegacyRandomState::new(5); let mut draws:Vec<u8>=Vec::new();"]
    np.random.seed(5)
    out, draws = io.StringIO(), []
    home = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        spec = tmp / "spec.txt"
        spec.write_text("# id wave flux\n" + "".join(f"{i + 1} {float(w)!r} {float(f)!r}\n" for i, (w, f) in enumerate(zip(wl[sel], flux[sel]))))
        (tmp / "c.cfg").write_text(CFG)
        (tmp / "mask.txt").write_text("6500 6510\n6600 6605.5\n")
        for k, c in enumerate(cases):
            for side in ("py", "rs"):
                (tmp / f"{side}{k}").mkdir()
            os.chdir(tmp / f"py{k}")
            tok = rsm.run_random_seed.set(None if c["run"] is None else (c["run"], 0))
            try:
                with contextlib.redirect_stdout(out), np.errstate(all="ignore"):
                    g["fit_elines"](str(spec), str(tmp / "c.cfg"), 6500.0, 6620.0,
                                    mask_file=str(tmp / "mask.txt") if c["mask"] else None, run_mode=c["mode"],
                                    n_MC=6, n_loops=3, seed=c["seed"])
                raise SystemExit("reference did not raise NameError")
            except NameError:
                pass
            finally:
                rsm.run_random_seed.reset(tok)
                os.chdir(home)
            draws += [np.random.rand(), np.random.randn()]
            run = "None" if c["run"] is None else f"Some(({c['run']},0))"
            mask = "None" if not c["mask"] else f"Some(Path::new({json.dumps(str(tmp / 'mask.txt'))}).to_path_buf())"
            code += [f"std::env::set_current_dir(d.join(\"rs{k}\")).unwrap(); let mut run=RunSeed({run});",
                     f"let o=FitElinesFileOpts{{run_mode:{json.dumps(c['mode'])}.into(),n_mc:6,n_loops:3,mask_file:{mask},"
                     f"seed:{'None' if c['seed'] is None else 'Some(%d)' % c['seed']},..FitElinesFileOpts::default()}};",
                     f"let r=fit_elines(Path::new({json.dumps(str(spec))}),Path::new({json.dumps(str(tmp / 'c.cfg'))}),6500.0,6620.0,&o,"
                     "\"/opt/bin/fit_elines.py\",&mut run,&mut rng,&mut tick);",
                     "assert!(matches!(r,Err(FitElinesFileError::NameErrorSelf)),\"{:?}\",r);",
                     "for v in [rng.random_sample(),rng.gauss()] {draws.extend_from_slice(&v.to_ne_bytes());}"]
        code.append("std::fs::write(d.join(\"draws\"),draws).unwrap();}")
        with native_driver(None, "\n".join(code)) as runner:
            sout = runner((str(tmp) + "\n").encode()).decode()
        if sout != out.getvalue():
            import difflib
            print("".join(list(difflib.unified_diff(out.getvalue().splitlines(True), sout.splitlines(True)))[:40])); sys.exit(1)
        got = np.frombuffer((tmp / "draws").read_bytes(), dtype=float)
        assert np.array_equal(got.view("u8"), np.array(draws).view("u8")), (got, draws)
        nfiles, nbytes = 0, 0
        for k in range(len(cases)):
            pyf = sorted(p.name for p in (tmp / f"py{k}").iterdir())
            assert pyf == sorted(p.name for p in (tmp / f"rs{k}").iterdir()), pyf
            for name in pyf:
                a, b = (tmp / f"py{k}" / name).read_bytes(), (tmp / f"rs{k}" / name).read_bytes()
                assert a == b, (k, name)
                nfiles += 1; nbytes += len(a)
        print(f"fit_elines: {len(cases)} runs (explicit/run/clock seeds, masks, RND/LM/BOTH) -> {nfiles} files ({nbytes} bytes), "
              f"stdout ({len(sout)} chars), final NameError and RNG continuation identical")


if __name__ == "__main__":
    main()
