"""Replay the pinned lvmdap/_cmdline/dap_v120.py::_main (the lvm-dap-outdate entry point) against
src/dap_v120_main.rs with identical command lines, on real LVM fibres (m_lvmSCFrame-00006109) and the desi cl-36
templates.

The cases cover:
- argparse: help, a missing positional, a bad float64 positional, a bad choice, a bad int64, an ambiguous prefix;
- --debug: the pprint of the Namespace;
- single spectra, with three columns and with two (error 0.1*sqrt|f|): predefined config, autodetection with
  --single-gas-fit, the default sigma/AV sets (Python ints), --single-rsp, --clear-outputs;
- RSS frames, with and without an error file and with --ignore-gas: the per-fibre loop, the y_ratio carry, the
  appended outputs and the bare-except output fallback;
- an unknown --input-fmt (NotImplementedError after the seed).

time.time() is pinned in pyFIT3D io (the seed is print_time(get_time_only=True)). Compared for each case: stdout and
stderr (the case directory replaced by <D>), the outcome (exit code, or the exception class), whether
sys.excepthook is _no_traceback, the next np.random draw, and every file in the case directory (bytes, directory
replaced by <D>).
Usage: [V120_MODULE=dap.251218.py] check_dap_v120_main.py REF
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver, reference
from check_rsp_single_main import LIB
from check_auto_ssp_spec import NOW
from check_legacy_rsp_rnd import namespace_full

CWD = "/work/lvm/cwd"
ARGV0 = "/usr/local/bin/lvm-dap-outdate"


def case_files(d):
    out = {}
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            out[str(p.relative_to(d))] = p.read_bytes().replace(str(d).encode(), b"<D>")
    return out


def v120_namespace(ref, cwd=CWD):
    """The exec namespace of the pinned `_main` (module from V120_MODULE, default dap_v120.py) and the module name."""
    sys.path.insert(0, ref)
    import lvmdap.pyFIT3D.common.io as pio
    pio.time = types.SimpleNamespace(time=lambda: NOW)
    import lvmdap.pyFIT3D.common.auto_ssp_tools as ast_tools
    import lvmdap.pyFIT3D.modelling.stellar as stellar
    import lvmdap.modelling.synthesis as synthesis
    g = namespace_full(ref)
    # names the exec'd StPopSynt/StellarSynthesis output methods read from their module globals
    for mod in (pio, stellar, synthesis):
        for k, v in vars(mod).items():
            if not k.startswith("__"):
                g.setdefault(k, v)
    import argparse
    from copy import deepcopy
    from pprint import pprint
    lg = dict(g)
    # V120_MODULE: the AST-identical _main copies (dap.251218.py, dap.back.py, dap_joshua.py; their
    # auto_rsp_elines_rnd differs only by the unused bin_AV keyword)
    module = os.environ.get("V120_MODULE", "dap_v120.py")
    reference(ref, f"lvmdap/_cmdline/{module}", {"auto_rsp_elines_rnd", "_no_traceback", "_main"}, lg)
    lg.update({"argparse": argparse, "copy": deepcopy, "pprint": pprint, "CWD": cwd, "EXT_CHOICES": ["CCM", "CAL"], "EXT_CURVE": "CCM",
               "EXT_RV": 3.1, "N_MC": 20, "clean_preview_results_files": pio.clean_preview_results_files, "print_time": pio.print_time,
               "read_spectra": pio.read_spectra, "load_rss": ast_tools.load_rss, "np": np, "sys": sys, "os": os})
    return lg, module


def main():
    ref = sys.argv[1]
    lg, module = v120_namespace(ref)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    el_file = str(Path(ref) / "_legacy/emission_lines_strong.LVM")
    mask_file = str(Path(ref) / "_legacy/mask_bands_LVM_sky.txt")
    os.environ["COLUMNS"] = "80"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg = tmp / "auto_ssp_LVM.config"
        cfg.write_text((Path(ref) / "_legacy/auto_ssp_LVM.config").read_text().replace("../_legacy/", ref.rstrip("/") + "/_legacy/"))
        fl, ef = F[:3].copy(), E[:3].copy()
        bad = ~(np.isfinite(fl) & np.isfinite(ef)); fl[bad], ef[bad] = 0.0, 0.0
        spec3, spec2 = tmp / "spec4col.txt", tmp / "spec2col.txt"
        # pyFIT3D spectrum files: 4 columns are (id, wave, flux, variance); 2 columns are (wave, flux)
        spec3.write_text("".join(f"{i + 1} {float(w)!r} {float(a)!r} {float(b * b)!r}\n" for i, (w, a, b) in enumerate(zip(wl, fl[1], ef[1]))))
        spec2.write_text("".join(f"{float(w)!r} {float(a)!r}\n" for w, a in zip(wl, fl[0])))
        h = fits.Header(); h["CRVAL1"] = 3600.0; h["CDELT1"] = 0.5
        rss, erss = tmp / "rss.fits", tmp / "err.fits"
        fits.PrimaryHDU(fl[:2], header=h).writeto(rss)
        e2 = ef[:2].copy(); e2[0, 5] = np.nan
        fits.PrimaryHDU(e2, header=h).writeto(erss)
        L = LIB["36"]
        sets = ["--redshift", "0.0", "0.00005", "-0.0003", "0.0003", "--sigma", "1", "5", "0.1", "30", "--AV", "0", "0.1", "0.0", "2.5"]
        common = ["--w-range", "3500", "10000", "--w-range-nl", "3750", "4200", "--mask-file", mask_file, "--emission-lines-file", el_file]
        D = "{D}"
        cases = [
            ["-h"], [], [str(spec3), L, "abc", "lab"], [str(spec3), L, "0.01", "lab", "--ext-curve", "XYZ"],
            [str(spec3), L, "0.01", "lab", "--plot", "1.5"], [str(spec3), L, "0.01", "lab", "--s", "1"],
            [str(spec3), L, "0.01", "s3", "-d", "--config-file", str(cfg), "-o", D, *common, *sets],
            [str(spec2), L, "0.01", "s2", "--single-gas-fit", "-o", D, *common, "--redshift", "0.0", "0.00005", "-0.0003", "0.0003"],
            [str(spec3), L, "0.01", "sr", "--single-rsp", "-c", "--config-file", str(cfg), "-o", D, *common, *sets],
            [str(rss), L, "0.01", "rss", "--input-fmt", "rss", "--error-file", str(erss), "--config-file", str(cfg), "-o", D, *common, *sets],
            [str(rss), L, "0.01", "rssng", "--input-fmt", "rss", "--ignore-gas", "--config-file", str(cfg), "-o", D, "-d", *common, *sets],
            [str(spec3), L, "0.01", "x", "--input-fmt", "cube", "-o", D, "-c"],
            [str(spec2), L, "0.01", "s2r", "--single-rsp", "--config-file", str(cfg), "-o", D, *common, *sets],
        ]
        if os.environ.get("V120_CASES"):
            keep = [int(k) for k in os.environ["V120_CASES"].split(",")]
            cases = [cases[k] for k in keep]
        want, code = [], ["use lvmdap_rs::{dap_v120_main::*, info_yaml::Outcome, rng::LegacyRandomState};",
                          "fn main(){ let mut o:Vec<String>=Vec::new();"]
        home = os.getcwd()
        for ci, argv in enumerate(cases):
            res = {}
            for side in ("py", "rs"):
                d = tmp / side / str(ci); d.mkdir(parents=True)
                # pre-existing outputs (removed by --clear-outputs, appended to otherwise)
                (d / f"coeffs_{argv[3] if len(argv) > 3 else 'x'}").write_text("old\n")
            pyd = tmp / "py" / str(ci)
            pargv = [a.replace(D, str(pyd)) for a in argv]
            out, err = io.StringIO(), io.StringIO()
            sys.argv[0] = ARGV0
            hook0 = sys.excepthook
            os.chdir(pyd)
            np.random.seed(12345)
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), np.errstate(all="ignore"):
                    lg["_main"](pargv)
                kind = "exit:0"
            except SystemExit as ex:
                kind = f"exit:{ex.code}"
            except Exception as ex:
                if os.environ.get("V120_DEBUG"):
                    import traceback; traceback.print_exc()
                kind = f"exc:{type(ex).__name__}"
            finally:
                os.chdir(home)
            hooked = sys.excepthook is lg["_no_traceback"]
            sys.excepthook = hook0
            r = np.random.random_sample()
            want.append(dict(kind=kind, hooked=hooked, rng=float(r).hex(), out=out.getvalue().replace(str(pyd), "<D>"),
                             err=err.getvalue().replace(str(pyd), "<D>"), files=case_files(pyd)))
            rsd = tmp / "rs" / str(ci)
            ra = ",".join(json.dumps(a.replace(D, str(rsd))) + ".to_string()" for a in argv)
            code.append(f"""{{ println!("@@CASE"); eprintln!("@@CASE"); std::env::set_current_dir({json.dumps(str(rsd))}).unwrap();
 let r=dap_v120_main("lvm-dap-outdate",{json.dumps(ARGV0)},&[{ra}],{json.dumps(CWD)},{NOW!r},80);
 let k=match r.outcome {{ Outcome::Exit(c)=>format!("exit:{{c}}"), Outcome::Exception(e)=>format!("exc:{{e}}") }};
 let d=r.next_draw.unwrap_or_else(|| LegacyRandomState::new(12345).random_sample());
 o.push(k); o.push(format!("{{}}", r.hooked)); o.push(format!("{{}}", d.to_bits())); }}""")
        code.append("std::fs::write(std::env::var(\"OUT_TXT\").unwrap(), o.join(\"\\n\")).unwrap(); }")
        os.environ["OUT_TXT"] = str(tmp / "out.txt")
        # stderr of the driver goes to a file (argparse errors are compared)
        errf = open(tmp / "rs_stderr.txt", "w+b")
        saved = os.dup(2)
        try:
            with native_driver(None, "\n".join(code)) as run:
                os.dup2(errf.fileno(), 2)
                try:
                    sout = run(b"").decode()
                finally:
                    os.dup2(saved, 2)
        finally:
            os.close(saved)
        errf.seek(0)
        serr = errf.read().decode()
        got = (tmp / "out.txt").read_text().split("\n")
        outs = sout.split("@@CASE\n")[1:]
        errs = serr.split("@@CASE\n")[1:]
        bad, kinds = 0, {}
        import difflib
        for ci, w in enumerate(want):
            rsd = tmp / "rs" / str(ci)
            rk, rh, rd = got[3 * ci], got[3 * ci + 1] == "true", int(got[3 * ci + 2])
            so, se = outs[ci].replace(str(rsd), "<D>"), errs[ci].replace(str(rsd), "<D>")
            if rk.startswith("exc:Unsupported"):
                print(f"case {ci}: refused by Rust ({rk}); reference {w['kind']}"); kinds["refused"] = kinds.get("refused", 0) + 1; continue
            same_kind = rk == w["kind"] or (w["kind"].startswith("exc:") and rk.startswith(w["kind"]))
            msgs = []
            if not same_kind: msgs.append(f"outcome py {w['kind']} rs {rk[:200]}")
            if rh != w["hooked"]: msgs.append(f"hooked py {w['hooked']} rs {rh}")
            if rd != int(np.float64(float.fromhex(w["rng"])).view(np.int64)): msgs.append("next np.random draw differs")
            if so != w["out"]:
                msgs.append("STDOUT differs\n" + "\n".join(list(difflib.unified_diff(w["out"].splitlines(), so.splitlines(), "py", "rs", lineterm="", n=1))[:30]))
            if se != w["err"]:
                msgs.append("STDERR differs\n" + "\n".join(list(difflib.unified_diff(w["err"].splitlines(), se.splitlines(), "py", "rs", lineterm="", n=1))[:30]))
            rf = case_files(rsd)
            if rf.keys() != w["files"].keys():
                msgs.append(f"FILES py {sorted(w['files'])} rs {sorted(rf)}")
            else:
                for k in rf:
                    if rf[k] != w["files"][k]:
                        msgs.append(f"file {k} differs ({len(w['files'][k])}/{len(rf[k])} bytes)")
                        if not k.endswith(".fits"):
                            msgs.append("\n".join(list(difflib.unified_diff(w["files"][k].decode(errors="replace").splitlines(),
                                                                             rf[k].decode(errors="replace").splitlines(), "py", "rs", lineterm="", n=0))[:20]))
            if msgs:
                bad += 1; print(f"case {ci}: MISMATCH\n  " + "\n  ".join(msgs))
            else:
                print(f"case {ci}: {w['kind']}, {len(w['out'])} stdout chars, {len(rf)} files identical")
            kinds[w["kind"]] = kinds.get(w["kind"], 0) + 1
    print(f"{module} _main: {len(cases)} cases ({kinds}); stdout, stderr, outcome, hook, next RNG draw and files "
          f"{'identical' if bad == 0 else 'DIFFER'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
