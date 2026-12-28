#!/usr/bin/env python3
"""Replay of lvmdap._cmdline.gen_output_model._main (lvm-dap-gen-out-mod) against src/gen_output_model.rs.

Inputs (identical for both sides): the binned lvmSFrame-bin-00006109 and DAP tables made by the pinned dap_v120
`_dap_yaml` (RSS fit of fibres 8-12 and 20-28, run seed set), with the DESI 36-template library.
Cases: help, argparse errors, normal runs (default and explicit smooth_size/n_leg, --flux-scale, -output_path,
--debug), and the error paths of the YAML and of the inputs (missing keys, conflicting option, wrong types, rows that
do not match the DAP table).
Compared: outcome (exit status or exception class), `_no_traceback` hook, stdout, stderr and every file written
(.gz decompressed; the case directory replaced by <D>).

usage: python3 check_gen_output_model.py REF [CASES]
"""
import contextlib
import difflib
import gzip
import hashlib
import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mpl_stub  # noqa: E402
from check_wls import native_driver  # noqa: E402
from check_auto_ssp_spec import NOW  # noqa: E402
from check_dap_v120_yaml import FRAME, ROOT, case_files, yaml_text  # noqa: E402
from check_rsp_single_main import LIB  # noqa: E402

ARGV0 = "/usr/local/bin/lvm-dap-gen-out-mod"
BASE = 20261224


def make_dap(ref, tmp, v120, rseed, cfg_file, ny_range, label):
    """dap_v120._dap_yaml on the binned frame (RSS fit of the ny_range fibres): returns the DAP file."""
    d = tmp / f"dap_{label}"
    d.mkdir()
    lines = str(Path(ref) / "_legacy/emission_lines_strong.LVM")
    c = {"lvmdap_dir": ref, "output_path": str(d), "rsp-file": LIB["36"], "rsp-nl-file": LIB["36"], "sigma-inst": 1,
         "config-file": cfg_file, "redshift": [0.0, 0.00005, -0.0003, 0.0003], "sigma": [1, 5, 0.1, 30],
         "AV": [0, 0.1, 0.0, 2.5], "emission-lines-file": lines, "emission-lines-file-long": lines,
         "w-range": [3600, 9500], "w-range-nl": [3750, 4200], "mask_file": str(Path(ref) / "_legacy/mask_bands_LVM_sky.txt"),
         "clear_outputs": True, "ignore_gas": False, "single-gas-fit": True, "sigma-gas": 0.8, "flux-scale-org": [-1, 1],
         "single_rsp": False, "do_plots": 0, "ny_range": ny_range, "only_integrated": False, "SN_CUT": 0}
    (d / "c.yaml").write_text(yaml_text(c))
    token = rseed.run_random_seed.set((BASE, 0))
    out = io.StringIO()
    np.random.seed(12345)
    try:
        with contextlib.redirect_stdout(out), np.errstate(all="ignore"):
            v120._dap_yaml([str(FRAME), label, str(d / "c.yaml")])
    except SystemExit:
        pass
    finally:
        rseed.run_random_seed.reset(token)
    f = d / f"{label}.dap.fits.gz"
    assert f.is_file(), out.getvalue()[-2000:]
    return f


def main():
    ref = sys.argv[1]
    keep = [int(k) for k in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
    mod_path = Path(ref) / "lvmdap/_cmdline/gen_output_model.py"
    row = next(r for r in (ROOT / "port/modules.tsv").read_text().splitlines() if r.startswith("lvmdap/_cmdline/gen_output_model.py\t"))
    assert hashlib.sha256(mod_path.read_bytes()).hexdigest() in row
    mpl_stub.install()
    sys.path.insert(0, ref)
    import lvmdap.pyFIT3D.common.io as pio
    pio.time = types.SimpleNamespace(time=lambda: NOW)
    import lvmdap.random_seed as rseed
    import lvmdap._cmdline.dap_v120 as v120
    import lvmdap._cmdline.gen_output_model as gom
    assert Path(gom.__file__).resolve() == mod_path.resolve()
    os.environ["COLUMNS"] = "80"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        cfg = tmp / "auto_ssp_LVM.config"
        cfg.write_text((Path(ref) / "_legacy/auto_ssp_LVM.config").read_text().replace("../_legacy/", ref.rstrip("/") + "/_legacy/"))
        dap_a = str(make_dap(ref, tmp, v120, rseed, str(cfg), [8, 12], "a"))
        dap_b = str(make_dap(ref, tmp, v120, rseed, str(cfg), [20, 28], "b"))
        base = {"lvmdap_dir": ref, "output_path": "/nonexistent", "rsp-file": LIB["36"], "sigma-inst": 1,
                "config-file": str(cfg), "flux-scale-org": [-1, 1], "ny_range": [8, 12]}
        configs = {
            "base": base,
            "b": dict(base, ny_range=[20, 28]),
            "explicit": dict(base, smooth_size=31, n_leg=7),
            "noorg": {k: x for k, x in base.items() if k != "flux-scale-org"},
            "orgint": dict(base, **{"flux-scale-org": 3}),
            "orgshort": dict(base, **{"flux-scale-org": [1]}),
            "nocfg": {k: x for k, x in base.items() if k != "config-file"},
            "norsp": {k: x for k, x in base.items() if k != "rsp-file"},
            "siglist": dict(base, **{"sigma-inst": [1, 2]}),
            "conflict": dict(base, plot=1),
            "nodir": {k: x for k, x in base.items() if k != "lvmdap_dir"},
            "norange": {k: x for k, x in base.items() if k != "ny_range"},
        }
        F = str(FRAME)
        cases = [
            ["-h"], [], [F, "{A}", "lab", "{Y}base", "--plot", "x"], [F, "{A}", "lab", "{Y}base", "--flux-scale", "1"],
            [F, "{A}", "lab", "{Y}base"], [F, "{A}", "lab", "{Y}base", "-d"], [F, "{B}", "lb", "{Y}b"],
            [F, "{A}", "ex", "{Y}explicit", "-output_path", "{D}/"], [F, "{A}", "fs", "{Y}base", "--flux-scale", "0", "2"],
            [F, "{A}", "lab", "{Y}noorg"], [F, "{A}", "lab", "{Y}noorg", "--flux-scale", "0.5", "1"],
            [F, "{A}", "lab", "{Y}orgint"], [F, "{A}", "lab", "{Y}orgshort"], [F, "{A}", "lab", "{Y}nocfg"],
            [F, "{A}", "lab", "{Y}norsp"], [F, "{A}", "lab", "{Y}siglist"], [F, "{A}", "lab", "{Y}conflict"],
            [F, "{A}", "lab", "{Y}nodir"], [F, "{A}", "lab", "{Y}norange"], [F, "{B}", "lab", "{Y}base"],
            [F, "{A}", "lab", "{Y}missing"], ["nofile.fits", "{A}", "lab", "{Y}base"],
        ]
        if keep is not None:
            cases = [cases[k] for k in keep]
        want, code = [], ["use lvmdap_rs::{gen_output_model::*, info_yaml::Outcome};", "fn main(){ let mut o:Vec<String>=Vec::new();"]
        home = os.getcwd()

        def expand(argv, d):
            out = []
            for a in argv:
                a = a.replace("{A}", dap_a).replace("{B}", dap_b).replace("{D}", str(d))
                out.append(a.replace("{Y}", str(d) + "/") + ".yaml" if a.startswith("{Y}") else a)
            return out

        for ci, argv in enumerate(cases):
            for side in ("py", "rs"):
                d = tmp / side / str(ci)
                d.mkdir(parents=True)
                for name, c in configs.items():
                    (d / f"{name}.yaml").write_text(yaml_text(c))
            pyd = tmp / "py" / str(ci)
            pargv = expand(argv, pyd)
            out, err = io.StringIO(), io.StringIO()
            sys.argv[0] = ARGV0
            hook0 = sys.excepthook
            os.chdir(pyd)
            mpl_stub.arm()
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), np.errstate(all="ignore"):
                    gom._main(pargv)
                kind = "exit:0"
            except SystemExit as ex:
                kind = f"exit:{0 if ex.code is None else ex.code}"
            except Exception as ex:  # noqa: BLE001
                if os.environ.get("GOM_DEBUG"):
                    import traceback
                    traceback.print_exc()
                kind = f"exc:{type(ex).__name__}"
            finally:
                os.chdir(home)
            assert not mpl_stub.USED, mpl_stub.USED
            hooked = sys.excepthook is gom._no_traceback
            sys.excepthook = hook0
            want.append(dict(kind=kind, hooked=hooked, out=out.getvalue().replace(str(pyd), "<D>"),
                             err=err.getvalue().replace(str(pyd), "<D>"), files=case_files(pyd)))
            rsd = tmp / "rs" / str(ci)
            ra = ",".join(json.dumps(a) + ".to_string()" for a in expand(argv, rsd))
            code.append(f"""{{ println!("@@CASE"); eprintln!("@@CASE"); std::env::set_current_dir({json.dumps(str(rsd))}).unwrap();
 let r=gen_output_model("lvm-dap-gen-out-mod",&[{ra}],{NOW!r},80);
 let k=match r.outcome {{ Outcome::Exit(c)=>format!("exit:{{c}}"), Outcome::Exception(e)=>format!("exc:{{e}}") }};
 o.push(k.replace('\\n', " ")); o.push(format!("{{}}", r.hooked)); }}""")
        code.append("std::fs::write(std::env::var(\"OUT_TXT\").unwrap(), o.join(\"\\n\")).unwrap(); }")
        os.environ["OUT_TXT"] = str(tmp / "out.txt")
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
        if os.environ.get("GOM_KEEP"):
            import shutil
            shutil.copytree(tmp, Path(os.environ["GOM_KEEP"]), dirs_exist_ok=True)
        bad, kinds = 0, {}
        for ci, w in enumerate(want):
            rsd = tmp / "rs" / str(ci)
            rk, rh = got[2 * ci], got[2 * ci + 1] == "true"
            so = outs[ci].replace(str(rsd), "<D>").replace(dap_a, "<A>").replace(dap_b, "<B>")
            se = errs[ci].replace(str(rsd), "<D>")
            w_out = w["out"].replace(dap_a, "<A>").replace(dap_b, "<B>")
            if rk.startswith("exc:Unsupported"):
                print(f"case {ci}: refused by Rust ({rk[:160]}); reference {w['kind']}")
                kinds["refused"] = kinds.get("refused", 0) + 1
                continue
            same_kind = rk == w["kind"] or (w["kind"].startswith("exc:") and rk.startswith(w["kind"]))
            msgs = []
            if not same_kind:
                msgs.append(f"outcome py {w['kind']} rs {rk[:300]}")
            if rh != w["hooked"]:
                msgs.append(f"hooked py {w['hooked']} rs {rh}")
            if so != w_out:
                msgs.append("STDOUT differs\n" + "\n".join(list(difflib.unified_diff(w_out.splitlines(), so.splitlines(), "py", "rs", lineterm="", n=1))[:40]))
            if se != w["err"]:
                msgs.append("STDERR differs\n" + "\n".join(list(difflib.unified_diff(w["err"].splitlines(), se.splitlines(), "py", "rs", lineterm="", n=1))[:30]))
            rf = case_files(rsd)
            if rf.keys() != w["files"].keys():
                msgs.append(f"FILES py {sorted(w['files'])} rs {sorted(rf)}")
            else:
                for k in rf:
                    if rf[k] != w["files"][k]:
                        msgs.append(f"file {k} differs ({len(w['files'][k])}/{len(rf[k])} bytes)")
            if msgs:
                bad += 1
                print(f"case {ci}: MISMATCH\n  " + "\n  ".join(msgs))
            else:
                print(f"case {ci}: {w['kind']}, {len(w['out'])} stdout chars, {len(rf)} files identical")
            kinds[w["kind"]] = kinds.get(w["kind"], 0) + 1
    print(f"gen_output_model._main: {len(cases)} cases ({kinds}); stdout, stderr, outcome, hook and files "
          f"{'identical' if bad == 0 else 'DIFFER'}; {bad} mismatches; matplotlib stub unused")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
