"""Replay the pinned lvmdap/_cmdline/dap_v120.py::_dap_yaml (lvm-dap-conf-v120) against src/dap_v120_yaml.rs,
phase A (up to only_integrated) and phase B (the fit of every fibre, flux_elines and kin_elines on the RSS, the
chi-square tables and the DAP file), with identical command lines and YAML files, on the binned SFrame
lvmSFrame-bin-00006109 (fibre subsets through ny_range) and the desi cl-36 templates.

Cases:
- argparse: help, a missing positional, a bad int64 --plot, an ambiguous prefix created by a YAML option (second parse);
- the YAML loop: an option conflict, a missing lvmdap_dir, a non-mapping document, a missing output_path;
- integrated fits with only_integrated: --debug; flux_scale from flux-scale-org [-1, 1] (then from the median and std
  of the mean spectrum) or explicit; the S/N-selected weighted mean or (SN_CUT 1000) the mean of all fibres;
  smooth_size / n_leg; clear_outputs with stale files; NumPy's boolean-assignment ValueError of
  `m_flux[m_flux <= 0] = e_flux[m_flux < 0] / 1e6` (one exact zero in the plain mean of fibres 3-9); single_rsp (output_single_ssp, then read_coeffs_RSP fails);
- --lvmsim given (the Rust port refuses the LVM Simulator branch).

time.time() is pinned in pyFIT3D io (the seed is print_time(get_time_only=True)). lvmdap.random_seed.run_random_seed
is set to (BASE, 0) before each case on both sides: with it unset, flux_elines_RSS_EW_cl draws from operating-system
entropy. dap_v120 imports matplotlib through tests/extra/mpl_stub; any use of the stub fails the test.
Compared for each case: stdout and stderr (the case directory replaced by <D>), the outcome (exit code, or the
exception class), whether sys.excepthook is _no_traceback, the next np.random draw, and every file in the case
directory (bytes, directory replaced by <D>).
Usage: check_dap_v120_yaml.py REF [CASE,...]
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

import mpl_stub
from check_wls import native_driver
from check_rsp_single_main import LIB
from check_auto_ssp_spec import NOW

ARGV0 = "/usr/local/bin/lvm-dap-conf-v120"
BASE = 20261224
ROOT = Path(__file__).resolve().parents[2]
FRAME = (ROOT.parent / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin/0011XX/11111/60222/"
         "lvmSFrame-bin-00006109.fits")


VARIANTS = {"v120": ("dap_v120.py", "V120"), "251218": ("dap.251218.py", "V251218"), "back": ("dap.back.py", "Back"),
            "joshua": ("dap_joshua.py", "Joshua")}


def case_files(d):
    """Every file (directory replaced by <D>); .gz files decompressed (Python's gzip header stamps the current time)."""
    out = {}
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            b = p.read_bytes()
            if p.suffix == ".gz":
                b = gzip.decompress(b)
            out[str(p.relative_to(d))] = b.replace(str(d).encode(), b"<D>")
    return out


def yaml_text(d):
    """Flow-free YAML of a dict of str/number/bool/list values (written identically for both sides)."""
    def v(x):
        if isinstance(x, bool):
            return "True" if x else "False"
        if isinstance(x, (list, tuple)):
            return "[" + ", ".join(v(y) for y in x) + "]"
        # positional floats: PyYAML (YAML 1.1) loads '5e-05' (no dot) as a str
        return np.format_float_positional(x) if isinstance(x, float) else str(x)
    return "".join(f"{k}: {v(x)}\n" for k, x in d.items())


def main():
    ref = sys.argv[1]
    keep = [int(k) for k in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
    # V120_VARIANT selects the copy: v120 (default), 251218, back or joshua (Rust dap_yaml_variant)
    fname, rvar = VARIANTS[os.environ.get("V120_VARIANT", "v120")]
    mod_path = Path(ref) / "lvmdap/_cmdline" / fname
    row = next(r for r in (ROOT / "port/modules.tsv").read_text().splitlines() if r.startswith(f"lvmdap/_cmdline/{fname}\t"))
    assert hashlib.sha256(mod_path.read_bytes()).hexdigest() in row
    mpl_stub.install()
    sys.path.insert(0, ref)
    import lvmdap.pyFIT3D.common.io as pio
    pio.time = types.SimpleNamespace(time=lambda: NOW)
    import lvmdap.random_seed as rseed
    import importlib.util
    spec = importlib.util.spec_from_file_location("lvmdap._cmdline." + fname[:-3].replace(".", "_"), mod_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert Path(mod.__file__).resolve() == mod_path.resolve()
    os.environ["COLUMNS"] = "80"
    lines = str(Path(ref) / "_legacy/emission_lines_strong.LVM")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        cfg = tmp / "auto_ssp_LVM.config"
        cfg.write_text((Path(ref) / "_legacy/auto_ssp_LVM.config").read_text().replace("../_legacy/", ref.rstrip("/") + "/_legacy/"))
        base = {"lvmdap_dir": ref, "output_path": "{D}", "rsp-file": LIB["36"], "rsp-nl-file": LIB["36"], "sigma-inst": 1,
                "config-file": str(cfg), "redshift": [0.0, 0.00005, -0.0003, 0.0003], "sigma": [1, 5, 0.1, 30],
                "AV": [0, 0.1, 0.0, 2.5], "emission-lines-file": lines, "emission-lines-file-long": lines,
                "w-range": [3600, 9500], "w-range-nl": [3750, 4200],
                "mask_file": str(Path(ref) / "_legacy/mask_bands_LVM_sky.txt"), "clear_outputs": True, "ignore_gas": False,
                "single-gas-fit": True, "sigma-gas": 0.8, "flux-scale-org": [-1, 1], "single_rsp": False, "do_plots": 0,
                "ny_range": [0, 12], "only_integrated": True}
        F = str(FRAME)
        LSIM, RSSF, NOPT, FIBP, MAST = (str(ROOT / "runs/claude-audit-2212/crafted_rss" / n) for n in
                                        ("lvmsim.fits", "rss.fits", "rss_nopt.fits", "rss_fib.fits", "mastar.fits"))
        configs = {
            "base": base,
            "conflict": dict(base, plot=1),
            "nodir": {k: x for k, x in base.items() if k != "lvmdap_dir"},
            "prefix": dict(base, pl_x=1),
            "explicit": dict(base, **{"flux-scale-org": [-0.1, 50.0], "SN_CUT": 1000, "mask_to_val": True, "ny_range": [3, 9],
                                      "smooth_size": 31, "n_leg": 7}),
            "explicit_ok": dict(base, **{"flux-scale-org": [-0.1, 50.0], "SN_CUT": 2, "smooth_size": 31, "n_leg": 7, "ny_range": [20, 40]}),
            "single": dict(base, single_rsp=True, clear_outputs=False),
            "rss": dict(base, only_integrated=False, ny_range=[8, 12], SN_CUT=0),
            "rssdump": dict(base, only_integrated=False, ny_range=[8, 12], SN_CUT=0, dump_model=True),
            "noout": {k: x for k, x in base.items() if k != "output_path"},
        }
        cases = [
            ["-h"], [], [F, "lab", "{Y}base", "--plot", "x"], [F, "lab", "{Y}conflict"], [F, "lab", "{Y}nodir"],
            [F, "lab", "{Y}list"], [F, "lab", "{Y}prefix", "--pl", "0"], [F, "int", "{Y}base", "-d"],
            [F, "ex", "{Y}explicit"], [F, "sr", "{Y}single"], [F, "lab", "{Y}base", "--lvmsim", "True"], [F, "lab", "{Y}noout"],
            [F, "ok", "{Y}explicit_ok"],
            [F, "rss", "{Y}rss"],
            [F, "rss", "{Y}rssdump"],
            [F, "lab", "{Y}base", "--in_rss", "True"],
            # crafted simulator / RSS-format frames (tests/extra/make_crafted_rss_inputs.py, 24 fibres of 6109)
            [LSIM, "lab", "{Y}base", "--lvmsim", "True"], [RSSF, "lab", "{Y}base", "--in_rss", "True"],
            [LSIM, "rss", "{Y}rss", "--lvmsim", "True"], [RSSF, "rss", "{Y}rss", "--in_rss", "True"],
            # --in_rss pointing tables: bare-except int ids (no PT), int64 fiberid ids + extra column, MaStar CATALOGUE
            [NOPT, "lab", "{Y}base", "--in_rss", "True"], [NOPT, "rss", "{Y}rss", "--in_rss", "True"],
            [FIBP, "lab", "{Y}base", "--in_rss", "True"], [FIBP, "rss", "{Y}rss", "--in_rss", "True"],
            [MAST, "lab", "{Y}base", "--in_rss", "True"], [MAST, "rss", "{Y}rss", "--in_rss", "True"],
        ]
        if keep is not None:
            cases = [cases[k] for k in keep]
        want, code = [], ["use lvmdap_rs::{dap_v120_yaml::*, info_yaml::Outcome, rng::LegacyRandomState};",
                          "fn main(){ let mut o:Vec<String>=Vec::new();"]
        home = os.getcwd()
        for ci, argv in enumerate(cases):
            for side in ("py", "rs"):
                d = tmp / side / str(ci)
                d.mkdir(parents=True)
                for name, c in configs.items():
                    (d / f"{name}.yaml").write_text(yaml_text({k: (x.replace("{D}", str(d)) if isinstance(x, str) else x) for k, x in c.items()}))
                (d / "list.yaml").write_text("- 1\n- 2\n")
                (d / "m_int.coeffs.txt").write_text("stale\n")
            pyd = tmp / "py" / str(ci)
            pargv = [a.replace("{Y}", str(pyd) + "/").replace("{Y}", "") for a in argv]
            pargv = [a + ".yaml" if a.startswith(str(pyd) + "/") and not a.endswith(".fits") else a for a in pargv]
            out, err = io.StringIO(), io.StringIO()
            sys.argv[0] = ARGV0
            hook0 = sys.excepthook
            os.chdir(pyd)
            np.random.seed(12345)
            token = rseed.run_random_seed.set((BASE, 0))
            mpl_stub.arm()
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), np.errstate(all="ignore"):
                    mod._dap_yaml(pargv)
                kind = "exit:0"
            except SystemExit as ex:
                kind = f"exit:{0 if ex.code is None else ex.code}"
            except Exception as ex:
                if os.environ.get("V120_DEBUG"):
                    import traceback
                    traceback.print_exc()
                kind = f"exc:{type(ex).__name__}"
            finally:
                os.chdir(home)
                rseed.run_random_seed.reset(token)
            assert not mpl_stub.USED, mpl_stub.USED
            hooked = sys.excepthook is mod._no_traceback
            sys.excepthook = hook0
            r = np.random.random_sample()
            want.append(dict(kind=kind, hooked=hooked, rng=float(r).hex(), out=out.getvalue().replace(str(pyd), "<D>"),
                             err=err.getvalue().replace(str(pyd), "<D>"), files=case_files(pyd)))
            rsd = tmp / "rs" / str(ci)
            rargv = [a.replace("{Y}", str(rsd) + "/") for a in argv]
            rargv = [a + ".yaml" if a.startswith(str(rsd) + "/") else a for a in rargv]
            ra = ",".join(json.dumps(a) + ".to_string()" for a in rargv)
            code.append(f"""{{ println!("@@CASE"); eprintln!("@@CASE"); std::env::set_current_dir({json.dumps(str(rsd))}).unwrap();
 let r=dap_yaml_variant(Variant::{rvar},"lvm-dap-conf-v120",{json.dumps(ARGV0)},&[{ra}],{NOW!r},80,Some(({BASE},0)));
 let k=match r.outcome {{ Outcome::Exit(c)=>format!("exit:{{c}}"), Outcome::Exception(e)=>format!("exc:{{e}}") }};
 let d=r.next_draw.unwrap_or_else(|| LegacyRandomState::new(12345).random_sample());
 o.push(k.replace('\\n', " ")); o.push(format!("{{}}", r.hooked)); o.push(format!("{{}}", d.to_bits())); }}""")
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
        if os.environ.get("V120_KEEP"):
            import shutil
            shutil.copytree(tmp / "py", Path(os.environ["V120_KEEP"]) / "py", dirs_exist_ok=True)
            shutil.copytree(tmp / "rs", Path(os.environ["V120_KEEP"]) / "rs", dirs_exist_ok=True)
        bad, kinds = 0, {}
        for ci, w in enumerate(want):
            rsd = tmp / "rs" / str(ci)
            rk, rh, rd = got[3 * ci], got[3 * ci + 1] == "true", int(got[3 * ci + 2])
            so, se = outs[ci].replace(str(rsd), "<D>"), errs[ci].replace(str(rsd), "<D>")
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
            if rd != int(np.float64(float.fromhex(w["rng"])).view(np.int64)):
                msgs.append("next np.random draw differs")
            if so != w["out"]:
                msgs.append("STDOUT differs\n" + "\n".join(list(difflib.unified_diff(w["out"].splitlines(), so.splitlines(), "py", "rs", lineterm="", n=1))[:40]))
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
                bad += 1
                print(f"case {ci}: MISMATCH\n  " + "\n  ".join(msgs))
            else:
                print(f"case {ci}: {w['kind']}, {len(w['out'])} stdout chars, {len(rf)} files identical")
            kinds[w["kind"]] = kinds.get(w["kind"], 0) + 1
    print(f"{fname} _dap_yaml (phases A and B): {len(cases)} cases ({kinds}); stdout, stderr, outcome, hook, next RNG draw and files "
          f"{'identical' if bad == 0 else 'DIFFER'}; {bad} mismatches; matplotlib stub unused")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
