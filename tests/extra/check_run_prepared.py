"""Replay of the Rust ports of lvmdap._cmdline.local_runner.run_prepared and run_command.

`run_prepared` launches the DAP and the Local Volume cleaner from `Path(sys.executable).parent`. Both sides use
the same stub directory holding `lvm-dap-conf` and `lvm-dap-clean-st-mw` shell stubs. The stubs log their argv and
the exposure catalogue they receive, then simulate success, failure, missing products or a signal, as set by
STUB_MODE. The real DAP commands are separate ledger items.

Inputs: the binned SFrames 6101 (NGC1365, one Local Volume catalogue row) and 3489 (IC1613, no row), a copy of the
6101 header with an empty OBJECT, the pinned generic YAML and the pinned seed catalogue.

Cases cover the single pass (with and without profile/workers), the Cloud and pointing-note rewrites, every
Local Volume branch (first-pass failure, missing first pass, .gz/.fits products, refit failure, missing refit,
empty OBJECT, an exposure with no catalogue row, an existing preliminary directory or file), a non-mapping YAML,
a missing YAML, a killed child, a missing executable and shell quoting of labels.

Compared: the return value or exception text, stdout (shlex lines), stderr, the stub log (argv and catalogue
bytes) and every file left under the output directory (path and bytes). Each side's root and the random
temporary directory name are normalised.

usage: python3 check_run_prepared.py REF BIN_ROOT
"""
import contextlib
import glob
import io
import re
import shlex
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference as load  # noqa: E402

DRIVER = r'''
use std::io::{BufRead, Write};
use std::path::Path;
use lvmdap_rs::local_runner::run_prepared;
use lvmdap_rs::pyyaml_dump::PyVal;
fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 {
        // one case: lvm label target output catalog lv profile workers note bin seed env...
        let a = &args[1..];
        let profile = if a[6] == "-" { None } else { Some(a[6].as_str()) };
        let note = if a[8] == "-" { None } else { Some(PyVal::Str(a[8].clone())) };
        let env: Vec<(String, String)> = a[11..].iter().map(|kv| { let (k, v) = kv.split_once('=').unwrap(); (k.into(), v.into()) }).collect();
        let r = run_prepared(&a[0], &a[1], Path::new(&a[2]), Path::new(&a[3]), Path::new(&a[4]), a[5] == "1", profile,
                             a[7].parse().unwrap(), &env, note.as_ref(), Path::new(&a[9]), Path::new(&a[10]));
        std::io::stdout().flush().unwrap();
        match r { Ok(s) => eprint!("\n@@RESULT {s}"), Err(e) => eprint!("\n@@RESULT ERR\t{e}") }
        return;
    }
    let me = std::env::current_exe().unwrap();
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        // the case TMPDIR, as Python's tempfile.gettempdir() sees it on the reference side
        let tmpdir = a.iter().find_map(|kv| kv.strip_prefix("TMPDIR=")).unwrap();
        let o = std::process::Command::new(&me).args(&a).env("TMPDIR", tmpdir).output().unwrap();
        println!("{}\t{}", hex(&o.stdout), hex(&o.stderr));
        std::io::stdout().flush().unwrap();
    }
}
'''

CONF = r'''#!/bin/sh
echo "conf $*" >> "$STUB_LOG"
case "$STUB_MODE" in *conf_kill*) kill -9 $$;; esac
case "$STUB_MODE" in *conf_fail*) exit 3;; esac
case "$STUB_MODE" in *conf_nofile*) exit 0;; esac
d=$(dirname "$3")
case "$STUB_MODE" in *plainfits*) : > "$d/$2.dap.fits";; *) : > "$d/$2.dap.fits.gz";; esac
exit 0
'''
CLEAN = r'''#!/bin/sh
echo "clean $*" >> "$STUB_LOG"
cat "$5" >> "$STUB_LOG"
echo "catalog-dir-mode $(stat -c %a "$(dirname "$5")")" >> "$STUB_LOG"
case "$STUB_MODE" in *clean_fail*) exit 4;; esac
case "$STUB_MODE" in *clean_nofile*) exit 0;; esac
: > "$3/$(basename "$1")"
exit 0
'''


def python_side(ref, a, env):
    lvm, label, target, output, catalog, lv, profile, workers, note, bindir, seed = a
    fake_sys = types.SimpleNamespace(executable=str(Path(bindir) / "python"), stderr=io.StringIO())
    g = {"Path": Path, "sys": fake_sys, "yaml": yaml, "fits": fits, "subprocess": subprocess, "shlex": shlex,
         "TemporaryDirectory": TemporaryDirectory, "csv": __import__("csv"), "SEED_CATALOG": Path(seed),
         "CLOUDS": ("LMC", "SMC", "MagBridge")}
    load(str(ref), "lvmdap/_cmdline/local_runner.py", {"run_command", "write_yaml", "write_exposure_catalog", "run_prepared"}, g)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            r = g["run_prepared"](lvm, label, Path(target), Path(output), Path(catalog), lv == "1",
                                  None if profile == "-" else profile, int(workers), env,
                                  pointing_note=None if note == "-" else note)
            res = str(r)
        except Exception as exc:  # noqa: BLE001
            res = f"ERR\t{type(exc).__name__}: {exc}"
    return res, out.getvalue(), fake_sys.stderr.getvalue()


def tree(root):
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else b"<dir>") for p in sorted(root.rglob("*"))}


def norm(s, root):
    s = s.replace(str(root), "<R>")
    return re.sub(r"tmp[a-z0-9_]{8}", "tmpXXXXXXXX", s)


def main():
    ref, broot = Path(sys.argv[1]), Path(sys.argv[2])
    frames = {Path(f).name.split("-")[-1].split(".")[0]: f for f in glob.glob(str(broot / "*/*/*/lvmSFrame-bin-*.fits"))}
    seed = ref / "_legacy/lvm_LV_galaxies.csv"
    generic = yaml.safe_load((ref / "_legacy/lvm-dap_SN5_general_2.1.6.yaml").read_text())
    if not {"00006101", "00003489"} <= set(frames) or not seed.is_file():
        raise SystemExit(f"FAIL: inputs not found {sorted(frames)}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stub = tmp / "bin"
        stub.mkdir()
        for name, text in (("lvm-dap-conf", CONF), ("lvm-dap-clean-st-mw", CLEAN)):
            (stub / name).write_text(text)
            (stub / name).chmod(0o755)
        nostub = tmp / "nobin"
        nostub.mkdir()
        h = fits.getheader(frames["00006101"])
        h["OBJECT"] = "   "
        noobj = tmp / "noobject.fits"
        fits.PrimaryHDU(header=h).writeto(noobj)
        f6101, f3489 = frames["00006101"], frames["00003489"]
        cases = [
            # name, lvm, label, lv, profile, workers, note, mode, config edit, bin, setup
            ("single", f6101, "dap-6101", "0", "-", "1", "-", "", None, stub, None),
            ("single_profile", f6101, "dap-6101", "0", "compact", "3", "-", "", None, stub, None),
            ("cloud", f6101, "dap-6101", "1", "full", "2", "-", "", {"gas_prior_source": "LMC"}, stub, None),
            ("cloud_magbridge", f6101, "x", "0", "-", "1", "-", "", {"gas_prior_source": "MagBridge"}, stub, None),
            ("note", f6101, "dap-6101", "1", "-", "1", "near the LMC (0.8 deg)", "", None, stub, None),
            ("note_empty", f6101, "dap-6101", "1", "compact", "2", "", "", None, stub, None),
            ("lv_ok", f6101, "dap-6101", "1", "compact", "2", "-", "", None, stub, None),
            ("lv_ok_fits", f6101, "dap-6101", "1", "-", "1", "-", "plainfits", None, stub, None),
            ("lv_conf_fail", f6101, "dap-6101", "1", "-", "1", "-", "conf_fail", None, stub, None),
            ("lv_conf_nofile", f6101, "dap-6101", "1", "-", "1", "-", "conf_nofile", None, stub, None),
            ("lv_clean_fail", f6101, "dap-6101", "1", "full", "4", "-", "clean_fail", None, stub, None),
            ("lv_clean_nofile", f6101, "dap-6101", "1", "-", "1", "-", "clean_nofile", None, stub, None),
            ("lv_no_object", str(noobj), "dap-6101", "1", "-", "1", "-", "", None, stub, None),
            ("lv_not_in_catalog", f3489, "dap-3489", "1", "-", "1", "-", "", None, stub, None),
            ("lv_pre_exists", f6101, "dap-6101", "1", "-", "1", "-", "", None, stub, "predir"),
            ("lv_pre_is_file", f6101, "dap-6101", "1", "-", "1", "-", "", None, stub, "prefile"),
            ("yaml_list", f6101, "dap-6101", "0", "-", "1", "-", "", "LIST", stub, None),
            ("yaml_missing", f6101, "dap-6101", "0", "-", "1", "-", "", "MISSING", stub, None),
            ("killed", f6101, "dap-6101", "0", "-", "1", "-", "conf_kill", None, stub, None),
            ("no_executable", f6101, "dap-6101", "0", "-", "1", "-", "", None, nostub, None),
            ("label_quoting", f6101, "it's a label", "0", "-", "1", "-", "", None, stub, None),
            ("lv_label_space", f6101, "dap 6101", "1", "-", "1", "-", "", None, stub, None),
            ("lv_cloud_not_bool", f6101, "dap-6101", "1", "-", "1", "-", "", {"gas_prior_source": 5}, stub, None),
        ]
        lines, plans = [], []
        for name, lvm, label, lv, profile, workers, note, mode, edit, bindir, setup in cases:
            plan = {}
            for side in ("py", "rs"):
                root = tmp / name / side
                output = root / "out"
                output.mkdir(parents=True)
                target = output / f"{label}.yaml"
                cfg = dict(generic, output_path=str(output))
                if isinstance(edit, dict):
                    cfg.update(edit)
                if edit == "LIST":
                    target.write_text("- a\n- b\n")
                elif edit != "MISSING":
                    target.write_text(yaml.safe_dump(cfg, sort_keys=False))
                if setup == "predir":
                    (output / f"preliminar_tmp_{label}").mkdir()
                if setup == "prefile":
                    (output / f"preliminar_tmp_{label}").write_text("x")
                log = root / "stub.log"
                env = {"PATH": "/usr/bin:/bin", "STUB_LOG": str(log), "STUB_MODE": mode, "TMPDIR": str(root)}
                a = [lvm, label, str(target), str(output), str(seed), lv, profile, workers, note, str(bindir), str(seed)]
                plan[side] = (root, output, log, a, env)
            root, output, log, a, env = plan["rs"]
            lines.append("\t".join(a + [f"{k}={v}" for k, v in env.items()]))
            plans.append((name, plan))
        with native_driver(None, DRIVER) as drv:
            outs = drv(("\n".join(lines) + "\n").encode()).decode().splitlines()
        same = 0
        for (name, plan), line in zip(plans, outs):
            so, se = (bytes.fromhex(x).decode() for x in line.split("\t"))
            se, _, rres = se.rpartition("\n@@RESULT ")
            root, output, log, a, env = plan["py"]
            import os
            old = os.environ.get("TMPDIR")
            os.environ["TMPDIR"] = env["TMPDIR"]
            tempfile.tempdir = None
            try:
                pres, pso, pse = python_side(ref, a, env)
            finally:
                if old is None:
                    os.environ.pop("TMPDIR")
                else:
                    os.environ["TMPDIR"] = old
                tempfile.tempdir = None
            rroot = plan["rs"][0]
            got_py = (norm(pres, root), norm(pso, root), norm(pse, root),
                      norm(log.read_text(), root) if log.exists() else None,
                      {k: norm(v.decode(errors="replace"), root) for k, v in tree(output).items()})
            rlog = plan["rs"][2]
            got_rs = (norm(rres, rroot), norm(so, rroot), norm(se, rroot),
                      norm(rlog.read_text(), rroot) if rlog.exists() else None,
                      {k: norm(v.decode(errors="replace"), rroot) for k, v in tree(plan["rs"][1]).items()})
            if got_py != got_rs:
                for i, what in enumerate(("result", "stdout", "stderr", "stub log", "output tree")):
                    if got_py[i] != got_rs[i]:
                        raise SystemExit(f"FAIL {name} {what}:\nPython {got_py[i]!r}\nRust   {got_rs[i]!r}")
            same += 1
            print(f"same {name}: {got_py[0][:90]} | files {len(got_py[4])} | stderr {got_py[2].strip()[:70]!r}")
        print(f"run_prepared: {same} of {len(plans)} cases identical (result, stdout, stderr, stub log, output tree)")
        if same != len(plans):
            raise SystemExit("FAIL: incomplete replay")


if __name__ == "__main__":
    main()
