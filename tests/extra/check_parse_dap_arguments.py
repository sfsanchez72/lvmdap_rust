"""Replay of the Rust port of lvmdap.dap_core.parse_dap_arguments (src/dap_args.rs).

Inputs:
- the twelve shipped DAP YAML configurations (_legacy and _examples);
- edited copies of the 2.1.6 configuration: string-valued options, set_defaults keys, non-identifier keys, the
  `..` substitution, a non-str lvmdap_dir, non-str keys, the flux-scale conflict, invalid pilot and worker values;
- one binned SFrame path as LVM_FILE (only its name is used).

Argument vectors cover: help; missing positionals in either pass; every static option (including nargs='?' forms
and abbreviations); the Gaia SUPPRESS options; YAML-defined options given on the command line; type and choice
errors in both passes; --flux-scale; unrecognized arguments; SLURM_CPUS_PER_TASK.

Compared:
- the outcome: the namespace as an ordered (name, repr) list, the SystemExit code, or the exception text;
- stdout, stderr, and whether sys.excepthook became _no_traceback.

usage: python3 check_parse_dap_arguments.py REF BIN_ROOT
"""
import argparse
import contextlib
import glob
import io
import os
import re
import sys
import tempfile
import types
from pathlib import Path
from pprint import pprint

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference as load  # noqa: E402

DRIVER = r'''
use std::io::{BufRead, Write};
use lvmdap_rs::dap_args::{parse_dap_arguments, DapArgsOutcome};
use lvmdap_rs::pyyaml_dump::py_repr_value;
fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }
fn unhex(s: &str) -> String { String::from_utf8((0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let mut f: Vec<String> = l.split('\t').map(unhex).collect();
        let slurm = f.remove(0);
        let slurm = if slurm == "<unset>" { None } else { Some(slurm.as_str()) };
        let r = parse_dap_arguments("lvm-dap-conf", &f, slurm);
        let tag = match &r.outcome {
            DapArgsOutcome::Args(ns) => format!("ARGS {}", ns.iter().map(|(k, v)| format!("{k}={}", py_repr_value(v).unwrap())).collect::<Vec<_>>().join("\u{1f}")),
            DapArgsOutcome::Exit(c) => format!("EXIT {c}"),
            DapArgsOutcome::Exception(e) => format!("ERR {e}"),
        };
        println!("{}\t{}\t{}\t{}", hex(tag.as_bytes()), hex(r.stdout.as_bytes()), hex(r.stderr.as_bytes()), r.hooked);
        std::io::stdout().flush().unwrap();
    }
}
'''


def python_side(ref):
    g = {"argparse": argparse, "sys": sys, "yaml": yaml, "np": np, "pprint": pprint}
    load(str(ref), "lvmdap/dap_core.py", {"str_to_bool", "resolve_pilot_fit", "parse_dap_arguments"}, g)

    def _no_traceback(*a):  # sentinel
        pass
    g["_no_traceback"] = _no_traceback
    fp = {"os": os}
    load(str(ref), "lvmdap/fiber_parallel.py", {"worker_count"}, fp)
    mods = {"lvmdap": types.ModuleType("lvmdap"), "lvmdap.fiber_parallel": types.ModuleType("lvmdap.fiber_parallel"),
            "matplotlib": types.ModuleType("matplotlib")}
    mods["lvmdap.fiber_parallel"].worker_count = fp["worker_count"]
    mods["matplotlib"].use = lambda name: None
    return g, mods


def run_python(g, mods, argv, slurm):
    saved_mods = {k: sys.modules.get(k) for k in mods}
    saved = (sys.excepthook, sys.argv[0], os.environ.get("SLURM_CPUS_PER_TASK"))
    out, err = io.StringIO(), io.StringIO()
    try:
        sys.modules.update(mods)
        sys.argv[0] = "/opt/bin/lvm-dap-conf"
        if slurm is None:
            os.environ.pop("SLURM_CPUS_PER_TASK", None)
        else:
            os.environ["SLURM_CPUS_PER_TASK"] = slurm
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                ns = g["parse_dap_arguments"](list(argv))
                res = "ARGS " + "\x1f".join(f"{k}={v!r}" for k, v in vars(ns).items())
            except SystemExit as exc:
                res = f"EXIT {exc.code}"
            except Exception as exc:  # noqa: BLE001
                res = f"ERR {type(exc).__name__}: {exc}"
        hooked = sys.excepthook is g["_no_traceback"]
    finally:
        sys.excepthook, sys.argv[0] = saved[0], saved[1]
        if saved[2] is None:
            os.environ.pop("SLURM_CPUS_PER_TASK", None)
        else:
            os.environ["SLURM_CPUS_PER_TASK"] = saved[2]
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return res, out.getvalue(), err.getvalue(), hooked


def main():
    ref, broot = Path(sys.argv[1]), Path(sys.argv[2])
    frame = sorted(glob.glob(str(broot / "*/*/*/lvmSFrame-bin-00006109.fits")))[0]
    configs = sorted(str(p) for p in list((ref / "_legacy").glob("lvm-dap*.yaml")) + list((ref / "_examples").glob("lvm-dap*.yaml")))
    base_text = (ref / "_legacy/lvm-dap_SN5_general_2.1.6.yaml").read_text()
    g, mods = python_side(ref)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def edited(name, text):
            p = tmp / f"{name}.yaml"
            p.write_text(text)
            return str(p)

        def setkey(key, value, text=base_text):
            if re.search(rf"(?m)^{re.escape(key)}:", text):
                return re.sub(rf"(?m)^{re.escape(key)}:.*$", f"{key}: {value}", text)
            return text + f"{key}: {value}\n"

        Y = {
            "list": edited("list", "- a\n- b\n"),
            "plot_str": edited("plot_str", setkey("plot", '"1"')),
            "plot_true": edited("plot_true", setkey("plot", "true")),
            "gzip_str": edited("gzip_str", setkey("gzip", '"yes"')),
            "gzip_bad": edited("gzip_bad", setkey("gzip", '"maybe"')),
            "radius_str": edited("radius_str", setkey("gaia_radius", '"0.5"')),
            "radius_bad": edited("radius_bad", setkey("gaia_radius", '"wide"')),
            "nmax_str": edited("nmax_str", setkey("gaia_star_nmax", '"40"')),
            "in_cube_dash": edited("in_cube_dash", setkey("in-cube", "1")),
            "help_key": edited("help_key", setkey("help", "1")),
            "pilot_null": edited("pilot_null", setkey("do_pilot_fit", "null")),
            "pilot_bad": edited("pilot_bad", setkey("do_pilot_fit", "maybe")),
            "pilot_int": edited("pilot_int", setkey("do_pilot_fit", "1")),
            "workers_float": edited("workers_float", setkey("fiber_workers", "2.5")),
            "workers_str": edited("workers_str", setkey("fiber_workers", '"4"')),
            "workers_true": edited("workers_true", setkey("fiber_workers", "true")),
            "profile_odd": edited("profile_odd", setkey("output_profile", "huge")),
            "flux_dash": edited("flux_dash", setkey("flux-scale", "[0, 1]")),
            "flux_under": edited("flux_under", setkey("flux_scale", "[0, 2]")),
            "dir_real": edited("dir_real", setkey("lvmdap_dir", "/opt/lvmdap")),
            "dir_none": edited("dir_none", setkey("lvmdap_dir", "null")),
            "dir_int": edited("dir_int", setkey("lvmdap_dir", "7")),
            "int_key": edited("int_key", base_text + "5: five\n"),
            "debug_yaml": edited("debug_yaml", setkey("debug", "true")),
            "stellar_ccf": edited("stellar_ccf", base_text + "stellar_ccf: true\nstellar-ccf: 1\n"),
            "dash_key": edited("dash_key", base_text + "1st-pass: x\nsome key: 3\n"),
            "gaia_offline_yaml": edited("gaia_offline_yaml", setkey("gaia_offline", '"on"')),
            "method_yaml": edited("method_yaml", setkey("gaia_star_cleaning_method", "weird")),
            "empty": edited("empty", ""),
        }
        base = configs[configs.index(str(ref / "_legacy/lvm-dap_SN5_general_2.1.6.yaml"))]
        P = [frame, "dap-6109", base]
        cases = []
        for c in configs:
            cases.append((f"config {Path(c).name}", [frame, "lab", c], None))
        cases += [
            ("help", ["-h"], None), ("help_abbrev", ["--he"], None), ("no_args", [], None),
            ("two_positionals", [frame, "lab"], None),
            ("debug", ["-d", *P], None), ("debug_long", [*P, "--debug"], "3"),
            ("statics", [*P, "--lvmsim", "--in_rss", "--in-cube", "--create-cube-mask", "false", "--gzip", "--plot", "2",
                         "--verbose", "yes", "--remask=on", "--full_verbose", "0", "--output-profile", "full",
                         "--do-pilot-fit", "true", "--fiber-workers", "3"], None),
            ("optional_const", [*P, "--verbose", "--remask", "--gzip"], None),
            ("optional_before_positional", ["--gzip", *P], None),
            ("bad_bool", [*P, "--gzip", "maybe"], None),
            ("bad_plot", [*P, "--plot", "x"], None),
            ("overflow_plot", [*P, "--plot", "99999999999999999999"], None),
            ("plot_one", [*P, "--plot", " 1 "], None),
            ("bad_choice", [*P, "--output_profile", "huge"], None),
            ("bad_workers", [*P, "--fiber-workers", "x"], None),
            ("workers_zero", [*P, "--fiber-workers", "0"], None),
            ("slurm_4", P, "4"), ("slurm_0", P, "0"), ("slurm_bad", P, "two"),
            ("yaml_override", [*P, "--stellar_grid_detect_nsigma", "7", "--emission-lines-file", "x.LVM"], None),
            ("yaml_override_eq", [*P, "--stellar_kinematics_method=ccf"], None),
            ("gaia", [*P, "--gaia-offline", "--gaia_refresh", "false", "--gaia-radius", "0.5", "--gaia_star_nmax", "40",
                      "--gaia-tap-url", "http://example.invalid/tap", "--gaia-star-cleaning-method", "interpolate"], None),
            ("gaia_bad_nmax", [*P, "--gaia-star-nmax", "x"], None),
            ("gaia_bad_choice", [*P, "--gaia-star-cleaning-method", "both"], None),
            ("gaia_bool_bad", [*P, "--gaia-foreground", "perhaps"], None),
            ("flux_scale", [*P, "--flux-scale", "0", "2.5"], None),
            ("flux_scale_one", [*P, "--flux-scale", "1"], None),
            ("flux_scale_bad", [*P, "--flux-scale", "a", "b"], None),
            ("unrecognized", [*P, "--no-such-option", "3"], None),
            ("unrecognized_positional", [*P, "extra"], None),
            ("ambiguous", [*P, "--gaia", "1"], None),
            ("ambiguous_flux", [*P, "--flux", "1", "2"], None),
            ("second_pass_missing", [frame, "--stellar_grid_detect_nsigma", "lab", base], None),
            ("double_dash", ["--plot", "2", "--", *P], None),
            ("missing_yaml", [frame, "lab", str(tmp / "nope.yaml")], None),
        ]
        for k, y in Y.items():
            cases.append((f"yaml {k}", [frame, "lab", y], None))
        cases.append(("yaml gzip_bad given", [frame, "lab", Y["gzip_bad"], "--gzip", "no"], None))
        cases.append(("yaml radius_bad given", [frame, "lab", Y["radius_bad"], "--gaia-radius", "0.1"], None))

        lines = ["\t".join(x.encode().hex() for x in ["<unset>" if s is None else s, *argv]) for _, argv, s in cases]
        with native_driver(None, DRIVER) as drv:
            outs = drv(("\n".join(lines) + "\n").encode()).decode().splitlines()
        same = 0
        for (name, argv, slurm), line in zip(cases, outs):
            t, o, e, h = line.split("\t")
            got_rs = (bytes.fromhex(t).decode(), bytes.fromhex(o).decode(), bytes.fromhex(e).decode(), h == "true")
            got_py = run_python(g, mods, argv, slurm)
            if got_py != got_rs:
                for i, what in enumerate(("outcome", "stdout", "stderr", "hooked")):
                    if got_py[i] != got_rs[i]:
                        a, b = got_py[i], got_rs[i]
                        if isinstance(a, str) and isinstance(b, str):
                            k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                            a, b = a[max(0, k - 150):k + 150], b[max(0, k - 150):k + 150]
                        raise SystemExit(f"FAIL {name} {what} (argv {argv}):\nPython {a!r}\nRust   {b!r}")
            same += 1
            print(f"same {name}: {got_py[0][:90]!r} | stderr {got_py[2].strip()[-80:]!r} | hooked {got_py[3]}")
        print(f"parse_dap_arguments: {same} of {len(cases)} argument vectors identical (namespace, stdout, stderr, excepthook)")
        if same != len(cases):
            raise SystemExit("FAIL: incomplete replay")


if __name__ == "__main__":
    main()
