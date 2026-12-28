"""Replay lvmdap/_cmdline/dap.231118.py and dap.231124.py `_dap_yaml` and `_main` (src/dap_2311_yaml.rs) against the
pinned functions under py312 (NumPy 2.3.5, PyYAML 6.0.3, CPython 3.12 argparse).

Both bodies are executed from the pinned sources with their module-level names (sys, argparse, np, yaml, pprint,
_no_traceback). Under NumPy 2, `type=np.float` raises AttributeError.
Inputs: the pinned real configurations (_examples/lvm-dap_6109_end_to_end.yaml, lvm-dap_SN5_general.yaml,
_legacy/lvm-dap_fast.yaml) and crafted ones: no lvmdap_dir, a non-str lvmdap_dir, an int key, a 'debug' key
(conflict), an empty key, a list document, an empty document, malformed YAML, a missing file.
Also: -h, a missing positional, an option given before the YAML options exist (unrecognized), --debug.
`_main` of both modules (any arguments, -h included) raises the same AttributeError while building its parser.
Compared, per case and module: stdout, stderr, the outcome (exit code or 'Type: message'), and whether
sys.excepthook is _no_traceback. COLUMNS=80, prog 'lvm-dap-yaml'.

usage: python3 check_dap_2311_yaml.py REF
"""
import argparse
import ast
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path
from pprint import pprint

import numpy as np
import yaml

from check_wls import native_driver

PROG = "lvm-dap-yaml"
DRIVER = r'''
use std::io::BufRead;
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let argv: Vec<String> = l.split('\u{1f}').filter(|s| !s.is_empty()).map(str::to_string).collect();
        let (main, argv) = if argv.first().map(|s| s.as_str()) == Some("@MAIN") { (true, argv[1..].to_vec()) } else { (false, argv) };
        let r = if main { lvmdap_rs::dap_2311_yaml::dap_2311_main(&argv) } else { lvmdap_rs::dap_2311_yaml::dap_2311_yaml("lvm-dap-yaml", &argv, 80) };
        let o = match r.outcome { lvmdap_rs::dap_2311_yaml::Outcome::Exit(c) => format!("Exit({c})"),
                                  lvmdap_rs::dap_2311_yaml::Outcome::Exception(e) => format!("Exception({e})") };
        println!("{}", [o, r.stdout, r.stderr, r.hooked.to_string()].map(|s| s.replace('\n', "\u{2424}")).join("\u{1d}"));
    }
}
'''


def load(ref, module):
    tree = ast.parse(Path(ref, "lvmdap/_cmdline", module).read_text())
    ns = {"sys": sys, "argparse": argparse, "np": np, "yaml": yaml, "pprint": pprint}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in ("_dap_yaml", "_main", "_no_traceback"):
            exec(compile(ast.Module([n], []), module, "exec"), ns)
    return ns


def main():
    ref = sys.argv[1]
    os.environ["COLUMNS"] = "80"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        crafted = {
            "nodir.yaml": "rsp_file: ../x.fits\nlabel2: a\n",
            "intdir.yaml": "lvmdap_dir: 3\nrsp_file: ../x.fits\n",
            "nonedir.yaml": "lvmdap_dir:\nrsp_file: ../x.fits\n",
            "intkey.yaml": "lvmdap_dir: /d\n12: 5\n",
            "nullkey.yaml": "lvmdap_dir: /d\n~: 5\n",
            "debugkey.yaml": "lvmdap_dir: /d\nsigma_gas: 3\ndebug: true\n",
            "helpkey.yaml": "lvmdap_dir: /d\nhelp: 1\n",
            "emptykey.yaml": "lvmdap_dir: /d\n'': 1\n",
            "dashkey.yaml": "lvmdap_dir: /d\n'-': 1\n",
            "list.yaml": "- a\n- b\n",
            "empty.yaml": "",
            "scalar.yaml": "hello\n",
            "bad.yaml": "a: [1, 2\nb: 3\n",
            "plain.yaml": "lvmdap_dir: /opt/lvmdap\nrsp_file: ../_fitting-data/x.fits\nw_range: [3600, 9600]\nflux_scale_org: [-1, 1]\n",
        }
        for k, v in crafted.items():
            (tmp / k).write_text(v)
        real = [str(Path(ref) / p) for p in ("_examples/lvm-dap_6109_end_to_end.yaml", "_examples/lvm-dap_SN5_general.yaml",
                                            "_legacy/lvm-dap_fast.yaml")]
        cases = [["-h"], ["in.fits", "lab"], ["in.fits", "lab", real[0], "--rsp_file", "x"], ["in.fits", "lab", real[0], "-d"]]
        cases += [["in.fits", "lab", r] for r in real]
        cases += [["in.fits", "lab", str(tmp / k)] for k in crafted]
        cases += [["in.fits", "lab", str(tmp / "missing.yaml")], ["--debug", "a b", "it's", str(tmp / "plain.yaml")]]
        main_cases = [["@MAIN"], ["@MAIN", "-h"], ["@MAIN", "spec.txt", "rsp.fits", "2.5", "lab"], ["@MAIN", "--bogus"]]
        cases += main_cases
        lines = ["\x1f".join(c) + "\x1f" for c in cases]
        with native_driver(None, DRIVER) as run:
            got = run(("\n".join(lines) + "\n").encode()).decode().split("\n")[:-1]
        bad = total = 0
        for module in ("dap.231118.py", "dap.231124.py"):
            ns = load(ref, module)
            for c, g in zip(cases, got):
                out, err = io.StringIO(), io.StringIO()
                hook = sys.excepthook
                sys.argv = [f"/usr/local/bin/{PROG}"]
                try:
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        if c and c[0] == "@MAIN":
                            ns["_main"](list(c[1:]))
                        else:
                            ns["_dap_yaml"](list(c))
                    outcome = "Done"
                except SystemExit as e:
                    outcome = f"Exit({e.code})"
                except Exception as e:  # noqa: BLE001
                    outcome = f"Exception({type(e).__name__}: {e})"
                hooked = sys.excepthook is ns["_no_traceback"]
                sys.excepthook = hook
                want = [outcome, out.getvalue(), err.getvalue(), str(hooked).lower()]
                have = [x.replace("\u2424", "\n") for x in g.split("\x1d")]
                total += 1
                if want != have:
                    bad += 1
                    print(f"{module} {c}: MISMATCH")
                    for nm, a, b in zip(("outcome", "stdout", "stderr", "hooked"), want, have):
                        if a != b:
                            print(f"  {nm}: py={a[:300]!r}\n  {nm}: rs={b[:300]!r}")
                else:
                    print(f"{module} {c[-1][-40:]}: ok {outcome[:90]!r}")
        print(f"{total - bad}/{total} identical")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
