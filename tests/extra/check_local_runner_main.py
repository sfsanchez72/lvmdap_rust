"""Replay of the Rust ports of lvmdap._cmdline.local_runner.main and py_json.loads (CPython 3.12 json.loads).

Part 1, json.loads: fixed malformed and valid documents, and random documents built from JSON tokens. Compared:
the repr of the value or the JSONDecodeError text.

Part 2, main: the commands launched from `Path(sys.executable).parent` are shell stubs:
- `lvm-dap-yaml-set-z` copies the generic YAML to the target, optionally editing it;
- `lvm-dap-pointing-type` prints a classification JSON chosen by STUB_MODE;
- `lvm-dap-conf` and `lvm-dap-clean-st-mw` are those of check_run_prepared.py.
Each stub logs its argv. The real commands are separate ledger items.
Inputs: the binned SFrames 6101 (Local Volume row) and 3489, the pinned generic YAML and the seed catalogue.

Cases cover help, argparse errors, the catalogue-directory and non-mapping errors, the default YAML and catalogue
(~ expanded with HOME), relative paths through a symlink, nested output creation, the set-z failure, every
classification outcome (malformed JSON, CRLF output, non-dict JSON, a missing type, notes), the Cloud path, a
missing executable and option abbreviations.

Compared: the return value, SystemExit code or exception text; stdout; stderr; the stub log; and every file left
under the side's root (path and bytes). Each side's root and the random temporary directory name are normalised.

usage: python3 check_local_runner_main.py REF BIN_ROOT
"""
import ast
import contextlib
import glob
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference as load  # noqa: E402
from check_run_prepared import CONF, CLEAN  # noqa: E402

DRIVER = r'''
use std::io::{BufRead, Write};
use std::path::Path;
use lvmdap_rs::local_runner::{local_runner_main, py_resolve, MainResult};
use lvmdap_rs::pyyaml_dump::py_repr_value;
fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }
fn unhex(s: &str) -> String { String::from_utf8((0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && args[1] == "case" {
        // case root bin seed n env... argv...
        let (root, bin, seed) = (&args[2], &args[3], &args[4]);
        let n: usize = args[5].parse().unwrap();
        let environ: Vec<(String, String)> = args[6..6 + n].iter().map(|kv| { let (k, v) = kv.split_once('=').unwrap(); (k.into(), v.into()) }).collect();
        let argv = &args[6 + n..];
        let file = py_resolve(&format!("{root}/lvmdap/_cmdline/local_runner.py")).unwrap();
        let parents2 = file.rsplitn(4, '/').nth(3).unwrap().to_string();
        let r = local_runner_main("lvm-dap-local", argv, Path::new(&parents2), Path::new(bin), &environ, Path::new(seed));
        let tag = match r {
            MainResult::Return(c) => format!("RET {c}"),
            MainResult::Exit(c, o, e) => { print!("{o}"); eprint!("{e}"); format!("EXIT {c}") }
            MainResult::Exception(e) => format!("ERR {e}"),
        };
        std::io::stdout().flush().unwrap();
        eprint!("\n@@RESULT {tag}");
        return;
    }
    let me = std::env::current_exe().unwrap();
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        if let Some(t) = l.strip_prefix("J\t") {
            let t = unhex(t);
            let r = match lvmdap_rs::py_json::loads(&t) { Ok(v) => py_repr_value(&v).unwrap_or_else(|e| format!("REPR-ERR {e}")), Err(e) => format!("ERR {e}") };
            println!("{}", hex(r.as_bytes()));
            continue;
        }
        let a: Vec<String> = l.split('\t').map(unhex).collect();
        // a[0] = cwd, a[1..] = case arguments; the child's own TMPDIR is the case's
        let n: usize = a[4].parse().unwrap();
        let tmpdir = a[5..5 + n].iter().find_map(|kv| kv.strip_prefix("TMPDIR=")).unwrap().to_string();
        let o = std::process::Command::new(&me).arg("case").args(&a[1..]).current_dir(&a[0]).env_clear()
            .env("TMPDIR", tmpdir).output().unwrap();
        println!("{}\t{}", hex(&o.stdout), hex(&o.stderr));
        std::io::stdout().flush().unwrap();
    }
}
'''

SETZ = r'''#!/bin/sh
echo "set-z $*" >> "$STUB_LOG"
echo "PATH $PATH" >> "$STUB_LOG"
case "$STUB_MODE" in *setz_fail*) exit 5;; esac
case "$STUB_MODE" in *setz_list*) printf -- '- a\n' > "$4"; exit 0;; esac
case "$STUB_MODE" in *setz_empty*) : > "$4"; exit 0;; esac
cp "$3" "$4"
case "$STUB_MODE" in *setz_cloud*) echo "gas_prior_source: SMC" >> "$4";; esac
case "$STUB_MODE" in *setz_noradius*) sed -i '/^gaia_radius:/d' "$4";; esac
case "$STUB_MODE" in *setz_radius_int*) sed -i 's/^gaia_radius:.*/gaia_radius: 1/' "$4";; esac
exit 0
'''
POINT = r'''#!/bin/sh
echo "pointing $*" >> "$STUB_LOG"
case "$STUB_MODE" in
  *pt_fail*) exit 6;;
  *pt_lv_note*) printf '{"type": "lv", "note": "close to M31"}';;
  *pt_lv*) printf '{"type": "lv", "name": "NGC1365"}\n';;
  *pt_note*) printf '{"type": "background", "note": "near the LMC"}';;
  *pt_badjson*) printf 'Traceback?';;
  *pt_list*) printf '[1, 2]';;
  *pt_str*) printf '"lv"';;
  *pt_int*) printf ' 3 ';;
  *pt_notype*) printf '{"kind": "lv"}';;
  *pt_crlf*) printf '{"type":\r\n "lv",\r "note": ""}\r\n';;
  *pt_nullnote*) printf '{"type": "lv", "note": null}';;
  *pt_null*) printf 'null';;
  *pt_objnote*) printf '{"type": "other", "note": {"a": [1, 2.5, true, null], "b": "x"}}';;
  *pt_extra*) printf '{"type": "lv"} {}';;
  *) printf '{"type": "background"}';;
esac
exit 0
'''


def json_part(drv_path_env):
    fixed = ["", " ", "{", '{"a"', '{"a":', '{"a":1', '{"a":1,', '{"a":1,}', "{,}", "[", "[1", "[1,", "[1,]", "[,]",
             '"abc', '"a\\x"', '"a\\u12"', '"a\\u12g4"', '"a\nb"', '"\\', '"\\u', "tru", "nul", "-", "-a", "01", "1.",
             "1.e5", "1e", "1e+", '{"a" 1}', '{"a":1 "b":2}', "[1 2]", "1 2", "\ufeff{}", "NaN", "-Infinity",
             "Infinity", "[-]", '{"a":}', "{1:2}", '"x\\', '"x\\u00', '"\\ud83d\\ude00"', '"\\u00e9\\n\\t\\/\\b\\f\\r"',
             '{"a": 1, "a": 2, "b": [true, false, null]}', "1E5", "-0", "-0.0", "1e400", "-1e-400", "123456789012345678",
             '  {"x" : [ 1 , 2.50 ] }  \n', '"\\u1234', '\n\n  [1,\n 2,]', "[[[[]]]]", '{"a":{"b":{}}}', "\t\r\n7",
             '"\x7f"', '"\x1f"', "0.1e-2", "2.", "[01]", '"\\ud83d\\u0041"', "truex", "true false", "[true,]"]
    rnd = random.Random(20261224)
    toks = ['{', '}', '[', ']', ',', ':', ' ', '\n', '"k"', '"v\\n"', '1', '-2.5e3', 'true', 'null', 'NaN', '"', '\\',
            '0', '.', 'e', '-', 'x', '"\\u00', '\r']
    docs = fixed + ["".join(rnd.choice(toks) for _ in range(rnd.randint(1, 12))) for _ in range(3000)]
    want = []
    for d in docs:
        try:
            want.append(repr(json.loads(d)))
        except json.JSONDecodeError as exc:
            want.append(f"ERR JSONDecodeError: {exc}")
    return docs, want


def run_python(ref, root, bindir, seed, environ, argv, cwd):
    src = (ref / "lvmdap/_cmdline/local_runner.py").read_text()
    g = {"__file__": str(Path(root) / "lvmdap/_cmdline/local_runner.py"),
         "__doc__": ast.get_docstring(ast.parse(src), clean=False), "SEED_CATALOG": Path(seed)}
    exec("import argparse, csv, json, os, shlex, subprocess, sys\nfrom pathlib import Path\n"
         "from tempfile import TemporaryDirectory\nfrom astropy.io import fits\nimport yaml\n"
         "DEFAULT_CATALOG = '~/.cache/lvmdap/lvm_LV_galaxies.csv'\nCLOUDS = ('LMC', 'SMC', 'MagBridge')\n", g)
    load(str(ref), "lvmdap/_cmdline/local_runner.py",
         {"run_command", "write_yaml", "write_exposure_catalog", "run_prepared", "main"}, g)
    saved = (dict(os.environ), sys.executable, sys.argv[0], os.getcwd())
    out, err = io.StringIO(), io.StringIO()
    try:
        os.environ.clear()
        os.environ.update(environ)
        tempfile.tempdir = None
        sys.executable = str(Path(bindir) / "python")
        sys.argv[0] = "/somewhere/lvm-dap-local"
        os.chdir(cwd)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                res = f"RET {g['main'](argv)}"
            except SystemExit as exc:
                res = f"EXIT {exc.code}"
            except Exception as exc:  # noqa: BLE001
                res = f"ERR {type(exc).__name__}: {exc}"
    finally:
        os.environ.clear()
        os.environ.update(saved[0])
        tempfile.tempdir = None
        sys.executable, sys.argv[0] = saved[1], saved[2]
        os.chdir(saved[3])
    return res, out.getvalue(), err.getvalue()


def tree(root):
    out = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if rel.startswith(("bin", "nobin", "lvmdap", "_legacy", "home/.cache")) or p.is_symlink():
            continue
        out[rel] = p.read_bytes() if p.is_file() else b"<dir>"
    return out


def norm(s, root):
    s = s.replace(str(root), "<R>")
    return re.sub(r"tmp[a-z0-9_]{8}", "tmpXXXXXXXX", s)


def main():
    ref, broot = Path(sys.argv[1]), Path(sys.argv[2])
    frames = {Path(f).name.split("-")[-1].split(".")[0]: f for f in glob.glob(str(broot / "*/*/*/lvmSFrame-bin-*.fits"))}
    seed = ref / "_legacy/lvm_LV_galaxies.csv"
    if not {"00006101", "00003489"} <= set(frames) or not seed.is_file():
        raise SystemExit(f"FAIL: inputs not found {sorted(frames)}")
    f6101, f3489 = frames["00006101"], frames["00003489"]
    generic = ref / "_legacy/lvm-dap_SN5_general_2.1.6.yaml"

    docs, want = json_part(None)
    with tempfile.TemporaryDirectory() as tmp, native_driver(None, DRIVER) as drv:
        payload = ("\n".join("J\t" + d.encode().hex() for d in docs) + "\n").encode()
        got = [bytes.fromhex(x).decode() for x in drv(payload).decode().splitlines()]
        def lone_surrogate(d):
            try:
                json.loads(d).encode("utf-8")
            except UnicodeEncodeError:
                return True
            except Exception:  # noqa: BLE001
                return False
            return False
        refused = [d for d, w, g in zip(docs, want, got)
                   if w != g and g == "ERR Unsupported: json string with a lone surrogate" and lone_surrogate(d)]
        bad = [(d, w, g) for d, w, g in zip(docs, want, got) if w != g and d not in refused]
        if bad or len(got) != len(docs):
            d, w, g = bad[0] if bad else ("", "", "count")
            raise SystemExit(f"FAIL json {d!r}:\nPython {w!r}\nRust   {g!r}\n({len(bad)} differ)")
        nerr = sum(w.startswith("ERR") for w in want)
        print(f"json.loads: {len(docs) - len(refused)} of {len(docs)} documents identical ({nerr} errors), "
              f"{len(refused)} documented refusal(s) (lone surrogate)")

        tmp = Path(tmp)
        cases = []
        R = "<ROOT>"

        def base(lvm=f6101, label="dap-6101", out=f"{R}/out", extra=()):
            return [lvm, label, "--rsp-file", f"{R}/rsp.fits", "--rsp-nl-file", f"{R}/rsp_nl.fits", "--output-path", out,
                    "--catalog-cache", str(seed), *extra]

        def case(name, argv, mode="", setup=(), cwd="."):
            cases.append((name, argv, mode, setup, cwd))

        case("help", ["-h"])
        case("no_args", [])
        case("missing_required", [f6101, "x"])
        case("missing_one_required", [f6101, "x", "--rsp-file", "a", "--rsp-nl-file", "b"])
        case("bad_choice", base(extra=["--output-profile", "huge"]))
        case("bad_int", base(extra=["--fiber-workers", "two"]))
        case("unknown_arg", base(extra=["--verbose"]))
        case("ambiguous_abbrev", base(extra=["--output", "full"]))
        case("abbrev_ok", [f6101, "dap-6101", "--rsp-f", f"{R}/rsp.fits", "--rsp-n", f"{R}/rsp_nl.fits",
                           "--output-pa", f"{R}/out", "--catalog", str(seed), "--fiber=4"], "pt_lv")
        case("catalog_dir", base()[:-1] + [f"{R}/home"])
        case("yaml_list", base(extra=["--yaml", f"{R}/list.yaml"]), "", ("listyaml",))
        case("yaml_missing", base(extra=["--yaml", f"{R}/nope.yaml"]))
        case("default_yaml_catalog", base()[:-2], "pt_lv", ("homecatalog",))
        case("setz_fail", base(), "setz_fail")
        case("single_background", base())
        case("cloud", base(extra=["--output-profile", "full"]), "setz_cloud")
        case("lv", base(extra=["--output-profile", "compact", "--fiber-workers", " +3 "]), "pt_lv")
        case("lv_note", base(), "pt_lv_note")
        case("note", base(), "pt_note")
        case("pt_fail", base(), "pt_fail")
        case("pt_badjson", base(), "pt_badjson")
        case("pt_list", base(), "pt_list")
        case("pt_str", base(), "pt_str")
        case("pt_int", base(), "pt_int")
        case("pt_null", base(), "pt_null")
        case("pt_notype", base(), "pt_notype")
        case("pt_crlf", base(), "pt_crlf")
        case("pt_extra", base(), "pt_extra")
        case("lv_nullnote", base(), "pt_nullnote")
        case("objnote", base(), "pt_objnote")
        case("no_radius", base(), "setz_noradius")
        case("int_radius", base(), "setz_radius_int pt_lv")
        case("target_list", base(), "setz_list")
        case("target_empty", base(), "setz_empty")
        case("gaia_cache", base(extra=["--gaia-cache-dir", "~/gaia//cache/./x"]))
        case("relative_paths", ["in.fits", "dap-6101", "--rsp-file", "~/rsp.fits", "--rsp-nl-file", "./rsp_nl.fits",
                                "--output-path", "rel/../out_rel", "--catalog-cache", "cat.csv"], "pt_lv",
             ("symlinks",), cwd="work")
        case("nested_output", base(out=f"{R}/a/b//c/"), "pt_lv")
        case("output_is_file", base(out=f"{R}/afile"), "", ("afile",))
        case("not_in_catalog", base(lvm=f3489, label="dap-3489"), "pt_lv")
        case("label_quote", base(label="it's 6101"), "pt_lv")
        case("missing_exe", base(), "", ("nobin",))
        case("workers_underscore", base(extra=["--fiber-workers", "1_0"]))
        case("double_dash", ["--rsp-file", f"{R}/r", "--rsp-nl-file", f"{R}/n", "--output-path", f"{R}/out",
                             "--catalog-cache", str(seed), "--", f6101, "dap-6101"])

        lines, plans = [], []
        for name, argv, mode, setup, cwd in cases:
            plan = {}
            for side in ("py", "rs"):
                root = tmp / name / side
                (root / "home/.cache/lvmdap").mkdir(parents=True)
                (root / "_legacy").mkdir()
                shutil.copy(generic, root / "_legacy" / generic.name)
                shutil.copy(seed, root / "home/.cache/lvmdap/lvm_LV_galaxies.csv")
                bindir = root / ("nobin" if "nobin" in setup else "bin")
                bindir.mkdir()
                if "nobin" not in setup:
                    for exe, text in (("lvm-dap-yaml-set-z", SETZ), ("lvm-dap-pointing-type", POINT),
                                      ("lvm-dap-conf", CONF), ("lvm-dap-clean-st-mw", CLEAN)):
                        (bindir / exe).write_text(text)
                        (bindir / exe).chmod(0o755)
                if "listyaml" in setup:
                    (root / "list.yaml").write_text("- a\n- b\n")
                if "afile" in setup:
                    (root / "afile").write_text("x")
                if "symlinks" in setup:
                    (root / "work").mkdir()
                    (root / "work/in.fits").symlink_to(f6101)
                    (root / "work/cat.csv").symlink_to(seed)
                (root / cwd).mkdir(exist_ok=True)
                environ = {"PATH": "/usr/bin:/bin", "HOME": str(root / "home"), "STUB_LOG": str(root / "stub.log"),
                           "STUB_MODE": mode, "TMPDIR": str(root)}
                rargv = [a.replace(R, str(root)) for a in argv]
                plan[side] = (root, bindir, environ, rargv, root / cwd)
            root, bindir, environ, rargv, cwdp = plan["rs"]
            fields = [str(cwdp), str(root), str(bindir), str(seed), str(len(environ)),
                      *[f"{k}={v}" for k, v in environ.items()], *rargv]
            lines.append("\t".join(f.encode().hex() for f in fields))
            plans.append((name, plan))
        outs = drv(("\n".join(lines) + "\n").encode()).decode().splitlines()
        same = 0
        for (name, plan), line in zip(plans, outs):
            so, se = (bytes.fromhex(x).decode() for x in line.split("\t"))
            se, _, rres = se.rpartition("\n@@RESULT ")
            root, bindir, environ, rargv, cwdp = plan["py"]
            pres, pso, pse = run_python(ref, root, bindir, seed, environ, rargv, cwdp)
            rroot = plan["rs"][0]
            log = lambda r: norm((r / "stub.log").read_text(), r) if (r / "stub.log").exists() else None  # noqa: E731
            got_py = (norm(pres, root), norm(pso, root), norm(pse, root), log(root),
                      {k: norm(v.decode(errors="replace"), root) for k, v in tree(root).items()})
            got_rs = (norm(rres, rroot), norm(so, rroot), norm(se, rroot), log(rroot),
                      {k: norm(v.decode(errors="replace"), rroot) for k, v in tree(rroot).items()})
            if got_py != got_rs:
                for i, what in enumerate(("result", "stdout", "stderr", "stub log", "files")):
                    if got_py[i] != got_rs[i]:
                        raise SystemExit(f"FAIL {name} {what}:\nPython {got_py[i]!r}\nRust   {got_rs[i]!r}")
            same += 1
            print(f"same {name}: {got_py[0][:100]} | files {len(got_py[4])} | stderr {got_py[2].strip()[-70:]!r}")
        print(f"local_runner.main: {same} of {len(plans)} cases identical (result, stdout, stderr, stub log, files)")
        if same != len(plans):
            raise SystemExit("FAIL: incomplete replay")


if __name__ == "__main__":
    main()
