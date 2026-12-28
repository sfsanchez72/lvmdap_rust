"""Replay the lvm-dap-bin-frame console script (lvmdap._cmdline.bin_frame:main) against the pinned reference.

Inputs: a reduced copy of a real unbinned lvmSFrame (all HDUs and the full 1944-fibre SLITMAP; wavelength images
cut to 200 columns, written to a scratch directory), and one of the four binned SFrames, which aperture_layout
refuses. Python and Rust get identical argument vectors (COLUMNS=80, prog 'lvm-dap-bin-frame'):
- success with the default, 1, 3 and ' 1_0 ' radii, the '--hex' abbreviation and '=' syntax;
- parser.error for radius <= 0 and for ValueErrors from bin_sframe (dropped apertures, the binned-frame layout);
- argparse errors (invalid int, missing value, missing positionals, unrecognized argument) and -h;
- a missing source file (FileNotFoundError traceback, status 1).
Compared: exit code, stdout and stderr (output directories normalised), the exception class, and the written FITS
files byte for byte.

usage: python3 check_bin_frame_cli.py REF UNBINNED_REDUCED.fits BINNED.fits
"""
import argparse
import ast
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

PROG = "lvm-dap-bin-frame"
DRIVER = r'''
use std::io::BufRead;
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let argv: Vec<String> = l.split('\u{1f}').filter(|s| !s.is_empty()).map(str::to_string).collect();
        let argv: Vec<String> = argv.into_iter().map(|s| if s == "\u{1e}" { String::new() } else { s }).collect();
        let r = lvmdap_rs::bin_frame::bin_frame_main("lvm-dap-bin-frame", &argv);
        let (kind, val) = match r.outcome {
            lvmdap_rs::info_yaml::Outcome::Exit(c) => ("exit", c.to_string()),
            lvmdap_rs::info_yaml::Outcome::Exception(e) => ("exc", e),
        };
        println!("{}", [kind, &val, &r.stdout, &r.stderr].map(|s| s.replace('\n', "\u{2424}")).join("\u{1d}"));
    }
}
'''


def main():
    ref, unbinned, binned = sys.argv[1], sys.argv[2], sys.argv[3]
    os.environ["COLUMNS"] = "80"
    sys.path.insert(0, ref)
    from lvmdap.bin_frame import DEFAULT_HEX_RADIUS, bin_sframe
    src = Path(ref, "lvmdap/_cmdline/bin_frame.py").read_text()
    tree = ast.parse(src)
    ns = {"argparse": argparse, "DEFAULT_HEX_RADIUS": DEFAULT_HEX_RADIUS, "bin_sframe": bin_sframe,
          "__doc__": ast.get_docstring(tree)}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "main":
            exec(compile(ast.Module([n], []), "bin_frame.py", "exec"), ns)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cases = [
            ["{U}", "{O}"], ["{U}", "{O}", "--hex-radius", "1"], ["--hex-radius=3", "{U}", "{O}"],
            ["{U}", "{O}", "--hex", "1"], ["{U}", "{O}", "--hex-radius", " 1_0 "],
            ["{U}", "{O}", "--hex-radius", "0"], ["{U}", "{O}", "--hex-radius", "-2"],
            ["{U}", "{O}", "--hex-radius", "x"], ["{U}", "{O}", "--hex-radius"], ["{U}"], [],
            ["{U}", "{O}", "extra"], ["{U}", "{O}", "--bogus"], ["-h"], ["{U}", "-h"],
            ["{B}", "{O}"], [str(tmp / "missing.fits"), "{O}"], ["{U}", "{O}", "--hex-radius", "4"],
        ]
        want, lines = [], []
        for k, c in enumerate(cases):
            out_py, out_rs = tmp / f"py{k}", tmp / f"rs{k}"
            sub = lambda a, o: a.replace("{U}", unbinned).replace("{B}", binned).replace("{O}", str(o))
            argv_py = [sub(a, out_py) for a in c]
            out, err = io.StringIO(), io.StringIO()
            sys.argv = [f"/usr/bin/{PROG}"]
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    ns["main"](argv_py)
                res = ("exit", "0")
            except SystemExit as e:
                res = ("exit", str(e.code if isinstance(e.code, int) else 1))
            except Exception as e:  # noqa: BLE001
                res = ("exc", type(e).__name__)
            want.append((res, out.getvalue().replace(str(out_py), "<OUT>"), err.getvalue().replace(str(out_py), "<OUT>")))
            argv_rs = [sub(a, out_rs) or "\x1e" for a in c]
            lines.append("\x1f".join(argv_rs) + "\x1f")
        with native_driver(None, DRIVER) as run:
            got = run(("\n".join(lines) + "\n").encode()).decode().split("\n")[:-1]
        bad, n_files = 0, 0
        for k, (c, w, g) in enumerate(zip(cases, want, got)):
            kind, val, so, se = [x.replace("\u2424", "\n") for x in g.split("\x1d")]
            out_rs = tmp / f"rs{k}"
            so, se = so.replace(str(out_rs), "<OUT>"), se.replace(str(out_rs), "<OUT>")
            gres = (kind, val if kind == "exit" else val.split(":")[0])
            ok = gres == w[0] and (kind == "exc" or (so == w[1] and se == w[2]))
            pf, rf = sorted((tmp / f"py{k}").glob("*.fits")), sorted(out_rs.glob("*.fits"))
            if [p.name for p in pf] != [r.name for r in rf]:
                ok = False
            for p, r in zip(pf, rf):
                if p.read_bytes() != r.read_bytes():
                    ok = False
                n_files += 1
                p.unlink(); r.unlink()
            bad += not ok
            print(f"case {k} {json.dumps(c)}: {'ok' if ok else 'MISMATCH'} {w[0]} "
                  f"{(w[1] or w[2]).strip().splitlines()[-1][:90] if (w[1] or w[2]).strip() else ''}")
            if not ok:
                print("   py", w, "\n   rs", (gres, so, se))
    print(f"lvm-dap-bin-frame CLI: {len(cases)} argument vectors (reduced real unbinned frame, binned frame, "
          f"argparse/parser.error paths); exit codes, stdout, stderr and {n_files} written FITS files identical; "
          f"mismatches {bad}")
    sys.exit(1 if bad or len(got) != len(cases) else 0)


if __name__ == "__main__":
    main()
