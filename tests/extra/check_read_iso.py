"""Replay of io.read_iso (src/read_iso.rs) against pandas 3.1 (reference under $MPL_PYTHON, read-only).

Files (gzip, isochrone layout: '#' header lines, the last one naming the columns, 31 skipped lines):
- 'real': the RSP table of the DR20 6109 DAP product written with repr() floats (17 significant digits) and
  fibre ids as integers;
- 'digits': precise_xstrtod cases: more than 17 digits, leading zeros, exponents, subnormals, signs, inf
  spellings, NA strings;
- shorter rows (NaN padding), CRLF and CR line ends, blank lines;
- errors: a longer row, a header/column count mismatch, no header line, nothing after the skipped lines,
  non-numeric columns (Unsupported: pandas leaves str dtype), an out-of-range float (inf);
- a name without '.gz': a documented refusal (pandas parses the compressed bytes); its reference text is
  replaced by 'Unsupported'.
Compared: names, dtypes and value bits, or the exception text (Unsupported where pandas leaves object dtype).

usage: python3 check_read_iso.py REF PRODUCT.dap.fits.gz
"""
import gzip
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

HERE = Path(__file__).resolve().parent
DRIVER = r'''
use lvmdap_rs::read_iso::read_iso;
use lvmdap_rs::comparison_table::Col;
fn main() {
    let mut input = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut input).unwrap();
    for f in input.lines() {
        let r = match read_iso(f) {
            Err(e) => if e.starts_with("Unsupported") { "Unsupported".to_string() } else { e },
            Ok((names, cols)) => {
                let mut out = vec![names.join("\x1f")];
                for c in cols { out.push(match c {
                    Col::I64(v) => format!("i {}", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")),
                    Col::F64(v) => format!("f {}", v.iter().map(|x| x.to_bits().to_string()).collect::<Vec<_>>().join(" ")) }); }
                out.join("\x1e")
            }
        };
        println!("{}", r.replace('\n', "\\n"));
    }
}
'''


def header(names, n=31, extra=None):
    lines = [f"# isochrone file, line {i}" for i in range(n - 1)] + ["# " + "  ".join(names)]
    return lines if extra is None else lines[:-1] + extra + lines[-1:]


def main():
    ref, product = sys.argv[1], sys.argv[2]
    py = os.environ.get("MPL_PYTHON", str(Path.home() / "miniconda3/envs/lvmdap-2.1.5/bin/python3"))
    with fits.open(product) as h:
        t = h["RSP"].data
        names = [n for n in t.columns.names if n != "id" and np.asarray(t[n]).dtype.kind == "f"][:12]
        real = np.column_stack([np.asarray(t[n], float) for n in names])
        fib = [int(str(x).split(".")[1]) for x in t["id"]]
    rng = random.Random(6109)
    files = {}
    rows = [f"{fib[i]} " + " ".join(repr(float(v)) for v in real[i]) for i in range(len(fib))]
    files["real.iso.gz"] = "\n".join(header(["fib"] + names) + rows) + "\n"
    tok = ["0.1", "3.14159265358979323846264338", "0000000000000000000012345.678", "1e-320", "4.9e-324", "2.2250738585072011e-308",
           "1.7976931348623157e308", "-0.0", "+5.5", "1E5", "1e+05", "12345678901234567890", "0.000000000000000000000000123456789012345678",
           "9007199254740993", "123456789012345678e-10", "inf", "-Infinity", "NaN", "N/A", "nan", "7.", ".5", "-.5e-3", "1e400", "-1e400", "1e-400",
           "+inf", "0.1e309", "2.4703282292062328e-324", "0.30000000000000004441"]
    dig = []
    for k in range(40):
        dig.append(" ".join(rng.choice(tok) for _ in range(4)) + f" {k} " + repr(rng.uniform(-1e5, 1e5)) + f" {rng.randint(-10**18, 10**18)}")
    files["digits.iso.gz"] = "\n".join(header(["a", "b", "c", "d", "k", "u", "big"]) + dig) + "\n"
    files["short.iso.gz"] = "\n".join(header(["x", "y", "z"]) + ["1 2 3", "4 5", "", "  ", "7 8 9.5", "10"]) + "\n"
    files["crlf.iso.gz"] = "\r\n".join(header(["x", "y"]) + ["1 2", "3 4.25"]) + "\r\n"
    files["cr.iso.gz"] = "\n".join(header(["x", "y"])) + "\n" + "\r".join(["1 2", "3 4.25", "5 6"]) + "\r"
    files["long.iso.gz"] = "\n".join(header(["x", "y"]) + ["1 2", "3 4", "5 6 7"]) + "\n"
    files["mismatch.iso.gz"] = "\n".join(header(["x", "y", "z"]) + ["1 2", "3 4"]) + "\n"
    files["nohdr.iso.gz"] = "\n".join(["data first"] + header(["x"]) + ["1"]) + "\n"
    files["empty.iso.gz"] = "\n".join(header(["x"])) + "\n"
    files["badexp.iso.gz"] = "\n".join(header(["x"]) + ["1.5e", "2"]) + "\n"
    files["text.iso.gz"] = "\n".join(header(["x", "name"]) + ["1 abc", "2 def"]) + "\n"
    files["huge.iso.gz"] = "\n".join(header(["x"]) + ["1e400", "2"]) + "\n"
    files["late_hdr.iso.gz"] = "\n".join(header(["p", "q"], n=20) + [f"{i} {i * 0.5}" for i in range(20)]) + "\n"
    files["noext.iso"] = "\n".join(header(["x"]) + ["1"]) + "\n"
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for name, text in files.items():
            p = f"{d}/{name}"
            with gzip.open(p, "wb") as f:
                f.write(text.encode())
            paths.append(p)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        want = subprocess.run([py, "-B", "-E", "-s", str(HERE / "ref_read_iso.py"), ref] + paths, capture_output=True, text=True,
                              env=env, check=True).stdout.split("\n")[:-1]
        want = ["Unsupported" if w.startswith("Unsupported") else w for w in want]
        # documented refusal: without '.gz' pandas parses the compressed bytes; the Rust port refuses
        want[list(files).index("noext.iso")] = "Unsupported"
        with native_driver(None, DRIVER) as run:
            got = run("\n".join(paths).encode() + b"\n").decode().split("\n")[:-1]
    bad = 0
    for name, w, g in zip(files, want, got):
        ok = w == g
        bad += not ok
        n = len(w.replace("\x1e", " ").split())
        print(f"{name}: {'identical' if ok else 'MISMATCH'} ({n} tokens) {w.split(chr(0x1e))[0][:120]!r}")
        if not ok:
            print(f"   py {w[:600]!r}\n   rs {g[:600]!r}")
    bad += len(got) != len(want)
    print(f"read_iso: {len(files)} files, {bad} mismatches")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
