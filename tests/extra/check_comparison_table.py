"""Replay of analysis.plotting.build_comparison_table (src/comparison_table.rs) against pandas 3.1.

pandas is absent from py312. The reference side (ref_comparison_table.py) runs read-only under $MPL_PYTHON
(default ~/miniconda3/envs/lvmdap-2.1.5/bin/python3). Inputs are the RSP tables of two real DAP products of
exposure 6109 from different DAP versions (1,754 fibres each), indexed by fibre id, with float64 and int64 columns. Both sides read them from
the same TSV files (value bits). Cases:
- matching column lists, with an absent column and a repeated column in `columns`;
- one label containing the other ('DAP' / 'mDAP'), which unions and sorts the residual columns;
- equal labels (merge suffixes _x / _y);
- a subset of rows and a reordered index (inner-join order);
- an int-only selection;
- no matching columns.
Compared: index, column names, dtypes and value bits, or the exception text.

usage: python3 check_comparison_table.py REF DAP_A.fits.gz DAP_B.fits.gz
"""
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

HERE = Path(__file__).resolve().parent
COLS = ["Av", "z", "disp", "MIN_CHISQ", "Teff", "Log_g", "id_fib", "Av", "missing"]


def frame_from(path, rows=None, perm=False):
    with fits.open(path) as h:
        t = h["RSP"].data
        ids = [str(x).strip() for x in t["id"]]
        cols = {}
        for n in t.columns.names:
            if n == "id":
                continue
            a = np.asarray(t[n])
            if a.dtype.kind == "f":
                cols[n] = ("f", a.astype(np.float64))
            elif a.dtype.kind == "i":
                cols[n] = ("i", a.astype(np.int64))
    sel = list(range(len(ids))) if rows is None else [i for i in rows if i < len(ids)]
    if perm:
        sel = sel[::-1]
    return [ids[i] for i in sel], [(n, dt, v[sel]) for n, (dt, v) in cols.items()]


def write(path, frame):
    index, cols = frame
    with open(path, "w") as f:
        f.write("\x1f".join(index) + "\n")
        for n, dt, v in cols:
            vals = " ".join(str(int(x)) for x in v) if dt == "i" else " ".join(str(struct.unpack("<Q", struct.pack("<d", float(x)))[0]) for x in v)
            f.write(f"{n}\t{dt}\t{vals}\n")


DRIVER = r'''
use std::io::BufRead;
use lvmdap_rs::comparison_table::*;
fn read(path: &str) -> Frame {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.split('\n');
    let first = lines.next().unwrap();
    let index: Vec<String> = if first.is_empty() { vec![] } else { first.split('\x1f').map(|s| s.to_string()).collect() };
    let mut columns = vec![];
    for l in lines.filter(|l| !l.is_empty()) {
        let p: Vec<&str> = l.split('\t').collect();
        let vals: Vec<&str> = p[2].split_whitespace().collect();
        let c = if p[1] == "i" { Col::I64(vals.iter().map(|x| x.parse().unwrap()).collect()) }
                else { Col::F64(vals.iter().map(|x| f64::from_bits(x.parse().unwrap())).collect()) };
        columns.push((p[0].to_string(), c));
    }
    Frame { index, columns }
}
fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let cases = std::fs::read_to_string(format!("{dir}/cases.tsv")).unwrap();
    for l in cases.split('\n').filter(|l| !l.is_empty()) {
        let p: Vec<&str> = l.split('\t').collect();
        let cols: Vec<&str> = if p[4].is_empty() { vec![] } else { p[4].split('\x1f').collect() };
        let r = build_comparison_table(&read(&format!("{dir}/{}", p[0])), &read(&format!("{dir}/{}", p[1])), p[2], p[3], &cols, p[5]);
        match r {
            Err(e) => println!("ERR {e}"),
            Ok(f) => {
                let mut out = vec![f.index.join("\x1f")];
                for (n, c) in &f.columns {
                    out.push(match c {
                        Col::I64(v) => format!("{n}\ti\t{}", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")),
                        Col::F64(v) => format!("{n}\tf\t{}", v.iter().map(|x| x.to_bits().to_string()).collect::<Vec<_>>().join(" ")),
                    });
                }
                println!("{}", out.join("\x1e"));
            }
        }
    }
}
'''


def main():
    ref, pa, pb = sys.argv[1], sys.argv[2], sys.argv[3]
    py = os.environ.get("MPL_PYTHON", str(Path.home() / "miniconda3/envs/lvmdap-2.1.5/bin/python3"))
    with tempfile.TemporaryDirectory() as d:
        write(f"{d}/frame_a.tsv", frame_from(pa))
        write(f"{d}/frame_b.tsv", frame_from(pb))
        write(f"{d}/frame_a_sub.tsv", frame_from(pa, rows=list(range(0, 1754, 3))))
        write(f"{d}/frame_b_rev.tsv", frame_from(pb, rows=list(range(100, 1200)), perm=True))
        cases = [("frame_a.tsv", "frame_b.tsv", "A", "B", COLS, "$\\Delta$"),
                 ("frame_a.tsv", "frame_b.tsv", "DAP", "mDAP", ["Av", "z", "Teff"], "d_"),
                 ("frame_a.tsv", "frame_b.tsv", "mDAP", "DAP", ["Av", "z", "Teff"], "d_"),
                 ("frame_a.tsv", "frame_b.tsv", "X", "X", ["Av", "z"], "D"),
                 ("frame_a_sub.tsv", "frame_b_rev.tsv", "a", "b", ["disp", "e_disp", "MIN_CHISQ"], "$\\Delta$"),
                 ("frame_b_rev.tsv", "frame_a_sub.tsv", "b", "a", ["id_fib", "disp"], "$\\Delta$"),
                 ("frame_a.tsv", "frame_b.tsv", "A", "B", ["id_fib"], "Δ"),
                 ("frame_a.tsv", "frame_b.tsv", "A", "B", ["nothing"], "Δ")]
        with open(f"{d}/cases.tsv", "w") as f:
            for c in cases:
                f.write("\t".join([c[0], c[1], c[2], c[3], "\x1f".join(c[4]), c[5]]) + "\n")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        want = subprocess.run([py, "-B", "-E", "-s", str(HERE / "ref_comparison_table.py"), ref, d], capture_output=True,
                              text=True, env=env, check=True).stdout.split("\n")[:-1]
        with native_driver(None, DRIVER.replace('std::env::args().nth(1).unwrap()', repr(d).replace("'", '"') + '.to_string()')) as run:
            got = run(b"").decode().split("\n")[:-1]
    bad = 0
    for c, w, g in zip(cases, want, got):
        ok = w == g
        bad += not ok
        cols = [x.split("\t")[0] for x in w.split("\x1e")[1:]] if not w.startswith("ERR") else w
        nrow = len(w.split("\x1e")[0].split("\x1f")) if not w.startswith("ERR") else 0
        print(f"{c[0]} vs {c[1]} labels {c[2]!r}/{c[3]!r} columns {c[4]}: {'identical' if ok else 'MISMATCH'}; {nrow} rows; columns {cols}"[:600])
        if not ok:
            print(f"   py {w[:500]!r}\n   rs {g[:500]!r}")
    bad += len(got) != len(want)
    print(f"build_comparison_table: {len(cases)} cases on real DAP RSP tables, {bad} mismatches")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
