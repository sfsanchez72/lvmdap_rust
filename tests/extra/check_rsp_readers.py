"""Replay of Claude's ports of dap_tools.header_columns_space, read_coeffs_RSP and read_elines_RSP on the real DAP
outputs shipped with the pinned reference (_examples/output_dap: dap-4-00006109 and m_dap-4-00006109 .rsp/.coeffs/
.elines.txt), plus edge-case files: duplicate header names, negative/out-of-range columns, CRLF, ragged rows, missing
header, bad tokens, \\x1c separators, empty lines. Every column name, dtype kind, value and error text must match."""
import re, sys, tempfile
from collections import Counter
from pathlib import Path
import numpy as np
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    g = {"np": np, "re": re, "Counter": Counter, "Table": Table}
    reference(ref, "lvmdap/dap_tools.py", {"header_columns_space", "read_coeffs_RSP", "read_elines_RSP"}, g)
    ex = Path(ref) / "_examples/output_dap"
    tmp = Path(tempfile.mkdtemp())
    def w(name, s, crlf=False):
        p = tmp / name; p.write_bytes(s.replace("\n", "\r\n").encode() if crlf else s.encode()); return str(p)
    rsp_dup = w("dup.rsp", "# (1) A b\n# (2) A b\n# HEADER (x)\n# (3) A b c)\n# (4) A  b\n# no paren\n# (5) A b\n1,2\n", crlf=True)
    rsp_short = w("short.rsp", "# (1)\n")
    hcases = [(str(ex / "dap-4-00006109.rsp.txt"), 2), (str(ex / "m_dap-4-00006109.rsp.txt"), 2), (str(ex / "dap-4-00006109.rsp.txt"), 1),
              (rsp_dup, 2), (rsp_dup, -1), (rsp_dup, 0), (rsp_short, 2), (rsp_short, -2), (str(tmp / "missing.rsp"), 2)]
    coeffs = [str(ex / "dap-4-00006109.coeffs.txt"), str(ex / "m_dap-4-00006109.coeffs.txt"),
              w("c_crlf.txt", Path(ex / "dap-4-00006109.coeffs.txt").read_text(), crlf=True),
              w("c_ragged.txt", "# ID A B\n0 1 2\n1 2\n"), w("c_nohdr.txt", "0 1 2\n1 2 3\n"), w("c_bad.txt", "# ID A B\n0 1 x\n"),
              w("c_zero.txt", "# ID A B\n0 1 2\n0 2 3\n"), w("c_wide.txt", "# ID A B C D\n0 1 2\n2 3 4\n"), w("c_dupcol.txt", "# ID A A\n0 1 2\n1 2 3\n"),
              w("c_sep.txt", "# ID\x1cA B\n0\x1c1.5 2\n3 2.5 -1e3\n0 4 inf\n"), w("c_empty.txt", "# ID A\n"), w("c_hash.txt", "#\n0 1\n")]
    elines = [str(ex / "dap-4-00006109.elines.txt"), str(ex / "m_dap-4-00006109.elines.txt"),
              w("e_short.txt", "#ID 3\neline 6562.85 0 1 2 3\n"), w("e_ragged.txt", "#ID 1\neline 1 2 3 4 5 6 7 8 9 10\neline 1 2 3 4 5 6 7 8 9\n"),
              w("e_emptyline.txt", "#ID 1\n\neline 1 2 3 4 5 6 7 8 9 10\n"), w("e_badid.txt", "#ID x\neline 1 2 3 4 5 6 7 8 9 10\n"),
              w("e_none.txt", "#ID 1\nfoo 1 2\n"), w("e_poly.txt", "#ID -2\npoly1d 1 2 3 4 5 6 7 8 9 10 11\n#ID +4\neline 1 2 3 4 nan 6 7 8 9 10\n"),
              w("e_hash.txt", "#\neline 1 2 3 4 5 6 7 8 9 10\n")]
    want = []
    def err(e): want.extend([2] + text(f"{type(e).__name__}: {e}"))
    def enc_table(t):
        want.extend([1, len(t.colnames), len(t)])
        for c in t.colnames:
            col = t[c]
            want.extend(text(c) + text(col.dtype.kind))
            if col.dtype.kind == "U":
                for s in col: want.extend(text(str(s)))
            else:
                want.extend(np.asarray(col, float).tolist())
    for f, c in hcases:
        try:
            r = g["header_columns_space"](f, c); want.extend([1, len(r)]); [want.extend(text(s)) for s in r]
        except Exception as e: err(e)
    for f in coeffs:
        try: enc_table(g["read_coeffs_RSP"](f))
        except Exception as e: err(e)
    for f in elines:
        try: enc_table(g["read_elines_RSP"](f))
        except Exception as e: err(e)
    lit = lambda s: '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
    calls = "\n".join([f"hcs(&mut o, {lit(f)}, {c});" for f, c in hcases] + [f"tab(&mut o, read_coeffs_rsp({lit(f)}));" for f in coeffs]
                      + [f"tab(&mut o, read_elines_rsp({lit(f)}));" for f in elines])
    with native_driver(None, DRIVER.replace("@CALLS@", calls)) as run:
        got = np.frombuffer(run(b""), float)
    want = np.asarray(want, float)
    if got.size != want.size or not np.array_equal(got, want, equal_nan=True):
        n = min(got.size, want.size); k = np.flatnonzero(~((got[:n] == want[:n]) | (np.isnan(got[:n]) & np.isnan(want[:n]))))
        print("mismatch", got.size, want.size, k[:5], bytes(np.clip(got[max(0, k[0]-40):k[0]+60], 0, 255).astype(np.uint8)) if k.size else "",
              bytes(np.clip(want[max(0, k[0]-40):k[0]+60], 0, 255).astype(np.uint8)) if k.size else ""); sys.exit(1)
    print(f"RSP readers: {len(hcases)} header_columns_space, {len(coeffs)} read_coeffs_RSP, {len(elines)} read_elines_RSP calls on the shipped "
          f"real DAP outputs and edge-case files identical ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::dap_tools_rsp::{header_columns_space, read_coeffs_rsp, read_elines_rsp};
use lvmdap_rs::strong_priority::{MData, MTable};
use std::io::Write;
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn err(o: &mut Vec<f64>, e: &str) { o.push(2.0); txt(o, e); }
fn hcs(o: &mut Vec<f64>, f: &str, c: i64) {
    match header_columns_space(f, c) { Ok(v) => { o.push(1.0); o.push(v.len() as f64); for s in v { txt(o, &s); } }, Err(e) => err(o, &e) }
}
fn tab(o: &mut Vec<f64>, t: Result<MTable, String>) {
    match t {
        Err(e) => err(o, &e),
        Ok(t) => {
            o.push(1.0); o.push(t.cols.len() as f64); o.push(t.len as f64);
            for c in &t.cols {
                txt(o, &c.name);
                match &c.data {
                    MData::I64(v) => { txt(o, "i"); o.extend(v.iter().map(|&x| x as f64)); }
                    MData::F64(v) => { txt(o, "f"); o.extend(v.iter()); }
                    MData::Str(v) => { txt(o, "U"); for s in v { txt(o, s); } }
                    _ => panic!("dtype"),
                }
            }
        }
    }
}
fn main() {
    let mut o: Vec<f64> = Vec::new();
    @CALLS@
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
