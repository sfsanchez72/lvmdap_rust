"""Replay astropy 7.2 Table.write(format='ecsv', delimiter=',', overwrite=True) (src/astropy_ecsv_write.rs).

Tables:
- the flux_elines column names of the pinned emission-line lists (_legacy/emission_lines_long_list.LVM and the
  strong list) with real float64 values from the 6109 DAP product;
- PT-like tables (str id, float ra/dec, bool mask, int exposure);
- edge cases: special floats (nan, +-inf, -0.0, 1e16, 1e-05, subnormals, random bit patterns); strings with commas,
  quotes, spaces, tabs and empty values; a single-column empty value; names that resolve to YAML non-str types
  ('1.5', 'true', '1_000', 'null', '~'); names with ': ', '#' (not first), quotes and brackets.
Compared: the written file byte for byte. Rust refusals (Unsupported) are listed with the reference text.

usage: python3 check_ecsv_write.py REF
"""
import glob
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from check_wls import native_driver

DRIVER = r'''
use std::io::BufRead;
use lvmdap_rs::astropy_ecsv_write::*;
fn unhex(s: &str) -> String { String::from_utf8((0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i+2], 16).unwrap()).collect()).unwrap() }
fn main() {
    let mut cols: Vec<(String, EcsvCol)> = vec![];
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let p: Vec<&str> = l.split(' ').collect();
        match p[0] {
            "COL" => { let name = unhex(p[2]); let c = match p[1] { "f" => EcsvCol::F64(vec![]), "i" => EcsvCol::I64(vec![]), "b" => EcsvCol::Bool(vec![]), _ => EcsvCol::Str(vec![]) }; cols.push((name, c)); }
            "V" => { let c = &mut cols.last_mut().unwrap().1; match c {
                EcsvCol::F64(v) => v.push(f64::from_bits(u64::from_str_radix(p[1], 16).unwrap())),
                EcsvCol::I64(v) => v.push(p[1].parse().unwrap()),
                EcsvCol::Bool(v) => v.push(p[1] == "1"),
                EcsvCol::Str(v) => v.push(unhex(p.get(1).copied().unwrap_or(""))),
                EcsvCol::F32(_) => unreachable!("this replay writes no float32 columns") } }
            "END" => { let path = std::path::PathBuf::from(unhex(p[1]));
                match write_ecsv(&path, &cols) { Ok(()) => println!("ok"), Err(e) => println!("ERR {e}") }
                cols.clear(); }
            _ => {}
        }
    }
}
'''


def enc(t, path):
    hx = lambda s: s.encode().hex()  # noqa: E731
    out = []
    for name in t.colnames:
        c = t[name]
        k = {"f": "f", "i": "i", "b": "b", "U": "s"}[c.dtype.kind]
        out.append(f"COL {k} {hx(name)}")
        for v in c:
            if k == "f":
                out.append(f"V {np.float64(v).view(np.uint64):016x}")
            elif k == "i":
                out.append(f"V {int(v)}")
            elif k == "b":
                out.append(f"V {int(bool(v))}")
            else:
                out.append(f"V {hx(str(v))}")
    out.append(f"END {hx(str(path))}")
    return out


def main():
    ref = Path(sys.argv[1])
    rng = np.random.default_rng(20261224)
    tables = []
    dap = sorted(glob.glob(str(Path(__file__).resolve().parents[1] / "reference/_examples/data/*.dap.fits*")))
    real = []
    prods = [Path(os.environ.get("TMPDIR", "/tmp")) / "dapprod/dap-rsp108-sn20-00006109.dap.fits.gz"] + [Path(p) for p in dap]
    for p in prods:
        if p.exists():
            with fits.open(p) as f:
                for h in f[1:]:
                    if isinstance(h, fits.BinTableHDU):
                        for n in h.columns.names:
                            if h.data[n].dtype.kind == "f" and h.data[n].ndim == 1:
                                real.append(np.asarray(h.data[n][:7], np.float64))
            break
    for lst in ("_legacy/emission_lines_long_list.LVM", "_legacy/emission_lines_strong.LVM"):
        f = ref / lst
        if not f.exists():
            continue
        names = []
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and not line.startswith("#"):
                for q in ("flux", "e_flux", "vel", "disp", "EW"):
                    names.append(f"{q}_{parts[1]}_{parts[0]}".replace(" ", "_"))
        t = Table()
        for j, n in enumerate(names[:60]):
            if n in t.colnames:
                continue
            t[n] = real[j % len(real)] if real else rng.normal(size=7)
        tables.append(t)
    t = Table()
    t["id"] = np.array(["1_00006109", "2_00006109", "a,b", 'q"x', " pad ", "\ttab", ""])
    t["ra"] = rng.uniform(0, 360, 7)
    t["dec"] = rng.uniform(-90, 90, 7)
    t["mask"] = np.array([True, False, True, True, False, True, False])
    t["exposure"] = np.array([6109, 6109, 3489, -1, 0, 2**62, -(2**62)])
    t["fiberid"] = np.array(["lab"] * 7)
    tables.append(t)
    special = np.array([np.nan, np.inf, -np.inf, -0.0, 0.0, 1e16, 1e-05, 1e-4, 9999999999999998.0, 5e-324, 2.2250738585072014e-308,
                        123456789012345678.0, 0.1, 1 / 3, -2.5e-310])
    bits = rng.integers(0, 2**63, 40, dtype=np.int64).astype(np.uint64).view(np.float64)
    t = Table()
    t["s"] = np.concatenate([special, bits[:25]])
    t["r"] = rng.normal(size=40) * 10.0 ** rng.integers(-20, 20, 40)
    tables.append(t)
    for nm in ["1.5", "true", "1_000", "null", "~", "a: b", "x#y", "it's", "[OII]", "{a}", "-x", "?q", "flux_[NII]_6583.45",
               "no", "Yes", "0x1F", "1e5", ".inf", "a,b", "2023-01-01", "- a", "%x", "@x", "`x", "*x", "&x", "!x", "|x", ">x"]:
        t = Table()
        t["id"] = [1, 2]
        t[nm] = [0.5, 1.5]
        tables.append(t)
    t = Table()
    t["only"] = np.array(["", "x"])
    tables.append(t)
    t = Table()
    t["#first"] = [1.0]
    tables.append(t)
    t = Table()
    t[" sp"] = [1.0]
    tables.append(t)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        lines = []
        for i, t in enumerate(tables):
            t.write(tmp / f"py{i}.ecsv", overwrite=True, delimiter=",")
            lines += enc(t, tmp / f"rs{i}.ecsv")
        with native_driver(None, DRIVER) as run:
            res = run(("\n".join(lines) + "\n").encode()).decode().splitlines()
        ok = refused = bad = 0
        for i, r in enumerate(res):
            want = (tmp / f"py{i}.ecsv").read_bytes()
            if r.startswith("ERR"):
                refused += 1
                print(f"table {i} {tables[i].colnames[:2]}: refused ({r[4:]}); reference header line {want.splitlines()[3][:80]!r}")
                continue
            got = (tmp / f"rs{i}.ecsv").read_bytes()
            if got == want:
                ok += 1
            else:
                bad += 1
                k = next(j for j in range(min(len(got), len(want)) + 1) if got[j:j + 1] != want[j:j + 1])
                print(f"table {i} {tables[i].colnames[:3]}: MISMATCH at {k}: py {want[max(0, k - 60):k + 60]!r} rs {got[max(0, k - 60):k + 60]!r}")
        print(f"{ok} identical, {refused} refused, {bad} mismatches ({len(tables)} tables)")
        sys.exit(1 if bad or len(res) != len(tables) else 0)


if __name__ == "__main__":
    main()
