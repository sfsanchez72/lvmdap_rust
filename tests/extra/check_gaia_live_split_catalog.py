#!/usr/bin/env python3
"""Replay of gaia_live.split_catalog against gaia_live::split_catalog, with `tap` and `time.sleep` replaced on both
sides (the live Gaia TAP service is out of scope).

Python's stub answers every query and records its answer. The Rust stub replays the same answers in call order,
and both sides log the (archive, ADQL, timeout) calls and the retry pauses.
- Cone rows: real-looking Gaia source ids (0, 5, 1003 and 2100 rows, so one to three batches of 1000), the
  CONE_COLUMNS with masked float64 values, a float32 column, and a masked text phot_variable_flag.
- Parameter answers: a seeded subset of the batch ids, shuffled, with masked values, float32 values, flags_gspspec
  text longer than 41 characters, and missing columns.
- Faults:
  - transient failures (retried) and persistent ones (raised);
  - a returned id outside the batch (KeyError np.int64);
  - duplicate returned ids;
  - a masked or float source_id;
  - a missing flags_gspspec or source_id;
  - a cone table without a CONE column (normalize's ValueError).
The functions retry, validate_ids, normalize, parameters_query, split_catalog and gaia_stars.values run from the
pinned sources (hash-checked).
Compared: every normalized column (dtype and values bit for bit, bytes exactly), or the exception text; the call
and pause logs.

usage: python3 check_gaia_live_split_catalog.py REF
"""
import re
import struct
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_local_batch12 import consts  # noqa: E402
from check_wls import native_driver, reference  # noqa: E402


class TapError(Exception):
    pass


def enc_col(name, col):
    """One column of a stub answer in the line protocol of the Rust driver."""
    from astropy.table import MaskedColumn
    data = np.asarray(col)
    mask = np.ma.getmaskarray(col) if isinstance(col, MaskedColumn) else None
    k = data.dtype.kind
    if k == "b":
        kind, vals = "bool", ["1" if x else "0" for x in data]
    elif k in "iu":
        kind, vals = {1: "u8", 2: "i16", 4: "i32", 8: "i64"}[data.dtype.itemsize], [str(int(x)) for x in data]
    elif k == "f" and data.dtype.itemsize == 4:
        kind, vals = "f32", [f"{struct.unpack('=I', struct.pack('=f', x))[0]:08x}" for x in data]
    elif k == "f":
        kind, vals = "f64", [f"{struct.unpack('=Q', struct.pack('=d', x))[0]:016x}" for x in data]
    elif k == "S":
        kind, vals = "bytes", ["x" + bytes(x).hex() for x in data]
    else:
        kind, vals = "text", ["x" + str(x).encode().hex() for x in data]
    m = "M-" if mask is None else "M" + "".join("1" if x else "0" for x in mask)
    return f"COL {name} {kind} {len(data)}\n{' '.join(vals)}\n{m}\n"


DRIVER = r"""
use lvmdap_rs::gaia_live::*; use lvmdap_rs::pyfits::Column; use std::io::Read;
fn hexs(s: &str) -> Vec<u8> { (1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect() }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(" ") }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    let mut lines = inp.lines();
    let mut out = String::new();
    while let Some(head) = lines.next() {
        // CASE <timeout> <archive> <adql hex> <nresponses>
        let p: Vec<&str> = head.split(' ').collect();
        assert_eq!(p[0], "CASE");
        let timeout: f64 = p[1].parse().unwrap();
        let archive = String::from_utf8(hexs(p[2])).unwrap();
        let adql = String::from_utf8(hexs(p[3])).unwrap();
        let nresp: usize = p[4].parse().unwrap();
        let mut resp: std::collections::VecDeque<Result<Vec<GCol>, String>> = Default::default();
        for _ in 0..nresp {
            let h = lines.next().unwrap();
            if let Some(e) = h.strip_prefix("ERR ") { resp.push_back(Err(String::from_utf8(hexs(e)).unwrap())); continue; }
            let nc: usize = h.strip_prefix("TAB ").unwrap().parse().unwrap();
            let mut t = Vec::new();
            for _ in 0..nc {
                let c: Vec<&str> = lines.next().unwrap().split(' ').collect();
                let n: usize = c[3].parse().unwrap();
                let vl = lines.next().unwrap();
                let v: Vec<&str> = if n == 0 { vec![] } else { vl.split(' ').collect() };
                let m = lines.next().unwrap();
                let mask = if m == "M-" { None } else { Some(m[1..].bytes().map(|b| b == b'1').collect()) };
                let data = match c[2] {
                    "bool" => GData::Num(Column::Bool(v.iter().map(|x| *x == "1").collect())),
                    "u8" => GData::Num(Column::U8(v.iter().map(|x| x.parse().unwrap()).collect())),
                    "i16" => GData::Num(Column::I16(v.iter().map(|x| x.parse().unwrap()).collect())),
                    "i32" => GData::Num(Column::I32(v.iter().map(|x| x.parse().unwrap()).collect())),
                    "i64" => GData::Num(Column::I64(v.iter().map(|x| x.parse().unwrap()).collect())),
                    "f32" => GData::Num(Column::F32(v.iter().map(|x| f32::from_bits(u32::from_str_radix(x, 16).unwrap())).collect())),
                    "f64" => GData::Num(Column::F64(v.iter().map(|x| f64::from_bits(u64::from_str_radix(x, 16).unwrap())).collect())),
                    "bytes" => GData::Bytes(v.iter().map(|x| hexs(x)).collect()),
                    _ => GData::Text(v.iter().map(|x| String::from_utf8(hexs(x)).unwrap()).collect()),
                };
                t.push(GCol { name: c[1].to_string(), data, mask, description: None });
            }
            resp.push_back(Ok(t));
        }
        let mut log: Vec<String> = Vec::new();
        let r = {
            let lg = std::cell::RefCell::new(&mut log);
            let mut tap = |a: &str, q: &str, t: f64| -> Result<Vec<GCol>, String> {
                lg.borrow_mut().push(format!("tap {a} {} {}", q.len(), lvmdap_rs::npcompat::py_repr_f64(t)));
                lg.borrow_mut().push(format!("q {q}"));
                resp.pop_front().unwrap()
            };
            let mut sleep = |s: f64| lg.borrow_mut().push(format!("sleep {}", lvmdap_rs::npcompat::py_repr_f64(s)));
            split_catalog(&archive, &adql, timeout, &mut tap, &mut sleep)
        };
        out.push_str(&log.join("\n")); out.push_str("\n--\n");
        match r {
            Err(e) => out.push_str(&format!("ERR {e}\n")),
            Ok(cols) => for (n, c) in cols {
                let s = match c {
                    NCol::I64(v) => format!("i8 {}", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")),
                    NCol::F64(v) => format!("f8 {}", bits(&v)),
                    NCol::Bool(v) => format!("b1 {}", v.iter().map(|&x| if x { "1" } else { "0" }).collect::<String>()),
                    NCol::S(v, w) => format!("S{w} {}", v.iter().map(|b| format!("x{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>())).collect::<Vec<_>>().join(" ")),
                };
                out.push_str(&format!("{n} {s}\n"));
            },
        }
        out.push_str("@@\n");
    }
    print!("{out}");
}
"""


def enc_result(t):
    out = ""
    for n in t.colnames:
        a = np.asarray(t[n])
        if a.dtype == np.int64:
            s = "i8 " + " ".join(str(int(x)) for x in a)
        elif a.dtype == np.float64:
            s = "f8 " + " ".join(f"{struct.unpack('=Q', struct.pack('=d', x))[0]:016x}" for x in a)
        elif a.dtype == bool:
            s = "b1 " + "".join("1" if x else "0" for x in a)
        elif a.dtype.kind == "S":
            s = f"S{a.dtype.itemsize} " + " ".join("x" + bytes(x).hex() for x in a)
        else:
            s = f"?{a.dtype}"
        out += f"{n} {s}\n"
    return out


def main():
    ref = sys.argv[1]
    from astropy.table import MaskedColumn, Table
    g = {"np": np, "Table": Table, "socket": __import__("socket")}
    gsn = {"np": np}
    consts(ref, "lvmdap/gaia_stars.py", {"SOURCE_COLUMNS", "PHYSICAL", "AP_COLUMNS", "RADIUS_DEG"}, gsn)
    reference(ref, "lvmdap/gaia_stars.py", {"values"}, gsn)
    g["gs"] = types.SimpleNamespace(**{k: gsn[k] for k in ("SOURCE_COLUMNS", "AP_COLUMNS", "RADIUS_DEG", "values")})
    consts(ref, "lvmdap/gaia_live.py", {"RELEASE", "CONE_COLUMNS", "PARAMETERS", "ARCHIVE"}, g)
    reference(ref, "lvmdap/gaia_live.py", {"query", "parameters_query", "validate_ids", "retry", "normalize", "split_catalog"}, g)
    cone_cols = g["CONE_COLUMNS"]

    def cone(rng, n, f32=False, sid_mask=False, sid_float=False, drop=None):
        ids = rng.choice(np.arange(10**17, 10**17 + 50 * max(n, 1), 7, dtype=np.int64), n, replace=False)
        cols = []
        for k in cone_cols:
            if k == drop:
                continue
            if k == "source_id":
                if sid_float:
                    cols.append(MaskedColumn(ids.astype(float), name=k))
                else:
                    cols.append(MaskedColumn(ids, name=k, mask=(np.arange(n) == 1) if sid_mask else None))
            elif k == "phot_variable_flag":
                cols.append(MaskedColumn(rng.choice(["VARIABLE", "NOT_AVAILABLE", "CONSTANT"], n), name=k, mask=rng.random(n) < 0.2))
            else:
                v = rng.normal(10, 3, n)
                dt = np.float32 if (f32 and k == "parallax") else np.float64
                cols.append(MaskedColumn(v.astype(dt), name=k, mask=rng.random(n) < 0.1))
        return Table(cols)

    def part(rng, table, columns, ids, mode):
        sel = ids[rng.random(len(ids)) < 0.6]
        sel = sel[rng.permutation(len(sel))]
        if mode == "outside" and len(sel):
            sel = sel.copy()
            sel[0] = 7
        if mode == "dup" and len(sel) > 1:
            sel = np.r_[sel, sel[:1]]
        cols = [MaskedColumn(sel, name="source_id")] if mode != "nosid" else []
        for k in columns:
            if mode == "missing" and k in ("ag_gspphot_lower", "mh_gspspec"):
                continue
            if k == "flags_gspspec":
                if mode == "noflags":
                    continue
                cols.append(MaskedColumn(["".join(rng.choice(list("0123456789"), 41 + int(rng.integers(0, 3)))) for _ in sel],
                                         name=k, mask=rng.random(len(sel)) < 0.25))
            else:
                v = rng.normal(0, 1, len(sel))
                cols.append(MaskedColumn(v.astype(np.float32 if mode == "f32" else np.float64), name=k, mask=rng.random(len(sel)) < 0.2))
        return Table(cols)

    scen = [("n0", 0, {}), ("n5", 5, {}), ("n1003", 1003, {}), ("n2100", 2100, {}), ("f32cone", 40, {"f32": True}),
            ("f32part", 40, {"pmode": "f32"}), ("missing", 30, {"pmode": "missing"}), ("noflags", 30, {"pmode": "noflags"}),
            ("outside", 30, {"pmode": "outside"}), ("dup", 30, {"pmode": "dup"}), ("nosid", 30, {"pmode": "nosid"}),
            ("sidmask", 30, {"sid_mask": True}), ("sidfloat", 30, {"sid_float": True}), ("dropcol", 30, {"drop": "ruwe"}),
            ("transient", 30, {"fail": {0: 2, 3: 1}}), ("persistent", 30, {"fail": {2: 3}}), ("conefail", 30, {"fail": {0: 3}})]
    stdin, want = [], []
    for si, (name, n, opt) in enumerate(scen):
        rng = np.random.default_rng(9000 + si)
        cone_t = cone(rng, n, opt.get("f32", False), opt.get("sid_mask", False), opt.get("sid_float", False), opt.get("drop"))
        log, answers = [], []
        fails = dict(opt.get("fail", {}))
        qcount = [0]

        def tap(archive, adql, timeout):
            log.append(f"tap {archive} {len(adql)} {float(timeout)!r}")
            log.append(f"q {adql}")
            k = qcount[0]
            if fails.get(k, 0) > 0:
                fails[k] -= 1
                msg = f"HTTP Error 503: query {k}"
                answers.append(("ERR", "TapError: " + msg))
                raise TapError(msg)
            qcount[0] += 1
            if adql.startswith("SELECT TOP"):
                t = cone_t
            else:
                m = re.match(r"SELECT (?:DISTINCT )?(.*?) FROM \w+\.(\w+) WHERE source_id IN \((.*)\)$", adql)
                table = m.group(2)
                ids = np.array([int(x) for x in m.group(3).split(",")], dtype=np.int64)
                t = part(rng, table, g["PARAMETERS"][table], ids, opt.get("pmode") if k == 1 or opt.get("pmode") in ("f32", "missing", "noflags") else None)
            answers.append(("TAB", t))
            return t

        g["tap"] = tap
        g["sleep"] = lambda s: log.append(f"sleep {float(s)!r}")
        archive, timeout = ("https://example.invalid/tap", 45.0) if si % 2 else (g["ARCHIVE"], 300.0)
        adql = g["query"](10.5 + si, -70.0, 16.0, 20000, g["gs"].RADIUS_DEG)
        try:
            res = "".join(enc_result(g["split_catalog"](archive, adql, timeout)))
        except (ValueError, KeyError, TapError) as exc:
            res = f"ERR {type(exc).__name__}: {exc}\n"
        want.append(("\n".join(log) + "\n--\n" + res, name))
        lines = [f"CASE {timeout!r} x{archive.encode().hex()} x{adql.encode().hex()} {len(answers)}"]
        for kind, t in answers:
            if kind == "ERR":
                lines.append("ERR x" + t.encode().hex())
            else:
                lines.append(f"TAB {len(t.colnames)}")
                lines.append("".join(enc_col(c, t[c]) for c in t.colnames).rstrip("\n"))
        stdin.append("\n".join(lines))
    with native_driver(None, DRIVER) as run:
        got = run(("\n".join(stdin) + "\n").encode()).decode().split("@@\n")
    bad = 0
    for (w, name), gv in zip(want, got):
        if gv.startswith("ERR Unsupported") or "\nERR Unsupported" in gv:
            bad += 1
            print(f"{name}: refused by Rust: {gv.split('ERR ', 1)[1][:200]}")
        elif gv != w:
            bad += 1
            wl, gl = w.splitlines(), gv.splitlines()
            diff = next((i for i, (a, b) in enumerate(zip(wl, gl)) if a != b), min(len(wl), len(gl)))
            print(f"{name}: MISMATCH at line {diff}\n  py {wl[diff][:300] if diff < len(wl) else None}\n  rs {gl[diff][:300] if diff < len(gl) else None}")
        else:
            last = w.rsplit("--\n", 1)[1]
            print(f"{name}: identical ({'error ' + last[4:80].strip() if last.startswith('ERR') else str(last.count(chr(10))) + ' columns'})")
    assert len(got) == len(want) + 1
    print(f"split_catalog: {len(want)} cases; normalized columns, exceptions, TAP calls and pauses "
          f"{'identical' if bad == 0 else 'DIFFER'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
